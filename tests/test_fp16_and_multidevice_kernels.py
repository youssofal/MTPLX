"""Unit tests for Multi-Device M1-M4 Metal Kernel Safety and Full FP16 Parity.

Proves every P0/P1 fix with small synthetic tensors (zero large model loads):
1. Grammar-mask ``dtype_code`` mapping (BF16=0, FP16=1, FP32=2) and on-device masking.
2. M1/M2 ``simdgroup_bfloat8x8`` preamble & panel fallback + real 1-tile probes in
   ``v3_affine_panel``, ``v3_dense_mlp``, and ``expert_block/v3_panel``.
3. M1/M2 <=512-thread TG cap in ``moe_grouped_verify._route_tail_grouped_kernel`` + probe.
4. Full FP16 kernel parity across:
   - ``hc_prefill`` & ``prefill_hc_read``
   - ``moe_shared``, ``moe_rows``, and ``qwen4_m4_stage3``
   - ``qsa_dense_band_sdpa`` (with FP16 ``-65504.0`` floor, zero NaNs)
   - ``qsa_draft_rows``
   - ``gdn_capture`` (A3B postconv inline_g & headquarter M1/M2/M3)
   - ``a3b_whole_moe`` (A3B target M1/M2/M3 & MTP M1 stage3 + row parity)
   - ``qwen_row_owned_router`` (M1..M16 router + M1/M2/M8/M16 combine tail)
   - ``a3b_compiled_target_prefix`` full-graph preflight
5. ``BatchRotatingKVCache`` compatibility via ``temporal_order_kv`` in
   ``mtplx/models/inkling/dflash2/bridge.py`` and ``mtplx/models/inkling/draft.py``.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.cache import BatchRotatingKVCache, RotatingKVCache

from mtplx.attention_context import attention_phase
from mtplx.kernels import (
    expert_packing,
    hc_prefill,
    launch_cuts,
    moe_grouped_verify as mgv,
    moe_rows,
    moe_shared,
    prefill_hc_read as hcr,
    qsa_dense_band_sdpa,
    qsa_draft_rows,
    v3_affine_panel,
    v3_dense_mlp,
)
from mtplx.kernels.expert_block import v3_panel as eb_v3_panel
from mtplx.models.inkling.dflash2.bridge import compact_tree_kv_and_conv
from mtplx.models.inkling.draft import DraftBlock
from mtplx.models.inkling.model import temporal_order_kv
from mtplx.round_program import V3RoundCoordinator

needs_gpu = pytest.mark.skipif(
    not mx.metal.is_available(), reason="requires Metal GPU backend"
)


def _bits16(arr: mx.array) -> np.ndarray:
    mx.eval(arr)
    return np.asarray(arr.view(mx.uint16))


def _assert_finite(arr: mx.array) -> None:
    mx.eval(arr)
    f32 = arr.astype(mx.float32)
    assert not bool(mx.any(mx.isnan(f32)).item()), "unexpected NaN in output"
    assert not bool(mx.any(mx.isinf(f32)).item()), "unexpected Inf in output"


# ===========================================================================
# 1. P0 Inverted Grammar-Mask dtype_code (mtplx/round_program.py)
# ===========================================================================


def test_grammar_mask_logits_dtype_code_matches_native_enum():
    """BF16 -> 0, FP16 -> 1, FP32 -> 2 (matches native v3_round_builder.h:202)."""

    assert V3RoundCoordinator._logits_dtype_code(mx.zeros((1, 8), dtype=mx.bfloat16)) == 0
    assert V3RoundCoordinator._logits_dtype_code(mx.zeros((1, 8), dtype=mx.float16)) == 1
    assert V3RoundCoordinator._logits_dtype_code(mx.zeros((1, 8), dtype=mx.float32)) == 2


@needs_gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_grammar_mask_on_device_exact_neg_inf_no_nan(dtype):
    """When native V3RoundBuilder is present, masked logits become exact -inf (never NaN)."""

    coord = V3RoundCoordinator()
    if not coord.available:
        pytest.skip(f"V3RoundCoordinator unavailable: {coord.unavailable_reason}")

    vocab = 128
    logits = (mx.arange(vocab, dtype=mx.float32) * 0.05 - 3.0).reshape(1, vocab).astype(dtype)
    mx.eval(logits)
    # Allow even token IDs (0x55555555), mask odd token IDs.
    words = (vocab + 31) // 32
    bitmask = np.full((1, words), 0x55555555, dtype=np.uint32)

    masked, _meta = coord.apply_grammar_masks_on_device(logits, bitmask)
    mx.eval(masked)
    assert masked.dtype == dtype
    vals = np.asarray(masked.astype(mx.float32)).reshape(vocab)
    orig = np.asarray(logits.astype(mx.float32)).reshape(vocab)

    # Zero NaNs anywhere (old inverted dtype_code corrupted FP16 to -NaN).
    assert not np.any(np.isnan(vals)), f"NaN in grammar-masked {dtype} logits"
    # Even tokens untouched.
    np.testing.assert_array_equal(vals[0::2], orig[0::2])
    # Odd tokens strictly -inf (old inverted dtype_code wrote -0.03125 for BF16).
    assert np.all(np.isneginf(vals[1::2])), f"masked {dtype} logits were not -inf: {vals[1::2][:8]}"


# ===========================================================================
# 2. P0 M1/M2 simdgroup_bfloat8x8 Crash Fix & Real 1-Tile Probes
# ===========================================================================


@pytest.mark.parametrize(
    ("arch", "expected_gen", "expected_sg_bf16"),
    [
        ("applegpu_g13g", 13, False),  # M1
        ("applegpu_g13d", 13, False),  # M1 Ultra
        ("applegpu_g14g", 14, False),  # M2
        ("applegpu_g14s", 14, False),  # M2 Pro
        ("applegpu_g15g", 15, True),   # M3
        ("applegpu_g16p", 16, True),   # M4 Pro
        ("applegpu_g17s", 17, True),   # M5 Max
    ],
)
def test_gpu_generation_and_simdgroup_bfloat8x8_gate(arch, expected_gen, expected_sg_bf16):
    assert v3_affine_panel.gpu_generation(arch) == expected_gen
    assert v3_affine_panel.supports_simdgroup_bfloat8x8(arch) is expected_sg_bf16


def test_v3_preamble_omits_simdgroup_bfloat8x8_on_gemv_and_m1_m2():
    # GEMV / split-K reduce / expert_block decode kernels never need sg8x8.
    gemv_bf16 = v3_affine_panel._v3_preamble(
        use_mpp=False, dtype=mx.bfloat16, need_sg8x8=False
    )
    assert "simdgroup_bfloat8x8" not in gemv_bf16
    assert "mtplx_sg8x8_t" not in gemv_bf16

    # M1/M2 BF16 panel uses simdgroup_float8x8 (never simdgroup_bfloat8x8).
    m1_bf16_panel = v3_affine_panel._v3_preamble(
        use_mpp=False, dtype=mx.bfloat16, need_sg8x8=True, sg_bfloat_ok=False
    )
    assert "simdgroup_bfloat8x8" not in m1_bf16_panel
    assert "typedef simdgroup_float8x8 mtplx_sg8x8_t;" in m1_bf16_panel
    assert "typedef float mtplx_sg_elem_t;" in m1_bf16_panel

    # M3+ BF16 panel retains simdgroup_bfloat8x8.
    m3_bf16_panel = v3_affine_panel._v3_preamble(
        use_mpp=False, dtype=mx.bfloat16, need_sg8x8=True, sg_bfloat_ok=True
    )
    assert "typedef simdgroup_bfloat8x8 mtplx_sg8x8_t;" in m3_bf16_panel

    # FP16 panel uses simdgroup_half8x8 everywhere (including M1/M2).
    m1_fp16_panel = v3_affine_panel._v3_preamble(
        use_mpp=False, dtype=mx.float16, need_sg8x8=True, sg_bfloat_ok=False
    )
    assert "simdgroup_bfloat8x8" not in m1_fp16_panel
    assert "typedef simdgroup_half8x8 mtplx_sg8x8_t;" in m1_fp16_panel


@needs_gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("mode", ["decode", "panel"])
def test_v3_affine_panel_and_dense_mlp_m1_fallback_compile_and_parity(dtype, mode):
    """Compile and execute the M1/M2 non-NAX path (simdgroup_float8x8 for BF16,
    simdgroup_half8x8 for FP16) on GPU and verify parity against stock MLX."""

    m1_profile = v3_affine_panel.V3DeviceProfile(
        architecture="applegpu_g13g",
        gpu_cores=8,
        dual_die=False,
        nax_mpp=False,
        target_min_tgs=32,
    )
    m, k, inter, experts, top_k, bits, gs = 4, 64, 64, 4, 2, 4, 32
    mx.random.seed(2026)
    x = (mx.random.normal((m, k)) * 0.25).astype(dtype)
    w_g, s_g, b_g = mx.quantize(
        (mx.random.normal((experts, inter, k)) * 0.1).astype(dtype), group_size=gs, bits=bits
    )
    w_u, s_u, b_u = mx.quantize(
        (mx.random.normal((experts, inter, k)) * 0.1).astype(dtype), group_size=gs, bits=bits
    )
    w_dn, s_dn, b_dn = mx.quantize(
        (mx.random.normal((experts, k, inter)) * 0.1).astype(dtype), group_size=gs, bits=bits
    )
    eids = mx.array([[0, 1], [2, 3], [1, 2], [3, 0]], dtype=mx.uint32)

    got_gu = v3_affine_panel.moe_affine_gate_up_swiglu(
        x, w_g, s_g, b_g, w_u, s_u, b_u, eids,
        bits=bits, group_size=gs, mode=mode, profile=m1_profile,
    )
    mx.eval(got_gu)
    _assert_finite(got_gu)
    assert got_gu.dtype == dtype

    ref_g = mx.gather_qmm(
        x[:, None, None, :], w_g, s_g, b_g, rhs_indices=eids,
        transpose=True, group_size=gs, bits=bits,
    ).reshape(m, top_k, inter)
    ref_u = mx.gather_qmm(
        x[:, None, None, :], w_u, s_u, b_u, rhs_indices=eids,
        transpose=True, group_size=gs, bits=bits,
    ).reshape(m, top_k, inter)
    ref_gu = nn.silu(ref_g) * ref_u
    mx.eval(ref_gu)
    tol = 0.05 if dtype == mx.bfloat16 else 0.02
    assert float(mx.max(mx.abs(got_gu.astype(mx.float32) - ref_gu.astype(mx.float32))).item()) < tol

    got_dn = v3_affine_panel.moe_affine_panel_linear(
        got_gu, w_dn, s_dn, b_dn, eids,
        bits=bits, group_size=gs, x_per_pick=True, profile=m1_profile,
    )
    ref_dn = mx.gather_qmm(
        got_gu[:, :, None, :], w_dn, s_dn, b_dn, rhs_indices=eids,
        transpose=True, group_size=gs, bits=bits,
    ).reshape(m, top_k, k)
    mx.eval(got_dn, ref_dn)
    _assert_finite(got_dn)
    assert got_dn.dtype == dtype
    assert float(mx.max(mx.abs(got_dn.astype(mx.float32) - ref_dn.astype(mx.float32))).item()) < tol

    # Dense MLP M1/M2 path (gate+up SwiGLU and down+residual).
    dw_g, ds_g, db_g = mx.quantize(
        (mx.random.normal((inter, k)) * 0.1).astype(dtype), group_size=gs, bits=bits
    )
    dw_u, ds_u, db_u = mx.quantize(
        (mx.random.normal((inter, k)) * 0.1).astype(dtype), group_size=gs, bits=bits
    )
    dw_dn, ds_dn, db_dn = mx.quantize(
        (mx.random.normal((k, inter)) * 0.1).astype(dtype), group_size=gs, bits=bits
    )
    res = (mx.random.normal((m, k)) * 0.1).astype(dtype)

    d_mid = v3_dense_mlp.dense_gate_up_swiglu(
        x, dw_g, ds_g, db_g, dw_u, ds_u, db_u,
        bits=bits, group_size=gs, mode=mode, profile=m1_profile,
    )
    d_out = v3_dense_mlp.dense_down_residual(
        d_mid, dw_dn, ds_dn, db_dn, res, bits=bits, group_size=gs, mode=mode, profile=m1_profile
    )
    d_ref_g = mx.quantized_matmul(x, dw_g, ds_g, db_g, transpose=True, group_size=gs, bits=bits)
    d_ref_u = mx.quantized_matmul(x, dw_u, ds_u, db_u, transpose=True, group_size=gs, bits=bits)
    d_ref_mid = nn.silu(d_ref_g) * d_ref_u
    d_ref_out = mx.quantized_matmul(d_ref_mid, dw_dn, ds_dn, db_dn, transpose=True, group_size=gs, bits=bits) + res
    mx.eval(d_out, d_ref_out)
    _assert_finite(d_out)
    assert d_out.dtype == dtype
    assert float(mx.max(mx.abs(d_out.astype(mx.float32) - d_ref_out.astype(mx.float32))).item()) < tol


@needs_gpu
def test_v3_panel_real_probes_succeed_and_expert_block_has_no_noop_probe():
    assert v3_affine_panel._probe_v3_affine_panel() is None
    assert v3_dense_mlp._probe_v3_dense_mlp() is None
    # Verify expert_block/v3_panel no longer registers a no-op lambda probe
    src = inspect.getsource(eb_v3_panel)
    assert "lambda: None" not in src
    assert "_dummy_residual(" not in src


# ===========================================================================
# 3. P0 M1 1024-Thread TG Crash Fix (mtplx/kernels/moe_grouped_verify.py)
# ===========================================================================


@needs_gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_moe_grouped_verify_caps_tg_to_512_on_non_nax_and_matches_stock(monkeypatch, dtype):
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    assert mgv._route_tail_max_tg_threads() == 512

    e, k, m = 512, 10, 8
    _kern, total_threads = mgv._route_tail_grouped_kernel(m, e, k, True, True, dtype)
    assert total_threads == 512  # capped from 1024 -> 512 (rows_per_pass=4, passes=2)

    # Also verify E=256, M=16 stays <= 512 threads/TG.
    _kern2, total_threads2 = mgv._route_tail_grouped_kernel(16, 256, 8, True, False, dtype)
    assert total_threads2 <= 512

    # Bit-exact dispatch at E=512, M=8, K=10 under the 512-thread cap.
    keys = mx.random.split(mx.random.key(3301), 2)
    logits = (mx.random.normal((m, e), key=keys[0]) * 1.5).astype(dtype)
    shared = (mx.random.normal((m,), key=keys[1]) * 1.5).astype(dtype)
    gate_tbl = mgv.gate_table(dtype, fused=True)
    ids, scores, factor, groups = mgv.route_tail_grouped(
        logits, shared, gate_tbl, top_k=k, norm_topk_prob=True
    )
    probs = mx.softmax(logits, axis=-1, precise=True)
    ref_ids = mx.argpartition(probs, kth=-k, axis=-1)[..., -k:].astype(mx.uint32)
    ref_scores = mx.take_along_axis(probs, ref_ids, axis=-1)
    ref_scores = ref_scores / mx.sum(ref_scores, axis=-1, keepdims=True)
    ref_factor = mx.take(gate_tbl, shared.view(mx.uint16).astype(mx.uint32))
    mx.eval(ids, scores, factor, ref_ids, ref_scores, ref_factor, groups.num_unique)

    # Compare sorted per-row sets (exact top-k ids & scores) and exact CSR grouping.
    for row in range(m):
        got_pairs = sorted(zip(ids[row].tolist(), _bits16(scores[row]).tolist()))
        ref_pairs = sorted(zip(ref_ids[row].tolist(), _bits16(ref_scores[row]).tolist()))
        assert got_pairs == ref_pairs
    assert launch_cuts.bits_equal(factor, ref_factor)
    assert int(groups.num_unique[0].item()) == len(set(ids.reshape(-1).tolist()))


@needs_gpu
def test_moe_grouped_verify_probe_passes_with_and_without_nax(monkeypatch):
    assert mgv._probe() is None
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    assert mgv._probe() is None


# ===========================================================================
# 4a. P0 FP16 Parity: hc_prefill & prefill_hc_read
# ===========================================================================


@needs_gpu
def test_hc_prefill_fp16_bit_exact():
    from mtplx.models import qwen4_exp

    class _Args:
        hc_count = 4
        hidden_size = 2560
        hc_lowrank = 320
        rms_norm_eps = 1e-6

    mx.random.seed(4101)
    mod = qwen4_exp.GatedResidual(_Args())
    mod.set_dtype(mx.float16)
    mx.eval(mod.parameters())

    hyper = (mx.random.normal((1, 40, 4 * 2560)) * 0.25).astype(mx.float16)
    block_out = (mx.random.normal((1, 40, 2560)) * 0.25).astype(mx.float16)
    inject = mx.random.uniform(0.0, 1.5, (1, 40, 4)).astype(mx.float16)
    mx.eval(hyper, block_out, inject)

    # Stock path via non-prefill phase vs hc_prefill_read directly.
    with attention_phase("decode_verify"):
        want_x, want_h, want_inj = mod(hyper)
    got = hc_prefill.hc_prefill_read(mod, hyper)
    assert got is not None
    got_x, got_h, got_inj = got
    mx.eval(want_x, want_h, want_inj, got_x, got_h, got_inj)
    assert got_x.dtype == mx.float16
    assert got_h.dtype == mx.float16
    assert got_inj.dtype == mx.float16
    _assert_finite(got_x)
    np.testing.assert_array_equal(_bits16(got_x), _bits16(want_x))
    np.testing.assert_array_equal(_bits16(got_h), _bits16(want_h))
    np.testing.assert_array_equal(_bits16(got_inj), _bits16(want_inj))


@needs_gpu
def test_prefill_hc_read_fp16_bit_exact(monkeypatch):
    from mtplx.models import qwen4_exp

    class _Args:
        hc_count = 4
        hidden_size = 2560
        hc_lowrank = 320
        rms_norm_eps = 1e-6

    mx.random.seed(4102)
    mod = qwen4_exp.GatedResidual(_Args())
    mod.set_dtype(mx.float16)
    mx.eval(mod.parameters())

    hyper = (mx.random.normal((1, 40, 4 * 2560)) * 0.25).astype(mx.float16)
    block_out = (mx.random.normal((1, 40, 2560)) * 0.25).astype(mx.float16)
    inject = mx.random.uniform(0.0, 1.5, (1, 40, 4)).astype(mx.float16)
    mx.eval(hyper, block_out, inject)

    monkeypatch.setattr(hcr, "_CHECKED", {})
    assert hcr._serves(mod, hyper, (block_out, inject)) is True

    # Baseline without prefill_hc_read levers.
    with attention_phase("decode_verify"):
        want_x, want_h, want_inj = mod(hyper, pending=(block_out, inject))
    mx.eval(want_x, want_h, want_inj)

    # Exercise write_fold (SIMD, works on every Mac including M1/M2).
    monkeypatch.setenv(hcr.ENV_WRITE, "1")
    monkeypatch.setattr(hcr, "_DEFAULT_ON", {"tensor_units": frozenset(), "simd": frozenset()})
    with attention_phase("prefill"):
        got = hcr.switch_read(mod, hyper, (block_out, inject))
    assert got is not None
    got_x, got_h, got_inj = got
    mx.eval(got_x, got_h, got_inj)
    assert got_x.dtype == mx.float16
    np.testing.assert_array_equal(_bits16(got_x), _bits16(want_x))
    np.testing.assert_array_equal(_bits16(got_h), _bits16(want_h))
    np.testing.assert_array_equal(_bits16(got_inj), _bits16(want_inj))


# ===========================================================================
# 4b. P0 FP16 Parity: moe_shared, moe_rows, qwen4_m4_stage3
# ===========================================================================


@needs_gpu
def test_moe_shared_and_moe_rows_fp16_parity():
    # 1. FP16 silu_table & gate_table exact across all 65,536 FP16 bit patterns.
    assert moe_rows._tables_check(mx.float16) is None

    # 2. Full real-geometry FP16 moe_shared probe (both Q8 Optimized Speed & Q4 Bare Speed).
    for packing in (expert_packing.OPTIMIZED_SPEED, expert_packing.BARE_SPEED):
        why = moe_shared._random_pack_cases(
            packing, geom=moe_shared.DEFAULT_GEOMETRY, dtype=mx.float16
        )
        assert why is None, f"moe_shared FP16 failed for {packing}: {why}"

    # 3. FP16 joined_logits probe (1-row library templates in FP16).
    why_joined = moe_rows._joined_probe(
        hidden=512, num_experts=128, shared_inter=128, dtypes=(mx.float16,)
    )
    assert why_joined is None, f"moe_rows joined FP16 probe failed: {why_joined}"

    # 4. FP16 routed_glu, _tail, _down_kernel (merged & unmerged), and _joined_down_kernel.
    keys = mx.random.split(mx.random.key(4201), 10)
    h, e, tk, ki, si, hc = 512, 128, 4, 128, 128, 4
    experts = 4
    rows = 2
    x = (mx.random.normal((rows, h), key=keys[0]) * 0.5).astype(mx.float16)
    gu_w, gu_s, gu_b = moe_shared._pack(keys[1], experts * 2 * ki, h, bits=4, group=32, spread=0.05, dtype=mx.float16)
    gu_w = gu_w.reshape(experts, 2 * ki, h // 8)
    gu_s = gu_s.reshape(experts, 2 * ki, h // 32)
    gu_b = gu_b.reshape(experts, 2 * ki, h // 32)
    eids = mx.random.randint(0, experts, (rows, tk), key=keys[2]).astype(mx.uint32)
    silu, gates = moe_rows._tables(launch_cuts.EAGER_PLAIN, mx.float16)
    got_glu = moe_rows.routed_glu(
        x, gu_w, gu_s, gu_b, eids, silu, rows, 32, hidden=h, top_k=tk, intermediate=ki
    )
    ref_all = mx.gather_qmm(
        x[:, None, None, :], gu_w, gu_s, gu_b, rhs_indices=eids,
        transpose=True, group_size=32, bits=4,
    ).reshape(rows, tk, 2 * ki)
    ref_glu = nn.silu(ref_all[..., :ki]) * ref_all[..., ki:]
    mx.eval(got_glu, ref_glu)
    assert got_glu.dtype == mx.float16
    assert launch_cuts.bits_equal(got_glu, ref_glu)

    # 5. draft_form admits mx.float16 when bound and in draft phase.
    fake_layer = SimpleNamespace(_mtplx_moe_draft_row="joined")
    with attention_phase("unknown"):
        assert moe_rows.draft_form(fake_layer, 1, mx.float16) == "joined"

    # 6. qwen4_m4_stage3 layer accepts _STREAM_DTYPES (including FP16) for rows <= 8.
    from mtplx import qwen4_m4_stage3

    src = inspect.getsource(qwen4_m4_stage3._M4PairedRoutedGluResidualTailDecoderLayer.__call__)
    assert "hidden.dtype in _STREAM_DTYPES" in src


# ===========================================================================
# 4c. P0 FP16 Parity: qsa_dense_band_sdpa
# ===========================================================================


@needs_gpu
def test_qsa_dense_band_sdpa_fp16_bit_exact_and_fully_masked_safe():
    mx.random.seed(4301)
    # dense_band_eligible requires head_dim=256, S>8, bool [1,1,S,T] mask.
    q = (mx.random.normal((1, 8, 12, 256)) * 0.5).astype(mx.float16)
    k = (mx.random.normal((1, 2, 16, 256)) * 0.5).astype(mx.float16)
    v = (mx.random.normal((1, 2, 16, 256)) * 0.5).astype(mx.float16)
    mask = mx.arange(16)[None, None, None, :] <= (mx.arange(12)[None, None, :, None] + 4)

    assert qsa_dense_band_sdpa.dense_band_eligible(q, k, mask) is True
    # Reject mismatched BF16/FP16.
    assert qsa_dense_band_sdpa.dense_band_eligible(q.astype(mx.bfloat16), k, mask) is False

    got = qsa_dense_band_sdpa.dense_band_sdpa(q, k, v, scale=256 ** -0.5, mask=mask)
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=256 ** -0.5, mask=mask)
    mx.eval(got, ref)
    assert got.dtype == mx.float16
    _assert_finite(got)
    np.testing.assert_array_equal(_bits16(got), _bits16(ref))

    # Fully-masked rows (all False) must NOT produce NaN in FP16 (-65504.0 floor)!
    all_masked = mx.zeros((1, 1, 12, 16), dtype=mx.bool_)
    got_masked = qsa_dense_band_sdpa.dense_band_sdpa(q, k, v, scale=256 ** -0.5, mask=all_masked)
    mx.eval(got_masked)
    assert got_masked.dtype == mx.float16
    _assert_finite(got_masked)


# ===========================================================================
# 4d. P0 FP16 Parity: qsa_draft_rows
# ===========================================================================


@needs_gpu
def test_qsa_draft_rows_fp16_eligibility_probe_and_exactness(monkeypatch):
    monkeypatch.setenv("MTPLX_QWEN4_LAUNCH_CUTS", "a,+qsa_draft_rows")
    launch_cuts.reset_for_tests()
    try:
        # qsa_draft_rows targets HEAD_DIM=256, GQA in {4, 6, 8, 12}, total in [MIN_KEYS, MAX_KEYS].
        assert qsa_draft_rows.wanted(8, 2, 256, mx.float16, qsa_draft_rows.MIN_KEYS) is True
        assert qsa_draft_rows.wanted(8, 2, 256, mx.float32, qsa_draft_rows.MIN_KEYS) is False
        assert qsa_draft_rows._probe_gqa(
            4, (qsa_draft_rows.MIN_KEYS,), np.random.default_rng(7), dtype=mx.float16
        ) is None
        assert qsa_draft_rows._probe() is None

        # Full FP16 row-list attention bit-exactness at MIN_KEYS (32769, 512 blocks).
        total = qsa_draft_rows.MIN_KEYS
        rng = np.random.default_rng(4401)
        whole = total // 4
        chosen = np.sort(rng.choice(whole, 512, replace=False)).astype(np.int32)
        tail_start = whole * 4
        keys = mx.random.normal((1, 2, total + 31, 256), dtype=mx.float16, key=mx.random.key(4411))
        values = mx.random.normal((1, 2, total + 31, 256), dtype=mx.float16, key=mx.random.key(4412))
        q = mx.random.normal((1, 8, 1, 256), dtype=mx.float16, key=mx.random.key(4413))
        assert qsa_draft_rows.serves(q, keys, values, total) is True
        assert qsa_draft_rows.serves(q.astype(mx.bfloat16), keys, values, total) is False

        mask = qsa_draft_rows.dense_mask(mx.array(chosen), tail_start, total, 4)
        scale = 256 ** -0.5
        stock = mx.fast.scaled_dot_product_attention(
            q, keys[:, :, :total, :], values[:, :, :total, :], scale=scale, mask=mask
        )
        got = qsa_draft_rows.attention(q, keys, values, mx.array(chosen), tail_start, total, scale)
        mx.eval(got, stock)
        assert got.dtype == mx.float16
        _assert_finite(got)
        assert launch_cuts.bits_equal(got, stock)
    finally:
        monkeypatch.undo()
        launch_cuts.reset_for_tests()


# ===========================================================================
# 4e. P0 FP16 Parity: gdn_capture (A3B postconv inline_g & headquarter)
# ===========================================================================


def _fake_a3b_gdn_model_and_config(dtype: mx.Dtype):
    dtype_name = "float16" if dtype == mx.float16 else "bfloat16"

    class _Spec:
        def __init__(self, shape, dt):
            self.shape = shape
            self.dtype = dt

    def _qproj(scales_shape):
        return SimpleNamespace(
            bits=4, group_size=64, mode="affine", scales=_Spec(scales_shape, dtype)
        )

    layer_types = [
        "linear_attention" if i % 4 != 3 else "full_attention" for i in range(40)
    ]
    layers = []
    for kind in layer_types:
        if kind == "linear_attention":
            gdn = SimpleNamespace(
                sharding_group=None,
                conv_dim=8192,
                key_dim=2048,
                conv_kernel_size=4,
                num_k_heads=16,
                num_v_heads=32,
                head_k_dim=128,
                head_v_dim=128,
                A_log=_Spec((32,), dtype),
                dt_bias=_Spec((32,), dtype),
                conv1d=SimpleNamespace(weight=_Spec((8192, 4, 1), dtype)),
                in_proj_qkv=_qproj((8192, 32)),
                in_proj_a=_qproj((32, 32)),
                in_proj_b=_qproj((32, 32)),
            )
            layers.append(SimpleNamespace(is_linear=True, linear_attn=gdn))
        else:
            layers.append(SimpleNamespace(is_linear=False, linear_attn=None))
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(layers=layers))
    )
    config = {
        "model_type": "qwen3_5_moe",
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "dtype": dtype_name,
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "layer_types": layer_types,
            "linear_num_value_heads": 32,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "rms_norm_eps": 1e-6,
        },
    }
    return model, config


@needs_gpu
def test_gdn_capture_a3b_postconv_fp16_install_and_kernels(monkeypatch):
    from mtplx import gdn_capture

    monkeypatch.setenv("MTPLX_FUSE_GDN_POST_CONV", "1")
    monkeypatch.setenv("MTPLX_COMPILED_TARGET_PREFIX", "1")
    monkeypatch.delenv("MTPLX_NATIVE_GDN_TAIL", raising=False)
    monkeypatch.delenv("MTPLX_A3B_GDN_POSTCONV_IMPL", raising=False)

    model, config = _fake_a3b_gdn_model_and_config(mx.float16)
    plan = gdn_capture.prepare_a3b_gdn_postconv(model, config=config)
    assert plan is not None
    assert plan.input_dtype == mx.float16
    assert gdn_capture.gdn_postconv_stats()["validated_contract"]["input_dtype"] == "float16"

    factory = gdn_capture.install_a3b_gdn_postconv(
        plan, {"lanes": {"gdn_postconv_inline_g": "ok"}}
    )
    assert factory.m1_implementations[0].keywords["input_dtype"] == mx.float16

    # Verify M1, M2, M3 both inline_g (tgy4) and headquarter kernels execute in FP16
    # and match stock gated-delta capture with zero NaN/Inf.
    mx.random.seed(4501)
    A_log = (mx.random.normal((32,)) * 0.1).astype(mx.float16)
    dt_bias = (mx.random.normal((32,)) * 0.1).astype(mx.float16)
    state = mx.random.normal((1, 32, 128, 128)).astype(mx.float32) * 0.05

    launchers = [
        (1, gdn_capture._a3b_compiled_target_gdn_postconv_m1_tgy4),
        (2, gdn_capture._a3b_compiled_target_gdn_postconv_m2_tgy4),
        (3, gdn_capture._a3b_compiled_target_gdn_postconv_m3_tgy4),
        (1, gdn_capture._a3b_compiled_target_gdn_postconv_m1_headquarter),
        (2, gdn_capture._a3b_compiled_target_gdn_postconv_m2_headquarter),
        (3, gdn_capture._a3b_compiled_target_gdn_postconv_m3_headquarter),
    ]
    for m_len, fn in launchers:
        conv_out = (mx.random.normal((1, m_len, 8192)) * 0.2).astype(mx.float16)
        a = (mx.random.normal((1, m_len, 32)) * 0.2).astype(mx.float16)
        b = (mx.random.normal((1, m_len, 32)) * 0.2).astype(mx.float16)
        out, states = fn(
            conv_out, a, b, state, A_log=A_log, dt_bias=dt_bias, input_dtype=mx.float16
        )
        # Build stock FP16 reference from conv_out (matching GDN pre-recurrence split/norm:
        # rms_norm divides by rms = L2/sqrt(Dk), so q scales by 1/Dk and k scales by 1/sqrt(Dk)).
        q_raw, k_raw, v_raw = mx.split(conv_out, [2048, 4096], axis=-1)
        q = q_raw.reshape(1, m_len, 16, 128)
        k = k_raw.reshape(1, m_len, 16, 128)
        v = v_raw.reshape(1, m_len, 32, 128)
        inv_scale = 128 ** -0.5
        q = (inv_scale ** 2) * mx.fast.rms_norm(q, None, 1e-6)
        k = inv_scale * mx.fast.rms_norm(k, None, 1e-6)
        q = mx.repeat(q, 2, axis=2)
        k = mx.repeat(k, 2, axis=2)
        ref_gdn = SimpleNamespace(training=False, A_log=A_log, dt_bias=dt_bias)
        ref_out, ref_states = gdn_capture._stock_gated_delta_capture(
            q, k, v, a, b, state, None, ref_gdn
        )
        mx.eval(out, states, ref_out, ref_states)

        assert out.dtype == mx.float16
        assert states.dtype == mx.float32
        _assert_finite(out)
        _assert_finite(states)
        out_diff = float(mx.max(mx.abs(out.astype(mx.float32) - ref_out.astype(mx.float32))).item())
        st_diff = float(mx.max(mx.abs(states - ref_states)).item())
        assert out_diff < 5e-3, f"FP16 GDN {fn.__name__} out_diff={out_diff}"
        assert st_diff < 5e-3, f"FP16 GDN {fn.__name__} state_diff={st_diff}"


# ===========================================================================
# 4f. P0 FP16 Parity: a3b_whole_moe (target M1/M2/M3 + MTP M1 stage3)
# ===========================================================================


def _make_fp16_a3b_target_block(seed: int):
    from mtplx.a3b_whole_moe import A3BWholeMoeBinding, ProjectionStorage
    from mtplx.moe_packed_projections import (
        PackedGateUpMLP,
        PackedSwitchGLU,
        _PackedQuantizedProjection,
    )

    mx.random.seed(seed)

    def _qlinear(out_dim: int, in_dim: int, bits: int, gs: int):
        w_f = (mx.random.normal((out_dim, in_dim)) * 0.04).astype(mx.float16)
        w, s, b = mx.quantize(w_f, group_size=gs, bits=bits)
        proj = nn.QuantizedLinear(in_dim, out_dim, bias=False, group_size=gs, bits=bits)
        proj.weight, proj.scales, proj.biases = w, s.astype(mx.float16), b.astype(mx.float16)
        return proj

    # Small number of unique experts tiled to 256 to keep allocation tiny & fast.
    def _switch_q(out_dim: int, in_dim: int, bits: int, gs: int):
        base = (mx.random.normal((4, out_dim, in_dim)) * 0.04).astype(mx.float16)
        w4, s4, b4 = mx.quantize(base, group_size=gs, bits=bits)
        w = mx.tile(w4, (64, 1, 1))
        s = mx.tile(s4.astype(mx.float16), (64, 1, 1))
        b = mx.tile(b4.astype(mx.float16), (64, 1, 1))
        mx.eval(w, s, b)
        return _PackedQuantizedProjection(w, s, b, group_size=gs, bits=bits, mode="affine")

    router = _qlinear(256, 2048, 8, 64)
    shared_scalar = _qlinear(1, 2048, 8, 64)
    routed_gu = _switch_q(1024, 2048, 4, 64)
    routed_dn = _switch_q(2048, 512, 4, 64)

    shared_gu_lin = _qlinear(1024, 2048, 4, 64)
    shared_gu = _PackedQuantizedProjection(
        shared_gu_lin.weight, shared_gu_lin.scales, shared_gu_lin.biases,
        group_size=64, bits=4, mode="affine",
    )
    shared_dn = _qlinear(2048, 512, 4, 64)

    class _DownSwitch:
        def __init__(self, p):
            self.weight, self.scales, self.biases = p.weight, p.scales, p.biases
            self.group_size, self.bits, self.mode = p.group_size, p.bits, p.mode

        def __call__(self, x, indices, sorted_indices=False):
            return mx.gather_qmm(
                x, self.weight, self.scales, self.biases,
                rhs_indices=indices, transpose=True,
                group_size=self.group_size, bits=self.bits,
                sorted_indices=sorted_indices,
            )

    from mlx_lm.models.qwen3_next import swiglu

    switch_mlp = PackedSwitchGLU(routed_gu, _DownSwitch(routed_dn), swiglu, split_at=512)
    shared_expert = PackedGateUpMLP(shared_gu, shared_dn, split_at=512)

    class _Block:
        num_experts = 256
        top_k = 8
        norm_topk_prob = True
        sharding_group = None

        def __init__(self):
            self.gate = router
            self.switch_mlp = switch_mlp
            self.shared_expert = shared_expert
            self.shared_expert_gate = shared_scalar

        def __call__(self, x):
            probs = mx.softmax(self.gate(x), axis=-1, precise=True)
            inds = mx.argpartition(probs, kth=-8, axis=-1)[..., -8:]
            scores = mx.take_along_axis(probs, inds, axis=-1)
            scores = scores / scores.sum(axis=-1, keepdims=True)
            routed = self.switch_mlp(x, inds)
            routed = (routed * scores[..., None]).sum(axis=-2)
            shared = self.shared_expert(x)
            shared = mx.sigmoid(self.shared_expert_gate(x)) * shared
            return routed + shared

    block = _Block()
    binding = A3BWholeMoeBinding(
        block=block,
        stock_call=type(block).__call__,
        variant="target_q8g64_q4g64",
        router=ProjectionStorage(router.weight, router.scales, router.biases),
        routed_gate_up=ProjectionStorage(routed_gu.weight, routed_gu.scales, routed_gu.biases),
        routed_down=ProjectionStorage(routed_dn.weight, routed_dn.scales, routed_dn.biases),
        shared_gate_up=ProjectionStorage(shared_gu.weight, shared_gu.scales, shared_gu.biases),
        shared_down=ProjectionStorage(shared_dn.weight, shared_dn.scales, shared_dn.biases),
        shared_scalar_gate=ProjectionStorage(shared_scalar.weight, shared_scalar.scales, shared_scalar.biases),
        dtype=mx.float16,
    )
    return binding


@needs_gpu
def test_a3b_whole_moe_fp16_m1_m2_m3_parity_and_selfcheck():
    from mtplx import a3b_whole_moe as wm

    binding = _make_fp16_a3b_target_block(4601)

    # Full M2 lane check against stock FP16 block (all 3 stages + compiled output).
    diffs = wm._check_whole_moe_lane(binding, rows=2)
    for comp, limit in wm._SELFCHECK_LIMITS.items():
        assert diffs[comp] <= limit, f"FP16 A3B whole-MoE {comp}={diffs[comp]} > {limit}"

    # Bit-exact M1/M2, M1/M3, and M2/M3 prefix row parity in FP16!
    assert wm._check_whole_moe_m1_m2_row_parity(binding) == 0.0
    assert wm._check_whole_moe_m1_m3_row_parity(binding) == 0.0
    assert wm._check_whole_moe_m2_m3_prefix_parity(binding) == 0.0


# ===========================================================================
# 4g. P0 FP16 Parity: qwen_row_owned_router & combine_tail
# ===========================================================================


@needs_gpu
def test_qwen_row_owned_router_and_combine_tail_fp16_bit_exact(monkeypatch):
    from mtplx import qwen_row_owned_router as qrr

    for r in (1, 2, 8, 16):
        assert qrr.qwen_row_owned_router_eligible(
            rows=r, experts=256, input_dtype=mx.float16, top_k=8, norm_topk_prob=True
        )

    # Bit-exact router M1..M16 in FP16.
    mx.random.seed(4701)
    for r in (1, 2, 3, 8, 16):
        logits = (mx.random.normal((1, r, 256)) * 0.5).astype(mx.float16)
        probs = mx.softmax(logits, axis=-1, precise=True)
        got_ids, got_scores = qrr.qwen_row_owned_route(probs)
        ref_ids = mx.argpartition(probs, kth=-8, axis=-1)[..., -8:].astype(mx.uint32)
        ref_scores = mx.take_along_axis(probs, ref_ids, axis=-1)
        ref_scores = ref_scores / ref_scores.sum(axis=-1, keepdims=True)
        mx.eval(got_ids, got_scores, ref_ids, ref_scores)
        assert got_scores.dtype == mx.float16
        assert bool(mx.array_equal(got_ids, ref_ids).item())
        assert bool(mx.array_equal(got_scores, ref_scores).item())

    # Bit-exact combine tail M1/M2/M8/M16 in FP16.
    for r, fn in (
        (1, qrr.qwen_combine_tail_m1),
        (2, qrr.qwen_combine_tail_m2),
        (8, qrr.qwen_combine_tail_m8),
        (16, qrr.qwen_combine_tail_m16),
    ):
        routed = (mx.random.normal((1, r, 8, 2048)) * 0.25).astype(mx.float16)
        scores = mx.softmax(mx.random.normal((1, r, 8)), axis=-1).astype(mx.float16)
        got = fn(routed, scores, stream_dtype=mx.float16)
        ref = (routed * scores[..., None]).sum(axis=-2)
        mx.eval(got, ref)
        assert got.dtype == mx.float16
        _assert_finite(got)
        assert bool(mx.array_equal(got, ref).item())


# ===========================================================================
# 4h. P0 FP16 Parity: a3b_compiled_target_prefix preflight
# ===========================================================================


def test_a3b_compiled_target_prefix_preflight_admits_fp16_and_rejects_mismatch(monkeypatch):
    from mtplx import a3b_compiled_target_prefix as prefix_mod

    def _run_preflight(m2_dtype: mx.Dtype, m1_dtype: mx.Dtype):
        expected_cap = prefix_mod._request_cache_capacity(prompt_tokens=8, max_tokens=4)
        k_buf = mx.zeros((1, 2, expected_cap, 256), dtype=m2_dtype)
        v_buf = mx.zeros((1, 2, expected_cap, 256), dtype=m2_dtype)
        cache = [SimpleNamespace(cache=[k_buf, v_buf]) for _ in range(40)]
        dummy_state = [mx.zeros((1,), dtype=mx.float32)]

        def compiled_m2(inp, *st):
            logits = mx.zeros((1, 2, 16), dtype=m2_dtype)
            hidden = mx.zeros((1, 2, 2048), dtype=m2_dtype)
            rest = [mx.zeros((1,), dtype=mx.float32) for _ in range(180)]
            return (logits, hidden, *rest)

        def compiled_m1(inp, *st):
            logits = mx.zeros((1, 1, 16), dtype=m1_dtype)
            hidden = mx.zeros((1, 1, 2048), dtype=m1_dtype)
            rest = [mx.zeros((1,), dtype=mx.float32) for _ in range(90)]
            return (logits, hidden, *rest)

        fake_route = SimpleNamespace(
            state_slots=[(dummy_state, 0)],
            compiled_m2=compiled_m2,
            compiled_m1=compiled_m1,
            cache=cache,
        )
        monkeypatch.setattr(
            prefix_mod,
            "install_a3b_k1_target_prefix_route",
            lambda *a, **kw: fake_route,
        )
        monkeypatch.setattr(
            prefix_mod,
            "_route_compile_specialization_key",
            lambda *a, **kw: "fake_key",
        )
        monkeypatch.setattr(
            prefix_mod,
            "_route_state_signature",
            lambda *a, **kw: ("state",),
        )
        return prefix_mod.preflight_a3b_k1_target_prefix_full_graph(
            runtime=SimpleNamespace(),
            factory=SimpleNamespace(),
            cache=cache,
            prompt_tokens=8,
            max_tokens=4,
            hidden_variant=None,
        )

    # Uniform FP16 succeeds.
    report = _run_preflight(mx.float16, mx.float16)
    assert report["lanes"]["a3b_whole_moe_request_full_graph_m1"] == "ok"
    assert report["lanes"]["a3b_whole_moe_request_full_graph_m2"] == "ok"

    # Mismatched BF16 vs FP16 or FP32 fails closed.
    with pytest.raises(prefix_mod.A3BCompiledTargetPrefixConfigError, match="invalid hidden ownership"):
        _run_preflight(mx.float16, mx.bfloat16)
    with pytest.raises(prefix_mod.A3BCompiledTargetPrefixConfigError, match="invalid hidden ownership"):
        _run_preflight(mx.float32, mx.float32)


# ===========================================================================
# 5. P1 BatchRotatingKVCache temporal_order_kv in bridge.py & draft.py
# ===========================================================================


def test_compact_tree_kv_and_conv_handles_rotating_and_batch_rotating_caches():
    # 1. Standard RotatingKVCache that has wrapped around (idx < max_size).
    rot = RotatingKVCache(max_size=6)
    # Append 8 chronological tokens 0..7 so ring holds [6, 7, 2, 3, 4, 5] with _idx=2.
    for t in range(8):
        tok = mx.full((1, 2, 1, 4), float(t), dtype=mx.float16)
        rot.update_and_fetch(tok, tok * 10.0)
    # Suppose last 3 tokens (5, 6, 7) were tree_width=3; keep path_rows=[0, 2] -> tokens 5 and 7.
    compact_tree_kv_and_conv([rot, {}], [{}], path_rows=[0, 2], tree_width=3)
    k_after, v_after = temporal_order_kv(rot)
    mx.eval(k_after, v_after)
    assert np.asarray(k_after[0, 0, :, 0]).tolist() == [2.0, 3.0, 4.0, 5.0, 7.0]
    assert np.asarray(v_after[0, 0, :, 0]).tolist() == [20.0, 30.0, 40.0, 50.0, 70.0]

    # 2. BatchRotatingKVCache (has 0-arg _temporal_order(), NOT 1-arg _temporal_order(v)).
    brot = BatchRotatingKVCache(max_size=6, left_padding=[0, 0])
    # Prefill 5 tokens then 3 single-token decode updates to trigger rotation.
    k_init = mx.arange(5, dtype=mx.float16).reshape(1, 1, 5, 1)
    k_init = mx.broadcast_to(k_init, (2, 2, 5, 4))
    brot.update_and_fetch(k_init, k_init * 10.0)
    for t in (5, 6, 7):
        tok = mx.full((2, 2, 1, 4), float(t), dtype=mx.float16)
        brot.update_and_fetch(tok, tok * 10.0)
    assert brot.rotated is True
    compact_tree_kv_and_conv([brot, {}], [{}], path_rows=[0, 2], tree_width=3)
    bk_after, bv_after = temporal_order_kv(brot)
    mx.eval(bk_after, bv_after)
    assert brot.rotated is False
    assert np.asarray(bk_after[0, 0, :, 0]).tolist() == [2.0, 3.0, 4.0, 5.0, 7.0]
    assert np.asarray(bv_after[0, 0, :, 0]).tolist() == [20.0, 30.0, 40.0, 50.0, 70.0]


def test_inkling_draft_attend_uses_temporal_order_kv_without_single_arg_method():
    """DraftBlock.attend must work on both RotatingKVCache and BatchRotatingKVCache
    (and never invoke entry._temporal_order(entry.keys))."""

    src = inspect.getsource(DraftBlock.attend)
    assert "._temporal_order(" not in src
    assert "temporal_order_kv(entry)" in src

    # Exercise DraftBlock.attend on an actually-rotated BatchRotatingKVCache.
    mx.random.seed(5101)
    dim, heads, kv_heads, head_dim = 32, 2, 2, 16
    cfg = {
        "hidden_size": dim,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "sliding_window_size": 4,
        "local_layer_ids": [0],
    }
    weights = {
        "self_attn.q_proj.weight": (mx.random.normal((heads * head_dim, dim)) * 0.1).astype(mx.float16),
        "self_attn.k_proj.weight": (mx.random.normal((kv_heads * head_dim, dim)) * 0.1).astype(mx.float16),
        "self_attn.v_proj.weight": (mx.random.normal((kv_heads * head_dim, dim)) * 0.1).astype(mx.float16),
        "self_attn.o_proj.weight": (mx.random.normal((dim, heads * head_dim)) * 0.1).astype(mx.float16),
        "self_attn.q_norm.weight": mx.ones((head_dim,), dtype=mx.float16),
        "self_attn.k_norm.weight": mx.ones((head_dim,), dtype=mx.float16),
    }
    layer = DraftBlock(weights, cfg, index=0)

    # Rotated BatchRotatingKVCache (batch=2)
    brot = BatchRotatingKVCache(max_size=6, left_padding=[0, 1])
    k_init = (mx.random.normal((2, kv_heads, 5, head_dim)) * 0.2).astype(mx.float16)
    v_init = (mx.random.normal((2, kv_heads, 5, head_dim)) * 0.2).astype(mx.float16)
    brot.update_and_fetch(k_init, v_init)
    for _ in range(3):
        brot.update_and_fetch(
            (mx.random.normal((2, kv_heads, 1, head_dim)) * 0.2).astype(mx.float16),
            (mx.random.normal((2, kv_heads, 1, head_dim)) * 0.2).astype(mx.float16),
        )
    assert brot.rotated is True
    x_batched = (mx.random.normal((2, 2, dim)) * 0.2).astype(mx.float16)
    out_batched = layer.attend(x_batched, brot)
    mx.eval(out_batched)
    assert out_batched.shape == (2, 2, dim)
    _assert_finite(out_batched)

    # Also exercise the unbatched rotated path (window != 0) with a cache lacking 1-arg _temporal_order.
    rot = RotatingKVCache(max_size=6)
    for _ in range(8):
        rot.update_and_fetch(
            (mx.random.normal((1, kv_heads, 1, head_dim)) * 0.2).astype(mx.float16),
            (mx.random.normal((1, kv_heads, 1, head_dim)) * 0.2).astype(mx.float16),
        )
    x_single = (mx.random.normal((1, 2, dim)) * 0.2).astype(mx.float16)
    out_single = layer.attend(x_single, rot)
    mx.eval(out_single)
    assert out_single.shape == (1, 2, dim)
    _assert_finite(out_single)


@needs_gpu
def test_a3b_whole_moe_fp16_mtp_stage3_and_prepare_validation(monkeypatch):
    from mlx_lm.models.qwen3_next import swiglu
    from mtplx import a3b_whole_moe as wm
    from mtplx.moe_packed_projections import (
        PackedGateUpMLP,
        PackedSwitchGLU,
        _PackedDenseProjection,
        _PackedQuantizedProjection,
    )

    mx.random.seed(4650)

    def _dense_lin(out_dim: int, in_dim: int):
        w = (mx.random.normal((out_dim, in_dim)) * 0.04).astype(mx.float16)
        lin = nn.Linear(in_dim, out_dim, bias=False)
        lin.weight = w
        return lin

    def _switch_q32(out_dim: int, in_dim: int):
        base = (mx.random.normal((4, out_dim, in_dim)) * 0.04).astype(mx.float16)
        w4, s4, b4 = mx.quantize(base, group_size=32, bits=4)
        w = mx.tile(w4, (64, 1, 1))
        s = mx.tile(s4.astype(mx.float16), (64, 1, 1))
        b = mx.tile(b4.astype(mx.float16), (64, 1, 1))
        mx.eval(w, s, b)
        return _PackedQuantizedProjection(w, s, b, group_size=32, bits=4, mode="affine")

    router = _dense_lin(256, 2048)
    shared_scalar = _dense_lin(1, 2048)
    routed_gu = _switch_q32(1024, 2048)
    routed_dn = _switch_q32(2048, 512)
    shared_gu_w = (mx.random.normal((1024, 2048)) * 0.04).astype(mx.float16)
    shared_gu = _PackedDenseProjection(shared_gu_w)
    shared_dn = _dense_lin(2048, 512)

    class _DownSwitch:
        def __init__(self, p):
            self.weight, self.scales, self.biases = p.weight, p.scales, p.biases
            self.group_size, self.bits, self.mode = p.group_size, p.bits, p.mode

        def __call__(self, x, indices, sorted_indices=False):
            return mx.gather_qmm(
                x, self.weight, self.scales, self.biases,
                rhs_indices=indices, transpose=True,
                group_size=self.group_size, bits=self.bits,
                sorted_indices=sorted_indices,
            )

    class _MtpBlock:
        num_experts = 256
        top_k = 8
        norm_topk_prob = True
        sharding_group = None

        def __init__(self):
            self.gate = router
            self.switch_mlp = PackedSwitchGLU(routed_gu, _DownSwitch(routed_dn), swiglu, split_at=512)
            self.shared_expert = PackedGateUpMLP(shared_gu, shared_dn, split_at=512)
            self.shared_expert_gate = shared_scalar

        def __call__(self, x):
            probs = mx.softmax(self.gate(x), axis=-1, precise=True)
            inds = mx.argpartition(probs, kth=-8, axis=-1)[..., -8:]
            scores = mx.take_along_axis(probs, inds, axis=-1)
            scores = scores / scores.sum(axis=-1, keepdims=True)
            routed = self.switch_mlp(x, inds)
            routed = (routed * scores[..., None]).sum(axis=-2)
            shared = self.shared_expert(x)
            shared = mx.sigmoid(self.shared_expert_gate(x)) * shared
            return routed + shared

    mtp_block = _MtpBlock()
    mtp_binding = wm.A3BWholeMoeBinding(
        block=mtp_block,
        stock_call=type(mtp_block).__call__,
        variant="mtp_dense_q4g32_dense",
        router=wm.ProjectionStorage(router.weight),
        routed_gate_up=wm.ProjectionStorage(routed_gu.weight, routed_gu.scales, routed_gu.biases),
        routed_down=wm.ProjectionStorage(routed_dn.weight, routed_dn.scales, routed_dn.biases),
        shared_gate_up=wm.ProjectionStorage(shared_gu.weight),
        shared_down=wm.ProjectionStorage(shared_dn.weight),
        shared_scalar_gate=wm.ProjectionStorage(shared_scalar.weight),
        dtype=mx.float16,
    )
    diffs = wm._check_whole_moe_lane(mtp_binding, rows=1)
    for comp, limit in wm._SELFCHECK_LIMITS.items():
        assert diffs[comp] <= limit, f"FP16 A3B MTP M1 {comp}={diffs[comp]} > {limit}"


@needs_gpu
def test_qwen_row_owned_router_fp16_install_and_installed_call(monkeypatch):
    from mtplx import qwen_row_owned_router as qrr

    monkeypatch.setenv("MTPLX_QWEN_ROW_OWNED_ROUTER", "1")
    monkeypatch.setenv("MTPLX_QWEN_COMBINE_TAIL", "1")

    class _Spec:
        def __init__(self, shape, dt):
            self.shape = shape
            self.dtype = dt

    class _FakeBlock:
        num_experts = 256
        top_k = 8
        norm_topk_prob = True
        sharding_group = None

        def __init__(self, target: bool):
            if target:
                self.gate = SimpleNamespace(
                    bits=8, group_size=64, mode="affine",
                    weight=_Spec((256, 512), mx.uint32),
                    scales=_Spec((256, 32), mx.float16),
                    biases=_Spec((256, 32), mx.float16),
                )
            else:
                self.gate = SimpleNamespace(bits=0, weight=_Spec((256, 2048), mx.float16))
            self._gate_w = (mx.random.normal((256, 2048)) * 0.05).astype(mx.float16)
            self.switch_mlp = lambda x, idx: mx.broadcast_to(
                x[..., None, :], (*x.shape[:-1], 8, 2048)
            )
            self.shared_expert = lambda x: x * mx.array(0.5, dtype=mx.float16)
            self.shared_expert_gate = lambda x: mx.zeros((*x.shape[:-1], 1), dtype=mx.float16)

        def __call__(self, x):
            return x + mx.array(1.0, dtype=mx.float16)

    mx.random.seed(4750)
    layer_types = [
        "linear_attention" if i % 4 != 3 else "full_attention" for i in range(40)
    ]
    target_layers = [
        SimpleNamespace(
            is_linear=(kind == "linear_attention"),
            mlp=_FakeBlock(target=True),
            post_attention_layernorm=SimpleNamespace(weight=_Spec((2048,), mx.float16)),
        )
        for kind in layer_types
    ]
    mtp_layers = [
        SimpleNamespace(
            self_attn=object(),
            mlp=_FakeBlock(target=False),
            post_attention_layernorm=SimpleNamespace(weight=_Spec((2048,), mx.float16)),
        )
    ]
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(layers=target_layers)),
        mtp=SimpleNamespace(layers=mtp_layers),
    )
    config = {
        "model_type": "qwen3_5_moe",
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "dtype": "float16",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "layer_types": layer_types,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "norm_topk_prob": True,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "mtp_num_hidden_layers": 1,
        },
    }
    try:
        plan = qrr.prepare_qwen_row_owned_routers(model, config=config)
        assert plan is not None
        assert plan.stream_dtype == mx.float16
        assert qrr.qwen_row_owned_router_stats()["validated_contract"]["input_dtype"] == "float16"
        qrr.install_qwen_row_owned_routers(
            plan,
            {
                "lanes": {
                    "qwen_row_owned_router": "ok",
                    "qwen_combine_tail_m1_m2": "ok",
                }
            },
        )
        # Exercise installed FP16 router + combine_tail during decode_verify.
        blk = target_layers[0].mlp
        blk.gate = lambda x: x @ blk._gate_w.T
        x = (mx.random.normal((1, 2, 2048)) * 0.25).astype(mx.float16)
        with attention_phase("decode_verify"):
            out = blk(x)
        mx.eval(out)
        assert out.dtype == mx.float16
        assert out.shape == (1, 2, 2048)
        _assert_finite(out)
    finally:
        qrr._reset_qwen_row_owned_router_for_tests()


# ===========================================================================
# 6. Astra Round 1 Regression Tests: Production FP16 Selfcheck, M1 512-TG
#    Limits (hc_prefill + qsa_draft_rows), BatchRotatingKVCache left_padding
# ===========================================================================


@needs_gpu
def test_production_kernel_selfcheck_a3b_fp16_all_four_probes_pass(monkeypatch, tmp_path):
    """Run the REAL production self-check (NOT mocked!) on mx.float16 and prove all 4
    A3B router, combine, and GDN probes pass."""
    from mtplx import kernel_selfcheck

    # Direct production probe verification in mx.float16.
    assert kernel_selfcheck._check_qwen_row_owned_router(mx, mx.float16) == 0.0
    assert kernel_selfcheck._check_qwen_combine_tail_m1_m2(mx, mx.float16) == 0.0
    assert kernel_selfcheck._check_gdn_postconv_inline_g(mx, mx.float16) <= 0.03125
    assert kernel_selfcheck._check_gdn_postconv_headquarter(mx, mx.float16) <= 0.03125

    # End-to-end production run_kernel_selfcheck on mx.float16 (cache isolated in tmp_path).
    monkeypatch.setenv("MTPLX_KERNEL_SELFCHECK_CACHE", "0")
    monkeypatch.setenv("MTPLX_KERNEL_VERDICT_TABLE", "0")
    monkeypatch.setenv("MTPLX_KERNEL_SELFCHECK_MODE", "sync")
    monkeypatch.delenv("MTPLX_NAX_VERIFY", raising=False)
    monkeypatch.delenv("MTPLX_GQA_PACKED_SDPA", raising=False)
    monkeypatch.setenv("MTPLX_QWEN_ROW_OWNED_ROUTER", "1")
    monkeypatch.setenv("MTPLX_QWEN_COMBINE_TAIL", "1")
    monkeypatch.setenv("MTPLX_FUSE_GDN_POST_CONV", "1")
    monkeypatch.delenv("MTPLX_A3B_GDN_POSTCONV_IMPL", raising=False)

    try:
        kernel_selfcheck._reset_for_tests()
        rep_inline = kernel_selfcheck.run_kernel_selfcheck(
            mx.float16, 4, 64, packed_verify=False
        )
        assert rep_inline["lanes"]["qwen_row_owned_router"] == "ok"
        assert rep_inline["lanes"]["qwen_combine_tail_m1_m2"] == "ok"
        assert rep_inline["lanes"]["gdn_postconv_inline_g"] == "ok"
        assert rep_inline["dmax"]["qwen_row_owned_router"] == 0.0
        assert rep_inline["dmax"]["qwen_combine_tail_m1_m2"] == 0.0
        assert rep_inline["dmax"]["gdn_postconv_inline_g"] <= 0.03125

        # Now run with headquarter GDN selected.
        monkeypatch.setenv("MTPLX_A3B_GDN_POSTCONV_IMPL", "headquarter")
        kernel_selfcheck._reset_for_tests()
        rep_hq = kernel_selfcheck.run_kernel_selfcheck(
            mx.float16, 4, 64, packed_verify=False
        )
        assert rep_hq["lanes"]["qwen_row_owned_router"] == "ok"
        assert rep_hq["lanes"]["qwen_combine_tail_m1_m2"] == "ok"
        assert rep_hq["lanes"]["gdn_postconv_headquarter"] == "ok"
        assert rep_hq["dmax"]["gdn_postconv_headquarter"] <= 0.03125
    finally:
        kernel_selfcheck._reset_for_tests()


@needs_gpu
@pytest.mark.parametrize("hidden", [2560, 4096, 5120])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_hc_prefill_caps_tg_to_512_on_non_nax_and_matches_stock(monkeypatch, hidden, dtype):
    """Flash-Next (H=2560) and wide trunks (H=4096, H=5120) must respect M1's 512-thread
    TG limit on non-NAX / fallback and remain 100% bit-exact with stock rms_norm."""
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    assert hc_prefill._max_norm_tg_threads() == 512
    assert hc_prefill._norm_tg_threads(2560) == 512
    assert hc_prefill._norm_tg_threads(4096) == 512
    assert hc_prefill._norm_tg_threads(5120) == 512
    assert hc_prefill._norm_tg_threads(1024) == 256

    mx.random.seed(4801 + hidden)
    rows, streams = 32, 4
    x = (mx.random.normal((1, rows, streams * hidden)) * 2.0).astype(dtype)
    w = (1.0 + 0.1 * mx.random.normal((streams * hidden,))).astype(dtype)
    want = mx.fast.rms_norm(x.reshape(1, rows, streams, hidden), None, 1e-6).reshape(x.shape) * w
    got = hc_prefill._normalize(x, w, 1e-6, hc=streams, hidden=hidden)
    mx.eval(want, got)
    _assert_finite(got)
    assert got.dtype == dtype
    np.testing.assert_array_equal(_bits16(got), _bits16(want))


@needs_gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("total", [32769, 65537], ids=["512_blocks", "1024_blocks"])
def test_qsa_draft_rows_512_thread_pass2_matches_stock_bits(dtype, total):
    """QSA draft-rows pass-2 reduction must stay <= 512 threads/TG (M1-safe) and bit-exact."""
    assert qsa_draft_rows._PASS2_TG_THREADS <= 512
    geo = qsa_draft_rows.qsa_draft_rows_dispatch_geometry(
        keys=total, n_heads=24, n_kv_heads=2, architecture="applegpu_g13g"
    )
    assert geo["pass2_tg_threads"] == 512

    rng = np.random.default_rng(total + (1 if dtype == mx.float16 else 0))
    hkv = 1
    hq = 12
    keys = mx.random.normal((1, hkv, total + 17, 256), dtype=dtype, key=mx.random.key(101))
    values = mx.random.normal((1, hkv, total + 17, 256), dtype=dtype, key=mx.random.key(102))
    q = mx.random.normal((1, hq, 1, 256), dtype=dtype, key=mx.random.key(103))
    whole = total // 4
    chosen = np.sort(rng.choice(whole, 512, replace=False)).astype(np.int32)
    tail_start = whole * 4
    mask = qsa_draft_rows.dense_mask(mx.array(chosen), tail_start, total, 4)
    scale = 256 ** -0.5
    stock = mx.fast.scaled_dot_product_attention(
        q, keys[:, :, :total, :], values[:, :, :total, :], scale=scale, mask=mask
    )
    got = qsa_draft_rows.attention(
        q, keys, values, mx.array(chosen), tail_start, total, scale
    )
    mx.eval(stock, got)
    assert launch_cuts.bits_equal(got, stock)


def test_compact_tree_kv_batch_rotating_updates_left_padding_and_attention_parity():
    """2-request BatchRotatingKVCache compaction must decrement left_padding on front
    eviction (clamped >= 0) so valid keys and attention outputs match serial commit."""
    from mtplx.models.inkling.model import _batched_attention

    max_size = 6
    heads, kv_heads, head_dim = 2, 2, 8
    mx.random.seed(5201)

    # 2 requests: req 0 has 0 left padding (4 real tokens), req 1 has 3 left padding (1 real token).
    k_prefill = (mx.random.normal((2, kv_heads, 4, head_dim)) * 0.3).astype(mx.float16)
    v_prefill = (mx.random.normal((2, kv_heads, 4, head_dim)) * 0.3).astype(mx.float16)
    k_tree = (mx.random.normal((2, kv_heads, 4, head_dim)) * 0.3).astype(mx.float16)
    v_tree = (mx.random.normal((2, kv_heads, 4, head_dim)) * 0.3).astype(mx.float16)
    mx.eval(k_prefill, v_prefill, k_tree, v_tree)

    # Path A: tree verify append (width=4) -> compact keeping path_rows=[0, 1, 3] (3 kept -> merged=7 -> dropped=1).
    brot_tree = BatchRotatingKVCache(max_size=max_size, left_padding=[0, 3])
    brot_tree.update_and_fetch(k_prefill, v_prefill)
    brot_tree.update_and_fetch(k_tree, v_tree)
    compact_tree_kv_and_conv([brot_tree, {}], [{}], path_rows=[0, 1, 3], tree_width=4)
    mx.eval(brot_tree.keys, brot_tree.values, brot_tree.left_padding)

    # Path B: serial 1-token-at-a-time commit of winning tokens [0, 1, 3].
    brot_serial = BatchRotatingKVCache(max_size=max_size, left_padding=[0, 3])
    brot_serial.update_and_fetch(k_prefill, v_prefill)
    for r in (0, 1, 3):
        brot_serial.update_and_fetch(k_tree[:, :, r : r + 1, :], v_tree[:, :, r : r + 1, :])
    mx.eval(brot_serial.keys, brot_serial.values, brot_serial.left_padding)

    # 1. left_padding decremented from [0, 3] by dropped=1 -> [0, 2] (clamped >= 0).
    assert brot_tree.left_padding.tolist() == [0, 2]
    # 2. Valid key masks (col_idx >= left_padding) match identically for both requests!
    col_idx = mx.arange(max_size)[None, :]
    mask_tree = col_idx >= brot_tree.left_padding[:, None]
    mask_serial = col_idx >= brot_serial.left_padding[:, None]
    mx.eval(mask_tree, mask_serial)
    np.testing.assert_array_equal(np.asarray(mask_tree), np.asarray(mask_serial))

    # 3. Chronological K/V match bit-for-bit across all valid positions!
    kt, vt = temporal_order_kv(brot_tree)
    ks, vs = temporal_order_kv(brot_serial)
    mx.eval(kt, vt, ks, vs)
    np.testing.assert_array_equal(_bits16(kt), _bits16(ks))
    np.testing.assert_array_equal(_bits16(vt), _bits16(vs))

    # 4. Real Inkling _batched_attention output matches bit-for-bit for both requests!
    q = (mx.random.normal((2, heads, 1, head_dim)) * 0.3).astype(mx.float16)
    profiles = (mx.random.normal((2, 1, heads, 8)) * 0.1).astype(mx.float16)
    sink = mx.zeros((2, 1, heads), dtype=mx.float16)
    out_tree = _batched_attention(q, kt, vt, profiles, sink, max_size, brot_tree.left_padding)
    out_serial = _batched_attention(q, ks, vs, profiles, sink, max_size, brot_serial.left_padding)
    mx.eval(out_tree, out_serial)
    np.testing.assert_array_equal(_bits16(out_tree), _bits16(out_serial))

    # 5. Second round evicting >= remaining left_padding clamps cleanly at 0 (never negative).
    k_tree2 = (mx.random.normal((2, kv_heads, 4, head_dim)) * 0.3).astype(mx.float16)
    v_tree2 = (mx.random.normal((2, kv_heads, 4, head_dim)) * 0.3).astype(mx.float16)
    brot_tree.update_and_fetch(k_tree2, v_tree2)
    compact_tree_kv_and_conv([brot_tree, {}], [{}], path_rows=[0, 1, 2, 3], tree_width=4)
    mx.eval(brot_tree.left_padding)
    assert brot_tree.left_padding.tolist() == [0, 0]

