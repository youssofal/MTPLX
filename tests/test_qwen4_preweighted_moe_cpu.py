"""CPU-only contract and numeric-equivalence tests for Flash-Next pre-down NAX
SwiGLU routing weight fusion and prefill/FP16 audit fixes.

Every test executes strictly on ``mx.cpu`` (zero Metal dispatches, zero GPU
loads) so it runs safely while the GPU is locked.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.switch_layers import QuantizedSwitchLinear

from mtplx import moe_sorted_gather as msg
from mtplx import nax_detect
from mtplx.attention_context import attention_phase
from mtplx.kernels import gdn_gated_norm
from mtplx.kernels import moe_sorted_gather_nax as nax_gather
from mtplx.kernels import prefill_moe_tiles
from mtplx.kernels import qwen4_moe_prefill_combine as prefill_combine
from mtplx.models import qwen4_exp


@pytest.fixture(autouse=True)
def _force_cpu_stream():
    """Guarantee zero GPU dispatches across this entire test module and never
    leak stubbed-header Metal kernel caches into subsequent GPU tests."""
    with mx.stream(mx.cpu):
        try:
            yield
        finally:
            for fn in (
                prefill_moe_tiles._kernel,
                prefill_moe_tiles._simd_kernel,
                nax_gather._kernel,
            ):
                clear = getattr(fn, "cache_clear", None)
                if callable(clear):
                    clear()


def _build_moe_block(
    *,
    hidden: int = 128,
    inter: int = 64,
    experts: int = 16,
    top_k: int = 4,
    bits: int = 4,
    group_size: int = 32,
    dtype: mx.Dtype = mx.bfloat16,
    down_bias: bool = False,
    seed: int = 7,
) -> qwen4_exp.SparseMoeBlock:
    args = SimpleNamespace(
        hidden_size=hidden,
        moe_intermediate_size=inter,
        shared_expert_intermediate_size=inter,
        norm_topk_prob=True,
        num_experts=experts,
        num_experts_per_tok=top_k,
    )
    block = qwen4_exp.SparseMoeBlock(args)
    mx.random.seed(seed)
    gu = (mx.random.normal((experts, 2 * inter, hidden)) * 0.05).astype(dtype)
    gu_w, gu_s, gu_b = mx.quantize(gu, group_size=group_size, bits=bits)
    down = QuantizedSwitchLinear(
        inter, hidden, experts, bias=down_bias, group_size=group_size, bits=bits
    )
    dn = (mx.random.normal((experts, hidden, inter)) * 0.05).astype(dtype)
    down.weight, down.scales, down.biases = mx.quantize(
        dn, group_size=group_size, bits=bits
    )
    block.switch_mlp = qwen4_exp._FusedGateUpSwitchGLU(
        down, gu_w, gu_s, gu_b, group_size, bits, "affine"
    )
    block.set_dtype(dtype)
    mx.eval(block.parameters())
    return block


# ---------------------------------------------------------------------------
# 1. sort_rows_weighted and swiglu_rows(..., row_weights=...)
# ---------------------------------------------------------------------------


def test_sort_rows_weighted_aligns_scores_and_matches_sort_rows():
    mx.random.seed(11)
    x = mx.random.normal((2, 17, 64)).astype(mx.bfloat16)
    inds = mx.random.randint(0, 12, (2, 17, 4)).astype(mx.uint32)
    scores = mx.softmax(mx.random.normal((2, 17, 4)), axis=-1).astype(mx.bfloat16)

    tok0, rm0, idx0, inv0 = msg.sort_rows(x, inds)
    tok1, rm1, idx1, inv1, sorted_scores = msg.sort_rows_weighted(x, inds, scores)
    mx.eval(tok0, rm0, idx0, inv0, tok1, rm1, idx1, inv1, sorted_scores)

    assert np.array_equal(np.array(tok0.view(mx.uint16)), np.array(tok1.view(mx.uint16)))
    assert np.array_equal(np.array(rm0), np.array(rm1))
    assert np.array_equal(np.array(idx0), np.array(idx1))
    assert np.array_equal(np.array(inv0), np.array(inv1))

    # Unsorting sorted_scores via inv_order recovers scores.flatten() bit-for-bit.
    unsorted = sorted_scores[inv1]
    mx.eval(unsorted)
    assert np.array_equal(
        np.array(unsorted.view(mx.uint16)),
        np.array(scores.flatten().view(mx.uint16)),
    )


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("wt_dtype", ["same", mx.float32])
def test_swiglu_rows_weighted_dispatch_and_cpu_fallback(monkeypatch, dtype, wt_dtype):
    mx.random.seed(21)
    experts, hidden, inter, rows_tok, top_k = 8, 128, 64, 16, 4
    w = (mx.random.normal((experts, 2 * inter, hidden)) * 0.05).astype(dtype)
    wq, sc, bi = mx.quantize(w, group_size=32, bits=4)
    x = (mx.random.normal((1, rows_tok, hidden)) * 0.5).astype(dtype)
    inds = mx.random.randint(0, experts, (1, rows_tok, top_k)).astype(mx.uint32)
    wdt = dtype if wt_dtype == "same" else wt_dtype
    scores = mx.softmax(mx.random.normal((1, rows_tok, top_k)), axis=-1).astype(wdt)

    tok, row_map, idx, _inv, sorted_scores = msg.sort_rows_weighted(x, inds, scores)

    # 1) When NAX kernel declines, CPU fallback applies exact row_weights rounding.
    monkeypatch.setattr(nax_gather, "applies", lambda *a, **kw: False)
    got = msg.swiglu_rows(
        tok, row_map, wq, sc, bi, idx,
        group_size=32, bits=4, mode="affine", row_weights=sorted_scores,
    )
    base = msg.swiglu_rows(
        tok, row_map, wq, sc, bi, idx,
        group_size=32, bits=4, mode="affine", row_weights=None,
    )
    rw = sorted_scores.reshape(-1, 1, 1)
    want = (base.astype(mx.float32) * rw).astype(dtype) if wdt == mx.float32 else base * rw
    mx.eval(got, want)
    assert got.dtype == dtype and got.shape == (rows_tok * top_k, 1, inter)
    assert np.array_equal(np.array(got.view(mx.uint16)), np.array(want.view(mx.uint16)))

    # 2) When NAX kernel applies, swiglu_rows forwards row_weights straight to gather_rows_qmm.
    captured = {}

    def fake_applies(*args, **kwargs):
        captured["applies_rw"] = kwargs.get("row_weights")
        return True

    def fake_gather(*args, **kwargs):
        captured["gather_swiglu"] = kwargs.get("swiglu")
        captured["gather_rw"] = kwargs.get("row_weights")
        return want

    monkeypatch.setattr(nax_gather, "applies", fake_applies)
    monkeypatch.setattr(nax_gather, "gather_rows_qmm", fake_gather)
    routed = msg.swiglu_rows(
        tok, row_map, wq, sc, bi, idx,
        group_size=32, bits=4, mode="affine", row_weights=sorted_scores,
    )
    assert routed is want
    assert captured["applies_rw"] is sorted_scores
    assert captured["gather_swiglu"] is True
    assert captured["gather_rw"] is sorted_scores


# ---------------------------------------------------------------------------
# 2. Flash-Next _preweighted_moe_applies gating and SparseMoeBlock wiring
# ---------------------------------------------------------------------------


def test_preweighted_moe_gates_and_rollback_switch(monkeypatch):
    block = _build_moe_block(hidden=128, inter=64, experts=16, top_k=4, dtype=mx.bfloat16)
    monkeypatch.delenv("MTPLX_QWEN4_PREWEIGHTED_MOE", raising=False)
    monkeypatch.delenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", raising=False)
    monkeypatch.setattr(nax_detect, "nax_hardware_available", lambda: True)
    monkeypatch.setattr(nax_gather, "_mlx_headers", lambda: "// stub")
    monkeypatch.setattr(nax_gather, "min_rows", lambda version=None: 128)

    x = mx.zeros((1, 32, 128), dtype=mx.bfloat16)
    inds = mx.zeros((1, 32, 4), dtype=mx.uint32)
    scores = mx.full((1, 32, 4), 0.25, dtype=mx.bfloat16)

    assert qwen4_exp._preweighted_moe_applies(block, x, inds, scores) is True

    # Rollback switch MTPLX_QWEN4_PREWEIGHTED_MOE=0 disables cleanly.
    for off in ("0", "false", "no", "off"):
        monkeypatch.setenv("MTPLX_QWEN4_PREWEIGHTED_MOE", off)
        assert qwen4_exp._preweighted_moe_enabled() is False
        assert qwen4_exp._preweighted_moe_applies(block, x, inds, scores) is False
    monkeypatch.delenv("MTPLX_QWEN4_PREWEIGHTED_MOE", raising=False)

    # M1-M4 rehearsal disables cleanly.
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    assert qwen4_exp._preweighted_moe_applies(block, x, inds, scores) is False
    monkeypatch.delenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", raising=False)

    # Below min_rows() disables cleanly (no extra multiply on short chunks).
    assert qwen4_exp._preweighted_moe_applies(
        block, x[:, :16], inds[:, :16], scores[:, :16]
    ) is False

    # Non-zero down_proj bias disables cleanly (linear map no longer commutes).
    biased = _build_moe_block(hidden=128, inter=64, experts=16, top_k=4, down_bias=True)
    assert qwen4_exp._preweighted_moe_applies(biased, x, inds, scores) is False

    # Float32 input disables cleanly.
    assert qwen4_exp._preweighted_moe_applies(
        block, x.astype(mx.float32), inds, scores
    ) is False


def test_sparse_moe_prefill_call_wires_scores_none_and_rollback(monkeypatch):
    block = _build_moe_block(hidden=128, inter=64, experts=16, top_k=4, dtype=mx.bfloat16)
    mx.random.seed(33)
    x = (mx.random.normal((1, 40, 128)) * 0.5).astype(mx.bfloat16)

    monkeypatch.delenv("MTPLX_QWEN4_PREWEIGHTED_MOE", raising=False)
    monkeypatch.delenv("MTPLX_QWEN4_MOE_PREFILL_COMBINE", raising=False)
    monkeypatch.delenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", raising=False)
    monkeypatch.setattr(nax_detect, "nax_hardware_available", lambda: True)
    monkeypatch.setattr(nax_gather, "_mlx_headers", lambda: "// stub")
    monkeypatch.setattr(nax_gather, "min_rows", lambda version=None: 128)
    # Keep swiglu_rows and prefill_moe_tiles on CPU fallback while testing the full block wiring.
    monkeypatch.setattr(nax_gather, "applies", lambda *a, **kw: False)
    monkeypatch.setattr(prefill_moe_tiles, "_kernel", lambda: None)

    seen_combine_scores: list[object] = []
    seen_sorted_scores: list[object] = []

    real_combine = prefill_combine.moe_prefill_combine
    real_sorted = block.switch_mlp.sorted_experts

    def spy_combine(y_sorted, inv_order, scores, shared):
        seen_combine_scores.append(scores)
        return real_combine(y_sorted, inv_order, scores, shared)

    def spy_sorted(x_in, inds_in, *, scores=None):
        seen_sorted_scores.append(scores)
        return real_sorted(x_in, inds_in, scores=scores)

    monkeypatch.setattr(prefill_combine, "moe_prefill_combine", spy_combine)
    monkeypatch.setattr(block.switch_mlp, "sorted_experts", spy_sorted)

    # Default ON: sorted_experts gets scores, moe_prefill_combine gets scores=None.
    with attention_phase("prefill"):
        pre_out = block(x)
        mx.eval(pre_out)
    assert seen_sorted_scores[-1] is not None
    assert seen_combine_scores[-1] is None

    # Rollback MTPLX_QWEN4_PREWEIGHTED_MOE=0: sorted_experts gets None, combine gets scores.
    monkeypatch.setenv("MTPLX_QWEN4_PREWEIGHTED_MOE", "0")
    with attention_phase("prefill"):
        post_out = block(x)
        mx.eval(post_out)
    assert seen_sorted_scores[-1] is None
    assert seen_combine_scores[-1] is not None

    assert pre_out.shape == post_out.shape == x.shape
    diff = mx.abs(pre_out.astype(mx.float32) - post_out.astype(mx.float32))
    scale = mx.maximum(mx.abs(post_out.astype(mx.float32)), 1.0)
    assert float(mx.max(diff / scale).item()) < 2e-2


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("act_scale,logit_scale", [(0.05, 0.5), (0.5, 2.0), (12.0, 5.0)])
def test_preweighted_vs_postweighted_numerical_equivalence_and_no_overflow(
    monkeypatch, dtype, act_scale, logit_scale
):
    """Verify (SwiGLU(x) * w) @ W_down matches (SwiGLU(x) @ W_down) * w in BF16
    and FP16 across small, normal, and large activations, with zero NaN/Inf."""
    block = _build_moe_block(
        hidden=128, inter=64, experts=16, top_k=10, dtype=dtype, seed=41
    )
    mx.random.seed(42)
    x = (mx.random.normal((1, 48, 128)) * act_scale).astype(dtype)
    block.gate.weight = (mx.random.normal(block.gate.weight.shape) * logit_scale).astype(dtype)

    monkeypatch.delenv("MTPLX_QWEN4_MOE_PREFILL_COMBINE", raising=False)
    monkeypatch.delenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", raising=False)
    monkeypatch.setattr(nax_detect, "nax_hardware_available", lambda: True)
    monkeypatch.setattr(nax_gather, "_mlx_headers", lambda: "// stub")
    monkeypatch.setattr(nax_gather, "min_rows", lambda version=None: 128)
    monkeypatch.setattr(nax_gather, "applies", lambda *a, **kw: False)
    monkeypatch.setattr(prefill_moe_tiles, "_kernel", lambda: None)

    monkeypatch.delenv("MTPLX_QWEN4_PREWEIGHTED_MOE", raising=False)
    with attention_phase("prefill"):
        pre_out = block(x)
    monkeypatch.setenv("MTPLX_QWEN4_PREWEIGHTED_MOE", "0")
    with attention_phase("prefill"):
        post_out = block(x)
    mx.eval(pre_out, post_out)

    pre_np = np.array(pre_out.astype(mx.float32))
    post_np = np.array(post_out.astype(mx.float32))
    assert np.isfinite(pre_np).all(), f"non-finite pre-weighted output in {dtype}"
    assert np.isfinite(post_np).all()

    row_max = np.maximum(np.abs(post_np).max(axis=-1, keepdims=True), 1e-3)
    rel_err = np.abs(pre_np - post_np) / row_max
    # Class C rounding bound: median near zero, p99 and max within 16-bit rounding.
    assert float(np.median(rel_err)) < (2e-3 if dtype == mx.bfloat16 else 5e-4)
    assert float(np.percentile(rel_err, 99)) < (1.5e-2 if dtype == mx.bfloat16 else 3e-3)
    assert float(np.max(rel_err)) < (5e-2 if dtype == mx.bfloat16 else 1e-2)


# ---------------------------------------------------------------------------
# 3. Flash-Next / Qwen 3.8 prefill audit fixes (FP16 gate, _linear, switch_linear)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_gdn_gated_norm_fused_applies_unlocks_fp16(monkeypatch, dtype):
    monkeypatch.delenv("MTPLX_QWEN4_GDN_GATED_NORM", raising=False)
    monkeypatch.setattr(gdn_gated_norm, "enabled", lambda: True)
    monkeypatch.setattr(gdn_gated_norm.mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(gdn_gated_norm.mx, "default_device", lambda: gdn_gated_norm.mx.gpu)

    hidden = mx.zeros((1, 64, 48, 128), dtype=dtype)
    x_norm = mx.zeros((1, 64, 48, 128), dtype=dtype)
    gate = mx.zeros((1, 64, 48, 128), dtype=dtype)
    other = mx.float16 if dtype == mx.bfloat16 else mx.bfloat16

    with attention_phase("prefill"):
        assert qwen4_exp._gdn_gated_norm_fused_applies(hidden, x_norm, gate) is True
        # Mismatched gate dtype fails closed so output dtype cannot drift.
        assert qwen4_exp._gdn_gated_norm_fused_applies(
            hidden, x_norm, mx.zeros((1, 64, 48, 128), dtype=other)
        ) is False


def test_unfused_gdn_and_attention_projections_use_prefill_linear_helper(monkeypatch):
    import inspect

    gdn_src = inspect.getsource(qwen4_exp.GatedDeltaNet.__call__)
    assert "self._call_single_pre_o_proj(x, cache)" in inspect.getsource(
        qwen4_exp.Attention.__call__
    )
    attn_src = inspect.getsource(qwen4_exp.Attention._call_single_pre_o_proj)
    assert "_linear(self.in_proj_qkv, inputs)" in gdn_src
    assert "_linear(self.in_proj_z, inputs)" in gdn_src
    assert "_linear(self.q_proj, x)" in attn_src
    assert "_linear(self.k_proj, x)" in attn_src
    assert "_linear(self.v_proj, x)" in attn_src


def test_switch_glu_rows_guards_down_proj_via_switch_linear():
    import inspect

    src = inspect.getsource(msg.switch_glu_rows)
    assert "_rows_route_sorted(module, x, indices)" in src
    routed_src = inspect.getsource(msg._rows_route_sorted)
    assert "switch_linear(module.down_proj, h, idx, sorted_indices=True)" in routed_src
