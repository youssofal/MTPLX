"""GPU Metal-compile and numeric regression tests for MLX's < 8-element constant address-space rule.

In MLX, ``mx.fast.metal_kernel`` binds any input array with fewer than 8 elements in Metal's
``constant`` address space rather than ``device``. Any kernel that assigns, casts, or passes such
an input to a ``const device T*`` fails with ``Unable to build metal library from source``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

if not mx.metal.is_available():  # pragma: no cover - CPU-only machines
    pytest.skip("Metal GPU required for metal_kernel compile regression tests", allow_module_level=True)

from mtplx.kernels import (  # noqa: E402
    qsa_nax_half2,
    qsa_nax_split_verify,
    qsa_prefill_flash,
    qsa_verify_select,
    sdpa_gqa_packed_quant,
    v3_gqa_paged_attend,
)
from mtplx.models.inkling.dflash2 import kernels as dflash2_kernels  # noqa: E402
from mtplx.models.inkling.fast import prompt_loop_nax  # noqa: E402


def test_dflash2_tree_builder_b1_and_tiny_inputs_compile_and_run():
    """B=1 params_f (6 elems), absent copy_ids (1 elem), K=4 scores0 (4 elems), and short calib (<8)."""
    cands = mx.array([[10, 11, 12, 13]], dtype=mx.int32)
    scores0 = mx.array([2.5, 1.0, 0.25, -0.5], dtype=mx.float32)
    scores_edges = mx.zeros((1, 4, 4), dtype=mx.float32)

    out = dflash2_kernels.build_best_first_tree_gpu(
        cands,
        scores0,
        scores_edges,
        anchor_id=7,
        max_width=4,
        max_children=3,
        temperature=0.0,
        copy_ids=None,
        calib_intercepts=[-0.1, -0.2, -0.3],
    )
    assert out is not None
    mx.eval(out["tokens"], out["parents"], out["depths"], out["meta"])
    toks = out["tokens"].tolist()
    pars = out["parents"].tolist()
    assert toks[0] == 7
    assert pars[0] == -1
    assert toks[1:4] == [10, 11, 12]
    assert pars[1:4] == [0, 0, 0]


def test_dflash2_selector_edge_scores_tiny_candidates_matches_ref():
    """M=1, K=4 makes cands and unary 4-element arrays (< 8 -> constant address space)."""
    ks = mx.random.split(mx.random.key(755), 4)
    cands = mx.array([[2, 5, 9, 12]], dtype=mx.int32)
    unary = mx.random.normal((1, 4), key=ks[0]).astype(mx.float32)
    h_proj = mx.random.normal((1, 32), key=ks[1]).astype(mx.bfloat16)
    pred_cb = mx.random.normal((16, 32), key=ks[2]).astype(mx.bfloat16)
    succ_cb = mx.random.normal((16, 32), key=ks[3]).astype(mx.bfloat16)

    got_s0, got_se = dflash2_kernels.selector_edge_scores(
        cands, unary, h_proj, pred_cb, succ_cb, anchor_id=1
    )
    ref_s0, ref_se = dflash2_kernels.selector_edge_scores_ref(
        cands, unary, h_proj, pred_cb, succ_cb, anchor_id=1
    )
    mx.eval(got_s0, got_se, ref_s0, ref_se)
    assert got_s0.shape == ref_s0.shape == (4,)
    assert got_se.shape == ref_se.shape == (0, 4, 4)
    assert float(mx.max(mx.abs(got_s0 - ref_s0)).item()) <= 1e-3


def test_prompt_loop_nax_down_short_tail_chunks_match_reference():
    """1-3 token tail chunks make inv shape (rows, 2) or (1, 6) (< 8 elements -> constant space)."""
    ok, _why = prompt_loop_nax.available()
    if not ok:
        pytest.skip("requires Apple M5+ NAX tensor units")

    for rows in (1, 2, 3):
        ks = mx.random.split(mx.random.key(100 + rows), 4)
        x = mx.random.normal((rows, 1, 256), key=ks[0]).astype(mx.float32)
        msg = mx.random.normal((rows, 1, 256), key=ks[1]).astype(mx.float32)
        inv = (mx.random.uniform(0.2, 1.5, shape=(rows, 2), key=ks[2])).astype(mx.float32)
        dw = (mx.random.normal((64, 512), key=ks[3]) * 0.1).astype(mx.bfloat16)

        got = prompt_loop_nax.controller_down_nax(x, 0, msg, 0, inv, dw)
        mixed = mx.concatenate(
            [(x[:, 0, :] * inv[:, 0:1]).astype(mx.bfloat16), (msg[:, 0, :] * inv[:, 1:2]).astype(mx.bfloat16)],
            axis=-1,
        )
        ref = (mixed.astype(mx.float32) @ dw.astype(mx.float32).T).astype(mx.bfloat16)
        mx.eval(got, ref)
        assert got.shape == (rows, 64)
        assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) <= 2e-2

    ks = mx.random.split(mx.random.key(201), 6)
    x3 = mx.random.normal((1, 3, 256), key=ks[0]).astype(mx.float32)
    m3 = mx.random.normal((1, 3, 256), key=ks[1]).astype(mx.float32)
    inv3 = mx.random.uniform(0.2, 1.5, shape=(1, 6), key=ks[2]).astype(mx.float32)
    dws = [(mx.random.normal((64, 512), key=ks[3 + i]) * 0.1).astype(mx.bfloat16) for i in range(3)]
    got3 = prompt_loop_nax.controller_down_nax_3(x3, m3, inv3, dws)
    mx.eval(*got3)
    for c in range(3):
        mixed = mx.concatenate(
            [
                (x3[:, c, :] * inv3[:, 2 * c : 2 * c + 1]).astype(mx.bfloat16),
                (m3[:, c, :] * inv3[:, 2 * c + 1 : 2 * c + 2]).astype(mx.bfloat16),
            ],
            axis=-1,
        )
        ref = (mixed.astype(mx.float32) @ dws[c].astype(mx.float32).T).astype(mx.bfloat16)
        mx.eval(ref)
        assert got3[c].shape == (1, 64)
        assert float(mx.max(mx.abs(got3[c].astype(mx.float32) - ref.astype(mx.float32))).item()) <= 2e-2


def test_qsa_verify_select_short_context_under_8_elements():
    """S=1 with nb < 8 binds part, masked, and raw in constant address space."""
    part = mx.array([[0, 2, 1, 3]], dtype=mx.uint32)
    ratio = 64
    topk = 2
    pos_start = 200  # visible = 201 // 64 = 3; top-2 in part are blocks 1 and 3 (3 >= visible)

    m_direct = qsa_verify_select.dense_mask(part, pos_start, ratio=ratio, topk=topk)
    m_chunked = qsa_verify_select.dense_mask_chunked(part, pos_start, ratio=ratio, topk=topk)
    mx.eval(m_direct, m_chunked)
    assert m_direct.shape == m_chunked.shape == (1, 1, 1, 4 * ratio)
    assert bool(mx.array_equal(m_direct, m_chunked).item())
    # Block 1 [64..127] selected, tail [192..200] causal; blocks 0 and 2 unselected, >200 non-causal.
    mask_np = np.array(m_direct[0, 0, 0])
    assert not bool(mask_np[:64].any())
    assert bool(mask_np[64:128].all())
    assert not bool(mask_np[128:192].any())
    assert bool(mask_np[192:201].all())
    assert not bool(mask_np[201:].any())

    scores = mx.array([[1.0, 5.5, 2.0, 4.25]], dtype=mx.float32)
    top_idx = qsa_verify_select.radix_block_topk(scores, topk=2)
    mx.eval(top_idx)
    assert top_idx.tolist() == [[1, 3]]

    raw = mx.array([[[[1.0], [-2.0], [3.0], [4.0]]]], dtype=mx.float32)  # (1, 1, 4, 1) -> 4 elems
    div = mx.array([2.0], dtype=mx.float32)
    blk_scores = qsa_verify_select.block_scores(raw, 63, div, ratio=ratio, topk=2)
    mx.eval(blk_scores)
    # ReLU sum = 1 + 0 + 3 + 4 = 8.0, divided by 2.0 -> 4.0 (block 0 tie offset = 0).
    assert abs(float(blk_scores[0, 0].item()) - 4.0) < 1e-5


@pytest.mark.parametrize("bits", [8, 4])
def test_sdpa_gqa_packed_quant_small_scale_buffers(bits):
    """HKV=1, capacity=4 makes k_scale and v_scale 4-element arrays (< 8 -> constant space)."""
    ks = mx.random.split(mx.random.key(300 + bits), 5)
    d = 64
    cap = 4
    q = mx.random.normal((1, 2, 1, d), key=ks[0]).astype(mx.bfloat16)
    k_scale = mx.random.uniform(0.05, 0.2, shape=(1, 1, cap, 1), key=ks[1]).astype(mx.float32)
    v_scale = mx.random.uniform(0.05, 0.2, shape=(1, 1, cap, 1), key=ks[2]).astype(mx.float32)
    if bits == 8:
        k_q = mx.random.randint(-64, 64, shape=(1, 1, cap, d), key=ks[3]).astype(mx.int8)
        v_q = mx.random.randint(-64, 64, shape=(1, 1, cap, d), key=ks[4]).astype(mx.int8)
        k_f = k_q.astype(mx.float32) * k_scale
        v_f = v_q.astype(mx.float32) * v_scale
    else:
        k_int = mx.random.randint(-7, 8, shape=(1, 1, cap, d), key=ks[3]).astype(mx.int32)
        v_int = mx.random.randint(-7, 8, shape=(1, 1, cap, d), key=ks[4]).astype(mx.int32)
        k_u = (k_int + 8).astype(mx.uint8)
        v_u = (v_int + 8).astype(mx.uint8)
        k_q = (k_u[..., 0::2] | (k_u[..., 1::2] << 4)).astype(mx.uint8)
        v_q = (v_u[..., 0::2] | (v_u[..., 1::2] << 4)).astype(mx.uint8)
        k_f = k_int.astype(mx.float32) * k_scale
        v_f = v_int.astype(mx.float32) * v_scale

    scale = 1.0 / math.sqrt(d)
    got = sdpa_gqa_packed_quant.sdpa_gqa_packed_tail_quant(
        queries=q, k_q=k_q, k_scale=k_scale, v_q=v_q, v_scale=v_scale, offset=cap, scale=scale, bits=bits
    )
    assert got is not None
    # Reference exact attention
    k_rep = mx.repeat(k_f, 2, axis=1)
    v_rep = mx.repeat(v_f, 2, axis=1)
    logits = (q.astype(mx.float32) @ k_rep.transpose(0, 1, 3, 2)) * scale
    probs = mx.softmax(logits, axis=-1)
    ref = (probs @ v_rep).astype(mx.bfloat16)
    mx.eval(got, ref)
    assert got.shape == ref.shape
    np.testing.assert_allclose(
        np.array(got.astype(mx.float32)),
        np.array(ref.astype(mx.float32)),
        atol=1e-2,
        rtol=1e-2,
    )


def test_v3_gqa_paged_attend_split_merge_tiny_part_ml():
    """B=1, Hq=1, W=1, split_kv=2 yields a 4-element part_ml (< 8 -> constant space)."""
    ks = mx.random.split(mx.random.key(404), 3)
    q = mx.random.normal((1, 1, 1, 64), key=ks[0]).astype(mx.bfloat16)
    k = mx.random.normal((1, 1, 64, 64), key=ks[1]).astype(mx.bfloat16)
    v = mx.random.normal((1, 1, 64, 64), key=ks[2]).astype(mx.bfloat16)
    k_p, v_p, pt, cl = v3_gqa_paged_attend.contiguous_as_paged(k, v, 64)

    got = v3_gqa_paged_attend.paged_gqa_attention(q, k_p, v_p, pt, cl, split_kv=2)
    ref = v3_gqa_paged_attend.reference_paged_gqa_attention(q, k_p, v_p, pt, cl)
    mx.eval(got, ref)
    assert got.shape == ref.shape == (1, 1, 1, 64)
    assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) <= 2e-2


def test_qsa_split_merge_kernels_tiny_ml_buffers():
    """Merge kernels in qsa_nax_half2, qsa_nax_split_verify, and qsa_prefill_flash accept 4-element ml."""
    d = 256
    o_part = mx.concatenate([mx.ones((1, 1, d), mx.float32), mx.full((1, 1, d), 3.0, mx.float32)], axis=1)
    # Two splits with equal max (m=0.0) and equal sums (l=1.0) -> weighted average = 2.0.
    ml_part = mx.array([[[0.0, 1.0], [0.0, 1.0]]], dtype=mx.float32)  # 4 elements (< 8)

    # 1. qsa_nax_half2 merge
    out_h2 = qsa_nax_half2._run_merge(
        o_part, ml_part, batch=1, q_heads=1, rows=1, head_dim=d, n_splits=2, out_dtype=mx.bfloat16
    )
    # 2. qsa_nax_split_verify plain merge
    (out_sv,) = qsa_nax_split_verify._merge_plain_kernel()(
        inputs=[o_part, ml_part],
        template=[("OUT_T", mx.bfloat16), ("NSPLIT", 2)],
        grid=(d, 1, 1),
        threadgroup=(d, 1, 1),
        output_shapes=[(1, 1, 1, d)],
        output_dtypes=[mx.bfloat16],
    )
    # 3. qsa_nax_split_verify gated merge
    gate = mx.zeros((1, 1, 1, d), dtype=mx.bfloat16)  # sigmoid(0) = 0.5 -> expected 1.0
    (out_svg,) = qsa_nax_split_verify._merge_gated_kernel(False)(
        inputs=[o_part, ml_part, gate],
        template=[("T", mx.bfloat16), ("NSPLIT", 2), ("HQ", 1), ("ROWS", 1)],
        grid=(d, 1, 1),
        threadgroup=(d, 1, 1),
        output_shapes=[(1, 1, d)],
        output_dtypes=[mx.bfloat16],
    )
    # 4. qsa_prefill_flash split-K merge
    (out_pf,) = qsa_prefill_flash._splitk_merge_kernel()(
        inputs=[o_part, ml_part],
        template=[("OUT_T", mx.bfloat16), ("NSPLIT", 2)],
        grid=(d, 1, 1),
        threadgroup=(d, 1, 1),
        output_shapes=[(1, 1, 1, d)],
        output_dtypes=[mx.bfloat16],
    )
    mx.eval(out_h2, out_sv, out_svg, out_pf)
    assert float(mx.max(mx.abs(out_h2.astype(mx.float32) - 2.0)).item()) < 1e-2
    assert float(mx.max(mx.abs(out_sv.astype(mx.float32) - 2.0)).item()) < 1e-2
    assert float(mx.max(mx.abs(out_svg.astype(mx.float32) - 1.0)).item()) < 1e-2
    assert float(mx.max(mx.abs(out_pf.astype(mx.float32) - 2.0)).item()) < 1e-2
