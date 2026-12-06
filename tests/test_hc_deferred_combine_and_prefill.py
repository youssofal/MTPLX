"""Synthetic Class-A parity & contract tests for:
1. Deferred HC residual combine + grouped RMSNorm (``bind_deferred_combine_hc_norm``)
   across 35B (``hidden=2048``) and Flash-Next (``hidden=2560``), BF16 & FP16,
   ``rows=1, 4, 8, 16``, multi-layer deferral, PLE boundary flush, block-drafter
   tap layers ``[7, 15, 23, 31, 39]``, ``mx.compile`` replay, and M1 TG <= 704.
2. 2-closure PLE prefill (``MTPLX_PLE_TWO_CLOSURE_PREFILL``) across odd/even
   ``S=1, 7, 64, 513, 2048``, inline residual add, warm conv state, and capture.
3. Paired-query ``PAIR=1`` QSA prefill (``MTPLX_QSA_PAIRED_PREFILL``) across
   NAX M5+ and non-NAX ``GEMVKernel`` fallback for odd/even ``S=1, 7, 64, 513, 2048``.
4. ``moe_persistent_m27`` M5 safety gate invariants (zero GPU model loads).
"""

from __future__ import annotations

import mlx.core as mx
import mlx.utils
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.attention_context import attention_phase
from mtplx.kernels import launch_cuts
from mtplx.kernels import moe_persistent_m27 as m27
from mtplx.kernels import qsa_nax_half2 as qh2
from mtplx.kernels import qsa_rows_attend
from mtplx.kernels import qwen4_m4_stage3 as stage3_k
from mtplx.models import qwen4_exp


def _bits_equal(a: mx.array, b: mx.array) -> bool:
    assert a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape)
    return bool(launch_cuts.bits_equal(a, b))


def _unfused_combine_hc_norm(
    branch: mx.array,
    hyper: mx.array,
    inject: mx.array,
    gamma: mx.array,
    *,
    hc_count: int,
    hidden: int,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> tuple[mx.array, mx.array]:
    lead = hyper.shape[:-1]
    grouped_h = hyper.reshape(*lead, hc_count, hidden)
    prod = branch.reshape(*lead, 1, hidden) * inject.reshape(*lead, hc_count, 1)
    updated = (grouped_h + prod).reshape(*hyper.shape)
    norm = mx.fast.rms_norm(updated.reshape(*lead, hc_count, hidden), None, eps).reshape(
        *hyper.shape
    )
    if weight_offset != 0.0:
        w = (gamma.astype(mx.float32) + float(weight_offset)).astype(hyper.dtype)
        normed = (norm.astype(mx.float32) * (gamma.astype(mx.float32) + float(weight_offset))).astype(
            hyper.dtype
        )
        _ = w
    else:
        normed = norm * gamma
    return updated, normed


# ---------------------------------------------------------------------------
# 1. bind_deferred_combine_hc_norm: Class A bit-exactness & M1 TG <= 704
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("hidden", [2048, 2560, 5120])
@pytest.mark.parametrize("rows", [1, 4, 8, 16])
def test_deferred_combine_hc_norm_bit_exact_35b_and_flash_next(
    dtype: mx.Dtype, hidden: int, rows: int
) -> None:
    """Fused combine + grouped RMSNorm matches stock unfused bit-for-bit."""
    hc = 4
    k0, k1, k2, k3 = mx.random.split(mx.random.key(1000 + hidden + rows), 4)
    branch = (mx.random.normal((1, rows, hidden), key=k0) * 0.5).astype(dtype)
    hyper = (mx.random.normal((1, rows, hc * hidden), key=k1) * 0.5).astype(dtype)
    inject = (mx.random.normal((1, rows, hc), key=k2) * 0.5 + 1.0).astype(dtype)
    gamma = (mx.random.normal((hc * hidden,), key=k3) * 0.25 + 1.0).astype(dtype)
    mx.eval(branch, hyper, inject, gamma)

    fn = stage3_k.cached_deferred_combine_hc_norm(hidden, hc, eps=1e-6)
    got_h, got_n = fn(branch, hyper, inject, gamma)
    ref_h, ref_n = _unfused_combine_hc_norm(
        branch, hyper, inject, gamma, hc_count=hc, hidden=hidden, eps=1e-6
    )
    mx.eval(got_h, got_n, ref_h, ref_n)

    assert _bits_equal(got_h, ref_h), f"updated_hyper drift h={hidden} r={rows} dt={dtype}"
    assert _bits_equal(got_n, ref_n), f"normed drift h={hidden} r={rows} dt={dtype}"


def test_deferred_combine_eps_and_weight_offset_isolation_and_empty_rows() -> None:
    """Distinct eps/weight_offset compile distinct Metal kernels with exact outputs."""
    dtype = mx.bfloat16
    hc, hidden, rows = 4, 128, 4
    k0, k1, k2, k3 = mx.random.split(mx.random.key(77), 4)
    branch = (mx.random.normal((1, rows, hidden), key=k0) * 0.01).astype(dtype)
    hyper = (mx.random.normal((1, rows, hc * hidden), key=k1) * 0.01).astype(dtype)
    inject = (mx.random.normal((1, rows, hc), key=k2) * 0.5).astype(dtype)
    gamma = (mx.random.normal((hc * hidden,), key=k3) * 0.2).astype(dtype)
    mx.eval(branch, hyper, inject, gamma)

    fn_a = stage3_k.cached_deferred_combine_hc_norm(hidden, hc, eps=1e-6, weight_offset=0.0)
    fn_b = stage3_k.cached_deferred_combine_hc_norm(hidden, hc, eps=1e-1, weight_offset=1.0)
    ha, na = fn_a(branch, hyper, inject, gamma)
    hb, nb = fn_b(branch, hyper, inject, gamma)
    ref_ha, ref_na = _unfused_combine_hc_norm(
        branch, hyper, inject, gamma, hc_count=hc, hidden=hidden, eps=1e-6, weight_offset=0.0
    )
    ref_hb, ref_nb = _unfused_combine_hc_norm(
        branch, hyper, inject, gamma, hc_count=hc, hidden=hidden, eps=1e-1, weight_offset=1.0
    )
    mx.eval(ha, na, hb, nb, ref_ha, ref_na, ref_hb, ref_nb)

    assert _bits_equal(ha, ref_ha) and _bits_equal(na, ref_na)
    assert _bits_equal(hb, ref_hb) and _bits_equal(nb, ref_nb)
    assert not _bits_equal(na, nb)

    empty_h = mx.zeros((1, 0, hc * hidden), dtype=dtype)
    empty_b = mx.zeros((1, 0, hidden), dtype=dtype)
    empty_i = mx.zeros((1, 0, hc), dtype=dtype)
    eh, en = fn_a(empty_b, empty_h, empty_i, gamma)
    assert tuple(eh.shape) == (1, 0, hc * hidden) and tuple(en.shape) == (1, 0, hc * hidden)


@pytest.mark.parametrize("rows", [1, 4, 8, 16, 64, 513, 2048])
def test_m1_threadgroup_ceiling_enforced(monkeypatch: pytest.MonkeyPatch, rows: int) -> None:
    """Every kernel threadgroup stays strictly <= 704 threads (M1 Apple7 ceiling)."""
    m1_limit = 704
    assert stage3_k.M1_MAX_THREADS == m1_limit
    assert stage3_k.THREADS <= m1_limit
    grid, tg = stage3_k.deferred_combine_hc_norm_launch_geometry(rows=rows, hc_count=4)
    assert tg[0] * tg[1] * tg[2] <= m1_limit
    assert grid[0] == 4 * tg[0] and grid[1] == rows

    # M1 rehearsal flag must still allow deferred_combine_hc_norm cleanly.
    if rows in (1, 4):
        monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
        h = mx.ones((1, rows, 4 * 2048), dtype=mx.float16)
        b = mx.ones((1, rows, 2048), dtype=mx.float16) * 0.25
        inj = mx.ones((1, rows, 4), dtype=mx.float16) * 0.5
        gam = mx.ones((4 * 2048,), dtype=mx.float16)
        assert stage3_k.deferred_combine_supported(h, b, inj, gam, hidden=2048, hc_count=4)
        uh, nm = stage3_k.cached_deferred_combine_hc_norm(2048, 4)(b, h, inj, gam)
        mx.eval(uh, nm)
        assert np.isfinite(np.asarray(nm.astype(mx.float32))).all()


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("hidden,lowrank", [(2048, 256), (2560, 320)])
@pytest.mark.parametrize("rows", [1, 4, 8, 16])
def test_gated_residual_chain_bit_exact_real_dims(
    monkeypatch: pytest.MonkeyPatch,
    dtype: mx.Dtype,
    hidden: int,
    lowrank: int,
    rows: int,
) -> None:
    """Chained GatedResidual calls at exact 35B (2048) & Flash-Next (2560) dims match bit-for-bit."""
    monkeypatch.setenv("MTPLX_QWEN4_HC_VERIFY_READ", "0")
    monkeypatch.setenv("MTPLX_FUSED_HC", "0")
    monkeypatch.setenv("MTPLX_FUSED_HC_V3", "0")

    mx.random.seed(2026 + hidden + rows)
    args = qwen4_exp.TextArgs(
        model_type="qwen4_moe_text" if hidden == 2048 else "qwen4_exp_text",
        hidden_size=hidden,
        hc_count=4,
        hc_lowrank=lowrank,
        num_hidden_layers=2,
        vocab_size=64,
    )
    gr = qwen4_exp.GatedResidual(args, use_combine=True)
    gr.hc_norm.weight = (1.0 + 0.1 * mx.random.normal(gr.hc_norm.weight.shape)).astype(dtype)
    gr.set_dtype(dtype)
    gr.eval()
    mx.eval(gr.parameters())

    hyper = (mx.random.normal((1, rows, 4 * hidden)) * 0.25).astype(dtype)
    branch = (mx.random.normal((1, rows, hidden)) * 0.25).astype(dtype)
    inj = (mx.random.normal((1, rows, 4)) * 0.25 + 1.0).astype(dtype)
    mx.eval(hyper, branch, inj)

    stage3_k.reset_deferred_combine_stats()
    monkeypatch.setenv(stage3_k.DEFERRED_COMBINE_ENV, "1")
    with attention_phase("decode_verify"):
        m_on, h_on, i_on = gr(hyper, pending=(branch, inj))
    mx.eval(m_on, h_on, i_on)
    assert stage3_k.deferred_combine_stats()["hits"] == 1

    stage3_k.reset_deferred_combine_stats()
    monkeypatch.setenv(stage3_k.DEFERRED_COMBINE_ENV, "0")
    with attention_phase("decode_verify"):
        m_off, h_off, i_off = gr(hyper, pending=(branch, inj))
    mx.eval(m_off, h_off, i_off)
    assert stage3_k.deferred_combine_stats()["hits"] == 0
    assert stage3_k.deferred_combine_stats()["skips_disabled"] == 1

    assert _bits_equal(h_on, h_off)
    assert _bits_equal(m_on, m_off)
    assert _bits_equal(i_on, i_off)


# ---------------------------------------------------------------------------
# 2. Multi-layer Qwen4ExpTextModel: deferral, PLE flush, tap layers, compile
# ---------------------------------------------------------------------------


def _make_tiny_text_model(
    dtype: mx.Dtype,
    *,
    num_layers: int = 40,
    hidden_size: int = 64,
    ple_layer_ids: list[int] | None = None,
    seed: int = 42,
) -> qwen4_exp.Qwen4ExpTextModel:
    mx.random.seed(seed)
    layer_types = [
        "indexed_attention" if (i + 1) % 4 == 0 else "linear_attention"
        for i in range(num_layers)
    ]
    args = qwen4_exp.TextArgs(
        model_type="qwen4_text",
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        layer_types=layer_types,
        num_experts=0,
        hc_count=4,
        hc_lowrank=16,
        vocab_size=128,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=32,
        indexer_compress_ratio=4,
        ple_embed_dim=32,
        ple_layer_ids=list(ple_layer_ids) if ple_layer_ids is not None else [2],
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=16,
    )
    model = qwen4_exp.Qwen4ExpTextModel(args)
    for layer in model.layers:
        if getattr(layer, "ple", None) is not None:
            layer.ple.ple_embedding.ngram_embedding.weight = (
                mx.random.normal(layer.ple.ple_embedding.ngram_embedding.weight.shape) * 0.2
            ).astype(dtype)
            layer.ple.conv_weight = (
                mx.random.normal(layer.ple.conv_weight.shape) * 0.2
            ).astype(dtype)
    model.update(
        mlx.utils.tree_map(
            lambda p: p.astype(dtype) if p.dtype == mx.float32 else p,
            model.parameters(),
        )
    )
    model.eval()
    mx.eval(model.parameters())
    return model


def _fresh_cache(model: qwen4_exp.Qwen4ExpTextModel) -> list:
    cache = []
    for layer in model.layers:
        if layer.is_linear:
            size = 4 if getattr(layer, "ple", None) is not None else 2
            cache.append(qwen4_exp.ArraysCache(size=size))
        else:
            cache.append(qwen4_exp.QSACache(layer.self_attn.indexer.ratio))
    return cache


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 4, 8, 16])
def test_40layer_deferred_combine_taps_and_ple_flush_bit_exact(
    monkeypatch: pytest.MonkeyPatch, dtype: mx.Dtype, rows: int
) -> None:
    """40L model preserves exact block-drafter taps [7, 15, 23, 31, 39] and PLE layer-1 flush."""
    monkeypatch.setenv("MTPLX_QWEN4_HC_VERIFY_READ", "0")
    monkeypatch.setenv("MTPLX_FUSED_HC", "0")
    monkeypatch.setenv("MTPLX_FUSED_HC_V3", "0")
    monkeypatch.setenv("MTPLX_COMPILED_GDN", "0")

    model = _make_tiny_text_model(dtype, num_layers=40, hidden_size=64, ple_layer_ids=[2], seed=35)
    ids = mx.random.randint(0, 128, (1, rows), dtype=mx.int32)
    mx.eval(ids)

    tap_layers = [7, 15, 23, 31, 39]
    for reduced in (False, True):
        taps_on = {i: None for i in tap_layers}
        taps_off = {i: None for i in tap_layers}
        if reduced:
            taps_on["_reduced"] = True
            taps_off["_reduced"] = True

        stage3_k.reset_deferred_combine_stats()
        monkeypatch.setenv(stage3_k.DEFERRED_COMBINE_ENV, "1")
        with attention_phase("decode_verify"):
            out_on = model(ids, cache=_fresh_cache(model), taps=taps_on)
            widened_on = model._last_widened
        stats_on = stage3_k.deferred_combine_stats()

        stage3_k.reset_deferred_combine_stats()
        monkeypatch.setenv(stage3_k.DEFERRED_COMBINE_ENV, "0")
        with attention_phase("decode_verify"):
            out_off = model(ids, cache=_fresh_cache(model), taps=taps_off)
            widened_off = model._last_widened
        stats_off = stage3_k.deferred_combine_stats()

        mx.eval(
            out_on,
            out_off,
            widened_on,
            widened_off,
            *(taps_on[i] for i in tap_layers),
            *(taps_off[i] for i in tap_layers),
        )

        # 40 post-mixer combines + 34 cross-layer post-FFN combines (39 - 1 PLE - 4 taps) = 74 hits!
        assert stats_on["hits"] == 74, f"expected 74 fused combines, got {stats_on}"
        assert stats_on["flushes_ple"] == 1
        assert stats_on["flushes_tap"] == 4
        assert stats_on["flushes_final"] == 1
        assert stats_off["hits"] == 0
        assert stats_off["skips_disabled"] == 40

        assert _bits_equal(out_on, out_off)
        assert _bits_equal(widened_on, widened_off)
        for idx in tap_layers:
            assert taps_on[idx] is not None and taps_off[idx] is not None
            assert _bits_equal(taps_on[idx], taps_off[idx]), (
                f"tap layer {idx} mismatch (reduced={reduced}, dt={dtype}, rows={rows})"
            )


@pytest.mark.parametrize("rows", [1, 4])
def test_40layer_no_taps_hits_all_78_and_48layer_hits_all_94(
    monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    """Lossless MTP path (no taps) fuses 78/78 boundaries on 40L and 94/94 on 48L."""
    monkeypatch.setenv("MTPLX_QWEN4_HC_VERIFY_READ", "0")
    monkeypatch.setenv("MTPLX_FUSED_HC", "0")
    monkeypatch.setenv("MTPLX_FUSED_HC_V3", "0")
    monkeypatch.setenv("MTPLX_COMPILED_GDN", "0")

    for num_layers, expected_hits in ((40, 78), (48, 94)):
        model = _make_tiny_text_model(
            mx.bfloat16, num_layers=num_layers, hidden_size=64, ple_layer_ids=[2], seed=num_layers
        )
        ids = mx.random.randint(0, 128, (1, rows), dtype=mx.int32)
        mx.eval(ids)

        stage3_k.reset_deferred_combine_stats()
        monkeypatch.setenv(stage3_k.DEFERRED_COMBINE_ENV, "1")
        with attention_phase("decode_verify"):
            out_on = model(ids, cache=_fresh_cache(model))
        stats_on = stage3_k.deferred_combine_stats()

        monkeypatch.setenv(stage3_k.DEFERRED_COMBINE_ENV, "0")
        with attention_phase("decode_verify"):
            out_off = model(ids, cache=_fresh_cache(model))
        mx.eval(out_on, out_off)

        assert stats_on["hits"] == expected_hits, f"{num_layers}L: {stats_on}"
        assert stats_on["flushes_ple"] == 1
        assert _bits_equal(out_on, out_off)


@pytest.mark.parametrize("rows", [1, 4])
def test_compiled_gdn_decode_runs_deferred_combine_parity(
    monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    """mx.compile GDN decode runs fuse cross-layer combines across run & eager boundaries."""
    monkeypatch.setenv("MTPLX_QWEN4_HC_VERIFY_READ", "0")
    monkeypatch.setenv("MTPLX_FUSED_HC", "0")
    monkeypatch.setenv("MTPLX_FUSED_HC_V3", "0")
    monkeypatch.setenv("MTPLX_COMPILED_GDN", "1")

    model = _make_tiny_text_model(mx.bfloat16, num_layers=8, hidden_size=64, ple_layer_ids=[2], seed=99)
    prompt = mx.random.randint(0, 128, (1, 5), dtype=mx.int32)
    step_ids = mx.random.randint(0, 128, (1, rows), dtype=mx.int32)
    mx.eval(prompt, step_ids)

    # Seed two identical caches via identical prefill.
    monkeypatch.setenv(stage3_k.DEFERRED_COMBINE_ENV, "0")
    c_on = _fresh_cache(model)
    c_off = _fresh_cache(model)
    with attention_phase("prefill"):
        p_on = model(prompt, cache=c_on)
        p_off = model(prompt, cache=c_off)
    mx.eval(p_on, p_off)

    stage3_k.reset_deferred_combine_stats()
    monkeypatch.setenv(stage3_k.DEFERRED_COMBINE_ENV, "1")
    with attention_phase("decode_verify"):
        out_on = model(step_ids, cache=c_on)
    mx.eval(out_on)
    stats_on = stage3_k.deferred_combine_stats()
    # 8 layers, layer 1 has PLE -> 8 post-mixer + 6 cross-layer = 14 fused combines on first trace!
    assert stats_on["hits"] == 14, f"compiled 8L expected 14 hits, got {stats_on}"

    # Second replay uses cached compiled graph (zero extra Python trace dict churn).
    step2 = mx.random.randint(0, 128, (1, rows), dtype=mx.int32)
    mx.eval(step2)
    monkeypatch.setenv(stage3_k.DEFERRED_COMBINE_ENV, "0")
    with attention_phase("decode_verify"):
        out_off = model(step_ids, cache=c_off)
    mx.eval(out_off)
    assert _bits_equal(out_on, out_off)

    monkeypatch.setenv(stage3_k.DEFERRED_COMBINE_ENV, "1")
    with attention_phase("decode_verify"):
        out_on2 = model(step2, cache=c_on)
    monkeypatch.setenv(stage3_k.DEFERRED_COMBINE_ENV, "0")
    with attention_phase("decode_verify"):
        out_off2 = model(step2, cache=c_off)
    mx.eval(out_on2, out_off2)
    assert _bits_equal(out_on2, out_off2)


def test_decoder_layer_subclass_boundary_flushes_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    """Legacy DecoderLayer subclasses lacking (pending, defer_combine) kwargs flush without TypeError."""
    monkeypatch.setenv("MTPLX_QWEN4_HC_VERIFY_READ", "0")
    monkeypatch.setenv("MTPLX_FUSED_HC", "0")
    monkeypatch.setenv("MTPLX_FUSED_HC_V3", "0")
    monkeypatch.setenv("MTPLX_COMPILED_GDN", "0")

    class _LegacySubclassLayer(qwen4_exp.DecoderLayer):
        def __call__(self, hidden, *, input_ids, ssm_mask, cache, tap_prev_out=None):
            return super().__call__(
                hidden,
                input_ids=input_ids,
                ssm_mask=ssm_mask,
                cache=cache,
                tap_prev_out=tap_prev_out,
            )

    model = _make_tiny_text_model(mx.bfloat16, num_layers=4, hidden_size=64, ple_layer_ids=[], seed=11)
    model.layers[2].__class__ = _LegacySubclassLayer
    ids = mx.random.randint(0, 128, (1, 4), dtype=mx.int32)
    mx.eval(ids)

    stage3_k.reset_deferred_combine_stats()
    monkeypatch.setenv(stage3_k.DEFERRED_COMBINE_ENV, "1")
    with attention_phase("decode_verify"):
        out_on = model(ids, cache=_fresh_cache(model))
    stats = stage3_k.deferred_combine_stats()

    monkeypatch.setenv(stage3_k.DEFERRED_COMBINE_ENV, "0")
    with attention_phase("decode_verify"):
        out_off = model(ids, cache=_fresh_cache(model))
    mx.eval(out_on, out_off)

    assert stats["flushes_boundary"] >= 1
    assert _bits_equal(out_on, out_off)


# ---------------------------------------------------------------------------
# 3. 2-Closure PLE Prefill: odd/even S=1, 7, 64, 513, 2048 & inline residual
# ---------------------------------------------------------------------------


def _make_ple_layer(dtype: mx.Dtype, *, hidden_size: int = 128, hc_count: int = 4) -> qwen4_exp.PLELayer:
    mx.random.seed(314 + hidden_size)
    args = qwen4_exp.TextArgs(
        model_type="qwen4_moe_text",
        hidden_size=hidden_size,
        num_hidden_layers=2,
        hc_count=hc_count,
        ple_embed_dim=min(hidden_size, 128),
        ple_layer_ids=[2],
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        vocab_size=256,
    )
    layer = qwen4_exp.PLELayer(args, ple_index=0)
    layer.ple_embedding.ngram_embedding.weight = (
        mx.random.normal(layer.ple_embedding.ngram_embedding.weight.shape) * 0.25
    ).astype(dtype)
    layer.conv_weight = (mx.random.normal(layer.conv_weight.shape) * 0.25).astype(dtype)
    layer.norm_key.weight = (1.0 + 0.1 * mx.random.normal(layer.norm_key.weight.shape)).astype(dtype)
    layer.norm_query.weight = (1.0 + 0.1 * mx.random.normal(layer.norm_query.weight.shape)).astype(dtype)
    layer.norm_conv.weight = (1.0 + 0.1 * mx.random.normal(layer.norm_conv.weight.shape)).astype(dtype)
    layer.set_dtype(dtype)
    layer.eval()
    mx.eval(layer.parameters())
    return layer


def _eager_ple_ref(layer: qwen4_exp.PLELayer, hidden: mx.array, ids: mx.array, cache) -> mx.array:
    emb = layer.ple_embedding(ids, cache, layer.NGRAM_IDX).astype(hidden.dtype)
    key = layer.norm_key(layer.key_proj(emb)).reshape(*hidden.shape[:-1], layer.hc_count, layer.hidden_size)
    value = layer.value_proj(emb)
    query = layer.norm_query(hidden).reshape(*hidden.shape[:-1], layer.hc_count, layer.hidden_size)
    gate = (key * query).sum(axis=-1, keepdims=True) / (layer.hidden_size ** 0.5)
    gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
    gated = (value[..., None, :] * mx.sigmoid(gate)).reshape(*hidden.shape)
    return gated + layer._short_conv(layer.norm_conv(gated), cache, None)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("seq_len", [1, 7, 64, 513, 2048])
@pytest.mark.parametrize("add_to_hidden", [False, True])
def test_ple_two_closure_prefill_odd_even_lengths(
    monkeypatch: pytest.MonkeyPatch,
    dtype: mx.Dtype,
    seq_len: int,
    add_to_hidden: bool,
) -> None:
    """2-closure Metal PLE prefill matches unfused eager across S=1, 7, 64, 513, 2048."""
    layer = _make_ple_layer(dtype, hidden_size=128, hc_count=4)
    c_dim = 128 * 4
    mx.random.seed(500 + seq_len)
    hidden = (mx.random.normal((1, seq_len, c_dim)) * 0.5).astype(dtype)
    ids = mx.random.randint(0, 256, (1, seq_len), dtype=mx.int32)
    init_state = (mx.random.normal((1, layer.conv_state_len, c_dim)) * 0.25).astype(dtype)
    mx.eval(hidden, ids, init_state)

    c_fast = [None, None, init_state, None]
    c_ref = [None, None, init_state, None]

    qwen4_exp.reset_ple_two_closure_prefill_stats()
    monkeypatch.setenv(qwen4_exp.PLE_TWO_CLOSURE_PREFILL_ENV, "1")
    with attention_phase("prefill"):
        if seq_len > 16:
            got = layer(hidden, ids, c_fast, add_to_hidden=add_to_hidden)
        else:
            got = layer.forward_two_closure_prefill(
                hidden, ids, c_fast, add_to_hidden=add_to_hidden
            )
    assert qwen4_exp.ple_two_closure_prefill_stats()["metal_hits"] == 1

    ref = _eager_ple_ref(layer, hidden, ids, c_ref)
    if add_to_hidden:
        ref = hidden + ref
    mx.eval(got, ref, c_fast[layer.CONV_IDX], c_ref[layer.CONV_IDX])

    assert got.dtype == dtype and tuple(got.shape) == (1, seq_len, c_dim)
    assert _bits_equal(c_fast[layer.CONV_IDX], c_ref[layer.CONV_IDX]), (
        f"PLE 2-closure conv_state not bit-exact ({dtype} S={seq_len})"
    )
    assert _bits_equal(got, ref), (
        f"PLE 2-closure out not bit-exact ({dtype} S={seq_len} add={add_to_hidden})"
    )


@pytest.mark.parametrize("hidden_size", [2048, 2560])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_ple_two_closure_real_widths_and_kill_switch(
    monkeypatch: pytest.MonkeyPatch, hidden_size: int, dtype: mx.Dtype
) -> None:
    """Verify full 35B (C=8192) & Flash-Next (C=10240) widths + env=0 toggle + boundary capture."""
    layer = _make_ple_layer(dtype, hidden_size=hidden_size, hc_count=4)
    c_dim = hidden_size * 4
    seq_len = 64
    mx.random.seed(700 + hidden_size)
    hidden = (mx.random.normal((1, seq_len, c_dim)) * 0.3).astype(dtype)
    ids = mx.random.randint(0, 256, (1, seq_len), dtype=mx.int32)
    mx.eval(hidden, ids)

    c_on = qwen4_exp.ArraysCache(size=4)
    c_off = qwen4_exp.ArraysCache(size=4)
    edges = (3, layer.conv_state_len, 40)

    qwen4_exp.reset_ple_two_closure_prefill_stats()
    monkeypatch.setenv(qwen4_exp.PLE_TWO_CLOSURE_PREFILL_ENV, "1")
    with attention_phase("prefill"), qwen4_exp.boundary_capture_scope(edges):
        got = layer(hidden, ids, c_on, add_to_hidden=True)
    cap_on = getattr(c_on, qwen4_exp._BOUNDARY_CAPTURE_ATTR)
    assert qwen4_exp.ple_two_closure_prefill_stats()["metal_hits"] == 1

    qwen4_exp.reset_ple_two_closure_prefill_stats()
    monkeypatch.setenv(qwen4_exp.PLE_TWO_CLOSURE_PREFILL_ENV, "0")
    with attention_phase("prefill"), qwen4_exp.boundary_capture_scope(edges):
        ref = layer(hidden, ids, c_off, add_to_hidden=True)
    cap_off = getattr(c_off, qwen4_exp._BOUNDARY_CAPTURE_ATTR)
    assert qwen4_exp.ple_two_closure_prefill_stats()["skips_disabled"] == 1

    mx.eval(got, ref, c_on[layer.CONV_IDX], c_off[layer.CONV_IDX])
    assert _bits_equal(got, ref)
    assert _bits_equal(c_on[layer.CONV_IDX], c_off[layer.CONV_IDX])
    for edge in edges:
        st_on, ng_on = cap_on[edge]["ple"]
        st_off, ng_off = cap_off[edge]["ple"]
        mx.eval(st_on, st_off, ng_on, ng_off)
        assert mx.array_equal(ng_on, ng_off).item()
        assert _bits_equal(st_on, st_off)


# ---------------------------------------------------------------------------
# 4. Paired-Query PAIR=1 QSA Prefill (NAX + non-NAX GEMVKernel fallback)
# ---------------------------------------------------------------------------


def _make_qsa_block_inputs(
    hq: int,
    hkv: int,
    rows: int,
    head_dim: int,
    k_blocks: int,
    total_tokens: int,
    *,
    dtype: mx.Dtype,
    overlap: bool = True,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    cap = ((total_tokens + 15) // 4) * 4
    pos_start = total_tokens - rows
    q = (mx.random.normal((1, hq, rows, head_dim)) * 0.4).astype(dtype)
    k = (mx.random.normal((1, hkv, cap, head_dim)) * 0.4).astype(dtype)
    v = (mx.random.normal((1, hkv, cap, head_dim)) * 0.4).astype(dtype)

    ids = np.zeros((rows, k_blocks), dtype=np.int32)
    valid = np.ones((rows, k_blocks), dtype=bool)
    prev = None
    for r in range(rows):
        complete = (pos_start + r + 1) // 4
        if complete >= k_blocks:
            if overlap and prev is not None and (r % 2 == 1):
                # Share most blocks with adjacent row to exercise K/V tile reuse!
                chosen = prev.copy()
                if k_blocks >= 4:
                    chosen[-1] = complete - 1
                chosen = np.unique(chosen)
                while chosen.size < k_blocks:
                    cand = int(rng.integers(0, complete))
                    if cand not in chosen:
                        chosen = np.sort(np.append(chosen, cand))
                ids[r] = chosen
            else:
                chosen = np.sort(rng.choice(complete, size=k_blocks, replace=False)).astype(np.int32)
                ids[r] = chosen
            prev = ids[r]
        else:
            ids[r, :complete] = np.arange(complete, dtype=np.int32)
            valid[r, complete:] = False
            prev = None
    b_ids = mx.array(ids, dtype=mx.int32)
    b_val = mx.array(valid, dtype=mx.bool_)
    mx.eval(q, k, v, b_ids, b_val)
    return q, k, v, b_ids, b_val, pos_start


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 7, 64, 513, 2048])
def test_qsa_paired_prefill_gemv_bit_exact_odd_even(
    monkeypatch: pytest.MonkeyPatch, dtype: mx.Dtype, rows: int
) -> None:
    """Non-NAX paired_prefill_token_attention matches stock gather bit-for-bit on S=1, 7, 64, 513, 2048."""
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    monkeypatch.setenv(qsa_rows_attend.PAIRED_PREFILL_ENV, "1")
    hq, hkv, hd, k_blocks = 16, 2, 256, 8
    total = max(256, rows + 64)
    scale = hd ** -0.5

    q, k, v, b_ids, b_val, pos_start = _make_qsa_block_inputs(
        hq, hkv, rows, hd, k_blocks, total, dtype=dtype, overlap=True, seed=800 + rows
    )
    qsa_rows_attend.reset_paired_prefill_stats()
    got = qsa_rows_attend.paired_prefill_attention(
        q, k, v, b_ids, b_val, pos_start=pos_start, total_tokens=total, scale=scale, tile_rows=64
    )
    assert qsa_rows_attend.paired_prefill_stats()["gemv_paired"] >= 1

    # Compare sampled rows for S=2048 so stock gather stays tiny and fast.
    if rows <= 513:
        ref = qsa_rows_attend.paired_prefill_attention(
            q,
            k,
            v,
            b_ids,
            b_val,
            pos_start=pos_start,
            total_tokens=total,
            scale=scale,
            paired=False,
            tile_rows=64,
        )
        mx.eval(got, ref)
        assert _bits_equal(got, ref), f"paired GEMV drift rows={rows} dt={dtype}"
    else:
        for start in (0, 511, 2040):
            end = min(rows, start + 8)
            ref_s = qsa_rows_attend.paired_prefill_attention(
                q[:, :, start:end],
                k,
                v,
                b_ids[start:end],
                b_val[start:end],
                pos_start=pos_start + start,
                total_tokens=total,
                scale=scale,
                paired=False,
                tile_rows=8,
            )
            got_s = got[:, :, start:end]
            mx.eval(got_s, ref_s)
            assert _bits_equal(got_s, ref_s), f"paired GEMV slice {start}:{end} dt={dtype}"


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 7, 64, 513, 2048])
def test_qsa_paired_prefill_nax_parity_and_env_toggle(
    monkeypatch: pytest.MonkeyPatch, dtype: mx.Dtype, rows: int
) -> None:
    """M5+/NAX PAIR=1 prefill via MTPLX_QSA_PAIRED_PREFILL matches FP32 reference across odd/even S."""
    assert qh2.available(), "Expected Apple M5+ NAX Metal GPU on this host"
    hq, hkv, hd, k_blocks = 16, 2, 256, 32
    total = max(512, rows + 256)
    scale = hd ** -0.5

    q, k, v, b_ids, b_val, pos_start = _make_qsa_block_inputs(
        hq, hkv, rows, hd, k_blocks, total, dtype=dtype, overlap=True, seed=900 + rows
    )

    qsa_rows_attend.reset_paired_prefill_stats()
    monkeypatch.setenv(qsa_rows_attend.PAIRED_PREFILL_ENV, "1")
    got_on = qsa_rows_attend.paired_prefill_attention(
        q, k, v, b_ids, b_val, pos_start=pos_start, total_tokens=total, scale=scale
    )
    st_on = qsa_rows_attend.paired_prefill_stats()
    if rows >= 2:
        assert st_on["nax_paired"] == 1
    else:
        assert st_on["nax_unpaired"] == 1

    qsa_rows_attend.reset_paired_prefill_stats()
    monkeypatch.setenv(qsa_rows_attend.PAIRED_PREFILL_ENV, "0")
    got_off = qsa_rows_attend.paired_prefill_attention(
        q, k, v, b_ids, b_val, pos_start=pos_start, total_tokens=total, scale=scale
    )
    assert qsa_rows_attend.paired_prefill_stats()["nax_unpaired"] == 1
    mx.eval(got_on, got_off)

    # Check sampled rows against exact FP32 reference & paired vs unpaired agreement.
    sample = sorted({0, 1, rows // 2, rows - 2, rows - 1}) if rows > 8 else list(range(rows))
    for r in sample:
        ref_r = qh2.qsa_reference_blocks(
            q[:, :, r : r + 1],
            k,
            v,
            b_ids[r : r + 1],
            b_val[r : r + 1],
            pos_start=pos_start + r,
            total_tokens=total,
            scale=scale,
            output_dtype=mx.float32,
        )
        mx.eval(ref_r)
        tol = 3e-3 if dtype == mx.bfloat16 else 1e-3
        diff_on = float(mx.max(mx.abs(got_on[:, :, r : r + 1].astype(mx.float32) - ref_r)).item())
        diff_off = float(mx.max(mx.abs(got_off[:, :, r : r + 1].astype(mx.float32) - ref_r)).item())
        assert diff_on <= tol, f"NAX PAIR=1 {dtype} S={rows} row={r}: diff={diff_on:.3e}"
        assert diff_off <= tol, f"NAX PAIR=0 {dtype} S={rows} row={r}: diff={diff_off:.3e}"


# ---------------------------------------------------------------------------
# 5. moe_persistent_m27 read-only gate & worker residency invariants
# ---------------------------------------------------------------------------


def test_moe_persistent_m27_gates_fail_closed_and_clamp_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm default OFF, manual_spike fail-closed gate, and worker residency clamp on M5."""
    monkeypatch.delenv(m27.PERSISTENT_ENV, raising=False)
    monkeypatch.delenv(m27.PERSISTENT_EMULATED_ENV, raising=False)
    m27.reset_decline_counters()

    assert m27.persistent_moe_enabled() is False
    assert m27.persistent_moe_available(2048, 512, 256, 8, rows=4) is False

    # With both env flags ON but manual_spike=False (what moe_grouped_verify currently passes),
    # M5 Max (applegpu_g17s, macOS 27.0.1) fails closed with emulated_requires_manual_spike.
    monkeypatch.setenv(m27.PERSISTENT_ENV, "1")
    monkeypatch.setenv(m27.PERSISTENT_EMULATED_ENV, "1")
    m27.reset_decline_counters()
    assert m27.occupancy_persistent_available(
        macos_version="27.0.1", architecture="applegpu_g17s", has_descriptor_selectors=True
    ) is True
    assert m27.persistent_moe_available(
        2048,
        512,
        256,
        8,
        rows=4,
        macos_version="27.0.1",
        architecture="applegpu_g17s",
        has_descriptor_selectors=True,
        manual_spike=False,
    ) is False
    assert m27.decline_counters().get("emulated_requires_manual_spike") == 1

    # With manual_spike=True, workers exceeding min(cores, recommended_tgs) are refused.
    assert m27.persistent_moe_available(
        2048,
        512,
        256,
        8,
        rows=4,
        macos_version="27.0.1",
        architecture="applegpu_g17s",
        has_descriptor_selectors=True,
        cores=40,
        recommended_tgs=32,
        workers=32,
        manual_spike=True,
    ) is True
    assert m27.persistent_moe_available(
        2048,
        512,
        256,
        8,
        rows=4,
        macos_version="27.0.1",
        architecture="applegpu_g17s",
        has_descriptor_selectors=True,
        cores=40,
        recommended_tgs=32,
        workers=33,
        manual_spike=True,
    ) is False
    assert m27.decline_counters().get("emulated_workers_exceed_cap") == 1
    assert m27.PERSISTENT_THREADS == 128 <= 704
