"""Regression tests for Issue #400 (M1/M2 threadgroup caps & committed MTP verify)."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import mtplx.models.qwen4_exp as qwen4_exp
import mtplx.nax_detect as nax_detect
from mtplx.attention_context import attention_phase
from mtplx.kernels import (
    hc_prefill,
    logits_topk,
    qsa_indexer_prefill,
    recurrent_rows,
    residual_norm,
    v3_qsa_index,
)
from mtplx.prefill_rungs import draft_history_scope
from tests.test_prefill_inforward_boundary_capture import _prompt, _tiny_args


def _mock_gpu_arch(monkeypatch, arch: str) -> None:
    monkeypatch.delenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", raising=False)
    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: arch)
    hc_prefill.device_threadgroup_cap.cache_clear()


@pytest.fixture(autouse=True)
def _reset_tg_cap(monkeypatch):
    yield
    hc_prefill.device_threadgroup_cap.cache_clear()


def test_residual_norm_clamps_threadgroup_on_m1_m2_and_matches_stock(monkeypatch):
    _mock_gpu_arch(monkeypatch, "applegpu_g14s")
    assert hc_prefill.device_threadgroup_cap() == 512

    width = 4096
    norm = nn.RMSNorm(width, eps=1e-6)
    norm.weight = mx.ones((width,), dtype=mx.float16)
    mx.random.seed(11)
    x = mx.random.normal((1, 4, width)).astype(mx.float16)
    r = mx.random.normal((1, 4, width)).astype(mx.float16)

    seen_tgs: list[tuple[int, int, int]] = []
    real_kernel_fn = residual_norm._kernel

    def spy_kernel(name: str):
        real_k = real_kernel_fn(name)

        def wrapped(**kwargs):
            seen_tgs.append(tuple(kwargs["threadgroup"]))
            return real_k(**kwargs)

        return wrapped

    monkeypatch.setattr(residual_norm, "_kernel", spy_kernel)
    got_sum, got_norm = residual_norm.add_rows(norm, x, r)
    want_sum, want_norm = residual_norm.stock(norm, x, r)
    mx.eval(got_sum, got_norm, want_sum, want_norm)

    assert seen_tgs == [(512, 1, 1)]
    assert bool(mx.array_equal(got_sum, want_sum).item())
    assert bool(mx.array_equal(got_norm, want_norm).item())


def test_v3_qsa_topk_clamps_k_gt_512_on_m1_m2(monkeypatch):
    _mock_gpu_arch(monkeypatch, "applegpu_g14s")
    assert hc_prefill.device_threadgroup_cap() == 512

    mx.random.seed(19)
    n_blocks = 1024
    k = 768
    scores = mx.random.normal((2, n_blocks)).astype(mx.float32)

    seen_tgs: list[tuple[int, int, int]] = []
    real_topk = v3_qsa_index._topk_final_kernel

    def spy_topk(from_split: bool, sort_width: int):
        real_k = real_topk(from_split, sort_width)

        def wrapped(**kwargs):
            seen_tgs.append(tuple(kwargs["threadgroup"]))
            return real_k(**kwargs)

        return wrapped

    monkeypatch.setattr(v3_qsa_index, "_topk_final_kernel", spy_topk)
    ids, valid, out_scores = v3_qsa_index.qsa_topk_v3(
        scores,
        pos_start=n_blocks * 4,
        block_topk=k,
        compress_ratio=4,
        logical_blocks=n_blocks,
        split_blocks=1,
    )
    mx.eval(ids, valid, out_scores)

    assert seen_tgs and all(tg[0] <= 512 for tg in seen_tgs)
    assert ids.shape == (2, k)
    assert bool(mx.all(valid).item())


def test_logits_topk_clamps_tile_size_to_512_on_m1_m2(monkeypatch):
    _mock_gpu_arch(monkeypatch, "applegpu_g14s")
    monkeypatch.setenv("MTPLX_FUSED_LOGITS_TOPK_TILE", "1024")
    assert logits_topk._tile_size_from_env() == 512

    mx.random.seed(23)
    vocab = 2048
    logits = mx.random.normal((2, vocab)).astype(mx.float16)

    seen_tgs: list[tuple[int, int, int]] = []
    real_topk = logits_topk._tile_topk_kernel

    def spy_topk(top_k: int, tile_size: int, dtype):
        real_k = real_topk(top_k, tile_size, dtype)

        def wrapped(**kwargs):
            seen_tgs.append(tuple(kwargs["threadgroup"]))
            return real_k(**kwargs)

        return wrapped

    monkeypatch.setattr(logits_topk, "_tile_topk_kernel", spy_topk)
    out = logits_topk.dense_logits_topk_logsumexp(
        logits, top_k=8, temperature=1.0, tile_size=1024
    )
    assert out is not None
    ids, probs = out
    mx.eval(ids, probs)

    assert seen_tgs and all(tg[0] <= 512 for tg in seen_tgs)
    assert ids.shape == (2, 8)
    assert probs.shape == (2, 8)
    assert float(mx.min(probs).item()) >= 0.0
    assert float(mx.max(mx.sum(probs, axis=-1)).item()) <= 1.0 + 1e-4


def test_qsa_indexer_prefill_rejects_network_width_above_m2_cap(monkeypatch):
    _mock_gpu_arch(monkeypatch, "applegpu_g14s")
    scores = mx.zeros((2, 1024), dtype=mx.float32)
    with pytest.raises(ValueError, match="exceeds device threadgroup cap"):
        qsa_indexer_prefill.qsa_indexer_prefill_topk_metal(
            scores,
            pos_start=0,
            total_tokens=4096,
            block_topk=768,
            compress_ratio=4,
            logical_blocks=1024,
            mode="blocks",
            topk_kernel="network",
        )


def test_recurrent_rows_layouts_filters_gt_512_on_m1_m2(monkeypatch):
    _mock_gpu_arch(monkeypatch, "applegpu_g14s")
    for rows in (1, 4, 8):
        for dense in (False, True):
            chosen = recurrent_rows.layouts(rows, dense=dense)
            assert chosen
            assert "head768" not in chosen
            assert "head1024" not in chosen

    _mock_gpu_arch(monkeypatch, "applegpu_g17s")
    assert "head768" in recurrent_rows.layouts(4, dense=False)
    assert "head1024" in recurrent_rows.layouts(4, dense=True)


def test_qwen4_mtp_ar_decode_draft_history_scope_skips_moe_and_matches_bits(monkeypatch):
    import mlx_lm.models.cache as cache_module

    prev_ac = qwen4_exp.ArraysCache
    qwen4_exp.ArraysCache = cache_module.ArraysCache
    try:
        mx.random.seed(5)
        model = qwen4_exp.TextModel(_tiny_args())
        head = qwen4_exp.Qwen4ExpMTP(model.args)
        mx.eval(model.parameters(), head.parameters())
        model.mtp = head

        width = model.args.hidden_size * model.args.hc_count
        tokens = _prompt(24, seed=9)
        widened = mx.random.normal((1, 6, width)).astype(mx.float32)
        ids = mx.array([tokens[1:7]])

        calls = {"moe": 0, "sdpa": 0}
        real_moe = qwen4_exp.SparseMoeBlock.__call__
        real_sdpa = qwen4_exp._verify_sdpa

        def count_moe(self, x):
            calls["moe"] += 1
            return real_moe(self, x)

        def count_sdpa(*args, **kwargs):
            calls["sdpa"] += 1
            return real_sdpa(*args, **kwargs)

        monkeypatch.setattr(qwen4_exp.SparseMoeBlock, "__call__", count_moe)
        monkeypatch.setattr(qwen4_exp, "_verify_sdpa", count_sdpa)

        # Direct ar_decode call outside draft_history_scope keeps full layer output.
        full_cache = model.make_mtp_cache()
        with attention_phase("ar_decode"):
            full_out = model.mtp_update_cache(widened, ids, mtp_cache=full_cache)
        mx.eval(full_out)
        assert isinstance(full_out, mx.array)
        assert calls["moe"] == 1 and calls["sdpa"] == 1

        # Fallback _append_mtp_history runs inside draft_history_scope(): cache-only, 0 MoE/SDPA!
        calls["moe"] = 0
        calls["sdpa"] = 0
        only_cache = model.make_mtp_cache()
        with attention_phase("ar_decode"), draft_history_scope():
            only_out = model.mtp_update_cache(widened, ids, mtp_cache=only_cache)
        mx.eval(only_out)
        assert isinstance(only_out, list) and only_out
        assert calls == {"moe": 0, "sdpa": 0}

        off = int(full_cache[0].offset)
        assert int(only_cache[0].offset) == off
        for a, b in (
            (only_cache[0].kv.keys[..., :off, :], full_cache[0].kv.keys[..., :off, :]),
            (only_cache[0].kv.values[..., :off, :], full_cache[0].kv.values[..., :off, :]),
            (only_cache[0].raw_keys[:, :off, :], full_cache[0].raw_keys[:, :off, :]),
            (
                only_cache[0].pooled[:, : only_cache[0].pooled_len, :],
                full_cache[0].pooled[:, : full_cache[0].pooled_len, :],
            ),
        ):
            mx.eval(a, b)
            assert np.array_equal(np.array(a), np.array(b), equal_nan=True)
    finally:
        qwen4_exp.ArraysCache = prev_ac
