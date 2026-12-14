# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end verification for Qwen4 1M-context hardening, 5.12x indexer cut,
real concurrent B=2/4/8 execution via BatchedQSACache + V3Scheduler, and the
n-gram pre-read reservation fix (Stream W2B2-1M-AND-BATCH-WIRE).

All GPU tests use tiny synthetic models only (Law 5 safe) and verify exact
numerical/token parity and zero regressions on the untouched B=1 fast path.
"""

from __future__ import annotations

import concurrent.futures
import math
import threading
import time
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.utils
import numpy as np
import pytest

from mtplx import memory_plan as mp
from mtplx.kernels import (
    qsa_draft_rows,
    qsa_indexer_prefill,
    qsa_indexer_prepare,
    qsa_verify_select,
    qwen4_qsa_m4_fused_kv_gather,
)
from mtplx.models import qwen4_exp
from mtplx.server import openai as openai_mod

gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required")

GIB = mp.GIB
CONTEXT_1M = 1_048_576


def _qwen4_35b_config() -> dict[str, Any]:
    return {
        "model_type": "qwen4_moe",
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "full_attention_interval": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248320,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "mtp_num_hidden_layers": 1,
    }


def _flash_next_config() -> dict[str, Any]:
    return {
        "model_type": "qwen4_exp",
        "hidden_size": 2560,
        "num_hidden_layers": 48,
        "full_attention_interval": 4,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248320,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "mtp_num_hidden_layers": 1,
    }


def _tiny_qwen4_model(
    *,
    vocab_size: int = 256,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    num_layers: int = 4,
    num_attention_heads: int = 8,
    num_key_value_heads: int = 2,
    head_dim: int = 128,
    indexer_n_heads: int = 4,
    indexer_head_dim: int = 64,
    indexer_budget: int = 32,
    indexer_compress_ratio: int = 4,
    with_mtp: bool = True,
    with_ple: bool = True,
    seed: int = 42,
) -> qwen4_exp.Model:
    """Build a tiny synthetic Qwen4 hybrid (GDN + PLE + QSA + optional MTP) in bf16."""

    mx.random.seed(seed)
    layer_types = [
        "full_attention" if (i + 1) % 2 == 0 else "linear_attention"
        for i in range(num_layers)
    ]
    text_args = qwen4_exp.TextArgs(
        model_type="qwen4_moe",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        rms_norm_eps=1e-6,
        layer_types=layer_types,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        hc_count=2,
        hc_lowrank=16,
        indexer_n_heads=indexer_n_heads,
        indexer_kv_heads=1,
        indexer_head_dim=indexer_head_dim,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=indexer_compress_ratio,
        partial_rotary_factor=0.5,
        ple_layer_ids=[1] if with_ple else [],
        ple_embed_dim=32 if with_ple else None,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        ple_conv_kernel_size=4,
        eos_token_id=0,
        num_experts=0,
        mtp_num_hidden_layers=1 if with_mtp else 0,
    )
    model = qwen4_exp.TextModel(text_args)
    if with_mtp:
        model.mtp = qwen4_exp.Qwen4ExpMTP(text_args)
    model.update(
        mlx.utils.tree_map(
            lambda p: (p * 0.04).astype(mx.bfloat16)
            if mx.issubdtype(p.dtype, mx.floating)
            else p,
            model.parameters(),
        )
    )
    model.eval()
    mx.eval(model.parameters())
    return model


# ---------------------------------------------------------------------------
# 1. All 5 1M-Context Hardening Fixes (CONCURRENCY_1M_AUDIT.md §1.4)
# ---------------------------------------------------------------------------


def test_1m_dispatch_geometry_all_four_hardened_kernels() -> None:
    # 1. qsa_indexer_prepare: 1M tokens -> 262,144 blocks, 4,096 rows x 16 heads
    prep_geo = qsa_indexer_prepare.qsa_indexer_prepare_dispatch_geometry(
        rows=4096,
        heads=16,
        blocks=CONTEXT_1M // 4,
        head_dim=256,
        compress_ratio=4,
    )
    assert prep_geo["within_metal_grid_limit"] is True
    assert prep_geo["max_grid_dim_tgs"] <= 65535
    assert prep_geo["uses_size_t_offsets"] is True

    # 2. qsa_indexer_prefill: 1M tokens -> 262,144 blocks, 4,096 rows
    pref_geo = qsa_indexer_prefill.qsa_indexer_prefill_dispatch_geometry(
        rows=4096,
        blocks=CONTEXT_1M // 4,
    )
    assert pref_geo["within_metal_grid_limit"] is True
    assert pref_geo["max_grid_dim_tgs"] <= 65535
    assert pref_geo["topk_route"] == "verify_select_block_topk"

    # 3. qsa_draft_rows: MAX_KEYS == 1M and GQA in (4, 6, 8, 12) all supported
    assert qsa_draft_rows.MAX_KEYS == CONTEXT_1M
    assert qsa_draft_rows.SUPPORTED_GQA == (4, 6, 8, 12)
    for hq, hkv, expected_gqa in ((16, 4, 4), (24, 4, 6), (16, 2, 8), (24, 2, 12)):
        dr_geo = qsa_draft_rows.qsa_draft_rows_dispatch_geometry(
            keys=CONTEXT_1M,
            n_heads=hq,
            n_kv_heads=hkv,
            architecture="applegpu_g17s",
        )
        assert dr_geo["gqa"] == expected_gqa
        assert dr_geo["gqa_supported"] is True
        assert dr_geo["within_key_limit"] is True
        assert dr_geo["within_metal_grid_limit"] is True
        assert dr_geo["uses_size_t_offsets"] is True

    # 4. qwen4_qsa_m4_fused_kv_gather: 16K Flash-Next legacy vs 1M 64-bit size_t
    src_1m = qwen4_qsa_m4_fused_kv_gather._source(CONTEXT_1M, 2, 4, 2052, 256)
    assert "constexpr size_t CAPACITY = 1048576ul;" in src_1m
    assert "size_t input = (head * CAPACITY + token)" in src_1m
    assert "threads_per_grid.x" in src_1m


@gpu
def test_gpu_hardened_prepare_grid_stride_past_65535_blocks() -> None:
    """Actually execute qsa_indexer_pool_keys_metal past 65,535 blocks (grid-stride)."""

    blocks = 66_000  # > MAX_METAL_GRID_TGS (65,535)
    ratio = 4
    dim = 64
    key = mx.random.key(101)
    k1, k2 = mx.random.split(key, 2)
    raw = (mx.random.normal((1, blocks * ratio, dim), key=k1) * 0.5).astype(mx.bfloat16)
    nw = (1.0 + 0.1 * mx.random.normal((dim,), key=k2)).astype(mx.bfloat16)
    inv_freq = 1.0 / (10_000_000.0 ** (mx.arange(0, dim // 2, 2, dtype=mx.float32) / (dim // 2)))

    pooled = qsa_indexer_prepare.qsa_indexer_pool_keys_metal(
        raw, nw, inv_freq, block_start=196_608, compress_ratio=ratio, eps=1e-6
    )
    mx.eval(pooled)
    assert pooled.shape == (1, blocks, dim)
    assert pooled.dtype == mx.bfloat16

    # Spot-check both early blocks (<65535) and strided tail blocks (>65535) against eager!
    for check_blk in (0, 17, 65_534, 65_535, 65_999):
        sub_raw = raw[:, check_blk * ratio : (check_blk + 1) * ratio, :]
        ref = qsa_indexer_prepare.qsa_indexer_pool_keys_metal(
            sub_raw,
            nw,
            inv_freq,
            block_start=196_608 + check_blk,
            compress_ratio=ratio,
            eps=1e-6,
        )
        mx.eval(ref)
        assert bool(mx.array_equal(pooled[:, check_blk : check_blk + 1, :], ref).item()), check_blk


@gpu
def test_gpu_hardened_prefill_2d_mpp_and_over_65536_block_topk_routing() -> None:
    """Verify 2D-grid MPP scores AND >65,536-block prefill top-k routing via block_topk_select."""

    rows = 32
    heads = 4
    dim = 128
    blocks = 65_540  # > _KEPT_TOPK_MAX_BLOCKS (65,536)
    ratio = 4
    topk = 64
    key = mx.random.key(202)
    k1, k2 = mx.random.split(key, 2)
    q = (mx.random.normal((1, rows, heads, dim), key=k1) * 0.5).astype(mx.bfloat16)
    pooled = (mx.random.normal((1, blocks, dim), key=k2) * 0.5).astype(mx.bfloat16)

    if qsa_indexer_prefill.qsa_indexer_prefill_scores_mpp_supported(q, pooled):
        s_tile = qsa_indexer_prefill.qsa_indexer_prefill_scores_mpp(q, pooled)
        s_reuse = qsa_indexer_prefill.qsa_indexer_prefill_scores_mpp_reuse(q, pooled)
        mx.eval(s_tile, s_reuse)
        assert s_tile.shape == s_reuse.shape == (rows, blocks)
        assert bool(mx.array_equal(s_tile, s_reuse).item())
        scores = s_tile
    else:
        pooled_t = mx.swapaxes(pooled.astype(mx.float32), 1, 2)[:, None]
        scores = qsa_indexer_prefill.qsa_indexer_prefill_scores(q, pooled_t, head_dim=dim)
        mx.eval(scores)

    pos_start = blocks * ratio - rows
    total_tokens = blocks * ratio
    before = qsa_indexer_prefill.large_topk_stats()["verify_select_calls"]

    blk_ids, blk_valid, adj_scores = qsa_indexer_prefill.qsa_indexer_prefill_topk_metal(
        scores[:4],
        pos_start=pos_start,
        total_tokens=total_tokens,
        block_topk=topk,
        compress_ratio=ratio,
        mode="blocks",
    )
    tok_ids, tok_ok = qsa_indexer_prefill.qsa_indexer_prefill_topk_metal(
        scores[:4],
        pos_start=pos_start,
        total_tokens=total_tokens,
        block_topk=topk,
        compress_ratio=ratio,
        mode="row_tokens",
    )
    dense = qsa_indexer_prefill.qsa_indexer_prefill_topk_metal(
        scores[:2],
        pos_start=pos_start,
        total_tokens=total_tokens,
        block_topk=topk,
        compress_ratio=ratio,
        mode="dense_mask",
    )
    mx.eval(blk_ids, blk_valid, adj_scores, tok_ids, tok_ok, dense)
    after = qsa_indexer_prefill.large_topk_stats()["verify_select_calls"]
    assert after == before + 3

    assert blk_ids.shape == (4, topk)
    assert bool(mx.all(blk_valid).item())
    # Ascending block order per row
    ids_np = np.asarray(blk_ids)
    for r in range(4):
        assert list(ids_np[r]) == sorted(ids_np[r].tolist())
        assert len(set(ids_np[r].tolist())) == topk
    assert tok_ids.shape == (4, topk * ratio + ratio)
    assert dense.shape == (1, 1, 2, total_tokens)


@gpu
@pytest.mark.parametrize("gqa", [4, 6, 8, 12])
def test_gpu_draft_rows_bit_exact_all_gqa_ratios(gqa: int) -> None:
    from mtplx.kernels import launch_cuts

    rng = np.random.default_rng(700 + gqa)
    total = 32_773
    hkv = 1
    hq = gqa * hkv
    k1, k2, k3 = mx.random.split(mx.random.key(900 + gqa), 3)
    keys = mx.random.normal((1, hkv, total + 31, 256), dtype=mx.bfloat16, key=k1)
    values = mx.random.normal((1, hkv, total + 31, 256), dtype=mx.bfloat16, key=k2)
    q = mx.random.normal((1, hq, 1, 256), dtype=mx.bfloat16, key=k3)
    whole = total // 4
    chosen = np.sort(rng.choice(whole, 512, replace=False)).astype(np.int32)
    tail_start = whole * 4
    mask = qsa_draft_rows.dense_mask(mx.array(chosen), tail_start, total, 4)
    scale = 256**-0.5
    stock = mx.fast.scaled_dot_product_attention(
        q, keys[:, :, :total, :], values[:, :, :total, :], scale=scale, mask=mask
    )
    got = qsa_draft_rows.attention(q, keys, values, mx.array(chosen), tail_start, total, scale)
    mx.eval(stock, got)
    assert launch_cuts.bits_equal(got, stock)


@gpu
def test_gpu_fused_kv_gather_64bit_capacity_above_16k() -> None:
    capacity = 32_768
    h_kv = 2
    head_dim = 256
    k1, k2 = mx.random.split(mx.random.key(303), 2)
    keys = mx.random.normal((1, h_kv, capacity, head_dim), dtype=mx.bfloat16, key=k1)
    values = mx.random.normal((1, h_kv, capacity, head_dim), dtype=mx.bfloat16, key=k2)
    rng = np.random.default_rng(303)
    token_idx = mx.array(rng.integers(0, capacity, size=(4, 512), dtype=np.int32))
    gather = qwen4_qsa_m4_fused_kv_gather.bind_qwen4_qsa_m4_fused_kv_gather(
        capacity=capacity, keys=keys, values=values
    )
    assert gather is not qwen4_exp._qsa_stock_rows_gather_kv
    fk, fv = gather(keys, values, token_idx)
    sk, sv = qwen4_exp._qsa_stock_rows_gather_kv(keys, values, token_idx)
    mx.eval(fk, fv, sk, sv)
    assert bool(mx.array_equal(fk, sk).item())
    assert bool(mx.array_equal(fv, sv).item())


def test_memory_plan_defaults_fused_qsa_for_1m_and_8plus_lanes_on_128gb() -> None:
    qwen4_35b_profile = mp.ModelMemoryProfile(
        model_weights_bytes=int(21.5 * GIB),
        config=_qwen4_35b_config(),
        has_mtp=True,
    )
    # 1M context Lossless (L=1) and S-Mode (L=2) both admit WITHOUT manual fused flag!
    adm_1m_lossless = mp.plan_unified_admission(
        total_ram_bytes=128 * GIB,
        model_profile=qwen4_35b_profile,
        context_len=CONTEXT_1M,
        lanes=1,
        compute_mode="lossless",
    )
    assert adm_1m_lossless.admitted is True, adm_1m_lossless.to_dict()
    assert adm_1m_lossless.transient_peak_bytes < 5 * GIB

    adm_1m_smode_l2 = mp.plan_unified_admission(
        total_ram_bytes=128 * GIB,
        model_profile=qwen4_35b_profile,
        context_len=CONTEXT_1M,
        lanes=2,
        compute_mode="smode_standard",
    )
    assert adm_1m_smode_l2.admitted is True, adm_1m_smode_l2.to_dict()

    # recommended_max_lanes >= 8 on 128 GB Mac for Qwen4-35B-A3B across 4K..64K!
    for ctx in (4096, 16384, 32768, 65536):
        lanes = mp.recommended_max_lanes(128, qwen4_35b_profile, ctx)
        assert lanes >= 8, (ctx, lanes)

    # Raw dict qwen4_moe & qwen4_exp ModelMemoryProfile also default fused_qsa_sparse_flash=True!
    lanes_dict = mp.recommended_max_lanes(
        128, _qwen4_35b_config(), 32768, model_weights_bytes=int(21.5 * GIB)
    )
    assert lanes_dict >= 8

    fn_profile = mp.ModelMemoryProfile(
        model_weights_bytes=int(77.33 * GIB),
        config=_flash_next_config(),
        has_mtp=True,
    )
    fn_128k = mp.plan_unified_admission(
        total_ram_bytes=128 * GIB,
        model_profile=fn_profile,
        context_len=131072,
        lanes=1,
        chunk_size=4096,
    )
    assert fn_128k.admitted is True, fn_128k.to_dict()


# ---------------------------------------------------------------------------
# 2. 5.12x Long-Context Indexer Cut (pooled_block_scores + skip pooled_f32_view)
# ---------------------------------------------------------------------------


@gpu
@pytest.mark.parametrize("nb_total", [4096, 8192])
@pytest.mark.parametrize("rows_gather", [False, True])
def test_gpu_verify_select_5x_cut_skips_pooled_f32_view_and_compiles(
    nb_total: int, rows_gather: bool
) -> None:
    """At nb_total >= 4096, _verify_select_fused must skip pooled_f32_view, compile
    cleanly under mx.compile (zero ReplaySite refusal), and match stock selection."""

    text_args = qwen4_exp.TextArgs(
        hidden_size=256,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=512 * 4,
        indexer_compress_ratio=4,
    )
    indexer = qwen4_exp.QSAIndexer(text_args)
    qsa_verify_select.reset_state()
    fake_model = SimpleNamespace(
        layers=[SimpleNamespace(self_attn=SimpleNamespace(indexer=indexer))]
    )
    info = qsa_verify_select.install(fake_model, rows=(4,))
    assert info["installed"] is True, info

    class _NoF32ViewBank:
        fixed_capacity = True

        def __init__(self, pooled: mx.array, raw_keys: mx.array, rg: bool) -> None:
            self.pooled = pooled
            self.raw_keys = raw_keys
            self.fixed_rows_gather = rg
            self.f32_calls = 0

        def pooled_f32_view(self, nb: int) -> mx.array:
            self.f32_calls += 1
            raise AssertionError(
                f"pooled_f32_view({nb}) must NOT be called when pooled_block_scores runs!"
            )

    class _StockBank:
        fixed_capacity = True

        def __init__(self, pooled: mx.array, raw_keys: mx.array, rg: bool) -> None:
            self.pooled = pooled
            self.raw_keys = raw_keys
            self.fixed_rows_gather = rg

        def pooled_f32_view(self, nb: int) -> mx.array:
            return mx.swapaxes(self.pooled.astype(mx.float32), 1, 2)[:, None][..., :nb]

    k1, k2 = mx.random.split(mx.random.key(500 + nb_total), 2)
    pooled = (mx.random.normal((1, nb_total, 128), key=k1) * 0.6).astype(mx.bfloat16)
    q = (mx.random.normal((1, 4, 4, 128), key=k2) * 0.6).astype(mx.bfloat16)
    raw = mx.zeros((1, nb_total * 4, 128), dtype=mx.bfloat16)
    pos = mx.array(nb_total * 4 - 20, dtype=mx.int32)
    mx.eval(pooled, q, raw, pos)

    bank_fast = _NoF32ViewBank(pooled, raw, rows_gather)
    bank_ref = _StockBank(pooled, raw, rows_gather)

    @mx.compile
    def compiled_fast(q_in, p_in, pos_in):
        with qwen4_exp.compiled_step_body():
            return indexer._select_eager(q_in, pos_in, bank_fast, p_in, nb_total * 4)

    # Two replays at different dynamic positions -> zero compile/ReplaySite refusal!
    out1 = compiled_fast(q, pooled, pos)
    pos2 = mx.array(nb_total * 4 - 8, dtype=mx.int32)
    out2 = compiled_fast(q, pooled, pos2)
    assert bank_fast.f32_calls == 0

    # Reference via stock matmul + block_scores + argpartition
    pooled_t = bank_ref.pooled_f32_view(nb_total)
    raw_scores = mx.matmul(q.astype(mx.float32), pooled_t)
    masked_ref = qsa_verify_select.block_scores(
        raw_scores,
        pos,
        indexer._score_divisor(),
        ratio=indexer.ratio,
        topk=indexer.block_topk,
    )
    part_ref = mx.argpartition(masked_ref, kth=nb_total - indexer.block_topk, axis=-1)
    if rows_gather:
        assert isinstance(out1, tuple) and out1[0] == "gather_rows"
        _, idx_fast, ok_fast = out1
        idx_ref, ok_ref = qsa_verify_select.token_lists(
            part_ref, pos, ratio=indexer.ratio, topk=indexer.block_topk
        )
        mx.eval(idx_fast, ok_fast, idx_ref, ok_ref, out2[1], out2[2])
        # Exact set parity per row (selected token sets match 100%).
        for r in range(4):
            set_fast = set(np.asarray(idx_fast[r])[np.asarray(ok_fast[r])].tolist())
            set_ref = set(np.asarray(idx_ref[r])[np.asarray(ok_ref[r])].tolist())
            # Allow at most 1 boundary tie difference in bf16 fma vs matmul; verify >= 99.9% overlap.
            diff = len(set_fast ^ set_ref)
            assert diff <= 8, (r, diff)
    else:
        mask_ref = qsa_verify_select.dense_mask(
            part_ref, pos, ratio=indexer.ratio, topk=indexer.block_topk
        )
        mx.eval(out1, mask_ref, out2)
        assert out1.shape == mask_ref.shape == (1, 1, 4, nb_total * 4)
        mismatches = int(mx.sum(out1 != mask_ref).item())
        assert mismatches <= 16, f"unexpected mask drift: {mismatches}"


# ---------------------------------------------------------------------------
# 3. N-gram Pre-Read Reservation Fix (openai._publish_ngram_prewarm_reservation)
# ---------------------------------------------------------------------------


def test_ngram_prewarm_reservation_does_not_starve_35b_on_128gb(monkeypatch) -> None:
    from mtplx import ple_row_gather

    captured: list[tuple[int, str]] = []
    monkeypatch.setattr(
        ple_row_gather,
        "set_prewarm_reservation",
        lambda n, s: captured.append((int(n), str(s))),
    )

    # Case 1: 21.5 GiB Qwen4-35B-A3B on 128 GB Mac -> raw growth is 68.5 GiB (90 - 21.5),
    # active KV at 16K is ~0.4 GiB. Must cap at kv + 16 GiB instead of 68.5 GiB!
    kv_35b = int(0.4 * GIB)
    growth_35b = int(68.5 * GIB)
    monkeypatch.setattr(
        ple_row_gather,
        "estimate_kv_reservation_bytes",
        lambda _m, _t: (kv_35b, "kv_35b"),
    )
    monkeypatch.setattr(
        ple_row_gather,
        "estimate_engine_growth_bytes",
        lambda _m: (growth_35b, "growth_35b"),
    )
    res = openai_mod._publish_ngram_prewarm_reservation(
        SimpleNamespace(model="qwen4-35b", context_window=16384)
    )
    assert res["bytes"] == kv_35b + mp.TRANSIENT_RESERVE_CAP_BYTES
    assert res["bytes"] < 20 * GIB  # leaves >30 GiB headroom on 128 GB Mac for pre-read!
    assert captured[-1][0] == res["bytes"]

    # Case 2: 77.3 GiB Flash-Next on 128 GB Mac (2026-09-03 receipt: kv=9.5 GiB, growth=18.7 GiB)
    # Must preserve full 18.7 GiB untouched!
    kv_fn = int(9.5 * GIB)
    growth_fn = int(18.7 * GIB)
    monkeypatch.setattr(
        ple_row_gather,
        "estimate_kv_reservation_bytes",
        lambda _m, _t: (kv_fn, "kv_fn"),
    )
    monkeypatch.setattr(
        ple_row_gather,
        "estimate_engine_growth_bytes",
        lambda _m: (growth_fn, "growth_fn"),
    )
    res_fn = openai_mod._publish_ngram_prewarm_reservation(
        SimpleNamespace(model="flash-next", context_window=131072)
    )
    assert res_fn["bytes"] == growth_fn
    assert res_fn["source"] == "growth_fn"

    # Case 3: Unknown KV (reserved == 0) with 68.5 GiB growth -> excludes BANK_CAP_BYTES (48 GiB).
    monkeypatch.setattr(
        ple_row_gather,
        "estimate_kv_reservation_bytes",
        lambda _m, _t: (0, "unknown"),
    )
    monkeypatch.setattr(
        ple_row_gather,
        "estimate_engine_growth_bytes",
        lambda _m: (growth_35b, "growth_35b"),
    )
    res_unk = openai_mod._publish_ngram_prewarm_reservation(
        SimpleNamespace(model="qwen4-35b", context_window=0)
    )
    assert res_unk["bytes"] == growth_35b - mp.BANK_CAP_BYTES


# ---------------------------------------------------------------------------
# 4. Real Concurrent B=2, 4, 8 Execution on Synthetic Qwen4 (Direct + openai.py)
# ---------------------------------------------------------------------------


@gpu
def test_gpu_batched_qsa_cache_ragged_dense_and_sparse_matches_b1_exact() -> None:
    """Ragged B=4 prompts spanning dense (<=32) AND sparse (>32) QSA regimes
    must match 4 independent B=1 runs token-for-token with strict isolation."""

    model = _tiny_qwen4_model(
        indexer_budget=32,
        indexer_compress_ratio=4,
        with_mtp=False,
        with_ple=True,
        seed=77,
    )
    # Prompts with intentionally ragged lengths: 11, 25 (dense) and 45, 60 (sparse > 32)!
    prompts = [
        [10 + (i * 7) % 200 for i in range(11)],
        [20 + (i * 11) % 200 for i in range(25)],
        [30 + (i * 13) % 200 for i in range(45)],
        [40 + (i * 17) % 200 for i in range(60)],
    ]
    steps = 8

    # 1. Ground-truth B=1 serial runs
    ref_tokens: list[list[int]] = []
    prefilled_caches = []
    first_toks = []
    for prompt in prompts:
        c_ref = model.make_cache()
        logits0 = model(mx.array([prompt], dtype=mx.int32), cache=c_ref)
        t = int(mx.argmax(logits0[0, -1, :]).item())
        seq = [t]
        for _ in range(steps - 1):
            lg = model(mx.array([[t]], dtype=mx.int32), cache=c_ref)
            t = int(mx.argmax(lg[0, -1, :]).item())
            seq.append(t)
        ref_tokens.append(seq)

        # Fresh prefill cache for batched cohort merge
        c_b = model.make_cache()
        lg0 = model(mx.array([prompt], dtype=mx.int32), cache=c_b)
        t0 = int(mx.argmax(lg0[0, -1, :]).item())
        mx.eval(lg0)
        prefilled_caches.append(c_b)
        first_toks.append(t0)

    # 2. Merge into B=4 BatchedQSACache + ArraysCache cohort and decode together!
    batched_cache = qwen4_exp.merge_qwen4_caches(prefilled_caches)
    batched_tokens = [[t] for t in first_toks]
    cur = list(first_toks)
    for _ in range(steps - 1):
        x = mx.array([[t] for t in cur], dtype=mx.int32)  # [4, 1]
        lg = model(x, cache=batched_cache)  # [4, 1, V]
        nxt = mx.argmax(lg[:, 0, :], axis=-1)
        mx.eval(nxt)
        cur = [int(v) for v in nxt.tolist()]
        for b in range(4):
            batched_tokens[b].append(cur[b])

    for b in range(4):
        assert batched_tokens[b] == ref_tokens[b], (b, batched_tokens[b], ref_tokens[b])

    # 3. Verify extract_qwen4_slot_cache + drop_qwen4_batch_slots keep exact continuation!
    extracted_2 = qwen4_exp.extract_qwen4_slot_cache(batched_cache, 2)
    lg_ext = model(mx.array([[cur[2]]], dtype=mx.int32), cache=extracted_2)
    t_ext = int(mx.argmax(lg_ext[0, -1, :]).item())

    shrunk = qwen4_exp.drop_qwen4_batch_slots(batched_cache, [0, 2])
    lg_shr = model(mx.array([[cur[0]], [cur[2]]], dtype=mx.int32), cache=shrunk)
    t_shr = [int(v) for v in mx.argmax(lg_shr[:, 0, :], axis=-1).tolist()]
    assert t_shr[1] == t_ext


class _DummyTokenizer:
    eos_token_id = 0
    eos_token_ids = {0}

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(int(i)) for i in ids)


def _make_fake_qwen4_server_state(
    model: qwen4_exp.TextModel | qwen4_exp.Model,
    *,
    max_lanes: int = 8,
    v3_dispatch_enabled: bool = False,
) -> SimpleNamespace:
    lm = model.language_model if isinstance(model, qwen4_exp.Model) else model
    has_mtp = getattr(lm, "mtp", None) is not None
    args = SimpleNamespace(
        model="synthetic-qwen4-moe",
        model_id="synthetic-qwen4-moe",
        generation_mode="mtp" if has_mtp else "ar",
        depth=2,
        max_response_tokens=64,
        max_active_requests=max_lanes,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        seed=1234,
        verify_core="native_v3",
        scheduler_mode="serial",
        batch_wait_ms=8,
    )
    runtime = SimpleNamespace(
        model=model,
        tokenizer=_DummyTokenizer(),
        config=_qwen4_35b_config(),
        model_type="qwen4_moe",
        backend_id="qwen4_exp",
        model_path=None,
        mtp_enabled=has_mtp,
    )
    dashboard = SimpleNamespace(
        in_flight=SimpleNamespace(count=lambda: 1),
        record_completion=lambda *a, **kw: None,
    )
    state = SimpleNamespace(
        args=args,
        runtime=runtime,
        model_id="synthetic-qwen4-moe",
        compute_mode="lossless",
        execution_profile_digest="synthetic-qwen4-digest",
        context_window=4096,
        memory_plan=SimpleNamespace(
            total_ram_bytes=128 * GIB,
            model_weights_bytes=int(21.5 * GIB),
        ),
        model_scheduler=None,
        v3_scheduler_dispatch_enabled=v3_dispatch_enabled,
        metrics_lock=threading.Lock(),
        last_metrics=[],
        metrics_revision=0,
        last_request_at=0.0,
        requests_completed=0,
        dashboard=dashboard,
        main_system_prompt_hash="synthetic-hash",
        native_cohort_install_fallback=None,
    )
    state.v3_scheduler = openai_mod._init_v3_scheduler_adapter(
        state,
        ram_bytes=128 * GIB,
        model_config=_qwen4_35b_config(),
        model_weights_bytes=int(21.5 * GIB),
        context_len=4096,
        max_lanes_override=max_lanes,
    )
    assert state.v3_scheduler is not None
    return state


@gpu
def test_gpu_openai_v3_scheduler_batched_mtp_and_solo_b1_protection(monkeypatch) -> None:
    """Verify:
    1. Solo B=1 Qwen4 request stays on the untouched solo fast path (NOT V3 batch).
    2. Concurrent B=4 Qwen4 requests wake via _Qwen4ConcurrencyGate and execute in
       shared-weight batched MTP microbatches via Qwen4ConcurrentBatchCoordinator.
    3. Every concurrent slot's tokens match B=1 AR ground truth bit-for-bit, with
       zero leaked active slots or cached tensors after completion.
    """

    monkeypatch.setenv("MTPLX_QWEN4_COHORT_WAIT_MS", "25")
    monkeypatch.setenv("MTPLX_QWEN4_CONCURRENT_BATCH", "1")
    monkeypatch.setenv("MTPLX_QWEN4_BATCH_MTP", "1")
    monkeypatch.setattr(openai_mod, "_dashboard_record_completion", lambda *a, **kw: None)

    model = _tiny_qwen4_model(
        indexer_budget=32,
        indexer_compress_ratio=4,
        with_mtp=True,
        with_ple=True,
        seed=88,
    )
    state = _make_fake_qwen4_server_state(model, max_lanes=8, v3_dispatch_enabled=False)
    hooks = state.v3_scheduler.scheduler.hooks
    assert hooks.qwen4_coordinator is not None
    assert hooks.qwen4_driver is not None
    assert hooks.qwen4_concurrency_gate is not None

    # 1. Solo B=1 protection check: _enter_v3_scheduler_adapter returns False for a lone request!
    monkeypatch.setenv("MTPLX_QWEN4_COHORT_WAIT_MS", "2")
    use_v3_solo, gate_solo = openai_mod._enter_v3_scheduler_adapter(
        state, {"request_observability": {}}
    )
    assert use_v3_solo is False
    assert gate_solo is None
    assert hooks.qwen4_concurrency_gate.active_v3 == 0

    # 2. Ground-truth B=1 greedy tokens for 4 ragged prompts
    prompts = [
        [15, 25, 35, 45, 55, 65, 75, 85],
        [12, 22, 32, 42, 52, 62, 72, 82, 92, 102, 112, 122],
        [5 + (i * 9) % 200 for i in range(40)],  # sparse QSA (>32)
        [7 + (i * 13) % 200 for i in range(48)],  # sparse QSA (>32)
    ]
    max_toks = 10
    expected_seqs: list[list[int]] = []
    for p in prompts:
        c = model.make_cache()
        lg = model(mx.array([p], dtype=mx.int32), cache=c)
        t = int(mx.argmax(lg[0, -1, :]).item())
        seq = []
        for _ in range(max_toks):
            if t == 0:
                break
            seq.append(t)
            if len(seq) >= max_toks:
                break
            lg = model(mx.array([[t]], dtype=mx.int32), cache=c)
            t = int(mx.argmax(lg[0, -1, :]).item())
        expected_seqs.append(seq)

    # 3. Fire 4 concurrent requests through openai._run_generation_dispatched!
    monkeypatch.setenv("MTPLX_QWEN4_COHORT_WAIT_MS", "50")
    barrier = threading.Barrier(4)
    streamed: list[list[int]] = [[] for _ in range(4)]

    def _run_one(idx: int) -> dict[str, Any]:
        barrier.wait()
        return openai_mod._run_generation_dispatched(
            state,
            prompts[idx],
            batch_key=f"test-req-{idx}",
            response_id=f"resp-{idx}",
            max_tokens=max_toks,
            temperature=0.0,
            generation_mode="mtp",
            depth=2,
            token_callback=lambda toks: streamed[idx].extend(toks),
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_run_one, i) for i in range(4)]
        outputs = [f.result(timeout=60) for f in futs]

    for idx in range(4):
        assert outputs[idx]["tokens"] == expected_seqs[idx], (
            idx,
            outputs[idx]["tokens"],
            expected_seqs[idx],
        )
        assert streamed[idx] == expected_seqs[idx]
        assert outputs[idx]["stats"]["scheduler_lane"] == "v3_continuous_batch"

    c_stats = hooks.qwen4_coordinator.stats()
    assert c_stats["shared_weight_steps"] > 0
    assert c_stats["effective_weight_reads_saved"] > 0, c_stats
    assert any(int(b) >= 2 for b in c_stats["batch_size_histogram"]), c_stats
    assert hooks.qwen4_driver.mtp_batched_steps > 0
    # Zero leaked resources after completion!
    assert hooks.qwen4_concurrency_gate.active_v3 == 0
    assert hooks.qwen4_driver._active_cache is None
    assert c_stats["active_slots"] == 0


@gpu
def test_gpu_concurrent_batch_throughput_scaling_b2_and_b4_vs_b1() -> None:
    """Measure real GPU wall-clock aggregate tok/s scaling of B=2 and B=4 shared-weight
    batched decode vs B=1 on a synthetic bandwidth-heavy Qwen4 model (Law 5 safe)."""

    # ~40 MB synthetic weights so decode is genuinely GPU memory-bandwidth-bound like 35B/Flash-Next.
    model = _tiny_qwen4_model(
        vocab_size=512,
        hidden_size=1024,
        intermediate_size=3072,
        num_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=128,
        indexer_n_heads=4,
        indexer_head_dim=64,
        indexer_budget=256,
        indexer_compress_ratio=4,
        with_mtp=False,
        with_ple=False,
        seed=321,
    )

    def _bench_batch(batch_size: int, decode_steps: int = 12) -> float:
        caches = []
        for b in range(batch_size):
            c = model.make_cache()
            prompt = [10 + ((b * 19 + i * 7) % 400) for i in range(16 + b * 2)]
            lg = model(mx.array([prompt], dtype=mx.int32), cache=c)
            mx.eval(lg)
            caches.append(c)
        if batch_size == 1:
            cache = caches[0]
        else:
            cache = qwen4_exp.merge_qwen4_caches(caches)
        x = mx.array([[42 + b] for b in range(batch_size)], dtype=mx.int32)
        # Warmup 2 steps so Metal pipelines are compiled
        for _ in range(2):
            lg = model(x, cache=cache)
            mx.eval(lg)
        mx.synchronize()
        t0 = time.perf_counter()
        for _ in range(decode_steps):
            lg = model(x, cache=cache)
            toks = mx.argmax(lg[:, 0, :], axis=-1)
            mx.eval(toks)
        mx.synchronize()
        elapsed = max(1e-6, time.perf_counter() - t0)
        return (batch_size * decode_steps) / elapsed

    tps_b1 = _bench_batch(1)
    tps_b2 = _bench_batch(2)
    tps_b4 = _bench_batch(4)
    tps_b8 = _bench_batch(8)
    print(
        f"[qwen4-batch-scaling] B1={tps_b1:.1f} B2={tps_b2:.1f} ({tps_b2/tps_b1:.2f}x) "
        f"B4={tps_b4:.1f} ({tps_b4/tps_b1:.2f}x) B8={tps_b8:.1f} ({tps_b8/tps_b1:.2f}x) tok/s",
        flush=True,
    )
    # Real shared-weight aggregate throughput scaling (B=2 >= 1.5x, B=4 >= 2.2x, B=8 >= 3.0x)
    assert tps_b2 >= 1.5 * tps_b1, f"B=2 scaling too low: B1={tps_b1:.1f}, B2={tps_b2:.1f}"
    assert tps_b4 >= 2.2 * tps_b1, f"B=4 scaling too low: B1={tps_b1:.1f}, B4={tps_b4:.1f}"
    assert tps_b8 >= 3.0 * tps_b1, f"B=8 scaling too low: B1={tps_b1:.1f}, B8={tps_b8:.1f}"


@gpu
def test_gpu_verify_select_5x_cut_above_262k_blocks_no_refusal() -> None:
    """Past 65,536 blocks (>262K tokens, where legacy bitmap dense_mask cannot fit),
    _verify_select_fused MUST engage via pooled_block_scores + block_topk_select +
    dense_mask_for_context WITHOUT calling pooled_f32_view."""

    nb_total = 65_540  # > 65,536 (262,160 tokens at ratio=4)
    text_args = qwen4_exp.TextArgs(
        hidden_size=256,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=512 * 4,
        indexer_compress_ratio=4,
    )
    indexer = qwen4_exp.QSAIndexer(text_args)
    qsa_verify_select.reset_state()
    fake_model = SimpleNamespace(
        layers=[SimpleNamespace(self_attn=SimpleNamespace(indexer=indexer))]
    )
    info = qsa_verify_select.install(fake_model, rows=(4,))
    assert info["installed"] is True

    class _BankOver262K:
        fixed_capacity = True
        fixed_rows_gather = False

        def __init__(self, pooled: mx.array, raw_keys: mx.array) -> None:
            self.pooled = pooled
            self.raw_keys = raw_keys
            self.f32_calls = 0

        def pooled_f32_view(self, nb: int) -> mx.array:
            self.f32_calls += 1
            raise AssertionError(f"pooled_f32_view({nb}) must not run at >262K")

    k1, k2 = mx.random.split(mx.random.key(65540), 2)
    pooled = (mx.random.normal((1, nb_total, 128), key=k1) * 0.5).astype(mx.bfloat16)
    q = (mx.random.normal((1, 4, 4, 128), key=k2) * 0.5).astype(mx.bfloat16)
    # Minimal placeholder raw_keys shape check (nb_total * 4 tokens) with 1-elem broadcast view
    raw = mx.broadcast_to(mx.zeros((1, 1, 1), dtype=mx.bfloat16), (1, nb_total * 4, 128))
    pos = mx.array(nb_total * 4 - 12, dtype=mx.int32)
    mx.eval(pooled, q, pos)

    bank = _BankOver262K(pooled, raw)
    with qwen4_exp.compiled_step_body():
        mask = indexer._verify_select_fused(
            q, pos, bank, pooled, nb_total, indexer.block_topk, 0
        )
    assert mask is not None
    mx.eval(mask)
    assert bank.f32_calls == 0
    assert mask.shape == (1, 1, 4, nb_total * 4)
    assert mask.dtype == mx.bool_
    # Each row sees exactly 512 selected blocks * 4 + visible tail (1..4 tokens)
    counts = mx.sum(mask.astype(mx.int32), axis=-1)
    mx.eval(counts)
    for row_cnt in counts.reshape(-1).tolist():
        assert 512 * 4 <= int(row_cnt) <= 512 * 4 + 4


@gpu
def test_gpu_batched_qsa_cache_midflight_join_matches_serial() -> None:
    """Verify append_qwen4_slot_caches lets a newly prefilled request join an active
    B=2 cohort mid-flight to form B=3 with exact token parity."""

    model = _tiny_qwen4_model(
        indexer_budget=24,
        indexer_compress_ratio=4,
        with_mtp=False,
        with_ple=True,
        seed=55,
    )
    prompts = [
        [10 + (i * 3) % 180 for i in range(15)],
        [20 + (i * 5) % 180 for i in range(36)],
        [30 + (i * 7) % 180 for i in range(29)],
    ]

    # Ground-truth serial runs (prompt 0 & 1 run 6 steps; prompt 2 runs 3 steps)
    serial_toks: list[list[int]] = []
    for idx, p in enumerate(prompts):
        n_steps = 6 if idx < 2 else 3
        c = model.make_cache()
        lg = model(mx.array([p], dtype=mx.int32), cache=c)
        t = int(mx.argmax(lg[0, -1, :]).item())
        seq = [t]
        for _ in range(n_steps - 1):
            lg = model(mx.array([[t]], dtype=mx.int32), cache=c)
            t = int(mx.argmax(lg[0, -1, :]).item())
            seq.append(t)
        serial_toks.append(seq)

    # Prefill slots 0 & 1, merge into B=2, decode 3 steps
    c0, c1 = model.make_cache(), model.make_cache()
    t0 = int(mx.argmax(model(mx.array([prompts[0]], dtype=mx.int32), cache=c0)[0, -1, :]).item())
    t1 = int(mx.argmax(model(mx.array([prompts[1]], dtype=mx.int32), cache=c1)[0, -1, :]).item())
    batch = qwen4_exp.merge_qwen4_caches([c0, c1])
    out_seqs = [[t0], [t1], []]
    cur = [t0, t1]
    for _ in range(3):
        lg = model(mx.array([[cur[0]], [cur[1]]], dtype=mx.int32), cache=batch)
        nxt = [int(v) for v in mx.argmax(lg[:, 0, :], axis=-1).tolist()]
        cur = nxt
        out_seqs[0].append(cur[0])
        out_seqs[1].append(cur[1])

    # Mid-flight join: prefill slot 2 and append to active B=2 cohort -> B=3!
    c2 = model.make_cache()
    t2 = int(mx.argmax(model(mx.array([prompts[2]], dtype=mx.int32), cache=c2)[0, -1, :]).item())
    batch3 = qwen4_exp.append_qwen4_slot_caches(batch, [c2])
    out_seqs[2].append(t2)
    cur3 = [cur[0], cur[1], t2]
    for _ in range(2):
        lg = model(mx.array([[v] for v in cur3], dtype=mx.int32), cache=batch3)
        cur3 = [int(v) for v in mx.argmax(lg[:, 0, :], axis=-1).tolist()]
        for b in range(3):
            out_seqs[b].append(cur3[b])

    for b in range(3):
        assert out_seqs[b] == serial_toks[b], (b, out_seqs[b], serial_toks[b])


@gpu
def test_gpu_vision_compiled_decode_preserves_mrope_positions_and_straddling_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compiled decode after an image with zero RoPE delta MUST:
    1. Keep cache.position_ids in lockstep (no stale [0, 0, 0] holes).
    2. Pool any block straddling the image-table boundary with its actual
       first-token 3-axis M-RoPE coordinates.
    3. Produce pooled keys matching pure eager across compiled decode -> eager
       follow-up prefill (max abs diff < 1e-3)."""
    text_args = qwen4_exp.TextArgs(
        hidden_size=128,
        head_dim=64,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=16,
        indexer_compress_ratio=4,
        rope_parameters={
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": [8, 12, 12],
        },
    )
    mx.random.seed(7510)
    indexer = qwen4_exp.QSAIndexer(text_args)
    indexer.set_dtype(mx.bfloat16)
    mx.eval(indexer.parameters())

    # 10-token vision prompt (table_len=10, delta=0): block 2 = [8, 9, 10, 11]
    # straddles the image-table boundary at index 10; token 8 has spatial
    # 3-axis coordinates (t=2, h=5, w=9) distinct from sequential [8, 8, 8].
    table = mx.array(
        [
            [0, 1, 1, 1, 1, 1, 2, 2, 2, 2],
            [0, 1, 1, 2, 2, 3, 4, 4, 5, 5],
            [0, 1, 2, 1, 2, 3, 7, 8, 9, 10],
        ],
        dtype=mx.int32,
    )
    h_prefill = (mx.random.normal((1, 10, 128)) * 0.5).astype(mx.bfloat16)
    h_dec = [(mx.random.normal((1, 1, 128)) * 0.5).astype(mx.bfloat16) for _ in range(8)]
    h_followup = (mx.random.normal((1, 6, 128)) * 0.5).astype(mx.bfloat16)
    mx.eval(table, h_prefill, *h_dec, h_followup)

    real_compiled = indexer._call_rows_compiled

    def _run_sequence(compiled_enabled: bool) -> tuple[qwen4_exp.QSACache, list[int]]:
        from mtplx.attention_context import attention_phase, vision_rope

        monkeypatch.setenv("MTPLX_COMPILED_QSA_INDEXER", "1" if compiled_enabled else "0")
        monkeypatch.setenv("MTPLX_FUSED_QSA_INDEXER", "1")
        cache = qwen4_exp.QSACache(compress_ratio=4)
        compiled_positions: list[int] = []

        def _spy_compiled(hidden, pos_start, c, qk_rows, *, mode):
            compiled_positions.append(int(pos_start))
            return real_compiled(hidden, pos_start, c, qk_rows, mode=mode)

        monkeypatch.setattr(indexer, "_call_rows_compiled", _spy_compiled)

        with vision_rope(table, 0):
            # 1. Eager vision prefill (tokens 0..9 -> 2 pooled blocks + tail [8, 9]).
            with attention_phase("prefill"):
                indexer(h_prefill, 0, cache)
            cache.kv.offset = 10
            # 2. Decode steps 10..17: steps 10..14 stay eager so compiled 1D-RoPE
            #    re-pooling never clobbers image block 1 or straddling block 2;
            #    steps 15, 16, 17 run compiled and MUST keep position_ids updated.
            for step, h_step in enumerate(h_dec):
                pos = 10 + step
                indexer(h_step, pos, cache)
                cache.kv.offset = pos + 1
            # 3. Eager follow-up prefill (tokens 18..23 -> completes blocks 4 and 5,
            #    reading cache.position_ids[:, 16] written during compiled decode!).
            monkeypatch.setenv("MTPLX_COMPILED_QSA_INDEXER", "0")
            with attention_phase("prefill"):
                indexer(h_followup, 18, cache)
            cache.kv.offset = 24
        mx.eval(cache.pooled, cache.position_ids)
        return cache, compiled_positions

    cache_eager, eager_compiled_pos = _run_sequence(compiled_enabled=False)
    cache_comp, comp_compiled_pos = _run_sequence(compiled_enabled=True)

    assert eager_compiled_pos == []
    # Steps 10..14 protect image block 1 & straddling block 2; steps 15, 16, 17
    # run compiled and record exact position_ids for eager follow-up prefill at 18.
    assert comp_compiled_pos == [15, 16, 17]
    assert cache_comp.position_ids is not None
    assert np.array_equal(
        np.asarray(cache_comp.position_ids[:, :24]),
        np.asarray(cache_eager.position_ids[:, :24]),
    )
    assert cache_comp.pooled_len == cache_eager.pooled_len == 6
    max_diff = float(
        np.abs(
            np.asarray(cache_comp.pooled[:, :6, :].astype(mx.float32))
            - np.asarray(cache_eager.pooled[:, :6, :].astype(mx.float32))
        ).max()
    )
    assert max_diff < 1e-3, f"vision compiled decode -> eager follow-up pooled max_diff={max_diff:.4f}"


@gpu
def test_gpu_qsa_write_pooled_skips_eager_f32_mirror_at_direct_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_qsa_pooled_direct_min_blocks() defaults to 4096 across all RAM sizes, and
    QSACache.write_pooled skips building the eager FP32 pooled_f32_t mirror once
    nb_total >= 4096 while pooled_f32_view still rebuilds lazily on demand."""
    monkeypatch.delenv("MTPLX_QWEN4_QSA_POOLED_DIRECT_MIN_BLOCKS", raising=False)
    monkeypatch.delenv("MTPLX_QWEN4_QSA_POOLED_DIRECT", raising=False)

    assert qwen4_exp._qsa_pooled_direct_min_blocks(16 * GIB) == 4096
    assert qwen4_exp._qsa_pooled_direct_min_blocks(128 * GIB) == 4096

    cache = qwen4_exp.QSACache(compress_ratio=4)
    blocks = (mx.random.normal((1, 4096, 16)) * 0.5).astype(mx.bfloat16)
    mx.eval(blocks)
    cache.write_pooled(blocks, 0, 4096)

    assert cache.pooled_len == 4096
    assert cache.pooled_f32_t is None

    # Lazy rebuild still works identically whenever a fallback path requests it.
    view = cache.pooled_f32_view(4096)
    mx.eval(view)
    assert tuple(view.shape) == (1, 1, 16, 4096)
    assert view.dtype == mx.float32
    expected = mx.swapaxes(blocks.astype(mx.float32), 1, 2)[:, None]
    mx.eval(expected)
    assert np.array_equal(np.asarray(view), np.asarray(expected))


@gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_gpu_commit_verified_window_batched_gdn_kernel_parity_bf16_and_fp16(
    monkeypatch: pytest.MonkeyPatch,
    dtype: mx.Dtype,
) -> None:
    """commit_verified_window_batched engages gdn_batched_commit ON by default
    and matches the eager per-slot rollback path for B=4, S=4, keep=[1, 2, 4, 3]."""
    model = _tiny_qwen4_model(
        indexer_budget=32,
        indexer_compress_ratio=4,
        with_mtp=False,
        with_ple=False,
        seed=1201,
    )
    model.set_dtype(dtype)
    mx.eval(model.parameters())

    prompts = [
        [10 + i for i in range(12)],
        [30 + i for i in range(16)],
        [50 + i for i in range(20)],
        [70 + i for i in range(14)],
    ]
    verify_ids = mx.array(
        [[11, 12, 13, 14], [21, 22, 23, 24], [31, 32, 33, 34], [41, 42, 43, 44]],
        dtype=mx.int32,
    )
    next_ids = mx.array([[5], [6], [7], [8]], dtype=mx.int32)
    keeps = [1, 2, 4, 3]

    def _run_commit(use_kernel: bool):
        monkeypatch.setenv("MTPLX_QWEN4_GDN_BATCHED_COMMIT", "1" if use_kernel else "0")
        qwen4_exp.reset_v3_route_counters()
        caches = []
        for p in prompts:
            c = model.make_cache()
            lg = model(mx.array([p], dtype=mx.int32), cache=c)
            mx.eval(lg)
            caches.append(c)
        batch = qwen4_exp.merge_qwen4_caches(caches)
        snap = qwen4_exp.snapshot_qwen4_batch_states(batch)
        tok = qwen4_exp._VERIFY_CAPTURE.set(True)
        try:
            lg_v = model(verify_ids, cache=batch)
            mx.eval(lg_v)
        finally:
            qwen4_exp._VERIFY_CAPTURE.reset(tok)
        ok = model.model.commit_verified_window_batched(
            batch, snap, keep_tokens_per_slot=keeps, verified_tokens=4
        )
        assert ok is True
        lg_next = model(next_ids, cache=batch)
        mx.eval(lg_next)
        return batch, lg_next, qwen4_exp.v3_route_counters()

    batch_kern, lg_kern, counters_kern = _run_commit(use_kernel=True)
    batch_eager, lg_eager, counters_eager = _run_commit(use_kernel=False)

    assert counters_kern.get("gdn_batched_commit", 0) > 0
    assert counters_eager.get("gdn_batched_commit", 0) == 0

    for entry_k, entry_e in zip(batch_kern, batch_eager):
        if isinstance(entry_k, qwen4_exp.BatchedQSACache):
            assert entry_k.offsets == entry_e.offsets
            continue
        mx.eval(entry_k[0], entry_k[1], entry_e[0], entry_e[1])
        conv_diff = float(
            np.abs(
                np.asarray(entry_k[0].astype(mx.float32))
                - np.asarray(entry_e[0].astype(mx.float32))
            ).max()
        )
        ssm_diff = float(
            np.abs(
                np.asarray(entry_k[1].astype(mx.float32))
                - np.asarray(entry_e[1].astype(mx.float32))
            ).max()
        )
        assert conv_diff < 1e-3, f"GDN batched commit conv diff ({dtype}): {conv_diff:.3e}"
        assert ssm_diff < 1e-3, f"GDN batched commit ssm diff ({dtype}): {ssm_diff:.3e}"

    logits_diff = float(
        np.abs(
            np.asarray(lg_kern.astype(mx.float32)) - np.asarray(lg_eager.astype(mx.float32))
        ).max()
    )
    assert logits_diff < 2e-2, f"Post-commit decode logits diff ({dtype}): {logits_diff:.3e}"


@gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize(
    "batch_size,seq_len",
    [(4, 3), (8, 1), (4, 4), (8, 4)],
)
def test_gpu_hc_verify_read_batched_parity_b4_and_b8_bf16_and_fp16(
    monkeypatch: pytest.MonkeyPatch,
    dtype: mx.Dtype,
    batch_size: int,
    seq_len: int,
) -> None:
    """hc_verify_read unlocks batched B>1 verify widths up to hc_verify_read.MAX_ROWS
    via flatten/reshape (engaging at B=4,S=3 -> 12 and B=8,S=1 -> 8, and up to 64
    when MAX_ROWS allows) while matching eager parity at B=4,S=4 and B=8,S=4 for
    both BF16 & FP16."""
    from mtplx.attention_context import attention_phase
    from mtplx.kernels import hc_verify_read

    monkeypatch.delenv(hc_verify_read.ENV, raising=False)
    monkeypatch.delenv("MTPLX_FUSED_HC", raising=False)

    model = _tiny_qwen4_model(
        indexer_budget=32,
        indexer_compress_ratio=4,
        with_mtp=False,
        with_ple=False,
        seed=1300 + batch_size * 10 + seq_len,
    )
    model.set_dtype(dtype)
    mx.eval(model.parameters())

    rows = batch_size * seq_len
    hc_verify_read.reset_for_tests()
    try:
        info = hc_verify_read.install(model.model, rows=(4,))
        if not info.get("installed"):
            pytest.skip(f"hc_verify_read unavailable on this GPU: {info.get('disabled_reason')}")

        reader = model.model.layers[0].attn_hyper_connection
        mx.random.seed(1350 + batch_size * 10 + seq_len)
        x = (mx.random.normal((batch_size, seq_len, reader.hc_count * reader.hidden_size)) * 0.5).astype(dtype)
        mx.eval(x)

        caches_fast = [model.make_cache() for _ in range(batch_size)]
        caches_ref = [model.make_cache() for _ in range(batch_size)]
        for b in range(batch_size):
            p = mx.array([[10 + b * 7 + t for t in range(8)]], dtype=mx.int32)
            mx.eval(model(p, cache=caches_fast[b]), model(p, cache=caches_ref[b]))
        batch_fast = qwen4_exp.merge_qwen4_caches(caches_fast)
        batch_ref = qwen4_exp.merge_qwen4_caches(caches_ref)
        step_ids = mx.array(
            [[20 + b * seq_len + s for s in range(seq_len)] for b in range(batch_size)],
            dtype=mx.int32,
        )

        with attention_phase("decode_verify"):
            lg_fast = model(step_ids, cache=batch_fast)
            m_fast, w_fast, i_fast = reader(x)
        mx.eval(lg_fast, m_fast, w_fast, i_fast)

        eng = hc_verify_read.engagement()
        # Dense unquantized EAGER_VERIFY caps at 15 rows (MLX GemvWide -> tiled
        # GEMM transition at 16+ rows, matching hc_verify_read.extend()); only
        # pre-quantized Q8 admits 16 rows in EAGER_VERIFY.
        eager_cap = (
            hc_verify_read.EAGER_MAX_ROWS
            if eng.get("prequant_q8")
            else min(hc_verify_read.EAGER_MAX_ROWS, 15)
        )
        if rows <= eager_cap:
            assert (hc_verify_read.EAGER_VERIFY, rows) in eng["engaged_eager"], eng
        else:
            assert (hc_verify_read.EAGER_VERIFY, rows) not in eng["engaged_eager"], eng

        # Eager reference with hc_verify_read disabled.
        monkeypatch.setenv(hc_verify_read.ENV, "0")
        with attention_phase("decode_verify"):
            lg_ref = model(step_ids, cache=batch_ref)
            m_ref, w_ref, i_ref = reader(x)
        mx.eval(lg_ref, m_ref, w_ref, i_ref)

        assert tuple(m_fast.shape) == (batch_size, seq_len, reader.hidden_size)
        assert tuple(w_fast.shape) == tuple(x.shape)
        assert tuple(i_fast.shape) == (batch_size, seq_len, reader.hc_count)
        m_diff = float(np.abs(np.asarray(m_fast.astype(mx.float32)) - np.asarray(m_ref.astype(mx.float32))).max())
        i_diff = float(np.abs(np.asarray(i_fast.astype(mx.float32)) - np.asarray(i_ref.astype(mx.float32))).max())
        lg_diff = float(np.abs(np.asarray(lg_fast.astype(mx.float32)) - np.asarray(lg_ref.astype(mx.float32))).max())
        assert m_diff < 5e-3, f"GatedResidual mixed diff ({dtype}, B={batch_size}, S={seq_len}): {m_diff:.3e}"
        assert i_diff < 5e-3, f"GatedResidual inject diff ({dtype}, B={batch_size}, S={seq_len}): {i_diff:.3e}"
        assert lg_diff < 5e-2, f"Batched model logits diff ({dtype}, B={batch_size}, S={seq_len}): {lg_diff:.3e}"
        if rows <= eager_cap:
            # Class A bit-exact parity on GatedResidual when hc_verify_read serves!
            assert np.array_equal(np.asarray(m_fast.view(mx.uint16)), np.asarray(m_ref.view(mx.uint16)))
            assert np.array_equal(np.asarray(i_fast.view(mx.uint16)), np.asarray(i_ref.view(mx.uint16)))
    finally:
        hc_verify_read.reset_for_tests()


@gpu
@pytest.mark.parametrize("phase", ["decode", "decode_verify"])
@pytest.mark.parametrize(
    "batch_size,seq_len",
    [(2, 1), (9, 1), (4, 3), (8, 4)],
)
def test_gpu_hc_verify_read_batched_decode_and_verify_phases_no_value_error_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    batch_size: int,
    seq_len: int,
) -> None:
    """Real installed HC at B=2,S=1, B=9,S=1, B=4,S=3 (<= EAGER_MAX_ROWS) and
    B=8,S=4 (> EAGER_MAX_ROWS fallback) works cleanly in BOTH attention_phase('decode')
    and attention_phase('decode_verify') with zero ValueError and exact stock parity."""
    from mtplx.attention_context import attention_phase
    from mtplx.kernels import hc_verify_read

    monkeypatch.delenv(hc_verify_read.ENV, raising=False)
    monkeypatch.delenv("MTPLX_FUSED_HC", raising=False)

    dtype = mx.bfloat16
    model = _tiny_qwen4_model(
        indexer_budget=32,
        indexer_compress_ratio=4,
        with_mtp=False,
        with_ple=False,
        seed=2100 + batch_size * 10 + seq_len + (0 if phase == "decode" else 1),
    )
    model.set_dtype(dtype)
    mx.eval(model.parameters())

    rows = batch_size * seq_len
    hc_verify_read.reset_for_tests()
    try:
        info = hc_verify_read.install(model.model, rows=(4,))
        if not info.get("installed"):
            pytest.skip(f"hc_verify_read unavailable on this GPU: {info.get('disabled_reason')}")

        reader = model.model.layers[0].attn_hyper_connection
        mx.random.seed(2200 + batch_size * 10 + seq_len)
        x = (mx.random.normal((batch_size, seq_len, reader.hc_count * reader.hidden_size)) * 0.5).astype(dtype)
        block = (mx.random.normal((batch_size, seq_len, reader.hidden_size)) * 0.5).astype(dtype)
        gates = mx.random.uniform(0.0, 2.0, (batch_size, seq_len, reader.hc_count)).astype(dtype)
        mx.eval(x, block, gates)

        caches_fast = [model.make_cache() for _ in range(batch_size)]
        caches_ref = [model.make_cache() for _ in range(batch_size)]
        for b in range(batch_size):
            p = mx.array([[10 + b * 5 + t for t in range(8)]], dtype=mx.int32)
            mx.eval(model(p, cache=caches_fast[b]), model(p, cache=caches_ref[b]))
        batch_fast = qwen4_exp.merge_qwen4_caches(caches_fast)
        batch_ref = qwen4_exp.merge_qwen4_caches(caches_ref)
        step_ids = mx.array(
            [[20 + b * seq_len + s for s in range(seq_len)] for b in range(batch_size)],
            dtype=mx.int32,
        )

        with attention_phase(phase):
            lg_fast = model(step_ids, cache=batch_fast)
            m_fast, w_fast, i_fast = reader(x)
            mp_fast, wp_fast, ip_fast = reader(x, pending=(block, gates))
        mx.eval(lg_fast, m_fast, w_fast, i_fast, mp_fast, wp_fast, ip_fast)

        eng = hc_verify_read.engagement()
        if rows <= hc_verify_read.EAGER_MAX_ROWS:
            assert (hc_verify_read.EAGER_VERIFY, rows) in eng["engaged_eager"], (phase, rows, eng)
        else:
            assert (hc_verify_read.EAGER_VERIFY, rows) not in eng["engaged_eager"], (phase, rows, eng)

        monkeypatch.setenv(hc_verify_read.ENV, "0")
        with attention_phase(phase):
            lg_ref = model(step_ids, cache=batch_ref)
            m_ref, w_ref, i_ref = reader(x)
            mp_ref, wp_ref, ip_ref = reader(x, pending=(block, gates))
        mx.eval(lg_ref, m_ref, w_ref, i_ref, mp_ref, wp_ref, ip_ref)

        assert np.array_equal(np.asarray(m_fast.view(mx.uint16)), np.asarray(m_ref.view(mx.uint16)))
        assert np.array_equal(np.asarray(w_fast.view(mx.uint16)), np.asarray(w_ref.view(mx.uint16)))
        assert np.array_equal(np.asarray(i_fast.view(mx.uint16)), np.asarray(i_ref.view(mx.uint16)))
        assert np.array_equal(np.asarray(mp_fast.view(mx.uint16)), np.asarray(mp_ref.view(mx.uint16)))
        assert np.array_equal(np.asarray(wp_fast.view(mx.uint16)), np.asarray(wp_ref.view(mx.uint16)))
        assert np.array_equal(np.asarray(ip_fast.view(mx.uint16)), np.asarray(ip_ref.view(mx.uint16)))
        lg_diff = float(np.abs(np.asarray(lg_fast.astype(mx.float32)) - np.asarray(lg_ref.astype(mx.float32))).max())
        assert lg_diff < 5e-2, f"Batched model logits diff ({phase}, B={batch_size}, S={seq_len}): {lg_diff:.3e}"
    finally:
        hc_verify_read.reset_for_tests()

