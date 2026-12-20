# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive verification suite for W2-CONCURRENCY-1M:

1. 1M context (4K -> 32K -> 64K -> 128K -> 262K -> 1,048,576 tokens) Metal
   grid (<= 65,535) and 64-bit size_t offset safety across QSA & PLE kernels.
2. Long-context O(T) bottleneck elimination (fused BF16-direct pooled block
   scoring + hierarchical chunked top-k + 1M chunked dense mask).
3. Batched concurrency (B = 1, 2, 4, 8, 16) across QSA dense verify, QSA
   rows-gather attention (incl. Qwen4-27B GQA=6, 35B-A3B GQA=8, Flash-Next
   GQA=12), PLE fast decode/post-gather, and V3 scheduler coordination.
4. Rock-solid SSD n-gram (PLE) multi-shard memmap, thread-safe fixed-memory
   FlatPLEHotCache, close/reopen lifecycle, and revision-drift detection.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mtplx.batching.v3_scheduler import (
    Qwen4ConcurrentBatchCoordinator,
    Qwen4SlotExecutionState,
    V3ContinuousScheduler,
    V3DecodeStepResult,
    V3PrefillStepResult,
    V3RequestSpec,
    V3SchedulerConfig,
    V3ServerSchedulerAdapter,
)
from mtplx.engine.contracts import DecisionCommit, StopReason
from mtplx.kernels import (
    ple_fast_decode,
    qsa_dense_verify_fused,
    qsa_rows_attend,
    qsa_verify_select,
)
from mtplx.memory_plan import GIB, ModelMemoryProfile, plan_unified_admission
from mtplx.models.qwen4_exp import (
    NGramEmbedding,
    PLELayer,
    _SidecarGather,
)
from mtplx.ple_row_gather import PLEBudgetManager, SegmentedPLETable


CONTEXT_LADDER = (4096, 32768, 65536, 131072, 262144, 1_048_576)

QWEN4_GEOMETRIES = (
    # (name, heads, kv_heads, head_dim, qsa_layers, expected_score_heads)
    ("Qwen4-35B-A3B", 32, 4, 256, 10, 4),
    ("Qwen3.8-Flash-Next", 24, 2, 256, 12, 4),
    ("Qwen4-27B", 24, 4, 256, 16, 3),
    ("Qwen4-4B", 16, 4, 256, 9, 4),
)


def _gpu_available() -> bool:
    return bool(mx.metal.is_available() and mx.default_device() == mx.gpu)


# ---------------------------------------------------------------------------
# 1. Pure-CPU 1M Context Grid & 64-Bit Addressing Proofs (4K .. 1M)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ctx_len", CONTEXT_LADDER)
@pytest.mark.parametrize("batch_size", (1, 2, 4, 8, 16))
def test_1m_dispatch_geometry_all_kernels_within_metal_65535_limit(
    ctx_len: int,
    batch_size: int,
) -> None:
    for name, heads, kv_heads, dim, n_qsa, exp_hpt in QWEN4_GEOMETRIES:
        for rows in (1, 4, 8, 16):
            dense_geo = qsa_dense_verify_fused.qsa_dense_verify_dispatch_geometry(
                batch_size=batch_size,
                rows=rows,
                heads_q=heads,
                heads_kv=kv_heads,
                kv_capacity=ctx_len,
                head_dim=dim,
            )
            assert dense_geo["fits_metal_grid_limits"], f"{name} dense failed: {dense_geo}"
            assert dense_geo["max_tg_dim"] <= 65535
            if ctx_len >= 32768 and batch_size == 1 and rows == 1:
                assert dense_geo["n_splits"] >= 16

            sel_geo = qsa_verify_select.verify_select_dispatch_geometry(
                batch_size=batch_size,
                rows=rows,
                context_tokens=ctx_len,
                heads=4,
                head_dim=dim,
                ratio=4,
                topk=512,
                n_qsa_layers=n_qsa,
            )
            assert sel_geo["within_metal_grid_limit"], f"{name} select failed: {sel_geo}"
            assert sel_geo["max_grid_dim_tgs"] <= 65535
            # Fused BF16-direct pooled_block_scores eliminates >5x DRAM bandwidth at S=4.
            if rows == 4:
                assert sel_geo["bandwidth_reduction_x"] >= 5.0

            rows_geo = qsa_rows_attend.rows_attend_dispatch_geometry(
                batch_size=batch_size,
                heads=heads,
                kv_heads=kv_heads,
                rows=rows,
                capacity=ctx_len,
                dim=dim,
                topk=512,
                ratio=4,
                n_qsa_layers=n_qsa,
            )
            assert rows_geo["within_metal_grid_limit"], f"{name} rows_attend failed: {rows_geo}"
            assert rows_geo["score_heads_per_thread"] == exp_hpt
            assert rows_geo["uses_size_t_offsets"] is True

            ple_geo = ple_fast_decode.ple_dispatch_geometry(
                batch_size=batch_size,
                seq_len=rows,
                ngram_heads=16,
                head_dim=128,
                hc_count=4,
                hidden_size=2048,
                bits=4,
                group_size=32,
                hot_cache_rows=16384,
            )
            assert ple_geo["within_metal_grid_limit"], f"{name} ple failed: {ple_geo}"
            assert ple_geo["batched_eligible"] is True
            assert ple_geo["hot_cache_fixed_bytes"] < 4 * 1024 * 1024


def test_1m_64bit_offset_proof_and_early_context_skip_on_1m_bank() -> None:
    # At B=16, Hkv=4, T=1M, D=256, max KV element offset is ~16.9B > int32 max (2.14B)
    # and even > uint32 max (4.29B). Verify both dense and rows-attend flag size_t addressing.
    dense_1m_b16 = qsa_dense_verify_fused.qsa_dense_verify_dispatch_geometry(
        batch_size=16, rows=4, heads_q=32, heads_kv=4, kv_capacity=1_048_576, head_dim=256
    )
    assert dense_1m_b16["requires_64bit_offsets"] is True
    assert dense_1m_b16["kv_total_elems"] > (1 << 32)
    assert dense_1m_b16["fits_metal_grid_limits"] is True

    rows_1m_b16 = qsa_rows_attend.rows_attend_dispatch_geometry(
        batch_size=16, heads=32, kv_heads=4, rows=4, capacity=1_048_576, dim=256
    )
    assert rows_1m_b16["exceeds_int32_element_index"] is True
    assert rows_1m_b16["max_kv_element_offset"] > (1 << 32)
    assert rows_1m_b16["uses_size_t_offsets"] is True

    # On a pre-allocated 1M fixed bank at 4K visible context, pooled_block_scores skips
    # DRAM key loads for all 99.6% invisible blocks -> >100x DRAM traffic reduction!
    sel_early = qsa_verify_select.verify_select_dispatch_geometry(
        batch_size=1,
        rows=4,
        context_tokens=1_048_576,
        visible_tokens=4096,
        heads=4,
        head_dim=256,
        ratio=4,
        topk=512,
        n_qsa_layers=10,
    )
    assert sel_early["bandwidth_reduction_x"] >= 100.0

    # Chunked dense mask word count is always >= 1 even for large pooling ratios.
    for ratio in (4, 8, 16, 32, 64):
        geo = qsa_verify_select.verify_select_dispatch_geometry(
            batch_size=1, rows=4, context_tokens=1_048_576, ratio=ratio
        )
        assert geo["dense_mask_chunk_words"] >= 1
        assert geo["within_metal_grid_limit"] is True

    # Extreme PLE dequantize (1M tokens x 16 heads = 16M rows) stays <= 65,535 TGs.
    ple_extreme = ple_fast_decode.ple_dispatch_geometry(
        batch_size=1, seq_len=1_048_576, ngram_heads=16, head_dim=128
    )
    assert ple_extreme["dequant_tgs"][0] <= 65535


def test_1m_memory_plan_lane_admission_qwen4_35b_and_flash_next() -> None:
    lt_35b = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)]
    lt_flash = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(48)]
    prof_35b = ModelMemoryProfile(
        model_weights_bytes=int(21.5 * (1024**3)),
        config={
            "model_type": "qwen4_exp",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "layer_types": lt_35b,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
        },
        profile_digest="qwen4-35b-a3b-lossless",
        fused_qsa_sparse_flash=True,
    )
    prof_flash = ModelMemoryProfile(
        model_weights_bytes=int(18.0 * (1024**3)),
        config={
            "model_type": "qwen4_exp",
            "hidden_size": 2048,
            "num_hidden_layers": 48,
            "layer_types": lt_flash,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
        },
        profile_digest="qwen3.8-flash-next-lossless",
        fused_qsa_sparse_flash=True,
    )
    for prof, min_128k, min_1m_lossless, min_1m_smode in (
        (prof_35b, 10, 1, 2),
        (prof_flash, 16, 2, 3),
    ):
        # 128 GB M5 Max: 16 lanes at 4K..64K, high concurrency at 128K, and 1M admitted!
        lanes_128 = []
        cfg_lossless_1m = None
        for ctx in CONTEXT_LADDER:
            cfg = V3SchedulerConfig.from_memory_plan(
                ram_gb=128, model_profile=prof, context_len=ctx
            )
            lanes_128.append(cfg.planner_recommended_lanes)
            cfg_lossless_1m = cfg
            assert cfg.max_lanes >= 1
        assert cfg_lossless_1m is not None
        assert cfg_lossless_1m.admission_budget is not None
        assert lanes_128[0] == 64
        assert lanes_128[3] >= min_128k  # 128K
        assert lanes_128[-1] >= min_1m_lossless  # 1M lossless
        # Lane recommendation must be monotonically non-increasing with context length.
        assert lanes_128 == sorted(lanes_128, reverse=True)

        # Default QSA S-Mode keeps runtime tiered KV quant OFF, so admission
        # charges honest full-width KV and equal auxiliary/per-slot bytes
        # unless compressed KV (kv_mode="rot_int8") is explicitly requested.
        cfg_smode_1m = V3SchedulerConfig.from_memory_plan(
            ram_gb=128,
            model_profile=prof,
            context_len=1_048_576,
            compute_mode="smode_std",
        )
        assert cfg_smode_1m.admission_budget is not None
        assert cfg_smode_1m.admission_budget.admitted is True
        assert (
            cfg_smode_1m.admission_budget.kv_bytes_per_token_effective
            == cfg_lossless_1m.admission_budget.kv_bytes_per_token_effective
        )
        assert (
            cfg_smode_1m.admission_budget.qsa_aux_bytes_per_token
            == cfg_lossless_1m.admission_budget.qsa_aux_bytes_per_token
        )
        assert (
            cfg_smode_1m.admission_budget.per_slot_bytes
            == cfg_lossless_1m.admission_budget.per_slot_bytes
        )
        assert cfg_smode_1m.planner_recommended_lanes == lanes_128[-1]
        over_smode_1m = plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=prof,
            context_len=1_048_576,
            lanes=cfg_smode_1m.planner_recommended_lanes + 1,
            compute_mode="smode_std",
            chunk_size=cfg_smode_1m.prefill_chunk_tokens,
        )
        assert over_smode_1m.admitted is False
        assert over_smode_1m.total_projected_peak_bytes > over_smode_1m.usable_engine_bytes

        # Explicit compressed KV opt-in (kv_mode="rot_int8") unlocks the full
        # compressed 1M lane capacity while still refusing the next over-budget lane.
        cfg_smode_rot8_1m = V3SchedulerConfig.from_memory_plan(
            ram_gb=128,
            model_profile=prof,
            context_len=1_048_576,
            compute_mode="smode_std",
            kv_mode="rot_int8",
        )
        assert cfg_smode_rot8_1m.admission_budget is not None
        assert cfg_smode_rot8_1m.admission_budget.admitted is True
        assert (
            cfg_smode_rot8_1m.admission_budget.kv_bytes_per_token_effective
            < cfg_lossless_1m.admission_budget.kv_bytes_per_token_effective
        )
        assert cfg_smode_rot8_1m.planner_recommended_lanes >= min_1m_smode
        over_smode_rot8_1m = plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=prof,
            context_len=1_048_576,
            lanes=cfg_smode_rot8_1m.planner_recommended_lanes + 1,
            compute_mode="smode_std",
            kv_mode="rot_int8",
            chunk_size=cfg_smode_rot8_1m.prefill_chunk_tokens,
        )
        assert over_smode_rot8_1m.admitted is False
        assert over_smode_rot8_1m.total_projected_peak_bytes > over_smode_rot8_1m.usable_engine_bytes

        # 256 GB M5 Ultra admits even more lanes at 1M.
        cfg_256_1m = V3SchedulerConfig.from_memory_plan(
            ram_gb=256, model_profile=prof, context_len=1_048_576
        )
        assert cfg_256_1m.planner_recommended_lanes > lanes_128[-1]


# ---------------------------------------------------------------------------
# 2. Tiny Synthetic GPU Parity: QSA Dense Verify & Fused QK-Norm+MRoPE (B=1..8)
# ---------------------------------------------------------------------------


def _ref_causal_sdpa_batched(
    q: mx.array,
    k_cache: mx.array,
    v_cache: mx.array,
    gate: mx.array,
    kv_lens: list[int],
    scale: float,
) -> mx.array:
    B, Hq, M, D = (int(x) for x in q.shape)
    Hkv = int(k_cache.shape[1])
    gqa = Hq // Hkv
    outs = []
    for b in range(B):
        kv_len = int(kv_lens[b])
        qb = q[b : b + 1].astype(mx.float32)  # [1, Hq, M, D]
        kb = k_cache[b : b + 1, :, :kv_len, :].astype(mx.float32)  # [1, Hkv, kv_len, D]
        vb = v_cache[b : b + 1, :, :kv_len, :].astype(mx.float32)
        if gqa > 1:
            kb = mx.repeat(kb, gqa, axis=1)
            vb = mx.repeat(vb, gqa, axis=1)
        scores = mx.matmul(qb, mx.swapaxes(kb, -1, -2)) * float(scale)
        q_idx = (kv_len - M) + mx.arange(M, dtype=mx.int32)[:, None]
        k_idx = mx.arange(kv_len, dtype=mx.int32)[None, :]
        mask = k_idx <= q_idx
        scores = mx.where(mask[None, None, :, :], scores, mx.array(-mx.inf, dtype=mx.float32))
        probs = mx.softmax(scores, axis=-1)
        ob = mx.matmul(probs, vb).astype(q.dtype)  # [1, Hq, M, D]
        ob = mx.swapaxes(ob, 1, 2).reshape(1, M, Hq * D)
        gb = gate[b : b + 1]  # [1, M, Hq * D]
        ob = ob * mx.sigmoid(gb)
        outs.append(ob)
    return mx.concatenate(outs, axis=0)


@pytest.mark.skipif(not _gpu_available(), reason="Metal GPU required")
@pytest.mark.parametrize("batch_size", (1, 2, 4, 8))
@pytest.mark.parametrize("M", (1, 4, 8))
def test_gpu_qsa_dense_verify_fused_batched_ragged_parity(
    batch_size: int,
    M: int,
) -> None:
    key = mx.random.key(4100 + batch_size * 31 + M)
    k1, k2, k3, k4 = mx.random.split(key, 4)
    Hq, Hkv, D, cap = 16, 4, 128, 1024
    scale = D**-0.5

    q = (mx.random.normal((batch_size, Hq, M, D), key=k1) * 0.5).astype(mx.bfloat16)
    k_cache = (mx.random.normal((batch_size, Hkv, cap, D), key=k2) * 0.5).astype(mx.bfloat16)
    v_cache = (mx.random.normal((batch_size, Hkv, cap, D), key=k3) * 0.5).astype(mx.bfloat16)
    gate = (mx.random.normal((batch_size, M, Hq * D), key=k4) * 0.5).astype(mx.bfloat16)

    # Distinct ragged KV lengths across batch slots (some short, some long).
    kv_lens = [min(cap, max(M + 3, 64 + 117 * b + M)) for b in range(batch_size)]
    kv_lens_mx = mx.array(kv_lens, dtype=mx.int32)

    assert qsa_dense_verify_fused.qsa_dense_verify_supported(q, k_cache, v_cache, gate)
    ref = _ref_causal_sdpa_batched(q, k_cache, v_cache, gate, kv_lens, scale)

    # Test both single-pass (n_splits=1) and Split-K (n_splits=8).
    for n_splits in (1, 8):
        got = qsa_dense_verify_fused.qsa_dense_verify_fused(
            q,
            k_cache,
            v_cache,
            gate,
            kv_len=kv_lens_mx,
            scale=scale,
            n_splits=n_splits,
        )
        mx.eval(ref, got)
        assert tuple(got.shape) == (batch_size, M, Hq * D)
        assert got.dtype == mx.bfloat16
        diff = np.max(np.abs(np.array(ref.astype(mx.float32)) - np.array(got.astype(mx.float32))))
        assert diff < 2e-2, f"B={batch_size} M={M} n_splits={n_splits} max_diff={diff}"


@pytest.mark.skipif(not _gpu_available(), reason="Metal GPU required")
@pytest.mark.parametrize("batch_size", (1, 2, 4, 8))
def test_gpu_fused_qk_norm_mrope_batched_ragged_parity(batch_size: int) -> None:
    key = mx.random.key(4200 + batch_size)
    k1, k2, k3, k4 = mx.random.split(key, 4)
    M, Hq, Hk, D, rd = 4, 16, 4, 128, 64
    base, eps = 10_000_000.0, 1e-6
    inv_freq = mx.array(
        [1.0 / (base ** (2.0 * i / rd)) for i in range(rd // 2)], dtype=mx.float32
    )

    q_in = mx.random.normal((batch_size, M, Hq, D), key=k1).astype(mx.bfloat16)
    k_in = mx.random.normal((batch_size, M, Hk, D), key=k2).astype(mx.bfloat16)
    qw = mx.random.normal((D,), key=k3).astype(mx.bfloat16)
    kw = mx.random.normal((D,), key=k4).astype(mx.bfloat16)

    pos_list = [13 + 73 * b for b in range(batch_size)]
    pos_mx = mx.array(pos_list, dtype=mx.int32)

    q_got, k_got = qsa_dense_verify_fused.fused_qk_norm_mrope(
        q_in,
        k_in,
        qw,
        kw,
        inv_freq,
        pos_start=pos_mx,
        eps=eps,
    )
    mx.eval(q_got, k_got)

    # Compare each batch slot bit-for-bit against B=1 fused_qk_norm_mrope.
    for b in range(batch_size):
        q_b, k_b = qsa_dense_verify_fused.fused_qk_norm_mrope(
            q_in[b : b + 1],
            k_in[b : b + 1],
            qw,
            kw,
            inv_freq,
            pos_start=pos_list[b],
            eps=eps,
        )
        mx.eval(q_b, k_b)
        assert np.array_equal(
            np.array(q_got[b : b + 1].view(mx.uint16)),
            np.array(q_b.view(mx.uint16)),
        )
        assert np.array_equal(
            np.array(k_got[b : b + 1].view(mx.uint16)),
            np.array(k_b.view(mx.uint16)),
        )


# ---------------------------------------------------------------------------
# 3. Tiny Synthetic GPU Parity: Fused Pooled Block Scores, Hierarchical Top-K,
#    Chunked Dense Mask, and Batched Token Lists
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _gpu_available(), reason="Metal GPU required")
@pytest.mark.parametrize("batch_size", (1, 4))
@pytest.mark.parametrize("rows", (1, 4))
@pytest.mark.parametrize("ties", (False, True))
def test_gpu_pooled_block_scores_parity_and_early_skip(
    batch_size: int,
    rows: int,
    ties: bool,
) -> None:
    key = mx.random.key(4300 + batch_size * 17 + rows * 5 + int(ties))
    k1, k2 = mx.random.split(key, 2)
    heads, dim, ratio = 4, 256, 4
    cap, active_nb = 640, 512

    q = mx.random.normal((batch_size, rows, heads, dim), key=k1).astype(mx.bfloat16)
    pooled = mx.random.normal((batch_size, cap, dim), key=k2).astype(mx.bfloat16)
    if ties:
        # Force half the blocks to have negative dots -> exact 0.0 ReLU tie!
        pooled = mx.concatenate(
            [-mx.abs(pooled[:, : cap // 2, :]), pooled[:, cap // 2 :, :]], axis=1
        )
        q = mx.abs(q)

    # Mix early (pos=0 -> visible=0), mid, and near-end positions across batch slots.
    positions = [0 if (b == 0 and batch_size > 1) else (120 + 410 * b) for b in range(batch_size)]
    pos_mx = mx.array(positions, dtype=mx.int32)
    divisor = mx.array([float(heads) * math.sqrt(float(dim))], dtype=mx.float32)

    got = qsa_verify_select.pooled_block_scores(
        q,
        pooled,
        pos_mx,
        divisor,
        ratio=ratio,
        nb=active_nb,
        divide=0,
        fma_tie=False,
    )
    # Reference: pooled_f32_view -> matmul -> block_scores
    pooled_t = mx.swapaxes(pooled.astype(mx.float32), 1, 2)[:, None, :, :active_nb]
    raw = mx.matmul(q.astype(mx.float32), pooled_t)
    want = qsa_verify_select.block_scores(
        raw,
        pos_mx,
        divisor,
        ratio=ratio,
        topk=128,
        divide=0,
        fma_tie=False,
    )
    mx.eval(got, want)
    assert got.shape == want.shape
    got_np = np.array(got)
    want_np = np.array(want)
    # Exact -inf mask agreement everywhere.
    assert np.array_equal(np.isneginf(got_np), np.isneginf(want_np))
    finite = ~np.isneginf(want_np)
    if np.any(finite):
        max_err = float(np.max(np.abs(got_np[finite] - want_np[finite])))
        assert max_err < 1e-4, f"max_err={max_err}"


@pytest.mark.skipif(not _gpu_available(), reason="Metal GPU required")
@pytest.mark.parametrize("nb", (128, 512, 1024, 5000, 16384))
def test_gpu_block_topk_select_exact_and_chunked_dense_mask(nb: int) -> None:
    key = mx.random.key(4400 + nb)
    rows, topk, ratio = 4, 256, 4
    # Create strictly ordered scores with unique tie-break + invalid tail.
    raw = mx.abs(mx.random.normal((rows, nb), key=key)).astype(mx.float32)
    blk = mx.arange(nb, dtype=mx.int32)
    visible = min(nb - 5, max(16, (nb * 3) // 4)) if nb > 128 else 80
    pos_start = visible * ratio - 1
    qpos = pos_start + mx.arange(rows, dtype=mx.int32)
    nb_q = (qpos + 1) // ratio
    valid = blk[None, :] < nb_q[:, None]
    masked = mx.where(valid, raw, mx.array(-mx.inf, dtype=mx.float32)) - blk.astype(mx.float32)[
        None, :
    ] * 1e-12

    top_fast = qsa_verify_select.block_topk_select(masked, topk, chunk_size=2048)
    part_ref = mx.argpartition(masked, kth=nb - min(topk, nb), axis=-1)
    mx.eval(top_fast, part_ref)

    k_eff = min(topk, nb)
    assert top_fast.shape == (rows, k_eff)
    assert top_fast.dtype == mx.uint32

    # Every returned index must be strictly in-bounds [0, nb).
    top_fast_np = np.array(top_fast)
    assert int(top_fast_np.min()) >= 0
    assert int(top_fast_np.max()) < nb

    # Downstream dense mask from compact top_fast must be BIT-EXACT to dense_mask(part_ref)!
    mask_ref = qsa_verify_select.dense_mask(part_ref, pos_start, ratio=ratio, topk=topk)
    mask_chunked_compact = qsa_verify_select.dense_mask_chunked(
        top_fast, pos_start, ratio=ratio, topk=topk, total_blocks=nb
    )
    mask_auto = qsa_verify_select.dense_mask_for_context(
        top_fast, pos_start, ratio=ratio, topk=topk, total_blocks=nb
    )
    mx.eval(mask_ref, mask_chunked_compact, mask_auto)
    assert np.array_equal(np.array(mask_ref), np.array(mask_chunked_compact))
    assert np.array_equal(np.array(mask_ref), np.array(mask_auto))

    # Batched 3D block_topk_select + batched token_lists matches per-slot 2D bit-for-bit!
    if nb <= 5000:
        B = 3
        masked_b = mx.stack([masked, masked * 1.3, masked * 0.7], axis=0)
        pos_b = mx.array([pos_start, max(4, pos_start - 17), pos_start + 5], dtype=mx.int32)
        top_b = qsa_verify_select.block_topk_select(masked_b, topk, chunk_size=2048)
        idx_b, ok_b = qsa_verify_select.token_lists(top_b, pos_b, ratio=ratio, topk=topk)
        mx.eval(idx_b, ok_b)
        for b in range(B):
            idx_1, ok_1 = qsa_verify_select.token_lists(
                top_b[b], int(pos_b[b].item()), ratio=ratio, topk=topk
            )
            mx.eval(idx_1, ok_1)
            assert np.array_equal(np.array(idx_b[b]), np.array(idx_1))
            assert np.array_equal(np.array(ok_b[b]), np.array(ok_1))


@pytest.mark.skipif(not _gpu_available(), reason="Metal GPU required")
@pytest.mark.parametrize("blocks", [2048, 8192])
def test_wide_batch_radix_preserves_attention_order_and_ties(monkeypatch, blocks):
    # Many scores tie at the selection boundary. Identical sets in a
    # different order would still change the subsequent attention sum.
    scores = mx.random.randint(0, 8, (8, 4, blocks), key=mx.random.key(7)).astype(mx.float32)
    monkeypatch.setenv(qsa_verify_select.ENV_RADIX_TOPK, "0")
    reference = qsa_verify_select.block_topk_select(scores, 512)
    monkeypatch.setenv(qsa_verify_select.ENV_RADIX_TOPK, "1")
    selected = qsa_verify_select.block_topk_select(scores, 512)
    assert mx.array_equal(selected, reference).item()


# ---------------------------------------------------------------------------
# 4. Tiny Synthetic GPU Parity: QSA Rows-Attend (GQA=6/8/12 + Batched B=1..8)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _gpu_available(), reason="Metal GPU required")
@pytest.mark.parametrize(
    "heads,kv_heads,expected_hpt",
    [
        (24, 4, 3),  # Qwen4-27B (GQA=6 -> previously rejected!)
        (32, 4, 4),  # Qwen4-35B-A3B (GQA=8)
        (24, 2, 4),  # Qwen3.8-Flash-Next (GQA=12)
    ],
)
def test_gpu_qsa_rows_attend_all_qwen4_gqa_geometries_bit_exact(
    heads: int,
    kv_heads: int,
    expected_hpt: int,
) -> None:
    assert qsa_rows_attend._score_heads_for_gqa(heads // kv_heads) == expected_hpt
    err = qsa_rows_attend.check(
        heads=heads,
        kv_heads=kv_heads,
        dim=256,
        blocks=64,
        capacity=1024,
        rows=4,
        position=701,
        seed=heads + kv_heads,
        dtype=mx.bfloat16,
        compiled=True,
    )
    assert err is None, err


@pytest.mark.skipif(not _gpu_available(), reason="Metal GPU required")
@pytest.mark.parametrize("batch_size", (1, 2, 4, 8))
@pytest.mark.parametrize("rows", (1, 4))
def test_gpu_qsa_rows_attend_batched_bit_exact(batch_size: int, rows: int) -> None:
    heads, kv_heads, dim, blocks, capacity = 32, 4, 256, 32, 512
    scale = float(dim) ** -0.5
    key = mx.random.key(4500 + batch_size * 19 + rows)
    k_q, k_k, k_v, *k_slots = mx.random.split(key, 3 + batch_size)

    q = mx.random.normal((batch_size, heads, rows, dim), key=k_q).astype(mx.bfloat16)
    bank_k = mx.random.normal((batch_size, kv_heads, capacity, dim), key=k_k).astype(mx.bfloat16)
    bank_v = mx.random.normal((batch_size, kv_heads, capacity, dim), key=k_v).astype(mx.bfloat16)

    idx_list, ok_list = [], []
    for b in range(batch_size):
        pos = 15 + 55 * b
        t_idx, t_ok = qsa_rows_attend.token_lists(pos, rows, blocks, capacity, k_slots[b])
        idx_list.append(t_idx)
        ok_list.append(t_ok)
    token_idx = mx.stack(idx_list, axis=0)
    token_ok = mx.stack(ok_list, axis=0)

    assert qsa_rows_attend.batched_geometry_served(q, bank_k, token_idx, qsa_rows_attend.RATIO)
    got = qsa_rows_attend.batched_attention(q, bank_k, bank_v, token_idx, token_ok, scale)
    mx.eval(got)

    # Compare every batch slot bit-for-bit against stock single-sequence rows-gather attention!
    for b in range(batch_size):
        want_b = qsa_rows_attend.stock_attention(
            q[b : b + 1],
            bank_k[b : b + 1],
            bank_v[b : b + 1],
            token_idx[b],
            token_ok[b],
            scale,
        )
        mx.eval(want_b)
        assert np.array_equal(
            np.array(got[b : b + 1].view(mx.uint16)),
            np.array(want_b.view(mx.uint16)),
        )


# ---------------------------------------------------------------------------
# 5. SSD N-Gram (PLE) Robustness: Multi-Shard Memmap, Thread-Safe Hot Cache,
#    Close/Reopen, Revision Drift, and Batched B=1..16 Fused PLELayer Parity
# ---------------------------------------------------------------------------


def _build_synthetic_multi_shard_ple(
    tmp_path: Path,
    *,
    num_shards: int = 4,
    rows_per_shard: int = 256,
    head_dim: int = 64,
    bits: int = 4,
    group_size: int = 32,
    ngram_size: int = 3,
    heads_per_ngram: int = 4,
    hidden_size: int = 128,
    hc_count: int = 4,
) -> tuple[PLELayer, SegmentedPLETable, list[Path]]:
    """Build a tiny multi-shard safetensors SSD-backed PLELayer for unit tests."""

    total_rows = num_shards * rows_per_shard
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    # Ensure prime-like table sizes fit within total_rows.
    per_head = total_rows // ngram_heads
    assert per_head >= 16

    rng = np.random.default_rng(20261204)
    w_full = mx.array(rng.normal(0, 0.5, size=(total_rows, head_dim)).astype(np.float32)).astype(
        mx.bfloat16
    )
    if bits > 0:
        wq, scales, biases = mx.quantize(w_full, group_size=group_size, bits=bits)
        mx.eval(wq, scales, biases)
    else:
        wq, scales, biases = w_full, None, None
        mx.eval(wq)

    shard_paths: list[Path] = []
    for s_idx in range(num_shards):
        lo = s_idx * rows_per_shard
        hi = lo + rows_per_shard
        p = tmp_path / f"ple_shard_{s_idx:02d}.safetensors"
        tensors: dict[str, mx.array] = {"ple.weight": wq[lo:hi]}
        if bits > 0:
            tensors["ple.scales"] = scales[lo:hi]
            tensors["ple.biases"] = biases[lo:hi]
        mx.save_safetensors(str(p), tensors)
        shard_paths.append(p)

    import json
    import struct

    key_map = (
        {"weight": "ple.weight"}
        if bits == 0
        else {"weight": "ple.weight", "scales": "ple.scales", "biases": "ple.biases"}
    )
    shard_specs: list[dict[str, Any]] = []
    for s_idx, p in enumerate(shard_paths):
        with open(p, "rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        entries = {name: (hdr[tkey], data_start) for name, tkey in key_map.items()}
        shard_specs.append({"shard_idx": s_idx, "path": str(p), "entries": entries})

    budget_mgr = PLEBudgetManager(total_budget_bytes=16 * 1024 * 1024)
    seg_table = SegmentedPLETable.from_shards(
        shard_specs,
        layer_idx=0,
        table_name="ngram",
        budget_manager=budget_mgr,
    )

    # Build minimal sidecar wired strictly to the multi-shard SegmentedPLETable (NO whole-file _maps!).
    sidecar = _SidecarGather.__new__(_SidecarGather)
    sidecar.bits = bits
    sidecar.group_size = group_size
    sidecar.mode = "affine"
    sidecar._maps = None
    sidecar._segmented_table = seg_table
    sidecar._use_segmented_gather = True
    sidecar._verify_revision_on_gather = False

    # Also implement stock _rows_matrices / gather_np on sidecar so stock PLELayer works!
    def _stock_gather_np(flat: np.ndarray, *, out_dtype=None) -> mx.array:
        mats = seg_table.gather_rows(np.asarray(flat, dtype=np.int64).reshape(-1))
        if bits == 0:
            out = mx.array(mats["weight"]).view(mx.bfloat16)
        else:
            out = mx.dequantize(
                mx.array(mats["weight"]),
                mx.array(mats["scales"]).view(mx.bfloat16),
                mx.array(mats["biases"]).view(mx.bfloat16),
                group_size=group_size,
                bits=bits,
            )
        return out.astype(out_dtype) if out_dtype is not None else out

    sidecar.gather_np = _stock_gather_np
    sidecar.gather = lambda idx, out_dtype=None: _stock_gather_np(
        np.asarray(idx, dtype=np.int64), out_dtype=out_dtype
    )

    # Construct a tiny PLELayer and attach the multi-shard sidecar.
    args = SimpleNamespace(
        hidden_size=hidden_size,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        ple_embed_dim=ngram_heads * head_dim,
        ngram_vocab_size_base=per_head,
        make_ngram_vocab_size_divisible_by=16,
        ple_conv_kernel_size=4,
        hc_count=hc_count,
        rms_norm_eps=1e-6,
        eos_id=2,
        vocab_size=1000,
        seed=42,
        ngram_sidecar=True,
    )
    layer = PLELayer(args, ple_index=0)
    # Override table sizes to fit our synthetic total_rows cleanly.
    sizes_list = [per_head - i for i in range(ngram_heads)]
    offs_list = []
    acc = 0
    for sz in sizes_list:
        offs_list.append(acc)
        acc += sz
    layer.ple_embedding.ngram_heads_vocab_sizes = mx.array(sizes_list, dtype=mx.int64)
    layer.ple_embedding.ngram_heads_offsets = mx.array(offs_list, dtype=mx.int64)
    layer.ple_embedding.ngram_embedding._sidecar = sidecar
    layer.ple_embedding.ngram_embedding.dim = head_dim
    from mlx.utils import tree_map

    # Initialize conv_weight non-zero and cast float weights to bf16 to match real inference.
    layer.conv_weight = mx.array(
        rng.normal(0, 0.25, size=layer.conv_weight.shape).astype(np.float32)
    ).astype(mx.bfloat16)
    layer.update(
        tree_map(
            lambda x: x.astype(mx.bfloat16)
            if (isinstance(x, mx.array) and x.dtype == mx.float32)
            else x,
            layer.parameters(),
        )
    )
    mx.eval(layer.parameters())
    return layer, seg_table, shard_paths


def test_ssd_ple_multishard_hot_cache_thread_safety_close_reopen_and_revision(
    tmp_path: Path,
) -> None:
    layer, seg_table, shard_paths = _build_synthetic_multi_shard_ple(
        tmp_path, num_shards=4, rows_per_shard=256, head_dim=64, bits=4, group_size=32
    )
    sidecar = layer.ple_embedding.ngram_embedding._sidecar

    # 1. Fixed-memory thread-safe FlatPLEHotCache under 8-thread concurrent stress.
    hot_cache = ple_fast_decode.FlatPLEHotCache.from_sidecar(sidecar, capacity_rows=128)
    fixed_bytes = hot_cache.memory_bytes
    assert fixed_bytes > 0

    # Reference table for every row 0..1023.
    all_rows = np.arange(1024, dtype=np.int64)
    ref_mats = seg_table.gather_rows(all_rows)

    errors: list[str] = []

    def _worker(tid: int) -> None:
        rng = np.random.default_rng(900 + tid)
        for _ in range(150):
            # Mix hot rows (0..31) with colliding rows (mod 128) and random shards.
            rows = rng.integers(0, 1024, size=(32,), dtype=np.int64)
            rows[:8] = np.array([tid, tid + 128, tid + 256, tid + 384, 0, 128, 256, 512])
            got = ple_fast_decode.fast_gather_sidecar_rows_np(
                sidecar, rows, hot_cache=hot_cache
            )
            for name in ("weight", "scales", "biases"):
                if not np.array_equal(got[name], ref_mats[name][rows]):
                    errors.append(f"thread {tid} mismatch on {name}")
                    return

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_worker, i) for i in range(8)]
        for f in futs:
            f.result()

    assert not errors, errors
    # Memory footprint is strictly constant (zero bloat across 1,200 concurrent gathers!).
    assert hot_cache.memory_bytes == fixed_bytes
    stats = hot_cache.stats()
    assert stats["hits"] > 0 and stats["misses"] > 0

    # 2. Close + reopen lifecycle safety: closing SegmentedPLETable must NOT leave
    #    stale closed memmaps crashing _SEGMENTED_VIEW_CACHE!
    seg_table.close()
    probe_rows = np.array([0, 17, 300, 777, 1023], dtype=np.int64)
    after_close = ple_fast_decode.fast_gather_sidecar_rows_np(sidecar, probe_rows)
    for name in ("weight", "scales", "biases"):
        assert np.array_equal(after_close[name], ref_mats[name][probe_rows])

    # Explicit cache invalidation also works cleanly.
    ple_fast_decode.invalidate_segmented_view_cache(seg_table)
    after_inval = ple_fast_decode.fast_gather_sidecar_rows_np(sidecar, probe_rows)
    for name in ("weight", "scales", "biases"):
        assert np.array_equal(after_inval[name], ref_mats[name][probe_rows])

    # 3. File revision drift detection when verify_revision=True or sidecar flag is True.
    #    Append a byte to shard 0 to alter its file size & mtime.
    with open(shard_paths[0], "ab") as fh:
        fh.write(b"\x00")
    with pytest.raises(RuntimeError):
        ple_fast_decode.fast_gather_sidecar_rows_np(
            sidecar, probe_rows, verify_revision=True
        )
    sidecar._verify_revision_on_gather = True
    with pytest.raises(RuntimeError):
        ple_fast_decode.fast_gather_sidecar_rows_np(sidecar, probe_rows)
    seg_table.close()


@pytest.mark.skipif(not _gpu_available(), reason="Metal GPU required")
@pytest.mark.parametrize("batch_size", (1, 2, 4, 8))
@pytest.mark.parametrize("seq_len", (1, 4, 8))
def test_gpu_fast_decode_ple_layer_batched_parity(
    tmp_path: Path,
    batch_size: int,
    seq_len: int,
) -> None:
    layer, seg_table, _ = _build_synthetic_multi_shard_ple(
        tmp_path,
        num_shards=4,
        rows_per_shard=256,
        head_dim=64,
        bits=4,
        group_size=32,
        ngram_size=3,
        heads_per_ngram=4,
        hidden_size=128,
        hc_count=4,
    )
    try:
        key = mx.random.key(4600 + batch_size * 23 + seq_len)
        keys = mx.random.split(key, 4)
        C = layer.hc_count * layer.hidden_size
        hot_cache = ple_fast_decode.FlatPLEHotCache.from_sidecar(
            layer.ple_embedding.ngram_embedding._sidecar, capacity_rows=256
        )

        # Two consecutive steps to exercise both cold conv/ngram state and warm state update.
        cache_stock: list[Any] = [None, None, None, None]
        cache_fast: list[Any] = [None, None, None, None]
        for step in range(2):
            hidden = mx.random.normal(
                (batch_size, seq_len, C), key=keys[step * 2]
            ).astype(mx.bfloat16)
            ids = mx.random.randint(
                0, 999, shape=(batch_size, seq_len), key=keys[step * 2 + 1]
            ).astype(mx.int32)

            want = layer(hidden, ids, cache_stock)
            got = ple_fast_decode.fast_decode_ple_layer(
                layer,
                hidden,
                ids,
                cache_fast,
                dequant_backend="metal" if (batch_size * seq_len >= 8) else "cpu",
                hot_cache=hot_cache,
            )
            mx.eval(
                want,
                got,
                cache_stock[layer.CONV_IDX],
                cache_fast[layer.CONV_IDX],
                cache_stock[layer.NGRAM_IDX],
                cache_fast[layer.NGRAM_IDX],
            )

            assert got.shape == want.shape == (batch_size, seq_len, C)
            # N-gram history state must be 100% bit-identical to stock.
            assert np.array_equal(
                np.array(cache_stock[layer.NGRAM_IDX]),
                np.array(cache_fast[layer.NGRAM_IDX]),
            )
            # Output and conv state must match stock within BF16 1-2 ULP precision.
            assert np.allclose(
                np.array(want.astype(mx.float32)),
                np.array(got.astype(mx.float32)),
                atol=3e-2,
                rtol=2e-2,
            )
            assert np.allclose(
                np.array(cache_stock[layer.CONV_IDX].astype(mx.float32)),
                np.array(cache_fast[layer.CONV_IDX].astype(mx.float32)),
                atol=3e-2,
                rtol=2e-2,
            )

            # On step 0, verify batched B>1 fused_ple_post_gather is 100% BIT-EXACT
            # to running each batch slot independently at B=1 (zero cross-slot bleed
            # inside our Metal kernels, independent of MLX GEMM-vs-GEMV in key_proj).
            if step == 0 and batch_size > 1:
                emb_b = ple_fast_decode.fast_decode_ple_gather(
                    layer.ple_embedding,
                    ids,
                    None,
                    layer.NGRAM_IDX,
                    out_dtype=hidden.dtype,
                    allow_batched=True,
                )
                assert emb_b is not None
                key_b = layer.key_proj(emb_b)
                val_b = layer.value_proj(emb_b)
                out_pb, st_pb = ple_fast_decode.fused_ple_post_gather(
                    key_b,
                    val_b,
                    hidden,
                    norm_key_weight=layer.norm_key.weight,
                    norm_query_weight=layer.norm_query.weight,
                    norm_conv_weight=layer.norm_conv.weight,
                    conv_weight=layer.conv_weight,
                    conv_state=None,
                    hc_count=int(layer.hc_count),
                    hidden_size=int(layer.hidden_size),
                    conv_kernel_size=int(layer.conv_kernel_size),
                    conv_dilation=int(layer.conv_dilation),
                    eps=float(layer.norm_key.eps),
                )
                mx.eval(out_pb, st_pb)
                for b in range(batch_size):
                    out_p1, st_p1 = ple_fast_decode.fused_ple_post_gather(
                        key_b[b : b + 1],
                        val_b[b : b + 1],
                        hidden[b : b + 1],
                        norm_key_weight=layer.norm_key.weight,
                        norm_query_weight=layer.norm_query.weight,
                        norm_conv_weight=layer.norm_conv.weight,
                        conv_weight=layer.conv_weight,
                        conv_state=None,
                        hc_count=int(layer.hc_count),
                        hidden_size=int(layer.hidden_size),
                        conv_kernel_size=int(layer.conv_kernel_size),
                        conv_dilation=int(layer.conv_dilation),
                        eps=float(layer.norm_key.eps),
                    )
                    mx.eval(out_p1, st_p1)
                    assert np.array_equal(
                        np.array(out_pb[b : b + 1].view(mx.uint16)),
                        np.array(out_p1.view(mx.uint16)),
                    )
                    assert np.array_equal(
                        np.array(st_pb[b : b + 1].view(mx.uint16)),
                        np.array(st_p1.view(mx.uint16)),
                    )
    finally:
        seg_table.close()


# ---------------------------------------------------------------------------
# 6. Concurrency (B=1, 2, 4, 8, 16) Throughput Scaling, Per-Slot Isolation,
#    and V3 Scheduler Owner-Pump Fixes (Pure CPU)
# ---------------------------------------------------------------------------


def _run_concurrent_throughput_benchmark(
    batch_size: int,
    *,
    tokens_per_request: int = 32,
    verify_width: int = 4,
    weight_read_ms: float = 2.6,  # ~1.6 GB 3B active weights / 614 GB/s M5 Max
    per_slot_kv_ms: float = 0.25,  # ~150 MB per-slot KV/QSA/GDN/PLE work
) -> dict[str, Any]:
    """Run B concurrent requests through V3ServerSchedulerAdapter + Qwen4ConcurrentBatchCoordinator."""

    sim_clock = [0.0]

    def clock() -> float:
        return sim_clock[0]

    def prefill_fn(
        state: Qwen4SlotExecutionState,
        slot: Any,
        token_budget: int,
        context: Any,
    ) -> V3PrefillStepResult:
        rem = slot.remaining_prefill_tokens
        take = min(rem, token_budget)
        sim_clock[0] += 0.0005 * max(1, take / 512.0)
        return V3PrefillStepResult(
            tokens_consumed=take,
            done_prefill=(take >= rem),
            first_token_emitted=False,
        )

    def batched_decode_fn(
        states: tuple[Qwen4SlotExecutionState, ...],
        microbatch: Any,
        contexts: tuple[Any, ...],
    ) -> list[V3DecodeStepResult]:
        b = len(states)
        # Shared 3B weight read paid ONCE across all B concurrent users!
        sim_clock[0] += (weight_read_ms + b * per_slot_kv_ms) * 1e-3
        out: list[V3DecodeStepResult] = []
        for st, ctx in zip(states, contexts):
            emitted = tuple(100 + st.slot_id * 1000 + st.decode_steps * 4 + i for i in range(2))
            out.append(
                V3DecodeStepResult(
                    slot_id=st.slot_id,
                    generated_tokens=2,
                    accepted_draft_tokens=1,
                    emitted_token_ids=emitted,
                )
            )
        return out

    coord = Qwen4ConcurrentBatchCoordinator(
        prefill_fn=prefill_fn,
        batched_decode_fn=batched_decode_fn,
    )
    cfg = V3SchedulerConfig(max_lanes=16, max_rows_per_microbatch=64)
    adapter = V3ServerSchedulerAdapter(config=cfg, hooks=coord, clock=clock)

    futs = [
        adapter.submit_request(
            V3RequestSpec(
                request_id=f"req-{i}",
                prompt_ids=tuple(range(10, 10 + 128 + i * 7)),
                max_tokens=tokens_per_request,
                verify_width=verify_width,
            )
        )
        for i in range(batch_size)
    ]
    adapter.run_until_idle()
    slots = [f.result(timeout=1.0) for f in futs]
    for sl in slots:
        assert sl.tokens_generated == tokens_per_request

    return {
        "scheduler_stats": adapter.scheduler.stats.to_dict(),
        "coord_stats": coord.stats(),
    }


def test_concurrency_b2_b4_b8_real_aggregate_speedup_and_exact_widths() -> None:
    r1 = _run_concurrent_throughput_benchmark(1)
    r2 = _run_concurrent_throughput_benchmark(2)
    r3 = _run_concurrent_throughput_benchmark(3)  # Odd width: zero padding buckets!
    r4 = _run_concurrent_throughput_benchmark(4)
    r8 = _run_concurrent_throughput_benchmark(8)

    tps1 = r1["scheduler_stats"]["aggregate_decode_tok_s"]
    tps2 = r2["scheduler_stats"]["aggregate_decode_tok_s"]
    tps4 = r4["scheduler_stats"]["aggregate_decode_tok_s"]
    tps8 = r8["scheduler_stats"]["aggregate_decode_tok_s"]

    # Shared-weight batching delivers real aggregate tok/s scaling!
    assert tps2 / tps1 >= 1.7
    assert tps4 / tps1 >= 2.8
    assert tps8 / tps1 >= 3.8

    # Exact runtime batch widths (ZERO power-of-two padding buckets!).
    assert "3" in r3["coord_stats"]["batch_size_histogram"]
    assert r4["coord_stats"]["effective_weight_reads_saved"] > 0
    assert r8["coord_stats"]["mean_batch_size"] >= 7.5
    # All slot states cleaned up cleanly on postcommit (zero resource leak!).
    assert r8["coord_stats"]["active_slots"] == 0
    assert r8["coord_stats"]["postcommits"] == 8


def test_concurrent_per_slot_rollback_and_cancel_isolation() -> None:
    rolled_back: list[tuple[int, int]] = []
    freed: list[int] = []

    def prefill_fn(
        state: Qwen4SlotExecutionState,
        slot: Any,
        token_budget: int,
        context: Any,
    ) -> V3PrefillStepResult:
        return V3PrefillStepResult(
            tokens_consumed=slot.remaining_prefill_tokens,
            done_prefill=True,
        )

    def batched_decode_fn(
        states: tuple[Qwen4SlotExecutionState, ...],
        microbatch: Any,
        contexts: tuple[Any, ...],
    ) -> list[V3DecodeStepResult]:
        out = []
        for st in states:
            # Slot 2 triggers a speculative draft rejection + undo on decode step 1;
            # all other slots accept cleanly.
            if st.request_id == "slot-rollback" and st.decode_steps == 1:
                commit = DecisionCommit(
                    slot_id=st.slot_id,
                    generation=1,
                    path_row_indices=(0,),
                    consumed_input_count=1,
                    emitted_output_count=1,
                    accepted_draft_count=0,
                    committed_offset_after=st.kv_len + 1,
                    undo_required=True,
                )
                out.append(
                    V3DecodeStepResult(
                        slot_id=st.slot_id,
                        generated_tokens=1,
                        accepted_draft_tokens=0,
                        commit=commit,
                        emitted_token_ids=(999,),
                    )
                )
            else:
                out.append(
                    V3DecodeStepResult(
                        slot_id=st.slot_id,
                        generated_tokens=2,
                        accepted_draft_tokens=1,
                        emitted_token_ids=(st.slot_id * 10 + 1, st.slot_id * 10 + 2),
                    )
                )
        return out

    coord = Qwen4ConcurrentBatchCoordinator(
        prefill_fn=prefill_fn,
        batched_decode_fn=batched_decode_fn,
        free_slot_state_fn=lambda st: freed.append(st.slot_id),
        rollback_slot_fn=lambda st, rej: rolled_back.append((st.slot_id, rej)),
    )
    cfg = V3SchedulerConfig(max_lanes=8, max_rows_per_microbatch=64)
    adapter = V3ServerSchedulerAdapter(config=cfg, hooks=coord)

    f_keep0 = adapter.submit_request(
        V3RequestSpec(request_id="slot-keep-0", prompt_ids=(1, 2, 3, 4), max_tokens=6, verify_width=4)
    )
    f_rb = adapter.submit_request(
        V3RequestSpec(request_id="slot-rollback", prompt_ids=(5, 6, 7, 8), max_tokens=5, verify_width=4)
    )
    f_cancel = adapter.submit_request(
        V3RequestSpec(request_id="slot-cancel", prompt_ids=(9, 10, 11, 12), max_tokens=10, verify_width=4)
    )
    f_keep3 = adapter.submit_request(
        V3RequestSpec(request_id="slot-keep-3", prompt_ids=(13, 14, 15, 16), max_tokens=6, verify_width=4)
    )

    # Step through prefill + 1 decode round, then cancel "slot-cancel" mid-stream.
    for _ in range(5):
        adapter.pump_step()
    assert adapter.cancel_request("slot-cancel") is True
    adapter.run_until_idle()

    s0 = f_keep0.result(timeout=1.0)
    s_rb = f_rb.result(timeout=1.0)
    s3 = f_keep3.result(timeout=1.0)
    s_cancel = adapter.scheduler.get_slot("slot-cancel")
    assert s_cancel is not None
    with pytest.raises(RuntimeError, match="cancelled"):
        f_cancel.result(timeout=1.0)

    # Only slot-rollback experienced a rollback; other slots were completely unaffected!
    assert len(rolled_back) == 1
    assert rolled_back[0][0] == s_rb.slot_id
    assert rolled_back[0][1] == 3  # verify_width=4, path_row_indices=(0,) -> 3 rejected
    assert s0.tokens_generated == 6
    assert s3.tokens_generated == 6
    assert s_rb.tokens_generated == 5
    assert coord.stats()["rollbacks_applied"] == 1
    assert coord.stats()["postcommits"] == 3
    assert coord.stats()["active_slots"] == 0
    assert coord.active_slot_ids() == ()
    assert s_cancel.slot_release_dispatched is True
    # Cancelled slot releases once via owner-thread drain; 3 completed slots release once via postcommit.
    expected_freed = {s0.slot_id, s_rb.slot_id, s_cancel.slot_id, s3.slot_id}
    assert len(freed) == 4
    assert set(freed) == expected_freed
    assert freed[0] == s_cancel.slot_id
    assert coord.release_slot(s_cancel.slot_id) is False
    assert len(freed) == 4


def test_owner_pump_no_busy_spin_and_exception_recovery() -> None:
    class _FakeModelScheduler:
        def __init__(self) -> None:
            self.submissions: list[Any] = []
            self.fail_next = False

        def submit_foreground(self, fn: Any, *, batch_key: str = "") -> None:
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("transient queue reject")
            self.submissions.append(fn)

        def foreground_pending(self) -> int:
            return 0

    class _NoOpHooks:
        def prefill_chunk(self, slot, *, token_budget, context):
            return V3PrefillStepResult(tokens_consumed=slot.remaining_prefill_tokens, done_prefill=True)

        def decode_microbatch(self, microbatch, *, contexts):
            return [V3DecodeStepResult(slot_id=s.slot_id, generated_tokens=1, finished=True) for s in microbatch.slots]

        def postcommit(self, slot, *, context):
            pass

    ms = _FakeModelScheduler()
    # Tight budget = 100 bytes; first request reserves 90 bytes, second wants 90 bytes (waits).
    cfg = V3SchedulerConfig(max_lanes=2, total_kv_budget_bytes=100, kv_bytes_per_token=0, fixed_slot_bytes=0)
    adapter = V3ServerSchedulerAdapter(config=cfg, hooks=_NoOpHooks(), model_scheduler=ms)

    # 1. Transient submit_foreground error must NOT wedge _pump_scheduled = True!
    ms.fail_next = True
    with pytest.raises(RuntimeError, match="transient queue reject"):
        adapter.submit_request(
            V3RequestSpec(request_id="r0", prompt_ids=(1, 2), max_tokens=1, explicit_memory_bytes=90)
        )
    assert adapter._pump_scheduled is False

    # 2. Second request submits cleanly and schedules the pump.
    adapter.notify_work_available()
    assert len(ms.submissions) == 1
    assert adapter._pump_scheduled is True

    # 3. If scheduler.step() makes ZERO progress while pending work remains,
    #    _owner_pump must NOT infinitely re-submit itself!
    orig_step = adapter.scheduler.step
    adapter.scheduler.step = lambda: False  # type: ignore[method-assign]
    fn = ms.submissions.pop(0)
    fn()
    assert len(ms.submissions) == 0  # Zero spin!
    assert adapter._pump_scheduled is False

    # Restore step and verify cancel/notify wakes the pump cleanly.
    adapter.scheduler.step = orig_step  # type: ignore[method-assign]
    adapter.notify_work_available()
    assert len(ms.submissions) == 1
    ms.submissions.pop(0)()
    assert adapter.scheduler.has_pending_work() is False


def test_v3_scheduler_pure_stdlib_import_hygiene() -> None:
    import inspect
    import mtplx.batching.v3_scheduler as mod

    src = inspect.getsource(mod)
    for line in src.splitlines():
        stripped = line.strip()
        assert not stripped.startswith("import mlx"), f"MLX import in v3_scheduler: {line}"
        assert not stripped.startswith("from mlx"), f"MLX import in v3_scheduler: {line}"
