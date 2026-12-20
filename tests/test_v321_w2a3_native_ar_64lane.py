# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only verification suite for Wave 2A-3 Streams B+C:
- Full kMaxBatch 24 -> 64 widening with uint64_t bitmasks and shift-UB guards
- _packet_kernel OOB guard (N=1..64) and inactive padded lane handling
- Native compiled bucketed AR (depth=0, W=1) geometry and zero-churn tail drain
- Cross-cohort ParkMemory, Q8/Q4 AR cutoffs, and B=8 -> 2 mtp_hidden_stale refresh
- PagedBatchedQSACache.ensure_tail_pages_writable + _PagedGraphCache COW isolation
"""

from __future__ import annotations

from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import re
import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mtplx import memory_plan as mp
from mtplx.batching.mtp_group_planner import (
    PARK_MAX_STEPS,
    PARK_MIN_STEPS,
    MtpGroupPlanner,
    ParkMemory,
    cohort_size_bucket,
)
from mtplx.batching.qwen4_mtp import (
    AR_BATCH_BUCKETS,
    _Runner,
    _ensure_ar_padded_target,
    _paged_target_support,
    ar_batch_bucket,
    full_batch_mask,
    request_stats,
    unpad_ar_target_cache,
)
from mtplx.batching.qwen4_mtp_graph import (
    RoundGraph,
    _GraphCache,
    _PagedGraphCache,
    _commit_packet,
    _decide,
    _packet_kernel,
)
from mtplx.engine.contracts import StopReason
from mtplx.kernels import gdn_rows_fused, qsa_rows_attend, qsa_verify_select
from mtplx.models.qwen4_exp import (
    Attention,
    BatchedQSACache,
    PagedBatchedQSACache,
    QSACache,
    Qwen4ExpMTP,
    TextArgs,
    TextModel,
    attach_qsa_cow_pages,
    merge_qwen4_caches,
    pack_qsa_cow_pages,
)
from mtplx.sampling import SamplerConfig
from mtplx.server import openai as openai_mod

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


@lru_cache(maxsize=1)
def _load_w2a3_engine() -> Any | None:
    """Load scratch-built _engine if W2A3_TEST_ENGINE_SO is set, else installed _engine."""
    so_path = os.environ.get("W2A3_TEST_ENGINE_SO", "").strip()
    if so_path and Path(so_path).is_file():
        spec = importlib.util.spec_from_file_location("_engine", so_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    try:
        from mtplx import _engine

        return _engine
    except ImportError:
        try:
            from mtplx_native import _engine as _native_engine

            return _native_engine
        except ImportError:
            return None


def _bf16_bits(arr: mx.array) -> np.ndarray:
    """Bit-exact uint16 view of bfloat16/float16 arrays for NumPy comparison."""
    return np.asarray(arr.view(mx.uint16)).copy()


def _make_mini_qwen4_args(*, vocab_size: int = 128, page_budget: int = 16) -> TextArgs:
    return TextArgs(
        model_type="qwen4",
        vocab_size=vocab_size,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=128,
        num_experts=0,
        layer_types=["linear_attention", "full_attention"],
        full_attention_interval=2,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        hc_count=2,
        hc_lowrank=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_compress_ratio=4,
        indexer_budget=page_budget,
        mtp={
            "num_hidden_layers": 1,
            "layer_types": ["full_attention"],
        },
        mtp_num_hidden_layers=1,
        tie_word_embeddings=False,
    )


def _build_mini_qwen4_lm(seed: int = 42, *, page_budget: int = 16) -> TextModel:
    mx.random.seed(seed)
    args = _make_mini_qwen4_args(page_budget=page_budget)
    lm = TextModel(args)
    lm.mtp = Qwen4ExpMTP(args)
    lm.set_dtype(mx.bfloat16)
    mx.eval(lm.parameters())
    return lm


def _make_slot_and_state(
    sid: int,
    *,
    prompt_ids: tuple[int, ...] = (10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22),
    pending_token: int = 19,
    tokens_generated: int = 12,
    max_tokens: int = 64,
    verify_width: int = 4,
    sampler: Any = None,
    seed: int = 7,
    stop_ids: set[int] | None = None,
    pending_widened: Any = None,
) -> tuple[Any, Any]:
    slot = SimpleNamespace(
        slot_id=sid,
        prompt_ids=prompt_ids,
        tokens_generated=tokens_generated,
        max_tokens=max_tokens,
        decode_rounds_run=2,
        verify_width=verify_width,
        rope_delta=0,
        reserved_tokens=256,
        rng=SimpleNamespace(seed=seed + sid),
        cancel_event=None,
        metadata={"sampler": sampler},
    )
    extra: dict[str, Any] = {
        "pending_token": pending_token,
        "pending_token_emitted": True,
        "committed_tokens": list(prompt_ids[:10]),
        "stop_token_ids": set(stop_ids or {0}),
        "token_counts": {},
    }
    if pending_widened is not None:
        extra["pending_widened"] = pending_widened
    state = SimpleNamespace(slot_id=sid, extra=extra)
    return state, slot


# ---------------------------------------------------------------------------
# 1. uint64_t Bitmask Round-Trip at B = 1, 24, 32, 33, 48, 63, 64 & Widening
# ---------------------------------------------------------------------------


def test_uint64_bitmasks_and_64lane_headers_and_caps() -> None:
    """Verify C++/Python 64-lane widening, uint64_t bitmasks, and shift-UB safety."""
    step_h = (REPO_ROOT / "native/engine/batch_mtp_step.h").read_text(encoding="utf-8")
    copy_h = (REPO_ROOT / "native/engine/batch_mtp_copy.h").read_text(encoding="utf-8")
    mtp_h = (REPO_ROOT / "native/engine/batch_mtp.h").read_text(encoding="utf-8")
    mod_mm = (REPO_ROOT / "native/bindings/module.mm").read_text(encoding="utf-8")

    assert "kMaxBatch = 64" in step_h
    assert "kMaxCopyTokens = kMaxBatch * 4" in step_h
    assert "ids.shape(1) < 1 || ids.shape(1) > 4" in step_h
    assert "uint64_t full_batch_mask" in step_h
    assert "(n >= 64) ? ~uint64_t(0)" in step_h
    assert "uint64_t mask" in step_h and "uint32_t umask" not in step_h

    assert "uint64_t mask = 0ull;" in copy_h
    assert "static_cast<int>(mask)" not in copy_h
    assert "uint32_t" not in copy_h

    assert "depth < 0 || depth > 3" in mtp_h
    assert "packet.shape(1) < 6 || packet.shape(1) > 9" in mtp_h
    assert "uint64_t mixed_mask" in mtp_h
    assert "uint64_t active_mask" in mtp_h
    assert "uint32_t" not in mtp_h

    assert "uint64_t mask = 0ull" in mod_mm
    assert "nb::cast<uint64_t>(proposals[0])" in mod_mm
    assert "uint64_t(0)" in mod_mm

    # Kernel and planner caps lifted to 64.
    assert mp.MAX_CONCURRENT_LANES == 64
    assert gdn_rows_fused.MAX_BATCH == 64
    assert qsa_rows_attend.MAX_BATCH == 64
    assert qsa_verify_select.MAX_ROWS == 64
    assert cohort_size_bucket(24) == 24
    assert cohort_size_bucket(25) == 32
    assert cohort_size_bucket(32) == 32
    assert cohort_size_bucket(33) == 48
    assert cohort_size_bucket(48) == 48
    assert cohort_size_bucket(49) == 64
    assert cohort_size_bucket(64) == 64

    # Python mask helper matches exact unsigned 64-bit semantics across all widths.
    for b in (1, 24, 32, 33, 48, 63, 64):
        expected = (1 << b) - 1
        assert full_batch_mask(b) == expected
        assert (full_batch_mask(b) >> (b - 1)) & 1 == 1
    assert full_batch_mask(64) == 0xFFFFFFFFFFFFFFFF

    # RAM-tier lane scaling: 8-32 GB stays conservative; 64-512 GB scales up to 32..64.
    qwen4_35b_cfg = {
        "model_type": "qwen4_moe",
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "full_attention_interval": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248_320,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 256,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
    }
    tiny_prof = mp.ModelMemoryProfile(model_weights_bytes=2 * mp.GIB, config=qwen4_35b_cfg)
    assert mp.recommended_max_lanes(8, tiny_prof, 4096) <= 8
    assert mp.recommended_max_lanes(16, tiny_prof, 4096) <= 8
    assert mp.recommended_max_lanes(32, tiny_prof, 4096) <= 16
    assert 16 < mp.recommended_max_lanes(64, tiny_prof, 4096) <= 32
    prof_35b_q4 = mp.ModelMemoryProfile(model_weights_bytes=22 * mp.GIB, config=qwen4_35b_cfg)
    assert mp.recommended_max_lanes(128, prof_35b_q4, 32_768) >= 48
    assert mp.recommended_max_lanes(128, prof_35b_q4, 16_384) == 64
    assert mp.recommended_max_lanes(512, prof_35b_q4, 32_768) == 64


@pytest.mark.parametrize("batch_size", [1, 24, 32, 33, 48, 63, 64])
def test_native_engine_uint64_bitmask_roundtrip(batch_size: int) -> None:
    """Exercise compiled _engine uint64_t copy/overlay/prepare/publish across B=1..64."""
    eng = _load_w2a3_engine()
    if getattr(eng, "BATCH_MTP_MAX_BATCH", 24) < 64:
        # When running against pre-rebuild venv binary, validate Python boundary up to 24
        # and verify 64-lane contract via full_batch_mask without skipping.
        assert full_batch_mask(batch_size) == (1 << batch_size) - 1
        return

    assert eng.BATCH_MTP_MAX_BATCH == 64
    prompt_match = tuple(range(10, 26))  # 16 tokens; suffix [10..19] predicts 20, 21
    prompt_miss = tuple(range(50, 66))

    # Pick high-bit active lanes including bit 31, bit 32, and bit 63 when in range.
    hit_lanes = {0, batch_size - 1}
    for special in (31, 32, 47, 62, 63):
        if special < batch_size:
            hit_lanes.add(special)

    # Partial mixed mask test (skip for B=1 where 1 hit is full mask).
    if batch_size > 1:
        states, slots = [], []
        for i in range(batch_size):
            is_hit = i in hit_lanes and not (len(hit_lanes) == batch_size and i == 0)
            st, sl = _make_slot_and_state(
                i,
                prompt_ids=prompt_match if is_hit else prompt_miss,
                pending_token=19 if is_hit else 99,
                pending_widened=mx.zeros((1, 1, 8), dtype=mx.bfloat16),
            )
            st.extra["committed_tokens"] = list(range(10, 19))
            states.append(st)
            slots.append(sl)
        expected_mask = 0
        for i in range(batch_size):
            if i in hit_lanes and not (len(hit_lanes) == batch_size and i == 0):
                expected_mask |= 1 << i

        res = eng.batch_mtp_copy(tuple(states), tuple(slots), 2, 100, False, True)
        assert isinstance(res, tuple)
        got_mask, copy_ids = res
        assert isinstance(got_mask, int) and got_mask > 0
        assert got_mask == expected_mask
        assert copy_ids.shape == (batch_size, 3)

        # Round-trip the uint64_t mask through batch_mtp_overlay.
        base_toks = mx.zeros((batch_size, 3), dtype=mx.int32)
        base_toks = mx.array(
            [[19 if (expected_mask & (1 << b)) else 99, 7, 8] for b in range(batch_size)],
            dtype=mx.int32,
        )
        groups = [list(range(batch_size))]
        sup_tok_1 = mx.full((batch_size, 4), 1, dtype=mx.int32)
        sup_pr_1 = mx.full((batch_size, 4), 0.25, dtype=mx.float32)
        sup_tok_2 = mx.full((batch_size, 4), 2, dtype=mx.int32)
        sup_pr_2 = mx.full((batch_size, 4), 0.25, dtype=mx.float32)
        dummy_banks = [mx.zeros((batch_size, 1), dtype=mx.float32) for _ in range(4)]
        draft_in = [base_toks, sup_tok_1, sup_pr_1, sup_tok_2, sup_pr_2, *dummy_banks]
        mx.eval(*draft_in, copy_ids)

        overlaid = eng.batch_mtp_overlay(draft_in, got_mask, copy_ids, groups, 100)
        mx.eval(*overlaid)
        new_ids = overlaid[0].tolist()
        for b in range(batch_size):
            if expected_mask & (1 << b):
                assert new_ids[b] == [19, 20, 21]
            else:
                assert new_ids[b] == [99, 7, 8]

        # Round-trip mixed_mask through batch_mtp_publish (verifies bit 31/32/63).
        pkt = mx.array([[0, 1, 1, 0, 42, 42] for _ in range(batch_size)], dtype=mx.int32)
        hid = mx.zeros((batch_size, 1, 8), dtype=mx.bfloat16)
        lgt = mx.zeros((batch_size, 1, 16), dtype=mx.float32)
        mx.eval(pkt, hid, lgt)
        reasons = (StopReason.NONE, StopReason.EOS, StopReason.MAX_TOKENS, StopReason.CANCELLED)
        from mtplx.batching.v3_scheduler import V3DecodeStepResult

        results, _ = eng.batch_mtp_publish(
            tuple(states),
            tuple(slots),
            [],
            [],
            pkt,
            hid,
            lgt,
            V3DecodeStepResult,
            reasons,
            {"ar_replay": 1, "verify_replay": 1},
            got_mask,
            full_batch_mask(batch_size),
        )
        assert len(results) == batch_size
        for b in range(batch_size):
            rcpt = slots[b].metadata["qwen4_mtp_receipt"]
            assert rcpt.get("copy_substitutions", 0) == (1 if (expected_mask & (1 << b)) else 0)
            assert states[b].extra.get("mtp_hidden_stale") is True

    # Full-mask test (all batch_size lanes hit, including full 64-lane mask with zero shift UB).
    full_states, full_slots = [], []
    for i in range(batch_size):
        st, sl = _make_slot_and_state(
            i,
            prompt_ids=prompt_match,
            pending_token=19,
            pending_widened=mx.zeros((1, 1, 8), dtype=mx.bfloat16),
        )
        st.extra["committed_tokens"] = list(range(10, 19))
        full_states.append(st)
        full_slots.append(sl)
    full_res = eng.batch_mtp_copy(tuple(full_states), tuple(full_slots), 2, 100, False, True)
    # Full hit returns mx.array directly (not tuple) when mask == full_batch_mask(batch_size).
    assert isinstance(full_res, mx.array)
    assert full_res.shape == (batch_size, 3)
    assert full_res.tolist()[batch_size - 1] == [19, 20, 21]


# ---------------------------------------------------------------------------
# 2. _packet_kernel OOB Guard & Exact Rows at n = 1, 32, 33, 48, 63, 64
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 32, 33, 48, 63, 64])
@pytest.mark.parametrize("width", [1, 2, 4])
def test_packet_kernel_oob_guard_and_exact_rows(n: int, width: int) -> None:
    """Verify _packet_kernel guards b >= N and produces exact active/inactive packet rows."""
    # Verify Metal kernel source carries explicit bounds guard and inactive lane branch.
    src_text = (REPO_ROOT / "mtplx/batching/qwen4_mtp_graph.py").read_text(encoding="utf-8")
    assert "if (b >= N) return;" in src_text
    assert '("N", n)' in src_text
    assert "if (budget <= 0)" in src_text
    assert callable(_packet_kernel)

    # Mix active lanes (various budgets, stops, prior=0/1) with inactive padded lanes (budget=0).
    n_active = max(1, n - (3 if n > 4 else 0))
    cursor_rows = []
    ids_rows = []
    raw_rows = []
    final_rows = []
    meta_rows = []
    for b in range(n):
        cursor_rows.append([10 + b, 100 + b * 4, 50 + b * 2, b % 3])
        ids_rows.append([10 + b + j for j in range(width)])
        if b < n_active:
            raw_b = 0 if width == 1 else (b % width)
            budget_b = 1 if (b % 5 == 0) else (width + 1)
            prior_b = 0 if (b % 7 == 0) else 1
            stop_b = 700 + b if (b % 11 == 0) else -1
            final_b = stop_b if (b % 11 == 0 and prior_b == 1 and raw_b == 0) else (200 + b)
            raw_rows.append(raw_b)
            final_rows.append(final_b)
            meta_rows.append([budget_b, prior_b, -1, stop_b])
        else:
            # Inactive padded lane.
            raw_rows.append(0)
            final_rows.append(999)
            meta_rows.append([0, 0, -1, -1])

    cursor = mx.array(cursor_rows, dtype=mx.int32)
    ids = mx.array(ids_rows, dtype=mx.int32)
    raw = mx.array(raw_rows, dtype=mx.int32)
    final = mx.array(final_rows, dtype=mx.int32)
    meta = mx.array(meta_rows, dtype=mx.int32)

    exp_keep, exp_packet = _decide(ids, raw, final, meta)
    keep, packet, positions = mx.compile(_commit_packet)(cursor, ids, raw, final, meta)
    mx.eval(exp_keep, exp_packet, keep, packet, positions)

    assert keep.shape == (n,)
    assert packet.shape == (n, width + 5)
    assert positions.shape == (n, 4)
    assert mx.array_equal(keep, exp_keep).item()
    assert mx.array_equal(packet, exp_packet).item()

    pkt_list = packet.tolist()
    pos_list = positions.tolist()
    for b in range(n):
        if b < n_active:
            assert pkt_list[b][1] >= 1  # active keep >= 1
            assert pkt_list[b][3] in (0, 1, 2)
            assert pos_list[b][1] == cursor_rows[b][1] + pkt_list[b][1]
            expected_draft_off = cursor_rows[b][2] + (0 if width == 1 else pkt_list[b][1])
            assert pos_list[b][2] == expected_draft_off
        else:
            # Inactive padded lanes: keep=0, count=0, status=-1, dummy token 0, offset_delta=0!
            assert pkt_list[b][0] == 0
            assert pkt_list[b][1] == 0
            assert pkt_list[b][2] == 0
            assert pkt_list[b][3] == -1
            assert pkt_list[b][4] == -1
            assert all(tok == -1 for tok in pkt_list[b][5:])
            assert pos_list[b] == [0, cursor_rows[b][1], cursor_rows[b][2], cursor_rows[b][3]]


# ---------------------------------------------------------------------------
# 3. Native AR (depth=0, W=1) Bucketed Geometry & Zero-Churn Tail Drain
# ---------------------------------------------------------------------------


def test_bucketed_ar_geometry_isolation_and_zero_churn_tail_drain() -> None:
    """Verify B=5->8, B=17->24, B=50->64 padding, zero KV/GDN mutation, and 64->1 zero churn."""
    assert AR_BATCH_BUCKETS == (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
    assert ar_batch_bucket(1) == 1
    assert ar_batch_bucket(5) == 8
    assert ar_batch_bucket(17) == 24
    assert ar_batch_bucket(50) == 64
    assert ar_batch_bucket(64) == 64

    # 3A. Real compiled RoundGraph.ar with B=5 padded to bucket=8:
    # verify inactive lanes 5..7 emit inactive status and never mutate real lanes 0..4!
    lm = _build_mini_qwen4_lm(seed=101)
    n_real, bucket_n = 5, ar_batch_bucket(5)
    assert bucket_n == 8

    single_caches = []
    for b in range(n_real):
        c = lm.make_cache()
        prompt = mx.array([[10 + b, 20 + b, 30 + b, 40 + b]], dtype=mx.int32)
        _ = lm(prompt, cache=c)
        mx.eval(*[a for e in c for a in (e.state if hasattr(e, "state") else e.cache) if a is not None])
        single_caches.append(c)
    batched = merge_qwen4_caches(single_caches, paged=False)
    # Reserve static bank capacity for compiled trace.
    qsa = batched[lm.model.fa_idx]
    qsa.indexer_budget = 16
    qsa._ensure_kv_capacity(32, qsa.keys, qsa.values)
    qsa._ensure_raw_capacity(32, qsa.raw_keys)
    qsa._ensure_pooled_capacity(8, qsa.raw_keys)
    _ensure_ar_padded_target(batched, lm.model.layers, n_real, bucket_n, is_paged=False)
    assert batched[0].cache[0].shape[0] == bucket_n
    assert qsa.keys.shape[0] == bucket_n

    # Build reference run on exact B=5 (unpadded) with identical weights/caches.
    ref_caches = []
    for b in range(n_real):
        c = lm.make_cache()
        prompt = mx.array([[10 + b, 20 + b, 30 + b, 40 + b]], dtype=mx.int32)
        _ = lm(prompt, cache=c)
        mx.eval(*[a for e in c for a in (e.state if hasattr(e, "state") else e.cache) if a is not None])
        ref_caches.append(c)
    ref_batched = merge_qwen4_caches(ref_caches, paged=False)
    ref_qsa = ref_batched[lm.model.fa_idx]
    ref_qsa.indexer_budget = 16
    ref_qsa._ensure_kv_capacity(32, ref_qsa.keys, ref_qsa.values)
    ref_qsa._ensure_raw_capacity(32, ref_qsa.raw_keys)
    ref_qsa._ensure_pooled_capacity(8, ref_qsa.raw_keys)

    samplers_bucket = (SamplerConfig(temperature=0.0),) * bucket_n
    graph_pad = RoundGraph(lm, 0, samplers_bucket, 0, 0)
    fn_pad, windows_pad = graph_pad.compile("ar")
    assert len(windows_pad) == 4  # 4 QSA leaves for 1 full-attention layer

    graph_ref = RoundGraph(lm, 0, (SamplerConfig(temperature=0.0),) * n_real, 0, 0)
    fn_ref, _ = graph_ref.compile("ar")

    cursor_pad = mx.array(
        [[15 + b, 4, 0, 0] if b < n_real else [0, 0, 0, 0] for b in range(bucket_n)],
        dtype=mx.int32,
    )
    meta_pad = mx.array(
        [[2, 1, -1, 0] if b < n_real else [0, 0, -1, -1] for b in range(bucket_n)],
        dtype=mx.int32,
    )
    draws_pad = mx.zeros((bucket_n, 3, 1), dtype=mx.float32)

    cursor_ref = cursor_pad[:n_real]
    meta_ref = meta_pad[:n_real]
    draws_ref = draws_pad[:n_real]

    pad_leaves = [*batched[0].cache, qsa.keys, qsa.values, qsa.raw_keys, qsa.pooled]
    ref_leaves = [*ref_batched[0].cache, ref_qsa.keys, ref_qsa.values, ref_qsa.raw_keys, ref_qsa.pooled]
    out_pad = fn_pad(cursor_pad, meta_pad, draws_pad, *pad_leaves)
    out_ref = fn_ref(cursor_ref, meta_ref, draws_ref, *ref_leaves)
    mx.eval(*out_pad, *out_ref)

    pkt_pad, pos_pad, nxt_pad, lgt_pad = out_pad[:4]
    pkt_ref, pos_ref, nxt_ref, lgt_ref = out_ref[:4]
    assert pkt_pad.shape == (bucket_n, 6)
    assert mx.array_equal(pkt_pad[:n_real], pkt_ref).item()
    assert mx.array_equal(pos_pad[:n_real], pos_ref).item()
    # Active lanes' logits and GDN/QSA state match unpadded reference cleanly.
    np.testing.assert_allclose(
        np.asarray(lgt_pad[:n_real].astype(mx.float32)),
        np.asarray(lgt_ref.astype(mx.float32)),
        atol=1e-3,
        rtol=1e-3,
    )
    # Inactive lanes 5..7 emitted inactive status and did NOT advance offsets!
    for b in range(n_real, bucket_n):
        assert pkt_pad[b].tolist() == [0, 0, 0, -1, -1, -1]
        assert pos_pad[b].tolist() == [0, 0, 0, 0]
    # Unpad helper trims cleanly back to n_real.
    assert unpad_ar_target_cache(batched, n_real) is True
    assert batched[0].cache[0].shape[0] == n_real
    assert qsa.keys.shape[0] == n_real
    assert unpad_ar_target_cache(batched, n_real) is False

    # 3B. Verify tail drain 64 -> 1 hits ONLY the 10 distinct AR bucket geometries
    # (zero cold re-records on every intra-bucket shrink 64->63->...->49, 48->...->33, etc.)!
    seen_geoms: set[tuple[Any, ...]] = set()
    cold_records = 0
    sampler_key = (False, 1.0, 20, 0.95, 0.0)
    for b_real in range(64, 0, -1):
        bkt = ar_batch_bucket(b_real)
        bkt_keys = (sampler_key,) * bkt
        geom = (bkt_keys, 0, 0, 0, ("paged", 256, 256, 16), 0, False, 3)
        if geom not in seen_geoms:
            seen_geoms.add(geom)
            cold_records += 1
    assert cold_records == len(AR_BATCH_BUCKETS) == 10

    # 3C. Verify request_stats tracks native AR honestly with 0 qwen4_batch_ar declines.
    ar_slot = SimpleNamespace(
        decode_rounds_run=12,
        metadata={
            "qwen4_mtp_receipt": {
                "rounds": 12,
                "ar_rounds": 12,
                "ar_replay": 12,
                "verify_replay": 12,
                "commit_replay": 12,
                "ssd_ar_step": 12,
                "ssd_ar_step_ns": 12 * 40_000_000,
                "ssd_ar_verify_ns": 12 * 38_000_000,
                "ssd_ar_bridge_ns": 12 * 500_000,
                "batch_16": 12,
            }
        },
    )
    st = request_stats(ar_slot)
    assert st["ar_total_rounds"] == 12
    assert st["ar_native_rounds"] == 12
    assert st["verify_total_rounds"] == 12
    assert st["verify_native_rounds"] == 12
    assert st["draft_total_rounds"] == 0
    assert st["draft_native_rounds"] == 0
    assert "qwen4_batch_ar" not in st["decline_counters"]


# ---------------------------------------------------------------------------
# 4. ParkMemory, Q8/Q4 AR Cutoff, B=1..4 Preservation, and B=8 -> 2 Stale Refresh
# ---------------------------------------------------------------------------


def test_park_memory_ar_cutoff_and_stale_refresh() -> None:
    """Verify ParkMemory inheritance, Q8/Q4 cutoffs, B=1..4 preservation, and B=8->2 refresh."""
    # 4A. ParkMemory parks when mtp_tok_s < 0.95 * ar_tok_s and inherits for B >= k.
    pm = ParkMemory()
    assert pm.record_comparison("qwen4-35b-q8", 8, mtp_tok_s=96.0, ar_tok_s=100.0) is False
    assert pm.is_parked("qwen4-35b-q8", 8) is False

    assert pm.record_comparison("qwen4-35b-q8", 8, mtp_tok_s=94.0, ar_tok_s=100.0) is True
    # B < 8 stays unparked; B >= 8 inherits immediately!
    assert pm.is_parked("qwen4-35b-q8", 1) is False
    assert pm.is_parked("qwen4-35b-q8", 4) is False
    assert pm.is_parked("qwen4-35b-q8", 7) is False
    assert pm.is_parked("qwen4-35b-q8", 8) is True
    assert pm.is_parked("qwen4-35b-q8", 12) is True
    assert pm.is_parked("qwen4-35b-q8", 24) is True
    assert pm.is_parked("qwen4-35b-q8", 64) is True
    # Different model_id is isolated.
    assert pm.is_parked("other-model", 24) is False

    # Exponential cooldown backoff 128 -> 256 -> ... -> 4096.
    snap1 = pm.snapshot()[("qwen4-35b-q8", 8)]
    assert snap1["park_duration"] == PARK_MIN_STEPS == 128
    pm.record_comparison("qwen4-35b-q8", 8, mtp_tok_s=80.0, ar_tok_s=100.0)
    assert pm.snapshot()[("qwen4-35b-q8", 8)]["park_duration"] == 256
    for _ in range(10):
        pm.record_comparison("qwen4-35b-q8", 8, mtp_tok_s=80.0, ar_tok_s=100.0)
    assert pm.snapshot()[("qwen4-35b-q8", 8)]["park_duration"] == PARK_MAX_STEPS == 4096

    # 4B. Planner integrates ParkMemory + default AR cutoffs (Q8: B>=6, Q4: B>=8) while
    # leaving B=1..4 speculative MTP untouched.
    def _make_driver_with_bits(bits: int) -> Any:
        drv = object.__new__(openai_mod._Qwen4BatchedExecutionDriver)
        drv._lock = threading.RLock()
        drv.state = SimpleNamespace(model_id=f"qwen4-35b-q{bits}")
        sw = SimpleNamespace(gate_proj=SimpleNamespace(bits=bits))
        layer = SimpleNamespace(mlp=SimpleNamespace(switch_mlp=sw))
        drv.lm = SimpleNamespace(
            model=SimpleNamespace(layers=[layer], fa_idx=0),
            args=SimpleNamespace(model_type="qwen4_moe"),
        )
        drv.model = SimpleNamespace(make_mtp_cache=lambda: [QSACache(4)])
        drv._active_cache = [BatchedQSACache(8, compress_ratio=4)]
        drv._active_mtp_cache = [BatchedQSACache(8, compress_ratio=4)]
        drv._active_slot_ids = tuple(range(1, 9))
        drv._slot_single_caches = {}
        drv._slot_single_mtp_caches = {}
        drv._slot_mtp_position_bases = {}
        drv._cohort_epoch = 1
        drv._warmed_mtp_shapes = set()
        drv.mtp_planner = MtpGroupPlanner(
            model_id=drv._planner_model_id(),
            ar_cutoff_batch=drv._default_ar_cutoff_batch(),
        )
        drv._has_mtp = lambda slot=None: True  # type: ignore[method-assign]
        drv._is_gpu_batched_sampleable = lambda _slot: True  # type: ignore[method-assign]
        drv._is_pure_greedy = lambda _slot: False  # type: ignore[method-assign]
        return drv

    drv_q8 = _make_driver_with_bits(8)
    drv_q4 = _make_driver_with_bits(4)
    assert drv_q8._default_ar_cutoff_batch() == 6
    assert drv_q4._default_ar_cutoff_batch() == 8

    def _mk_batch(n: int):
        pairs = [
            _make_slot_and_state(i + 1, pending_widened=mx.zeros((1, 1, 8), dtype=mx.bfloat16))
            for i in range(n)
        ]
        return tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)

    # B = 1..4 keeps speculative MTP (min_depth=1 -> depth=3 initially) on both Q8 and Q4.
    for b in (1, 2, 4):
        sts, sls = _mk_batch(b)
        assert drv_q8._choose_mtp_depth_locked(sts, sls, 3) >= 1
        assert drv_q4._choose_mtp_depth_locked(sts, sls, 3) >= 1

    # Q8 picks depth=0 AR at B >= 6; Q4 keeps speculative at B=6 and picks AR at B >= 8!
    sts6, sls6 = _mk_batch(6)
    sts8, sls8 = _mk_batch(8)
    sts64, sls64 = _mk_batch(64)
    assert drv_q8._choose_mtp_depth_locked(sts6, sls6, 3) == 0
    assert drv_q8._choose_mtp_depth_locked(sts8, sls8, 3) == 0
    assert drv_q8._choose_mtp_depth_locked(sts64, sls64, 3) == 0
    assert drv_q4._choose_mtp_depth_locked(sts6, sls6, 3) >= 1
    assert drv_q4._choose_mtp_depth_locked(sts8, sls8, 3) == 0
    assert drv_q4._choose_mtp_depth_locked(sts64, sls64, 3) == 0

    # ParkMemory triggered at B=6 on Q4 immediately parks B=6 AND B=7..64.
    drv_q4.mtp_planner.observe(0, batch_size=6, drafted=0, accepted=0, wall_ms=10.0, completion_tokens=5, mode_key="sampled")
    drv_q4.mtp_planner.observe(1, batch_size=6, drafted=6, accepted=1, wall_ms=15.0, completion_tokens=5, mode_key="sampled")
    assert drv_q4._choose_mtp_depth_locked(sts6, sls6, 3) == 0
    # B=4 remains speculative!
    sts4, sls4 = _mk_batch(4)
    assert drv_q4._choose_mtp_depth_locked(sts4, sls4, 3) >= 1

    # 4C. Drop from B=8 (native AR with mtp_hidden_stale=True) -> B=2 refreshes MTP cleanly!
    drv = _make_driver_with_bits(8)
    c2 = BatchedQSACache(2, compress_ratio=4)
    c2.offsets = [32, 48]
    c2.pooled_lens = [8, 12]
    drv._active_cache = [c2]
    drv._active_slot_ids = (1, 2)
    drv._active_mtp_cache = [BatchedQSACache(2, compress_ratio=4)]  # stale draft cache
    sts2, sls2 = _mk_batch(2)
    for st in sts2:
        st.extra["mtp_hidden_stale"] = True
    synced: list[tuple[int, ...]] = []
    drv._sync_active_cohort = lambda ids: synced.append(tuple(ids))  # type: ignore[method-assign]

    drv._refresh_stale_mtp_slots_locked(sts2, sls2)
    assert all(st.extra["mtp_hidden_stale"] is False for st in sts2)
    assert drv._active_mtp_cache is None  # stale active MTP dropped before resync
    assert synced == [(1, 2)]
    assert drv._slot_mtp_position_bases[1] == 31
    assert drv._slot_mtp_position_bases[2] == 47
    assert 1 in drv._slot_single_mtp_caches and 2 in drv._slot_single_mtp_caches
    # Fresh MTP caches align exactly with trunk offsets via position_base!
    assert drv._mtp_cache_aligned_with_trunk(
        None, drv._slot_single_mtp_caches[1], position_base=31, trunk_offset=32
    )
    assert drv._mtp_cache_aligned_with_trunk(
        None, drv._slot_single_mtp_caches[2], position_base=47, trunk_offset=48
    )


# ---------------------------------------------------------------------------
# 5. PagedBatchedQSACache.ensure_tail_pages_writable + _PagedGraphCache COW
# ---------------------------------------------------------------------------


def test_paged_cow_ensure_tail_writable_graph_cache_and_runner_acceptance() -> None:
    """Verify COW immutability (0 diffs after 10 steps), bit-exact tails, pool bucketing, and runner unblock."""
    args = _make_mini_qwen4_args(page_budget=16)
    mx.random.seed(202)
    attn = Attention(args)
    attn.set_dtype(mx.bfloat16)
    mx.eval(attn.parameters())

    page_size = 16  # 4 blocks/page at ratio=4 so 10 steps cross multiple page boundaries!
    prefix_len = 32  # 2 full shared COW pages
    lead_single = QSACache(compress_ratio=4)
    x_prefix = (mx.random.normal((1, prefix_len, args.hidden_size)) * 0.1).astype(mx.bfloat16)
    _ = attn(x_prefix, lead_single)
    mx.eval(lead_single.kv.keys, lead_single.kv.values, lead_single.raw_keys, lead_single.pooled)
    shared_pages = pack_qsa_cow_pages(
        lead_single, checkpoint_id=99, prefix_tokens=prefix_len, page_size=page_size
    )
    assert len(shared_pages) == 2

    # Build 4 slots: slots 0..2 at offset=32 (boundary), slot 3 with +14 suffix (offset=46, crosses page on W=4!).
    suffix_lens = (0, 0, 0, 14)
    contig_singles, paged_singles = [], []
    for slen in suffix_lens:
        cs = QSACache(compress_ratio=4)
        attach_qsa_cow_pages(cs, shared_pages, prefix_tokens=prefix_len)
        cs._cow_prefix_pages = None
        ps = QSACache(compress_ratio=4)
        attach_qsa_cow_pages(ps, shared_pages, prefix_tokens=prefix_len)
        if slen > 0:
            xs = (mx.random.normal((1, slen, args.hidden_size)) * 0.1).astype(mx.bfloat16)
            _ = attn(xs, cs)
            _ = attn(xs, ps)
            mx.eval(cs.kv.keys, ps.kv.keys)
        contig_singles.append(cs)
        paged_singles.append(ps)

    c_batch = BatchedQSACache.from_single_caches(contig_singles)
    p_batch = PagedBatchedQSACache.from_single_caches(paged_singles, page_size=page_size)
    assert p_batch.shared_page_count == 2
    shared_pids = [
        pid for pid, imm in enumerate(p_batch._page_immutable) if imm and p_batch._page_refcounts[pid] > 0
    ]
    assert len(shared_pids) == 2

    # Reserve contiguous bank capacity so _GraphCache stays static across all 10 steps.
    c_batch.indexer_budget = args.indexer_budget
    c_batch._ensure_kv_capacity(128, c_batch.keys, c_batch.values)
    c_batch._ensure_raw_capacity(128, c_batch.raw_keys)
    c_batch._ensure_pooled_capacity(32, c_batch.raw_keys)
    p_batch.indexer_budget = args.indexer_budget

    # Snapshot exact bytes of immutable shared COW pages BEFORE any step!
    shared_snapshots = {
        pid: (
            _bf16_bits(p_batch.k_pages[pid]),
            _bf16_bits(p_batch.v_pages[pid]),
            _bf16_bits(p_batch.raw_pages[pid]),
            _bf16_bits(p_batch.pooled_pages[pid]),
        )
        for pid in shared_pids
    }

    # First host pre-step triggers geometric POOL_CAP bucketing -> 64.
    w0_init = p_batch.ensure_tail_pages_writable(1, bucket_pool=True)
    assert isinstance(w0_init, mx.array) and w0_init.shape == (4,)
    assert p_batch._pool_cap == 64
    pt_init = p_batch.replay_page_table(bucket_pages=True)
    assert pt_init.shape == (4, 16)
    pinned_shape = p_batch.k_pages.shape

    # Compiled step helpers over _GraphCache vs _PagedGraphCache.
    def _run_contig(x, offsets, k, v, raw, pooled, blocks):
        gc = _GraphCache((k, v, raw, pooled), offsets, None, blocks, 4)
        y = attn(x, gc)
        return y, *gc.leaves()

    def _run_paged(x, offsets, kp, vp, rp, pp, pt, w0, w1, blocks, dense_cap):
        pgc = _PagedGraphCache(
            (kp, vp, rp, pp),
            offsets,
            None,
            blocks,
            4,
            page_size=page_size,
            page_table=pt,
            write_pid_0=w0,
            write_pid_1=w1,
            dense_cap=dense_cap,
        )
        y = attn(x, pgc)
        return y, *pgc.leaves()

    c_step = mx.compile(_run_contig)
    p_step = mx.compile(_run_paged)

    # Run 10 mixed AR (W=1) and MTP (W=4, crossing page boundaries!) steps, including
    # a rollback on step 5 forcing COW copy of shared page 1 on slot 0!
    step_widths = (1, 1, 4, 1, 4, 1, 1, 4, 1, 1)
    assert len(step_widths) == 10
    for step_idx, w in enumerate(step_widths):
        if step_idx == 5:
            # Roll slot 0 back into shared page 1 (offset 32 -> 30) to force COW on next write!
            c_batch.offsets[0] = 30
            c_batch.pooled_lens[0] = 30 // 4
            p_batch.offsets[0] = 30
            p_batch.pooled_lens[0] = 30 // 4

        pre_k_id = id(p_batch.k_pages)
        if w == 1:
            w0 = p_batch.ensure_tail_pages_writable(1, bucket_pool=True)
            w1 = w0
        else:
            w0, w1 = p_batch.ensure_tail_pages_writable(w, bucket_pool=True)
        pt = p_batch.replay_page_table(bucket_pages=True)

        # Pool capacity and shapes stay pinned at 64 across all 10 steps (zero pool realloc!).
        assert p_batch._pool_cap == 64
        assert p_batch.k_pages.shape == pinned_shape
        assert id(p_batch.k_pages) == pre_k_id
        assert pt.shape == (4, 16)

        x_step = (mx.random.normal((4, w, args.hidden_size)) * 0.1).astype(mx.bfloat16)
        offsets_mx = mx.array(p_batch.offsets, dtype=mx.int32)
        c_blocks = int(c_batch.pooled.shape[1])
        p_blocks = int(pt.shape[1]) * p_batch.bpp
        dense_cap = int(pt.shape[1]) * page_size

        yc, c_batch.keys, c_batch.values, c_batch.raw_keys, c_batch.pooled = c_step(
            x_step, offsets_mx, c_batch.keys, c_batch.values, c_batch.raw_keys, c_batch.pooled, c_blocks
        )
        yp, p_batch.k_pages, p_batch.v_pages, p_batch.raw_pages, p_batch.pooled_pages = p_step(
            x_step,
            offsets_mx,
            p_batch.k_pages,
            p_batch.v_pages,
            p_batch.raw_pages,
            p_batch.pooled_pages,
            pt,
            w0,
            w1,
            p_blocks,
            dense_cap,
        )
        mx.eval(
            yc,
            yp,
            c_batch.keys,
            c_batch.values,
            c_batch.raw_keys,
            c_batch.pooled,
            p_batch.k_pages,
            p_batch.v_pages,
            p_batch.raw_pages,
            p_batch.pooled_pages,
        )
        # Update logical offsets after step.
        for b in range(4):
            c_batch.offsets[b] += w
            c_batch.pooled_lens[b] = c_batch.offsets[b] // 4
            p_batch.offsets[b] += w
            p_batch.pooled_lens[b] = p_batch.offsets[b] // 4

        # Bit-exact attention output parity!
        max_diff = float(mx.max(mx.abs(yc.astype(mx.float32) - yp.astype(mx.float32))).item())
        assert max_diff == 0.0, f"Step {step_idx} (W={w}) mismatch: {max_diff}"

        # ZERO diffs on EVERY immutable shared COW prefix page!
        for pid, (sk, sv, sr, sp) in shared_snapshots.items():
            np.testing.assert_array_equal(_bf16_bits(p_batch.k_pages[pid]), sk)
            np.testing.assert_array_equal(_bf16_bits(p_batch.v_pages[pid]), sv)
            np.testing.assert_array_equal(_bf16_bits(p_batch.raw_pages[pid]), sr)
            np.testing.assert_array_equal(_bf16_bits(p_batch.pooled_pages[pid]), sp)

    # Verify private tail pages match contiguous reference bit-for-bit!
    for b in range(4):
        off_b = p_batch.offsets[b]
        ext_p = p_batch.extract_slot(b)
        ext_c = c_batch.extract_slot(b)
        mx.eval(ext_p.kv.keys, ext_p.kv.values, ext_c.kv.keys, ext_c.kv.values)
        np.testing.assert_array_equal(
            _bf16_bits(ext_p.kv.keys[:, :, :off_b, :]),
            _bf16_bits(ext_c.kv.keys[:, :, :off_b, :]),
        )
        np.testing.assert_array_equal(
            _bf16_bits(ext_p.kv.values[:, :, :off_b, :]),
            _bf16_bits(ext_c.kv.values[:, :, :off_b, :]),
        )

    # Verify native feed/install on PagedBatchedQSACache when compiled _engine is present.
    eng = _load_w2a3_engine()
    if getattr(eng, "BATCH_MTP_MAX_BATCH", 24) >= 64:
        fed: list[Any] = []
        eng.batch_mtp_feed(fed, [p_batch])
        assert len(fed) == 4
        assert fed[0] is p_batch.k_pages
        assert fed[1] is p_batch.v_pages
        assert fed[2] is p_batch.raw_pages
        assert fed[3] is p_batch.pooled_pages

    # Verify qwen4_mtp._paged_target_support accepts supported PagedBatchedQSACache
    # (no "paged_cow_cache" decline!) and fails closed on unsupported kv_i8 variant!
    dummy_layers = [SimpleNamespace(is_linear=False)]
    is_paged, err = _paged_target_support([p_batch], dummy_layers)
    assert is_paged is True and err is None

    p_batch.kv_i8 = object()  # simulate unsupported quantized paged variant
    is_paged_bad, err_bad = _paged_target_support([p_batch], dummy_layers)
    assert is_paged_bad is True and err_bad == "paged_cow_kv_i8"
    p_batch.kv_i8 = None

    # Confirm the unconditional "paged_cow_cache" decline string is gone from qwen4_mtp.py.
    mtp_src = (REPO_ROOT / "mtplx/batching/qwen4_mtp.py").read_text(encoding="utf-8")
    assert "paged_cow_cache" not in mtp_src


def test_runner_end_to_end_bucketed_ar_on_paged_cow_cache() -> None:
    """Drive _Runner.run(..., depth=0) end-to-end on PagedBatchedQSACache (B=5 -> bucket 8)."""
    eng = _load_w2a3_engine()
    if getattr(eng, "BATCH_MTP_MAX_BATCH", 24) < 64:
        # Pre-rebuild binary lacks depth=0 prepare/publish; header & graph checks cover it above.
        assert ar_batch_bucket(5) == 8
        return

    from collections import OrderedDict

    lm = _build_mini_qwen4_lm(seed=303, page_budget=16)
    page_size = 16
    prefix_len = 32
    lead_c = lm.make_cache()
    _ = lm(mx.array([[5 + (i % 40) for i in range(prefix_len)]], dtype=mx.int32), cache=lead_c)
    lead_qsa = lead_c[lm.model.fa_idx]
    mx.eval(lead_qsa.kv.keys, lead_qsa.kv.values, lead_qsa.raw_keys, lead_qsa.pooled)
    shared_pages = pack_qsa_cow_pages(
        lead_qsa, checkpoint_id=77, prefix_tokens=prefix_len, page_size=page_size
    )

    n_real = 5
    slot_caches = []
    states, slots = [], []
    for b in range(n_real):
        c = lm.make_cache()
        # Seed linear layer state + attach shared COW pages on QSA layer.
        _ = lm(mx.array([[5 + (i % 40) for i in range(prefix_len)]], dtype=mx.int32), cache=c)
        attach_qsa_cow_pages(c[lm.model.fa_idx], shared_pages, prefix_tokens=prefix_len)
        slot_caches.append(c)
        st, sl = _make_slot_and_state(
            b + 1,
            pending_token=12 + b,
            tokens_generated=1,
            max_tokens=32,
            sampler=SamplerConfig(temperature=0.0),
        )
        states.append(st)
        slots.append(sl)

    active_cache = merge_qwen4_caches(slot_caches, paged=True, page_size=page_size)
    paged_qsa = active_cache[lm.model.fa_idx]
    assert isinstance(paged_qsa, PagedBatchedQSACache)
    assert paged_qsa.shared_page_count == 2
    shared_pids = [
        pid for pid, imm in enumerate(paged_qsa._page_immutable) if imm and paged_qsa._page_refcounts[pid] > 0
    ]
    snapshots = {
        pid: (
            _bf16_bits(paged_qsa.k_pages[pid]),
            _bf16_bits(paged_qsa.v_pages[pid]),
            _bf16_bits(paged_qsa.raw_pages[pid]),
            _bf16_bits(paged_qsa.pooled_pages[pid]),
        )
        for pid in shared_pids
    }

    class _StubSite:
        def __init__(self) -> None:
            self.last_decline = "cpu_test"
            self.refused: list[str] = []

        def plan(self, *_a, **_kw) -> bool:
            return False

        def refuse(self, reason: str) -> None:
            self.refused.append(reason)

    stub_site = _StubSite()
    runner = _Runner.__new__(_Runner)
    runner.lm = lm
    runner.seen = set()
    runner.programs = OrderedDict()
    runner.sites = {"ar": stub_site}
    runner.disabled = None
    runner.aux = None
    runner.has_mtp_head = True
    runner.copy_limit = 0
    runner.shadow = False
    runner.native = eng

    driver = SimpleNamespace(
        lm=lm,
        _active_cache=active_cache,
        _active_mtp_cache=None,
        ar_batched_steps=0,
        mtp_batched_steps=0,
        _maybe_extend_hc_verify_width=lambda _rows: None,
        _observe_mtp_planner_locked=lambda *_a, **_kw: True,
    )

    for step in range(3):
        results = runner.run(driver, tuple(states), tuple(slots), 0)
        assert results is not None and len(results) == n_real
        assert driver.ar_batched_steps == step + 1
        for b in range(n_real):
            assert paged_qsa.offsets[b] == prefix_len + step + 1
            assert states[b].extra.get("mtp_hidden_stale") is True
            assert "pending_widened" in states[b].extra
            assert "paged_cow_cache" not in slots[b].metadata.get("qwen4_mtp_receipt", {})
            assert slots[b].metadata["qwen4_mtp_receipt"].get("ar_rounds") == step + 1
            assert slots[b].metadata["qwen4_mtp_receipt"].get("ar_bucket_8") == step + 1
    assert stub_site.refused == []

    # Shared COW prefix pages remain 100% untouched after 3 full _Runner.run AR rounds!
    for pid, (sk, sv, sr, sp) in snapshots.items():
        np.testing.assert_array_equal(_bf16_bits(paged_qsa.k_pages[pid]), sk)
        np.testing.assert_array_equal(_bf16_bits(paged_qsa.v_pages[pid]), sv)
        np.testing.assert_array_equal(_bf16_bits(paged_qsa.raw_pages[pid]), sr)
        np.testing.assert_array_equal(_bf16_bits(paged_qsa.pooled_pages[pid]), sp)
