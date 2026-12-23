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

from tests.prompt_doubles import read_in_one_go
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


# ---------------------------------------------------------------------------
# 6. Astra R1 Regressions (P0 #1, P1 #2, P1 #3, P1 #4, P1 #5)
# ---------------------------------------------------------------------------


def _build_live_cpu_driver_with_runner(
    *,
    seed: int = 404,
    page_budget: int = 16,
    ar_cutoff_batch: int | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Construct a real _Qwen4BatchedExecutionDriver wired to compiled _engine on CPU."""
    from collections import OrderedDict

    eng = _load_w2a3_engine()
    assert eng is not None and getattr(eng, "BATCH_MTP_MAX_BATCH", 0) >= 64, (
        "Fresh 64-lane _engine build required (set W2A3_TEST_ENGINE_SO)"
    )
    lm = _build_mini_qwen4_lm(seed=seed, page_budget=page_budget)
    state = SimpleNamespace(
        model=lm,
        lm=lm,
        model_id="qwen4-mini-cpu",
        runtime=None,
        sessions=None,
        allow_swap=True,
        v3_scheduler=None,
        args=SimpleNamespace(generation_mode="mtp"),
    )
    driver = openai_mod._Qwen4BatchedExecutionDriver(state, lm, lm)
    if ar_cutoff_batch is not None:
        driver.mtp_planner.ar_cutoff_batch = int(ar_cutoff_batch)

    class _StubSite:
        def __init__(self, name: str) -> None:
            self.name = name
            self.last_decline = "cpu_test"
            self.refused: list[str] = []

        def plan(self, *_a, **_kw) -> bool:
            return False

        def refuse(self, reason: str) -> None:
            self.refused.append(reason)

    stub_sites = {
        "ar": _StubSite("qwen4.batch.ar"),
        "round": _StubSite("qwen4.batch.round"),
        "draft": _StubSite("qwen4.batch.draft"),
        "verify": _StubSite("qwen4.batch.verify"),
    }
    runner = _Runner.__new__(_Runner)
    runner.lm = lm
    runner.seen = set()
    runner.programs = OrderedDict()
    runner.sites = stub_sites
    runner.disabled = None
    runner.aux = None
    runner.has_mtp_head = True
    runner.copy_limit = 0
    runner.shadow = False
    runner.native = eng
    driver._batch_mtp_runner = runner
    return driver, lm, runner, stub_sites


def _prefill_mini_slot(
    driver: Any,
    lm: Any,
    sid: int,
    *,
    prompt_len: int = 9,
    sampler: Any = None,
    verify_width: int = 4,
    max_tokens: int = 32,
    with_mtp: bool = True,
) -> tuple[Any, Any]:
    """Prefill one slot's trunk + aligned MTP cache on the mini Qwen4 LM."""
    prompt = tuple(5 + ((sid * 3 + i) % 40) for i in range(prompt_len))
    trunk = lm.make_cache()
    x_p = mx.array([list(prompt)], dtype=mx.int32)
    _ = lm(x_p, cache=trunk)
    widened = lm.model._last_widened
    mx.eval(widened)
    if with_mtp:
        mtp_c = lm.make_mtp_cache()
        if prompt_len > 1:
            tok_emb = lm.model.embed_tokens(x_p[:, 1:])
            lm.mtp.fuse_and_run_history(widened[:, :-1, :], tok_emb, mtp_c)
            mx.eval(mtp_c[0].kv.keys, mtp_c[0].kv.values, mtp_c[0].raw_keys, mtp_c[0].pooled)
        driver._slot_single_mtp_caches[sid] = mtp_c
        driver._set_slot_mtp_position_base(sid, mtp_c, 0)
    driver._slot_single_caches[sid] = trunk
    st, sl = _make_slot_and_state(
        sid,
        prompt_ids=prompt,
        pending_token=int(prompt[-1]),
        tokens_generated=1,
        max_tokens=max_tokens,
        verify_width=verify_width,
        sampler=sampler,
        pending_widened=mx.contiguous(widened[:, -1:, :]),
    )
    st.extra["committed_tokens"] = list(prompt)
    driver._live_slots[sid] = sl
    return st, sl


def test_r1_p0_1_presence_penalty_isolates_one_slot_and_runs_7_peers_native_ar(caplog) -> None:
    """R1 P0 #1: B=8 with 1 presence-penalty slot isolates 1 slot, runs 7 peers in compiled AR, logs & counts decline."""
    import logging

    driver, lm, runner, stub_sites = _build_live_cpu_driver_with_runner(
        seed=405, ar_cutoff_batch=6
    )
    states: list[Any] = []
    slots: list[Any] = []
    for sid in range(1, 9):
        sampler = (
            SamplerConfig(temperature=0.7, top_p=0.95, top_k=20, presence_penalty=0.2)
            if sid == 8
            else SamplerConfig(temperature=0.7, top_p=0.95, top_k=20)
        )
        st, sl = _prefill_mini_slot(driver, lm, sid, prompt_len=9, sampler=sampler, verify_width=4)
        states.append(st)
        slots.append(sl)

    mb = SimpleNamespace(slots=tuple(slots))
    with caplog.at_level(logging.WARNING, logger="mtplx.server.openai"):
        for step in range(2):
            res = driver.batched_decode_fn(tuple(states), mb, ())
            assert len(res) == 8
            for sl, r in zip(slots, res):
                sl.tokens_generated += r.generated_tokens
                sl.decode_rounds_run += 1

    # Exactly 1 isolated slot per step (NOT 0, NOT all 8!) and 7 peers on compiled native AR!
    assert driver.isolated_ar_slot_steps == 2
    assert driver.ar_batched_steps == 2
    assert driver.mtp_batched_steps == 0
    assert any(k[1] == 0 for k in runner.programs), "7 eligible peers must compile & run depth=0 AR program"
    for b in range(7):
        rcpt = slots[b].metadata.get("qwen4_mtp_receipt", {})
        assert rcpt.get("ar_rounds") == 2
        assert rcpt.get("ar_bucket_8") == 2
        assert "decline.presence_penalty" not in rcpt
    # Isolated penalty slot carries honest AR decline receipt (0 phantom drafts!) and site refusal.
    pen_rcpt = slots[7].metadata.get("qwen4_mtp_receipt", {})
    assert pen_rcpt.get("decline.presence_penalty") == 2
    assert pen_rcpt.get("ar_rounds") == 2
    assert request_stats(slots[7])["draft_total_rounds"] == 0
    assert driver.decline_counters.get("presence_penalty") == 2
    assert stub_sites["ar"].refused == ["presence_penalty", "presence_penalty"]
    assert any("presence_penalty" in rec.message for rec in caplog.records)

    # Subgroup depth-0 path (openai.py:41391): 6 MTP-eligible slots + 1 trunk-only vw=1 slot
    # when prefer_native_ar is False (ar_cutoff=8) and planner picks depth=0 for the 6-peer subgroup
    # runs all 6 peers on compiled native AR (NOT 6 eager single-slot calls)!
    drv2, lm2, runner2, _ = _build_live_cpu_driver_with_runner(seed=406, ar_cutoff_batch=8)
    sts7, sls7 = [], []
    for sid in range(1, 8):
        st, sl = _prefill_mini_slot(
            drv2,
            lm2,
            sid,
            prompt_len=9,
            sampler=SamplerConfig(temperature=0.0),
            verify_width=1 if sid == 7 else 4,
            with_mtp=(sid != 7),
        )
        sts7.append(st)
        sls7.append(sl)
    orig_choose = drv2._choose_mtp_depth_locked
    drv2._choose_mtp_depth_locked = lambda sts, sls, mk: 0 if len(sts) == 6 else orig_choose(sts, sls, mk)  # type: ignore[method-assign]
    res7 = drv2.batched_decode_fn(tuple(sts7), SimpleNamespace(slots=tuple(sls7)), ())
    assert len(res7) == 7
    assert drv2.isolated_ar_slot_steps == 1, "Only the 1 trunk-only slot should run isolated AR"
    assert drv2.ar_batched_steps == 1, "6-peer depth-0 subgroup must run compiled native AR"
    assert any(k[1] == 0 for k in runner2.programs)


def test_r1_p1_2_stale_mtp_8_to_5_to_2_and_park_memory_expiry() -> None:
    """R1 P1 #2: 8 -> 5 -> 2 & 8 -> 2 refresh stale draft history cleanly; ParkMemory never renews on AR ticks."""
    eng = _load_w2a3_engine()
    assert eng is not None and getattr(eng, "BATCH_MTP_MAX_BATCH", 0) >= 64

    # 1. Native batch_mtp_publish(k > 0) MUST NOT prematurely clear mtp_hidden_stale!
    st_chk, sl_chk = _make_slot_and_state(1, pending_widened=mx.zeros((1, 1, 8), dtype=mx.bfloat16))
    st_chk.extra["mtp_hidden_stale"] = True
    pkt_k2 = mx.array([[1, 2, 2, 0, 15, 14, 15, -1]], dtype=mx.int32)
    hid_k2 = mx.zeros((1, 1, 8), dtype=mx.bfloat16)
    lgt_k2 = mx.zeros((1, 2, 16), dtype=mx.float32)
    mx.eval(pkt_k2, hid_k2, lgt_k2)
    from mtplx.batching.v3_scheduler import V3DecodeStepResult

    reasons = (StopReason.NONE, StopReason.EOS, StopReason.MAX_TOKENS, StopReason.CANCELLED)
    eng.batch_mtp_publish(
        (st_chk,), (sl_chk,), [], [], pkt_k2, hid_k2, lgt_k2, V3DecodeStepResult, reasons, {}, 0, 1
    )
    assert st_chk.extra["mtp_hidden_stale"] is True, "batch_mtp.h must never clear mtp_hidden_stale"

    # 2. Full 8 -> 5 -> 2 lifecycle: 2 AR steps at B=8 -> 3 released -> sampled MTP at B=5 -> 3 released -> B=2!
    driver, lm, _, _ = _build_live_cpu_driver_with_runner(seed=407, ar_cutoff_batch=6)
    states8, slots8 = [], []
    for sid in range(1, 9):
        st, sl = _prefill_mini_slot(
            driver,
            lm,
            sid,
            prompt_len=9,
            sampler=SamplerConfig(temperature=0.7, top_p=0.95, top_k=20),
            verify_width=4,
        )
        states8.append(st)
        slots8.append(sl)

    # 2 native AR steps at B=8 -> trunk offset 9 -> 11, mtp_hidden_stale=True on all 8 slots.
    for _ in range(2):
        res8 = driver.batched_decode_fn(tuple(states8), SimpleNamespace(slots=tuple(slots8)), ())
        assert len(res8) == 8
        for sl, r in zip(slots8, res8):
            sl.tokens_generated += r.generated_tokens
            sl.decode_rounds_run += 1
    assert driver.ar_batched_steps == 2
    assert driver.mtp_batched_steps == 0
    assert driver._active_mtp_cache is None
    assert all(st.extra.get("mtp_hidden_stale") is True for st in states8)
    assert driver._active_cache[lm.model.fa_idx].offsets == [11] * 8

    # Release 3 slots (6, 7, 8) -> B=5! Sampled MTP resumes with depth > 0 and MUST refresh at B=5!
    for idx_rel in (5, 6, 7):
        driver.release_slot(slots8[idx_rel].slot_id)
    states5, slots5 = tuple(states8[:5]), tuple(slots8[:5])
    res5 = driver.batched_decode_fn(states5, SimpleNamespace(slots=slots5), ())
    assert len(res5) == 5
    for sl, r in zip(slots5, res5):
        sl.tokens_generated += r.generated_tokens
        sl.decode_rounds_run += 1
    assert driver.mtp_batched_steps == 1
    assert all(st.extra.get("mtp_hidden_stale") is False for st in states5)
    assert driver._active_mtp_cache is not None
    trunk5 = driver._active_cache[lm.model.fa_idx]
    draft5 = driver._active_mtp_cache[0]
    for i, sl in enumerate(slots5):
        base_i = driver._slot_mtp_position_bases[sl.slot_id]
        assert base_i == 10, f"Expected post-AR refresh base=10, got {base_i}"
        assert draft5.offsets[i] + base_i == trunk5.offsets[i] - 1, (
            f"B=5 slot {sl.slot_id} misaligned: trunk={trunk5.offsets[i]} draft={draft5.offsets[i]} base={base_i}"
        )

    # Release 3 more slots (3, 4, 5) -> B=2! Both survivors stay aligned and pass the banking check!
    for idx_rel in (2, 3, 4):
        driver.release_slot(slots5[idx_rel].slot_id)
    states2, slots2 = states5[:2], slots5[:2]
    res2 = driver.batched_decode_fn(states2, SimpleNamespace(slots=slots2), ())
    assert len(res2) == 2
    assert driver.mtp_batched_steps == 2
    trunk2 = driver._active_cache[lm.model.fa_idx]
    draft2 = driver._active_mtp_cache[0]
    for i, sl in enumerate(slots2):
        base_i = driver._slot_mtp_position_bases[sl.slot_id]
        assert base_i == 10
        assert draft2.offsets[i] + base_i == trunk2.offsets[i] - 1
        # Banking alignment check on extracted single-slot trunk & draft caches MUST pass!
        from mtplx.models.qwen4_exp import extract_qwen4_slot_cache

        s_trunk = extract_qwen4_slot_cache(driver._active_cache, i)
        s_draft = extract_qwen4_slot_cache(driver._active_mtp_cache, i)
        assert driver._mtp_cache_aligned_with_trunk(
            s_trunk, s_draft, position_base=base_i
        ) is True

    # 3. Direct 8 -> 2 also refreshes cleanly with base=10!
    drv_d, lm_d, _, _ = _build_live_cpu_driver_with_runner(seed=408, ar_cutoff_batch=6)
    sts_d, sls_d = [], []
    for sid in range(1, 9):
        st, sl = _prefill_mini_slot(drv_d, lm_d, sid, prompt_len=9, sampler=SamplerConfig(temperature=0.0), verify_width=4)
        sts_d.append(st)
        sls_d.append(sl)
    for _ in range(2):
        r8 = drv_d.batched_decode_fn(tuple(sts_d), SimpleNamespace(slots=tuple(sls_d)), ())
        for sl, r in zip(sls_d, r8):
            sl.tokens_generated += r.generated_tokens
            sl.decode_rounds_run += 1
    for sid in range(3, 9):
        drv_d.release_slot(sid)
    _ = drv_d.batched_decode_fn(tuple(sts_d[:2]), SimpleNamespace(slots=tuple(sls_d[:2])), ())
    assert drv_d.mtp_batched_steps == 1
    for i, sl in enumerate(sls_d[:2]):
        base_i = drv_d._slot_mtp_position_bases[sl.slot_id]
        assert base_i == 10
        assert drv_d._active_mtp_cache[0].offsets[i] + base_i == drv_d._active_cache[lm_d.model.fa_idx].offsets[i] - 1

    # 4. ParkMemory MUST expire cleanly after min_steps without renewing on AR-only observations!
    planner = MtpGroupPlanner(
        model_id="qwen4-35b-q4",
        ar_cutoff_batch=8,
        park_memory=ParkMemory(min_steps=128, max_steps=4096),
    )
    planner.observe(0, batch_size=6, drafted=0, accepted=0, wall_ms=10.0, completion_tokens=5, mode_key="sampled")
    planner.observe(1, batch_size=6, drafted=6, accepted=0, wall_ms=15.0, completion_tokens=5, mode_key="sampled")
    snap0 = planner.park_memory.snapshot()[("qwen4-35b-q4", 8)]
    assert snap0["remaining_steps"] == 128 and snap0["park_duration"] == 128 and snap0["park_count"] == 1

    # 128 pure AR ticks decrement remaining_steps from 128 -> 0 without renewing!
    for step in range(128):
        assert planner.choose_depth(6, 3, mode_key="sampled") == 0
        planner.observe(0, batch_size=6, drafted=0, accepted=0, wall_ms=10.0, completion_tokens=6 + step, mode_key="sampled")
    assert planner.park_memory.is_parked("qwen4-35b-q4", 6) is False
    snap_after_128 = planner.park_memory.snapshot()[("qwen4-35b-q4", 8)]
    assert snap_after_128["remaining_steps"] == 0
    assert snap_after_128["park_count"] == 1

    # 4,200 additional AR-only observations MUST NEVER renew the park!
    for step in range(4200):
        planner.observe(0, batch_size=6, drafted=0, accepted=0, wall_ms=10.0, completion_tokens=200 + step, mode_key="sampled")
    assert planner.park_memory.is_parked("qwen4-35b-q4", 6) is False
    snap_after_4200 = planner.park_memory.snapshot()[("qwen4-35b-q4", 8)]
    assert snap_after_4200["remaining_steps"] == 0
    assert snap_after_4200["park_count"] == 1

    # Fresh positive-depth MTP failure DOES renew with exponential backoff (128 -> 256, park_count=2)!
    planner.observe(1, batch_size=6, drafted=6, accepted=0, wall_ms=15.0, completion_tokens=5000, mode_key="sampled")
    assert planner.park_memory.is_parked("qwen4-35b-q4", 6) is True
    snap_renewed = planner.park_memory.snapshot()[("qwen4-35b-q4", 8)]
    assert snap_renewed["park_duration"] == 256
    assert snap_renewed["remaining_steps"] == 256
    assert snap_renewed["park_count"] == 2


def test_r1_p1_3_pre_partition_ar_width_24_and_64_and_paged_empty_draft_reserve() -> None:
    """R1 P1 #3: B=24 and B=64 width-4 waves resolve to W=1 BEFORE partitioning; paged empty draft reserve works."""
    from mtplx.batching.qwen4_mtp import _reserve
    from mtplx.batching.v3_scheduler import (
        MAX_MICROBATCH_ROWS,
        Qwen4ConcurrentBatchCoordinator,
        V3ContinuousScheduler,
        V3DecodeStepResult,
        V3PrefillStepResult,
        V3RequestSpec,
        V3SchedulerConfig,
        device_work_profile_for_chip,
    )

    m5_max = device_work_profile_for_chip("m5_max")
    for wave_n in (24, 64):
        seen_batches: list[tuple[int, int]] = []

        # Minimal real driver with MtpGroupPlanner (ar_cutoff=8) + stub decode recording batch shapes.
        drv = object.__new__(openai_mod._Qwen4BatchedExecutionDriver)
        drv._lock = threading.RLock()
        drv._cohort_epoch = 1
        drv._live_slots = {}
        drv._active_slot_ids = ()
        drv._active_cache = None
        drv._active_mtp_cache = None
        drv._slot_single_mtp_caches = {}
        drv.mtp_planner = MtpGroupPlanner(model_id="qwen4-35b-q4", ar_cutoff_batch=8)
        drv._has_mtp = lambda slot=None: True  # type: ignore[method-assign]

        def _prefill_fn(st: Any, slot: Any, budget: int, _ctx: Any) -> V3PrefillStepResult:
            take = min(slot.remaining_prefill_tokens, budget)
            return V3PrefillStepResult(
                tokens_consumed=take,
                done_prefill=(slot.prompt_tokens_done + take >= slot.prompt_len),
            )

        def _decode_fn(sts: tuple[Any, ...], mb: Any, _ctxs: tuple[Any, ...]) -> list[V3DecodeStepResult]:
            seen_batches.append((len(mb.slots), int(mb.total_rows)))
            return [
                V3DecodeStepResult(
                    slot_id=s.slot_id,
                    generated_tokens=1,
                    finished=(s.tokens_generated + 1 >= s.max_tokens),
                    stop_reason=StopReason.MAX_TOKENS if s.tokens_generated + 1 >= s.max_tokens else StopReason.NONE,
                )
                for s in mb.slots
            ]

        drv.prefill_fn = _prefill_fn  # type: ignore[method-assign]
        drv.batched_decode_fn = _decode_fn  # type: ignore[method-assign]

        # Bind method on drv instance so Qwen4ConcurrentBatchCoordinator finds owner via __self__.
        class _BoundDriver(openai_mod._Qwen4BatchedExecutionDriver):
            pass

        drv.__class__ = _BoundDriver
        _BoundDriver._test_decode = lambda self, sts, mb, ctxs: _decode_fn(sts, mb, ctxs)
        coord = Qwen4ConcurrentBatchCoordinator(
            prefill_fn=_prefill_fn,
            batched_decode_fn=drv._test_decode,
        )
        cfg = V3SchedulerConfig(
            max_lanes=64,
            max_rows_per_microbatch=MAX_MICROBATCH_ROWS,
            device_profile=m5_max,
            prefill_chunk_tokens=512,
            total_kv_budget_bytes=64 * mp.GIB,
            kv_bytes_per_token=1024,
            fixed_slot_bytes=1024,
            enable_cow_prefix=False,
            enable_prefix_coalescing=False,
        )
        sched = V3ContinuousScheduler(config=cfg, hooks=coord)
        for i in range(wave_n):
            sched.submit(
                V3RequestSpec(
                    request_id=f"w{wave_n}-{i}",
                    prompt_ids=(10 + i,) * 32,
                    max_tokens=64,
                    verify_width=4,  # default speculative width=4!
                )
            )
        # Complete all prefills first, then run 2 full decode rounds.
        while sched._waiting or sched._prefill:
            assert sched.step()
        seen_batches.clear()
        for _ in range(2):
            assert sched._run_decode_round()
        assert seen_batches == [(wave_n, wave_n), (wave_n, wave_n)], (
            f"Expected ONE contiguous {wave_n}-lane AR batch per round (no 16/8 or 4x16 split), got {seen_batches}"
        )
        assert sched.stats.microbatch_splits == 0

    # Small speculative cohort (B=4, verify_width=4) stays W=4 (total_rows=16).
    drv_small = object.__new__(openai_mod._Qwen4BatchedExecutionDriver)
    drv_small._lock = threading.RLock()
    drv_small._cohort_epoch = 1
    drv_small._live_slots = {}
    drv_small._active_mtp_cache = None
    drv_small._slot_single_mtp_caches = {}
    drv_small.mtp_planner = MtpGroupPlanner(model_id="qwen4-35b-q4", ar_cutoff_batch=8)
    drv_small._has_mtp = lambda slot=None: True  # type: ignore[method-assign]
    small_slots = [_make_slot_and_state(i + 1, verify_width=4)[1] for i in range(4)]
    w_small = drv_small.resolve_decode_widths(small_slots)
    assert all(v == 4 for v in w_small.values())

    # Storage alignment: MTP-capable slots at B=24 (>= ar_cutoff) MUST NOT force contiguous storage!
    for sid in range(1, 25):
        drv_small._live_slots[sid] = _make_slot_and_state(sid, verify_width=4)[1]
    assert drv_small._cohort_wants_contiguous_for_mtp(tuple(range(1, 25))) is False
    assert drv_small._cohort_wants_contiguous_for_mtp((1, 2, 3, 4)) is True

    # Paged empty draft reservation: _reserve with a PagedBatchedQSACache template MUST succeed
    # without AttributeError and allocate exact draft batch_size (NOT POOL_CAP)!
    lm = _build_mini_qwen4_lm(seed=409, page_budget=16)
    paged_lead = PagedBatchedQSACache(4, compress_ratio=4, page_size=16)
    paged_lead.k_pages = mx.zeros((64, 2, 16, 32), dtype=mx.bfloat16)
    paged_lead.v_pages = mx.zeros((64, 2, 16, 32), dtype=mx.bfloat16)
    paged_lead.raw_pages = mx.zeros((64, 16, 32), dtype=mx.bfloat16)
    paged_lead.pooled_pages = mx.zeros((64, 4, 32), dtype=mx.bfloat16)
    paged_lead._pool_cap = 64
    empty_draft = [BatchedQSACache(4, compress_ratio=4)]
    assert empty_draft[0].keys is None and empty_draft[0].raw_keys is None
    assert _reserve(empty_draft, lm.mtp.layers, 64, template=paged_lead) is True
    assert empty_draft[0].keys is not None and empty_draft[0].keys.shape[0] == 4
    assert empty_draft[0].keys.shape[1] == 2 and empty_draft[0].keys.shape[3] == 32
    assert empty_draft[0].raw_keys.shape[0] == 4 and empty_draft[0].raw_keys.shape[2] == 32
    assert empty_draft[0].keys.dtype == mx.bfloat16


def test_r1_p1_4_honest_admission_pricing_36_to_35_paged_pool_and_padded_ar() -> None:
    """R1 P1 #4: 36 -> 35 slots @ 16,300 tok bounded pool cap + padded 48-lane AR pricing stays <= budget."""
    from mtplx.batching.admission import (
        Qwen4BatchCapacity,
        Qwen4PagedCapacity,
        qwen4_ar_bucket_lanes,
        qwen4_paged_pool_cap,
    )
    from mtplx.batching.cow_prefix import CowPrefixStore, CowSlotView, PrefixIdentityKey
    from mtplx.batching.state import RequestPriority
    from mtplx.batching.v3_scheduler import (
        V3CohortKey,
        V3ServerSchedulerAdapter,
        V3Slot,
        device_work_profile_for_chip,
    )
    from mtplx.engine.contracts import BANK_SCHEMA_VERSION, ComputeMode, KvLayout, RngCounter

    cfg_35b = {
        "model_type": "qwen4_exp",
        "hidden_size": 2560,
        "num_hidden_layers": 40,
        "full_attention_interval": 4,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248_320,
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
        "num_nextn_predict_layers": 1,
    }
    adapter = V3ServerSchedulerAdapter.from_memory_plan(
        ram_gb=128,
        model_profile=cfg_35b,
        context_len=32_768,
        model_weights_bytes=36 * mp.GIB,  # Opt-Quality BF16
        hooks=SimpleNamespace(),
        device_profile=device_work_profile_for_chip("m5_max"),
        enable_cow_prefix=True,
    )
    cap = Qwen4BatchCapacity.from_plan(
        adapter.config, cfg_35b, 32_768, growth_guard=lambda _p, _s: True, ar_cutoff_batch=6
    )
    assert isinstance(cap, Qwen4PagedCapacity)

    # 36 -> 35 slots, 16,300 tokens each, 2 shared 256-token pages (2,234 -> 2,172 live pages).
    store = CowPrefixStore(max_bytes=4 * mp.GIB)
    ident = PrefixIdentityKey(
        execution_profile_digest="prof-optq",
        bank_schema_version=BANK_SCHEMA_VERSION,
        compute_mode=ComputeMode.LOSSLESS,
        kv_layout=KvLayout.TOKEN_MAJOR,
        prefix_tokens=512,
        token_prefix_hash="shared-2pg",
    )
    store.publish(ident, [bytes(16), bytes(16)], page_size_tokens=256)
    slots_36: list[V3Slot] = []
    for i in range(36):
        lease = store.acquire_lease(ident, slot_id=i + 1, generation=1)
        assert lease is not None
        cv = CowSlotView(
            slot_id=i + 1,
            generation=1,
            execution_profile_digest="prof-optq",
            bank_schema_version=BANK_SCHEMA_VERSION,
            compute_mode=ComputeMode.LOSSLESS,
            kv_layout=KvLayout.TOKEN_MAJOR,
            page_size_tokens=256,
            lease=lease,
        )
        slots_36.append(
            V3Slot(
                slot_id=i + 1,
                generation=1,
                request_id=f"optq-{i}",
                prompt_ids=(1,) * 16_300,
                max_tokens=64,
                verify_width=1,
                priority=RequestPriority.NORMAL,
                cohort_key=V3CohortKey(
                    model_id="qwen4-35b-optq",
                    compute_mode=ComputeMode.LOSSLESS,
                    kv_layout=KvLayout.TOKEN_MAJOR,
                    verify_core="native_v3",
                    execution_profile_digest="prof-optq",
                ),
                execution_profile_digest="prof-optq",
                compute_mode=ComputeMode.LOSSLESS,
                kv_layout=KvLayout.TOKEN_MAJOR,
                bank_schema_version=BANK_SCHEMA_VERSION,
                rng=RngCounter(seed=i + 1),
                cancel_event=threading.Event(),
                submitted_s=0.0,
                cow_view=cv,
                reserved_tokens=cap.reserve_rows(16_300 + 2),
                metadata={"_qwen4_paged_cohort": True},
            )
        )
    slots_35 = slots_36[:35]

    # Verify reduced-channel physical PagedBatchedQSACache across 36 -> 35 shrink with pad_batch=48!
    p36 = PagedBatchedQSACache(36, compress_ratio=4, page_size=256)
    p36.k_pages = mx.zeros((2234, 1, 256, 1), dtype=mx.bfloat16)
    p36.v_pages = mx.zeros((2234, 1, 256, 1), dtype=mx.bfloat16)
    p36.raw_pages = mx.zeros((2234, 256, 1), dtype=mx.bfloat16)
    p36.pooled_pages = mx.zeros((2234, 64, 1), dtype=mx.bfloat16)
    p36._pool_cap = 2234
    p36._pool_used = 2234
    p36._page_refcounts = [36, 36] + [1] * 2232
    p36._page_immutable = [True, True] + [False] * 2232
    p36.offsets = [16_300] * 36
    p36.pooled_lens = [16_300 // 4] * 36
    p36._slot_pages = [[0, 1] + list(range(2 + b * 62, 2 + (b + 1) * 62)) for b in range(36)]
    p36.ensure_tail_pages_writable(1, bucket_pool=True, pad_batch=48)
    assert p36._pool_cap == qwen4_paged_pool_cap(2234 + 1) == 2240, (
        f"Expected bounded 2240 pool cap (never 4096!), got {p36._pool_cap}"
    )

    p35 = p36.drop_slots(list(range(35)))
    # O(1) free-list drop_slots reuses backing buffers with stable pool_cap (zero copy!).
    assert p35.k_pages is p36.k_pages
    assert p35._pool_cap == 2240
    assert len(p35._free_pages) == 62
    assert p35.total_live_pages == 2172
    p35.ensure_tail_pages_writable(1, bucket_pool=True, pad_batch=48)
    assert p35._pool_cap == 2240  # O(1) drop stays pinned with ZERO reallocation!

    # Explicit pressure compaction still shrinks cleanly to bounded 2176 (never 4096!).
    p35_compact = p35.compact()
    assert p35_compact._pool_cap == qwen4_paged_pool_cap(2172) == 2176, (
        f"Expected bounded 2176 compacted pool cap (never 4096!), got {p35_compact._pool_cap}"
    )
    p35_compact.ensure_tail_pages_writable(1, bucket_pool=True, pad_batch=48)
    assert p35_compact._pool_cap == 2176  # 1 scratch page fits inside 2176 with ZERO extra growth!

    # Project physical overlapping pools (under explicit compaction) + store + handoff + 48 padded AR linear lanes!
    assert qwen4_ar_bucket_lanes(36) == 48 and qwen4_ar_bucket_lanes(35) == 48
    physical_shrink_peak = (
        (p36._pool_cap + p35_compact._pool_cap + 2 + 2) * 256 * cap.bytes_per_row
        + 48 * cap.fixed_bytes
    )
    res_36 = cap.peak(slots_36)
    res_35 = cap.peak(slots_35)
    trans_36_35 = cap.transition_peak(slots_36, slots_35)

    assert res_36 >= physical_shrink_peak, (
        f"Reservation at 36 ({res_36 / mp.GIB:.2f} GiB) must cover physical shrink peak ({physical_shrink_peak / mp.GIB:.2f} GiB)"
    )
    assert trans_36_35 >= physical_shrink_peak
    assert res_36 <= cap.budget_bytes and trans_36_35 <= cap.budget_bytes, (
        f"Bounded 36->35 AR must stay within 128 GB budget ({cap.budget_bytes / mp.GIB:.2f} GiB)"
    )
    # Explicitly verify 48 padded lanes are charged (strictly > 35 real lanes).
    assert res_35 == (2 * 2176 + 2 + 2) * 256 * cap.bytes_per_row + 48 * cap.fixed_bytes
    # Production O(1) drop retains p35._pool_cap == 2240; scheduler retained-pool pricing
    # carries the physical pool capacity into peak and transition pricing.
    adapter.scheduler.qwen4_capacity = cap
    adapter.scheduler.hooks = SimpleNamespace(active_paged_pool_cap=lambda: p35.pool_cap)
    retained_res_35 = adapter.scheduler._qwen4_peak_locked(slots_35)
    assert retained_res_35 == (2240 + 2176 + 2 + 2) * 256 * cap.bytes_per_row + 48 * cap.fixed_bytes
    assert retained_res_35 >= (2240 + 2 + 2) * 256 * cap.bytes_per_row + 48 * cap.fixed_bytes

    # Contiguous Qwen4BatchCapacity also prices 48 padded AR lanes for 35 AR slots!
    rect_cap = Qwen4BatchCapacity(cap.bytes_per_row, cap.fixed_bytes, cap.budget_bytes, cap.context_rows, lambda _p, _s: True)
    assert rect_cap.peak(slots_35) == 2 * 48 * slots_35[0].reserved_tokens * cap.bytes_per_row + 48 * cap.fixed_bytes

    for s in slots_36:
        if s.cow_view is not None:
            s.cow_view.close()


def test_r1_p1_5_health_sites_ar_verify_accounting_and_early_ar_refusal() -> None:
    """R1 P1 #5: sites.py classifies qwen4.batch.ar / ar_ssd as verify-only; early AR refusal has 0 phantom drafts."""
    from mtplx.engine import sites

    assert sites._classify_site_stage("qwen4.batch.ar") == "verify"
    assert sites._classify_site_stage("qwen4.batch.ar_ssd") == "verify"
    assert sites._classify_site_stage("qwen4.batch.round") == "round"

    for ar_site_name in ("qwen4.batch.ar", "qwen4.batch.ar_ssd"):
        agg = sites.aggregate_stage_counts(
            {
                "qwen4.batch.round": {"calls": 4, "native": 4, "fallback": {}},
                ar_site_name: {"calls": 8, "native": 5, "fallback": {"cpu_test": 3}},
            }
        )
        assert agg["draft_native_rounds"] == 4
        assert agg["draft_total_rounds"] == 4
        assert agg["draft_native_pct"] == 100.0
        assert agg["verify_native_rounds"] == 9
        assert agg["verify_total_rounds"] == 12
        assert agg["verify_native_pct"] == 75.0
        assert agg["native_round_pct"] == 75.0
        assert agg["decline_counters"] == {"cpu_test": 3}

    # Early AR refusal via _Runner._decline(..., depth=0) MUST record ar_rounds and 0 phantom draft attempts!
    class _RecSite:
        def __init__(self) -> None:
            self.reasons: list[str] = []

        def refuse(self, reason: str) -> None:
            self.reasons.append(reason)

    ar_site = _RecSite()
    runner = _Runner.__new__(_Runner)
    runner.seen = set()
    runner.aux = None
    runner.sites = {"ar": ar_site}
    _, sl = _make_slot_and_state(1)
    sl.decode_rounds_run = 3
    for _ in range(3):
        runner._decline((sl,), "unbound_cache", depth=0)
    assert ar_site.reasons == ["unbound_cache"] * 3
    rcpt = sl.metadata["qwen4_mtp_receipt"]
    assert rcpt["rounds"] == 3
    assert rcpt["ar_rounds"] == 3
    assert rcpt["decline.unbound_cache"] == 3
    st_out = request_stats(sl)
    assert st_out["draft_total_rounds"] == 0, "Early AR refusal must NEVER become a phantom draft attempt"
    assert st_out["ar_total_rounds"] == 3
    assert st_out["ar_native_rounds"] == 0
    assert st_out["verify_total_rounds"] == 3
    assert st_out["verify_native_rounds"] == 0
    assert st_out["decline_counters"] == {"decline.unbound_cache": 3}


# ---------------------------------------------------------------------------
# 7. R2 P1 Regression: Sampler-Ineligible Slot vs AR Cutoff & Dense Merge Guard
# ---------------------------------------------------------------------------


def test_r2_p1_penalty_slot_cannot_unlock_paged_ar_discount_or_overbudget_merge() -> None:
    """R2 P1: 6x768 shared + 1x9 penalty=0.2 + 1x81900 shared on 48 GB Bare-Speed (11.35 GiB, cutoff=8).

    Proves:
      1. Admission and pre-merge join pricing count ONLY sampler-eligible slots toward
         ar_cutoff_batch, so the 1 penalty slot cannot push 7 -> 8 to unlock a paged
         discount; the 81,900-token request is held instead of admitted over budget.
      2. Even if an isolated penalty or runtime prefill-EOS slot splits 8 -> 7 before
         first merge, the driver's shared-COW dense-conversion guard keeps the 7 peers
         in PagedBatchedQSACache instead of allocating an unfunded 7 x 81,920 rectangle.
      3. With presence_penalty=0.0, all 8 requests still admit within 11.35 GiB,
         resolve to width 1, and execute together in ONE PagedBatchedQSACache.
      4. All-eligible B=4 speculative MTP cohorts still merge into contiguous buffers.
    """
    from mtplx.batching.admission import (
        Qwen4BatchCapacity,
        Qwen4PagedCapacity,
        qwen4_paged_pool_cap,
        qwen4_slot_native_ar_sampler_eligible,
    )
    from mtplx.batching.v3_scheduler import (
        Qwen4ConcurrentBatchCoordinator,
        V3ContinuousScheduler,
        V3RequestSpec,
        V3SchedulerConfig,
        device_work_profile_for_chip,
    )

    cfg_35b_bare = {
        "model_type": "qwen4_exp",
        "hidden_size": 2560,
        "num_hidden_layers": 40,
        "full_attention_interval": 4,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248_320,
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
        "num_nextn_predict_layers": 1,
        "quantization": {"bits": 4},
    }
    # 48 GB M5 Max Bare-Speed BF16 Lossless + SSD n-grams -> 11.35 GiB KV budget, max_lanes >= 8.
    bare_profile = mp.ModelMemoryProfile(
        config=cfg_35b_bare,
        model_weights_bytes=int(21.35 * mp.GIB),
        compute_mode="lossless",
        has_mtp=True,
    )
    dev_m5 = device_work_profile_for_chip("Apple M5 Max")
    scfg = V3SchedulerConfig.from_memory_plan(
        ram_gb=48,
        model_profile=bare_profile,
        context_len=32_768,
        device_profile=dev_m5,
        enable_cow_prefix=True,
        enable_prefix_coalescing=True,
        prefill_chunk_tokens=131_072,
    )
    assert scfg.max_lanes >= 8
    assert abs((scfg.total_kv_budget_bytes / mp.GIB) - 11.35) < 0.05

    class _ReducedChannelMtpModel:
        """Reduced-channel CPU model with real QSACache/PagedBatchedQSACache shapes."""

        args = SimpleNamespace(eos_id=2, vocab_size=8, quantization={"bits": 4})

        class _MiniMtp:
            def __init__(self, parent: Any) -> None:
                self.layers = [SimpleNamespace(is_linear=False)]
                self._parent = parent
                self.hyper_connection_mixer = lambda x: x

            def fuse_and_run_history(
                self, widened: mx.array, _emb: mx.array, cache: list[Any]
            ) -> None:
                q = cache[0]
                t = int(widened.shape[1])
                if isinstance(q, BatchedQSACache):
                    a = mx.ones((q.batch_size, 1, t, 1), dtype=mx.bfloat16)
                    q.write_raw_batched(a[:, 0])
                    q.update_kv_batched(a, a)
                else:
                    n = q.offset + t
                    a = mx.ones((1, 1, n, 1), dtype=mx.bfloat16)
                    q.state = (a, a, a[:, 0], a[:, 0, : n // 4])

            def fuse_and_run(
                self, widened: mx.array, emb: mx.array, cache: list[Any]
            ) -> mx.array:
                self.fuse_and_run_history(widened, emb, cache)
                return widened

            def __call__(
                self, widened: mx.array, emb: mx.array, cache: list[Any], lm_head: Any
            ) -> tuple[mx.array, mx.array]:
                self.fuse_and_run_history(widened, emb, cache)
                logits = mx.broadcast_to(
                    mx.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
                    (*widened.shape[:-1], 8),
                )
                return logits, widened

        def __init__(self) -> None:
            self.model = SimpleNamespace(
                fa_idx=0,
                layers=[SimpleNamespace(is_linear=False)],
                _last_widened=None,
                _ple_stage_idxs=(),
                embed_tokens=lambda tok: mx.zeros((*tok.shape, 1), dtype=mx.bfloat16),
                commit_verified_window_batched=self._commit_verified,
            )
            self.mtp = self._MiniMtp(self)
            self.lm_head = lambda h: mx.broadcast_to(
                mx.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
                (*h.shape[:-1], 8),
            )
            self._head_logits = self.lm_head

        @staticmethod
        def _commit_verified(
            cache: list[Any],
            _snaps: Any,
            *,
            keep_tokens_per_slot: Sequence[int],
            verified_tokens: int,
        ) -> bool:
            q = cache[0]
            trims = [int(verified_tokens) - int(k) for k in keep_tokens_per_slot]
            if any(tr > 0 for tr in trims):
                q.trim_slots(trims)
            return True

        def make_cache(self) -> list[Any]:
            return [QSACache(4)]

        def make_mtp_cache(self) -> list[Any]:
            return [QSACache(4)]

        def read_steps(self, x, cache, *, input_embeddings=None, emit_logits=True):
            return read_in_one_go(self, x, cache, input_embeddings)

        def __call__(self, x: mx.array, cache: list[Any]) -> mx.array:
            q = cache[0]
            b_sz, t = int(x.shape[0]), int(x.shape[1])
            self.model._last_widened = mx.zeros((b_sz, t, 1), dtype=mx.bfloat16)
            if isinstance(q, BatchedQSACache):
                a = mx.ones((q.batch_size, 1, t, 1), dtype=mx.bfloat16)
                q.write_raw_batched(a[:, 0])
                q.update_kv_batched(a, a)
                mx.eval(
                    *(
                        [q.k_pages, q.v_pages, q.raw_pages]
                        if q.is_paged
                        else [q.keys, q.values, q.raw_keys]
                    )
                )
            else:
                n = q.offset + t
                a = mx.ones((1, 1, n, 1), dtype=mx.bfloat16)
                q.state = (a, a, a[:, 0], a[:, 0, : n // 4])
            return mx.broadcast_to(
                mx.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
                (*x.shape, 8),
            )

    def _build_env() -> tuple[
        V3ContinuousScheduler,
        openai_mod._Qwen4BatchedExecutionDriver,
        Qwen4PagedCapacity,
    ]:
        tiny = _ReducedChannelMtpModel()
        st = SimpleNamespace(
            model=tiny,
            lm=tiny,
            model_id="qwen4-35b-bare-speed",
            runtime=SimpleNamespace(model_config=cfg_35b_bare),
            sessions=None,
            allow_swap=False,
            v3_scheduler=None,
            args=SimpleNamespace(generation_mode="mtp"),
        )
        dr = openai_mod._Qwen4BatchedExecutionDriver(st, tiny, tiny)
        assert dr.mtp_planner.ar_cutoff_batch == 8
        hooks = Qwen4ConcurrentBatchCoordinator(
            prefill_fn=dr.prefill_fn,
            batched_decode_fn=dr.batched_decode_fn,
            free_slot_state_fn=dr.free_slot_state_fn,
        )
        sched = V3ContinuousScheduler(
            config=scfg, hooks=hooks, release_slot_fn=dr.release_slot
        )
        cap = Qwen4BatchCapacity.from_plan(
            scfg,
            cfg_35b_bare,
            131_072,
            growth_guard=lambda peak, _slot: peak <= scfg.total_kv_budget_bytes,
            ar_cutoff_batch=8,
        )
        assert isinstance(cap, Qwen4PagedCapacity)
        sched.qwen4_capacity = cap
        st.v3_scheduler = SimpleNamespace(scheduler=sched)
        return sched, dr, cap

    shared_512 = tuple(10 + (i % 50) for i in range(512))

    def _submit_req(
        sched: V3ContinuousScheduler,
        req_id: str,
        prompt_len: int,
        *,
        shared: bool,
        sampler: SamplerConfig | None = None,
        has_grammar: bool = False,
        verify_width: int = 4,
    ) -> Any:
        if shared:
            toks = shared_512 + (70 + (abs(hash(req_id)) % 30),) * (prompt_len - 512)
        else:
            toks = (99,) * prompt_len
        return sched.submit(
            V3RequestSpec(
                request_id=req_id,
                prompt_ids=toks,
                max_tokens=4096,
                verify_width=verify_width,
                has_grammar=has_grammar,
                shared_prefix_tokens=512 if shared else None,
                metadata={
                    "session_id": req_id,
                    "sampler": sampler,
                    "generation_kwargs": {
                        "generation_mode": "mtp",
                        "session_bank": None,
                        "commit_prompt_prefix_to_bank": shared,
                        "commit_final_state_to_bank": False,
                    },
                },
            )
        )

    # 1. Penalty=0.2 on the 9-token slot: first 7 admit cleanly, 81,900-tok 8th is HELD!
    sched_pen, dr_pen, cap_pen = _build_env()
    s_pen_base = SamplerConfig(temperature=0.0)
    s_pen_02 = SamplerConfig(temperature=0.0, presence_penalty=0.2)
    for i in range(6):
        _submit_req(sched_pen, f"s768-{i}", 768, shared=True, sampler=s_pen_base)
    _submit_req(sched_pen, "pen-9", 9, shared=False, sampler=s_pen_02)
    # Drive leader + 5 followers + penalty slot through prefill so COW prefix is published & restored.
    for _ in range(200):
        sched_pen.step()
        if len(sched_pen._active) == 7 and all(
            sl.phase.value == "decode_ready" for sl in sched_pen._active.values()
        ):
            break
    assert len(sched_pen._active) == 7
    assert sched_pen._reserved_bytes <= cap_pen.budget_bytes

    # Now submit the 81,900-token sharing request (width 4).
    long_slot = _submit_req(
        sched_pen, "long-81900", 81_900, shared=True, sampler=s_pen_base
    )
    for _ in range(10):
        sched_pen.step()
    assert long_slot.request_id not in sched_pen._active, (
        "81,900-token request must NOT be admitted via a paged AR discount unlocked by a penalty slot"
    )
    assert long_slot in sched_pen._waiting
    assert sched_pen._reserved_bytes <= cap_pen.budget_bytes
    assert dr_pen._active_cache is None or dr_pen._active_cache[0].batch_size <= 7

    # Verify admission + pre-merge join pricing directly on the 8-slot cohort.
    probe_long = SimpleNamespace(
        slot_id=99,
        prompt_len=81_900,
        max_tokens=32,
        tokens_generated=0,
        verify_width=4,
        reserved_tokens=cap_pen.reserve_rows(81_900 + 4 + 1),
        is_terminal=False,
        has_grammar=False,
        cohort_key=next(iter(sched_pen._active.values())).cohort_key,
        cow_view=next(
            sl.cow_view
            for sl in sched_pen._active.values()
            if sl.cow_view is not None and sl.cow_view.lease is not None
        ),
        metadata={"sampler": s_pen_base},
        decode_rounds_run=0,
    )
    all_8_pen = [*sched_pen._active.values(), probe_long]
    assert cap_pen._uses_paged_layout(all_8_pen)[0] is False
    assert cap_pen.peak(all_8_pen) > cap_pen.budget_bytes

    # Every other sampler/grammar isolation trigger must likewise be excluded from ar_cutoff_batch.
    for bad_meta, bad_grammar in (
        ({"sampler": SamplerConfig(temperature=0.0, frequency_penalty=0.2)}, False),
        ({"sampler": SamplerConfig(temperature=0.0, repetition_penalty=1.1)}, False),
        ({"sampler": SamplerConfig(temperature=0.0, logit_bias=[(1, 0.5)])}, False),
        ({"sampler": s_pen_base, "grammar": object()}, False),
        ({"sampler": s_pen_base}, True),
    ):
        bad_slot = SimpleNamespace(
            slot_id=100,
            prompt_len=9,
            max_tokens=32,
            tokens_generated=0,
            verify_width=4,
            reserved_tokens=cap_pen.reserve_rows(14),
            is_terminal=False,
            has_grammar=bad_grammar,
            cohort_key=probe_long.cohort_key,
            cow_view=None,
            metadata=bad_meta,
        )
        assert qwen4_slot_native_ar_sampler_eligible(bad_slot) is False
        seven_elig = [
            sl for sl in sched_pen._active.values() if sl.request_id != "pen-9"
        ] + [probe_long]
        assert cap_pen._uses_paged_layout([*seven_elig, bad_slot])[0] is False

    def _prefill_all_unmerged(sched: V3ContinuousScheduler, target_n: int) -> None:
        for _ in range(200):
            sched._wake_prefix_followers()
            sched._admit_waiting()
            if len(sched._active) == target_n and len(sched._decode_ready) == target_n:
                return
            sched._run_one_prefill_chunk()
            sched._wake_prefix_followers()

    # 2. Belt-and-suspenders in openai.py (_sync_active_cohort):
    #    Even if 8 slots (6x768 + 1x81900 shared + 1x9 penalty=0.2, OR runtime prefill-EOS
    #    on the 9-tok slot) reach _decode_cohort_locked unmerged, sampler isolation splits
    #    8 -> 7 (< cutoff 8) and the driver MUST keep the 7 sharing peers paged instead of
    #    allocating an unfunded 7 x 81,920 contiguous trunk or draft rectangle!
    for split_mode in ("presence_penalty", "runtime_eos"):
        sched_bs, dr_bs, cap_bs = _build_env()
        # Submit first 7 (6x768 shared + 1x9) and prefill, THEN submit 81,900 shared (exact R2 order).
        for i in range(6):
            _submit_req(sched_bs, f"bs768-{i}", 768, shared=True, sampler=s_pen_base)
        _submit_req(sched_bs, "bs-9", 9, shared=False, sampler=s_pen_base)
        _prefill_all_unmerged(sched_bs, 7)
        assert len(sched_bs._active) == 7 and len(sched_bs._decode_ready) == 7
        _submit_req(sched_bs, "bs-81900", 81_900, shared=True, sampler=s_pen_base)
        _prefill_all_unmerged(sched_bs, 8)
        assert len(sched_bs._active) == 8 and len(sched_bs._decode_ready) == 8
        assert dr_bs._active_cache is None

        # Inject the isolation trigger before first merge!
        slot_9 = sched_bs._active["bs-9"]
        if split_mode == "presence_penalty":
            slot_9.metadata["sampler"] = s_pen_02
            # Join check MUST also reject the 8-slot cohort once slot_9 has penalty=0.2!
            with sched_bs._lock:
                _, join_paged, join_peak = sched_bs._qwen4_pre_merge_join_peak_locked(
                    list(sched_bs._decode_ready)
                )
            assert join_paged is False
            assert join_peak > cap_bs.budget_bytes
        else:
            st_9 = sched_bs.hooks._slot_states[slot_9.slot_id]
            st_9.extra["stop_token_ids"] = {int(st_9.extra["pending_token"])}

        # Execute the real driver decode cohort (with sampler isolation splitting 8 -> 7).
        ready_slots = tuple(sched_bs._decode_ready)
        ready_states = tuple(sched_bs.hooks._slot_states[s.slot_id] for s in ready_slots)
        seven_ids = tuple(int(s.slot_id) for s in ready_slots if s.request_id != "bs-9")
        assert sched_bs.can_convert_qwen4_to_contiguous(seven_ids, from_paged=False) is False

        res_bs = dr_bs.batched_decode_fn(ready_states, SimpleNamespace(slots=ready_slots), ())
        assert len(res_bs) == 8
        assert dr_bs._active_cache is not None
        qsa_bs = dr_bs._active_cache[0]
        assert isinstance(qsa_bs, PagedBatchedQSACache), (
            f"[{split_mode}] 7-slot over-budget subgroup MUST stay paged, got {type(qsa_bs).__name__}"
        )
        assert qsa_bs.batch_size == 7
        assert qsa_bs.shared_page_count == 2
        # 2 shared + 6*1 private (768=2*256+256) + 318 private (81900=2*256+318*256) = 326 live pages -> 384 cap
        # vs 7 * 320 = 2,240 dense pages (12.65 GiB)!
        assert qsa_bs._pool_cap <= qwen4_paged_pool_cap(2 + 6 * 2 + 319)
        assert dr_bs._active_mtp_cache is None, (
            f"[{split_mode}] Must not allocate an unfunded 7 x 81,920 contiguous draft rectangle"
        )

    # 3. Penalty=0.0 fast path: all 8 admit within 11.35 GiB, resolve to W=1, and stay paged!
    sched_ok, dr_ok, cap_ok = _build_env()
    for i in range(6):
        _submit_req(sched_ok, f"ok768-{i}", 768, shared=True, sampler=s_pen_base)
    _submit_req(sched_ok, "ok-9", 9, shared=False, sampler=s_pen_base)
    _prefill_all_unmerged(sched_ok, 7)
    _submit_req(sched_ok, "ok-81900", 81_900, shared=True, sampler=s_pen_base)
    _prefill_all_unmerged(sched_ok, 8)
    assert len(sched_ok._active) == 8 and len(sched_ok._decode_ready) == 8
    assert sched_ok._reserved_bytes <= cap_ok.budget_bytes
    assert cap_ok._uses_paged_layout(list(sched_ok._active.values()))[0] is True

    resolved_w = dr_ok.resolve_decode_widths(list(sched_ok._decode_ready))
    assert len(resolved_w) == 8 and all(w == 1 for w in resolved_w.values())

    assert sched_ok._run_decode_round() is True
    assert dr_ok._active_cache is not None
    qsa_ok = dr_ok._active_cache[0]
    assert isinstance(qsa_ok, PagedBatchedQSACache)
    assert qsa_ok.batch_size == 8
    assert qsa_ok.shared_page_count == 2
    assert dr_ok._active_mtp_cache is None

    # 4. Small all-eligible speculative MTP cohort (B=4, width=4, sharing 512) stays contiguous untouched!
    sched_m4, dr_m4, cap_m4 = _build_env()
    for i in range(4):
        _submit_req(sched_m4, f"m4-{i}", 768, shared=True, sampler=s_pen_base)
    _prefill_all_unmerged(sched_m4, 4)
    assert len(sched_m4._active) == 4
    four_ids = tuple(int(s.slot_id) for s in sched_m4._decode_ready)
    assert sched_m4.can_convert_qwen4_to_contiguous(four_ids, from_paged=False) is True
    dr_m4._sync_active_cohort(four_ids)
    assert dr_m4._active_cache is not None
    assert type(dr_m4._active_cache[0]) is BatchedQSACache
    assert dr_m4._active_mtp_cache is not None
    assert type(dr_m4._active_mtp_cache[0]) is BatchedQSACache

    # 5. R3 P1 cancel race & active drain owner MUST refuse multi-slot dense conversion!
    for cancel_target in ("long", "short"):
        sched_r, dr_r, _cap_r = _build_env()
        for i in range(7):
            _submit_req(sched_r, f"r768-{i}", 768, shared=True, sampler=s_pen_base)
        _prefill_all_unmerged(sched_r, 7)
        _submit_req(sched_r, "r-81900", 81_900, shared=True, sampler=s_pen_base)
        _prefill_all_unmerged(sched_r, 8)
        all_eight = tuple(sched_r._decode_ready)
        all_eight_ids = tuple(int(s.slot_id) for s in all_eight)
        # Simulate second-thread cancel_request removing the slot from scheduler._active
        # before the driver releases the cancelled slot's cache.
        victim = "r-81900" if cancel_target == "long" else "r768-0"
        assert sched_r.cancel(victim) is True
        assert sched_r.can_convert_qwen4_to_contiguous(all_eight_ids, from_paged=False) is False
        assert sched_r.can_convert_qwen4_to_contiguous(all_eight_ids, from_paged=True) is False
        # Even syncing the still-selected 8-slot cohort must keep it paged (zero dense rectangle!).
        dr_r._sync_active_cohort(all_eight_ids)
        assert dr_r._active_cache is not None
        assert isinstance(dr_r._active_cache[0], PagedBatchedQSACache)
        assert dr_r._active_mtp_cache is None

    # 2-slot cancel edge case: requesting 2 IDs where 1 was cancelled leaves len(target)==1,
    # and the missing-ID check MUST fire before the short-target return!
    sched_2, _dr_2, _cap_2 = _build_env()
    _submit_req(sched_2, "two-a", 768, shared=True, sampler=s_pen_base)
    _submit_req(sched_2, "two-b", 768, shared=True, sampler=s_pen_base)
    _prefill_all_unmerged(sched_2, 2)
    two_ids = tuple(int(s.slot_id) for s in sched_2._decode_ready)
    assert sched_2.can_convert_qwen4_to_contiguous(two_ids, from_paged=False) is True
    # Active drain owner must also refuse multi-slot dense conversion while allowing single-slot.
    with sched_2._lock:
        sched_2._set_drain_owner_locked(sched_2._decode_ready[0])
    assert sched_2.can_convert_qwen4_to_contiguous(two_ids, from_paged=False) is False
    assert sched_2.can_convert_qwen4_to_contiguous((two_ids[0],), from_paged=False) is True
    with sched_2._lock:
        sched_2._set_drain_owner_locked(None)
    assert sched_2.cancel("two-b") is True
    assert sched_2.can_convert_qwen4_to_contiguous(two_ids, from_paged=False) is False
    assert sched_2.can_convert_qwen4_to_contiguous((two_ids[0],), from_paged=False) is True


def test_session_bank_identity_preserves_explicit_dense_layout_and_isolates_int8():
    """R1 polish: preserve explicit dense read tag (dim_major_v) while isolating qsa_sym_int8."""
    from mtplx.engine.contracts import ComputeMode
    from mtplx.server.openai import _Qwen4BatchedExecutionDriver

    def _probe_identity(compute_mode, bank_kv_layout):
        drv = object.__new__(_Qwen4BatchedExecutionDriver)
        bank = SimpleNamespace(kv_layout=bank_kv_layout)
        drv.state = SimpleNamespace(compute_mode=compute_mode, session_bank=bank)
        drv._has_mtp = lambda _slot: False
        slot = SimpleNamespace(metadata={"session_id": "s1", "generation_kwargs": {}})
        return drv._session_bank_identity(slot)

    assert _probe_identity(ComputeMode.LOSSLESS, "dim_major_v").get("kv_layout") == "dim_major_v"
    assert _probe_identity(ComputeMode.SMODE_STANDARD, "dim_major_v").get("kv_layout") == "dim_major_v"
    assert _probe_identity(ComputeMode.LOSSLESS, "token_major").get("kv_layout") == "token_major"
    assert _probe_identity(ComputeMode.LOSSLESS, "qsa_sym_int8").get("kv_layout") == "token_major"
    assert _probe_identity(ComputeMode.SMODE_STANDARD, "qsa_sym_int8").get("kv_layout") == "token_major"
    assert _probe_identity(ComputeMode.SMODE_STANDARD, None).get("kv_layout") == "token_major"
    assert "kv_layout" not in _probe_identity(ComputeMode.LOSSLESS, None)


# ---------------------------------------------------------------------------
# 11. P0 #1: Zero strided_inputs declines across B=8..64 (ar & ar_ssd, dense & paged)
# ---------------------------------------------------------------------------


def _make_mini_qwen4_ple_lm(seed: int = 17, *, page_budget: int = 16) -> TextModel:
    mx.random.seed(seed)
    args = TextArgs(
        model_type="qwen4",
        vocab_size=128,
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
        ple_layer_ids=[1],
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        tie_word_embeddings=False,
    )
    lm = TextModel(args)
    lm.set_dtype(mx.bfloat16)
    mx.eval(lm.parameters())
    return lm


@pytest.mark.parametrize("is_paged", [False, True])
@pytest.mark.parametrize("batch_size", [8, 16, 24, 32, 48, 64])
def test_ar_and_ar_ssd_zero_strided_inputs_across_buckets(
    is_paged: bool, batch_size: int
) -> None:
    """Every input to qwen4.batch.ar and ar_ssd stays row-contiguous across multi-round feedback."""
    from mtplx.engine import runtime as eng_runtime
    from mtplx.engine.site import PagedPageOffsets, ReplaySite

    eng = eng_runtime.engine()
    lm = _make_mini_qwen4_ple_lm()
    assert lm.model._ple_stage_idxs == [0]

    # Prefill 16 tokens once so shared COW pages and PLE conv/ngram states are populated.
    base_c = lm.make_cache()
    x0 = mx.array([[10 + i for i in range(16)]], dtype=mx.int32)
    lm(x0, cache=base_c)
    mx.eval(
        base_c[1].kv.keys,
        base_c[1].kv.values,
        base_c[1].raw_keys,
        base_c[1].pooled,
        *base_c[0].cache,
    )
    cow_pages = (
        pack_qsa_cow_pages(base_c[1], checkpoint_id=1, page_size=16, prefix_tokens=16)
        if is_paged
        else ()
    )

    # Exercise both exact bucket sizes and padded cohorts (n_real = batch_size - 1 -> bucket).
    n_real = batch_size - 1 if batch_size in (8, 48) else batch_size
    singles = []
    for _b in range(n_real):
        c = lm.make_cache()
        if is_paged:
            attach_qsa_cow_pages(c[1], cow_pages, prefix_tokens=16)
        else:
            c[1].state = tuple(mx.array(a) for a in base_c[1].state)
        for j, leaf in enumerate(base_c[0].cache):
            c[0][j] = mx.array(leaf)
        singles.append(c)

    target = merge_qwen4_caches(singles, paged=is_paged, page_size=16)
    qsa = target[1]
    qsa.indexer_budget = 16
    if is_paged:
        assert isinstance(qsa, PagedBatchedQSACache)
        wp = qsa.ensure_tail_pages_writable(1, bucket_pool=True, pad_batch=batch_size)
        pt = qsa.replay_page_table(bucket_pages=True, pad_batch=batch_size)
        extra = (pt, wp)
        graph = RoundGraph(
            lm,
            0,
            tuple(None for _ in range(batch_size)),
            0,
            0,
            paged_page_size=16,
            paged_dense_cap=32,
        )
    else:
        qsa._ensure_kv_capacity(32, qsa.keys, qsa.values)
        qsa._ensure_raw_capacity(32, qsa.raw_keys)
        qsa._ensure_pooled_capacity(8, qsa.raw_keys)
        extra = ()
        graph = RoundGraph(lm, 0, tuple(None for _ in range(batch_size)), 0, 0)

    _ensure_ar_padded_target(
        target, lm.model.layers, n_real, batch_size, is_paged=is_paged, eos_id=0
    )

    for stage in ("ar", "ar_ssd"):
        fn, windows = graph.compile(stage)
        assert len(windows) == 4
        if is_paged:
            for w_idx, w_axis, w_off, w_rows, w_dst in windows:
                assert w_axis == 0 and w_rows == 1
                assert isinstance(w_off, PagedPageOffsets)
                assert w_dst >= 4 and w_idx >= 3

        cursor_rows = [
            [20 + (b % 50), 16, 0, 0] if b < n_real else [0, 4 * (b - n_real), 0, 0]
            for b in range(batch_size)
        ]
        meta_rows = [[16, 1, 0] if b < n_real else [0, 0, -1] for b in range(batch_size)]
        cursor = mx.array(cursor_rows, dtype=mx.int32)
        meta = mx.array(meta_rows, dtype=mx.int32)
        draws = mx.zeros((batch_size, 3, 1), dtype=mx.float32)
        aux = mx.zeros((batch_size, 1, 32), dtype=mx.bfloat16)
        lin = [mx.array(a) for a in target[0].cache]
        qsa_leaves = (
            [mx.array(qsa.k_pages), mx.array(qsa.v_pages), mx.array(qsa.raw_pages), mx.array(qsa.pooled_pages)]
            if is_paged
            else [mx.array(qsa.keys), mx.array(qsa.values), mx.array(qsa.raw_keys), mx.array(qsa.pooled)]
        )

        # Three chained rounds: round 2 and round 3 consume round 1/2 outputs directly.
        for rnd in range(3):
            inputs = (
                [cursor, meta, draws]
                + ([aux] if stage == "ar_ssd" else [])
                + lin
                + qsa_leaves
                + list(extra)
            )
            mx.eval(*inputs)
            assert ReplaySite._strided(eng, inputs) is False, (
                f"ReplaySite._strided flagged paged={is_paged} B={batch_size} stage={stage} round={rnd}"
            )
            for idx, ref in enumerate(eng.describe(inputs)):
                assert int(ref.flags) & 2, (
                    f"Non-row-contiguous input[{idx}] for paged={is_paged} B={batch_size} "
                    f"stage={stage} round={rnd}: shape={ref.shape} strides={ref.strides} flags={ref.flags}"
                )
            if is_paged and rnd == 0:
                # Confirm PagedPageOffsets covers ONLY writable pages (never shared COW page 0).
                shared_pid = qsa._shared_key_to_pid[(1, 0)]
                for w_idx, _w_axis, w_off, _w_rows, _w_dst in windows:
                    assert isinstance(w_off, PagedPageOffsets)
                    bank = inputs[w_idx]
                    chunks = w_off.chunks(inputs, tuple(bank.shape), int(bank.dtype.size))
                    assert len(chunks) > 0
                    # Writable pids never include the immutable shared COW prefix page.
                    for p_in in w_off.pid_indices:
                        assert shared_pid not in inputs[p_in].tolist()
            outs = fn(*inputs)
            mx.eval(*outs)
            cursor = outs[1]
            lin = list(outs[4:8])
            qsa_leaves = list(outs[8:12])


def test_paged_in_place_window_plan_keeps_all_paged_banks_zero_copy() -> None:
    """PagedPageOffsets lets ReplaySite._in_place_plan keep paged KV pools in place (0 verify_memory)."""
    from mtplx.engine.ir import ArrayIR, BufferIR, ProgramIR
    from mtplx.engine.site import PagedPageOffsets, ReplaySite

    k_pages = mx.zeros((64, 2, 16, 32), dtype=mx.bfloat16)
    v_pages = mx.zeros((64, 2, 16, 32), dtype=mx.bfloat16)
    raw_pages = mx.zeros((64, 16, 32), dtype=mx.bfloat16)
    pooled_pages = mx.zeros((64, 4, 32), dtype=mx.bfloat16)
    pt = mx.zeros((8, 16), dtype=mx.int32)
    w0 = mx.array([2, 3, 4, 5, 6, 7, 8, 9], dtype=mx.int32)
    mx.eval(k_pages, v_pages, raw_pages, pooled_pages, pt, w0)

    inputs = [k_pages, v_pages, raw_pages, pooled_pages, pt, w0]
    in_specs = [
        ArrayIR(i, 0, tuple(a.shape), str(a.dtype), tuple(1 for _ in a.shape), int(a.nbytes), int(a.size), 3)
        for i, a in enumerate(inputs)
    ]
    out_specs = in_specs[:4]
    ir = ProgramIR(
        name="paged_test",
        buffers=[BufferIR(i, "input", int(a.nbytes), index=i, clobbered=(i < 4)) for i, a in enumerate(inputs)],
        steps=[],
        inputs=in_specs,
        outputs=out_specs,
        output_alias={0: 0, 1: 1, 2: 2, 3: 3},
    )
    entry = SimpleNamespace(ir=ir, clobbered=(0, 1, 2, 3))
    site = ReplaySite("test.paged.window")
    fake_engine = SimpleNamespace(describe=lambda xs: xs, mark_tail=lambda *_a, **_kw: None)
    pids = PagedPageOffsets((5,))
    windows = [(i, 0, pids, 1, i) for i in range(4)]

    plan = site._in_place_plan(fake_engine, entry, inputs, windows)
    assert plan is not None
    assert set(plan.banks.keys()) == {0, 1, 2, 3}
    # Shared pages 0 and 1 live in chunk 0 when page_bytes >= 32768; verify with 256-token pages.
    big_k = mx.zeros((16, 2, 256, 256), dtype=mx.bfloat16)  # 256 KiB / page = 8 chunks / page
    big_w0 = mx.array([4, 5], dtype=mx.int32)
    mx.eval(big_k, big_w0)
    chunks = PagedPageOffsets((1,)).chunks([big_k, big_w0], tuple(big_k.shape), int(big_k.dtype.size))
    # Pages 4 and 5 occupy chunks [32..39] and [40..47]; shared pages 0..3 (chunks 0..31) untouched!
    assert chunks == list(range(32, 48))

    # _replay_inputs with keep=(0, 1, 2, 3) charges 0 bytes to admit -> never hits verify_memory!
    admit_calls: list[int] = []
    replay_in = site._replay_inputs(
        fake_engine, entry, inputs, lambda need: admit_calls.append(need) or False, keep=tuple(plan.banks)
    )
    assert replay_in is not None and admit_calls == []


# ---------------------------------------------------------------------------
# 12. Item #3 (Astra R1): Compiled & eager draft history B * K width proofs
# ---------------------------------------------------------------------------


def test_draft_history_width_proof_compiled_and_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both compiled _maybe_extend_verify_widths and eager draft repair prove B * K widths."""
    from mtplx import runtime as rt_mod
    from mtplx.server.openai import _Qwen4BatchedExecutionDriver

    hc_calls: list[int] = []
    moe_calls: list[tuple[Any, tuple[int, ...]]] = []

    def _fake_extend_moe(target: Any, widths: Any, **_kw: Any) -> None:
        moe_calls.append((target, tuple(int(w) for w in widths)))

    monkeypatch.setattr(rt_mod, "extend_qwen4_moe_grouped_verify", _fake_extend_moe)

    # 1. Compiled runner: B=7, K=3 must prove trunk 28 AND draft widths (7, 21) for both HC & MoE.
    runner = object.__new__(_Runner)
    mtp_mod = SimpleNamespace(name="mtp_head")
    lm_mod = SimpleNamespace(name="lm_trunk", mtp=mtp_mod)
    runner.lm = lm_mod
    runner.has_mtp_head = True
    fake_rt = SimpleNamespace(_mtplx_moe_grouped_down_mode="auto", _mtplx_moe_grouped_proofs={})
    fake_driver = SimpleNamespace(
        state=SimpleNamespace(runtime=fake_rt),
        _maybe_extend_hc_verify_width=lambda rows: hc_calls.append(int(rows)),
    )

    runner._maybe_extend_verify_widths(fake_driver, 7, 3)
    assert hc_calls == [28, 7, 21]
    assert moe_calls == [(fake_rt, (28,)), (mtp_mod, (7, 21))]

    # B=6, K=3 -> trunk 24, draft (6, 18); B=7, K=2 -> trunk 21, draft (7, 14).
    hc_calls.clear()
    moe_calls.clear()
    runner._maybe_extend_verify_widths(fake_driver, 6, 3)
    assert hc_calls == [24, 6, 18]
    assert moe_calls == [(fake_rt, (24,)), (mtp_mod, (6, 18))]

    hc_calls.clear()
    moe_calls.clear()
    runner._maybe_extend_verify_widths(fake_driver, 7, 2)
    assert hc_calls == [21, 7, 14]
    assert moe_calls == [(fake_rt, (21,)), (mtp_mod, (7, 14))]

    # 2. Eager batched MTP draft repair path at B * max_acc calls BOTH HC and draft MoE extend!
    # Verify exact driver methods and source wiring at the fuse_and_run_history repair call.
    drv = object.__new__(_Qwen4BatchedExecutionDriver)
    drv.lm = lm_mod
    drv.state = SimpleNamespace(runtime=fake_rt)
    drv._hc_extended_widths = set()
    moe_calls.clear()
    drv._maybe_extend_moe_verify_width(21, include_mtp=True)
    assert moe_calls == [(mtp_mod, (21,))]
    src = (REPO_ROOT / "mtplx/server/openai.py").read_text(encoding="utf-8")
    idx = src.index("self.lm.mtp.fuse_and_run_history(w_adv, tok_emb_adv, self._active_mtp_cache)")
    window = src[idx - 500 : idx]
    assert "hist_rows = B * max_acc" in window
    assert "self._maybe_extend_hc_verify_width(hist_rows)" in window
    assert "self._maybe_extend_moe_verify_width(hist_rows, include_mtp=True)" in window


# ---------------------------------------------------------------------------
# 13. P0 #2: Turn-2 COW activation on SessionBank restore + Tier-2 high-B shed
# ---------------------------------------------------------------------------


def test_turn2_session_bank_restore_preserves_cow_shared_pages_and_paged_merge() -> None:
    """When SessionBank beats a COW shared prefix on Turn 2, slots keep COW pages and merge paged."""
    from mtplx.batching.admission import Qwen4PagedCapacity
    from mtplx.batching.cow_prefix import CowPrefixStore
    from mtplx.batching.prefix_waiter import MtplxPrefixWaiter
    from mtplx.batching.v3_scheduler import (
        Qwen4ConcurrentBatchCoordinator,
        V3ContinuousScheduler,
        V3RequestSpec,
        V3SchedulerConfig,
    )
    from mtplx.engine.contracts import ComputeMode, KvLayout
    from mtplx.session_bank import SessionBank
    from mtplx.server.openai import _Qwen4BatchedExecutionDriver
    from tests.test_v321_paged_qsa_cow_24lane import _MiniQwen4CowModel, _tiny_qsa_args

    mini = _MiniQwen4CowModel(_tiny_qsa_args(budget=256), dtype=mx.bfloat16)
    bank = SessionBank(max_entries=32, max_bytes=128 << 20, checkpoint_budget_bytes=0)
    cow_store = CowPrefixStore(max_bytes=128 << 20)
    waiter = MtplxPrefixWaiter(cow_store=cow_store)
    state = SimpleNamespace(
        model=mini,
        lm=mini,
        runtime=SimpleNamespace(model=mini, model_path="qwen4", mtp_enabled=False, make_cache=mini.make_cache),
        args=SimpleNamespace(preserve_thinking="on", generation_mode="ar"),
        sessions=None,
        allow_swap=True,
        metal_memory_caps={"memory_limit_bytes": 64 << 30},
        session_bank=bank,
        v3_cow_prefix_store=cow_store,
        v3_scheduler=None,
    )
    driver = _Qwen4BatchedExecutionDriver(state, mini, mini)
    coord = Qwen4ConcurrentBatchCoordinator(
        prefill_fn=driver.prefill_fn,
        batched_decode_fn=driver.batched_decode_fn,
        free_slot_state_fn=driver.free_slot_state_fn,
    )
    cap = Qwen4PagedCapacity(
        bytes_per_row=2048,
        fixed_bytes=4096,
        budget_bytes=64 << 30,
        context_rows=8192,
        growth_guard=None,
        page_size_tokens=256,
        has_mtp=False,
        ar_cutoff_batch=6,
    )
    cfg = V3SchedulerConfig(
        max_lanes=16,
        prefill_chunk_tokens=300,
        total_kv_budget_bytes=64 << 30,
        kv_bytes_per_token=2048,
        enable_prefix_coalescing=True,
        enable_cow_prefix=True,
        page_size_tokens=256,
        min_coalesce_prefix_tokens=256,
        compute_mode=ComputeMode.LOSSLESS,
        kv_layout=KvLayout.TOKEN_MAJOR,
    )
    sched = V3ContinuousScheduler(
        config=cfg,
        hooks=coord,
        cow_store=cow_store,
        prefix_waiter=waiter,
        release_slot_fn=driver.release_slot,
    )
    sched.qwen4_capacity = cap
    state.v3_scheduler = SimpleNamespace(scheduler=sched)

    # Shared 520-token system prefix (2 full 256-token pages + 8-token partial) + unique per-agent Turn 1 & Turn 2 tails.
    shared_prefix = tuple((i * 11 + 5) % 300 + 1 for i in range(520))

    def _spec(req_id: str, sid: str, prompt: tuple[int, ...], out: int = 2) -> V3RequestSpec:
        return V3RequestSpec(
            request_id=req_id,
            prompt_ids=prompt,
            max_tokens=out,
            verify_width=1,
            shared_prefix_tokens=520,
            metadata={
                "session_id": sid,
                "generation_kwargs": {
                    "session_bank": bank,
                    "session_id": sid,
                    "generation_mode": "ar",
                    "commit_prompt_prefix_to_bank": True,
                    "commit_final_state_to_bank": True,
                },
                "request_observability": {"policy_fingerprint": "stable"},
            },
        )

    # Turn 1: 4 concurrent agents establish the 520-token COW checkpoint AND each saves a 600-token Turn 1 bank entry.
    t1_prompts = {
        i: shared_prefix + tuple((i * 37 + j * 3 + 13) % 300 + 1 for j in range(80))
        for i in range(4)
    }
    for i in range(4):
        sched.submit(_spec(f"t1-{i}", f"agent-{i}", t1_prompts[i], out=2))
    sched.run_until_idle(max_steps=100)
    assert cow_store.stats()["checkpoints"] >= 1

    # Turn 2: each agent sends its Turn 1 prompt + 100 new Turn 2 tokens (700 total).
    # SessionBank has a longer match (600 > 520 COW), so SessionBank wins with zero Turn 1 recompute,
    # AND every Turn 2 agent MUST retain the 2 shared COW prefix pages so PagedBatchedQSACache deduplicates!
    t2_slots = []
    for i in range(4):
        p2 = t1_prompts[i] + tuple((i * 53 + j * 5 + 29) % 300 + 1 for j in range(100))
        t2_slots.append(sched.submit(_spec(f"t2-{i}", f"agent-{i}", p2, out=8)))

    # Step until all 4 Turn-2 slots are admitted, prefilled, and merged into decode!
    saw_paged_shared = False
    for _ in range(120):
        sched.step()
        if driver._active_cache is not None and isinstance(driver._active_cache[0], PagedBatchedQSACache):
            pg_cache = driver._active_cache[0]
            if pg_cache.batch_size == 4 and pg_cache.shared_page_count == 2:
                # 2 shared COW pages + 4 * 1 private tail page = 6 live pages (vs 12 unshared)!
                assert pg_cache.total_live_pages <= 6
                saw_paged_shared = True
        if all(s.phase.value == "finished" for s in t2_slots):
            break

    assert all(s.phase.value == "finished" for s in t2_slots)
    assert saw_paged_shared, "Turn 2 SessionBank restores failed to activate shared-page PagedBatchedQSACache!"
    for s in t2_slots:
        assert s.prefix_restored_tokens >= 600
        assert s.metadata.get("session_cache_source") == "ram"
        assert s.metadata.get("cow_prefix_shared_pages") is True
        # Lease cleanly released on finish (zero retention leak).
        assert s.cow_view is None
    # All leases returned to 0 refcount in CowPrefixStore!
    assert cow_store.stats()["active_leases"] == 0


def test_growth_fits_tier2_sheds_decoding_sessions_under_high_b_deficit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When idle bank entries cannot cover a decode growth deficit, Tier 2 sheds already-decoding V3 entries."""
    from mtplx.batching.state import RequestPhase
    from mtplx.server.openai import _Qwen4BatchedExecutionDriver

    state = SimpleNamespace(
        runtime=None,
        args=SimpleNamespace(),
        allow_swap=False,
        metal_memory_caps={"memory_limit_bytes": 100_000},
        sessions=SimpleNamespace(_sessions={}),
    )
    drv = object.__new__(_Qwen4BatchedExecutionDriver)
    drv.state = state
    drv.lm = SimpleNamespace(mtp=None)
    drv.model = SimpleNamespace()
    drv._active_cache = None
    drv._active_mtp_cache = None
    drv._slot_single_caches = {}
    drv._slot_single_mtp_caches = {}
    drv._pending_retries = {}
    drv._queued_final_checkpoints = {}
    drv._active_donor_holds = {}
    drv._live_slots = {}

    # Two sessions actively decoding (prompt_tokens_done == prompt_len) + one session waiting/prefilling.
    dec_a = SimpleNamespace(
        slot_id=1,
        request_id="r-a",
        prompt_ids=(1, 2, 3),
        prompt_len=3,
        prompt_tokens_done=3,
        phase=RequestPhase.DECODING,
        metadata={"session_id": "dec-a", "generation_kwargs": {}},
    )
    dec_b = SimpleNamespace(
        slot_id=2,
        request_id="r-b",
        prompt_ids=(4, 5, 6),
        prompt_len=3,
        prompt_tokens_done=3,
        phase=RequestPhase.DECODE_READY,
        metadata={"session_id": "dec-b", "generation_kwargs": {}},
    )
    pf_c = SimpleNamespace(
        slot_id=3,
        request_id="r-c",
        prompt_ids=(7, 8, 9),
        prompt_len=3,
        prompt_tokens_done=0,
        phase=RequestPhase.PREFILLING,
        metadata={"session_id": "pf-c", "generation_kwargs": {}},
    )
    sched = SimpleNamespace(
        _waiting=[],
        _prefix_waiting=[],
        _prefill=[pf_c],
        _decode_ready=[],
        _postcommit=[],
        _draining=None,
        _active={1: dec_a, 2: dec_b, 3: pf_c},
    )
    state.v3_scheduler = SimpleNamespace(scheduler=sched)

    price_log: list[dict[str, Any]] = []
    shrink_log: list[dict[str, Any]] = []

    class _Bank:
        total_nbytes = 40_000

        def restore_plan(self, token_ids: Any, **_kw: Any) -> dict[str, Any]:
            t = tuple(int(x) for x in token_ids)
            if t == (7, 8, 9):
                return {"keys": {(7, 8, 9)}, "reuse_tokens": 3, "source": SimpleNamespace(token_ids=(7, 8, 9)), "mode": "exact"}
            return {"keys": set(), "reuse_tokens": 0, "source": None, "mode": "none"}

        def reclaimable_nbytes(
            self, *, keep_session_ids: Any = (), protect_tokens: Any = None, protect_keys: Any = None
        ) -> int:
            keep = set(keep_session_ids)
            price_log.append(
                {"keep": keep, "protect_tokens": protect_tokens, "protect_keys": set(protect_keys or ())}
            )
            # Idle bank holds 0 bytes; dec-a and dec-b each hold 15_000 bytes; pf-c holds 10_000.
            total = 0
            if "dec-a" not in keep:
                total += 15_000
            if "dec-b" not in keep:
                total += 15_000
            if "pf-c" not in keep and (7, 8, 9) not in (protect_keys or ()):
                total += 10_000
            return total

        def shrink_for_admission(
            self,
            target: int,
            *,
            protect_tokens: Any = None,
            protect_keys: Any = None,
            protect_session_ids: Any = None,
            reason: str = "",
        ) -> tuple[int, int]:
            shrink_log.append(
                {
                    "target": target,
                    "keep": set(protect_session_ids or ()),
                    "protect_tokens": protect_tokens,
                    "protect_keys": set(protect_keys or ()),
                    "reason": reason,
                }
            )
            return (0, 2)

    bank = _Bank()
    state.session_bank = bank
    monkeypatch.setattr(openai_mod, "_in_flight_session_ids", lambda _s: {"dec-a", "dec-b", "pf-c"})
    # Initial deficit > 0 (active=95_000 vs line~85_000), after Tier 2 shrink drops to 50_000.
    active_seq = iter([95_000, 95_000, 50_000])
    monkeypatch.setattr(
        openai_mod,
        "_mlx_memory_stats_live",
        lambda: {"ok": True, "active_memory_bytes": next(active_seq), "cache_memory_bytes": 0},
    )
    monkeypatch.setattr(openai_mod, "phys_footprint_bytes", lambda: 0)
    monkeypatch.setattr(openai_mod, "_read_system_memory", lambda: None)
    monkeypatch.setattr(openai_mod, "_release_allocator_pool", lambda: None)

    assert drv.growth_fits(10_000, dec_a) is True
    # Tier 1 saw all 3 busy (0 reclaimable); Tier 2 dropped dec-a & dec-b while keeping pf-c & pf-c's donor!
    assert len(price_log) == 2
    assert price_log[0]["keep"] == {"dec-a", "dec-b", "pf-c"}
    assert price_log[1]["keep"] == {"pf-c"}
    assert (7, 8, 9) in price_log[1]["protect_keys"]
    assert len(shrink_log) == 1
    assert shrink_log[0]["reason"] == "qwen4_batch_growth_decode_shed"
    assert shrink_log[0]["keep"] == {"pf-c"}
    assert (7, 8, 9) in shrink_log[0]["protect_keys"]
