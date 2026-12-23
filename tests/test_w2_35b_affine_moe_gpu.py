# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Wave 2-2 Live Metal GPU Verification Suite (35B Fast-Win + V3 Affine MoE & Dense MLP).

Run wrapped in the Law 5 GPU lock:
  python3 .../run_with_gpu_lock.py <venv>/bin/pytest -s -v tests/test_w2_35b_affine_moe_gpu.py
"""

from __future__ import annotations

import gc
import math
import os
import time
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtplx import compact_vocab_guard, memory_plan
from mtplx.draft_lm_head import (
    CoarseToFineDraftLMHead,
    _quantized_linear_from_parts,
    coarse_vocab_bytes,
)
from mtplx.draft_lookup_chain import (
    ADAPTIVE_DEPTH_DEFAULT,
    DEFAULT_FIXED_DEPTH,
    LookupChainPool,
    LookupChainSlot,
    adaptive_depth_enabled,
    verify_lookup_chain_greedy,
    verify_lookup_chain_sampled,
)
from mtplx.kernels import expert_block, v3_affine_panel, v3_dense_mlp
from mtplx.kernels.expert_block.geometry import Geometry, of_block


# ---------------------------------------------------------------------------
# Helpers: Synthetic Quantized Oracles, Metrics & Synchronized Timing
# ---------------------------------------------------------------------------


def _quantize_experts(
    e: int,
    out_dim: int,
    in_dim: int,
    *,
    bits: int,
    group_size: int,
    dtype: mx.Dtype,
    seed: int,
    scale_std: float = 0.05,
) -> tuple[mx.array, mx.array, mx.array]:
    """Build quantized [E, out_dim, ...] MLX affine expert weights without huge peak RAM."""
    # Chunk along E so 512-expert synthesis stays well below 512 MB peak!
    chunk = max(1, min(e, 64))
    ws, ss, bs = [], [], []
    for start in range(0, e, chunk):
        cnt = min(chunk, e - start)
        subkey = mx.random.key(seed * 1009 + start)
        dense = (mx.random.normal((cnt, out_dim, in_dim), key=subkey) * scale_std).astype(dtype)
        w, s, b = mx.quantize(dense, group_size=group_size, bits=bits, mode="affine")
        mx.eval(w, s, b)
        ws.append(w)
        ss.append(s)
        bs.append(b)
        del dense
    w_all = mx.concatenate(ws, axis=0) if len(ws) > 1 else ws[0]
    s_all = mx.concatenate(ss, axis=0) if len(ss) > 1 else ss[0]
    b_all = mx.concatenate(bs, axis=0) if len(bs) > 1 else bs[0]
    mx.eval(w_all, s_all, b_all)
    return w_all, s_all, b_all


def _quantize_linear(
    out_dim: int,
    in_dim: int,
    *,
    bits: int,
    group_size: int,
    dtype: mx.Dtype,
    seed: int,
    scale_std: float = 0.04,
) -> nn.QuantizedLinear:
    dense = (mx.random.normal((out_dim, in_dim), key=mx.random.key(seed)) * scale_std).astype(dtype)
    w, s, b = mx.quantize(dense, group_size=group_size, bits=bits, mode="affine")
    mx.eval(w, s, b)
    del dense
    return _quantized_linear_from_parts(
        weight=w,
        scales=s,
        biases=b,
        bias=None,
        input_dims=in_dim,
        output_dims=out_dim,
        group_size=group_size,
        bits=bits,
        mode="affine",
    )


def _oracle_moe_linear(
    x: mx.array,
    w: mx.array,
    s: mx.array,
    b: mx.array,
    expert_ids: mx.array,
    *,
    bits: int,
    group_size: int,
    x_per_pick: bool = False,
    router_weights: mx.array | None = None,
) -> mx.array:
    """MLX golden gather_qmm oracle for affine MoE projection -> [M, top_k, N]."""
    m, top_k = int(expert_ids.shape[0]), int(expert_ids.shape[1])
    if x_per_pick:
        x_in = x.reshape(m, top_k, 1, int(x.shape[-1]))
    else:
        x_in = mx.broadcast_to(x.reshape(m, 1, 1, int(x.shape[-1])), (m, top_k, 1, int(x.shape[-1])))
    out = mx.gather_qmm(
        x_in,
        w,
        scales=s,
        biases=b,
        rhs_indices=expert_ids,
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode="affine",
    ).squeeze(-2)
    if router_weights is not None:
        out = (out.astype(mx.float32) * router_weights.astype(mx.float32)[..., None]).astype(x.dtype)
    return out


def _oracle_moe_swiglu_block(
    x: mx.array,
    gate_pack: tuple[mx.array, mx.array, mx.array],
    up_pack: tuple[mx.array, mx.array, mx.array],
    down_pack: tuple[mx.array, mx.array, mx.array],
    expert_ids: mx.array,
    router_weights: mx.array,
    *,
    bits: int,
    group_size: int,
    residual: mx.array | None = None,
) -> mx.array:
    g = _oracle_moe_linear(x, *gate_pack, expert_ids, bits=bits, group_size=group_size)
    u = _oracle_moe_linear(x, *up_pack, expert_ids, bits=bits, group_size=group_size)
    h = nn.silu(g) * u
    d = _oracle_moe_linear(h, *down_pack, expert_ids, bits=bits, group_size=group_size, x_per_pick=True)
    y = mx.sum(d.astype(mx.float32) * router_weights.astype(mx.float32)[..., None], axis=1)
    if residual is not None:
        y = y + residual.astype(mx.float32)
    return y.astype(x.dtype)


def _parity_metrics(
    ref: mx.array,
    got: mx.array,
    *,
    proj_w: mx.array | None = None,
) -> dict[str, float]:
    mx.eval(ref, got)
    r = ref.astype(mx.float32).reshape(-1)
    g = got.astype(mx.float32).reshape(-1)
    diff = mx.abs(r - g)
    max_abs = float(mx.max(diff).item())
    mean_abs = float(mx.mean(diff).item())
    dot = float(mx.sum(r * g).item())
    nr = float(mx.sqrt(mx.sum(r * r)).item())
    ng = float(mx.sqrt(mx.sum(g * g)).item())
    cos = dot / max(nr * ng, 1e-30)
    out = {"max_abs_err": max_abs, "mean_abs_err": mean_abs, "cosine_sim": cos}
    if proj_w is not None:
        wf = proj_w.astype(mx.float32)
        h_dim = int(wf.shape[1])
        # RMSNorm before LM head matches real Qwen architecture and keeps logit scale O(1).
        r2 = ref.astype(mx.float32).reshape(-1, h_dim)
        g2 = got.astype(mx.float32).reshape(-1, h_dim)
        r_norm = r2 * mx.rsqrt(mx.mean(r2 * r2, axis=-1, keepdims=True) + 1e-6)
        g_norm = g2 * mx.rsqrt(mx.mean(g2 * g2, axis=-1, keepdims=True) + 1e-6)
        lr = r_norm @ wf.T
        lg = g_norm @ wf.T
        lp = nn.log_softmax(lr, axis=-1)
        lq = nn.log_softmax(lg, axis=-1)
        kl = mx.mean(mx.sum(mx.exp(lp) * (lp - lq), axis=-1))
        mx.eval(kl)
        out["logit_kl"] = float(kl.item())
    return out


def _bench_us(fn, *, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        times.append((time.perf_counter() - t0) * 1e6)
    times.sort()
    return times[len(times) // 2]


def _bench_chained_us(step_fn, x0: mx.array, *, steps: int = 8, warmup: int = 3, iters: int = 7) -> float:
    """Measure steady-state GPU us/layer across ``steps`` data-dependent back-to-back dispatches."""
    def _run():
        cur = x0
        for _ in range(steps):
            cur = step_fn(cur)
        return cur

    for _ in range(warmup):
        mx.eval(_run())
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mx.eval(_run())
        times.append((time.perf_counter() - t0) * 1e6 / steps)
    times.sort()
    return times[len(times) // 2]


def _cleanup_gpu() -> None:
    gc.collect()
    mx.clear_cache()


# ---------------------------------------------------------------------------
# 1. Clean-Room 4-Gram Lookup Chain Tests (Class A Exact)
# ---------------------------------------------------------------------------


def test_lookup_chain_adaptive_depth_off_by_default() -> None:
    assert ADAPTIVE_DEPTH_DEFAULT is False
    assert DEFAULT_FIXED_DEPTH == 3
    assert adaptive_depth_enabled({}) is False
    assert adaptive_depth_enabled({"MTPLX_ADAPTIVE_DRAFT_DEPTH": "1"}) is True
    slot = LookupChainSlot(slot_id="default-check")
    assert slot.fixed_depth == 3
    assert slot.stats()["adaptive_depth_enabled"] is False


def test_lookup_chain_code_rewrite_prompt_and_self_copy() -> None:
    # Realistic code-rewrite token stream: prompt contains two functions; model rewrites function 1
    # verbatim with one changed line, then emits repeated struct assertions (self-copy hits!).
    fn_header = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111, 1212]
    fn_body_a = [2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012]
    fn_body_b = [3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008, 3009, 3010, 3011, 3012]
    prompt = [10, 11, 12, 13] + fn_header + fn_body_a + [99, 98, 97] + fn_body_b + [50, 51, 52]

    slot = LookupChainSlot(slot_id="code-rewrite", max_draft_len=8)
    slot.seed_prompt(prompt)

    # Model begins rewriting fn_header: after emitting the first 4 tokens, lookup proposes next 8!
    slot.append_committed(fn_header[:4])
    prop = slot.propose()
    assert prop is not None
    assert prop.source == "prompt"
    assert prop.tokens == tuple(fn_header[4:12])
    assert len(prop.tokens) == 8
    assert prop.fixed_depth_baseline == 3
    assert prop.adaptive_depth_active is False

    # Accept all 8 + bonus token fn_body_a[0], then verify continued prompt hit across fn_body_a!
    slot.record_verification(prop.tokens, bonus_token=fn_body_a[0])
    prop2 = slot.propose()
    assert prop2 is not None
    assert prop2.source == "prompt"
    assert prop2.tokens == tuple(fn_body_a[1:9])
    slot.record_verification(prop2.tokens, bonus_token=fn_body_a[9])

    # Now model writes novel repeated test boilerplate not in prompt -> triggers SELF-COPY hits!
    novel_block = [8101, 8102, 8103, 8104, 8105, 8106, 8107, 8108, 8109, 8110]
    slot.append_committed(novel_block + [8999, 8998])
    slot.append_committed(novel_block[:4])
    prop_self = slot.propose()
    assert prop_self is not None
    assert prop_self.source == "self"
    assert prop_self.tokens[:6] == tuple(novel_block[4:10])

    st = slot.stats()
    assert st["prompt_hits"] >= 2
    assert st["self_hits"] >= 1
    assert st["hit_rate"] == 1.0


def test_lookup_chain_exact_rollback_and_gpu_class_a_verify() -> None:
    slot = LookupChainSlot(slot_id="rollback-gpu", max_draft_len=6)
    prompt = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]
    slot.seed_prompt(prompt)

    # Commit speculative tokens including a unique 4-gram [9001, 9002, 9003, 9004] -> [9005, 9006]
    slot.append_committed([500, 501, 9001, 9002, 9003, 9004, 9005, 9006, 9007])
    assert slot.gen_len == 9

    # Roll back the last 7 tokens (removing the unique 4-gram completely)
    removed = slot.rollback(keep_gen_len=2)
    assert removed == 7
    assert slot.gen_len == 2

    # Now append [9001, 9002, 9003, 9004]: rolled-back continuation MUST NOT appear!
    slot.append_committed([9001, 9002, 9003, 9004])
    assert slot.propose() is None

    # Live GPU Class-A bit-exact greedy verify check:
    # Construct target logits [7, 256] on Metal GPU where first 3 proposals match and 4th diverges.
    proposed = [104, 105, 106, 107, 108, 109]
    target_winners = [104, 105, 106, 222, 108, 109, 250]
    logits_np = np.full((7, 256), -5.0, dtype=np.float32)
    for row_i, win in enumerate(target_winners):
        logits_np[row_i, win] = 12.0
    logits_gpu = mx.array(logits_np, dtype=mx.bfloat16)
    emitted, n_acc, n_rej = verify_lookup_chain_greedy(proposed, logits_gpu)
    assert n_acc == 3
    assert n_rej == 3
    assert emitted == [104, 105, 106, 222]

    # Exact all-accepted case emits all 6 + bonus token 250!
    logits_np[3, 222] = -5.0
    logits_np[3, 107] = 12.0
    emitted_all, n_acc_all, n_rej_all = verify_lookup_chain_greedy(proposed, mx.array(logits_np, dtype=mx.bfloat16))
    assert n_acc_all == 6
    assert n_rej_all == 0
    assert emitted_all == [104, 105, 106, 107, 108, 109, 250]

    # Distribution-exact point-mass sampled verification check:
    probs = np.full((4, 8), 0.05, dtype=np.float64)
    probs[0, 2] = 0.65
    probs[1, 3] = 0.65
    probs[2, 4] = 0.10
    probs[2, 7] = 0.55
    probs[3, 5] = 0.65
    probs /= probs.sum(axis=-1, keepdims=True)
    emitted_s, acc_s, rej_s = verify_lookup_chain_sampled([2, 3, 4], probs, [0.1, 0.2, 0.9], residual_uniform=0.8)
    assert acc_s == 2 and rej_s == 1
    assert emitted_s[:2] == [2, 3]
    assert emitted_s[2] != 4  # Rejected token has zero mass in exact residual!


def test_lookup_chain_multi_slot_isolation_and_bounded_memory() -> None:
    pool = LookupChainPool(max_slots=4, max_draft_len=6, max_entries_per_slot=32)
    p_a = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    p_b = [20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
    pool.open_slot("req-A", p_a)
    pool.open_slot("req-B", p_b)

    # Feeding req-A's 4-gram into req-B must NEVER match req-A's prompt!
    pool.append_committed("req-B", [10, 11, 12, 13])
    assert pool.propose("req-B") is None

    # Feeding req-A's 4-gram into req-A matches req-A!
    pool.append_committed("req-A", [10, 11, 12, 13])
    prop_a = pool.propose("req-A")
    assert prop_a is not None and prop_a.tokens == (14, 15, 16, 17, 18, 19)

    # The prompt's index keeps all its 197 places, in 12 bytes each. What an answer adds stays bounded.
    pool.open_slot("req-C", list(range(1000, 1200)))
    prompt = pool.get_slot("req-C")._prompt_table
    assert (len(prompt), prompt.memory_bytes_estimate()) == (197, 197 * 12)
    pool.append_committed("req-C", list(range(2000, 2200)))
    st_c = pool.get_slot("req-C").stats()
    assert st_c["self_index_entries"] <= 32 and st_c["evictions"] > 100
    assert pool.total_memory_bytes() > 0

    pool.release_slot("req-A")
    pool.release_slot("req-B")
    pool.release_slot("req-C")
    assert pool.active_slot_ids() == []


# ---------------------------------------------------------------------------
# 2. Coarse-to-Fine Exact Draft Vocabulary Readout Tests (Class A Exact)
# ---------------------------------------------------------------------------


def test_coarse_vocab_bytes_matches_memory_plan() -> None:
    cfg_35b = {"vocab_size": 248_320, "hidden_size": 2048}
    for bits, gs, lo_mb, hi_mb in [
        (2, 128, 140.0, 146.0),
        (2, 64, 155.0, 162.0),
        (3, 64, 218.0, 226.0),
    ]:
        b_head = coarse_vocab_bytes(248_320, 2048, bits=bits, group_size=gs)
        b_plan = memory_plan.coarse_draft_vocab_bytes_from_config(cfg_35b, bits=bits, group_size=gs)
        assert b_head == b_plan
        mb = b_head / 1e6
        assert lo_mb <= mb <= hi_mb, f"Expected {bits}b/g{gs} in [{lo_mb},{hi_mb}] MB, got {mb:.2f} MB"


@pytest.mark.parametrize("coarse_bits", [2, 3])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_coarse_to_fine_gpu_exact_parity_greedy_and_sampled(coarse_bits: int, dtype: mx.Dtype) -> None:
    vocab, hidden = 32_768, 2048
    full_head = _quantize_linear(vocab, hidden, bits=8, group_size=64, dtype=dtype, seed=701, scale_std=0.06)
    c2f = CoarseToFineDraftLMHead.from_head(
        full_head,
        coarse_bits=coarse_bits,
        coarse_group_size=64,
        shortlist_k=512,
        mass_threshold=0.99,
        temperature=1.0,
        top_k=20,
        top_p=0.95,
    )
    # Exact live memory accounting matches formula byte-for-byte
    assert c2f.coarse_vocab_bytes() == coarse_vocab_bytes(vocab, hidden, bits=coarse_bits, group_size=64)

    # Create 16 realistic hidden states aligned with random vocabulary rows (realistic LLM peaked logits)
    rng = np.random.default_rng(42 + coarse_bits)
    target_rows = rng.choice(vocab, size=16, replace=False)
    w_dense_sample = mx.dequantize(
        mx.take(full_head.weight, mx.array(target_rows, dtype=mx.int32), axis=0),
        mx.take(full_head.scales, mx.array(target_rows, dtype=mx.int32), axis=0),
        mx.take(full_head.biases, mx.array(target_rows, dtype=mx.int32), axis=0),
        group_size=64,
        bits=8,
        mode="affine",
    ).astype(mx.float32)
    noise = mx.random.normal((16, hidden), key=mx.random.key(99)) * 0.03
    xs = (w_dense_sample * 2.5 + noise).astype(dtype)
    mx.eval(xs)

    top1_matches = 0
    kls = []
    for i in range(16):
        xi = xs[i : i + 1]
        ref_logits = full_head(xi)
        res = c2f.screen_and_evaluate(xi, temperature=1.0, top_k=20, top_p=0.95)
        got_logits = res.full_logits()
        mx.eval(ref_logits, got_logits)

        ref_top1 = int(mx.argmax(ref_logits, axis=-1).item())
        got_top1 = int(res.top1_ids.item())
        if ref_top1 == got_top1:
            top1_matches += 1

        # Compute top-k=20 KL between full head and coarse-to-fine readout
        rf = ref_logits.astype(mx.float32).reshape(-1)
        gf = got_logits.astype(mx.float32).reshape(-1)
        lp = nn.log_softmax(rf, axis=-1)
        lq = nn.log_softmax(gf, axis=-1)
        p = mx.exp(lp)
        # Mask out -1e30 sentinel safely via top-k support mass
        top20_idx = mx.argpartition(-rf, kth=20)[:20]
        p20 = mx.softmax(mx.take(rf, top20_idx), axis=-1)
        q20 = mx.softmax(mx.take(gf, top20_idx), axis=-1)
        kl = float(mx.sum(p20 * (mx.log(mx.maximum(p20, 1e-12)) - mx.log(mx.maximum(q20, 1e-12)))).item())
        kls.append(max(0.0, kl))

    st = c2f.stats()
    assert top1_matches == 16, f"Expected 100% top-1 exact match, got {top1_matches}/16"
    assert max(kls) < 1e-4, f"Expected top-20 KL < 1e-4, got max={max(kls):.3e}"
    assert st["fast_path_hits"] >= 14, f"Expected fast path hits on peaked logits, got {st}"
    _cleanup_gpu()


def test_coarse_to_fine_counted_fallback_mass_and_compact_guard() -> None:
    vocab, hidden = 8192, 1024
    full_head = _quantize_linear(vocab, hidden, bits=8, group_size=64, dtype=mx.bfloat16, seed=808)
    c2f = CoarseToFineDraftLMHead.from_head(
        full_head,
        coarse_bits=3,
        coarse_group_size=64,
        shortlist_k=64,
        mass_threshold=0.999,
    )

    # 1. Near-zero / flat hidden state -> shortlist mass << 0.999 -> triggers counted mass fallback!
    x_flat = mx.zeros((1, hidden), dtype=mx.bfloat16)
    res_flat = c2f.screen_and_evaluate(x_flat, temperature=1.0)
    assert res_flat.used_fallback is True
    assert res_flat.fallback_reason == "mass"
    assert c2f.stats()["full_fallbacks_mass"] == 1

    # 2. Compact-vocab guard tripped to full=True -> triggers counted guard fallback!
    compact_vocab_guard.reset_for_tests()
    in_table = np.zeros(vocab, dtype=bool)
    in_table[:100] = True
    guard = compact_vocab_guard.Guard(in_table, window=8, enter=0.25, exit=0.05, min_observed=4)
    try:
        guard.observe([500, 501, 502, 503])
        assert compact_vocab_guard.full_head() is True
        x_any = (mx.random.normal((1, hidden), key=mx.random.key(12)) * 0.5).astype(mx.bfloat16)
        res_guard = c2f.screen_and_evaluate(x_any, respect_compact_guard=True)
        assert res_guard.used_fallback is True
        assert res_guard.fallback_reason == "guard"
        assert c2f.stats()["full_fallbacks_guard"] == 1
        # Exact bit equality with full head on fallback
        ref = full_head(x_any)
        mx.eval(ref, res_guard.full_logits())
        assert float(mx.max(mx.abs(ref.astype(mx.float32) - res_guard.full_logits().astype(mx.float32))).item()) == 0.0
    finally:
        guard.close()
        compact_vocab_guard.clear()
    _cleanup_gpu()


# ---------------------------------------------------------------------------
# 3. Pure-Metal Affine Panel MoE Live M5 Max GPU Parity Tests (Class C)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "e,top_k,h,inter,bits,gs,m,split_k,use_mpp,dtype",
    [
        # 35B-A3B top_k=8 across M5 MPP & M1-M4 SIMD, bits={4,5,8}, gs={32,64}, split_k={1,4}
        (64, 8, 512, 256, 4, 64, 16, 1, True, mx.float16),
        (64, 8, 512, 256, 4, 64, 16, 1, False, mx.float16),
        (64, 8, 512, 256, 4, 64, 16, 4, True, mx.bfloat16),
        (64, 8, 512, 256, 4, 32, 12, 4, False, mx.bfloat16),
        (64, 8, 512, 256, 5, 64, 12, 1, True, mx.bfloat16),
        (64, 8, 512, 256, 8, 64, 12, 4, True, mx.float16),
        # Flash-Next top_k=10 across MPP & SIMD, bits={4,5,8}, gs={32,64}, split_k={1,4}
        (128, 10, 512, 256, 4, 64, 10, 1, True, mx.bfloat16),
        (128, 10, 512, 256, 4, 32, 10, 4, False, mx.float16),
        (128, 10, 512, 256, 8, 32, 10, 1, True, mx.bfloat16),
        # Additional coverage: top_k=4, top_k=16, bits={2,3,6}
        (64, 4, 256, 128, 2, 64, 10, 1, True, mx.float16),
        (64, 4, 256, 128, 3, 32, 10, 2, False, mx.bfloat16),
        (64, 16, 256, 128, 6, 64, 10, 1, True, mx.float16),
        # Decode vectorized GEMV path (M=1, M=4) with split_k={1,4}
        (128, 8, 512, 256, 4, 64, 1, 1, True, mx.bfloat16),
        (128, 8, 512, 256, 4, 64, 4, 4, True, mx.bfloat16),
        (128, 10, 512, 256, 5, 32, 4, 4, True, mx.float16),
        (128, 10, 512, 256, 8, 64, 1, 4, True, mx.bfloat16),
    ],
)
def test_moe_affine_panel_gpu_matrix_parity(
    e: int,
    top_k: int,
    h: int,
    inter: int,
    bits: int,
    gs: int,
    m: int,
    split_k: int,
    use_mpp: bool,
    dtype: mx.Dtype,
) -> None:
    gate_pack = _quantize_experts(e, inter, h, bits=bits, group_size=gs, dtype=dtype, seed=101 + bits)
    up_pack = _quantize_experts(e, inter, h, bits=bits, group_size=gs, dtype=dtype, seed=202 + bits)
    down_pack = _quantize_experts(e, h, inter, bits=bits, group_size=gs, dtype=dtype, seed=303 + bits)

    x = (mx.random.normal((m, h), key=mx.random.key(404)) * 0.5).astype(dtype)
    residual = (mx.random.normal((m, h), key=mx.random.key(505)) * 0.25).astype(dtype)
    router_logits = mx.random.normal((m, e), key=mx.random.key(606))
    expert_ids = mx.argsort(-router_logits, axis=-1)[:, :top_k].astype(mx.uint32)
    rw = mx.softmax(mx.take_along_axis(router_logits, expert_ids, axis=-1), axis=-1).astype(mx.float32)
    proj_w = mx.random.normal((256, h), key=mx.random.key(707)) * (1.0 / math.sqrt(h))
    mx.eval(x, residual, expert_ids, rw, proj_w)

    # 1. Direct CSR panel linear (mtplx_moe_affine_panel.metal binding)
    ref_lin = _oracle_moe_linear(x, *gate_pack, expert_ids, bits=bits, group_size=gs, router_weights=rw)
    got_lin = v3_affine_panel.moe_affine_panel_linear(
        x,
        *gate_pack,
        expert_ids,
        router_weights=rw,
        bits=bits,
        group_size=gs,
        apply_router=True,
        split_k=split_k,
        use_mpp=use_mpp,
    )
    m_lin = _parity_metrics(ref_lin, got_lin)
    tol = 2.5e-2 if dtype == mx.bfloat16 else 5e-3
    assert m_lin["max_abs_err"] < tol, f"panel_linear err={m_lin}"
    assert m_lin["cosine_sim"] > 0.9999, f"panel_linear cos={m_lin}"

    # 2. Full MoE SwiGLU block (fused gate_up_swiglu + fused down_reduce + residual)
    # Test mode="panel" explicitly for m >= 10 (exercising CSR panel MPP/SIMD) and mode="auto" for decode!
    blk_mode = "panel" if m >= 10 else "auto"
    ref_blk = _oracle_moe_swiglu_block(
        x, gate_pack, up_pack, down_pack, expert_ids, rw, bits=bits, group_size=gs, residual=residual
    )
    got_blk = v3_affine_panel.moe_affine_swiglu_block(
        x,
        gate_proj=gate_pack,
        up_proj=up_pack,
        down_proj=down_pack,
        topk_expert_ids=expert_ids,
        router_weights=rw,
        bits=bits,
        group_size=gs,
        residual=residual,
        mode=blk_mode,
        split_k=split_k,
        use_mpp=use_mpp,
    )
    m_blk = _parity_metrics(ref_blk, got_blk, proj_w=proj_w)
    assert m_blk["max_abs_err"] < tol, f"swiglu_block ({blk_mode}) err={m_blk}"
    assert m_blk["cosine_sim"] > 0.9999, f"swiglu_block ({blk_mode}) cos={m_blk}"
    assert m_blk["logit_kl"] < 1e-4, f"swiglu_block ({blk_mode}) KL={m_blk}"
    _cleanup_gpu()


def test_moe_m5_ultra_dual_die_splitk_policy() -> None:
    ultra = v3_affine_panel.detect_device_profile(gpu_cores_override=80, dual_die_override=True, use_mpp_override=True)
    assert ultra.dual_die is True
    assert ultra.target_min_tgs >= 160

    # Narrow base_tgs=32 on Ultra -> scales split_k to >= 4 (128..256 TGs >= 80-160!)
    sk = v3_affine_panel.select_split_k(base_tgs=32, num_groups=32, profile=ultra)
    assert sk >= 4
    assert 32 * sk >= 128

    # Wide base_tgs=256 already saturates both dies -> split_k == 1
    assert v3_affine_panel.select_split_k(base_tgs=256, num_groups=32, profile=ultra) == 1

    # Small M1 base (8 cores) does not over-split
    m1 = v3_affine_panel.detect_device_profile(gpu_cores_override=8, dual_die_override=False, use_mpp_override=False)
    assert v3_affine_panel.select_split_k(base_tgs=32, num_groups=32, profile=m1) == 1


class _SyntheticSwitchQuantizedLinear(nn.Module):
    def __init__(self, w: mx.array, s: mx.array, b: mx.array, bits: int, group_size: int) -> None:
        super().__init__()
        self.weight = w
        self.scales = s
        self.biases = b
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.mode = "affine"

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
        return mx.gather_qmm(
            x,
            self.weight,
            scales=self.scales,
            biases=self.biases,
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
            sorted_indices=sorted_indices,
        )


class _SyntheticMoEBlock(nn.Module):
    """Exact mlx_lm Qwen3.5 / Flash-Next / Qwen4 MoE block contract for expert_block oracle checks."""

    def __init__(self, e: int, top_k: int, h: int, inter: int, shared_inter: int, bits: int, gs: int, dtype: mx.Dtype):
        super().__init__()
        self.top_k = int(top_k)
        self.norm_topk_prob = True
        self.gate = _quantize_linear(e, h, bits=8, group_size=gs, dtype=dtype, seed=11)
        self.shared_expert_gate = _quantize_linear(1, h, bits=8, group_size=gs, dtype=dtype, seed=12)
        self.shared_expert = SimpleNamespace(
            gate_proj=_quantize_linear(shared_inter, h, bits=bits, group_size=gs, dtype=dtype, seed=13),
            up_proj=_quantize_linear(shared_inter, h, bits=bits, group_size=gs, dtype=dtype, seed=14),
            down_proj=_quantize_linear(h, shared_inter, bits=bits, group_size=gs, dtype=dtype, seed=15),
        )
        gp = _quantize_experts(e, inter, h, bits=bits, group_size=gs, dtype=dtype, seed=21)
        up = _quantize_experts(e, inter, h, bits=bits, group_size=gs, dtype=dtype, seed=22)
        dp = _quantize_experts(e, h, inter, bits=bits, group_size=gs, dtype=dtype, seed=23)
        self.switch_mlp = SimpleNamespace(
            gate_proj=_SyntheticSwitchQuantizedLinear(*gp, bits, gs),
            up_proj=_SyntheticSwitchQuantizedLinear(*up, bits, gs),
            down_proj=_SyntheticSwitchQuantizedLinear(*dp, bits, gs),
            activation=lambda u, g: nn.silu(g) * u,
        )

    def __call__(self, x: mx.array) -> mx.array:
        rows = int(x.shape[1])
        logits = self.gate(x)
        # Exact mlx_lm / expert_block.tail.library routing order (avoids BF16 tie divergence)
        gates = mx.softmax(logits, axis=-1, precise=True)
        idx = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :]
        scores = mx.take_along_axis(gates, idx, axis=-1)
        if self.norm_topk_prob:
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        spread = mx.expand_dims(x, (-2, -3))
        u = self.switch_mlp.up_proj(spread, idx)
        g = self.switch_mlp.gate_proj(spread, idx)
        act = self.switch_mlp.activation(u, g)
        down = self.switch_mlp.down_proj(act, idx).squeeze(-2)
        routed = (down * scores[..., None]).sum(axis=-2)
        sh_h = nn.silu(self.shared_expert.gate_proj(x)) * self.shared_expert.up_proj(x)
        shared = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert.down_proj(sh_h)
        return (routed + shared).reshape(1, rows, -1)


@pytest.mark.parametrize(
    "label,e,top_k,h,inter,bits,gs",
    [
        ("35B-A3B", 256, 8, 2048, 512, 4, 64),
        ("Flash-Next", 512, 10, 2560, 640, 4, 64),
        ("Qwen4-MoE", 256, 8, 2560, 768, 4, 64),
    ],
)
def test_expert_block_v3_panel_parity_flagship_shapes(
    label: str, e: int, top_k: int, h: int, inter: int, bits: int, gs: int
) -> None:
    block = _SyntheticMoEBlock(e, top_k, h, inter, inter, bits, gs, mx.bfloat16)
    g = of_block(block)
    ok, why = expert_block.v3_panel.supports_geometry(g)
    assert ok, f"{label} rejected: {why}"
    proj_w = mx.random.normal((256, h), key=mx.random.key(999)) * (1.0 / math.sqrt(h))

    for rows in (1, 4, 16):
        x = (mx.random.normal((1, rows, h), key=mx.random.key(10 + rows)) * 0.4).astype(mx.bfloat16)
        res = (mx.random.normal((1, rows, h), key=mx.random.key(20 + rows)) * 0.25).astype(mx.bfloat16)
        metrics = expert_block.v3_panel.verify_parity_against_oracle(
            block, g, x, res, mode="auto", proj_weight=proj_w
        )
        assert metrics["max_abs_err"] < 3e-2, f"{label} M={rows}: {metrics}"
        assert metrics["cosine_sim"] > 0.9999, f"{label} M={rows}: {metrics}"
        assert metrics["logit_kl"] < 1e-4, f"{label} M={rows}: {metrics}"
    del block
    _cleanup_gpu()


# ---------------------------------------------------------------------------
# 4. Pure-Metal Fused Dense SwiGLU MLP Live M5 Max GPU Parity Tests (Class C)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,h,inter,bits,gs,m,split_k,use_mpp,dtype",
    [
        # Qwen 4B
        ("Qwen-4B", 2560, 9728, 4, 64, 1, 1, True, mx.bfloat16),
        ("Qwen-4B", 2560, 9728, 4, 64, 4, 4, True, mx.bfloat16),
        ("Qwen-4B", 2560, 9728, 8, 64, 16, 1, True, mx.float16),
        ("Qwen-4B", 2560, 9728, 5, 32, 16, 4, False, mx.bfloat16),
        # Qwen 9B
        ("Qwen-9B", 4096, 12288, 4, 64, 4, 1, True, mx.bfloat16),
        ("Qwen-9B", 4096, 12288, 6, 64, 16, 1, True, mx.float16),
        # Qwen 27B
        ("Qwen-27B", 5120, 17408, 4, 64, 1, 1, True, mx.bfloat16),
        ("Qwen-27B", 5120, 17408, 4, 64, 4, 4, True, mx.bfloat16),
        # Qwen4 Dense
        ("Qwen4-Dense", 4096, 14336, 4, 64, 4, 1, True, mx.bfloat16),
        ("Qwen4-Dense-2K", 2048, 6144, 8, 32, 16, 4, False, mx.float16),
    ],
)
def test_v3_dense_mlp_gpu_parity_all_flagship_shapes(
    label: str,
    h: int,
    inter: int,
    bits: int,
    gs: int,
    m: int,
    split_k: int,
    use_mpp: bool,
    dtype: mx.Dtype,
) -> None:
    gate = _quantize_linear(inter, h, bits=bits, group_size=gs, dtype=dtype, seed=1001)
    up = _quantize_linear(inter, h, bits=bits, group_size=gs, dtype=dtype, seed=1002)
    down = _quantize_linear(h, inter, bits=bits, group_size=gs, dtype=dtype, seed=1003)

    x = (mx.random.normal((1, m, h), key=mx.random.key(1004)) * 0.35).astype(dtype)
    res = (mx.random.normal((1, m, h), key=mx.random.key(1005)) * 0.25).astype(dtype)
    proj_w = mx.random.normal((256, h), key=mx.random.key(1006)) * (1.0 / math.sqrt(h))
    mx.eval(x, res, proj_w)

    # Reference MLX QuantizedLinear oracle
    ref = res + down(nn.silu(gate(x)) * up(x))
    got = v3_dense_mlp.dense_mlp_forward(
        x,
        gate,
        up,
        down,
        residual=res,
        mode="auto",
        split_k=split_k,
        use_mpp=use_mpp,
    )
    metrics = _parity_metrics(ref, got, proj_w=proj_w)
    ref_peak = float(mx.max(mx.abs(ref.astype(mx.float32))).item())
    # BF16 has 7 mantissa bits (1 ULP = 2^-7 * magnitude); allow <= 2 ULPs vs unfused BF16 oracle.
    tol = max(0.065, 0.02 * ref_peak) if dtype == mx.bfloat16 else max(0.008, 0.003 * ref_peak)
    assert metrics["max_abs_err"] < tol, f"{label} ({bits}b/g{gs}, M={m}, sk={split_k}): {metrics}"
    assert metrics["cosine_sim"] > 0.99985, f"{label} cos={metrics}"
    assert metrics["logit_kl"] < 2e-4, f"{label} KL={metrics}"
    del gate, up, down, x, res, ref, got
    _cleanup_gpu()


# ---------------------------------------------------------------------------
# 5. Provisional Live M5 Max GPU Microbenchmarks (Law 5 / Law 6 Provisional!)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("MTPLX_RUN_GPU_MICROBENCH") != "1",
    reason="Zero-assert provisional GPU microbenchmark report requires MTPLX_RUN_GPU_MICROBENCH=1",
)
def test_provisional_gpu_microbenchmarks_report(capsys) -> None:
    """Emit provisional M5 Max us/launch & effective GB/s tables (for verification report)."""
    lines = ["\n=== PROVISIONAL M5 MAX GPU MICROBENCHMARKS (Laptop Active — Provisional Only) ==="]

    # A. Coarse-to-Fine Exact Draft LM Head (248,320 x 2048: exact 35B-A3B shape!)
    vocab, hidden = 248_320, 2048
    full_head = _quantize_linear(vocab, hidden, bits=8, group_size=64, dtype=mx.bfloat16, seed=2026, scale_std=0.06)
    w_row = mx.dequantize(
        full_head.weight[1234:1235],
        full_head.scales[1234:1235],
        full_head.biases[1234:1235],
        group_size=64,
        bits=8,
        mode="affine",
    ).astype(mx.bfloat16)
    x_lm = (w_row * 3.0).astype(mx.bfloat16)
    mx.eval(x_lm)

    full_bytes = int(full_head.weight.nbytes + full_head.scales.nbytes + full_head.biases.nbytes)
    us_full = _bench_us(lambda: full_head(x_lm), warmup=3, iters=12)
    for cbits in (2, 3):
        c2f = CoarseToFineDraftLMHead.from_head(
            full_head, coarse_bits=cbits, coarse_group_size=64, shortlist_k=512, mass_threshold=0.95
        )
        c2f_bytes = c2f.coarse_vocab_bytes() + int(512 * (hidden + (hidden // 64) * 4))
        us_c2f = _bench_us(lambda: c2f.screen_and_evaluate(x_lm).top1_ids, warmup=3, iters=12)
        lines.append(
            f"[Draft LM Head 248320x2048 BF16] Full 8b/g64: {us_full:7.1f} us ({full_bytes/us_full/1e3:5.1f} GB/s) | "
            f"Coarse-to-Fine {cbits}b/g64 (K=512): {us_c2f:7.1f} us ({c2f_bytes/us_c2f/1e3:5.1f} GB/s) | "
            f"Speedup: {us_full/us_c2f:.2f}x | Coarse table: {c2f.coarse_vocab_bytes()/1e6:.1f} MB"
        )
        del c2f
    del full_head, w_row, x_lm
    _cleanup_gpu()

    # B. V3 Pure-Metal Affine MoE vs Stock MLX & Existing expert_block across 35B-A3B, Flash-Next, Qwen4 MoE
    for label, e, top_k, h, inter in [
        ("35B-A3B", 256, 8, 2048, 512),
        ("Flash-Next", 512, 10, 2560, 640),
        ("Qwen4-MoE", 256, 8, 2560, 768),
    ]:
        bits, gs = 4, 64
        gate_p = _quantize_experts(e, inter, h, bits=bits, group_size=gs, dtype=mx.bfloat16, seed=301, scale_std=0.01)
        up_p = _quantize_experts(e, inter, h, bits=bits, group_size=gs, dtype=mx.bfloat16, seed=302, scale_std=0.01)
        down_p = _quantize_experts(e, h, inter, bits=bits, group_size=gs, dtype=mx.bfloat16, seed=303, scale_std=0.01)

        for m in (1, 4, 32):
            x = (mx.random.normal((m, h), key=mx.random.key(310 + m)) * 0.2).astype(mx.bfloat16)
            ids = mx.argsort(mx.random.uniform(shape=(m, e), key=mx.random.key(320 + m)), axis=-1)[:, :top_k].astype(mx.uint32)
            rw = mx.full((m, top_k), 1.0 / top_k, dtype=mx.float32)
            mx.eval(x, ids, rw)

            bytes_per_elem = bits / 8.0 + 4.0 / gs
            unique_exp = int(len(set(ids.reshape(-1).tolist())))
            dram_bytes = unique_exp * 3 * h * inter * bytes_per_elem

            us_ref = _bench_chained_us(
                lambda cur: _oracle_moe_swiglu_block(cur, gate_p, up_p, down_p, ids, rw, bits=bits, group_size=gs, residual=cur),
                x,
                steps=8,
            )
            us_v3 = _bench_chained_us(
                lambda cur: v3_affine_panel.moe_affine_swiglu_block(
                    cur,
                    gate_proj=gate_p,
                    up_proj=up_p,
                    down_proj=down_p,
                    topk_expert_ids=ids,
                    router_weights=rw,
                    bits=bits,
                    group_size=gs,
                    residual=cur,
                    mode="auto",
                ),
                x,
                steps=8,
            )
            gbps_v3 = dram_bytes / us_v3 / 1e3
            lines.append(
                f"[MoE {label:10s} E={e:3d} k={top_k:2d} H={h} I={inter} M={m:2d}] "
                f"Stock MLX: {us_ref:7.1f} us | V3 Pure-Metal: {us_v3:7.1f} us ({gbps_v3:5.1f} GB/s) | "
                f"Speedup: {us_ref/us_v3:.2f}x"
            )
        del gate_p, up_p, down_p
        _cleanup_gpu()

    # B2. Direct Comparison vs Existing Class-A expert_block (routed + ending) on exact 35B-A3B shape
    blk_35b = _SyntheticMoEBlock(256, 8, 2048, 512, 512, 4, 64, mx.bfloat16)
    g_35b = of_block(blk_35b)
    for m in (1, 4):
        plan_eb, _ = expert_block.prove(blk_35b, g_35b, m, expert_block.tables.EAGER, 9100 + m)
        x_eb = (mx.random.normal((1, m, 2048), key=mx.random.key(9200 + m)) * 0.2).astype(mx.bfloat16)
        mx.eval(x_eb)
        if plan_eb is not None:
            us_eb = _bench_chained_us(
                lambda cur: expert_block.forward(blk_35b, g_35b, plan_eb, expert_block.tables.EAGER, cur, cur),
                x_eb,
                steps=6,
            )
            us_v3_blk = _bench_chained_us(
                lambda cur: expert_block.forward_v3_panel(blk_35b, g_35b, cur, cur, plan=plan_eb),
                x_eb,
                steps=6,
            )
            lines.append(
                f"[Whole Block 35B-A3B M={m:2d}] Existing expert_block (Class A 4-launch): {us_eb:7.1f} us | "
                f"V3 Affine Panel Block (Class C): {us_v3_blk:7.1f} us | Ratio: {us_eb/us_v3_blk:.2f}x"
            )
    del blk_35b
    _cleanup_gpu()

    # C. V3 Pure-Metal Fused Dense SwiGLU MLP vs Stock MLX across 4B, 9B, 27B, Qwen4 Dense
    for label, h, inter in [
        ("Qwen-4B", 2560, 9728),
        ("Qwen-9B", 4096, 12288),
        ("Qwen-27B", 5120, 17408),
        ("Qwen4-Dense", 4096, 14336),
    ]:
        bits, gs = 4, 64
        gate = _quantize_linear(inter, h, bits=bits, group_size=gs, dtype=mx.bfloat16, seed=401, scale_std=0.01)
        up = _quantize_linear(inter, h, bits=bits, group_size=gs, dtype=mx.bfloat16, seed=402, scale_std=0.01)
        down = _quantize_linear(h, inter, bits=bits, group_size=gs, dtype=mx.bfloat16, seed=403, scale_std=0.01)
        dram_bytes = 3 * h * inter * (bits / 8.0 + 4.0 / gs)

        for m in (1, 4):
            x = (mx.random.normal((1, m, h), key=mx.random.key(410 + m)) * 0.2).astype(mx.bfloat16)
            mx.eval(x)

            us_ref = _bench_chained_us(lambda cur: cur + down(nn.silu(gate(cur)) * up(cur)), x, steps=8)
            us_v3 = _bench_chained_us(
                lambda cur: v3_dense_mlp.dense_mlp_forward(cur, gate, up, down, residual=cur),
                x,
                steps=8,
            )
            gbps_v3 = dram_bytes / us_v3 / 1e3
            lines.append(
                f"[Dense {label:11s} H={h} I={inter:5d} M={m:2d}] "
                f"Stock MLX: {us_ref:7.1f} us | V3 Pure-Metal: {us_v3:7.1f} us ({gbps_v3:5.1f} GB/s) | "
                f"Speedup: {us_ref/us_v3:.2f}x"
            )
        del gate, up, down
        _cleanup_gpu()

    with capsys.disabled():
        print("\n".join(lines), flush=True)
