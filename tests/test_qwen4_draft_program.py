# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for native ReplaySite multi-step Qwen4 MTP drafting (mtplx/qwen4_draft_program.py)."""

from __future__ import annotations

import math
import types
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtplx import qwen4_draft_device_chain as _device_chain
from mtplx import qwen4_draft_program as q4dp
from mtplx.attention_context import vision_rope
from mtplx.engine import runtime as _engine_runtime
from mtplx.engine.site import load_early
from mtplx.frspec_draft import _full_vocab_head
from mtplx.kernels import metal_topk_logprobs
from mtplx.models.qwen4_exp import QSACache, Qwen4ExpMTP, TextArgs, TextModel
from mtplx.sampling import SamplerConfig

# Load the native engine hook before any MLX Metal kernel compiles in this process.
load_early()


# ---------------------------------------------------------------------------
# Synthetic Qwen4-MoE MTP fixtures & eager reference helpers
# ---------------------------------------------------------------------------


def _make_small_args(
    *,
    vocab_size: int = 512,
    hidden_size: int = 128,
    indexer_budget: int = 16,
    mtp_layers: int = 1,
    mrope_section: list[int] | None = None,
) -> TextArgs:
    return TextArgs(
        model_type="qwen4_moe",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=256,
        moe_intermediate_size=64,
        num_experts=8,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=64,
        layer_types=["full_attention"],
        full_attention_interval=1,
        hc_count=4,
        hc_lowrank=32,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_compress_ratio=4,
        indexer_budget=indexer_budget,
        mrope_section=mrope_section,
        mtp={
            "num_hidden_layers": mtp_layers,
            "layer_types": ["full_attention"] * mtp_layers,
        },
        mtp_num_hidden_layers=mtp_layers,
        tie_word_embeddings=False,
    )


def _build_small_runtime(
    *,
    seed: int = 123,
    dtype: mx.Dtype = mx.bfloat16,
    vocab_size: int = 512,
    compact_rows: int | None = None,
    ascending_ids: bool = True,
    indexer_budget: int = 16,
    mtp_layers: int = 1,
    mrope_section: list[int] | None = None,
) -> tuple[Any, TextModel]:
    mx.random.seed(seed)
    args = _make_small_args(
        vocab_size=vocab_size,
        indexer_budget=indexer_budget,
        mtp_layers=mtp_layers,
        mrope_section=mrope_section,
    )
    text = TextModel(args)
    text.mtp = Qwen4ExpMTP(args)
    if dtype == mx.bfloat16:
        text.set_dtype(mx.bfloat16)

    if compact_rows is not None:
        rng = np.random.default_rng(seed + 17)
        ids_np = rng.choice(vocab_size, size=compact_rows, replace=False).astype(np.int32)
        if ascending_ids:
            ids_np = np.sort(ids_np)
        elif np.all(ids_np[1:] > ids_np[:-1]):
            ids_np[0], ids_np[1] = ids_np[1], ids_np[0]
        ids_mx = mx.array(ids_np, dtype=mx.int32)
        compact_linear = nn.Linear(args.hidden_size, compact_rows, bias=False)
        compact_linear.weight = text.lm_head.weight[ids_mx]
        if dtype == mx.bfloat16:
            compact_linear.set_dtype(mx.bfloat16)
        frspec = _full_vocab_head(compact_linear, ids_mx, vocab_size)
        text._mtplx_frspec_draft_head = frspec
        text._mtplx_draft_lm_head = frspec
        text._mtplx_uses_configured_draft_head = True
        mx.eval(compact_linear.parameters(), ids_mx)

    mx.eval(text.parameters())
    rt = types.SimpleNamespace(model=text)
    return rt, text


def _make_mtp_caches(text: TextModel, *, kv_step: int = 256) -> list[QSACache]:
    caches: list[QSACache] = []
    for layer in text.mtp.layers:
        ratio = int(layer.self_attn.indexer.ratio)
        c = QSACache(compress_ratio=ratio)
        c.kv.step = kv_step
        caches.append(c)
    return caches


def _clone_mtp_caches(caches: list[QSACache]) -> list[QSACache]:
    out: list[QSACache] = []
    for src in caches:
        dst = QSACache(compress_ratio=src.ratio)
        dst.kv.step = src.kv.step
        dst.kv.offset = int(src.kv.offset)
        dst.pooled_len = int(src.pooled_len)
        if src.kv.keys is not None:
            dst.kv.keys = mx.array(src.kv.keys)
            dst.kv.values = mx.array(src.kv.values)
        if src.raw_keys is not None:
            dst.raw_keys = mx.array(src.raw_keys)
        if src.pooled is not None:
            dst.pooled = mx.array(src.pooled)
        to_eval = [
            a
            for a in (dst.kv.keys, dst.kv.values, dst.raw_keys, dst.pooled)
            if a is not None
        ]
        if to_eval:
            mx.eval(*to_eval)
        out.append(dst)
    return out


def _seed_caches(
    text: TextModel,
    caches: list[QSACache],
    widened: mx.array,
    n_tokens: int,
    *,
    start_token: int = 10,
) -> mx.array:
    cur = widened
    for i in range(n_tokens):
        tok = mx.array([[start_token + i]], dtype=mx.int32)
        emb = text.model.embed_tokens(tok)
        cur = text.mtp.fuse_and_run(cur, emb, caches)
    leaves = [cur]
    for c in caches:
        for a in (c.kv.keys, c.kv.values, c.raw_keys, c.pooled):
            if a is not None:
                leaves.append(a)
    mx.eval(*leaves)
    return cur


def _eager_project_row(text: TextModel, mixed: mx.array) -> tuple[mx.array, np.ndarray | None]:
    frspec = getattr(text, "_mtplx_frspec_draft_head", None)
    if frspec is not None and getattr(text, "_mtplx_draft_lm_head", None) is frspec:
        return frspec.head(mixed), frspec._host_ids
    return text.lm_head(mixed), None


def _eager_draft_chain(
    text: TextModel,
    widened: mx.array,
    token_id: int,
    caches: list[QSACache],
    *,
    depth: int,
    sampler: SamplerConfig | None,
    uniforms: list[float] | None = None,
    verify_plan: _device_chain.SampledChainPlan | None = None,
) -> tuple[list[int], list[Any], list[mx.array]]:
    tokens: list[int] = []
    dists: list[Any] = []
    hiddens: list[mx.array] = []
    cur_w = widened
    cur_tok = int(token_id)
    greedy = sampler is None or float(sampler.temperature) <= 0.0

    for d in range(depth):
        emb = text.model.embed_tokens(mx.array([[cur_tok]], dtype=mx.int32))
        cur_w = text.mtp.fuse_and_run(cur_w, emb, caches)
        mixed = text.mtp.hyper_connection_mixer(cur_w)
        row_logits, ids_np = _eager_project_row(text, mixed)
        row = row_logits.reshape(-1)
        mx.eval(cur_w, row)
        hiddens.append(cur_w)
        if greedy:
            local_id = int(mx.argmax(row, axis=-1).item())
            cur_tok = int(ids_np[local_id]) if ids_np is not None else local_id
            tokens.append(cur_tok)
            dists.append(None)
        else:
            assert sampler is not None and uniforms is not None and verify_plan is not None
            k = int(sampler.top_k)
            temp = float(sampler.temperature)
            if metal_topk_logprobs.supported(row, k):
                cl, clp, cv = metal_topk_logprobs.fused_topk_logprobs_with_logits(
                    row, k, temperature=temp
                )
                cp = mx.exp(clp)
            else:
                scaled = row.astype(mx.float32) * (1.0 / temp)
                cl = mx.argpartition(-scaled, kth=k - 1, axis=-1)[:k].astype(mx.int32)
                cv = mx.take(scaled, cl)
                lse = mx.logsumexp(scaled, axis=-1, keepdims=True)
                cp = mx.exp(cv - lse)
            mx.eval(cl, cv, cp)
            dist = _device_chain.host_distribution(
                verify_plan,
                np.asarray(cl, dtype=np.int64),
                np.asarray(cv, dtype=np.float32),
                np.asarray(cp, dtype=np.float64),
            )
            assert dist is not None
            cur_tok = _device_chain.host_pick(dist, uniforms[d])
            tokens.append(int(cur_tok))
            dists.append(dist)
    return tokens, dists, hiddens


def _assert_caches_bit_exact(got: list[QSACache], ref: list[QSACache]) -> None:
    assert len(got) == len(ref)
    for g, r in zip(got, ref):
        off = int(r.kv.offset)
        pl = int(r.pooled_len)
        assert int(g.kv.offset) == off
        assert int(g.pooled_len) == pl
        if off > 0:
            assert mx.array_equal(g.kv.keys[:, :, :off], r.kv.keys[:, :, :off]).item()
            assert mx.array_equal(g.kv.values[:, :, :off], r.kv.values[:, :, :off]).item()
            assert mx.array_equal(g.raw_keys[:, :off], r.raw_keys[:, :off]).item()
        if pl > 0:
            assert mx.array_equal(g.pooled[:, :pl], r.pooled[:, :pl]).item()


# ---------------------------------------------------------------------------
# 1. Public API, switches, reporting, and decline paths
# ---------------------------------------------------------------------------


def test_public_switches_and_decline_paths(monkeypatch):
    q4dp.reset_report()
    assert q4dp.SWITCH == "MTPLX_QWEN4_DRAFT_PROGRAM"
    assert q4dp.NATIVE_SWITCH == "MTPLX_QWEN4_DRAFT_PROGRAM_NATIVE"
    assert q4dp.DRAFT_SITE == "qwen4.draft"

    monkeypatch.delenv(q4dp.SWITCH, raising=False)
    monkeypatch.delenv(q4dp.NATIVE_SWITCH, raising=False)
    assert q4dp.enabled() is False
    assert q4dp.native_enabled() is True

    monkeypatch.setenv(q4dp.SWITCH, "1")
    monkeypatch.setenv(q4dp.NATIVE_SWITCH, "0")
    assert q4dp.enabled() is True
    assert q4dp.native_enabled() is False

    rt, text = _build_small_runtime(seed=5, dtype=mx.bfloat16)

    # for_request returns None when switched off
    monkeypatch.setenv(q4dp.SWITCH, "0")
    why: dict[str, Any] = {}
    assert q4dp.for_request(rt, depth=3, draft_sampler=None, why_not=why) is None
    assert why["reason"] == "switched_off"

    monkeypatch.setenv(q4dp.SWITCH, "1")
    # Missing MTP declines cleanly
    empty_rt = types.SimpleNamespace(model=types.SimpleNamespace())
    why.clear()
    assert q4dp.for_request(empty_rt, depth=1, draft_sampler=None, why_not=why) is None
    assert why["reason"] == "no_qwen4_mtp"

    # Penalties decline cleanly
    why.clear()
    pen_sampler = SamplerConfig(temperature=1.0, top_k=20, top_p=0.95, presence_penalty=0.5)
    assert q4dp.for_request(rt, depth=2, draft_sampler=pen_sampler, why_not=why) is None
    assert why["reason"] == "draft_penalties"

    # Invalid top_k declines cleanly
    why.clear()
    bad_k = SamplerConfig(temperature=1.0, top_k=0, top_p=0.95)
    assert q4dp.for_request(rt, depth=2, draft_sampler=bad_k, why_not=why) is None
    assert why["reason"] == "invalid_top_k"

    # Non-ascending FR-Spec IDs decline greedy cleanly
    rt_unsorted, _ = _build_small_runtime(
        seed=9, dtype=mx.bfloat16, vocab_size=512, compact_rows=256, ascending_ids=False
    )
    why.clear()
    assert q4dp.for_request(rt_unsorted, depth=1, draft_sampler=None, why_not=why) is None
    assert why["reason"] == "non_ascending_compact_ids"

    # Depth < 1 raises ValueError on constructor and declines on for_request
    with pytest.raises(ValueError):
        q4dp.Qwen4DraftProgram(rt, depth=0)
    why.clear()
    assert q4dp.for_request(rt, depth=0, draft_sampler=None, why_not=why) is None
    assert why["reason"] == "invalid_depth"

    # Runtime cache validation declines
    prog = q4dp.for_request(rt, depth=1, draft_sampler=None, why_not=why)
    assert prog is not None and why["reason"] == "admitted"
    widened = mx.zeros((1, 1, 4 * 128), dtype=mx.bfloat16)
    mx.eval(widened)
    assert prog.run_chain(widened, 1, []) is None
    assert prog.run_chain(widened, 1, [object()]) is None
    rep = q4dp.report()
    assert rep["declined"]["draft_layers"] >= 1
    assert rep["declined"]["not_qsa_cache"] >= 1


def test_compiled_only_fallback_when_native_disabled(monkeypatch):
    monkeypatch.setenv(q4dp.NATIVE_SWITCH, "0")
    q4dp.reset_report()

    rt, text = _build_small_runtime(seed=21, dtype=mx.bfloat16, vocab_size=512)
    prog = q4dp.Qwen4DraftProgram(rt, depth=3, sampler=SamplerConfig(temperature=0.0))
    caches = _make_mtp_caches(text)
    widened = mx.random.normal((1, 1, 4 * 128)).astype(mx.bfloat16) * 0.05
    mx.eval(widened)
    widened = _seed_caches(text, caches, widened, 6)
    ref_caches = _clone_mtp_caches(caches)

    res = prog.run_chain(widened, 17, caches)
    assert res is not None
    assert res.native_used is False
    ref_toks, _, ref_hiddens = _eager_draft_chain(
        text, widened, 17, ref_caches, depth=3, sampler=SamplerConfig(temperature=0.0)
    )
    assert res.tokens == ref_toks
    for got_h, ref_h in zip(res.hiddens, ref_hiddens):
        assert mx.array_equal(got_h, ref_h).item()
    _assert_caches_bit_exact(caches, ref_caches)
    rep = q4dp.report()
    assert rep["compiled_chains"] == 1
    assert rep["native_chains"] == 0


# ---------------------------------------------------------------------------
# 2. Bit-exact parity for D = 1, 2, 3 (greedy & sampled, full & FR-Spec head)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("compact_rows", [None, 320])
@pytest.mark.parametrize("mode", ["greedy", "sampled"])
def test_parity_against_eager_dense_and_sparse(depth, compact_rows, mode):
    rt, text = _build_small_runtime(
        seed=100 + depth * 10 + (1 if compact_rows else 0),
        dtype=mx.bfloat16,
        vocab_size=512,
        compact_rows=compact_rows,
        indexer_budget=16,
    )
    sampler = (
        SamplerConfig(temperature=0.0)
        if mode == "greedy"
        else SamplerConfig(temperature=1.0, top_p=0.95, top_k=20)
    )
    prog = q4dp.Qwen4DraftProgram(rt, depth=depth, sampler=sampler)
    assert prog.is_compact_head is (compact_rows is not None)

    caches = _make_mtp_caches(text)
    widened = mx.random.normal((1, 1, 4 * 128)).astype(mx.bfloat16) * 0.05
    mx.eval(widened)
    # Start at offset=5 (dense, offset % 4 == 1) and run enough rounds to cross
    # every offset % 4 boundary and transition past indexer_budget=16 into sparse.
    widened = _seed_caches(text, caches, widened, 5)
    ref_caches = _clone_mtp_caches(caches)
    widened_ref = mx.array(widened)
    mx.eval(widened_ref)

    rng = np.random.default_rng(404 + depth)
    tok = 23
    tok_ref = 23
    rounds = 9 if depth == 3 else (12 if depth == 2 else 18)

    for _ in range(rounds):
        u = rng.uniform(0.05, 0.95, size=depth).tolist() if mode == "sampled" else None
        res = prog.run_chain(widened, tok, caches, uniforms=u)
        assert res is not None
        assert len(res.tokens) >= 1

        # Match exact emitted prefix length (in case a boundary cut ever happened)
        ref_len = len(res.tokens)
        ref_toks, ref_dists, ref_hiddens = _eager_draft_chain(
            text,
            widened_ref,
            tok_ref,
            ref_caches,
            depth=ref_len,
            sampler=sampler,
            uniforms=None if u is None else u[:ref_len],
            verify_plan=prog._verify_plan,
        )
        assert res.tokens == ref_toks
        for got_h, ref_h in zip(res.hiddens, ref_hiddens):
            assert mx.array_equal(got_h, ref_h).item()
        if mode == "sampled":
            for got_d, ref_d in zip(res.distributions, ref_dists):
                assert got_d is not None and ref_d is not None
                assert np.array_equal(got_d.token_ids, ref_d.token_ids)
                assert np.array_equal(got_d.probs, ref_d.probs)
        _assert_caches_bit_exact(caches, ref_caches)
        widened = res.hiddens[-1]
        widened_ref = ref_hiddens[-1]
        tok = res.tokens[-1]
        tok_ref = ref_toks[-1]

    # Confirm we crossed well into the sparse QSA regime (budget=16)
    assert caches[0].kv.offset > 20


def test_empty_cache_bootstrap_and_capacity_growth(monkeypatch):
    """Starts at offset=0 (all cache buffers None), crosses ratio=4, and grows capacity."""
    monkeypatch.setenv("MTPLX_QWEN4_DRAFT_PROGRAM_HISTORY_STEP", "16")
    rt, text = _build_small_runtime(seed=33, dtype=mx.bfloat16, vocab_size=512, indexer_budget=16)
    prog = q4dp.Qwen4DraftProgram(rt, depth=3, sampler=SamplerConfig(temperature=0.0))

    caches = _make_mtp_caches(text, kv_step=16)
    ref_caches = _make_mtp_caches(text, kv_step=16)
    widened = mx.random.normal((1, 1, 4 * 128)).astype(mx.bfloat16) * 0.05
    widened_ref = mx.array(widened)
    mx.eval(widened, widened_ref)

    tok = tok_ref = 7
    seen_caps: set[int] = set()
    # 9 rounds * 3 = 27 steps: starts at offset=0, cap=16 -> grows to cap=32!
    for _ in range(9):
        res = prog.run_chain(widened, tok, caches)
        assert res is not None
        seen_caps.add(int(caches[0].kv.keys.shape[2]))
        ref_toks, _, ref_hiddens = _eager_draft_chain(
            text, widened_ref, tok_ref, ref_caches, depth=3, sampler=SamplerConfig(temperature=0.0)
        )
        assert res.tokens == ref_toks
        _assert_caches_bit_exact(caches, ref_caches)
        widened = res.hiddens[-1]
        widened_ref = ref_hiddens[-1]
        tok = res.tokens[-1]
        tok_ref = ref_toks[-1]

    assert len(seen_caps) >= 2, f"expected capacity growth, saw only {seen_caps}"


def test_step_and_step_logits_single_step_parity():
    rt, text = _build_small_runtime(
        seed=51, dtype=mx.bfloat16, vocab_size=512, compact_rows=320, indexer_budget=16
    )
    prog = q4dp.Qwen4DraftProgram(rt, depth=1, sampler=SamplerConfig(temperature=0.0))
    caches = _make_mtp_caches(text)
    widened = mx.random.normal((1, 1, 4 * 128)).astype(mx.bfloat16) * 0.05
    mx.eval(widened)
    widened = _seed_caches(text, caches, widened, 7)
    ref_caches = _clone_mtp_caches(caches)
    widened_ref = mx.array(widened)
    mx.eval(widened_ref)

    # step_logits (D=1 raw compact logits + next_widened + cache update)
    native_hits = 0
    for step_idx in range(8):
        out = prog.step_logits(widened, 11 + step_idx, caches)
        assert out is not None
        logits, next_w, native_used = out
        if native_used:
            native_hits += 1
        emb = text.model.embed_tokens(mx.array([[11 + step_idx]], dtype=mx.int32))
        widened_ref = text.mtp.fuse_and_run(widened_ref, emb, ref_caches)
        ref_logits, _ = _eager_project_row(
            text, text.mtp.hyper_connection_mixer(widened_ref)
        )
        mx.eval(ref_logits, widened_ref)
        assert logits.shape == (1, 1, 320)
        assert mx.array_equal(logits, ref_logits).item()
        assert mx.array_equal(next_w, widened_ref).item()
        _assert_caches_bit_exact(caches, ref_caches)
        widened = next_w

    if _engine_runtime.available():
        assert native_hits > 0

    # Convenience step() wrapper for depth == 1
    res = prog.step(widened, 19, caches)
    assert res is not None and len(res.tokens) == 1
    ref_toks, _, ref_h = _eager_draft_chain(
        text, widened_ref, 19, ref_caches, depth=1, sampler=SamplerConfig(temperature=0.0)
    )
    assert res.tokens == ref_toks
    assert mx.array_equal(res.hiddens[0], ref_h[0]).item()
    _assert_caches_bit_exact(caches, ref_caches)


# ---------------------------------------------------------------------------
# 3. Vision M-RoPE rope_delta parity & prompt-table overlap decline
# ---------------------------------------------------------------------------


def test_vision_rope_delta_parity_and_table_overlap_decline():
    rt, text = _build_small_runtime(
        seed=73,
        dtype=mx.bfloat16,
        vocab_size=512,
        indexer_budget=16,
        mrope_section=[4, 2, 2],
    )
    prog = q4dp.Qwen4DraftProgram(rt, depth=3, sampler=SamplerConfig(temperature=0.0))

    caches = _make_mtp_caches(text)
    widened = mx.random.normal((1, 1, 4 * 128)).astype(mx.bfloat16) * 0.05
    mx.eval(widened)
    widened = _seed_caches(text, caches, widened, 9)

    # Overlap with M-RoPE table (table len = 12, offset = 9 -> block_start = 8 < 12): must decline
    table_overlap = mx.zeros((3, 12), dtype=mx.int32)
    mx.eval(table_overlap)
    q4dp.reset_report()
    with vision_rope(table_overlap, delta=14):
        declined = prog.run_chain(widened, 5, caches)
    assert declined is None
    assert q4dp.report()["declined"].get("vision_mrope_table_overlap", 0) == 1
    assert caches[0].kv.offset == 9

    # Past M-RoPE table (table len = 8, offset = 9 -> block_start = 8 >= 8): bit-exact with eager
    table_past = mx.zeros((3, 8), dtype=mx.int32)
    mx.eval(table_past)
    ref_caches = _clone_mtp_caches(caches)
    widened_ref = mx.array(widened)
    mx.eval(widened_ref)

    with vision_rope(table_past, delta=14):
        res = prog.run_chain(widened, 5, caches)
        ref_toks, _, ref_hiddens = _eager_draft_chain(
            text, widened_ref, 5, ref_caches, depth=3, sampler=SamplerConfig(temperature=0.0)
        )
    assert res is not None
    assert res.tokens == ref_toks
    for got_h, ref_h in zip(res.hiddens, ref_hiddens):
        assert mx.array_equal(got_h, ref_h).item()
    _assert_caches_bit_exact(caches, ref_caches)


# ---------------------------------------------------------------------------
# 4. Host float64 verification cut & QSA rollback on synthetic boundary uniform
# ---------------------------------------------------------------------------


def _find_boundary_uniform(
    dist: Any,
    cand_local: np.ndarray,
    cand_vals: np.ndarray,
    cand_probs: np.ndarray,
    plan: _device_chain.SampledChainPlan,
) -> tuple[float, int, int]:
    """Construct a uniform u in (0, 1) where float32 device pick != float64 host_pick."""

    cdf64 = np.cumsum(dist.probs, dtype=np.float64)
    if cdf64[-1] > 0.0:
        cdf64 = cdf64 / cdf64[-1]

    # Try exact float64 boundaries where float32 rounding pushes u onto the other side
    # of the device's float32 CDF, guaranteeing exact Class-B cut trigger.
    candidates: list[float] = []
    for i in range(len(cdf64) - 1):
        c64 = float(cdf64[i])
        if not (0.0 < c64 < 1.0):
            continue
        c32 = float(np.float32(c64))
        candidates.extend(
            [
                math.nextafter(c64, 0.0),
                math.nextafter(c64, 1.0),
                math.nextafter(c32, 0.0),
                math.nextafter(c32, 1.0),
                0.5 * (c64 + c32),
            ]
        )

    cl_mx = mx.array(cand_local, dtype=mx.int32)
    cv_mx = mx.array(cand_vals, dtype=mx.float32)
    cp_mx = mx.array(cand_probs, dtype=mx.float32)
    for u in candidates:
        if not (0.0 < u < 1.0):
            continue
        host_tok = _device_chain.host_pick(dist, u)
        dev_tok = int(
            q4dp._device_inverse_cdf_pick(
                cl_mx,
                cv_mx,
                cp_mx,
                mx.array([u], dtype=mx.float32),
                top_k=plan.top_k,
                top_p=plan.top_p,
                ids_mx=plan.ids_mx,
                ascending=plan.ascending,
            ).item()
        )
        if host_tok != dev_tok:
            return u, host_tok, dev_tok
    raise AssertionError("could not construct a float32/float64 CDF disagreement uniform")


@pytest.mark.parametrize("cut_step", [0, 1])
def test_sampled_host_verification_cut_and_qsa_rollback(cut_step):
    """Force a float32/float64 CDF boundary disagreement at step 0 or 1 in D=3.

    Positioned at base_offset=6 (ratio=4) so step 1 completes pooled block 1
    (offset 8 -> pooled_len=2); cutting at step 0 rolls back across the ratio=4
    boundary (offset 7 -> pooled_len=1) and clears the rejected raw/pooled tail.
    """

    q4dp.reset_report()
    rt, text = _build_small_runtime(
        seed=88 + cut_step,
        dtype=mx.bfloat16,
        vocab_size=512,
        compact_rows=320,
        indexer_budget=16,
    )
    sampler = SamplerConfig(temperature=1.0, top_p=0.95, top_k=20)
    prog = q4dp.Qwen4DraftProgram(rt, depth=3, sampler=sampler)
    assert prog._verify_plan is not None

    caches_base = _make_mtp_caches(text)
    widened = mx.random.normal((1, 1, 4 * 128)).astype(mx.bfloat16) * 0.05
    mx.eval(widened)
    base_offset = 6
    widened = _seed_caches(text, caches_base, widened, base_offset)

    # Probe once on a clone to obtain the exact support arrays at `cut_step`
    probe_caches = _clone_mtp_caches(caches_base)
    probe_u = [0.25, 0.45, 0.75]
    probe = prog.run_chain(widened, 19, probe_caches, uniforms=probe_u)
    assert probe is not None and probe.raw_support is not None
    assert probe.cut_at is None

    cl_np, cv_np, cp_np = probe.raw_support
    u_edge, want_host_tok, want_dev_tok = _find_boundary_uniform(
        probe.distributions[cut_step],
        cl_np[cut_step],
        cv_np[cut_step],
        cp_np[cut_step],
        prog._verify_plan,
    )
    assert want_host_tok != want_dev_tok

    # Now run with the boundary uniform injected at `cut_step`
    cut_u = list(probe_u)
    cut_u[cut_step] = u_edge
    caches = _clone_mtp_caches(caches_base)
    ref_caches = _clone_mtp_caches(caches_base)

    res = prog.run_chain(widened, 19, caches, uniforms=cut_u)
    assert res is not None
    assert res.cut_at == cut_step
    assert len(res.tokens) == cut_step + 1
    assert len(res.distributions) == cut_step + 1
    assert len(res.hiddens) == cut_step + 1
    assert res.tokens[cut_step] == want_host_tok
    assert res.predicted_ids[cut_step] == want_dev_tok
    assert q4dp.report()["cuts"] >= 1

    # Cache offset, pooled_len, and cleared rejected tail must match exact rollback
    expected_offset = base_offset + cut_step + 1
    expected_pooled = expected_offset // 4
    assert caches[0].kv.offset == expected_offset
    assert caches[0].pooled_len == expected_pooled
    assert bool(mx.all(caches[0].raw_keys[:, expected_offset:] == 0).item())
    assert bool(mx.all(caches[0].pooled[:, expected_pooled:] == 0).item())

    # Exact parity against eager run of `cut_step + 1` steps
    ref_toks, ref_dists, ref_hiddens = _eager_draft_chain(
        text,
        widened,
        19,
        ref_caches,
        depth=cut_step + 1,
        sampler=sampler,
        uniforms=cut_u[: cut_step + 1],
        verify_plan=prog._verify_plan,
    )
    assert res.tokens == ref_toks
    for got_h, ref_h in zip(res.hiddens, ref_hiddens):
        assert mx.array_equal(got_h, ref_h).item()
    for got_d, ref_d in zip(res.distributions, ref_dists):
        assert np.array_equal(got_d.token_ids, ref_d.token_ids)
        assert np.array_equal(got_d.probs, ref_d.probs)
    _assert_caches_bit_exact(caches, ref_caches)

    # Continuing drafting from the rolled-back cache must remain bit-exact with eager
    cont_u = [0.15, 0.55, 0.85]
    res_cont = prog.run_chain(res.hiddens[-1], res.tokens[-1], caches, uniforms=cont_u)
    assert res_cont is not None
    ref_cont_toks, _, ref_cont_h = _eager_draft_chain(
        text,
        ref_hiddens[-1],
        ref_toks[-1],
        ref_caches,
        depth=len(res_cont.tokens),
        sampler=sampler,
        uniforms=cont_u[: len(res_cont.tokens)],
        verify_plan=prog._verify_plan,
    )
    assert res_cont.tokens == ref_cont_toks
    _assert_caches_bit_exact(caches, ref_caches)


# ---------------------------------------------------------------------------
# 5. Native ReplaySite("qwen4.draft") sealing, in-place banks & 20-step stability
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _engine_runtime.available(),
    reason="MTPLX native C++ engine module unavailable in this environment",
)
@pytest.mark.parametrize("depth", [1, 3])
@pytest.mark.parametrize("mode", ["greedy", "sampled"])
def test_native_replay_site_sealing_and_20_step_stability(depth, mode):
    rt, text = _build_small_runtime(
        seed=200 + depth * 7 + (1 if mode == "sampled" else 0),
        dtype=mx.bfloat16,
        vocab_size=512,
        compact_rows=320,
        indexer_budget=16,
    )
    sampler = (
        SamplerConfig(temperature=0.0)
        if mode == "greedy"
        else SamplerConfig(temperature=1.0, top_p=0.95, top_k=20)
    )
    prog = q4dp.Qwen4DraftProgram(rt, depth=depth, sampler=sampler)
    site = q4dp.draft_site(rt)
    assert site.name == q4dp.DRAFT_SITE

    caches = _make_mtp_caches(text)
    widened = mx.random.normal((1, 1, 4 * 128)).astype(mx.bfloat16) * 0.05
    mx.eval(widened)
    widened = _seed_caches(text, caches, widened, 3)  # offset=3 (about to cross block 0->1)
    ref_caches = _clone_mtp_caches(caches)
    widened_ref = mx.array(widened)
    mx.eval(widened_ref)

    rng = np.random.default_rng(909 + depth)
    tok = tok_ref = 31
    native_steps = 0
    total_steps = 0
    seen_mods: set[int] = set()

    # Run until at least 20 consecutive NATIVE steps complete across all offset % 4
    # and dense -> sparse (offset > 16).
    while native_steps < 20:
        seen_mods.add(caches[0].kv.offset % 4)
        u = rng.uniform(0.05, 0.95, size=depth).tolist() if mode == "sampled" else None
        res = prog.run_chain(widened, tok, caches, uniforms=u)
        assert res is not None
        step_n = len(res.tokens)
        total_steps += step_n
        if res.native_used:
            native_steps += step_n

        ref_toks, ref_dists, ref_hiddens = _eager_draft_chain(
            text,
            widened_ref,
            tok_ref,
            ref_caches,
            depth=step_n,
            sampler=sampler,
            uniforms=None if u is None else u[:step_n],
            verify_plan=prog._verify_plan,
        )
        assert res.tokens == ref_toks
        for got_h, ref_h in zip(res.hiddens, ref_hiddens):
            assert mx.array_equal(got_h, ref_h).item()
        if mode == "sampled":
            for got_d, ref_d in zip(res.distributions, ref_dists):
                assert np.array_equal(got_d.token_ids, ref_d.token_ids)
                assert np.array_equal(got_d.probs, ref_d.probs)
        _assert_caches_bit_exact(caches, ref_caches)
        widened = res.hiddens[-1]
        widened_ref = ref_hiddens[-1]
        tok = res.tokens[-1]
        tok_ref = ref_toks[-1]

    assert seen_mods == {0, 1, 2, 3}
    assert caches[0].kv.offset > 24

    rep = site.report()
    assert rep["native"] > 0
    assert rep["programs_live"] >= 1
    assert rep["programs_refused"] == {}
    assert rep["command_buffers_per_run"] == 1.0
    assert rep["launches_per_run"] > 0
    assert rep.get("checks_in_place", 0) >= 1
    assert rep.get("relocated_bank_checks") in (None, 0)

    # Verify in-place QSA bank aliasing and zero leaked weight constants
    first_cache_out = (1 + depth) if mode == "greedy" else (4 + depth)
    for rec in site._entries.values():
        if rec.program is not None:
            ir = rec.program.ir
            assert ir.output_alias.get(first_cache_out) == 3
            assert ir.output_alias.get(first_cache_out + 1) == 4
            assert ir.output_alias.get(first_cache_out + 2) == 5
            const_bytes = sum(b.nbytes for b in ir.buffers if b.role == "const")
            assert const_bytes < 512, f"unexpected const_bytes={const_bytes}"


# ---------------------------------------------------------------------------
# 6. Synthetic Qwen4-35B-A3B 1-layer MTP geometry parity + native sealing
# ---------------------------------------------------------------------------


def test_qwen4_35b_a3b_geometry_3step_parity_and_native_sealing():
    """Exact Qwen4-35B-A3B 1-layer MTP geometry (H=2048, hc=4, QSA 16/2/256,
    MoE 256/8/512 4-bit, 8-bit 65536 FR-Spec compact head, bf16 activations)."""

    mx.random.seed(314)
    args = TextArgs(
        model_type="qwen4_moe",
        vocab_size=65536,
        hidden_size=2048,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        moe_intermediate_size=512,
        num_experts=256,
        num_experts_per_tok=8,
        shared_expert_intermediate_size=512,
        layer_types=["full_attention"],
        full_attention_interval=1,
        hc_count=4,
        hc_lowrank=256,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        indexer_budget=2048,
        mtp={"num_hidden_layers": 1, "layer_types": ["full_attention"]},
        mtp_num_hidden_layers=1,
        tie_word_embeddings=False,
    )

    class _Inner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)

    class _MiniQwen4_35B(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.args = args
            self.model = _Inner()
            self.mtp = Qwen4ExpMTP(args)
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    text = _MiniQwen4_35B()
    text.set_dtype(mx.bfloat16)

    def _pred_4bit(path: str, module: Any) -> bool:
        if not hasattr(module, "to_quantized"):
            return False
        if any(
            k in path
            for k in ("hyper_connection", "gate", "indexer", "lm_head", "embed_tokens")
        ):
            if "gate_proj" not in path:
                return False
        return True

    def _pred_8bit(path: str, module: Any) -> bool:
        return hasattr(module, "to_quantized") and path == "lm_head"

    nn.quantize(text, group_size=64, bits=4, class_predicate=_pred_4bit)
    nn.quantize(text, group_size=64, bits=8, class_predicate=_pred_8bit)
    mx.eval(text.parameters())
    rt = types.SimpleNamespace(model=text)

    for mode, sampler in (
        ("greedy", SamplerConfig(temperature=0.0)),
        ("sampled", SamplerConfig(temperature=1.0, top_p=0.95, top_k=20)),
    ):
        prog = q4dp.Qwen4DraftProgram(rt, depth=3, sampler=sampler)
        caches = [QSACache(compress_ratio=4)]
        widened = mx.random.normal((1, 1, 4 * 2048)).astype(mx.bfloat16) * 0.02
        mx.eval(widened)
        widened = _seed_caches(text, caches, widened, 6)
        ref_caches = _clone_mtp_caches(caches)
        widened_ref = mx.array(widened)
        mx.eval(widened_ref)

        tok = tok_ref = 42
        native_hits = 0
        for rd in range(7):
            u = [0.2, 0.5, 0.8] if mode == "sampled" else None
            res = prog.run_chain(widened, tok, caches, uniforms=u)
            assert res is not None
            if res.native_used:
                native_hits += 1
            step_n = len(res.tokens)
            ref_toks, _, ref_h = _eager_draft_chain(
                text,
                widened_ref,
                tok_ref,
                ref_caches,
                depth=step_n,
                sampler=sampler,
                uniforms=None if u is None else u[:step_n],
                verify_plan=prog._verify_plan,
            )
            assert res.tokens == ref_toks, f"35B-A3B {mode} rd={rd}: {res.tokens} != {ref_toks}"
            _assert_caches_bit_exact(caches, ref_caches)
            widened = res.hiddens[-1]
            widened_ref = ref_h[-1]
            tok = res.tokens[-1]
            tok_ref = ref_toks[-1]

        if _engine_runtime.available():
            assert native_hits >= 2

    if _engine_runtime.available():
        rep = q4dp.draft_site(rt).report()
        assert rep["programs_live"] == 2
        assert rep["programs_refused"] == {}
        assert rep["command_buffers_per_run"] == 1.0
        assert rep.get("checks_in_place", 0) >= 2
        assert rep.get("relocated_bank_checks") in (None, 0)


# ---------------------------------------------------------------------------
# 7. Explicit chain_plan & multi-layer MTP (2 QSA MTP layers)
# ---------------------------------------------------------------------------


def test_explicit_chain_plan_compact_and_full_parity():
    # Compact FR-Spec SampledChainPlan
    rt, text = _build_small_runtime(
        seed=412, dtype=mx.bfloat16, vocab_size=512, compact_rows=320, indexer_budget=16
    )
    sampler = SamplerConfig(temperature=1.0, top_p=0.95, top_k=20)
    frspec = text._mtplx_frspec_draft_head
    plan = _device_chain.SampledChainPlan(
        head=frspec,
        ids_np=frspec._host_ids,
        ids_mx=frspec._ids,
        rows=320,
        vocab_rows=512,
        top_k=20,
        temperature=1.0,
        top_p=0.95,
        ascending=True,
    )

    prog = q4dp.Qwen4DraftProgram(rt, depth=3, sampler=sampler, chain_plan=plan)
    assert prog.is_compact_head and prog.head_rows == 320 and prog.vocab_rows == 512

    caches = _make_mtp_caches(text)
    widened = mx.random.normal((1, 1, 4 * 128)).astype(mx.bfloat16) * 0.05
    mx.eval(widened)
    widened = _seed_caches(text, caches, widened, 7)
    ref_caches = _clone_mtp_caches(caches)

    u = [0.15, 0.5, 0.85]
    res = prog.run_chain(widened, 13, caches, uniforms=u)
    assert res is not None
    ref_toks, ref_dists, _ = _eager_draft_chain(
        text,
        widened,
        13,
        ref_caches,
        depth=len(res.tokens),
        sampler=sampler,
        uniforms=u[: len(res.tokens)],
        verify_plan=plan,
    )
    assert res.tokens == ref_toks
    for gd, rd in zip(res.distributions, ref_dists):
        assert np.array_equal(gd.token_ids, rd.token_ids)
        assert np.array_equal(gd.probs, rd.probs)
    _assert_caches_bit_exact(caches, ref_caches)

    # Full-vocab SampledChainPlan (head=None)
    rt_full, text_full = _build_small_runtime(
        seed=413, dtype=mx.bfloat16, vocab_size=512, compact_rows=None, indexer_budget=16
    )
    ids_full_np = np.arange(512, dtype=np.int64)
    ids_full_mx = mx.arange(512, dtype=mx.int32)
    mx.eval(ids_full_mx)
    plan_full = _device_chain.SampledChainPlan(
        head=None,
        ids_np=ids_full_np,
        ids_mx=ids_full_mx,
        rows=512,
        vocab_rows=512,
        top_k=20,
        temperature=1.0,
        top_p=0.95,
        ascending=True,
    )
    prog_full = q4dp.Qwen4DraftProgram(rt_full, depth=3, sampler=sampler, chain_plan=plan_full)
    assert not prog_full.is_compact_head and prog_full.head_rows == 512
    caches_full = _make_mtp_caches(text_full)
    w_full = mx.random.normal((1, 1, 4 * 128)).astype(mx.bfloat16) * 0.05
    mx.eval(w_full)
    w_full = _seed_caches(text_full, caches_full, w_full, 7)
    ref_caches_full = _clone_mtp_caches(caches_full)
    res_full = prog_full.run_chain(w_full, 13, caches_full, uniforms=u)
    assert res_full is not None
    ref_toks_full, ref_dists_full, _ = _eager_draft_chain(
        text_full,
        w_full,
        13,
        ref_caches_full,
        depth=len(res_full.tokens),
        sampler=sampler,
        uniforms=u[: len(res_full.tokens)],
        verify_plan=plan_full,
    )
    assert res_full.tokens == ref_toks_full
    for gd, rd in zip(res_full.distributions, ref_dists_full):
        assert np.array_equal(gd.token_ids, rd.token_ids)
        assert np.array_equal(gd.probs, rd.probs)
    _assert_caches_bit_exact(caches_full, ref_caches_full)


def test_multilayer_mtp_2_layers_parity_and_native_sealing():
    rt, text = _build_small_runtime(
        seed=512,
        dtype=mx.bfloat16,
        vocab_size=512,
        compact_rows=320,
        indexer_budget=16,
        mtp_layers=2,
    )
    sampler = SamplerConfig(temperature=0.0)
    prog = q4dp.Qwen4DraftProgram(rt, depth=3, sampler=sampler)
    caches = _make_mtp_caches(text)
    assert len(caches) == 2

    widened = mx.random.normal((1, 1, 4 * 128)).astype(mx.bfloat16) * 0.05
    mx.eval(widened)
    widened = _seed_caches(text, caches, widened, 5)
    ref_caches = _clone_mtp_caches(caches)
    widened_ref = mx.array(widened)
    mx.eval(widened_ref)

    tok = tok_ref = 17
    native_hits = 0
    for _ in range(8):
        res = prog.run_chain(widened, tok, caches)
        assert res is not None
        if res.native_used:
            native_hits += 1
        ref_toks, _, ref_h = _eager_draft_chain(
            text, widened_ref, tok_ref, ref_caches, depth=3, sampler=sampler
        )
        assert res.tokens == ref_toks
        _assert_caches_bit_exact(caches, ref_caches)
        widened = res.hiddens[-1]
        widened_ref = ref_h[-1]
        tok = res.tokens[-1]
        tok_ref = ref_toks[-1]

    if _engine_runtime.available():
        assert native_hits >= 3
        site = q4dp.draft_site(rt)
        rep = site.report()
        assert rep["programs_live"] >= 1
        assert rep["programs_refused"] == {}
        assert rep["command_buffers_per_run"] == 1.0
        assert rep.get("checks_in_place", 0) >= 1
        assert rep.get("relocated_bank_checks") in (None, 0)
        # Both MTP layers' kv.keys, kv.values, raw_keys aliased in place
        for rec in site._entries.values():
            if rec.program is not None:
                alias = rec.program.ir.output_alias
                assert alias.get(4) == 3 and alias.get(5) == 4 and alias.get(6) == 5
                assert alias.get(8) == 7 and alias.get(9) == 8 and alias.get(10) == 9

