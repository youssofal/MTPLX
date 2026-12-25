# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Class-A bit-exact tests for mtplx/qwen4_mtp_advance.py (ReplaySite qwen4.mtp_advance)."""

from __future__ import annotations

import types
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtplx import qwen4_mtp_advance as q4ma
from mtplx.attention_context import vision_rope
from mtplx.engine import runtime as _engine_runtime
from mtplx.engine.site import load_early
from mtplx.models.qwen4_exp import (
    QSACache,
    Qwen4ExpMTP,
    TextArgs,
    TextModel,
    _apply_partial_rope,
    _rope_cos_sin,
)
from mtplx.qsa_mtp_precompute import precompute_mtp_indexer_replay

# Load the native engine hook before any MLX Metal kernel compiles in this process.
load_early()


@pytest.fixture(autouse=True)
def keep_recordings(monkeypatch, tmp_path):
    """A proven program lets go of its recording. Tests here read it, and a dump folder keeps it."""
    monkeypatch.setenv(_engine_runtime.DUMP_ENV, str(tmp_path))


# ---------------------------------------------------------------------------
# Synthetic Qwen4 / Flash-Next MTP fixtures & stock eager reference helpers
# ---------------------------------------------------------------------------


def _make_small_args(
    *,
    vocab_size: int = 512,
    hidden_size: int = 128,
    head_dim: int = 64,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    indexer_budget: int = 16,
    mtp_layers: int = 1,
    mrope_section: list[int] | None = None,
) -> TextArgs:
    return TextArgs(
        model_type="qwen4_moe",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=1,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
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
    head_dim: int = 64,
    indexer_budget: int = 16,
    mtp_layers: int = 1,
    mrope_section: list[int] | None = None,
) -> tuple[Any, TextModel]:
    mx.random.seed(seed)
    args = _make_small_args(
        vocab_size=vocab_size,
        head_dim=head_dim,
        indexer_budget=indexer_budget,
        mtp_layers=mtp_layers,
        mrope_section=mrope_section,
    )
    text = TextModel(args)
    text.mtp = Qwen4ExpMTP(args)
    if dtype == mx.bfloat16:
        text.set_dtype(mx.bfloat16)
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
    n_tokens: int,
    *,
    width: int,
    dtype: mx.Dtype = mx.bfloat16,
    start_token: int = 10,
) -> mx.array:
    cur = mx.random.normal((1, 1, width)).astype(dtype) * 0.05
    mx.eval(cur)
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


def _eager_mtp_update_cache(
    text: TextModel,
    hidden_states: mx.array,
    token_ids: list[int],
    caches: list[QSACache],
) -> None:
    if not token_ids:
        return
    out = text.mtp_update_cache(
        hidden_states,
        mx.array([token_ids], dtype=mx.int32),
        mtp_cache=caches,
    )
    leaves: list[mx.array] = []
    if isinstance(out, mx.array):
        leaves.append(out)
    elif isinstance(out, (list, tuple)):
        leaves.extend(a for a in out if isinstance(a, mx.array))
    for c in caches:
        for a in (c.kv.keys, c.kv.values, c.raw_keys, c.pooled):
            if a is not None:
                leaves.append(a)
    if leaves:
        mx.eval(*leaves)


def _stock_reconcile_mtp_indexer_history(
    text: TextModel,
    caches: list[QSACache],
    *,
    cycle_offset: int,
    committed_tokens: list[int],
    primary_hidden: mx.array,
    authoritative_after_primary: mx.array,
) -> None:
    """Exact mirror of mtplx/generation.py::reconcile_mtp_indexer_history."""

    observed = int(caches[0].offset) if caches else int(cycle_offset)
    plan = precompute_mtp_indexer_replay(
        cycle_offset=cycle_offset,
        observed_offset=observed,
    )
    for c in caches:
        trim_n = max(0, int(c.offset) - plan.rollback_offset)
        if trim_n:
            c.trim(trim_n)
            leaves = [a for a in (c.raw_keys, c.pooled) if a is not None]
            if leaves:
                mx.eval(*leaves)
    history_tokens = list(plan.reappend_tokens(committed_tokens))
    rows_needed = plan.authoritative_hidden_rows(len(committed_tokens))
    if not history_tokens:
        return
    if plan.primary_staged:
        history_hidden = authoritative_after_primary[:, :rows_needed, :]
    else:
        continuation_rows = max(0, rows_needed - 1)
        if continuation_rows:
            history_hidden = mx.concatenate(
                [
                    primary_hidden[:, :1, :],
                    authoritative_after_primary[:, :continuation_rows, :],
                ],
                axis=1,
            )
        else:
            history_hidden = primary_hidden[:, :1, :]
    _eager_mtp_update_cache(text, history_hidden, history_tokens, caches)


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
# 1. Public switches, reporting & clean decline paths
# ---------------------------------------------------------------------------


def test_public_switches_reporting_and_declines(monkeypatch):
    q4ma.reset_report()
    assert q4ma.SWITCH == "MTPLX_QWEN4_MTP_ADVANCE"
    assert q4ma.NATIVE_SWITCH == "MTPLX_QWEN4_MTP_ADVANCE_NATIVE"
    assert q4ma.ADVANCE_SITE == "qwen4.mtp_advance"
    assert q4ma.MAX_WINDOW == 16

    monkeypatch.delenv(q4ma.SWITCH, raising=False)
    monkeypatch.delenv("MTPLX_QWEN4_DRAFT_PROGRAM", raising=False)
    monkeypatch.delenv(q4ma.NATIVE_SWITCH, raising=False)
    assert q4ma.enabled() is False
    assert q4ma.native_enabled() is True

    # Inherits enabled state from MTPLX_QWEN4_DRAFT_PROGRAM when SWITCH unset
    monkeypatch.setenv("MTPLX_QWEN4_DRAFT_PROGRAM", "1")
    assert q4ma.enabled() is True
    # Explicit MTPLX_QWEN4_MTP_ADVANCE=0 overrides draft program switch
    monkeypatch.setenv(q4ma.SWITCH, "0")
    assert q4ma.enabled() is False
    # Standalone opt-in works even when draft program is off
    monkeypatch.setenv("MTPLX_QWEN4_DRAFT_PROGRAM", "0")
    monkeypatch.setenv(q4ma.SWITCH, "1")
    assert q4ma.enabled() is True
    monkeypatch.setenv(q4ma.NATIVE_SWITCH, "0")
    assert q4ma.native_enabled() is False

    rt, text = _build_small_runtime(seed=7, dtype=mx.bfloat16)
    why: dict[str, Any] = {}
    monkeypatch.setenv(q4ma.SWITCH, "0")
    assert q4ma.for_runtime(rt, why_not=why) is None
    assert why["reason"] == "switched_off"

    monkeypatch.setenv(q4ma.SWITCH, "1")
    empty_rt = types.SimpleNamespace(model=types.SimpleNamespace())
    why.clear()
    assert q4ma.for_runtime(empty_rt, why_not=why) is None
    assert why["reason"] == "no_qwen4_mtp"

    prog = q4ma.for_runtime(rt, why_not=why)
    assert prog is not None and why["reason"] == "admitted"
    caches = _make_mtp_caches(text)

    # Empty W=0 is an instant no-op
    res0 = prog.advance(mx.zeros((1, 0, 4 * 128), dtype=mx.bfloat16), [], caches)
    assert res0 is not None and res0.rows == 0 and res0.new_offset == 0

    # W > MAX_WINDOW declines cleanly
    h_big = mx.zeros((1, q4ma.MAX_WINDOW + 1, 4 * 128), dtype=mx.bfloat16)
    mx.eval(h_big)
    assert prog.advance(h_big, list(range(q4ma.MAX_WINDOW + 1)), caches) is None
    assert q4ma.report()["declined"].get("window_too_large", 0) == 1

    # Invalid cache / layer count declines cleanly
    h1 = mx.zeros((1, 1, 4 * 128), dtype=mx.bfloat16)
    mx.eval(h1)
    assert prog.advance(h1, [5], []) is None
    assert prog.advance(h1, [5], [object()]) is None
    rep = q4ma.report()
    assert rep["declined"].get("advance_layers", 0) >= 1
    assert rep["declined"].get("not_qsa_cache", 0) >= 1

    # Shape mismatch raises ValueError
    with pytest.raises(ValueError):
        prog.advance(mx.zeros((1, 2, 4 * 128), dtype=mx.bfloat16), [5], caches)


# ---------------------------------------------------------------------------
# 2. 1-launch K-norm + partial RoPE Metal kernel bit-exactness (0 ULP)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 7, 16])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_fused_k_norm_partial_rope_kernel_bit_exact(head_dim, rows, dtype):
    mx.random.seed(1000 + head_dim + rows)
    heads_k = 2
    rotary_dim = head_dim // 4
    inv_freq = (1.0 / (10_000_000.0 ** (mx.arange(0, rotary_dim, 2, dtype=mx.float32) / rotary_dim)))
    k_norm = nn.RMSNorm(head_dim, eps=1e-6)
    k_norm.weight = (mx.ones((head_dim,), dtype=mx.float32) + mx.random.normal((head_dim,)) * 0.1).astype(dtype)
    k = (mx.random.normal((1, rows, heads_k, head_dim)) * 0.5).astype(dtype)
    mx.eval(inv_freq, k_norm.weight, k)

    for scale in (1.0, 1.15):
        for pos in (0, 3, 17, 1024, 65535):
            # Reference: stock eager nn.RMSNorm + _rope_cos_sin + _apply_partial_rope + transpose
            k_ref = k_norm(k)
            positions = pos + mx.arange(rows, dtype=mx.int32)
            cos, sin = _rope_cos_sin(positions, inv_freq, scale)
            k_ref = _apply_partial_rope(k_ref, cos, sin).transpose(0, 2, 1, 3)

            # Candidate: 1-launch Metal kernel with both Python int and int32 tensor offset
            k_got_int = q4ma.fused_k_norm_partial_rope_head_major(
                k, k_norm, inv_freq, rope_start=pos, attention_scaling=scale
            )
            k_got_arr = q4ma.fused_k_norm_partial_rope_head_major(
                k,
                k_norm,
                inv_freq,
                rope_start=mx.array(pos, dtype=mx.int32),
                attention_scaling=scale,
            )
            mx.eval(k_ref, k_got_int, k_got_arr)
            assert k_got_int.shape == (1, heads_k, rows, head_dim)
            assert mx.array_equal(k_got_int, k_ref).item(), (
                f"mismatch D={head_dim} rows={rows} dtype={dtype} pos={pos} scale={scale}"
            )
            assert mx.array_equal(k_got_arr, k_ref).item()


# ---------------------------------------------------------------------------
# 3. Standalone Qwen4MtpAdvanceProgram bit-exact parity for W = 1..16
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("window", [1, 2, 3, 4, 5, 7, 8, 9, 12, 16])
def test_standalone_advance_all_windows_bit_exact(window, monkeypatch):
    monkeypatch.setenv("MTPLX_QWEN4_DRAFT_PROGRAM_HISTORY_STEP", "32")
    rt, text = _build_small_runtime(seed=200 + window, dtype=mx.bfloat16, indexer_budget=16)
    prog = q4ma.Qwen4MtpAdvanceProgram(rt)
    width = 4 * 128

    # Start from empty cache (offset=0), cross every offset % 4, grow capacity,
    # and push past indexer_budget=16 into sparse QSA!
    caches = _make_mtp_caches(text, kv_step=16)
    ref_caches = _make_mtp_caches(text, kv_step=16)

    rounds = max(5, (28 + window - 1) // window)
    seen_mods: set[int] = set()
    for rd in range(rounds):
        seen_mods.add(caches[0].kv.offset % 4)
        mx.random.seed(5000 + window * 100 + rd)
        h_rows = (mx.random.normal((1, window, width)) * 0.05).astype(mx.bfloat16)
        mx.eval(h_rows)
        toks = [((rd * 19 + j * 7 + 3) % 500) for j in range(window)]

        res = prog.advance(h_rows, toks, caches)
        assert res is not None
        assert res.rows == window
        _eager_mtp_update_cache(text, h_rows, toks, ref_caches)
        assert res.new_offset == ref_caches[0].kv.offset
        _assert_caches_bit_exact(caches, ref_caches)

    # Confirm a subsequent eager MTP draft step from both caches is 100% bit-identical
    probe_h = (mx.random.normal((1, 1, width)) * 0.05).astype(mx.bfloat16)
    probe_tok = mx.array([[42]], dtype=mx.int32)
    mx.eval(probe_h, probe_tok)
    got_logits, got_next_h = text.mtp_forward(probe_h, probe_tok, mtp_cache=caches, return_hidden=True)
    ref_logits, ref_next_h = text.mtp_forward(probe_h, probe_tok, mtp_cache=ref_caches, return_hidden=True)
    mx.eval(got_logits, got_next_h, ref_logits, ref_next_h)
    assert mx.array_equal(got_logits, ref_logits).item()
    assert mx.array_equal(got_next_h, ref_next_h).item()
    _assert_caches_bit_exact(caches, ref_caches)


@pytest.mark.skipif(
    not _engine_runtime.available(),
    reason="MTPLX native C++ engine module unavailable in this environment",
)
@pytest.mark.parametrize("window", [1, 2, 3, 4, 8, 16])
def test_standalone_native_replay_site_sealing_and_inplace_banks(window):
    q4ma.reset_report()
    rt, text = _build_small_runtime(seed=300 + window, dtype=mx.bfloat16, indexer_budget=16)
    prog = q4ma.Qwen4MtpAdvanceProgram(rt)
    site = q4ma.advance_site(rt)
    assert site.name == q4ma.ADVANCE_SITE
    width = 4 * 128

    caches = _make_mtp_caches(text)
    _seed_caches(text, caches, 5, width=width)
    ref_caches = _clone_mtp_caches(caches)

    native_hits = 0
    for rd in range(10):
        mx.random.seed(7000 + window * 50 + rd)
        h_rows = (mx.random.normal((1, window, width)) * 0.05).astype(mx.bfloat16)
        mx.eval(h_rows)
        toks = [((rd * 13 + j * 5 + 1) % 500) for j in range(window)]

        res = prog.advance(h_rows, toks, caches)
        assert res is not None
        if res.native_used:
            native_hits += 1
        _eager_mtp_update_cache(text, h_rows, toks, ref_caches)
        _assert_caches_bit_exact(caches, ref_caches)

    assert native_hits >= 4
    rep = site.report()
    assert rep["native"] >= 4
    assert rep["programs_live"] >= 1
    assert rep["programs_refused"] == {}
    assert rep["command_buffers_per_run"] == 1.0
    assert rep["launches_per_run"] > 0
    assert rep.get("checks_in_place", 0) >= 1
    assert rep.get("relocated_bank_checks") in (None, 0)

    # Verify in-place QSA bank aliasing (kv.keys, kv.values, raw_keys) and zero weight constants
    for rec in site._entries.values():
        if rec.program is not None:
            ir = rec.program.ir
            assert ir.output_alias.get(0) == 3
            assert ir.output_alias.get(1) == 4
            assert ir.output_alias.get(2) == 5
            const_bytes = sum(b.nbytes for b in ir.buffers if b.role == "const")
            assert const_bytes < 512, f"unexpected const_bytes={const_bytes}"


# ---------------------------------------------------------------------------
# 4. Vision M-RoPE parity & table-overlap decline + multi-layer MTP (2 layers)
# ---------------------------------------------------------------------------


def test_vision_mrope_delta_and_table_overlap_decline():
    rt, text = _build_small_runtime(
        seed=401,
        dtype=mx.bfloat16,
        indexer_budget=16,
        mrope_section=[4, 2, 2],
    )
    prog = q4ma.Qwen4MtpAdvanceProgram(rt)
    width = 4 * 128

    caches = _make_mtp_caches(text)
    _seed_caches(text, caches, 9, width=width)
    h_rows = (mx.random.normal((1, 3, width)) * 0.05).astype(mx.bfloat16)
    mx.eval(h_rows)

    # Overlap with M-RoPE table (table len=12, offset=9 -> block_start=8 < 12): decline
    table_overlap = mx.zeros((3, 12), dtype=mx.int32)
    mx.eval(table_overlap)
    q4ma.reset_report()
    with vision_rope(table_overlap, delta=14):
        assert prog.advance(h_rows, [11, 12, 13], caches) is None
    assert q4ma.report()["declined"].get("vision_mrope_table_overlap", 0) == 1
    assert caches[0].kv.offset == 9

    # Past M-RoPE table (table len=8, offset=9 -> block_start=8 >= 8): 0-ULP bit-exact
    table_past = mx.zeros((3, 8), dtype=mx.int32)
    mx.eval(table_past)
    ref_caches = _clone_mtp_caches(caches)
    with vision_rope(table_past, delta=14):
        res = prog.advance(h_rows, [11, 12, 13], caches)
        _eager_mtp_update_cache(text, h_rows, [11, 12, 13], ref_caches)
    assert res is not None and res.rows == 3
    _assert_caches_bit_exact(caches, ref_caches)


def test_multilayer_mtp_2_layers_advance_parity_and_sealing():
    rt, text = _build_small_runtime(
        seed=455, dtype=mx.bfloat16, indexer_budget=16, mtp_layers=2
    )
    prog = q4ma.Qwen4MtpAdvanceProgram(rt)
    width = 4 * 128

    caches = _make_mtp_caches(text)
    assert len(caches) == 2
    _seed_caches(text, caches, 5, width=width)
    ref_caches = _clone_mtp_caches(caches)

    native_hits = 0
    for rd in range(8):
        h_rows = (mx.random.normal((1, 3, width)) * 0.05).astype(mx.bfloat16)
        mx.eval(h_rows)
        toks = [10 + rd * 3, 11 + rd * 3, 12 + rd * 3]
        res = prog.advance(h_rows, toks, caches)
        assert res is not None
        if res.native_used:
            native_hits += 1
        _eager_mtp_update_cache(text, h_rows, toks, ref_caches)
        _assert_caches_bit_exact(caches, ref_caches)

    if _engine_runtime.available():
        assert native_hits >= 3
        site = q4ma.advance_site(rt)
        rep = site.report()
        assert rep["programs_live"] >= 1
        assert rep["programs_refused"] == {}
        assert rep["command_buffers_per_run"] == 1.0
        for rec in site._entries.values():
            if rec.program is not None:
                alias = rec.program.ir.output_alias
                assert alias.get(0) == 3 and alias.get(1) == 4 and alias.get(2) == 5
                assert alias.get(4) == 7 and alias.get(5) == 8 and alias.get(6) == 9


# ---------------------------------------------------------------------------
# 5. Fast zero-dispatch rewind & plan_and_rewind_reconcile parity vs stock
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("primary_staged", [True, False])
@pytest.mark.parametrize("accepted_k", [0, 1, 2, 3])
def test_rewind_and_plan_reconcile_all_cases_bit_exact(primary_staged, accepted_k):
    """Exact parity of plan_and_rewind_reconcile + Qwen4MtpAdvanceProgram vs stock reconcile."""

    rt, text = _build_small_runtime(seed=600 + accepted_k + (10 if primary_staged else 0))
    prog = q4ma.Qwen4MtpAdvanceProgram(rt)
    width = 4 * 128

    # Start at base_offset=6 (ratio=4): draft step 1 will cross block boundary 7->8
    # with speculative draft hidden; rewind must overwrite stale block 1 cleanly!
    caches = _make_mtp_caches(text)
    primary_hidden = _seed_caches(text, caches, 6, width=width)
    cycle_offset = caches[0].kv.offset
    assert cycle_offset == 6

    primary_tok = 25
    draft_toks = [26, 27, 28]
    if primary_staged:
        # Simulate normal 3-step MTP draft writing rows 6 (authoritative), 7, 8 (speculative)
        cur_h = primary_hidden
        cur_t = primary_tok
        for d in range(3):
            emb = text.model.embed_tokens(mx.array([[cur_t]], dtype=mx.int32))
            cur_h = text.mtp.fuse_and_run(cur_h, emb, caches)
            cur_t = draft_toks[d]
        mx.eval(cur_h, caches[0].kv.keys, caches[0].kv.values, caches[0].raw_keys, caches[0].pooled)
        assert caches[0].kv.offset == 9
        assert caches[0].pooled_len == 2

    ref_caches = _clone_mtp_caches(caches)

    # Synthetic trunk verify_hidden [1, 4, C*H]: rows 0..2 follow primary/d0/d1; row 3 is post-d2
    mx.random.seed(6100 + accepted_k)
    verify_hidden = (mx.random.normal((1, 4, width)) * 0.05).astype(mx.bfloat16)
    mx.eval(verify_hidden)

    committed_tokens = [primary_tok] + draft_toks[:accepted_k]
    auth_after_primary = verify_hidden[:, :accepted_k, :]

    # Stock reference reconcile
    _stock_reconcile_mtp_indexer_history(
        text,
        ref_caches,
        cycle_offset=cycle_offset,
        committed_tokens=committed_tokens,
        primary_hidden=primary_hidden,
        authoritative_after_primary=auth_after_primary,
    )

    # Fast rewind + staged pending advance
    q4ma.reset_report()
    plan, pending = q4ma.plan_and_rewind_reconcile(
        caches,
        cycle_offset=cycle_offset,
        committed_tokens=committed_tokens,
        primary_hidden=primary_hidden,
        authoritative_after_primary=auth_after_primary,
        next_hidden_contiguous_source=verify_hidden,
    )
    assert plan.primary_staged is primary_staged
    if primary_staged and accepted_k == 0:
        assert pending is None
        assert q4ma.report()["fast_rewinds"] == 1
    else:
        assert pending is not None
        expected_rows = accepted_k if primary_staged else (1 + accepted_k)
        assert pending.rows == expected_rows
        if primary_staged:
            assert pending.full_window is not None
            assert pending.full_window.shape == (1, accepted_k + 1, width)
        res = prog.advance(pending.hidden, pending.tokens, caches)
        assert res is not None and res.rows == expected_rows

    _assert_caches_bit_exact(caches, ref_caches)

    # Verify next round's draft step (writing into position 7 when k=0, overwriting stale block 1!)
    # produces bit-identical output and pooled block 1 on BOTH caches!
    next_h = verify_hidden[:, accepted_k : accepted_k + 1, :]
    next_tok = mx.array([[99]], dtype=mx.int32)
    got_l, got_h = text.mtp_forward(next_h, next_tok, mtp_cache=caches, return_hidden=True)
    ref_l, ref_h = text.mtp_forward(next_h, next_tok, mtp_cache=ref_caches, return_hidden=True)
    mx.eval(got_l, got_h, ref_l, ref_h)
    assert mx.array_equal(got_l, ref_l).item()
    assert mx.array_equal(got_h, ref_h).item()
    _assert_caches_bit_exact(caches, ref_caches)


def test_rewind_falls_back_to_trim_when_position_ids_or_spec_stack_present():
    _, text = _build_small_runtime(seed=677)
    caches = _make_mtp_caches(text)
    _seed_caches(text, caches, 8, width=4 * 128)

    # Speculative bookmark active -> must fall back to trim()
    caches[0].begin_speculative_round()
    _seed_caches(text, caches, 2, width=4 * 128)
    assert caches[0].kv.offset == 10
    q4ma.reset_report()
    fast = q4ma.rewind_qsa_mtp_cache(caches, 8)
    assert fast is False
    assert caches[0].kv.offset == 8
    assert q4ma.report()["trim_rewinds"] == 1

    # Vision position_ids present -> must fall back to trim()
    caches[0].position_ids = mx.zeros((3, int(caches[0].raw_keys.shape[1])), dtype=mx.int32)
    mx.eval(caches[0].position_ids)
    q4ma.reset_report()
    fast2 = q4ma.rewind_qsa_mtp_cache(caches, 6)
    assert fast2 is False
    assert caches[0].kv.offset == 6
    assert q4ma.report()["trim_rewinds"] == 1


# ---------------------------------------------------------------------------
# 6. Real Qwen4-35B-A3B & Qwen3.8-Flash-Next geometries (quantized + native)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,model_type,hidden_size,hc_lowrank,n_q_heads,n_kv_heads,head_dim,idx_heads,idx_dim",
    [
        ("qwen4_35b_a3b", "qwen4_moe", 2048, 256, 16, 2, 256, 4, 128),
        ("qwen38_flash_next", "qwen4_exp_text", 2560, 320, 24, 2, 256, 4, 128),
    ],
)
def test_production_geometries_qwen4_35b_and_flash_next_native_sealing(
    label,
    model_type,
    hidden_size,
    hc_lowrank,
    n_q_heads,
    n_kv_heads,
    head_dim,
    idx_heads,
    idx_dim,
):
    """Exact Qwen4-35B-A3B and Qwen3.8-Flash-Next MTP attention/HC/indexer geometries."""

    mx.random.seed(810 + hidden_size)
    args = TextArgs(
        model_type=model_type,
        vocab_size=2048,
        hidden_size=hidden_size,
        num_hidden_layers=1,
        num_attention_heads=n_q_heads,
        num_key_value_heads=n_kv_heads,
        head_dim=head_dim,
        moe_intermediate_size=256,
        num_experts=8,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=256,
        layer_types=["full_attention"],
        full_attention_interval=1,
        hc_count=4,
        hc_lowrank=hc_lowrank,
        indexer_n_heads=idx_heads,
        indexer_kv_heads=1,
        indexer_head_dim=idx_dim,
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

    class _MiniModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.args = args
            self.model = _Inner()
            self.mtp = Qwen4ExpMTP(args)
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

        def mtp_update_cache(self, hidden_states, next_token_ids, mtp_cache=None, **_kwargs):
            emb = self.model.embed_tokens(next_token_ids)
            return self.mtp.fuse_and_run_history(hidden_states, emb, mtp_cache)

    text = _MiniModel()
    text.set_dtype(mx.bfloat16)

    def _pred_4bit(path: str, module: Any) -> bool:
        if not hasattr(module, "to_quantized"):
            return False
        if any(k in path for k in ("hyper_connection", "gate", "indexer", "lm_head", "embed_tokens")):
            if "gate_proj" not in path:
                return False
        return True

    nn.quantize(text, group_size=64, bits=4, class_predicate=_pred_4bit)
    mx.eval(text.parameters())
    rt = types.SimpleNamespace(model=text)

    prog = q4ma.Qwen4MtpAdvanceProgram(rt)
    width = 4 * hidden_size
    caches = [QSACache(compress_ratio=4)]
    _seed_caches(text, caches, 6, width=width)
    ref_caches = _clone_mtp_caches(caches)

    native_hits = 0
    for rd in range(7):
        h_rows = (mx.random.normal((1, 3, width)) * 0.02).astype(mx.bfloat16)
        mx.eval(h_rows)
        toks = [15 + rd * 3, 16 + rd * 3, 17 + rd * 3]
        res = prog.advance(h_rows, toks, caches)
        assert res is not None, f"{label} rd={rd} declined"
        if res.native_used:
            native_hits += 1
        _eager_mtp_update_cache(text, h_rows, toks, ref_caches)
        _assert_caches_bit_exact(caches, ref_caches)

    if _engine_runtime.available():
        assert native_hits >= 2
        rep = q4ma.advance_site(rt).report()
        assert rep["programs_live"] >= 1
        assert rep["programs_refused"] == {}
        assert rep["command_buffers_per_run"] == 1.0
        assert rep.get("checks_in_place", 0) >= 1
        assert rep.get("relocated_bank_checks") in (None, 0)


# ---------------------------------------------------------------------------
# 7. Fused QKV (3-way & 4-way), nonzero slice offset & compiled-only fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("include_idx", [False, True])
def test_qkv_fused_3way_and_4way_advance_bit_exact(include_idx):
    """MTP layer using sanitize-fused qkv_fused (3-way or 4-way) stays 0-ULP bit-exact."""

    rt, text = _build_small_runtime(seed=911 + int(include_idx), dtype=mx.bfloat16)
    attn = text.mtp.layers[0].self_attn
    idx = attn.indexer

    class _FakeFusedQKV(nn.Module):
        def __init__(self, q_p, k_p, v_p, idx_p=None):
            super().__init__()
            self.q_p = q_p
            self.k_p = k_p
            self.v_p = v_p
            self.idx_p = idx_p

        def __call__(self, x):
            if self.idx_p is not None:
                return self.q_p(x), self.k_p(x), self.v_p(x), self.idx_p(x)
            return self.q_p(x), self.k_p(x), self.v_p(x)

    attn.qkv_fused = _FakeFusedQKV(
        attn.q_proj, attn.k_proj, attn.v_proj, idx.index_qk_proj if include_idx else None
    )
    mx.eval(text.parameters())

    prog = q4ma.Qwen4MtpAdvanceProgram(rt)
    width = 4 * 128
    caches = _make_mtp_caches(text)
    _seed_caches(text, caches, 6, width=width)
    ref_caches = _clone_mtp_caches(caches)

    for rd in range(5):
        h_rows = (mx.random.normal((1, 3, width)) * 0.05).astype(mx.bfloat16)
        mx.eval(h_rows)
        toks = [10 + rd * 3, 11 + rd * 3, 12 + rd * 3]
        res = prog.advance(h_rows, toks, caches)
        assert res is not None and res.rows == 3
        _eager_mtp_update_cache(text, h_rows, toks, ref_caches)
        _assert_caches_bit_exact(caches, ref_caches)


def test_nonzero_slice_offset_and_compiled_only_fallback(monkeypatch):
    """Non-zero view offsets and MTPLX_QWEN4_MTP_ADVANCE_NATIVE=0 both stay 0-ULP exact."""

    rt, text = _build_small_runtime(seed=933, dtype=mx.bfloat16)
    prog = q4ma.Qwen4MtpAdvanceProgram(rt)
    width = 4 * 128
    caches = _make_mtp_caches(text)
    _seed_caches(text, caches, 5, width=width)
    ref_caches = _clone_mtp_caches(caches)

    # Non-zero byte offset slice verify_hidden[:, 1:4, :] across native sealing
    for rd in range(7):
        big = (mx.random.normal((1, 6, width)) * 0.05).astype(mx.bfloat16)
        mx.eval(big)
        h_slice = big[:, 1:4, :]
        toks = [30 + rd * 3, 31 + rd * 3, 32 + rd * 3]
        res = prog.advance(h_slice, toks, caches)
        assert res is not None and res.rows == 3
        _eager_mtp_update_cache(text, h_slice, toks, ref_caches)
        _assert_caches_bit_exact(caches, ref_caches)

    # Compiled-only fallback when NATIVE_SWITCH=0
    monkeypatch.setenv(q4ma.NATIVE_SWITCH, "0")
    q4ma.reset_report()
    h2 = (mx.random.normal((1, 2, width)) * 0.05).astype(mx.bfloat16)
    mx.eval(h2)
    res2 = prog.advance(h2, [71, 72], caches)
    assert res2 is not None and res2.native_used is False
    _eager_mtp_update_cache(text, h2, [71, 72], ref_caches)
    _assert_caches_bit_exact(caches, ref_caches)
    rep = q4ma.report()
    assert rep["compiled_advances"] == 1 and rep["native_advances"] == 0

