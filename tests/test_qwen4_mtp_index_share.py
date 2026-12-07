"""Tests for Qwen4 MTP QSA index sharing (MTPLX_QWEN4_MTP_INDEX_SHARE) and dual-width KV gather routing."""

from __future__ import annotations

import inspect
from dataclasses import asdict
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.attention_context import attention_phase
from mtplx.models import qwen4_exp
from mtplx.models.qwen4_exp import (
    Model,
    ModelArgs,
    QSACache,
    QSAIndexer,
    Qwen4ExpMTP,
    TextArgs,
    TextModel,
    _qsa_rows_gather_kv_route,
    _qsa_stock_rows_gather_kv,
)
from mtplx.profiles import MODEL_RUNTIME_ENV_OVERRIDE_KEYS
from mtplx.runtime import MTPLXRuntime
from mtplx.runtime_options import qwen4_mtp_index_share_enabled


def _tiny_qsa_text_args(*, dtype=mx.bfloat16) -> TextArgs:
    """Small Qwen4 TextArgs with production QSA block geometry (ratio=4, topk=512, head_dim=256)."""

    return TextArgs(
        model_type="qwen4_moe",
        vocab_size=64,
        hidden_size=256,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=32,
        ple_layer_ids=[],
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=2048,
        indexer_compress_ratio=4,
    )


def _cast_module(module, dtype) -> None:
    from mlx.utils import tree_map

    module.update(
        tree_map(
            lambda p: (
                p.astype(dtype)
                if isinstance(p, mx.array) and p.dtype == mx.float32
                else p
            ),
            module.parameters(),
        )
    )
    mx.eval(module.parameters())


@pytest.fixture(scope="module")
def mtp_text_model() -> TextModel:
    mx.random.seed(17)
    args = _tiny_qsa_text_args()
    text_model = TextModel(args)
    text_model.mtp = Qwen4ExpMTP(args)
    _cast_module(text_model, mx.bfloat16)
    text_model.eval()
    return text_model


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in (
        "MTPLX_QWEN4_MTP_INDEX_SHARE",
        "MTPLX_QSA_FLASH",
        "MTPLX_QSA_GATHER",
        "MTPLX_QSA_GATHER_DECODE",
        "MTPLX_FUSED_QSA_INDEXER",
        "MTPLX_COMPILED_QSA_INDEXER",
        "MTPLX_QWEN4_MTP_HISTORY_CACHE_ONLY",
    ):
        monkeypatch.delenv(key, raising=False)


def _prefill_mtp_cache(
    text_model: TextModel,
    length: int,
    *,
    seed: int = 101,
    dtype=mx.bfloat16,
) -> list[QSACache]:
    width = text_model.args.hidden_size * text_model.args.hc_count
    cache = text_model.make_mtp_cache()
    mx.random.seed(seed)
    chunk = 512
    remaining = length
    while remaining > 0:
        rows = min(chunk, remaining)
        widened = (mx.random.normal((1, rows, width)) * 0.2).astype(dtype)
        tok_ids = (
            mx.arange(rows, dtype=mx.int32).reshape(1, rows)
            % text_model.args.vocab_size
        )
        with attention_phase("prefill"):
            out = text_model.mtp_update_cache(widened, tok_ids, mtp_cache=cache)
        mx.eval(out)
        remaining -= rows
    assert int(cache[0].offset) == length
    return cache


def _draft_inputs(
    text_model: TextModel, steps: int = 3, *, seed: int = 202, dtype=mx.bfloat16
):
    width = text_model.args.hidden_size * text_model.args.hc_count
    mx.random.seed(seed)
    h0 = (mx.random.normal((1, 1, width)) * 0.2).astype(dtype)
    toks = [
        mx.array([[(seed + i) % text_model.args.vocab_size]], dtype=mx.int32)
        for i in range(steps)
    ]
    mx.eval(h0, *toks)
    return h0, toks


def _run_draft_steps(
    text_model: TextModel,
    cache: list[QSACache],
    h0: mx.array,
    toks: list[mx.array],
    depths: list[int | None] | None = None,
) -> tuple[list[mx.array], list[mx.array]]:
    if depths is None:
        depths = list(range(1, len(toks) + 1))
    h = h0
    logits_list: list[mx.array] = []
    hidden_list: list[mx.array] = []
    for tok, depth in zip(toks, depths):
        logits, h = text_model.mtp_forward(
            h,
            tok,
            mtp_cache=cache,
            return_hidden=True,
            mtp_depth=depth,
        )
        mx.eval(logits, h)
        logits_list.append(logits)
        hidden_list.append(h)
    return logits_list, hidden_list


def _cache_snapshot(
    cache: list[QSACache],
) -> tuple[int, int, np.ndarray, np.ndarray | None]:
    entry = cache[0]
    offset = int(entry.offset)
    pooled_len = int(entry.pooled_len)
    raw = entry.raw_keys[:, :offset, :]
    pooled = (
        None
        if entry.pooled is None or pooled_len == 0
        else entry.pooled[:, :pooled_len, :]
    )
    if pooled is None:
        mx.eval(raw)
        return offset, pooled_len, np.array(raw.astype(mx.float32)), None
    mx.eval(raw, pooled)
    return (
        offset,
        pooled_len,
        np.array(raw.astype(mx.float32)),
        np.array(pooled.astype(mx.float32)),
    )


def _install_score_counter(monkeypatch) -> dict[str, int]:
    counts = {"score_calls": 0}
    orig_eager = QSAIndexer._select_eager
    orig_fused = QSAIndexer._select_fused
    orig_compiled = QSAIndexer._call_rows_compiled

    def _wrap_eager(self, *args, **kwargs):
        counts["score_calls"] += 1
        return orig_eager(self, *args, **kwargs)

    def _wrap_fused(self, *args, **kwargs):
        counts["score_calls"] += 1
        return orig_fused(self, *args, **kwargs)

    def _wrap_compiled(self, *args, **kwargs):
        if kwargs.get("mode") != "update_only":
            counts["score_calls"] += 1
        return orig_compiled(self, *args, **kwargs)

    monkeypatch.setattr(QSAIndexer, "_select_eager", _wrap_eager)
    monkeypatch.setattr(QSAIndexer, "_select_fused", _wrap_fused)
    monkeypatch.setattr(QSAIndexer, "_call_rows_compiled", _wrap_compiled)
    return counts


def test_env_gate_and_profile_registration(monkeypatch):
    assert "MTPLX_QWEN4_MTP_INDEX_SHARE" in MODEL_RUNTIME_ENV_OVERRIDE_KEYS
    assert qwen4_mtp_index_share_enabled() is False

    monkeypatch.setenv("MTPLX_QWEN4_MTP_INDEX_SHARE", "1")
    assert qwen4_mtp_index_share_enabled() is True

    monkeypatch.setenv("MTPLX_QWEN4_MTP_INDEX_SHARE", "0")
    assert qwen4_mtp_index_share_enabled() is False


def test_runtime_draft_mtp_forwards_mtp_depth(monkeypatch):
    assert "mtp_depth" in inspect.signature(Model.mtp_forward).parameters
    assert "mtp_depth" in inspect.signature(TextModel.mtp_forward).parameters

    args = _tiny_qsa_text_args()
    model = Model(ModelArgs(text_config=asdict(args)))
    model.language_model.mtp = Qwen4ExpMTP(args)
    _cast_module(model.language_model, mx.bfloat16)

    seen_depths: list[int | None] = []
    orig_fuse_and_run = Qwen4ExpMTP.fuse_and_run

    def _spy_fuse_and_run(self, widened, tok_emb, cache, mtp_depth=None):
        seen_depths.append(mtp_depth)
        return orig_fuse_and_run(self, widened, tok_emb, cache, mtp_depth=mtp_depth)

    monkeypatch.setattr(Qwen4ExpMTP, "fuse_and_run", _spy_fuse_and_run)

    runtime = MTPLXRuntime.__new__(MTPLXRuntime)
    runtime.model = model
    runtime.mtp_enabled = True
    runtime.contract = SimpleNamespace(hidden_variant="default", concat_order="default")
    runtime.diagnostic_counters = {}

    cache = model.make_mtp_cache()
    h0, toks = _draft_inputs(model.language_model, steps=3, seed=55)
    h = h0
    for depth, tok in enumerate(toks, start=1):
        logits, h = runtime.draft_mtp(
            h,
            tok,
            mtp_cache=cache,
            return_hidden=True,
            mtp_depth=depth,
        )
        mx.eval(logits, h)

    assert seen_depths == [1, 2, 3]


def test_below_sparse_threshold_noop_matches_baseline(mtp_text_model, monkeypatch):
    # T0 = 2044 -> draft steps run at T = 2045, 2046, 2047 (all < 2052).
    h0, toks = _draft_inputs(mtp_text_model, steps=3, seed=303)

    monkeypatch.setenv("MTPLX_QWEN4_MTP_INDEX_SHARE", "0")
    base_cache = _prefill_mtp_cache(mtp_text_model, 2044, seed=404)
    base_logits, base_hidden = _run_draft_steps(mtp_text_model, base_cache, h0, toks)

    monkeypatch.setenv("MTPLX_QWEN4_MTP_INDEX_SHARE", "1")
    share_cache = _prefill_mtp_cache(mtp_text_model, 2044, seed=404)
    counts = _install_score_counter(monkeypatch)
    share_logits, share_hidden = _run_draft_steps(mtp_text_model, share_cache, h0, toks)

    assert counts["score_calls"] == 0
    assert share_cache[0]._mtp_shared_sel is None
    for got, want in zip(share_logits, base_logits):
        assert bool(mx.array_equal(got, want).item())
    for got, want in zip(share_hidden, base_hidden):
        assert bool(mx.array_equal(got, want).item())

    base_snap = _cache_snapshot(base_cache)
    share_snap = _cache_snapshot(share_cache)
    assert share_snap[0] == base_snap[0] == 2047
    assert share_snap[1] == base_snap[1] == 511
    assert np.array_equal(share_snap[2], base_snap[2])
    assert np.array_equal(share_snap[3], base_snap[3])


@pytest.mark.parametrize("decode_format", ["flash", "decode_gather", "dense_mask"])
def test_above_threshold_crosses_ratio_boundary(
    mtp_text_model, monkeypatch, decode_format
):
    if decode_format == "flash" and mx.default_device().type != mx.DeviceType.gpu:
        pytest.skip("flash-skip Metal kernel requires GPU")

    monkeypatch.setenv("MTPLX_QSA_FLASH", "1" if decode_format == "flash" else "0")
    monkeypatch.setenv(
        "MTPLX_QSA_GATHER_DECODE",
        "1" if decode_format == "decode_gather" else "0",
    )
    monkeypatch.setenv("MTPLX_FUSED_QSA_INDEXER", "0")
    monkeypatch.setenv("MTPLX_COMPILED_QSA_INDEXER", "0")

    # T0 = 2054 -> steps run at T = 2055 (pos 2054), T = 2056 (pos 2055,
    # crosses ratio=4 boundary), T = 2057 (pos 2056).
    h0, toks = _draft_inputs(mtp_text_model, steps=3, seed=505)

    monkeypatch.setenv("MTPLX_QWEN4_MTP_INDEX_SHARE", "0")
    base_cache = _prefill_mtp_cache(mtp_text_model, 2054, seed=606)
    base_logits, base_hidden = _run_draft_steps(mtp_text_model, base_cache, h0, toks)

    monkeypatch.setenv("MTPLX_QWEN4_MTP_INDEX_SHARE", "1")
    share_cache = _prefill_mtp_cache(mtp_text_model, 2054, seed=606)
    counts = _install_score_counter(monkeypatch)

    seen_selections: list[object] = []
    orig_call_rows = QSAIndexer._call_rows

    def _spy_call_rows(self, *args, **kwargs):
        sel = orig_call_rows(self, *args, **kwargs)
        seen_selections.append(sel)
        return sel

    monkeypatch.setattr(QSAIndexer, "_call_rows", _spy_call_rows)

    share_logits, share_hidden = _run_draft_steps(mtp_text_model, share_cache, h0, toks)

    # Step 1 scores once; steps 2 and 3 reuse the recorded block selection.
    assert counts["score_calls"] == 1
    assert len(seen_selections) == 3

    # Step 1 must match baseline bit-for-bit.
    assert bool(mx.array_equal(share_logits[0], base_logits[0]).item())
    assert bool(mx.array_equal(share_hidden[0], base_hidden[0]).item())

    # Recorded state stays pinned to tail_start_0 = 2052 while tracking pos_start.
    shared = share_cache[0]._mtp_shared_sel
    assert shared is not None
    blk_idx, tail_start_0, last_pos = shared
    mx.eval(blk_idx)
    blk_list = blk_idx.tolist()
    assert tail_start_0 == 2052
    assert last_pos == 2056
    assert len(blk_list) == 512
    assert blk_list == sorted(blk_list)
    assert len(set(blk_list)) == 512
    assert max(blk_list) < tail_start_0 // 4  # strictly disjoint from [2052, T)

    expected_block_tokens = [b * 4 + j for b in blk_list for j in range(4)]

    for step_idx, (sel, expected_t) in enumerate(
        zip(seen_selections, (2055, 2056, 2057))
    ):
        expected_tail = list(range(2052, expected_t))
        if decode_format == "flash":
            assert isinstance(sel, tuple) and sel[0] == "flash"
            _, step_blks, step_tail_start = sel
            mx.eval(step_blks)
            assert step_blks.tolist() == blk_list
            assert step_tail_start == 2052
            assert max(step_blks.tolist()) * 4 + 3 < step_tail_start
            # Newly drafted tokens up to expected_t - 1 lie inside [2052, expected_t).
            for drafted_pos in range(2054, expected_t):
                assert step_tail_start <= drafted_pos < expected_t
        elif decode_format == "decode_gather":
            assert isinstance(sel, mx.array) and sel.ndim == 1
            mx.eval(sel)
            tok_list = sel.tolist()
            assert tok_list == expected_block_tokens + expected_tail
            assert len(set(tok_list)) == len(tok_list)
            for drafted_pos in range(2054, expected_t):
                assert drafted_pos in tok_list
        else:
            assert isinstance(sel, mx.array) and sel.ndim == 4
            assert tuple(sel.shape) == (1, 1, 1, expected_t)
            mx.eval(sel)
            mask_row = sel.reshape(-1).tolist()
            visible = [idx for idx, on in enumerate(mask_row) if on]
            assert visible == expected_block_tokens + expected_tail
            for drafted_pos in range(2054, expected_t):
                assert mask_row[drafted_pos] is True

    # Cache lockstep: offset, raw_keys, pooled_len, and pooled match baseline.
    # Step 1 uses identical input; steps 2/3 receive different recursion h, so
    # verify lockstep directly by running both with identical per-step inputs.
    assert int(share_cache[0].offset) == int(base_cache[0].offset) == 2057
    assert int(share_cache[0].pooled_len) == int(base_cache[0].pooled_len) == 514


def test_cache_lockstep_raw_and_pooled_identical_to_baseline(
    mtp_text_model, monkeypatch
):
    """Under identical step hidden inputs, raw_keys, pooled_len, and pooled match baseline bit-for-bit."""

    monkeypatch.setenv("MTPLX_QSA_FLASH", "0")
    monkeypatch.setenv("MTPLX_QSA_GATHER_DECODE", "0")
    monkeypatch.setenv("MTPLX_FUSED_QSA_INDEXER", "0")
    monkeypatch.setenv("MTPLX_COMPILED_QSA_INDEXER", "0")

    width = mtp_text_model.args.hidden_size * mtp_text_model.args.hc_count
    mx.random.seed(707)
    step_hiddens = [
        (mx.random.normal((1, 1, width)) * 0.2).astype(mx.bfloat16) for _ in range(3)
    ]
    step_toks = [mx.array([[i + 1]], dtype=mx.int32) for i in range(3)]
    mx.eval(*step_hiddens, *step_toks)

    def _run_fixed_inputs(share_enabled: bool) -> list[QSACache]:
        monkeypatch.setenv("MTPLX_QWEN4_MTP_INDEX_SHARE", "1" if share_enabled else "0")
        cache = _prefill_mtp_cache(mtp_text_model, 2054, seed=808)
        for depth, (h_in, tok) in enumerate(zip(step_hiddens, step_toks), start=1):
            out, _ = mtp_text_model.mtp_forward(
                h_in,
                tok,
                mtp_cache=cache,
                return_hidden=True,
                mtp_depth=depth,
            )
            mx.eval(out)
        return cache

    base_cache = _run_fixed_inputs(False)
    share_cache = _run_fixed_inputs(True)

    base_offset, base_plen, base_raw, base_pooled = _cache_snapshot(base_cache)
    share_offset, share_plen, share_raw, share_pooled = _cache_snapshot(share_cache)
    assert share_offset == base_offset == 2057
    assert share_plen == base_plen == 514
    assert np.array_equal(share_raw, base_raw)
    assert base_pooled is not None and share_pooled is not None
    assert np.array_equal(share_pooled, base_pooled)


def test_cross_format_parity_on_reused_steps(mtp_text_model, monkeypatch):
    if mx.default_device().type != mx.DeviceType.gpu:
        pytest.skip("flash-skip Metal kernel requires GPU")

    monkeypatch.setenv("MTPLX_QWEN4_MTP_INDEX_SHARE", "1")
    monkeypatch.setenv("MTPLX_FUSED_QSA_INDEXER", "0")
    monkeypatch.setenv("MTPLX_COMPILED_QSA_INDEXER", "0")
    h0, toks = _draft_inputs(mtp_text_model, steps=3, seed=909)

    outputs: dict[str, list[mx.array]] = {}
    for fmt in ("dense_mask", "decode_gather", "flash"):
        monkeypatch.setenv("MTPLX_QSA_FLASH", "1" if fmt == "flash" else "0")
        monkeypatch.setenv(
            "MTPLX_QSA_GATHER_DECODE", "1" if fmt == "decode_gather" else "0"
        )
        cache = _prefill_mtp_cache(mtp_text_model, 2054, seed=1001)
        logits, _ = _run_draft_steps(mtp_text_model, cache, h0, toks)
        outputs[fmt] = logits

    for fmt in ("decode_gather", "flash"):
        for step_idx in range(3):
            ref = outputs["dense_mask"][step_idx].astype(mx.float32)
            got = outputs[fmt][step_idx].astype(mx.float32)
            scale = mx.abs(ref).max().item() + 1e-6
            rel_err = (mx.abs(got - ref) / scale).max().item()
            assert rel_err < 2e-2, f"{fmt} step {step_idx} rel_err={rel_err}"


def test_step0_below_threshold_step1_seeds_step2(mtp_text_model, monkeypatch):
    monkeypatch.setenv("MTPLX_QWEN4_MTP_INDEX_SHARE", "1")
    monkeypatch.setenv("MTPLX_QSA_FLASH", "0")
    monkeypatch.setenv("MTPLX_QSA_GATHER_DECODE", "0")
    monkeypatch.setenv("MTPLX_FUSED_QSA_INDEXER", "0")
    monkeypatch.setenv("MTPLX_COMPILED_QSA_INDEXER", "0")

    # T0 = 2050 -> step 1 runs at T=2051 (last_nb=512 <= 512, dense),
    # step 2 runs at T=2052 (last_nb=513 > 512, records), step 3 runs at T=2053 (reuses).
    cache = _prefill_mtp_cache(mtp_text_model, 2050, seed=1101)
    h0, toks = _draft_inputs(mtp_text_model, steps=3, seed=1102)
    counts = _install_score_counter(monkeypatch)

    _, h1 = mtp_text_model.mtp_forward(
        h0, toks[0], mtp_cache=cache, return_hidden=True, mtp_depth=1
    )
    mx.eval(h1)
    assert counts["score_calls"] == 0
    assert cache[0]._mtp_shared_sel is None

    _, h2 = mtp_text_model.mtp_forward(
        h1, toks[1], mtp_cache=cache, return_hidden=True, mtp_depth=2
    )
    mx.eval(h2)
    assert counts["score_calls"] == 1
    assert cache[0]._mtp_shared_sel is not None
    assert cache[0]._mtp_shared_sel[1] == 2052
    assert cache[0]._mtp_shared_sel[2] == 2051

    _, h3 = mtp_text_model.mtp_forward(
        h2, toks[2], mtp_cache=cache, return_hidden=True, mtp_depth=3
    )
    mx.eval(h3)
    assert counts["score_calls"] == 1
    assert cache[0]._mtp_shared_sel[1] == 2052
    assert cache[0]._mtp_shared_sel[2] == 2052


@pytest.mark.parametrize("use_flash", [False, True])
def test_fused_indexer_records_and_reuses(mtp_text_model, monkeypatch, use_flash):
    if mx.default_device().type != mx.DeviceType.gpu:
        pytest.skip("fused QSA indexer requires GPU")

    monkeypatch.setenv("MTPLX_QWEN4_MTP_INDEX_SHARE", "1")
    monkeypatch.setenv("MTPLX_FUSED_QSA_INDEXER", "1")
    monkeypatch.setenv("MTPLX_COMPILED_QSA_INDEXER", "0")
    monkeypatch.setenv("MTPLX_QSA_FLASH", "1" if use_flash else "0")
    monkeypatch.setenv("MTPLX_QSA_GATHER_DECODE", "0")

    cache = _prefill_mtp_cache(mtp_text_model, 2054, seed=1201)
    h0, toks = _draft_inputs(mtp_text_model, steps=3, seed=1202)
    counts = _install_score_counter(monkeypatch)

    _run_draft_steps(mtp_text_model, cache, h0, toks)
    assert counts["score_calls"] == 1
    assert cache[0]._mtp_shared_sel is not None
    assert cache[0]._mtp_shared_sel[1] == 2052
    assert cache[0]._mtp_shared_sel[2] == 2056


@pytest.mark.parametrize("use_flash", [False, True])
def test_compiled_indexer_records_and_reuses(mtp_text_model, monkeypatch, use_flash):
    if mx.default_device().type != mx.DeviceType.gpu:
        pytest.skip("compiled QSA indexer requires GPU")

    monkeypatch.setenv("MTPLX_QWEN4_MTP_INDEX_SHARE", "1")
    monkeypatch.setenv("MTPLX_FUSED_QSA_INDEXER", "1")
    monkeypatch.setenv("MTPLX_COMPILED_QSA_INDEXER", "1")
    monkeypatch.setenv("MTPLX_QSA_FLASH", "1" if use_flash else "0")
    monkeypatch.setenv("MTPLX_QSA_GATHER_DECODE", "0")

    cache = _prefill_mtp_cache(mtp_text_model, 2054, seed=1251)
    h0, toks = _draft_inputs(mtp_text_model, steps=3, seed=1252)
    counts = _install_score_counter(monkeypatch)

    _run_draft_steps(mtp_text_model, cache, h0, toks)
    assert counts["score_calls"] == 1
    assert cache[0]._mtp_shared_sel is not None
    assert cache[0]._mtp_shared_sel[1] == 2052
    assert cache[0]._mtp_shared_sel[2] == 2056


def test_invalidation_on_trim_history_state_and_next_round(mtp_text_model, monkeypatch):
    monkeypatch.setenv("MTPLX_QWEN4_MTP_INDEX_SHARE", "1")
    monkeypatch.setenv("MTPLX_QSA_FLASH", "0")
    monkeypatch.setenv("MTPLX_QSA_GATHER_DECODE", "0")
    monkeypatch.setenv("MTPLX_FUSED_QSA_INDEXER", "0")
    monkeypatch.setenv("MTPLX_COMPILED_QSA_INDEXER", "0")

    cache = _prefill_mtp_cache(mtp_text_model, 2054, seed=1301)
    h0, toks = _draft_inputs(mtp_text_model, steps=4, seed=1302)
    counts = _install_score_counter(monkeypatch)

    # Round 1: depth 1 records, depth 2 reuses.
    _, h1 = mtp_text_model.mtp_forward(
        h0, toks[0], mtp_cache=cache, return_hidden=True, mtp_depth=1
    )
    _, h2 = mtp_text_model.mtp_forward(
        h1, toks[1], mtp_cache=cache, return_hidden=True, mtp_depth=2
    )
    mx.eval(h1, h2)
    assert counts["score_calls"] == 1
    assert cache[0]._mtp_shared_sel is not None

    # 1. cache.trim() clears _mtp_shared_sel; a subsequent depth 2 must re-score.
    cache[0].trim(2)
    assert cache[0]._mtp_shared_sel is None
    _, h_after_trim = mtp_text_model.mtp_forward(
        h0, toks[0], mtp_cache=cache, return_hidden=True, mtp_depth=2
    )
    mx.eval(h_after_trim)
    assert counts["score_calls"] == 2
    assert cache[0]._mtp_shared_sel is not None

    # 2. fuse_and_run_history() clears _mtp_shared_sel.
    with attention_phase("prefill"):
        hist = mtp_text_model.mtp_update_cache(h0, toks[1], mtp_cache=cache)
    mx.eval(hist)
    assert cache[0]._mtp_shared_sel is None

    # 3. Next round mtp_depth=1 clears prior state and runs indexer fresh.
    _, h_r2 = mtp_text_model.mtp_forward(
        h0, toks[2], mtp_cache=cache, return_hidden=True, mtp_depth=1
    )
    mx.eval(h_r2)
    assert counts["score_calls"] == 3
    assert cache[0]._mtp_shared_sel is not None
    prev_sel = cache[0]._mtp_shared_sel

    _, h_r3 = mtp_text_model.mtp_forward(
        h_r2, toks[3], mtp_cache=cache, return_hidden=True, mtp_depth=1
    )
    mx.eval(h_r3)
    assert counts["score_calls"] == 4
    assert cache[0]._mtp_shared_sel is not None
    assert cache[0]._mtp_shared_sel[2] == prev_sel[2] + 1

    # 4. QSACache.state.setter clears _mtp_shared_sel.
    saved_state = cache[0].state
    cache[0].state = saved_state
    assert cache[0]._mtp_shared_sel is None

    # 5. mtp_depth=None clears _mtp_shared_sel and does not record.
    _, _ = mtp_text_model.mtp_forward(
        h0, toks[0], mtp_cache=cache, return_hidden=True, mtp_depth=1
    )
    assert cache[0]._mtp_shared_sel is not None
    _, _ = mtp_text_model.mtp_forward(
        h0, toks[1], mtp_cache=cache, return_hidden=True, mtp_depth=None
    )
    assert cache[0]._mtp_shared_sel is None
    assert qwen4_exp._QSA_MTP_INDEX_SHARE_MODE.get() is None


def test_qsa_rows_gather_kv_route_dual_width():
    fn3 = object()
    fn4 = object()
    cache = SimpleNamespace(
        rows_gather_kv_by_rows={3: fn3, 4: fn4},
        rows_gather_kv_m4=fn4,
    )

    assert _qsa_rows_gather_kv_route(cache, 3) is fn3
    assert _qsa_rows_gather_kv_route(cache, 4) is fn4
    for rows in (1, 2, 5):
        assert _qsa_rows_gather_kv_route(cache, rows) is _qsa_stock_rows_gather_kv

    legacy_cache = SimpleNamespace(rows_gather_kv_m4=fn4)
    assert _qsa_rows_gather_kv_route(legacy_cache, 4) is fn4
    for rows in (1, 2, 3, 5):
        assert (
            _qsa_rows_gather_kv_route(legacy_cache, rows) is _qsa_stock_rows_gather_kv
        )

    empty_cache = SimpleNamespace(rows_gather_kv_by_rows={}, rows_gather_kv_m4=None)
    for rows in (1, 2, 3, 4, 5):
        assert _qsa_rows_gather_kv_route(empty_cache, rows) is _qsa_stock_rows_gather_kv
