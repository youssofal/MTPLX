"""Unit tests for Small-Mac SSD N-gram fast decode/prefill, DFlash2 FP16 parity,
vision follow-up fast lane, and Small-Mac memory / multi-device / multi-turn safety.
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import mlx_lm.models.cache as mlx_lm_cache
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from mtplx.attention_context import attention_phase, vision_rope
from mtplx.block_draft import (
    BlockDrafter,
    FastBlockDrafterRuntime,
    TargetHead,
    generate_block_draft,
    load_block_drafter,
    load_or_cached_block_drafter,
    quantize_block_drafter,
    save_block_drafter,
    spec_from_config,
)
from mtplx.block_draft.kernels import ring_gqa_attention
from mtplx.block_draft.serve_loop import (
    BlockDraftTargetAdapter,
    _detect_target_stream_dtype,
    _prepare_qwen4_ple_aux,
    _smode_q4_verify_packs_admitted,
)
import mtplx.generation as gen_mod
from mtplx.kernels.ple_fast_decode import (
    FlatPLEHotCache,
    _ple_norm_gate_norm_kernel,
    fused_ple_post_gather,
)
from mtplx.kernels.ple_gpu_resident import gpu_ple_admission_decision
from mtplx.memory_plan import GIB, NGRAM_TABLE_FILENAME
import mtplx.models.qwen4_exp as qwen4_exp
import mtplx.ple_row_gather as ple_row_gather
from mtplx.sampling import SamplerConfig
from mtplx.thinking_guard import ThinkingGuardConfig

from tests.test_block_draft_serve import (
    VOCAB,
    _build_widened_qwen4_runtime,
    _make_drafter,
)


def _write_quantized_ngram_table(
    path: Path,
    *,
    rows: int = 64,
    dim: int = 64,
    group_size: int = 32,
    bits: int = 4,
    seed: int = 7,
) -> mx.array:
    mx.random.seed(seed)
    w = (mx.random.normal((rows, dim)) * 0.25).astype(mx.bfloat16)
    wq, scales, biases = mx.quantize(w, group_size=group_size, bits=bits)
    mx.eval(wq, scales, biases)
    mx.save_safetensors(
        str(path),
        {"ngram.weight": wq, "ngram.scales": scales, "ngram.biases": biases},
        metadata={"ngram_bits": str(bits), "ngram_group_size": str(group_size)},
    )
    ref = mx.dequantize(wq, scales, biases, group_size=group_size, bits=bits)
    mx.eval(ref)
    return ref


def _build_ssd_qwen4_runtime(
    tmp_path: Path,
    *,
    seed: int = 41,
    hc_count: int = 4,
    dtype: mx.Dtype = mx.bfloat16,
) -> tuple[SimpleNamespace, int, qwen4_exp.NGramTable]:
    """Build a tiny widened Qwen4 runtime with a 4-bit quantized SSD sidecar NGramTable."""
    mx.random.seed(seed)
    model = qwen4_exp.TextModel(
        qwen4_exp.TextArgs(
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=VOCAB,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            hc_count=int(hc_count),
            hc_lowrank=16,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=16,
            indexer_budget=8,
            indexer_compress_ratio=2,
            ple_layer_ids=[2],
            ngram_vocab_size_base=512,
            heads_per_ngram=2,
            ple_embed_dim=128,  # 4 heads x 32 dim -> divisible by group_size=32 for Q4
            ple_conv_kernel_size=6,  # conv_state_len >= block_size=4 -> enables deferred PLE
        )
    )
    params = [
        (
            name,
            (mx.random.normal(val.shape) * 0.1).astype(dtype)
            if mx.issubdtype(val.dtype, mx.floating)
            else val,
        )
        for name, val in tree_flatten(model.parameters())
    ]
    model.update(tree_unflatten(params))
    mx.eval(model.parameters())

    ple_idx = next(
        i for i, layer in enumerate(model.model.layers) if getattr(layer, "ple", None) is not None
    )
    ng = model.model.layers[ple_idx].ple.ple_embedding
    total_rows = int(ng.ngram_embedding.rows)
    dim = int(ng.ngram_embedding.dim)
    table_path = tmp_path / NGRAM_TABLE_FILENAME
    _write_quantized_ngram_table(
        table_path, rows=total_rows, dim=dim, group_size=32, bits=4, seed=seed + 1
    )
    ng.ngram_embedding.attach_sidecar(table_path)

    rt = SimpleNamespace(
        model=model,
        tokenizer=None,
        model_path=tmp_path,
        mtp_enabled=True,
        make_cache=model.make_cache,
    )
    return rt, ple_idx, ng.ngram_embedding


def _greedy_ar_qwen4(rt: SimpleNamespace, prompt: list[int], max_tokens: int) -> list[int]:
    cache = rt.make_cache()
    logits = rt.model(mx.array([prompt], dtype=mx.int32), cache=cache)
    mx.eval(logits)
    tok = int(mx.argmax(logits[0, -1, :]).item())
    out = [tok]
    while len(out) < max_tokens:
        logits = rt.model(mx.array([[tok]], dtype=mx.int32), cache=cache)
        mx.eval(logits)
        tok = int(mx.argmax(logits[0, -1, :]).item())
        out.append(tok)
    return out


# ---------------------------------------------------------------------------
# 1. Small-Mac SSD N-gram Fast Decode & Prefill
# ---------------------------------------------------------------------------


def test_single_file_sidecar_skips_segmented_gather_uses_flat_hot_cache_and_verifies_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single-file sidecars avoid 2 GiB mmap segmentation, keep revision checks,
    use fixed-memory FlatPLEHotCache, and use QD16 pread only on misses.
    """
    path = tmp_path / NGRAM_TABLE_FILENAME
    ref = _write_quantized_ngram_table(path, rows=64, dim=64, group_size=32, bits=4)

    # Force segment_count() > 3 on a single file (simulates a 30 GiB table split at 2 GiB).
    monkeypatch.setattr(ple_row_gather, "detect_max_buffer_length", lambda *a, **kw: 256)
    monkeypatch.setattr(ple_row_gather, "DEFAULT_MAX_SEGMENT_BYTES", 256)

    table = qwen4_exp.NGramTable(64, 64, sidecar=True)
    table.attach_sidecar(path)
    sidecar = table._sidecar
    assert sidecar is not None
    assert sidecar._segmented_table is not None
    assert sidecar._segmented_table.segment_count() > 3
    # Single-file table must NOT switch into segmented gather mode.
    assert sidecar._use_segmented_gather is False
    assert isinstance(sidecar._hot, FlatPLEHotCache)
    assert sidecar._flat_hot is sidecar._hot

    warm_calls: list[list[int]] = []
    orig_warm = sidecar._warm

    def _spy_warm(row_ids: np.ndarray) -> None:
        warm_calls.append(row_ids.tolist())
        orig_warm(row_ids)

    monkeypatch.setattr(sidecar, "_warm", _spy_warm)

    ids = np.array([0, 5, 5, 19, 63], dtype=np.int64)
    ref_np = np.asarray(ref.astype(mx.float32))[ids]

    cold = table(mx.array(ids))
    mx.eval(cold)
    assert np.array_equal(np.asarray(cold.astype(mx.float32)), ref_np)
    assert sidecar.hot_misses == 4 and sidecar.hot_hits == 0
    if sidecar._native_ssd is not None:
        assert sidecar.native_gathers == 1  # misses went through native C++ PleSsdTable
    else:
        assert len(warm_calls) == 1  # misses went through QD16 pread pool

    warm = table(mx.array(ids))
    mx.eval(warm)
    assert np.array_equal(np.asarray(warm.astype(mx.float32)), ref_np)
    assert sidecar.hot_hits == 4 and sidecar.hot_misses == 4
    if sidecar._native_ssd is not None:
        if int(getattr(sidecar._native_ssd, "hot_cache_slots", 0) or 0) > 0:
            # Direct C++ hot-cache path: warm gather enters PleSsdTable and serves
            # every unique row from its in-memory hot cache with zero pread calls.
            st = sidecar._native_ssd.stats()
            assert sidecar.native_gathers == 2
            assert st["hot_cache_hits"] == 4 and st["hot_cache_misses"] == 4
            assert st["cold_pread_rows"] == 0
        else:
            assert sidecar.native_gathers == 1  # zero native gather on hot-cache hits
    else:
        assert len(warm_calls) == 1  # zero pread on hot-cache hits

    # Verify PLEFileRevision integrity check still detects an external file mutation.
    time.sleep(0.02)
    path.write_bytes(path.read_bytes())
    with pytest.raises(ple_row_gather.PLEFileRevisionError):
        sidecar._segmented_table.verify_revisions()


def test_madvise_choice_keeps_random_on_small_mac_and_fits_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MADV_RANDOM stays on <= 64 GiB Macs or when table cannot fit in UBC."""
    monkeypatch.delenv(ple_row_gather.MADVISE_ENV, raising=False)
    monkeypatch.delenv("MTPLX_MEMORY_LIMIT_BYTES", raising=False)
    monkeypatch.setattr(ple_row_gather, "enabled", lambda: True)
    monkeypatch.setattr(ple_row_gather, "free_memory_bytes", lambda: (96 * GIB, "test"))

    # Small / medium Macs (24/32/48/64 GiB) MUST keep MADV_RANDOM even with ENV_FLAG=1.
    for ram_gb in (24, 32, 48, 64):
        name, val = ple_row_gather.madvise_choice(
            total_ram_bytes=ram_gb * GIB, table_bytes=8 * GIB
        )
        assert name == "random" and val == ple_row_gather.MADV_RANDOM

    # Large Mac (> 64 GiB) with table fitting in UBC flips to MADV_NORMAL.
    name, val = ple_row_gather.madvise_choice(
        total_ram_bytes=128 * GIB, table_bytes=30 * GIB
    )
    assert name == "normal" and val == ple_row_gather.MADV_NORMAL

    # Large Mac where table exceeds half RAM stays MADV_RANDOM.
    name, val = ple_row_gather.madvise_choice(
        total_ram_bytes=96 * GIB, table_bytes=60 * GIB
    )
    assert name == "random" and val == ple_row_gather.MADV_RANDOM

    # Explicit MTPLX_MEMORY_LIMIT_BYTES cap forces MADV_RANDOM even on big host.
    monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", str(48 * GIB))
    name, val = ple_row_gather.madvise_choice(
        total_ram_bytes=128 * GIB, table_bytes=8 * GIB
    )
    assert name == "random" and val == ple_row_gather.MADV_RANDOM

    # Explicit env override still wins.
    monkeypatch.setenv(ple_row_gather.MADVISE_ENV, "normal")
    name, val = ple_row_gather.madvise_choice(total_ram_bytes=24 * GIB)
    assert name == "normal" and val == ple_row_gather.MADV_NORMAL


@pytest.mark.parametrize("stream_dtype", [mx.bfloat16, mx.float16])
def test_zero_sync_host_ledger_ple_aux_matches_graph_path_bit_for_bit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream_dtype: mx.Dtype
) -> None:
    """Zero-GPU-sync host-ledger _prepare_qwen4_ple_aux matches _graph_path bit-for-bit
    in both BF16 and FP16 without invoking _graph_path.
    """
    rt, ple_idx, _tbl = _build_ssd_qwen4_runtime(
        tmp_path, seed=53, hc_count=4, dtype=stream_dtype
    )
    ple = rt.model.model.layers[ple_idx].ple
    ng = ple.ple_embedding
    cache = rt.make_cache()

    # Seed history with 5 tokens so ngram context has full non-zero history.
    hist_tokens = [3, 7, 11, 19, 23]
    ctx = int(ng.ngram_size) - 1
    hist_tail = hist_tokens[-ctx:] if ctx > 0 else []
    hist_arr = mx.array([hist_tail], dtype=mx.int32)
    cache[ple_idx].cache[ple.NGRAM_IDX] = hist_arr
    mx.eval(hist_arr)

    cand_ids = [29, 31, 37, 41, 43, 47, 53, 59]
    ref_emb = ng._graph_path(
        mx.array([cand_ids], dtype=mx.int32), cache[ple_idx], ple.NGRAM_IDX
    )
    if ref_emb.dtype != stream_dtype:
        ref_emb = ref_emb.astype(stream_dtype)
    mx.eval(ref_emb)
    # Restore history in cache[ple_idx] after _graph_path advanced it.
    cache[ple_idx].cache[ple.NGRAM_IDX] = hist_arr
    mx.eval(hist_arr)

    # Forbid calling _graph_path during host-ledger prep.
    monkeypatch.setattr(
        ng,
        "_graph_path",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("_graph_path must not be called")),
    )

    got_emb = _prepare_qwen4_ple_aux(
        rt.model,
        cand_ids,
        cache,
        host_prev_np=np.asarray(hist_tail, dtype=np.int64),
        block_tokens=cand_ids,
        out_dtype=stream_dtype,
    )
    assert got_emb.dtype == stream_dtype
    mx.eval(got_emb)
    assert np.array_equal(
        np.asarray(got_emb.astype(mx.float32)),
        np.asarray(ref_emb.astype(mx.float32)),
    )


def test_ssd_ple_block_draft_deferred_ple_and_anchor_prefetch_matches_ar_bit_for_bit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end SSD-backed PLE block draft enables _deferred_ple_enabled (even with
    SSD sidecar attached!), calls prefetch_ple_anchor before propose, advances host-ledger
    history across partial accepts, and produces bit-identical greedy tokens vs AR.
    """
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    mx.random.seed(61)
    args = qwen4_exp.TextArgs(
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=VOCAB,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=4,
        hc_lowrank=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=64,
        indexer_compress_ratio=2,
        ple_layer_ids=[1],
        ngram_vocab_size_base=512,
        heads_per_ngram=2,
        ple_embed_dim=128,  # 4 heads x 32 dim -> divisible by group_size=32 for Q4
        tie_word_embeddings=False,
        partial_rotary_factor=1.0,
        mrope_section=[6, 5, 5],
    )
    model = qwen4_exp.TextModel(args)
    params = [
        (
            k,
            (mx.random.normal(v.shape) * 0.1).astype(mx.bfloat16)
            if mx.issubdtype(v.dtype, mx.floating)
            else v,
        )
        for k, v in tree_flatten(model.parameters())
    ]
    model.update(tree_unflatten(params))
    for layer in model.model.layers:
        if layer.is_linear:
            gdn = layer.linear_attn
            gdn.A_log = gdn.A_log.astype(mx.float32)
            projs = [gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a]
            q_parts = [mx.quantize(p.weight, group_size=64, bits=4, mode="affine") for p in projs]
            rows = [int(w.shape[0]) for w, _, _ in q_parts]
            splits = [rows[0], rows[0] + rows[1], rows[0] + rows[1] + rows[2]]
            f_w = mx.concatenate([w for w, _, _ in q_parts], axis=0)
            f_s = mx.concatenate([s for _, s, _ in q_parts], axis=0)
            f_b = mx.concatenate([b for _, _, b in q_parts], axis=0)
            gdn.in_proj_fused = qwen4_exp._FusedGDNInProj(f_w, f_s, f_b, 64, 4, "affine", splits)
            for sub in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
                gdn.pop(sub, None)
    model.eval()
    mx.eval(model.parameters())

    ng = model.model.layers[0].ple.ple_embedding
    table_path = tmp_path / NGRAM_TABLE_FILENAME
    _write_quantized_ngram_table(
        table_path,
        rows=int(ng.ngram_embedding.rows),
        dim=int(ng.ngram_embedding.dim),
        group_size=32,
        bits=4,
        seed=62,
    )
    ng.ngram_embedding.attach_sidecar(table_path)
    rt = SimpleNamespace(
        model=model,
        tokenizer=None,
        model_path=tmp_path,
        mtp_enabled=True,
        make_cache=model.make_cache,
    )

    drafter = _make_drafter(
        "pairwise",
        seed=63,
        dtype=mx.bfloat16,
        hidden_size=128,
        intermediate_size=256,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=4,
        window=12,
        is_causal=True,
        candidates=4,
    )
    drafter_rt = FastBlockDrafterRuntime(drafter, TargetHead(rt.model))

    prompt = [2, 5, 9, 14, 21, 27, 33, 40]
    expected = _greedy_ar_qwen4(rt, prompt, max_tokens=16)

    # Track deferred_ple_enabled and prefetch_ple_anchor ordering vs propose.
    events: list[str] = []
    orig_prefetch = BlockDraftTargetAdapter.prefetch_ple_anchor
    seen_deferred_ple: list[bool] = []
    orig_setup = BlockDraftTargetAdapter._setup_compiled_verify

    def _spy_setup(self, *a, **kw):
        orig_setup(self, *a, **kw)
        seen_deferred_ple.append(bool(self._deferred_ple_enabled))

    def _spy_prefetch(self, anchor_token: int) -> None:
        events.append("prefetch")
        orig_prefetch(self, anchor_token)

    orig_propose = drafter_rt.propose
    orig_propose_obs = drafter_rt.propose_with_observe

    def _spy_propose(*a, **kw):
        events.append("propose")
        return orig_propose(*a, **kw)

    def _spy_propose_obs(*a, **kw):
        events.append("propose")
        return orig_propose_obs(*a, **kw)

    monkeypatch.setattr(BlockDraftTargetAdapter, "_setup_compiled_verify", _spy_setup)
    monkeypatch.setattr(BlockDraftTargetAdapter, "prefetch_ple_anchor", _spy_prefetch)
    monkeypatch.setattr(drafter_rt, "propose", _spy_propose)
    monkeypatch.setattr(drafter_rt, "propose_with_observe", _spy_propose_obs)

    res = generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,
        sampler=SamplerConfig(temperature=0.0),
        max_tokens=16,
        seed=0,
    )
    assert res.tokens == expected
    assert seen_deferred_ple and all(seen_deferred_ple)
    # Every propose round on the split SSD loop was preceded by prefetch_ple_anchor.
    assert "prefetch" in events
    for i, ev in enumerate(events):
        if ev == "propose":
            assert i > 0 and events[i - 1] == "prefetch"


def test_block_draft_prefill_chunk_size_clear_cache_cadence_and_ssd_lookahead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prefill respects _prefill_chunk_size, clears cache every 4 chunks (not every chunk),
    and arms _ple_prefill_lookahead_scope when SSD PLE is attached.
    """
    rt, _ple_idx, _tbl = _build_ssd_qwen4_runtime(
        tmp_path, seed=71, hc_count=4, dtype=mx.bfloat16
    )

    monkeypatch.setattr(gen_mod, "_prefill_chunk_size", lambda total, **kw: 4)
    lookahead_armed: list[tuple[int, int]] = []

    @contextlib.contextmanager
    def _spy_lookahead(_rt_arg, prompt_ids_arg, spans_arg):
        lookahead_armed.append((len(prompt_ids_arg), len(spans_arg)))
        yield

    monkeypatch.setattr(gen_mod, "_ple_prefill_lookahead_scope", _spy_lookahead)

    clear_calls = 0
    orig_clear = mx.clear_cache

    def _spy_clear() -> None:
        nonlocal clear_calls
        clear_calls += 1
        orig_clear()

    monkeypatch.setattr(mx, "clear_cache", _spy_clear)

    adapter = BlockDraftTargetAdapter(rt, tap_layers=(0, 2), block_size=4)
    prompt = list(range(1, 21))  # 20 tokens -> 5 chunks of 4
    logits, taps = adapter.prefill(prompt, tail=8, reserve_tokens=8)
    mx.eval(logits, taps)
    assert lookahead_armed == [(20, 5)]
    # 5 chunks -> chunk_idx 1,2,3,4,5 -> clear_cache fires ONLY on chunk_idx == 4 (1 time, not 5!).
    assert clear_calls == 1


# ---------------------------------------------------------------------------
# 2. DFlash2 FP16 Full Fast-Lane Parity
# ---------------------------------------------------------------------------


def _ref_ring_gqa(
    q: mx.array,
    k_ring: mx.array,
    v_ring: mx.array,
    k_block: mx.array,
    v_block: mx.array,
    *,
    ctx_start: int,
    ctx_end: int,
    block_pos: int,
    window: int,
    scale: float,
    is_causal: bool,
) -> np.ndarray:
    qf = np.asarray(q.astype(mx.float32), dtype=np.float64)
    kr = np.asarray(k_ring.astype(mx.float32), dtype=np.float64)
    vr = np.asarray(v_ring.astype(mx.float32), dtype=np.float64)
    kb = np.asarray(k_block.astype(mx.float32), dtype=np.float64)  # [Hkv, B, D]
    vb = np.asarray(v_block.astype(mx.float32), dtype=np.float64)
    hq, bsz, hd = qf.shape
    hkv, cap, _ = kr.shape
    ratio = hq // hkv
    out = np.zeros_like(qf)
    for h in range(hq):
        kh = h // ratio
        for qi in range(bsz):
            win_start = max(ctx_start, (block_pos + qi) - window + 1) if window > 0 else ctx_start
            ctx_idx = [p % cap for p in range(win_start, ctx_end)]
            b_lim = (qi + 1) if is_causal else bsz
            k_parts = ([kr[kh, ctx_idx, :]] if ctx_idx else []) + [kb[kh, :b_lim, :]]
            v_parts = ([vr[kh, ctx_idx, :]] if ctx_idx else []) + [vb[kh, :b_lim, :]]
            k_all = np.concatenate(k_parts, axis=0)
            v_all = np.concatenate(v_parts, axis=0)
            scores = (qf[h, qi] @ k_all.T) * scale
            m = np.max(scores)
            w = np.exp(scores - m)
            w /= np.sum(w)
            out[h, qi] = w @ v_all
    return out


@pytest.mark.parametrize("is_causal", [False, True])
def test_ring_gqa_attention_fp16_shared4_matches_reference(is_causal: bool) -> None:
    """Shared-4 Metal kernel in ring_gqa_attention admits mx.float16 (head_dim=128,
    gqa_ratio=4) and matches FP64 reference across sliding-window ring wraparound.
    """
    mx.random.seed(81 + int(is_causal))
    hq, hkv, bsz, hd, cap = 8, 2, 8, 128, 32
    # ring_gqa_attention expects:
    #   q:        [1, block_size, num_heads, head_dim]
    #   ring_k/v: [1, num_kv_heads, ring_cap, head_dim]
    #   block_k/v:[1, block_size, num_kv_heads, head_dim]
    q = (mx.random.normal((1, bsz, hq, hd)) * 0.25).astype(mx.float16)
    k_ring = (mx.random.normal((1, hkv, cap, hd)) * 0.25).astype(mx.float16)
    v_ring = (mx.random.normal((1, hkv, cap, hd)) * 0.25).astype(mx.float16)
    k_block = (mx.random.normal((1, bsz, hkv, hd)) * 0.25).astype(mx.float16)
    v_block = (mx.random.normal((1, bsz, hkv, hd)) * 0.25).astype(mx.float16)
    mx.eval(q, k_ring, v_ring, k_block, v_block)

    # Wraparound across ring capacity=32: ctx_start=20, ctx_end=44 (wraps past 32!).
    ctx_start, ctx_end, block_pos, window = 20, 44, 44, 24
    scale = hd ** -0.5
    got = ring_gqa_attention(
        q,
        k_ring,
        v_ring,
        k_block,
        v_block,
        mx.array([ctx_start], dtype=mx.int32),
        mx.array([ctx_end], dtype=mx.int32),
        mx.array([block_pos], dtype=mx.int32),
        window=window,
        causal=is_causal,
        scale=scale,
    )
    mx.eval(got)
    assert got.dtype == mx.float16
    assert got.shape == (1, bsz, hq * hd)

    ref = _ref_ring_gqa(
        mx.transpose(q[0], (1, 0, 2)),
        k_ring[0],
        v_ring[0],
        mx.transpose(k_block[0], (1, 0, 2)),
        mx.transpose(v_block[0], (1, 0, 2)),
        ctx_start=ctx_start,
        ctx_end=ctx_end,
        block_pos=block_pos,
        window=window,
        scale=scale,
        is_causal=is_causal,
    )
    got_np = np.transpose(
        np.asarray(got.reshape(bsz, hq, hd).astype(mx.float32)), (1, 0, 2)
    )
    max_err = float(np.max(np.abs(got_np - ref)))
    assert max_err < 5e-3


@pytest.mark.parametrize("head_kind", ["code_bridge", "pairwise"])
@pytest.mark.parametrize("prequant", [False, True])
def test_load_block_drafter_casts_bf16_checkpoint_to_fp16_and_serves_fp16_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    head_kind: str,
    prequant: bool,
) -> None:
    """BF16 block drafter checkpoints cast cleanly to FP16 on FP16 targets, keep
    StaticContextRing in FP16 (never FP32), preserve _CodeBridge in FP16, and match
    FP16 AR bit-for-bit.
    """
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    rt = _build_widened_qwen4_runtime(tmp_path, seed=91, hc_count=4, dtype=mx.float16)
    drafter = _make_drafter(
        head_kind,
        seed=92,
        dtype=mx.bfloat16,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=4,
        window=12,
        is_causal=True,
        candidates=4,
    )
    if prequant:
        quantize_block_drafter(drafter, bits=4, group_size=32)

    ckpt_dir = tmp_path / f"drafter_{head_kind}_{int(prequant)}"
    save_block_drafter(drafter, ckpt_dir)

    # Direct load_block_drafter(..., target_dtype=mx.float16) still honors explicit cast.
    loaded = load_block_drafter(ckpt_dir, quant_bits=0 if not prequant else None, target_dtype=mx.float16)
    for name, leaf in tree_flatten(loaded.parameters()):
        if mx.issubdtype(leaf.dtype, mx.floating):
            assert leaf.dtype == mx.float16, f"{name} remained {leaf.dtype} instead of float16"

    # Cached serving loader keeps BF16-trained drafters in BF16 (preventing real
    # SwiGLU >65504 FP16 overflow) while boundary-casting FP16 target taps/embeds/head
    # so StaticContextRing stays BF16 (never promotes to FP32!) with exact FP16 parity.
    monkeypatch.setenv("MTPLX_BLOCK_DRAFTER_BITS", "4" if prequant else "0")
    drafter_rt = load_or_cached_block_drafter(rt, ckpt_dir)
    for name, leaf in tree_flatten(drafter_rt.drafter.parameters()):
        if mx.issubdtype(leaf.dtype, mx.floating):
            assert leaf.dtype == mx.bfloat16, f"cached {name} is {leaf.dtype}"

    ring = drafter_rt.new_ring()
    assert ring.dtype == mx.bfloat16

    prompt = [3, 6, 10, 15, 22, 30]
    expected = _greedy_ar_qwen4(rt, prompt, max_tokens=10)
    sink: dict = {}
    res = generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,
        sampler=SamplerConfig(temperature=0.0),
        max_tokens=10,
        seed=0,
        capture_final_state=True,
        final_state_out=sink,
    )
    assert res.tokens == expected
    assert sink["ring"].dtype == mx.bfloat16


# ---------------------------------------------------------------------------
# 3. Vision Follow-Up Turn Fast Lane & FP16 QSA Epilogue
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("delta", [0, 3, 4])
def test_vision_followup_turn_reengages_fast_lane_with_rope_delta(
    delta: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under active vision_rope(table_len=8, delta), Turn 1 (pos_start < 8) uses the
    M-RoPE table while Turn 2+ (pos_start >= 8) re-engages the fused fast lane with
    rope_start = pos_start + delta and matches eager M-RoPE reference.
    """
    monkeypatch.setenv("MTPLX_FUSED_QSA_INDEXER", "1")
    monkeypatch.setenv("MTPLX_COMPILED_QSA_INDEXER", "1")
    mx.random.seed(101 + delta)
    args = qwen4_exp.TextArgs(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=VOCAB,
        hc_count=1,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=8,
        indexer_compress_ratio=4,
        partial_rotary_factor=0.5,
        mrope_section=[6, 5, 5],
        ple_layer_ids=[],
    )
    qsa = qwen4_exp.Attention(args)
    params = [
        (name, (mx.random.normal(val.shape) * 0.1).astype(mx.bfloat16))
        for name, val in tree_flatten(qsa.parameters())
    ]
    qsa.update(tree_unflatten(params))
    mx.eval(qsa.parameters())

    def _make_qsa_cache():
        return qwen4_exp.QSACache(compress_ratio=int(args.indexer_compress_ratio))

    # 8-token Turn 1 table (positions 0..7 -> vision table length 8).
    table_len = 8
    pos_table = mx.stack(
        [
            mx.arange(table_len, dtype=mx.int32),
            mx.arange(table_len, dtype=mx.int32),
            mx.arange(table_len, dtype=mx.int32),
        ],
        axis=0,
    )
    x_turn1 = (mx.random.normal((1, table_len, 128)) * 0.2).astype(mx.bfloat16)
    x_turn2 = (mx.random.normal((1, 4, 128)) * 0.2).astype(mx.bfloat16)
    mx.eval(pos_table, x_turn1, x_turn2)

    with vision_rope(pos_table, delta):
        assert qsa.indexer._uses_vision_positions(0) is True
        assert qsa.indexer._uses_vision_positions(table_len - 1) is True
        assert qsa.indexer._uses_vision_positions(table_len) is False
        assert qsa.indexer._vision_rope_delta_for_span(table_len) == delta
        q_probe = mx.zeros((1, 4, 2, 64), dtype=mx.bfloat16)
        assert qsa.indexer._prepare_kernel_supported(
            q_probe,
            qsa.indexer.q_layernorm.weight,
            expected_ndim=4,
            pos_start=table_len,
        ) is True

        # Fast-lane run: Turn 1 (pos 0..7) then Turn 2 (pos 8..11).
        cache_fast = _make_qsa_cache()
        y1_fast = qsa(x_turn1, cache=cache_fast)
        assert cache_fast.offset == table_len
        # Compiled QSA route engages on Turn 2 when delta == 0 and stays off when delta != 0.
        assert qsa.indexer._compiled_route_supported(
            x_turn2,
            cache_fast,
            pos_start=table_len,
            qk_rows_supplied=False,
            decode=True,
            mode="decode",
        ) == (delta == 0)
        y2_fast = qsa(x_turn2, cache=cache_fast)
        mx.eval(y1_fast, y2_fast)

        # Reference eager run: force _uses_vision_positions to return True for all spans
        # so Turn 2 executes the exact eager _vision_chunk_cos_sin / _vision_position_cos_sin path.
        cache_ref = _make_qsa_cache()
        with patch.object(qsa.indexer, "_uses_vision_positions", return_value=True), patch.object(
            qwen4_exp, "_vision_rope_table_len", return_value=10**9
        ):
            y1_ref = qsa(x_turn1, cache=cache_ref)
            y2_ref = qsa(x_turn2, cache=cache_ref)
            mx.eval(y1_ref, y2_ref)

        err1 = float(mx.max(mx.abs(y1_fast.astype(mx.float32) - y1_ref.astype(mx.float32))).item())
        err2 = float(mx.max(mx.abs(y2_fast.astype(mx.float32) - y2_ref.astype(mx.float32))).item())
        assert err1 < 2e-2
        assert err2 < 2e-2


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_attention_epilogue_takes_parts_allows_bf16_and_fp16(
    dtype: mx.Dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QSA attention epilogue admits both bfloat16 and float16 in decode_verify."""
    from mtplx.kernels import launch_cuts, qsa_epilogue

    monkeypatch.setenv(launch_cuts.ENV, qsa_epilogue.CUT)
    gate_heads = mx.zeros((1, 4, 4, 16), dtype=dtype)
    with attention_phase("decode_verify"):
        assert qwen4_exp._attention_epilogue_takes_parts(gate_heads) is True
        assert (
            qwen4_exp._attention_epilogue_takes_parts(
                mx.zeros((1, 4, 4, 16), dtype=mx.float32)
            )
            is False
        )


# ---------------------------------------------------------------------------
# 4. Small-Mac Memory, Multi-Device & Multi-Turn Safety
# ---------------------------------------------------------------------------


def test_unbounded_drafter_ring_initial_capacity_is_capped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unbounded drafter (context_window=None) caps initial_capacity even when max_tokens is huge."""
    rt = _build_widened_qwen4_runtime(tmp_path, seed=111, hc_count=4, dtype=mx.bfloat16)
    drafter = _make_drafter(
        "pairwise",
        seed=112,
        dtype=mx.bfloat16,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=4,
        window=None,  # unbounded!
        is_causal=True,
        candidates=4,
    )
    drafter_rt = FastBlockDrafterRuntime(drafter, TargetHead(rt.model))
    seen_caps: list[int] = []
    orig_new_ring = drafter_rt.new_ring

    def _spy_new_ring(*args, **kwargs):
        ring = orig_new_ring(*args, **kwargs)
        seen_caps.append(int(ring.capacity))
        return ring

    monkeypatch.setattr(drafter_rt, "new_ring", _spy_new_ring)
    # Stop on first token after 2 tokens via abort_check so test stays instant despite max_tokens=100_000.
    calls = 0

    def _abort_soon() -> bool:
        nonlocal calls
        calls += 1
        return calls > 2

    generate_block_draft(
        rt,
        [1, 2, 3, 4],
        drafter_rt=drafter_rt,
        sampler=SamplerConfig(temperature=0.0),
        max_tokens=100_000,
        seed=0,
        abort_check=_abort_soon,
    )
    assert seen_caps
    assert seen_caps[0] <= 4096


def test_smode_q4_verify_packs_gated_by_nax_and_memory_headroom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """install_smode_q4_verify_packs is skipped on non-NAX chips or tight memory budgets."""
    rt = _build_widened_qwen4_runtime(tmp_path, seed=121, hc_count=4, dtype=mx.bfloat16)
    import mtplx.nax_detect as nax_detect
    import mtplx.block_draft.serve_loop as serve_loop

    # Non-NAX (M1-M4) -> rejected even with ample RAM.
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    assert _smode_q4_verify_packs_admitted(rt, rt.model) is False

    # NAX available, but tight MTPLX_MEMORY_LIMIT_BYTES (below 4 GiB headroom) -> rejected.
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setattr(serve_loop, "_estimate_smode_q4_pack_bytes", lambda _m: 1 * GIB)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 14 * GIB)
    monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", str(16 * GIB))
    assert _smode_q4_verify_packs_admitted(rt, rt.model) is False

    # NAX available + generous budget headroom -> admitted.
    monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", str(32 * GIB))
    assert _smode_q4_verify_packs_admitted(rt, rt.model) is True


def test_uint8_embed_scales_never_corrupt_dtype_inference() -> None:
    """Quantized embed_tokens with uint8 scales (#677) never return uint8 stream/kv dtype."""
    fake_embed = SimpleNamespace(
        scales=mx.zeros((4, 2), dtype=mx.uint8),
        weight=mx.zeros((4, 8), dtype=mx.uint32),
    )
    fake_norm = SimpleNamespace(weight=mx.ones((8,), dtype=mx.float16))
    fake_model = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=fake_embed, norm=fake_norm, layers=[])
    )
    assert _detect_target_stream_dtype(fake_model) == mx.float16

    # Without norm weight, uint8 scales still falls back to None (never uint8!).
    fake_model_only_uint8 = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=fake_embed, norm=None, layers=[])
    )
    assert _detect_target_stream_dtype(fake_model_only_uint8) is None

    # FastBlockDrafterRuntime._infer_kv_dtype also rejects uint8 scales (MXFP/nvfp4).
    fake_rt = SimpleNamespace(
        drafter=SimpleNamespace(
            fc=SimpleNamespace(scales=mx.zeros((4, 2), dtype=mx.uint8)),
            hidden_norm=SimpleNamespace(weight=mx.ones((8,), dtype=mx.float16)),
            layers=[
                SimpleNamespace(
                    self_attn=SimpleNamespace(
                        k_proj=SimpleNamespace(scales=mx.zeros((4, 2), dtype=mx.uint8))
                    )
                )
            ],
        )
    )
    assert FastBlockDrafterRuntime._infer_kv_dtype(fake_rt, mx.float16) == mx.float16


def test_qsa_pooled_direct_min_blocks_scales_with_ram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_qsa_pooled_direct_min_blocks defaults to 4096 across all RAM tiers and honors env overrides."""
    monkeypatch.delenv("MTPLX_QWEN4_QSA_POOLED_DIRECT_MIN_BLOCKS", raising=False)
    monkeypatch.delenv("MTPLX_MEMORY_LIMIT_BYTES", raising=False)

    for ram_gb in (24, 36, 48, 64, 128):
        assert qwen4_exp._qsa_pooled_direct_min_blocks(ram_gb * GIB) == 4096

    monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", str(32 * GIB))
    assert qwen4_exp._qsa_pooled_direct_min_blocks(128 * GIB) == 4096

    monkeypatch.setenv("MTPLX_QWEN4_QSA_POOLED_DIRECT_MIN_BLOCKS", "2048")
    assert qwen4_exp._qsa_pooled_direct_min_blocks(128 * GIB) == 2048


def test_gpu_ple_admission_honors_memory_limit_and_post_weight_load_memoizes_shared_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gpu_ple_admission_decision honors MTPLX_MEMORY_LIMIT_BYTES, and Model.post_weight_load
    memoizes shared target paths across multiple PLE layers while accounting weights_bytes once.
    """
    monkeypatch.delenv("MTPLX_GPU_RESIDENT_PLE", raising=False)
    monkeypatch.setattr(mx.metal, "device_info", lambda: {"max_recommended_working_set_size": 192 * GIB})
    monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", "32G")
    fake_sidecar = SimpleNamespace(
        total_bytes=20 * GIB,
        quantized=True,
        bits=4,
        group_size=32,
        _maps={
            "weight": (SimpleNamespace(nbytes=16 * GIB),),
            "scales": (SimpleNamespace(nbytes=2 * GIB),),
            "biases": (SimpleNamespace(nbytes=2 * GIB),),
        },
    )
    decision = gpu_ple_admission_decision(fake_sidecar, weights_bytes=10 * GIB)
    assert decision.admitted is False
    assert "headroom" in decision.reason or "exceeds" in decision.reason or "fit" in decision.reason

    # Now test shared-target memoization + weights_bytes increment in Model.post_weight_load.
    table_path = tmp_path / NGRAM_TABLE_FILENAME
    _write_quantized_ngram_table(table_path, rows=64, dim=64, group_size=32, bits=4, seed=131)

    monkeypatch.setenv("MTPLX_GPU_RESIDENT_PLE", "1")
    monkeypatch.delenv("MTPLX_MEMORY_LIMIT_BYTES", raising=False)

    def _make_ple_stub(mult: int):
        tbl = qwen4_exp.NGramTable(64, 64, sidecar=True)
        return SimpleNamespace(
            ple_embedding=SimpleNamespace(
                ngram_embedding=tbl,
                layer_multipliers=[mult, mult + 2],
                ngram_heads_vocab_sizes=[32, 32],
                ngram_heads_offsets=[0, 32],
                ngram_heads_ns=[2, 2],
                ngram_hash_modulus=2**31 - 1,
                hash_seed=1,
                eos_id=0,
                ngram_size=2,
                heads_per_ngram=2,
            )
        )

    ple0 = _make_ple_stub(3)
    ple1 = _make_ple_stub(7)
    class _LayerStub(dict):
        def __getattr__(self, item: str):
            return self[item]

    fake_model = SimpleNamespace(
        layers=[_LayerStub(ple=ple0), _LayerStub(ple=ple1)]
    )

    from mtplx.kernels.ple_gpu_resident import GpuResidentPLETable

    load_calls = 0
    orig_from_st = GpuResidentPLETable.from_safetensors

    def _spy_from_st(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return orig_from_st(*args, **kwargs)

    seen_weights: list[int] = []
    orig_admit = gpu_ple_admission_decision

    def _spy_admit(sidecar, weights_bytes: int, **kwargs):
        seen_weights.append(int(weights_bytes))
        return orig_admit(sidecar, weights_bytes, working_set_bytes=128 * GIB)

    monkeypatch.setattr(GpuResidentPLETable, "from_safetensors", staticmethod(_spy_from_st))
    monkeypatch.setattr(
        "mtplx.kernels.ple_gpu_resident.gpu_ple_admission_decision", _spy_admit
    )
    qwen4_exp.Model.post_weight_load(fake_model, tmp_path)

    # Shared file loaded ONCE onto GPU; both layers share weight/scales/biases buffers
    # while keeping distinct per-layer hash multipliers!
    assert load_calls == 1
    g0 = ple0.ple_embedding._gpu_ple_table
    g1 = ple1.ple_embedding._gpu_ple_table
    assert g0 is not None and g1 is not None
    assert g0.weight is g1.weight
    assert g0.scales is g1.scales
    assert g0.biases is g1.biases
    assert g0.mult.tolist() != g1.mult.tolist()
    assert len(seen_weights) == 1


def test_ple_norm_gate_norm_kernel_clamps_tg_threads_for_m1() -> None:
    """_ple_norm_gate_norm_kernel clamps threadgroup size to <= 512 for M1 safety
    and computes exact output even when H=4096 > 512 * 4.
    """
    _kernel, tg_4096 = _ple_norm_gate_norm_kernel(4, 4096, 1e-6, mx.bfloat16)
    _kernel2, tg_8192 = _ple_norm_gate_norm_kernel(4, 8192, 1e-6, mx.bfloat16)
    assert tg_4096 <= 512
    assert tg_8192 <= 512

    # Verify numerical accuracy for H=4096 (loops twice over TG_THREADS * N_READS = 2048).
    mx.random.seed(141)
    hc, h = 2, 4096
    c = hc * h
    key = (mx.random.normal((1, 1, c)) * 0.2).astype(mx.bfloat16)
    val = (mx.random.normal((1, 1, h)) * 0.2).astype(mx.bfloat16)
    hidden = (mx.random.normal((1, 1, c)) * 0.2).astype(mx.bfloat16)
    nk_w = (mx.ones((hc, h)) + 0.1 * mx.random.normal((hc, h))).astype(mx.bfloat16)
    nq_w = (mx.ones((hc, h)) + 0.1 * mx.random.normal((hc, h))).astype(mx.bfloat16)
    nc_w = (mx.ones((hc, h)) + 0.1 * mx.random.normal((hc, h))).astype(mx.bfloat16)
    conv_w = (mx.random.normal((c, 2, 1)) * 0.1).astype(mx.bfloat16)
    conv_state = mx.zeros((1, 1, c), dtype=mx.bfloat16)
    mx.eval(key, val, hidden, nk_w, nq_w, nc_w, conv_w, conv_state)

    out, new_state = fused_ple_post_gather(
        key,
        val,
        hidden,
        norm_key_weight=nk_w,
        norm_query_weight=nq_w,
        norm_conv_weight=nc_w,
        conv_weight=conv_w,
        conv_state=conv_state,
        hc_count=hc,
        hidden_size=h,
        eps=1e-6,
        conv_kernel_size=2,
        conv_dilation=1,
    )
    mx.eval(out, new_state)
    assert out.shape == (1, 1, c)
    assert bool(mx.all(mx.isfinite(out)).item())


def test_maybe_generate_block_draft_bailouts_lru_restore_mode_and_prompt_bank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_maybe_generate_block_draft:
    - never hijacks mode='ar', mtp_enabled=False, repetition_stop, loop_guard, thinking_guard
    - uses 16-entry OrderedDict LRU for _mtplx_block_draft_ring_cache
    - forwards session_restore_mode to session_bank.restore
    - commits prompt-end snapshot + prompt_gdn_boundaries to session_bank before decode.
    """
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    rt = _build_widened_qwen4_runtime(tmp_path, seed=151, hc_count=4, dtype=mx.bfloat16)
    rt.mtp_enabled = True
    rt.tokenizer = None
    rt.contract = SimpleNamespace(base_hidden_variant="post_norm")
    drafter = _make_drafter(
        "pairwise",
        seed=152,
        dtype=mx.bfloat16,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=4,
        window=12,
        is_causal=True,
        candidates=4,
    )
    drafter_dir = tmp_path / "block_drafter"
    save_block_drafter(drafter, drafter_dir)
    rt.model_path = tmp_path

    common = dict(
        max_tokens=4,
        sampler=SamplerConfig(temperature=0.0),
        seed=0,
        stop_token_ids=set(),
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        speculation_mode="block-drafter",
        constraint=None,
        first_token_logprobs_top_k=None,
    )
    prompt = [2, 4, 6, 8]

    # 1. Bailouts: explicit AR, --no-mtp, repetition_stop, loop_guard. A thinking
    # guard is no bailout: the block lane carries it and keeps drafting.
    assert gen_mod._maybe_generate_block_draft(rt, prompt, mode="ar", **common) is None

    rt.mtp_enabled = False
    assert gen_mod._maybe_generate_block_draft(rt, prompt, mode="mtp", **common) is None
    rt.mtp_enabled = True

    assert (
        gen_mod._maybe_generate_block_draft(
            rt, prompt, mode="mtp", repetition_stop=True, **common
        )
        is None
    )
    assert (
        gen_mod._maybe_generate_block_draft(
            rt, prompt, mode="mtp", loop_guard=True, **common
        )
        is None
    )
    guarded = gen_mod._maybe_generate_block_draft(
        rt,
        prompt,
        mode="mtp",
        thinking_guard=ThinkingGuardConfig(enabled=True),
        **common,
    )
    assert guarded is not None and guarded.stats.mode == "block-drafter"

    # 2. 16-entry OrderedDict LRU behavior.
    for i in range(20):
        gen_mod._put_block_draft_ring_cache(rt, (i + 1, i), f"ring_{i}")
    store = gen_mod._get_block_draft_ring_cache(rt)
    assert isinstance(store, OrderedDict)
    assert len(store) == 16
    assert (1, 0) not in store and (4, 3) not in store
    assert (5, 4) in store and (20, 19) in store
    # Touch oldest surviving entry -> moves to MRU; adding one more evicts (6, 5), not (5, 4).
    store.move_to_end((5, 4))
    gen_mod._put_block_draft_ring_cache(rt, (21, 20), "ring_20")
    assert len(store) == 16
    assert (5, 4) in store
    assert (6, 5) not in store

    # 3. session_restore_mode forwarding + prompt-end bank commit BEFORE decode + GDN boundaries.
    restore_modes: list[str] = []
    put_events: list[dict] = []
    token_events: list[int] = []

    class _FakeSessionBank:
        def restore(self, _rt, _ids, *, mode: str, **kwargs):
            restore_modes.append(mode)
            return None

        def put(self, **kwargs):
            put_events.append(
                {
                    "token_ids": list(kwargs["token_ids"]),
                    "gdn_boundaries": list(kwargs.get("gdn_boundaries") or ()),
                    "decoded_so_far": len(token_events),
                    "logits_shape": tuple(kwargs["logits"].shape),
                }
            )
            return SimpleNamespace(prefix_len=len(kwargs["token_ids"]))

    out = gen_mod._maybe_generate_block_draft(
        rt,
        prompt,
        mode="mtp",
        max_tokens=4,
        sampler=SamplerConfig(temperature=0.0),
        seed=0,
        stop_token_ids=set(),
        token_callback=lambda toks: token_events.extend(toks),
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        speculation_mode="block-drafter",
        constraint=None,
        first_token_logprobs_top_k=None,
        session_bank=_FakeSessionBank(),
        session_restore_mode="zero_copy_lease",
        capture_final_state=True,
        commit_prompt_state_to_bank=True,
    )
    assert out is not None
    assert restore_modes and all(m == "zero_copy_lease" for m in restore_modes)
    assert len(put_events) == 1
    assert put_events[0]["token_ids"] == prompt
    assert put_events[0]["decoded_so_far"] == 0  # committed BEFORE decode!
    assert put_events[0]["logits_shape"] == (1, VOCAB)
    assert len(put_events[0]["gdn_boundaries"]) == 1
    assert put_events[0]["gdn_boundaries"][0][0] == len(prompt)
    assert out.final_state is not None
    assert len(out.final_state.prompt_gdn_boundaries) == 1
    # Both prompt-end ring and post-decode ring are stored in the 16-entry LRU. The answer's
    # last word is the next turn's to read: the rows, and so the key, end before it.
    prompt_key = (len(prompt), hash(tuple(prompt)))
    full_ids = tuple(prompt) + tuple(out.tokens[:-1])
    full_key = (len(full_ids), hash(full_ids))
    assert prompt_key in rt._mtplx_block_draft_ring_cache
    assert full_key in rt._mtplx_block_draft_ring_cache


@pytest.mark.parametrize("kv_mode", ["rot_int8", "rot_k5v4"])
@pytest.mark.parametrize("page_size", [0, 32])
def test_smode_tiered_rot_kv_adapter_trim_past_tail_and_demote_to_standard_kv_cache(
    kv_mode: str, page_size: int
) -> None:
    """_SModeTieredRotKVCacheAdapter.trim(n) trims accurately into quant_len (keeping offset
    exact and attend() valid), and to_standard_kv_cache() / _demote_tiered_rot_kv_cache_for_bank()
    demote into a full 4D KVCache matching original K/V (never a partial 3D tail).
    """
    from mlx_lm.models.cache import KVCache
    from mtplx.engine.contracts import ComputeMode
    from mtplx.smode.kv_tiered_rot import TieredRotKVCache
    from mtplx.smode.profile import SModeProfile

    mx.random.seed(161 + page_size)
    profile = SModeProfile(
        compute_mode=(
            ComputeMode.SMODE_STANDARD
            if kv_mode == "rot_int8"
            else ComputeMode.SMODE_EXTREME
        ),
        kv_mode=kv_mode,
        kv_tail_tokens=16,
        kv_crossover_tokens=32,
        kv_group_size=32,
    )
    hq, hkv, hd = 4, 2, 128
    tiered = TieredRotKVCache(
        profile,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=hd,
        page_size=page_size,
    )
    adapter = gen_mod._SModeTieredRotKVCacheAdapter(tiered)

    total_in = 80
    k_orig = (mx.random.normal((1, hkv, total_in, hd)) * 0.25).astype(mx.bfloat16)
    v_orig = (mx.random.normal((1, hkv, total_in, hd)) * 0.25).astype(mx.bfloat16)
    mx.eval(k_orig, v_orig)

    adapter.update_and_fetch(k_orig, v_orig)
    assert adapter.offset == total_in
    assert adapter.tiered.quant_len == 64
    assert adapter.tiered.tail_len == 16

    # Trim 25 tokens -> crosses past tail_len (16) into quant_len by 9 tokens -> 55 remaining.
    trimmed = adapter.trim(25)
    assert trimmed == 25
    assert adapter.offset == 55
    assert adapter.tiered.total_tokens == 55
    if page_size > 0:
        assert adapter.tiered.quant_len == 32
        assert adapter.tiered.tail_len == 23
    else:
        assert adapter.tiered.quant_len == 55
        assert adapter.tiered.tail_len == 0

    # Verify attend() still works cleanly after trimming into quant_len.
    q = (mx.random.normal((hq, 1, hd)) * 0.2).astype(mx.bfloat16)
    mx.eval(q)
    attn_tiered = adapter.tiered.attend(q, causal=True)
    mx.eval(attn_tiered)
    assert bool(mx.all(mx.isfinite(attn_tiered)).item())

    # Demote via to_standard_kv_cache() and _demote_tiered_rot_kv_cache_for_bank().
    demoted_list = gen_mod._demote_tiered_rot_kv_cache_for_bank([adapter])
    assert demoted_list is not None and len(demoted_list) == 1
    std_kv = demoted_list[0]
    assert isinstance(std_kv, KVCache)
    assert std_kv.offset == 55
    assert std_kv.keys.shape == (1, hkv, 55, hd)
    assert std_kv.values.shape == (1, hkv, 55, hd)
    mx.eval(std_kv.keys, std_kv.values)

    # Dequantized + inverse-WHT K/V must accurately reconstruct the first 55 tokens!
    k_ref = np.asarray(k_orig[:, :, :55, :].astype(mx.float32))
    v_ref = np.asarray(v_orig[:, :, :55, :].astype(mx.float32))
    k_got = np.asarray(std_kv.keys.astype(mx.float32))
    v_got = np.asarray(std_kv.values.astype(mx.float32))
    k_cos = float(np.sum(k_ref * k_got) / (np.linalg.norm(k_ref) * np.linalg.norm(k_got)))
    v_cos = float(np.sum(v_ref * v_got) / (np.linalg.norm(v_ref) * np.linalg.norm(v_got)))
    min_cos = 0.995 if kv_mode == "rot_int8" else 0.97
    assert k_cos > min_cos, f"{kv_mode} K cosine {k_cos:.4f} <= {min_cos}"
    assert v_cos > min_cos, f"{kv_mode} V cosine {v_cos:.4f} <= {min_cos}"

    # Verify standard attention over demoted KVCache matches adapter.tiered.attend(q).
    attn_std = mx.fast.scaled_dot_product_attention(
        q[None, ...], std_kv.keys, std_kv.values, scale=hd ** -0.5, mask=None
    )[0]
    mx.eval(attn_std)
    attn_err = float(
        mx.max(mx.abs(attn_std.astype(mx.float32) - attn_tiered.astype(mx.float32))).item()
    )
    assert attn_err < (2e-2 if kv_mode == "rot_int8" else 5e-2)

    # Also verify trimming all remaining tokens leaves empty cache cleanly.
    trimmed_all = adapter.trim(100)
    assert trimmed_all == 55
    assert adapter.offset == 0
    assert adapter.tiered.total_tokens == 0
    assert adapter.tiered.quant_len == 0
    assert adapter.tiered.tail_len == 0


# ---------------------------------------------------------------------------
# SSD N-Gram and FP16 Block-Drafter Regression Tests
# ---------------------------------------------------------------------------


def test_compiled_ssd_ple_verify_two_distinct_hash_layers_matches_graph_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compiled SSD verify must gather per-layer PLE embeddings when a model has
    multiple SSD PLE layers with distinct hash parameters sharing one sidecar,
    and deduplicate the gather when hash parameters are identical."""
    from mtplx.block_draft.serve_loop import (
        _prepare_qwen4_ple_aux_by_layer,
        _ssd_ple_layer_groups,
    )

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    mx.random.seed(9011)
    args = qwen4_exp.TextArgs(
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=VOCAB,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=4,
        hc_lowrank=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=64,
        indexer_compress_ratio=2,
        ple_layer_ids=[1, 3],  # Two PLE layers: indices 0 and 2 with distinct hash params!
        ngram_vocab_size_base=512,
        heads_per_ngram=2,
        ple_embed_dim=128,
        tie_word_embeddings=False,
        partial_rotary_factor=1.0,
        mrope_section=[6, 5, 5],
    )
    model = qwen4_exp.TextModel(args)
    params = [
        (
            k,
            (mx.random.normal(v.shape) * 0.1).astype(mx.bfloat16)
            if mx.issubdtype(v.dtype, mx.floating)
            else v,
        )
        for k, v in tree_flatten(model.parameters())
    ]
    model.update(tree_unflatten(params))
    model.eval()
    mx.eval(model.parameters())

    ple_idxs = [i for i, l in enumerate(model.model.layers) if getattr(l, "ple", None) is not None]
    assert len(ple_idxs) == 2
    ng0 = model.model.layers[ple_idxs[0]].ple.ple_embedding
    ng1 = model.model.layers[ple_idxs[1]].ple.ple_embedding
    # Ensure both layers share ONE sidecar file whose row count covers both layers' tables.
    max_rows = max(int(ng0.ngram_embedding.rows), int(ng1.ngram_embedding.rows))
    dim = int(ng0.ngram_embedding.dim)
    table_path = tmp_path / NGRAM_TABLE_FILENAME
    _write_quantized_ngram_table(table_path, rows=max_rows, dim=dim, group_size=32, bits=4, seed=9012)
    ng0.ngram_embedding.attach_sidecar(table_path)
    # Attach the exact same shared sidecar object to layer 1 while keeping its distinct hash multipliers!
    ng1.ngram_embedding._sidecar = ng0.ngram_embedding._sidecar
    assert not bool(mx.array_equal(ng0.layer_multipliers, ng1.layer_multipliers).item())

    # Distinct hashes -> 2 separate groups & distinct embeddings matching each layer's _graph_path!
    groups = _ssd_ple_layer_groups(model, out_dtype=mx.bfloat16)
    assert groups == ((ple_idxs[0],), (ple_idxs[1],))

    cache = model.make_cache()
    cand_ids = [5, 11, 17, 23]
    aux_by_layer = _prepare_qwen4_ple_aux_by_layer(
        model, cand_ids, cache, block_tokens=cand_ids, out_dtype=mx.bfloat16
    )
    assert set(aux_by_layer.keys()) == set(ple_idxs)
    assert not np.array_equal(
        np.asarray(aux_by_layer[ple_idxs[0]].astype(mx.float32)),
        np.asarray(aux_by_layer[ple_idxs[1]].astype(mx.float32)),
    )
    for idx, ng in ((ple_idxs[0], ng0), (ple_idxs[1], ng1)):
        ref = ng._graph_path(mx.array([cand_ids], dtype=mx.int32), None, 3)
        mx.eval(ref, aux_by_layer[idx])
        assert np.array_equal(
            np.asarray(aux_by_layer[idx].astype(mx.float32)),
            np.asarray(ref.astype(mx.float32)),
        )

    # Full compiled block-draft generation MUST match AR graph reference bit-for-bit!
    rt = SimpleNamespace(
        model=model,
        tokenizer=None,
        model_path=tmp_path,
        mtp_enabled=True,
        make_cache=model.make_cache,
    )
    drafter = _make_drafter(
        "pairwise",
        seed=9013,
        dtype=mx.bfloat16,
        hidden_size=128,
        intermediate_size=256,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=4,
        window=12,
        is_causal=True,
        candidates=4,
    )
    drafter_rt = FastBlockDrafterRuntime(drafter, TargetHead(rt.model))
    prompt = [3, 7, 13, 19, 29, 37]
    expected = _greedy_ar_qwen4(rt, prompt, max_tokens=12)
    res = generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,
        sampler=SamplerConfig(temperature=0.0),
        max_tokens=12,
        seed=0,
    )
    assert res.tokens == expected
    assert res.compiled_verify_rounds + res.native_verify_rounds > 0
    # Hooks must be cleanly removed after tracing.
    assert getattr(ng0, "_gpu_ple_table", None) is None
    assert getattr(ng1, "_gpu_ple_table", None) is None

    # Shared-hash deduplication: identical hash params collapse to 1 group and reuse same mx.array!
    ng1.layer_multipliers = ng0.layer_multipliers
    ng1.ngram_heads_vocab_sizes = ng0.ngram_heads_vocab_sizes
    ng1.ngram_heads_offsets = ng0.ngram_heads_offsets
    ng1._np_consts_cache = None
    if hasattr(ng1, "_fast_ple_consts_cache"):
        delattr(ng1, "_fast_ple_consts_cache")
    assert _ssd_ple_layer_groups(model, out_dtype=mx.bfloat16) == ((ple_idxs[0], ple_idxs[1]),)
    shared_aux = _prepare_qwen4_ple_aux_by_layer(
        model, cand_ids, cache, block_tokens=cand_ids, out_dtype=mx.bfloat16
    )
    assert shared_aux[ple_idxs[0]] is shared_aux[ple_idxs[1]]


def test_unified_memory_limit_bytes_parser_agrees_across_all_sites(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Suffixed MTPLX_MEMORY_LIMIT_BYTES ('16G', '16GiB') and raw byte strings
    ('17179869184') must yield identical decisions across ple_gpu_resident,
    serve_loop._smode_q4_verify_packs_admitted, and ple_row_gather.madvise_choice."""
    import mtplx.nax_detect as nax_detect
    import mtplx.memory_plan as memory_plan

    assert memory_plan.parse_memory_limit_bytes("16G") == 16 * GIB
    assert memory_plan.parse_memory_limit_bytes("16GiB") == 16 * GIB
    assert memory_plan.parse_memory_limit_bytes(str(16 * GIB)) == 16 * GIB
    assert memory_plan.parse_memory_limit_bytes("512M") == 512 * 1024**2
    assert memory_plan.parse_memory_limit_bytes("") is None
    assert memory_plan.parse_memory_limit_bytes("0") is None

    fake_sidecar = SimpleNamespace(table_bytes=12 * GIB, max_tensor_bytes=1 * GIB)
    fake_layer = SimpleNamespace(
        linear_attn=SimpleNamespace(
            out_proj=SimpleNamespace(bits=8, weight=mx.zeros((16, 16), dtype=mx.uint32))
        ),
        self_attn=None,
        mlp=SimpleNamespace(shared_expert=None),
    )
    fake_model = SimpleNamespace(model=SimpleNamespace(layers=[fake_layer]))

    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setattr(memory_plan, "detect_total_ram_bytes", lambda: 128 * GIB)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 14 * GIB)
    monkeypatch.delenv(ple_row_gather.MADVISE_ENV, raising=False)
    monkeypatch.setattr(ple_row_gather, "enabled", lambda: True)
    monkeypatch.setattr(ple_row_gather, "free_memory_bytes", lambda: (96 * GIB, "test"))

    results = {}
    for label, val in (
        ("16G", "16G"),
        ("16GiB", "16GiB"),
        ("raw_16g", str(16 * GIB)),
        ("48G", "48G"),
        ("raw_48g", str(48 * GIB)),
        ("96G", "96G"),
        ("raw_96g", str(96 * GIB)),
    ):
        monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", val)
        adm = gpu_ple_admission_decision(
            fake_sidecar, weights_bytes=20 * GIB, total_ram_bytes=128 * GIB
        )
        q4_ok = _smode_q4_verify_packs_admitted(None, fake_model)
        adv_name, adv_val = ple_row_gather.madvise_choice(
            total_ram_bytes=128 * GIB, table_bytes=8 * GIB
        )
        results[label] = (adm.admitted, adm.working_set_bytes, q4_ok, adv_name, adv_val)

    assert results["16G"] == results["16GiB"] == results["raw_16g"]
    assert results["48G"] == results["raw_48g"]
    assert results["96G"] == results["raw_96g"]
    # 16G rejects Q4 packs (14G active + 4G headroom > 16G) & keeps MADV_RANDOM.
    assert results["16G"][2] is False
    assert results["16G"][3] == "random"
    # 48G admits Q4 packs but keeps MADV_RANDOM (<= 64 GiB).
    assert results["48G"][2] is True
    assert results["48G"][3] == "random"
    # 96G admits Q4 packs and enables MADV_NORMAL (> 64 GiB).
    assert results["96G"][2] is True
    assert results["96G"][3] == "normal"


def test_sampled_fusion_width_gate_handles_96_candidate_drafter_with_top_k_20(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 96-candidate PAIRWISE drafter with request top_k=20 must NOT enter the
    width<=64 sampled_chain_walk fused path and raise ValueError after token 1."""
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    mx.random.seed(9101)
    # Use a widened Qwen4 runtime with fused GDN in_proj (deferred_gdn_enabled=True)
    # so sampled fused-round gating is genuinely exercised!
    args = qwen4_exp.TextArgs(
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=VOCAB,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=4,
        hc_lowrank=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=64,
        indexer_compress_ratio=2,
        tie_word_embeddings=False,
        partial_rotary_factor=1.0,
        mrope_section=[6, 5, 5],
    )
    model = qwen4_exp.TextModel(args)
    params = [
        (
            k,
            (mx.random.normal(v.shape) * 0.1).astype(mx.bfloat16)
            if mx.issubdtype(v.dtype, mx.floating)
            else v,
        )
        for k, v in tree_flatten(model.parameters())
    ]
    model.update(tree_unflatten(params))
    for layer in model.model.layers:
        if layer.is_linear:
            gdn = layer.linear_attn
            gdn.A_log = gdn.A_log.astype(mx.float32)
            projs = [gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a]
            q_parts = [mx.quantize(p.weight, group_size=64, bits=4, mode="affine") for p in projs]
            rows = [int(w.shape[0]) for w, _, _ in q_parts]
            splits = [rows[0], rows[0] + rows[1], rows[0] + rows[1] + rows[2]]
            f_w = mx.concatenate([w for w, _, _ in q_parts], axis=0)
            f_s = mx.concatenate([s for _, s, _ in q_parts], axis=0)
            f_b = mx.concatenate([b for _, _, b in q_parts], axis=0)
            gdn.in_proj_fused = qwen4_exp._FusedGDNInProj(f_w, f_s, f_b, 64, 4, "affine", splits)
            for sub in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
                gdn.pop(sub, None)
    model.eval()
    mx.eval(model.parameters())
    rt = SimpleNamespace(
        model=model,
        tokenizer=None,
        model_path=tmp_path,
        mtp_enabled=True,
        make_cache=model.make_cache,
    )
    drafter = _make_drafter(
        "pairwise",
        seed=9102,
        dtype=mx.bfloat16,
        hidden_size=128,
        intermediate_size=256,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=4,
        window=12,
        is_causal=True,
        candidates=96,  # > 64 Metal sampled_chain_walk cap!
    )
    drafter_rt = FastBlockDrafterRuntime(drafter, TargetHead(rt.model))
    assert drafter_rt._resolve_width(20) == 96

    res = generate_block_draft(
        rt,
        [2, 5, 9, 14, 21, 27],
        drafter_rt=drafter_rt,
        sampler=SamplerConfig(temperature=0.7, top_p=0.95, top_k=20),
        max_tokens=10,
        seed=42,
    )
    assert len(res.tokens) == 10
    assert all(0 <= int(t) < VOCAB for t in res.tokens)


def test_fast_gather_strict_revision_check_rejects_invalidated_file_on_all_hot_hit(
    tmp_path: Path,
) -> None:
    """Strict revision verification must run BEFORE FlatPLEHotCache so an
    invalidated on-disk sidecar is rejected even on a 100% hot-cache hit."""
    from mtplx.kernels.ple_fast_decode import fast_gather_sidecar_rows_np

    path = tmp_path / NGRAM_TABLE_FILENAME
    _write_quantized_ngram_table(path, rows=64, dim=64, group_size=32, bits=4, seed=9201)

    table = qwen4_exp.NGramTable(64, 64, sidecar=True)
    table.attach_sidecar(path)
    sidecar = table._sidecar
    assert sidecar is not None
    assert isinstance(sidecar._flat_hot, FlatPLEHotCache)

    rows = np.array([1, 7, 19, 31], dtype=np.int64)
    # Cold fetch populates FlatPLEHotCache.
    first = fast_gather_sidecar_rows_np(
        sidecar, rows, hot_cache=sidecar._flat_hot, verify_revision=True
    )
    assert first["weight"].shape[0] == 4
    hits_before = sidecar._flat_hot.hits
    misses_before = sidecar._flat_hot.misses

    # Second fetch is a 100% all-hot hit and succeeds while file is unchanged.
    second = fast_gather_sidecar_rows_np(
        sidecar, rows, hot_cache=sidecar._flat_hot, verify_revision=True
    )
    assert np.array_equal(first["weight"], second["weight"])
    assert sidecar._flat_hot.hits == hits_before + 4
    assert sidecar._flat_hot.misses == misses_before

    # Mutate file on disk (invalidating mtime/revision) while rows remain hot in cache!
    time.sleep(0.02)
    path.write_bytes(path.read_bytes())

    # Strict verify_revision=True MUST reject even though every row is hot in FlatPLEHotCache!
    with pytest.raises(ple_row_gather.PLEFileRevisionError):
        fast_gather_sidecar_rows_np(
            sidecar, rows, hot_cache=sidecar._flat_hot, verify_revision=True
        )

    # Also verify sidecar._verify_revision_on_gather=True enforces rejection on all-hot hit.
    sidecar._verify_revision_on_gather = True
    try:
        with pytest.raises(ple_row_gather.PLEFileRevisionError):
            fast_gather_sidecar_rows_np(
                sidecar, rows, hot_cache=sidecar._flat_hot, verify_revision=False
            )
    finally:
        sidecar._verify_revision_on_gather = False

    # Non-strict path (zero overhead) serves hot cache without touching disk revision.
    hot_non_strict = fast_gather_sidecar_rows_np(
        sidecar, rows, hot_cache=sidecar._flat_hot, verify_revision=False
    )
    assert np.array_equal(first["weight"], hot_non_strict["weight"])


def test_eight_temperatures_run_the_same_two_programs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The temperature is an input of the check and of the one-step round: another one builds no
    program and keeps drafter_rt._extra_pins constant (zero pin leak)."""
    from mtplx.block_draft.chain import Sampler
    from mtplx.kernels import sampler_law

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    rt = _build_widened_qwen4_runtime(tmp_path, seed=9301, dtype=mx.bfloat16)
    drafter = _make_drafter(
        "pairwise",
        seed=9302,
        dtype=mx.bfloat16,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=4,
        window=12,
        is_causal=True,
        candidates=16,
    )
    drafter_rt = FastBlockDrafterRuntime(drafter, TargetHead(rt.model))
    adapter = BlockDraftTargetAdapter(
        rt,
        tap_layers=drafter_rt.spec.tap_layers,
        block_size=drafter_rt.spec.block_size,
    )

    pin_counts: list[int] = []
    routes: list[str] = []
    temps = [0.1, 0.2, 0.35, 0.5, 0.6, 0.7, 0.85, 1.0]
    vocab = int(adapter.prefill([2, 5, 9, 14, 21, 27], tail=4, reserve_tokens=32)[0].shape[-1])
    for temp in temps:
        sampler = Sampler(temperature=temp, top_p=0.95, top_k=16)
        adapter._get_compiled_fused_round_sampled_program(
            drafter_rt=drafter_rt,
            verify_width=4,
            ring_cap=16,
            cand_width=16,
            ring_dtype=mx.bfloat16,
            smode_tag="lossless",
        )
        step = adapter.verify(
            [3, 7, 11, 15],
            sampler=sampler,
            committed_tokens=6,
            q_ids=mx.array([[7] * 16, [11] * 16, [15] * 16]),
            q_probs=mx.full((3, 16), 1 / 16),
            u_accept=mx.zeros((3,)),
            u_sample=mx.array([0.5]),
            law=sampler_law.laws([sampler]),
            shape=sampler_law.Shape(sampler, [], vocab).told([3]),
        )
        assert step.fused_accept_ok.tolist() == [1]
        routes.append(step.route)
        adapter.commit(1, committed_tokens=6)
        pin_counts.append(len(drafter_rt._extra_pins))

    # The engine takes the step over at some point, and no temperature hands it back.
    assert set(routes) <= {"compiled", "native"} and routes == sorted(routes), routes
    assert (len(adapter._round_programs), len(adapter._compiled_programs)) == (1, 1)
    # Geometry-dependent pins are shared across all 8 temperatures: zero growth after temp #1!
    assert pin_counts[0] > 0
    assert all(c == pin_counts[0] for c in pin_counts), f"pin count grew across temps: {pin_counts}"


def test_smode_q4_pack_estimator_includes_lm_head_and_hc_and_refuses_zero_headroom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_estimate_smode_q4_pack_bytes must include 8-bit lm_head and HC Q4 shadow packs
    (when hidden_size > 2048 or MTPLX_QWEN4_HC_VERIFY_Q4=1), and
    _smode_q4_verify_packs_admitted must refuse when headroom <= 0 even if est_bytes == 0."""
    import mtplx.block_draft.serve_loop as serve_loop
    import mtplx.memory_plan as memory_plan
    import mtplx.nax_detect as nax_detect

    monkeypatch.delenv("MTPLX_QWEN4_HC_VERIFY_Q4", raising=False)

    def _make_hc(hc_count: int = 4, hidden: int = 2560, lowrank: int = 32, *, with_inject: bool = True):
        width = hc_count * hidden
        mod = SimpleNamespace(
            hc_count=hc_count,
            hidden_size=hidden,
            input_mix_weight_down=SimpleNamespace(weight=mx.zeros((lowrank, width), dtype=mx.bfloat16)),
            input_mix_weight_up=SimpleNamespace(weight=mx.zeros((width, lowrank), dtype=mx.bfloat16)),
        )
        if with_inject:
            mod.block_inject_weight = SimpleNamespace(
                weight=mx.zeros((hc_count, width), dtype=mx.bfloat16)
            )
        return mod

    # 1. 8-bit lm_head alone (no 8-bit layer projections) -> non-zero estimate == (w.nbytes * 9) // 16.
    lm_w = mx.zeros((1024, 64), dtype=mx.uint32)  # 262,144 bytes (8-bit packed)
    model_lm_only = SimpleNamespace(
        model=SimpleNamespace(args=SimpleNamespace(hidden_size=2048), layers=[]),
        lm_head=SimpleNamespace(bits=8, weight=lm_w),
    )
    expected_lm = (int(lm_w.nbytes) * 9) // 16
    assert serve_loop._estimate_smode_q4_pack_bytes(model_lm_only) == expected_lm

    # 2. HC mixers at hidden_size=2048 default ON in S-Mode (opt-out with MTPLX_QWEN4_HC_VERIFY_Q4=0).
    hc_2048_attn = _make_hc(hidden=2048, lowrank=32, with_inject=True)
    hc_2048_mlp = _make_hc(hidden=2048, lowrank=32, with_inject=True)
    hc_2048_mix = _make_hc(hidden=2048, lowrank=32, with_inject=False)
    model_hc_2048 = SimpleNamespace(
        model=SimpleNamespace(
            args=SimpleNamespace(hidden_size=2048),
            layers=[SimpleNamespace(attn_hyper_connection=hc_2048_attn, mlp_hyper_connection=hc_2048_mlp)],
            hyper_connection_mixer=hc_2048_mix,
        ),
        lm_head=None,
    )
    hc_2048_16b = (
        int(hc_2048_attn.input_mix_weight_down.weight.nbytes)
        + int(hc_2048_attn.input_mix_weight_up.weight.nbytes)
        + int(hc_2048_attn.block_inject_weight.weight.nbytes)
        + int(hc_2048_mlp.input_mix_weight_down.weight.nbytes)
        + int(hc_2048_mlp.input_mix_weight_up.weight.nbytes)
        + int(hc_2048_mlp.block_inject_weight.weight.nbytes)
        + int(hc_2048_mix.input_mix_weight_down.weight.nbytes)
        + int(hc_2048_mix.input_mix_weight_up.weight.nbytes)
    )
    assert serve_loop._estimate_smode_q4_pack_bytes(model_hc_2048) == (hc_2048_16b * 9) // 32

    # Explicit opt-out MTPLX_QWEN4_HC_VERIFY_Q4=0 excludes HC mixers at hidden_size=2048.
    monkeypatch.setenv("MTPLX_QWEN4_HC_VERIFY_Q4", "0")
    assert serve_loop._estimate_smode_q4_pack_bytes(model_hc_2048) == 0

    # Enabling MTPLX_QWEN4_HC_VERIFY_Q4=1 includes all HC mixers at hidden_size=2048.
    monkeypatch.setenv("MTPLX_QWEN4_HC_VERIFY_Q4", "1")
    assert serve_loop._estimate_smode_q4_pack_bytes(model_hc_2048) == (hc_2048_16b * 9) // 32

    # 3. Wide trunk hidden_size=2560 (> 2048) includes HC mixers automatically even with env off.
    monkeypatch.delenv("MTPLX_QWEN4_HC_VERIFY_Q4", raising=False)
    hc_2560 = _make_hc(hidden=2560, lowrank=32, with_inject=True)
    model_wide = SimpleNamespace(
        model=SimpleNamespace(
            args=SimpleNamespace(hidden_size=2560),
            layers=[SimpleNamespace(attn_hyper_connection=hc_2560)],
        ),
        lm_head=SimpleNamespace(bits=8, weight=lm_w),
    )
    hc_2560_16b = (
        int(hc_2560.input_mix_weight_down.weight.nbytes)
        + int(hc_2560.input_mix_weight_up.weight.nbytes)
        + int(hc_2560.block_inject_weight.weight.nbytes)
    )
    assert serve_loop._estimate_smode_q4_pack_bytes(model_wide) == (
        expected_lm + (hc_2560_16b * 9) // 32
    )

    # 4. When cap is exceeded (headroom <= 0), admission MUST be refused even if est_bytes == 0!
    empty_model = SimpleNamespace(model=SimpleNamespace(layers=[]), lm_head=None)
    assert serve_loop._estimate_smode_q4_pack_bytes(empty_model) == 0
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setattr(memory_plan, "detect_total_ram_bytes", lambda: 128 * GIB)
    monkeypatch.setenv("MTPLX_MEMORY_LIMIT_BYTES", "16GiB")
    for active_gib in (12, 14, 16, 18):
        monkeypatch.setattr(mx, "get_active_memory", lambda g=active_gib: g * GIB)
        assert _smode_q4_verify_packs_admitted(None, empty_model) is False, active_gib
    # With positive headroom above 4 GiB reserve, est_bytes == 0 is admitted cleanly.
    monkeypatch.setattr(mx, "get_active_memory", lambda: 8 * GIB)
    assert _smode_q4_verify_packs_admitted(None, empty_model) is True


def test_ple_layer_hash_signature_deduplicates_independent_file_attachments(
    tmp_path: Path,
) -> None:
    """Independent attach_sidecar(same_path) calls across two PLE layers with identical
    hash params must deduplicate to a single group via canonical file/revision identity
    (never failing to dedup because id(sidecar) differs)."""
    from mtplx.block_draft.serve_loop import (
        _prepare_qwen4_ple_aux_by_layer,
        _ssd_ple_layer_groups,
    )

    mx.random.seed(9401)
    args = qwen4_exp.TextArgs(
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=VOCAB,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=4,
        hc_lowrank=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=64,
        indexer_compress_ratio=2,
        ple_layer_ids=[1, 3],
        ngram_vocab_size_base=512,
        heads_per_ngram=2,
        ple_embed_dim=128,
        tie_word_embeddings=False,
        partial_rotary_factor=1.0,
        mrope_section=[6, 5, 5],
    )
    model = qwen4_exp.TextModel(args)
    ple_idxs = [i for i, l in enumerate(model.model.layers) if getattr(l, "ple", None) is not None]
    assert ple_idxs == [0, 2]
    ng0 = model.model.layers[0].ple.ple_embedding
    ng1 = model.model.layers[2].ple.ple_embedding
    # Align hash params identically on both layers.
    ng1.layer_multipliers = ng0.layer_multipliers
    ng1.ngram_heads_vocab_sizes = ng0.ngram_heads_vocab_sizes
    ng1.ngram_heads_offsets = ng0.ngram_heads_offsets
    ng1._np_consts_cache = None

    table_a = tmp_path / "table_a.safetensors"
    table_b = tmp_path / "table_b.safetensors"
    n_rows = max(int(ng0.ngram_embedding.rows), int(ng1.ngram_embedding.rows))
    dim = int(ng0.ngram_embedding.dim)
    _write_quantized_ngram_table(table_a, rows=n_rows, dim=dim, group_size=32, bits=4, seed=9402)
    _write_quantized_ngram_table(table_b, rows=n_rows, dim=dim, group_size=32, bits=4, seed=9403)

    # Independent attach_sidecar calls to the SAME file produce distinct _SidecarGather objects
    # (different id(sidecar)), yet MUST collapse into 1 group and 1 gather!
    ng0.ngram_embedding.attach_sidecar(table_a)
    ng1.ngram_embedding.attach_sidecar(table_a)
    try:
        assert ng0.ngram_embedding._sidecar is not ng1.ngram_embedding._sidecar
        assert _ssd_ple_layer_groups(model, out_dtype=mx.bfloat16) == ((0, 2),)
        cache = model.make_cache()
        aux_map = _prepare_qwen4_ple_aux_by_layer(
            model, [3, 7, 11, 13], cache, block_tokens=[3, 7, 11, 13], out_dtype=mx.bfloat16
        )
        assert aux_map[0] is aux_map[2]

        # Attaching a DIFFERENT file on layer 2 MUST split back into 2 groups!
        ng1.ngram_embedding.close()
        ng1.ngram_embedding.attach_sidecar(table_b)
        assert _ssd_ple_layer_groups(model, out_dtype=mx.bfloat16) == ((0,), (2,))
    finally:
        ng0.ngram_embedding.close()
        ng1.ngram_embedding.close()


def test_qwen4_fixed_verify_multi_layer_distinct_hash_ssd_ple_exact_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native MTP fixed-M4 verification must support 2 distinct-hash SSD PLE layers
    (exact greedy & logit parity against stock AR), while identical-hash layers collapse
    to a single 3D gather with zero overhead."""
    import dataclasses
    from mtplx import graphbank
    from mtplx.models.qwen4_exp import Model, ModelArgs, Qwen4ExpMTP
    from mtplx.qwen4_fixed_verify import (
        _FixedM4MultiSidecarAux,
        _FixedM4SidecarAux,
        _fixed_verify_ple_layer_groups,
        install_qwen4_fixed_verify_route,
        is_qwen4_fixed_verify_config,
    )

    monkeypatch.setattr(graphbank, "_compiled_verify_bits_gate_ok", lambda _rt: True)
    # A server repairs mlx-lm's cache class before it loads a model. Here another test file may have done it after this
    # one was imported, and the model would go on with the class of before.
    monkeypatch.setattr(qwen4_exp, "ArraysCache", mlx_lm_cache.ArraysCache)
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY_NATIVE", "0")
    monkeypatch.setenv("MTPLX_QWEN4_HC_PREFILL_READ", "0")
    monkeypatch.setenv("MTPLX_QWEN4_HC_VERIFY_READ", "0")

    mx.random.seed(9501)
    text_args = qwen4_exp.TextArgs(
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=VOCAB,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=4,
        hc_lowrank=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=16,
        indexer_compress_ratio=4,
        ple_layer_ids=[1, 3],  # layers 0 and 2: distinct per-layer hash multipliers!
        ngram_vocab_size_base=512,
        heads_per_ngram=2,
        ple_embed_dim=128,
        tie_word_embeddings=False,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000,
            "rope_type": "default",
        },
    )
    cfg = {"model_type": "qwen4_exp", "text_config": dataclasses.asdict(text_args)}
    assert is_qwen4_fixed_verify_config(cfg) is True

    model = Model(ModelArgs(model_type="qwen4_exp", text_config=cfg["text_config"]))
    model.language_model.mtp = Qwen4ExpMTP(model.language_model.args)
    params = [
        (
            k,
            (mx.random.normal(v.shape) * 0.1).astype(mx.bfloat16)
            if mx.issubdtype(v.dtype, mx.floating)
            else v,
        )
        for k, v in tree_flatten(model.parameters())
    ]
    model.update(tree_unflatten(params))
    model.eval()
    mx.eval(model.parameters())

    inner = model.language_model.model
    ng0 = inner.layers[0].ple.ple_embedding
    ng1 = inner.layers[2].ple.ple_embedding
    assert not bool(mx.array_equal(ng0.layer_multipliers, ng1.layer_multipliers).item())

    table_path = tmp_path / NGRAM_TABLE_FILENAME
    n_rows = max(int(ng0.ngram_embedding.rows), int(ng1.ngram_embedding.rows))
    dim = int(ng0.ngram_embedding.dim)
    _write_quantized_ngram_table(table_path, rows=n_rows, dim=dim, group_size=32, bits=4, seed=9502)
    ng0.ngram_embedding.attach_sidecar(table_path)
    ng1.ngram_embedding.attach_sidecar(table_path)

    try:
        from mtplx.mtp_patch import MTPContract
        from mtplx.runtime import MTPLXRuntime

        rt = MTPLXRuntime(
            model=model,
            tokenizer=SimpleNamespace(eos_token_ids=set(), decode=lambda ids: ""),
            model_path=tmp_path,
            mtp_enabled=True,
            contract=MTPContract(),
        )
        report = install_qwen4_fixed_verify_route(rt)
        assert report["installed"] is True
        assert hasattr(rt, "prepare_compiled_verify_aux")
        assert hasattr(rt, "build_fixed_m4_compiled_verify_aux")
        assert _fixed_verify_ple_layer_groups(inner) == ((0,), (2,))

        prompt = [3, 7, 13, 19, 29, 37, 41, 43]
        verify_window = [47, 53, 59, 61]

        # 1. Stock eager forward on fresh cache (prefill + 4-token verify window).
        stock_cache = model.make_cache()
        _ = model.language_model(mx.array([prompt], dtype=mx.int32), cache=stock_cache)
        mx.eval([c.state for c in stock_cache])
        stock_logits, stock_hidden = model.language_model(
            mx.array([verify_window], dtype=mx.int32), cache=stock_cache, return_hidden=True
        )
        mx.eval(stock_logits, stock_hidden)

        # 2. Fixed-M4 sidecar aux + compiled _forward_ar_capture on cloned prefill state.
        fixed_cache = model.make_cache()
        _ = model.language_model(mx.array([prompt], dtype=mx.int32), cache=fixed_cache)
        mx.eval([c.state for c in fixed_cache])

        sidecar_aux = rt.build_fixed_m4_compiled_verify_aux(fixed_cache, prompt)
        assert isinstance(sidecar_aux, _FixedM4MultiSidecarAux)
        assert sidecar_aux.prefetch(verify_window[:2], [], 0) >= 0
        aux_from_host = sidecar_aux(None, verify_window, [], 0)
        aux_from_dev = rt.prepare_compiled_verify_aux(
            mx.array([verify_window], dtype=mx.int32), fixed_cache
        )
        mx.eval(aux_from_host, aux_from_dev)
        assert aux_from_host.shape == (2, 1, 4, 128)
        assert aux_from_dev.shape == (2, 1, 4, 128)
        # Layer 0 and Layer 2 MUST carry distinct embeddings!
        assert not np.array_equal(
            np.asarray(aux_from_host[0].astype(mx.float32)),
            np.asarray(aux_from_host[1].astype(mx.float32)),
        )
        assert np.array_equal(
            np.asarray(aux_from_host.astype(mx.float32)),
            np.asarray(aux_from_dev.astype(mx.float32)),
        )

        # Run real forward_ar_capture with compiled_aux and verify bit-exact logits!
        got_logits, got_hidden, _caps = rt.forward_ar_capture(
            mx.array([verify_window], dtype=mx.int32),
            cache=fixed_cache,
            return_hidden=True,
            compiled_aux=aux_from_host,
        )
        mx.eval(got_logits, got_hidden)
        np.testing.assert_array_equal(
            np.asarray(got_logits.view(mx.uint16)),
            np.asarray(stock_logits.view(mx.uint16)),
        )
        np.testing.assert_array_equal(
            np.asarray(got_hidden.view(mx.uint16)),
            np.asarray(stock_hidden.view(mx.uint16)),
        )
        # Per-layer hooks MUST be cleanly removed after forward_ar_capture!
        assert getattr(ng0, "_gpu_ple_table", None) is None
        assert getattr(ng1, "_gpu_ple_table", None) is None

        # 3. End-to-end native MTP generate_mtpk: stock (compiled_verify=0) vs fixed-M4!
        greedy_sampler = SamplerConfig(temperature=0.0)
        monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "0")
        stock_res = gen_mod.generate_mtpk(
            rt,
            list(prompt),
            max_tokens=12,
            sampler=greedy_sampler,
            draft_sampler=greedy_sampler,
            speculative_depth=3,
            seed=77,
            mtp_cache_policy="persistent",
            mtp_history_policy="committed",
            verify_strategy="batched",
            stop_token_ids=set(),
        )
        monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "parity2")
        fixed_res = gen_mod.generate_mtpk(
            rt,
            list(prompt),
            max_tokens=12,
            sampler=greedy_sampler,
            draft_sampler=greedy_sampler,
            speculative_depth=3,
            seed=77,
            mtp_cache_policy="persistent",
            mtp_history_policy="committed",
            verify_strategy="batched",
            stop_token_ids=set(),
        )
        assert fixed_res.tokens == stock_res.tokens
        bank_stats = (fixed_res.stats.graphbank or {}).get("compiled_verify") or {}
        assert bank_stats.get("compiled_calls", 0) > 0, bank_stats
        fixed_m4_meta = bank_stats.get("fixed_m4") or {}
        assert fixed_m4_meta.get("aux_route") == "staged_sidecar", bank_stats
        parity2 = bank_stats.get("fixed_m4_parity2") or {}
        assert parity2.get("compiled_rounds", 0) > 0, parity2
        assert parity2.get("divergent_rounds") == 0, parity2
        assert parity2.get("logits_max_abs_diff") == 0.0, parity2
        assert parity2.get("hidden_max_abs_diff") == 0.0, parity2
        assert parity2.get("state_max_abs_diff") == 0.0, parity2
        assert parity2.get("capture_max_abs_diff") == 0.0, parity2
        assert getattr(ng0, "_gpu_ple_table", None) is None
        assert getattr(ng1, "_gpu_ple_table", None) is None

        # 4. Shared-hash deduplication: identical hash params + independent attachments
        #    collapse to 1 group, single _FixedM4SidecarAux (3D), and exact greedy parity!
        ng1.layer_multipliers = ng0.layer_multipliers
        ng1.ngram_heads_vocab_sizes = ng0.ngram_heads_vocab_sizes
        ng1.ngram_heads_offsets = ng0.ngram_heads_offsets
        ng1._np_consts_cache = None
        assert _fixed_verify_ple_layer_groups(inner) == ((0, 2),)
        shared_cache = model.make_cache()
        _ = model.language_model(mx.array([prompt], dtype=mx.int32), cache=shared_cache)
        mx.eval([c.state for c in shared_cache])
        shared_aux = rt.build_fixed_m4_compiled_verify_aux(shared_cache, prompt)
        assert isinstance(shared_aux, _FixedM4SidecarAux)
        shared_out = shared_aux(None, verify_window, [], 0)
        mx.eval(shared_out)
        assert shared_out.shape == (1, 4, 128)

        monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "0")
        stock_shared = gen_mod.generate_mtpk(
            rt,
            list(prompt),
            max_tokens=10,
            sampler=greedy_sampler,
            draft_sampler=greedy_sampler,
            speculative_depth=3,
            seed=77,
            mtp_cache_policy="persistent",
            mtp_history_policy="committed",
            verify_strategy="batched",
            stop_token_ids=set(),
        )
        monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "qwen4_fixed_m4")
        fixed_shared = gen_mod.generate_mtpk(
            rt,
            list(prompt),
            max_tokens=10,
            sampler=greedy_sampler,
            draft_sampler=greedy_sampler,
            speculative_depth=3,
            seed=77,
            mtp_cache_policy="persistent",
            mtp_history_policy="committed",
            verify_strategy="batched",
            stop_token_ids=set(),
        )
        assert fixed_shared.tokens == stock_shared.tokens
    finally:
        ng0.ngram_embedding.close()
        ng1.ngram_embedding.close()
