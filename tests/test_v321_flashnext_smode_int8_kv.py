# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Wave 2A-1 (v3.2.1): Flash-Next S-Mode 8-bit QSA KV end-to-end CPU tests.

Covers all 5 deliverables without touching the GPU:
  1. 7-leaf FixedM4KVLayout, direct one-copy INT8 adoption/demote, compiled
     verify replay (0 declines), native ReplaySite windows, qwen4.round layout,
     one_copy/qsa_restore_staging, and draft-history rollback/rewind parity.
  2. Synthetic Flash-Next (24:2, d=256) QSA attention numerical accuracy
     (dense causal + sparse per-row tok_idx/tok_ok, BF16 & FP16, KL <= 0.002).
  3. Versioned SessionBank + codec.py (v5) INT8 QSA KV RAM/SSD persistence,
     partial prefix decode (blocked & flat), strict Lossless/S-Mode kv_layout
     isolation, and 0/4 weakref spill cleanup.
  4. Phase-specific peak gate and honest memory pricing (4.969 GiB @ 256K vs
     7.922 GiB BF16 = -2.953 GiB saved; dense cold prefill & batching honest).
  5. Scoped S-Mode opt-in unlock (family_settings.py), 3-surface parity
     (--smode / --s-mode, mtplx start, MTPLXApp), and descriptors.py untouched.
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from types import SimpleNamespace
import weakref

import mlx.core as mx
import numpy as np
import pytest

from mtplx import one_copy, qsa_restore_staging
from mtplx.backends import descriptors, family_settings as fs
from mtplx.cache_bank import codec as bank_codec
from mtplx.cache_bank.cold_tier import SessionBankColdTier
from mtplx.cache_state import CacheSnapshot, restore_cache, snapshot_cache
from mtplx.engine.contracts import ComputeMode, KvLayout, parse_compute_mode, parse_kv_layout
from mtplx.graphbank import (
    CompiledVerifyBank,
    FixedM4CapacityPlan,
    FixedM4KVLayout,
    TensorOffsetKVCache,
    TensorOffsetQSACache,
    VERIFY_SPEC_KIND_GDN,
    VERIFY_SPEC_KIND_QSA,
    build_verify_state_spec,
)
from mtplx.kernels import kv_int8_nax_attend as kva
from mtplx.kernels.qsa_kv_int8_cache import SymInt8KVBank
from mtplx.memory_plan import (
    GIB,
    ModelMemoryProfile,
    plan_memory,
    plan_qsa_kv_phase_peaks,
    plan_unified_admission,
    qsa_aux_bytes_per_token_from_config,
    qsa_sym_int8_kv_bytes_per_token_from_config,
)
from mtplx.models import qwen4_exp
from mtplx.models.qwen4_exp import QSACache
from mtplx.qwen4_fixed_verify import fixed_m4_native_windows
from mtplx.server import openai as srv
from mtplx.session_bank import SessionBank


FLASH_NEXT_CONFIG: dict[str, object] = {
    "model_type": "qwen4_exp",
    "hidden_size": 2560,
    "num_hidden_layers": 48,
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
    "mtp_num_hidden_layers": 1,
}


def _make_sym_int8_bank_cpu(
    hkv: int,
    t_live: int,
    d: int,
    *,
    capacity: int | None = None,
    seed: int = 17,
    step: int = 256,
) -> tuple[SymInt8KVBank, np.ndarray, np.ndarray]:
    """Build a SymInt8KVBank on CPU using the canonical numpy quantizer."""
    rng = np.random.default_rng(seed)
    cap = t_live if capacity is None else int(capacity)
    assert cap >= t_live
    k_np = rng.standard_normal((1, hkv, t_live, d)).astype(np.float32) * 0.5
    v_np = rng.standard_normal((1, hkv, t_live, d)).astype(np.float32) * 0.5
    ki, ks = kva.quantize_sym_int8_np(k_np[0])
    vi, vs = kva.quantize_sym_int8_np(v_np[0])
    if cap > t_live:
        pad = cap - t_live
        ki = np.concatenate([ki, np.zeros((hkv, pad, d), dtype=np.int8)], axis=1)
        ks = np.concatenate([ks, np.zeros((hkv, pad), dtype=np.float32)], axis=1)
        vi = np.concatenate([vi, np.zeros((hkv, pad, d), dtype=np.int8)], axis=1)
        vs = np.concatenate([vs, np.zeros((hkv, pad), dtype=np.float32)], axis=1)
    bank = SymInt8KVBank(
        mx.array(ki, dtype=mx.int8),
        mx.array(ks, dtype=mx.float32),
        mx.array(vi, dtype=mx.int8),
        mx.array(vs, dtype=mx.float32),
        step=step,
    )
    mx.eval(*bank.leaves())
    return bank, k_np, v_np


def _make_qsa_int8_cache(
    t_live: int,
    *,
    hkv: int = 2,
    d: int = 256,
    idx_dim: int = 128,
    ratio: int = 4,
    capacity: int | None = None,
    kv_dtype: mx.Dtype = mx.bfloat16,
    seed: int = 23,
    step: int = 256,
) -> QSACache:
    cap = t_live if capacity is None else int(capacity)
    bank, _, _ = _make_sym_int8_bank_cpu(hkv, t_live, d, capacity=cap, seed=seed, step=step)
    rng = np.random.default_rng(seed + 101)
    raw = mx.array(rng.standard_normal((1, cap, idx_dim)).astype(np.float32), dtype=kv_dtype)
    nb_cap = max(1, cap // ratio)
    pooled = mx.array(
        rng.standard_normal((1, nb_cap, idx_dim)).astype(np.float32),
        dtype=kv_dtype,
    )
    mx.eval(raw, pooled)
    cache = QSACache(ratio)
    cache.step = step
    cache.kv.step = step
    cache.kv_i8 = bank
    cache._kv_dtype = kv_dtype
    cache.kv.keys = None
    cache.kv.values = None
    cache.kv.offset = t_live
    cache.raw_keys = raw
    cache.pooled = pooled
    cache.pooled_len = min(nb_cap, t_live // ratio)
    return cache


def _make_qsa_dense_cache(
    t_live: int,
    *,
    hkv: int = 2,
    d: int = 256,
    idx_dim: int = 128,
    ratio: int = 4,
    capacity: int | None = None,
    kv_dtype: mx.Dtype = mx.bfloat16,
    seed: int = 31,
    step: int = 256,
) -> QSACache:
    cap = t_live if capacity is None else int(capacity)
    rng = np.random.default_rng(seed)
    k = mx.array(rng.standard_normal((1, hkv, cap, d)).astype(np.float32), dtype=kv_dtype)
    v = mx.array(rng.standard_normal((1, hkv, cap, d)).astype(np.float32), dtype=kv_dtype)
    raw = mx.array(rng.standard_normal((1, cap, idx_dim)).astype(np.float32), dtype=kv_dtype)
    nb_cap = max(1, cap // ratio)
    pooled = mx.array(
        rng.standard_normal((1, nb_cap, idx_dim)).astype(np.float32),
        dtype=kv_dtype,
    )
    mx.eval(k, v, raw, pooled)
    cache = QSACache(ratio)
    cache.step = step
    cache.kv.step = step
    cache.kv.keys = k
    cache.kv.values = v
    cache.kv.offset = t_live
    cache.raw_keys = raw
    cache.pooled = pooled
    cache.pooled_len = min(nb_cap, t_live // ratio)
    return cache


# ---------------------------------------------------------------------------
# 1. FixedM4KVLayout, direct INT8 adoption, compiled verify, native windows
# ---------------------------------------------------------------------------


def test_fixed_m4_kv_layout_contract_and_validation() -> None:
    bf16 = FixedM4KVLayout.bf16(adopt_in_place=True)
    assert bf16.mode == "bf16"
    assert bf16.leaves_per_layer == 5
    assert bf16.adopt_in_place is True
    assert bf16.draft_head_quant == "bf16"
    assert bf16.codec_schema_version == 5
    assert bf16.offset_leaf_index == 2
    assert bf16.kv_layout_wire_name == "token_major"
    assert bf16.leaf_names == ("keys", "values", "offset", "raw_keys", "pooled")

    i8 = FixedM4KVLayout.sym_int8(adopt_in_place=True)
    assert i8.mode == "sym_int8"
    assert i8.leaves_per_layer == 7
    assert i8.adopt_in_place is True
    assert i8.draft_head_quant == "bf16"
    assert i8.codec_schema_version == 5
    assert i8.offset_leaf_index == 4
    assert i8.kv_layout_wire_name == "qsa_sym_int8"
    assert i8.leaf_names == ("k_i8", "k_sc", "v_i8", "v_sc", "offset", "raw_keys", "pooled")
    assert i8.execution_identity != bf16.execution_identity

    with pytest.raises(ValueError):
        FixedM4KVLayout(mode="sym_int8", leaves_per_layer=5, adopt_in_place=True)
    with pytest.raises(ValueError):
        FixedM4KVLayout(mode="bf16", leaves_per_layer=7, adopt_in_place=True)
    with pytest.raises(ValueError):
        FixedM4KVLayout(
            mode="sym_int8",
            leaves_per_layer=7,
            adopt_in_place=True,
            draft_head_quant="int8",  # type: ignore[arg-type]
        )

    c_i8 = _make_qsa_int8_cache(64, capacity=256)
    c_bf16 = _make_qsa_dense_cache(64, capacity=256)
    b_i8 = TensorOffsetQSACache.from_qsa_cache(c_i8, reserve_tokens=16, kv_int8=True)
    b_bf16 = TensorOffsetQSACache.from_qsa_cache(c_bf16, reserve_tokens=16, kv_int8=False)
    assert FixedM4KVLayout.for_entries([b_i8]).mode == "sym_int8"
    assert FixedM4KVLayout.for_entries([b_bf16]).mode == "bf16"
    with pytest.raises(ValueError, match="mixed"):
        FixedM4KVLayout.for_entries([b_i8, b_bf16])


def test_direct_one_copy_int8_adoption_demote_and_fail_closed_lossless() -> None:
    # Capacity 256 matches planned bank capacity for offset=64, reserve=16 (step=256).
    entry = _make_qsa_int8_cache(64, capacity=256, kv_dtype=mx.float16)
    orig_bank = entry.kv_i8
    assert TensorOffsetQSACache.held_rows(entry) == 256
    assert one_copy.held_qsa_rows([entry]) == 256
    assert one_copy.qsa_buffers_short([entry], 256) is False

    # Fail closed: lossless promotion (kv_int8=False) MUST reject sym-INT8 input.
    with pytest.raises(ValueError, match="sym-INT8"):
        TensorOffsetQSACache.from_qsa_cache(entry, reserve_tokens=16, kv_int8=False)

    # Direct one-copy INT8 adoption: reuses the exact SymInt8KVBank without copying or dequantizing.
    bank = TensorOffsetQSACache.from_qsa_cache(entry, reserve_tokens=16, kv_int8=True)
    assert bank.promotion == "adopted_int8"
    assert bank.kv_i8 is orig_bank
    assert bank.kv.keys is None and bank.kv.values is None
    assert len(bank.state_leaves) == 7
    assert bank.capacity == 256
    assert bank.size() == 64

    # Zero-copy direct INT8 handback with keep_capacity=True preserves bank and never dequantizes.
    demoted_keep = bank.demote(keep_capacity=True)
    assert demoted_keep.kv_i8 is orig_bank
    assert demoted_keep.kv.keys is None and demoted_keep.kv.values is None
    assert demoted_keep.offset == 64
    assert demoted_keep._kv_dtype == mx.float16
    assert demoted_keep.meta_state == ("qsa_sym_int8_v1", "float16", "256")

    # Compact handback (keep_capacity=False) also stays INT8 with zero BF16/FP16 dequant.
    demoted_compact = bank.demote(keep_capacity=False, compact=True)
    assert demoted_compact.kv_i8 is not None
    assert demoted_compact.kv.keys is None and demoted_compact.kv.values is None
    assert demoted_compact.offset == 64
    assert demoted_compact._kv_dtype == mx.float16

    # Explicit dequantize=True (used strictly by parity2 reference) yields dense FP16.
    demoted_ref = bank.demote(keep_capacity=True, dequantize=True)
    assert demoted_ref.kv_i8 is None
    assert demoted_ref.kv.keys is not None
    assert demoted_ref.kv.keys.dtype == mx.float16
    assert demoted_ref.offset == 64


def test_build_verify_state_spec_and_native_windows_for_7_leaf_qsa() -> None:
    from mlx_lm.models.cache import ArraysCache

    qsa_i8 = TensorOffsetQSACache.from_qsa_cache(
        _make_qsa_int8_cache(64, capacity=256), reserve_tokens=16, kv_int8=True
    )
    gdn = ArraysCache(size=2)
    gdn[0] = mx.zeros((1, 4, 16), dtype=mx.bfloat16)
    gdn[1] = mx.zeros((1, 16, 128, 128), dtype=mx.float32)

    spec, err = build_verify_state_spec([gdn, qsa_i8])
    assert err is None
    assert spec == [(0, VERIFY_SPEC_KIND_GDN, 2), (1, VERIFY_SPEC_KIND_QSA, 7)]

    state_plan = [(VERIFY_SPEC_KIND_GDN, gdn, 2), (VERIFY_SPEC_KIND_QSA, qsa_i8, 7)]
    windows = fixed_m4_native_windows(
        state_plan,
        width=4,
        rope_arg_count=0,
        deferred_gdn=False,
        first_output=8,
        qsa_kind=VERIFY_SPEC_KIND_QSA,
    )
    # first_state = 2; GDN takes 2 slots (indices 2, 3); QSA starts at base=4, offset=8.
    # 5 axis-1 write windows: k_i8(4), k_sc(5), v_i8(6), v_sc(7), raw_keys(9).
    assert windows == [
        (4, 1, 8, 4, 10),
        (5, 1, 8, 4, 11),
        (6, 1, 8, 4, 12),
        (7, 1, 8, 4, 13),
        (9, 1, 8, 4, 15),
    ]


def test_compiled_verify_7_leaf_replay_zero_declines_and_rollback() -> None:
    """Exercise CompiledVerifyBank shadow firewall, 7-leaf replay, mirror commit, and rollback."""
    from mlx_lm.models.cache import ArraysCache

    class _SyntheticQsaRuntime:
        qwen4_fixed_m4_compiled_verify = False
        dense_verify_default = False
        model = SimpleNamespace(
            model=SimpleNamespace(layers=[]),
        )

        def forward_ar_capture(
            self,
            input_ids: mx.array,
            *,
            cache: list[object],
            return_hidden: bool = True,
            hidden_variant: str | None = None,
            capture_backend: str | None = None,
        ):
            del return_hidden, hidden_variant, capture_backend
            s_len = int(input_ids.shape[1])
            qsa = cache[0]
            gdn = cache[1]
            # Trace-safe pure MLX update over all 7 INT8 QSA leaves (no .item()).
            pos = qsa.kv.offset
            ki_new = mx.zeros((qsa.kv_i8.hkv, s_len, qsa.kv_i8.head_dim), dtype=mx.int8) + mx.array(7, dtype=mx.int8)
            ks_new = mx.ones((qsa.kv_i8.hkv, s_len), dtype=mx.float32) * 0.25
            vi_new = mx.zeros((qsa.kv_i8.hkv, s_len, qsa.kv_i8.head_dim), dtype=mx.int8) - mx.array(5, dtype=mx.int8)
            vs_new = mx.ones((qsa.kv_i8.hkv, s_len), dtype=mx.float32) * 0.5
            qsa.kv_i8.k_i8 = mx.slice_update(qsa.kv_i8.k_i8, ki_new, pos, axes=(1,))
            qsa.kv_i8.k_sc = mx.slice_update(qsa.kv_i8.k_sc, ks_new, pos, axes=(1,))
            qsa.kv_i8.v_i8 = mx.slice_update(qsa.kv_i8.v_i8, vi_new, pos, axes=(1,))
            qsa.kv_i8.v_sc = mx.slice_update(qsa.kv_i8.v_sc, vs_new, pos, axes=(1,))
            qsa.raw_keys = mx.slice_update(
                qsa.raw_keys,
                mx.ones((1, s_len, int(qsa.raw_keys.shape[2])), dtype=qsa.raw_keys.dtype),
                pos,
                axes=(1,),
            )
            qsa.kv.offset = pos + s_len
            gdn[0] = gdn[0] + mx.array(1.0, dtype=gdn[0].dtype)
            gdn[1] = gdn[1] + mx.array(0.5, dtype=gdn[1].dtype)
            logits = mx.zeros((1, s_len, 16), dtype=mx.float32) + mx.sum(qsa.kv_i8.k_sc[:, :1])
            hidden = mx.zeros((1, s_len, 8), dtype=mx.float32) + mx.sum(gdn[0])
            captures = {
                1: {
                    "conv_states": mx.zeros((1, s_len, 4), dtype=mx.float32),
                    "states": mx.zeros((1, s_len, 4), dtype=mx.float32),
                }
            }
            return logits, hidden, captures

    rt = _SyntheticQsaRuntime()
    qsa_stock = _make_qsa_int8_cache(32, capacity=256)
    gdn = ArraysCache(size=2)
    gdn[0] = mx.zeros((1, 4, 8), dtype=mx.float32)
    gdn[1] = mx.zeros((1, 4, 8), dtype=mx.float32)
    mx.eval(gdn[0], gdn[1])
    cache = [qsa_stock, gdn]

    bank = CompiledVerifyBank(
        rt,
        max_verify_len=4,
        capture_backend="stock",
        qsa_kv_int8=True,
    )
    # Force-enable compiled verify on synthetic runtime (bypass quant-bits gate).
    bank.permanent_eager = False
    bank.permanent_eager_reason = None

    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    logits, hidden, _captures = bank.forward_ar_capture(ids, cache=cache, return_hidden=True)
    mx.eval(logits, hidden)

    assert bank.last_dispatch_kind == "compiled"
    assert bank.last_fallback_reason is None
    assert bank.stats["compiled_calls"] == 1
    assert bank.stats["fallback_calls"] == 0
    assert isinstance(cache[0], TensorOffsetQSACache)
    assert cache[0].kv_i8 is not None
    assert cache[0].size() == 36
    # Verify slice_update wrote rows [32, 36) cleanly in INT8.
    assert np.all(np.asarray(cache[0].kv_i8.k_i8[:, 32:36, :]) == 7)
    assert np.all(np.asarray(cache[0].kv_i8.v_i8[:, 32:36, :]) == -5)

    # Clear shadow leaf refs must release kv_i8 leaves too (zero donation block).
    bank._clear_shadow_leaf_refs()
    shadow_qsa = bank._shadow[0]
    assert shadow_qsa.kv_i8.k_i8 is None
    assert shadow_qsa.kv_i8.v_i8 is None

    # Second compiled replay re-seeds shadow leaves and advances cleanly to 40.
    logits2, hidden2, _ = bank.forward_ar_capture(ids, cache=cache, return_hidden=True)
    mx.eval(logits2, hidden2)
    assert bank.stats["compiled_calls"] == 2
    assert bank.stats["fallback_calls"] == 0
    assert cache[0].size() == 40

    # Rollback / trim keeps exact logical cursor (e.g. accept 1 of 4 -> trim 3).
    trimmed = cache[0].trim(3)
    assert trimmed == 3
    assert cache[0].size() == 37


def test_one_copy_resize_staging_and_draft_history_rollback_parity() -> None:
    # one_copy resize on INT8 QSACache grows directly in INT8 (zero dequant).
    c_i8 = _make_qsa_int8_cache(40, capacity=256)
    assert one_copy.qsa_buffers_short([c_i8], 512) is True
    bill = one_copy.resize_bill([c_i8], 512)
    assert bill is not None and bill > 0
    left = one_copy.resize_qsa_buffers([c_i8], 512)
    assert left == 0
    assert c_i8.kv_i8 is not None and c_i8.kv_i8.capacity == 512
    assert c_i8.kv.keys is None and c_i8.kv.values is None
    assert one_copy.held_qsa_rows([c_i8]) == 512

    # qsa_restore_staging handles INT8 QSACache directly along axis 1.
    c_stage = _make_qsa_int8_cache(240, capacity=256)
    plans = qsa_restore_staging.plan_restored_qsa_suffix([c_stage], suffix_tokens=40)
    assert len(plans) == 1
    assert plans[0].kv_capacity == 512
    report = qsa_restore_staging.apply_restored_qsa_stage(
        [c_stage],
        plans,
        allocate_zeros=lambda shape, dtype: mx.zeros(shape, dtype=dtype),
        materialize_cache=lambda caches: mx.eval(*caches[0].kv_i8.leaves()),
    )
    assert report.kv_promotions == 1
    assert c_stage.kv_i8.capacity == 512
    assert c_stage.kv.keys is None

    # Speculative round bookmark + rollback parity on INT8 trunk + BF16 draft history.
    trunk_i8 = _make_qsa_int8_cache(30, capacity=256)
    draft_bf16 = _make_qsa_dense_cache(29, capacity=256)
    snap_raw_before = np.asarray(trunk_i8.raw_keys[:, :30, :].astype(mx.float32)).copy()
    trunk_i8.begin_speculative_round()
    draft_bf16.begin_speculative_round()
    # Simulate 4 speculative rows appended, then 1 accepted (keep_tokens=1).
    trunk_i8.write_raw(mx.ones((1, 4, 128), dtype=mx.bfloat16) * 3.0)
    trunk_i8.kv.offset = 34
    draft_bf16.write_raw(mx.ones((1, 4, 128), dtype=mx.bfloat16) * 2.0)
    draft_bf16.kv.offset = 33
    trunk_i8.rollback_speculative_round(keep_tokens=1)
    draft_bf16.rollback_speculative_round(keep_tokens=1)
    assert trunk_i8.offset == 31
    assert draft_bf16.offset == 30
    assert draft_bf16.kv_i8 is None  # Draft head stays full-width BF16.
    assert trunk_i8.kv_i8 is not None
    assert np.array_equal(
        np.asarray(trunk_i8.raw_keys[:, :30, :].astype(mx.float32)),
        snap_raw_before,
    )


# ---------------------------------------------------------------------------
# 2. Synthetic QSA attention numerical accuracy (KL <= 0.002 vs BF16/FP16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name,np_dtype", [("bf16", np.float32), ("fp16", np.float16)])
def test_flash_next_sym_int8_qsa_numerical_accuracy_kl_bound(
    dtype_name: str,
    np_dtype: type,
) -> None:
    """Synthetic Flash-Next 24:2 d=256 dense & sparse rows-gather QSA accuracy vs reference."""
    rng = np.random.default_rng(42 if dtype_name == "bf16" else 99)
    hq, hkv, d = 24, 2, 256
    t_kv = 512
    q_len = 4
    scale = 1.0 / math.sqrt(d)

    q_fp = (rng.standard_normal((1, hq, q_len, d)) * 0.4).astype(np.float32)
    k_fp = (rng.standard_normal((1, hkv, t_kv, d)) * 0.4).astype(np.float32)
    v_fp = (rng.standard_normal((1, hkv, t_kv, d)) * 0.4).astype(np.float32)
    if np_dtype is np.float16:
        q_fp = q_fp.astype(np.float16).astype(np.float32)
        k_fp = k_fp.astype(np.float16).astype(np.float32)
        v_fp = v_fp.astype(np.float16).astype(np.float32)

    # Exact float32 causal attention reference for rows [t_kv - q_len .. t_kv - 1].
    gqa = hq // hkv
    k_rep = np.repeat(k_fp[0], gqa, axis=0)  # [Hq, T, D]
    v_rep = np.repeat(v_fp[0], gqa, axis=0)
    scores_ref = np.einsum("hqd,htd->hqt", q_fp[0], k_rep) * scale
    anchor = t_kv - q_len
    qpos = anchor + np.arange(q_len)[:, None]
    tpos = np.arange(t_kv)[None, :]
    scores_ref = np.where(tpos <= qpos, scores_ref, -1e9)
    scores_ref -= scores_ref.max(axis=-1, keepdims=True)
    probs_ref = np.exp(scores_ref)
    probs_ref /= probs_ref.sum(axis=-1, keepdims=True)
    out_ref = np.einsum("hqt,htd->hqd", probs_ref, v_rep)

    # Symmetric INT8 reference (exact kernel math via quantized=True).
    out_i8 = kva.kv_int8_attend_reference_np(
        q_fp,
        k_fp,
        v_fp,
        scale=scale,
        causal=True,
        anchor_pos=anchor,
        quantized=True,
        simulate_kernel=True,
    )[0]

    max_abs = float(np.max(np.abs(out_ref - out_i8)))
    cos_sim = float(
        np.sum(out_ref * out_i8)
        / (np.linalg.norm(out_ref) * np.linalg.norm(out_i8) + 1e-12)
    )
    assert max_abs < 0.02, f"dense {dtype_name} max_abs={max_abs}"
    assert cos_sim > 0.9998, f"dense {dtype_name} cos_sim={cos_sim}"

    # Softmax logit projection KL proxy (project attention output to vocab logits).
    proj = (rng.standard_normal((hq * d, 512)) / math.sqrt(hq * d)).astype(np.float32)
    logits_ref = out_ref.transpose(1, 0, 2).reshape(q_len, -1) @ proj
    logits_i8 = out_i8.transpose(1, 0, 2).reshape(q_len, -1) @ proj
    p = np.exp(logits_ref - logits_ref.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    q = np.exp(logits_i8 - logits_i8.max(axis=-1, keepdims=True))
    q /= q.sum(axis=-1, keepdims=True)
    kl_dense = float(np.mean(np.sum(p * np.log((p + 1e-12) / (q + 1e-12)), axis=-1)))
    assert kl_dense <= 0.002, f"dense {dtype_name} KL={kl_dense:.6f} > 0.002"

    # Sparse per-row tok_idx / tok_ok QSA rows-gather verification (K_sel = 64).
    k_sel = 64
    tok_idx = np.zeros((q_len, k_sel), dtype=np.int32)
    tok_ok = np.zeros((q_len, k_sel), dtype=bool)
    for r in range(q_len):
        picked = np.sort(rng.choice(anchor + r + 1, size=k_sel - 4, replace=False))
        tok_idx[r, : len(picked)] = picked
        tok_ok[r, : len(picked)] = True

    out_sparse_ref = kva.kv_int8_attend_tokens_reference_np(
        q_fp, k_fp, v_fp, tok_idx, tok_ok, scale=scale, quantized=False
    )[0]
    out_sparse_i8 = kva.kv_int8_attend_tokens_reference_np(
        q_fp, k_fp, v_fp, tok_idx, tok_ok, scale=scale, quantized=True
    )[0]
    sparse_max_abs = float(np.max(np.abs(out_sparse_ref - out_sparse_i8)))
    assert sparse_max_abs < 0.025, f"sparse {dtype_name} max_abs={sparse_max_abs}"

    s_logits_ref = out_sparse_ref.transpose(1, 0, 2).reshape(q_len, -1) @ proj
    s_logits_i8 = out_sparse_i8.transpose(1, 0, 2).reshape(q_len, -1) @ proj
    sp = np.exp(s_logits_ref - s_logits_ref.max(axis=-1, keepdims=True))
    sp /= sp.sum(axis=-1, keepdims=True)
    sq = np.exp(s_logits_i8 - s_logits_i8.max(axis=-1, keepdims=True))
    sq /= sq.sum(axis=-1, keepdims=True)
    kl_sparse = float(np.mean(np.sum(sp * np.log((sp + 1e-12) / (sq + 1e-12)), axis=-1)))
    assert kl_sparse <= 0.002, f"sparse {dtype_name} KL={kl_sparse:.6f} > 0.002"


# ---------------------------------------------------------------------------
# 3. Versioned SessionBank + codec.py v5 + SSD spill + strict isolation
# ---------------------------------------------------------------------------


def test_codec_v5_int8_qsa_roundtrip_staged_parity_and_prefix_decode() -> None:
    assert bank_codec.CODEC_SCHEMA_VERSION == 5
    assert KvLayout.QSA_SYM_INT8 == 5
    assert KvLayout.QSA_SYM_INT8.wire_name == "qsa_sym_int8"
    assert parse_kv_layout("qsa_sym_int8") == KvLayout.QSA_SYM_INT8

    # Blocked case: T=640 >= 2 * block_size (block_size=256) -> axis-1 tensor_blocks!
    cache_long = [_make_qsa_int8_cache(640, capacity=640, kv_dtype=mx.bfloat16, seed=7)]
    snap_long = snapshot_cache(cache_long)
    logits = mx.zeros((1, 16), dtype=mx.float32)

    enc_direct = bank_codec.encode_payload(
        cache_snapshot=snap_long,
        logits=logits,
        hidden=None,
        mtp_history_snapshot=None,
        block_size=256,
    )
    assert enc_direct.spec["codec_version"] == 5
    qsa_state_spec = enc_direct.spec["cache_snapshot"]["states"]["items"][0]
    assert qsa_state_spec["qsa_layout"] == "qsa_sym_int8_v1"
    for idx in range(5):
        leaf_spec = qsa_state_spec["items"][idx]
        assert leaf_spec["kind"] == "tensor_blocks"
        assert leaf_spec["axis"] == 1
        assert len(leaf_spec["blocks"]) == 3  # 256 + 256 + 128

    # Staged encode MUST produce identical spec and tensor bytes.
    staged = bank_codec.stage_payload(
        cache_snapshot=snap_long,
        logits=logits,
        hidden=None,
        mtp_history_snapshot=None,
        block_size=256,
    )
    enc_staged = bank_codec.encode_staged_payload(staged, consume=True)
    assert enc_staged.spec == enc_direct.spec
    assert enc_staged.tensors == enc_direct.tensors

    # Full decode round-trip restores exact INT8 arrays & meta_state.
    decoded_full = bank_codec.decode_payload(
        enc_direct.spec, lambda name: enc_direct.tensors[name]
    )
    assert decoded_full.codec_version == 5
    restored_full = [QSACache(4)]
    restore_cache(restored_full, decoded_full.cache_snapshot)
    assert restored_full[0].kv_i8 is not None
    assert restored_full[0].kv.keys is None
    assert restored_full[0].offset == 640
    assert restored_full[0].meta_state == ("qsa_sym_int8_v1", "bfloat16", "256")
    assert np.array_equal(
        np.asarray(restored_full[0].kv_i8.k_i8),
        np.asarray(cache_long[0].kv_i8.k_i8),
    )
    assert np.array_equal(
        np.asarray(restored_full[0].kv_i8.v_sc),
        np.asarray(cache_long[0].kv_i8.v_sc),
    )

    # Partial prefix decode (blocked T=640 -> prefix=300): reads only blocks 0..1!
    read_names: list[str] = []

    def _tracked_read(name: str) -> bytes:
        read_names.append(name)
        return enc_direct.tensors[name]

    decoded_prefix = bank_codec.decode_payload_prefix(
        enc_direct.spec,
        _tracked_read,
        cache_prefix_len=300,
    )
    # Block index 2 (tokens 512..640) must NOT be read for prefix=300.
    block2_names = {
        qsa_state_spec["items"][idx]["blocks"][2]["name"] for idx in range(5)
    }
    assert block2_names.isdisjoint(set(read_names))

    restored_prefix = [QSACache(4)]
    restore_cache(restored_prefix, decoded_prefix.cache_snapshot)
    assert restored_prefix[0].kv_i8 is not None
    assert restored_prefix[0].offset == 300
    assert restored_prefix[0].pooled_len == 300 // 4
    assert restored_prefix[0].meta_state == ("qsa_sym_int8_v1", "bfloat16", "256")
    assert np.array_equal(
        np.asarray(restored_prefix[0].kv_i8.k_i8[:, :300, :]),
        np.asarray(cache_long[0].kv_i8.k_i8[:, :300, :]),
    )

    # Short flat case: T=96 < 2 * block_size -> seq_axis=1 flat slice on prefix decode!
    cache_short = [_make_qsa_int8_cache(96, capacity=96, kv_dtype=mx.float16, seed=11)]
    snap_short = snapshot_cache(cache_short)
    enc_short = bank_codec.encode_payload(
        cache_snapshot=snap_short,
        logits=logits,
        hidden=None,
        mtp_history_snapshot=None,
        block_size=256,
    )
    decoded_short_pfx = bank_codec.decode_payload_prefix(
        enc_short.spec,
        lambda name: enc_short.tensors[name],
        cache_prefix_len=40,
    )
    restored_short = [QSACache(4)]
    restore_cache(restored_short, decoded_short_pfx.cache_snapshot)
    assert restored_short[0].offset == 40
    assert restored_short[0].kv_i8.capacity == 40
    assert restored_short[0].meta_state == ("qsa_sym_int8_v1", "float16", "256")
    assert np.array_equal(
        np.asarray(restored_short[0].kv_i8.k_i8),
        np.asarray(cache_short[0].kv_i8.k_i8[:, :40, :]),
    )


def test_session_bank_ram_ssd_isolation_rewind_and_zero_weakref_spill(
    tmp_path: Path,
) -> None:
    cold_dir = tmp_path / "ssd_cache"
    cold_tier = SessionBankColdTier(
        base_dir=cold_dir,
        mode="on",
        max_bytes=256 * 1024 * 1024,
        min_prefix_tokens=16,
    )
    bank_smode = SessionBank(
        max_entries=8,
        max_bytes=128 * 1024 * 1024,
        cold_tier=cold_tier,
        kv_layout="qsa_sym_int8",
        compute_mode="smode_std",
        execution_profile_digest="digest_smode_fn",
    )
    bank_lossless = SessionBank(
        max_entries=8,
        max_bytes=128 * 1024 * 1024,
        cold_tier=cold_tier,
        kv_layout="token_major",
        compute_mode="lossless",
        execution_profile_digest="digest_lossless_fn",
    )

    class _QsaBankRuntime:
        model_path = tmp_path / "flash-next"
        mtp_enabled = False

        def make_cache(self):
            return [QSACache(4)]

    rt = _QsaBankRuntime()
    tokens = list(range(100, 100 + 640))
    live_cache = [_make_qsa_int8_cache(640, capacity=640, seed=55)]
    orig_k_i8 = np.asarray(live_cache[0].kv_i8.k_i8).copy()
    logits = mx.zeros((1, 16), dtype=mx.float32)

    stored = bank_smode.put(
        runtime=rt,
        token_ids=tokens,
        cache=live_cache,
        logits=logits,
        hidden=None,
        session_id="sess_fn_smode",
        policy_fingerprint="fp_shared",
    )
    assert stored is not None
    assert stored.kv_layout == "qsa_sym_int8"
    assert stored.compute_mode == "smode_std"

    # Strict RAM isolation: Lossless bank lookup MUST miss the S-Mode INT8 entry.
    miss_res = bank_lossless.restore(
        rt,
        tokens + [999],
        session_id="sess_fn_smode",
        policy_fingerprint="fp_shared",
    )
    assert miss_res is None

    # RAM exact restore + lazy prefix rewind on exact logical cursor.
    from mtplx.session_bank import _lazy_rewind_trimmable_layer

    ok_rw, rw_state, rw_meta = _lazy_rewind_trimmable_layer(live_cache[0], 300)
    assert ok_rw is True
    assert rw_meta == ("qsa_sym_int8_v1", "bfloat16", "256")
    assert len(rw_state) == 6
    assert tuple(rw_state[0].shape) == (2, 300, 256)
    assert tuple(rw_state[1].shape) == (2, 300)

    hit_exact = bank_smode.restore(
        rt,
        tokens + [99999],
        session_id="sess_fn_smode",
        policy_fingerprint="fp_shared",
    )
    assert hit_exact is not None
    assert len(hit_exact.entry.token_ids) == 640
    assert hit_exact.cache[0].kv_i8 is not None
    assert hit_exact.cache[0].kv.keys is None
    assert hit_exact.cache[0].offset == 640
    assert np.array_equal(np.asarray(hit_exact.cache[0].kv_i8.k_i8), orig_k_i8)

    rewound = bank_smode.restore_entry_prefix_cache(
        rt,
        stored,
        300,
        mode="clone",
        session_id="sess_fn_smode",
    )
    assert rewound is not None
    rewound_cache = rewound[0]
    assert rewound_cache[0].kv_i8 is not None
    assert rewound_cache[0].kv.keys is None
    # restore_entry_prefix_cache rewinds to prefix_len - 1 so the boundary token
    # is re-evaluated to regenerate exact logits for position prefix_len.
    assert rewound_cache[0].offset == 299
    assert np.array_equal(
        np.asarray(rewound_cache[0].kv_i8.k_i8[:, :299, :]),
        orig_k_i8[:, :299, :],
    )

    # Spill to SSD via _ResumableSpillCodec and verify 0/2 snapshot weakrefs alive!
    snap_for_spill = snapshot_cache(live_cache)
    wref_snap = weakref.ref(snap_for_spill)
    wref_leaf = weakref.ref(snap_for_spill.states[0][0])
    spill_entry = SimpleNamespace(
        key="spill_fn_int8_key",
        token_ids=tuple(tokens),
        token_count=len(tokens),
        session_id="sess_fn_smode",
        template_hash="",
        draft_head_identity="",
        policy_fingerprint=stored.policy_fingerprint,
        bank_schema_version=stored.bank_schema_version,
        execution_profile_digest=stored.execution_profile_digest,
        kv_layout="qsa_sym_int8",
        compute_mode="smode_std",
        cache_snapshot=snap_for_spill,
        logits=logits,
        hidden=None,
        mtp_history_snapshot=None,
        gdn_boundaries=(),
        has_recurrent=False,
        pinned_boundary_positions=(),
        rotatable_pinned_positions=(),
        pinned_preamble=False,
        boundary_aux_state={},
        reply_fold_snapshots={},
        cache_nbytes=int(live_cache[0].nbytes),
    )
    cold_tier.spill_entry(spill_entry)
    spill_entry.cache_snapshot = None
    del snap_for_spill
    del spill_entry
    # Must release immediately without requiring cyclic GC (0 refs alive).
    assert wref_snap() is None
    assert wref_leaf() is None

    # Flush async bank_smode.put SSD write before cold-bank restore assertions.
    assert cold_tier.flush(timeout_s=5.0) is True

    # Fresh S-Mode bank (empty RAM) restores directly from SSD; fresh Lossless bank misses!
    bank_smode_cold = SessionBank(
        max_entries=8,
        max_bytes=128 * 1024 * 1024,
        cold_tier=cold_tier,
        kv_layout="qsa_sym_int8",
        compute_mode="smode_std",
        execution_profile_digest="digest_smode_fn",
    )
    bank_lossless_cold = SessionBank(
        max_entries=8,
        max_bytes=128 * 1024 * 1024,
        cold_tier=cold_tier,
        kv_layout="token_major",
        compute_mode="lossless",
        execution_profile_digest="digest_lossless_fn",
    )
    cold_miss = bank_lossless_cold.restore(
        rt,
        tokens + [999],
        session_id="sess_fn_smode",
        policy_fingerprint="fp_shared",
    )
    assert cold_miss is None

    cold_hit = bank_smode_cold.restore(
        rt,
        tokens + [999],
        session_id="sess_fn_smode",
        policy_fingerprint="fp_shared",
    )
    assert cold_hit is not None
    assert cold_hit.ssd_cache_hit is True
    assert len(cold_hit.entry.token_ids) == 640
    cold_target = cold_hit.cache
    assert cold_target[0].kv_i8 is not None
    assert cold_target[0].kv.keys is None
    assert cold_target[0].offset == 640
    assert np.array_equal(np.asarray(cold_target[0].kv_i8.k_i8), orig_k_i8)
    gc.collect()


# ---------------------------------------------------------------------------
# 4. Phase-specific peak gate & exact 4.969 GiB @ 256K memory pricing
# ---------------------------------------------------------------------------


def test_flash_next_int8_qsa_exact_memory_pricing_and_phase_peak_gate() -> None:
    ctx_256k = 262_144
    assert qsa_sym_int8_kv_bytes_per_token_from_config(FLASH_NEXT_CONFIG) == 12_480
    assert (
        qsa_aux_bytes_per_token_from_config(
            FLASH_NEXT_CONFIG,
            compute_mode="smode_std",
            kv_mode="qsa_sym_int8",
        )
        == 7_872
    )

    peaks = plan_qsa_kv_phase_peaks(
        FLASH_NEXT_CONFIG,
        context_tokens=ctx_256k,
        lanes=1,
        compute_mode="smode_std",
        kv_mode="qsa_sym_int8",
    )
    assert peaks.sym_int8_active is True
    assert peaks.trunk_bf16_bytes_per_token == 24_576
    assert peaks.trunk_int8_bytes_per_token == 12_480
    assert peaks.aux_and_draft_bytes_per_token == 7_872
    assert peaks.steady_decode_bytes_per_token == 20_352
    assert peaks.cold_prefill_bytes_per_token == 32_448
    assert peaks.steady_decode_bytes == 5_335_154_688  # 4.96875 GiB (4.969 GiB)
    assert peaks.warm_restore_bytes == 5_335_154_688
    assert peaks.handback_bytes == 5_335_154_688
    assert peaks.cold_prefill_bytes == 8_506_048_512  # 7.921875 GiB (7.922 GiB)
    assert peaks.savings_vs_bf16_bytes == 3_170_893_824  # 2.953125 GiB (2.953 GiB)
    assert round(peaks.steady_decode_bytes / GIB, 3) == 4.969
    assert round(peaks.cold_prefill_bytes / GIB, 3) == 7.922
    assert round(peaks.savings_vs_bf16_bytes / GIB, 3) == 2.953
    assert peaks.layer_conversion_overlap_bytes_per_token == 1_040
    assert peaks.cold_prefill_conversion_peak_bytes == 8_506_048_512 + 1_040 * ctx_256k

    # Phase-specific gate: 6 GiB KV budget admits steady decode / warm restore
    # (4.969 GiB) while refusing cold dense prefill (7.922 GiB) & conversion (8.176 GiB).
    six_gib = 6 * GIB
    assert peaks.phase_admitted("steady_decode", available_kv_bytes=six_gib) is True
    assert peaks.phase_admitted("warm_restore", available_kv_bytes=six_gib) is True
    assert peaks.phase_admitted("handback", available_kv_bytes=six_gib) is True
    assert peaks.phase_admitted("cold_prefill", available_kv_bytes=six_gib) is False
    assert peaks.phase_admitted("conversion", available_kv_bytes=six_gib) is False

    # Concurrent lanes > 1 NEVER credit packed INT8 (BatchedQSACache stays dense BF16).
    peaks_batch = plan_qsa_kv_phase_peaks(
        FLASH_NEXT_CONFIG,
        context_tokens=ctx_256k,
        lanes=2,
        compute_mode="smode_std",
        kv_mode="qsa_sym_int8",
    )
    assert peaks_batch.sym_int8_active is False
    assert peaks_batch.steady_decode_bytes == 2 * 8_506_048_512

    # Unified admission on a 128 GiB Mac with 77.3 GiB Flash-Next pack admits full 256K!
    weights_77g = int(77.3 * GIB)
    profile_smode = ModelMemoryProfile(
        config=FLASH_NEXT_CONFIG,
        model_weights_bytes=weights_77g,
        compute_mode="smode_std",
        kv_layout="qsa_sym_int8",
        kv_mode="qsa_sym_int8",
        has_mtp=True,
    )
    profile_lossless = ModelMemoryProfile(
        config=FLASH_NEXT_CONFIG,
        model_weights_bytes=weights_77g,
        compute_mode="lossless",
        kv_layout="token_major",
        has_mtp=True,
    )
    adm_smode = plan_unified_admission(
        total_ram_bytes=128 * GIB,
        model_profile=profile_smode,
        context_len=ctx_256k,
        lanes=1,
    )
    adm_lossless = plan_unified_admission(
        total_ram_bytes=128 * GIB,
        model_profile=profile_lossless,
        context_len=ctx_256k,
        lanes=1,
    )
    assert adm_smode.admitted is True
    assert adm_smode.kv_bytes_per_token_effective == 12_480
    assert adm_smode.qsa_aux_bytes_per_token == 7_872
    assert adm_smode.committed_kv_bytes + adm_smode.committed_qsa_aux_bytes == 5_335_154_688
    assert adm_lossless.committed_kv_bytes + adm_lossless.committed_qsa_aux_bytes == 8_506_048_512
    assert (
        (adm_lossless.committed_kv_bytes + adm_lossless.committed_qsa_aux_bytes)
        - (adm_smode.committed_kv_bytes + adm_smode.committed_qsa_aux_bytes)
        == 3_170_893_824
    )
    # Total projected peak also saves on the 1-page (256-token) COW tail.
    assert (
        adm_lossless.total_projected_peak_bytes - adm_smode.total_projected_peak_bytes
        == 3_170_893_824 + 12_096 * 256
    )

    # Phase="cold_prefill" charges dense BF16 even on the S-Mode profile!
    adm_cold = plan_unified_admission(
        total_ram_bytes=128 * GIB,
        model_profile=profile_smode,
        context_len=ctx_256k,
        lanes=1,
        phase="cold_prefill",
    )
    assert adm_cold.kv_bytes_per_token_effective == 24_576
    assert adm_cold.committed_kv_bytes + adm_cold.committed_qsa_aux_bytes == 8_506_048_512

    # lanes=2 charges full BF16 per slot!
    adm_2lane = plan_unified_admission(
        total_ram_bytes=128 * GIB,
        model_profile=profile_smode,
        context_len=32_768,
        lanes=2,
    )
    assert adm_2lane.kv_bytes_per_token_effective == 24_576

    # Server _admission_geometry splits steady INT8 residency vs cold dense prefill peak.
    mem_plan = plan_memory(
        total_ram_bytes=128 * GIB,
        model_weights_bytes=weights_77g,
        kv_bytes_per_token=24_576,
        aux_bytes_per_token=7_872,
        compute_mode="smode_std",
        kv_mode="qsa_sym_int8",
        model_max_context=ctx_256k,
    )
    assert mem_plan.kv_bytes_per_token_effective == 12_480
    assert mem_plan.context_window_fit >= ctx_256k
    geom = srv._admission_geometry(SimpleNamespace(memory_plan=mem_plan, runtime=None))
    assert geom.resident_bytes_per_token == 20_352
    assert geom.paged_bytes_per_token == 20_352
    assert geom.live_bytes_per_token == 32_448


# ---------------------------------------------------------------------------
# 5. S-Mode opt-in unlock, 3-surface parity & descriptors.py:1646 untouched
# ---------------------------------------------------------------------------


def test_smode_unlock_lossless_protection_3_surface_parity_and_descriptors_untouched(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from mtplx import cli

    # Flash-Next S-Mode unlocks on M1-M5 (both non-NAX and NAX).
    for fam in ("qwen4_exp", "qwen4_exp_text"):
        assert fs.smode_qsa_kv_int8_enabled(fam, compute_mode="smode_std", capabilities=(), env={}) is True
        assert (
            fs.smode_qsa_kv_int8_enabled(
                fam, compute_mode="smode_std", capabilities=(fs.TENSOR_UNIT_GPU,), env={}
            )
            is True
        )
        # Lossless MUST stay False even when low-level MTPLX_QSA_KV_INT8=1 is exported!
        assert (
            fs.smode_qsa_kv_int8_enabled(
                fam,
                compute_mode="lossless",
                capabilities=(fs.TENSOR_UNIT_GPU,),
                env={"MTPLX_QSA_KV_INT8": "1"},
            )
            is False
        )
        # Dense concurrent batching stays BF16.
        assert (
            fs.smode_qsa_kv_int8_enabled(
                fam, compute_mode="smode_std", route="batched_qsa", env={}
            )
            is False
        )
        # Kill switches cleanly disable.
        assert (
            fs.smode_qsa_kv_int8_enabled(
                fam, compute_mode="smode_std", kv_quant="off", env={}
            )
            is False
        )
        assert (
            fs.smode_qsa_kv_int8_enabled(
                fam, compute_mode="smode_std", env={"MTPLX_QSA_KV_INT8": "0"}
            )
            is False
        )
        # smode_env_stamp unlocks Flash-Next on both non-NAX and NAX; lossless stays {}.
        assert fs.smode_env_stamp(fam, compute_mode="lossless", env={}) == {}
        st_non_nax = fs.smode_env_stamp(fam, compute_mode="smode_std", capabilities=(), env={})
        assert st_non_nax["MTPLX_QSA_KV_INT8"] == "1"
        st_nax = fs.smode_env_stamp(
            fam, compute_mode="smode_std", capabilities=(fs.TENSOR_UNIT_GPU,), env={}
        )
        assert st_nax["MTPLX_QSA_KV_INT8"] == "1"

    # Server kv_layout + profile digest + session fingerprint strict isolation with MTPLX_*={}.
    monkeypatch.delenv("MTPLX_QSA_KV_INT8", raising=False)
    monkeypatch.delenv("MTPLX_SMODE_KV_QUANT", raising=False)
    assert (
        srv._default_kv_layout_for_compute_mode(ComputeMode.SMODE_STANDARD, family="qwen4_exp")
        == KvLayout.QSA_SYM_INT8
    )
    assert (
        srv._default_kv_layout_for_compute_mode(ComputeMode.LOSSLESS, family="qwen4_exp")
        == KvLayout.TOKEN_MAJOR
    )
    dig_smode = srv._compute_server_profile_digest(
        model_path="/models/Flash-Next",
        backend_id="qwen4_exp",
        compute_mode=ComputeMode.SMODE_STANDARD,
    )
    dig_lossless = srv._compute_server_profile_digest(
        model_path="/models/Flash-Next",
        backend_id="qwen4_exp",
        compute_mode=ComputeMode.LOSSLESS,
    )
    assert dig_smode != dig_lossless

    # 3-surface parity: --smode alias matches --s-mode on both cli.py and openai.parse_args.
    monkeypatch.setenv("HOME", str(tmp_path))
    model_dir = tmp_path / "flash_next_pack"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(FLASH_NEXT_CONFIG), encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"\x08\x00\x00\x00\x00\x00\x00\x00{}")
    rc = cli.main(["serve", "--model", str(model_dir), "--smode", "--dry-run", "--json"])
    assert rc == 0
    payload_smode = json.loads(capsys.readouterr().out)
    assert payload_smode["compute_mode"] == "smode_std"
    assert "--s-mode" in payload_smode["argv"]

    srv_args = srv.parse_args(["--model", str(model_dir), "--smode"])
    assert parse_compute_mode(srv_args.s_mode) == ComputeMode.SMODE_STANDARD
    srv_args_default = srv.parse_args(["--model", str(model_dir)])
    assert parse_compute_mode(srv_args_default.s_mode) == ComputeMode.LOSSLESS

    # Swift MTPLXApp parity check: ComputeMode supports Flash-Next S-Mode, and
    # MTPLXKVQuant is NOT offered for qwen4_exp (so App never emits --kv-quant off).
    repo_root = Path(__file__).resolve().parents[1]
    compute_swift = (
        repo_root
        / "apps/MTPLXApp/Sources/MTPLXAppCore/Models/ComputeMode.swift"
    ).read_text(encoding="utf-8")
    controls_swift = (
        repo_root
        / "apps/MTPLXApp/Sources/MTPLXAppCore/Models/ModelControls.swift"
    ).read_text(encoding="utf-8")
    assert "Qwen4Family.flashNext" in compute_swift
    assert "qwen4_exp" not in controls_swift.split("enum MTPLXKVQuant")[1].split("}")[0]

    # CRITICAL CONTRACT: descriptors.py:1646 remains 100% UNTOUCHED (supported=False).
    policy = descriptors.kv_quant_policy_for_model(
        model_ref="Qwen3.8-Flash-Next-MTPLX-Bare-Speed",
    )
    assert policy.supported is False
    reason = policy.disabled_reason or ""
    assert "Flash-Next" in reason
    assert "12 of 48" in reason


def test_fixed_m4_promotion_bill_conversion_overlap_vs_warm_int8_adoption() -> None:
    from mtplx.generation import (
        _qwen4_fixed_m4_promotion_bill,
        _qwen4_fixed_m4_promotion_bytes_per_token,
    )

    rt = SimpleNamespace(
        model=SimpleNamespace(
            args=SimpleNamespace(
                layer_types=["linear_attention"] * 36 + ["full_attention"] * 12,
                num_key_value_heads=2,
                head_dim=256,
                indexer_head_dim=128,
                indexer_compress_ratio=4,
            )
        )
    )
    assert _qwen4_fixed_m4_promotion_bytes_per_token(rt, qsa_kv_int8=False) == 28_416
    assert _qwen4_fixed_m4_promotion_bytes_per_token(rt, qsa_kv_int8=True) == 16_320

    plan = FixedM4CapacityPlan(reserve_tokens=256, bucket=0, dense_bucket=0)
    dense_held = [_make_qsa_dense_cache(200, capacity=512)]
    int8_held = [_make_qsa_int8_cache(200, capacity=512)]

    # Cold dense prefill -> S-Mode INT8 promotion bills layer-by-layer conversion
    # overlap (~1 packed INT8 layer, matching memory_plan) rather than 12x full copy.
    how_cold, bill_cold, rows_cold = _qwen4_fixed_m4_promotion_bill(
        rt, 200, plan, 512, dense_held, 512, 16_320, qsa_kv_int8=True
    )
    assert how_cold == "convert_int8"
    assert rows_cold == 512
    assert bill_cold == 512 * 1_040

    # Warm INT8 cache -> S-Mode INT8 promotion adopts directly with ZERO allocation!
    how_warm, bill_warm, rows_warm = _qwen4_fixed_m4_promotion_bill(
        rt, 200, plan, 512, int8_held, 512, 16_320, qsa_kv_int8=True
    )
    assert how_warm == "adopted"
    assert rows_warm == 512
    assert bill_warm == 0


def test_session_bank_int8_reference_lease_and_interrupted_spill_zero_weakrefs(
    tmp_path: Path,
) -> None:
    cold_dir = tmp_path / "ssd_interrupt"
    cold_tier = SessionBankColdTier(
        base_dir=cold_dir,
        mode="on",
        max_bytes=256 * 1024 * 1024,
        min_prefix_tokens=16,
    )
    bank = SessionBank(
        max_entries=4,
        max_bytes=128 * 1024 * 1024,
        cold_tier=cold_tier,
        kv_layout="qsa_sym_int8",
        compute_mode="smode_std",
        execution_profile_digest="digest_lease_int8",
    )

    class _LeaseRuntime:
        model_path = tmp_path / "flash-next"
        mtp_enabled = False

        def make_cache(self):
            return [QSACache(4)]

    rt = _LeaseRuntime()
    tokens = list(range(1000, 1000 + 640))
    live_cache = [_make_qsa_int8_cache(640, capacity=640, seed=77)]
    orig_bank = live_cache[0].kv_i8
    logits = mx.zeros((1, 16), dtype=mx.float32)

    stored = bank.put(
        runtime=rt,
        token_ids=tokens,
        cache=live_cache,
        logits=logits,
        hidden=None,
        keep_live_ref=True,
        session_id="sess_lease",
        policy_fingerprint="fp_lease",
    )
    assert stored is not None

    # One-copy reference lease hands back the exact SymInt8KVBank without copying.
    leased = bank.restore(
        rt,
        tokens + [5555],
        mode="reference",
        session_id="sess_lease",
        policy_fingerprint="fp_lease",
    )
    assert leased is not None
    assert leased.cache[0].kv_i8 is orig_bank
    assert leased.cache[0].offset == 640

    # Interrupted spill of 4-leaf INT8 snapshot MUST retain 0/4 weakrefs without GC.
    snap = snapshot_cache(live_cache)
    wrefs = [
        weakref.ref(snap),
        weakref.ref(snap.states[0][0]),
        weakref.ref(snap.states[0][1]),
        weakref.ref(snap.states[0][2]),
    ]
    abort_calls = {"n": 0}

    def _abort_mid_spill() -> bool:
        abort_calls["n"] += 1
        return abort_calls["n"] >= 3

    entry_obj = SimpleNamespace(
        key="spill_abort_int8",
        token_ids=tuple(tokens),
        token_count=len(tokens),
        session_id="sess_lease",
        template_hash="",
        draft_head_identity="",
        policy_fingerprint=stored.policy_fingerprint,
        bank_schema_version=stored.bank_schema_version,
        execution_profile_digest=stored.execution_profile_digest,
        kv_layout="qsa_sym_int8",
        compute_mode="smode_std",
        cache_snapshot=snap,
        logits=logits,
        hidden=None,
        mtp_history_snapshot=None,
        gdn_boundaries=(),
        has_recurrent=False,
        pinned_boundary_positions=(),
        rotatable_pinned_positions=(),
        pinned_preamble=False,
        boundary_aux_state={},
        reply_fold_snapshots={},
        cache_nbytes=int(live_cache[0].nbytes),
    )
    cold_tier.foreground_busy = _abort_mid_spill
    with pytest.raises(bank_codec.ColdEncodeInterrupted):
        cold_tier.spill_entry(entry_obj, raise_on_yield=True)
    cold_tier.foreground_busy = None
    entry_obj.cache_snapshot = None
    del snap
    del entry_obj
    alive = sum(1 for ref in wrefs if ref() is not None)
    assert alive == 0, f"expected 0/4 weakrefs alive after interrupted spill, got {alive}/4"


def test_fixed_m4_7_leaf_dispatch_state_refs_restore_and_native_geometry() -> None:
    from mlx_lm.models.cache import ArraysCache

    qsa_i8 = TensorOffsetQSACache.from_qsa_cache(
        _make_qsa_int8_cache(64, capacity=256), reserve_tokens=16, kv_int8=True
    )
    gdn = ArraysCache(size=2)
    gdn[0] = mx.zeros((1, 4, 8), dtype=mx.float32)
    gdn[1] = mx.zeros((1, 4, 8), dtype=mx.float32)
    mx.eval(gdn[0], gdn[1])

    rt = SimpleNamespace(
        qwen4_fixed_m4_compiled_verify=False,
        dense_verify_default=False,
        model=SimpleNamespace(model=SimpleNamespace(layers=[])),
    )
    bank = CompiledVerifyBank(rt, max_verify_len=4, capture_backend="stock", qsa_kv_int8=True)
    kv_layout = FixedM4KVLayout.for_entries([qsa_i8])
    assert kv_layout.mode == "sym_int8"
    assert kv_layout.leaves_per_layer == 7
    assert kv_layout.adopt_in_place is True

    bank._fixed_m4_dispatch = {
        "state_plan": [
            (VERIFY_SPEC_KIND_QSA, qsa_i8, 7),
            (VERIFY_SPEC_KIND_GDN, gdn, 2),
        ],
        "qsa_entries": (qsa_i8,),
        "kv_layout": kv_layout,
        "hidden_variant": "post_norm",
        "donate": True,
        "capacity": 256,
        "rope_args": (),
        "read_plan": None,
        "deferred_gdn": False,
        "aux_route": "staged_sidecar",
        "aux_inputs": "host_ledger",
        "kv_gather": "stock",
        "boundary": "both",
        "state_leaves": 9,
        "capture_leaves": 0,
        "base_offset": 64,
        "dense_capacity": 256,
        "growth_tokens": 256,
        "capacity_bucket": 0,
        "rope_delta": None,
    }
    bank._native_site = SimpleNamespace(
        quiet_start=lambda *_a, **_kw: False,
        report=lambda **_kw: {},
    )

    # _fixed_m4_state_leaves returns all 7 QSA leaves + 2 GDN leaves = 9 leaves.
    leaves = bank._fixed_m4_state_leaves()
    assert len(leaves) == 9
    assert leaves[0] is qsa_i8.kv_i8.k_i8
    assert leaves[4] is qsa_i8.kv.cache[2]

    # _fixed_m4_state_refs / _restore_fixed_m4_state round-trips all 7 leaves on failure.
    saved = bank._fixed_m4_state_refs()
    orig_k_i8 = qsa_i8.kv_i8.k_i8
    qsa_i8.kv_i8.k_i8 = mx.zeros_like(orig_k_i8)
    qsa_i8.kv.offset = 99
    bank._restore_fixed_m4_state(saved)
    assert qsa_i8.kv_i8.k_i8 is orig_k_i8
    assert qsa_i8.size() == 64

    # _native_geometry stamps qsa_kv_int8 so ReplaySite never aliases 5-leaf BF16 with 7-leaf INT8.
    geom_i8, _quiet = bank._native_geometry(bank._fixed_m4_dispatch, 4, 64, verify_round=True)
    assert "qsa_kv_int8" in geom_i8

    # to_dict exports FixedM4KVLayout receipt cleanly.
    receipt = bank.to_dict()
    assert receipt["fixed_m4"]["kv_layout"]["mode"] == "sym_int8"
    assert receipt["fixed_m4"]["kv_layout"]["leaves_per_layer"] == 7
    assert receipt["fixed_m4"]["kv_layout"]["draft_head_quant"] == "bf16"


# ---------------------------------------------------------------------------
# 6. Round-1 review blocker regressions (P0 #1-#2, P1 #3-#5)
# ---------------------------------------------------------------------------


def test_p0_1_fixed_m4_real_runtime_family_resolution_and_7_leaf_verification(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Real MTPLXRuntime resolves Flash-Next vs Qwen4-35B cleanly; mismatch declines explicitly."""
    from mlx_lm.models.cache import ArraysCache
    from mtplx import generation as gen
    from mtplx.kernels import launch_cuts
    from mtplx.runtime import MTPContract, MTPLXRuntime

    ta_fn = qwen4_exp.TextArgs.from_dict({**FLASH_NEXT_CONFIG, "model_type": "qwen4_exp_text"})
    rt_fn = MTPLXRuntime(
        SimpleNamespace(language_model=SimpleNamespace(args=ta_fn)),
        None,
        tmp_path / "Qwen3.8-Flash-Next-MTPLX-Bare-Speed",
        True,
        MTPContract(),
    )
    rt_fn.compute_mode = ComputeMode.SMODE_STANDARD
    rt_fn.qwen4_fixed_m4_compiled_verify = True
    sess_fn = gen._SModeRequestSession(rt_fn, ComputeMode.SMODE_STANDARD, prompt_len=4096, max_tokens=256)
    assert gen._fixed_m4_runtime_family(rt_fn, sess_fn) == "qwen4_exp"
    assert gen._fixed_m4_runtime_family(rt_fn, None) == "qwen4_exp_text"
    assert (
        fs.smode_qsa_kv_int8_enabled(
            gen._fixed_m4_runtime_family(rt_fn, sess_fn),
            compute_mode=ComputeMode.SMODE_STANDARD,
            capabilities=(),
            route="fixed_m4_solo",
            env={"MTPLX_QSA_KV_INT8": "1"},
        )
        is True
    )
    assert (
        fs.smode_qsa_kv_int8_enabled(
            gen._fixed_m4_runtime_family(rt_fn, sess_fn),
            compute_mode=ComputeMode.SMODE_STANDARD,
            capabilities=(fs.TENSOR_UNIT_GPU,),
            route="fixed_m4_solo",
            env={"MTPLX_SMODE_KV_QUANT": "off", "MTPLX_QSA_KV_INT8": "0"},
        )
        is False
    )

    # Qwen4-35B-A3B keeps its separate block-drafter policy (never opt into Flash-Next fixed_m4_solo).
    moe_cfg = {**FLASH_NEXT_CONFIG, "model_type": "qwen4_moe_text", "indexer_head_dim": 256}
    ta_moe = qwen4_exp.TextArgs.from_dict(moe_cfg)
    rt_moe = MTPLXRuntime(
        SimpleNamespace(language_model=SimpleNamespace(args=ta_moe)),
        None,
        tmp_path / "Qwen4-35B-A3B-MTPLX-Optimized-Quality",
        True,
        MTPContract(),
    )
    sess_moe = gen._SModeRequestSession(rt_moe, ComputeMode.SMODE_STANDARD, prompt_len=4096, max_tokens=256)
    assert gen._fixed_m4_runtime_family(rt_moe, sess_moe) == "qwen4_moe"
    assert (
        fs.smode_qsa_kv_int8_enabled(
            gen._fixed_m4_runtime_family(rt_moe, sess_moe),
            compute_mode=ComputeMode.SMODE_STANDARD,
            capabilities=(fs.TENSOR_UNIT_GPU,),
            route="fixed_m4_solo",
            env={"MTPLX_QSA_KV_INT8": "auto"},
        )
        is False
    )
    # Block-drafter route on Qwen4-35B NAX remains enabled.
    assert (
        fs.smode_qsa_kv_int8_enabled(
            "qwen4_moe",
            compute_mode=ComputeMode.SMODE_STANDARD,
            capabilities=(fs.TENSOR_UNIT_GPU,),
            env={"MTPLX_QSA_KV_INT8": "auto"},
        )
        is True
    )

    # Post-promotion 7-leaf verification: dense QSA cache inside qsa_kv_int8=True bank declines explicitly.
    class _DenseStubRuntime:
        qwen4_fixed_m4_compiled_verify = False
        dense_verify_default = False
        model = SimpleNamespace(model=SimpleNamespace(layers=[]))

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        dense_qsa = _make_qsa_dense_cache(32, capacity=256)
        gdn = ArraysCache(size=2)
        gdn[0] = mx.zeros((1, 4, 8), dtype=mx.float32)
        gdn[1] = mx.zeros((1, 4, 8), dtype=mx.float32)
        mx.eval(gdn[0], gdn[1])
        bank = CompiledVerifyBank(_DenseStubRuntime(), max_verify_len=4, capture_backend="stock", qsa_kv_int8=True)
        bank.permanent_eager = False
        bank.permanent_eager_reason = None
        before_declined = int(
            (launch_cuts._DECLINED.get("qsa_kv_int8_verify") or {}).get(
                "qsa_kv_int8_promotion_mismatch", 0
            )
        )
        reason = bank._fallback_reason(mx.array([[1, 2, 3, 4]], dtype=mx.int32), [dense_qsa, gdn], True)
        assert reason == "qsa_kv_int8_promotion_mismatch"
        after_declined = int(
            (launch_cuts._DECLINED.get("qsa_kv_int8_verify") or {}).get(
                "qsa_kv_int8_promotion_mismatch", 0
            )
        )
        assert after_declined == before_declined + 1
    finally:
        mx.set_default_device(prev_dev)


def test_p0_2_honest_payload_layout_stamp_and_zero_silent_zerofill_in_dense_batch(
    tmp_path: Path,
) -> None:
    """Packed INT8 stays isolated from dense batch restore and BatchedQSACache never zero-fills."""
    bank = SessionBank(
        max_entries=8,
        max_bytes=128 * 1024 * 1024,
        kv_layout="qsa_sym_int8",
        compute_mode="smode_std",
        execution_profile_digest="matched",
    )

    def _factory():
        return [QSACache(4)]

    rt = SimpleNamespace(
        model_path=tmp_path / "flash-next",
        mtp_enabled=True,
        model=SimpleNamespace(make_cache=_factory, make_mtp_cache=_factory),
    )
    state = SimpleNamespace(
        runtime=rt,
        args=srv.parse_args(["--model", str(rt.model_path), "--smode"]),
        compute_mode=ComputeMode.SMODE_STANDARD,
        template_hash="t",
        draft_head_identity=None,
        mtp_batch_lane=None,
    )
    driver = srv._Qwen4BatchedExecutionDriver(state, rt.model, SimpleNamespace(mtp=True))
    slot = SimpleNamespace(
        slot_id=0,
        metadata={
            "session_id": "s-p02",
            "generation_kwargs": {
                "session_policy_fingerprint": "template=t;qsa_kv_quant=sym-int8",
                "generation_mode": "mtp",
            },
        },
        prompt_len=64,
    )
    identity = driver._session_bank_identity(slot)
    assert identity.get("kv_layout") == "token_major"

    toks = list(range(100, 164))
    live_i8 = _make_qsa_int8_cache(64, capacity=256)
    handback = TensorOffsetQSACache.from_qsa_cache(live_i8, reserve_tokens=16, kv_int8=True).demote(
        keep_capacity=True
    )
    peer_dense = _make_qsa_dense_cache(64, capacity=256)
    draft_dense = [_make_qsa_dense_cache(63, capacity=256)]

    # Packed INT8 publication stamps qsa_sym_int8 even when identity requests token_major.
    packed_entry = bank.put(
        runtime=rt,
        token_ids=toks,
        cache=[handback],
        logits=mx.zeros((1, 16)),
        hidden=mx.ones((1, 1, 16)),
        mtp_history_snapshot=snapshot_cache(draft_dense),
        **identity,
    )
    assert packed_entry is not None
    assert packed_entry.kv_layout == "qsa_sym_int8"

    # Dense batch restore fails closed to clean cold miss BEFORE crediting prefix tokens.
    restored, matched = driver._restore_v3_best_prefix(
        slot=slot,
        slot_state=SimpleNamespace(extra={}),
        runtime=rt,
        keys=toks,
        bank=bank,
        slot_has_mtp=True,
        identity=identity,
    )
    assert restored is None and matched == 0
    # Even without kv_layout in identity, _validated_restored_prefix_len rejects packed kv_i8.
    fake_restored = SimpleNamespace(cache=[handback], restored_tokens=64, entry=packed_entry)
    assert (
        driver._validated_restored_prefix_len(fake_restored, keys=toks, max_prompt_len=64) == 0
    )

    # Dense 4-leaf publication stamps token_major (never qsa_sym_int8) and restores cleanly.
    dense_toks = toks + [42]
    dense_entry = bank.put(
        runtime=rt,
        token_ids=dense_toks,
        cache=[_make_qsa_dense_cache(65, capacity=256)],
        logits=mx.zeros((1, 16)),
        hidden=mx.ones((1, 1, 16)),
        mtp_history_snapshot=snapshot_cache([peer_dense]),
        **identity,
    )
    assert dense_entry is not None
    assert dense_entry.kv_layout == "token_major"
    slot_dense = SimpleNamespace(slot_id=1, metadata=slot.metadata, prompt_len=65)
    r_dense, n_dense = driver._restore_v3_best_prefix(
        slot=slot_dense,
        slot_state=SimpleNamespace(extra={}),
        runtime=rt,
        keys=dense_toks,
        bank=bank,
        slot_has_mtp=True,
        identity=identity,
    )
    assert r_dense is not None and n_dense == 65 and r_dense.cache[0].kv_i8 is None

    # BatchedQSACache initial merge (mixed AND all-packed) + append NEVER zero-fills packed rows.
    ref_k, ref_v = handback.kv_i8.dequant_slice(0, 64, mx.bfloat16)
    mx.eval(ref_k, ref_v)
    merged_mixed = qwen4_exp.BatchedQSACache.from_single_caches([handback, peer_dense])
    mx.eval(merged_mixed.keys, merged_mixed.values)
    assert np.allclose(
        np.asarray(merged_mixed.keys[0:1, :, :64, :].astype(mx.float32)),
        np.asarray(ref_k.astype(mx.float32)),
    )
    assert np.allclose(
        np.asarray(merged_mixed.values[0:1, :, :64, :].astype(mx.float32)),
        np.asarray(ref_v.astype(mx.float32)),
    )
    assert np.count_nonzero(np.asarray(merged_mixed.keys[1, :, :64, :].astype(mx.float32))) > 0

    merged_all_packed = qwen4_exp.BatchedQSACache.from_single_caches([handback])
    mx.eval(merged_all_packed.keys, merged_all_packed.values)
    assert np.count_nonzero(np.asarray(merged_all_packed.keys[0, :, :64, :].astype(mx.float32))) > 0
    assert np.count_nonzero(np.asarray(merged_all_packed.values[0, :, :64, :].astype(mx.float32))) > 0

    appended = qwen4_exp.BatchedQSACache.from_single_caches([peer_dense]).append_single_caches([handback])
    mx.eval(appended.keys, appended.values)
    assert np.allclose(
        np.asarray(appended.keys[1:2, :, :64, :].astype(mx.float32)),
        np.asarray(ref_k.astype(mx.float32)),
    )


def test_p1_3_per_layer_conversion_gate_and_no_phantom_kv_discount(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """256K fixed-M4 conversion bills 1 layer (~0.254 GiB) and --kv-quant off / Inkling keep full width."""
    from unittest.mock import patch

    from mtplx import generation as gen, memory_plan as mp, one_copy

    # 1. --smode --kv-quant off & Inkling S-Mode keep full raw KV bytes per token.
    monkeypatch.setenv("MTPLX_SMODE_KV_QUANT", "off")
    monkeypatch.setenv("MTPLX_QSA_KV_INT8", "0")
    for fam, raw_bpt in (("qwen4_exp", 24_576), ("qwen4_moe", 20_480), ("inkling2", 32_768)):
        layout = srv._default_kv_layout_for_compute_mode(ComputeMode.SMODE_STANDARD, family=fam)
        assert layout == KvLayout.TOKEN_MAJOR
        kv_mode = srv._kv_mode_for_memory_plan(ComputeMode.SMODE_STANDARD, layout)
        assert kv_mode == "lossless"
        plan = mp.plan_memory(
            total_ram_bytes=128 * GIB,
            model_weights_bytes=60 * GIB,
            kv_bytes_per_token=raw_bpt,
            kv_quantization="off",
            compute_mode="smode_std",
            kv_mode=kv_mode,
        )
        assert plan.kv_bytes_per_token_effective == raw_bpt
        # Even if kv_mode=None is passed under MTPLX_SMODE_KV_QUANT=off, no phantom discount applies.
        plan_none = mp.plan_memory(
            total_ram_bytes=128 * GIB,
            model_weights_bytes=60 * GIB,
            kv_bytes_per_token=raw_bpt,
            kv_quantization="off",
            compute_mode="smode_std",
            kv_mode=None,
        )
        assert plan_none.kv_bytes_per_token_effective == raw_bpt

    # Inkling S-Mode keeps full 32,768 B/tok even without MTPLX_SMODE_KV_QUANT=off.
    monkeypatch.delenv("MTPLX_SMODE_KV_QUANT", raising=False)
    monkeypatch.delenv("MTPLX_QSA_KV_INT8", raising=False)
    ink_layout = srv._default_kv_layout_for_compute_mode(ComputeMode.SMODE_STANDARD, family="inkling2")
    assert ink_layout == KvLayout.TOKEN_MAJOR
    ink_kv_mode = srv._kv_mode_for_memory_plan(ComputeMode.SMODE_STANDARD, ink_layout)
    assert ink_kv_mode == "lossless"
    ink_plan = mp.plan_memory(
        total_ram_bytes=128 * GIB,
        model_weights_bytes=20 * GIB,
        kv_bytes_per_token=32_768,
        kv_quantization="off",
        compute_mode="smode_std",
        kv_mode=ink_kv_mode,
    )
    assert ink_plan.kv_bytes_per_token_effective == 32_768

    # 2. 12-layer 256K conversion gate fits cleanly at 85 GiB live / 90 GiB limit (~0.254 GiB bill).
    ta = qwen4_exp.TextArgs.from_dict({**FLASH_NEXT_CONFIG, "model_type": "qwen4_exp_text"})
    rt = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(args=ta)),
        metal_memory_limit_bytes=90 * GIB,
    )
    plan_m4 = FixedM4CapacityPlan.for_request(1024, runtime=rt)
    dense_layers = []
    for _ in range(12):
        d = _make_qsa_dense_cache(64, capacity=256)
        d.kv.keys = mx.broadcast_to(mx.array(0, dtype=mx.bfloat16), (1, 2, 262_144, 256))
        d.kv.values = mx.broadcast_to(mx.array(0, dtype=mx.bfloat16), (1, 2, 262_144, 256))
        d.kv.offset = 261_120
        d.raw_keys = mx.broadcast_to(mx.array(0, dtype=mx.bfloat16), (1, 262_144, 128))
        d.pooled = mx.broadcast_to(mx.array(0, dtype=mx.bfloat16), (1, 65_536, 128))
        d.pooled_len = 65_280
        dense_layers.append(d)
    receipt: dict[str, object] = {}
    with patch.object(gen, "_mlx_live_memory_bytes", return_value=85 * GIB), \
         patch.object(gen, "_mlx_release_allocator_cache", return_value=0):
        ok = gen._qwen4_fixed_m4_lane_fits(
            rt,
            prompt_tokens=261_120,
            receipt=receipt,
            capacity_plan=plan_m4,
            held_cache=dense_layers,
            qsa_kv_int8=True,
        )
    assert ok is True
    assert receipt["promotion"] == "convert_int8"
    assert receipt["promotion_bytes"] == 262_144 * 1_040

    # 3. convert_qsa_buffers_to_int8 converts one layer at a time and releases dense K/V immediately.
    live_layers = [_make_qsa_dense_cache(64, capacity=256) for _ in range(3)]
    seen_dense_released: list[int] = []

    def _fake_quant(k_src, v_src, *, offset, capacity, step, chunk_rows=8192):
        del k_src, v_src, offset, chunk_rows
        return SymInt8KVBank.empty(2, capacity, 256, step=step)

    def _admit_check(need: int) -> bool:
        assert need == 256 * 1_040
        # Every previously converted layer must already have released its dense keys/values.
        released_so_far = sum(1 for entry in live_layers if entry.kv.keys is None and entry.kv.values is None)
        seen_dense_released.append(released_so_far)
        return True

    with patch.object(one_copy, "_quantize_dense_kv_into_int8_bank", side_effect=_fake_quant):
        left = one_copy.convert_qsa_buffers_to_int8(live_layers, 256, admit=_admit_check)
    assert left == 0
    assert seen_dense_released == [0, 1, 2]
    assert all(entry.kv_i8 is not None and entry.kv.keys is None and entry.kv.values is None for entry in live_layers)


def test_p1_4_warm_int8_suffix_avoids_full_history_dequant_across_cutoffs() -> None:
    """Warm INT8 suffixes select block/token lists across cutoffs and never dequant_slice(0, T)."""
    from unittest.mock import patch

    from mtplx.attention_context import attention_phase

    ta = qwen4_exp.TextArgs.from_dict({**FLASH_NEXT_CONFIG, "model_type": "qwen4_exp_text"})
    index = qwen4_exp.QSAIndexer(ta)
    with attention_phase("prefill"):
        # Intermediate suffix (S=64, T=8256: > gather_max_rows=32 and < prefill_floor=32768).
        cache_mid = _make_qsa_int8_cache(8256)
        assert index._compiled_mode(decode=False, rows=64, total=8256, last_nb=2064, packed_kv_i8=True) == "prefill_blocks"
        sel_mid = index._select_eager(
            mx.ones((1, 64, 4, 128), dtype=mx.bfloat16), 8192, cache_mid, cache_mid.pooled, 8256
        )
        assert isinstance(sel_mid, tuple) and sel_mid[0] == "flash_prefill"
        assert sel_mid[1].shape == (64, 512) and sel_mid[2].shape == (64, 512)

        # Short suffix just past budget (S=16, T=2112: below gather_min_context).
        cache_short = _make_qsa_int8_cache(2112)
        assert index._compiled_mode(decode=False, rows=16, total=2112, last_nb=528, packed_kv_i8=True) == "prefill_blocks"
        sel_short = index._select_eager(
            mx.ones((1, 16, 4, 128), dtype=mx.bfloat16), 2096, cache_short, cache_short.pooled, 2112
        )
        assert isinstance(sel_short, tuple) and sel_short[0] in ("flash_prefill", "gather_rows")

        # Single-token decode past budget (S=1, T=8256) also avoids dense mask.
        assert index._compiled_mode(decode=True, rows=1, total=8256, last_nb=2064, packed_kv_i8=True) == "blocks"
        sel_dec = index._select_eager(
            mx.ones((1, 1, 4, 128), dtype=mx.bfloat16), 8255, cache_mid, cache_mid.pooled, 8256
        )
        assert isinstance(sel_dec, tuple) and sel_dec[0] == "flash"

    # Verify QSAAttention.__call__ consumes flash_prefill on packed INT8 via tiled
    # kv_int8_nax_attend_tokens with ZERO dequant_slice calls in Metal mode.
    attn_ta = qwen4_exp.TextArgs.from_dict(
        {
            **FLASH_NEXT_CONFIG,
            "model_type": "qwen4_exp_text",
            "hidden_size": 512,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "indexer_n_heads": 4,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 128,
        }
    )
    attn = qwen4_exp.Attention(attn_ta)
    attn.eval()
    cache_warm = _make_qsa_int8_cache(256, capacity=512, hkv=2, d=256, idx_dim=128)
    tok_calls: list[int] = []
    v3_modes: list[str] = []

    def _fake_attend_tokens(q_tile, *_args, **_kwargs):
        tok_calls.append(int(q_tile.shape[2]))
        return mx.zeros_like(q_tile)

    def _forbid_dequant(*_args, **_kwargs):
        raise AssertionError("warm INT8 suffix must not call full-history dequant_slice")

    def _fake_append(k_new, v_new, offset):
        del k_new, v_new, offset
        return cache_warm.kv_i8.leaves()

    def _fake_v3_select(q_in, _pooled, *, block_topk, mode, **_kwargs):
        v3_modes.append(str(mode))
        assert mode != "dense_mask", "packed INT8 warm suffix must never request dense_mask"
        rows = int(q_in.shape[1])
        return (
            mx.zeros((rows, int(block_topk)), dtype=mx.int32),
            mx.ones((rows, int(block_topk)), dtype=mx.bool_),
            mx.zeros((rows, int(block_topk)), dtype=mx.float32),
        )

    with attention_phase("prefill"), \
         patch.object(qwen4_exp, "_is_gpu_metal_context", return_value=True), \
         patch.object(cache_warm.kv_i8, "append", side_effect=_fake_append), \
         patch.object(cache_warm.kv_i8, "dequant_slice", side_effect=_forbid_dequant), \
         patch("mtplx.kernels.v3_qsa_index.qsa_v3_supported", return_value=True), \
         patch("mtplx.kernels.v3_qsa_index.qsa_index_select", side_effect=_fake_v3_select), \
         patch("mtplx.kernels.kv_int8_nax_attend.kv_int8_nax_attend_tokens", side_effect=_fake_attend_tokens):
        x = mx.ones((1, 64, 512), dtype=mx.bfloat16)
        out = attn(x, cache=cache_warm)
        mx.eval(out)
    assert v3_modes == ["blocks"]
    assert sum(tok_calls) == 64
    assert all(1 <= tile <= int(kva.MAX_Q_LEN) for tile in tok_calls)


def test_p1_5_no_foreign_self_classification_across_models_and_modes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Inkling Lossless/S-Mode and Qwen4 --kv-quant off never self-classify as foreign."""
    cases = [
        ("qwen4_exp", ComputeMode.LOSSLESS, {}),
        ("qwen4_exp", ComputeMode.SMODE_STANDARD, {"MTPLX_QSA_KV_INT8": "1"}),
        ("qwen4_exp", ComputeMode.SMODE_STANDARD, {"MTPLX_SMODE_KV_QUANT": "off", "MTPLX_QSA_KV_INT8": "0"}),
        ("qwen4_moe", ComputeMode.LOSSLESS, {}),
        ("qwen4_moe", ComputeMode.SMODE_STANDARD, {"MTPLX_QSA_KV_INT8": "auto"}),
        ("qwen4_moe", ComputeMode.SMODE_STANDARD, {"MTPLX_SMODE_KV_QUANT": "off", "MTPLX_QSA_KV_INT8": "0"}),
        ("inkling2", ComputeMode.LOSSLESS, {}),
        ("inkling2", ComputeMode.SMODE_STANDARD, {}),
        ("inkling2", ComputeMode.SMODE_STANDARD, {"MTPLX_SMODE_KV_QUANT": "off", "MTPLX_QSA_KV_INT8": "0"}),
    ]
    for fam, mode, env_map in cases:
        monkeypatch.delenv("MTPLX_SMODE_KV_QUANT", raising=False)
        monkeypatch.delenv("MTPLX_QSA_KV_INT8", raising=False)
        for k, v in env_map.items():
            monkeypatch.setenv(k, v)
        model_path = tmp_path / fam
        rt = SimpleNamespace(
            model_path=model_path,
            mtp_enabled=True,
            backend_id="inkling2_loop" if fam == "inkling2" else "qwen4_exp",
        )
        state = SimpleNamespace(
            runtime=rt,
            args=srv.parse_args(["--model", str(model_path)]),
            compute_mode=mode,
            template_hash="t",
            draft_head_identity=None,
            mtp_batch_lane=None,
        )
        monkeypatch.setattr(srv, "_model_family_for_state", lambda _st, f=fam: f)
        layout = srv._default_kv_layout_for_compute_mode(mode, family=fam).wire_name
        bank = SessionBank(max_entries=4, max_bytes=32 * 1024 * 1024)
        bank.execution_profile_digest = "matched"
        bank.kv_layout, bank.compute_mode = layout, mode.wire_name
        ident = srv._session_bank_server_identity(state)
        policy = srv._policy_fingerprint(state, thinking_enabled=False)
        fp = bank._resolve_v3_identity(policy_fingerprint=policy, for_write=True)[4]
        assert ident.is_foreign(model_path=str(model_path), draft_head_identity=None, policy_fingerprint=fp) is False

        # Cross-mode check on Flash-Next: Lossless server still classifies S-Mode INT8 entry as foreign.
        if fam == "qwen4_exp" and mode == ComputeMode.SMODE_STANDARD and layout == "qsa_sym_int8":
            lossless_state = SimpleNamespace(**{**state.__dict__, "compute_mode": ComputeMode.LOSSLESS})
            lossless_ident = srv._session_bank_server_identity(lossless_state)
            assert lossless_ident.is_foreign(
                model_path=str(model_path), draft_head_identity=None, policy_fingerprint=fp
            ) is True


# ---------------------------------------------------------------------------
# 7. Round-2 review P1 regressions (deferred one-copy lease & mixed QSA guard)
# ---------------------------------------------------------------------------


def _quant_kv_sym_int8_cpu(k: mx.array, v: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    return tuple(
        mx.array(arr)
        for tensor in (k, v)
        for arr in kva.quantize_sym_int8_np(np.asarray(tensor[0].astype(mx.float32)))
    )


def test_p1_r2_deferred_prompt_lease_int8_cancel_and_ssd_retry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cold one-copy Flash-Next S-Mode defers prompt lease until after INT8 conversion settles.

    Covers the real generate_mtpk production order on both BF16 and FP16:
    cold prompt -> INT8 conversion -> single prompt lease commit -> compiled
    verify -> _StreamCancelled handback -> queued SSD spill -> fresh RAM & SSD
    packed retry restores 640 trunk and 639 draft rows with 0 dense V3 hits.
    Also verifies declined conversion publishes token_major and long cold
    prompts with commit_prompt_state_to_bank=False publish via deferred prefill
    store.
    """
    from unittest.mock import patch

    from mlx_lm.models.cache import ArraysCache

    from mtplx import generation as gen
    from mtplx.kernels import qsa_kv_int8_cache as ik
    from mtplx.qwen4_fixed_verify import _no_ngram_aux
    from mtplx.runtime import MTPContract
    from mtplx.sampling import SamplerConfig
    from mtplx.session_bank import (
        _infer_qsa_payload_kv_layout,
        parse_bank_header_from_fingerprint,
    )

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        monkeypatch.setenv("MTPLX_QSA_KV_INT8", "1")
        monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "on")
        monkeypatch.setenv("MTPLX_ONE_COPY", "1")

        ta = qwen4_exp.TextArgs.from_dict({**FLASH_NEXT_CONFIG, "model_type": "qwen4_exp_text"})
        model_dir = tmp_path / "Qwen3.8-Flash-Next-MTPLX-Bare-Speed"
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "config.json").write_text(
            json.dumps({"text_config": {**FLASH_NEXT_CONFIG, "model_type": "qwen4_exp_text"}})
        )

        class _LiveRuntime:
            prepare_compiled_verify_aux = _no_ngram_aux
            _mtplx_capture_layout = ()
            _mtplx_capture_extra_layout = ((1, ("conv_states", "states")),)
            qwen4_fixed_m4_compiled_verify = True
            dense_verify_default = False
            model_path = model_dir
            mtp_enabled = True
            compute_mode = ComputeMode.SMODE_STANDARD
            metal_memory_limit_bytes = 90 * GIB
            tokenizer = SimpleNamespace(decode=lambda toks: "", eos_token_ids=set())
            a3b_compiled_target_prefix_factory = None
            a3b_whole_moe_installed = False
            qwen4_relaxed_draft_ties = False
            contract = MTPContract()

            def __init__(self) -> None:
                self.model = SimpleNamespace(
                    language_model=SimpleNamespace(
                        args=ta,
                        model=SimpleNamespace(layers=[]),
                        make_cache=self.make_cache,
                        make_mtp_cache=self.make_mtp_cache,
                    ),
                    make_cache=self.make_cache,
                    make_mtp_cache=self.make_mtp_cache,
                )

            def make_cache(self):
                return [QSACache(4), ArraysCache(size=2)]

            def make_mtp_cache(self):
                return [QSACache(4)]

            def forward_ar_capture(
                self,
                input_ids: mx.array,
                *,
                cache: list[object],
                return_hidden: bool = True,
                hidden_variant: str | None = None,
                capture_backend: str | None = None,
                compiled_aux: object | None = None,
            ):
                del return_hidden, hidden_variant, capture_backend, compiled_aux
                s_len = int(input_ids.shape[1])
                qsa = cache[0]
                gdn = cache[1]
                pos = qsa.kv.offset
                ki_new = mx.zeros((qsa.kv_i8.hkv, s_len, qsa.kv_i8.head_dim), dtype=mx.int8) + mx.array(7, dtype=mx.int8)
                ks_new = mx.ones((qsa.kv_i8.hkv, s_len), dtype=mx.float32) * 0.25
                vi_new = mx.zeros((qsa.kv_i8.hkv, s_len, qsa.kv_i8.head_dim), dtype=mx.int8) - mx.array(5, dtype=mx.int8)
                vs_new = mx.ones((qsa.kv_i8.hkv, s_len), dtype=mx.float32) * 0.5
                qsa.kv_i8.k_i8 = mx.slice_update(qsa.kv_i8.k_i8, ki_new, pos, axes=(1,))
                qsa.kv_i8.k_sc = mx.slice_update(qsa.kv_i8.k_sc, ks_new, pos, axes=(1,))
                qsa.kv_i8.v_i8 = mx.slice_update(qsa.kv_i8.v_i8, vi_new, pos, axes=(1,))
                qsa.kv_i8.v_sc = mx.slice_update(qsa.kv_i8.v_sc, vs_new, pos, axes=(1,))
                qsa.raw_keys = mx.slice_update(
                    qsa.raw_keys,
                    mx.ones((1, s_len, int(qsa.raw_keys.shape[2])), dtype=qsa.raw_keys.dtype),
                    pos,
                    axes=(1,),
                )
                qsa.kv.offset = pos + s_len
                gdn[0] = gdn[0] + mx.array(1.0, dtype=gdn[0].dtype)
                gdn[1] = gdn[1] + mx.array(0.5, dtype=gdn[1].dtype)
                logits = mx.zeros((1, s_len, 16), dtype=mx.float32) + mx.sum(qsa.kv_i8.k_sc[:, :1])
                logits = logits.at[0, :, 2].add(mx.array(5.0, dtype=mx.float32))
                hidden = mx.zeros((1, s_len, 8), dtype=mx.float32) + mx.sum(gdn[0])
                captures = {
                    1: {
                        "conv_states": mx.zeros((1, s_len, 4), dtype=mx.float32),
                        "states": mx.zeros((1, s_len, 4), dtype=mx.float32),
                    }
                }
                return logits, hidden, captures

            def draft_mtp(
                self,
                hidden_states: mx.array,
                token_ids: mx.array,
                *,
                mtp_cache: list[object],
                return_hidden: bool = True,
                **_kwargs: object,
            ):
                del hidden_states, token_ids, return_hidden
                if mtp_cache and hasattr(mtp_cache[0], "kv"):
                    mtp_cache[0].kv.offset = int(mtp_cache[0].kv.offset) + 1
                logits = mx.zeros((1, 1, 16), dtype=mx.float32)
                logits = logits.at[0, 0, 2].add(mx.array(5.0, dtype=mx.float32))
                hidden = mx.ones((1, 1, 8), dtype=mx.float32)
                return logits, hidden

            def update_mtp_cache(
                self,
                hidden_states: mx.array,
                token_ids: mx.array,
                *,
                mtp_cache: list[object],
                **_kwargs: object,
            ):
                if mtp_cache and hasattr(mtp_cache[0], "kv"):
                    mtp_cache[0].kv.offset = int(mtp_cache[0].kv.offset) + int(token_ids.shape[1])
                return hidden_states

        rt = _LiveRuntime()
        cold = SessionBankColdTier(
            base_dir=tmp_path / "ssd",
            mode="on",
            max_bytes=128 * 1024 * 1024,
            min_prefix_tokens=16,
        )

        def _mkbank(layout: str) -> SessionBank:
            return SessionBank(
                max_entries=8,
                max_bytes=128 * 1024 * 1024,
                execution_profile_digest="matched",
                kv_layout=layout,
                compute_mode="smode_std",
                cold_tier=cold,
            )

        def _build_cold_trunk(n_rows: int, kv_dtype: mx.Dtype) -> list[object]:
            gdn = ArraysCache(size=2)
            gdn[0] = mx.zeros((1, 4, 8), dtype=mx.float32)
            gdn[1] = mx.zeros((1, 4, 8), dtype=mx.float32)
            mx.eval(gdn[0], gdn[1])
            return [_make_qsa_dense_cache(n_rows, capacity=1024, kv_dtype=kv_dtype), gdn]

        for idx, kv_dtype in enumerate((mx.bfloat16, mx.float16)):
            bank = _mkbank("qsa_sym_int8")
            n_prompt = 640
            toks = list(range(100 + idx * 1000, 100 + idx * 1000 + n_prompt))
            pre = _build_cold_trunk(n_prompt, kv_dtype)
            draft = [_make_qsa_dense_cache(n_prompt - 1, capacity=1024, kv_dtype=kv_dtype)]
            logits = mx.zeros((1, 16), dtype=mx.float32)
            logits = logits.at[0, 3].add(mx.array(5.0, dtype=mx.float32))
            hidden = mx.ones((1, 1, 8), dtype=mx.float32)
            mx.eval(logits, hidden)
            policy_fp = "template=t;qsa_kv_quant=sym-int8"
            session_id = f"s-r2-{idx}"
            jobs: list[object] = []
            bank.cold_enqueue_dispatch = jobs.append

            seen_store_prefix_arg: list[object] = []
            seen_events: list[str] = []
            installed_banks: list[CompiledVerifyBank] = []

            def _fake_restore_or_prefill(*_a, **kw):
                seen_store_prefix_arg.append(kw.get("store_prefix_snapshot"))
                return gen.PromptState(
                    token_prefix=tuple(toks),
                    trunk_cache=pre,
                    logits=logits,
                    hidden=hidden,
                    committed_mtp_cache=draft,
                    mtp_history_policy="committed",
                    mtp_history_window_tokens=n_prompt - 1,
                    mtp_history_position_base=0,
                    prompt_eval_time_s=0.01,
                    prompt_mtp_history_time_s=0.0,
                    cache_restore_time_s=0.0,
                    cached_tokens=0,
                    suffix_tokens=n_prompt,
                    cache_hit=False,
                    cache_source="cold",
                    cache_miss_reason="cold",
                    restore_mode="cold",
                    gdn_boundaries=[],
                    lease_point=None,
                )

            def _convert_in_production_order(
                _rt,
                cache_arg,
                plan_arg,
                receipt_arg,
                *,
                session_bank=None,
                protect_ids=(),
                qsa_kv_int8=False,
            ):
                del _rt, session_bank, protect_ids
                seen_events.append("convert")
                # Must hold prompt lease publication until after conversion settles.
                assert len(bank._entries) == 0, "prompt lease published before INT8 conversion"
                assert len(jobs) == 0, "SSD spill queued before INT8 conversion"
                assert qsa_kv_int8 is True
                assert plan_arg.resize_rows and receipt_arg.get("promotion") == "convert_int8"
                with (
                    patch.object(ik, "quantize_kv_sym_int8", new=_quant_kv_sym_int8_cpu),
                    patch.object(kva, "quantize_kv_sym_int8", new=_quant_kv_sym_int8_cpu),
                ):
                    assert one_copy.convert_qsa_buffers_to_int8(cache_arg, plan_arg.resize_rows) == 0
                return True

            orig_install = CompiledVerifyBank.install_fixed_m4

            def _wrapped_install(self_cv, cache_arg, **kw):
                seen_events.append("install")
                # Prompt lease must already be published once with qsa_sym_int8 before decode/install.
                assert len(bank._entries) == 1
                assert len(jobs) == 1
                entry = next(iter(bank._entries.values()))
                assert entry.live_ref_only and entry.cache_ref is pre
                assert entry.kv_layout == "qsa_sym_int8"
                assert parse_bank_header_from_fingerprint(entry.policy_fingerprint).kv_layout == "qsa_sym_int8"
                assert entry.lease_kv_offset == n_prompt
                assert entry.lease_mtp_offset == n_prompt - 1
                installed_banks.append(self_cv)
                return orig_install(self_cv, cache_arg, **kw)

            cb_calls = {"n": 0}

            def _cancel_after_first_verify_round(_new_tokens):
                cb_calls["n"] += 1
                if cb_calls["n"] >= 2:
                    raise srv._StreamCancelled()

            with (
                patch.object(gen, "restore_or_prefill_prompt_state", side_effect=_fake_restore_or_prefill),
                patch.object(gen, "_mlx_live_memory_bytes", return_value=85 * GIB),
                patch.object(gen, "_qwen4_fixed_m4_resize_held", side_effect=_convert_in_production_order),
                patch.object(CompiledVerifyBank, "install_fixed_m4", _wrapped_install),
            ):
                with pytest.raises(srv._StreamCancelled):
                    gen.generate_mtpk(
                        rt,
                        toks,
                        max_tokens=64,
                        sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                        speculative_depth=3,
                        verify_strategy="batched",
                        token_callback=_cancel_after_first_verify_round,
                        session_bank=bank,
                        session_id=session_id,
                        session_policy_fingerprint=policy_fp,
                        commit_prompt_state_to_bank=True,
                        compute_mode=ComputeMode.SMODE_STANDARD,
                    )

            assert seen_store_prefix_arg == [False]
            assert seen_events == ["convert", "install"]
            assert len(installed_banks) == 1
            cv = installed_banks[0]
            assert cv.stats["compiled_calls"] == 1
            assert cv.stats["fallback_calls"] == 0
            assert pre[0].kv_i8 is not None
            assert pre[0].offset > n_prompt
            assert _infer_qsa_payload_kv_layout(cache=pre) == "qsa_sym_int8"

            # Queued SSD spill runs once and writes the matching qsa_sym_int8 record.
            assert len(jobs) == 1
            assert jobs.pop()() is True

            restore_kw = dict(
                session_id=session_id,
                policy_fingerprint=policy_fp,
                mtp_history_policy="committed",
                hidden_variant="post_norm",
            )
            assert bank.plan_restore(
                tuple(toks),
                runtime=rt,
                policy_fingerprint=policy_fp,
                mtp_history_policy="committed",
                hidden_variant="post_norm",
            )["ram_reuse_tokens"] == n_prompt

            # Dense V3 batch driver sees 0 RAM hits and 0 SSD hits before packed retry.
            srv_state = SimpleNamespace(
                runtime=rt,
                args=srv.parse_args(["--model", str(model_dir), "--smode"]),
                compute_mode=rt.compute_mode,
                template_hash="t",
                draft_head_identity=None,
                mtp_batch_lane=None,
            )
            driver = srv._Qwen4BatchedExecutionDriver(srv_state, rt.model, SimpleNamespace(mtp=True))
            slot = SimpleNamespace(
                slot_id=0,
                metadata={
                    "session_id": session_id,
                    "generation_kwargs": {
                        "session_policy_fingerprint": policy_fp,
                        "generation_mode": "mtp",
                    },
                },
                prompt_len=n_prompt,
            )
            dense_identity = driver._session_bank_identity(slot)
            assert dense_identity["kv_layout"] == "token_major"

            dense_cold_bank = _mkbank("qsa_sym_int8")
            rs_cold, rn_cold = driver._restore_v3_best_prefix(
                slot=slot,
                slot_state=SimpleNamespace(extra={}),
                runtime=rt,
                keys=toks,
                bank=dense_cold_bank,
                slot_has_mtp=True,
                identity=dense_identity,
            )
            assert (rs_cold, rn_cold) == (None, 0)
            assert dense_cold_bank.ssd_hits == 0

            rs_ram, rn_ram = driver._restore_v3_best_prefix(
                slot=slot,
                slot_state=SimpleNamespace(extra={}),
                runtime=rt,
                keys=toks,
                bank=bank,
                slot_has_mtp=True,
                identity=dense_identity,
            )
            assert (rs_ram, rn_ram) == (None, 0)
            assert bank.ram_hits == 0

            # Direct token_major bank misses with 0 hits.
            tm_bank = _mkbank("token_major")
            assert tm_bank.restore(rt, tuple(toks), mode="reference", **restore_kw) is None
            assert tm_bank.ssd_hits == 0

            # Fresh SSD packed retry restores 640 trunk (INT8) + 639 draft rows.
            ssd_bank = _mkbank("qsa_sym_int8")
            ssd_ret = ssd_bank.restore(rt, tuple(toks), mode="reference", **restore_kw)
            assert ssd_ret is not None
            assert ssd_ret.ssd_cache_hit is True
            assert ssd_ret.cache[0].kv_i8 is not None and ssd_ret.cache[0].offset == n_prompt
            assert ssd_ret.mtp_history_cache is not None and ssd_ret.mtp_history_cache[0].offset == n_prompt - 1

            # Resident RAM packed retry restores 640 trunk (INT8) + 639 draft rows.
            ram_ret = bank.restore(rt, tuple(toks), mode="reference", **restore_kw)
            assert ram_ret is not None
            assert ram_ret.ssd_cache_hit is False
            assert ram_ret.cache[0].kv_i8 is not None and ram_ret.cache[0].offset == n_prompt
            assert ram_ret.mtp_history_cache is not None and ram_ret.mtp_history_cache[0].offset == n_prompt - 1

        # Declined conversion (compiled verify off) publishes normally as dense token_major.
        monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "off")
        declined_bank = _mkbank("qsa_sym_int8")
        declined_toks = list(range(9000, 9640))
        declined_pre = _build_cold_trunk(640, mx.bfloat16)
        declined_draft = [_make_qsa_dense_cache(639, capacity=1024, kv_dtype=mx.bfloat16)]
        declined_logits = mx.zeros((1, 16), dtype=mx.float32)
        declined_logits = declined_logits.at[0, 4].add(mx.array(5.0, dtype=mx.float32))
        declined_hidden = mx.ones((1, 1, 8), dtype=mx.float32)
        mx.eval(declined_logits, declined_hidden)

        def _fake_declined_prefill(*_a, **_kw):
            return gen.PromptState(
                token_prefix=tuple(declined_toks),
                trunk_cache=declined_pre,
                logits=declined_logits,
                hidden=declined_hidden,
                committed_mtp_cache=declined_draft,
                mtp_history_policy="committed",
                mtp_history_window_tokens=639,
                mtp_history_position_base=0,
                prompt_eval_time_s=0.01,
                prompt_mtp_history_time_s=0.0,
                cache_restore_time_s=0.0,
                cached_tokens=0,
                suffix_tokens=640,
                cache_hit=False,
                cache_source="cold",
                cache_miss_reason="cold",
                restore_mode="cold",
                gdn_boundaries=[],
                lease_point=None,
            )

        with patch.object(gen, "restore_or_prefill_prompt_state", side_effect=_fake_declined_prefill):
            out_declined = gen.generate_mtpk(
                rt,
                declined_toks,
                max_tokens=1,
                sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                speculative_depth=3,
                verify_strategy="batched",
                session_bank=declined_bank,
                session_id="s-declined",
                session_policy_fingerprint="template=t;qsa_kv_quant=sym-int8",
                commit_prompt_state_to_bank=True,
                compute_mode=ComputeMode.SMODE_STANDARD,
            )
        assert out_declined.stats.session_prompt_prefix_bank_commit["stored"] is True
        declined_entry = next(iter(declined_bank._entries.values()))
        assert declined_entry.kv_layout == "token_major"
        assert parse_bank_header_from_fingerprint(declined_entry.policy_fingerprint).kv_layout == "token_major"
        assert declined_pre[0].kv_i8 is None

        # Long cold prompt (>= 1024) with commit_prompt_state_to_bank=False uses deferred prefill store.
        monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "on")
        long_bank = _mkbank("qsa_sym_int8")
        long_jobs: list[object] = []
        long_bank.cold_enqueue_dispatch = long_jobs.append
        long_toks = list(range(20000, 21024))
        long_pre = _build_cold_trunk(1024, mx.bfloat16)
        long_draft = [_make_qsa_dense_cache(1023, capacity=1024, kv_dtype=mx.bfloat16)]

        def _fake_long_prefill(*_a, **kw):
            assert kw.get("store_prefix_snapshot") is False
            return gen.PromptState(
                token_prefix=tuple(long_toks),
                trunk_cache=long_pre,
                logits=declined_logits,
                hidden=declined_hidden,
                committed_mtp_cache=long_draft,
                mtp_history_policy="committed",
                mtp_history_window_tokens=1023,
                mtp_history_position_base=0,
                prompt_eval_time_s=0.01,
                prompt_mtp_history_time_s=0.0,
                cache_restore_time_s=0.0,
                cached_tokens=0,
                suffix_tokens=1024,
                cache_hit=False,
                cache_source="cold",
                cache_miss_reason="cold",
                restore_mode="cold",
                gdn_boundaries=[],
                lease_point=None,
            )

        def _convert_long(_rt, cache_arg, plan_arg, _receipt, **_kw):
            assert len(long_bank._entries) == 0 and len(long_jobs) == 0
            with (
                patch.object(ik, "quantize_kv_sym_int8", new=_quant_kv_sym_int8_cpu),
                patch.object(kva, "quantize_kv_sym_int8", new=_quant_kv_sym_int8_cpu),
            ):
                assert one_copy.convert_qsa_buffers_to_int8(cache_arg, plan_arg.resize_rows) == 0
            return True

        with (
            patch.object(gen, "restore_or_prefill_prompt_state", side_effect=_fake_long_prefill),
            patch.object(gen, "_mlx_live_memory_bytes", return_value=85 * GIB),
            patch.object(gen, "_qwen4_fixed_m4_resize_held", side_effect=_convert_long),
        ):
            out_long = gen.generate_mtpk(
                rt,
                long_toks,
                max_tokens=1,
                sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                speculative_depth=3,
                verify_strategy="batched",
                session_bank=long_bank,
                session_id="s-long",
                session_policy_fingerprint="template=t;qsa_kv_quant=sym-int8",
                commit_prompt_state_to_bank=False,
                store_prefix_snapshot=None,
                compute_mode=ComputeMode.SMODE_STANDARD,
            )
        assert out_long.stats.session_prefill_store["stored"] is True
        assert len(long_bank._entries) == 1
        long_entry = next(iter(long_bank._entries.values()))
        assert long_entry.kv_layout == "qsa_sym_int8"
        assert parse_bank_header_from_fingerprint(long_entry.policy_fingerprint).kv_layout == "qsa_sym_int8"
    finally:
        mx.set_default_device(prev_dev)


def test_p1_r2_partial_mixed_qsa_conversion_skips_homogeneous_bank_publication(
    tmp_path: Path,
) -> None:
    """Partial [6, 4, 4] QSA INT8 conversion skips homogeneous bank publication and keeps live layers."""
    from unittest.mock import patch

    from mlx_lm.models.cache import ArraysCache

    from mtplx import generation as gen
    from mtplx.kernels import qsa_kv_int8_cache as ik
    from mtplx.session_bank import _MIXED_QSA_KV_LAYOUT, _infer_qsa_payload_kv_layout

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        for idx, kv_dtype in enumerate((mx.bfloat16, mx.float16)):
            gdn = ArraysCache(size=2)
            gdn[0] = mx.zeros((1, 4, 8), dtype=mx.float32)
            gdn[1] = mx.zeros((1, 4, 8), dtype=mx.float32)
            mx.eval(gdn[0], gdn[1])
            qsa_layers = [_make_qsa_dense_cache(64, capacity=256, kv_dtype=kv_dtype) for _ in range(3)]
            live_cache: list[object] = [*qsa_layers, gdn]

            # Stop per-layer admission after layer 0 of 3 -> leaf counts [6, 4, 4].
            admit_calls = {"n": 0}

            def _admit_only_first(_need: int) -> bool:
                admit_calls["n"] += 1
                return admit_calls["n"] == 1

            with (
                patch.object(ik, "quantize_kv_sym_int8", new=_quant_kv_sym_int8_cpu),
                patch.object(kva, "quantize_kv_sym_int8", new=_quant_kv_sym_int8_cpu),
            ):
                left = one_copy.convert_qsa_buffers_to_int8(live_cache, 256, admit=_admit_only_first)
            assert left == 2
            assert [len(layer.state) for layer in qsa_layers] == [6, 4, 4]

            # Layout inference detects mixed payloads on both live caches and CacheSnapshots.
            assert _infer_qsa_payload_kv_layout(cache=live_cache) == _MIXED_QSA_KV_LAYOUT
            mixed_snap = snapshot_cache(live_cache)
            assert _infer_qsa_payload_kv_layout(cache_snapshot=mixed_snap) == _MIXED_QSA_KV_LAYOUT

            rt = SimpleNamespace(
                model_path=tmp_path / f"flash-next-mixed-{idx}",
                mtp_enabled=True,
                qwen4_fixed_m4_compiled_verify=True,
            )
            toks = list(range(500 + idx * 100, 564 + idx * 100))
            logits = mx.ones((1, 16), dtype=mx.float32)
            hidden = mx.ones((1, 1, 8), dtype=mx.float32)
            cold = SessionBankColdTier(
                base_dir=tmp_path / f"ssd-mixed-{idx}",
                mode="on",
                max_bytes=64 * 1024 * 1024,
                min_prefix_tokens=16,
            )

            for bank_layout, v3_kwargs in (
                (
                    "qsa_sym_int8",
                    {"execution_profile_digest": "matched", "kv_layout": "qsa_sym_int8", "compute_mode": "smode_std"},
                ),
                (
                    "token_major",
                    {"execution_profile_digest": "matched", "kv_layout": "token_major", "compute_mode": "smode_std"},
                ),
                (None, {}),
            ):
                bank = SessionBank(
                    max_entries=8,
                    max_bytes=64 * 1024 * 1024,
                    cold_tier=cold,
                    **v3_kwargs,
                )
                jobs: list[object] = []
                bank.cold_enqueue_dispatch = jobs.append

                assert (
                    bank.put(
                        runtime=rt,
                        token_ids=toks,
                        cache=live_cache,
                        logits=logits,
                        hidden=hidden,
                        session_id=f"mix-{idx}-{bank_layout}",
                        policy_fingerprint="template=t;qsa_kv_quant=sym-int8",
                        keep_live_ref=True,
                    )
                    is None
                )
                assert (
                    bank.put_snapshot(
                        runtime=rt,
                        token_ids=toks,
                        cache_snapshot=mixed_snap,
                        logits=logits,
                        hidden=hidden,
                        session_id=f"mix-snap-{idx}-{bank_layout}",
                        policy_fingerprint="template=t;qsa_kv_quant=sym-int8",
                    )
                    is None
                )
                assert len(bank._entries) == 0
                assert len(jobs) == 0
                assert any(
                    rec.get("reason") == "skipped_mixed_qsa_kv_layout"
                    for rec in bank.eviction_log
                )

            # _commit_mtpk_prompt_prefix also skips cleanly before anchor allocation.
            commit_bank = SessionBank(
                max_entries=8,
                max_bytes=64 * 1024 * 1024,
                execution_profile_digest="matched",
                kv_layout="qsa_sym_int8",
                compute_mode="smode_std",
                cold_tier=cold,
            )
            commit_jobs: list[object] = []
            commit_bank.cold_enqueue_dispatch = commit_jobs.append
            prompt_state = SimpleNamespace(
                trunk_cache=live_cache,
                committed_mtp_cache=[_make_qsa_dense_cache(63, capacity=256, kv_dtype=kv_dtype)],
                hidden=hidden,
                logits=logits,
                mtp_history_policy="committed",
                gdn_boundaries=[],
                suffix_tokens=64,
                cached_tokens=0,
                lease_point=None,
            )
            receipt, entry = gen._commit_mtpk_prompt_prefix(
                rt,
                prompt_ids=toks,
                bank_commit_ids=toks,
                prompt_state=prompt_state,
                session_bank=commit_bank,
                base_hidden_variant="post_norm",
                session_id=f"mix-commit-{idx}",
                session_template_hash=None,
                session_draft_head_identity=None,
                session_policy_fingerprint="template=t;qsa_kv_quant=sym-int8",
            )
            assert entry is None
            assert receipt["stored"] is False
            assert receipt["reason"] == "mixed_qsa_kv_layout"
            assert len(commit_bank._entries) == 0
            assert len(commit_jobs) == 0

            # Valid live layers [6, 4, 4] remain intact for the running request.
            assert [len(layer.state) for layer in qsa_layers] == [6, 4, 4]
            assert qsa_layers[0].kv_i8 is not None and qsa_layers[0].offset == 64
            assert qsa_layers[1].kv_i8 is None and qsa_layers[1].kv.keys is not None and qsa_layers[1].offset == 64
            assert qsa_layers[2].kv_i8 is None and qsa_layers[2].kv.keys is not None and qsa_layers[2].offset == 64
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 7. Real-GPU causal-mask, multi-step S=4 parity & smode_runtime observability
# ---------------------------------------------------------------------------


def _make_flashnext_attention_args(hidden_size: int = 256) -> qwen4_exp.TextArgs:
    return qwen4_exp.TextArgs(
        model_type="qwen4_exp",
        hidden_size=hidden_size,
        num_hidden_layers=4,
        intermediate_size=hidden_size * 2,
        num_experts=0,
        num_attention_heads=24,
        num_key_value_heads=2,
        head_dim=256,
        vocab_size=2048,
        rms_norm_eps=1e-6,
        rope_theta=10_000_000.0,
        partial_rotary_factor=0.25,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        indexer_budget=2048,
        ple_layer_ids=[2],
        ple_embed_dim=64,
    )


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
def test_v321_flashnext_int8_kv_zero_future_token_leakage_s4(dtype: mx.Dtype) -> None:
    """Mutating future tokens t+1..t+3 in a T_q=4 chunk produces exact 0.0 change at token t."""
    from contextlib import ExitStack
    from unittest.mock import patch

    from mtplx.kernels import launch_cuts, qsa_kv_int8_cache as ik
    from mtplx.kernels.v3_qsa_index import qsa_index_select

    prev_dev = mx.default_device()
    use_gpu = bool(prev_dev == mx.gpu and mx.metal.is_available())
    mx.set_default_device(mx.gpu if use_gpu else mx.cpu)
    try:
        with ExitStack() as stack:
            if not use_gpu:
                stack.enter_context(patch.object(ik, "quantize_kv_sym_int8", new=_quant_kv_sym_int8_cpu))
                stack.enter_context(patch.object(kva, "quantize_kv_sym_int8", new=_quant_kv_sym_int8_cpu))
            mx.random.seed(20261220)
            args = _make_flashnext_attention_args(hidden_size=256)
            attn = qwen4_exp.Attention(args)
            attn.set_dtype(dtype)
            attn.eval()
            mx.eval(attn.parameters())

            # Verify both dense (prefix=512 <= budget=2048) and sparse (prefix=4096 > budget=2048).
            for prefix_len in (512, 4096):
                x_pref = (mx.random.normal((1, prefix_len, 256)) * 0.25).astype(dtype)
                x_s4 = (mx.random.normal((1, 4, 256)) * 0.25).astype(dtype)
                mx.eval(x_pref, x_s4)

                def _build_int8_stock_cache() -> QSACache:
                    c = QSACache(compress_ratio=4)
                    for s0 in range(0, prefix_len, 512):
                        _ = attn(x_pref[:, s0 : s0 + 512, :], cache=c)
                        mx.eval(c.state)
                    rem = one_copy.convert_qsa_buffers_to_int8([c], prefix_len + 256)
                    assert rem == 0
                    assert c.kv_i8 is not None and c.kv.keys is None and c.kv.values is None
                    return c

                c_base = _build_int8_stock_cache()
                eng_before = int(launch_cuts.engagement_count("kv_int8_nax_attend"))
                out_base = attn(x_s4, cache=c_base)
                mx.eval(out_base)
                if use_gpu:
                    assert int(launch_cuts.engagement_count("kv_int8_nax_attend")) == eng_before + 1

                # Mutating suffix tokens [cut:] must leave outputs [:cut] bit-exact (0.0 diff).
                for cut in (1, 2, 3):
                    c_mut = _build_int8_stock_cache()
                    noise = (mx.random.normal((1, 4 - cut, 256)) * 25.0).astype(dtype)
                    x_mut = mx.concatenate([x_s4[:, :cut, :], x_s4[:, cut:, :] + noise], axis=1)
                    mx.eval(x_mut)
                    out_mut = attn(x_mut, cache=c_mut)
                    mx.eval(out_mut)
                    prefix_diff = float(
                        mx.max(mx.abs(out_base[:, :cut, :].astype(mx.float32) - out_mut[:, :cut, :].astype(mx.float32)))
                    )
                    suffix_diff = float(
                        mx.max(mx.abs(out_base[:, cut:, :].astype(mx.float32) - out_mut[:, cut:, :].astype(mx.float32)))
                    )
                    assert prefix_diff == 0.0, f"Future token leaked across S=4 chunk (prefix={prefix_len}, cut={cut}): {prefix_diff}"
                    assert suffix_diff > 0.01, "Adversarial mutation unexpectedly had no effect on mutated positions"

                # Also verify fixed-capacity TensorOffsetQSACache (exact MTP compiled-verify contract).
                c_stock_a = _build_int8_stock_cache()
                c_stock_b = _build_int8_stock_cache()
                plan = FixedM4CapacityPlan(
                    reserve_tokens=256,
                    bucket=prefix_len + 256,
                    indexer_budget=2048,
                    resize_rows=prefix_len + 256,
                )
                c_fix_a = TensorOffsetQSACache.from_qsa_cache(c_stock_a, reserve_tokens=256, capacity_plan=plan, kv_int8=True)
                c_fix_b = TensorOffsetQSACache.from_qsa_cache(c_stock_b, reserve_tokens=256, capacity_plan=plan, kv_int8=True)
                x_mut_fix = mx.concatenate([x_s4[:, :1, :], x_s4[:, 1:, :] + mx.array(25.0, dtype=dtype)], axis=1)
                mx.eval(x_mut_fix)
                eng_fix0 = int(launch_cuts.engagement_count("kv_int8_nax_attend"))
                out_fix_a = attn(x_s4, cache=c_fix_a)
                out_fix_b = attn(x_mut_fix, cache=c_fix_b)
                mx.eval(out_fix_a, out_fix_b)
                if use_gpu:
                    assert int(launch_cuts.engagement_count("kv_int8_nax_attend")) >= eng_fix0 + 2
                fix_diff = float(
                    mx.max(mx.abs(out_fix_a[:, :1, :].astype(mx.float32) - out_fix_b[:, :1, :].astype(mx.float32)))
                )
                assert fix_diff == 0.0, f"TensorOffsetQSACache future leak (prefix={prefix_len}): {fix_diff}"

            # Verify dense_mask vs _qsa_blocks_to_token_lists exact set equality & 0 duplicates
            # across all pos_start % 4 phases, including 100% tied pooled blocks.
            if use_gpu:
                q_idx = mx.random.normal((1, 4, 4, 128)).astype(dtype)
                p_rand = mx.random.normal((1, 1030, 128)).astype(dtype)
                p_tied = mx.repeat(p_rand[:, :1, :], 1030, axis=1)
                mx.eval(q_idx, p_rand, p_tied)
                for pooled_case in (p_rand, p_tied):
                    for pos_start in (4096, 4097, 4098, 4099):
                        t_tot = pos_start + 4
                        nb = t_tot // 4
                        dm = qsa_index_select(
                            q_idx, pooled_case[:, :nb], pos_start=pos_start, total_tokens=t_tot,
                            block_topk=512, compress_ratio=4, logical_blocks=nb, mode="dense_mask",
                        )
                        bids, bval, _ = qsa_index_select(
                            q_idx, pooled_case[:, :nb], pos_start=pos_start, total_tokens=t_tot,
                            block_topk=512, compress_ratio=4, logical_blocks=nb, mode="blocks",
                        )
                        tok_idx, tok_ok = qwen4_exp._qsa_blocks_to_token_lists(
                            bids, bval, pos_start=pos_start, total_tokens=t_tot, compress_ratio=4,
                        )
                        mx.eval(dm, tok_idx, tok_ok)
                        dm_np = np.asarray(dm)[0, 0]
                        idx_np = np.asarray(tok_idx)
                        ok_np = np.asarray(tok_ok)
                        for r in range(4):
                            dm_set = set(np.nonzero(dm_np[r])[0].tolist())
                            tl = idx_np[r][ok_np[r]].tolist()
                            assert len(tl) == len(set(tl)), f"Duplicate token in _qsa_blocks_to_token_lists at pos={pos_start}, r={r}"
                            assert dm_set == set(tl), f"Mask set mismatch at pos={pos_start}, r={r}"
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize(
    ("dtype", "step", "mean_limit", "max_limit"),
    [(mx.bfloat16, 1 / 256, 1e-6, 2e-6), (mx.float16, 1 / 2048, 7e-8, 1.1e-7)],
    ids=["bf16", "fp16"],
)
def test_v321_flashnext_int8_kv_multistep_s4_over_4096_kl_bound(
    dtype: mx.Dtype, step: float, mean_limit: float, max_limit: float
) -> None:
    """Multi-step S=4 over prefix=4096 + 256 eval tokens matches Lossless well under 0.002 nats.

    The limits are 1.5 to 2 times what the kernel and plain arithmetic on the same 8-bit cache give (BF16 6.5e-7 and 6.0e-7
    nats, FP16 3.7e-8 and 2.1e-8). In FP16, whose own rounding hides less, a score or a value off by one percent, or one
    wrong token among the 2,048 of a row, is past them. ``step`` is the format's rounding step at the size of the best score.
    """
    from contextlib import ExitStack
    from unittest.mock import patch

    from mtplx.kernels import launch_cuts, qsa_kv_int8_cache as ik

    prev_dev = mx.default_device()
    use_gpu = bool(prev_dev == mx.gpu and mx.metal.is_available())
    mx.set_default_device(mx.gpu if use_gpu else mx.cpu)
    try:
        with ExitStack() as stack:
            if not use_gpu:
                stack.enter_context(patch.object(ik, "quantize_kv_sym_int8", new=_quant_kv_sym_int8_cpu))
                stack.enter_context(patch.object(kva, "quantize_kv_sym_int8", new=_quant_kv_sym_int8_cpu))
            mx.random.seed(20261221)
            args = _make_flashnext_attention_args(hidden_size=256)
            model = qwen4_exp.TextModel(args)
            model.set_dtype(dtype)
            model.eval()
            mx.eval(model.parameters())

            prefix_len = 4096
            eval_len = 256
            step_size = 4
            ids = mx.random.randint(0, args.vocab_size, (prefix_len + eval_len,), dtype=mx.int32).tolist()
            ids_pref = ids[:prefix_len]
            ids_eval = ids[prefix_len:]

            c_ref = model.make_cache()
            c_cand = model.make_cache()
            for s0 in range(0, prefix_len, 512):
                x = mx.array([ids_pref[s0 : s0 + 512]], dtype=mx.int32)
                _ = model(x, cache=c_ref, emit_logits=False)
                mx.eval([c.state for c in c_ref if c is not None])
                _ = model(x, cache=c_cand, emit_logits=False)
                mx.eval([c.state for c in c_cand if c is not None])

            rem = one_copy.convert_qsa_buffers_to_int8(c_cand, prefix_len + eval_len + 256)
            assert rem == 0
            qsa_cand = one_copy.qsa_entries(c_cand)
            qsa_ref = one_copy.qsa_entries(c_ref)
            assert len(qsa_cand) == 1 and qsa_cand[0].kv_i8 is not None
            assert qsa_cand[0].kv.keys is None and qsa_cand[0].kv.values is None

            eng_before = int(launch_cuts.engagement_count("kv_int8_nax_attend"))
            kls: list[np.ndarray] = []
            leads: list[np.ndarray] = []
            same_word: list[np.ndarray] = []
            for s0 in range(0, eval_len, step_size):
                x = mx.array([ids_eval[s0 : s0 + step_size]], dtype=mx.int32)
                lr = model(x, cache=c_ref, emit_logits=True)
                lc = model(x, cache=c_cand, emit_logits=True)
                # In 64 bits: logarithms in 32 lose more than the difference that is measured here.
                ref, cand = (np.asarray(z[0].astype(mx.float32)).astype(np.float64) for z in (lr, lc))
                lpr, lpc = (z - np.logaddexp.reduce(z, axis=-1, keepdims=True) for z in (ref, cand))
                kls.append(np.sum(np.exp(lpr) * (lpr - lpc), axis=-1))
                best = np.sort(ref, axis=-1)[:, -2:]
                leads.append(best[:, 1] - best[:, 0])
                same_word.append(ref.argmax(axis=-1) == cand.argmax(axis=-1))
            eng_after = int(launch_cuts.engagement_count("kv_int8_nax_attend"))

            expected_steps = eval_len // step_size
            if use_gpu:
                assert eng_after - eng_before == expected_steps
            kl_all = np.concatenate(kls, axis=0)
            mean_kl = float(np.mean(kl_all))
            max_kl = float(np.max(kl_all))
            assert mean_kl < mean_limit, f"mean KL {mean_kl:.2e} nats ({dtype})"
            assert max_kl < max_limit, f"max KL {max_kl:.2e} nats ({dtype})"
            # The weights are random: in BF16 the two best words of every tenth place lie within one rounding step, and which
            # comes first there is chance. A word that leads by four steps has to come first every time.
            lead, same = np.concatenate(leads), np.concatenate(same_word)
            clear = lead >= 4 * step
            assert clear.sum() >= 192, int(clear.sum())
            assert same[clear].all(), f"another first word ({dtype}) where the lossless one led by {lead[clear & ~same]} nats"
            assert int(qsa_cand[0].offset) == prefix_len + eval_len
            assert int(qsa_cand[0].pooled_len) == int(qsa_ref[0].pooled_len)
    finally:
        mx.set_default_device(prev_dev)


def test_v321_smode_runtime_kv_quant_active_qsa_int8_honest_reporting(
    tmp_path: Path,
) -> None:
    """smode_runtime['kv_quant_active'] reports 'qsa-int8' iff Flash-Next INT8 QSA KV engaged."""
    from mtplx import generation as gen
    from mtplx.runtime import MTPContract, MTPLXRuntime

    ta_fn = qwen4_exp.TextArgs.from_dict({**FLASH_NEXT_CONFIG, "model_type": "qwen4_exp_text"})
    rt_fn = MTPLXRuntime(
        SimpleNamespace(language_model=SimpleNamespace(args=ta_fn)),
        None,
        tmp_path / "Qwen3.8-Flash-Next-MTPLX-Bare-Speed",
        True,
        MTPContract(),
    )
    rt_fn.compute_mode = ComputeMode.SMODE_STANDARD
    rt_fn.qwen4_fixed_m4_compiled_verify = True

    sess = gen._SModeRequestSession(rt_fn, ComputeMode.SMODE_STANDARD, prompt_len=4096, max_tokens=256)
    assert sess.qsa_kv_int8_active is False
    assert sess.receipt()["qsa_kv_int8_active"] is False

    sess.qsa_kv_int8_active = True
    rec = sess.receipt()
    assert rec["qsa_kv_int8_active"] is True

    args_smode = SimpleNamespace(paged_kv_quantization="off")

    # 1. Active via v3_smode receipt (settled Flash-Next S-Mode INT8 KV).
    assert (
        srv._resolve_smode_kv_quant_active(
            None, args=args_smode, runtime=None, mode_wire="smode_std", stats={"v3_smode": rec}
        )
        == "qsa-int8"
    )

    # 2. Active via exact Cell 3 Phase 1 fixed_m4_admission convert_int8 / adopted / compiled_verify shape.
    stats_convert = {
        "fixed_m4_admission": {
            "engaged": True,
            "promotion": "convert_int8",
            "reason": "admitted",
        }
    }
    assert (
        srv._resolve_smode_kv_quant_active(
            None, args=args_smode, runtime=None, mode_wire="smode_std", stats=stats_convert
        )
        == "qsa-int8"
    )

    stats_adopted_int8 = {
        "fixed_m4_admission": {
            "engaged": True,
            "promotion": "adopted",
            "qsa_kv_int8_active": True,
            "reason": "admitted",
        }
    }
    assert (
        srv._resolve_smode_kv_quant_active(
            None, args=args_smode, runtime=None, mode_wire="smode_std", stats=stats_adopted_int8
        )
        == "qsa-int8"
    )

    stats_cv_sym_int8 = {
        "graphbank": {
            "compiled_verify": {
                "fixed_m4": {"kv_layout": {"mode": "sym_int8", "kv_layout": "qsa_sym_int8"}},
                "native_engine": {"cut_dispatches": {"kv_int8_nax_attend": 4692}},
            }
        }
    }
    assert (
        srv._resolve_smode_kv_quant_active(
            None, args=args_smode, runtime=None, mode_wire="smode_std", stats=stats_cv_sym_int8
        )
        == "qsa-int8"
    )

    # 3. Lossless NEVER reports 'qsa-int8' even if stale stats are passed.
    assert (
        srv._resolve_smode_kv_quant_active(
            None, args=args_smode, runtime=None, mode_wire="lossless", stats={"v3_smode": rec, **stats_convert}
        )
        == "off"
    )

    # 4. S-Mode with --kv-quant off / dense fixed_m4 / memory_gate refusal reports 'off'.
    stats_kv_off = {
        "v3_smode": {**rec, "qsa_kv_int8_active": False, "kv_quant_runtime_enabled": False},
        "fixed_m4_admission": {
            "engaged": True,
            "promotion": "adopted",
            "qsa_kv_int8_active": False,
            "reason": "admitted",
        },
        "graphbank": {
            "compiled_verify": {
                "fixed_m4": {"kv_layout": {"mode": "dense", "kv_layout": "token_major"}},
                "native_engine": {"cut_dispatches": {}},
            }
        },
    }
    assert (
        srv._resolve_smode_kv_quant_active(
            None, args=args_smode, runtime=None, mode_wire="smode_std", stats=stats_kv_off
        )
        == "off"
    )

    stats_mem_refused = {
        "v3_smode": {**rec, "qsa_kv_int8_active": False, "kv_quant_runtime_enabled": False},
        "fixed_m4_admission": {
            "engaged": False,
            "promotion": "convert_int8",
            "qsa_kv_int8_active": False,
            "reason": "memory_gate",
        },
    }
    assert (
        srv._resolve_smode_kv_quant_active(
            None, args=args_smode, runtime=None, mode_wire="smode_std", stats=stats_mem_refused
        )
        == "off"
    )


def test_v321_r2_p1_smode_int8_kv_telemetry_no_507_leak_or_partial_overstate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Close R2 P1 #1: zero-work 507 never inherits prior qsa-int8; dense/mixed caches stay off."""
    import time
    from unittest.mock import patch

    from mlx_lm.models.cache import ArraysCache

    from mtplx import generation as gen
    from mtplx import nax_detect
    from mtplx.kernels import qsa_kv_int8_cache as ik
    from mtplx.runtime import MTPContract
    from mtplx.sampling import SamplerConfig

    monkeypatch.delenv("MTPLX_PAGED_KV_QUANT", raising=False)
    monkeypatch.delenv("MTPLX_VLLM_METAL_PAGED_KV_QUANT", raising=False)

    # (a) Successful INT8 request followed by zero-work HTTP 507 refusal -> "off".
    st = SimpleNamespace(
        compute_mode=ComputeMode.SMODE_STANDARD,
        args=SimpleNamespace(generation_mode="mtp", paged_kv_quantization="off"),
    )

    def _record_507(label: str) -> dict[str, object]:
        err = srv.HTTPException(
            status_code=507, detail={"error": "v3_scheduler_admission_refused"}
        )
        with (
            patch.object(srv, "_record_request_metrics", return_value=False) as sink,
            patch.object(srv, "_mlx_allocator_public_stats", return_value={}),
        ):
            srv._record_stream_error_metric(
                st,
                response_id=label,
                session_id="other-session",
                prompt_tokens=1024,
                streamed_completion_tokens=0,
                stream_started_s=time.perf_counter(),
                error=err,
                request_observability={},
            )
        return sink.call_args.args[1]

    cold_507 = _record_507("cold-507")
    assert cold_507["error_status"] == 507
    assert cold_507["verify_total_rounds"] == 0
    assert cold_507["completion_tokens"] == 0
    assert cold_507["smode_runtime"]["kv_quant_active"] == "off"

    # Replay archived Flash-Next S-Mode receipts (hermetic mirror + live archive if present).
    archived_path = (
        Path(__file__).parents[1]
        / "outputs/v32-plan-20261219/gpu_cell3_v321/phase1_flashnext_smode_20261220T032409Z.req.jsonl"
    )
    if archived_path.is_file():
        archived_rows = [
            json.loads(line)
            for line in archived_path.read_text().splitlines()
            if line.strip()
        ]
        assert len(archived_rows) == 11
    else:
        archived_rows = [
            {
                "fixed_m4_admission": {
                    "engaged": True,
                    "promotion": "convert_int8",
                    "reason": "admitted",
                },
                "compiled_verify": {
                    "fixed_m4": {
                        "kv_layout": {
                            "mode": "sym_int8",
                            "kv_layout": "qsa_sym_int8",
                            "leaves_per_layer": 7,
                        }
                    },
                    "native_engine": {"cut_dispatches": {"kv_int8_nax_attend": 24}},
                },
            }
        ]
    archived_payloads = [
        srv._build_smode_runtime_payload(
            st,
            resolved_mode=st.compute_mode,
            stats=row,
            include_last_request_cache=False,
        )
        for row in archived_rows
    ]
    assert {p["kv_quant_active"] for p in archived_payloads} == {"qsa-int8"}

    # Record the active INT8 receipt on server state; /health sees qsa-int8,
    # while a subsequent zero-work 507 refusal MUST stay "off" (and never clobber /health).
    srv._record_session_native_totals(st, {"smode_runtime": archived_payloads[-1]})
    health_view = srv._build_smode_runtime_payload(
        st,
        resolved_mode=st.compute_mode,
        stats=None,
        include_last_request_cache=True,
    )
    assert health_view["kv_quant_active"] == "qsa-int8"

    after_active_507 = _record_507("after-active-507")
    assert after_active_507["error_status"] == 507
    assert after_active_507["verify_total_rounds"] == 0
    assert after_active_507["completion_tokens"] == 0
    assert after_active_507["smode_runtime"]["kv_quant_active"] == "off"

    # A stream_error row must not wipe the server's /health last-active status.
    srv._record_session_native_totals(st, after_active_507)
    health_after_507 = srv._build_smode_runtime_payload(
        st,
        resolved_mode=st.compute_mode,
        stats=None,
        include_last_request_cache=True,
    )
    assert health_after_507["kv_quant_active"] == "qsa-int8"

    # Even if runtime holds a live INT8 cache or session, allow_last_request_fallback=False
    # with stats=None refuses to inherit server-global state.
    st_with_rt = SimpleNamespace(
        compute_mode=ComputeMode.SMODE_STANDARD,
        args=SimpleNamespace(generation_mode="mtp", paged_kv_quantization="off"),
        _last_qsa_kv_int8_active=True,
        runtime=SimpleNamespace(
            cache=[_make_qsa_int8_cache(64, capacity=256)],
            smode_session=SimpleNamespace(qsa_kv_int8_active=True),
        ),
    )
    assert (
        srv._resolve_smode_kv_quant_active(
            st_with_rt,
            args=st_with_rt.args,
            runtime=st_with_rt.runtime,
            mode_wire="smode_std",
            stats=None,
            allow_last_request_fallback=False,
        )
        == "off"
    )
    # Mixed runtime cache [INT8, dense] must NOT report qsa-int8 even on /health.
    st_mixed_rt = SimpleNamespace(
        compute_mode=ComputeMode.SMODE_STANDARD,
        args=SimpleNamespace(generation_mode="mtp", paged_kv_quantization="off"),
        runtime=SimpleNamespace(
            cache=[
                _make_qsa_int8_cache(64, capacity=256),
                _make_qsa_dense_cache(64, capacity=256),
            ]
        ),
    )
    assert (
        srv._resolve_smode_kv_quant_active(
            st_mixed_rt,
            args=st_mixed_rt.args,
            runtime=st_mixed_rt.runtime,
            mode_wire="smode_std",
            stats=None,
            allow_last_request_fallback=True,
        )
        == "off"
    )

    st.compute_mode = ComputeMode.LOSSLESS
    lossless_507 = _record_507("lossless-507")
    assert lossless_507["smode_runtime"]["kv_quant_active"] == "off"

    # (b)/(c)/(d) Exercise generate_mtpk + server receipt on dense 1-token, mixed 3-layer,
    # blocked 3-layer, compiled-verify-off, and full 3-layer conversions.
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        ta = qwen4_exp.TextArgs.from_dict(
            {**FLASH_NEXT_CONFIG, "model_type": "qwen4_exp_text"}
        )
        model_dir = tmp_path / "Qwen3.8-Flash-Next-MTPLX-Bare-Speed"
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "config.json").write_text(
            json.dumps(
                {"text_config": {**FLASH_NEXT_CONFIG, "model_type": "qwen4_exp_text"}}
            )
        )

        def _build_cold_trunk(n_rows: int) -> list[object]:
            gdn = ArraysCache(size=2)
            gdn[0] = mx.zeros((1, 4, 8), dtype=mx.float32)
            gdn[1] = mx.zeros((1, 4, 8), dtype=mx.float32)
            mx.eval(gdn[0], gdn[1])
            return [_make_qsa_dense_cache(n_rows, capacity=1024, kv_dtype=mx.bfloat16), gdn]

        class _SyntheticRuntime:
            qwen4_fixed_m4_compiled_verify = True
            dense_verify_default = False
            model_path = model_dir
            mtp_enabled = True
            compute_mode = ComputeMode.SMODE_STANDARD
            metal_memory_limit_bytes = 90 * GIB
            tokenizer = SimpleNamespace(decode=lambda toks: "", eos_token_ids=set())
            a3b_compiled_target_prefix_factory = None
            a3b_whole_moe_installed = False
            qwen4_relaxed_draft_ties = False
            contract = MTPContract()

            def forward_ar_capture(self, *_a, **_kw):
                raise AssertionError("max_tokens=1 probe must not invoke verify forward")

            def __init__(self) -> None:
                self.model = SimpleNamespace(
                    language_model=SimpleNamespace(
                        args=ta,
                        model=SimpleNamespace(layers=[]),
                        make_cache=lambda: [QSACache(4), ArraysCache(size=2)],
                        make_mtp_cache=lambda: [QSACache(4)],
                    ),
                    make_cache=lambda: [QSACache(4), ArraysCache(size=2)],
                    make_mtp_cache=lambda: [QSACache(4)],
                )

        def _run_case(case: str) -> tuple[list[int], dict[str, object], str]:
            with monkeypatch.context() as m:
                m.setattr(nax_detect, "nax_available", lambda: True)
                m.setenv("MTPLX_QSA_KV_INT8", "1")
                m.setenv("MTPLX_COMPILED_VERIFY", "off" if case == "off" else "on")
                m.setenv("MTPLX_ONE_COPY", "0" if case == "copied" else "1")
                rt = _SyntheticRuntime()
                n_prompt = 640
                ids = list(range(500, 500 + n_prompt))
                pre = _build_cold_trunk(n_prompt)
                if case in ("mixed", "blocked", "full"):
                    pre.extend([_build_cold_trunk(n_prompt)[0] for _ in range(2)])
                draft = [_make_qsa_dense_cache(n_prompt - 1, capacity=1024, kv_dtype=mx.bfloat16)]
                logits = mx.zeros((1, 16), dtype=mx.float32).at[0, 3].add(5.0)
                hidden = mx.ones((1, 1, 8), dtype=mx.float32)
                mx.eval(logits, hidden)

                def _fake_prefill(*_a, **_kw):
                    return gen.PromptState(
                        token_prefix=tuple(ids),
                        trunk_cache=pre,
                        logits=logits,
                        hidden=hidden,
                        committed_mtp_cache=draft,
                        mtp_history_policy="committed",
                        mtp_history_window_tokens=n_prompt - 1,
                        mtp_history_position_base=0,
                        prompt_eval_time_s=0.01,
                        prompt_mtp_history_time_s=0.0,
                        cache_restore_time_s=0.0,
                        cached_tokens=0,
                        suffix_tokens=n_prompt,
                        cache_hit=False,
                        cache_source="cold",
                        cache_miss_reason="cold",
                        restore_mode="cold",
                        gdn_boundaries=[],
                        lease_point=None,
                    )

                m.setattr(gen, "restore_or_prefill_prompt_state", _fake_prefill)
                m.setattr(gen, "_mlx_live_memory_bytes", lambda: 85 * GIB)
                if case in ("mixed", "blocked", "full"):
                    m.setattr(ik, "quantize_kv_sym_int8", _quant_kv_sym_int8_cpu)
                    m.setattr(kva, "quantize_kv_sym_int8", _quant_kv_sym_int8_cpu)

                    def _resize_layers(_rt, cache_arg, plan_arg, receipt_arg, **_kw):
                        budget = iter(
                            [True, False, False]
                            if case == "mixed"
                            else [case == "full"] * 3
                        )
                        left = one_copy.convert_qsa_buffers_to_int8(
                            cache_arg, plan_arg.resize_rows, admit=lambda _n: next(budget)
                        )
                        if left:
                            receipt_arg.update(
                                engaged=False,
                                reason="memory_gate",
                                resize_layers_left=left,
                            )
                        return left == 0

                    m.setattr(gen, "_qwen4_fixed_m4_resize_held", _resize_layers)

                out = gen.generate_mtpk(
                    rt,
                    ids,
                    max_tokens=1,
                    sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                    speculative_depth=3,
                    verify_strategy="batched",
                    compute_mode=ComputeMode.SMODE_STANDARD,
                )
                stats_dict = vars(out.stats)
                row = srv._build_smode_runtime_payload(
                    SimpleNamespace(
                        args=SimpleNamespace(paged_kv_quantization="off"), runtime=rt
                    ),
                    resolved_mode=ComputeMode.SMODE_STANDARD,
                    stats=stats_dict,
                    include_last_request_cache=False,
                )
                leaves = [len(e.state) for e in one_copy.qsa_entries(pre)]
                return leaves, dict(stats_dict["fixed_m4_admission"]), row["kv_quant_active"]

        leaves_off, f4_off, kv_off = _run_case("off")
        assert leaves_off == [4]
        assert f4_off["qsa_kv_int8_active"] is False
        assert kv_off == "off"

        leaves_copied, f4_copied, kv_copied = _run_case("copied")
        assert leaves_copied == [4]
        assert f4_copied["promotion"] == "copied"
        assert f4_copied["qsa_kv_int8_active"] is False
        assert kv_copied == "off"

        leaves_cpu, f4_cpu, kv_cpu = _run_case("unmodified_cpu")
        assert leaves_cpu == [4]
        assert f4_cpu["promotion"] == "convert_int8"
        assert f4_cpu["qsa_kv_int8_active"] is False
        assert kv_cpu == "off"

        leaves_blocked, f4_blocked, kv_blocked = _run_case("blocked")
        assert leaves_blocked == [4, 4, 4]
        assert f4_blocked["qsa_kv_int8_active"] is False
        assert "qsa_kv_int8_partial" not in f4_blocked
        assert kv_blocked == "off"

        leaves_mixed, f4_mixed, kv_mixed = _run_case("mixed")
        assert leaves_mixed == [6, 4, 4]
        assert f4_mixed["qsa_kv_int8_active"] is False
        assert f4_mixed["qsa_kv_int8_partial"] is True
        assert f4_mixed["qsa_kv_int8_layers"] == 1
        assert f4_mixed["qsa_layers_total"] == 3
        assert kv_mixed == "off"

        leaves_full, f4_full, kv_full = _run_case("full")
        assert leaves_full == [6, 6, 6]
        assert f4_full["qsa_kv_int8_active"] is True
        assert "qsa_kv_int8_partial" not in f4_full
        assert kv_full == "qsa-int8"
    finally:
        mx.set_default_device(prev_dev)
