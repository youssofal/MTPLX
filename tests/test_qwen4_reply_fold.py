"""Class-A bit-exact tests for reply-boundary full state fold (GDN + PLE + QSA)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache

from mtplx.cache_bank.codec import (
    CODEC_SCHEMA_VERSION,
    LEGACY_CODEC_SCHEMA_VERSION,
    decode_payload,
    decode_payload_prefix,
    encode_payload,
    encode_staged_payload,
    stage_payload,
)
from mtplx.cache_state import CacheSnapshot
from mtplx.checkpoint_anchors import (
    AnchorPlan,
    CheckpointSink,
    assistant_reply_end_positions,
    configure_reply_end_markers,
    configure_turn_markers,
    last_assistant_reply_end,
    register_reply_end_boundary,
    reply_end_checkpoint_enabled,
    reply_end_markers,
    retain_checkpoints,
    turn_markers,
)
from mtplx.gdn_capture import (
    commit_captured_reply_fold,
    extract_gdn_reply_boundary_states,
)
from mtplx.models.qwen4_exp import QSACache, QSAIndexer, TextArgs
from mtplx.qwen4_reply_fold import (
    REPLY_FOLD_AUX_KEY,
    REPLY_FOLD_SCHEMA_VERSION,
    ReplyFoldSnapshot,
    attach_reply_fold_to_aux,
    extract_qwen4_cache_topology,
    extract_reply_fold_from_aux,
    fold_cache_reply_boundary,
    fold_ple_conv_history,
    fold_ple_ngram_tail,
    fold_qsa_pending_indexer_keys,
    fold_reply_boundary_state,
    reply_boundary_fold_enabled,
    restore_reply_boundary_state,
)


def _raw_bits_equal(left: mx.array, right: mx.array) -> bool:
    """Strict bitwise equality across bfloat16, float16, float32, and int dtypes."""
    mx.eval(left, right)
    assert left.dtype == right.dtype, f"dtype mismatch: {left.dtype} vs {right.dtype}"
    assert tuple(left.shape) == tuple(right.shape), (
        f"shape mismatch: {tuple(left.shape)} vs {tuple(right.shape)}"
    )
    if left.size == 0:
        return True
    view_by_size = {1: mx.uint8, 2: mx.uint16, 4: mx.uint32, 8: mx.uint64}
    view_dt = view_by_size[int(left.dtype.size)]
    return bool(mx.all(left.view(view_dt) == right.view(view_dt)).item())


def _rand_tensor(
    rng: np.random.Generator, shape: tuple[int, ...], dtype: mx.Dtype
) -> mx.array:
    arr = mx.array(rng.standard_normal(shape).astype(np.float32)).astype(dtype)
    mx.eval(arr)
    return arr


def _assert_no_mlx_arrays(obj: Any) -> None:
    assert not isinstance(obj, mx.array), "staged payload leaked an mx.array reference"
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_mlx_arrays(k)
            _assert_no_mlx_arrays(v)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_no_mlx_arrays(item)
    elif hasattr(obj, "__dict__"):
        for v in obj.__dict__.values():
            _assert_no_mlx_arrays(v)


def _synth_gdn_step(
    ssm_state: mx.array,
    k: mx.array,
    v: mx.array,
    decay: mx.array,
    beta: mx.array,
) -> tuple[mx.array, list[mx.array]]:
    """Deterministic float32 gated-delta recurrence oracle over [B, T, ...]."""
    cur = ssm_state.astype(mx.float32)
    step_states: list[mx.array] = []
    t_len = int(k.shape[1])
    for t in range(t_len):
        kt = k[:, t].astype(mx.float32)  # [B, H, Dk]
        vt = v[:, t].astype(mx.float32)  # [B, H, Dv]
        gt = decay[:, t].astype(mx.float32)[..., None, None]  # [B, H, 1, 1]
        bt = beta[:, t].astype(mx.float32)[..., None]  # [B, H, 1]
        decayed = cur * gt
        kv_mem = mx.sum(decayed * kt[:, :, None, :], axis=-1)  # [B, H, Dv]
        delta = (vt - kv_mem) * bt  # [B, H, Dv]
        cur = decayed + delta[:, :, :, None] * kt[:, :, None, :]
        step_states.append(cur)
    return cur, step_states


def _synth_conv1d_advance(
    prior: mx.array, rows: mx.array, weight: mx.array, *, dilation: int = 1
) -> tuple[mx.array, mx.array]:
    """Depthwise causal conv1d oracle matching Qwen4 GDN/PLE conv state semantics."""
    s_len = int(rows.shape[1])
    hist_len = int(prior.shape[1])
    channels = int(rows.shape[2])
    window = mx.concatenate([prior, rows], axis=1)
    out = mx.conv1d(window, weight, stride=1, padding=0, dilation=dilation, groups=channels)
    return out[:, -s_len:, :], window[:, -hist_len:, :]


def _make_tiny_qsa_indexer(dtype: mx.Dtype, *, dim: int = 32, ratio: int = 4) -> QSAIndexer:
    args = TextArgs(
        hidden_size=dim,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=dim,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=dim,
        indexer_budget=64,
        indexer_compress_ratio=ratio,
        partial_rotary_factor=0.5,
        mrope_section=[2, 2, 4],
        mrope_interleaved=False,
    )
    idx = QSAIndexer(args)
    rng = np.random.default_rng(77)
    idx.k_layernorm.weight = _rand_tensor(rng, (dim,), dtype)
    return idx


@dataclass
class _FakeRot8Adapter:
    committed_blocks: int
    reset_calls: int = 0

    def reset(self) -> None:
        self.reset_calls += 1
        self.committed_blocks = 0


def test_reply_boundary_fold_env_toggle(monkeypatch):
    monkeypatch.delenv("MTPLX_REPLY_BOUNDARY_FOLD", raising=False)
    assert reply_boundary_fold_enabled() is True
    assert reply_end_checkpoint_enabled() is True

    for off in ("0", "false", "FALSE", "off", "no", " 0 "):
        monkeypatch.setenv("MTPLX_REPLY_BOUNDARY_FOLD", off)
        assert reply_boundary_fold_enabled() is False
        assert reply_end_checkpoint_enabled() is False

    for on in ("1", "true", "yes", "on"):
        monkeypatch.setenv("MTPLX_REPLY_BOUNDARY_FOLD", on)
        assert reply_boundary_fold_enabled() is True
        assert reply_end_checkpoint_enabled() is True

    monkeypatch.setenv("MTPLX_REPLY_BOUNDARY_FOLD", "0")
    gdn = ArraysCache(size=2)
    gdn[0] = mx.zeros((1, 3, 8), dtype=mx.bfloat16)
    gdn[1] = mx.zeros((1, 2, 4, 4), dtype=mx.float32)
    assert fold_cache_reply_boundary([gdn], token_count=5) is None
    assert fold_cache_reply_boundary([gdn], token_count=5, respect_env=False) is not None


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("hist_len", [3, 9])
@pytest.mark.parametrize("fold_rows", [0, 1, 2, 3, 4, 5, 7, 13])
def test_fold_ple_conv_history_and_ngram_all_shift_lengths(
    dtype: mx.Dtype, hist_len: int, fold_rows: int
):
    rng = np.random.default_rng(100 + hist_len * 31 + fold_rows)
    prior = _rand_tensor(rng, (1, hist_len, 16), dtype)
    total_spec = max(fold_rows + 3, 4)
    spec_rows = _rand_tensor(rng, (1, total_spec, 16), dtype)
    prior_ids = mx.array([[101, 102]], dtype=mx.int64)
    spec_ids = mx.array(
        [[200 + i for i in range(total_spec)]], dtype=mx.int64
    )

    folded_only = fold_ple_conv_history(prior, spec_rows, fold_rows)
    assert isinstance(folded_only, mx.array)
    expected_hist = mx.concatenate([prior, spec_rows[:, :fold_rows, :]], axis=1)[
        :, -hist_len:, :
    ]
    assert _raw_bits_equal(folded_only, expected_hist)

    folded_hist, folded_ids = fold_ple_conv_history(
        prior,
        spec_rows,
        fold_rows,
        prior_ngram_tokens=prior_ids,
        accepted_token_ids=spec_ids,
    )
    expected_ids = mx.concatenate([prior_ids, spec_ids[:, :fold_rows]], axis=1)[:, -2:]
    assert _raw_bits_equal(folded_hist, expected_hist)
    assert _raw_bits_equal(folded_ids, expected_ids)

    # Cold-start padding: zeros for conv history, eos_id for n-gram tail.
    eos_id = 248046
    cold_hist, cold_ids = fold_ple_conv_history(
        None,
        spec_rows,
        fold_rows,
        accepted_token_ids=spec_ids,
        hist_len=hist_len,
        ngram_context_len=2,
        eos_id=eos_id,
    )
    cold_zero = mx.zeros((1, hist_len, 16), dtype=dtype)
    cold_eos = mx.full((1, 2), eos_id, dtype=mx.int64)
    assert _raw_bits_equal(
        cold_hist,
        mx.concatenate([cold_zero, spec_rows[:, :fold_rows, :]], axis=1)[:, -hist_len:, :],
    )
    assert _raw_bits_equal(
        cold_ids,
        mx.concatenate([cold_eos, spec_ids[:, :fold_rows]], axis=1)[:, -2:],
    )


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("hist_len", [3, 9])
def test_fold_ple_conv_history_tree_masked_paths(dtype: mx.Dtype, hist_len: int):
    rng = np.random.default_rng(42 + hist_len)
    prior = _rand_tensor(rng, (1, hist_len, 12), dtype)
    tree_rows = _rand_tensor(rng, (1, 8, 12), dtype)
    prior_ids = mx.array([[11, 22]], dtype=mx.int64)
    tree_ids = mx.array([[30, 31, 32, 33, 34, 35, 36, 37]], dtype=mx.int64)

    # Accepted non-contiguous tree path: nodes [0, 2, 5, 7].
    bool_mask = [True, False, True, False, False, True, False, True]
    int_mask = [1, 0, 1, 0, 0, 1, 0, 1]
    mx_mask = mx.array(bool_mask)
    bitmask = (1 << 0) | (1 << 2) | (1 << 5) | (1 << 7)
    kept_indices = [0, 2, 5, 7]

    for fold_rows in (1, 2, 3, 4):
        sub_idx = mx.array(kept_indices[:fold_rows], dtype=mx.int32)
        exp_hist = mx.concatenate([prior, mx.take(tree_rows, sub_idx, axis=1)], axis=1)[
            :, -hist_len:, :
        ]
        exp_ids = mx.concatenate([prior_ids, mx.take(tree_ids, sub_idx, axis=1)], axis=1)[
            :, -2:
        ]
        for mask_form in (bool_mask, int_mask, mx_mask, bitmask):
            got_h, got_ids = fold_ple_conv_history(
                prior,
                tree_rows,
                fold_rows,
                retained_row_mask=mask_form,
                prior_ngram_tokens=prior_ids,
                accepted_token_ids=tree_ids,
            )
            assert _raw_bits_equal(got_h, exp_hist)
            assert _raw_bits_equal(got_ids, exp_ids)

    with pytest.raises(ValueError):
        fold_ple_conv_history(prior, tree_rows, 5, retained_row_mask=bool_mask)
    with pytest.raises(ValueError):
        fold_ple_conv_history(prior, tree_rows, 2, retained_row_mask=[True, False])
    with pytest.raises(ValueError):
        fold_ple_ngram_tail(prior_ids, tree_ids, -1)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("prior_count", [0, 1, 2, 3])
@pytest.mark.parametrize("fold_rows", [0, 1, 2, 3, 4, 5, 7, 13])
def test_fold_qsa_pending_indexer_keys_all_mod4_phases(
    dtype: mx.Dtype, prior_count: int, fold_rows: int
):
    rng = np.random.default_rng(500 + prior_count * 17 + fold_rows)
    dim = 16
    bsize = 4
    prior = _rand_tensor(rng, (1, prior_count, dim), dtype) if prior_count else None
    spec_w = max(fold_rows + 2, 2)
    new_keys = _rand_tensor(rng, (1, spec_w, dim), dtype)

    res = fold_qsa_pending_indexer_keys(
        prior, prior_count, new_keys, fold_rows, block_size=bsize
    )
    total = prior_count + fold_rows
    expected_n_blocks = total // bsize
    expected_rem = total % bsize
    assert res.pending_count == expected_rem

    parts = []
    if prior is not None:
        parts.append(prior)
    if fold_rows > 0:
        parts.append(new_keys[:, :fold_rows, :])
    full = (
        mx.concatenate(parts, axis=1)
        if parts
        else mx.zeros((1, 0, dim), dtype=dtype)
    )
    assert res.pending_keys is not None
    assert _raw_bits_equal(res.pending_keys, full[:, expected_n_blocks * bsize :, :])

    if expected_n_blocks == 0:
        assert res.completed_blocks is None
    else:
        assert res.completed_blocks is not None
        grouped = full[:, : expected_n_blocks * bsize, :].reshape(
            1, expected_n_blocks, bsize, dim
        )
        expected_blocks = mx.mean(grouped.astype(mx.float32), axis=2).astype(dtype)
        assert _raw_bits_equal(res.completed_blocks, expected_blocks)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("prompt_len", [5, 8, 9, 11])
@pytest.mark.parametrize("reply_len", [1, 2, 3, 4, 5, 7, 13, 64])
def test_multiturn_spec_decode_fold_restore_bit_exact_vs_full_prefill(
    dtype: mx.Dtype, prompt_len: int, reply_len: int
):
    """(prefill T1 + decode reply L in spec chunks 1..8 + fold + restore + T2)
    must match (fresh full prefill of T1 + reply + T2) bit-for-bit."""
    rng = np.random.default_rng(1206 + prompt_len * 101 + reply_len)
    turn2_len = 6
    total_len = prompt_len + reply_len + turn2_len

    # Tiny Qwen4 geometry: 1 pure GDN (layer 0), 1 GDN+PLE (layer 1, dilated hist=9),
    # 1 GDN+PLE (layer 2, 3-row hist=3), 1 QSA indexer layer (layer 3, ratio=4).
    conv_dim = 12
    gdn_keep = 3
    heads, dk, dv = 2, 8, 8
    ple_dim = 16
    qsa_dim = 32
    eos_id = 248046

    gdn_conv_w = _rand_tensor(rng, (conv_dim, 4, 1), dtype)
    ple_w_d3 = _rand_tensor(rng, (ple_dim, 4, 1), dtype)
    ple_w_d1 = _rand_tensor(rng, (ple_dim, 4, 1), dtype)
    indexer = _make_tiny_qsa_indexer(dtype, dim=qsa_dim, ratio=4)

    all_ids = mx.array(
        [rng.integers(10, 5000, size=total_len, dtype=np.int64).tolist()],
        dtype=mx.int64,
    )
    all_qkv = _rand_tensor(rng, (1, total_len, conv_dim), dtype)
    all_k = _rand_tensor(rng, (1, total_len, heads, dk), dtype) * 0.2
    all_v = _rand_tensor(rng, (1, total_len, heads, dv), dtype) * 0.2
    all_decay = mx.array(
        rng.uniform(0.7, 0.99, size=(1, total_len, heads)).astype(np.float32)
    )
    all_beta = mx.array(
        rng.uniform(0.05, 0.3, size=(1, total_len, heads)).astype(np.float32)
    )
    all_ple_rows = _rand_tensor(rng, (1, total_len, ple_dim), dtype)
    all_raw_keys = _rand_tensor(rng, (1, total_len, qsa_dim), dtype)

    # --- Reference: fresh full prefill of T1 + reply + T2 ---
    ref_conv_out, ref_gdn_conv = _synth_conv1d_advance(
        mx.zeros((1, gdn_keep, conv_dim), dtype=dtype), all_qkv, gdn_conv_w, dilation=1
    )
    ref_gdn_ssm, _ = _synth_gdn_step(
        mx.zeros((1, heads, dv, dk), dtype=mx.float32),
        all_k,
        all_v,
        all_decay,
        all_beta,
    )
    ref_ple_out_d3, ref_ple_hist_d3 = _synth_conv1d_advance(
        mx.zeros((1, 9, ple_dim), dtype=dtype), all_ple_rows, ple_w_d3, dilation=3
    )
    ref_ple_out_d1, ref_ple_hist_d1 = _synth_conv1d_advance(
        mx.zeros((1, 3, ple_dim), dtype=dtype), all_ple_rows, ple_w_d1, dilation=1
    )
    ref_ple_ng = mx.concatenate(
        [mx.full((1, 2), eos_id, dtype=mx.int64), all_ids], axis=1
    )[:, -2:]
    ref_qsa = QSACache(4)
    ref_qsa.write_raw(all_raw_keys)
    ref_qsa.kv.offset = total_len
    ref_pooled = indexer._extend_pooled(ref_qsa, total_len)

    # --- Candidate: prefill T1 ---
    c0 = ArraysCache(size=2)
    _, c0[0] = _synth_conv1d_advance(
        mx.zeros((1, gdn_keep, conv_dim), dtype=dtype),
        all_qkv[:, :prompt_len, :],
        gdn_conv_w,
    )
    c0[1], _ = _synth_gdn_step(
        mx.zeros((1, heads, dv, dk), dtype=mx.float32),
        all_k[:, :prompt_len],
        all_v[:, :prompt_len],
        all_decay[:, :prompt_len],
        all_beta[:, :prompt_len],
    )
    c1 = ArraysCache(size=4)
    c1[0], c1[1] = mx.array(c0[0]), mx.array(c0[1])
    _, c1[2] = _synth_conv1d_advance(
        mx.zeros((1, 9, ple_dim), dtype=dtype),
        all_ple_rows[:, :prompt_len, :],
        ple_w_d3,
        dilation=3,
    )
    c1[3] = mx.concatenate(
        [mx.full((1, 2), eos_id, dtype=mx.int64), all_ids[:, :prompt_len]], axis=1
    )[:, -2:]
    c2 = ArraysCache(size=4)
    c2[0], c2[1] = mx.array(c0[0]), mx.array(c0[1])
    _, c2[2] = _synth_conv1d_advance(
        mx.zeros((1, 3, ple_dim), dtype=dtype),
        all_ple_rows[:, :prompt_len, :],
        ple_w_d1,
        dilation=1,
    )
    c2[3] = mx.array(c1[3])
    c3 = QSACache(4)
    c3.write_raw(all_raw_keys[:, :prompt_len, :])
    c3.kv.offset = prompt_len
    indexer._extend_pooled(c3, prompt_len)

    # Deterministic spec chunk widths in 1..8 with rejected trailing draft tokens.
    chunk_pattern = (1, 3, 2, 5, 4, 8, 6, 7)
    pos = prompt_len
    reply_end = prompt_len + reply_len
    step_idx = 0
    last_snap: ReplyFoldSnapshot | None = None
    while pos < reply_end:
        accept = min(chunk_pattern[step_idx % len(chunk_pattern)], reply_end - pos)
        step_idx += 1
        rejected = 2
        spec_w = accept + rejected

        # Build speculative window with noisy rejected draft rows after `accept`.
        acc_qkv = all_qkv[:, pos : pos + accept, :]
        rej_qkv = _rand_tensor(rng, (1, rejected, conv_dim), dtype) * 9.0
        win_qkv = mx.concatenate([acc_qkv, rej_qkv], axis=1)

        acc_k = all_k[:, pos : pos + accept]
        acc_v = all_v[:, pos : pos + accept]
        acc_g = all_decay[:, pos : pos + accept]
        acc_b = all_beta[:, pos : pos + accept]
        win_k = mx.concatenate([acc_k, _rand_tensor(rng, (1, rejected, heads, dk), dtype)], axis=1)
        win_v = mx.concatenate([acc_v, _rand_tensor(rng, (1, rejected, heads, dv), dtype)], axis=1)
        win_g = mx.concatenate([acc_g, mx.full((1, rejected, heads), 0.5, dtype=mx.float32)], axis=1)
        win_b = mx.concatenate([acc_b, mx.full((1, rejected, heads), 0.5, dtype=mx.float32)], axis=1)

        # Capture linear conv_states and ssm states over the full speculative window.
        conv_hist_steps = []
        cur_c = c0[0]
        for t in range(spec_w):
            _, cur_c = _synth_conv1d_advance(cur_c, win_qkv[:, t : t + 1, :], gdn_conv_w)
            conv_hist_steps.append(cur_c[:, None, :, :])
        conv_tape = mx.concatenate(conv_hist_steps, axis=1)
        _, ssm_steps = _synth_gdn_step(c0[1], win_k, win_v, win_g, win_b)
        ssm_tape = mx.concatenate([s[:, None] for s in ssm_steps], axis=1)

        win_ple = mx.concatenate(
            [all_ple_rows[:, pos : pos + accept, :], _rand_tensor(rng, (1, rejected, ple_dim), dtype) * 7.0],
            axis=1,
        )
        win_ids = mx.concatenate(
            [all_ids[:, pos : pos + accept], mx.full((1, rejected), 99999, dtype=mx.int64)],
            axis=1,
        )
        win_raw_k = mx.concatenate(
            [all_raw_keys[:, pos : pos + accept, :], _rand_tensor(rng, (1, rejected, qsa_dim), dtype) * 5.0],
            axis=1,
        )

        # Also test non-contiguous tree mask on every second chunk by interleaving rejected siblings!
        if step_idx % 2 == 0 and accept <= 4:
            # Interleave: [acc_0, rej, acc_1, rej, ...]
            mask_flags: list[bool] = []
            t_qkv_p, t_ple_p, t_id_p, t_rk_p = [], [], [], []
            for a_i in range(accept):
                mask_flags.append(True)
                t_qkv_p.append(acc_qkv[:, a_i : a_i + 1, :])
                t_ple_p.append(all_ple_rows[:, pos + a_i : pos + a_i + 1, :])
                t_id_p.append(all_ids[:, pos + a_i : pos + a_i + 1])
                t_rk_p.append(all_raw_keys[:, pos + a_i : pos + a_i + 1, :])
                mask_flags.append(False)
                t_qkv_p.append(_rand_tensor(rng, (1, 1, conv_dim), dtype) * 11.0)
                t_ple_p.append(_rand_tensor(rng, (1, 1, ple_dim), dtype) * 11.0)
                t_id_p.append(mx.array([[88888]], dtype=mx.int64))
                t_rk_p.append(_rand_tensor(rng, (1, 1, qsa_dim), dtype) * 11.0)
            tree_qkv = mx.concatenate(t_qkv_p, axis=1)
            tree_ple = mx.concatenate(t_ple_p, axis=1)
            tree_ids = mx.concatenate(t_id_p, axis=1)
            tree_rk = mx.concatenate(t_rk_p, axis=1)

            def _make_replay(ak=acc_k, av=acc_v, ag=acc_g, ab=acc_b):
                def _replay(prior_s: mx.array, _indices: list[int]) -> mx.array:
                    final_s, _ = _synth_gdn_step(prior_s, ak, av, ag, ab)
                    return final_s

                return _replay

            gdn_caps = {
                li: {"qkv": tree_qkv, "replay_fn": _make_replay()}
                for li in (0, 1, 2)
            }
            snap = fold_reply_boundary_state(
                {0: c0, 1: c1, 2: c2},
                {1: c1, 2: c2},
                {3: c3},
                fold_rows=accept,
                retained_row_mask=mask_flags,
                token_count=pos + accept,
                gdn_captures=gdn_caps,
                ple_accepted_rows={1: tree_ple, 2: tree_ple},
                ple_accepted_token_ids=tree_ids,
                qsa_new_keys={3: tree_rk},
                qsa_indexers={3: indexer},
                block_size=4,
                eos_id=eos_id,
            )
            expected_bits = sum(1 << (2 * i) for i in range(accept))
            assert snap.retained_mask_bits == expected_bits
        else:
            gdn_caps = {
                li: {"conv_states": conv_tape, "states": ssm_tape}
                for li in (0, 1, 2)
            }
            snap = fold_reply_boundary_state(
                {0: c0, 1: c1, 2: c2},
                {1: c1, 2: c2},
                {3: c3},
                fold_rows=accept,
                token_count=pos + accept,
                gdn_captures=gdn_caps,
                ple_accepted_rows={1: win_ple, 2: win_ple},
                ple_accepted_token_ids=win_ids,
                qsa_new_keys={3: win_raw_k},
                qsa_indexers={3: indexer},
                block_size=4,
                eos_id=eos_id,
            )
            assert snap.retained_mask_bits == (1 << accept) - 1

        # Apply folded state into live caches (advancing kv.offset to pos + accept).
        assert restore_reply_boundary_state(snap, [c0, c1, c2, c3]) is True
        c3.kv.offset = pos + accept
        pos += accept
        last_snap = snap

    assert last_snap is not None
    assert last_snap.token_count == reply_end
    assert last_snap.qsa_pending_count[3] == reply_end % 4

    # Simulate poisoning the live tail & restoring from last_snap (fresh Turn 2 cache!).
    rest_c0 = ArraysCache(size=2)
    rest_c1 = ArraysCache(size=4)
    rest_c2 = ArraysCache(size=4)
    rest_c3 = QSACache(4)
    # Restore committed pooled blocks before reply end as SessionBank KV restore does.
    nb_reply = reply_end // 4
    if nb_reply > 0 and c3.pooled is not None:
        rest_c3.pooled = mx.array(c3.pooled[:, :nb_reply, :])
        rest_c3.pooled_len = nb_reply
    rest_c3.kv.offset = reply_end
    # Attach a stale rot8 adapter to prove restore invalidates it.
    stale_adapter = _FakeRot8Adapter(committed_blocks=nb_reply + 5)
    rest_c3._rot8_adapters = {"k": (stale_adapter, 0)}
    rest_c3.pooled_f32_t = mx.zeros((1, 1, qsa_dim, max(1, nb_reply)), dtype=mx.float32)

    assert restore_reply_boundary_state(last_snap, [rest_c0, rest_c1, rest_c2, rest_c3])
    assert stale_adapter.reset_calls == 1
    assert rest_c3._rot8_adapters == {}
    assert rest_c3.pooled_f32_t is None

    # --- Decode Turn 2 from restored caches ---
    t2_conv_out, t2_gdn_conv = _synth_conv1d_advance(
        rest_c0[0], all_qkv[:, reply_end:, :], gdn_conv_w
    )
    t2_gdn_ssm, _ = _synth_gdn_step(
        rest_c0[1],
        all_k[:, reply_end:],
        all_v[:, reply_end:],
        all_decay[:, reply_end:],
        all_beta[:, reply_end:],
    )
    t2_ple_out_d3, t2_ple_hist_d3 = _synth_conv1d_advance(
        rest_c1[2], all_ple_rows[:, reply_end:, :], ple_w_d3, dilation=3
    )
    t2_ple_out_d1, t2_ple_hist_d1 = _synth_conv1d_advance(
        rest_c2[2], all_ple_rows[:, reply_end:, :], ple_w_d1, dilation=1
    )
    t2_ple_ng = mx.concatenate([rest_c1[3], all_ids[:, reply_end:]], axis=1)[:, -2:]
    rest_c3.write_raw(all_raw_keys[:, reply_end:, :])
    rest_c3.kv.offset = total_len
    t2_pooled = indexer._extend_pooled(rest_c3, total_len)

    # Assert BIT-EXACT equality against fresh full prefill!
    assert _raw_bits_equal(t2_conv_out, ref_conv_out[:, reply_end:, :])
    assert _raw_bits_equal(t2_gdn_conv, ref_gdn_conv)
    assert _raw_bits_equal(t2_gdn_ssm, ref_gdn_ssm)
    assert _raw_bits_equal(t2_ple_out_d3, ref_ple_out_d3[:, reply_end:, :])
    assert _raw_bits_equal(t2_ple_hist_d3, ref_ple_hist_d3)
    assert _raw_bits_equal(t2_ple_out_d1, ref_ple_out_d1[:, reply_end:, :])
    assert _raw_bits_equal(t2_ple_hist_d1, ref_ple_hist_d1)
    assert _raw_bits_equal(t2_ple_ng, ref_ple_ng)
    assert ref_pooled is not None and t2_pooled is not None
    assert _raw_bits_equal(t2_pooled, ref_pooled)
    tail_start = (total_len // 4) * 4
    if total_len > tail_start:
        assert _raw_bits_equal(
            rest_c3.raw_keys[:, tail_start:total_len, :],
            ref_qsa.raw_keys[:, tail_start:total_len, :],
        )


@pytest.mark.parametrize(
    ("num_layers", "exp_gdn", "exp_qsa", "has_ple"),
    [
        (40, 30, 10, True),   # Qwen4-35B-A3B
        (48, 36, 12, True),   # Flash-Next
        (40, 30, 10, False),  # Qwen4 Dense (no PLE)
    ],
)
def test_qwen4_and_flash_next_topology_fold_and_restore(
    num_layers: int, exp_gdn: int, exp_qsa: int, has_ple: bool
):
    rng = np.random.default_rng(num_layers + int(has_ple))
    caches: list[Any] = []
    for i in range(num_layers):
        if i % 4 == 3:
            qc = QSACache(4)
            qc.write_raw(_rand_tensor(rng, (1, 11, 8), mx.bfloat16))
            qc.kv.offset = 11
            qc.pooled = _rand_tensor(rng, (1, 2, 8), mx.bfloat16)
            qc.pooled_len = 2
            caches.append(qc)
        elif has_ple and i == 1:
            ac = ArraysCache(size=4)
            ac[0] = _rand_tensor(rng, (1, 3, 8), mx.bfloat16)
            ac[1] = _rand_tensor(rng, (1, 2, 4, 4), mx.float32)
            ac[2] = _rand_tensor(rng, (1, 9, 8), mx.bfloat16)
            ac[3] = mx.array([[501, 502]], dtype=mx.int64)
            caches.append(ac)
        else:
            ac = ArraysCache(size=2)
            ac[0] = _rand_tensor(rng, (1, 3, 8), mx.bfloat16)
            ac[1] = _rand_tensor(rng, (1, 2, 4, 4), mx.float32)
            caches.append(ac)

    gdn_idxs, ple_idxs, qsa_idxs = extract_qwen4_cache_topology(caches)
    assert len(gdn_idxs) == exp_gdn
    assert len(qsa_idxs) == exp_qsa
    assert ple_idxs == ((1,) if has_ple else ())

    snap = fold_cache_reply_boundary(caches, token_count=11)
    assert snap is not None
    assert snap.schema_version == REPLY_FOLD_SCHEMA_VERSION
    assert len(snap.gdn_conv_states) == exp_gdn
    assert len(snap.gdn_ssm_states) == exp_gdn
    assert len(snap.qsa_pending_block_keys) == exp_qsa
    assert all(cnt == 3 for cnt in snap.qsa_pending_count.values())
    assert (len(snap.ple_conv_history), len(snap.ple_ngram_tail_tokens)) == (
        (1, 1) if has_ple else (0, 0)
    )

    # Zero-aliasing check: mutate source cache after folding.
    orig_gdn0 = mx.array(caches[0][0])
    orig_qsa_tail = mx.array(caches[3].raw_keys[:, 8:11, :])
    caches[0][0] = mx.zeros_like(caches[0][0])
    caches[3].raw_keys[:, 8:11, :] = 0
    assert _raw_bits_equal(snap.gdn_conv_states[0], orig_gdn0)
    assert _raw_bits_equal(snap.qsa_pending_block_keys[3], orig_qsa_tail)

    # Restore into fresh destination caches and verify isolation again.
    dst: list[Any] = [
        QSACache(4)
        if i % 4 == 3
        else (ArraysCache(size=4) if (has_ple and i == 1) else ArraysCache(size=2))
        for i in range(num_layers)
    ]
    assert restore_reply_boundary_state(snap, dst) is True
    assert _raw_bits_equal(dst[0][0], orig_gdn0)
    assert _raw_bits_equal(dst[3].raw_keys[:, 8:11, :], orig_qsa_tail)
    dst[3].raw_keys[:, 8:11, :] = -123.0
    assert _raw_bits_equal(snap.qsa_pending_block_keys[3], orig_qsa_tail)


def test_plain_kv_model_without_ple_or_qsa_skips_gracefully():
    plain_cache = [KVCache(), KVCache()]
    assert extract_qwen4_cache_topology(plain_cache) == ((), (), ())
    assert fold_cache_reply_boundary(plain_cache, token_count=16) is None
    empty = fold_reply_boundary_state(None, None, None, fold_rows=0, token_count=16)
    assert empty.is_empty is True
    assert restore_reply_boundary_state(empty, plain_cache) is False


def test_qsa_vision_mrope_position_ids_and_lagging_pooled_blocks():
    rng = np.random.default_rng(2026)
    dtype = mx.bfloat16
    dim = 32
    indexer = _make_tiny_qsa_indexer(dtype, dim=dim, ratio=4)
    # Prompt len 6 with custom 3-axis M-RoPE positions (e.g. image tokens [2..5]).
    raw_all = _rand_tensor(rng, (1, 11, dim), dtype)
    pos_all = mx.array(
        [
            [0, 1, 2, 2, 2, 2, 3, 4, 5, 6, 7],
            [0, 1, 2, 2, 3, 3, 3, 4, 5, 6, 7],
            [0, 1, 2, 3, 2, 3, 3, 4, 5, 6, 7],
        ],
        dtype=mx.int32,
    )

    ref = QSACache(4)
    ref.write_raw(raw_all, positions3=pos_all)
    ref.kv.offset = 11
    ref_pooled = indexer._extend_pooled(ref, 11)

    # Candidate has lagging pooled_len=0 despite 6 raw rows written, then folds 5 new rows!
    cand = QSACache(4)
    cand.write_raw(raw_all[:, :6, :], positions3=pos_all[:, :6])
    cand.kv.offset = 6
    cand.pooled_len = 0

    snap = fold_reply_boundary_state(
        None,
        None,
        {0: cand},
        fold_rows=5,
        token_count=11,
        qsa_new_keys={0: raw_all[:, 6:, :]},
        qsa_new_position_ids={0: pos_all[:, 6:]},
        qsa_indexers={0: indexer},
        block_size=4,
    )
    assert snap.qsa_pending_count[0] == 3
    assert snap.qsa_completed_blocks[0].shape == (1, 2, dim)
    assert _raw_bits_equal(snap.qsa_completed_blocks[0], ref_pooled)
    assert _raw_bits_equal(snap.qsa_pending_position_ids[0], pos_all[:, 8:11])
    assert snap.qsa_vision_table_end[0] == 6

    dst = QSACache(4)
    assert restore_reply_boundary_state(snap, [dst]) is True
    assert dst.pooled_len == 2
    assert _raw_bits_equal(dst.pooled[:, :2, :], ref_pooled)
    assert _raw_bits_equal(dst.raw_keys[:, 8:11, :], raw_all[:, 8:11, :])
    assert _raw_bits_equal(dst.position_ids[:, 8:11], pos_all[:, 8:11])
    assert dst._vision_table_end == 6


def test_gdn_capture_non_contiguous_safety_and_commit_helper(monkeypatch):
    monkeypatch.delenv("MTPLX_REPLY_BOUNDARY_FOLD", raising=False)
    rng = np.random.default_rng(99)
    c0 = ArraysCache(size=2)
    c0[0] = _rand_tensor(rng, (1, 3, 8), mx.bfloat16)
    c0[1] = _rand_tensor(rng, (1, 2, 4, 4), mx.float32)

    linear_cap = {
        0: {
            "conv_states": _rand_tensor(rng, (1, 4, 3, 8), mx.bfloat16),
            "states": _rand_tensor(rng, (1, 4, 2, 4, 4), mx.float32),
        }
    }
    # Non-contiguous mask on linear-only capture must fail closed (Class A).
    with pytest.raises(ValueError, match="non-contiguous"):
        extract_gdn_reply_boundary_states(
            [c0], linear_cap, fold_rows=2, retained_row_mask=[True, False, True, False]
        )

    # Explicitly tree-captured buffers succeed and pick the last accepted node (index 2).
    tree_cap = {0: {**linear_cap[0], "tree_captured": True}}
    convs, ssms = extract_gdn_reply_boundary_states(
        [c0], tree_cap, fold_rows=2, retained_row_mask=[True, False, True, False]
    )
    assert _raw_bits_equal(convs[0], linear_cap[0]["conv_states"][:, 2, :, :])
    assert _raw_bits_equal(ssms[0], linear_cap[0]["states"][:, 2, :, :, :])

    # commit_captured_reply_fold commits contiguous prefix + updates PLE & QSA pending tail.
    ple_c = ArraysCache(size=4)
    ple_c[0] = _rand_tensor(rng, (1, 3, 8), mx.bfloat16)
    ple_c[1] = _rand_tensor(rng, (1, 2, 4, 4), mx.float32)
    ple_c[2] = _rand_tensor(rng, (1, 3, 8), mx.bfloat16)
    ple_c[3] = mx.array([[1, 2]], dtype=mx.int64)
    qsa_c = QSACache(4)
    qsa_c.write_raw(_rand_tensor(rng, (1, 3, 8), mx.bfloat16))
    qsa_c.kv.offset = 3
    caps = {
        0: linear_cap[0],
        1: {
            "conv_states": _rand_tensor(rng, (1, 4, 3, 8), mx.bfloat16),
            "states": _rand_tensor(rng, (1, 4, 2, 4, 4), mx.float32),
        },
    }
    ple_rows = _rand_tensor(rng, (1, 4, 8), mx.bfloat16)
    new_rk = _rand_tensor(rng, (1, 4, 8), mx.bfloat16)
    snap = commit_captured_reply_fold(
        [c0, ple_c, qsa_c],
        caps,
        keep_tokens=2,
        verified_tokens=4,
        token_count=5,
        ple_accepted_rows={1: ple_rows},
        ple_accepted_token_ids=mx.array([[10, 20, 30, 40]], dtype=mx.int64),
        qsa_new_keys={2: new_rk},
        block_size=4,
    )
    assert snap is not None
    assert snap.token_count == 5
    assert _raw_bits_equal(c0[0], linear_cap[0]["conv_states"][:, 1, :, :])
    assert _raw_bits_equal(ple_c[3], mx.array([[10, 20]], dtype=mx.int64))
    assert snap.qsa_pending_count[2] == 1
    assert qsa_c.pooled_len == 1

    # Also test post-verify mode (QSA already holds base+verified=7 raw rows, qsa_new_keys=None).
    qsa_post = QSACache(4)
    post_raw = _rand_tensor(rng, (1, 7, 8), mx.bfloat16)
    qsa_post.write_raw(post_raw)
    qsa_post.kv.offset = 7
    snap_post = commit_captured_reply_fold(
        [c0, ple_c, qsa_post],
        caps,
        keep_tokens=2,
        verified_tokens=4,
        token_count=5,
        block_size=4,
    )
    assert snap_post is not None
    assert qsa_post.kv.offset == 5
    assert snap_post.qsa_pending_count[2] == 1
    assert qsa_post.pooled_len == 1
    assert _raw_bits_equal(snap_post.qsa_pending_block_keys[2], post_raw[:, 4:5, :])

    # Disabled toggle returns None without mutating.
    monkeypatch.setenv("MTPLX_REPLY_BOUNDARY_FOLD", "0")
    assert commit_captured_reply_fold([c0], linear_cap, 2, 4, token_count=5) is None


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_codec_v4_roundtrip_staged_byte_identity_and_legacy_compat(dtype: mx.Dtype):
    rng = np.random.default_rng(314)
    snap = ReplyFoldSnapshot(
        token_count=19,
        gdn_conv_states={0: _rand_tensor(rng, (1, 3, 8), dtype)},
        gdn_ssm_states={0: _rand_tensor(rng, (1, 2, 4, 4), mx.float32)},
        ple_conv_history={1: _rand_tensor(rng, (1, 9, 8), dtype)},
        ple_ngram_tail_tokens={1: mx.array([[77, 88]], dtype=mx.int64)},
        qsa_pending_block_keys={3: _rand_tensor(rng, (1, 3, 16), dtype)},
        qsa_pending_count={3: 3},
        qsa_completed_blocks={3: _rand_tensor(rng, (1, 1, 16), dtype)},
        retained_mask_bits=0b1011,
        schema_version=REPLY_FOLD_SCHEMA_VERSION,
        qsa_block_start={3: 3},
        qsa_block_size={3: 4},
        qsa_pending_position_ids={3: mx.array([[16, 17, 18], [16, 17, 18], [16, 17, 18]], dtype=mx.int32)},
        qsa_vision_table_end={3: 12},
    )
    other_snap = ReplyFoldSnapshot(
        token_count=31,
        gdn_conv_states={0: _rand_tensor(rng, (1, 3, 8), dtype)},
    )
    kv_snap = CacheSnapshot(
        states=(
            (_rand_tensor(rng, (1, 2, 32, 4), dtype), _rand_tensor(rng, (1, 2, 32, 4), dtype)),
            None,
        ),
        meta_states=({"offset": 32}, None),
    )
    b19 = CacheSnapshot(
        states=(None, (_rand_tensor(rng, (1, 3, 8), dtype),)),
        meta_states=(None, None),
    )
    logits = _rand_tensor(rng, (1, 16), mx.float32)
    hidden = _rand_tensor(rng, (1, 8), dtype)
    # Mix integer layer keys AND string "reply_fold" key in boundary_aux_state.
    aux_map: dict[int, dict[Any, Any]] = {
        19: {3: {"qsa_offset": 19, "qsa_pending_raw_keys": _rand_tensor(rng, (1, 3, 16), dtype)}}
    }
    aux_map = attach_reply_fold_to_aux(aux_map, snap)

    sync_enc = encode_payload(
        cache_snapshot=kv_snap,
        logits=logits,
        hidden=hidden,
        mtp_history_snapshot=None,
        gdn_boundaries=((19, b19, hidden),),
        has_recurrent=True,
        block_size=8,
        boundary_aux_state=aux_map,
        reply_fold_snapshots={19: snap, 31: other_snap},
    )
    assert sync_enc.spec["codec_version"] == CODEC_SCHEMA_VERSION

    staged = stage_payload(
        cache_snapshot=kv_snap,
        logits=logits,
        hidden=hidden,
        mtp_history_snapshot=None,
        gdn_boundaries=((19, b19, hidden),),
        has_recurrent=True,
        block_size=8,
        boundary_aux_state=aux_map,
        reply_fold_snapshots={19: snap, 31: other_snap},
    )
    _assert_no_mlx_arrays(staged)
    async_enc = encode_staged_payload(staged, consume=True)
    assert async_enc.spec == sync_enc.spec
    assert async_enc.tensors == sync_enc.tensors

    decoded = decode_payload(sync_enc.spec, sync_enc.tensors.__getitem__)
    assert decoded.codec_version == CODEC_SCHEMA_VERSION
    assert set(decoded.reply_fold_snapshots.keys()) == {19, 31}
    rt_snap = decoded.reply_fold_snapshots[19]
    assert isinstance(rt_snap, ReplyFoldSnapshot)
    assert rt_snap.token_count == 19
    assert rt_snap.retained_mask_bits == 0b1011
    assert _raw_bits_equal(rt_snap.gdn_conv_states[0], snap.gdn_conv_states[0])
    assert _raw_bits_equal(rt_snap.gdn_ssm_states[0], snap.gdn_ssm_states[0])
    assert _raw_bits_equal(rt_snap.ple_conv_history[1], snap.ple_conv_history[1])
    assert _raw_bits_equal(rt_snap.ple_ngram_tail_tokens[1], snap.ple_ngram_tail_tokens[1])
    assert _raw_bits_equal(rt_snap.qsa_pending_block_keys[3], snap.qsa_pending_block_keys[3])
    assert _raw_bits_equal(rt_snap.qsa_completed_blocks[3], snap.qsa_completed_blocks[3])
    assert _raw_bits_equal(
        rt_snap.qsa_pending_position_ids[3], snap.qsa_pending_position_ids[3]
    )
    assert rt_snap.qsa_vision_table_end[3] == 12

    # Mixed int + str key inside boundary_aux_state preserved!
    assert 3 in decoded.boundary_aux_state[19]
    assert REPLY_FOLD_AUX_KEY in decoded.boundary_aux_state[19]
    aux_snap = extract_reply_fold_from_aux(decoded.boundary_aux_state, 19)
    assert aux_snap is not None
    assert _raw_bits_equal(aux_snap.ple_conv_history[1], snap.ple_conv_history[1])

    # Partial prefix decode hydrates ONLY the selected boundary (19), not 31.
    pref = decode_payload_prefix(
        sync_enc.spec,
        sync_enc.tensors.__getitem__,
        cache_prefix_len=19,
        boundary_prefix_len=19,
    )
    assert set(pref.reply_fold_snapshots.keys()) == {19}

    # Backward compatibility: legacy v3 spec without codec_version / reply_fold_snapshots / aux.
    legacy_spec = dict(sync_enc.spec)
    legacy_spec.pop("codec_version", None)
    legacy_spec.pop("reply_fold_snapshots", None)
    legacy_spec.pop("boundary_aux_state", None)
    legacy_dec = decode_payload(legacy_spec, sync_enc.tensors.__getitem__)
    assert legacy_dec.codec_version == LEGACY_CODEC_SCHEMA_VERSION
    assert legacy_dec.reply_fold_snapshots == {}
    assert legacy_dec.boundary_aux_state == {}
    assert extract_reply_fold_from_aux(legacy_dec.boundary_aux_state, 19) is None

    # Backward compatibility: partial snapshot dict missing PLE and QSA fields.
    partial_dict = {
        "token_count": 12,
        "gdn_conv_states": {0: snap.gdn_conv_states[0]},
        "gdn_ssm_states": {0: snap.gdn_ssm_states[0]},
    }
    restored_partial = ReplyFoldSnapshot.from_dict(partial_dict)
    assert restored_partial.ple_conv_history == {}
    assert restored_partial.qsa_pending_block_keys == {}
    assert restored_partial.qsa_pending_count == {}
    dst_gdn = ArraysCache(size=2)
    assert restore_reply_boundary_state(partial_dict, [dst_gdn]) is True
    assert _raw_bits_equal(dst_gdn[0], snap.gdn_conv_states[0])
    assert _raw_bits_equal(dst_gdn[1], snap.gdn_ssm_states[0])


def test_checkpoint_anchors_assistant_reply_end_and_retention(monkeypatch):
    monkeypatch.delenv("MTPLX_REPLY_BOUNDARY_FOLD", raising=False)
    prev_turn = turn_markers()
    prev_end = reply_end_markers()
    try:
        im_start, im_end = 248045, 248046
        sys_tok, user_tok, asst_tok, tool_tok = 10, 11, 12, 13
        configure_turn_markers((im_start, (user_tok,), (asst_tok,), tool_tok))
        configure_reply_end_markers(im_end)

        # system turn + user turn + assistant reply 1 + tool result + assistant reply 2.
        sys_seg = [im_start, sys_tok, 1, 2, im_end]
        user_seg = [im_start, user_tok, 3, 4, im_end]
        asst1 = [im_start, asst_tok, 20, 21, 22, im_end]
        tool_seg = [im_start, user_tok, tool_tok, 30, im_end]
        asst2 = [im_start, asst_tok, 40, 41, 42, 43, im_end]
        tokens = sys_seg + user_seg + asst1 + tool_seg + asst2

        r1_end = len(sys_seg) + len(user_seg) + len(asst1)
        r2_end = len(tokens)
        assert assistant_reply_end_positions(tokens) == (r1_end, r2_end)
        assert last_assistant_reply_end(tokens) == r2_end
        assert last_assistant_reply_end(tokens, limit=r2_end - 1) == r1_end

        # Without turn markers, min_position isolates the assistant's closing token.
        configure_turn_markers(None)
        prompt_len = len(sys_seg) + len(user_seg) + len(asst1) + len(tool_seg) + 2
        assert last_assistant_reply_end(tokens, min_position=prompt_len) == r2_end

        # Retention pins reply_end even under a tight 3-slot budget!
        def _rec(p: int):
            return (p, CacheSnapshot(states=(None,), meta_states=(None,)), None)

        records = [_rec(p) for p in (2048, 4096, 8192, 12000, 15900, 16384, 18500, 19000)]
        without_pin = [
            int(r[0])
            for r in retain_checkpoints(
                records, AnchorPlan(record_count=3, prompt_end=19000, tail_backoff=64)
            )
        ]
        assert 15900 not in without_pin
        with_pin = [
            int(r[0])
            for r in retain_checkpoints(
                records,
                AnchorPlan(
                    record_count=3, prompt_end=19000, tail_backoff=64, reply_end=15900
                ),
            )
        ]
        assert 15900 in with_pin
        assert len(with_pin) == 3

        # register_reply_end_boundary attaches serialized ReplyFoldSnapshot & respects image spans.
        sink = CheckpointSink(
            [_rec(2048), _rec(4096), _rec(8192)],
            plan=AnchorPlan(
                record_count=3,
                prompt_end=12000,
                image_spans=((9000, 9500),),
            ),
        )
        aux: dict[int, dict[Any, Any]] = {}
        rf = ReplyFoldSnapshot(token_count=10500, qsa_pending_count={3: 0})
        # Strictly inside image span -> refused.
        register_reply_end_boundary(sink, 9200, _rec(9200)[1], reply_fold=rf, boundary_aux_state=aux)
        assert 9200 not in [int(r[0]) for r in sink]
        assert 9200 not in aux
        # Valid post-image reply end -> accepted, pinned, and aux stored!
        register_reply_end_boundary(sink, 10500, _rec(10500)[1], reply_fold=rf, boundary_aux_state=aux)
        assert sink.plan.reply_end == 10500
        assert 10500 in [int(r[0]) for r in sink]
        assert REPLY_FOLD_AUX_KEY in aux[10500]

        # Toggle off disables detection and registration.
        monkeypatch.setenv("MTPLX_REPLY_BOUNDARY_FOLD", "0")
        assert last_assistant_reply_end(tokens, min_position=prompt_len) is None
        register_reply_end_boundary(sink, 11000, _rec(11000)[1])
        assert 11000 not in [int(r[0]) for r in sink]
    finally:
        configure_turn_markers(prev_turn)
        configure_reply_end_markers(prev_end)
