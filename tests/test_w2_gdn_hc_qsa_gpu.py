# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Wave 2-3 Live Metal GPU Verification Suite (GDN Tree + HC 2-Launch + QSA + Segmented PLE).

Run under the Law 5 GPU lock:
    PYTHONPATH=. python3 /Users/youssof/Projects/MTPLX-release/mtplx/outputs/v3-plan-20261203/run_with_gpu_lock.py \
        /Users/youssof/Projects/MTPLX-release/mtplx/.venv/bin/python -m pytest -v tests/test_w2_gdn_hc_qsa_gpu.py

All tests operate exclusively on synthetic tensors and tiny synthetic models
(never loading multi-GB checkpoints).
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Sequence

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map
import numpy as np
import pytest

from mtplx.kernels import v3_gdn_tree, v3_hc_decode, v3_qsa_index
from mtplx.models import qwen4_exp
from mtplx.ple_row_gather import (
    PLEBudgetExhaustedError,
    PLEBudgetManager,
    PLEFileRevisionError,
    SegmentedPLETable,
    compute_file_revision,
)


pytestmark = pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device() == mx.gpu),
    reason="Metal GPU required for Wave 2-3 GPU verification",
)


# ---------------------------------------------------------------------------
# Reference Oracles (FP32 sequential / exact math)
# ---------------------------------------------------------------------------


def _gdn_tree_oracle_fp32(
    s_base: mx.array,
    q: mx.array,
    k: mx.array,
    v: mx.array,
    decay: mx.array,
    beta: mx.array,
    parent_idx: Sequence[int],
    *,
    scale_q: bool = False,
) -> tuple[mx.array, list[mx.array]]:
    """Exact sequential FP32 GDN tree recurrence oracle."""
    B, Hv, Dv, Dk = (int(d) for d in s_base.shape)
    W = int(v.shape[1])
    Hk = int(k.shape[2])
    repeat = Hv // Hk
    q_f = q.astype(mx.float32)
    if scale_q:
        q_f = q_f * (Dk**-0.5)
    k_f = k.astype(mx.float32)
    if repeat > 1:
        q_f = mx.repeat(q_f, repeat, axis=2)
        k_f = mx.repeat(k_f, repeat, axis=2)
    v_f = v.astype(mx.float32)
    d_f = decay.astype(mx.float32)
    b_f = beta.astype(mx.float32)

    states: list[mx.array] = []
    outs: list[mx.array] = []
    for w in range(W):
        p = int(parent_idx[w])
        s_prev = s_base.astype(mx.float32) if p < 0 else states[p]
        s_dec = s_prev * d_f[:, w, :, None, None]
        k_w = k_f[:, w, :, None, :]
        kv_mem = (s_dec * k_w).sum(axis=-1)
        delta_w = (v_f[:, w] - kv_mem) * b_f[:, w, :, None]
        s_new = s_dec + delta_w[..., None] * k_w
        q_w = q_f[:, w, :, None, :]
        y_w = (s_new * q_w).sum(axis=-1)
        states.append(s_new)
        outs.append(y_w)
    return mx.stack(outs, axis=1), states


def _hc_pre_mix_oracle_fp32(
    x_in: mx.array,
    w_pre: mx.array,
    norm_weight: mx.array,
    *,
    rms_eps: float = 1e-6,
) -> tuple[mx.array, mx.array]:
    wp = w_pre.astype(mx.float32)
    if wp.ndim == 1:
        wp = wp.reshape((1,) * (x_in.ndim - 2) + (int(x_in.shape[-2]), 1))
    else:
        wp = wp[..., None]
    h = (x_in.astype(mx.float32) * wp).sum(axis=-2)
    inv_rms = mx.rsqrt(mx.mean(h * h, axis=-1, keepdims=True) + float(rms_eps))
    out = (h * inv_rms * norm_weight.astype(mx.float32)).astype(x_in.dtype)
    return out, inv_rms[..., 0]


def _hc_post_mix_oracle_fp32(
    x_in: mx.array,
    branch_out: mx.array,
    w_res: mx.array,
    w_post: mx.array,
) -> mx.array:
    x_f = x_in.astype(mx.float32)
    b_f = branch_out.astype(mx.float32)
    wr = w_res.astype(mx.float32)
    wp = w_post.astype(mx.float32)
    mixed = mx.matmul(wr, x_f)
    if wp.ndim == 1:
        wp = wp.reshape((1,) * (x_in.ndim - 2) + (int(x_in.shape[-2]), 1))
    else:
        wp = wp[..., None]
    return (mixed + wp * b_f[..., None, :]).astype(x_in.dtype)


def _write_safetensors_sidecar(
    path: Path,
    *,
    weight: np.ndarray,
    scales: np.ndarray | None = None,
    biases: np.ndarray | None = None,
    bits: int = 0,
    group_size: int = 32,
) -> None:
    """Write a minimal valid safetensors n-gram sidecar file."""
    tensors: list[tuple[str, str, np.ndarray]] = []
    if bits == 0:
        assert weight.dtype == np.uint16
        tensors.append(("ngram.weight", "BF16", np.ascontiguousarray(weight)))
    else:
        assert weight.dtype == np.uint32
        assert scales is not None and biases is not None
        tensors.append(("ngram.weight", "U32", np.ascontiguousarray(weight)))
        tensors.append(("ngram.scales", "BF16", np.ascontiguousarray(scales)))
        tensors.append(("ngram.biases", "BF16", np.ascontiguousarray(biases)))

    header: dict[str, object] = {
        "__metadata__": {
            "ngram_bits": str(bits),
            "ngram_group_size": str(group_size),
        }
    }
    offset = 0
    payload = bytearray()
    for name, dtype_tag, arr in tensors:
        raw = arr.tobytes()
        header[name] = {
            "dtype": dtype_tag,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payload.extend(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(payload)


# ---------------------------------------------------------------------------
# 1. Pure-Metal Single-Dispatch GDN Tree Verification & Commit (v3_gdn_tree)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "family,hk,hv,dk,dv",
    [
        ("qwen_9b", 8, 16, 128, 128),
        ("flash_next", 8, 24, 128, 128),
        ("qwen4_wide", 4, 8, 256, 256),
        ("non_pow2_dk384", 4, 8, 384, 128),
    ],
)
@pytest.mark.parametrize(
    "topology,parents",
    [
        ("chain6", [-1, 0, 1, 2, 3, 4]),
        ("tree8_two_fork", [-1, 0, 1, 2, 0, 4, 5, 4]),
    ],
)
@pytest.mark.parametrize("split_k", [1, 4])
@pytest.mark.parametrize("force_simd", [False, True])
def test_v3_gdn_tree_step_gpu_parity(
    family: str,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    topology: str,
    parents: list[int],
    split_k: int,
    force_simd: bool,
):
    """Verify live Metal GPU GDN tree step parity (< 1e-4) across families, topologies, split_k, MPP/SIMD."""
    mx.random.seed(101 + dk + len(parents) + split_k)
    v3_gdn_tree.reset_route_counters()

    B = 1
    W = len(parents)
    s_base = mx.random.normal((B, hv, dv, dk)).astype(mx.float32) * 0.1
    q = mx.random.normal((B, W, hk, dk)).astype(mx.float32) * (dk**-0.5)
    k = mx.random.normal((B, W, hk, dk)).astype(mx.float32) * (dk**-0.5)
    v = mx.random.normal((B, W, hv, dv)).astype(mx.float32) * 0.2
    decay = mx.exp(-mx.abs(mx.random.normal((B, W, hv)).astype(mx.float32)) * 0.25)
    beta = mx.sigmoid(mx.random.normal((B, W, hv)).astype(mx.float32))
    mx.eval(s_base, q, k, v, decay, beta)

    got = v3_gdn_tree.gdn_tree_step(
        s_base,
        q,
        k,
        v,
        decay,
        beta,
        parent_idx=parents,
        split_k=split_k,
        force_simd=force_simd,
    )
    ref, _ = _gdn_tree_oracle_fp32(s_base, q, k, v, decay, beta, parents)
    mx.eval(got, ref)

    max_err = float(mx.max(mx.abs(got - ref)).item())
    assert max_err < 1e-4, (
        f"GDN tree parity failed ({family}, {topology}, split_k={split_k}, "
        f"simd={force_simd}): max_err={max_err:.3e}"
    )

    rc = v3_gdn_tree.route_counters()
    assert rc["tree_step_simd" if force_simd else "tree_step_mpp"] == 1
    assert rc["tree_step_splitk" if split_k > 1 else "tree_step_single"] == 1


@pytest.mark.parametrize("output_gate_type", ["silu", "sigmoid"])
def test_v3_gdn_tree_commit_zero_bleed_and_gated_norm(output_gate_type: str):
    """Prove exact accepted-branch commit, zero rejected-branch bleed, bit-identical n_accepted=0, and one-centered norm."""
    mx.random.seed(2026)
    v3_gdn_tree.reset_route_counters()

    B, Hk, Hv, Dk, Dv = 1, 8, 16, 128, 128
    # 2-fork tree: branch A = [0, 1, 2, 3], branch B = [0, 4, 5], branch C = [0, 4, 6]
    parents = [-1, 0, 1, 2, 0, 4, 4]
    W = len(parents)

    s_base = mx.random.normal((B, Hv, Dv, Dk)).astype(mx.float32) * 0.15
    q = mx.random.normal((B, W, Hk, Dk)).astype(mx.bfloat16) * (Dk**-0.5)
    k = mx.random.normal((B, W, Hk, Dk)).astype(mx.bfloat16) * (Dk**-0.5)
    v = mx.random.normal((B, W, Hv, Dv)).astype(mx.bfloat16) * 0.25
    a = mx.random.normal((B, W, Hv)).astype(mx.bfloat16) * 0.3
    b = mx.random.normal((B, W, Hv)).astype(mx.bfloat16) * 0.3
    z = mx.random.normal((B, W, Hv, Dv)).astype(mx.bfloat16) * 0.4
    A_log = mx.random.normal((Hv,)).astype(mx.float32) * 0.2 - 1.0
    dt_bias = mx.random.normal((Hv,)).astype(mx.float32) * 0.1
    # One-centered GDN norm weight (NOT +1 shifted): distinct non-unit weights around 1.0.
    norm_weight = (1.0 + 0.15 * mx.random.normal((Dv,))).astype(mx.bfloat16)
    mx.eval(s_base, q, k, v, a, b, z, A_log, dt_bias, norm_weight)

    gated, decay, beta = v3_gdn_tree.gdn_tree_verify_gated(
        s_base,
        q,
        k,
        v,
        a,
        b,
        z,
        A_log,
        dt_bias,
        norm_weight,
        parent_idx=parents,
        output_gate_type=output_gate_type,
        rms_norm_eps=1e-6,
    )
    ref_y, ref_states = _gdn_tree_oracle_fp32(s_base, q, k, v, decay, beta, parents)
    ref_norm = mx.fast.rms_norm(ref_y.astype(mx.bfloat16), norm_weight, 1e-6)
    ref_gate = (
        nn.silu(z.astype(mx.float32))
        if output_gate_type == "silu"
        else mx.sigmoid(z.astype(mx.float32))
    )
    ref_gated = (ref_gate * ref_norm.astype(mx.float32)).astype(mx.bfloat16)
    mx.eval(gated, ref_gated)

    max_gated_err = float(
        mx.max(mx.abs(gated.astype(mx.float32) - ref_gated.astype(mx.float32))).item()
    )
    assert max_gated_err < 2e-2, f"Gated {output_gate_type} mismatch: {max_gated_err}"

    # Commit winning branch B = [0, 4, 5] -> must match ref_states[5] with ZERO bleed from rejected [1,2,3,6]!
    s_commit = v3_gdn_tree.gdn_commit_path(
        s_base, k, v, decay, beta, accepted_row_ids=[[0, 4, 5]], n_accepted=[3]
    )
    mx.eval(s_commit, ref_states[5], ref_states[3])
    err_vs_branch_b = float(mx.max(mx.abs(s_commit - ref_states[5])).item())
    diff_vs_rejected_a = float(mx.max(mx.abs(s_commit - ref_states[3])).item())
    assert err_vs_branch_b < 1e-4, f"Commit branch B mismatch: {err_vs_branch_b:.3e}"
    assert diff_vs_rejected_a > 1e-2, "Rejected sibling branch A was unexpectedly close"

    # Commit n_accepted=0 -> bit-identical copy of s_base (ZERO bleed!)
    s_zero = v3_gdn_tree.gdn_commit_path(
        s_base, k, v, decay, beta, accepted_row_ids=[[0, 4, 5]], n_accepted=[0]
    )
    mx.eval(s_zero)
    assert bool(mx.all(s_zero.view(mx.uint32) == s_base.view(mx.uint32)).item())

    rc = v3_gdn_tree.route_counters()
    assert rc["commit_path"] == 2
    assert rc[f"verify_gated_{output_gate_type}"] == 1


# ---------------------------------------------------------------------------
# 2. Pure-Metal Parameterized 2-Launch Hyper-Connections (v3_hc_decode)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hc_count", [4, 8, 20])
@pytest.mark.parametrize("hidden_dim", [2048, 2560, 4096, 5120])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("split_h", [1, 80])
def test_v3_hc_pre_mix_gpu_parity(
    hc_count: int,
    hidden_dim: int,
    dtype: mx.Dtype,
    split_h: int,
):
    """Verify HC Launch 1 single-launch and lock-free M5 Ultra split_h parity across arbitrary C & H."""
    mx.random.seed(303 + hc_count + hidden_dim + split_h)
    v3_hc_decode.reset_route_counters()

    W = 1 if split_h > 1 else 4
    x = (mx.random.normal((1, W, hc_count, hidden_dim)) * 0.5).astype(dtype)
    w_pre = mx.random.normal((1, W, hc_count)).astype(mx.float32) * 0.4
    nw = (1.0 + 0.1 * mx.random.normal((hidden_dim,))).astype(dtype)
    mx.eval(x, w_pre, nw)

    got, inv_rms = v3_hc_decode.hc_pre_mix(
        x, w_pre, nw, rms_eps=1e-6, split_h=split_h, return_inv_rms=True
    )
    ref, ref_inv_rms = _hc_pre_mix_oracle_fp32(x, w_pre, nw, rms_eps=1e-6)
    mx.eval(got, inv_rms, ref, ref_inv_rms)

    tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
    max_err = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    inv_err = float(mx.max(mx.abs(inv_rms - ref_inv_rms)).item())
    assert max_err < tol, f"HC pre_mix err={max_err:.3e} > {tol} (C={hc_count}, H={hidden_dim})"
    assert inv_err < 1e-4, f"HC pre_mix inv_rms err={inv_err:.3e}"

    rc = v3_hc_decode.route_counters()
    assert rc["pre_mix_split_h" if split_h > 1 else "pre_mix_single"] == 1


@pytest.mark.parametrize("hc_count", [4, 8, 20])
@pytest.mark.parametrize("hidden_dim", [2048, 2560, 4096, 5120])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("force_simd", [False, True])
def test_v3_hc_post_mix_and_residual_write_gpu_parity(
    hc_count: int,
    hidden_dim: int,
    dtype: mx.Dtype,
    force_simd: bool,
):
    """Verify HC Launch 2 MPP & SIMD parity + flat-stream Qwen4 residual write across arbitrary C & H."""
    mx.random.seed(404 + hc_count + hidden_dim)
    v3_hc_decode.reset_route_counters()

    W = 3
    x = (mx.random.normal((1, W, hc_count, hidden_dim)) * 0.5).astype(dtype)
    branch_out = (mx.random.normal((1, W, hidden_dim)) * 0.5).astype(dtype)
    w_res = (mx.eye(hc_count) + 0.1 * mx.random.normal((1, W, hc_count, hc_count))).astype(
        mx.float32
    )
    w_post = mx.random.normal((1, W, hc_count)).astype(mx.float32) * 0.5
    mx.eval(x, branch_out, w_res, w_post)

    got = v3_hc_decode.hc_post_mix(x, branch_out, w_res, w_post, force_simd=force_simd)
    ref = _hc_post_mix_oracle_fp32(x, branch_out, w_res, w_post)
    mx.eval(got, ref)

    tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
    max_err = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_err < tol, f"HC post_mix err={max_err:.3e} > {tol} (C={hc_count}, H={hidden_dim})"

    # Flat Qwen4 residual write helper (w_res = I_C)
    hyper_flat = x.reshape(1, W, hc_count * hidden_dim)
    inject = w_post.astype(dtype)
    got_flat = v3_hc_decode.hc_residual_write(
        hyper_flat, branch_out, inject, force_simd=force_simd
    )
    ref_flat = (
        hyper_flat.astype(mx.float32)
        + (branch_out.astype(mx.float32)[..., None, :] * inject.astype(mx.float32)[..., :, None]).reshape(
            1, W, hc_count * hidden_dim
        )
    ).astype(dtype)
    mx.eval(got_flat, ref_flat)
    flat_err = float(
        mx.max(mx.abs(got_flat.astype(mx.float32) - ref_flat.astype(mx.float32))).item()
    )
    assert flat_err < tol, f"HC residual_write err={flat_err:.3e}"

    rc = v3_hc_decode.route_counters()
    assert rc["post_mix_simd" if force_simd else "post_mix_mpp"] == 2
    assert rc["residual_write"] == 1


# ---------------------------------------------------------------------------
# 3. Clean-Room Pure-Metal QSA Dense/MoE/Flash-Next Indexer (v3_qsa_index)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "profile,H,D,ratio,K,N,S",
    [
        ("flash_next_4k_s1", 4, 128, 4, 512, 4096, 1),
        ("flash_next_32k_s4", 4, 128, 4, 512, 32768, 4),
        ("qwen4_moe_4k_s1", 4, 256, 4, 512, 4096, 1),
        ("qwen4_moe_32k_s4", 4, 256, 4, 512, 32768, 4),
        ("qwen4_dense_4k_r4_s1", 16, 256, 4, 512, 4096, 1),
        ("qwen4_dense_32k_r4_s6", 16, 256, 4, 512, 32768, 6),
        ("qwen4_dense_4k_r2_k1024", 16, 256, 2, 1024, 4096, 2),
        ("unbounded_h6_d320_k1200", 6, 320, 4, 1200, 3072, 2),
    ],
)
@pytest.mark.parametrize("force_simd", [False, True])
def test_v3_qsa_index_exact_block_set_parity_gpu(
    profile: str,
    H: int,
    D: int,
    ratio: int,
    K: int,
    N: int,
    S: int,
    force_simd: bool,
):
    """Fable P1-3: Prove exact discrete top-k block-set equality (Jaccard == 1.0) vs FP32 MLX oracle."""
    mx.random.seed(505 + H * 31 + D + K + N)
    v3_qsa_index.reset_route_counters()

    dtype = mx.bfloat16
    q = mx.random.normal((1, S, H, D)).astype(dtype) * 0.5
    pooled = mx.random.normal((1, N, D)).astype(dtype) * 0.5
    total_tokens = N * ratio + (ratio - 1)
    pos_start = total_tokens - S
    mx.eval(q, pooled)

    got_ids, got_valid, _ = v3_qsa_index.qsa_index_select(
        q,
        pooled,
        pos_start=pos_start,
        total_tokens=total_tokens,
        block_topk=K,
        compress_ratio=ratio,
        logical_blocks=N,
        mode="blocks",
        force_simd=force_simd,
    )
    ref_ids, ref_valid, _ = v3_qsa_index.qsa_oracle_fp32(
        q,
        pooled,
        pos_start=pos_start,
        total_tokens=total_tokens,
        block_topk=K,
        compress_ratio=ratio,
        logical_blocks=N,
    )
    mx.eval(got_ids, got_valid, ref_ids, ref_valid)

    parity = v3_qsa_index.qsa_block_set_parity(got_ids, got_valid, ref_ids, ref_valid)
    assert parity["exact_set_match"], (
        f"QSA block-set mismatch ({profile}, simd={force_simd}): {parity}"
    )
    assert parity["min_jaccard"] == 1.0


@pytest.mark.parametrize("topk_split_blocks", [1, 8])
def test_v3_qsa_modes_and_heavy_relu_ties_gpu(topk_split_blocks: int):
    """Verify blocks, dense_mask, row_tokens, lock-free split_blocks, and deterministic ReLU-zero tie-breaking."""
    mx.random.seed(707 + topk_split_blocks)
    H, D, ratio, K, N, S = 16, 256, 4, 64, 1024, 4
    # Negative bias forces >80% ReLU-zero blocks so 64-bit tie-break (lower block index wins) is heavily exercised.
    q = (mx.random.normal((1, S, H, D)) - 1.5).astype(mx.bfloat16)
    pooled = (mx.random.normal((1, N, D)) + 1.5).astype(mx.bfloat16)
    total_tokens = N * ratio + 3
    pos_start = total_tokens - S
    mx.eval(q, pooled)

    ref_ids, ref_valid, _ = v3_qsa_index.qsa_oracle_fp32(
        q,
        pooled,
        pos_start=pos_start,
        total_tokens=total_tokens,
        block_topk=K,
        compress_ratio=ratio,
        logical_blocks=N,
    )
    got_ids, got_valid, _ = v3_qsa_index.qsa_index_select(
        q,
        pooled,
        pos_start=pos_start,
        total_tokens=total_tokens,
        block_topk=K,
        compress_ratio=ratio,
        logical_blocks=N,
        mode="blocks",
        topk_split_blocks=topk_split_blocks,
    )
    dense_mask = v3_qsa_index.qsa_index_select(
        q,
        pooled,
        pos_start=pos_start,
        total_tokens=total_tokens,
        block_topk=K,
        compress_ratio=ratio,
        logical_blocks=N,
        mode="dense_mask",
        topk_split_blocks=topk_split_blocks,
    )
    row_tok_idx, row_tok_ok = v3_qsa_index.qsa_index_select(
        q,
        pooled,
        pos_start=pos_start,
        total_tokens=total_tokens,
        block_topk=K,
        compress_ratio=ratio,
        logical_blocks=N,
        mode="row_tokens",
        topk_split_blocks=topk_split_blocks,
    )
    mx.eval(ref_ids, ref_valid, got_ids, got_valid, dense_mask, row_tok_idx, row_tok_ok)

    parity = v3_qsa_index.qsa_block_set_parity(got_ids, got_valid, ref_ids, ref_valid)
    assert parity["exact_set_match"], f"Tie-break mismatch (split={topk_split_blocks}): {parity}"
    assert parity["min_jaccard"] == 1.0

    # Verify dense_mask and row_tokens represent the exact same token set for every query row.
    mask_np = np.asarray(dense_mask[0, 0])
    idx_np = np.asarray(row_tok_idx)
    ok_np = np.asarray(row_tok_ok)
    ids_np = np.asarray(got_ids)
    val_np = np.asarray(got_valid)
    for row in range(S):
        q_pos = pos_start + row
        vis_nb = min(N, (q_pos + 1) // ratio)
        expected_toks: set[int] = set()
        for b_id, is_v in zip(ids_np[row].tolist(), val_np[row].tolist()):
            if is_v:
                for off in range(ratio):
                    expected_toks.add(int(b_id) * ratio + off)
        for t in range(vis_nb * ratio, q_pos + 1):
            expected_toks.add(t)

        mask_toks = set(np.flatnonzero(mask_np[row]).tolist())
        gather_toks = set(idx_np[row][ok_np[row]].tolist())
        assert mask_toks == expected_toks
        assert gather_toks == expected_toks


# ---------------------------------------------------------------------------
# 4. Segmented PLE Storage, File Revision Checks, Budget Leases & Multi-PLE Isolation
# ---------------------------------------------------------------------------


def test_segmented_ple_maxbuffer_revision_budget_and_multi_layer_isolation(tmp_path: Path):
    """Astra H15: Prove maxBufferLength-safe segmentation, loud revision drift error, budget leases, and (layer_idx, shard_idx) isolation."""
    rng = np.random.default_rng(42)
    dim = 32
    rows_per_shard = 64
    num_shards = 4

    layer1_paths: list[Path] = []
    layer5_paths: list[Path] = []
    layer1_gt = []
    layer5_gt = []
    for s_idx in range(num_shards):
        w1 = rng.integers(0, 65535, size=(rows_per_shard, dim), dtype=np.uint16)
        w5 = rng.integers(0, 65535, size=(rows_per_shard, dim), dtype=np.uint16)
        # Ensure layer 1 and layer 5 have distinct payloads on shard 0..3
        w1[:, 0] = np.uint16(1000 + s_idx)
        w5[:, 0] = np.uint16(5000 + s_idx)
        p1 = tmp_path / f"ngram-table-layer-1-shard-{s_idx:04d}.safetensors"
        p5 = tmp_path / f"ngram-table-layer-5-shard-{s_idx:04d}.safetensors"
        _write_safetensors_sidecar(p1, weight=w1, bits=0)
        _write_safetensors_sidecar(p5, weight=w5, bits=0)
        layer1_paths.append(p1)
        layer5_paths.append(p5)
        layer1_gt.append(w1)
        layer5_gt.append(w5)

    gt1 = np.concatenate(layer1_gt, axis=0)
    gt5 = np.concatenate(layer5_gt, axis=0)

    # Cap max_segment_bytes to 1024 B (16 rows per segment -> 4 segments per shard = 16 segments per table!).
    budget_mgr = PLEBudgetManager(total_budget_bytes=64 * 1024)
    qwen4_exp.reset_v3_route_counters()

    t1 = qwen4_exp.NGramTable(rows=rows_per_shard * num_shards, dim=dim, sidecar=True)
    t5 = qwen4_exp.NGramTable(rows=rows_per_shard * num_shards, dim=dim, sidecar=True)
    t1.attach_sidecar(
        layer1_paths,
        layer_idx=1,
        max_segment_bytes=1024,
        budget_manager=budget_mgr,
        requested_lease_bytes=24 * 1024,
        min_lease_bytes=8 * 1024,
        verify_revision_on_gather=True,
    )
    t5.attach_sidecar(
        layer5_paths,
        layer_idx=5,
        max_segment_bytes=1024,
        budget_manager=budget_mgr,
        requested_lease_bytes=24 * 1024,
        min_lease_bytes=8 * 1024,
        verify_revision_on_gather=True,
    )

    try:
        rc1 = t1.sidecar_receipt()
        rc5 = t5.sidecar_receipt()
        assert rc1 is not None and rc5 is not None
        assert rc1["segmented"]["layer_idx"] == 1
        assert rc5["segmented"]["layer_idx"] == 5
        assert rc1["segmented"]["shards"] == num_shards
        assert rc1["segmented"]["segments"]["weight"] == num_shards * 4
        assert rc1["segmented"]["max_segment_bytes_actual"] <= 1024
        assert rc5["segmented"]["max_segment_bytes_actual"] <= 1024

        # Verify budget manager enforces strict cap & fair rebalancing across active PLE tables.
        with pytest.raises(PLEBudgetExhaustedError):
            budget_mgr.acquire((9, "overflow"), requested_bytes=32 * 1024, min_bytes=32 * 1024)
        rebalanced = budget_mgr.rebalance_fair(
            {(1, "ngram_l1"): 48 * 1024, (5, "ngram_l5"): 48 * 1024}
        )
        assert rebalanced[(1, "ngram_l1")].granted_bytes == 32 * 1024
        assert rebalanced[(5, "ngram_l5")].granted_bytes == 32 * 1024

        # Gather scattered rows spanning all 4 shards & 16 segments; verify bit-exact (layer_idx, shard_idx) isolation.
        query_ids = mx.array([[0, 63, 64, 127, 128, 191, 192, 255, 17, 145]], dtype=mx.int64)
        out1 = t1(query_ids)
        out5 = t5(query_ids)
        mx.eval(out1, out5)
        got1_u16 = np.asarray(out1.view(mx.uint16))[0]
        got5_u16 = np.asarray(out5.view(mx.uint16))[0]
        q_np = np.asarray(query_ids)[0]
        assert np.array_equal(got1_u16, gt1[q_np])
        assert np.array_equal(got5_u16, gt5[q_np])
        assert not np.array_equal(got1_u16, got5_u16)

        # Verify explicit route counters engaged segmented PLE.
        v3_rc = qwen4_exp.v3_route_counters()
        assert v3_rc["ple_segmented_attach"] == 2
        assert v3_rc["ple_segmented_gather"] >= 2

        # File revision check passes cleanly before mutation.
        t1.verify_sidecar_revisions(check_header_digest=True)
        rev_before = compute_file_revision(layer1_paths[2])

        # Mutate shard 2 on disk (append bytes -> size + mtime change) -> must fail loudly with PLEFileRevisionError!
        with open(layer1_paths[2], "ab") as f:
            f.write(b"\x00" * 16)
        rev_after = compute_file_revision(layer1_paths[2])
        assert rev_after.size_bytes != rev_before.size_bytes
        with pytest.raises(PLEFileRevisionError):
            t1(query_ids)
        # Layer 5 (isolated!) still verifies and gathers cleanly.
        t5.verify_sidecar_revisions(check_header_digest=True)
        out5_again = t5(query_ids)
        mx.eval(out5_again)
        assert np.array_equal(np.asarray(out5_again.view(mx.uint16))[0], gt5[q_np])
    finally:
        t1.close()
        t5.close()

    # Closing both tables releases 100% of leased budget bytes.
    snap = budget_mgr.snapshot()
    assert snap["leased_bytes"] == 0
    assert snap["available_bytes"] == 64 * 1024


def test_segmented_ple_512_shard_descriptor_isolation(tmp_path: Path):
    """Verify 512-shard table layout compiles & gathers cleanly with strict (layer_idx, shard_idx) isolation."""
    # Use 8 distinct physical shard files mapped across 512 logical shard descriptors
    # (unique shard_idx 0..511) to prove O(1) segment routing without 512 open fds.
    dim = 16
    rows_per_shard = 4
    base_files: list[tuple[Path, dict, int, np.ndarray]] = []
    for k in range(8):
        w = np.full((rows_per_shard, dim), np.uint16(2000 + k), dtype=np.uint16)
        w[:, 1] = np.arange(rows_per_shard, dtype=np.uint16)
        p = tmp_path / f"shard_template_{k}.safetensors"
        _write_safetensors_sidecar(p, weight=w, bits=0)
        hdr, ds = qwen4_exp._read_safetensors_header(p)
        base_files.append((p, {"weight": (hdr["ngram.weight"], ds)}, ds, w))

    shard_specs = []
    for s_idx in range(512):
        p, entries, _ds, _w = base_files[s_idx % 8]
        shard_specs.append({"shard_idx": s_idx, "path": p, "entries": entries})

    table = SegmentedPLETable.from_shards(
        shard_specs,
        layer_idx=3,
        table_name="ple_512_shards",
        max_segment_bytes=64,  # 2 rows/seg -> 1024 segments across 512 shards
    )
    try:
        rc = table.receipt()
        assert rc["shards"] == 512
        assert rc["total_rows"] == 512 * rows_per_shard
        assert rc["segments"]["weight"] == 1024
        assert rc["max_segment_bytes_actual"] <= 64
        # Gather rows from shard 0, shard 255, and shard 511
        probe = np.array([0, 255 * rows_per_shard + 2, 511 * rows_per_shard + 3], dtype=np.int64)
        gathered = table.gather_rows(probe, names=("weight",), verify_revision=True)
        w_out = gathered["weight"]
        assert int(w_out[0, 0]) == 2000 and int(w_out[0, 1]) == 0
        assert int(w_out[1, 0]) == 2000 + (255 % 8) and int(w_out[1, 1]) == 2
        assert int(w_out[2, 0]) == 2000 + (511 % 8) and int(w_out[2, 1]) == 3
    finally:
        table.close()


# ---------------------------------------------------------------------------
# 5. Synthetic Qwen4 Dense & MoE End-to-End Metal GPU Integration + #51651 Rollback
# ---------------------------------------------------------------------------


def _build_synthetic_qwen4_model(
    *,
    variant: str,
    dtype: mx.Dtype = mx.bfloat16,
) -> qwen4_exp.Model:
    """Create a tiny synthetic Qwen4 Dense or MoE model on Metal GPU (zero disk weights)."""
    is_moe = variant == "moe"
    text_cfg = {
        "model_type": "qwen4_moe_text" if is_moe else "qwen4_text",
        "hidden_size": 128,
        "num_hidden_layers": 4,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        "full_attention_interval": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 256,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 64,
        "linear_conv_kernel_dim": 4,
        "output_gate_type": "sigmoid" if is_moe else "silu",
        "hc_count": 8 if is_moe else 4,
        "hc_lowrank": 32,
        "num_experts": 4 if is_moe else 0,
        "num_experts_per_tok": 2 if is_moe else 0,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "intermediate_size": 128,
        "indexer_n_heads": 4 if is_moe else 16,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128 if is_moe else 64,
        "indexer_budget": 16,  # block_topk = 4 (ratio=4) -> sparse selection engages once T > 16!
        "indexer_compress_ratio": 4,
        "partial_rotary_factor": 0.25,
        "ple_layers": [],
        "ple_layer_idx": -1,
    }
    raw_cfg = {
        "model_type": "qwen4_moe" if is_moe else "qwen4",
        "text_config": text_cfg,
    }
    args = qwen4_exp.ModelArgs.from_dict(raw_cfg)
    model = qwen4_exp.Model(args)
    model.eval()
    # Cast parameters cleanly to bf16 so Metal V3 HC/QSA kernels engage on real bf16 tensors.
    model.update(
        tree_map(
            lambda x: x.astype(dtype)
            if isinstance(x, mx.array) and x.dtype == mx.float32
            else x,
            model.parameters(),
        )
    )
    # Keep GDN A_log & dt_bias in float32 per checkpoint contract.
    for layer in model.layers:
        if "linear_attn" in layer:
            layer.linear_attn.A_log = layer.linear_attn.A_log.astype(mx.float32)
            layer.linear_attn.dt_bias = layer.linear_attn.dt_bias.astype(mx.float32)
    mx.eval(model.parameters())
    return model


@pytest.mark.parametrize("variant", ["dense", "moe"])
def test_qwen4_dense_and_moe_metal_gpu_forward_and_route_counters(variant: str):
    """Run synthetic Qwen4 Dense (16x64/silu/hc4) & MoE (4x128/sigmoid/hc8) on Metal GPU and verify V3 route counters."""
    mx.random.seed(909 if variant == "dense" else 910)
    qwen4_exp.reset_v3_route_counters()
    v3_gdn_tree.reset_route_counters()
    v3_hc_decode.reset_route_counters()
    v3_qsa_index.reset_route_counters()

    model = _build_synthetic_qwen4_model(variant=variant, dtype=mx.bfloat16)
    cache = model.make_cache()

    # Prefill 24 tokens (> indexer_budget=16 so QSA sparse selection runs!)
    prompt = mx.array([list(range(1, 25))], dtype=mx.int32)
    logits_prefill = model(prompt, cache=cache)
    mx.eval(logits_prefill)
    assert logits_prefill.shape == (1, 24, 256)
    assert bool(mx.all(mx.isfinite(logits_prefill)).item())

    # Decode 3 tokens (engaging V3 HC post-mix and V3 QSA indexer on GPU)
    for step in range(3):
        tok = mx.array([[30 + step]], dtype=mx.int32)
        logits_dec = model(tok, cache=cache)
        mx.eval(logits_dec)
        assert logits_dec.shape == (1, 1, 256)
        assert bool(mx.all(mx.isfinite(logits_dec)).item())

    rc = qwen4_exp.v3_route_counters()
    assert rc["hc_v3_post_mix"] > 0, f"Expected hc_v3_post_mix > 0, got {rc}"
    assert rc["qsa_v3_score_select"] > 0, f"Expected qsa_v3_score_select > 0, got {rc}"
    assert rc["hc_v3_fallback"] == 0, f"Unexpected HC fallback on GPU: {rc}"
    assert rc["qsa_v3_fallback"] == 0, f"Unexpected QSA fallback on GPU: {rc}"

    # Verify GDN capture-commit (`commit_verified_window`) uses V3 pure-Metal gdn_commit_path!
    snap_states = [
        (mx.array(c[0]), mx.array(c[1])) if not getattr(c, "is_trimmable", lambda: False)() else None
        for c in cache
    ]
    verify_toks = mx.array([[40, 41, 42, 43]], dtype=mx.int32)
    with model.verify_capture_scope():
        v_logits = model(verify_toks, cache=cache)
        mx.eval(v_logits)
    committed = model.language_model.model.commit_verified_window(
        cache, snap_states, keep_tokens=2, verified_tokens=4
    )
    assert committed is True
    rc_after = qwen4_exp.v3_route_counters()
    assert rc_after["gdn_v3_commit_path"] >= 3, f"Expected GDN V3 commit path, got {rc_after}"

    # Verify GDN tree verification + atomic multi-layer tree commit on layer 0 + QSA layer 3.
    gdn0 = model.layers[0].linear_attn
    h_dim = int(model.language_model.args.hidden_size)
    tree_in = mx.random.normal((1, 6, h_dim)).astype(mx.bfloat16) * 0.2
    parents = [-1, 0, 1, 0, 3, 4]
    mx.eval(tree_in)
    tree_out, payload0 = gdn0.verify_tree(tree_in, parents, cache=cache[0])
    mx.eval(tree_out)
    assert tree_out.shape == (1, 6, h_dim)
    assert bool(mx.all(mx.isfinite(tree_out)).item())

    # Commit winning branch [0, 3, 4] via Qwen4ExpTextModel.commit_speculative_tree_path
    qsa_cache = cache[3]
    qsa_idx = model.layers[3].self_attn.indexer
    tree_kv = mx.zeros((1, 2, 6, 64), dtype=mx.bfloat16)
    tree_raw = mx.random.normal((1, 6, qsa_idx.head_dim)).astype(mx.bfloat16)
    mx.eval(tree_kv, tree_raw)
    n_comm = model.language_model.model.commit_speculative_tree_path(
        cache,
        [0, 3, 4, -1],
        gdn_payloads={0: payload0},
        qsa_payloads={
            3: {
                "tree_k": tree_kv,
                "tree_v": tree_kv,
                "tree_raw_keys": tree_raw,
                "indexer": qsa_idx,
            }
        },
    )
    assert n_comm == 3
    rc_final = qwen4_exp.v3_route_counters()
    assert rc_final["gdn_v3_tree_verify"] >= 1
    assert rc_final["qsa_atomic_path_commit"] >= 1

    # Also verify GatedResidual.pre_mix_v3 & post_mix_v3 direct 2-launch Metal path on this model's HC module!
    hc_mod = model.layers[0].attn_hyper_connection
    hc_c = hc_mod.hc_count
    h_sz = hc_mod.hidden_size
    h_stream = mx.random.normal((1, 2, hc_c * h_sz)).astype(mx.bfloat16) * 0.3
    w_pre = mx.random.normal((1, 2, hc_c)).astype(mx.float32) * 0.4
    w_post = mx.random.normal((1, 2, hc_c)).astype(mx.float32) * 0.4
    mx.eval(h_stream, w_pre, w_post)
    branch_in = hc_mod.pre_mix_v3(h_stream, w_pre)
    h_out = hc_mod.post_mix_v3(h_stream, branch_in, w_post)
    mx.eval(branch_in, h_out)
    assert branch_in.shape == (1, 2, h_sz)
    assert h_out.shape == (1, 2, hc_c * h_sz)
    assert qwen4_exp.v3_route_counters()["hc_v3_pre_mix"] >= 1


def test_qsa_atomic_51651_mrope_rollback_and_overwritten_pooled_restoration():
    """Verify atomic #51651 M-RoPE rollback restores overwritten pooled blocks + pooled_f32_t + refuses bad commits cleanly."""
    mx.random.seed(51651)
    qwen4_exp.reset_v3_route_counters()

    args = qwen4_exp.TextArgs(
        hidden_size=128,
        head_dim=64,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=8,
        indexer_compress_ratio=4,
        partial_rotary_factor=0.25,
        rope_parameters={
            "rope_theta": 1000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [4, 2, 2],
        },
    )
    indexer = qwen4_exp.QSAIndexer(args)
    cache = qwen4_exp.QSACache(compress_ratio=4)

    # Seed 6 committed tokens (1 complete block + 2-token tail) with 3-axis M-RoPE coordinates.
    k_init = mx.random.normal((1, 6, 64)).astype(mx.bfloat16)
    pos_init = mx.array(
        [[0, 1, 2, 2, 3, 4], [0, 1, 0, 1, 3, 4], [0, 1, 0, 1, 3, 4]], dtype=mx.int32
    )
    kv_init = mx.zeros((1, 2, 6, 64), dtype=mx.bfloat16)
    cache.write_raw(k_init, positions3=pos_init)
    cache.kv.update_and_fetch(kv_init, kv_init)
    indexer._extend_pooled(cache, 6)
    mx.eval(cache.raw_keys, cache.position_ids, cache.pooled, cache.pooled_f32_t)

    snap_raw = np.asarray(cache.raw_keys[:, :6, :].view(mx.uint16)).copy()
    snap_pos = np.asarray(cache.position_ids[:, :6]).copy()
    snap_pooled = np.asarray(cache.pooled[:, :1, :].view(mx.uint16)).copy()
    snap_pooled_t = np.asarray(cache.pooled_f32_t[..., :1]).copy()

    # Begin speculative round: overwrite pre-round pooled block 0 AND raw/M-RoPE row 1, and append 4 tokens.
    cache.begin_speculative_round()
    cache.write_pooled(mx.full((1, 1, 64), 77.0, dtype=mx.bfloat16), 0, 1)
    cache.write_raw(
        mx.full((1, 1, 64), -55.0, dtype=mx.bfloat16),
        positions3=mx.full((3, 1), 999, dtype=mx.int32),
        start_override=1,
    )
    k_spec = mx.random.normal((1, 4, 64)).astype(mx.bfloat16)
    pos_spec = mx.array([[6, 7, 8, 9], [6, 7, 8, 9], [6, 7, 8, 9]], dtype=mx.int32)
    kv_spec = mx.zeros((1, 2, 4, 64), dtype=mx.bfloat16)
    cache.write_raw(k_spec, positions3=pos_spec)
    cache.kv.update_and_fetch(kv_spec, kv_spec)
    indexer._extend_pooled(cache, 10)
    assert cache.offset == 10 and cache.pooled_len == 2

    # Bad commit index must fail BEFORE mutating cache (atomicity!).
    with pytest.raises(IndexError):
        cache.commit_speculative_path(
            [0, 99],
            tree_k=kv_spec,
            tree_v=kv_spec,
            tree_raw_keys=k_spec,
            tree_positions3=pos_spec,
            indexer=indexer,
        )
    assert cache.offset == 10 and cache.pooled_len == 2

    # Rollback must restore raw_keys, 3-axis M-RoPE position_ids, pooled block 0, AND pooled_f32_t mirror!
    trimmed = cache.rollback_speculative_round(keep_tokens=0)
    mx.eval(cache.raw_keys, cache.position_ids, cache.pooled, cache.pooled_f32_t)
    assert trimmed == 4
    assert cache.offset == 6 and cache.pooled_len == 1
    assert np.array_equal(np.asarray(cache.raw_keys[:, :6, :].view(mx.uint16)), snap_raw)
    assert np.array_equal(np.asarray(cache.position_ids[:, :6]), snap_pos)
    assert np.array_equal(np.asarray(cache.pooled[:, :1, :].view(mx.uint16)), snap_pooled)
    assert np.allclose(np.asarray(cache.pooled_f32_t[..., :1]), snap_pooled_t, atol=1e-6)
    assert qwen4_exp.v3_route_counters()["qsa_atomic_mrope_rollback"] == 1
