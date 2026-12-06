# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for quantized block drafters (2/3/4/8-bit + H32), DraftTree, and width controls.

Strict zero-skip synthetic tests covering:
1. 2-bit, 3-bit, 4-bit, and 8-bit affine quantization across group sizes 32, 64, 128
   (finite outputs, excluded non-backbone layers untouched, 2x-7x byte shrinkage).
2. Orthonormal block-Hadamard-32 (``fwht_block32`` & ``Had32QuantizedLinear``)
   pre-rotation: self-inverse, dot-product invariance, outlier MSE reduction at
   2-bit/3-bit, safe bypass of raw projection fusion in ``FastBlockDrafterRuntime``,
   and checkpoint round-trip.
3. Clean-room ``DraftTree``: ancestor-causal additive attention mask, frontier
   expansion, prompt-lookup n-gram branch injection on repetitive code buffers,
   ``verify_tree_greedy``, ``retained_path_mask_u32``, and Class B statistical
   distribution-exactness proof (20,000 trials, ``TV < 0.015``) for stochastic,
   deterministic top-k, mixed stochastic + lookup, and nucleus/top-k filtered trees.
4. Width sweep (``MTPLX_BLOCK_DRAFT_WIDTH`` in 4/6/8/12/16), adaptive EMA width
   selection (``MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH=1``), single-width probe skip,
   opt-in tree/lookup mode (``MTPLX_BLOCK_DRAFT_TREE=1``), and telemetry keys.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

if os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu":
    mx.set_default_device(mx.cpu)

from mtplx.block_draft.chain import Sampler
from mtplx.block_draft.depth import (
    ENV_ADAPTIVE_WIDTH,
    ENV_DEPTH_CANDIDATES,
    ENV_DRAFT_WIDTH,
    SUPPORTED_SWEEP_WIDTHS,
    AcceptanceEmaWidthSelector,
    CausalDepthController,
    SharedDepthStats,
    adaptive_width_enabled,
    default_depth_candidates,
    raw_explicit_draft_width,
    resolve_explicit_draft_width,
)
from mtplx.block_draft.model import (
    BlockDrafter,
    BlockProposal,
    load_block_drafter,
    save_block_drafter,
)
from mtplx.block_draft.quantize import (
    QUANT_BITS_ENV,
    QUANT_GROUP_SIZE_ENV,
    QUANT_H32_ENV,
    SUPPORTED_GROUP_SIZES,
    SUPPORTED_QUANT_BITS,
    Had32QuantizedLinear,
    drafter_parameter_bytes,
    drafter_quantization_info,
    fwht_block32,
    quantize_block_drafter,
    resolve_hadamard_h32,
    resolve_quant_bits,
    resolve_quant_group_size,
    should_quantize_drafter_module,
)
from mtplx.block_draft.runtime import FastBlockDrafterRuntime
from mtplx.block_draft.serve_loop import (
    generate_block_draft,
    load_or_cached_block_drafter,
)
from mtplx.block_draft.spec import (
    BlockDrafterSpec,
    CodeBridgeSpec,
    LayerAttention,
    ProposalHead,
)
from mtplx.block_draft.tree import (
    ENV_TREE_BUDGET,
    ENV_TREE_ENABLED,
    MAX_TREE_BUDGET,
    MAX_TREE_DEPTH,
    DraftTree,
    build_topk_branch_tree,
    build_tree_attention_mask,
    find_prompt_lookup_continuation,
    resolve_tree_budget,
    retained_path_mask_u32,
    tree_mode_enabled,
    verify_tree_greedy,
    verify_tree_stochastic,
)
from mtplx.sampling import NonFiniteLogitsError

VOCAB = 48


def _make_drafter(
    head: str = "pairwise",
    *,
    seed: int = 11,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 32,
    block_size: int = 8,
    num_layers: int = 2,
    tap_layers: tuple[int, ...] = (0, 1),
    target_layers: int = 2,
    vocab_size: int = VOCAB,
    causal: bool = True,
    window: int | None = 32,
    dtype: mx.Dtype = mx.bfloat16,
) -> BlockDrafter:
    mx.random.seed(seed)
    head_enum = {
        "pairwise": ProposalHead.PAIRWISE,
        "code_bridge": ProposalHead.CODE_BRIDGE,
        "independent": ProposalHead.INDEPENDENT,
    }[head]
    bridge = CodeBridgeSpec(code_size=16, rank=8, eps=1e-6) if head == "code_bridge" else None
    spec = BlockDrafterSpec(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        block_size=block_size,
        mask_token_id=0,
        tap_layers=tap_layers,
        target_layers=target_layers,
        layers=tuple(LayerAttention(window=window, causal=causal) for _ in range(num_layers)),
        head=head_enum,
        candidates=8,
        selector_rank=16 if head == "pairwise" else 0,
        conv_kernel=2 if head == "pairwise" else 0,
        conv_group=16 if head == "pairwise" else 0,
        bridge=bridge,
    )
    drafter = BlockDrafter(spec)
    from mlx.utils import tree_flatten, tree_unflatten

    scaled = []
    for k, v in tree_flatten(drafter.parameters()):
        if isinstance(v, mx.array):
            if "norm" in k and k.endswith(".weight"):
                arr = mx.ones(v.shape, dtype=dtype)
            elif k.endswith(".bias"):
                arr = mx.zeros(v.shape, dtype=dtype)
            else:
                arr = (mx.random.normal(v.shape) * 0.08).astype(dtype)
            scaled.append((k, arr))
    drafter.update(tree_unflatten(scaled))
    mx.eval(drafter.parameters())
    return drafter


class _SyntheticTargetHead:
    def __init__(self, width: int = 128, vocab_size: int = VOCAB, dtype: mx.Dtype = mx.bfloat16) -> None:
        mx.random.seed(701)
        self._emb = (mx.random.normal((vocab_size, width)) * 0.1).astype(dtype)
        self._head = (mx.random.normal((vocab_size, width)) * 0.1).astype(dtype)
        mx.eval(self._emb, self._head)

    def embed(self, token_ids: mx.array) -> mx.array:
        return self._emb[token_ids]

    def logits(self, rows: mx.array) -> mx.array:
        return rows.astype(self._head.dtype) @ self._head.T

    def rows(self, token_ids: mx.array) -> mx.array:
        return self._head[token_ids].astype(mx.float32)

    def pinned_arrays(self) -> list[mx.array]:
        return [self._emb, self._head]


def _backbone_bytes(drafter: BlockDrafter) -> int:
    from mlx.utils import tree_flatten

    total = 0
    for name, val in tree_flatten(drafter.parameters()):
        if not isinstance(val, mx.array):
            continue
        if any(part in name for part in ("attention_conv", "mlp_conv", "bridge", "norm")):
            continue
        if name.startswith("fc.") or ".self_attn." in name or ".mlp." in name:
            total += int(val.nbytes)
    return total


# ---------------------------------------------------------------------------
# 1. Quantization (2/3/4/8-bit + group sizes 32/64/128 + Hadamard-32)
# ---------------------------------------------------------------------------


def test_quant_env_resolvers_and_defaults(monkeypatch) -> None:
    assert SUPPORTED_QUANT_BITS == (2, 3, 4, 8)
    assert SUPPORTED_GROUP_SIZES == (32, 64, 128)

    monkeypatch.delenv(QUANT_BITS_ENV, raising=False)
    monkeypatch.delenv(QUANT_GROUP_SIZE_ENV, raising=False)
    monkeypatch.delenv(QUANT_H32_ENV, raising=False)

    assert resolve_quant_bits() is None
    assert resolve_quant_group_size() == 64
    assert resolve_hadamard_h32() is False

    for b in (2, 3, 4, 8):
        monkeypatch.setenv(QUANT_BITS_ENV, str(b))
        assert resolve_quant_bits() == b
    for off in ("0", "16", "bf16", "off", "none"):
        monkeypatch.setenv(QUANT_BITS_ENV, off)
        assert resolve_quant_bits() is None
    monkeypatch.setenv(QUANT_BITS_ENV, "5")
    with pytest.raises(ValueError, match="unsupported"):
        resolve_quant_bits()
    monkeypatch.delenv(QUANT_BITS_ENV, raising=False)

    for gs in (32, 64, 128):
        monkeypatch.setenv(QUANT_GROUP_SIZE_ENV, str(gs))
        assert resolve_quant_group_size() == gs
    monkeypatch.setenv(QUANT_GROUP_SIZE_ENV, "16")
    with pytest.raises(ValueError, match="unsupported"):
        resolve_quant_group_size()
    monkeypatch.delenv(QUANT_GROUP_SIZE_ENV, raising=False)

    monkeypatch.setenv(QUANT_H32_ENV, "1")
    assert resolve_hadamard_h32() is True
    monkeypatch.setenv(QUANT_H32_ENV, "0")
    assert resolve_hadamard_h32() is False
    monkeypatch.setenv(QUANT_H32_ENV, "maybe")
    with pytest.raises(ValueError, match="invalid"):
        resolve_hadamard_h32()


@pytest.mark.parametrize("head", ["pairwise", "code_bridge"])
@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_quantize_block_drafter_all_bits_and_group_sizes(
    head: str, bits: int, group_size: int, monkeypatch
) -> None:
    monkeypatch.delenv(QUANT_H32_ENV, raising=False)
    bf16 = _make_drafter(head, seed=21, hidden_size=256, intermediate_size=512, head_dim=64)
    quant = _make_drafter(head, seed=21, hidden_size=256, intermediate_size=512, head_dim=64)

    before_total = drafter_parameter_bytes(bf16)
    before_bb = _backbone_bytes(bf16)
    quantize_block_drafter(quant, bits=bits, group_size=group_size, quantize_selector=False)
    after_total = drafter_parameter_bytes(quant)
    after_bb = _backbone_bytes(quant)

    info = drafter_quantization_info(quant)
    assert info is not None
    assert info["bits"] == bits
    assert info["group_size"] == group_size
    assert info["mode"] == "affine"
    assert info["hadamard_h32"] is False
    assert info["quantized_modules"] == 1 + 2 * (4 + 3)

    assert after_total < before_total
    ratio = before_bb / float(after_bb)
    if bits == 8 and group_size == 128:
        assert ratio > 1.85
    elif bits == 4 and group_size == 64:
        assert ratio > 3.2
    elif bits == 3 and group_size == 64:
        assert ratio > 4.0
    elif bits == 2 and group_size == 128:
        assert ratio > 6.5

    # Excluded modules stay untouched in high precision.
    assert isinstance(quant.hidden_norm, nn.RMSNorm)
    assert isinstance(quant.norm, nn.RMSNorm)
    assert isinstance(quant.fc, nn.QuantizedLinear)
    for layer in quant.layers:
        assert isinstance(layer.input_layernorm, nn.RMSNorm)
        assert isinstance(layer.post_attention_layernorm, nn.RMSNorm)
        assert isinstance(layer.self_attn.q_proj, nn.QuantizedLinear)
        assert isinstance(layer.mlp.down_proj, nn.QuantizedLinear)
        if head == "pairwise":
            assert type(layer.attention_conv.dynamic) is nn.Linear
            assert type(layer.mlp_conv.dynamic) is nn.Linear
    if head == "pairwise":
        assert type(quant.selector.row_projection) is nn.Linear
    else:
        assert type(quant.bridge.gate) is nn.Linear
        assert type(quant.bridge.sender_gate) is nn.Linear
        assert type(quant.bridge.value) is nn.Linear

    # Small non-divisible linears are rejected cleanly.
    small_lin = nn.Linear(40, 16, bias=False)
    assert should_quantize_drafter_module("layers.0.mlp.down_proj", small_lin, group_size=group_size) is False

    # Forward observe + propose stay completely finite.
    mx.random.seed(55)
    taps = (mx.random.normal((4, 512)) * 0.25).astype(mx.bfloat16)
    target_head = _SyntheticTargetHead(width=256, vocab_size=VOCAB, dtype=mx.bfloat16)
    ring = quant.new_ring()
    quant.observe(ring, taps, position=0)
    prop = quant.propose(ring, anchor=3, target=target_head, candidates=8)
    assert np.isfinite(prop.transitions).all()
    assert prop.candidates.shape == (7, 8)


def test_backbone_footprint_shrinks_monotonically_from_bf16_to_2bit(monkeypatch) -> None:
    monkeypatch.delenv(QUANT_H32_ENV, raising=False)
    sizes: dict[str, int] = {}
    ref = _make_drafter("independent", seed=5, hidden_size=256, intermediate_size=512, head_dim=64)
    sizes["bf16"] = _backbone_bytes(ref)
    for bits in (8, 4, 3, 2):
        d = _make_drafter("independent", seed=5, hidden_size=256, intermediate_size=512, head_dim=64)
        quantize_block_drafter(d, bits=bits, group_size=128)
        sizes[str(bits)] = _backbone_bytes(d)
    assert sizes["bf16"] > sizes["8"] > sizes["4"] > sizes["3"] > sizes["2"]
    # BF16 (16 b/w) -> 2-bit g=128 (2.25 b/w) is ~7.1x compression!
    assert sizes["bf16"] / float(sizes["2"]) > 6.8


def test_fwht_block32_orthonormal_and_h32_low_bit_outlier_preservation(tmp_path, monkeypatch) -> None:
    # Orthonormality & self-inverse (verify matmul in float64 to avoid Metal TF32 rounding).
    eye = mx.eye(32, dtype=mx.float32)
    h32 = fwht_block32(eye)
    mx.eval(h32)
    h32_np = np.asarray(h32, dtype=np.float64)
    np.testing.assert_allclose(h32_np @ h32_np.T, np.eye(32), atol=1e-6)

    mx.random.seed(9)
    x = mx.random.normal((4, 128), dtype=mx.float32)
    w = mx.random.normal((64, 128), dtype=mx.float32)
    rt_x = fwht_block32(fwht_block32(x))
    x_rot = fwht_block32(x)
    w_rot = fwht_block32(w)
    mx.eval(rt_x, x_rot, w_rot)
    np.testing.assert_allclose(np.asarray(rt_x), np.asarray(x), atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(x_rot, dtype=np.float64) @ np.asarray(w_rot, dtype=np.float64).T,
        np.asarray(x, dtype=np.float64) @ np.asarray(w, dtype=np.float64).T,
        atol=1e-4,
    )

    with pytest.raises(ValueError, match="divisible by 32"):
        fwht_block32(mx.zeros((2, 40), dtype=mx.float32))

    # Outlier-channel linear matrix: dense Gaussian bulk + sparse strong outlier column
    # (without rotation, the outlier stretches the 2/3-bit affine grid and crushes the bulk).
    rng = np.random.default_rng(77)
    w_np = (rng.standard_normal((64, 256)) * 0.25).astype(np.float32)
    w_np[:, ::32] += rng.choice([-1.0, 1.0], size=(64, 8)) * 2.5
    x_np = (rng.standard_normal((16, 256)) * 0.5).astype(np.float32)
    lin = nn.Linear(256, 64, bias=False)
    lin.weight = mx.array(w_np, dtype=mx.bfloat16)
    x_mx = mx.array(x_np, dtype=mx.bfloat16)
    y_ref = lin(x_mx).astype(mx.float32)

    for bits in (2, 3):
        plain = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
        rot = Had32QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
        assert not isinstance(rot, nn.QuantizedLinear)
        mse_plain = float(mx.mean((plain(x_mx).astype(mx.float32) - y_ref) ** 2).item())
        mse_rot = float(mx.mean((rot(x_mx).astype(mx.float32) - y_ref) ** 2).item())
        assert np.isfinite(mse_rot)
        assert mse_rot < mse_plain * 0.35, (bits, mse_rot, mse_plain)

    # Full drafter via MTPLX_BLOCK_DRAFTER_H32=1 + FastBlockDrafterRuntime (compiled).
    bf16_dir = tmp_path / "bf16_h32"
    save_block_drafter(_make_drafter("pairwise", seed=33, hidden_size=128, intermediate_size=256), bf16_dir)
    monkeypatch.setenv(QUANT_BITS_ENV, "2")
    monkeypatch.setenv(QUANT_H32_ENV, "1")
    d_h32 = load_block_drafter(bf16_dir)
    info = drafter_quantization_info(d_h32)
    assert info is not None and info["bits"] == 2 and info["hadamard_h32"] is True
    assert isinstance(d_h32.fc, Had32QuantizedLinear)

    target_head = _SyntheticTargetHead(width=128, vocab_size=VOCAB, dtype=mx.bfloat16)
    rt_dr = FastBlockDrafterRuntime(d_h32, target_head, native_enabled=False, compiled_enabled=True)
    # Projection fusion must skip Had32QuantizedLinear so input rotation is never bypassed!
    assert all(m is None for m in rt_dr._fused_qkv)
    assert all(m is None for m in rt_dr._fused_gu)
    ring_fast = rt_dr.new_ring()
    ring_eager = d_h32.new_ring()
    taps = (mx.random.normal((4, 256)) * 0.2).astype(mx.bfloat16)
    rt_dr.observe(ring_fast, taps, position=0, sync=True)
    d_h32.observe(ring_eager, taps, position=0)
    prop_fast = rt_dr.propose(ring_fast, anchor=5, candidates=8)
    prop_eager = d_h32.propose(ring_eager, anchor=5, target=target_head, candidates=8)
    assert np.isfinite(prop_fast.transitions).all()
    np.testing.assert_allclose(
        np.sort(prop_fast.transitions.reshape(-1)),
        np.sort(prop_eager.transitions.reshape(-1)),
        atol=5e-2,
        rtol=5e-2,
    )

    # Pre-quantized 3-bit checkpoint round-trip (with & without hadamard_h32 flag).
    monkeypatch.delenv(QUANT_BITS_ENV, raising=False)
    monkeypatch.delenv(QUANT_H32_ENV, raising=False)
    d_q3 = _make_drafter("pairwise", seed=44, hidden_size=128, intermediate_size=256)
    quantize_block_drafter(d_q3, bits=3, group_size=64, hadamard_h32=False)
    q3_dir = tmp_path / "q3_ckpt"
    save_block_drafter(d_q3, q3_dir)
    q3_reload = load_block_drafter(q3_dir)
    assert drafter_quantization_info(q3_reload)["bits"] == 3

    d_q3_h = _make_drafter("pairwise", seed=44, hidden_size=128, intermediate_size=256)
    quantize_block_drafter(d_q3_h, bits=3, group_size=64, hadamard_h32=True)
    q3_h_dir = tmp_path / "q3_h32_ckpt"
    save_block_drafter(d_q3_h, q3_h_dir)
    cfg_path = q3_h_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["quantization"]["hadamard_h32"] = True
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    q3_h_reload = load_block_drafter(q3_h_dir)
    info_r = drafter_quantization_info(q3_h_reload)
    assert info_r is not None and info_r["bits"] == 3 and info_r["hadamard_h32"] is True
    assert isinstance(q3_h_reload.fc, Had32QuantizedLinear)


# ---------------------------------------------------------------------------
# 2. Clean-room DraftTree: mask, frontier, lookup injection, greedy, Class B
# ---------------------------------------------------------------------------


def test_draft_tree_attention_mask_strict_dag_causality() -> None:
    # Branching 9-node topology (depth up to 3):
    #         0
    #       / | \
    #      1  2  3
    #     / \  \
    #    4   5  6
    #        |  |
    #        7  8
    parents = (-1, 0, 0, 0, 1, 1, 2, 5, 6)
    tokens = (10, 11, 12, 13, 14, 15, 16, 17, 18)
    tree = DraftTree.from_parents(tokens, parents, budget=12, max_depth=8)
    assert tree.depth == (0, 1, 1, 1, 2, 2, 2, 3, 3)
    assert tree.position_offsets == tree.depth
    assert tree.is_linear_chain is False
    assert tree.path_to(7) == (0, 1, 5, 7)
    assert tree.path_to(8) == (0, 2, 6, 8)

    for dt in (mx.float32, mx.float16, mx.bfloat16):
        mask = build_tree_attention_mask(parents, dtype=dt)
        mx.eval(mask)
        assert mask.shape == (9, 9)
        assert mask.dtype == dt
        m_np = np.asarray(mask.astype(mx.float32))
        for j in range(9):
            ancestors = set(tree.path_to(j))
            for i in range(9):
                if i in ancestors:
                    assert m_np[j, i] == 0.0, (j, i, m_np[j, i])
                else:
                    assert np.isneginf(m_np[j, i]), (j, i, m_np[j, i])

    # Validation guards.
    with pytest.raises(ValueError, match="duplicate sibling"):
        DraftTree.from_parents((1, 5, 5), (-1, 0, 0))
    with pytest.raises(ValueError, match="topological"):
        DraftTree.from_parents((1, 2, 3), (-1, 2, 0))
    with pytest.raises(ValueError, match="exceeds max_depth"):
        DraftTree.from_parents(tuple(range(10)), (-1, *range(9)), max_depth=MAX_TREE_DEPTH)
    with pytest.raises(ValueError, match="node count"):
        DraftTree.from_parents(tuple(range(MAX_TREE_BUDGET + 1)), (-1, *range(MAX_TREE_BUDGET)))


def test_build_topk_branch_tree_and_prompt_lookup_injection() -> None:
    # 2D probability table over 8 tokens, 4 draft depths.
    probs = np.array(
        [
            [0.55, 0.30, 0.10, 0.05, 0.0, 0.0, 0.0, 0.0],
            [0.10, 0.60, 0.25, 0.05, 0.0, 0.0, 0.0, 0.0],
            [0.05, 0.15, 0.70, 0.10, 0.0, 0.0, 0.0, 0.0],
            [0.05, 0.05, 0.10, 0.80, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    tree = build_topk_branch_tree(probs, budget=8, max_depth=4, branch_widths=(2, 2, 1, 1), anchor_token=7)
    assert tree.size == 8
    assert tree.token_ids[0] == 7
    assert set(tree.token_ids[c] for c in tree.children_of[0]) == {0, 1}
    assert all(tree.node_is_deterministic)
    assert tree.lookup_count == 0

    # Repetitive code buffer: suffix [101, 102, 103] appeared earlier twice; most recent wins!
    code_buf = [
        10, 101, 102, 103, 999, 998, 997,   # older occurrence
        20, 30,
        101, 102, 103, 401, 402, 403, 404,  # most recent occurrence (must win!)
        50, 60,
        101, 102, 103,                      # current tail ending at anchor=103
    ]
    cont = find_prompt_lookup_continuation(code_buf, max_len=4, min_ngram=2, max_ngram=6)
    assert cont == (401, 402, 403, 404)

    # Inject prompt-lookup branch into a draft tree whose model proposes disjoint tokens {0, 1}.
    tree_lk = build_topk_branch_tree(
        probs,
        budget=8,
        max_depth=6,
        branch_widths=(2, 2, 1, 1),
        anchor_token=103,
        context_tokens=code_buf,
    )
    assert tree_lk.size == 8
    assert tree_lk.lookup_count >= 4
    # Verify path 103 -> 401 -> 402 -> 403 -> 404 exists with lookup+deterministic flags!
    cur = 0
    for expected_tok in (401, 402, 403, 404):
        matches = [c for c in tree_lk.children_of[cur] if tree_lk.token_ids[c] == expected_tok]
        assert len(matches) == 1, (expected_tok, tree_lk)
        child = matches[0]
        assert tree_lk.node_is_lookup[child] is True
        assert tree_lk.node_is_deterministic[child] is True
        cur = child
    # Top-1 draft token (0) is still preserved at root alongside lookup branch (401).
    root_child_toks = {tree_lk.token_ids[c] for c in tree_lk.children_of[0]}
    assert 0 in root_child_toks and 401 in root_child_toks

    # BlockProposal 3D input support.
    cands = np.array([[2, 4, 6], [1, 3, 5]], dtype=np.int64)
    trans = np.array(
        [
            [[3.0, 2.0, 0.1], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.5, 4.0, 0.2], [5.0, 0.1, 0.2], [0.1, 0.1, 0.1]],
        ],
        dtype=np.float32,
    )
    bp = BlockProposal(candidates=cands, transitions=trans, nucleus=False, vocab_size=16)
    t_bp = build_topk_branch_tree(bp, budget=5, max_depth=2, branch_widths=(2, 1), anchor_token=0)
    assert t_bp.size == 5
    # Under sender=2 (slot 0) best child is 3; under sender=4 (slot 1) best child is 1.
    c_map = {t_bp.token_ids[c]: c for c in t_bp.children_of[0]}
    assert t_bp.token_ids[t_bp.children_of[c_map[2]][0]] == 3
    assert t_bp.token_ids[t_bp.children_of[c_map[4]][0]] == 1


def test_verify_tree_greedy_and_retained_mask() -> None:
    # Tree: 0(tok=9) -> 1(tok=1) -> 3(tok=4), 0 -> 2(tok=2) -> 4(tok=5) -> 5(tok=6)
    tree = DraftTree.from_parents((9, 1, 2, 4, 5, 6), (-1, 0, 0, 1, 2, 4), budget=8, max_depth=4)
    vocab = 10

    def _one_hot_logits(targets: list[int]) -> mx.array:
        arr = np.full((len(targets), vocab), -5.0, dtype=np.float32)
        for i, t in enumerate(targets):
            arr[i, t] = 5.0
        return mx.array(arr)

    # 1) Root miss.
    acc, nodes, bonus = verify_tree_greedy(tree, _one_hot_logits([7, 4, 5, 0, 6, 8]))
    assert acc == []
    assert nodes == [0]
    assert bonus == 7
    assert retained_path_mask_u32(nodes) == 0b1

    # 2) Mid-branch switch to sibling 2, reject at node 4 (target wants 3 instead of 6).
    acc, nodes, bonus = verify_tree_greedy(tree, _one_hot_logits([2, 4, 5, 0, 3, 8]))
    assert acc == [2, 5]
    assert nodes == [0, 2, 4]
    assert bonus == 3
    assert retained_path_mask_u32(nodes) == ((1 << 0) | (1 << 2) | (1 << 4))

    # 3) Full leaf accept along sibling branch + bonus token 8.
    acc, nodes, bonus = verify_tree_greedy(tree, _one_hot_logits([2, 4, 5, 0, 6, 8]))
    assert acc == [2, 5, 6]
    assert nodes == [0, 2, 4, 5]
    assert bonus == 8
    assert retained_path_mask_u32(nodes) == 0b110101

    # 4) Non-finite logits fail closed.
    bad = np.zeros((6, vocab), dtype=np.float32)
    bad[0, 3] = np.nan
    with pytest.raises(NonFiniteLogitsError):
        verify_tree_greedy(tree, mx.array(bad))

    # 5) retained_path_mask_u32 bounds.
    with pytest.raises(ValueError, match="0, 31"):
        retained_path_mask_u32([32])
    with pytest.raises(ValueError, match="0, 31"):
        retained_path_mask_u32([-1])


def _total_variation(emp: np.ndarray, ref: np.ndarray) -> float:
    return 0.5 * float(np.sum(np.abs(emp - ref)))


def _softmax_np(logits: np.ndarray, temperature: float) -> np.ndarray:
    s = logits.astype(np.float64) / float(temperature)
    s -= np.max(s)
    ex = np.exp(s)
    return ex / np.sum(ex)


def test_verify_tree_stochastic_class_b_distribution_exactness_20k_trials() -> None:
    """Prove Class B exactness (TV < 0.015 over 20,000 trials) across 4 tree regimes."""

    vocab = 8
    trials = 20_000
    rng_np = np.random.default_rng(20261206)

    target_logits_root = np.array([1.6, 1.1, 0.8, 0.4, 0.1, -0.3, -0.7, -1.2], dtype=np.float64)
    target_logits_child = np.array([-0.4, 0.2, 1.5, 0.9, -0.1, 0.7, -0.8, 0.0], dtype=np.float64)
    p_root_exact = _softmax_np(target_logits_root, temperature=1.0)
    p_child_exact = _softmax_np(target_logits_child, temperature=1.0)

    # Deliberately mismatched base draft distribution (inverted peaks vs target!).
    q_base = np.array([0.05, 0.08, 0.28, 0.06, 0.22, 0.15, 0.10, 0.06], dtype=np.float64)
    q_base /= q_base.sum()

    # Regime A: Stochastic 3-sibling without-replacement tree (depth 2).
    counts_a_lvl1 = np.zeros(vocab, dtype=np.int64)
    counts_a_lvl2 = np.zeros(vocab, dtype=np.int64)
    lvl2_trials = 0
    logits_a = np.tile(target_logits_child[None, :], (5, 1))
    logits_a[0] = target_logits_root
    draft_probs_a = np.tile(q_base[None, :], (5, 1))
    for _ in range(trials):
        sibs = rng_np.choice(vocab, size=3, replace=False, p=q_base)
        gc = int(rng_np.choice(vocab, p=q_base))
        tree = DraftTree.from_parents(
            (0, int(sibs[0]), int(sibs[1]), int(sibs[2]), gc),
            (-1, 0, 0, 0, 1),
            node_is_deterministic=(True, False, False, False, False),
            budget=8,
            max_depth=4,
        )
        acc, _nodes, bonus = verify_tree_stochastic(
            tree, draft_probs_a, logits_a, temperature=1.0, top_p=1.0, top_k=0, rng_key=rng_np
        )
        first_emitted = acc[0] if acc else bonus
        counts_a_lvl1[first_emitted] += 1
        if acc:
            second_emitted = acc[1] if len(acc) >= 2 else bonus
            counts_a_lvl2[second_emitted] += 1
            lvl2_trials += 1

    emp_a1 = counts_a_lvl1 / float(trials)
    tv_a1 = _total_variation(emp_a1, p_root_exact)
    chi2_a1 = float(np.sum(((counts_a_lvl1 - trials * p_root_exact) ** 2) / (trials * p_root_exact)))
    assert tv_a1 < 0.015, f"stochastic lvl1 TV={tv_a1:.5f} chi2={chi2_a1:.2f} emp={emp_a1} ref={p_root_exact}"
    assert chi2_a1 < 25.0, f"stochastic lvl1 chi2={chi2_a1:.2f} (df=7)"

    assert lvl2_trials > 10_000
    emp_a2 = counts_a_lvl2 / float(lvl2_trials)
    tv_a2 = _total_variation(emp_a2, p_child_exact)
    assert tv_a2 < 0.018, f"stochastic lvl2 TV={tv_a2:.5f}"

    # Regime B: Deterministic top-3 branch tree (point-mass residual, zero argmax bias!).
    tree_det = build_topk_branch_tree(
        q_base[None, :], budget=4, max_depth=1, branch_widths=(3,), anchor_token=0
    )
    logits_b = np.tile(target_logits_root[None, :], (4, 1))
    counts_b = np.zeros(vocab, dtype=np.int64)
    for _ in range(trials):
        acc, _nodes, bonus = verify_tree_stochastic(
            tree_det, None, logits_b, temperature=1.0, top_p=1.0, top_k=0, rng_key=rng_np
        )
        counts_b[acc[0] if acc else bonus] += 1
    tv_b = _total_variation(counts_b / float(trials), p_root_exact)
    assert tv_b < 0.015, f"deterministic top-k TV={tv_b:.5f}"

    # Regime C: Mixed stochastic (2 without-replacement siblings) + deterministic lookup sibling!
    counts_c = np.zeros(vocab, dtype=np.int64)
    lookup_tok = 0  # Fixed deterministic context lookup token
    for _ in range(trials):
        s_pair = rng_np.choice(vocab, size=2, replace=False, p=q_base)
        toks = [0, int(s_pair[0]), int(s_pair[1])]
        parents = [-1, 0, 0]
        is_lk = [False, False, False]
        is_dt = [True, False, False]
        if lookup_tok not in (int(s_pair[0]), int(s_pair[1])):
            toks.append(lookup_tok)
            parents.append(0)
            is_lk.append(True)
            is_dt.append(True)
        tree_mix = DraftTree.from_parents(
            toks, parents, node_is_lookup=is_lk, node_is_deterministic=is_dt, budget=4, max_depth=2
        )
        acc, _nodes, bonus = verify_tree_stochastic(
            tree_mix,
            {0: q_base},
            logits_b[: len(toks)],
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            rng_key=rng_np,
        )
        counts_c[acc[0] if acc else bonus] += 1
    tv_c = _total_variation(counts_c / float(trials), p_root_exact)
    assert tv_c < 0.015, f"mixed stochastic+lookup TV={tv_c:.5f}"

    # Regime D: Filtered nucleus + top-k target (T=0.8, top_p=0.90, top_k=5) with MLX PRNG key check.
    temp_d, top_p_d, top_k_d = 0.8, 0.90, 5
    raw_d = _softmax_np(target_logits_root, temperature=temp_d)
    order_d = np.lexsort((np.arange(vocab), -raw_d))
    before_d = np.cumsum(raw_d[order_d]) - raw_d[order_d]
    keep_d = (before_d < top_p_d)
    keep_d[0] = True
    keep_d[top_k_d:] = False
    p_d_exact = np.zeros(vocab, dtype=np.float64)
    p_d_exact[order_d[keep_d]] = raw_d[order_d[keep_d]]
    p_d_exact /= p_d_exact.sum()

    counts_d = np.zeros(vocab, dtype=np.int64)
    for _ in range(trials):
        acc, _nodes, bonus = verify_tree_stochastic(
            tree_det, None, logits_b, temperature=temp_d, top_p=top_p_d, top_k=top_k_d, rng_key=rng_np
        )
        counts_d[acc[0] if acc else bonus] += 1
    tv_d = _total_variation(counts_d / float(trials), p_d_exact)
    assert tv_d < 0.015, f"filtered T/top_p/top_k TV={tv_d:.5f}"
    # Zero-support tokens outside nucleus/top_k are NEVER emitted.
    assert np.all(counts_d[p_d_exact == 0.0] == 0)

    # Temperature == 0 delegates to exact greedy; mx.random.key and int seeds work.
    g_acc, g_nodes, g_bonus = verify_tree_stochastic(
        tree_det, None, logits_b, temperature=0.0, top_p=0.95, top_k=5, rng_key=mx.random.key(42)
    )
    assert (g_acc, g_nodes, g_bonus) == verify_tree_greedy(tree_det, logits_b)
    r_mx = verify_tree_stochastic(
        tree_det, None, logits_b, temperature=1.0, top_p=0.95, top_k=5, rng_key=mx.random.key(42)
    )
    r_int = verify_tree_stochastic(
        tree_det, None, logits_b, temperature=1.0, top_p=0.95, top_k=5, rng_key=42
    )
    assert r_mx == r_int


# ---------------------------------------------------------------------------
# 3. Width sweep, adaptive EMA selector, and end-to-end serve_loop controls
# ---------------------------------------------------------------------------


def test_width_sweep_and_adaptive_ema_selector(monkeypatch) -> None:
    assert SUPPORTED_SWEEP_WIDTHS == (4, 6, 8, 12, 16)
    monkeypatch.delenv(ENV_DRAFT_WIDTH, raising=False)
    monkeypatch.delenv(ENV_ADAPTIVE_WIDTH, raising=False)
    monkeypatch.delenv(ENV_DEPTH_CANDIDATES, raising=False)

    assert raw_explicit_draft_width() is None
    assert resolve_explicit_draft_width(16) is None
    assert adaptive_width_enabled() is False

    # Explicit MTPLX_BLOCK_DRAFT_WIDTH overrides pinned MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES="4".
    monkeypatch.setenv(ENV_DEPTH_CANDIDATES, "4")
    for w in (4, 6, 8, 12, 16):
        monkeypatch.setenv(ENV_DRAFT_WIDTH, str(w))
        assert raw_explicit_draft_width() == w
        assert resolve_explicit_draft_width(16) == w
        assert default_depth_candidates(16, fused_round=True) == (w,)
        # Clamps cleanly when drafter block_size < requested width.
        assert resolve_explicit_draft_width(8) == min(w, 8)
    monkeypatch.setenv(ENV_DRAFT_WIDTH, "7")
    with pytest.raises(ValueError, match="unsupported"):
        raw_explicit_draft_width()
    monkeypatch.delenv(ENV_DRAFT_WIDTH, raising=False)

    # Adaptive width sweep overrides pinned "4" when opted in.
    monkeypatch.setenv(ENV_ADAPTIVE_WIDTH, "1")
    assert adaptive_width_enabled() is True
    assert default_depth_candidates(16, fused_round=True) == (4, 6, 8, 12, 16)
    assert default_depth_candidates(8, fused_round=True) == (4, 6, 8)
    monkeypatch.delenv(ENV_ADAPTIVE_WIDTH, raising=False)
    assert default_depth_candidates(16, fused_round=True) == (4,)

    # Single-candidate pinned CausalDepthController skips dead extra greedy probe row!
    shared = SharedDepthStats(greedy=True)
    ctrl_pinned = CausalDepthController(shared, block_size=16, candidates=(4,), greedy=True)
    assert ctrl_pinned.propose_width_for(4) == 4
    ctrl_multi = CausalDepthController(shared, block_size=16, candidates=(4, 8), greedy=True)
    assert ctrl_multi.propose_width_for(4) == 5

    # AcceptanceEmaWidthSelector promotes on high acceptance and drops back to 4 on low acceptance.
    sel = AcceptanceEmaWidthSelector(block_size=16, base_m4_ms=10.0, per_row_ms=0.8)
    for _ in range(15):
        sel.observe(verify_width=4, accepted=3, round_ms=10.0)
    assert sel.choose_width(remaining_tokens=200) >= 8
    for _ in range(25):
        sel.observe(verify_width=8, accepted=0, round_ms=13.2)
    assert sel.choose_width(remaining_tokens=200) == 4
    assert sel.choose_width(remaining_tokens=3) == 4


class _TinyReplayTextModel:
    """Deterministic tiny repeating-pattern synthetic target model for fast E2E tests."""

    def __init__(self, hidden_size: int = 128, vocab_size: int = VOCAB) -> None:
        self.args = SimpleNamespace(
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            hc_count=4,
            tie_word_embeddings=False,
        )
        mx.random.seed(901)
        emb_w = (mx.random.normal((vocab_size, hidden_size)) * 0.1).astype(mx.bfloat16)
        head_w = (mx.random.normal((vocab_size, hidden_size)) * 0.1).astype(mx.bfloat16)
        mx.eval(emb_w, head_w)
        self.model = SimpleNamespace(
            embed_tokens=SimpleNamespace(weight=emb_w, __call__=lambda ids: emb_w[ids]),
            layers=[SimpleNamespace(is_linear=False), SimpleNamespace(is_linear=False)],
            norm=SimpleNamespace(weight=mx.ones((hidden_size,), dtype=mx.bfloat16)),
            commit_verified_window=lambda *_args, **_kwargs: True,
        )
        self._head_w = head_w
        self.lm_head = SimpleNamespace(weight=head_w, __call__=lambda x: x @ head_w.T)
        # Cyclic period-6 token transition so prompt-lookup matches strongly!
        self._next_map = {t: ((t - 10 + 1) % 6) + 10 for t in range(10, 16)}

    def make_cache(self):
        return []

    def __call__(self, input_ids, *, cache=None, taps=None, emit_logits=True, logits_keep=None):
        ids_np = np.asarray(input_ids, dtype=np.int64)
        bsz, seq = ids_np.shape
        hidden = int(self.args.hidden_size)
        if taps is not None:
            for k in list(taps):
                if isinstance(k, int):
                    taps[k] = self.model.embed_tokens.weight[input_ids]
        if not emit_logits:
            return None
        out = np.full((bsz, seq, int(self.args.vocab_size)), -4.0, dtype=np.float32)
        for s in range(seq):
            tok = int(ids_np[0, s])
            nxt = self._next_map.get(tok, 10)
            out[0, s, nxt] = 4.0
            out[0, s, ((nxt - 10 + 1) % 6) + 10] = 1.5
        if logits_keep is not None and int(logits_keep) < seq:
            out = out[:, -int(logits_keep) :, :]
        return mx.array(out, dtype=mx.float32)


def test_e2e_serve_loop_width_quant_h32_and_tree_lookup_telemetry(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(ENV_DRAFT_WIDTH, raising=False)
    monkeypatch.delenv(ENV_ADAPTIVE_WIDTH, raising=False)
    monkeypatch.delenv(ENV_TREE_ENABLED, raising=False)
    monkeypatch.delenv(ENV_TREE_BUDGET, raising=False)
    monkeypatch.delenv(QUANT_BITS_ENV, raising=False)
    monkeypatch.delenv(QUANT_GROUP_SIZE_ENV, raising=False)
    monkeypatch.delenv(QUANT_H32_ENV, raising=False)
    assert tree_mode_enabled() is False
    assert resolve_tree_budget() == 8

    # Save BF16 drafter checkpoint with block_size=8.
    ckpt = tmp_path / "drafter_b8"
    save_block_drafter(
        _make_drafter("pairwise", seed=61, hidden_size=128, intermediate_size=256, block_size=8),
        ckpt,
    )
    text_model = _TinyReplayTextModel(hidden_size=128, vocab_size=VOCAB)
    # Give _TinyReplayTextModel callable embed_tokens & lm_head modules.
    embed_mod = nn.Embedding(VOCAB, 128)
    lm_mod = nn.Linear(128, VOCAB, bias=False)
    mx.eval(embed_mod.parameters(), lm_mod.parameters())
    text_model.model.embed_tokens = embed_mod
    text_model.lm_head = lm_mod
    rt = SimpleNamespace(model=text_model, tokenizer=None)

    # Cache isolation across bits, group_size, and H32.
    dr_q4 = load_or_cached_block_drafter(rt, ckpt)
    assert dr_q4.quantization_info["bits"] == 4
    monkeypatch.setenv(QUANT_BITS_ENV, "2")
    monkeypatch.setenv(QUANT_H32_ENV, "1")
    monkeypatch.setenv(QUANT_GROUP_SIZE_ENV, "64")
    dr_q2_h32 = load_or_cached_block_drafter(rt, ckpt)
    assert dr_q2_h32 is not dr_q4
    assert dr_q2_h32.quantization_info["bits"] == 2
    assert dr_q2_h32.quantization_info["hadamard_h32"] is True

    # Repetitive cyclic prompt: [10, 11, 12, 13, 14, 15, 10, 11, 12, 13, 14, 15, 10, 11, 12]
    prompt = [10, 11, 12, 13, 14, 15] * 2 + [10, 11, 12]
    # Exact greedy reference: after 12 comes 13, 14, 15, 10, 11, 12, ...
    expected_greedy = [((12 + 1 + i - 10) % 6) + 10 for i in range(18)]
    greedy_sampler = Sampler(temperature=0.0, top_p=1.0, top_k=0)

    # 1) Explicit width M=6 with 2-bit H32 drafter -> exact greedy AR parity + telemetry!
    monkeypatch.setenv(ENV_DRAFT_WIDTH, "6")
    res_w6 = generate_block_draft(
        rt,
        prompt,
        drafter_rt=dr_q2_h32,
        sampler=greedy_sampler,
        max_tokens=18,
        compiled_verify=False,
        native_verify=False,
    )
    assert res_w6.tokens == expected_greedy
    assert res_w6.draft_bits == 2
    assert res_w6.extra["draft_bits"] == 2
    assert res_w6.extra["draft_hadamard_h32"] is True
    assert res_w6.draft_width == 6
    assert res_w6.extra["draft_width"] == 6
    assert res_w6.extra["verify_width_counts"] == {6: res_w6.rounds}
    assert res_w6.tree_active is False
    assert "avg_accept_len" in res_w6.extra
    assert "draft_ms_per_round" in res_w6.extra
    assert "verify_ms_per_round" in res_w6.extra

    # 2) Adaptive width mode (MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH=1).
    monkeypatch.delenv(ENV_DRAFT_WIDTH, raising=False)
    monkeypatch.setenv(ENV_ADAPTIVE_WIDTH, "1")
    res_ad = generate_block_draft(
        rt,
        prompt,
        drafter_rt=dr_q2_h32,
        sampler=greedy_sampler,
        max_tokens=18,
        compiled_verify=False,
        native_verify=False,
    )
    assert res_ad.tokens == expected_greedy
    assert res_ad.extra["adaptive_width_active"] is True
    monkeypatch.delenv(ENV_ADAPTIVE_WIDTH, raising=False)

    # 3) Opt-in tree/lookup mode (MTPLX_BLOCK_DRAFT_TREE=1, budget=6) on repetitive prompt!
    monkeypatch.setenv(ENV_TREE_ENABLED, "1")
    monkeypatch.setenv(ENV_TREE_BUDGET, "6")
    res_tree = generate_block_draft(
        rt,
        prompt,
        drafter_rt=dr_q2_h32,
        sampler=greedy_sampler,
        max_tokens=18,
        compiled_verify=False,
        native_verify=False,
    )
    assert res_tree.tokens == expected_greedy
    assert res_tree.tree_active is True
    assert res_tree.extra["tree_active"] is True
    assert res_tree.extra["tree_budget"] == 6
    assert res_tree.extra["tree_lookup_hits"] >= 1
    assert res_tree.extra["tree_lookup_accepted"] >= 10
    assert res_tree.extra["tree_skipped_propose_rounds"] >= 1
    assert res_tree.extra["tree_last_retained_mask_u32"] is not None
    assert (res_tree.extra["tree_last_retained_mask_u32"] & 1) == 1
    # Lookup matches every cyclic token -> 5 drafts accepted per round -> <= 3 rounds for 18 tokens!
    assert res_tree.rounds <= 4

    # 4) Sampled (T=1.0, top_p=0.95, top_k=8) tree/lookup mode executes cleanly with Class B verifier!
    sampled_sampler = Sampler(temperature=1.0, top_p=0.95, top_k=8)
    res_tree_s = generate_block_draft(
        rt,
        prompt,
        drafter_rt=dr_q2_h32,
        sampler=sampled_sampler,
        max_tokens=16,
        seed=1234,
        compiled_verify=False,
        native_verify=False,
    )
    assert len(res_tree_s.tokens) == 16
    assert res_tree_s.tree_active is True
    assert res_tree_s.extra["tree_rounds"] == res_tree_s.rounds
    assert all(0 <= t < VOCAB for t in res_tree_s.tokens)
