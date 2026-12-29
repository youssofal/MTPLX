"""Production tests for MTPLX clean-room block drafter serving lane.

Covers:
1. Q4/Q8 backbone quantization (memory reduction, selective precision preservation,
   logit fidelity, pre-quantized checkpoint round-trip, env override).
2. Static circular ring ``FastBlockDrafterRuntime`` parity vs eager ``BlockDrafter``
   for both ``is_causal=True`` (widened hybrid geometry) and ``is_causal=False``
   (dense hybrid geometry), wraparound past ``window``, unbounded bucket growth,
   compact head support, and single-CB native ``ReplaySite("block_draft.propose")``.
3. Auto-discovery (``resolve_block_drafter_path``) and fail-closed cached loading
   (``load_or_cached_block_drafter``).
4. End-to-end ``generate_block_draft`` on both synthetic dense hybrid (``hc_count=1``)
   and synthetic widened Qwen4 (``hc_count=4``): 100% token-for-token greedy parity
   vs AR, Class-B sampled rejection, stop tokens, ``max_tokens=1``, streaming
   callback, compiled + native ``ReplaySite("block_draft.verify")``.
5. Law 1 multimodal ``vision_splice`` + ``rope_delta`` parity vs multimodal AR on
   both model families.
6. Law 2 zero ``mtplx.smode`` import in lossless mode AND S-Mode session wiring
   when ``smode_session`` is active.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from mtplx.attention_context import vision_rope
from mtplx.attention_split import configure_split_full_attention
from mtplx.block_draft import (
    BLOCK_DRAFTER_ENV,
    PROPOSE_SITE,
    QUANT_BITS_ENV,
    VERIFY_SITE,
    BlockDraftGenerationResult,
    BlockDrafter,
    DrafterSpecError,
    FastBlockDrafterRuntime,
    Sampler,
    TargetHead,
    drafter_parameter_bytes,
    drafter_quantization_info,
    generate_block_draft,
    load_block_drafter,
    load_or_cached_block_drafter,
    quantize_block_drafter,
    resolve_block_drafter_path,
    save_block_drafter,
    spec_from_config,
)
from mtplx.dense_mrope import configure_dense_mrope, dense_mrope_scope
from mtplx.engine import runtime as _engine_runtime
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from mtplx.sampling import SamplerConfig
from mtplx.vision.mrope import build_mrope_positions
from mtplx.vision.splice import VisionSplice, spliced_chunk_embeddings

from tests import dense_mrope_synth as synth

VOCAB = 128
MASK = 127


def _make_config(
    head: str,
    *,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 32,
    num_layers: int = 2,
    num_target_layers: int | None = 4,
    tap_layers: list[int] | None = None,
    block_size: int = 4,
    window: int | None = 6,
    is_causal: bool | None = None,
    candidates: int = 4,
    vocab_size: int = VOCAB,
) -> dict:
    draft: dict = {
        "block_size": int(block_size),
        "mask_token_id": MASK,
        "target_layer_ids": list(tap_layers if tap_layers is not None else [0, 2]),
    }
    layer_kind = "sliding_attention" if window is not None else "full_attention"
    cfg: dict = {
        "model_type": "mtplx_block_drafter",
        "hidden_size": int(hidden_size),
        "intermediate_size": int(intermediate_size),
        "num_attention_heads": int(num_heads),
        "num_key_value_heads": int(num_kv_heads),
        "head_dim": int(head_dim),
        "vocab_size": int(vocab_size),
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "num_hidden_layers": int(num_layers),
        "num_target_layers": num_target_layers,
        "layer_types": [layer_kind] * int(num_layers),
        "block_drafting": draft,
    }
    if window is not None:
        cfg["sliding_window"] = int(window)
    if is_causal is not None:
        cfg["is_causal"] = bool(is_causal)

    if head == "pairwise":
        if is_causal is None:
            cfg["is_causal"] = False
        draft.update(
            selector_top_k=int(candidates),
            selector_rank=8,
            conv_kernel_size=2,
            conv_group_size=16,
        )
    elif head == "code_bridge":
        if is_causal is None:
            cfg["is_causal"] = True
        draft.update(
            selected_prefix_code_bridge={"code_size": 16, "rank": 8, "eps": 1e-6},
            selected_prefix_feature_writes=True,
            selected_prefix_feature_write_mode="independent",
            selected_prefix_terminal=False,
            selected_prefix_decode_mode="serial",
            selected_prefix_feature_layers=list(range(1, int(num_layers) + 1)),
            selected_prefix_last_write_refine={
                "kind": "exact_sender",
                "version": 1,
                "head_topk": int(candidates),
            },
        )
        cfg["code_bridge_second_pass"] = {
            "mode": "serial_table",
            "first_exact": int(num_layers) - 1,
            "head_topk": int(candidates),
        }
    return cfg


def _make_drafter(
    head: str,
    *,
    seed: int = 11,
    dtype: mx.Dtype = mx.float32,
    **kwargs,
) -> BlockDrafter:
    mx.random.seed(seed)
    drafter = BlockDrafter(spec_from_config(_make_config(head, **kwargs)))
    params = [
        (name, (mx.random.normal(val.shape) * 0.15).astype(dtype))
        for name, val in tree_flatten(drafter.parameters())
    ]
    drafter.update(tree_unflatten(params))
    mx.eval(drafter.parameters())
    return drafter


class _SyntheticTargetHead:
    """Minimal target head matching ``TargetHead`` for standalone drafter tests."""

    def __init__(self, width: int = 128, vocab: int = VOCAB, seed: int = 23, dtype=mx.float32):
        mx.random.seed(seed)
        self.table = (mx.random.normal((vocab, width)) * 0.35).astype(dtype)
        mx.eval(self.table)

    def embed(self, ids: mx.array) -> mx.array:
        return self.table[ids]

    def logits(self, rows: mx.array) -> mx.array:
        return rows.astype(mx.float32) @ self.table.astype(mx.float32).T

    def rows(self, ids: mx.array) -> mx.array:
        return self.table[ids].astype(mx.float32)

    def pinned_arrays(self) -> list[mx.array]:
        return [self.table]


def _canonicalize_proposal(proposal) -> tuple[np.ndarray, np.ndarray]:
    """Sort candidates ascending per row and permute transitions consistently."""

    cands = np.asarray(proposal.candidates, dtype=np.int64)
    trans = np.asarray(proposal.transitions, dtype=np.float32)
    rows, width = cands.shape
    orders = [np.argsort(cands[r]) for r in range(rows)]
    sorted_cands = np.stack([cands[r, orders[r]] for r in range(rows)], axis=0)
    sorted_trans = np.empty_like(trans)
    for r in range(rows):
        col_ord = orders[r]
        if r == 0:
            # Row 0's sender is always the anchor, identical across sender indices.
            sorted_trans[r] = trans[r][:, col_ord]
        else:
            row_ord = orders[r - 1]
            sorted_trans[r] = trans[r][row_ord][:, col_ord]
    return sorted_cands, sorted_trans


def _build_dense_runtime(tmp_path: Path, *, seed: int = 7, with_mrope: bool = False) -> MTPLXRuntime:
    model = synth.model_with_draft_head(tmp_path, seed=seed, tie=False)
    configure_split_full_attention(model)
    if with_mrope:
        configure_dense_mrope(model, synth.pack_config())
    return MTPLXRuntime(
        model=model,
        tokenizer=None,
        model_path=tmp_path,
        mtp_enabled=True,
        contract=MTPContract(),
    )


def _build_widened_qwen4_runtime(
    tmp_path: Path,
    *,
    seed: int = 19,
    hc_count: int = 4,
    dtype: mx.Dtype = mx.float32,
) -> SimpleNamespace:
    import mtplx.models.qwen4_exp as qwen4_exp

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
            ple_embed_dim=64,
            tie_word_embeddings=False,
            partial_rotary_factor=1.0,
            mrope_section=[3, 3, 2],
        )
    )
    if dtype != mx.float32:
        params = [
            (k, v.astype(dtype) if mx.issubdtype(v.dtype, mx.floating) else v)
            for k, v in tree_flatten(model.parameters())
        ]
        model.update(tree_unflatten(params))
    mx.eval(model.parameters())
    return SimpleNamespace(
        model=model,
        tokenizer=None,
        model_path=tmp_path,
        make_cache=model.make_cache,
    )


def _build_packed_qwen4_runtime(tmp_path: Path, **changes: Any) -> SimpleNamespace:
    """A tiny widened Qwen4 with an n-gram layer whose recurrent layers are packed as in the released packs, so that
    a check commits the rows of the check before it. ``changes`` to its arguments."""

    import mtplx.models.qwen4_exp as qwen4_exp

    mx.random.seed(507)
    args = qwen4_exp.TextArgs(**{**dict(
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
        tie_word_embeddings=False,
        partial_rotary_factor=1.0,
        mrope_section=[6, 5, 5],
    ), **changes})
    model = qwen4_exp.TextModel(args)
    params = [
        (k, v.astype(mx.bfloat16) if mx.issubdtype(v.dtype, mx.floating) else v)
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

    return SimpleNamespace(model=model, tokenizer=None, model_path=tmp_path, make_cache=model.make_cache)


def _greedy_ar_reference(
    text_model,
    prompt_ids: list[int],
    max_tokens: int,
    *,
    vision_splice: VisionSplice | None = None,
    stop_ids: frozenset[int] = frozenset(),
) -> list[int]:
    """Reference single-token autoregressive greedy decode (supports vision_splice)."""

    cache = text_model.make_cache()
    inner = text_model.model
    scope = contextlib.nullcontext()
    if vision_splice is not None:
        if vision_splice.dense_mrope is not None:
            scope = dense_mrope_scope(vision_splice.dense_mrope)
        elif vision_splice.mrope_table is not None or vision_splice.mrope_delta != 0:
            scope = vision_rope(vision_splice.mrope_table, int(vision_splice.mrope_delta))

    # Reset a fresh cursor copy so the caller's splice is untouched.
    splice_copy = None
    if vision_splice is not None:
        splice_copy = VisionSplice(
            image_pad_token_id=vision_splice.image_pad_token_id,
            embeddings=vision_splice.embeddings,
            cursor=0,
            image_grids=vision_splice.image_grids,
            mrope_table=vision_splice.mrope_table,
            mrope_delta=vision_splice.mrope_delta,
            dense_mrope=vision_splice.dense_mrope,
        )

    out: list[int] = []
    with scope:
        p_arr = mx.array([prompt_ids], dtype=mx.int32)
        emb = (
            spliced_chunk_embeddings(inner.embed_tokens, p_arr, splice_copy)
            if splice_copy is not None
            else None
        )
        logits = text_model(p_arr, cache=cache, input_embeddings=emb)
        tok = int(mx.argmax(logits[0, -1]).item())
        for _ in range(max_tokens):
            out.append(tok)
            if tok in stop_ids or len(out) >= max_tokens:
                break
            logits = text_model(mx.array([[tok]], dtype=mx.int32), cache=cache)
            tok = int(mx.argmax(logits[0, -1]).item())
    return out


# ---------------------------------------------------------------------------
# 1. Q4 / Q8 quantization tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("head", ["pairwise", "code_bridge"])
@pytest.mark.parametrize("bits", [4, 8])
def test_quantize_block_drafter_reduces_memory_preserves_non_backbone_and_fidelity(head, bits):
    bf16 = _make_drafter(head, seed=31, dtype=mx.bfloat16, hidden_size=128, intermediate_size=256)
    quant = _make_drafter(head, seed=31, dtype=mx.bfloat16, hidden_size=128, intermediate_size=256)

    before_bytes = drafter_parameter_bytes(bf16)
    quantize_block_drafter(quant, bits=bits, group_size=64, quantize_selector=False)
    after_bytes = drafter_parameter_bytes(quant)

    info = drafter_quantization_info(quant)
    assert info is not None
    assert info["bits"] == bits
    assert info["group_size"] == 64
    assert info["quantized_modules"] == 1 + 2 * (4 + 3)  # fc + 2 layers * (4 attn + 3 mlp)

    # Backbone weights shrink dramatically in Q4 and Q8.
    assert after_bytes < before_bytes
    if bits == 4:
        assert after_bytes < before_bytes * 0.65

    # Non-backbone modules stay in high precision.
    assert isinstance(quant.fc, nn.QuantizedLinear)
    for layer in quant.layers:
        assert isinstance(layer.self_attn.q_proj, nn.QuantizedLinear)
        assert isinstance(layer.mlp.down_proj, nn.QuantizedLinear)
        assert isinstance(layer.input_layernorm, nn.RMSNorm)
        if head == "pairwise":
            assert isinstance(layer.attention_conv.dynamic, nn.Linear)
            assert not isinstance(layer.attention_conv.dynamic, nn.QuantizedLinear)
            assert isinstance(layer.mlp_conv.dynamic, nn.Linear)
            assert not isinstance(layer.mlp_conv.dynamic, nn.QuantizedLinear)
    if head == "pairwise":
        assert isinstance(quant.selector.row_projection, nn.Linear)
        assert not isinstance(quant.selector.row_projection, nn.QuantizedLinear)
    elif head == "code_bridge":
        assert not isinstance(quant.bridge.gate, nn.QuantizedLinear)
        assert not isinstance(quant.bridge.sender_gate, nn.QuantizedLinear)
        assert not isinstance(quant.bridge.value, nn.QuantizedLinear)

    # Logit / transition fidelity vs BF16 reference.
    mx.random.seed(99)
    taps = mx.random.normal((5, 256)).astype(mx.bfloat16) * 0.5
    head_obj = _SyntheticTargetHead(width=128, dtype=mx.bfloat16)
    ring_ref = bf16.new_ring()
    ring_q = quant.new_ring()
    bf16.observe(ring_ref, taps, position=0)
    quant.observe(ring_q, taps, position=0)

    # Compare raw proposal logits before top-k argpartition (stable metric for quantization).
    prop_ref = bf16.propose(ring_ref, anchor=7, target=head_obj, candidates=VOCAB)
    prop_q = quant.propose(ring_q, anchor=7, target=head_obj, candidates=VOCAB)
    assert np.isfinite(prop_q.transitions).all()
    if head == "pairwise":
        # Cosine similarity on transition score vectors for shared candidates.
        _, t_ref = _canonicalize_proposal(prop_ref)
        _, t_q = _canonicalize_proposal(prop_q)
        v_ref = t_ref.reshape(-1)
        v_q = t_q.reshape(-1)
        cos = float(np.dot(v_ref, v_q) / (np.linalg.norm(v_ref) * np.linalg.norm(v_q) + 1e-12))
        assert cos > (0.95 if bits == 8 else 0.85)


def test_quantize_selector_option_and_prequantized_checkpoint_roundtrip(tmp_path, monkeypatch):
    drafter = _make_drafter("pairwise", seed=41, dtype=mx.bfloat16, hidden_size=128, intermediate_size=256)
    quantize_block_drafter(drafter, bits=4, group_size=64, quantize_selector=True)
    assert isinstance(drafter.selector.row_projection, nn.QuantizedLinear)

    # Save pre-quantized checkpoint and verify reload reproduces bit-identical output.
    ckpt_dir = tmp_path / "q4_ckpt"
    save_block_drafter(drafter, ckpt_dir)
    raw_cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    assert raw_cfg["quantization"]["bits"] == 4
    assert raw_cfg["quantization"]["group_size"] == 64

    reloaded = load_block_drafter(ckpt_dir)
    assert isinstance(reloaded.fc, nn.QuantizedLinear)
    assert isinstance(reloaded.selector.row_projection, nn.QuantizedLinear)

    head_obj = _SyntheticTargetHead(width=128, dtype=mx.bfloat16)
    mx.random.seed(7)
    taps = mx.random.normal((4, 256)).astype(mx.bfloat16)
    r1, r2 = drafter.new_ring(), reloaded.new_ring()
    drafter.observe(r1, taps, position=0)
    reloaded.observe(r2, taps, position=0)
    p1 = drafter.propose(r1, anchor=3, target=head_obj)
    p2 = reloaded.propose(r2, anchor=3, target=head_obj)
    assert np.array_equal(p1.candidates, p2.candidates)
    assert np.array_equal(p1.transitions, p2.transitions)

    # Unquantized checkpoint + MTPLX_BLOCK_DRAFTER_BITS env override vs default.
    bf16_dir = tmp_path / "bf16_ckpt"
    save_block_drafter(
        _make_drafter("pairwise", seed=42, dtype=mx.bfloat16, hidden_size=128, intermediate_size=256),
        bf16_dir,
    )
    monkeypatch.delenv(QUANT_BITS_ENV, raising=False)
    assert drafter_quantization_info(load_block_drafter(bf16_dir)) is None
    assert drafter_quantization_info(load_block_drafter(bf16_dir, quant_bits=4))["bits"] == 4
    assert drafter_quantization_info(load_block_drafter(bf16_dir, quant_bits=0)) is None
    assert drafter_quantization_info(load_block_drafter(bf16_dir, quant_bits=16)) is None

    monkeypatch.setenv(QUANT_BITS_ENV, "8")
    assert drafter_quantization_info(load_block_drafter(bf16_dir))["bits"] == 8
    monkeypatch.setenv(QUANT_BITS_ENV, "16")
    assert drafter_quantization_info(load_block_drafter(bf16_dir)) is None


# ---------------------------------------------------------------------------
# 2. Circular ring FastBlockDrafterRuntime parity + ReplaySite("block_draft.propose")
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("head", "is_causal"),
    [
        ("pairwise", True),  # Qwen4-35B geometry
        ("pairwise", False),  # Qwen3.8-27B geometry
        ("code_bridge", True),
        ("independent", False),
    ],
)
def test_circular_ring_fast_runtime_parity_across_sliding_window_wraparound(head, is_causal):
    dtype = mx.bfloat16 if head == "code_bridge" else mx.float32
    drafter = _make_drafter(
        head,
        seed=51 + int(is_causal),
        dtype=dtype,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        block_size=4,
        window=6,
        is_causal=is_causal,
        candidates=6,
    )
    head_obj = _SyntheticTargetHead(width=64, dtype=dtype, seed=71)
    fast_rt = FastBlockDrafterRuntime(drafter, head_obj, native_enabled=False)

    ref_ring = drafter.new_ring()
    fast_ring = fast_rt.new_ring()
    assert fast_ring.bounded is True
    assert fast_ring.capacity == 6
    allocs_before = fast_ring.allocations

    # Observe chunks totaling 16 positions (> 2.5x sliding window wraparound).
    mx.random.seed(101)
    pos = 0
    for step_idx, chunk_len in enumerate([3, 2, 1, 4, 2, 3, 1]):
        taps = (mx.random.normal((chunk_len, 128)) * 0.3).astype(dtype)
        drafter.observe(ref_ring, taps, position=pos)
        fast_rt.observe(fast_ring, taps, position=pos, sync=True)
        pos += chunk_len

        assert fast_ring.start == ref_ring.start
        assert fast_ring.end == ref_ring.end
        assert fast_ring.allocations == allocs_before  # zero reallocations!

        anchor = (step_idx * 7 + 5) % VOCAB
        p_ref = drafter.propose(ref_ring, anchor=anchor, target=head_obj, candidates=6)
        p_fast = fast_rt.propose(fast_ring, anchor=anchor, candidates=6)

        c_ref, t_ref = _canonicalize_proposal(p_ref)
        c_fast, t_fast = _canonicalize_proposal(p_fast)
        # Fused Metal ring attention accumulates softmax in exact FP32 (~1e-7 vs FP64)
        # whereas eager MLX SDPA uses 16-bit tensor-core rounding (~2e-3 in FP32 on M5).
        if dtype == mx.bfloat16:
            for row_idx in range(c_ref.shape[0]):
                common = set(c_ref[row_idx].tolist()) & set(c_fast[row_idx].tolist())
                assert len(common) >= c_ref.shape[1] - 1, f"step {step_idx} row {row_idx} candidate drift"
                for tok in common:
                    i_ref = int(np.where(c_ref[row_idx] == tok)[0][0])
                    i_fast = int(np.where(c_fast[row_idx] == tok)[0][0])
                    np.testing.assert_allclose(
                        t_fast[row_idx, 0, i_fast], t_ref[row_idx, 0, i_ref], rtol=8e-2, atol=8e-2
                    )
        else:
            assert np.array_equal(c_ref, c_fast), f"candidate mismatch at step {step_idx}"
            np.testing.assert_allclose(t_fast, t_ref, rtol=3e-3, atol=3e-3)

    assert fast_rt.propose_compiled == 7
    assert fast_rt.observe_compiled > 0


def test_unbounded_ring_grows_in_power_of_two_buckets_with_exact_parity():
    drafter = _make_drafter(
        "pairwise",
        seed=63,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        block_size=4,
        window=None,
        is_causal=False,
        candidates=4,
    )
    head_obj = _SyntheticTargetHead(width=64, seed=64)
    fast_rt = FastBlockDrafterRuntime(drafter, head_obj, native_enabled=False)

    ref_ring = drafter.new_ring()
    fast_ring = fast_rt.new_ring(initial_capacity=256)
    assert fast_ring.bounded is False
    assert fast_ring.capacity == 256

    mx.random.seed(65)
    taps1 = mx.random.normal((260, 128)) * 0.1
    drafter.observe(ref_ring, taps1, position=0)
    fast_rt.observe(fast_ring, taps1, position=0, sync=True)
    assert fast_ring.capacity == 512  # power-of-2 growth
    assert fast_ring.start == 0 and fast_ring.end == 260

    taps2 = mx.random.normal((3, 128)) * 0.1
    drafter.observe(ref_ring, taps2, position=260)
    fast_rt.observe(fast_ring, taps2, position=260, sync=True)

    c_ref, t_ref = _canonicalize_proposal(drafter.propose(ref_ring, anchor=9, target=head_obj))
    c_fast, t_fast = _canonicalize_proposal(fast_rt.propose(fast_ring, anchor=9))
    assert np.array_equal(c_ref, c_fast)
    np.testing.assert_allclose(t_fast, t_ref, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(
    not _engine_runtime.available(),
    reason="MTPLX native C++ engine module unavailable in this environment",
)
@pytest.mark.parametrize(
    ("head", "is_causal"),
    [
        ("pairwise", True),
        ("pairwise", False),
        ("code_bridge", True),
    ],
)
def test_native_replay_site_block_draft_propose_single_cb_and_parity(head, is_causal):
    drafter = _make_drafter(
        head,
        seed=81 + int(is_causal) + (10 if head == "code_bridge" else 0),
        dtype=mx.bfloat16,
        hidden_size=128,
        intermediate_size=256,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        block_size=8,
        window=16,
        is_causal=is_causal,
        candidates=6,
    )
    quantize_block_drafter(drafter, bits=4, group_size=64)
    head_obj = _SyntheticTargetHead(width=128, dtype=mx.bfloat16, seed=85)
    fast_rt = FastBlockDrafterRuntime(drafter, head_obj, native_enabled=True)
    comp_rt = FastBlockDrafterRuntime(drafter, head_obj, native_enabled=False)
    assert fast_rt.site is not None
    assert fast_rt.site.name == PROPOSE_SITE

    ref_ring = drafter.new_ring()
    fast_ring = fast_rt.new_ring()
    comp_ring = comp_rt.new_ring()
    mx.random.seed(88)

    # Seed prompt tail then run enough steps past wraparound so ReplaySite settles and replays natively.
    init_taps = (mx.random.normal((10, 256)) * 0.25).astype(mx.bfloat16)
    drafter.observe(ref_ring, init_taps, position=0)
    fast_rt.observe(fast_ring, init_taps, position=0, sync=True)
    comp_rt.observe(comp_ring, init_taps, position=0, sync=True)
    pos = 10

    for step in range(14):
        anchor = (step * 11 + 3) % VOCAB
        p_ref = drafter.propose(ref_ring, anchor=anchor, target=head_obj)
        p_comp = comp_rt.propose(comp_ring, anchor=anchor, quiet=False)
        p_fast = fast_rt.propose(fast_ring, anchor=anchor, quiet=False)

        # Native single-CB replay must be bit-identical to compiled FastBlockDrafterRuntime.
        c_comp, t_comp = _canonicalize_proposal(p_comp)
        c_fast, t_fast = _canonicalize_proposal(p_fast)
        assert np.array_equal(c_comp, c_fast), f"step {step} native vs compiled candidate mismatch"
        assert np.array_equal(t_comp, t_fast), f"step {step} native vs compiled transition mismatch"

        # Against eager MLX SDPA (which uses 16-bit tensor-core rounding on M5),
        # shared top-K candidates agree closely in BF16.
        c_ref, t_ref = _canonicalize_proposal(p_ref)
        for row_idx in range(c_ref.shape[0]):
            common = set(c_ref[row_idx].tolist()) & set(c_fast[row_idx].tolist())
            assert len(common) >= c_ref.shape[1] - 1, f"step {step} row {row_idx} candidate drift"
            for tok in common:
                i_ref = int(np.where(c_ref[row_idx] == tok)[0][0])
                i_fast = int(np.where(c_fast[row_idx] == tok)[0][0])
                np.testing.assert_allclose(
                    t_fast[row_idx, 0, i_fast],
                    t_ref[row_idx, 0, i_ref],
                    rtol=8e-2 if head == "code_bridge" else 3e-2,
                    atol=8e-2 if head == "code_bridge" else 3e-2,
                )

        step_taps = (mx.random.normal((2, 256)) * 0.25).astype(mx.bfloat16)
        drafter.observe(ref_ring, step_taps, position=pos)
        fast_rt.observe(fast_ring, step_taps, position=pos, sync=False)
        comp_rt.observe(comp_ring, step_taps, position=pos, sync=False)
        pos += 2

    tel = fast_rt.telemetry()
    assert tel["propose_native"] > 0
    assert tel["propose_ms_total"] > 0.0
    rep = tel["site_report"]
    assert rep is not None
    assert rep["native"] > 0
    assert rep["programs_live"] >= 1
    assert rep["programs_refused"] == {}
    assert rep["command_buffers_per_run"] == 1.0


def test_fast_runtime_optional_compact_head():
    drafter = _make_drafter(
        "pairwise",
        seed=91,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        block_size=4,
        window=8,
        candidates=4,
    )
    head_obj = _SyntheticTargetHead(width=64, seed=92)
    compact_ids = mx.array([2, 5, 11, 17, 29, 43, 61, 89], dtype=mx.int32)
    compact_w = head_obj.table[compact_ids]

    class _CompactHead(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.weight = w

        def __call__(self, x):
            return x.astype(mx.float32) @ self.weight.astype(mx.float32).T

    fast_rt = FastBlockDrafterRuntime(
        drafter,
        head_obj,
        compact_head=_CompactHead(compact_w),
        compact_ids=compact_ids,
        native_enabled=False,
    )
    ring = fast_rt.new_ring()
    fast_rt.observe(ring, mx.random.normal((5, 128)) * 0.2, position=0, sync=True)
    proposal = fast_rt.propose(ring, anchor=5)
    assert proposal.candidates.shape == (3, 4)
    allowed = set(compact_ids.tolist())
    assert set(proposal.candidates.reshape(-1).tolist()).issubset(allowed)


# ---------------------------------------------------------------------------
# 3. Auto-discovery & fail-closed cached loading
# ---------------------------------------------------------------------------


def test_resolve_and_load_or_cached_block_drafter(tmp_path, monkeypatch):
    model_dir = tmp_path / "model"
    drafter_dir = model_dir / "block_drafter"
    drafter = _make_drafter(
        "pairwise",
        seed=111,
        dtype=mx.bfloat16,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        block_size=4,
        window=8,
    )
    save_block_drafter(drafter, drafter_dir)

    monkeypatch.delenv(BLOCK_DRAFTER_ENV, raising=False)
    assert resolve_block_drafter_path(model_dir) == drafter_dir.resolve()
    assert resolve_block_drafter_path(tmp_path / "missing") is None
    assert resolve_block_drafter_path(model_dir, env_override="0") is None
    assert resolve_block_drafter_path(model_dir, env_override="off") is None
    assert resolve_block_drafter_path(tmp_path, env_override=str(drafter_dir)) == drafter_dir.resolve()

    monkeypatch.setenv(BLOCK_DRAFTER_ENV, "off")
    assert resolve_block_drafter_path(model_dir) is None
    monkeypatch.delenv(BLOCK_DRAFTER_ENV, raising=False)

    # Cached loading defaults to Q4 and validates target geometry fail-closed.
    dense_dir = tmp_path / "dense_rt"
    dense_dir.mkdir(parents=True, exist_ok=True)
    rt = _build_dense_runtime(dense_dir)
    monkeypatch.delenv(QUANT_BITS_ENV, raising=False)
    loaded1 = load_or_cached_block_drafter(rt, drafter_dir)
    loaded2 = load_or_cached_block_drafter(rt, drafter_dir)
    assert loaded1 is loaded2
    assert loaded1.quantization_info is not None
    assert loaded1.quantization_info["bits"] == 4

    # Env override to 16 disables quantization cleanly (separate cache entry).
    monkeypatch.setenv(QUANT_BITS_ENV, "16")
    loaded_bf16 = load_or_cached_block_drafter(rt, drafter_dir)
    assert loaded_bf16 is not loaded1
    assert loaded_bf16.quantization_info is None

    # Mismatched target layer count fails closed.
    bad_dir = tmp_path / "bad_drafter"
    bad = _make_drafter(
        "pairwise",
        seed=112,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_target_layers=99,
    )
    save_block_drafter(bad, bad_dir)
    with pytest.raises(DrafterSpecError, match="layers"):
        load_or_cached_block_drafter(rt, bad_dir)

    # Full-vocab _mtplx_frspec_draft_head wrapper must unwrap to .head matching compact_ids length.
    class _FullVocabWrapper:
        def __init__(self, inner_head, full_vocab):
            self.head = inner_head
            self._full_vocab = full_vocab

        def __call__(self, x):
            return mx.zeros((*x.shape[:-1], self._full_vocab), dtype=x.dtype)

    compact_ids = mx.array([2, 5, 11, 19, 37, 41, 63, 95], dtype=mx.int32)
    inner_head = nn.Linear(64, int(compact_ids.shape[0]), bias=False)
    mx.eval(compact_ids, inner_head.parameters())
    rt.model._mtplx_frspec_draft_head = _FullVocabWrapper(inner_head, 128)
    rt.model._mtplx_frspec_ids = compact_ids
    # Default enables compact draft head (unwrapping _mtplx_frspec_draft_head to .head matching
    # compact_ids for 8x lower draft-head bandwidth); explicit use_compact_head=False keeps full vocab.
    loaded_disabled = load_or_cached_block_drafter(
        rt, drafter_dir, quant_bits=8, use_compact_head=False
    )
    assert loaded_disabled._compact_head is None
    assert loaded_disabled._compact_ids is None
    loaded_default = load_or_cached_block_drafter(rt, drafter_dir, quant_bits=8)
    assert loaded_default._compact_head is inner_head
    assert loaded_default._compact_ids is compact_ids
    loaded_wrapped = load_or_cached_block_drafter(
        rt, drafter_dir, quant_bits=8, use_compact_head=True
    )
    assert loaded_wrapped._compact_head is inner_head
    assert loaded_wrapped._compact_ids is compact_ids
    ring_w = loaded_wrapped.new_ring()
    loaded_wrapped.observe(ring_w, mx.random.normal((4, 128)).astype(mx.bfloat16) * 0.2, position=0, sync=True)
    prop_w = loaded_wrapped.propose(ring_w, anchor=5)
    assert set(prop_w.candidates.reshape(-1).tolist()).issubset(set(compact_ids.tolist()))
    assert np.isfinite(prop_w.transitions).all()


# ---------------------------------------------------------------------------
# 4. End-to-end generate_block_draft on dense hybrid (27B geometry) & widened Qwen4 (35B geometry)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("block_size", [4, 8])
def test_e2e_dense_hybrid_greedy_matches_ar_bit_for_bit_and_native_verify(tmp_path, block_size, monkeypatch):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    rt = _build_dense_runtime(tmp_path)
    drafter = _make_drafter(
        "pairwise",
        seed=121 + block_size,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=block_size,
        window=12,
        is_causal=False,
        candidates=4,
    )
    drafter_rt = FastBlockDrafterRuntime(drafter, TargetHead(rt.model))
    prompt = [3, 9, 4, 22, 17, 8, 30, 31, 2, 64]
    max_tokens = 20

    result = generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=max_tokens,
        seed=0,
        stop_token_ids=frozenset(),
        verify_quiet=False,
        propose_quiet=False,
    )
    assert isinstance(result, BlockDraftGenerationResult)
    assert result["tokens"] == result.tokens  # Mapping interface works
    assert len(result.tokens) == max_tokens
    assert result.finish_reason == "length"
    assert result.exactness_class == "class_a_greedy"
    assert result.rounds > 0
    assert result.tokens_per_round >= 1.0
    assert sum(result.accepted_histogram) == result.rounds
    assert result.ttft_s >= 0.0 and result.prefill_s >= 0.0 and result.decode_s >= 0.0
    assert result.propose_ms_per_round >= 0.0 and result.verify_ms_per_round >= 0.0

    # 100% token-for-token parity vs AR!
    ar_tokens = _greedy_ar_reference(rt.model, prompt, max_tokens)
    assert result.tokens == ar_tokens

    # Compiled and (when native engine is present) native ReplaySite verify ran!
    assert result.compiled_verify_rounds + result.native_verify_rounds == result.rounds
    if _engine_runtime.available() and result.rounds >= 7:
        assert result.native_verify_rounds > 0
        assert result.native_propose_rounds > 0
        site = getattr(rt, "_mtplx_block_draft_verify_site", None)
        assert site is not None and site.name == VERIFY_SITE
        assert site.report()["programs_refused"] == {}


@pytest.mark.parametrize("block_size", [4, 8])
def test_e2e_widened_qwen4_hc4_greedy_matches_ar_and_native_verify(tmp_path, block_size, monkeypatch):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    rt = _build_widened_qwen4_runtime(tmp_path, seed=131 + block_size, hc_count=4)
    drafter = _make_drafter(
        "pairwise",
        seed=141 + block_size,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=block_size,
        window=12,
        is_causal=True,
        candidates=4,
    )
    drafter_rt = FastBlockDrafterRuntime(drafter, TargetHead(rt.model))
    prompt = [3, 9, 4, 22, 17, 8, 30, 31, 2, 64]
    max_tokens = 20

    result = generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=max_tokens,
        seed=0,
        stop_token_ids=frozenset(),
        verify_quiet=False,
        propose_quiet=False,
    )
    assert len(result.tokens) == max_tokens
    assert result.exactness_class == "class_a_greedy"

    ar_tokens = _greedy_ar_reference(rt.model, prompt, max_tokens)
    assert result.tokens == ar_tokens

    assert result.compiled_verify_rounds + result.native_verify_rounds == result.rounds
    if _engine_runtime.available() and result.rounds >= 7:
        assert result.native_verify_rounds > 0
        assert result.native_propose_rounds > 0


@pytest.mark.parametrize("family", ["dense", "widened"])
def test_e2e_sampled_rejection_stop_tokens_max_tokens_and_streaming_callback(tmp_path, family):
    rt = (
        _build_dense_runtime(tmp_path, seed=151)
        if family == "dense"
        else _build_widened_qwen4_runtime(tmp_path, seed=152, hc_count=4)
    )
    drafter = _make_drafter(
        "pairwise",
        seed=153,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=4,
        window=10,
        is_causal=(family == "widened"),
        candidates=4,
    )
    drafter_rt = FastBlockDrafterRuntime(drafter, TargetHead(rt.model), native_enabled=False)
    prompt = [3, 9, 4, 22, 17, 8, 30, 31]

    # Sampled Class-B determinism & streaming callback.
    streamed: list[int] = []
    res1 = generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,
        sampler=SamplerConfig(temperature=0.9, top_p=0.95, top_k=20),
        max_tokens=14,
        seed=77,
        stop_token_ids=frozenset(),
        token_callback=streamed.extend,
        native_verify=False,
    )
    res2 = generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,
        sampler=SamplerConfig(temperature=0.9, top_p=0.95, top_k=20),
        max_tokens=14,
        seed=77,
        stop_token_ids=frozenset(),
        native_verify=False,
    )
    assert res1.tokens == res2.tokens
    assert streamed == res1.tokens
    assert len(res1.tokens) == 14
    assert res1.exactness_class == "class_b_exact"

    # Sampled with top_k=0 (full-vocab fallback).
    res_topk0 = generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.8, top_p=0.9, top_k=0),
        max_tokens=8,
        seed=79,
        stop_token_ids=frozenset(),
        native_verify=False,
    )
    assert len(res_topk0.tokens) == 8

    # Stop token halts early and is excluded from token_callback.
    stop_tok = res1.tokens[5]
    streamed_stop: list[int] = []
    res_stop = generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,
        sampler=SamplerConfig(temperature=0.9, top_p=0.95, top_k=20),
        max_tokens=14,
        seed=77,
        stop_token_ids={stop_tok},
        token_callback=streamed_stop.extend,
        native_verify=False,
    )
    assert res_stop.finish_reason == "stop"
    assert res_stop.tokens[-1] == stop_tok
    assert res_stop.tokens == res1.tokens[:6]
    assert streamed_stop == res1.tokens[:5]

    # Boundary: max_tokens=1 completes after prefill with zero verify rounds.
    cb_one: list[int] = []
    res_one = generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=1,
        seed=0,
        stop_token_ids=frozenset(),
        token_callback=cb_one.extend,
        native_verify=False,
    )
    assert len(res_one.tokens) == 1
    assert cb_one == res_one.tokens
    assert res_one.rounds == 0
    assert res_one.tokens == _greedy_ar_reference(rt.model, prompt, 1)


# ---------------------------------------------------------------------------
# 5. Law 1: Vision splice + rope_delta parity on BOTH families
# ---------------------------------------------------------------------------


def test_law1_vision_splice_and_rope_delta_parity_dense_hybrid(tmp_path):
    rt = _build_dense_runtime(tmp_path, seed=171, with_mrope=True)
    drafter = _make_drafter(
        "pairwise",
        seed=172,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=4,
        window=12,
        is_causal=False,
        candidates=4,
    )
    drafter_rt = FastBlockDrafterRuntime(drafter, TargetHead(rt.model), native_enabled=False)

    prompt = list(synth.PROMPT)
    dm_state = synth.position_state(prompt, (synth.GRID,))
    mx.random.seed(173)
    img_emb_a = mx.random.normal((6, 64)) * 0.8
    img_emb_b = mx.random.normal((6, 64)) * 0.8
    mx.eval(img_emb_a, img_emb_b)

    splice_a = VisionSplice(
        image_pad_token_id=synth.PAD,
        embeddings=img_emb_a,
        image_grids=(synth.GRID,),
        dense_mrope=dm_state,
    )
    ar_a = _greedy_ar_reference(rt.model, prompt, 12, vision_splice=splice_a)
    res_a = generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=12,
        seed=0,
        stop_token_ids=frozenset(),
        vision_splice=splice_a,
        native_verify=False,
    )
    assert res_a.vision_active is True
    assert res_a.rope_delta == synth.DELTA
    assert res_a.tokens == ar_a
    assert res_a.compiled_verify_rounds == res_a.rounds

    # Different image embeddings must change output (proves vision splice is active).
    splice_b = VisionSplice(
        image_pad_token_id=synth.PAD,
        embeddings=img_emb_b,
        image_grids=(synth.GRID,),
        dense_mrope=dm_state,
    )
    ar_b = _greedy_ar_reference(rt.model, prompt, 12, vision_splice=splice_b)
    res_b = generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=12,
        seed=0,
        stop_token_ids=frozenset(),
        vision_splice=splice_b,
        native_verify=False,
    )
    assert res_b.tokens == ar_b
    assert res_a.tokens != res_b.tokens


@pytest.mark.parametrize("chunk, kept", [(5, [10]), (3, [3, 9, 12])])
def test_widened_vision_checkpoints_are_the_chunk_ends_outside_the_image(tmp_path, monkeypatch, chunk, kept):
    """The one before the picture too: a chat read with its pictures in one go kept none there, and the shorter chat after
    its compaction read 25,343 tokens of rules and tools again (26 December 2026)."""
    from mtplx.block_draft import serve_loop
    from mtplx.generation import _checkpoint_sink

    rt = _build_widened_qwen4_runtime(tmp_path, seed=181, hc_count=4)
    prompt = list(synth.PROMPT)
    table, delta = build_mrope_positions(
        prompt, image_token_id=synth.PAD, image_grids=[synth.GRID], spatial_merge_size=2
    )
    splice = VisionSplice(
        image_pad_token_id=synth.PAD, embeddings=mx.ones((6, 64)),
        image_grids=(synth.GRID,), mrope_table=mx.array(table, dtype=mx.int32), mrope_delta=int(delta),
    )
    adapter = serve_loop.BlockDraftTargetAdapter(
        rt, tap_layers=(0, 2), block_size=4, vision_splice=splice, native_verify=False,
    )
    # With 5 the first chunk ends inside the image, with 3 the second one does.
    monkeypatch.setattr(serve_loop, "_resolve_prefill_chunk_size", lambda total: chunk)
    sink = _checkpoint_sink(
        [], session_bank=None, prompt_len=len(prompt), image_spans=((3, 9),), cuts_forwards=False,
    )
    adapter.prefill(prompt, tail=4, reserve_tokens=16, gdn_boundary_sink=sink)
    assert adapter.prefill_chunks_total == -(-len(prompt) // chunk)
    assert [record[0] for record in sink] == kept


def test_law1_vision_splice_and_rope_delta_parity_widened_qwen4(tmp_path):
    rt = _build_widened_qwen4_runtime(tmp_path, seed=181, hc_count=4)
    drafter = _make_drafter(
        "pairwise",
        seed=182,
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
    drafter_rt = FastBlockDrafterRuntime(drafter, TargetHead(rt.model), native_enabled=False)

    prompt = list(synth.PROMPT)
    table, delta = build_mrope_positions(
        prompt, image_token_id=synth.PAD, image_grids=[synth.GRID], spatial_merge_size=2
    )
    mx.random.seed(183)
    img_emb = mx.random.normal((6, 64)) * 0.8
    mx.eval(img_emb)

    splice = VisionSplice(
        image_pad_token_id=synth.PAD,
        embeddings=img_emb,
        image_grids=(synth.GRID,),
        mrope_table=mx.array(table, dtype=mx.int32),
        mrope_delta=int(delta),
    )
    ar_tokens = _greedy_ar_reference(rt.model, prompt, 12, vision_splice=splice)
    res = generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=12,
        seed=0,
        stop_token_ids=frozenset(),
        vision_splice=splice,
        native_verify=False,
    )
    assert res.vision_active is True
    assert res.rope_delta == int(delta)
    assert res.tokens == ar_tokens
    assert res.compiled_verify_rounds == res.rounds


# ---------------------------------------------------------------------------
# 6. Law 2: Zero mtplx.smode import in lossless + seamless S-Mode wiring
# ---------------------------------------------------------------------------


def test_law2_lossless_block_draft_never_imports_mtplx_smode(tmp_path):
    """Fresh subprocess proves lossless block drafting leaves ``mtplx.smode`` unimported."""

    script = f"""
import sys
from pathlib import Path
import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten
from mtplx.attention_split import configure_split_full_attention
from mtplx.block_draft import (
    BlockDrafter,
    FastBlockDrafterRuntime,
    Sampler,
    TargetHead,
    generate_block_draft,
    quantize_block_drafter,
    spec_from_config,
)
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from tests import dense_mrope_synth as synth

tmp = Path({str(tmp_path)!r})
model = synth.model_with_draft_head(tmp, seed=7, tie=False)
configure_split_full_attention(model)
rt = MTPLXRuntime(model=model, tokenizer=None, model_path=tmp, mtp_enabled=True, contract=MTPContract())

cfg = {{
    "model_type": "mtplx_block_drafter",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 128,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {{"rope_theta": 10000.0, "rope_type": "default"}},
    "num_hidden_layers": 2,
    "num_target_layers": 4,
    "layer_types": ["sliding_attention", "sliding_attention"],
    "sliding_window": 8,
    "is_causal": False,
    "block_drafting": {{
        "block_size": 4,
        "mask_token_id": 127,
        "target_layer_ids": [0, 2],
        "selector_top_k": 4,
        "selector_rank": 8,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
    }},
}}
drafter = BlockDrafter(spec_from_config(cfg))
quantize_block_drafter(drafter, bits=4, group_size=64)
drafter_rt = FastBlockDrafterRuntime(drafter, TargetHead(model), native_enabled=False)
res = generate_block_draft(
    rt,
    [3, 9, 4, 22, 17, 8],
    drafter_rt=drafter_rt,
    sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
    max_tokens=8,
    seed=0,
    stop_token_ids=frozenset(),
    smode_session=None,
    native_verify=False,
)
assert len(res.tokens) == 8
assert res.exactness_class == "class_a_greedy"
smode_mods = [m for m in sys.modules if m == "mtplx.smode" or m.startswith("mtplx.smode.")]
assert smode_mods == [], f"Law 2 violation: imported {{smode_mods}}"
print("LAW2_CLEAN")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "LAW2_CLEAN" in proc.stdout


def test_law2_smode_session_wiring_invokes_prefill_verify_kv_and_gdn_hooks(tmp_path):
    rt = _build_dense_runtime(tmp_path, seed=191)
    drafter = _make_drafter(
        "pairwise",
        seed=192,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=4,
        window=10,
        is_causal=False,
        candidates=4,
    )
    drafter_rt = FastBlockDrafterRuntime(drafter, TargetHead(rt.model), native_enabled=False)

    events: list[str] = []

    class _SpySModeSession:
        compute_mode = SimpleNamespace(wire_name="smode_std")
        profile = SimpleNamespace(profile_digest="spy_smode_digest")
        tiered_kv_adapters: dict = {}

        @contextlib.contextmanager
        def prefill_w4a8_scope(self):
            events.append("prefill_w4a8_enter")
            try:
                yield
            finally:
                events.append("prefill_w4a8_exit")

        @contextlib.contextmanager
        def small_batch_dense_verify_scope(self):
            events.append("verify_w4a8_enter")
            try:
                yield
            finally:
                events.append("verify_w4a8_exit")

        @contextlib.contextmanager
        def tiered_rot_kv_attention_scope(self):
            events.append("tiered_kv_enter")
            try:
                yield
            finally:
                events.append("tiered_kv_exit")

        def maybe_convert_cache_to_tiered_rot_kv(self, cache):
            events.append(f"convert_kv:{len(cache)}")
            return False

        def compress_gdn_states_dv(self, cache, *, stage: str):
            events.append(f"compress_gdn:{stage}")
            return 0

        def receipt(self):
            return {"compute_mode": "smode_std", "active": True}

    session = _SpySModeSession()
    res = generate_block_draft(
        rt,
        [3, 9, 4, 22, 17, 8],
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=10,
        seed=0,
        stop_token_ids=frozenset(),
        smode_session=session,
        native_verify=False,
    )
    assert len(res.tokens) == 10
    assert res.exactness_class == "smode_std"
    assert res.smode_receipt == {"compute_mode": "smode_std", "active": True}
    assert "prefill_w4a8_enter" in events and "prefill_w4a8_exit" in events
    assert "convert_kv:4" in events
    assert "compress_gdn:post_prefill" in events
    assert "verify_w4a8_enter" in events and "verify_w4a8_exit" in events
    assert "compress_gdn:post_decode" in events

    # When TieredRotKVCache adapters are active, verify routes through tiered_rot_kv_attention_scope.
    events.clear()
    session.tiered_kv_adapters = {1: object()}
    res_tiered = generate_block_draft(
        rt,
        [3, 9, 4, 22, 17, 8],
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=8,
        seed=0,
        stop_token_ids=frozenset(),
        smode_session=session,
        native_verify=False,
    )
    assert len(res_tiered.tokens) == 8
    assert res_tiered.eager_verify_rounds == res_tiered.rounds
    assert "tiered_kv_enter" in events and "tiered_kv_exit" in events
    assert "verify_w4a8_enter" in events and "verify_w4a8_exit" in events


def test_law2_real_smode_request_session_integration(tmp_path):
    """End-to-end integration with the real ``_SModeRequestSession`` (``smode_std``)."""

    from mtplx.engine.contracts import ComputeMode
    from mtplx.generation import _SModeRequestSession

    rt = _build_dense_runtime(tmp_path, seed=199)
    # Quantize eligible linear layers to Q4 so real S-Mode W4A8 verify wrappers bind.
    nn.quantize(
        rt.model.model,
        group_size=64,
        bits=4,
        class_predicate=lambda _p, m: (
            isinstance(m, nn.Linear)
            and not isinstance(m, nn.QuantizedLinear)
            and int(m.weight.shape[1]) % 64 == 0
        ),
    )
    mx.eval(rt.model.parameters())

    drafter = _make_drafter(
        "pairwise",
        seed=201,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=4,
        window=10,
        is_causal=False,
        candidates=4,
    )
    drafter_rt = FastBlockDrafterRuntime(drafter, TargetHead(rt.model), native_enabled=False)
    prompt = [3, 9, 4, 22, 17, 8, 12, 15]
    smode_session = _SModeRequestSession(
        rt, ComputeMode.SMODE_STANDARD, prompt_len=len(prompt), max_tokens=10
    )
    res = generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=10,
        seed=0,
        stop_token_ids=frozenset(),
        smode_session=smode_session,
        native_verify=False,
    )
    assert len(res.tokens) == 10
    assert res.exactness_class == "smode_std"
    assert res.smode_receipt is not None
    assert res.smode_receipt["compute_mode"] == "smode_std"
    assert res.smode_receipt["active"] is True


def test_widened_qwen4_tap_reduction_matches_next_attn_hc_and_passthrough(tmp_path):
    """Compiled and prefill widened taps use next_attn_hc, terminal mixer, and passthrough."""

    from mtplx.block_draft import BlockDraftTargetAdapter, reduce_widened_tap

    rt = _build_widened_qwen4_runtime(tmp_path, seed=211, hc_count=4)
    inner = rt.model.model
    prompt = [3, 9, 4, 22, 17, 8]

    adapter = BlockDraftTargetAdapter(
        rt,
        tap_layers=(0, 2, 3),
        block_size=4,
        compiled_verify=True,
        native_verify=False,
    )
    _, prefill_taps = adapter.prefill(prompt, tail=4, reserve_tokens=16)
    step = adapter.verify([5, 6, 7, 8], sampler=Sampler(0.0, 1.0, 0), committed_tokens=1)
    assert step.route == "compiled"

    # Compare against reference forward taps projected by next_attn_hc / terminal mixer.
    ref_cache = rt.model.make_cache()
    p_slots = {0: None, 2: None, 3: None}
    rt.model(mx.array([prompt], dtype=mx.int32), cache=ref_cache, taps=p_slots)
    v_slots = {0: None, 2: None, 3: None}
    rt.model(mx.array([[5, 6, 7, 8]], dtype=mx.int32), cache=ref_cache, taps=v_slots)

    expected_prefill = mx.concatenate(
        [
            inner.layers[1].attn_hyper_connection(p_slots[0][:, -4:, :])[0][0],
            inner.layers[3].attn_hyper_connection(p_slots[2][:, -4:, :])[0][0],
            inner.hyper_connection_mixer(p_slots[3][:, -4:, :])[0],
        ],
        axis=-1,
    )
    expected_verify = mx.concatenate(
        [
            inner.layers[1].attn_hyper_connection(v_slots[0])[0][0],
            inner.layers[3].attn_hyper_connection(v_slots[2])[0][0],
            inner.hyper_connection_mixer(v_slots[3])[0],
        ],
        axis=-1,
    )
    mx.eval(expected_prefill, expected_verify)
    np.testing.assert_allclose(np.array(prefill_taps), np.array(expected_prefill), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(step.taps), np.array(expected_verify), rtol=1e-4, atol=1e-4)

    # Already-reduced [..., hidden] tap passes through untouched.
    pre_reduced = mx.random.normal((1, 4, rt.model.args.hidden_size))
    mx.eval(pre_reduced)
    out = reduce_widened_tap(inner, 1, pre_reduced, hidden_size=rt.model.args.hidden_size)
    assert np.array_equal(np.array(out), np.array(pre_reduced))


def test_qwen4_stage3_decoder_subclasses_forward_tap_prev_out(tmp_path):
    """Stage-3 DecoderLayer subclasses installed by production serve must forward tap_prev_out."""

    import inspect

    from mtplx.qwen4_m4_stage3 import (
        _DraftRowDecoderLayer,
        _M4PairedRoutedGluResidualTailDecoderLayer,
        _M4RoutedDownResidualTailDecoderLayer,
        _m4_paired_routed_glu_residual_tail_layer_forward,
        _m4_routed_down_residual_tail_layer_forward,
        _moe_grouped_verify_layer_forward,
        _rows_layer_forward,
    )

    for obj in (
        _M4PairedRoutedGluResidualTailDecoderLayer.__call__,
        _M4RoutedDownResidualTailDecoderLayer.__call__,
        _DraftRowDecoderLayer.__call__,
        _m4_paired_routed_glu_residual_tail_layer_forward,
        _m4_routed_down_residual_tail_layer_forward,
        _moe_grouped_verify_layer_forward,
        _rows_layer_forward,
    ):
        assert "tap_prev_out" in inspect.signature(obj).parameters

    rt = _build_widened_qwen4_runtime(tmp_path, seed=213, hc_count=4)
    inner = rt.model.model
    prompt = [3, 9, 4, 22, 17, 8]
    ref_cache = rt.model.make_cache()
    ref_taps = {0: None, 2: None, "_reduced": True}
    ref_logits = rt.model(mx.array([prompt], dtype=mx.int32), cache=ref_cache, taps=ref_taps)
    mx.eval(ref_logits, ref_taps[0], ref_taps[2])

    for sub_cls in (
        _M4PairedRoutedGluResidualTailDecoderLayer,
        _M4RoutedDownResidualTailDecoderLayer,
        _DraftRowDecoderLayer,
    ):
        orig = [type(layer) for layer in inner.layers]
        try:
            for layer in inner.layers:
                layer.__class__ = sub_cls
            c = rt.model.make_cache()
            taps = {0: None, 2: None, "_reduced": True}
            logits = rt.model(mx.array([prompt], dtype=mx.int32), cache=c, taps=taps)
            mx.eval(logits, taps[0], taps[2])
            assert taps[0] is not None and taps[2] is not None
            assert taps[0].shape == ref_taps[0].shape
            assert taps[2].shape == ref_taps[2].shape
            assert np.array_equal(np.array(taps[0]), np.array(ref_taps[0]))
            assert np.array_equal(np.array(taps[2]), np.array(ref_taps[2]))
        finally:
            for layer, ocls in zip(inner.layers, orig):
                layer.__class__ = ocls


def test_fused_round_single_cb_widened_qwen4_text_and_vision_bit_exact(tmp_path, monkeypatch):
    """Single-CB block_draft.round fuses observe+propose+greedy+verify, matches AR bit-for-bit,
    wraps the circular ring cleanly past window, and shares one live native program across text & vision."""

    if mx.default_device() != mx.gpu:
        pytest.skip("native ReplaySite single-CB test requires Metal GPU")

    import mtplx.models.qwen4_exp as qwen4_exp
    from mtplx.block_draft.serve_loop import _ROUND_SITE_ATTR

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")

    mx.random.seed(317)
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
        ple_layer_ids=[],
        tie_word_embeddings=False,
        partial_rotary_factor=1.0,
        mrope_section=[6, 5, 5],
    )
    model = qwen4_exp.TextModel(args)
    params = [
        (k, v.astype(mx.bfloat16) if mx.issubdtype(v.dtype, mx.floating) else v)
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
        make_cache=model.make_cache,
    )
    drafter = _make_drafter(
        "pairwise",
        seed=319,
        dtype=mx.bfloat16,
        hidden_size=128,
        intermediate_size=256,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=8,
        window=12,
        is_causal=True,
        candidates=4,
    )
    drafter_rt = FastBlockDrafterRuntime(drafter, TargetHead(rt.model))

    prompt = [3, 9, 4, 22, 17, 8, 30, 31, 2, 64]
    max_tokens = 24  # wraps past window=12 with headroom=8 (ring_cap=20)
    ar_text = _greedy_ar_reference(model, prompt, max_tokens)

    res_text = generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=max_tokens,
        seed=0,
        stop_token_ids=frozenset(),
        verify_quiet=False,
    )
    assert res_text.tokens == ar_text
    assert res_text.rounds > 0
    assert res_text.extra["fused_round_rounds"] == res_text.rounds
    assert res_text.extra["fused_round_native_rounds"] > 0

    round_sites = getattr(rt, _ROUND_SITE_ATTR, {})
    site = round_sites[id(drafter_rt)]
    rep = site.report()
    from mtplx.block_draft.serve_loop import DEFAULT_ROUND_SPLIT

    assert rep["programs_live"] >= 1
    assert rep["programs_refused"] == {}
    # block_draft.round defaults to split=128 streamed command buffers so GPU starts
    # executing the first chunk while the CPU finishes encoding the rest (Class A).
    assert rep["launches_per_run"] > 0
    assert rep["command_buffers_per_run"] == float(
        math.ceil(rep["launches_per_run"] / DEFAULT_ROUND_SPLIT)
    )
    assert rep["checks_in_place"] >= 1
    assert rep.get("relocated_bank_checks", 0) == 0

    # Vision request with mrope_delta != 0 must hit the EXACT same sealed live program
    # (zero compiled rounds) and still match eager AR vision bit-for-bit!
    pad_id = 101
    vis_prompt = [5, pad_id, pad_id, pad_id, pad_id, 12, 19, 25, 33, 41]
    mx.random.seed(323)
    vis_emb = (mx.random.normal((4, 128)) * 0.2).astype(mx.bfloat16)
    mx.eval(vis_emb)
    mrope_table = mx.array(
        [
            [0, 1, 1, 1, 1, 2, 3, 4, 5, 6],
            [0, 1, 1, 2, 2, 2, 3, 4, 5, 6],
            [0, 1, 2, 1, 2, 2, 3, 4, 5, 6],
        ],
        dtype=mx.int32,
    )
    splice = VisionSplice(
        image_pad_token_id=pad_id,
        embeddings=vis_emb,
        mrope_table=mrope_table,
        mrope_delta=-3,
    )
    ar_vis = _greedy_ar_reference(model, vis_prompt, 12, vision_splice=splice)
    res_vis = generate_block_draft(
        rt,
        vis_prompt,
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=12,
        seed=0,
        stop_token_ids=frozenset(),
        vision_splice=splice,
        verify_quiet=False,
    )
    assert res_vis.tokens == ar_vis
    assert res_vis.vision_active is True
    assert res_vis.rope_delta == -3
    assert res_vis.compiled_verify_rounds == 0
    assert res_vis.extra["fused_round_native_rounds"] == res_vis.rounds > 0


def test_auto_compact_frspec_65k_4bit_enables_by_default(tmp_path, monkeypatch):
    """Attached FR-Spec compact draft LM head is enabled by default (Class B lossless);
    explicit use_compact_head=False or MTPLX_BLOCK_DRAFTER_COMPACT_HEAD=0 opts out."""

    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_COMPACT_HEAD", raising=False)
    rt = _build_dense_runtime(tmp_path, seed=141)
    drafter_dir = tmp_path / "auto_compact_drafter"
    drafter = _make_drafter(
        "pairwise",
        seed=143,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=4,
        window=12,
        is_causal=False,
        candidates=4,
    )
    save_block_drafter(drafter, drafter_dir)

    class _Fake4BitHead:
        def __init__(self, n_rows: int):
            self.bits = 4
            self.group_size = 64
            self.mode = "affine"
            self.weight = mx.zeros((n_rows, 8), dtype=mx.uint32)
            self.scales = mx.ones((n_rows, 1), dtype=mx.bfloat16)
            self.biases = mx.zeros((n_rows, 1), dtype=mx.bfloat16)

    class _Wrapper:
        def __init__(self, inner):
            self.head = inner

    fake_inner = _Fake4BitHead(65536)
    fake_ids = mx.arange(65536, dtype=mx.int32)
    mx.eval(fake_inner.weight, fake_inner.scales, fake_inner.biases, fake_ids)
    rt.model._mtplx_frspec_draft_head = _Wrapper(fake_inner)
    rt.model._mtplx_frspec_ids = fake_ids

    loaded_default = load_or_cached_block_drafter(rt, drafter_dir, quant_bits=4)
    assert loaded_default._compact_head is fake_inner
    assert loaded_default._compact_ids is fake_ids

    loaded_off = load_or_cached_block_drafter(
        rt, drafter_dir, quant_bits=4, use_compact_head=False
    )
    assert loaded_off._compact_head is None
    assert loaded_off._compact_ids is None

    monkeypatch.setenv("MTPLX_BLOCK_DRAFTER_COMPACT_HEAD", "0")
    loaded_env_off = load_or_cached_block_drafter(rt, drafter_dir, quant_bits=4)
    assert loaded_env_off._compact_head is None
    assert loaded_env_off._compact_ids is None

    monkeypatch.setenv("MTPLX_BLOCK_DRAFTER_COMPACT_HEAD", "1")
    loaded_env_on = load_or_cached_block_drafter(rt, drafter_dir, quant_bits=4)
    assert loaded_env_on._compact_head is fake_inner
    assert loaded_env_on._compact_ids is fake_ids


def test_propose_block_size_override_and_fused_observe_propose_bit_exact(tmp_path):
    """Causal block_size_override=4 matches the first 3 drafts of full block_size=8,
    and fused ``propose_with_observe`` matches separate ``observe`` + ``propose``."""

    rt = _build_dense_runtime(tmp_path, seed=401)
    drafter = _make_drafter(
        "pairwise",
        seed=402,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=8,
        window=16,
        is_causal=True,
        candidates=4,
    )
    dr = FastBlockDrafterRuntime(drafter, TargetHead(rt.model), native_enabled=False)

    rng = np.random.default_rng(403)
    taps0 = mx.array(rng.normal(0.0, 0.3, size=(6, 128)).astype(np.float32), dtype=mx.bfloat16)
    taps1 = mx.array(rng.normal(0.0, 0.3, size=(4, 128)).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(taps0, taps1)

    ring_full = dr.new_ring(dtype=mx.bfloat16, headroom=8)
    ring_short = dr.new_ring(dtype=mx.bfloat16, headroom=8)
    dr.observe(ring_full, taps0, position=0, sync=True)
    dr.observe(ring_short, taps0, position=0, sync=True)

    p8 = dr.propose(ring_full, 11, candidates=4, block_size_override=8)
    p4 = dr.propose(ring_short, 11, candidates=4, block_size_override=4)
    assert p4.candidates.shape == (3, 4)
    assert np.array_equal(p4.candidates, p8.candidates[:3])
    assert np.allclose(p4.transitions, p8.transitions[:3], atol=1e-4, rtol=1e-4)

    # Compare separate observe(taps1[:keep]) + propose vs fused propose_with_observe(taps1)
    keep = 2
    dr.observe(ring_full, taps1[:keep], position=6, sync=True)
    ref_p = dr.propose(ring_full, 17, candidates=4, block_size_override=4)

    ring_short.end = 6 + keep
    fused_p = dr.propose_with_observe(
        ring_short, taps1, 6, 17, candidates=4, block_size_override=4
    )
    assert np.array_equal(fused_p.candidates, ref_p.candidates)
    assert np.allclose(fused_p.transitions, ref_p.transitions, atol=1e-4, rtol=1e-4)


def test_adaptive_censored_ema_unbiased_and_hysteresis():
    """Right-censored geometric MLE avoids M=4 lock-in and respects hysteresis."""

    from mtplx.block_draft.serve_loop import (
        _choose_adaptive_round_width,
        _update_censored_accept_ema,
    )

    # Even starting deeply pessimistic in M=4, repeated full-accept k=3 rounds
    # must push p_hat cleanly above 0.90 so M=8 is recovered.
    s, f, p = 1.0, 4.0, 0.20
    for _ in range(12):
        s, f, p = _update_censored_accept_ema(s, f, accepted=3, verify_width=4)
    assert p > 0.90
    assert (
        _choose_adaptive_round_width(
            p, cost_4=10.5, cost_8=16.0, remaining_tokens=64, current_width=4, hysteresis=0.04
        )
        == 8
    )

    # Hysteresis band around exact crossover ratio = 16.0/10.5 = 1.5238 -> p* = 0.8507
    p_mid = 0.85
    assert (
        _choose_adaptive_round_width(
            p_mid, cost_4=10.5, cost_8=16.0, remaining_tokens=64, current_width=4, hysteresis=0.04
        )
        == 4
    )
    assert (
        _choose_adaptive_round_width(
            p_mid, cost_4=10.5, cost_8=16.0, remaining_tokens=64, current_width=8, hysteresis=0.04
        )
        == 8
    )
    # Tail <= 4 selects M=4 when allowed
    assert (
        _choose_adaptive_round_width(
            0.95, cost_4=10.5, cost_8=16.0, remaining_tokens=4, allow_tail_short=True
        )
        == 4
    )


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required for native ReplaySite")
def test_deferred_ple_and_zero_copy_width_switch_bit_exact(tmp_path, monkeypatch):
    """Widened Qwen4 trunk WITH a PLE layer runs in-graph deferred PLE commit across
    both single-CB greedy round and sampled M=8 <-> M=4 switches, bit-exact with eager AR."""

    from mtplx.block_draft.serve_loop import BlockDraftTargetAdapter

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    rt = _build_packed_qwen4_runtime(tmp_path)
    model = rt.model
    drafter = _make_drafter(
        "pairwise",
        seed=509,
        dtype=mx.bfloat16,
        hidden_size=128,
        intermediate_size=256,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=8,
        window=12,
        is_causal=True,
        candidates=4,
    )
    dr = FastBlockDrafterRuntime(drafter, TargetHead(rt.model))

    prompt = [3, 9, 4, 22, 17, 8, 30, 31, 2, 64]
    max_tokens = 20
    ar_tokens = _greedy_ar_reference(model, prompt, max_tokens)

    # 1) Greedy single-CB fused round with in-graph deferred PLE must be bit-exact to AR.
    res_g = generate_block_draft(
        rt,
        prompt,
        drafter_rt=dr,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=max_tokens,
        seed=0,
        stop_token_ids=frozenset(),
        verify_quiet=False,
    )
    assert res_g.tokens == ar_tokens
    assert res_g.extra["fused_round_native_rounds"] > 0

    # 2) Exercise M=8 -> M=4 -> M=8 width transitions with zero-copy native-width captures
    #    and deferred PLE commit + flush_deferred_gdn() matching AR bit-for-bit.
    adapter = BlockDraftTargetAdapter(
        rt, tap_layers=(0, 2), block_size=8, verify_quiet=False
    )
    first_logits, _taps = adapter.prefill(prompt, tail=8, reserve_tokens=32)
    assert adapter._deferred_gdn_enabled is True
    assert adapter._deferred_ple_enabled is True
    toks = [int(mx.argmax(first_logits, axis=-1).item())]
    greedy_smp = Sampler(temperature=0.0, top_p=1.0, top_k=0)
    widths = [8, 4, 4, 8, 4, 8]
    wi = 0
    while len(toks) < max_tokens:
        w = widths[wi % len(widths)]
        wi += 1
        block = [toks[-1]] + [((toks[-1] + j + 1) % VOCAB) for j in range(w - 1)]
        step = adapter.verify(block, sampler=greedy_smp, committed_tokens=len(toks))
        best = [int(x) for x in np.asarray(step.greedy_ids).reshape(-1).tolist()]
        acc = w - 1
        nxt = best[acc]
        for i, d in enumerate(block[1:]):
            if int(d) != best[i]:
                acc = i
                nxt = best[i]
                break
        keep = acc + 1
        for t in [*block[1 : 1 + acc], nxt]:
            if len(toks) < max_tokens:
                toks.append(int(t))
        adapter.commit(keep, committed_tokens=len(toks))
    adapter.flush_deferred_gdn()
    assert toks == ar_tokens

    # 3) Sampled path exercises 1-CB fused sampled round + adaptive M=4/M=8 + final_state capture with PLE.
    sink_fused: dict = {}
    res_s = generate_block_draft(
        rt,
        prompt,
        drafter_rt=dr,
        sampler=Sampler(temperature=0.8, top_p=0.95, top_k=8),
        max_tokens=16,
        seed=7,
        stop_token_ids=frozenset(),
        verify_quiet=False,
        capture_final_state=True,
        final_state_out=sink_fused,
    )
    assert len(res_s.tokens) == 16
    assert res_s.native_verify_rounds > 0
    assert res_s.extra["fused_round_native_rounds"] > 0
    assert sink_fused.get("trunk_cache") is not None
    assert sink_fused.get("ring") is not None
    assert sink_fused["ring"].end == sink_fused["length"] == len(prompt) + len(res_s.tokens) - 1


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required for native ReplaySite")
def test_a_check_of_another_size_needs_no_step_in_between(tmp_path, monkeypatch):
    """Every size after every other one, any number of words kept: the scores of plain writing, and after the first
    rounds of each pair everything in the engine, without working out the state on its own before it."""

    from mtplx.block_draft.serve_loop import BlockDraftTargetAdapter

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    # Every row asks all experts and reads the whole history: a choice between two that are nearly level would turn on
    # the last bits, and one other expert moves the scores as much as a word that is missing in the state.
    rt = _build_packed_qwen4_runtime(tmp_path, num_experts_per_tok=4, indexer_budget=1024)
    prompt = [3, 9, 4, 22, 17, 8, 30, 31, 2, 64]
    cache = rt.model.make_cache()
    plain, scores = [int(mx.argmax(rt.model(mx.array([prompt]), cache=cache)[0, -1]).item())], []
    for _ in range(300):
        scores.append(np.asarray(rt.model(mx.array([[plain[-1]]]), cache=cache)[0, -1].astype(mx.float32)))
        plain.append(int(scores[-1].argmax()))
    turns = [2, 2, 4, 4, 8, 8, 2, 8, 4]  # in a ring: all nine pairs
    adapter = BlockDraftTargetAdapter(rt, tap_layers=(0, 2), block_size=8, verify_quiet=False)
    adapter.prefill(prompt, tail=8, reserve_tokens=400)
    assert adapter._deferred_gdn_enabled and adapter._deferred_ple_enabled
    worked_out, flush = [], adapter.flush_deferred_gdn
    monkeypatch.setattr(adapter, "flush_deferred_gdn", lambda: worked_out.append(flush()) or worked_out[-1])
    at, routes, off = 1, [], []
    for turn in range(9 * len(turns)):  # the engine takes a pair over at its fifth or sixth turn
        rows = turns[turn % len(turns)]
        right = turn % rows  # how many drafted words are those of plain writing
        drafted = [word if k < right else (word + 1) % VOCAB for k, word in enumerate(plain[at : at + rows - 1])]
        step = adapter.verify([plain[at - 1], *drafted], sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0), committed_tokens=at)
        said = np.asarray(step.logits.astype(mx.float32)).reshape(rows, -1)[: right + 1]
        off.append(float(np.abs(said - np.stack(scores[at - 1 : at + right])).max()))
        at += right + 1
        adapter.commit(right + 1, committed_tokens=at)
        routes.append(step.route)
    # The last bits of the scores differ with the size of a check, by less than a hundredth of what lies between two places
    # next to each other. A state that misses one word is off by eight hundredths.
    apart = np.median([np.abs(a - b).max() for a, b in zip(scores, scores[1:])])
    assert max(off) < 0.02 * apart, (max(off), apart, int(np.argmax(off)))
    assert not any(worked_out)
    assert set(routes[-2 * len(turns) :]) == {"native"}, routes


def test_power_of_two_qsa_capacity_growth_helper():
    from mtplx.block_draft.serve_loop import BlockDraftTargetAdapter

    fn = BlockDraftTargetAdapter._next_power_of_two_bucket
    assert fn(2056, 2048, base_step=2048) == 4096
    assert fn(4104, 4096, base_step=2048) == 8192
    assert fn(8200, 8192, base_step=2048) == 16384
    assert fn(16392, 16384, base_step=2048) == 32768
    # Above 32K, step growth caps at +16384 to avoid 2x memory spikes on 24-48 GB Macs.
    assert fn(32776, 32768, base_step=2048) == 49152
    assert fn(49160, 49152, base_step=2048) == 65536
    assert fn(65544, 65536, base_step=2048) == 81920
    # Respects context_window upper clamp when provided.
    assert fn(32776, 32768, base_step=2048, context_window=40000) == 40000
    assert fn(16392, 16384, base_step=2048, context_window=20000) == 20000
    # Non-power-of-two starting cap snaps cleanly to next power-of-two multiple.
    assert fn(6152, 6144, base_step=2048) == 8192


def test_block_draft_warm_prefix_restore_matches_cold_bit_for_bit(tmp_path, monkeypatch):
    """Turn 2 warm restore (demoted target cache + cloned ring) matches cold AR bit-for-bit."""
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    rt = _build_widened_qwen4_runtime(tmp_path, seed=313, hc_count=4)
    drafter = _make_drafter(
        "pairwise",
        seed=314,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        num_target_layers=4,
        tap_layers=[0, 2],
        block_size=8,
        window=16,
        is_causal=True,
        candidates=4,
    )
    drafter_rt = FastBlockDrafterRuntime(drafter, TargetHead(rt.model))
    prompt_t1 = [3, 9, 4, 22, 17, 8, 30, 31, 2, 64]

    final_sink: dict = {}
    res_t1 = generate_block_draft(
        rt,
        prompt_t1,
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=14,
        seed=0,
        stop_token_ids=frozenset(),
        verify_quiet=False,
        capture_final_state=True,
        final_state_out=final_sink,
    )
    assert res_t1.tokens == _greedy_ar_reference(rt.model, prompt_t1, 14)
    assert final_sink.get("trunk_cache") is not None
    assert final_sink.get("ring") is not None
    # The answer's last token is unread: turn 2 reads it with its own.
    assert final_sink["length"] == len(prompt_t1) + len(res_t1.tokens) - 1
    assert final_sink["ring"].end == final_sink["length"]

    # Turn 2 appends a new tool-result suffix and restores Turn 1's target cache + ring.
    suffix_t2 = [11, 19, 5, 42, 7]
    prompt_t2 = prompt_t1 + list(res_t1.tokens) + suffix_t2
    final_sink_t2: dict = {}
    res_t2 = generate_block_draft(
        rt,
        prompt_t2,
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=14,
        seed=0,
        stop_token_ids=frozenset(),
        verify_quiet=False,
        restored_cache=final_sink["trunk_cache"],
        restored_length=final_sink["length"],
        restored_logits=final_sink["logits"],
        restored_ring=final_sink["ring"],
        capture_final_state=True,
        final_state_out=final_sink_t2,
    )
    assert res_t2.tokens == _greedy_ar_reference(rt.model, prompt_t2, 14)
    assert final_sink_t2.get("trunk_cache") is not None
    assert final_sink_t2.get("ring") is not None
    assert final_sink_t2["ring"].end == final_sink_t2["length"]

    # Turn 3 appends a LARGE suffix exceeding drafter context_window (16):
    # prompt_taps covers only the trailing 16 tokens [end-16, end), superseding
    # the restored ring rather than failing with a non-contiguous ring gap.
    large_suffix = [((i * 7 + 3) % 60) + 2 for i in range(28)]
    prompt_t3 = prompt_t2 + list(res_t2.tokens) + large_suffix
    final_sink_t3: dict = {}
    res_t3 = generate_block_draft(
        rt,
        prompt_t3,
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=14,
        seed=0,
        stop_token_ids=frozenset(),
        verify_quiet=False,
        restored_cache=final_sink_t2["trunk_cache"],
        restored_length=final_sink_t2["length"],
        restored_logits=final_sink_t2["logits"],
        restored_ring=final_sink_t2["ring"],
        capture_final_state=True,
        final_state_out=final_sink_t3,
    )
    res_t3_cold = generate_block_draft(
        rt,
        prompt_t3,
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=14,
        seed=0,
        stop_token_ids=frozenset(),
        verify_quiet=False,
    )
    assert res_t3.tokens == res_t3_cold.tokens
    assert final_sink_t3.get("trunk_cache") is not None
    assert final_sink_t3.get("ring") is not None
    assert final_sink_t3["ring"].end == final_sink_t3["length"]


def test_block_draft_abort_check_stops_cleanly(tmp_path):
    rt = _build_widened_qwen4_runtime(tmp_path, seed=315, hc_count=4)
    drafter = _make_drafter(
        "pairwise",
        seed=316,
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
    drafter_rt = FastBlockDrafterRuntime(drafter, TargetHead(rt.model))
    prompt = [3, 9, 4, 22, 17, 8]

    # Abort immediately during prefill -> empty cancelled result.
    res_pre = generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=16,
        abort_check=lambda: True,
    )
    assert res_pre.finish_reason == "cancelled"
    assert res_pre.tokens == []

    # Abort after 1 decode check -> stops well before max_tokens.
    calls = {"n": 0}

    def _abort_after_prefill() -> bool:
        calls["n"] += 1
        return calls["n"] >= 2

    res_dec = generate_block_draft(
        rt,
        prompt,
        drafter_rt=drafter_rt,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0),
        max_tokens=64,
        stop_token_ids=frozenset(),
        abort_check=_abort_after_prefill,
    )
    assert res_dec.finish_reason == "cancelled"
    assert 1 <= len(res_dec.tokens) < 64


def test_qsa_dense_capacity_growth_and_demote_preserve_full_offset() -> None:
    """When block-draft generation grows past initial dense_capacity while
    remaining inside the bucketed physical QSA capacity (e.g. prompt=6451,
    dense_capacity=7476, capacity=8192, decode->8016), neither
    _ensure_verify_capacity nor TensorOffsetQSACache.demote(compact=True) may
    truncate the KV/raw_keys/pooled arrays below the materialized offset."""
    from mtplx.block_draft.serve_loop import BlockDraftTargetAdapter
    from mtplx.graphbank import FixedM4CapacityPlan, promote_kv_cache_offsets
    from mtplx.models.qwen4_exp import QSACache

    c = QSACache(compress_ratio=4)
    c.kv.keys = mx.zeros((1, 2, 6656, 16), dtype=mx.bfloat16)
    c.kv.values = mx.zeros((1, 2, 6656, 16), dtype=mx.bfloat16)
    c.kv.offset = 6451
    c.raw_keys = mx.zeros((1, 6656, 16), dtype=mx.bfloat16)
    c.pooled = mx.zeros((1, 6656 // 4, 16), dtype=mx.bfloat16)
    c.pooled_len = 6451 // 4
    c.indexer_budget = 2048

    cache = [c]
    qsa_plan = FixedM4CapacityPlan.for_request(2048, width=8)
    qsa_plan.dense_bucket = 2048
    _promoted, failures = promote_kv_cache_offsets(
        cache,
        reserve_tokens=2048,
        preserve_paged=True,
        qsa_capacity_bucket=2048,
        qsa_capacity_plan=qsa_plan,
        dense_capacity_step=2048,
    )
    assert not failures
    q = cache[0]
    assert q.capacity == 8192
    assert q.dense_capacity < 8016

    # 1. Direct demote() safety net when offset > dense_capacity <= capacity.
    q.kv.cache[2] = mx.array([8016], dtype=mx.int32)
    demoted = q.demote(compact=True)
    assert demoted.offset == 8016
    assert int(demoted.kv.keys.shape[2]) >= 8016
    assert int(demoted.raw_keys.shape[1]) >= 8016
    assert demoted.pooled_len == 8016 // 4

    # 2. _ensure_verify_capacity advances dense_capacity in place & updates signature.
    c2 = QSACache(compress_ratio=4)
    c2.kv.keys = mx.zeros((1, 2, 6656, 16), dtype=mx.bfloat16)
    c2.kv.values = mx.zeros((1, 2, 6656, 16), dtype=mx.bfloat16)
    c2.kv.offset = 6451
    c2.raw_keys = mx.zeros((1, 6656, 16), dtype=mx.bfloat16)
    c2.pooled = mx.zeros((1, 6656 // 4, 16), dtype=mx.bfloat16)
    c2.pooled_len = 6451 // 4
    c2.indexer_budget = 2048
    cache2 = [c2]
    promote_kv_cache_offsets(
        cache2,
        reserve_tokens=2048,
        preserve_paged=True,
        qsa_capacity_bucket=2048,
        qsa_capacity_plan=qsa_plan,
        dense_capacity_step=2048,
    )
    q2 = cache2[0]
    adapter = object.__new__(BlockDraftTargetAdapter)
    adapter.cache = cache2
    adapter._state_plan = [(0, "qsa", 5)]
    adapter.length = 7472
    adapter._context_window = 262144
    sig_before = adapter._cache_capacity_signature()
    grew = adapter._ensure_verify_capacity(8)
    assert grew is True
    assert q2.dense_capacity >= 7480
    assert q2.capacity == 8192  # grew dense_capacity in place without reallocating!
    assert adapter._cache_capacity_signature() != sig_before

