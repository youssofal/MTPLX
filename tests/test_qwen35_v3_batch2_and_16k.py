"""Regression tests for dense hybrid batch=2 verify/commit (issue #265) and 27B 16K dispatch."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.qwen3_5 import (
    Model as Qwen35Model,
    ModelArgs as Qwen35ModelArgs,
    TextModelArgs as Qwen35TextModelArgs,
)
from mlx_lm.models.qwen3_next import Qwen3NextMLP

from mtplx.engine import sites_qwen35
from mtplx.kernels import cohort_verify, launch_cuts, recurrent_rows, v3_gqa_paged_attend as v3_attn
from mtplx.models import qwen35_v3_wiring as wiring


def _make_tiny_dense_hybrid(
    *,
    vocab_size: int = 128,
    hidden_size: int = 256,
    intermediate_size: int = 512,
    num_attention_heads: int = 6,
    num_key_value_heads: int = 2,
    head_dim: int = 128,
    linear_num_key_heads: int = 2,
    linear_num_value_heads: int = 4,
    linear_key_head_dim: int = 128,
    linear_value_head_dim: int = 128,
    dtype: Any = mx.bfloat16,
    seed: int = 17,
) -> Any:
    """Build a 2-layer (1 GDN + 1 full-attention) quantized dense hybrid model."""

    mx.random.seed(seed)
    args = Qwen35TextModelArgs(
        model_type="qwen3_5_text",
        hidden_size=hidden_size,
        num_hidden_layers=2,
        intermediate_size=intermediate_size,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        rms_norm_eps=1e-6,
        vocab_size=vocab_size,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=linear_key_head_dim,
        linear_value_head_dim=linear_value_head_dim,
        linear_num_key_heads=linear_num_key_heads,
        linear_num_value_heads=linear_num_value_heads,
        full_attention_interval=2,
        rope_theta=1000000.0,
        partial_rotary_factor=0.25,
        max_position_embeddings=32768,
        num_experts=0,
        num_experts_per_tok=0,
        decoder_sparse_step=1,
        moe_intermediate_size=0,
        shared_expert_intermediate_size=0,
        tie_word_embeddings=False,
    )

    model = Qwen35Model(Qwen35ModelArgs(model_type="qwen3_5", text_config=vars(args)))
    for layer in model.language_model.model.layers:
        layer.mlp = Qwen3NextMLP(hidden_size, intermediate_size)
    model.set_dtype(dtype)
    nn.quantize(
        model,
        group_size=64,
        bits=4,
        class_predicate=lambda path, module: isinstance(module, nn.Linear) and path.endswith(
            ("gate_proj", "up_proj", "down_proj")
        ),
    )
    model.eval()
    mx.eval(model.parameters())
    assert model.language_model.model.layers[0].is_linear is True
    assert model.language_model.model.layers[1].is_linear is False
    return model


def _extract_slot_kv(
    state: wiring.V3PagedKvLayerState,
    slot_id: int,
) -> tuple[mx.array, mx.array]:
    """Read committed (K, V) of shape ``[1, Hkv, offset, D]`` for ``slot_id``."""

    length = state.offset_for(slot_id)
    if length == 0:
        return (
            mx.zeros((1, state.num_kv_heads, 0, state.head_dim), dtype=state.dtype),
            mx.zeros((1, state.num_kv_heads, 0, state.head_dim), dtype=state.dtype),
        )
    ps = state.page_size
    page_ids = state.bank._slot_pages[slot_id]
    k_parts: list[mx.array] = []
    v_parts: list[mx.array] = []
    rem = length
    for pid in page_ids:
        if rem <= 0:
            break
        take = min(ps, rem)
        k_parts.append(state.bank.k_pages[pid, :, :take, :])
        if state.layout == v3_attn.KvLayout.DIM_MAJOR_V:
            v_parts.append(state.bank.v_pages[pid, :, :, :take].transpose(0, 2, 1))
        else:
            v_parts.append(state.bank.v_pages[pid, :, :take, :])
        rem -= take
    return mx.concatenate(k_parts, axis=1)[None], mx.concatenate(v_parts, axis=1)[None]


def _make_batched_and_solo_caches(
    model: Any,
    *,
    prefix_lens: tuple[int, int] = (5, 9),
    slot_ids: tuple[int, int] = (0, 1),
    max_slots: int = 2,
    dtype: Any = mx.bfloat16,
    seed: int = 101,
) -> tuple[list[Any], list[list[Any]]]:
    """Create one batched (B=2) cache pair and two identical independent B=1 cache pairs."""

    mx.random.seed(seed)
    gdn = model.language_model.model.layers[0].linear_attn
    attn = model.language_model.model.layers[1].self_attn

    conv_s0 = mx.random.normal((1, gdn.conv_kernel_size - 1, gdn.conv_dim)).astype(dtype) * 0.1
    conv_s1 = mx.random.normal((1, gdn.conv_kernel_size - 1, gdn.conv_dim)).astype(dtype) * 0.1
    state_s0 = mx.random.normal((1, gdn.num_v_heads, gdn.head_v_dim, gdn.head_k_dim)).astype(mx.float32) * 0.05
    state_s1 = mx.random.normal((1, gdn.num_v_heads, gdn.head_v_dim, gdn.head_k_dim)).astype(mx.float32) * 0.05

    gdn_b = ArraysCache(2)
    gdn_b[0] = mx.concatenate([conv_s0, conv_s1], axis=0)
    gdn_b[1] = mx.concatenate([state_s0, state_s1], axis=0)

    gdn_0 = ArraysCache(2)
    gdn_0[0], gdn_0[1] = mx.array(conv_s0), mx.array(state_s0)
    gdn_1 = ArraysCache(2)
    gdn_1[0], gdn_1[1] = mx.array(conv_s1), mx.array(state_s1)

    kv_b = wiring.V3PagedKvLayerState(
        num_q_heads=attn.num_attention_heads,
        num_kv_heads=attn.num_key_value_heads,
        head_dim=attn.head_dim,
        max_tokens=128,
        page_size=16,
        dtype=dtype,
        max_slots=max_slots,
    )
    kv_solo = [
        wiring.V3PagedKvLayerState(
            num_q_heads=attn.num_attention_heads,
            num_kv_heads=attn.num_key_value_heads,
            head_dim=attn.head_dim,
            max_tokens=128,
            page_size=16,
            dtype=dtype,
            max_slots=1,
        )
        for _ in range(2)
    ]

    for bi, (plen, sid) in enumerate(zip(prefix_lens, slot_ids)):
        k_pre = mx.random.normal((1, attn.num_key_value_heads, plen, attn.head_dim)).astype(dtype) * 0.1
        v_pre = mx.random.normal((1, attn.num_key_value_heads, plen, attn.head_dim)).astype(dtype) * 0.1
        kv_b.append_committed(k_pre, v_pre, slot_id=sid)
        kv_solo[bi].append_committed(k_pre, v_pre, slot_id=0)

    mx.eval(gdn_b[0], gdn_b[1], gdn_0[0], gdn_0[1], gdn_1[0], gdn_1[1])
    return [gdn_b, kv_b], [[gdn_0, kv_solo[0]], [gdn_1, kv_solo[1]]]


# ---------------------------------------------------------------------------
# 1. Batch=2 v3_tree_verify_and_commit: chain, ragged commit, branching tree
# ---------------------------------------------------------------------------


def test_v3_dense_batch2_chain_and_ragged_commit_matches_solo_zero_fallback() -> None:
    """Batch=2 W=4 (M=8) chain verify + ragged per-slot commit stays on pure-Metal fast path."""

    model = _make_tiny_dense_hybrid(dtype=mx.bfloat16, seed=19)
    report = wiring.install_v3_dense_wiring(model)
    assert report.mlp_layers_wired == 2

    batched_caches, solo_caches = _make_batched_and_solo_caches(
        model, prefix_lens=(5, 11), slot_ids=(0, 1), max_slots=2, dtype=mx.bfloat16, seed=23
    )

    tokens = mx.array([[3, 17, 42, 91], [8, 29, 64, 105]], dtype=mx.int32)
    ragged_accept = [[0, 1, 2], [0]]

    wiring.reset_v3_dense_route_counts()
    b_logits, b_info = wiring.v3_tree_verify_and_commit(
        model,
        tokens,
        batched_caches,
        accepted_row_ids=ragged_accept,
    )
    mx.eval(b_logits, batched_caches[0][0], batched_caches[0][1])

    counts = wiring.v3_dense_route_counts()
    assert b_info["batch_size"] == 2
    assert b_info["slot_ids"] == [0, 1]
    assert b_info["accepted_rows"] == [[0, 1, 2], [0]]
    assert b_info["gdn_layers_verified"] == 1
    assert b_info["paged_attn_layers_verified"] == 1

    # On Metal GPU: zero fallbacks, batched paged attention and M=8 dense MLP engaged.
    if wiring._is_gpu_metal():
        assert counts.get("gdn.v3_tree_verify", 0) == 1
        assert counts.get("gdn.v3_commit_path", 0) == 1
        assert counts.get("gdn.v3_fallback", 0) == 0
        assert counts.get("attn.v3_paged_dim_major_v", 0) == 1
        assert counts.get("attn.v3_paged_batched", 0) == 1
        assert counts.get("mlp.v3_dense_verify", 0) == 2
        assert not any(k.startswith("attn.v3_paged_declined.") for k in counts)

    # Compare against two completely independent B=1 runs.
    for bi in range(2):
        s_logits, _ = wiring.v3_tree_verify_and_commit(
            model,
            tokens[bi : bi + 1],
            solo_caches[bi],
            accepted_row_ids=ragged_accept[bi],
        )
        mx.eval(s_logits, solo_caches[bi][0][0], solo_caches[bi][0][1])

        np.testing.assert_allclose(
            np.asarray(b_logits[bi : bi + 1].astype(mx.float32)),
            np.asarray(s_logits.astype(mx.float32)),
            atol=3e-2,
            rtol=2e-2,
        )
        np.testing.assert_allclose(
            np.asarray(batched_caches[0][0][bi : bi + 1].astype(mx.float32)),
            np.asarray(solo_caches[bi][0][0].astype(mx.float32)),
            atol=1e-4,
            rtol=1e-4,
        )
        np.testing.assert_allclose(
            np.asarray(batched_caches[0][1][bi : bi + 1].astype(mx.float32)),
            np.asarray(solo_caches[bi][0][1].astype(mx.float32)),
            atol=1e-4,
            rtol=1e-4,
        )

        # Paged KV offsets and committed tensors must match solo runs slot-for-slot.
        expected_offset = (5 if bi == 0 else 11) + len(ragged_accept[bi])
        assert batched_caches[1].offset_for(bi) == expected_offset
        assert solo_caches[bi][1].offset_for(0) == expected_offset
        bk, bv = _extract_slot_kv(batched_caches[1], bi)
        sk, sv = _extract_slot_kv(solo_caches[bi][1], 0)
        mx.eval(bk, bv, sk, sv)
        np.testing.assert_allclose(
            np.asarray(bk.astype(mx.float32)),
            np.asarray(sk.astype(mx.float32)),
            atol=1e-3,
            rtol=1e-3,
        )
        np.testing.assert_allclose(
            np.asarray(bv.astype(mx.float32)),
            np.asarray(sv.astype(mx.float32)),
            atol=1e-3,
            rtol=1e-3,
        )


def test_v3_dense_batch2_branching_tree_non_default_slots_mixed_mrope_and_zero_accept() -> None:
    """Batch=2 branching tree handles non-zero slot_ids, mixed vision/text rope_delta, and 0-accept slot."""

    model = _make_tiny_dense_hybrid(dtype=mx.bfloat16, seed=31)
    wiring.install_v3_dense_wiring(model)

    # Non-default slots [2, 5] inside max_slots=6, ragged prefix lengths, mixed rope_delta=[-7, 0].
    batched_caches, solo_caches = _make_batched_and_solo_caches(
        model, prefix_lens=(6, 13), slot_ids=(2, 5), max_slots=6, dtype=mx.bfloat16, seed=37
    )
    pre_conv_slot1 = mx.array(batched_caches[0][0][1:2])
    pre_state_slot1 = mx.array(batched_caches[0][1][1:2])
    mx.eval(pre_conv_slot1, pre_state_slot1)

    tree_parents = [-1, 0, 1, 0]
    tokens = mx.array([[4, 12, 55, 77], [9, 18, 63, 111]], dtype=mx.int32)
    rope_deltas = [-7, 0]

    # Slot 0 accepts branch [0, 3] (skipping rejected sibling nodes 1, 2); slot 1 accepts nothing ([]).
    ragged_accept = [[0, 3], []]

    wiring.reset_v3_dense_route_counts()
    b_logits, b_info = wiring.v3_tree_verify_and_commit(
        model,
        tokens,
        batched_caches,
        parent_idx=tree_parents,
        accepted_row_ids=ragged_accept,
        rope_delta=rope_deltas,
        slot_ids=[2, 5],
    )
    mx.eval(b_logits, batched_caches[0][0], batched_caches[0][1])

    counts = wiring.v3_dense_route_counts()
    assert b_info["is_chain"] is False
    assert b_info["batch_size"] == 2
    assert b_info["slot_ids"] == [2, 5]
    assert counts.get("vision.mrope_delta_applied", 0) == 1
    if wiring._is_gpu_metal():
        assert counts.get("gdn.v3_fallback", 0) == 0
        assert not any(k.startswith("attn.v3_paged_declined.") for k in counts)

    # Slot 1 accepted 0 rows -> GDN state & paged KV offset must remain bit-identical to pre-verify!
    np.testing.assert_array_equal(
        np.asarray(batched_caches[0][0][1:2].astype(mx.float32)),
        np.asarray(pre_conv_slot1.astype(mx.float32)),
    )
    np.testing.assert_array_equal(
        np.asarray(batched_caches[0][1][1:2]),
        np.asarray(pre_state_slot1),
    )
    assert batched_caches[1].offset_for(5) == 13
    assert batched_caches[1].offset_for(2) == 8  # 6 + len([0, 3])

    # Verify both slots match independent solo branching-tree runs.
    for bi in range(2):
        s_logits, _ = wiring.v3_tree_verify_and_commit(
            model,
            tokens[bi : bi + 1],
            solo_caches[bi],
            parent_idx=tree_parents,
            accepted_row_ids=ragged_accept[bi],
            rope_delta=rope_deltas[bi],
        )
        mx.eval(s_logits, solo_caches[bi][0][0], solo_caches[bi][0][1])
        np.testing.assert_allclose(
            np.asarray(b_logits[bi : bi + 1].astype(mx.float32)),
            np.asarray(s_logits.astype(mx.float32)),
            atol=3e-2,
            rtol=2e-2,
        )
        np.testing.assert_allclose(
            np.asarray(batched_caches[0][1][bi : bi + 1].astype(mx.float32)),
            np.asarray(solo_caches[bi][0][1].astype(mx.float32)),
            atol=1e-4,
            rtol=1e-4,
        )


def test_paged_kv_commit_tree_rows_rejects_batched_tensor() -> None:
    """commit_tree_rows must fail loudly on B>1 instead of silently dropping slots 1..B-1."""

    state = wiring.V3PagedKvLayerState(
        num_q_heads=4, num_kv_heads=2, head_dim=64, max_tokens=32, page_size=16, dtype=mx.float16, max_slots=2
    )
    k_b2 = mx.zeros((2, 2, 4, 64), dtype=mx.float16)
    v_b2 = mx.zeros((2, 2, 4, 64), dtype=mx.float16)
    with pytest.raises(ValueError, match="commit_batched_tree_rows"):
        state.commit_tree_rows(0, k_b2, v_b2, [0, 1])


def test_commit_gdn_tree_layer_ragged_cpu_fallback_matches_solo(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU fallback path in commit_gdn_tree_layer must also commit ragged per-slot rows accurately."""

    model = _make_tiny_dense_hybrid(dtype=mx.bfloat16, seed=41)
    gdn = model.language_model.model.layers[0].linear_attn
    batched_caches, solo_caches = _make_batched_and_solo_caches(
        model, prefix_lens=(4, 4), slot_ids=(0, 1), max_slots=2, dtype=mx.bfloat16, seed=43
    )
    mx.random.seed(47)
    x = mx.random.normal((2, 4, 256)).astype(mx.bfloat16) * 0.1
    monkeypatch.setattr(wiring, "_is_gpu_metal", lambda: False)

    _, payload_b = wiring.verify_gdn_tree_layer(gdn, x, cache=batched_caches[0])
    conv_b, state_b = wiring.commit_gdn_tree_layer(gdn, payload_b, [[0, 2], []], cache=batched_caches[0])
    mx.eval(conv_b, state_b)

    for bi, acc in enumerate(([0, 2], [])):
        _, payload_s = wiring.verify_gdn_tree_layer(gdn, x[bi : bi + 1], cache=solo_caches[bi][0])
        conv_s, state_s = wiring.commit_gdn_tree_layer(gdn, payload_s, acc, cache=solo_caches[bi][0])
        mx.eval(conv_s, state_s)
        np.testing.assert_allclose(
            np.asarray(conv_b[bi : bi + 1].astype(mx.float32)),
            np.asarray(conv_s.astype(mx.float32)),
            atol=1e-5,
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(state_b[bi : bi + 1].astype(mx.float32)),
            np.asarray(state_s.astype(mx.float32)),
            atol=1e-5,
            rtol=1e-5,
        )


# ---------------------------------------------------------------------------
# 2. cohort_verify dense batch=2 fixes (DENSE_CUT + inline _mtplx_dense_mlp)
# ---------------------------------------------------------------------------


def test_cohort_verify_recurrent_members_honors_dense_recurrent_rows_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_recurrent_members must check bound.cut (dense_recurrent_rows), not hardcoded recurrent_rows."""

    # Enable ONLY dense_recurrent_rows; disable legacy MoE recurrent_rows.
    monkeypatch.setenv(launch_cuts.ENV, f"-{recurrent_rows.CUT},+{recurrent_rows.DENSE_CUT}")

    fake_binding = SimpleNamespace(
        cut=recurrent_rows.DENSE_CUT,
        plans={(4, launch_cuts.COMPILED): ("rows8", "float")},
    )

    class _FakeGDN:
        num_v_heads = 2
        head_v_dim = 4
        conv_dim = 16
        key_dim = 4
        num_k_heads = 1
        head_k_dim = 4
        conv_kernel_size = 4

        def __init__(self) -> None:
            setattr(self, recurrent_rows._ATTR, fake_binding)

        def out_proj(self, x: mx.array) -> mx.array:
            return x

    gdn = _FakeGDN()
    streams, width = 2, 4
    fused_calls: list[int] = []
    serial_calls: list[int] = []

    def _fake_in_proj(_gdn: Any, _x: mx.array):
        return (
            mx.zeros((1, width, 16), dtype=mx.float16),
            mx.zeros((1, width, 8), dtype=mx.float16),
            mx.zeros((1, width, 2), dtype=mx.float16),
            mx.zeros((1, width, 2), dtype=mx.float16),
        )

    def _fake_rows(_gdn, qkv, z, a, b, conv, state, mask, *, streams=1):
        fused_calls.append(int(streams))
        return (
            mx.zeros((streams, width, 2, 4), dtype=mx.float16),
            mx.zeros((streams, width, 16), dtype=mx.float16),
            mx.zeros((streams, width, 3, 16), dtype=mx.float16),
            mx.zeros((streams, width, 2), dtype=mx.float32),
            mx.zeros((streams, 2, 4, 4), dtype=mx.float32),
            mx.zeros((streams, width, 2, 4), dtype=mx.float32),
            mx.zeros((streams, 3, 16), dtype=mx.float16),
        )

    def _forbidden_serial(*_args, **_kwargs):
        serial_calls.append(1)
        raise AssertionError("cohort _recurrent_members fell back to serial gdn_forward_with_capture!")

    from mtplx import gdn_capture

    monkeypatch.setattr(gdn_capture, "_gdn_input_projections", _fake_in_proj)
    monkeypatch.setattr(gdn_capture, "_gdn_tape_meta", lambda _g: {})
    monkeypatch.setattr(gdn_capture, "gdn_forward_with_capture", _forbidden_serial)
    monkeypatch.setattr(recurrent_rows, "rows", _fake_rows)

    caches = []
    for _ in range(streams):
        c = ArraysCache(2)
        c[0] = mx.zeros((1, 3, 16), dtype=mx.float16)
        c[1] = mx.zeros((1, 2, 4, 4), dtype=mx.float32)
        caches.append(c)
    members = [(gdn, mx.zeros((1, width, 8), dtype=mx.float16), None, caches[i]) for i in range(streams)]

    out = cohort_verify._recurrent_members(members, "linear_gdn_from_conv_tape")
    assert len(out) == streams
    assert fused_calls == [2]
    assert serial_calls == []


@pytest.mark.parametrize("grouped", [False, "shared_rows"])
def test_cohort_verify_rows_handles_inline_dense_mlp_without_protocol_crash(
    monkeypatch: pytest.MonkeyPatch,
    grouped: Any,
) -> None:
    """verify_rows must handle dense layers with _mtplx_dense_mlp installed (inline MLP, no yield)."""

    class _InlineDenseBinding:
        def post_norm(self, norm: Any, x: mx.array, r: mx.array):
            h = x + r
            return h, norm(h)

        def output(self, mlp: Any, h: mx.array, x: mx.array, *, attention_rows: int = 0) -> mx.array:
            return h + mlp(x)

    class _SimpleLayer:
        def __init__(self, *, is_linear: bool, scale: float) -> None:
            self.is_linear = is_linear
            self._scale = scale
            self.input_layernorm = lambda x: x
            self.post_attention_layernorm = lambda x: x
            self.linear_attn = SimpleNamespace(out_proj=lambda x: x) if is_linear else None
            self.self_attn = (lambda x, mask=None, cache=None: x * scale) if not is_linear else None
            self.mlp = lambda x: x * (0.25 * scale)
            self._mtplx_dense_mlp = _InlineDenseBinding()

    layer0 = _SimpleLayer(is_linear=True, scale=1.0)
    layer1 = _SimpleLayer(is_linear=False, scale=0.5)
    inner = SimpleNamespace(
        embed_tokens=lambda ids: mx.broadcast_to(ids.astype(mx.float32)[..., None], (*ids.shape, 8)),
        layers=[layer0, layer1],
        norm=lambda x: x,
        fa_idx=1,
        ssm_idx=0,
    )
    model = SimpleNamespace(
        args=SimpleNamespace(tie_word_embeddings=False),
        model=inner,
        lm_head=lambda x: x,
    )

    from mlx_lm.models import base as mlx_base
    from mtplx import gdn_capture

    monkeypatch.setattr(mlx_base, "create_attention_mask", lambda *_a, **_k: None)
    monkeypatch.setattr(mlx_base, "create_ssm_mask", lambda *_a, **_k: None)
    monkeypatch.setattr(
        gdn_capture,
        "gdn_forward_with_capture",
        lambda _gdn, value, **_k: (value * 0.5, {"ok": mx.array([1])}),
    )

    ids = [mx.array([[1, 2, 3, 4]], dtype=mx.int32), mx.array([[5, 6, 7, 8]], dtype=mx.int32)]
    caches = [[SimpleNamespace(offset=0), SimpleNamespace(offset=0)] for _ in range(2)]

    results = cohort_verify.verify_rows(
        model,
        ids,
        caches,
        grouped=grouped,
        backend="linear_gdn_from_conv_tape",
    )
    assert len(results) == 2
    for idx, (logits, hidden, captures) in enumerate(results):
        mx.eval(logits, hidden)
        assert logits.shape == (1, 4, 8)
        assert hidden.shape == (1, 4, 8)
        assert 0 in captures
        # Expected value: layer0: x + 0.5x = 1.5x, + mlp(0.25*1.5x) = 1.875x;
        # layer1: h + 0.5h = 1.5h, + mlp(0.125*1.5h) = 1.6875h = 3.1640625 * x.
        expected = np.broadcast_to(np.asarray(ids[idx], dtype=np.float32)[..., None], (1, 4, 8)) * 3.1640625
        np.testing.assert_allclose(np.asarray(logits), expected, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. Qwen 3.8 27B 16K regression-fix guards
# ---------------------------------------------------------------------------


def test_qwen38_27b_verify_site_enables_settle_copies() -> None:
    """Confirm dense verify_site keeps settle_copies=True (prevents native_site:resting 16K drop)."""

    class _FakeRuntime:
        def __init__(self, model: Any, model_path: str) -> None:
            self.model = model
            self.model_path = model_path

    fake_model = SimpleNamespace(
        model=SimpleNamespace(norm=SimpleNamespace(weight=mx.zeros((5120,), dtype=mx.bfloat16)), layers=[]),
        args=SimpleNamespace(hidden_size=5120, intermediate_size=17408),
    )
    rt = _FakeRuntime(model=fake_model, model_path="/virtual/qwen38-27b")
    site = sites_qwen35.verify_site(rt, dense=True)
    assert site._settle_copies is True


def test_qwen38_27b_16k_paged_gqa_split_kv_and_gpu_parity() -> None:
    """Confirm Qwen 3.8 27B head geometry (24/4/256, W=4) admits 16K with split_kv>1 and matches reference."""

    admitted, reason = v3_attn.capability_fence(
        heads=24,
        kv_heads=4,
        dim=256,
        verify_width=4,
        dtype=mx.bfloat16,
        valid_len=16384,
        model_family="qwen3_8",
    )
    assert admitted is True and reason is None

    splits_b1 = v3_attn.choose_split_kv(16384, batch_size=1, heads=24, kv_heads=4, verify_width=4)
    splits_b2 = v3_attn.choose_split_kv(16384, batch_size=2, heads=24, kv_heads=4, verify_width=4)
    assert splits_b1 > 1
    assert splits_b2 > 1

    # Functional GPU parity on exact 27B head geometry (24 Q, 4 KV, D=256, B=2, W=4, split_kv=4).
    mx.random.seed(270)
    bsz, hq, hkv, width, dim = 2, 24, 4, 4, 256
    seq_lens = [512, 384]
    max_s = max(seq_lens)
    q = mx.random.normal((bsz, hq, width, dim)).astype(mx.bfloat16) * 0.2
    k = mx.random.normal((bsz, hkv, max_s, dim)).astype(mx.bfloat16) * 0.2
    v = mx.random.normal((bsz, hkv, max_s, dim)).astype(mx.bfloat16) * 0.2
    k_pages, v_pages, page_table, seq_lens_arr = v3_attn.pack_kv_pages(
        k, v, page_size=64, layout=v3_attn.KvLayout.DIM_MAJOR_V, seq_lens=seq_lens
    )
    scale = dim ** -0.5
    ref = v3_attn.reference_paged_gqa_attention(
        q, k_pages, v_pages, page_table, seq_lens_arr, scale=scale, layout=v3_attn.KvLayout.DIM_MAJOR_V
    )
    got = v3_attn.paged_gqa_attention(
        q,
        k_pages,
        v_pages,
        page_table,
        seq_lens_arr,
        scale=scale,
        layout=v3_attn.KvLayout.DIM_MAJOR_V,
        split_kv=4,
        model_family="qwen3_8",
    )
    mx.eval(ref, got)
    np.testing.assert_allclose(
        np.asarray(got.astype(mx.float32)),
        np.asarray(ref.astype(mx.float32)),
        atol=3e-2,
        rtol=2e-2,
    )
