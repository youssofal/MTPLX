"""Regression tests for cohort_verify dispatch fixes and Qwen 3.8 27B 16K guards."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import ArraysCache

from mtplx.engine import sites_qwen35
from mtplx.kernels import cohort_verify, launch_cuts, recurrent_rows, v3_gqa_paged_attend as v3_attn


# ---------------------------------------------------------------------------
# 1. cohort_verify dispatch fixes (bound.cut + inline _mtplx_dense_mlp)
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
# 2. Qwen 3.8 27B 16K regression-fix guards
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
