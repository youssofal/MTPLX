"""Tensor-unit causal attention for 256-wide heads (mtplx.kernels.prefill_attention_nax).

The kernel must give MLX's causal attention (query row i of S sees keys up to
i + T - S) to fp32-accumulation rounding, at aligned and ragged row counts,
with and without history, on the layouts a prefill forward hands it (Q as a
transposed view, K and V as the valid slice of a larger cache buffer).
Needs an M5-class GPU.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mtplx.kernels import prefill_attention_nax as attn

pytestmark = pytest.mark.skipif(not attn.enabled(), reason="needs tensor units (M5 class)")

SCALE = 256 ** -0.5


def _case(rows, total, dtype, seed=0, kv_heads=2, gqa=8):
    mx.random.seed(seed)
    q = (mx.random.normal((1, kv_heads * gqa, rows, 256)) * 0.5).astype(dtype)
    k = (mx.random.normal((1, kv_heads, total, 256)) * 0.5).astype(dtype)
    v = (mx.random.normal((1, kv_heads, total, 256)) * 0.5).astype(dtype)
    mx.eval(q, k, v)
    return q, k, v


def _rel(a, b):
    a = np.array(a.astype(mx.float32), dtype=np.float64)
    b = np.array(b.astype(mx.float32), dtype=np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2)))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows,total", [(64, 64), (70, 70), (8, 8), (64, 200), (33, 1000), (256, 2304)])
def test_matches_mlx_causal_attention(dtype, rows, total):
    q, k, v = _case(rows, total, dtype)
    ours = attn.causal_attention(q, k, v, scale=SCALE)
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=SCALE, mask="causal")
    mx.eval(ours, want)
    assert ours.shape == want.shape and ours.dtype == want.dtype
    assert _rel(ours, want) < 4e-3


@pytest.mark.parametrize("kv_heads,gqa", [(4, 6), (2, 12), (4, 4), (1, 16)])
@pytest.mark.parametrize("rows,total", [(70, 70), (64, 300)])
def test_other_head_groupings(kv_heads, gqa, rows, total):
    """The 27B packs (24 query heads on 4), 24 on 2, and the other groupings."""

    q, k, v = _case(rows, total, mx.bfloat16, seed=7, kv_heads=kv_heads, gqa=gqa)
    assert attn.supported(q, k, v)
    ours = attn.causal_attention(q, k, v, scale=SCALE)
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=SCALE, mask="causal")
    mx.eval(ours, want)
    assert _rel(ours, want) < 4e-3


def test_the_layouts_a_prefill_forward_passes():
    """Q as the transposed view of [1, S, H, D]; K and V as the valid slice of
    a cache buffer with spare capacity."""

    mx.random.seed(3)
    rows, history, capacity = 96, 160, 512
    q_rows = (mx.random.normal((1, rows, 16, 256)) * 0.5).astype(mx.bfloat16)
    q = q_rows.transpose(0, 2, 1, 3)
    k_buf = (mx.random.normal((1, 2, capacity, 256)) * 0.5).astype(mx.bfloat16)
    v_buf = (mx.random.normal((1, 2, capacity, 256)) * 0.5).astype(mx.bfloat16)
    mx.eval(q, k_buf, v_buf)
    k = k_buf[:, :, : history + rows]
    v = v_buf[:, :, : history + rows]
    ours = attn.causal_attention(q, k, v, scale=SCALE)
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=SCALE, mask="causal")
    mx.eval(ours, want)
    assert _rel(ours, want) < 4e-3


def test_the_checked_entry_serves_and_counts(monkeypatch):
    monkeypatch.setattr(attn, "_CHECKED", {})
    monkeypatch.setattr(attn, "_STATS", dict.fromkeys(attn._STATS, 0))
    q, k, v = _case(64, 128, mx.bfloat16, seed=5)
    first = attn.prefill_attention(q, k, v, scale=SCALE)
    second = attn.prefill_attention(q, k, v, scale=SCALE)
    mx.eval(first, second)
    assert attn.stats()["checks"] == 1 and attn.stats()["calls"] == 2
    assert attn.stats()["check_failures"] == 0
    # Layouts it does not cover go to MLX's call.
    assert attn.prefill_attention(q[:, :10], k, v, scale=SCALE) is None  # 5 heads a KV head
    assert attn.prefill_attention(q.astype(mx.float32), k, v, scale=SCALE) is None
