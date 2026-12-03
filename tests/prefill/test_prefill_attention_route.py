"""The 35B's attention layer takes the tensor-unit attention for wide prefill
forwards when MTPLX_PREFILL_ATTENTION_NAX=1, and the stock forward otherwise.

Through mlx-lm's Qwen3NextAttention behind MTPLX's attention router, with a
real KV cache: the switched-on output matches the stock forward to the class C
bound, the kernel's counters show it served, and narrow forwards, other phases
and the switch off keep the stock attention. Needs an M5-class GPU.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import KVCache
from mlx_lm.models.qwen3_next import Qwen3NextAttention

from mtplx.attention_context import attention_phase
from mtplx.attention_split import configure_split_full_attention
from mtplx.kernels import prefill_attention_nax as attn_kernel

pytestmark = pytest.mark.skipif(not attn_kernel.enabled(), reason="needs tensor units (M5 class)")


def _layer():
    mx.random.seed(11)
    args = SimpleNamespace(
        hidden_size=512,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        rms_norm_eps=1e-6,
        attention_bias=False,
        partial_rotary_factor=0.25,
        rope_theta=1_000_000.0,
        rope_scaling=None,
        max_position_embeddings=8192,
    )
    attn = Qwen3NextAttention(args)
    attn.set_dtype(mx.bfloat16)
    mx.eval(attn.parameters())
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(is_linear=False, self_attn=attn)]))
    configure_split_full_attention(model)
    return attn


def _rel(a, b):
    a = np.array(a.astype(mx.float32), dtype=np.float64)
    b = np.array(b.astype(mx.float32), dtype=np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2)))


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(attn_kernel, "_CHECKED", {})
    monkeypatch.setattr(attn_kernel, "_STATS", dict.fromkeys(attn_kernel._STATS, 0))
    for name in ("MTPLX_SPLIT_FULL_ATTN", "MTPLX_SDPA_2PASS", "MTPLX_GQA_PACKED_SDPA", "MTPLX_VLLM_METAL_PAGED_ATTN"):
        monkeypatch.delenv(name, raising=False)


def _forward(layer, x, *, history=None, phase="prefill"):
    cache = KVCache()
    if history is not None:
        with attention_phase("prefill"):
            layer(history, mask="causal", cache=cache)
    with attention_phase(phase):
        out = layer(x, mask="causal", cache=cache)
    mx.eval(out)
    return out


def test_switched_on_wide_prefill_takes_the_kernel(monkeypatch):
    layer = _layer()
    x = (mx.random.normal((1, 300, 512)) * 0.5).astype(mx.bfloat16)
    history = (mx.random.normal((1, 260, 512)) * 0.5).astype(mx.bfloat16)
    monkeypatch.delenv(attn_kernel.ENV, raising=False)
    stock = _forward(layer, x, history=history)
    assert attn_kernel.stats()["calls"] == 0
    monkeypatch.setenv(attn_kernel.ENV, "1")
    ours = _forward(layer, x, history=history)
    stats = attn_kernel.stats()
    assert stats["checks"] == 1 and stats["check_failures"] == 0
    assert stats["calls"] == 2  # the history forward and this one
    assert _rel(ours, stock) < 1e-2


def test_narrow_forwards_and_other_phases_keep_the_stock_attention(monkeypatch):
    layer = _layer()
    monkeypatch.setenv(attn_kernel.ENV, "1")
    narrow = (mx.random.normal((1, 64, 512)) * 0.5).astype(mx.bfloat16)
    wide = (mx.random.normal((1, 300, 512)) * 0.5).astype(mx.bfloat16)
    _forward(layer, narrow)
    _forward(layer, wide, phase="verify")
    assert attn_kernel.stats() == dict.fromkeys(attn_kernel._STATS, 0)
