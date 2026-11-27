"""Issue #506 regression & synthetic GPU parity tests for packed-GQA verify routing."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

import mtplx.attention_split as attention_split
from mtplx.attention_split import (
    _DEFAULT_GQA_PACKED_SDPA_THRESHOLD,
    _NON_NAX_GQA_PACKED_SDPA_THRESHOLD,
    configure_split_full_attention,
)
from mtplx.graphbank import TensorOffsetKVCache
from mtplx.kernels import sdpa_gqa_packed
from mtplx.nax_detect import nax_available

METAL = mx.metal.is_available()


class _SyntheticGatedAttention(nn.Module):
    """Minimal Qwen3.8-style gated full-attention layer for split_call parity."""

    def __init__(
        self,
        *,
        dim: int = 256,
        num_heads: int = 24,
        num_kv_heads: int = 4,
        head_dim: int = 256,
        dtype=mx.bfloat16,
    ) -> None:
        super().__init__()
        self.num_attention_heads = num_heads
        self.num_key_value_heads = num_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.q_proj = nn.Linear(dim, 2 * num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(head_dim)
        self.k_norm = nn.RMSNorm(head_dim)
        self.rope = nn.RoPE(dims=head_dim, traditional=False, base=10000.0)
        self.set_dtype(dtype)

    def __call__(self, x, mask=None, cache=None):
        raise AssertionError("split_call hook must intercept __call__")


def _wrap_model(attn):
    layer = type("_Layer", (), {"is_linear": False, "self_attn": attn})()
    inner = type("_Inner", (), {"layers": [layer]})()
    return type("_Model", (), {"model": inner})()


def _delta(counts: dict[str, int], before: dict[str, int], key: str) -> int:
    return counts.get(key, 0) - before.get(key, 0)


def _clear_route_envs(monkeypatch) -> None:
    for key in (
        "MTPLX_SPLIT_FULL_ATTN",
        "MTPLX_VLLM_METAL_PAGED_ATTN",
        "MTPLX_SDPA_2PASS",
        "MTPLX_BLOCKWISE_ATTN",
        "MTPLX_GQA_PACKED_SDPA",
        "MTPLX_GQA_PACKED_SDPA_THRESHOLD",
        "MTPLX_GQA_PACKED_WIDE",
        "MTPLX_NAX_FLASH_ROUTE",
        "MTPLX_NAX_TILE_ROUTE",
        "MTPLX_FORCE_GPU_FAMILY_FALLBACK",
    ):
        monkeypatch.delenv(key, raising=False)


class _TinyProj:
    def __init__(self, out_dim: int, in_dim: int) -> None:
        self.weight = mx.zeros((out_dim, in_dim), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        return x @ self.weight.T


class _TinyNorm:
    def __init__(self, dim: int) -> None:
        self.weight = mx.ones((dim,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        return x


class _TinyGatedAttn:
    num_attention_heads = 2
    num_key_value_heads = 1
    scale = 0.5

    def __init__(self, in_dim: int = 8, head_dim: int = 4) -> None:
        self.q_proj = _TinyProj(2 * self.num_attention_heads * head_dim, in_dim)
        self.k_proj = _TinyProj(self.num_key_value_heads * head_dim, in_dim)
        self.v_proj = _TinyProj(self.num_key_value_heads * head_dim, in_dim)
        self.q_norm = _TinyNorm(head_dim)
        self.k_norm = _TinyNorm(head_dim)
        self.o_proj = lambda x: x

    def rope(self, x: mx.array, offset=0) -> mx.array:
        return x

    def __call__(self, x, mask=None, cache=None):
        return x


def test_live_threshold_env_override_applies_after_configure(monkeypatch) -> None:
    """Issue #506: MTPLX_GQA_PACKED_SDPA_THRESHOLD exported or changed after
    model load must take effect immediately instead of staying pinned to the
    load-time snapshot."""
    from mlx_lm.models.cache import KVCache

    _clear_route_envs(monkeypatch)
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "8192")
    monkeypatch.setenv("MTPLX_NAX_FLASH_ROUTE", "0")

    dispatched: list[tuple[int, int]] = []

    def fake_packed(*, queries, keys, values, offset, scale):
        dispatched.append((int(queries.shape[2]), int(keys.shape[2])))
        return mx.zeros_like(queries)

    monkeypatch.setattr(sdpa_gqa_packed, "sdpa_gqa_packed_tail", fake_packed)

    attn = _TinyGatedAttn()
    configure_split_full_attention(_wrap_model(attn))
    assert attn._mtplx_gqa_packed_sdpa_threshold == 8192

    bails = attention_split.gqa_packed_route_bail_counts
    engaged = attention_split.gqa_packed_route_engaged_counts
    bails_before = dict(bails)
    engaged_before = dict(engaged)

    # Below 8192 threshold: declines cleanly.
    attn(mx.zeros((1, 3, 8), dtype=mx.float32), mask=None, cache=KVCache())
    assert dispatched == []
    assert _delta(bails, bails_before, "capacity_below_threshold") == 1

    # Lower threshold via live env WITHOUT re-calling configure_split_full_attention.
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "256")
    attn(mx.zeros((1, 3, 8), dtype=mx.float32), mask=None, cache=KVCache())
    assert dispatched == [(3, 256)]
    assert _delta(engaged, engaged_before, "q3_cap256") == 1

    # Threshold "0" also applies cleanly (never treated as falsy/unset).
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "0")
    attn(mx.zeros((1, 4, 8), dtype=mx.float32), mask=None, cache=KVCache())
    assert dispatched == [(3, 256), (4, 256)]
    assert _delta(engaged, engaged_before, "q4_cap256") == 1

    # Live kill-switch disables the packed route without re-configuring.
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "0")
    attn(mx.zeros((1, 4, 8), dtype=mx.float32), mask=None, cache=KVCache())
    assert len(dispatched) == 2


def test_threshold_parsing_handles_blank_whitespace_auto_and_invalid(monkeypatch) -> None:
    _clear_route_envs(monkeypatch)
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")

    # Blank/whitespace falls back gracefully without ValueError.
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "   ")
    stats = configure_split_full_attention(_wrap_model(_TinyGatedAttn()))
    expected_default = (
        _DEFAULT_GQA_PACKED_SDPA_THRESHOLD
        if nax_available()
        else _NON_NAX_GQA_PACKED_SDPA_THRESHOLD
    )
    assert stats["gqa_packed_sdpa_threshold"] == expected_default

    # Non-integer garbage falls back gracefully.
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "not-a-number")
    stats_bad = configure_split_full_attention(_wrap_model(_TinyGatedAttn()))
    assert stats_bad["gqa_packed_sdpa_threshold"] == expected_default

    # Negative value clamps to 0.
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "-50")
    stats_neg = configure_split_full_attention(_wrap_model(_TinyGatedAttn()))
    assert stats_neg["gqa_packed_sdpa_threshold"] == 0

    # "auto" selects M1-M4 lower threshold (2048) when NAX is unavailable.
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "auto")
    stats_m1_m4 = configure_split_full_attention(_wrap_model(_TinyGatedAttn()))
    assert stats_m1_m4["gqa_packed_sdpa_threshold"] == _NON_NAX_GQA_PACKED_SDPA_THRESHOLD


def test_non_nax_m1_m4_default_threshold_engages_below_8k(monkeypatch) -> None:
    """On M1-M4 Macs (no NAX units), packed-GQA verify must engage at 2K-8K
    context instead of declining with capacity_below_threshold under the
    M5-tuned 8192 floor."""
    from mlx_lm.models.cache import KVCache

    _clear_route_envs(monkeypatch)
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    monkeypatch.setenv("MTPLX_NAX_FLASH_ROUTE", "0")

    dispatched: list[tuple[int, int]] = []

    def fake_packed(*, queries, keys, values, offset, scale):
        dispatched.append((int(queries.shape[2]), int(keys.shape[2])))
        return mx.zeros_like(queries)

    monkeypatch.setattr(sdpa_gqa_packed, "sdpa_gqa_packed_tail", fake_packed)

    attn = _TinyGatedAttn()
    stats = configure_split_full_attention(_wrap_model(attn))
    assert stats["gqa_packed_sdpa_threshold"] == _NON_NAX_GQA_PACKED_SDPA_THRESHOLD

    cache = KVCache()
    cache.keys = mx.zeros((1, 1, 4096, 4), dtype=mx.float32)
    cache.values = mx.zeros((1, 1, 4096, 4), dtype=mx.float32)
    cache.offset = 3000

    bails = attention_split.gqa_packed_route_bail_counts
    bails_before = dict(bails)
    attn(mx.zeros((1, 4, 8), dtype=mx.float32), mask="causal", cache=cache)
    assert dispatched == [(4, 4096)]
    assert _delta(bails, bails_before, "capacity_below_threshold") == 0


def test_bounds_oob_and_non_dense_safety_guards_remain_intact(monkeypatch) -> None:
    """Even with MTPLX_GQA_PACKED_SDPA_THRESHOLD=0, invalid offsets, tuple
    quantized caches, 1D masks, and batch>1 must decline safely without OOB
    reads, NaN, or crashes."""
    _clear_route_envs(monkeypatch)
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "0")
    monkeypatch.setenv("MTPLX_NAX_FLASH_ROUTE", "0")

    called = {"n": 0}

    def must_not_run(**kwargs):
        called["n"] += 1
        raise AssertionError("packed kernel must not dispatch on invalid bounds")

    monkeypatch.setattr(sdpa_gqa_packed, "sdpa_gqa_packed_tail", must_not_run)

    attn = _TinyGatedAttn()
    configure_split_full_attention(_wrap_model(attn))

    bails = attention_split.gqa_packed_route_bail_counts

    # 1) offset < q_len (would produce NaN in Metal kernel if dispatched)
    class _ShortOffsetCache:
        def __init__(self):
            self.keys = mx.zeros((1, 1, 256, 4), dtype=mx.float32)
            self.values = mx.zeros((1, 1, 256, 4), dtype=mx.float32)
            self.offset = 2  # smaller than q_len=4

        def update_and_fetch(self, k, v):
            return self.keys[:, :, : self.offset, :], self.values[:, :, : self.offset, :]

    before = dict(bails)
    out = attn(mx.zeros((1, 4, 8), dtype=mx.float32), mask=None, cache=_ShortOffsetCache())
    assert out.shape == (1, 4, 8)
    assert _delta(bails, before, "offset_out_of_bounds") == 1

    # 2) offset > capacity (OOB guard)
    class _OOBOffsetCache:
        def __init__(self):
            self.keys = mx.zeros((1, 1, 256, 4), dtype=mx.float32)
            self.values = mx.zeros((1, 1, 256, 4), dtype=mx.float32)
            self.offset = 512  # exceeds capacity 256

        def update_and_fetch(self, k, v):
            return self.keys, self.values

    before = dict(bails)
    out = attn(mx.zeros((1, 4, 8), dtype=mx.float32), mask=None, cache=_OOBOffsetCache())
    assert out.shape == (1, 4, 8)
    assert _delta(bails, before, "offset_out_of_bounds") == 1

    # 3) QuantizedKVCache-style tuple keys/values (must not crash on .shape)
    class _TupleKVCache:
        def __init__(self):
            self.keys = (mx.zeros((1, 1, 256, 4)), mx.ones((1, 1, 256, 1)))
            self.values = (mx.zeros((1, 1, 256, 4)), mx.ones((1, 1, 256, 1)))
            self.offset = 16

        def update_and_fetch(self, k, v):
            return mx.zeros((1, 1, 16, 4), dtype=mx.float32), mx.zeros((1, 1, 16, 4), dtype=mx.float32)

    before = dict(bails)
    out = attn(mx.zeros((1, 4, 8), dtype=mx.float32), mask=None, cache=_TupleKVCache())
    assert out.shape == (1, 4, 8)
    assert _delta(bails, before, "kv_buffers_none") == 1

    # 3b) Explicit keys=None cache must bail with kv_buffers_none.
    class _NoneKeysCache:
        def __init__(self):
            self.keys = None
            self.values = None
            self.offset = 4

        def update_and_fetch(self, k, v):
            return mx.zeros((1, 1, 4, 4), dtype=mx.float32), mx.zeros((1, 1, 4, 4), dtype=mx.float32)

    before = dict(bails)
    out = attn(mx.zeros((1, 4, 8), dtype=mx.float32), mask=None, cache=_NoneKeysCache())
    assert out.shape == (1, 4, 8)
    assert _delta(bails, before, "kv_buffers_none") == 1

    # 3c) Mismatched array mask shape must bail with mask_shape_mismatch.
    from mlx_lm.models.cache import KVCache

    before = dict(bails)
    c_mask = KVCache()
    # Direct mask of shape (1, 1, 4, 16) won't match capacity 256 -> mask_shape_mismatch
    bad_mask = mx.ones((4, 16), dtype=mx.bool_)
    # Use a 4-row cache where fetched keys have length 4 so stock SDPA needs matching mask
    c_mask.keys = mx.zeros((1, 1, 256, 4), dtype=mx.float32)
    c_mask.values = mx.zeros((1, 1, 256, 4), dtype=mx.float32)
    c_mask.offset = 12
    out = attn(mx.zeros((1, 4, 8), dtype=mx.float32), mask=bad_mask, cache=c_mask)
    assert out.shape == (1, 4, 8)
    assert _delta(bails, before, "mask_shape_mismatch") == 1

    # 4) Batch size > 1 must decline with kv_layout_mismatch
    before = dict(bails)
    c_batch = KVCache()
    out = attn(mx.zeros((2, 4, 8), dtype=mx.float32), mask=None, cache=c_batch)
    assert out.shape == (2, 4, 8)
    assert _delta(bails, before, "kv_layout_mismatch") == 1

    assert called["n"] == 0


@pytest.mark.skipif(not METAL, reason="requires Metal GPU")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("q_len", [2, 3, 4, 5, 8])
def test_gpu_parity_packed_gqa_verify_via_split_call_m1_m4_rehearsal(
    monkeypatch, dtype, q_len
) -> None:
    """Synthetic MLX GPU parity test through the real attention_split hook on
    Qwen3.8-27B geometry (24 Q / 4 KV, head_dim=256) under M1-M4 rehearsal
    (MTPLX_FORCE_GPU_FAMILY_FALLBACK=1) at 2.5K context — verifies packed-GQA
    dispatches and matches stock fused SDPA cleanly."""
    from mlx_lm.models.cache import KVCache

    _clear_route_envs(monkeypatch)
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    monkeypatch.setenv("MTPLX_NAX_FLASH_ROUTE", "0")

    mx.random.seed(100 + q_len)
    dim, hq, hk, d = 128, 24, 4, 256
    attn_packed = _SyntheticGatedAttention(
        dim=dim, num_heads=hq, num_kv_heads=hk, head_dim=d, dtype=dtype
    )
    attn_stock = _SyntheticGatedAttention(
        dim=dim, num_heads=hq, num_kv_heads=hk, head_dim=d, dtype=dtype
    )
    attn_stock.update(attn_packed.parameters())
    mx.eval(attn_packed.parameters(), attn_stock.parameters())

    # Configure stock reference with packed route OFF.
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "0")
    monkeypatch.setenv("MTPLX_SPLIT_FULL_ATTN", "1")
    monkeypatch.setenv("MTPLX_SPLIT_FULL_ATTN_THRESHOLD", "999999")
    configure_split_full_attention(_wrap_model(attn_stock))

    # Configure packed route ON with unset threshold -> M1-M4 default 2048.
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.delenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", raising=False)
    stats = configure_split_full_attention(_wrap_model(attn_packed))
    assert stats["gqa_packed_sdpa_threshold"] == _NON_NAX_GQA_PACKED_SDPA_THRESHOLD

    prefix = 2051
    capacity = 2304
    init_k = (mx.random.normal((1, hk, capacity, d)) * 0.25).astype(dtype)
    init_v = (mx.random.normal((1, hk, capacity, d)) * 0.25).astype(dtype)
    x = (mx.random.normal((1, q_len, dim)) * 0.25).astype(dtype)
    mx.eval(init_k, init_v, x)

    cache_packed = KVCache()
    cache_packed.keys = mx.array(init_k)
    cache_packed.values = mx.array(init_v)
    cache_packed.offset = prefix

    cache_stock = KVCache()
    cache_stock.keys = mx.array(init_k)
    cache_stock.values = mx.array(init_v)
    cache_stock.offset = prefix

    engaged = attention_split.gqa_packed_route_engaged_counts
    before_engaged = dict(engaged)

    out_packed = attn_packed(x, mask="causal", cache=cache_packed)
    out_stock = attn_stock(x, mask="causal", cache=cache_stock)
    mx.eval(out_packed, out_stock)

    assert attn_packed._mtplx_gqa_packed_sdpa_calls == 1
    assert _delta(engaged, before_engaged, f"q{q_len}_cap2048") == 1
    assert bool(mx.all(mx.isfinite(out_packed)).item())

    max_diff = float(
        mx.max(mx.abs(out_packed.astype(mx.float32) - out_stock.astype(mx.float32))).item()
    )
    tol = 2e-2 if dtype == mx.bfloat16 else 5e-3
    assert max_diff <= tol, f"dtype={dtype} q_len={q_len} max_diff={max_diff}"


@pytest.mark.skipif(not METAL, reason="requires Metal GPU")
def test_gpu_parity_tensor_offset_kv_cache_live_threshold_override(monkeypatch) -> None:
    """Verify TensorOffsetKVCache (array offset + capacity-wide bool mask)
    dispatches packed-GQA with a live MTPLX_GQA_PACKED_SDPA_THRESHOLD override
    and matches eager stock SDPA numerically."""
    from mlx_lm.models.cache import KVCache

    _clear_route_envs(monkeypatch)
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    monkeypatch.setenv("MTPLX_NAX_FLASH_ROUTE", "0")
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "16384")

    mx.random.seed(506)
    dim, hq, hk, d, q_len = 128, 24, 4, 256, 4
    attn = _SyntheticGatedAttention(
        dim=dim, num_heads=hq, num_kv_heads=hk, head_dim=d, dtype=mx.bfloat16
    )
    attn_ref = _SyntheticGatedAttention(
        dim=dim, num_heads=hq, num_kv_heads=hk, head_dim=d, dtype=mx.bfloat16
    )
    attn_ref.update(attn.parameters())
    mx.eval(attn.parameters(), attn_ref.parameters())

    configure_split_full_attention(_wrap_model(attn))
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "0")
    monkeypatch.setenv("MTPLX_SPLIT_FULL_ATTN", "1")
    monkeypatch.setenv("MTPLX_SPLIT_FULL_ATTN_THRESHOLD", "999999")
    configure_split_full_attention(_wrap_model(attn_ref))

    # Re-enable and lower threshold LIVE after configure.
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "1024")

    prefix, capacity = 1200, 1536
    init_k = (mx.random.normal((1, hk, capacity, d)) * 0.25).astype(mx.bfloat16)
    init_v = (mx.random.normal((1, hk, capacity, d)) * 0.25).astype(mx.bfloat16)
    x = (mx.random.normal((1, q_len, dim)) * 0.25).astype(mx.bfloat16)
    mx.eval(init_k, init_v, x)

    to_cache = TensorOffsetKVCache(mx.array(init_k), mx.array(init_v), prefix)
    mask = to_cache.make_mask(q_len)

    ref_cache = KVCache()
    ref_cache.keys = mx.array(init_k)
    ref_cache.values = mx.array(init_v)
    ref_cache.offset = prefix

    out_packed = attn(x, mask=mask, cache=to_cache)
    out_ref = attn_ref(x, mask="causal", cache=ref_cache)
    mx.eval(out_packed, out_ref)

    assert attn._mtplx_gqa_packed_sdpa_calls == 1
    assert bool(mx.all(mx.isfinite(out_packed)).item())
    max_diff = float(
        mx.max(mx.abs(out_packed.astype(mx.float32) - out_ref.astype(mx.float32))).item()
    )
    assert max_diff <= 2e-2, f"TensorOffsetKVCache packed parity diff={max_diff}"


def test_custom_bool_mask_matching_shape_never_dispatches_packed_gqa(monkeypatch) -> None:
    """A caller-supplied bool mask with matching (q_len, packed_capacity) shape
    (e.g. excluding prefix positions or sliding window) must NOT be assumed
    equivalent to tail-causal; packed-GQA must decline and fall back to stock SDPA."""
    _clear_route_envs(monkeypatch)
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "0")
    monkeypatch.setenv("MTPLX_NAX_FLASH_ROUTE", "0")

    dispatched: list[int] = []

    def fake_packed(*, queries, keys, values, offset, scale):
        dispatched.append(int(queries.shape[2]))
        return mx.zeros_like(queries)

    monkeypatch.setattr(sdpa_gqa_packed, "sdpa_gqa_packed_tail", fake_packed)

    attn = _TinyGatedAttn()
    configure_split_full_attention(_wrap_model(attn))

    capacity, prefix, q_len = 64, 32, 4
    to_cache = TensorOffsetKVCache(
        mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
        mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
        prefix,
    )
    bails = attention_split.gqa_packed_route_bail_counts

    # 1) Custom caller-supplied bool mask with identical shape (4, 64) excluding col 0.
    rinds = mx.arange(capacity)
    linds = mx.array([prefix], dtype=mx.int32) + mx.arange(q_len)
    custom_mask = (linds[:, None] >= rinds[None, :]) & (rinds[None, :] > 0)
    assert custom_mask.shape == (q_len, capacity) and custom_mask.dtype == mx.bool_
    before = dict(bails)
    attn(mx.zeros((1, q_len, 8), dtype=mx.float32), mask=custom_mask, cache=to_cache)
    assert dispatched == []
    assert _delta(bails, before, "mask_unproven_semantics") == 1

    # 2) Windowed mask from make_mask(..., window_size=8) also has shape (4, 64) and must decline.
    windowed_mask = to_cache.make_mask(q_len, window_size=8)
    assert windowed_mask.shape == (q_len, capacity) and windowed_mask.dtype == mx.bool_
    before = dict(bails)
    attn(mx.zeros((1, q_len, 8), dtype=mx.float32), mask=windowed_mask, cache=to_cache)
    assert dispatched == []
    assert _delta(bails, before, "mask_unproven_semantics") == 1

    # 3) Proven tail-causal mask from TensorOffsetKVCache.make_mask(q_len) IS accepted.
    proven_mask = to_cache.make_mask(q_len)
    assert attention_split.is_proven_tail_causal_mask(proven_mask, q_len=q_len, capacity=capacity)
    attn(mx.zeros((1, q_len, 8), dtype=mx.float32), mask=proven_mask, cache=to_cache)
    assert dispatched == [q_len]

    # 4) Provenance check stays trace-safe inside mx.compile (zero host reads).
    traced_results: list[tuple[bool, bool]] = []

    @mx.compile
    def compiled_probe(off):
        c = TensorOffsetKVCache(
            mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
            mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
            off,
        )
        m_good = c.make_mask(q_len)
        m_bad = m_good & (mx.arange(capacity)[None, :] > 0)
        traced_results.append(
            (
                attention_split.is_proven_tail_causal_mask(m_good, q_len=q_len, capacity=capacity),
                attention_split.is_proven_tail_causal_mask(m_bad, q_len=q_len, capacity=capacity),
            )
        )
        return m_good

    mx.eval(compiled_probe(mx.array([prefix], dtype=mx.int32)))
    assert traced_results == [(True, False)]


def test_proven_tail_causal_mask_rejects_wrong_offset_cross_cache_and_inplace_mutation(
    monkeypatch,
) -> None:
    """Provenance must bind each mask to its cache (or linked sibling group),
    exact pre-update offset epoch, and unmutated graph:
    - stale mask reused after cache update / trim / offset change is rejected;
    - mask created on a different cache with matching dimensions & offset is rejected;
    - linked sibling layers in one promoted model cache share a mask at the same epoch;
    - in-place mutation (`mask[:, 0] = False`) is detected zero-sync (eager & compiled)."""
    _clear_route_envs(monkeypatch)
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "0")
    monkeypatch.setenv("MTPLX_NAX_FLASH_ROUTE", "0")

    dispatched: list[int] = []

    def fake_packed(*, queries, keys, values, offset, scale):
        dispatched.append(int(queries.shape[2]))
        return mx.zeros_like(queries)

    monkeypatch.setattr(sdpa_gqa_packed, "sdpa_gqa_packed_tail", fake_packed)

    attn = _TinyGatedAttn()
    configure_split_full_attention(_wrap_model(attn))

    capacity, prefix, q_len = 64, 32, 4
    bails = attention_split.gqa_packed_route_bail_counts

    def _make_cache(off: int) -> TensorOffsetKVCache:
        return TensorOffsetKVCache(
            mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
            mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
            off,
        )

    # 1) Wrong-offset / stale mask after cache advances via forward or offset setter or trim.
    c1 = _make_cache(prefix)
    stale_mask = c1.make_mask(q_len)
    # First call at matching offset epoch succeeds.
    attn(mx.zeros((1, q_len, 8), dtype=mx.float32), mask=stale_mask, cache=c1)
    assert dispatched == [q_len]
    # Reusing the same mask after c1 advanced to prefix + q_len MUST fail provenance.
    dispatched.clear()
    before = dict(bails)
    assert not attention_split.is_proven_tail_causal_mask(
        stale_mask, q_len=q_len, capacity=capacity, cache=c1
    )
    attn(mx.zeros((1, q_len, 8), dtype=mx.float32), mask=stale_mask, cache=c1)
    assert dispatched == []
    assert _delta(bails, before, "mask_unproven_semantics") == 1

    # Changing offset via setter or trim or direct cache[2] swap invalidates an existing mask.
    c_off = _make_cache(prefix)
    m_off = c_off.make_mask(q_len)
    c_off.offset = prefix + 8
    assert not attention_split.is_proven_tail_causal_mask(
        m_off, q_len=q_len, capacity=capacity, cache=c_off
    )
    before = dict(bails)
    attn(mx.zeros((1, q_len, 8), dtype=mx.float32), mask=m_off, cache=c_off)
    assert dispatched == []
    assert _delta(bails, before, "mask_unproven_semantics") == 1

    c_trim = _make_cache(prefix)
    m_trim = c_trim.make_mask(q_len)
    c_trim.trim(4)
    assert not attention_split.is_proven_tail_causal_mask(
        m_trim, q_len=q_len, capacity=capacity, cache=c_trim
    )

    c_direct = _make_cache(prefix)
    m_direct = c_direct.make_mask(q_len)
    c_direct.cache[2] = mx.array(prefix + 4, dtype=mx.int32)
    assert not attention_split.is_proven_tail_causal_mask(
        m_direct, q_len=q_len, capacity=capacity, cache=c_direct
    )

    # 2) Cross-cache mask with identical dimensions AND identical offset MUST fail provenance.
    c_a = _make_cache(prefix)
    c_b = _make_cache(prefix)
    m_from_a = c_a.make_mask(q_len)
    assert attention_split.is_proven_tail_causal_mask(
        m_from_a, q_len=q_len, capacity=capacity, cache=c_a
    )
    assert not attention_split.is_proven_tail_causal_mask(
        m_from_a, q_len=q_len, capacity=capacity, cache=c_b
    )
    before = dict(bails)
    attn(mx.zeros((1, q_len, 8), dtype=mx.float32), mask=m_from_a, cache=c_b)
    assert dispatched == []
    assert _delta(bails, before, "mask_unproven_semantics") == 1

    # 3) Linked sibling layers in one promoted model cache share fa_mask at matching epoch.
    sib_0 = _make_cache(prefix)
    sib_1 = _make_cache(prefix)
    attention_split.link_cache_mask_group([sib_0, sib_1])
    shared_mask = sib_0.make_mask(q_len)
    attn(mx.zeros((1, q_len, 8), dtype=mx.float32), mask=shared_mask, cache=sib_0)
    attn(mx.zeros((1, q_len, 8), dtype=mx.float32), mask=shared_mask, cache=sib_1)
    assert dispatched == [q_len, q_len]
    # Reusing shared_mask on sib_1 after it already advanced MUST fail.
    dispatched.clear()
    before = dict(bails)
    attn(mx.zeros((1, q_len, 8), dtype=mx.float32), mask=shared_mask, cache=sib_1)
    assert dispatched == []
    assert _delta(bails, before, "mask_unproven_semantics") == 1

    # 4) In-place mutation (mask[:, 0] = False) is rejected zero-sync (eager & compiled).
    c_mut = _make_cache(prefix)
    m_mut = c_mut.make_mask(q_len)
    assert attention_split.is_proven_tail_causal_mask(
        m_mut, q_len=q_len, capacity=capacity, cache=c_mut
    )
    m_mut[:, 0] = False
    assert not attention_split.is_proven_tail_causal_mask(
        m_mut, q_len=q_len, capacity=capacity, cache=c_mut
    )
    before = dict(bails)
    attn(mx.zeros((1, q_len, 8), dtype=mx.float32), mask=m_mut, cache=c_mut)
    assert dispatched == []
    assert _delta(bails, before, "mask_unproven_semantics") == 1

    compiled_seen: list[tuple[bool, bool, bool]] = []

    @mx.compile
    def compiled_mutation_check(off):
        cc = TensorOffsetKVCache(
            mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
            mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
            off,
        )
        other = TensorOffsetKVCache(
            mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
            mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
            off,
        )
        mk = cc.make_mask(q_len)
        ok_before = attention_split.is_proven_tail_causal_mask(
            mk, q_len=q_len, capacity=capacity, cache=cc
        )
        ok_other = attention_split.is_proven_tail_causal_mask(
            mk, q_len=q_len, capacity=capacity, cache=other
        )
        mk[:, 0] = False
        ok_after = attention_split.is_proven_tail_causal_mask(
            mk, q_len=q_len, capacity=capacity, cache=cc
        )
        compiled_seen.append((ok_before, ok_other, ok_after))
        return mk

    with mx.stream(mx.cpu):
        mx.eval(compiled_mutation_check(mx.array([prefix], dtype=mx.int32)))
    assert compiled_seen == [(True, False, False)]


@pytest.mark.skipif(not METAL, reason="requires Metal GPU")
def test_custom_bool_mask_exclusions_are_preserved_numerically(monkeypatch) -> None:
    """Same-shape custom bool mask excluding a high-norm prefix token must match stock SDPA
    (never silently routed to packed-GQA which ignores custom mask exclusions)."""
    _clear_route_envs(monkeypatch)
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "0")
    monkeypatch.setenv("MTPLX_NAX_FLASH_ROUTE", "0")

    mx.random.seed(909)
    dim, hq, hk, d, q_len = 64, 24, 4, 256, 4
    attn = _SyntheticGatedAttention(
        dim=dim, num_heads=hq, num_kv_heads=hk, head_dim=d, dtype=mx.bfloat16
    )
    attn_ref = _SyntheticGatedAttention(
        dim=dim, num_heads=hq, num_kv_heads=hk, head_dim=d, dtype=mx.bfloat16
    )
    attn_ref.update(attn.parameters())
    mx.eval(attn.parameters(), attn_ref.parameters())

    configure_split_full_attention(_wrap_model(attn))
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "0")
    monkeypatch.setenv("MTPLX_SPLIT_FULL_ATTN", "1")
    monkeypatch.setenv("MTPLX_SPLIT_FULL_ATTN_THRESHOLD", "999999")
    configure_split_full_attention(_wrap_model(attn_ref))

    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "0")

    prefix, capacity = 64, 128
    init_k = (mx.random.normal((1, hk, capacity, d)) * 0.25).astype(mx.bfloat16)
    init_v = (mx.random.normal((1, hk, capacity, d)) * 0.25).astype(mx.bfloat16)
    # Plant a massive sentinel value at position 0 that custom_mask excludes.
    init_v[:, :, 0, :] = mx.array(50.0, dtype=mx.bfloat16)
    x = (mx.random.normal((1, q_len, dim)) * 0.25).astype(mx.bfloat16)
    mx.eval(init_k, init_v, x)

    c1 = TensorOffsetKVCache(mx.array(init_k), mx.array(init_v), prefix)
    c2 = TensorOffsetKVCache(mx.array(init_k), mx.array(init_v), prefix)
    rinds = mx.arange(capacity)
    linds = mx.array([prefix], dtype=mx.int32) + mx.arange(q_len)
    custom_mask = (linds[:, None] >= rinds[None, :]) & (rinds[None, :] > 0)

    out_guarded = attn(x, mask=custom_mask, cache=c1)
    out_stock = attn_ref(x, mask=custom_mask, cache=c2)
    mx.eval(out_guarded, out_stock)

    assert attn._mtplx_gqa_packed_sdpa_calls == 0
    assert bool(mx.array_equal(out_guarded.view(mx.uint16), out_stock.view(mx.uint16)).item())


def test_linked_siblings_with_mismatched_offsets_reject_shared_mask(monkeypatch) -> None:
    """Linked sibling caches with equal group & epoch=0 but DIFFERENT offsets
    (e.g. 16 vs 32) must NOT share a mask — dispatching packed-GQA on the
    offset-32 sibling would read up to end offset 34 while the mask was built
    for offset 16."""
    _clear_route_envs(monkeypatch)
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "0")
    monkeypatch.setenv("MTPLX_NAX_FLASH_ROUTE", "0")

    dispatched: list[int] = []

    def fake_packed(*, queries, keys, values, offset, scale):
        dispatched.append(int(offset.item()) if isinstance(offset, mx.array) else int(offset))
        return mx.zeros_like(queries)

    monkeypatch.setattr(sdpa_gqa_packed, "sdpa_gqa_packed_tail", fake_packed)

    attn = _TinyGatedAttn()
    configure_split_full_attention(_wrap_model(attn))
    bails = attention_split.gqa_packed_route_bail_counts

    capacity, q_len = 64, 2
    sib_16 = TensorOffsetKVCache(
        mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
        mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
        16,
    )
    sib_32 = TensorOffsetKVCache(
        mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
        mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
        32,
    )
    attention_split.link_cache_mask_group([sib_16, sib_32])
    assert sib_16._mtplx_mask_epoch == sib_32._mtplx_mask_epoch == 0

    mask_16 = sib_16.make_mask(q_len)
    assert attention_split.is_proven_tail_causal_mask(
        mask_16, q_len=q_len, capacity=capacity, cache=sib_16
    )
    assert not attention_split.is_proven_tail_causal_mask(
        mask_16, q_len=q_len, capacity=capacity, cache=sib_32
    )

    before = dict(bails)
    attn(mx.zeros((1, q_len, 8), dtype=mx.float32), mask=mask_16, cache=sib_32)
    assert dispatched == [], "must never dispatch packed-GQA on misaligned sibling offset 32->34"
    assert _delta(bails, before, "mask_unproven_semantics") == 1

    # Linked siblings sharing the same traced offset array inside mx.compile still pass.
    compiled_sibling_ok: list[bool] = []

    @mx.compile
    def compiled_shared_offset(off):
        s0 = TensorOffsetKVCache(
            mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
            mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
            off,
        )
        s1 = TensorOffsetKVCache(
            mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
            mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
            off,
        )
        attention_split.link_cache_mask_group([s0, s1])
        mk = s0.make_mask(q_len)
        compiled_sibling_ok.append(
            attention_split.is_proven_tail_causal_mask(
                mk, q_len=q_len, capacity=capacity, cache=s1
            )
        )
        return mk

    with mx.stream(mx.cpu):
        mx.eval(compiled_shared_offset(mx.array([16], dtype=mx.int32)))
    assert compiled_sibling_ok == [True]

    # Real multi-layer CompiledVerifyBank / promote_kv_cache_offsets layout:
    # sibling caches linked outside the trace with identical concrete offsets
    # receive DISTINCT per-layer tracer offset leaves inside mx.compile +
    # compiled_step_body() and MUST still pass provenance (otherwise 15/16
    # full-attention layers silently bail out of packed-GQA verify!).
    from mtplx.compile_state import compiled_step_body

    s_layer0 = TensorOffsetKVCache(
        mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
        mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
        mx.array([16], dtype=mx.int32),
    )
    s_layer1 = TensorOffsetKVCache(
        mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
        mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
        mx.array([16], dtype=mx.int32),
    )
    attention_split.link_cache_mask_group([s_layer0, s_layer1])
    compiled_distinct_leaf_ok: list[tuple[bool, bool]] = []

    @mx.compile
    def compiled_distinct_per_layer_offsets(off0, off1):
        s_layer0.cache[2] = off0
        s_layer1.cache[2] = off1
        with compiled_step_body():
            mk = s_layer0.make_mask(q_len)
            ok0 = attention_split.is_proven_tail_causal_mask(
                mk, q_len=q_len, capacity=capacity, cache=s_layer0
            )
            ok1 = attention_split.is_proven_tail_causal_mask(
                mk, q_len=q_len, capacity=capacity, cache=s_layer1
            )
            compiled_distinct_leaf_ok.append((ok0, ok1))
        return mk

    with mx.stream(mx.cpu):
        mx.eval(
            compiled_distinct_per_layer_offsets(
                mx.array([16], dtype=mx.int32),
                mx.array([16], dtype=mx.int32),
            )
        )
    assert compiled_distinct_leaf_ok == [(True, True)]

    # Distinct tracer leaves on siblings linked with MISMATCHED concrete offsets
    # (16 vs 32) MUST STILL fail provenance inside mx.compile + compiled_step_body().
    bad_0 = TensorOffsetKVCache(
        mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
        mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
        mx.array([16], dtype=mx.int32),
    )
    bad_1 = TensorOffsetKVCache(
        mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
        mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
        mx.array([32], dtype=mx.int32),
    )
    attention_split.link_cache_mask_group([bad_0, bad_1])
    compiled_mismatched_ok: list[tuple[bool, bool]] = []

    @mx.compile
    def compiled_mismatched_per_layer_offsets(off0, off1):
        bad_0.cache[2] = off0
        bad_1.cache[2] = off1
        with compiled_step_body():
            mk = bad_0.make_mask(q_len)
            ok0 = attention_split.is_proven_tail_causal_mask(
                mk, q_len=q_len, capacity=capacity, cache=bad_0
            )
            ok1 = attention_split.is_proven_tail_causal_mask(
                mk, q_len=q_len, capacity=capacity, cache=bad_1
            )
            compiled_mismatched_ok.append((ok0, ok1))
        return mk

    with mx.stream(mx.cpu):
        mx.eval(
            compiled_mismatched_per_layer_offsets(
                mx.array([16], dtype=mx.int32),
                mx.array([32], dtype=mx.int32),
            )
        )
    assert compiled_mismatched_ok == [(True, False)]


def test_proven_tail_causal_mask_fails_closed_when_export_to_dot_fails(monkeypatch) -> None:
    """If mx.export_to_dot fails or returns None at registration time,
    mark_tail_causal_mask must NOT register the mask and
    is_proven_tail_causal_mask must return False (fail closed)."""
    _clear_route_envs(monkeypatch)
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "0")
    monkeypatch.setenv("MTPLX_NAX_FLASH_ROUTE", "0")

    dispatched: list[int] = []
    monkeypatch.setattr(
        sdpa_gqa_packed,
        "sdpa_gqa_packed_tail",
        lambda **kw: dispatched.append(int(kw["queries"].shape[2])) or mx.zeros_like(kw["queries"]),
    )

    attn = _TinyGatedAttn()
    configure_split_full_attention(_wrap_model(attn))
    bails = attention_split.gqa_packed_route_bail_counts

    capacity, q_len = 64, 4
    c = TensorOffsetKVCache(
        mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
        mx.zeros((1, 1, capacity, 4), dtype=mx.float32),
        32,
    )

    # 1) export_to_dot raising during registration fails closed.
    monkeypatch.setattr(
        mx,
        "export_to_dot",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("dot unavailable")),
    )
    mask_err = c.make_mask(q_len)
    assert id(mask_err) not in attention_split._TAIL_CAUSAL_MASK_REGISTRY
    assert not attention_split.is_proven_tail_causal_mask(
        mask_err, q_len=q_len, capacity=capacity, cache=c
    )
    before = dict(bails)
    attn(mx.zeros((1, q_len, 8), dtype=mx.float32), mask=mask_err, cache=c)
    assert dispatched == []
    assert _delta(bails, before, "mask_unproven_semantics") == 1

    # 2) export_to_dot producing empty graph (fingerprint None) also fails closed.
    monkeypatch.setattr(mx, "export_to_dot", lambda buf, *_a, **_kw: buf.write(""))
    mask_empty = c.make_mask(q_len)
    assert id(mask_empty) not in attention_split._TAIL_CAUSAL_MASK_REGISTRY
    assert not attention_split.is_proven_tail_causal_mask(
        mask_empty, q_len=q_len, capacity=capacity, cache=c
    )
