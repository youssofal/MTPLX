"""q4 packed-quant kernel route: decision logic + direct paged contract.

q4 walks ``VllmMetalPagedKVCache``'s token-major quantized pages directly via
``sdpa_gqa_packed_tail_quant(..., token_major=True)`` (no head-major twin
buffer, no bf16 mirror). These tests pin the route decision, direct paged
storage exactness, dispatch plumbing, and zero-working-copy memory invariants.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from mtplx.attention_context import attention_phase
from mtplx.cache_state import VllmMetalPagedKVCache
from mtplx.kv_quant import PagedKVQuantConfig, quantize_symmetric

DIM = 128
KV_HEADS = 2
Q_HEADS = 8  # gqa 4


def _build_cache(
    mode: str = "q4",
    *,
    block_size: int = 16,
    num_blocks: int = 16,
) -> VllmMetalPagedKVCache:
    return VllmMetalPagedKVCache(
        block_size=block_size,
        num_blocks=num_blocks,
        kv_quant_config=PagedKVQuantConfig(mode),
    )


def _rows(count: int, seed: int, dim: int = DIM) -> tuple[mx.array, mx.array]:
    mx.random.seed(seed)
    keys = 0.5 * mx.random.normal((1, KV_HEADS, count, dim), dtype=mx.float16)
    values = 0.5 * mx.random.normal((1, KV_HEADS, count, dim), dtype=mx.float16)
    return keys, values


def _queries(q_len: int, seed: int, dim: int = DIM) -> mx.array:
    mx.random.seed(seed)
    return 0.3 * mx.random.normal((1, Q_HEADS, q_len, dim), dtype=mx.float16)


def _prefill(cache: VllmMetalPagedKVCache, count: int, seed: int) -> None:
    keys, values = _rows(count, seed)
    with attention_phase("prefill"):
        cache.update_without_fetch(keys, values)


# ---------------------------------------------------------------------------
# Route decision (pure logic, no kernel dispatch)
# ---------------------------------------------------------------------------


def test_q4_route_latches_kernel_above_threshold(monkeypatch):
    monkeypatch.setenv("MTPLX_KV_QUANT_2PASS_KERNEL", "1")
    monkeypatch.delenv("MTPLX_KV_QUANT_Q4_KERNEL", raising=False)
    monkeypatch.setenv("MTPLX_VLLM_METAL_PAGED_ATTN_2PASS_THRESHOLD", "64")

    cache = _build_cache("q4")
    _prefill(cache, 200, seed=11)
    decision = cache._kv_quant_route_decision(
        _queries(1, seed=12), sliding_window=-1
    )
    assert decision == "kernel"


def test_q4_route_latches_dequant_below_threshold(monkeypatch):
    monkeypatch.setenv("MTPLX_KV_QUANT_2PASS_KERNEL", "1")
    monkeypatch.setenv("MTPLX_VLLM_METAL_PAGED_ATTN_2PASS_THRESHOLD", "1024")

    cache = _build_cache("q4")
    _prefill(cache, 40, seed=21)
    decision = cache._kv_quant_route_decision(
        _queries(1, seed=22), sliding_window=-1
    )
    assert decision == "dequant"


@pytest.mark.parametrize(
    "env_name",
    ["MTPLX_KV_QUANT_2PASS_KERNEL", "MTPLX_KV_QUANT_Q4_KERNEL"],
)
def test_q4_route_respects_kill_switches(monkeypatch, env_name):
    monkeypatch.setenv("MTPLX_VLLM_METAL_PAGED_ATTN_2PASS_THRESHOLD", "64")
    monkeypatch.setenv(env_name, "0")

    cache = _build_cache("q4")
    _prefill(cache, 200, seed=31)
    decision = cache._kv_quant_route_decision(
        _queries(1, seed=32), sliding_window=-1
    )
    assert decision == "dequant"


def test_q4_route_refuses_sliding_window_and_bad_geometry(monkeypatch):
    monkeypatch.setenv("MTPLX_KV_QUANT_2PASS_KERNEL", "1")
    monkeypatch.setenv("MTPLX_VLLM_METAL_PAGED_ATTN_2PASS_THRESHOLD", "64")

    cache = _build_cache("q4")
    _prefill(cache, 200, seed=41)
    assert (
        cache._kv_quant_route_decision(_queries(1, seed=42), sliding_window=64)
        == "dequant"
    )
    # Ragged GQA: query heads not a multiple of kv heads.
    mx.random.seed(43)
    ragged = 0.3 * mx.random.normal((1, 7, 1, DIM), dtype=mx.float16)
    assert (
        cache._kv_quant_route_decision(ragged, sliding_window=-1) == "dequant"
    )

    # Head dim outside the packed-quant kernel's set.
    narrow = _build_cache("q4")
    keys, values = _rows(200, seed=44, dim=96)
    with attention_phase("prefill"):
        narrow.update_without_fetch(keys, values)
    assert (
        narrow._kv_quant_route_decision(
            _queries(1, seed=45, dim=96), sliding_window=-1
        )
        == "dequant"
    )


def test_packed_quant_static_blocks_from_ceiling():
    """Blocks derive from the STATIC ceiling (compiled bucket), clamped to
    capacity — the shape-stability contract of the compiled adapter."""
    from mtplx.kernels.sdpa_gqa_packed import _blocks_for_capacity
    from mtplx.kernels.sdpa_gqa_packed_quant import _static_blocks

    assert _static_blocks(131072, None) == _blocks_for_capacity(131072)
    assert _static_blocks(131072, 4096) == _blocks_for_capacity(4096)
    assert _static_blocks(2048, 131072) == _blocks_for_capacity(2048)  # clamp
    assert _static_blocks(2048, 0) == _blocks_for_capacity(1)  # floor
    for capacity, max_offset in ((64, 64), (32768, 8192), (262144, 32768)):
        blocks = _static_blocks(capacity, max_offset)
        assert blocks > 0 and blocks % 32 == 0


def test_packed_quant_safe_q_len_geometry_table():
    cache = _build_cache("q4")
    _prefill(cache, 32, seed=51)
    # Shipped-class geometry: supported, two-bank ceiling 8.
    assert cache._packed_quant_safe_q_len(query_heads=Q_HEADS) == 8
    # 24/4 (Qwen3.8-27B full-attn): 32 * 6 threads per group is legal.
    assert cache._packed_quant_safe_q_len(query_heads=KV_HEADS * 6) == 8
    # Ragged GQA refuses.
    assert cache._packed_quant_safe_q_len(query_heads=7) == 0
    # Unallocated cache refuses.
    fresh = _build_cache("q4")
    assert fresh._packed_quant_safe_q_len(query_heads=Q_HEADS) == 0


# ---------------------------------------------------------------------------
# Direct token-major quantized pages + zero duplicate working copy
# ---------------------------------------------------------------------------


def test_q4_pages_match_direct_quantization_across_trim_grow_reload(monkeypatch):
    monkeypatch.setenv("MTPLX_DYNAMIC_PAGED_KV", "1")
    cache = _build_cache("q4", block_size=4, num_blocks=16)
    k0, v0 = _rows(50, seed=61)
    with attention_phase("prefill"):
        cache.update_without_fetch(k0, v0)
    cache.trim(10)
    k_rep, v_rep = _rows(10, seed=62)
    k_grow, v_grow = _rows(30, seed=63)
    with attention_phase("decode_verify"):
        cache.update_without_fetch(k_rep, v_rep)
        cache.update_without_fetch(k_grow, v_grow)
    assert cache.grow_events >= 1
    k_all = mx.concatenate([k0[:, :, :40, :], k_rep, k_grow], axis=2)
    v_all = mx.concatenate([v0[:, :, :40, :], v_rep, v_grow], axis=2)
    dk, dks = quantize_symmetric(k_all, bits=4)
    dv, dvs = quantize_symmetric(v_all, bits=4)
    offset, heads = int(cache.offset), int(cache.key_cache.shape[2])
    for pages, expect, is_scale in (
        (cache.key_cache, dk, False),
        (cache.value_cache, dv, False),
        (cache.key_scale_cache, dks, True),
        (cache.value_scale_cache, dvs, True),
    ):
        got = pages.reshape(-1, heads, int(pages.shape[3]))[:offset].transpose(1, 0, 2)[None]
        mx.eval(got, expect)
        if is_scale:
            assert pages.dtype == mx.float32 and float(mx.abs(got - expect).max().item()) == 0.0
        else:
            assert int((got != expect).sum().item()) == 0
    assert cache.kv_quant_working_rows() == 0 and cache.kv_quant_bank_rebuilds == 0


def test_q4_live_decode_keeps_active_memory_at_single_copy_ratio(monkeypatch):
    if not mx.metal.is_available():
        pytest.skip("Metal is unavailable")
    monkeypatch.setenv("MTPLX_KV_QUANT_2PASS_KERNEL", "1")
    monkeypatch.setenv("MTPLX_KV_QUANT_Q4_KERNEL", "1")
    monkeypatch.setenv("MTPLX_VLLM_METAL_PAGED_ATTN_2PASS_THRESHOLD", "64")

    dim, kv_heads, q_heads, tokens = 256, 4, 24, 2048
    mx.random.seed(2026)
    cache = VllmMetalPagedKVCache(
        block_size=16, num_blocks=tokens // 16 + 4, kv_quant_config=PagedKVQuantConfig("q4")
    )
    k = 0.5 * mx.random.normal((1, kv_heads, tokens, dim), dtype=mx.bfloat16)
    v = 0.5 * mx.random.normal((1, kv_heads, tokens, dim), dtype=mx.bfloat16)
    with attention_phase("prefill"):
        cache.update_without_fetch(k, v)
    del k, v
    mx.eval(cache.key_cache, cache.value_cache, cache.key_scale_cache, cache.value_scale_cache)

    nbytes_before = int(cache.nbytes)
    assert nbytes_before / (cache.capacity * kv_heads * dim * 4) < 0.30
    mx.synchronize()
    mx.clear_cache()
    active_before = mx.get_active_memory()
    for _ in range(4):
        tk = 0.5 * mx.random.normal((1, kv_heads, 1, dim), dtype=mx.bfloat16)
        tv = 0.5 * mx.random.normal((1, kv_heads, 1, dim), dtype=mx.bfloat16)
        q = 0.3 * mx.random.normal((1, q_heads, 1, dim), dtype=mx.bfloat16)
        with attention_phase("ar_decode"):
            cache.update_without_fetch(tk, tv)
            out = cache.paged_attention(q, scale=dim**-0.5, mask="causal")
        assert out is not None
        mx.eval(out)
        del tk, tv, q, out
    mx.eval(cache.key_cache, cache.value_cache, cache.key_scale_cache, cache.value_scale_cache)
    mx.synchronize()
    mx.clear_cache()
    assert cache.kv_quant_kernel_calls == 4
    assert cache.kv_quant_working_rows() == 0
    assert int(cache.nbytes) == nbytes_before
    assert mx.get_active_memory() - active_before < nbytes_before // 4


# ---------------------------------------------------------------------------
# Dispatch plumbing (kernel monkeypatched: no Metal dispatch in this file)
# ---------------------------------------------------------------------------


def test_q4_kernel_dispatch_passes_pages_directly(monkeypatch):
    monkeypatch.setenv("MTPLX_KV_QUANT_2PASS_KERNEL", "1")
    monkeypatch.setenv("MTPLX_VLLM_METAL_PAGED_ATTN_2PASS_THRESHOLD", "64")

    cache = _build_cache("q4")
    _prefill(cache, 100, seed=98)
    nbytes_before = int(cache.nbytes)

    calls: list[dict] = []
    sentinel = mx.zeros((1, Q_HEADS, 1, DIM), dtype=mx.float16)

    def fake_kernel(**kwargs):
        calls.append(kwargs)
        return sentinel

    import mtplx.kernels.sdpa_gqa_packed_quant as quant_mod

    monkeypatch.setattr(
        quant_mod, "sdpa_gqa_packed_tail_quant", fake_kernel
    )

    out = cache._kv_quant_2pass_attention(
        _queries(1, seed=99),
        scale=DIM**-0.5,
        mask="causal",
        sliding_window=-1,
        q_len=1,
    )
    assert out is sentinel
    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["bits"] == 4
    assert kwargs["offset"] == 100
    assert kwargs["max_q_len"] == 8
    assert kwargs["max_offset"] == 100
    assert kwargs["token_major"] is True
    assert kwargs["k_q"] is cache.key_cache
    assert kwargs["v_q"] is cache.value_cache
    assert kwargs["k_scale"] is cache.key_scale_cache
    assert kwargs["v_scale"] is cache.value_scale_cache
    assert int(cache.nbytes) == nbytes_before
    assert cache.kv_quant_working_rows() == 0


def test_q4_kernel_dispatch_bails_on_wide_q_with_no_working_copy(monkeypatch):
    """Prefill-width bursts decline the kernel and allocate no working copy."""
    monkeypatch.setenv("MTPLX_KV_QUANT_2PASS_KERNEL", "1")

    cache = _build_cache("q4")
    _prefill(cache, 100, seed=100)
    out = cache._kv_quant_2pass_attention(
        _queries(16, seed=101),
        scale=DIM**-0.5,
        mask="causal",
        sliding_window=-1,
        q_len=16,
    )
    assert out is None
    assert cache.kv_quant_working_rows() == 0


def test_q4_kernel_route_bail_lands_on_bounded_split_lane(monkeypatch):
    """A kernel-routed q4 call the packed kernel declines must use the
    chunked online-softmax lane, never the full-width dequant fallback."""
    if not mx.metal.is_available():
        pytest.skip("Metal is unavailable")
    monkeypatch.setenv("MTPLX_KV_QUANT_2PASS_KERNEL", "1")
    monkeypatch.setenv("MTPLX_VLLM_METAL_PAGED_ATTN_2PASS_THRESHOLD", "64")

    cache = _build_cache("q4")
    _prefill(cache, 100, seed=102)

    import mtplx.kernels.sdpa_gqa_packed_quant as quant_mod

    monkeypatch.setattr(
        quant_mod, "sdpa_gqa_packed_tail_quant", lambda **kwargs: None
    )
    with attention_phase("ar_decode"):
        out = cache.paged_attention(
            _queries(1, seed=103), scale=DIM**-0.5, mask="causal"
        )
    assert out is not None
    mx.eval(out)
    assert cache.paged_stats()["kv_quant_route"] == "kernel"
    assert cache.kv_quant_kernel_calls == 0
    assert cache.large_q_split_sdpa_fallback_calls == 1
