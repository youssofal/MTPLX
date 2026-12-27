"""A meta_state rewind must shorten the kv_quant derived views like trim() does.

``VllmMetalPagedKVCache`` keeps a derived view of its quantized pages for q8
that extends tail-only from a ``tokens`` count (the q8 dequant mirror; q4
walks the token-major quantized pages directly with no derived view).
``trim()`` shortens that count; the ``meta_state`` setter moved the
offset back without it. The read-time guard (``tokens > offset``) only fires
while the offset is still below the old count, but a forward writes before it
reads: rewind 20 -> 12, write 6 new rows (offset 18), and the next read found
``tokens`` (20) >= offset (18), extended nothing, and served the OLD rows 12..17.
Found by the static review of issue #526; not the #526 route itself.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from mtplx.cache_state import VllmMetalPagedKVCache
from mtplx.kv_quant import PagedKVQuantConfig

HEADS, HEAD_DIM = 2, 64


def _rows(rows: int, seed: int):
    mx.random.seed(seed)
    keys = mx.random.normal((1, HEADS, rows, HEAD_DIM)).astype(mx.bfloat16)
    values = mx.random.normal((1, HEADS, rows, HEAD_DIM)).astype(mx.bfloat16)
    mx.eval(keys, values)
    return keys, values


def _cache(mode: str) -> VllmMetalPagedKVCache:
    cache = VllmMetalPagedKVCache(
        block_size=16, num_blocks=4, kv_quant_config=PagedKVQuantConfig(mode)
    )
    cache.update_without_fetch(*_rows(20, seed=1))
    return cache


def _rewind_then_rewrite(cache: VllmMetalPagedKVCache) -> None:
    assert cache.offset == 20
    cache.meta_state = (str(cache.block_size), str(cache.num_blocks), "12")
    assert cache.offset == 12
    cache.update_without_fetch(*_rows(6, seed=2))  # different rows at 12..17
    assert cache.offset == 18


def test_q8_dequant_mirror_is_truncated_by_a_meta_state_rewind():
    cache = _cache("q8")
    cache._dequant_active_arrays()  # the mirror now covers rows [0, 20)
    assert cache._dequant_memo["tokens"] == 20

    _rewind_then_rewrite(cache)
    keys, values = cache._dequant_active_arrays()
    want_k, want_v = cache._paged_range(0, 18)  # straight from the pages
    # Old code: rows 12..17 of the mirror were still the pre-rewind rows.
    assert np.array_equal(np.array(keys.astype(mx.float32)), np.array(want_k.astype(mx.float32)))
    assert np.array_equal(np.array(values.astype(mx.float32)), np.array(want_v.astype(mx.float32)))


def test_q4_meta_state_rewind_reads_rewritten_pages_directly(monkeypatch):
    cache = _cache("q4")
    assert cache.kv_quant_working_rows() == 0

    _rewind_then_rewrite(cache)
    keys, values = cache._dequant_active_arrays()
    want_k, want_v = cache._paged_range(0, 18)
    assert np.array_equal(np.array(keys.astype(mx.float32)), np.array(want_k.astype(mx.float32)))
    assert np.array_equal(np.array(values.astype(mx.float32)), np.array(want_v.astype(mx.float32)))
    assert cache.kv_quant_working_rows() == 0

    if mx.metal.is_available():
        monkeypatch.setenv("MTPLX_KV_QUANT_2PASS_KERNEL", "1")
        monkeypatch.setenv("MTPLX_KV_QUANT_Q4_KERNEL", "1")
        monkeypatch.setenv("MTPLX_VLLM_METAL_PAGED_ATTN_2PASS_THRESHOLD", "8")
        mx.random.seed(99)
        q = mx.random.normal((1, HEADS * 2, 1, HEAD_DIM)).astype(mx.bfloat16)
        out = cache.paged_attention(q, scale=HEAD_DIM**-0.5, mask="causal")
        assert out is not None
        ref = mx.fast.scaled_dot_product_attention(
            q, want_k, want_v, scale=HEAD_DIM**-0.5, mask="causal"
        )
        mx.eval(out, ref)
        assert cache.kv_quant_kernel_calls == 1
        assert cache.kv_quant_working_rows() == 0
        assert float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()) < 2e-2


def test_meta_state_rewind_matches_trim_on_the_derived_views():
    via_trim, via_meta = _cache("q8"), _cache("q8")
    for cache in (via_trim, via_meta):
        cache._dequant_active_arrays()
    via_trim.trim(8)
    via_meta.meta_state = (str(via_meta.block_size), str(via_meta.num_blocks), "12")
    a, b = via_trim._dequant_memo, via_meta._dequant_memo
    assert a is not None and b is not None
    assert a["tokens"] == b["tokens"] == 12
