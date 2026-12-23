"""Regression tests for Issue #422 (M1-M3 long-context GPU watchdog splits)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

import mtplx.attention_split as attn_split
import mtplx.generation as gen
import mtplx.models.qwen4_exp as qwen4_exp
import mtplx.nax_detect as nax_detect
from mtplx.attention_context import attention_phase
from tests.test_prefill_inforward_boundary_capture import _prompt, _tiny_args


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in (
        "MTPLX_PREFILL_SDPA_WATCHDOG_SPLIT",
        "MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL",
        "MTPLX_QWEN4_PREFILL_MIDLOOP_SYNC",
        "MTPLX_PREFILL_CHUNK_SIZE",
        "MTPLX_MEMORY_BUDGET",
        "MTPLX_FORCE_GPU_FAMILY_FALLBACK",
    ):
        monkeypatch.delenv(var, raising=False)
    yield


@pytest.mark.parametrize(
    "arch,expected_budget",
    [
        ("applegpu_g13s", attn_split._PREFILL_WATCHDOG_BUDGET_M1_M2),
        ("applegpu_g14s", attn_split._PREFILL_WATCHDOG_BUDGET_M1_M2),
        ("applegpu_g15s", attn_split._PREFILL_WATCHDOG_BUDGET_M3),
        ("applegpu_g16s", 0),
        ("applegpu_g17s", 0),
        ("", 0),
    ],
)
def test_prefill_watchdog_budget_by_gpu_generation(monkeypatch, arch, expected_budget):
    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: arch)
    assert attn_split._prefill_watchdog_work_budget() == expected_budget


def test_prefill_watchdog_budget_env_overrides(monkeypatch):
    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g14s")
    monkeypatch.setenv("MTPLX_PREFILL_SDPA_WATCHDOG_SPLIT", "0")
    assert attn_split._prefill_watchdog_work_budget() == 0

    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g17s")
    monkeypatch.setenv("MTPLX_PREFILL_SDPA_WATCHDOG_SPLIT", "1")
    assert attn_split._prefill_watchdog_work_budget() == attn_split._PREFILL_WATCHDOG_BUDGET_M1_M2

    monkeypatch.setenv("MTPLX_PREFILL_SDPA_WATCHDOG_SPLIT", "8192")
    assert attn_split._prefill_watchdog_work_budget() == 8192


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("cached_prefix,q_len,chunk_size", [(0, 64, 16), (96, 41, 12)])
def test_watchdog_split_sdpa_matches_stock_and_syncs_each_slice(
    monkeypatch, dtype, cached_prefix, q_len, chunk_size
):
    from mlx_lm.models.base import scaled_dot_product_attention

    mx.random.seed(42 + cached_prefix + q_len)
    heads, kv_heads, dim = 4, 2, 64
    kv_len = cached_prefix + q_len
    q = mx.random.normal((1, heads, q_len, dim)).astype(dtype)
    k = mx.random.normal((1, kv_heads, kv_len, dim)).astype(dtype)
    v = mx.random.normal((1, kv_heads, kv_len, dim)).astype(dtype)
    scale = 1.0 / math.sqrt(dim)

    ref = scaled_dot_product_attention(q, k, v, cache=None, scale=scale, mask="causal")
    mx.eval(ref)

    eval_calls = []
    real_eval = attn_split.mx.eval

    def spy_eval(*args, **kwargs):
        eval_calls.append(len(args))
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(attn_split.mx, "eval", spy_eval)
    got = attn_split.split_sdpa_output(
        queries=q,
        keys=k,
        values=v,
        scale=scale,
        mask="causal",
        cache=None,
        chunk_size=chunk_size,
        cached_prefix_len=cached_prefix,
        sync_eval_chunks=True,
    )
    real_eval(got)

    expected_slices = (q_len + chunk_size - 1) // chunk_size
    assert len(eval_calls) == expected_slices
    assert got.shape == ref.shape and got.dtype == ref.dtype
    max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff <= 1e-2


def _widths(spans):
    """``{first position: rows}`` at each change of width, and the plan is whole."""
    assert spans[0][0] == 0 and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    out, last = {}, None
    for start, end in spans[:-1]:
        if end - start != last:
            out[start] = last = end - start
    return out


@pytest.fixture
def _as_shipped(monkeypatch):
    """The environment every launch sets: the default profile, a chosen GPU, its core count."""
    from mtplx.kernels import nax_q8_matmul
    from mtplx.profiles import DEFAULT_PROFILE_NAME, get_profile

    for key, value in get_profile(DEFAULT_PROFILE_NAME).env_dict().items():
        monkeypatch.setenv(key, str(value))

    def pick(arch, cores):
        monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: arch)
        monkeypatch.setattr(nax_q8_matmul, "gpu_core_count", lambda: cores)

    return pick


@pytest.mark.parametrize(
    "arch,cores,expected",
    [
        ("applegpu_g14d", 76, {0: 2048, 65536: 1024, 98304: 512, 196608: 256}),
        ("applegpu_g14s", 38, {0: 2048, 32768: 1024, 49152: 512, 98304: 256, 196608: 128}),
        ("applegpu_g13s", 8, {0: 2048, 22528: 1024, 31744: 512, 62464: 256, 124416: 128}),
        ("applegpu_g15s", 40, {0: 2048, 98304: 1024}),
        ("applegpu_g16s", 40, {0: 2048}),
        ("applegpu_g17s", 40, {0: 2048}),
    ],
    ids=["m2-ultra", "m2-max", "m1", "m3-max", "m4-max", "m5-max"],
)
def test_the_default_launch_steps_long_prompts_down_on_m1_to_m3(_as_shipped, arch, cores, expected):
    _as_shipped(arch, cores)
    assert _widths(gen._iter_prefill_chunk_spans(253_814)) == expected


def test_the_block_drafter_reads_a_restored_prompt_with_the_same_steps(_as_shipped):
    _as_shipped("applegpu_g14d", 76)
    spans = gen.spans_within_gpu_timeout([(s, s + 2048) for s in range(96_256, 102_400, 2048)])
    assert spans[:3] == [(96_256, 97_280), (97_280, 98_304), (98_304, 98_816)]
    assert spans[-1][1] == 102_400


def test_a_width_set_by_hand_stays_on_every_mac(_as_shipped, monkeypatch):
    _as_shipped("applegpu_g14s", 38)
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE_DENSE", "4096")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE_REPAGE", "4096")
    assert _widths(gen._iter_prefill_chunk_spans(253_814)) == {0: 4096}


def test_a_chunk_the_memory_admission_narrowed_still_steps_down(_as_shipped):
    _as_shipped("applegpu_g14d", 76)
    with gen.prefill_chunk_size_override(1024):
        assert _widths(gen._iter_prefill_chunk_spans(253_814)) == {0: 1024, 98304: 512, 196608: 256}
    with gen.prefill_chunk_size_override(4096):
        assert _widths(gen._iter_prefill_chunk_spans(253_814)) == {0: 4096}


def test_m1_and_m2_never_widen_past_the_default_chunk(monkeypatch):
    import mtplx.memory_plan as memory_plan

    monkeypatch.setattr(memory_plan, "detect_total_ram_bytes", lambda: 96 * 1024**3)
    monkeypatch.setattr(memory_plan, "usable_engine_bytes", lambda total: int(total * 0.85))
    monkeypatch.setattr(gen.mx, "get_active_memory", lambda: 20 * 1024**3)

    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g14s")
    assert gen._auto_default_prefill_chunk_size(4096) == 2048
    for newer in ("applegpu_g15s", "applegpu_g17s"):
        monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: newer)
        assert gen._auto_default_prefill_chunk_size(4096) == 4096


def test_watchdog_restored_suffix_limits_and_span_subdivision(monkeypatch):
    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g14s")
    assert gen._watchdog_restored_suffix_limits(16000) == (None, None)
    assert gen._watchdog_restored_suffix_limits(32768) == (64, 512)
    assert gen._watchdog_restored_suffix_limits(65536) == (32, 256)
    assert gen._watchdog_restored_suffix_limits(104000) == (32, 128)

    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g15s")
    assert gen._watchdog_restored_suffix_limits(32768) == (None, None)
    assert gen._watchdog_restored_suffix_limits(65536) == (128, 1024)
    assert gen._watchdog_restored_suffix_limits(112800) == (64, 512)

    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g17s")
    assert gen._watchdog_restored_suffix_limits(131072) == (None, None)

    spans = [(0, 300), (300, 417)]
    sub = gen._subdivide_prefill_spans(spans, 128)
    assert sub == [(0, 128), (128, 256), (256, 300), (300, 417)]


def test_qwen4_midloop_sync_on_m2_and_async_on_m5(monkeypatch):
    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g14s")
    with attention_phase("prefill"):
        assert qwen4_exp._prefill_midloop_eval_layers(128, kv_offset=32768) == 4
        assert qwen4_exp._prefill_midloop_eval_layers(128, kv_offset=65536) == 2
        assert qwen4_exp._prefill_midloop_sync_required(kv_offset=0) is True

    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g15s")
    with attention_phase("prefill"):
        assert qwen4_exp._prefill_midloop_sync_required(kv_offset=32768) is False
        assert qwen4_exp._prefill_midloop_sync_required(kv_offset=65536) is True
        assert qwen4_exp._prefill_midloop_eval_layers(128, kv_offset=65536) == 4

    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g17s")
    with attention_phase("prefill"):
        assert qwen4_exp._prefill_midloop_sync_required(kv_offset=131072) is False
        assert qwen4_exp._prefill_midloop_eval_layers(128, kv_offset=131072) == 0
        assert qwen4_exp._prefill_midloop_eval_layers(1024, kv_offset=0) == 4


def test_qwen4_forward_uses_sync_eval_on_mocked_m2_and_is_bit_identical(monkeypatch):
    import mlx_lm.models.cache as cache_module

    prev_ac = qwen4_exp.ArraysCache
    qwen4_exp.ArraysCache = cache_module.ArraysCache
    try:
        mx.random.seed(7)
        model = qwen4_exp.TextModel(_tiny_args())
        mx.eval(model.parameters())
        tokens = mx.array([_prompt(32, seed=5)])

        monkeypatch.setattr(qwen4_exp, "_PREFILL_MIDLOOP_MIN_ROWS", 8)
        monkeypatch.setenv("MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL", "0")
        ref_cache = model.make_cache()
        with attention_phase("prefill"):
            ref_logits = model(tokens, cache=ref_cache)
        mx.eval(ref_logits)

        monkeypatch.setenv("MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL", "1")
        monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g14s")
        sync_calls = []
        async_calls = []
        real_eval = qwen4_exp.mx.eval
        real_async = qwen4_exp.mx.async_eval

        def spy_eval(*args, **kwargs):
            sync_calls.append(len(args))
            return real_eval(*args, **kwargs)

        def spy_async(*args, **kwargs):
            async_calls.append(len(args))
            return real_async(*args, **kwargs)

        monkeypatch.setattr(qwen4_exp.mx, "eval", spy_eval)
        monkeypatch.setattr(qwen4_exp.mx, "async_eval", spy_async)

        cache = model.make_cache()
        with attention_phase("prefill"):
            got_logits = model(tokens, cache=cache)
        real_eval(got_logits)

        assert len(sync_calls) == len(model.model.layers) - 1
        assert len(async_calls) == 0
        assert np.array_equal(
            np.array(got_logits.astype(mx.float32)),
            np.array(ref_logits.astype(mx.float32)),
            equal_nan=True,
        )
    finally:
        qwen4_exp.ArraysCache = prev_ac
