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
        ("applegpu_g15s", attn_split._PREFILL_WATCHDOG_BUDGET_M3_M4),
        ("applegpu_g16s", attn_split._PREFILL_WATCHDOG_BUDGET_M3_M4),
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


@pytest.mark.skipif(
    nax_detect.nax_available() or not mx.metal.is_available(),
    reason="with tensor units MLX has one kernel for the whole call (start the process as an older Mac)",
)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("keys, rows, budget, kept", [
    (9_003, 2048, "M3", 1 << 60), (16_384, 2048, "M3", 1 << 60), (20_011, 1500, "M3", 1 << 60),
    (9_003, 2048, "M3", 0), (20_011, 1500, "M3", 0), (40_009, 256, "M1", 0)])
def test_the_slices_of_an_m3_or_m4_give_the_bits_of_the_single_call(monkeypatch, dtype, keys, rows, budget, kept):
    """At the 9B's widths, for histories that end anywhere: slices that read the keys they see, and slices that read them
    all, there also in the 104 rows an M1 takes at 40,000 tokens."""

    monkeypatch.setattr(attn_split, "_kept_for_reuse", lambda: kept)

    a, b, c = mx.random.split(mx.random.key(keys), 3)
    q = mx.random.normal((1, 16, rows, 256), key=a).astype(dtype)
    k, v = (mx.random.normal((1, 4, keys, 256), key=key).astype(dtype) for key in (b, c))
    chunk = {"M1": attn_split._PREFILL_WATCHDOG_BUDGET_M1_M2, "M3": attn_split._PREFILL_WATCHDOG_BUDGET_M3_M4}[budget] // keys
    assert chunk < rows
    got = attn_split.split_sdpa_output(
        queries=q, keys=k, values=v, scale=1 / 16, mask="causal", cache=None,
        chunk_size=chunk, cached_prefix_len=keys - rows, sync_eval_chunks=True,
    )  # fmt: skip
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / 16, mask="causal")
    assert mx.array_equal(got.view(mx.uint16), want.view(mx.uint16)).item()


def _slices(monkeypatch, prefix, rows, chunk, kept):
    """``(rows, keys, mask)`` of every slice of a causal call for one head in float32."""

    from mlx_lm.models import base

    seen = []

    def spy(queries, keys, values, *, cache, scale, mask):
        seen.append((queries.shape[2], keys.shape[2], mask))
        return queries

    monkeypatch.setattr(base, "scaled_dot_product_attention", spy)
    monkeypatch.setattr(attn_split, "_kept_for_reuse", lambda: kept)
    q, kv = mx.zeros((1, 1, rows, 1)), mx.zeros((1, 1, prefix + rows, 1))
    out = attn_split.split_sdpa_output(queries=q, keys=kv, values=kv, scale=1.0, mask="causal", cache=None, chunk_size=chunk, cached_prefix_len=prefix)
    assert out.shape == q.shape and len(seen) > 1
    return seen


@pytest.mark.parametrize("prefix, rows, chunk", [(75_000, 2048, 217), (1_000, 300, 97), (40, 41, 12)])
def test_a_long_chats_slices_write_score_tables_of_one_size(monkeypatch, prefix, rows, chunk):
    """MLX hands a freed buffer out again only for nearly the same size. Slices cut to the keys they see wrote a table of
    their own each, and once those were more than MLX keeps, every slice waited for new memory (#768)."""

    tables = 4 * rows * (prefix + rows)
    seen = _slices(monkeypatch, prefix, rows, chunk, kept=4 * tables // 3 - 1)
    assert {n * keys for n, keys, _mask in seen[:-1]} == {chunk * (prefix + rows)}, "score tables of several sizes"
    assert seen[-1][1] == prefix + rows and seen[-1][0] < chunk + attn_split._KEY_STEP
    assert [int(n) for *_, mask in seen for n in mask.sum(axis=1).tolist()] == list(range(prefix + 1, prefix + rows + 1))  # itself and what came before


@pytest.mark.parametrize("prefix, rows, chunk", [(10_000, 2048, 1392), (0, 300, 97)])
def test_a_short_chats_slices_read_only_the_keys_they_see(monkeypatch, prefix, rows, chunk):
    """Scoring every key costs a fresh prompt's attention a tenth, for nothing while all tables are kept."""

    seen, end = _slices(monkeypatch, prefix, rows, chunk, kept=6 * 2**30), prefix
    for n, keys, mask in seen:
        end += n
        assert keys == end and mask == "causal"
    assert end == prefix + rows


def test_reading_what_mlx_keeps_does_not_change_it():
    before = mx.set_cache_limit(123 << 20)
    try:
        assert [attn_split._kept_for_reuse() for _ in range(2)] == [123 << 20] * 2
    finally:
        assert mx.set_cache_limit(before) == 123 << 20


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


@pytest.mark.parametrize("arch,cores,widest", [("applegpu_g15s", 40, 1024), ("applegpu_g14s", 38, 256)], ids=["m3-max", "m2-max"])
def test_a_width_the_engine_names_itself_steps_down_too(_as_shipped, arch, cores, widest):
    """A Mac that streams Mistral 5 Nano's experts reads 4,096 rows a step: the server's choice, not a person's."""
    from mtplx import profiles

    _as_shipped(arch, cores)
    overrides: dict[str, str] = {}
    profiles.apply_profile_env(profiles.DEFAULT_PROFILE_NAME)
    for key in ("MTPLX_PREFILL_CHUNK_SIZE_DENSE", "MTPLX_PREFILL_CHUNK_SIZE_REPAGE"):
        profiles.name_env(key, "4096", overrides)
    assert set(overrides.values()) == {"4096"}
    widths = _widths(gen._iter_prefill_chunk_spans(120_000))
    assert widths[0] == 4096 and widths[max(widths)] == widest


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


def _read_after_restore(monkeypatch, cached, new):
    """``(settled first, [(first position, rows), ...])`` of the real restored-chat read."""
    settled, reads = [], []

    def forward_ar(tokens, *, emit_logits=True, **_kwargs):
        reads.append(int(tokens.shape[1]))
        return mx.zeros((1, 1, 8), dtype=mx.float32) if emit_logits else None

    rt = SimpleNamespace(
        model=None, model_path=None, mtp_enabled=False, diagnostic_counters={}, forward_ar=forward_ar,
        repage_target_prefill_cache=lambda cache: False,
    )
    monkeypatch.setattr(gen, "_eval_cache_roots", lambda cache: settled.append(len(reads)))
    restored = SimpleNamespace(
        cache=[SimpleNamespace(state=())], hidden=None, mtp_history_cache=None, entry=None
    )
    gen._prefill_restored_prompt_suffix(
        rt,
        restored,
        list(range(new)),
        base_hidden_variant="post_norm",
        mtp_hidden_variant="post_norm",
        mtp_history_policy="cycle",
        tokens_total=cached + new,
        cached_tokens=cached,
    )
    first, out = cached, []
    for rows in reads:
        out.append((first, rows))
        first += rows
    assert first == cached + new
    return settled[:1] == [0], out


def _fresh_rows(position, whole):
    """Rows a fresh prompt of the same length may read in one go from ``position`` on."""
    return next(end - start for start, end in gen._iter_prefill_chunk_spans(whole) if start <= position < end)


@pytest.mark.parametrize(
    "arch,cores",
    [("applegpu_g13s", 32), ("applegpu_g14s", 38), ("applegpu_g14s", 19), ("applegpu_g14d", 76), ("applegpu_g15s", 40)],
    ids=["m1-max", "m2-max", "m2-pro", "m2-ultra", "m3-max"],
)
@pytest.mark.parametrize("cached,new", [(30_000, 30_000), (32_000, 60_000), (60_000, 30_000), (112_861, 4_000)])
def test_a_restored_chat_reads_new_text_no_wider_than_a_fresh_prompt_there(
    _as_shipped, monkeypatch, arch, cores, cached, new
):
    # The restored read had its own table by saved length: under 32,768 saved
    # tokens it had no limit, so 30,000 new ones ran 2,048 wide up to 60,000.
    _as_shipped(arch, cores)
    _settled, reads = _read_after_restore(monkeypatch, cached, new)
    for first, rows in reads:
        assert rows <= _fresh_rows(first, 1_000_000), (first, rows)


def test_a_restored_chat_settles_its_copies_first_where_the_time_limit_bites(_as_shipped, monkeypatch):
    # M2 Max, 417 new tokens after 112,861 restored: a GPU timeout from the lazy copies (#422).
    _as_shipped("applegpu_g14s", 38)
    settled, reads = _read_after_restore(monkeypatch, 112_861, 417)
    assert settled and max(rows for _first, rows in reads) == 256
    # A short tool result further down still takes one read.
    settled, reads = _read_after_restore(monkeypatch, 60_000, 417)
    assert settled and reads == [(60_000, 417)]
    assert _read_after_restore(monkeypatch, 8_000, 417) == (False, [(8_000, 417)])


@pytest.mark.parametrize("arch", ["applegpu_g16s", "applegpu_g17s"], ids=["m4-max", "m5-max"])
def test_newer_macs_restore_a_chat_as_before(_as_shipped, monkeypatch, arch):
    _as_shipped(arch, 40)
    assert _read_after_restore(monkeypatch, 131_072, 417) == (False, [(131_072, 417)])
    _settled, reads = _read_after_restore(monkeypatch, 131_072, 6_001)
    assert max(rows for _first, rows in reads) == 2048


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
