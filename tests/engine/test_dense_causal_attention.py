"""A live KV end moves independently of the sealed verify program's storage."""

import mlx.core as mx
import pytest

from mtplx.engine import runtime
from mtplx.kernels import dense_causal_attention as lane, launch_cuts, qsa_draft_rows
from mtplx.kernels.first_use import ProofCache

pytestmark = pytest.mark.skipif(not runtime.available(), reason=runtime.unavailable())


def test_long_portable_fp16_keeps_stock_attention_without_repricing(monkeypatch):
    from types import SimpleNamespace
    from mtplx import nax_detect

    keys = SimpleNamespace(shape=(1, 4, 65797, 256), dtype=mx.float16)
    cache = SimpleNamespace(attention_rows=65797, keys=keys)
    model = SimpleNamespace(args=SimpleNamespace(num_attention_heads=16))
    bank = SimpleNamespace(runtime=SimpleNamespace(model=model))
    prev_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
        monkeypatch.setenv(launch_cuts.ENV, "a")
        with launch_cuts.capture_forward() as counts:
            assert lane.prepare(bank, [cache], 4) is None
        assert any(cut == lane.CUT and "stock FP16" in reason for cut, reason in counts.refused)
        monkeypatch.setenv(launch_cuts.ENV, "a,+dense_causal_attention")
        with launch_cuts.capture_forward() as named_counts:
            assert lane.prepare(bank, [cache], 4) is None
        assert not any(cut == lane.CUT and "stock FP16" in reason for cut, reason in named_counts.refused)
    finally:
        mx.set_default_device(prev_device)


def test_a_rare_width_at_a_64k_view_keeps_the_library_reduction_unpriced(monkeypatch):
    from types import SimpleNamespace

    keys = SimpleNamespace(shape=(1, 4, 65797, 256), dtype=mx.bfloat16)
    cache = SimpleNamespace(attention_rows=65797, keys=keys)
    model = SimpleNamespace(args=SimpleNamespace(num_attention_heads=16))
    bank = SimpleNamespace(runtime=SimpleNamespace(model=model), primary_width=4)
    prev_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        monkeypatch.setenv(launch_cuts.ENV, "a")
        with launch_cuts.capture_forward() as counts:
            assert lane.prepare(bank, [cache], 2) is None
        assert any(cut == lane.CUT and "only the 4-row verify" in reason for cut, reason in counts.refused)
        # The request's own width, and any width below 64K, bypass the rare-width decline.
        with launch_cuts.capture_forward() as primary_counts:
            assert lane.prepare(bank, [cache], 4) is None
        assert not any(cut == lane.CUT and "only the 4-row verify" in reason for cut, reason in primary_counts.refused)
        cache.attention_rows = 40000
        with launch_cuts.capture_forward() as short_counts:
            assert lane.prepare(bank, [cache], 2) is None
        assert not any(cut == lane.CUT and "only the 4-row verify" in reason for cut, reason in short_counts.refused)
    finally:
        mx.set_default_device(prev_device)


def test_a_rare_verify_width_at_a_64k_view_keeps_the_compiled_step_and_is_counted():
    from types import SimpleNamespace

    from mtplx.engine.site import LONG_WIDTH, ReplaySite
    from mtplx.graphbank import CompiledVerifyBank

    class Planned(Exception):
        pass

    def reach_the_site(key):
        raise Planned(key)

    site = ReplaySite("dense.long.width", log=lambda line: None)
    bank = SimpleNamespace(parity=False, parity2=False, _fixed_m4_dispatch=None, primary_width=4,
                           _dense_view_rows=(65797, 65797), _generic_native_site=lambda: site,
                           _traced_graph_identity=reach_the_site)
    assert CompiledVerifyBank._generic_native_begin(bank, (2, "step"), [], 0, 300) is None
    assert site.counters["calls"] == 1 and site.counters["fallback"] == {LONG_WIDTH: 1}
    assert site.last_decline == LONG_WIDTH
    with pytest.raises(Planned):
        CompiledVerifyBank._generic_native_begin(bank, (4, "step"), [], 0, 300)
    bank._dense_view_rows = (40000, 40000)
    with pytest.raises(Planned):
        CompiledVerifyBank._generic_native_begin(bank, (2, "step"), [], 0, 300)
    bank._dense_view_rows, bank.primary_width = (65797, 65797), None
    with pytest.raises(Planned):
        CompiledVerifyBank._generic_native_begin(bank, (2, "step"), [], 0, 300)
    assert site.counters["fallback"] == {LONG_WIDTH: 1}


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_a_sealed_causal_read_follows_the_live_end_and_keeps_the_library_bits(dtype):
    capacity, dim, width = 33280, 256, 4
    keys = mx.random.normal((1, 1, capacity, dim), key=mx.random.key(10)).astype(dtype)
    values = mx.random.normal(keys.shape, key=mx.random.key(11)).astype(dtype)
    q = mx.random.normal((1, 4, width, dim), key=mx.random.key(12)).astype(dtype)
    blocks = qsa_draft_rows.blocks_for(capacity, 4 * width)
    engine = runtime.Engine(label="moving dense causal end")

    def read(query, k, v, live):
        mask = (live-width+mx.arange(width))[:, None] >= mx.arange(capacity)[None, :]
        with lane.trace((4, 1, dim, width, blocks, str(dtype))):
            lane.mark_causal(mask, live-width, width)
            assert lane.read(query, k, v, dim**-.5, mx.logical_not(mask)) is None
            return lane.read(query, k, v, dim**-.5, mask)

    fn = mx.compile(read)
    end = mx.array(32772, dtype=mx.int32)
    mx.eval(q, keys, values, end, fn(q, keys, values, end))
    program, _ = engine.record_function(fn, [q, keys, values, end], name="causal_end")
    for valid in (32772, 32831, 33137):
        args = [q, keys, values, mx.array(valid, dtype=mx.int32)]
        want = mx.fast.scaled_dot_product_attention(q, keys[:, :, :valid], values[:, :, :valid],
                                                   scale=dim**-.5, mask="causal")
        mx.eval(want, args)
        got, = engine.run(program, args)
        assert launch_cuts.bits_equal(got, want)


def test_the_dense_verify_bank_prices_once_and_uses_the_causal_read(tmp_path, monkeypatch):
    from mtplx import graphbank
    from mtplx.attention_split import configure_split_full_attention
    from mtplx.mtp_patch import MTPContract
    from mtplx.runtime import MTPLXRuntime
    from tests.a3b_tiny_synth import tiny_model_with_draft_head
    from tests.test_dense_mrope_generation import _Tokenizer

    model = tiny_model_with_draft_head(tmp_path, dense=True)
    model.set_dtype(mx.bfloat16)
    configure_split_full_attention(model, enabled=False)
    rt = MTPLXRuntime(model, _Tokenizer(), tmp_path, True, MTPContract(), dense_verify_default=True)
    prices = []
    def measured(stock, candidate, operands):
        prices.append(tuple(operands[0].shape))
        return 200, 100
    monkeypatch.setattr(lane, "gpu_minima", measured)

    def run(setting):
        monkeypatch.setenv(launch_cuts.ENV, setting)
        bank = graphbank.CompiledVerifyBank(rt, max_verify_len=4, request_max_tokens=256)
        cache = model.make_cache()
        seed = mx.array([[2, 3, 4]], dtype=mx.int32)
        mx.eval(model(seed, cache=cache), [entry.state for entry in cache])
        for entry in cache:
            if hasattr(entry, "keys"):
                shape = (*entry.keys.shape[:2], 33024, entry.keys.shape[-1])
                entry.keys = mx.random.normal(shape, key=mx.random.key(73)).astype(mx.bfloat16)
                entry.values = mx.random.normal(shape, key=mx.random.key(74)).astype(mx.bfloat16)
                entry.offset = 32881
        ids = mx.array([[4, 5, 6, 7]], dtype=mx.int32)
        logits, hidden, _ = bank.forward_ar_capture(ids, cache=cache)
        mx.eval(logits, hidden, [entry.state for entry in cache])
        assert bank.stats["compiled_calls"] == 1 and bank.stats["fallback_calls"] == 0
        return logits, hidden

    expected = run("a,-dense_causal_attention")
    before = launch_cuts.report()[lane.CUT]["engaged"]
    actual = run("a,+dense_causal_attention")
    assert prices and launch_cuts.report()[lane.CUT]["engaged"] > before
    assert all(launch_cuts.bits_equal(a, b) for a, b in zip(actual, expected))

    # The price is taken inside an answer, so a later start of the same Mac reads it back.
    for measures in (True, False):
        rt.kernel_proofs = ProofCache({"mac": 1}, tmp_path / "proofs")
        vars(rt).pop("_dense_causal_attention_plans")
        prices.clear()
        again = run("a,+dense_causal_attention")
        assert bool(prices) is measures and all(launch_cuts.bits_equal(a, b) for a, b in zip(again, expected))


def _dense_runtime(tmp_path, dtype=mx.bfloat16):
    from mtplx.attention_split import configure_split_full_attention
    from mtplx.mtp_patch import MTPContract
    from mtplx.runtime import MTPLXRuntime
    from tests.a3b_tiny_synth import tiny_model_with_draft_head
    from tests.test_dense_mrope_generation import _Tokenizer

    model = tiny_model_with_draft_head(tmp_path, dense=True)
    model.set_dtype(dtype)
    configure_split_full_attention(model, enabled=False)
    return model, MTPLXRuntime(model, _Tokenizer(), tmp_path, True, MTPContract(), dense_verify_default=True)


def _long_cache(model, rows, capacity, dtype=mx.bfloat16):
    cache = model.make_cache()
    mx.eval(model(mx.array([[2, 3, 4]], dtype=mx.int32), cache=cache), [entry.state for entry in cache])
    for entry in cache:
        if hasattr(entry, "keys"):
            shape = (*entry.keys.shape[:2], capacity, entry.keys.shape[-1])
            entry.keys = mx.random.normal(shape, key=mx.random.key(73)).astype(dtype)
            entry.values = mx.random.normal(shape, key=mx.random.key(74)).astype(dtype)
            entry.offset = rows
    return cache


def test_the_packed_read_serves_a_long_check_with_the_library_bits_and_no_race_inside_the_answer(tmp_path, monkeypatch):
    from mtplx import graphbank
    from mtplx.attention_split import configure_split_full_attention

    prices = []
    monkeypatch.setattr(lane, "gpu_minima", lambda stock, candidate, operands: prices.append(operands[0].shape) or (200, 100))
    ids = mx.array([[4, 5, 6, 7]], dtype=mx.int32)

    def run(setting, floors):
        model, rt = _dense_runtime(tmp_path)  # a runtime keeps its traces, so each read gets its own
        if floors:
            configure_split_full_attention(model, portable_thresholds=floors, count_verify=True, packed_verify=True)
        monkeypatch.setenv(launch_cuts.ENV, setting)
        bank = graphbank.CompiledVerifyBank(rt, max_verify_len=4, request_max_tokens=256)
        logits, hidden, _ = bank.forward_ar_capture(ids, cache=_long_cache(model, 32881, 33024))
        mx.eval(logits, hidden)
        assert bank.stats["compiled_calls"] == 1 and bank.stats["fallback_calls"] == 0
        return logits, hidden

    expected = run("a,-dense_causal_attention", None)
    engaged = lambda: launch_cuts.report()["packed_verify_attention"]["engaged"]
    before = engaged()
    actual = run("a,+dense_causal_attention", {4: 2048})
    assert engaged() > before and prices == []
    assert all(launch_cuts.bits_equal(a, b) for a, b in zip(actual, expected))


def test_a_profile_own_read_serves_where_the_view_ends_before_the_bank(tmp_path, monkeypatch):
    """A chat of 14,000 tokens has a bank of 16,384 rows and a view of 16,383, the last of its reduction class. The turbo
    profile's read was refused there, and the slower library read took over between 12,000 and 16,383 tokens."""
    from mtplx import attention_split, graphbank

    ids = mx.array([[4, 5, 6, 7]], dtype=mx.int32)

    def run(own_read):
        monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", own_read)
        monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "8192")
        monkeypatch.setenv(launch_cuts.ENV, "a")
        served = sum(attention_split.gqa_packed_route_engaged_counts.values())
        model, rt = _dense_runtime(tmp_path)
        bank = graphbank.CompiledVerifyBank(rt, max_verify_len=4, request_max_tokens=16384)
        cache = _long_cache(model, 14000, 14080)
        logits, hidden, _ = bank.forward_ar_capture(ids, cache=cache)
        mx.eval(logits, hidden)
        assert bank.stats["compiled_calls"] == 1 and bank.stats["fallback_calls"] == 0
        banks = [entry for entry in cache if hasattr(entry, "keys")]
        assert all((entry.keys.shape[2], entry.attention_rows, entry.size()) == (16384, 16383, 14004) for entry in banks)
        return logits, hidden, sum(attention_split.gqa_packed_route_engaged_counts.values()) - served, len(banks)

    *expected, none, _ = run("0")
    *actual, served, layers = run("1")
    assert none == 0 and served == layers
    for want, got in zip(expected, actual):  # another way of adding, the same answer
        want, got = want.astype(mx.float32), got.astype(mx.float32)
        assert mx.linalg.norm(got - want).item() < 0.02 * mx.linalg.norm(want).item()


def test_a_request_starting_in_the_long_older_fp16_cell_keeps_the_shipped_route(monkeypatch):
    from types import SimpleNamespace

    from mtplx import demotions, generation, nax_detect

    keys = SimpleNamespace(shape=(1, 4, 65536, 256), dtype=mx.float16)
    cache = [SimpleNamespace(), SimpleNamespace(keys=None), SimpleNamespace(keys=(keys, keys)), SimpleNamespace(keys=keys)]
    args = SimpleNamespace(num_attention_heads=16)
    rt = SimpleNamespace(dense_verify_default=True, model=SimpleNamespace(args=args))
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    monkeypatch.setenv(launch_cuts.ENV, "a")
    # 9B FP16 on the older-family path, restored greedy at 64K: 60.97 tok/s eager
    # against 53.69 compiled (20 Nov). Its first verify reads 64K rows: no bank.
    assert generation._dense_older_fp16_long(rt, cache, 65535)
    assert "dense_older_fp16_long_eager" in demotions.KINDS
    # A shorter start, tensor units, BF16, another geometry or another trunk keep the bank.
    assert not generation._dense_older_fp16_long(rt, cache, 65534)
    keys.dtype = mx.bfloat16
    assert not generation._dense_older_fp16_long(rt, cache, 65535)
    keys.dtype = mx.float16
    args.num_attention_heads = 32
    assert not generation._dense_older_fp16_long(rt, cache, 65535)
    args.num_attention_heads = 16
    rt.dense_verify_default = False
    assert not generation._dense_older_fp16_long(rt, cache, 65535)
    rt.dense_verify_default = True
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    assert not generation._dense_older_fp16_long(rt, cache, 65535)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    # Naming the attention cut measures the native path in that cell again.
    monkeypatch.setenv(launch_cuts.ENV, "a,+dense_causal_attention")
    assert not generation._dense_older_fp16_long(rt, cache, 65535)
    # A quantized bank is not this cell.
    monkeypatch.setenv(launch_cuts.ENV, "a")
    assert not generation._dense_older_fp16_long(rt, cache[:3], 65535)


def test_a_request_growing_past_64k_in_the_older_fp16_cell_hands_over_to_the_shipped_route(tmp_path, monkeypatch):
    from mlx_lm.models.cache import KVCache

    from mtplx import graphbank
    from mtplx.attention_split import configure_split_full_attention
    from mtplx.mtp_patch import MTPContract
    from mtplx.runtime import MTPLXRuntime
    from tests.a3b_tiny_synth import tiny_model_with_draft_head
    from tests.test_dense_mrope_generation import _Tokenizer

    model = tiny_model_with_draft_head(tmp_path, dense=True)
    model.set_dtype(mx.bfloat16)
    configure_split_full_attention(model, enabled=False)
    rt = MTPLXRuntime(model, _Tokenizer(), tmp_path, True, MTPContract(), dense_verify_default=True)
    # The cell's geometry, precision and GPU class are pinned above; here only the live end counts.
    monkeypatch.setattr(lane, "older_fp16_long", lambda heads, kv_heads, dim, dtype, rows: rows >= lane.LONG_ROWS)
    monkeypatch.setenv(launch_cuts.ENV, "a")
    bank = graphbank.CompiledVerifyBank(rt, max_verify_len=4, request_max_tokens=256)
    cache = model.make_cache()
    mx.eval(model(mx.array([[2, 3, 4]], dtype=mx.int32), cache=cache), [entry.state for entry in cache])
    for entry in cache:
        if hasattr(entry, "keys"):
            shape = (*entry.keys.shape[:2], 65792, entry.keys.shape[-1])
            entry.keys = mx.random.normal(shape, key=mx.random.key(73)).astype(mx.bfloat16)
            entry.values = mx.random.normal(shape, key=mx.random.key(74)).astype(mx.bfloat16)
            entry.offset = 65530
    ids = mx.array([[4, 5, 6, 7]], dtype=mx.int32)
    # 65,530 + 4 rows: below 64K the bank compiles as before.
    mx.eval(bank.forward_ar_capture(ids, cache=cache)[:2])
    assert bank.stats["compiled_calls"] == 1 and bank.stats["fallback_calls"] == 0
    assert any(isinstance(entry, graphbank.TensorOffsetKVCache) for entry in cache)
    # 65,534 + 4 rows reaches 64K: one handoff to stock containers, then eager for the rest.
    for calls in (1, 2):
        mx.eval(bank.forward_ar_capture(ids, cache=cache)[:2])
        assert bank.stats["fallback_reasons"] == {lane.OLDER_FP16_LONG: calls}
        assert bank.stats["older_fp16_long_handoffs"] == 1 and bank.stats["compiled_calls"] == 1
        kv = [entry for entry in cache if hasattr(entry, "keys")]
        assert kv and all(type(entry) is KVCache for entry in kv)
        # Every written row stays: 65,534 + 4 after the handoff, 4 more after the next round.
        assert all(entry.offset == 65534 + 4 * calls for entry in kv)


def test_speculative_prewarm_probes_do_not_demote_before_64k_or_capacity_edges(tmp_path, monkeypatch):
    from mlx_lm.models.cache import KVCache

    from mtplx import graphbank
    from mtplx.attention_split import configure_split_full_attention
    from mtplx.mtp_patch import MTPContract
    from mtplx.runtime import MTPLXRuntime
    from tests.a3b_tiny_synth import tiny_model_with_draft_head
    from tests.test_dense_mrope_generation import _Tokenizer

    monkeypatch.setattr(graphbank, "_PREWARM_DONE", False)
    monkeypatch.setattr(graphbank, "_PREWARM_DONE_TOKEN", None)
    monkeypatch.setattr(graphbank, "_PREWARMED_BUCKETS", set())
    monkeypatch.delenv("MTPLX_COMPILED_VERIFY_PREWARM", raising=False)
    monkeypatch.setenv("MTPLX_CCOPY_BANK_PREWARM", "1")
    monkeypatch.setenv(launch_cuts.ENV, "a")

    model = tiny_model_with_draft_head(tmp_path, dense=True)
    model.set_dtype(mx.bfloat16)
    configure_split_full_attention(model, enabled=False)
    rt = MTPLXRuntime(model, _Tokenizer(), tmp_path, True, MTPContract(), dense_verify_default=True)
    monkeypatch.setattr(lane, "older_fp16_long", lambda heads, kv_heads, dim, dtype, rows: rows >= lane.LONG_ROWS)
    bank = graphbank.CompiledVerifyBank(rt, max_verify_len=4, request_max_tokens=256)
    cache = model.make_cache()
    mx.eval(model(mx.array([[2, 3, 4]], dtype=mx.int32), cache=cache), [entry.state for entry in cache])
    for entry in cache:
        if hasattr(entry, "keys"):
            shape = (*entry.keys.shape[:2], 65792, entry.keys.shape[-1])
            entry.keys = mx.random.normal(shape, key=mx.random.key(73)).astype(mx.bfloat16)
            entry.values = mx.random.normal(shape, key=mx.random.key(74)).astype(mx.bfloat16)
            entry.offset = 65530

    # Direct prewarm probes at 65,530 (m=9, 13 >= 65,536) must skip without promoting or demoting.
    pre = bank.prewarm_extended_lengths(cache, [9, 13])
    assert pre["lengths"] == []
    assert pre["skipped"] == ["m9:older_fp16_long", "m13:older_fp16_long"]
    assert bank._older_fp16_long is False
    assert bank.stats.get("older_fp16_long_handoffs", 0) == 0
    assert bank.stats["promoted"] == 0
    assert all(type(entry) is KVCache for entry in cache if hasattr(entry, "keys"))

    # Startup prewarm with MTPLX_CCOPY_BANK_PREWARM=1 still keeps the live 65,530+4 call compiled.
    ids = mx.array([[4, 5, 6, 7]], dtype=mx.int32)
    mx.eval(bank.forward_ar_capture(ids, cache=cache)[:2])
    assert bank.stats["compiled_calls"] == 1 and bank.stats["fallback_calls"] == 0
    assert bank._older_fp16_long is False
    assert bank.stats["prewarm"]["copy_windows"]["skipped"] == ["m9:older_fp16_long", "m13:older_fp16_long"]
    assert any(isinstance(entry, graphbank.TensorOffsetKVCache) for entry in cache)

    # Dry-run probes after promotion at 65,534 (including prewarm_ladder at 65,534+4 >= 65,536) keep the cache intact.
    assert bank.prewarm_extended_lengths(cache, [9, 13])["skipped"] == ["m9:older_fp16_long", "m13:older_fp16_long"]
    assert bank.prewarm_ladder(cache, ids)["skipped"] == ["older_fp16_long"]
    assert bank._older_fp16_long is False
    assert bank.stats.get("older_fp16_long_handoffs", 0) == 0
    assert all(isinstance(entry, graphbank.TensorOffsetKVCache) for entry in cache if hasattr(entry, "keys"))

    # The real live call at 65,534 + 4 still performs the single handoff to stock containers.
    mx.eval(bank.forward_ar_capture(ids, cache=cache)[:2])
    assert bank._older_fp16_long is True
    assert bank.stats["older_fp16_long_handoffs"] == 1
    assert bank.stats["fallback_reasons"] == {lane.OLDER_FP16_LONG: 1}
    kv = [entry for entry in cache if hasattr(entry, "keys")]
    assert kv and all(type(entry) is KVCache and entry.offset == 65538 for entry in kv)

    # Sibling capacity-edge dry-run probes (unstepped grant + stepped dense leaf) never demote or grow.
    tight = graphbank.CompiledVerifyBank(rt, max_verify_len=4, request_max_tokens=16)
    tight.dense_capacity_step = 0
    adapter = graphbank.TensorOffsetKVCache(
        mx.zeros((1, 1, 8, 4), dtype=mx.bfloat16),
        mx.zeros((1, 1, 8, 4), dtype=mx.bfloat16),
        6,
        step=8,
    )
    adapter._granted = True
    tight_cache = [adapter]
    assert tight._fallback_reason(mx.zeros((1, 9), dtype=mx.int32), tight_cache, True, consume_post_restore=False, extended_window=True, dry_run=True) == "block_window_capacity"
    assert tight._fallback_reason(mx.zeros((1, 4), dtype=mx.int32), tight_cache, True, consume_post_restore=False, dry_run=True) == "growth_budget_exhausted"
    assert tight._growth_demoted is False and tight.stats.get("growth_demotions", 0) == 0
    assert tight_cache[0] is adapter and int(adapter.keys.shape[2]) == 8

    stepped = graphbank.CompiledVerifyBank(rt, max_verify_len=4, request_max_tokens=16)
    stepped.dense_capacity_step = 16
    step_adapter = graphbank.TensorOffsetKVCache(
        mx.zeros((1, 1, 16, 4), dtype=mx.bfloat16),
        mx.zeros((1, 1, 16, 4), dtype=mx.bfloat16),
        12,
        step=16,
    )
    step_adapter.capacity_step = 16
    step_adapter._granted = True
    step_cache = [step_adapter]
    assert stepped._fallback_reason(mx.zeros((1, 9), dtype=mx.int32), step_cache, True, consume_post_restore=False, extended_window=True, dry_run=True) == "block_window_capacity"
    assert int(step_adapter.keys.shape[2]) == 16 and stepped.stats["dense_capacity_steps"] == 0
