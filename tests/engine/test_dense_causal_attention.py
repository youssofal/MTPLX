"""A live KV end moves independently of the sealed verify program's storage."""

import mlx.core as mx
import pytest

from mtplx.engine import runtime
from mtplx.kernels import dense_causal_attention as lane, launch_cuts, qsa_draft_rows

pytestmark = pytest.mark.skipif(not runtime.available(), reason=runtime.unavailable())


def test_long_portable_fp16_keeps_stock_attention_without_repricing(monkeypatch):
    from types import SimpleNamespace
    from mtplx import nax_detect

    keys = SimpleNamespace(shape=(1, 4, 65797, 256), dtype=mx.float16)
    cache = SimpleNamespace(attention_rows=65797, keys=keys)
    model = SimpleNamespace(args=SimpleNamespace(num_attention_heads=16))
    bank = SimpleNamespace(runtime=SimpleNamespace(model=model))
    checks = []
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    monkeypatch.setattr(launch_cuts, "serves", lambda cut: checks.append(cut) or False)
    monkeypatch.setenv(launch_cuts.ENV, "a")
    with launch_cuts.capture_forward() as counts:
        assert lane.prepare(bank, [cache], 4) is None
    assert not checks and any(cut == lane.CUT and "stock FP16" in reason for cut, reason in counts.refused)
    monkeypatch.setenv(launch_cuts.ENV, "a,+dense_causal_attention")
    assert lane.prepare(bank, [cache], 4) is None
    assert checks == [lane.CUT]


def test_a_rare_width_at_a_64k_view_keeps_the_library_reduction_unpriced(monkeypatch):
    from types import SimpleNamespace

    keys = SimpleNamespace(shape=(1, 4, 65797, 256), dtype=mx.bfloat16)
    cache = SimpleNamespace(attention_rows=65797, keys=keys)
    model = SimpleNamespace(args=SimpleNamespace(num_attention_heads=16))
    bank = SimpleNamespace(runtime=SimpleNamespace(model=model), primary_width=4)
    admitted = []
    monkeypatch.setattr(launch_cuts, "serves", lambda cut: admitted.append(cut) or False)
    monkeypatch.setenv(launch_cuts.ENV, "a")
    with launch_cuts.capture_forward() as counts:
        assert lane.prepare(bank, [cache], 2) is None
    assert not admitted
    assert any(cut == lane.CUT and "only the 4-row verify" in reason for cut, reason in counts.refused)
    # The request's own width, and any width below 64K, go on to the ordinary admission.
    assert lane.prepare(bank, [cache], 4) is None and admitted == [lane.CUT]
    cache.attention_rows = 40000
    assert lane.prepare(bank, [cache], 2) is None and admitted == [lane.CUT, lane.CUT]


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
