"""Launch cut ``hc_v3_pending``: the one-row hyper-connection read with the pending write inside.

At one row the MLP read was three launches (the residual write, then the
read's two kernels).  With the cut the read's first kernel makes the written
stream itself.  The three outputs (mixed input, written stream, inject gates)
must be the same bits, in an eager forward and in a compiled one.
"""

from __future__ import annotations

import mlx.core as mx
import pytest
from mlx.utils import tree_map

from mtplx.attention_context import attention_phase
from mtplx.kernels import hyper_connection_v3 as v3
from mtplx.kernels import launch_cuts
from mtplx.models.qwen4_exp import GatedResidual, TextArgs

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("MTPLX_FUSED_HC_V3", "1")
    monkeypatch.setenv(launch_cuts.ENV, f"a,+{v3.PENDING_CUT}")
    launch_cuts.reset_for_tests()
    yield
    launch_cuts.reset_for_tests()


def _module(dtype=mx.bfloat16) -> GatedResidual:
    mx.random.seed(23)
    module = GatedResidual(TextArgs())
    module.hc_norm.weight = 1.0 + 0.2 * mx.random.normal(module.hc_norm.weight.shape)
    module.update(tree_map(lambda p: p.astype(dtype), module.parameters()))
    mx.eval(module.parameters())
    return module


def _inputs(seed: int, dtype=mx.bfloat16, scale: float = 3.0):
    keys = mx.random.split(mx.random.key(seed), 3)
    hyper = (mx.random.normal((1, 1, 10240), key=keys[0]) * scale).astype(dtype)
    block = (mx.random.normal((1, 1, 2560), key=keys[1]) * 2.0).astype(dtype)
    gates = mx.random.uniform(0.0, 2.0, (1, 1, 4), key=keys[2]).astype(dtype)
    mx.eval(hyper, block, gates)
    return hyper, block, gates


def _read(module, hyper, block, gates, *, compiled: bool):
    def call(h, b, g):
        with launch_cuts.traced_body():
            return module(h, pending=(b, g))

    with attention_phase("ar_decode"):
        out = mx.compile(call)(hyper, block, gates) if compiled else module(hyper, pending=(block, gates))
        mx.eval(*out)
    return out


def test_the_cut_is_proven_on_this_gpu():
    assert launch_cuts.serves(v3.PENDING_CUT), launch_cuts.report()[v3.PENDING_CUT]["off_reason"]


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("seed,scale", [(1, 3.0), (2, 0.05), (3, 60.0)])
def test_pending_read_equals_the_write_then_the_read(monkeypatch, seed, scale, compiled):
    module = _module()
    hyper, block, gates = _inputs(seed, scale=scale)
    monkeypatch.setenv(launch_cuts.ENV, f"a,-{v3.PENDING_CUT}")
    want = _read(module, hyper, block, gates, compiled=compiled)
    assert launch_cuts.report()[v3.PENDING_CUT]["engaged"] == 0
    monkeypatch.setenv(launch_cuts.ENV, f"a,+{v3.PENDING_CUT}")
    got = _read(module, hyper, block, gates, compiled=compiled)
    assert launch_cuts.report()[v3.PENDING_CUT]["engaged"] == 1
    for left, right in zip(want, got):
        assert launch_cuts.bits_equal(left, right)


def test_a_read_without_a_pending_write_is_the_shipped_read():
    module = _module()
    hyper, _block, _gates = _inputs(5)
    with attention_phase("ar_decode"):
        out = module(hyper)
        mx.eval(*out)
    assert launch_cuts.report()[v3.PENDING_CUT]["engaged"] == 0


def test_the_written_stream_keeps_nothing_else_alive():
    module = _module()
    hyper, block, gates = _inputs(9)

    def rounds(count):
        stream = hyper
        with attention_phase("ar_decode"):
            for _ in range(count):
                _mixed, stream, _inject = module(stream, pending=(block * 0.01, gates))
                mx.eval(stream)
        return stream

    held = rounds(20)
    mx.synchronize()
    mx.clear_cache()
    start = int(mx.get_active_memory())
    held = rounds(200)
    mx.synchronize()
    mx.clear_cache()
    grown = int(mx.get_active_memory()) - start
    # A written stream is a view of 11 private copies (225 KB): one may stay, 200 may not.
    assert grown < 1_000_000, grown
    del held
