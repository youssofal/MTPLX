"""The two products of a prompt's mixers: every bit of the walks that shipped before them."""

import mlx.core as mx
import pytest

from mtplx.kernels import hc_prefill_nax, prompt_mixer
from mtplx.kernels.prompt_mixer import Walk

pytestmark = pytest.mark.skipif(not hc_prefill_nax.available(), reason="needs the M5's matrix units")


def _mixer(rows, hidden, rank, bits, group, dtype):
    keys = mx.random.split(mx.random.key(rows + hidden + bits), 5)
    streams = mx.random.normal((rows, 4 * hidden), key=keys[0]) * 2.0 ** mx.random.randint(-6, 5, (rows, 1), key=keys[1]).astype(mx.float32)
    w = mx.random.randint(0, 1 << 31, (rank, 4 * hidden * bits // 32), key=keys[2]).astype(mx.uint32) * 2 + 1
    scales = (0.0005 + 0.004 * mx.random.uniform(shape=(rank, 4 * hidden // group), key=keys[3])).astype(dtype)
    biases = (-0.3 * mx.random.uniform(shape=(rank, 4 * hidden // group), key=keys[4])).astype(dtype)
    return streams.astype(dtype), w, scales, biases


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("walk", [Walk(1, 64), Walk(1, 32), Walk(2, 64), Walk(2, 32)])
@pytest.mark.parametrize("hidden, rank, bits, group", [(2048, 256, 8, 64), (2048, 256, 4, 32), (2560, 320, 8, 64), (2560, 320, 4, 64)])
def test_every_bit_of_the_walk_before_it(walk, hidden, rank, bits, group, dtype):
    for rows in (32, 33, 47, 113, 512, 700):
        streams, w, scales, biases = _mixer(rows, hidden, rank, bits, group, dtype)
        shape = dict(hc=4, hidden=hidden, bits=bits, group_size=group)
        want = hc_prefill_nax._down_quant_before(streams, w, scales, biases, **shape)
        got = prompt_mixer.down(streams, w, scales, biases, walk=walk, **shape)
        assert mx.all(mx.isfinite(want)) and want.shape == got.shape
        assert mx.array_equal(want.view(mx.uint16), got.view(mx.uint16)), (rows, int((want.view(mx.uint16) != got.view(mx.uint16)).sum()))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("inject", [True, False])
@pytest.mark.parametrize("hidden, rank, bits, group", [(2048, 256, 8, 64), (2048, 256, 4, 32), (2560, 320, 8, 64), (2560, 320, 4, 64)])
def test_the_way_back_keeps_every_bit(hidden, rank, bits, group, inject, dtype):
    for rows in (32, 33, 47, 113, 512, 700):
        streams, *_ = _mixer(rows, hidden, rank, bits, group, dtype)
        keys = mx.random.split(mx.random.key(rows), 5)
        small = (mx.random.normal((rows, rank), key=keys[0]) * 2.0 ** mx.random.randint(-4, 5, (rows, 1), key=keys[1]).astype(mx.float32)).astype(dtype)
        w = mx.random.randint(0, 1 << 31, (4 * hidden, rank * bits // 32), key=keys[2]).astype(mx.uint32) * 2 + 1
        scales = (0.0005 + 0.01 * mx.random.uniform(shape=(4 * hidden, rank // group), key=keys[3])).astype(dtype)
        biases = (-0.6 * mx.random.uniform(shape=(4 * hidden, rank // group), key=keys[4])).astype(dtype)
        partials = mx.random.normal((rows, 4, 4)) if inject else mx.zeros((1,))
        shape = dict(hc=4, hidden=hidden, bits=bits, group_size=group, inject=inject)
        want = hc_prefill_nax._up_quant_before(small, w, scales, biases, streams, partials, **shape)
        got = prompt_mixer.up(small, w, scales, biases, streams, partials, **shape)
        for a, b in list(zip(want, got))[: 2 if inject else 1]:
            assert mx.all(mx.isfinite(a)) and a.shape == b.shape
            assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)), (rows, int((a.view(mx.uint16) != b.view(mx.uint16)).sum()))
