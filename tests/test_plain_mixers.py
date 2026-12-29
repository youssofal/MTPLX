"""The two products of a plain 16-bit mixer at 16 rows and more: the library's bits in three launches a read, without a copy of the weights."""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx import nax_detect
from mtplx.kernels import hc_verify_read as read
from mtplx.kernels import launch_cuts, plain_mixers
from mtplx.models.qwen4_exp import GatedResidual

pytestmark = pytest.mark.skipif(not nax_detect.nax_available(), reason="needs the M5's matrix units")
TYPES = pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])


def _parts(dtype, rows, seed=0):
    keys = mx.random.split(mx.random.key(seed), 4)
    draw = lambda key, scale, *shape: (mx.random.normal(shape, key=key) * scale).astype(dtype)
    return draw(keys[0], 1.5, rows, 8192), draw(keys[1], 0.05, 256, 8192), draw(keys[2], 0.05, 8192, 256), draw(keys[3], 0.05, 4, 8192)


def _mixer(dtype, down, up, write=None):
    mixer = GatedResidual(SimpleNamespace(hc_count=4, hidden_size=2048, hc_lowrank=256, rms_norm_eps=1e-6), use_combine=write is not None)
    mixer.set_dtype(dtype)
    mixer.input_mix_weight_down.weight, mixer.input_mix_weight_up.weight = down, up
    if write is not None:
        mixer.block_inject_weight.weight = write
    return mixer


@TYPES
@pytest.mark.parametrize("rows", [16, 17, 24, 32, 40, 48, 63, 64])
@pytest.mark.parametrize("writes", [True, False], ids=["read", "last_mixer"])
def test_every_bit_is_the_librarys(dtype, rows, writes):
    x, down, up, write = _parts(dtype, rows, seed=rows)
    write, table = write if writes else None, read.sigmoid_table(dtype)
    want = read._tiled_m16_products(x, down, up, write, table, hc=4, eps=1e-6, fused_down_inject=False)
    got = plain_mixers.products(x, down, up, write, table)
    assert launch_cuts.bits_equal(want[0], got[0])
    assert (want[1] is None) == (got[1] is None) == (not writes)
    assert not writes or launch_cuts.bits_equal(want[1], got[1])


@TYPES
def test_a_check_of_sixteen_rows_reads_the_matrices_where_they_lie(dtype, monkeypatch):
    """Eight agents with a draft each: the same bits as before, none of the library's products, and no second copy of a pack's down matrices
    (341 MB of the 35B)."""

    x, down, up, write = _parts(dtype, 16)
    mixer = _mixer(dtype, down, up, write)

    assert plain_mixers.serves((4, 2048, 256), dtype)  # now, because its first-use check launches the library's products
    products, matmul = [], mx.matmul
    monkeypatch.setattr(mx, "matmul", lambda a, b: products.append(b.shape) or matmul(a, b))
    both, library = {}, {}
    for ours in (False, True):
        with read._fused_down_inject_override(ours):
            both[ours] = read.read_rows(x, mixer.hc_norm.weight, down, up, write, None, None, hc=4, eps=1e-6, sigmoid=read.sigmoid_table(dtype))
        library[ours], products[:] = list(products), []
    assert all(launch_cuts.bits_equal(a, b) for a, b in zip(both[False], both[True]))
    assert library == {False: [(8192, 256), (8192, 4), (256, 8192)], True: []}

    model = nn.Module()
    model.layers = [nn.Module()]
    model.layers[0].attn_hyper_connection = model.layers[0].mlp_hyper_connection = mixer
    before = len(read.cached_down_inject_arrays())
    assert read._prime_down_inject_weights(model) == 0 and len(read.cached_down_inject_arrays()) == before
