"""GPU bit-equality of R09 and R10 with hyper_connection_v3.

R09 (width-1 read) and R10 (verify rows 2 to 4) use the reduction order of the
v3 read. Each output must be bit-equal to v3 on the same row.
"""

from __future__ import annotations

import types

import mlx.core as mx
import pytest

from mtplx.kernels import hyper_connection_v3 as v3
from mtplx.kernels.r09_hc import r09_read2
from mtplx.kernels.r10_hc_rows import r10_read_rows, r10_read_vec

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")

HC = 4
SHAPES = [(2048, 256), (2560, 320)]  # (hidden, lowrank). 2048/256 = Qwen4-35B-A3B.


def _linear(rng_key, shape, scale):
    return types.SimpleNamespace(
        weight=(mx.random.normal(shape, key=rng_key) * scale).astype(mx.float16)
    )


def _setup(hidden, lowrank, seed, rows=1):
    keys = mx.random.split(mx.random.key(seed), 7)
    k = HC * hidden
    module = types.SimpleNamespace(
        input_mix_weight_down=_linear(keys[0], (lowrank, k), 0.02),
        input_mix_weight_up=_linear(keys[1], (k, lowrank), 0.05),
        block_inject_weight=_linear(keys[2], (HC, k), 0.02),
    )
    pack = v3.prepare_v3_pack(module)
    wn = (1.0 + 0.1 * mx.random.normal((k,), key=keys[3])).astype(mx.float16)
    x = (mx.random.normal((rows, k), key=keys[4]) * 0.5).astype(mx.float16)
    bo = (mx.random.normal((rows, hidden), key=keys[5]) * 0.5).astype(mx.float16)
    inj = (2.0 * mx.sigmoid(mx.random.normal((rows, HC), key=keys[6]))).astype(mx.float16)
    mx.eval(pack, wn, x, bo, inj)
    return pack, wn, x, bo, inj


def _v3_row(x, wn, pack, bo, inj, hidden, lowrank, pending):
    if pending:
        return v3.fused_hyper_read_v3_pending(
            x, wn, pack, bo, inj, hc=HC, hidden=hidden, lowrank=lowrank
        )
    mixed, inject = v3.fused_hyper_read_v3(x, wn, pack, hc=HC, hidden=hidden, lowrank=lowrank)
    return mixed, inject, x


def _same(a, b):
    mx.eval(a, b)
    return a.shape == b.shape and a.dtype == b.dtype and bool(mx.array_equal(a, b).item())


@pytest.fixture(params=["device", 256], ids=["v3_device_tg", "v3_tg256"])
def v3_tg(request, monkeypatch):
    # 256 forces the M1/M2 threadgroup (NORM_PASSES = 4) in the v3 reference.
    if request.param == 256:
        monkeypatch.setattr(v3, "device_threadgroup_cap", lambda: 256)
    return request.param


@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("hidden,lowrank", SHAPES)
def test_r09_is_bit_equal_to_v3(v3_tg, hidden, lowrank, pending):
    pack, wn, x, bo, inj = _setup(hidden, lowrank, seed=11 + hidden)
    pend = (bo[0], inj[0]) if pending else None
    got = r09_read2(x[0], wn, pack, HC, hidden, lowrank, pend)
    want = _v3_row(x[0], wn, pack, bo[0], inj[0], hidden, lowrank, pending)
    for name, a, b in zip(("mixed", "inject", "written"), got, want):
        assert _same(a, b), f"R09 {name} differs from v3 (hidden={hidden}, pending={pending})"


@pytest.mark.parametrize("reader", ["rows_mix", "rows_loop", "vec"])
@pytest.mark.parametrize("rows", [2, 3, 4])
@pytest.mark.parametrize("hidden,lowrank", SHAPES)
def test_r10_rows_are_bit_equal_to_v3(v3_tg, hidden, lowrank, rows, reader):
    pack, wn, x, bo, inj = _setup(hidden, lowrank, seed=29 + hidden + rows, rows=rows)
    if reader == "vec":
        mixed, inject, written = r10_read_vec(x, wn, pack, HC, hidden, lowrank, (bo, inj))
    else:
        loop = reader == "rows_loop"
        mixed, inject, written = r10_read_rows(
            x, wn, pack, HC, hidden, lowrank, (bo, inj), loop_down=loop, loop_up=True
        )
    for r in range(rows):
        want = _v3_row(x[r], wn, pack, bo[r], inj[r], hidden, lowrank, True)
        got = (mixed[r], inject[r], written.reshape(rows, -1)[r])
        for name, a, b in zip(("mixed", "inject", "written"), got, want):
            assert _same(a, b), f"R10 {reader} row {r} {name} differs from v3 (hidden={hidden})"
