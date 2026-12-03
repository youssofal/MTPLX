"""Launch cut ``hc_mixer_row``: a stream mixer at one row in three launches, bit for bit.

A mixer is the hyper-connection read without the inject projection (the
trunk's last module and the draft head's).  The cut binds a mixer only after
its own weights give its stock chain's bits through the one-row kernels,
eagerly and under ``mx.compile``.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx.attention_context import attention_phase
from mtplx.kernels import hc_verify_read, launch_cuts
from mtplx.models import qwen4_exp

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")

CUT = hc_verify_read.MIXER_CUT


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    monkeypatch.delenv("MTPLX_FUSED_HC", raising=False)
    launch_cuts.reset_for_tests()
    yield
    launch_cuts.reset_for_tests()


def _mixer(seed: int = 5, dtype=mx.bfloat16, combine: bool = False, **geometry):
    mx.random.seed(seed)
    module = qwen4_exp.GatedResidual(qwen4_exp.TextArgs(**geometry), use_combine=combine)
    module.hc_norm.weight = 1.0 + 0.1 * mx.random.normal(module.hc_norm.weight.shape)
    module.set_dtype(dtype)
    mx.eval(module.parameters())
    return module


def _stream(module, rows: int, seed: int, scale: float = 2.0, dtype=None):
    width = int(module.hc_count) * int(module.hidden_size)
    x = mx.random.normal((1, rows, width), key=mx.random.key(seed)) * scale
    return x.astype(dtype or module.hc_norm.weight.dtype)


def _unbound(module, call):
    """``call()`` with the mixer taken off the lane: the stock chain."""

    table = module.__dict__.get(hc_verify_read.MIXER_ATTR)
    object.__setattr__(module, hc_verify_read.MIXER_ATTR, None)
    try:
        out = call()
        mx.eval(out)
    finally:
        object.__setattr__(module, hc_verify_read.MIXER_ATTR, table)
    return out


def _engaged() -> int:
    return launch_cuts.report()[CUT]["engaged"]


def _declines() -> int:
    return sum(launch_cuts.report()[CUT]["declined"].values())


def test_the_cut_is_in_the_default_set_and_proven_on_this_gpu():
    assert CUT in launch_cuts.DEFAULT_ON
    assert launch_cuts.serves(CUT), launch_cuts.report()[CUT]["off_reason"]


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("phase", ["unknown", "ar_decode", "decode_verify", "prefill"])
@pytest.mark.parametrize("scale", [0.02, 2.0, 60.0])
def test_a_bound_mixer_reads_one_row_with_the_stock_bits_in_every_phase(dtype, phase, scale):
    module = _mixer(dtype=dtype)
    report = hc_verify_read.install_mixers({"trunk": module, "draft head": None})
    assert report["bound"] == ["trunk"] and not report["declined"]
    x = _stream(module, 1, seed=31, scale=scale)
    with attention_phase(phase):
        want = _unbound(module, lambda: module(x))
        before = _engaged()
        got = module(x)
        mx.eval(got)
    assert _engaged() == before + 1
    assert launch_cuts.bits_equal(want, got)


def test_a_bound_mixer_reads_one_row_with_the_stock_bits_under_compile():
    module = _mixer(seed=6)
    hc_verify_read.install_mixers({"trunk": module})
    x = _stream(module, 1, seed=32)
    want = _unbound(module, lambda: mx.compile(lambda s: module(s))(x))
    before = _engaged()
    got = mx.compile(lambda s: module(s))(x)
    mx.eval(got)
    assert _engaged() == before + 1
    assert launch_cuts.bits_equal(want, got)


def test_a_bound_mixer_runs_three_launches_worth_of_kernels():
    module = _mixer(seed=7)
    hc_verify_read.install_mixers({"draft head": module})
    assert hc_verify_read.mixer_engagement()["bound"] == ("draft head",)
    x = _stream(module, 1, seed=33)
    mixed = hc_verify_read.mixer_row(module, x)
    assert mixed is not None and tuple(mixed.shape) == (1, 1, int(module.hidden_size))
    assert mixed.dtype == x.dtype


@pytest.mark.parametrize("rows", [2, 4, 9])
def test_other_widths_keep_their_own_lanes(rows):
    module = _mixer(seed=8)
    hc_verify_read.install_mixers({"trunk": module})
    x = _stream(module, rows, seed=34)
    assert hc_verify_read.mixer_row(module, x) is None
    want = _unbound(module, lambda: module(x))
    before = _engaged()
    got = module(x)
    mx.eval(got)
    assert _engaged() == before and _declines() == 0
    assert launch_cuts.bits_equal(want, got)


def test_a_stream_of_another_element_type_keeps_the_stock_chain_and_is_counted():
    module = _mixer(seed=9)
    hc_verify_read.install_mixers({"trunk": module})
    x = _stream(module, 1, seed=35, dtype=mx.float32)
    want = _unbound(module, lambda: module(x))
    got = module(x)
    mx.eval(got)
    assert _declines() == 1 and _engaged() == 0
    assert launch_cuts.bits_equal(want, got)


def test_a_read_with_inject_rows_is_never_bound():
    module = _mixer(seed=10, combine=True)
    report = hc_verify_read.install_mixers({"layer read": module})
    assert not report["bound"] and "not a mixer" in report["declined"]["layer read"]
    assert module.__dict__.get(hc_verify_read.MIXER_ATTR) is None
    assert _declines() == 1


def test_a_replaced_projection_keeps_the_stock_chain():
    module = _mixer(seed=11)
    width = int(module.hc_count) * int(module.hidden_size)
    module.input_mix_weight_down = nn.Linear(width, module.input_mix_weight_down.weight.shape[0], bias=True)
    module.set_dtype(mx.bfloat16)
    report = hc_verify_read.install_mixers({"trunk": module})
    assert not report["bound"] and "projections" in report["declined"]["trunk"]
    x = _stream(module, 1, seed=36)
    assert hc_verify_read.mixer_row(module, x) is None


def test_the_switch_and_an_operators_own_read_leave_the_stock_chain(monkeypatch):
    module = _mixer(seed=12)
    assert hc_verify_read.install_mixers({"trunk": module})["bound"] == ["trunk"]
    x = _stream(module, 1, seed=37)

    monkeypatch.setenv(launch_cuts.ENV, f"a,-{CUT}")
    launch_cuts.reset_for_tests()
    assert hc_verify_read.mixer_row(module, x) is None  # bound earlier, switched off since
    report = hc_verify_read.install_mixers({"trunk": module})
    assert not report["bound"] and module.__dict__.get(hc_verify_read.MIXER_ATTR) is None

    monkeypatch.delenv(launch_cuts.ENV)
    launch_cuts.reset_for_tests()
    monkeypatch.setenv("MTPLX_FUSED_HC", "1")
    report = hc_verify_read.install_mixers({"trunk": module})
    assert not report["bound"] and "MTPLX_FUSED_HC" in report["declined"]["trunk"]


def test_no_read_is_served_while_a_probe_runs_the_stock_chain():
    module = _mixer(seed=13)
    hc_verify_read.install_mixers({"trunk": module})
    x = _stream(module, 1, seed=38)
    before = _engaged()
    want = hc_verify_read._mixer_stock(module, x, compiled=False)
    assert _engaged() == before
    got = module(x)
    mx.eval(got)
    assert launch_cuts.bits_equal(want, got)


@pytest.mark.parametrize("geometry", [{"hidden_size": 64, "hc_lowrank": 16}, {"hidden_size": 256, "hc_lowrank": 32}])
def test_a_small_mixer_is_bound_only_if_it_proves_itself_and_reads_the_stock_bits_either_way(geometry):
    module = _mixer(seed=14, **geometry)
    report = hc_verify_read.install_mixers({"trunk": module})
    assert bool(report["bound"]) != bool(report["declined"])
    x = _stream(module, 1, seed=39)
    with attention_phase("unknown"):
        want = _unbound(module, lambda: module(x))
        got = module(x)
        mx.eval(got)
    assert launch_cuts.bits_equal(want, got)
