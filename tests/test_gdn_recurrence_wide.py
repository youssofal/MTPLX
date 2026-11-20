"""The 32-column GDN prefill recurrence kernel (mtplx.kernels.gdn_recurrence_wide).

Class C against mlx-lm's kernel: the same statements a column, a row's 128
products added in another order.  Random tensors at this family's geometry;
no model.  Needs a Metal GPU.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models import gated_delta as stock

from mtplx.attention_context import attention_phase
from mtplx.kernels import gdn_recurrence_wide as wide

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available() or mx.default_device() != mx.gpu,
    reason="the recurrence kernel needs a Metal GPU",
)


def _case(rows, *, key_heads=16, value_heads=48, key_dim=128, value_dim=128, dtype=mx.bfloat16, seed=0):
    mx.random.seed(seed)
    q = (mx.random.normal((1, rows, key_heads, key_dim)) * key_dim**-0.5).astype(dtype)
    k = mx.random.normal((1, rows, key_heads, key_dim))
    k = (k / mx.sqrt((k * k).sum(-1, keepdims=True))).astype(dtype)
    v = mx.random.normal((1, rows, value_heads, value_dim)).astype(dtype)
    a = mx.random.normal((1, rows, value_heads)).astype(dtype)
    b = mx.random.normal((1, rows, value_heads)).astype(dtype)
    A_log = mx.random.normal((value_heads,)) * 0.5
    dt_bias = mx.random.normal((value_heads,)) * 0.5
    state = (mx.random.normal((1, value_heads, value_dim, key_dim)) * 0.1).astype(mx.float32)
    mx.eval(q, k, v, a, b, A_log, dt_bias, state)
    return q, k, v, a, b, A_log, dt_bias, state


def _gates(a, b, A_log, dt_bias):
    return stock.compute_g(A_log, a, dt_bias), mx.sigmoid(b)


def _relative_rms(ours, reference):
    ours = np.array(ours.astype(mx.float32), dtype=np.float64)
    reference = np.array(reference.astype(mx.float32), dtype=np.float64)
    return float(np.sqrt(np.mean((ours - reference) ** 2)) / np.sqrt(np.mean(reference**2)))


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv(wide.ENV, "1")
    monkeypatch.setattr(wide, "_CHECKED", {})
    monkeypatch.setattr(wide, "_LAST_CHECK", {})
    monkeypatch.setattr(wide, "_STATS", dict.fromkeys(wide._STATS, 0))
    # The arithmetic cases below use short forwards; the shipped floor has
    # its own test.
    monkeypatch.setattr(wide, "MIN_ROWS", 32)


@pytest.mark.parametrize(
    "name,rows,kwargs",
    [
        ("family-geometry", 300, {}),
        ("float16", 96, {"dtype": mx.float16}),
        ("float32-rows", 64, {"dtype": mx.float32}),
        ("one-value-head-a-key-head", 80, {"key_heads": 4, "value_heads": 4}),
        ("two-lanes-a-row", 80, {"key_heads": 2, "value_heads": 6, "key_dim": 64, "value_dim": 32}),
        ("one-lane-a-row", 80, {"key_heads": 2, "value_heads": 4, "key_dim": 32, "value_dim": 64}),
    ],
)
def test_the_kernel_is_the_stock_recurrence_to_float32_rounding(name, rows, kwargs):
    q, k, v, a, b, A_log, dt_bias, state = _case(rows, **kwargs)
    g, beta = _gates(a, b, A_log, dt_bias)
    assert wide._applies(q, k, v, g, beta, state, None), name
    ours_y, ours_state = wide._launch(q, k, v, g, beta, state)
    stock_y, stock_state = stock.gated_delta_kernel(q, k, v, g, beta, state)
    mx.eval(ours_y, ours_state, stock_y, stock_state)
    assert ours_y.dtype == stock_y.dtype and ours_state.dtype == mx.float32
    assert tuple(ours_y.shape) == tuple(stock_y.shape)
    assert np.isfinite(np.array(ours_y.astype(mx.float32))).all()
    assert _relative_rms(ours_state, stock_state) <= 1e-6, name
    assert _relative_rms(ours_y, stock_y) <= 2e-4, name
    # The step-by-step float32 definition: no further from it than the stock kernel.
    ops_y, ops_state = stock.gated_delta_ops(q, k, v, g, beta, state)
    mx.eval(ops_y, ops_state)
    assert _relative_rms(ours_state, ops_state) <= max(2e-6, 2 * _relative_rms(stock_state, ops_state)), name


def test_a_row_does_not_depend_on_the_rows_after_it():
    q, k, v, a, b, A_log, dt_bias, state = _case(160)
    g, beta = _gates(a, b, A_log, dt_bias)
    whole_y, _ = wide._launch(q, k, v, g, beta, state)
    part_y, part_state = wide._launch(q[:, :70], k[:, :70], v[:, :70], g[:, :70], beta[:, :70], state)
    rest_y, rest_state = wide._launch(q[:, 70:], k[:, 70:], v[:, 70:], g[:, 70:], beta[:, 70:], part_state)
    _, whole_state = wide._launch(q, k, v, g, beta, state)
    mx.eval(whole_y, part_y, rest_y, rest_state, whole_state)
    assert np.array_equal(np.array(whole_y[:, :70].view(mx.uint16)), np.array(part_y.view(mx.uint16)))
    # Two forwards over a split are the one forward, bit for bit.
    assert np.array_equal(np.array(whole_y[:, 70:].view(mx.uint16)), np.array(rest_y.view(mx.uint16)))
    assert np.array_equal(np.array(whole_state.view(mx.uint32)), np.array(rest_state.view(mx.uint32)))


def test_it_serves_prefill_after_one_check_and_nothing_else(capfd):
    q, k, v, a, b, A_log, dt_bias, state = _case(200)
    g, beta = _gates(a, b, A_log, dt_bias)
    assert wide.recurrence(q, k, v, g, beta, state) is None  # no phase: not prefill
    with attention_phase("verify"):
        assert wide.recurrence(q, k, v, g, beta, state) is None
    assert wide.stats()["checks"] == 0
    with attention_phase("prefill"):
        first = wide.recurrence(q, k, v, g, beta, state)
        second = wide.recurrence(q, k, v, g, beta, state)
        assert wide.recurrence(q[:, :8], k[:, :8], v[:, :8], g[:, :8], beta[:, :8], state) is None
        assert wide.recurrence(q, k, v, g, beta, state, mx.ones((1, 200), dtype=mx.bool_)) is None
        vector_gate = mx.broadcast_to(g[..., None], (*g.shape, 128))
        assert wide.recurrence(q, k, v, vector_gate, beta, state) is None
    expected = wide._launch(q, k, v, g, beta, state)
    mx.eval(*first, *second, *expected)
    for got in (first, second):
        assert np.array_equal(np.array(got[0].view(mx.uint16)), np.array(expected[0].view(mx.uint16)))
        assert np.array_equal(np.array(got[1].view(mx.uint32)), np.array(expected[1].view(mx.uint32)))
    report = wide.stats()
    assert report["checks"] == 1 and report["calls"] == 2
    assert report["check_failures"] == report["fallbacks"] == 0
    assert report["last_check"]["output_rms"] <= wide._OUTPUT_RMS_BOUND
    assert report["last_check"]["state_rms"] <= wide._STATE_RMS_BOUND
    assert "[gdn-wide-recurrence] on for" in capfd.readouterr().err


def test_a_failed_check_hands_every_forward_back_to_the_stock_kernel(monkeypatch, capfd):
    monkeypatch.setattr(wide, "_STATE_RMS_BOUND", 0.0)
    q, k, v, a, b, A_log, dt_bias, state = _case(120)
    with attention_phase("prefill"):
        outs = [wide.gated_delta_update(q, k, v, a, b, A_log, dt_bias, state) for _ in range(3)]
    reference = stock.gated_delta_update(q, k, v, a, b, A_log, dt_bias, state)
    mx.eval(*reference, *[x for out in outs for x in out])
    for out in outs:
        assert np.array_equal(np.array(out[0].view(mx.uint16)), np.array(reference[0].view(mx.uint16)))
        assert np.array_equal(np.array(out[1].view(mx.uint32)), np.array(reference[1].view(mx.uint32)))
    report = wide.stats()
    assert report["checks"] == 1 and report["check_failures"] == 1
    assert report["fallbacks"] == 3 and report["calls"] == 0
    assert "[gdn-wide-recurrence] off for" in capfd.readouterr().err
    from mtplx import demotions

    assert "gdn_wide_recurrence_check_failed" in demotions.KINDS


def test_a_kernel_that_does_not_build_hands_back_too(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no such pipeline on this GPU")

    monkeypatch.setattr(wide, "_launch", broken)
    q, k, v, a, b, A_log, dt_bias, state = _case(64)
    g, beta = _gates(a, b, A_log, dt_bias)
    with attention_phase("prefill"):
        assert wide.recurrence(q, k, v, g, beta, state) is None
    assert wide.stats()["check_failures"] == 1 and wide.stats()["fallbacks"] == 1


def test_an_unchecked_call_inside_a_compiled_step_is_not_served(monkeypatch):
    import mtplx.compile_state as compile_state

    monkeypatch.setattr(compile_state, "in_compiled_step_body", lambda: True)
    q, k, v, a, b, A_log, dt_bias, state = _case(64)
    g, beta = _gates(a, b, A_log, dt_bias)
    with attention_phase("prefill"):
        assert wide.recurrence(q, k, v, g, beta, state) is None
    assert wide.stats()["unchecked_calls"] == 1 and wide._CHECKED == {}


def test_the_wrapper_is_mlx_lms_function_everywhere_else(monkeypatch):
    q, k, v, a, b, A_log, dt_bias, state = _case(96)
    reference = stock.gated_delta_update(q, k, v, a, b, A_log, dt_bias, state)
    # Outside prefill, and with the switch off inside prefill: mlx-lm's bits.
    outside = wide.gated_delta_update(q, k, v, a, b, A_log, dt_bias, state)
    monkeypatch.setenv(wide.ENV, "0")
    with attention_phase("prefill"):
        switched_off = wide.gated_delta_update(q, k, v, a, b, A_log, dt_bias, state)
    monkeypatch.setenv(wide.ENV, "1")
    with attention_phase("prefill"):
        masked = wide.gated_delta_update(q, k, v, a, b, A_log, dt_bias, state, mx.ones((1, 96), dtype=mx.bool_))
        served = wide.gated_delta_update(q, k, v, a, b, A_log, dt_bias, None)
        fresh_reference = stock.gated_delta_update(q, k, v, a, b, A_log, dt_bias, None)
    masked_reference = stock.gated_delta_update(q, k, v, a, b, A_log, dt_bias, state, mx.ones((1, 96), dtype=mx.bool_))
    mx.eval(*reference, *outside, *switched_off, *masked, *masked_reference, *served, *fresh_reference)
    for got, want in ((outside, reference), (switched_off, reference), (masked, masked_reference)):
        assert np.array_equal(np.array(got[0].view(mx.uint16)), np.array(want[0].view(mx.uint16)))
        assert np.array_equal(np.array(got[1].view(mx.uint32)), np.array(want[1].view(mx.uint32)))
    # No state handed in: zeros, as mlx-lm starts, served by the kernel.
    assert wide.stats()["calls"] == 1
    assert _relative_rms(served[1], fresh_reference[1]) <= 1e-6


def test_what_is_on_with_the_switch_unset(monkeypatch):
    from mtplx import nax_detect

    monkeypatch.delenv(wide.ENV)
    assert wide.enabled() == bool(nax_detect.nax_available())
    monkeypatch.setenv(wide.ENV, "1")
    assert wide.enabled()
    monkeypatch.setenv(wide.ENV, "0")
    assert not wide.enabled()


def test_the_prefill_recurrence_stays_the_parents_route_outside_the_launch_cuts(monkeypatch):
    """The parent ships this route on tensor-unit Macs under its own switch. A
    launch-cut entry for it reported "not default" while it served, and the
    launch-cut switch at 0 ("the shipped graph") must leave it as shipped."""

    from mtplx import nax_detect
    from mtplx.kernels import launch_cuts

    launch_cuts.load_all()
    assert "gdn_prefill_recurrence" not in launch_cuts.CUTS
    assert "gdn_prefill_recurrence" not in launch_cuts.report()
    monkeypatch.delenv(wide.ENV, raising=False)
    for switch in ("0", "a", "a,-packed_verify_attention"):
        monkeypatch.setenv(launch_cuts.ENV, switch)
        assert wide.enabled() == bool(nax_detect.nax_available()), switch


def test_the_35b_geometry_is_the_stock_recurrence_to_float32_rounding():
    # 16 key heads, 32 value heads, 128 x 128: the Qwen 3.6 35B-A3B's layers.
    q, k, v, a, b, A_log, dt_bias, state = _case(256, key_heads=16, value_heads=32)
    g, beta = _gates(a, b, A_log, dt_bias)
    assert wide._applies(q, k, v, g, beta, state, None)
    ours_y, ours_state = wide._launch(q, k, v, g, beta, state)
    stock_y, stock_state = stock.gated_delta_kernel(q, k, v, g, beta, state)
    mx.eval(ours_y, ours_state, stock_y, stock_state)
    assert _relative_rms(ours_state, stock_state) <= 1e-6
    assert _relative_rms(ours_y, stock_y) <= 2e-4


def _hybrid(*, experts: bool):
    from types import SimpleNamespace

    from mlx_lm.models import qwen3_5

    gdn = qwen3_5.GatedDeltaNet.__new__(qwen3_5.GatedDeltaNet)  # the class, no weights
    mlp = SimpleNamespace(switch_mlp=object()) if experts else SimpleNamespace()
    layers = [
        SimpleNamespace(is_linear=True, linear_attn=gdn, mlp=mlp),
        SimpleNamespace(is_linear=False, self_attn=object(), mlp=mlp),
    ]
    return SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=layers)))


def test_the_35b_trunk_is_served_and_the_dense_27b_left_alone(monkeypatch):
    from mlx_lm.models import qwen3_5

    monkeypatch.setattr(qwen3_5, "gated_delta_update", stock.gated_delta_update)
    dense = wide.serve_stock_hybrid_experts(_hybrid(experts=False))
    assert dense == {"served": False, "reason": "dense_mlp_left_on_stock"}
    assert qwen3_5.gated_delta_update is stock.gated_delta_update
    report = wide.serve_stock_hybrid_experts(_hybrid(experts=True))
    assert report["served"] is True and report["layers"] == 1
    assert qwen3_5.gated_delta_update is wide.gated_delta_update
    again = wide.serve_stock_hybrid_experts(_hybrid(experts=True))
    assert again["already"] is True
    # A name somebody else serves is left to them.
    monkeypatch.setattr(qwen3_5, "gated_delta_update", lambda *a, **k: None)
    assert wide.serve_stock_hybrid_experts(_hybrid(experts=True))["reason"] == "name_bound_elsewhere"


def test_a_short_prompt_keeps_the_stock_bits(monkeypatch):
    """Under 128 rows (a short prompt, a short warm suffix) the wrapper is
    mlx-lm's function: the same text as before at a fixed seed, for a few
    milliseconds the kernel would have saved."""

    monkeypatch.undo()
    monkeypatch.setenv(wide.ENV, "1")
    monkeypatch.setattr(wide, "_CHECKED", {})
    monkeypatch.setattr(wide, "_STATS", dict.fromkeys(wide._STATS, 0))
    assert wide.MIN_ROWS == 128
    for rows in (76, 127):
        q, k, v, a, b, A_log, dt_bias, state = _case(rows)
        with attention_phase("prefill"):
            ours = wide.gated_delta_update(q, k, v, a, b, A_log, dt_bias, state)
        reference = stock.gated_delta_update(q, k, v, a, b, A_log, dt_bias, state)
        mx.eval(*ours, *reference)
        assert np.array_equal(np.array(ours[0].view(mx.uint16)), np.array(reference[0].view(mx.uint16)))
        assert np.array_equal(np.array(ours[1].view(mx.uint32)), np.array(reference[1].view(mx.uint32)))
    assert wide.stats()["calls"] == 0 and wide.stats()["checks"] == 0
    q, k, v, a, b, A_log, dt_bias, state = _case(128)
    with attention_phase("prefill"):
        mx.eval(*wide.gated_delta_update(q, k, v, a, b, A_log, dt_bias, state))
    assert wide.stats()["calls"] == 1 and wide.stats()["checks"] == 1


def test_no_portable_prefill_request_prices_or_mutates_recurrent_state(monkeypatch):
    from mtplx.kernels import first_use

    monkeypatch.delenv(wide.ENV, raising=False)
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    monkeypatch.setattr(first_use, "gpu_minima", lambda *args: pytest.fail("race inside prefill"))
    q, k, v, a, b, log, bias, state = _case(256, value_heads=4, key_heads=2)
    original = np.asarray(state).copy()
    g, beta = _gates(a, b, log, bias)
    with attention_phase("prefill"):
        assert wide.recurrence(q, k, v, g, beta, state) is None
    np.testing.assert_array_equal(np.asarray(state), original)
