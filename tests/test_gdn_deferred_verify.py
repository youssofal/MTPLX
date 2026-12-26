"""Tests for ``mtplx.kernels.gdn_deferred_verify`` (class-A deferred-commit GDN verify).

Verifies bit-for-bit exactness (``mx.array_equal`` and ``max_abs_diff == 0.0``)
across multi-round speculative verify chains, both Qwen4-35B-A3B
``(HV=32, HK=16, HD=128)`` and Flash-Next ``(HV=48, HK=16, HD=128)`` geometries,
both ``sigmoid`` and ``silu`` output gates, ``bfloat16`` and ``float16``,
widths ``S in (1, 2, 4, 8, 16)``, single-trace ``mx.compile`` invariance across
changing ``prev_keep``, non-contiguous / stepped state layouts, and final
``flush_deferred_state`` materialization.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

if not mx.metal.is_available():  # pragma: no cover - Metal kernels only
    pytest.skip("Metal is required", allow_module_level=True)

from mtplx.kernels import gdn_commit, gdn_deferred_verify as dv, gdn_rows_fused, launch_cuts
from mtplx.kernels.launch_cuts import COMPILED, EAGER_VERIFY
from mtplx.models.qwen4_exp import SigmoidRMSNormGated, SiLURMSNormGated

from tests.test_gdn_rows_fused import state_layouts


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv(launch_cuts.ENV, f"a,+{dv.CUT}")
    launch_cuts.reset_for_tests()
    dv.reset_for_tests()
    yield
    launch_cuts.reset_for_tests()
    dv.reset_for_tests()


def _make_norm(gate_type: str, dtype: mx.Dtype, seed: int = 17):
    norm = SigmoidRMSNormGated(128) if gate_type == "sigmoid" else SiLURMSNormGated(128)
    norm.weight = (1.0 + 0.2 * mx.random.normal((128,), key=mx.random.key(seed))).astype(dtype)
    mx.eval(norm.weight)
    return norm


def _assert_bit_exact(want: mx.array, got: mx.array, label: str = "") -> None:
    assert tuple(want.shape) == tuple(got.shape), f"{label}: shape {want.shape} != {got.shape}"
    assert want.dtype == got.dtype, f"{label}: dtype {want.dtype} != {got.dtype}"
    assert launch_cuts.bits_equal(want, got), f"{label}: bit mismatch"
    assert bool(mx.array_equal(want, got).item()), f"{label}: array_equal failed"
    wf = want.astype(mx.float32)
    gf = got.astype(mx.float32)
    finite = mx.isfinite(wf)
    assert bool(mx.array_equal(finite, mx.isfinite(gf)).item()), f"{label}: finiteness mismatch"
    diff = mx.where(finite, mx.abs(wf - gf), mx.zeros_like(wf))
    max_diff = float(mx.max(diff).item())
    assert max_diff == 0.0, f"{label}: max_abs_diff={max_diff}"


def _make_layer_params(
    hv: int,
    hk: int,
    dtype: mx.Dtype,
    seed: int,
    *,
    a_log_dtype: mx.Dtype = mx.float32,
):
    hd = 128
    _hv, _hk, _hd, _qk, _v_dim, c = gdn_rows_fused._dims(hv, hk, hd)
    keys = mx.random.split(mx.random.key(seed), 6)
    base_conv = mx.random.normal((1, 3, c), key=keys[0]).astype(dtype)
    conv_w = (mx.random.normal((c, 4), key=keys[1]) * 0.5).astype(dtype)
    A_log = mx.random.normal((hv,), key=keys[2]).astype(a_log_dtype)
    dt_bias = mx.random.normal((hv,), key=keys[3]).astype(dtype)
    base_delta = mx.random.normal((1, hv, hd, hd), key=keys[4]) * 0.3
    mx.eval(base_conv, conv_w, A_log, dt_bias, base_delta)
    return base_conv, conv_w, A_log, dt_bias, base_delta


def _make_round_proj(
    rows: int,
    hv: int,
    hk: int,
    dtype: mx.Dtype,
    seed: int,
    sweep_at: int = 0,
) -> mx.array:
    wide, *_ = gdn_rows_fused._random_case(rows, dtype, seed, sweep_at, mx.float32, hv=hv, hk=hk, hd=128)
    return wide[None, ...]


# ---------------------------------------------------------------------------
# Class-A probe & basic checks
# ---------------------------------------------------------------------------


def test_cut_is_proven_on_this_gpu():
    assert launch_cuts.serves(dv.CUT), launch_cuts.report()[dv.CUT]["off_reason"]


@pytest.mark.parametrize("gate_type", ["sigmoid", "silu"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("context", [COMPILED, EAGER_VERIFY])
def test_output_gate_tables_exact_all_16bit_inputs(gate_type, dtype, context):
    import mlx.nn as nn

    values = gdn_rows_fused._all_inputs(dtype)
    x = (mx.random.normal((1 << 16,), key=mx.random.key(29)) * 0.5).astype(dtype)
    finite = mx.abs(values.astype(mx.float32)) < float("inf")

    def live_gate(z, v):
        g = mx.sigmoid(z.astype(mx.float32)) if gate_type == "sigmoid" else nn.silu(z.astype(mx.float32))
        return (g * v.astype(mx.float32)).astype(dtype)

    want = gdn_rows_fused._in_context(context, live_gate, values, x)
    table = dv.output_gate_table(dtype, context, gate_type)
    got = (table * x.astype(mx.float32)).astype(dtype)
    mx.eval(want, got)
    same = mx.logical_or(mx.logical_not(finite), mx.view(want, mx.uint16) == mx.view(got, mx.uint16))
    assert bool(mx.all(same).item()), (gate_type, dtype, context)


@pytest.mark.parametrize("gate_type", ["sigmoid", "silu"])
def test_gaussian_finite_six_round_chain(gate_type):
    """6 consecutive rounds with realistic Gaussian projections (100% finite outputs, direct diff == 0.0)."""

    hv, hk, hd, S = 32, 16, 128, 4
    _hv, _hk, _hd, _qk, v_dim, c = gdn_rows_fused._dims(hv, hk, hd)
    wide_cols = c + v_dim + 2 * hv
    dtype = mx.bfloat16
    dv.warm_tables((dtype,), (EAGER_VERIFY,), (gate_type,))
    norm = _make_norm(gate_type, dtype, seed=211)
    init_conv, conv_w, A_log, dt_bias, init_delta = _make_layer_params(hv, hk, dtype, seed=212)

    def_conv, def_delta = init_conv, init_delta
    def_cap = dv.empty_capture(S, hv=hv, hk=hk, hd=hd, dtype=dtype, batched=True)
    ref_conv, ref_delta = init_conv, init_delta
    ref_cap = None

    for r, pk in enumerate([0, 2, 1, 4, 3, 2]):
        proj = (mx.random.normal((1, S, wide_cols), key=mx.random.key(3000 + r)) * 1.2).astype(dtype)
        mx.eval(proj)
        if pk > 0:
            flushed = dv.flush_deferred_state(ref_delta, ref_conv, ref_cap, pk, A_log=A_log, dt_bias=dt_bias)
            ref_conv, ref_delta = flushed.conv_state, flushed.delta_state
        cqkv, cz, ca, cb = dv.split_cur_proj(proj, hv=hv, hk=hk, hd=hd)
        ref_y_2d, _, _, _, rk_2d, rv_2d = gdn_rows_fused.stock_rows(
            cqkv.squeeze(0), cz.squeeze(0), ca.squeeze(0), cb.squeeze(0),
            ref_conv.squeeze(0), conv_w, A_log, dt_bias, ref_delta.squeeze(0), norm,
        )
        ref_cap = dv.DeferredGDNCapture(cqkv, rk_2d.reshape(1, S, hk, hd), rv_2d.reshape(1, S, hv, hd), ca, cb)

        got = dv.deferred_gdn_verify_step(
            def_delta, def_conv, def_cap, mx.array([pk], dtype=mx.int32),
            cur_proj=proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
            norm_w=norm.weight, eps=float(norm.eps), output_gate_type=gate_type, context=EAGER_VERIFY,
        )
        mx.eval(ref_y_2d, ref_conv, ref_delta, got)
        ref_y = ref_y_2d.reshape(1, S, hv, hd)
        assert bool(mx.all(mx.isfinite(ref_y)).item()) and bool(mx.all(mx.isfinite(got.y)).item())
        assert bool(mx.array_equal(ref_y, got.y).item())
        assert float(mx.max(mx.abs(ref_y.astype(mx.float32) - got.y.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(ref_delta - got.committed_state)).item()) == 0.0
        assert float(mx.max(mx.abs(ref_conv.astype(mx.float32) - got.committed_conv_state.astype(mx.float32))).item()) == 0.0
        def_conv, def_delta, def_cap = got.committed_conv_state, got.committed_state, got.capture


# ---------------------------------------------------------------------------
# 6-round speculative verify chain (Class-A bit-exactness)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("a_log_in_element_type", [False, True])
@pytest.mark.parametrize("gate_type", ["sigmoid", "silu"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("hv,hk", [(32, 16), (48, 16)])
def test_six_round_speculative_chain_bit_exact(hv, hk, dtype, gate_type, a_log_in_element_type):
    """6 consecutive speculative verify rounds with prev_keep = [0, 2, 1, 4, 3, 2] + final flush.

    Verifies every round's ``y``, ``committed_conv_state``, ``committed_state``,
    and the final ``flush_deferred_state`` bit-for-bit against stock
    ``gdn_rows_fused`` / ``stock_rows`` + ``gdn_commit``.
    """

    hd = 128
    S = 4
    qk, v_dim = hk * hd, hv * hd
    a_log_dtype = dtype if a_log_in_element_type else mx.float32
    dv.warm_tables((dtype,), (EAGER_VERIFY,), (gate_type,))
    norm = _make_norm(gate_type, dtype, seed=100 + hv)
    init_conv, conv_w, A_log, dt_bias, init_delta = _make_layer_params(
        hv, hk, dtype, seed=500 + hv + (0 if dtype == mx.bfloat16 else 17), a_log_dtype=a_log_dtype
    )

    # prev_keep passed into each of the 6 verify rounds:
    # round 0: prev_keep=0 -> accepts 2
    # round 1: prev_keep=2 -> accepts 1
    # round 2: prev_keep=1 -> accepts 4 (full accept!)
    # round 3: prev_keep=4 -> accepts 3
    # round 4: prev_keep=3 -> accepts 2
    # round 5: prev_keep=2 -> accepts 3 (flushed at end via flush_deferred_state)
    prev_keep_schedule = [0, 2, 1, 4, 3, 2]
    final_keep = 3

    def_base_delta = init_delta
    def_base_conv = init_conv
    def_cap = dv.empty_capture(S, hv=hv, hk=hk, hd=hd, dtype=dtype, batched=True)

    ref_committed_delta = init_delta
    ref_committed_conv = init_conv
    ref_prev_rows = None

    for r, pk in enumerate(prev_keep_schedule):
        proj = _make_round_proj(S, hv, hk, dtype, seed=7000 + 97 * r + hv, sweep_at=r * S * v_dim)

        # ---- Reference path: stock gdn_commit (for pk > 0) + gdn_rows_fused / stock_rows ----
        if pk > 0:
            rqkv, rk, rv, ra, rb = ref_prev_rows
            ref_c_conv, ref_c_delta = gdn_commit.replay_step(
                rqkv.squeeze(0),
                rk.reshape(S, qk),
                rv.reshape(S, v_dim),
                ra.squeeze(0),
                rb.squeeze(0),
                ref_committed_conv,
                A_log,
                dt_bias,
                ref_committed_delta,
                pk,
            )
            ref_committed_conv = ref_c_conv.reshape(1, 3, -1)
            ref_committed_delta = ref_c_delta.reshape(1, hv, hd, hd)

        cqkv, cz, ca, cb = dv.split_cur_proj(proj, hv=hv, hk=hk, hd=hd)
        if gate_type == "sigmoid":
            ref_y_2d, _ref_sc, _ref_sd, _ref_q, ref_k_2d, ref_v_2d = gdn_rows_fused.rows_step(
                cqkv.squeeze(0),
                cz.squeeze(0),
                ca.squeeze(0),
                cb.squeeze(0),
                ref_committed_conv.squeeze(0),
                conv_w,
                A_log,
                dt_bias,
                ref_committed_delta.squeeze(0),
                norm.weight,
                eps=float(norm.eps),
                context=EAGER_VERIFY,
            )
        else:
            ref_y_2d, _ref_sc, _ref_sd, _ref_q, ref_k_2d, ref_v_2d = gdn_rows_fused.stock_rows(
                cqkv.squeeze(0),
                cz.squeeze(0),
                ca.squeeze(0),
                cb.squeeze(0),
                ref_committed_conv.squeeze(0),
                conv_w,
                A_log,
                dt_bias,
                ref_committed_delta.squeeze(0),
                norm,
            )
        ref_y = ref_y_2d.reshape(1, S, hv, hd)
        ref_prev_rows = (cqkv, ref_k_2d.reshape(1, S, hk, hd), ref_v_2d.reshape(1, S, hv, hd), ca, cb)

        # ---- Deferred path: single launch! ----
        got = dv.deferred_gdn_verify_step(
            def_base_delta,
            def_base_conv,
            def_cap,
            mx.array([pk], dtype=mx.int32),
            cur_proj=proj,
            conv_w=conv_w,
            A_log=A_log,
            dt_bias=dt_bias,
            norm_w=norm.weight,
            eps=float(norm.eps),
            output_gate_type=gate_type,
            context=EAGER_VERIFY,
        )
        helper_conv = dv.commit_conv_state(def_base_conv, def_cap.qkv, mx.array([pk], dtype=mx.int32))
        mx.eval(ref_y, ref_committed_conv, ref_committed_delta, got, helper_conv)

        _assert_bit_exact(ref_y, got.y, f"round={r} pk={pk} y")
        _assert_bit_exact(ref_committed_conv, got.committed_conv_state, f"round={r} pk={pk} conv")
        _assert_bit_exact(ref_committed_conv, helper_conv, f"round={r} pk={pk} conv_helper")
        _assert_bit_exact(ref_committed_delta, got.committed_state, f"round={r} pk={pk} state")
        _assert_bit_exact(ref_prev_rows[1], got.capture.k, f"round={r} pk={pk} cap.k")
        _assert_bit_exact(ref_prev_rows[2], got.capture.v, f"round={r} pk={pk} cap.v")

        # Advance deferred state for next round (ZERO commit pass!)
        def_base_conv = got.committed_conv_state
        def_base_delta = got.committed_state
        def_cap = got.capture

    # ---- End of generation: materialize final state with flush_deferred_state ----
    flushed = dv.flush_deferred_state(
        def_base_delta,
        def_base_conv,
        def_cap,
        mx.array([final_keep], dtype=mx.int32),
        A_log=A_log,
        dt_bias=dt_bias,
    )
    rqkv, rk, rv, ra, rb = ref_prev_rows
    want_final_conv, want_final_delta = gdn_commit.stock_replay(
        rqkv,
        mx.zeros_like(rk),
        rk,
        rv,
        ra,
        rb,
        ref_committed_conv,
        A_log,
        dt_bias,
        ref_committed_delta,
        final_keep,
    )
    mx.eval(flushed, want_final_conv, want_final_delta)
    _assert_bit_exact(want_final_conv, flushed.conv_state, "final flushed conv")
    _assert_bit_exact(want_final_delta, flushed.delta_state, "final flushed delta")


# ---------------------------------------------------------------------------
# mx.compile: ONE single compiled program handles ALL prev_keep without retracing!
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gate_type", ["sigmoid", "silu"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("hv,hk", [(32, 16), (48, 16)])
def test_mx_compile_single_trace_across_changing_prev_keep(hv, hk, dtype, gate_type):
    """ONE compiled function serves prev_keep = [0, 2, 1, 4, 3, 2] with trace_count == 1."""

    hd = 128
    S = 4
    dv.warm_tables((dtype,), (COMPILED,), (gate_type,))
    # Pre-warm serving_threads outside trace so mx.compile traces zero setup evals.
    assert dv.serving_threads() > 0

    norm = _make_norm(gate_type, dtype, seed=311 + hv)
    init_conv, conv_w, A_log, dt_bias, init_delta = _make_layer_params(
        hv, hk, dtype, seed=611 + hv + (0 if dtype == mx.bfloat16 else 13)
    )

    traces = [0]

    @mx.compile
    def compiled_verify(base_delta, base_conv, prev_cap, prev_keep, cur_proj):
        traces[0] += 1
        with launch_cuts.traced_body():
            return dv.deferred_gdn_verify_step(
                base_delta,
                base_conv,
                prev_cap,
                prev_keep,
                cur_proj=cur_proj,
                conv_w=conv_w,
                A_log=A_log,
                dt_bias=dt_bias,
                norm_w=norm.weight,
                eps=float(norm.eps),
                output_gate_type=gate_type,
                context=COMPILED,
            )

    @mx.compile
    def compiled_stock_rows(cur_proj, conv_in, delta_in):
        with launch_cuts.traced_body():
            cqkv, cz, ca, cb = dv.split_cur_proj(cur_proj, hv=hv, hk=hk, hd=hd)
            return gdn_rows_fused.stock_rows(
                cqkv.squeeze(0),
                cz.squeeze(0),
                ca.squeeze(0),
                cb.squeeze(0),
                conv_in.squeeze(0),
                conv_w,
                A_log,
                dt_bias,
                delta_in.squeeze(0),
                norm,
            )

    prev_keep_schedule = [0, 2, 1, 4, 3, 2]
    def_delta, def_conv = init_delta, init_conv
    def_cap = dv.empty_capture(S, hv=hv, hk=hk, hd=hd, dtype=dtype, batched=True)

    ref_delta, ref_conv = init_delta, init_conv
    ref_prev_cap = None

    for r, pk in enumerate(prev_keep_schedule):
        proj = _make_round_proj(S, hv, hk, dtype, seed=8200 + 71 * r + hv, sweep_at=r * S * hv * hd)

        if pk > 0:
            flushed_ref = dv.flush_deferred_state(
                ref_delta, ref_conv, ref_prev_cap, pk, A_log=A_log, dt_bias=dt_bias
            )
            ref_conv, ref_delta = flushed_ref.conv_state, flushed_ref.delta_state

        ref_y_2d, _sc, _sd, _q, ref_k_2d, ref_v_2d = compiled_stock_rows(proj, ref_conv, ref_delta)
        cqkv, _cz, ca, cb = dv.split_cur_proj(proj, hv=hv, hk=hk, hd=hd)
        ref_prev_cap = dv.DeferredGDNCapture(
            cqkv, ref_k_2d.reshape(1, S, hk, hd), ref_v_2d.reshape(1, S, hv, hd), ca, cb
        )

        got = compiled_verify(def_delta, def_conv, def_cap, mx.array([pk], dtype=mx.int32), proj)
        mx.eval(ref_y_2d, ref_conv, ref_delta, got)

        _assert_bit_exact(ref_y_2d.reshape(1, S, hv, hd), got.y, f"compiled round={r} pk={pk} y")
        _assert_bit_exact(ref_conv, got.committed_conv_state, f"compiled round={r} pk={pk} conv")
        _assert_bit_exact(ref_delta, got.committed_state, f"compiled round={r} pk={pk} delta")

        def_conv, def_delta, def_cap = got.committed_conv_state, got.committed_state, got.capture

    # CRITICAL: Changing prev_keep across [0, 2, 1, 4, 3, 2] MUST NOT retrace!
    assert traces[0] == 1, f"expected 1 trace across all prev_keep values, got {traces[0]}"

    # Final flush bit-exactness
    final_keep = 2
    got_final = dv.flush_deferred_state(def_delta, def_conv, def_cap, final_keep, A_log=A_log, dt_bias=dt_bias)
    want_final = dv.flush_deferred_state(ref_delta, ref_conv, ref_prev_cap, final_keep, A_log=A_log, dt_bias=dt_bias)
    mx.eval(got_final, want_final)
    _assert_bit_exact(want_final.conv_state, got_final.conv_state, "compiled final conv")
    _assert_bit_exact(want_final.delta_state, got_final.delta_state, "compiled final delta")


# ---------------------------------------------------------------------------
# Widths S in (1, 2, 4, 8, 16), prev_keep in (0..16), the rows before it fewer and more, general geometries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "S,prev_max,prev_keep",
    [(1, 4, 0), (1, 4, 1), (2, 4, 2), (4, 4, 3), (8, 8, 5), (8, 16, 11), (16, 16, 16)]
    # A check of the 35B takes the open rows of a smaller or larger one over.
    + [(4, 2, 1), (4, 2, 2), (8, 2, 1), (8, 2, 2), (8, 4, 1), (8, 4, 4), (2, 8, 7), (4, 8, 5)],
)
@pytest.mark.parametrize("hv,hk", [(32, 16), (48, 16)])
@pytest.mark.parametrize("gate_type", ["sigmoid", "silu"])
def test_widths_and_prev_keep_sweep(S, prev_max, prev_keep, hv, hk, gate_type):
    dtype = mx.bfloat16
    dv.warm_tables((dtype,), (EAGER_VERIFY,), (gate_type,))
    norm = _make_norm(gate_type, dtype, seed=400 + S + hv)
    base_conv, conv_w, A_log, dt_bias, base_delta = _make_layer_params(hv, hk, dtype, seed=900 + S * 31 + hv)

    prev_proj = _make_round_proj(prev_max, hv, hk, dtype, seed=1200 + prev_max + hv)
    pqkv, pz, pa, pb = dv.split_cur_proj(prev_proj, hv=hv, hk=hk, hd=128)
    _, _, _, _, pk, pv = gdn_rows_fused.stock_rows(
        pqkv.squeeze(0), pz.squeeze(0), pa.squeeze(0), pb.squeeze(0),
        base_conv.squeeze(0), conv_w, A_log, dt_bias, base_delta.squeeze(0), norm,
    )
    cap = dv.DeferredGDNCapture(pqkv, pk.reshape(1, prev_max, hk, 128), pv.reshape(1, prev_max, hv, 128), pa, pb)
    cur_proj = _make_round_proj(S, hv, hk, dtype, seed=1500 + S + hv, sweep_at=256)

    want = dv.stock_deferred_reference(
        base_delta, base_conv, cap, prev_keep,
        cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias, norm=norm,
    )
    got = dv.deferred_gdn_verify_step(
        base_delta, base_conv, cap, mx.array([prev_keep], dtype=mx.int32),
        cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
        norm_w=norm.weight, eps=float(norm.eps), output_gate_type=gate_type,
        context=EAGER_VERIFY, emit_spec_state=True,
    )
    mx.eval(want, got)
    _assert_bit_exact(want.y, got.y, f"S={S} pm={prev_max} pk={prev_keep} y")
    _assert_bit_exact(want.committed_conv_state, got.committed_conv_state, "committed_conv")
    _assert_bit_exact(want.committed_state, got.committed_state, "committed_state")
    _assert_bit_exact(want.spec_conv_state, got.spec_conv_state, "spec_conv")
    _assert_bit_exact(want.spec_state, got.spec_state, "spec_state")


@pytest.mark.parametrize("hv,hk", [(16, 8), (64, 16)])
def test_general_valid_geometries(hv, hk):
    dtype = mx.float16
    dv.warm_tables((dtype,), (EAGER_VERIFY,), ("silu",))
    norm = _make_norm("silu", dtype, seed=71)
    base_conv, conv_w, A_log, dt_bias, base_delta = _make_layer_params(hv, hk, dtype, seed=72 + hv)
    prev_proj = _make_round_proj(4, hv, hk, dtype, seed=73 + hv)
    pqkv, pz, pa, pb = dv.split_cur_proj(prev_proj, hv=hv, hk=hk, hd=128)
    _, _, _, _, pk, pv = gdn_rows_fused.stock_rows(
        pqkv.squeeze(0), pz.squeeze(0), pa.squeeze(0), pb.squeeze(0),
        base_conv.squeeze(0), conv_w, A_log, dt_bias, base_delta.squeeze(0), norm,
    )
    cap = dv.DeferredGDNCapture(pqkv, pk.reshape(1, 4, hk, 128), pv.reshape(1, 4, hv, 128), pa, pb)
    cur_proj = _make_round_proj(4, hv, hk, dtype, seed=74 + hv)

    want = dv.stock_deferred_reference(
        base_delta, base_conv, cap, 2, cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias, norm=norm
    )
    got = dv.deferred_gdn_verify_step(
        base_delta, base_conv, cap, mx.array([2], dtype=mx.int32),
        cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
        norm_w=norm.weight, eps=float(norm.eps), output_gate_type="silu", context=EAGER_VERIFY,
    )
    mx.eval(want, got)
    _assert_bit_exact(want.y, got.y, f"hv={hv} hk={hk} y")
    _assert_bit_exact(want.committed_conv_state, got.committed_conv_state, "conv")
    _assert_bit_exact(want.committed_state, got.committed_state, "delta")


# ---------------------------------------------------------------------------
# Separate (qkv, z, a, b) inputs, emit_spec_state, unbatched inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("emit_spec_state", [False, True])
@pytest.mark.parametrize("contiguous_inputs", [False, True])
@pytest.mark.parametrize("batched", [True, False])
def test_separate_inputs_and_emit_spec_state(emit_spec_state, contiguous_inputs, batched):
    hv, hk, hd, S = 32, 16, 128, 4
    dtype = mx.bfloat16
    dv.warm_tables((dtype,), (EAGER_VERIFY,), ("sigmoid",))
    norm = _make_norm("sigmoid", dtype, seed=81)
    base_conv, conv_w, A_log, dt_bias, base_delta = _make_layer_params(hv, hk, dtype, seed=82)
    prev_proj = _make_round_proj(S, hv, hk, dtype, seed=83)
    pqkv, pz, pa, pb = dv.split_cur_proj(prev_proj, hv=hv, hk=hk, hd=hd)
    _, _, _, _, pk, pv = gdn_rows_fused.stock_rows(
        pqkv.squeeze(0), pz.squeeze(0), pa.squeeze(0), pb.squeeze(0),
        base_conv.squeeze(0), conv_w, A_log, dt_bias, base_delta.squeeze(0), norm,
    )
    cap = dv.DeferredGDNCapture(pqkv, pk.reshape(1, S, hk, hd), pv.reshape(1, S, hv, hd), pa, pb)
    cur_proj = _make_round_proj(S, hv, hk, dtype, seed=84)
    cqkv, cz, ca, cb = dv.split_cur_proj(cur_proj, hv=hv, hk=hk, hd=hd)
    if contiguous_inputs:
        cqkv, cz, ca, cb = mx.contiguous(cqkv), mx.contiguous(cz), mx.contiguous(ca), mx.contiguous(cb)
    if not batched:
        base_delta = base_delta.squeeze(0)
        base_conv = base_conv.squeeze(0)
        cap = dv.DeferredGDNCapture(
            cap.qkv.squeeze(0), cap.k.squeeze(0), cap.v.squeeze(0), cap.a.squeeze(0), cap.b.squeeze(0)
        )
        cqkv, cz, ca, cb = cqkv.squeeze(0), cz.squeeze(0), ca.squeeze(0), cb.squeeze(0)

    want = dv.stock_deferred_reference(
        base_delta, base_conv, cap, 3,
        cur_qkv=cqkv, cur_z=cz, cur_a=ca, cur_b=cb,
        conv_w=conv_w, A_log=A_log, dt_bias=dt_bias, norm=norm,
    )
    got = dv.deferred_gdn_verify_step(
        base_delta, base_conv, cap, mx.array([3], dtype=mx.int32),
        cur_qkv=cqkv, cur_z=cz, cur_a=ca, cur_b=cb,
        conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
        norm_w=norm.weight, eps=float(norm.eps),
        output_gate_type="sigmoid", context=EAGER_VERIFY,
        emit_spec_state=emit_spec_state,
    )
    mx.eval(want, got)
    _assert_bit_exact(want.y, got.y, "y")
    _assert_bit_exact(want.committed_conv_state, got.committed_conv_state, "committed_conv")
    _assert_bit_exact(want.committed_state, got.committed_state, "committed_state")
    _assert_bit_exact(want.capture.k, got.capture.k, "cap.k")
    _assert_bit_exact(want.capture.v, got.capture.v, "cap.v")
    if emit_spec_state:
        _assert_bit_exact(want.spec_conv_state, got.spec_conv_state, "spec_conv")
        _assert_bit_exact(want.spec_state, got.spec_state, "spec_state")


# ---------------------------------------------------------------------------
# Unaccepted / padded rows must NEVER be read (poison with NaN!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prev_keep", [0, 1, 2, 3])
def test_unaccepted_prev_rows_never_read(prev_keep):
    hv, hk, hd, S = 32, 16, 128, 4
    dtype = mx.bfloat16
    dv.warm_tables((dtype,), (EAGER_VERIFY,), ("sigmoid",))
    norm = _make_norm("sigmoid", dtype, seed=91)
    base_conv, conv_w, A_log, dt_bias, base_delta = _make_layer_params(hv, hk, dtype, seed=92)
    prev_proj = _make_round_proj(S, hv, hk, dtype, seed=93)
    pqkv, pz, pa, pb = dv.split_cur_proj(prev_proj, hv=hv, hk=hk, hd=hd)
    _, _, _, _, pk, pv = gdn_rows_fused.stock_rows(
        pqkv.squeeze(0), pz.squeeze(0), pa.squeeze(0), pb.squeeze(0),
        base_conv.squeeze(0), conv_w, A_log, dt_bias, base_delta.squeeze(0), norm,
    )
    clean_cap = dv.DeferredGDNCapture(pqkv, pk.reshape(1, S, hk, hd), pv.reshape(1, S, hv, hd), pa, pb)

    def poison_tail(arr: mx.array) -> mx.array:
        nan_tail = mx.full(
            (1, S - prev_keep, *arr.shape[2:]), float("nan"), dtype=arr.dtype
        )
        if prev_keep == 0:
            return nan_tail
        return mx.concatenate([arr[:, :prev_keep], nan_tail], axis=1)

    poisoned_cap = dv.DeferredGDNCapture(
        poison_tail(clean_cap.qkv),
        poison_tail(clean_cap.k),
        poison_tail(clean_cap.v),
        poison_tail(clean_cap.a),
        poison_tail(clean_cap.b),
    )
    cur_proj = _make_round_proj(S, hv, hk, dtype, seed=94)

    want = dv.deferred_gdn_verify_step(
        base_delta, base_conv, clean_cap, mx.array([prev_keep], dtype=mx.int32),
        cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
        norm_w=norm.weight, eps=float(norm.eps), context=EAGER_VERIFY,
    )
    got = dv.deferred_gdn_verify_step(
        base_delta, base_conv, poisoned_cap, mx.array([prev_keep], dtype=mx.int32),
        cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
        norm_w=norm.weight, eps=float(norm.eps), context=EAGER_VERIFY,
    )
    mx.eval(want, got)
    _assert_bit_exact(want.y, got.y, f"pk={prev_keep} y")
    _assert_bit_exact(want.committed_conv_state, got.committed_conv_state, f"pk={prev_keep} conv")
    _assert_bit_exact(want.committed_state, got.committed_state, f"pk={prev_keep} state")


# ---------------------------------------------------------------------------
# Thread layouts, non-contiguous state layouts, variable-width copy windows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("S", [4, 8])
@pytest.mark.parametrize("threads", [256, 512, 1024])
def test_every_thread_layout_gives_identical_bits(S, threads):
    hv, hk, hd = 32, 16, 128
    dtype = mx.bfloat16
    dv.warm_tables((dtype,), (EAGER_VERIFY,), ("sigmoid",))
    norm = _make_norm("sigmoid", dtype, seed=111)
    base_conv, conv_w, A_log, dt_bias, base_delta = _make_layer_params(hv, hk, dtype, seed=112 + S)
    prev_proj = _make_round_proj(S, hv, hk, dtype, seed=113 + S)
    pqkv, pz, pa, pb = dv.split_cur_proj(prev_proj, hv=hv, hk=hk, hd=hd)
    _, _, _, _, pk, pv = gdn_rows_fused.stock_rows(
        pqkv.squeeze(0), pz.squeeze(0), pa.squeeze(0), pb.squeeze(0),
        base_conv.squeeze(0), conv_w, A_log, dt_bias, base_delta.squeeze(0), norm,
    )
    cap = dv.DeferredGDNCapture(pqkv, pk.reshape(1, S, hk, hd), pv.reshape(1, S, hv, hd), pa, pb)
    cur_proj = _make_round_proj(S, hv, hk, dtype, seed=114 + S)

    want = dv.stock_deferred_reference(
        base_delta, base_conv, cap, 2, cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias, norm=norm
    )
    got = dv.deferred_gdn_verify_step(
        base_delta, base_conv, cap, mx.array([2], dtype=mx.int32),
        cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
        norm_w=norm.weight, eps=float(norm.eps), context=EAGER_VERIFY, threads=threads,
    )
    mx.eval(want, got)
    _assert_bit_exact(want.y, got.y, f"S={S} t={threads} y")
    _assert_bit_exact(want.committed_conv_state, got.committed_conv_state, f"S={S} t={threads} conv")
    _assert_bit_exact(want.committed_state, got.committed_state, f"S={S} t={threads} state")


@pytest.mark.parametrize("layout", ["slack", "offset", "stepped"])
def test_states_in_any_layout_give_identical_bits(layout):
    hv, hk, hd, S = 32, 16, 128, 4
    dtype = mx.bfloat16
    dv.warm_tables((dtype,), (EAGER_VERIFY,), ("sigmoid",))
    norm = _make_norm("sigmoid", dtype, seed=121)
    base_conv, conv_w, A_log, dt_bias, base_delta = _make_layer_params(hv, hk, dtype, seed=122)
    prev_proj = _make_round_proj(S, hv, hk, dtype, seed=123)
    pqkv, pz, pa, pb = dv.split_cur_proj(prev_proj, hv=hv, hk=hk, hd=hd)
    _, _, _, _, pk, pv = gdn_rows_fused.stock_rows(
        pqkv.squeeze(0), pz.squeeze(0), pa.squeeze(0), pb.squeeze(0),
        base_conv.squeeze(0), conv_w, A_log, dt_bias, base_delta.squeeze(0), norm,
    )
    cap = dv.DeferredGDNCapture(pqkv, pk.reshape(1, S, hk, hd), pv.reshape(1, S, hv, hd), pa, pb)
    cur_proj = _make_round_proj(S, hv, hk, dtype, seed=124)

    layouts = state_layouts(base_conv.squeeze(0), base_delta.squeeze(0))
    tight_conv, tight_delta = layouts["tight"]
    alt_conv, alt_delta = layouts[layout]

    want = dv.deferred_gdn_verify_step(
        tight_delta[None, ...], tight_conv[None, ...], cap, mx.array([2], dtype=mx.int32),
        cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
        norm_w=norm.weight, eps=float(norm.eps), context=EAGER_VERIFY,
    )
    got = dv.deferred_gdn_verify_step(
        alt_delta[None, ...], alt_conv[None, ...], cap, mx.array([2], dtype=mx.int32),
        cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
        norm_w=norm.weight, eps=float(norm.eps), context=EAGER_VERIFY,
    )
    mx.eval(want, got)
    _assert_bit_exact(want.y, got.y, f"layout={layout} y")
    _assert_bit_exact(want.committed_conv_state, got.committed_conv_state, f"layout={layout} conv")
    _assert_bit_exact(want.committed_state, got.committed_state, f"layout={layout} state")


def test_broadcast_states_give_identical_bits():
    hv, hk, hd, S = 32, 16, 128, 4
    c = 2 * hk * hd + hv * hd
    dtype = mx.bfloat16
    dv.warm_tables((dtype,), (EAGER_VERIFY,), ("sigmoid",))
    norm = _make_norm("sigmoid", dtype, seed=131)
    _, conv_w, A_log, dt_bias, _ = _make_layer_params(hv, hk, dtype, seed=132)
    cap = dv.empty_capture(S, hv=hv, hk=hk, hd=hd, dtype=dtype, batched=True)
    cur_proj = _make_round_proj(S, hv, hk, dtype, seed=133)

    full_conv = mx.full((1, 3, c), 0.375, dtype=dtype)
    full_delta = mx.full((1, hv, hd, hd), 0.125, dtype=mx.float32)
    bcast_conv = mx.broadcast_to(mx.array(0.375, dtype=dtype), (1, 3, c))
    bcast_delta = mx.broadcast_to(mx.array(0.125, dtype=mx.float32), (1, hv, hd, hd))

    want = dv.deferred_gdn_verify_step(
        full_delta, full_conv, cap, mx.array([0], dtype=mx.int32),
        cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
        norm_w=norm.weight, eps=float(norm.eps), context=EAGER_VERIFY,
    )
    got = dv.deferred_gdn_verify_step(
        bcast_delta, bcast_conv, cap, mx.array([0], dtype=mx.int32),
        cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
        norm_w=norm.weight, eps=float(norm.eps), context=EAGER_VERIFY,
    )
    mx.eval(want, got)
    _assert_bit_exact(want.y, got.y, "broadcast y")
    _assert_bit_exact(want.committed_conv_state, got.committed_conv_state, "broadcast conv")
    _assert_bit_exact(want.committed_state, got.committed_state, "broadcast state")


def test_variable_width_copy_window_with_pad_capture():
    """Variable verify widths (S = 4 -> 8 -> 2 -> 4) padded to static PREV_MAX=16."""

    hv, hk, hd = 32, 16, 128
    prev_max = 16
    dtype = mx.bfloat16
    dv.warm_tables((dtype,), (EAGER_VERIFY,), ("silu",))
    norm = _make_norm("silu", dtype, seed=141)
    init_conv, conv_w, A_log, dt_bias, init_delta = _make_layer_params(hv, hk, dtype, seed=142)

    schedule = [(4, 0), (8, 3), (2, 7), (4, 2)]
    def_conv, def_delta = init_conv, init_delta
    def_cap = dv.empty_capture(prev_max, hv=hv, hk=hk, hd=hd, dtype=dtype, batched=True)

    ref_conv, ref_delta = init_conv, init_delta
    ref_cap = None

    for idx, (cur_s, pk) in enumerate(schedule):
        proj = _make_round_proj(cur_s, hv, hk, dtype, seed=1400 + idx * 19)
        if pk > 0:
            flushed = dv.flush_deferred_state(ref_delta, ref_conv, ref_cap, pk, A_log=A_log, dt_bias=dt_bias)
            ref_conv, ref_delta = flushed.conv_state, flushed.delta_state
        cqkv, cz, ca, cb = dv.split_cur_proj(proj, hv=hv, hk=hk, hd=hd)
        ref_y_2d, _, _, _, rk_2d, rv_2d = gdn_rows_fused.stock_rows(
            cqkv.squeeze(0), cz.squeeze(0), ca.squeeze(0), cb.squeeze(0),
            ref_conv.squeeze(0), conv_w, A_log, dt_bias, ref_delta.squeeze(0), norm,
        )
        ref_cap = dv.DeferredGDNCapture(cqkv, rk_2d.reshape(1, cur_s, hk, hd), rv_2d.reshape(1, cur_s, hv, hd), ca, cb)

        got = dv.deferred_gdn_verify_step(
            def_delta, def_conv, def_cap, mx.array([pk], dtype=mx.int32),
            cur_proj=proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
            norm_w=norm.weight, eps=float(norm.eps), output_gate_type="silu", context=EAGER_VERIFY,
        )
        mx.eval(ref_y_2d, ref_conv, ref_delta, got)
        _assert_bit_exact(ref_y_2d.reshape(1, cur_s, hv, hd), got.y, f"step={idx} S={cur_s} pk={pk} y")
        _assert_bit_exact(ref_conv, got.committed_conv_state, f"step={idx} conv")
        _assert_bit_exact(ref_delta, got.committed_state, f"step={idx} delta")

        def_conv, def_delta = got.committed_conv_state, got.committed_state
        def_cap = dv.pad_capture(got.capture, prev_max)

    final_got = dv.flush_deferred_state(def_delta, def_conv, def_cap, 4, A_log=A_log, dt_bias=dt_bias)
    final_want = dv.flush_deferred_state(ref_delta, ref_conv, ref_cap, 4, A_log=A_log, dt_bias=dt_bias)
    mx.eval(final_got, final_want)
    _assert_bit_exact(final_want.conv_state, final_got.conv_state, "copy-window final conv")
    _assert_bit_exact(final_want.delta_state, final_got.delta_state, "copy-window final delta")


def test_commit_conv_state_helper_single_compile_trace():
    c = 8192
    prev_max = 8
    dtype = mx.bfloat16
    base_conv = mx.random.normal((1, 3, c), key=mx.random.key(151)).astype(dtype)
    prev_qkv = mx.random.normal((1, prev_max, c), key=mx.random.key(152)).astype(dtype)
    mx.eval(base_conv, prev_qkv)

    traces = [0]

    @mx.compile
    def compiled_conv(conv_in, qkv_in, keep_in):
        traces[0] += 1
        return dv.commit_conv_state(conv_in, qkv_in, keep_in)

    for pk in range(prev_max + 1):
        got = compiled_conv(base_conv, prev_qkv, mx.array([pk], dtype=mx.int32))
        stream = mx.concatenate([base_conv, prev_qkv[:, :pk, :]], axis=1)
        want = stream[:, -3:, :]
        mx.eval(got, want)
        _assert_bit_exact(want, got, f"conv pk={pk}")
    assert traces[0] == 1


def test_compiled_deferred_launch_keeps_nothing_alive():
    hv, hk, hd, S = 32, 16, 128, 4
    dtype = mx.bfloat16
    dv.warm_tables((dtype,), (COMPILED,), ("sigmoid",))
    assert dv.serving_threads() > 0
    norm = _make_norm("sigmoid", dtype, seed=161)
    base_conv, conv_w, A_log, dt_bias, base_delta = _make_layer_params(hv, hk, dtype, seed=162)
    cap = dv.empty_capture(S, hv=hv, hk=hk, hd=hd, dtype=dtype, batched=True)

    @mx.compile
    def step(delta_in, conv_in, cap_in, keep_in, proj_in):
        with launch_cuts.traced_body():
            return dv.deferred_gdn_verify_step(
                delta_in, conv_in, cap_in, keep_in,
                cur_proj=proj_in, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
                norm_w=norm.weight, eps=float(norm.eps), context=COMPILED,
            )

    def run_rounds(count: int, d_st, c_st, c_cap):
        for i in range(count):
            proj = _make_round_proj(S, hv, hk, dtype, seed=20000 + i)
            pk = mx.array([i % (S + 1)], dtype=mx.int32)
            out = step(d_st, c_st, c_cap, pk, proj)
            mx.eval(out)
            d_st, c_st, c_cap = out.committed_state, out.committed_conv_state, out.capture
        return d_st, c_st, c_cap

    held = run_rounds(20, base_delta, base_conv, cap)
    mx.synchronize()
    mx.clear_cache()
    start = int(mx.get_active_memory())
    held = run_rounds(200, *held)
    mx.synchronize()
    mx.clear_cache()
    grown = int(mx.get_active_memory()) - start
    assert grown < 1_000_000, f"active memory grew by {grown} bytes over 200 rounds"
    del held


def test_validation_errors():
    hv, hk, hd, S = 32, 16, 128, 4
    dtype = mx.bfloat16
    base_conv, conv_w, A_log, dt_bias, base_delta = _make_layer_params(hv, hk, dtype, seed=171)
    cap = dv.empty_capture(S, hv=hv, hk=hk, hd=hd, dtype=dtype, batched=True)
    proj = _make_round_proj(S, hv, hk, dtype, seed=172)
    norm_w = mx.ones((hd,), dtype=dtype)

    # Bad gate type
    with pytest.raises(ValueError, match="output_gate_type"):
        dv.deferred_gdn_verify_step(
            base_delta, base_conv, cap, mx.array([0], dtype=mx.int32),
            cur_proj=proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
            norm_w=norm_w, output_gate_type="gelu",
        )

    # Non-integer prev_keep
    with pytest.raises(ValueError, match="integer dtype"):
        dv.deferred_gdn_verify_step(
            base_delta, base_conv, cap, mx.array([1.0], dtype=mx.float32),
            cur_proj=proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias, norm_w=norm_w,
        )

    # Both cur_proj and cur_qkv
    qkv, z, a, b = dv.split_cur_proj(proj, hv=hv, hk=hk, hd=hd)
    with pytest.raises(ValueError, match="either cur_proj or separate"):
        dv.deferred_gdn_verify_step(
            base_delta, base_conv, cap, mx.array([0], dtype=mx.int32),
            cur_proj=proj, cur_qkv=qkv, cur_z=z, cur_a=a, cur_b=b,
            conv_w=conv_w, A_log=A_log, dt_bias=dt_bias, norm_w=norm_w,
        )

    # Out-of-range S
    proj_big = _make_round_proj(17, hv, hk, dtype, seed=173)
    with pytest.raises(ValueError, match="out of supported range"):
        dv.deferred_gdn_verify_step(
            base_delta, base_conv, cap, mx.array([0], dtype=mx.int32),
            cur_proj=proj_big, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias, norm_w=norm_w,
        )

    # Unsupported geometry
    assert not dv.geometry_supported(32, 16, 64)
    assert not dv.geometry_supported(30, 16, 128)
    assert dv.geometry_supported(32, 16, 128)
    assert dv.geometry_supported(48, 16, 128)

    # packed_capture=True requires cur_proj
    with pytest.raises(ValueError, match="packed_capture=True requires cur_proj"):
        dv.deferred_gdn_verify_step(
            base_delta, base_conv, cap, mx.array([0], dtype=mx.int32),
            cur_qkv=qkv, cur_z=z, cur_a=a, cur_b=b,
            conv_w=conv_w, A_log=A_log, dt_bias=dt_bias, norm_w=norm_w,
            packed_capture=True,
        )

    # Invalid prev_capture tuple length
    with pytest.raises(ValueError, match="prev_capture must be"):
        dv.deferred_gdn_verify_step(
            base_delta, base_conv, (proj, proj), mx.array([0], dtype=mx.int32),
            cur_proj=proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias, norm_w=norm_w,
        )


# ---------------------------------------------------------------------------
# Zero-copy packed-proj path (W2-GDN-ZERO-COPY)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("M", [1, 2, 3, 4, 8, 12, 16])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("hv,hk", [(32, 16), (48, 16)])
def test_packed_proj_full_matrix_all_prev_keep_bit_exact(hv, hk, dtype, M):
    """Class-A bit-exactness across Qwen4-35B-A3B (32,16,128) & Flash-Next (48,16,128),
    M in (1,2,3,4,8,12,16), EVERY prev_keep in 0..M, BF16 & FP16."""

    hd = 128
    gate_type = "sigmoid"
    dv.warm_tables((dtype,), (EAGER_VERIFY,), (gate_type,))
    norm = _make_norm(gate_type, dtype, seed=500 + M + hv)
    base_conv, conv_w, A_log, dt_bias, base_delta = _make_layer_params(
        hv, hk, dtype, seed=510 + M * 13 + hv + (0 if dtype == mx.bfloat16 else 7)
    )
    prev_proj = _make_round_proj(M, hv, hk, dtype, seed=520 + M + hv)
    pqkv, pz, pa, pb = dv.split_cur_proj(prev_proj, hv=hv, hk=hk, hd=hd)
    _, _, _, _, pk, pv = gdn_rows_fused.stock_rows(
        pqkv.squeeze(0), pz.squeeze(0), pa.squeeze(0), pb.squeeze(0),
        base_conv.squeeze(0), conv_w, A_log, dt_bias, base_delta.squeeze(0), norm,
    )
    packed_cap = dv.DeferredGDNPackedCapture(
        proj=prev_proj,
        k=pk.reshape(1, M, hk, hd),
        v=pv.reshape(1, M, hv, hd),
    )
    cur_proj = _make_round_proj(M, hv, hk, dtype, seed=530 + M + hv, sweep_at=128)
    mx.eval(packed_cap, cur_proj)

    for prev_keep in range(M + 1):
        want = dv.stock_deferred_reference(
            base_delta, base_conv, packed_cap, prev_keep,
            cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias, norm=norm,
        )
        got = dv.deferred_gdn_verify_step(
            base_delta, base_conv, packed_cap, mx.array([prev_keep], dtype=mx.int32),
            cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
            norm_w=norm.weight, eps=float(norm.eps), output_gate_type=gate_type,
            context=EAGER_VERIFY, emit_spec_state=(prev_keep in (0, M)),
        )
        mx.eval(want, got)
        assert isinstance(got.capture, dv.DeferredGDNPackedCapture)
        # Zero-copy identity: cur_proj itself is returned without mx.contiguous or mx.split!
        assert got.capture.proj is cur_proj
        _assert_bit_exact(want.y, got.y, f"packed hv={hv} {dtype} M={M} pk={prev_keep} y")
        _assert_bit_exact(want.committed_conv_state, got.committed_conv_state, f"packed M={M} pk={prev_keep} conv")
        _assert_bit_exact(want.committed_state, got.committed_state, f"packed M={M} pk={prev_keep} delta")
        _assert_bit_exact(want.capture.k, got.capture.k, f"packed M={M} pk={prev_keep} cap.k")
        _assert_bit_exact(want.capture.v, got.capture.v, f"packed M={M} pk={prev_keep} cap.v")
        if prev_keep in (0, M):
            _assert_bit_exact(want.spec_conv_state, got.spec_conv_state, f"packed M={M} pk={prev_keep} spec_conv")
            _assert_bit_exact(want.spec_state, got.spec_state, f"packed M={M} pk={prev_keep} spec_state")


@pytest.mark.parametrize(
    "m_prev,m_cur,prev_keep",
    [
        (0, 4, 0),
        (1, 4, 1),
        (2, 12, 2),
        (4, 1, 3),
        (4, 8, 4),
        (8, 3, 5),
        (12, 4, 9),
        (16, 1, 16),
        (16, 12, 11),
    ],
)
@pytest.mark.parametrize("hv,hk", [(32, 16), (48, 16)])
@pytest.mark.parametrize("gate_type", ["sigmoid", "silu"])
def test_packed_proj_mismatched_m_prev_and_m_cur(hv, hk, m_prev, m_cur, prev_keep, gate_type):
    """M_prev != M_cur across 0..16 with packed prev_proj and cur_proj (bit-exact)."""

    hd = 128
    dtype = mx.bfloat16
    dv.warm_tables((dtype,), (EAGER_VERIFY,), (gate_type,))
    norm = _make_norm(gate_type, dtype, seed=600 + m_prev + m_cur + hv)
    base_conv, conv_w, A_log, dt_bias, base_delta = _make_layer_params(
        hv, hk, dtype, seed=610 + m_prev * 7 + m_cur * 11 + hv
    )
    if m_prev == 0:
        packed_cap = dv.empty_packed_capture(0, hv=hv, hk=hk, hd=hd, dtype=dtype, batched=True)
    else:
        prev_proj = _make_round_proj(m_prev, hv, hk, dtype, seed=620 + m_prev + hv)
        pqkv, pz, pa, pb = dv.split_cur_proj(prev_proj, hv=hv, hk=hk, hd=hd)
        _, _, _, _, pk, pv = gdn_rows_fused.stock_rows(
            pqkv.squeeze(0), pz.squeeze(0), pa.squeeze(0), pb.squeeze(0),
            base_conv.squeeze(0), conv_w, A_log, dt_bias, base_delta.squeeze(0), norm,
        )
        packed_cap = dv.DeferredGDNPackedCapture(
            proj=prev_proj, k=pk.reshape(1, m_prev, hk, hd), v=pv.reshape(1, m_prev, hv, hd)
        )
    cur_proj = _make_round_proj(m_cur, hv, hk, dtype, seed=630 + m_cur + hv, sweep_at=64)
    mx.eval(packed_cap, cur_proj)

    want = dv.stock_deferred_reference(
        base_delta, base_conv, packed_cap, prev_keep,
        cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias, norm=norm,
    )
    got = dv.deferred_gdn_verify_step(
        base_delta, base_conv, packed_cap, mx.array([prev_keep], dtype=mx.int32),
        cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
        norm_w=norm.weight, eps=float(norm.eps), output_gate_type=gate_type,
        context=EAGER_VERIFY, emit_spec_state=True,
    )
    mx.eval(want, got)
    assert isinstance(got.capture, dv.DeferredGDNPackedCapture)
    assert got.capture.proj is cur_proj
    _assert_bit_exact(want.y, got.y, f"m_prev={m_prev} m_cur={m_cur} pk={prev_keep} y")
    _assert_bit_exact(want.committed_conv_state, got.committed_conv_state, "committed_conv")
    _assert_bit_exact(want.committed_state, got.committed_state, "committed_state")
    _assert_bit_exact(want.spec_conv_state, got.spec_conv_state, "spec_conv")
    _assert_bit_exact(want.spec_state, got.spec_state, "spec_state")


@pytest.mark.parametrize("prev_keep", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("hv,hk", [(32, 16), (48, 16)])
def test_packed_proj_never_reads_z_or_unaccepted_tail(hv, hk, prev_keep):
    """Poison prev_proj's z columns [C : C+V_DIM] AND unaccepted rows [prev_keep:] with NaN.

    Proves the packed Metal kernel reads strictly qkv [0:C], b [C+V:C+V+HV], and
    a [C+V+HV:C+V+2*HV] on rows [0:prev_keep] only (exact offset & bounds check).
    """

    hd, S = 128, 4
    _hv, _hk, _hd, _qk, v_dim, c = dv._dims(hv, hk, hd)
    dtype = mx.bfloat16
    dv.warm_tables((dtype,), (EAGER_VERIFY,), ("sigmoid",))
    norm = _make_norm("sigmoid", dtype, seed=701 + hv)
    base_conv, conv_w, A_log, dt_bias, base_delta = _make_layer_params(hv, hk, dtype, seed=702 + hv)
    prev_proj = _make_round_proj(S, hv, hk, dtype, seed=703 + hv)
    pqkv, pz, pa, pb = dv.split_cur_proj(prev_proj, hv=hv, hk=hk, hd=hd)
    _, _, _, _, pk, pv = gdn_rows_fused.stock_rows(
        pqkv.squeeze(0), pz.squeeze(0), pa.squeeze(0), pb.squeeze(0),
        base_conv.squeeze(0), conv_w, A_log, dt_bias, base_delta.squeeze(0), norm,
    )
    clean_cap = dv.DeferredGDNPackedCapture(
        proj=prev_proj, k=pk.reshape(1, S, hk, hd), v=pv.reshape(1, S, hv, hd)
    )

    # Poison z slice in ALL rows of prev_proj, plus entire tail rows [prev_keep:]
    nan_z = mx.full((1, S, v_dim), float("nan"), dtype=dtype)
    proj_poison_z = mx.concatenate([prev_proj[:, :, :c], nan_z, prev_proj[:, :, c + v_dim:]], axis=-1)

    def _poison_tail(arr: mx.array) -> mx.array:
        if prev_keep == S:
            return arr
        nan_tail = mx.full((1, S - prev_keep, *arr.shape[2:]), float("nan"), dtype=arr.dtype)
        if prev_keep == 0:
            return nan_tail
        return mx.concatenate([arr[:, :prev_keep], nan_tail], axis=1)

    poisoned_cap = dv.DeferredGDNPackedCapture(
        proj=_poison_tail(proj_poison_z),
        k=_poison_tail(clean_cap.k),
        v=_poison_tail(clean_cap.v),
    )
    cur_proj = _make_round_proj(S, hv, hk, dtype, seed=704 + hv)
    mx.eval(clean_cap, poisoned_cap, cur_proj)

    want = dv.deferred_gdn_verify_step(
        base_delta, base_conv, clean_cap, mx.array([prev_keep], dtype=mx.int32),
        cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
        norm_w=norm.weight, eps=float(norm.eps), context=EAGER_VERIFY,
    )
    got = dv.deferred_gdn_verify_step(
        base_delta, base_conv, poisoned_cap, mx.array([prev_keep], dtype=mx.int32),
        cur_proj=cur_proj, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
        norm_w=norm.weight, eps=float(norm.eps), context=EAGER_VERIFY,
    )
    mx.eval(want, got)
    _assert_bit_exact(want.y, got.y, f"poison hv={hv} pk={prev_keep} y")
    _assert_bit_exact(want.committed_conv_state, got.committed_conv_state, f"poison hv={hv} pk={prev_keep} conv")
    _assert_bit_exact(want.committed_state, got.committed_state, f"poison hv={hv} pk={prev_keep} delta")


@pytest.mark.parametrize("gate_type", ["sigmoid", "silu"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("hv,hk", [(32, 16), (48, 16)])
def test_packed_proj_compiled_six_round_chain_single_trace_and_flush(hv, hk, dtype, gate_type):
    """Packed 3-tensor capture through mx.compile over 6 rounds + final flush_deferred_state.

    Verifies trace_count == 1, zero-copy cur_proj pass-through, and bit-exactness
    vs stock replay + stock_rows on every round and on final flush.
    """

    hd, S = 128, 4
    dv.warm_tables((dtype,), (COMPILED,), (gate_type,))
    assert dv.serving_threads() > 0

    norm = _make_norm(gate_type, dtype, seed=801 + hv)
    init_conv, conv_w, A_log, dt_bias, init_delta = _make_layer_params(
        hv, hk, dtype, seed=811 + hv + (0 if dtype == mx.bfloat16 else 19)
    )
    traces = [0]

    @mx.compile
    def compiled_packed_verify(base_delta, base_conv, prev_proj, prev_k, prev_v, prev_keep, cur_proj):
        traces[0] += 1
        with launch_cuts.traced_body():
            res = dv.deferred_gdn_verify_step(
                base_delta,
                base_conv,
                (prev_proj, prev_k, prev_v),
                prev_keep,
                cur_proj=cur_proj,
                conv_w=conv_w,
                A_log=A_log,
                dt_bias=dt_bias,
                norm_w=norm.weight,
                eps=float(norm.eps),
                output_gate_type=gate_type,
                context=COMPILED,
            )
            assert isinstance(res.capture, dv.DeferredGDNPackedCapture)
            assert res.capture.proj is cur_proj
            return res.y, res.committed_conv_state, res.committed_state, res.capture.proj, res.capture.k, res.capture.v

    @mx.compile
    def compiled_stock_rows(cur_proj, conv_in, delta_in):
        with launch_cuts.traced_body():
            cqkv, cz, ca, cb = dv.split_cur_proj(cur_proj, hv=hv, hk=hk, hd=hd)
            return gdn_rows_fused.stock_rows(
                cqkv.squeeze(0), cz.squeeze(0), ca.squeeze(0), cb.squeeze(0),
                conv_in.squeeze(0), conv_w, A_log, dt_bias, delta_in.squeeze(0), norm,
            )

    def_delta, def_conv = init_delta, init_conv
    def_cap = dv.empty_packed_capture(S, hv=hv, hk=hk, hd=hd, dtype=dtype, batched=True)
    ref_delta, ref_conv = init_delta, init_conv
    ref_cap = None

    for r, pk in enumerate([0, 2, 1, 4, 3, 2]):
        proj = _make_round_proj(S, hv, hk, dtype, seed=8500 + 37 * r + hv, sweep_at=r * S * hv * hd)
        if pk > 0:
            flushed_ref = dv.flush_deferred_state(ref_delta, ref_conv, ref_cap, pk, A_log=A_log, dt_bias=dt_bias)
            ref_conv, ref_delta = flushed_ref.conv_state, flushed_ref.delta_state
        ref_y_2d, _sc, _sd, _q, ref_k_2d, ref_v_2d = compiled_stock_rows(proj, ref_conv, ref_delta)
        ref_cap = dv.DeferredGDNPackedCapture(
            proj=proj, k=ref_k_2d.reshape(1, S, hk, hd), v=ref_v_2d.reshape(1, S, hv, hd)
        )

        y, c_conv, c_delta, next_proj, next_k, next_v = compiled_packed_verify(
            def_delta, def_conv, def_cap.proj, def_cap.k, def_cap.v, mx.array([pk], dtype=mx.int32), proj
        )
        mx.eval(ref_y_2d, ref_conv, ref_delta, y, c_conv, c_delta, next_proj, next_k, next_v)
        _assert_bit_exact(ref_y_2d.reshape(1, S, hv, hd), y, f"packed compiled round={r} pk={pk} y")
        _assert_bit_exact(ref_conv, c_conv, f"packed compiled round={r} pk={pk} conv")
        _assert_bit_exact(ref_delta, c_delta, f"packed compiled round={r} pk={pk} delta")
        _assert_bit_exact(proj, next_proj, f"packed compiled round={r} pk={pk} proj")
        def_conv, def_delta = c_conv, c_delta
        def_cap = dv.DeferredGDNPackedCapture(proj=next_proj, k=next_k, v=next_v)

    assert traces[0] == 1, f"expected 1 trace across all prev_keep values, got {traces[0]}"

    # Final flush with packed 3-tuple (plain tuple AND NamedTuple)
    got_final = dv.flush_deferred_state(
        def_delta, def_conv, (def_cap.proj, def_cap.k, def_cap.v), 3, A_log=A_log, dt_bias=dt_bias
    )
    want_final = dv.flush_deferred_state(ref_delta, ref_conv, ref_cap, 3, A_log=A_log, dt_bias=dt_bias)
    mx.eval(got_final, want_final)
    _assert_bit_exact(want_final.conv_state, got_final.conv_state, "packed final conv")
    _assert_bit_exact(want_final.delta_state, got_final.delta_state, "packed final delta")


def test_packed_proj_pad_capture_and_unbatched_and_cross_mode():
    """Verify pad_capture on DeferredGDNPackedCapture, unbatched packed path, and prev_packed + separate cur."""

    hv, hk, hd = 32, 16, 128
    dtype = mx.bfloat16
    dv.warm_tables((dtype,), (EAGER_VERIFY,), ("sigmoid",))
    norm = _make_norm("sigmoid", dtype, seed=901)
    base_conv, conv_w, A_log, dt_bias, base_delta = _make_layer_params(hv, hk, dtype, seed=902)

    prev_proj = _make_round_proj(3, hv, hk, dtype, seed=903)
    pqkv, pz, pa, pb = dv.split_cur_proj(prev_proj, hv=hv, hk=hk, hd=hd)
    _, _, _, _, pk, pv = gdn_rows_fused.stock_rows(
        pqkv.squeeze(0), pz.squeeze(0), pa.squeeze(0), pb.squeeze(0),
        base_conv.squeeze(0), conv_w, A_log, dt_bias, base_delta.squeeze(0), norm,
    )
    cap3 = dv.DeferredGDNPackedCapture(proj=prev_proj, k=pk.reshape(1, 3, hk, hd), v=pv.reshape(1, 3, hv, hd))

    # Zero-copy pass-through when already at target width
    assert dv.pad_capture(cap3, 3) is cap3
    # Padded to prev_max=8
    cap8 = dv.pad_capture(cap3, 8)
    assert isinstance(cap8, dv.DeferredGDNPackedCapture)
    assert cap8.proj.shape[1] == 8 and cap8.k.shape[1] == 8 and cap8.v.shape[1] == 8

    # Unbatched packed path
    cur_proj_2d = _make_round_proj(4, hv, hk, dtype, seed=904).squeeze(0)
    cap_unb = dv.DeferredGDNPackedCapture(proj=cap8.proj.squeeze(0), k=cap8.k.squeeze(0), v=cap8.v.squeeze(0))
    want = dv.stock_deferred_reference(
        base_delta.squeeze(0), base_conv.squeeze(0), cap_unb, 2,
        cur_proj=cur_proj_2d, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias, norm=norm,
    )
    got = dv.deferred_gdn_verify_step(
        base_delta.squeeze(0), base_conv.squeeze(0), cap_unb, mx.array([2], dtype=mx.int32),
        cur_proj=cur_proj_2d, conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
        norm_w=norm.weight, eps=float(norm.eps), context=EAGER_VERIFY,
    )
    mx.eval(want, got)
    assert isinstance(got.capture, dv.DeferredGDNPackedCapture)
    assert got.capture.proj is cur_proj_2d
    _assert_bit_exact(want.y, got.y, "unbatched packed y")
    _assert_bit_exact(want.committed_conv_state, got.committed_conv_state, "unbatched packed conv")
    _assert_bit_exact(want.committed_state, got.committed_state, "unbatched packed delta")

    # Cross-mode: packed prev_capture + separate cur_(qkv, z, a, b) -> returns legacy DeferredGDNCapture
    cqkv, cz, ca, cb = dv.split_cur_proj(cur_proj_2d[None, ...], hv=hv, hk=hk, hd=hd)
    got_cross = dv.deferred_gdn_verify_step(
        base_delta, base_conv, cap8, mx.array([2], dtype=mx.int32),
        cur_qkv=cqkv, cur_z=cz, cur_a=ca, cur_b=cb,
        conv_w=conv_w, A_log=A_log, dt_bias=dt_bias,
        norm_w=norm.weight, eps=float(norm.eps), context=EAGER_VERIFY,
    )
    mx.eval(got_cross)
    assert isinstance(got_cross.capture, dv.DeferredGDNCapture)
    _assert_bit_exact(want.y[None, ...], got_cross.y, "cross-mode y")
    _assert_bit_exact(want.committed_conv_state[None, ...], got_cross.committed_conv_state, "cross-mode conv")
    _assert_bit_exact(want.committed_state[None, ...], got_cross.committed_state, "cross-mode delta")


@pytest.mark.parametrize("use_fused", [True, False])
@pytest.mark.parametrize("hv,hk", [(32, 16), (48, 16)])
def test_gated_delta_net_deferred_verify_fused_and_legacy_bit_exact(hv, hk, use_fused, monkeypatch):
    """End-to-end GatedDeltaNet.__call__ test for BOTH in_proj_fused (packed zero-copy)
    and separate in_proj_* (legacy 5-tensor) paths across 4 speculative verify rounds."""

    monkeypatch.setenv("MTPLX_FUSED_CONVNORM_VERIFY", "1")
    import mlx_lm.models.cache as cache_module
    from mtplx.compile_state import compiled_step_body
    from mtplx.models.qwen4_exp import (
        GatedDeltaNet,
        TextArgs,
        _FusedGDNInProj,
        deferred_gdn_verify_scope,
        verify_capture_scope,
    )

    hd, S = 128, 4
    hidden = 256
    dtype = mx.bfloat16
    dv.warm_tables((dtype,), (COMPILED,), ("sigmoid",))
    assert dv.serving_threads() > 0

    args = TextArgs(
        hidden_size=hidden,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=128,
        linear_num_value_heads=hv,
        linear_num_key_heads=hk,
        linear_key_head_dim=hd,
        linear_value_head_dim=hd,
        output_gate_type="sigmoid",
    )
    mx.random.seed(1234 + hv)
    gdn = GatedDeltaNet(args)
    # Cast module weights to bfloat16 (matching quantized runtime weights)
    import mlx.utils
    gdn.update(
        mlx.utils.tree_map(
            lambda p: p.astype(dtype) if p.dtype == mx.float32 else p,
            gdn.parameters(),
        )
    )
    gdn.A_log = gdn.A_log.astype(mx.float32)
    gdn.eval()

    if use_fused:
        # Quantize the 4 projections identically to _fuse_gdn_in_proj_sanitize (qkv|z|b|a)
        projs = [gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a]
        q_parts = [mx.quantize(p.weight, group_size=64, bits=4, mode="affine") for p in projs]
        rows = [int(w.shape[0]) for w, _, _ in q_parts]
        splits = [rows[0], rows[0] + rows[1], rows[0] + rows[1] + rows[2]]
        f_w = mx.concatenate([w for w, _, _ in q_parts], axis=0)
        f_s = mx.concatenate([s for _, s, _ in q_parts], axis=0)
        f_b = mx.concatenate([b for _, _, b in q_parts], axis=0)
        gdn.in_proj_fused = _FusedGDNInProj(f_w, f_s, f_b, 64, 4, "affine", splits)
        for sub in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
            gdn.pop(sub, None)
    mx.eval(gdn.parameters())

    c = int(gdn.conv_dim)
    init_conv = mx.random.normal((1, 3, c), key=mx.random.key(41 + hv)).astype(dtype)
    init_delta = mx.random.normal((1, hv, hd, hd), key=mx.random.key(42 + hv)) * 0.2
    mx.eval(init_conv, init_delta)

    # Compiled stock (non-deferred) forward for reference
    @mx.compile
    def ref_step(x_in, c_in, d_in):
        cache = cache_module.ArraysCache(size=2)
        cache[0], cache[1] = c_in, d_in
        with launch_cuts.traced_body(), compiled_step_body(), verify_capture_scope():
            y = gdn(x_in, cache=cache)
        return (y, cache[0], cache[1], *cache._mtplx_verify_rows)

    # Compiled deferred forward
    @mx.compile
    def def_step(x_in, c_in, d_in, pk_in, *prev_flat):
        cache = cache_module.ArraysCache(size=2)
        cache[0], cache[1] = c_in, d_in
        cache._mtplx_deferred_prev = tuple(prev_flat)
        with launch_cuts.traced_body(), compiled_step_body(), verify_capture_scope(), deferred_gdn_verify_scope(pk_in):
            y = gdn(x_in, cache=cache)
        rows_out = cache._mtplx_verify_rows
        if use_fused:
            # Matches graphbank.py skipping ("q", "a", "b") -> only (proj, k, v) returned!
            return y, cache[0], cache[1], rows_out[0], rows_out[2], rows_out[3]
        return y, cache[0], cache[1], rows_out[0], rows_out[2], rows_out[3], rows_out[4], rows_out[5]

    ref_conv, ref_delta = init_conv, init_delta
    ref_cap = None
    def_conv, def_delta = init_conv, init_delta
    def_prev = (
        tuple(dv.empty_packed_capture(S, hv=hv, hk=hk, hd=hd, dtype=dtype, batched=True))
        if use_fused
        else tuple(dv.empty_capture(S, hv=hv, hk=hk, hd=hd, dtype=dtype, batched=True))
    )
    mx.eval(*def_prev)

    for r, pk in enumerate([0, 2, 4, 1]):
        x = (mx.random.normal((1, S, hidden), key=mx.random.key(9000 + r * 17 + hv)) * 0.5).astype(dtype)
        mx.eval(x)
        if pk > 0:
            flushed = dv.flush_deferred_state(ref_delta, ref_conv, ref_cap, pk, A_log=gdn.A_log, dt_bias=gdn.dt_bias)
            ref_conv, ref_delta = flushed.conv_state, flushed.delta_state
        ref_out = ref_step(x, ref_conv, ref_delta)
        ref_y = ref_out[0]
        rqkv, _rq, rk, rv, ra, rb = ref_out[3:]
        ref_cap = dv.DeferredGDNCapture(rqkv, rk, rv, ra, rb)

        def_out = def_step(x, def_conv, def_delta, mx.array([pk], dtype=mx.int32), *def_prev)
        mx.eval(ref_out, def_out)
        def_y, def_conv, def_delta = def_out[0], def_out[1], def_out[2]
        def_prev = def_out[3:]
        assert len(def_prev) == (3 if use_fused else 5)
        _assert_bit_exact(ref_y, def_y, f"gdn fused={use_fused} hv={hv} r={r} pk={pk} y")
        _assert_bit_exact(ref_conv, def_conv, f"gdn fused={use_fused} hv={hv} r={r} pk={pk} conv")
        _assert_bit_exact(ref_delta, def_delta, f"gdn fused={use_fused} hv={hv} r={r} pk={pk} delta")

    # Final flush bit-exactness
    got_final = dv.flush_deferred_state(def_delta, def_conv, def_prev, 3, A_log=gdn.A_log, dt_bias=gdn.dt_bias)
    want_final = dv.flush_deferred_state(ref_delta, ref_conv, ref_cap, 3, A_log=gdn.A_log, dt_bias=gdn.dt_bias)
    mx.eval(got_final, want_final)
    _assert_bit_exact(want_final.conv_state, got_final.conv_state, "gdn final conv")
    _assert_bit_exact(want_final.delta_state, got_final.delta_state, "gdn final delta")


@pytest.mark.parametrize("ple_layer_ids", [[], [2]])
def test_graphbank_fixed_m4_deferred_gdn_zero_copy_wiring(monkeypatch, ple_layer_ids):
    """End-to-end CompiledVerifyBank fixed-M4 test (with and without a PLE-carrying GDN layer):
    3 GDN capture slots/layer (-2/layer), zero-copy packed prev_proj across multi-round
    partial/full accepts + final flush, bit-identical to non-deferred fixed-M4."""

    import dataclasses
    import mlx.utils
    import mlx_lm.models.cache as cache_module

    import mtplx.graphbank as graphbank
    import mtplx.models.qwen4_exp as qwen4_exp
    from mtplx.attention_context import attention_phase, model_forward_kind
    from mtplx.cache_state import snapshot_untrimmable_cache_lazy
    from mtplx.models.qwen4_exp import Model, ModelArgs, TextArgs, _FusedGDNInProj
    from mtplx.qwen4_fixed_verify import install_qwen4_fixed_verify_route

    monkeypatch.setattr(qwen4_exp, "ArraysCache", cache_module.ArraysCache)
    monkeypatch.setattr(qwen4_exp, "_PLE_COMMIT_FROM_ROWS", True)
    monkeypatch.setattr(graphbank, "_compiled_verify_bits_gate_ok", lambda _rt: True)
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    monkeypatch.setenv("MTPLX_FUSED_CONVNORM_VERIFY", "1")
    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_VERIFY", "1")
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY_SHARED_TRACES", "0")

    args = TextArgs(
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=128,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=2,
        hc_lowrank=32,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=8,
        indexer_compress_ratio=4,
        ple_layer_ids=list(ple_layer_ids),
        ngram_vocab_size_base=512,
        heads_per_ngram=2,
        ple_embed_dim=128,
        full_attention_interval=4,
        output_gate_type="sigmoid",
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
    )
    mx.random.seed(2026)
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=dataclasses.asdict(args)))
    model.update(
        mlx.utils.tree_map(
            lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p,
            model.parameters(),
        )
    )
    inner = model.language_model.model
    gdn_indices = []
    for idx, layer in enumerate(inner.layers):
        if layer.is_linear:
            gdn_indices.append(idx)
            gdn = layer.linear_attn
            gdn.A_log = gdn.A_log.astype(mx.float32)
            projs = [gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a]
            q_parts = [mx.quantize(p.weight, group_size=64, bits=4, mode="affine") for p in projs]
            rows = [int(w.shape[0]) for w, _, _ in q_parts]
            splits = [rows[0], rows[0] + rows[1], rows[0] + rows[1] + rows[2]]
            f_w = mx.concatenate([w for w, _, _ in q_parts], axis=0)
            f_s = mx.concatenate([s for _, s, _ in q_parts], axis=0)
            f_b = mx.concatenate([b for _, _, b in q_parts], axis=0)
            gdn.in_proj_fused = _FusedGDNInProj(f_w, f_s, f_b, 64, 4, "affine", splits)
            for sub in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
                gdn.pop(sub, None)
    model.eval()
    mx.eval(model.parameters())
    assert len(gdn_indices) == 3

    class _MiniRuntime:
        def __init__(self, m):
            self.model = m

        def forward_ar(self, input_ids, *, cache=None, return_hidden=True, hidden_variant=None):
            del hidden_variant
            return self.model.language_model(input_ids, cache=cache, return_hidden=return_hidden)

    rt = _MiniRuntime(model)
    install_qwen4_fixed_verify_route(rt)

    prompt = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25]
    round_keeps = [2, 1, 4, 3, 2]
    ple_indices = [idx for idx, layer in enumerate(inner.layers) if getattr(layer, "ple", None) is not None]
    assert len(ple_indices) == len(ple_layer_ids)
    ple_extra_leaves = 2 * len(ple_indices)

    def _run_session(defer_enabled: bool):
        monkeypatch.setenv("MTPLX_QWEN4_DEFERRED_GDN_COMMIT", "1" if defer_enabled else "0")
        cache = model.make_cache()
        rt.forward_ar(mx.array([prompt]), cache=cache, return_hidden=True)
        mx.eval([x for entry in cache for x in (getattr(entry, "state", None) or []) if isinstance(x, mx.array)])
        bank = graphbank.CompiledVerifyBank(rt, max_verify_len=4, request_max_tokens=256)
        bank.install_fixed_m4(cache, prompt_ids=prompt, hidden_variant=None)
        dispatch = bank._fixed_m4_dispatch
        if defer_enabled:
            assert dispatch["deferred_gdn"] is True
            # 3 GDN capture buffers/layer (proj, k, v) + 2 PLE captures/PLE layer (NOT 5 GDN buffers!)
            assert dispatch["deferred_capture_leaves"] == 3 * len(gdn_indices) + ple_extra_leaves
            assert all(len(c) == 3 for c in dispatch["deferred_zero_captures"])
        else:
            assert dispatch["deferred_gdn"] is False
            assert dispatch["capture_leaves"] == 6 * len(gdn_indices) + ple_extra_leaves

        completion: list[int] = []
        round_outputs = []
        for step, keep in enumerate(round_keeps):
            ids = [(step * 17 + j * 5 + 3) % 128 for j in range(4)]
            before = snapshot_untrimmable_cache_lazy(cache)
            with (
                attention_phase("decode_verify"),
                model_forward_kind("target_verify"),
                model.verify_capture_scope(),
            ):
                logits, hidden, _ = bank.forward_fixed_m4(
                    mx.array([ids]),
                    host_input_ids=ids,
                    completion_tokens=completion,
                    committed_count=len(completion),
                    cache=cache,
                )
            mx.eval(logits, hidden)
            round_outputs.append((logits, hidden))
            if defer_enabled:
                assert bank.can_defer_gdn_commit()
                for idx in gdn_indices:
                    assert len(cache[idx]._mtplx_verify_rows) == 3
                for idx in ple_indices:
                    assert len(cache[idx]._mtplx_verify_ple) == 2
                if keep < 4:
                    assert model.commit_verified_window(
                        cache, before.states, keep_tokens=keep, verified_tokens=4, defer_gdn=True
                    )
                assert bank.defer_gdn_commit(cache, keep)
                assert all(len(c) == 3 for c in dispatch["deferred_prev_captures"])
            else:
                if keep < 4:
                    assert model.commit_verified_window(
                        cache, before.states, keep_tokens=keep, verified_tokens=4
                    )
            completion.extend(ids[:keep])
        if defer_enabled:
            assert bank.flush_deferred_gdn(cache)
        final_states = [(cache[idx][0], cache[idx][1]) for idx in gdn_indices]
        mx.eval(final_states)
        return round_outputs, final_states

    ref_rounds, ref_states = _run_session(False)
    def_rounds, def_states = _run_session(True)

    for r, ((rl, rh), (dl, dh)) in enumerate(zip(ref_rounds, def_rounds)):
        _assert_bit_exact(rl, dl, f"graphbank ple={ple_layer_ids} round={r} logits")
        _assert_bit_exact(rh, dh, f"graphbank ple={ple_layer_ids} round={r} hidden")
    for idx, ((rc, rd), (dc, dd)) in zip(gdn_indices, zip(ref_states, def_states)):
        _assert_bit_exact(rc, dc, f"graphbank ple={ple_layer_ids} layer={idx} final conv")
        _assert_bit_exact(rd, dd, f"graphbank ple={ple_layer_ids} layer={idx} final delta")


def test_graphbank_multiwidth_deferred_gdn_bit_exact(monkeypatch):
    """Multi-width adaptive verify (M in {4, 6, 8, 3}) with zero-copy deferred GDN is bit-exact."""
    import dataclasses
    import mlx.utils
    import mlx_lm.models.cache as cache_module

    import mtplx.graphbank as graphbank
    import mtplx.models.qwen4_exp as qwen4_exp
    from mtplx.attention_context import attention_phase, model_forward_kind
    from mtplx.cache_state import snapshot_untrimmable_cache_lazy
    from mtplx.models.qwen4_exp import Model, ModelArgs, TextArgs, _FusedGDNInProj
    from mtplx.qwen4_fixed_verify import install_qwen4_fixed_verify_route

    monkeypatch.setattr(qwen4_exp, "ArraysCache", cache_module.ArraysCache)
    monkeypatch.setattr(qwen4_exp, "_PLE_COMMIT_FROM_ROWS", True)
    monkeypatch.setattr(graphbank, "_compiled_verify_bits_gate_ok", lambda _rt: True)
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    monkeypatch.setenv("MTPLX_FUSED_CONVNORM_VERIFY", "1")
    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_VERIFY", "1")
    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_NARROW", "1")
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY_SHARED_TRACES", "0")
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "proven", set())
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "retired", None)
    monkeypatch.setitem(graphbank._FIXED_M4_NARROW, "recurring", {3, 5, 6, 8})

    args = TextArgs(
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=128,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=2,
        hc_lowrank=32,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=8,
        indexer_compress_ratio=4,
        ple_layer_ids=[2],
        ngram_vocab_size_base=512,
        heads_per_ngram=2,
        ple_embed_dim=128,
        full_attention_interval=4,
        output_gate_type="sigmoid",
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
    )
    mx.random.seed(20261204)
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=dataclasses.asdict(args)))
    model.update(
        mlx.utils.tree_map(
            lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p,
            model.parameters(),
        )
    )
    inner = model.language_model.model
    gdn_indices = []
    for idx, layer in enumerate(inner.layers):
        if layer.is_linear:
            gdn_indices.append(idx)
            gdn = layer.linear_attn
            gdn.A_log = gdn.A_log.astype(mx.float32)
            projs = [gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a]
            q_parts = [mx.quantize(p.weight, group_size=64, bits=4, mode="affine") for p in projs]
            rows = [int(w.shape[0]) for w, _, _ in q_parts]
            splits = [rows[0], rows[0] + rows[1], rows[0] + rows[1] + rows[2]]
            f_w = mx.concatenate([w for w, _, _ in q_parts], axis=0)
            f_s = mx.concatenate([s for _, s, _ in q_parts], axis=0)
            f_b = mx.concatenate([b for _, _, b in q_parts], axis=0)
            gdn.in_proj_fused = _FusedGDNInProj(f_w, f_s, f_b, 64, 4, "affine", splits)
            for sub in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
                gdn.pop(sub, None)
    model.eval()
    mx.eval(model.parameters())

    class _MiniRuntime:
        def __init__(self, m):
            self.model = m

        def forward_ar(self, input_ids, *, cache=None, return_hidden=True, hidden_variant=None):
            del hidden_variant
            return self.model.language_model(input_ids, cache=cache, return_hidden=return_hidden)

    rt = _MiniRuntime(model)
    install_qwen4_fixed_verify_route(rt)
    prompt = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25]
    # Part A: M in {3, 4, 5, 6} matches gdn_conv_norm / gdn_rows_fused BIT-EXACTLY.
    schedule_exact = [(4, 3), (6, 5), (6, 4), (3, 2), (5, 4), (4, 4)]
    # Part B: M=8 consecutive deferred rounds (non-deferred falls back from S<=6
    # gdn_conv_norm to mx.conv1d, differing by ~1 BF16 ULP in conv1d).
    schedule_wide = [(4, 3), (8, 7), (8, 6), (4, 4)]

    def _run_session(schedule, defer_enabled: bool, expected_flushes: int):
        monkeypatch.setenv("MTPLX_QWEN4_DEFERRED_GDN_COMMIT", "1" if defer_enabled else "0")
        cache = model.make_cache()
        rt.forward_ar(mx.array([prompt]), cache=cache, return_hidden=True)
        mx.eval([x for entry in cache for x in (getattr(entry, "state", None) or []) if isinstance(x, mx.array)])
        bank = graphbank.CompiledVerifyBank(rt, max_verify_len=8, request_max_tokens=256)
        bank.install_fixed_m4(cache, prompt_ids=prompt, hidden_variant=None)
        completion: list[int] = []
        round_outputs = []
        for step, (width, keep) in enumerate(schedule):
            ids = [(step * 19 + j * 7 + 5) % 128 for j in range(width)]
            before = snapshot_untrimmable_cache_lazy(cache)
            with (
                attention_phase("decode_verify"),
                model_forward_kind("target_verify"),
                model.verify_capture_scope(),
            ):
                if width == 4:
                    logits, hidden, _ = bank.forward_fixed_m4(
                        mx.array([ids]),
                        host_input_ids=ids,
                        completion_tokens=completion,
                        committed_count=len(completion),
                        cache=cache,
                    )
                else:
                    out = bank.replay_fixed_m4_narrow(
                        mx.array([ids]),
                        host_input_ids=ids,
                        completion_tokens=completion,
                        committed_count=len(completion),
                        cache=cache,
                    )
                    assert out is not None, f"expected compiled replay at width={width}"
                    logits, hidden = out
            mx.eval(logits, hidden)
            round_outputs.append((logits, hidden))
            if defer_enabled:
                assert bank.can_defer_gdn_commit()
                if keep < width:
                    assert model.commit_verified_window(
                        cache, before.states, keep_tokens=keep, verified_tokens=width, defer_gdn=True
                    )
                assert bank.defer_gdn_commit(cache, keep)
            else:
                if keep < width:
                    assert model.commit_verified_window(
                        cache, before.states, keep_tokens=keep, verified_tokens=width
                    )
            completion.extend(ids[:keep])
        if defer_enabled:
            assert bank._fixed_m4_dispatch["deferred_rounds"] == len(schedule)
            assert bank.flush_deferred_gdn(cache)
            assert bank._fixed_m4_dispatch["deferred_flushes"] == expected_flushes
        final_states = [(cache[idx][0], cache[idx][1]) for idx in gdn_indices]
        mx.eval(final_states)
        return round_outputs, final_states

    # Part A: Transitions 4->6, 6->3, 3->5, 5->4 (4) + final flush (1) = 5.
    ref_rounds, ref_states = _run_session(schedule_exact, False, 5)
    def_rounds, def_states = _run_session(schedule_exact, True, 5)

    for r, ((rl, rh), (dl, dh)) in enumerate(zip(ref_rounds, def_rounds)):
        _assert_bit_exact(rl, dl, f"multiwidth exact round={r} logits")
        _assert_bit_exact(rh, dh, f"multiwidth exact round={r} hidden")
    for idx, ((rc, rd), (dc, dd)) in zip(gdn_indices, zip(ref_states, def_states)):
        _assert_bit_exact(rc, dc, f"multiwidth exact layer={idx} final conv")
        _assert_bit_exact(rd, dd, f"multiwidth exact layer={idx} final delta")

    # Part B: Transitions 4->8, 8->4 (2) + final flush (1) = 3; consecutive M=8 defers without flush!
    ref_w, ref_ws = _run_session(schedule_wide, False, 3)
    def_w, def_ws = _run_session(schedule_wide, True, 3)
    _assert_bit_exact(ref_w[0][0], def_w[0][0], "multiwidth wide round=0 logits")
    for r, ((rl, rh), (dl, dh)) in enumerate(zip(ref_w[1:], def_w[1:]), start=1):
        max_l = float(mx.max(mx.abs(rl.astype(mx.float32) - dl.astype(mx.float32))))
        assert max_l < 0.02, f"multiwidth wide round={r} logits max_diff={max_l}"
    for idx, ((rc, rd), (dc, dd)) in zip(gdn_indices, zip(ref_ws, def_ws)):
        assert float(mx.max(mx.abs(rd.astype(mx.float32) - dd.astype(mx.float32)))) < 1e-3
