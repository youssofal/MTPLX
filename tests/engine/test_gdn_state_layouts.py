"""A GDN state in a recycled buffer records the same verify and commit programs (12 Nov 2026).

On the real pack, two recordings of one verify step at a 131K bank disagreed
by 5 to 11 copy launches (1,032 against 1,038 to 1,043), and the native
engine refused the step for 64-call stretches. The copies were
``mx.contiguous`` on the conv state: it copies a contiguous array whose buffer
is more than 16 KB larger than the array, and MLX's buffer cache hands a
61,440-byte conv state a recycled 81,920-byte buffer for some layers in some
rounds. The rows kernel and the commit kernel now read each state at the step
MLX hands them. Here each one is recorded twice, its states in buffers of
their own size and in buffers 20 KB (conv) and 64 KB (delta) larger: the same
launches (the kernel alone), and each replay gives MLX's bits.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from mtplx.engine import runtime
from mtplx.engine.selftest import check, record
from mtplx.kernels import gdn_commit
from mtplx.kernels import gdn_rows_fused as rows_fused
from mtplx.kernels.launch_cuts import EAGER_VERIFY

from tests.test_gdn_rows_fused import _norm, _rows_step_on, state_layouts

pytestmark = pytest.mark.skipif(
    not runtime.available(), reason=f"native engine unavailable: {runtime.unavailable()}"
)


def _record_both(fn, inputs, name, pinned):
    engine = runtime.engine()
    counts = {}
    for layout in ("tight", "slack"):
        program, _trace, ir = record(engine, fn, inputs(layout), name=f"{name}_{layout}", pinned=pinned)
        counts[layout] = ir.kernel_counts()
        assert check(engine, program, fn, inputs(layout)) == "", layout
    return counts


def test_the_rows_kernel_records_the_same_launches_for_a_state_in_a_larger_buffer():
    dtype = mx.bfloat16
    rows_fused._build_tables(dtype)
    _wide, _conv, conv_w, A_log, dt_bias, _delta = rows_fused._random_case(4, dtype, 93, 0)
    norm = _norm(dtype)
    mx.eval(norm.weight)
    pinned = [conv_w, A_log, dt_bias, norm.weight, rows_fused.beta_table(dtype), rows_fused.gate_table(dtype, EAGER_VERIFY)]

    def fn(wide_in, conv_in, delta_in):
        return list(_rows_step_on(wide_in, conv_w, A_log, dt_bias, norm, conv_in, delta_in))

    def inputs(layout):
        def make(seed):
            wide, conv_state, _cw, _a, _dt, delta = rows_fused._random_case(4, dtype, seed, 0)
            return [wide, *state_layouts(conv_state, delta)[layout]]

        return make

    counts = _record_both(fn, inputs, "gdn_rows", pinned)
    assert counts["slack"] == counts["tight"], counts
    assert sum(counts["tight"].values()) == 1, counts


def test_the_commit_kernel_records_the_same_launches_for_a_state_in_a_larger_buffer():
    dtype = mx.bfloat16
    beta = rows_fused.beta_table(dtype)
    first = gdn_commit._captured_case(4, dtype, 72, dtype)
    A_log, dt_bias = first[8], first[9]
    z_end = 10240 + 48 * 128

    def fn(wide_in, k_in, v_in, conv_in, delta_in):
        # qkv, b and a are column slices of the captured rows' one buffer, as in a verify forward.
        return list(gdn_commit.replay_step(
            wide_in[:, :10240], k_in, v_in, wide_in[:, z_end + 48 :], wide_in[:, z_end : z_end + 48],
            conv_in, A_log, dt_bias, delta_in, 2,
        ))

    def inputs(layout):
        def make(seed):
            wide = (mx.random.normal((4, 16480), key=mx.random.key(seed)) * 1.7).astype(dtype)
            _qkv, _q, k, v, _a, _b, conv, delta, _al, _dt = gdn_commit._captured_case(4, dtype, seed, dtype)
            conv_in, delta_in = state_layouts(conv.reshape(3, 10240), delta.reshape(48, 128, 128))[layout]
            return [wide, mx.contiguous(k.reshape(4, 2048)), mx.contiguous(v.reshape(4, 6144)), conv_in, delta_in]

        return make

    counts = _record_both(fn, inputs, "gdn_commit", [A_log, dt_bias, beta])
    assert counts["slack"] == counts["tight"], counts
    assert sum(counts["tight"].values()) == 1, counts
