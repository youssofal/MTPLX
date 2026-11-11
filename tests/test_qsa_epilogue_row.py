"""Launch cut ``qsa_epilogue_row``: the attention output of a one-row call outside a verify forward, in one launch.

The eager chain there is the gate's reshape, the output's transpose, the
standalone sigmoid and the multiply.  The verify epilogue's kernel does the
same with a table of the standalone sigmoid.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from mtplx.attention_context import attention_phase
from mtplx.compile_state import compile_trace, compiled_step_body
from mtplx.kernels import launch_cuts, qsa_epilogue
from mtplx.models import qwen4_exp

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")

CUT = qsa_epilogue.ROW_CUT
HEADS, DIM = 24, 256


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    launch_cuts.reset_for_tests()
    yield
    launch_cuts.reset_for_tests()


def _case(seed: int, rows: int = 1, dtype=mx.bfloat16, out_scale: float = 2.0, gate_scale: float = 4.0):
    """``(parts, gate_heads, gate)`` as the attention forward has them."""

    keys = mx.random.split(mx.random.key(seed), 2)
    parts = [(mx.random.normal((1, HEADS, rows, DIM), key=keys[0]) * out_scale).astype(dtype)]
    wide = (mx.random.normal((1, rows, HEADS, 2 * DIM), key=keys[1]) * gate_scale).astype(dtype)
    _query, gate_heads = mx.split(wide, 2, axis=-1)
    return parts, gate_heads, gate_heads.reshape(1, rows, -1)


def _stock(parts, gate, rows: int):
    out = parts[0].transpose(0, 2, 1, 3).reshape(1, rows, -1)
    return out * mx.sigmoid(gate)


def _engaged() -> int:
    return launch_cuts.report()[CUT]["engaged"]


def test_the_cut_is_in_the_default_set_and_proven_on_this_gpu():
    assert CUT in launch_cuts.DEFAULT_ON
    assert launch_cuts.serves(CUT), launch_cuts.report()[CUT]["off_reason"]


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_the_plain_table_is_the_standalone_sigmoid_at_every_input(dtype):
    values = mx.view(mx.arange(1 << 16, dtype=mx.uint32).astype(mx.uint16), dtype)
    assert launch_cuts.bits_equal(qsa_epilogue.plain_table(dtype), mx.sigmoid(values))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("phase", ["unknown", "ar_decode"])
@pytest.mark.parametrize("seed,out_scale,gate_scale", [(1, 2.0, 4.0), (2, 0.01, 0.3), (3, 80.0, 14.0)])
def test_one_eager_row_outside_a_verify_forward_takes_the_cut_with_the_stock_bits(
    dtype, phase, seed, out_scale, gate_scale
):
    parts, gate_heads, gate = _case(seed, dtype=dtype, out_scale=out_scale, gate_scale=gate_scale)
    want = _stock(parts, gate, 1)
    with attention_phase(phase):
        got = qwen4_exp._attention_epilogue(parts, gate_heads, gate, 1, 1)
    mx.eval(want, got)
    assert _engaged() == 1
    assert tuple(got.shape) == (1, 1, HEADS * DIM)
    assert launch_cuts.bits_equal(want, got)


def test_the_gate_is_read_where_the_projection_wrote_it():
    parts, gate_heads, gate = _case(4)
    with attention_phase("unknown"):
        strided = qwen4_exp._attention_epilogue(parts, gate_heads, gate, 1, 1)
        packed = qwen4_exp._attention_epilogue(parts, mx.contiguous(gate_heads), gate, 1, 1)
    mx.eval(strided, packed)
    assert launch_cuts.bits_equal(strided, packed)


@pytest.mark.parametrize("rows", [2, 4])
def test_more_rows_keep_the_eager_chain(rows):
    parts, gate_heads, gate = _case(5, rows=rows)
    want = _stock(parts, gate, rows)
    with attention_phase("unknown"):
        got = qwen4_exp._attention_epilogue(parts, gate_heads, gate, 1, rows)
    mx.eval(want, got)
    assert _engaged() == 0
    assert launch_cuts.bits_equal(want, got)


def test_a_prefill_row_and_a_float32_stream_keep_the_eager_chain():
    parts, gate_heads, gate = _case(6)
    want = _stock(parts, gate, 1)
    with attention_phase("prefill"):
        got = qwen4_exp._attention_epilogue(parts, gate_heads, gate, 1, 1)
    mx.eval(want, got)
    assert _engaged() == 0 and launch_cuts.bits_equal(want, got)

    parts, gate_heads, gate = _case(7, dtype=mx.float32)
    want = _stock(parts, gate, 1)
    with attention_phase("unknown"):
        got = qwen4_exp._attention_epilogue(parts, gate_heads, gate, 1, 1)
    mx.eval(want, got)
    assert _engaged() == 0 and launch_cuts.bits_equal(want, got)


def test_a_compiled_body_keeps_its_own_lowering():
    parts, gate_heads, gate = _case(8)
    for scope in (compiled_step_body, compile_trace, launch_cuts.traced_body):
        with attention_phase("ar_decode"), scope():
            assert not qwen4_exp._attention_epilogue_row_applies(gate_heads)
            qwen4_exp._attention_epilogue(parts, gate_heads, gate, 1, 1)
    assert _engaged() == 0


def test_a_verify_row_keeps_the_verify_lowering():
    parts, gate_heads, gate = _case(9)
    with attention_phase("decode_verify"):
        assert not qwen4_exp._attention_epilogue_row_applies(gate_heads)
        got = qwen4_exp._attention_epilogue(parts, gate_heads, gate, 1, 1)
        mx.eval(got)
    assert _engaged() == 0


def test_the_switch_leaves_the_eager_chain(monkeypatch):
    monkeypatch.setenv(launch_cuts.ENV, f"a,-{CUT}")
    launch_cuts.reset_for_tests()
    parts, gate_heads, gate = _case(10)
    want = _stock(parts, gate, 1)
    with attention_phase("unknown"):
        got = qwen4_exp._attention_epilogue(parts, gate_heads, gate, 1, 1)
    mx.eval(want, got)
    assert _engaged() == 0 and launch_cuts.bits_equal(want, got)
