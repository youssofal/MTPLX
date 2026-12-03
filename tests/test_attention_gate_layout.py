"""The attention gate in the output's 4-D layout gives the stock tail's bits.

``attention_split.split_call`` used to reshape the gate (a strided view of the
query projection's split) and the attention's transposed output to 3-D, each
reshape a copy launch of its own, before the gate multiplied them. It now
multiplies them in their 4-D layout and reshapes the contiguous product, which
is free. An elementwise product does not depend on its operands' layout, so
the result must be the stock tail's bit for bit: eagerly and inside a compiled
program (the verify's trace), on the verify phase (the compiled gate) and off
it (mlx-lm's expression), at the 35B-A3B's shapes (16 heads of 256) for one to
seven rows and a prefill chunk, in bfloat16, float16 and float32.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mtplx.attention_context import attention_phase
from mtplx.attention_math import attention_gate

gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="the gate's lowering is the GPU's")

HEADS, DIM = 16, 256


def _bits(a: mx.array) -> np.ndarray:
    a = mx.contiguous(a)
    return np.asarray(a.view(mx.uint16 if a.dtype in (mx.bfloat16, mx.float16) else mx.uint32))


def _operands(rows: int, dtype, seed: int):
    k1, k2 = mx.random.split(mx.random.key(seed))
    q_proj_output = (mx.random.normal((1, rows, HEADS * 2 * DIM), key=k1) * 4.0).astype(dtype)
    _queries, gate = mx.split(q_proj_output.reshape(1, rows, HEADS, -1), 2, axis=-1)
    output = mx.random.normal((1, HEADS, rows, DIM), key=k2).astype(dtype)
    return output, gate


def _stock_tail(output, gate):
    B, L = gate.shape[0], gate.shape[1]
    return attention_gate(output.transpose(0, 2, 1, 3).reshape(B, L, -1), gate.reshape(B, L, -1))


def _layout_tail(output, gate):
    B, L = gate.shape[0], gate.shape[1]
    return attention_gate(output.transpose(0, 2, 1, 3), gate).reshape(B, L, -1)


@gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("phase", ["decode_verify", "prefill"])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 7, 512])
def test_the_gate_in_four_dimensions_gives_the_stock_bits(rows, phase, dtype):
    for seed in (1, 2):
        output, gate = _operands(rows, dtype, seed)
        with attention_phase(phase):
            eager_stock = _stock_tail(output, gate)
            eager_layout = _layout_tail(output, gate)
            traced_stock = mx.compile(_stock_tail)(output, gate)
            traced_layout = mx.compile(_layout_tail)(output, gate)
            mx.eval(eager_stock, eager_layout, traced_stock, traced_layout)
        assert eager_layout.shape == eager_stock.shape == (1, rows, HEADS * DIM)
        assert np.array_equal(_bits(eager_layout), _bits(eager_stock))
        assert np.array_equal(_bits(traced_layout), _bits(traced_stock))
