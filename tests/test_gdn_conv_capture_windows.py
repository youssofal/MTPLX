"""The stock convolution capture hands each verify row its state as overlapping views of the tape."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx import gdn_capture


def _gdn(channels: int, kernel: int):
    weight = mx.random.normal((channels, kernel, 1)).astype(mx.float32)

    def conv1d(tape):
        rows = tape.shape[1] - kernel + 1
        windows = mx.stack([tape[:, lag : lag + rows, :] for lag in range(kernel)], axis=2)
        return (windows.astype(mx.float32) * weight[:, :, 0].T[None, None]).sum(axis=2).astype(tape.dtype)

    return SimpleNamespace(conv1d=conv1d)


def _stacked(tape, rows: int, keep: int):
    return mx.stack([tape[:, row + 1 : row + 1 + keep, :] for row in range(rows)], axis=1)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 7, 64])
def test_each_row_gets_the_tape_window_that_ends_at_it(rows: int, dtype) -> None:
    mx.random.seed(rows)
    channels, keep, batch = 96, 3, 2
    state = mx.random.normal((batch, keep, channels)).astype(dtype)
    qkv = mx.random.normal((batch, rows, channels)).astype(dtype)
    conv_out, conv_states = gdn_capture._stock_conv1d_capture(qkv, state, _gdn(channels, keep + 1))
    tape = mx.concatenate([state, qkv], axis=1)
    expected = _stacked(tape, rows, keep)
    mx.eval(conv_out, conv_states, expected)
    assert conv_states.shape == (batch, rows, keep, channels)
    assert conv_states.dtype == dtype
    assert mx.array_equal(conv_states, expected).item()
    assert conv_out.shape == (batch, rows, channels)
    # The last row's window is the state the next call starts from.
    assert mx.array_equal(conv_states[:, -1], tape[:, -keep:, :]).item()


def test_the_windows_are_the_same_inside_a_traced_call() -> None:
    mx.random.seed(7)
    channels, keep, rows = 64, 3, 4
    gdn = _gdn(channels, keep + 1)

    def capture(qkv, state):
        return gdn_capture._stock_conv1d_capture(qkv, state, gdn)[1]

    traced = mx.compile(capture)
    for seed in range(3):
        mx.random.seed(seed)
        state = mx.random.normal((1, keep, channels)).astype(mx.bfloat16)
        qkv = mx.random.normal((1, rows, channels)).astype(mx.bfloat16)
        expected = _stacked(mx.concatenate([state, qkv], axis=1), rows, keep)
        got = traced(qkv, state)
        mx.eval(got, expected)
        assert mx.array_equal(got, expected).item()


def test_noncontiguous_input_has_the_same_windows() -> None:
    channels, rows, keep = 64, 5, 3
    inputs = mx.random.normal((2, rows + keep, channels * 2))[:, :, ::2]
    state, qkv = inputs[:, :keep], inputs[:, keep:]
    _, got = gdn_capture._stock_conv1d_capture(qkv, state, _gdn(channels, keep + 1))
    assert mx.array_equal(got, _stacked(inputs, rows, keep)).item()
