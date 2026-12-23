"""Kernels an unevaluated graph will ask for are built on several threads, and MLX finds each one done."""

from __future__ import annotations

import time

import mlx.core as mx
import pytest

from mtplx.engine import runtime

pytestmark = pytest.mark.skipif(mx.default_device() != mx.gpu, reason="Metal builds kernels for a GPU")


def _kernel(name: str, number: int):
    kernel = mx.fast.metal_kernel(
        name=name, input_names=["a"], output_names=["o"],
        source=f"o[thread_position_in_grid.x] = a[thread_position_in_grid.x] + T({number});")

    def call(a: mx.array, dtype: mx.Dtype = mx.float32) -> mx.array:
        return kernel(inputs=[a], template=[("T", dtype)], grid=(a.size, 1, 1), threadgroup=(8, 1, 1),
                      output_shapes=[a.shape], output_dtypes=[dtype])[0]

    return call


def test_mlx_finds_every_kernel_of_a_graph_built() -> None:
    assert runtime.engine() is not None
    native, salt = runtime.native_module(), time.time_ns()  # texts macOS has never seen
    mx.eval(_kernel(f"side_{salt}_first", 1)(mx.zeros(8)))  # MLX builds one by itself: that shows how it asks
    kernels = [_kernel(f"side_{salt}_{i}", i) for i in range(6)]
    x = mx.zeros(8)
    for call in (*kernels, kernels[0]):  # one of them twice, and library products between them
        x = mx.exp(call(x) * 0.01)
    out = kernels[0](x.astype(mx.bfloat16), mx.bfloat16)  # a seventh text: the same source for another type
    before = native.side_by_side_count()
    assert native.build_side_by_side([out, x]) == 7
    assert native.side_by_side_done(60.0)
    assert native.build_side_by_side([out, x]) == 0  # nothing is built twice
    mx.eval(out, x)
    after = native.side_by_side_count()
    gained = {key: after[key] - before[key] for key in after}
    assert gained == {"asked": 7, "built": 7, "refused": 0, "met": 7, "waiting": 0, "new_to_mac": 0}
    assert native.build_side_by_side([out, x]) == 0  # computed: nothing left to ask for
