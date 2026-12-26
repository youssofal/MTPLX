"""MLX keeps part of a compiled step's graph when the step goes. A group's step gives it all back."""

from __future__ import annotations

import ctypes
import gc

import mlx.core as mx
import pytest

from mtplx import compile_state
from mtplx.batching import group_rehearsal, qwen4_mtp
from mtplx.batching.group_rehearsal import Step
from mtplx.engine import runtime as engine
from mtplx.sampling import SamplerConfig
from tests.test_v321_w2a3_native_ar_64lane import _build_live_cpu_driver_with_runner


pytestmark = pytest.mark.skipif(not engine.available(), reason="requires the native module")


@pytest.fixture(autouse=True)
def _cpu():
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(before)


def _blocks() -> int:
    """Pieces of memory this process has allocated and not given back."""

    class Statistics(ctypes.Structure):
        _fields_ = [("blocks", ctypes.c_uint), ("sizes", ctypes.c_size_t * 3)]

    read = ctypes.CDLL(None).malloc_zone_statistics
    read.argtypes = [ctypes.c_void_p, ctypes.POINTER(Statistics)]
    for _ in range(3):
        gc.collect()
    now = Statistics()
    read(None, ctypes.byref(now))
    return now.blocks


def test_operations_with_an_output_nobody_used_go_with_the_step() -> None:
    def body(x):
        for _ in range(20):
            x = mx.split(mx.concatenate([x, x * 2]), 2)[0] + 1
        return [x]

    def steps(count: int) -> None:
        for _ in range(count):
            mx.eval(compile_state.compile_step(body)(mx.arange(8)))

    steps(3)
    start = _blocks()
    steps(10)
    assert _blocks() - start < 1_000  # plain ``mx.compile`` leaves 5,530


def test_a_groups_step_leaves_nothing_behind() -> None:
    driver, _, runner, _ = _build_live_cpu_driver_with_runner(page_budget=2_048)
    agent = group_rehearsal._agent(driver)

    def steps(count: int) -> None:
        for _ in range(count):
            runner.programs.clear()
            group = group_rehearsal._group(
                driver, agent, Step(16_384, 2, 2), SamplerConfig(temperature=1.0, top_k=20, top_p=0.95))
            assert qwen4_mtp.decode(*group, 2) is not None

    steps(3)
    runner.programs.clear()
    start = _blocks()
    steps(1)
    graph = _blocks() - start
    steps(8)
    runner.programs.clear()
    assert graph > 5_000 and _blocks() - start < graph // 4  # it was more than two whole graphs


def test_only_what_was_traced_is_taken_apart() -> None:
    """A lazy array made outside the step and read by it lives on: somebody else may still compute it."""

    outside, unused = mx.split(mx.arange(8) * 3, 2)
    step = compile_state.compile_step(lambda x: [mx.split(x + 1, 2)[0] * outside])
    lazy = step(mx.arange(8))[0]
    del step
    gc.collect()
    assert lazy.tolist() == [0, 6, 18, 36]
    assert outside.tolist() == [0, 3, 6, 9] and unused.tolist() == [12, 15, 18, 21]
