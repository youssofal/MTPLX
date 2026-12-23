"""The counter sampler must give the same tokens no matter when its threads run.

Its softmax and min-p kernels reduce twice in one shared scratch array: first to the row's maximum,
which every thread reads from slot 0, then to a sum, which thread 0 begins in that same slot. Without
a barrier between the two, a group of 32 threads that runs late takes thread 0's partial sum for the
maximum, and its tokens get hundreds of times their probability. A busy GPU drew one wrong token that
way, once, with the right random number. These tests hold threads up on purpose, so a missing barrier
fails every time and on an idle GPU.
"""

from __future__ import annotations

import re
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mtplx import fast_sampling as fs
from mtplx.sampling import SamplerConfig

KERNELS = ("_v3_row_softmax_kernel", "_v3_row_min_p_renorm_kernel")
BARRIER = re.compile(r"\n *// Slot 0 takes a sum next.*\n *threadgroup_barrier\(mem_flags::mem_threadgroup\);")
READ = re.compile(r"const float [rp]max = s_buf\[0\];")
WAIT = """if (LATE) {
            for (uint k = 0u; k < 4000u; ++k) atomic_fetch_add_explicit(&s_wait, k ^ tid, memory_order_relaxed);
        }
        """


def _kernel(factory: str, *, barrier: bool = True, late: str | None = None) -> Any:
    """The shipped kernel; ``late`` is the Metal condition for the threads to hold up before they read slot 0."""
    text: dict[str, Any] = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mx.fast, "metal_kernel", lambda **made: text.update(made))
        getattr(fs, factory).__wrapped__()
    if not barrier:
        text["source"], removed = BARRIER.subn("", text["source"])
        assert removed == 1, "the barrier this test takes out has moved"
        text["name"] += "_no_barrier"
    if late is not None:
        text["source"], held = READ.subn(lambda read: WAIT.replace("LATE", late) + read.group(), text["source"])
        assert held == 1
        text["source"] = "threadgroup atomic_uint s_wait;\n" + text["source"]
        text["name"] += "_late"
    return mx.fast.metal_kernel(**text)


def _with(factory: str, kernel: Any, call: Any) -> Any:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fs, factory, lambda: kernel)
        return call()


def rows_wrong_when_late(factory: str, *, barrier: bool) -> int:
    """Of 64 rows, how many come out wrong when every group but the first runs late."""
    logits = np.random.default_rng(3).normal(size=(64, 193)).astype(np.float32) * 2.0
    right = np.exp((logits - logits.max(-1, keepdims=True)).astype(np.float64) / 0.9)
    right = np.where(right >= 0.05, right, 0.0)
    right /= right.sum(-1, keepdims=True)
    config = SamplerConfig(temperature=0.9, top_p=1.0, top_k=0, min_p=0.05)
    kernel = _kernel(factory, barrier=barrier, late="tid >= 32u")
    got = _with(factory, kernel, lambda: np.array(fs.shape_target_probs_gpu(mx.array(logits), config)[0]))
    return int((np.abs(got - right).max(-1) > 1e-5).sum())


def reported_draw(*, barrier: bool, late_group: int) -> int:
    """The draw that went wrong on 23 December 2026: 48 where this seed, position and draw give 3."""
    row = np.random.default_rng(2026).normal(size=(193,)).astype(np.float32) * 2.0
    row[[11, 73]] = 4.25
    allowed = np.arange(193) % 3 == 0
    allowed[[5, 11, 17, 73]] = True
    config = SamplerConfig(
        temperature=0.9, top_p=0.95, top_k=32, min_p=0.02, repetition_penalty=1.18,
        presence_penalty=0.35, frequency_penalty=0.25, logit_bias=((5, 1.25), (17, -2.0)),
    )
    kernel = _kernel(KERNELS[0], barrier=barrier, late=f"(tid >> 5u) == {late_group}u")
    return _with(KERNELS[0], kernel, lambda: int(fs.sample_from_logits_counter_gpu(
        mx.array(row[None]), config, seeds=7777777, positions=142, draws=3,
        grammar_bitmask=fs.pack_grammar_bitmask(allowed[None]), seen_token_ids=[[5, 11, 17, 73, 100]],
        completion_token_counts=[{5: 2, 11: 1, 73: 3}],
    ).item()))


@pytest.fixture(autouse=True)
def _needs_a_gpu():
    if not mx.metal.is_available() or not fs._on_metal_gpu():
        pytest.skip("needs a Metal GPU")


@pytest.mark.parametrize("factory", KERNELS)
def test_late_threads_still_read_the_maximum(factory: str):
    assert rows_wrong_when_late(factory, barrier=False) > 0, "nobody was late: this test proves nothing"
    assert rows_wrong_when_late(factory, barrier=True) == 0


def test_the_reported_wrong_token_came_from_one_late_group():
    assert reported_draw(barrier=False, late_group=3) == 48
    assert reported_draw(barrier=True, late_group=3) == 3
