"""A native CPU write must run after lazy bank growth, rows and commit bounds."""

import mlx.core as mx
import numpy as np
import pytest

from tests.test_inkling_dispatch_collapse_cpu import _load_native_module


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_pair_waits_for_growing_bank_and_lazy_panel(dtype):
    native = _load_native_module()
    if native is None:
        pytest.skip("requires a staged native engine")
    with mx.stream(mx.cpu):
        rng = np.random.default_rng(713)
        old = rng.integers(65536, size=(2, 2, 512, 64), dtype=np.uint16)
        panel = rng.integers(65536, size=(2, 8, 2, 64), dtype=np.uint16)
        history = mx.array(old).view(dtype)
        mx.eval(history)

        # End the prefix one row past the old capacity. No evaluation between
        # growing the banks, producing the strided panel and committing its rows.
        pad = mx.zeros_like(history)
        keys = mx.concatenate([history, pad], axis=2)
        values = mx.concatenate([pad, history], axis=2)
        rows = mx.array(panel).view(dtype).transpose(0, 2, 1, 3)
        n = mx.array([1], mx.uint32) + 1
        keys, values = native.commit_kv_pair(
            keys, values, rows, rows[:, :, ::-1], mx.array([511], mx.uint32), n, n, False
        )
        mx.eval(values, keys)
        for out, expected, patch in (
            (keys, np.concatenate([old, np.zeros_like(old)], axis=2), panel),
            (values, np.concatenate([np.zeros_like(old), old], axis=2), panel[:, ::-1]),
        ):
            expected[:, :, 511:513] = patch[:, :2].transpose(0, 2, 1, 3)
            np.testing.assert_array_equal(np.asarray(out.view(mx.uint16)), expected)
