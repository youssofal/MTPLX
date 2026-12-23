# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""The few numbers a kernel launch reads beside its arrays."""

from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=1024)
def launch_params(*words: float, dtype: mx.Dtype = mx.uint32) -> mx.array:
    """``words`` as an array, the same one every time for the same words.

    MLX may place a new one in a longer buffer something else just gave back. The
    engine compares whole buffers between two recordings of a step, so the bytes
    left behind the words looked like a change, and the step was refused for good.
    """
    return mx.array(words, dtype=dtype)
