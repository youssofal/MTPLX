"""Project a short panel with one weight read and the same reduction for each input row."""

from functools import lru_cache
import mlx.core as mx
from mtplx.metal_files import metal_beside
from . import launch_limits

from .precision import AffineWeight

_METAL = metal_beside(__file__)


# Four consecutive values of a weight or state row as floats, from one load (8 bytes for a 16-bit
# array, 16 for float32). The same floats one-element loads give: a 16-bit value widens exactly.
_LOAD4 = _METAL["_LOAD4"]


@lru_cache(maxsize=1)
def _panel_kernel():
    # A lane's four consecutive columns come from one load per row (its weight row and every state
    # row); the multiply-adds keep their order: column by column, each row's sum in turn.
    return launch_limits.kernel(
        name="mtplx_inkling_row_projection",
        input_names=["states", "weight"],
        output_names=["result"],
        header=_LOAD4,
        source=_METAL["_panel_kernel.source"],
    )


def panel_linear(x, weight):
    if isinstance(weight, AffineWeight):
        return weight.product(x)
    if (
        weight.ndim != 2
        or not x.ndim
        or not weight.size
        or x.shape[-1] != weight.shape[1]
    ):
        return x @ weight.T
    outputs, width = weight.shape
    rows = x.size // width
    if (
        not 1 <= rows <= 8
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or x.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or weight.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        return x @ weight.T
    # Choose how a dot product is split using just the matrix dimensions. Adding a
    # speculative token changes how many sums each thread holds, never their order.
    lanes = 4 if width <= 64 else 32
    parts = 8 if width > 64 and width >= 16 * outputs else 1
    dtype = x.dtype if x.dtype == weight.dtype else mx.float32
    return _panel_kernel()(
        inputs=[x, weight],
        template=[
            ("ROWS", rows),
            ("WIDTH", width),
            ("OUTPUTS", outputs),
            ("LANES", lanes),
            ("PARTS", parts),
            ("OUT", dtype),
        ],
        grid=(outputs * lanes * parts, 1, 1),
        threadgroup=(lanes * parts if parts > 1 else 128, 1, 1),
        output_shapes=[(*x.shape[:-1], outputs)],
        output_dtypes=[dtype],
    )[0]


def stock_messages(queries, states, scale):
    weights = mx.softmax((queries @ states.swapaxes(-1, -2)) * scale, axis=-1)
    return weights @ states


def serial_messages(queries, states, scale):
    """Retain the single-token reduction inside a batched target verification."""
    return mx.concatenate(
        [stock_messages(queries, states[:, row : row + 1], scale) for row in range(states.shape[1])],
        axis=1,
    )
