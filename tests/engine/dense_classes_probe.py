"""The dense lane's attention call at the Flash-Next head geometry, at many
bank capacities: which capacities give the same bits?

The call is the model's own (``qwen4_exp._verify_sdpa_parts``: 32 query heads
over 2 key heads of dimension 256, bfloat16, a boolean ``[1, 1, S, T]`` mask).
The live rows, the query and the visible set are the same at every capacity;
only the masked-out tail of the bank grows.

Imported by ``test_dense_capacity_classes.py`` for the GPU class of this Mac,
and run by it as a script under ``MLX_METAL_GPU_ARCH`` for the dispatch
classes of the other chips (prints one JSON object).
"""

from __future__ import annotations

import json
import sys

import mlx.core as mx
import numpy as np

HEADS, KV_HEADS, DIM = 32, 2, 256


def _bits(value: mx.array) -> bytes:
    return np.array(value.view(mx.uint16)).tobytes()


def attend(q: mx.array, k: mx.array, v: mx.array, visible: np.ndarray) -> bytes:
    """The bits of one dense attention call over a bank of ``k.shape[2]`` rows."""

    from mtplx.models.qwen4_exp import _verify_sdpa_parts

    rows, live = visible.shape
    mask = np.zeros((1, 1, rows, int(k.shape[2])), dtype=bool)
    mask[0, 0, :, :live] = visible
    parts = _verify_sdpa_parts(q, k, v, scale=DIM**-0.5, mask=mx.array(mask))
    out = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
    mx.eval(out)
    return _bits(out)


def case(live: int, rows: int, seed: int = 5):
    """A query window at the end of ``live`` rows, with a block selection's holes."""

    rng = np.random.default_rng([seed, live, rows])
    q = mx.array(rng.standard_normal((1, HEADS, rows, DIM)).astype(np.float32)).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((1, KV_HEADS, live, DIM)).astype(np.float32)).astype(mx.bfloat16)
    v = mx.array(rng.standard_normal((1, KV_HEADS, live, DIM)).astype(np.float32)).astype(mx.bfloat16)
    visible = np.zeros((rows, live), dtype=bool)
    for row in range(rows):
        visible[row, : live - rows + row + 1] = True
    visible[:, 40:80] = False
    visible[:, live // 2 : live // 2 + 4] = False
    return q, k, v, visible


def bank(leaf: mx.array, capacity: int) -> mx.array:
    live = int(leaf.shape[2])
    if capacity == live:
        return leaf
    pad = mx.zeros((1, KV_HEADS, capacity - live, DIM), dtype=leaf.dtype)
    return mx.concatenate([leaf, pad], axis=2)


def classes(live: int, rows: int, capacities: list[int]) -> list[list[int]]:
    """``capacities`` grouped by the bits the call returns."""

    q, k, v, visible = case(live, rows)
    groups: list[tuple[list[int], bytes]] = []
    for capacity in capacities:
        bits = attend(q, bank(k, capacity), bank(v, capacity), visible)
        for members, known in groups:
            if known == bits:
                members.append(capacity)
                break
        else:
            groups.append(([capacity], bits))
    return [members for members, _bits_ in groups]


def slice_equals_exact(live: int, rows: int, exact: int, extra: int = 1024) -> bool:
    """The parent's width read as a slice of a larger bank: the same bits?"""

    q, k, v, visible = case(live, rows)
    own = attend(q, bank(k, exact), bank(v, exact), visible)
    wide_k, wide_v = bank(k, exact + extra), bank(v, exact + extra)
    return attend(q, wide_k[:, :, :exact], wide_v[:, :, :exact], visible) == own


def survey(lives: list[int], widths: list[int], ladder: list[int]) -> dict:
    report: dict = {
        "architecture": mx.metal.device_info().get("architecture"),
        "mlx": mx.__version__,
        "classes": {},
        "slice_equals_exact": {},
    }
    for live in lives:
        capacities = sorted({live + 28, *[c for c in ladder if c >= live + 28]})
        for rows in widths:
            name = f"{live}/{rows}"
            report["classes"][name] = classes(live, rows, capacities)
            report["slice_equals_exact"][name] = slice_equals_exact(live, rows, live + 28)
    return report


if __name__ == "__main__":
    spec = json.loads(sys.argv[1])
    print(json.dumps(survey(spec["lives"], spec["widths"], spec["ladder"])))
