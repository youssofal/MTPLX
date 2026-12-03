"""Trim independent full-attention offsets together after a dense verify rejects."""

from functools import lru_cache

import mlx.core as mx

from . import launch_cuts
from .expert_block.products import same

CUT = "dense_kv_trim"
# Two buffer arguments per offset plus the trim count fit the Metal argument table.
_PER_LAUNCH = 14
_checked = {}


@lru_cache(maxsize=_PER_LAUNCH)
def _kernel(count):
    inputs = [f"offset{i}" for i in range(count)]
    outputs = [f"kept{i}" for i in range(count)]
    source = "\n".join(
        f"{out}[0] = max(0, as_type<int>(as_type<uint>({old}) - uint(trim)));"
        for old, out in zip(inputs, outputs)
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_dense_kv_trim_{count}", input_names=[*inputs, "trim"],
        output_names=outputs, source=source,
    )


def _launch(offsets, trim):
    return _kernel(len(offsets))(
        inputs=[*(o.reshape(()) if o.ndim else o for o in offsets), trim],
        output_shapes=[o.shape for o in offsets],
        output_dtypes=[mx.int32] * len(offsets), grid=(1, 1, 1), threadgroup=(1, 1, 1),
    )


def _matches(offsets, trim, kept):
    stock = [mx.maximum(o - trim, mx.array(0, dtype=o.dtype)) for o in offsets]
    mx.eval(kept, stock)
    return all(same(a, b) for a, b in zip(stock, kept))


def _probe():
    offsets = [mx.array(i, dtype=mx.int32) for i in (-2**31, 0, 1, 2, 20, 2**31-1)]
    return None if _matches(offsets, 2, _launch(offsets, 2)) else "offset bits differ"


launch_cuts.register(CUT, "A", "trim each full-attention offset in a shared launch", _probe)


def trimmed_offsets(cache, captures, trim):
    """Return fresh scalar buffers. Entries with saved rollback rows use their own trim."""
    from mtplx.graphbank import TensorOffsetKVCache

    if not launch_cuts.requested(CUT):
        return {}
    entries = []
    for index, entry in enumerate(cache):
        if index in captures or type(entry) is not TensorOffsetKVCache:
            continue
        if any(part is not None for part in entry.rollback_state):
            launch_cuts.declined(CUT, "saved rollback rows")
            continue
        offset = entry.cache[2]
        if not isinstance(offset, mx.array) or offset.dtype != mx.int32 or offset.size != 1:
            launch_cuts.declined(CUT, "offset is not one int32")
            continue
        entries.append((index, offset))
    if not entries or not launch_cuts.serves(CUT):
        return {}
    result = {}
    for start in range(0, len(entries), _PER_LAUNCH):
        indices, offsets = zip(*entries[start:start + _PER_LAUNCH])
        key = tuple(o.shape for o in offsets)
        verdict = _checked.get(key)
        if verdict is None:
            try:
                kept = _launch(offsets, trim)
                verdict = "" if _matches(offsets, trim, kept) else "first-use offset bits differ"
            except (RuntimeError, ValueError) as exc:
                verdict = f"first-use offset check: {type(exc).__name__}: {exc}"
            _checked[key] = verdict
        elif not verdict:
            kept = _launch(offsets, trim)
        if verdict:
            launch_cuts.declined(CUT, verdict)
            continue
        launch_cuts.engaged(CUT)
        result.update(zip(indices, kept))
    return result
