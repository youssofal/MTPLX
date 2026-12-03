"""``MTPLX_QWEN4_PREFILL_ATTENTION_DUMP=<directory>``: a measuring instrument.

Writes the inputs of three sparse prefill attention calls of ONE forward, the
first whose history is at least 12,288 tokens: the last 512 query rows, every
key and value the forward can see, the blocks the indexer selected for those
rows and the indexer's own inputs.  With them the two prefill attention lanes
(the dense one in the cache dtype, the block-sparse kernels) and the block
selection can each be compared with a float64 definition offline, on a real
model's activations instead of random tensors
(``outputs/.../agents/n3-prefill/bench/real_activation_lanes.py`` reads the
files).

Values are stored as float32, which holds every bfloat16 and float16 value
exactly; the file names the original dtypes.  About 85 MB a call.

A diagnostic only.  It evaluates the arrays it writes in the middle of a
forward, so it is never read unless the switch is set and it must not be set
on a serving process.
"""

from __future__ import annotations

import os

import mlx.core as mx

ENV = "MTPLX_QWEN4_PREFILL_ATTENTION_DUMP"

#: The first forward whose first row has at least this much history is written.
MIN_HISTORY = 12288
#: Which of that forward's sparse attention calls (its attention layers, in
#: order) are written.
CALLS = (0, 5, 11)
#: Query rows written: the forward's last ones, consecutive.
ROWS = 512

_STATE: dict = {"position": None, "calls": 0, "written": 0, "indexer": None}


def armed() -> bool:
    return bool((os.environ.get(ENV) or "").strip())


def _position(value) -> int:
    return int(value.item()) if isinstance(value, mx.array) else int(value)


def note_indexer(q, pooled, *, pos_start, total_tokens) -> None:
    """Remember the indexer inputs of the attention call that follows."""

    if not armed():
        return
    _STATE["indexer"] = (q, pooled, _position(pos_start), _position(total_tokens))


def write(q, keys, values, block_ids, block_valid, *, pos_start, total_tokens, scale) -> str | None:
    """Write this sparse attention call's inputs if it is one of the chosen
    ones; the path written, or None."""

    if not armed():
        return None
    import numpy as np

    pos, total = _position(pos_start), _position(total_tokens)
    if pos < MIN_HISTORY:
        return None
    if _STATE["position"] is None:
        _STATE["position"] = pos
    if pos != _STATE["position"]:
        return None
    index = _STATE["calls"]
    _STATE["calls"] += 1
    if index not in CALLS:
        return None
    rows = int(q.shape[2])
    first = max(0, rows - ROWS)
    payload = {
        "q": q[:, :, first:].astype(mx.float32),
        "keys": keys[:, :, :total].astype(mx.float32),
        "values": values[:, :, :total].astype(mx.float32),
        "block_ids": block_ids[first:],
        "block_valid": block_valid[first:],
    }
    indexer = _STATE["indexer"]
    if indexer is not None and indexer[2] == pos and indexer[3] == total:
        payload["indexer_q"] = indexer[0][:, first:].astype(mx.float32)
        payload["indexer_pooled"] = indexer[1].astype(mx.float32)
    mx.eval(list(payload.values()))
    arrays = {name: np.array(value) for name, value in payload.items()}
    arrays.update(
        pos_start=np.int64(pos + first),
        forward_pos_start=np.int64(pos),
        forward_rows=np.int64(rows),
        total_tokens=np.int64(total),
        scale=np.float64(float(scale)),
        call=np.int64(index),
        q_dtype=np.str_(str(q.dtype)),
        kv_dtype=np.str_(str(keys.dtype)),
        indexer_q_dtype=np.str_("" if indexer is None else str(indexer[0].dtype)),
        indexer_pooled_dtype=np.str_("" if indexer is None else str(indexer[1].dtype)),
    )
    directory = os.path.expanduser((os.environ.get(ENV) or "").strip())
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"sparse-attention-pos{pos}-call{index:02d}.npz")
    np.savez(path, **arrays)
    _STATE["written"] += 1
    print(f"[qsa-prefill-dump] wrote {path}", flush=True)
    return path
