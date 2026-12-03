"""How many distinct experts a 4-row verify forward reads (a measuring switch, off by default).

    MTPLX_QWEN4_EXPERT_COUNT=/path/to/file.jsonl   (set before the model loads)
    python -m mtplx.kernels.expert_count /path/to/file.jsonl

Each expert block of a 4-row verify forward routes its four rows to ten
experts each, 40 reads of expert weights.  Rows that pick the same expert
read the same weights, and how often that happens on real text decides what
sharing those reads can save.  With the switch set, the forward hands its
routing (the expert ids of all 48 blocks, ``[48, 4, 10]``) out as one more
capture of the compiled verify step, and the host writes one line per forward:
distinct experts per block (out of 40) and, per pair of rows, how many experts
they share (out of 10).

It works on the compiled fixed route (the ids are an output of the compiled
step, so nothing is evaluated inside a trace) and on an eager 4-row forward.
It changes no arithmetic.  It does add an output to the verify step and a host
read per round, so it is for a counting run, not a speed row.
"""

from __future__ import annotations

import contextvars
import json
import os
import sys
import time
from typing import Any, Optional

ENV = "MTPLX_QWEN4_EXPERT_COUNT"
CAPTURE_NAME = "expert_ids"
_SENTINEL = 0xFFFFFFFF

_collector: contextvars.ContextVar[Optional[list]] = contextvars.ContextVar(
    "mtplx_expert_count_collector", default=None
)
_state: dict[str, Any] = {"path": None, "read": False, "layer": None, "last": None, "forwards": 0}


def path() -> Optional[str]:
    """The file the switch names, or None (read once)."""

    if not _state["read"]:
        raw = (os.environ.get(ENV) or "").strip()
        _state["path"] = raw or None
        _state["read"] = True
    return _state["path"]


def enabled() -> bool:
    return path() is not None


def reset_for_tests() -> None:
    _state.update(path=None, read=False, layer=None, last=None, forwards=0)


def set_capture_layer(index: int) -> None:
    """The layer whose capture carries the ids (install time)."""

    _state["layer"] = int(index)


def capture_layer() -> Optional[int]:
    return _state["layer"] if enabled() else None


# ------------------------------------------------------------ in the forward


def begin():
    """Start collecting the blocks' expert ids of one forward; a token for ``end``."""

    if not enabled():
        return None
    return _collector.set([])


def collect(expert_ids) -> None:
    """One block's ``[4, 10]`` expert ids, as routed (lazy; nothing is evaluated)."""

    bucket = _collector.get()
    if bucket is not None:
        bucket.append(expert_ids)


def end(token, blocks: int):
    """Stop collecting.  ``[blocks, 4, 10]`` uint32, or a sentinel array when the
    forward did not take the 4-row expert lane in every block."""

    import mlx.core as mx

    if token is None:
        return None
    bucket = _collector.get() or []
    _collector.reset(token)
    if len(bucket) != blocks:
        return mx.full((blocks, 4, 10), _SENTINEL, dtype=mx.uint32)
    return mx.stack([ids.reshape(4, 10).astype(mx.uint32) for ids in bucket])


# -------------------------------------------------------------- on the host


def _line(ids) -> dict[str, Any]:
    import numpy as np

    ids = np.asarray(ids).reshape(-1, 4, 10)
    distinct = [int(len(set(block.reshape(-1).tolist()))) for block in ids]
    pairs = {}
    for a in range(4):
        for b in range(a + 1, 4):
            shared = [len(set(block[a].tolist()) & set(block[b].tolist())) for block in ids]
            pairs[f"{a}-{b}"] = round(float(np.mean(shared)), 3)
    return {
        "blocks": int(ids.shape[0]),
        "distinct_mean": round(float(np.mean(distinct)), 3),
        "distinct_min": int(min(distinct)),
        "distinct_max": int(max(distinct)),
        "distinct_by_block": distinct,
        "shared_by_row_pair_mean": pairs,
    }


def harvest(ids) -> bool:
    """Write the line of one forward's ids.  False when there was nothing new to write."""

    import mlx.core as mx
    import numpy as np

    target = path()
    if target is None or ids is None or ids is _state["last"]:
        return False
    _state["last"] = ids
    mx.eval(ids)
    host = np.asarray(ids)
    if host.size == 0 or int(host.reshape(-1)[0]) == _SENTINEL:
        return False
    _state["forwards"] += 1
    row = {"forward": _state["forwards"], "time": round(time.time(), 3), **_line(host)}
    with open(target, "a") as handle:
        handle.write(json.dumps(row) + "\n")
    return True


def harvest_entry(entry) -> bool:
    """The ids a compiled verify step left on the capture layer's cache entry."""

    extra = getattr(entry, "_mtplx_verify_ple", None)
    if not extra or len(extra) != 1:
        return False
    return harvest(extra[0])


def harvest_cache(cache) -> bool:
    layer = capture_layer()
    if layer is None or cache is None or layer >= len(cache) or cache[layer] is None:
        return False
    return harvest_entry(cache[layer])


# ------------------------------------------------------------------ summary


def summarize(file_path: str) -> dict[str, Any]:
    rows = [json.loads(line) for line in open(file_path) if line.strip()]
    if not rows:
        return {"forwards": 0}
    blocks = rows[0]["blocks"]
    all_distinct = [value for row in rows for value in row["distinct_by_block"]]
    histogram: dict[int, int] = {}
    for value in all_distinct:
        histogram[value] = histogram.get(value, 0) + 1
    by_block = [
        round(sum(row["distinct_by_block"][index] for row in rows) / len(rows), 2) for index in range(blocks)
    ]
    pairs = {
        key: round(sum(row["shared_by_row_pair_mean"][key] for row in rows) / len(rows), 3)
        for key in rows[0]["shared_by_row_pair_mean"]
    }
    mean = sum(all_distinct) / len(all_distinct)
    return {
        "forwards": len(rows),
        "blocks_per_forward": blocks,
        "distinct_experts_of_40_mean": round(mean, 3),
        "expert_reads_saved_if_each_distinct_expert_is_read_once": f"{100 * (1 - mean / 40):.1f}%",
        "distinct_min": min(all_distinct),
        "distinct_max": max(all_distinct),
        "distinct_histogram": {str(key): histogram[key] for key in sorted(histogram)},
        "distinct_mean_by_block": by_block,
        "experts_shared_by_row_pair_of_10_mean": pairs,
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m mtplx.kernels.expert_count FILE.jsonl")
    print(json.dumps(summarize(sys.argv[1]), indent=1))
