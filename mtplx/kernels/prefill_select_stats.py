"""How much do neighbouring query rows of a prefill chunk select the same blocks?

A diagnostic, not a lever.  The block-sparse prefill attention reads, for every
query row, the keys and values of that row's own 512 selected blocks.  Whether
a kernel that serves a group of neighbouring rows from the union of their
selections could be cheaper depends on one property of real prompts: how large
that union is.  512 blocks for a group means the rows agree completely; 512
times the group size means they share nothing.

Off by default.  ``MTPLX_QWEN4_PREFILL_SELECT_STATS=<file>`` appends one JSON
line per sparse prefill attention call, for the first
``MTPLX_QWEN4_PREFILL_SELECT_STATS_CALLS`` calls (default 48: four chunks of
twelve attention layers).  Each call evaluates the selection and brings it to
the host, so a run with this on is not a speed measurement.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

_ENV = "MTPLX_QWEN4_PREFILL_SELECT_STATS"
_ENV_CALLS = "MTPLX_QWEN4_PREFILL_SELECT_STATS_CALLS"
GROUPS = (2, 4, 8, 16, 32, 64)
_STATE = {"calls": 0}


def path() -> str:
    """The file the statistics go to; empty when the diagnostic is off."""

    return (os.environ.get(_ENV) or "").strip()


def _max_calls() -> int:
    raw = (os.environ.get(_ENV_CALLS) or "").strip()
    try:
        return max(1, int(raw)) if raw else 48
    except ValueError:
        return 48


def union_stats(block_ids: np.ndarray, block_valid: np.ndarray) -> dict[str, Any]:
    """Union sizes of the selected blocks over groups of neighbouring rows.

    ``block_ids`` and ``block_valid`` are ``[rows, blocks_per_row]``.  For each
    group size: the mean, median, 90th percentile and largest union, in blocks,
    over the full groups of the chunk; and the same mean as a multiple of one
    row's own valid selection (1.0: the rows agree; the group size: disjoint).
    """

    ids = np.asarray(block_ids).astype(np.int64, copy=False)
    valid = np.asarray(block_valid).astype(bool, copy=False)
    rows = int(ids.shape[0])
    per_row = valid.sum(axis=1)
    out: dict[str, Any] = {
        "rows": rows,
        "valid_per_row_mean": round(float(per_row.mean()), 2) if rows else 0.0,
        "groups": {},
    }
    if rows >= 2:
        shared = [
            np.intersect1d(ids[r][valid[r]], ids[r + 1][valid[r + 1]]).size
            for r in range(0, rows - 1, max(1, (rows - 1) // 256))
        ]
        out["adjacent_rows_shared_blocks_mean"] = round(float(np.mean(shared)), 2)
    for group in GROUPS:
        sizes = []
        for start in range(0, rows - group + 1, group):
            chunk_ids = ids[start : start + group]
            chunk_valid = valid[start : start + group]
            sizes.append(np.unique(chunk_ids[chunk_valid]).size)
        if not sizes:
            continue
        arr = np.asarray(sizes, dtype=np.float64)
        own = float(per_row.mean()) or 1.0
        out["groups"][str(group)] = {
            "union_mean": round(float(arr.mean()), 1),
            "union_median": round(float(np.median(arr)), 1),
            "union_p90": round(float(np.percentile(arr, 90)), 1),
            "union_max": int(arr.max()),
            "union_over_one_row": round(float(arr.mean()) / own, 3),
        }
    return out


def note(block_ids, block_valid, *, pos_start: int, total_tokens: int) -> None:
    """Record one sparse prefill attention call's selection statistics."""

    target = path()
    if not target or _STATE["calls"] >= _max_calls():
        return
    _STATE["calls"] += 1
    import mlx.core as mx

    try:
        mx.eval(block_ids, block_valid)
        row = union_stats(np.array(block_ids), np.array(block_valid))
    except Exception as exc:
        # A selection that cannot be evaluated here (a forward being traced
        # for compilation) is said in the file, never raised into the forward.
        row = {"skipped": f"{type(exc).__name__}: {exc}"[:200]}
    row.update(
        call=_STATE["calls"], pos_start=int(pos_start), total_tokens=int(total_tokens)
    )
    try:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    except OSError:
        pass
