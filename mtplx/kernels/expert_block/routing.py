"""A measuring switch: which experts each verify row used, layer by layer.

Whether rows of one verify window share experts decides whether a kernel that
reads a shared expert once can pay.  With ``MTPLX_EXPERT_BLOCK_ROUTING`` set to
a folder, every eager forward of a bound block appends the ids its rows chose
to ``routing-<pid>.jsonl`` there, one line a block call: ``{"layer": i,
"ids": [[k ids of row 0], ...]}``.  A verify forward is one run of lines with
rising layer numbers.

It reads the ids on the host, one wait a layer, so it is for a measuring run
with the compiled verify off (a traced forward has no values to read and is
left alone).  Unset, nothing here runs.
"""

from __future__ import annotations

import atexit
import json
import os
from typing import Any, Optional

import mlx.core as mx

ENV = "MTPLX_EXPERT_BLOCK_ROUTING"

_FILE: Optional[Any] = None


def folder() -> Optional[str]:
    return (os.environ.get(ENV) or "").strip() or None


def record(layer: int, expert_ids: mx.array) -> None:
    """Append one block call's ids (``[rows, k]``, evaluated here)."""

    global _FILE
    if _FILE is None:
        target = folder()
        if target is None:
            return
        os.makedirs(target, exist_ok=True)
        _FILE = open(os.path.join(target, f"routing-{os.getpid()}.jsonl"), "a", buffering=1 << 16)
        atexit.register(_FILE.close)
    _FILE.write(json.dumps({"layer": int(layer), "ids": expert_ids.tolist()}) + "\n")


def sharing(lines) -> dict[str, Any]:
    """How much the rows of each verify window share, from recorded lines.

    For every row after a window's first, the share of its experts that an
    earlier row of the same window already uses in that layer (what a
    read-once kernel would not read again), by row position and overall, and
    the same against the row just before it.
    """

    by_width: dict[int, dict[str, Any]] = {}
    for line in lines:
        entry = json.loads(line) if isinstance(line, str) else line
        ids = entry["ids"]
        rows, k = len(ids), len(ids[0])
        if rows < 2:
            continue
        bucket = by_width.setdefault(rows, {"calls": 0, "earlier": [0] * rows, "previous": [0] * rows, "k": k})
        bucket["calls"] += 1
        seen: set[int] = set(ids[0])
        for at in range(1, rows):
            mine = set(ids[at])
            bucket["earlier"][at] += len(mine & seen)
            bucket["previous"][at] += len(mine & set(ids[at - 1]))
            seen |= mine
    out: dict[str, Any] = {}
    for rows, bucket in sorted(by_width.items()):
        calls, k = bucket["calls"], bucket["k"]
        later = (rows - 1) * calls * k
        out[str(rows)] = {
            "block_calls": calls,
            "share_already_read_by_row": [round(count / (calls * k), 4) for count in bucket["earlier"][1:]],
            "share_already_read": round(sum(bucket["earlier"][1:]) / later, 4),
            "share_with_previous_row": round(sum(bucket["previous"][1:]) / later, 4),
        }
    return out


__all__ = ["ENV", "folder", "record", "sharing"]
