"""How does a prefill chunk's router spread its rows over the experts?

A diagnostic, not a lever.  The routed experts' two products are tiled per
expert: what a tile height costs (weight tiles dequantized per row, row groups
left empty) depends on how many rows each expert of a chunk holds, and only a
real pack on a real prompt can say.  A random router uses every expert about
equally; a trained one does not.

Off by default.  ``MTPLX_QWEN4_PREFILL_MOE_ROUTE_STATS=<file>`` appends one
JSON line per routed-experts call of a prefill forward, for the first
``MTPLX_QWEN4_PREFILL_MOE_ROUTE_STATS_CALLS`` calls (default 480: ten chunks
of 48 layers): the rows each expert holds (``counts``, one integer per
expert), the experts in use, and for tile heights of 64, 96 and 128 rows the
tiles and the 16-row fragments a per-expert tiling would run against the rows
it serves.  Each recorded call evaluates the routing and brings it to the
host, so a run with this on is not a speed measurement.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

_ENV = "MTPLX_QWEN4_PREFILL_MOE_ROUTE_STATS"
_ENV_CALLS = "MTPLX_QWEN4_PREFILL_MOE_ROUTE_STATS_CALLS"
TILE_ROWS = (64, 96, 128)
_STATE = {"calls": 0}


def path() -> str:
    """The file the statistics go to; empty when the diagnostic is off."""

    return (os.environ.get(_ENV) or "").strip()


def _max_calls() -> int:
    raw = (os.environ.get(_ENV_CALLS) or "").strip()
    try:
        return max(1, int(raw)) if raw else 480
    except ValueError:
        return 480


def spread(counts: np.ndarray) -> dict[str, Any]:
    """What one call's rows per expert mean for a per-expert tiling."""

    counts = np.asarray(counts).astype(np.int64, copy=False)
    routed = int(counts.sum())
    used = counts[counts > 0]
    out: dict[str, Any] = {
        "routed_rows": routed,
        "experts": int(counts.size),
        "experts_used": int(used.size),
    }
    if not used.size:
        return out
    ordered = np.sort(used)[::-1]
    out.update(
        rows_per_used_expert_mean=round(float(used.mean()), 1),
        rows_per_used_expert_median=int(np.median(used)),
        rows_per_used_expert_max=int(used.max()),
        share_of_rows_in_top_16=round(float(ordered[:16].sum()) / routed, 4),
        share_of_rows_in_top_64=round(float(ordered[:64].sum()) / routed, 4),
        experts_under_16_rows=int((used < 16).sum()),
        tiles={},
    )
    live_fragments = int(((used + 15) // 16).sum())
    out["rows_in_live_16_row_fragments_over_rows"] = round(live_fragments * 16 / routed, 4)
    for height in TILE_ROWS:
        tiles = int(((used + height - 1) // height).sum())
        out["tiles"][str(height)] = {
            "tiles": tiles,
            # 1.0: every weight tile that is dequantized serves a full tile of rows
            "tile_rows_over_rows": round(tiles * height / routed, 4),
        }
    return out


def note(sorted_experts, experts: int, tokens: int) -> None:
    """Record one routed-experts call: ``sorted_experts`` is the expert of every routed row."""

    target = path()
    if not target or _STATE["calls"] >= _max_calls():
        return
    _STATE["calls"] += 1
    import mlx.core as mx

    try:
        mx.eval(sorted_experts)
        counts = np.bincount(np.array(sorted_experts).reshape(-1).astype(np.int64), minlength=int(experts))
        row = spread(counts)
        row["counts"] = [int(c) for c in counts]
    except Exception as exc:
        # Routing that cannot be evaluated here (a forward being traced for
        # compilation) is said in the file, never raised into the forward.
        row = {"skipped": f"{type(exc).__name__}: {exc}"[:200]}
    row.update(call=_STATE["calls"], tokens=int(tokens))
    try:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    except OSError:
        pass
