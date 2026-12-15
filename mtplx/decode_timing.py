"""Token rates shared by generation, server telemetry and the terminal."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from math import isfinite
from typing import Any


def finite_number(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value):
        return float(value)
    return None


def decode_rate(
    tokens: int, elapsed_s: float, *, initial_tokens: int
) -> float | None:
    """Exclude tokens already available when the decode clock started."""
    if tokens <= 1 or tokens <= initial_tokens or elapsed_s <= 0 or not isfinite(elapsed_s):
        return None
    rate = (tokens - initial_tokens) / elapsed_s
    return rate if isfinite(rate) else None


def decode_timing(
    stats: Mapping[str, Any],
    *,
    initial_tokens: int,
    completion_tokens: int | None = None,
) -> tuple[float | None, float]:
    """Return decode tokens per second and the duration of the same interval."""
    if not isinstance(initial_tokens, int) or isinstance(initial_tokens, bool) or initial_tokens < 0:
        return None, 0.0
    tokens = int(stats.get("generated_tokens") or completion_tokens or 0)
    if "decode_elapsed_s" in stats:
        # A failed measurement cannot be recovered from request wall time.
        seconds = finite_number(stats["decode_elapsed_s"])
        if seconds is None or seconds <= 0:
            return None, 0.0
    else:
        # Older generators did not time decode separately.
        elapsed = finite_number(stats.get("elapsed_s")) or 0.0
        prefill = finite_number(stats.get("prompt_eval_time_s"))
        if prefill is None:
            forward = finite_number(stats.get("target_forward_time_s")) or 0.0
            verify = finite_number(stats.get("verify_time_s")) or 0.0
            repair = finite_number(stats.get("repair_time_s")) or 0.0
            prefill = max(0.0, forward - verify - repair)
        restore = max(
            finite_number(stats.get("cache_restore_time_s")) or 0.0,
            finite_number(stats.get("ssd_restore_s")) or 0.0,
        )
        seconds = max(0.0, elapsed - prefill - restore)
    return decode_rate(tokens, seconds, initial_tokens=initial_tokens), seconds


def initial_batch_size(times: Sequence[float]) -> int:
    """Each token in a producer batch has the same timestamp."""
    return bisect_right(times, times[0]) if times else 0


def token_span_rate(times: Sequence[float]) -> float | None:
    if len(times) < 2:
        return None
    return decode_rate(
        len(times), times[-1] - times[0], initial_tokens=initial_batch_size(times)
    )
