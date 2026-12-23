"""Token-prefix comparison shared by the session bank, the engine session, the cold tier and the server.

Standard library only: ``mtplx.cache_bank`` must stay importable without
mlx, and it compares prefixes too.
"""

from __future__ import annotations

from array import array
from collections.abc import Sequence

try:
    import numpy as _np
except ImportError:  # pragma: no cover - stdlib-only environments
    _np = None

# Fallback chunk size for mixed/custom sequence types.
_PREFIX_COMPARE_CHUNK = 512


def _common_array_run_len(
    left: array, left_start: int, right: array, right_start: int, limit: int
) -> int:
    """Fast byte/SIMD comparison for two same-typecode ``array`` sequences."""
    if limit <= 0 or left[left_start] != right[right_start]:
        return 0
    itemsize = left.itemsize
    if _np is not None:
        dt = _np.dtype(left.typecode)
        a = _np.frombuffer(left, dtype=dt, count=limit, offset=left_start * itemsize)
        b = _np.frombuffer(right, dtype=dt, count=limit, offset=right_start * itemsize)
        diff = _np.not_equal(a, b)
        if not diff.any():
            return limit
        return int(_np.argmax(diff))
    # Pure-stdlib fallback: C-level bytes memcmp + binary search (avoiding
    # CPython's element-wise memoryview.__eq__).
    lb = left.tobytes()
    rb = right.tobytes()
    l_base = left_start * itemsize
    r_base = right_start * itemsize
    probe = min(64, limit)
    if lb[l_base : l_base + probe * itemsize] != rb[r_base : r_base + probe * itemsize]:
        lo, hi = 1, probe - 1
    elif probe == limit:
        return limit
    elif (
        lb[l_base + probe * itemsize : l_base + limit * itemsize]
        == rb[r_base + probe * itemsize : r_base + limit * itemsize]
    ):
        return limit
    else:
        lo, hi = probe, limit - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        a = lo * itemsize
        b = (mid + 1) * itemsize
        if lb[l_base + a : l_base + b] == rb[r_base + a : r_base + b]:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _common_same_seq_run_len(
    left: list[int] | tuple[int, ...],
    left_start: int,
    right: list[int] | tuple[int, ...],
    right_start: int,
    limit: int,
) -> int:
    """Fast C-level equality + binary search when both inputs are ``list`` or both ``tuple``."""
    if limit <= 0 or left[left_start] != right[right_start]:
        return 0
    probe = min(64, limit)
    if left[left_start : left_start + probe] != right[right_start : right_start + probe]:
        for idx in range(1, probe):
            if left[left_start + idx] != right[right_start + idx]:
                return idx
        return probe
    if probe == limit:
        return limit
    if left[left_start + probe : left_start + limit] == right[right_start + probe : right_start + limit]:
        return limit
    lo, hi = probe, limit - 1
    while hi - lo > 32:
        mid = (lo + hi) >> 1
        if left[left_start + lo : left_start + mid + 1] == right[right_start + lo : right_start + mid + 1]:
            lo = mid + 1
        else:
            hi = mid
    for idx in range(lo, hi + 1):
        if left[left_start + idx] != right[right_start + idx]:
            return idx
    return hi + 1


def common_prefix_len(left: Sequence[int], right: Sequence[int]) -> int:
    """Number of leading tokens ``left`` and ``right`` have in common.

    Accepts arrays, lists, tuples, and mixed sequences. Uses zero-copy
    ``memoryview`` byte comparison + binary search for matching ``array``
    inputs and avoids redundant tuple slicing on long shared prefixes.
    """
    return common_run_len(left, 0, right, 0)


def common_run_len(
    left: Sequence[int], left_start: int, right: Sequence[int], right_start: int
) -> int:
    """Number of equal tokens ``left`` and ``right`` hold from those offsets
    on: ``common_prefix_len(left[left_start:], right[right_start:])`` without
    copying either remainder."""
    limit = max(0, min(len(left) - left_start, len(right) - right_start))
    if limit <= 0:
        return 0
    if isinstance(left, array) and isinstance(right, array) and left.typecode == right.typecode:
        return _common_array_run_len(left, left_start, right, right_start, limit)
    if type(left) is type(right) and isinstance(left, (list, tuple)):
        return _common_same_seq_run_len(left, left_start, right, right_start, limit)
    if left[left_start] != right[right_start]:
        return 0
    if limit >= 64 and (isinstance(left, array) or isinstance(right, array)):
        # Probe the first 64 tokens before converting the other side once to a matching array.
        probe = min(64, limit)
        for idx in range(1, probe):
            if left[left_start + idx] != right[right_start + idx]:
                return idx
        if probe == limit:
            return limit
        if isinstance(left, array):
            try:
                other = array(left.typecode, right[right_start + probe : right_start + limit])
            except (OverflowError, TypeError):
                other = None
            if other is not None:
                return probe + _common_array_run_len(left, left_start + probe, other, 0, limit - probe)
        elif isinstance(right, array):
            try:
                other = array(right.typecode, left[left_start + probe : left_start + limit])
            except (OverflowError, TypeError):
                other = None
            if other is not None:
                return probe + _common_array_run_len(other, 0, right, right_start + probe, limit - probe)
    for offset in range(0, limit, _PREFIX_COMPARE_CHUNK):
        stop = min(offset + _PREFIX_COMPARE_CHUNK, limit)
        if tuple(left[left_start + offset : left_start + stop]) == tuple(
            right[right_start + offset : right_start + stop]
        ):
            continue
        for index in range(offset, stop):
            if left[left_start + index] != right[right_start + index]:
                return index
    return limit
