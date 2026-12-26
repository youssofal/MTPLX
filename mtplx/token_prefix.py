"""Token-prefix comparison shared by the session bank, the engine session, the cold tier and the server.

Standard library only: ``mtplx.cache_bank`` must stay importable without
mlx, and it compares prefixes too.
"""

from __future__ import annotations

from array import array
from collections.abc import Sequence

from .token_ids import TokenTuple, kept_token_array, token_array

try:
    import numpy as _np
except ImportError:  # pragma: no cover - stdlib-only environments
    _np = None

# Fallback chunk size for mixed/custom sequence types.
_PREFIX_COMPARE_CHUNK = 512
# Two slices of this many tokens stay in the processor's first cache.
_SAME_SEQ_PIECE = 2048


def _common_array_run_len(
    left: array, left_start: int, right: array, right_start: int, limit: int
) -> int:
    """Fast byte/SIMD comparison for two same-typecode ``array`` sequences."""
    if limit <= 0 or left[left_start] != right[right_start]:
        return 0
    itemsize = left.itemsize
    if _np is not None:
        dt = _np.dtype(left.typecode)
        # A walk through a chat asks for hundreds of short runs: a piece first, then all of the rest. A search
        # compares from the first word on, mostly with a chat that begins alike: all of it at once.
        for count in (min(_SAME_SEQ_PIECE, limit), limit) if left_start else (limit,):
            a = _np.frombuffer(left, dtype=dt, count=count, offset=left_start * itemsize)
            b = _np.frombuffer(right, dtype=dt, count=count, offset=right_start * itemsize)
            diff = _np.not_equal(a, b)
            if diff.any():
                return int(_np.argmax(diff))
        return limit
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
    """Piece by piece in C, so a difference near the start ends it and no long copy is made."""
    lo, hi = 0, min(64, limit)
    while left[left_start + lo : left_start + hi] == right[right_start + lo : right_start + hi]:
        if hi >= limit:
            return limit
        lo, hi = hi, min(hi + _SAME_SEQ_PIECE, limit)
    while hi - lo > 1:  # the first difference is in [lo, hi)
        mid = (lo + hi) >> 1
        if left[left_start + lo : left_start + mid] == right[right_start + lo : right_start + mid]:
            lo = mid
        else:
            hi = mid
    return lo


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
    if type(left) is type(right) is TokenTuple and (
        kept_token_array(left) is not None or kept_token_array(right) is not None
    ):
        # A turn's prompt against a stored conversation: the prompt's array is
        # made here at the latest, and read by every step after this one.
        return _common_array_run_len(
            token_array(left), left_start, token_array(right), right_start, limit
        )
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
