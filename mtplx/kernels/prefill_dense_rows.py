"""Dense prefill attention in query-row slices, so its score plane stays small.

Below the block-sparse crossover a wide prefill forward attends through a
boolean mask.  Where MLX has no fused kernel for that call (head dim 256 with
an array mask on MLX 0.32.2) it materializes the whole score plane, one bf16
value per head, query row and key: 24 heads x 4,096 rows x 16,384 keys is
3.2 GB per attention layer, and that plane sets the process peak of a long
cold prompt (the last dense chunk; the footprint falls by several GB the
moment the sparse lane takes over).

A query row's attention output depends on that row alone: its scores, its
softmax, its weighted sum of values.  So the same call can run a slice of
query rows at a time, each slice against the same keys and values with its
own rows of the mask, and the slices concatenated are the unsliced result.
Only the score plane changes: it is one slice tall.  Each slice is evaluated
before the next is built, because MLX hands a buffer back only when the
command buffer that used it has completed: slices that are merely ordered in
the graph are all alive together (measured, 4,096 rows x 8,192 keys: 1.74 GB
peak ordered, 0.52 GB evaluated one at a time, 1.71 GB for the single call).
Nothing here is a kernel: every slice is the call the caller would have made,
so whatever lane that is (MLX's fallback, the mask-in-GEMM spelling, a fused
kernel on a newer MLX) keeps its arithmetic.

That holds only while MLX serves the whole call and each slice with the same
implementation.  MLX picks its attention kernel from the call's shape: from
0.32.3 a head-dim-256 call with an array mask runs a fused tensor-unit kernel
above a query-row count and the fallback below it, so a short slice of a tall
forward would be another kernel with other rounding (measured: 1,500 rows in
512-row slices differ from the single call on MLX 0.32.4 and on main).  That
fused kernel has no score plane, so there is nothing to save there either.
The slices therefore engage only where one implementation serves every row
count: on the GPU for head dim 256 on an MLX before 0.32.3, and on the CPU
backend (which has one).  Everywhere else the single call runs.

On by itself where memory is short.  With ``MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE``
unset, a Mac with under 64 GiB free beside the model uses at most 1,024
rows. A positive switch sets the upper bound on any Mac, zero disables
slicing. The score and probability planes share a 1 GiB target down to
the minimum height. Only boolean masks of shape [1, 1, rows, keys] qualify.
The minimum plane size is MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE_MIN_MB
(default 256): small forwards keep the single call, and the caller offers it
prefill forwards only.  ``tests/prefill/test_prefill_dense_rows.py`` pins the
bits against the single call at the real geometry and the memory it saves.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Callable

import mlx.core as mx

_ENV = "MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE"
_ENV_MIN_MB = "MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE_MIN_MB"
#: Slices shorter than this are not worth their launches and their waits.
MIN_SLICE_ROWS = 64

#: The first MLX release whose head-dim-256 array-masked attention is a fused
#: kernel on tensor-unit GPUs (no score plane, and a row-count threshold).
_FUSED_MASKED_256_RELEASE = (0, 32, 3)

#: The slice height taken when the switch is unset and memory is short, and
#: what "short" means: bytes of RAM left beside what MLX holds.
AUTO_SLICE_ROWS = 1024
AUTO_SLICE_PAIR_BYTES = 1 << 30
AUTO_MEMORY_LEFT_BYTES = 64 << 30

_STATS: dict[str, int] = {"calls": 0, "slices": 0}
_ANNOUNCED: list[bool] = []


def mlx_before_fused_masked_256(version: str | None = None) -> bool:
    """Whether this MLX serves head-dim-256 array-masked attention with its
    one unfused fallback at every row count.  An unreadable version counts as
    not before: the single call is always right."""

    match = re.match(r"^\s*v?(\d+)\.(\d+)\.(\d+)", str(mx.__version__ if version is None else version))
    if match is None:
        return False
    return tuple(int(part) for part in match.groups()) < _FUSED_MASKED_256_RELEASE


def one_implementation(q: mx.array) -> bool:
    """Whether MLX serves this call and every slice of it the same way."""

    return _one_implementation(int(q.shape[-1]))


def _one_implementation(head_dim: int) -> bool:
    try:
        on_gpu = mx.default_device() == mx.gpu
    except Exception:
        return False
    if not on_gpu:
        return True
    return head_dim == 256 and mlx_before_fused_masked_256()


def stats() -> dict[str, int]:
    """How many dense prefill attention calls ran sliced, and in how many slices."""

    return dict(_STATS)


def ram_bytes() -> int:
    """This Mac's RAM.  MLX reports it for the GPU device only (the CPU
    device's report has no memory size), so on the CPU backend the system
    answers."""

    size = mx.device_info().get("memory_size")
    if size:
        return int(size)
    return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))


def memory_left() -> int:
    """Bytes of this Mac's RAM beside what MLX holds now (the model and its
    caches): what the unset switch decides by.  It only falls while a prompt
    is read, so a forward is never billed for slices it then does not take."""

    return ram_bytes() - int(mx.get_active_memory())


def slice_rows() -> int:
    """The slice height in query rows; 0 means the single call.  Unset: 1,024
    where memory is short, 0 elsewhere.  A number is that height on any Mac;
    0, or anything that is not a usable height, is off."""

    raw = (os.environ.get(_ENV) or "").strip()
    if not raw:
        return AUTO_SLICE_ROWS if memory_left() < AUTO_MEMORY_LEFT_BYTES else 0
    try:
        rows = int(raw)
    except ValueError:
        return 0
    return rows if rows >= MIN_SLICE_ROWS else 0


def _min_plane_bytes() -> int:
    raw = (os.environ.get(_ENV_MIN_MB) or "").strip()
    try:
        mib = int(raw) if raw else 256
    except ValueError:
        mib = 256
    return max(0, mib) * 1024 * 1024


def score_plane_bytes(heads: int, rows: int, keys: int, itemsize: int = 2) -> int:
    """Bytes of the score plane an unfused dense call materializes."""

    return int(heads) * int(rows) * int(keys) * int(itemsize)


def slice_height(heads: int, keys: int, itemsize: int = 2) -> int:
    """Cap the configured height by the padded score and probability buffers."""
    height = slice_rows()
    wide = (keys + 7) // 8 * 8
    pair_per_row = 2 * score_plane_bytes(heads, 1, wide, itemsize)
    if not height or pair_per_row <= 0:
        return height
    fit = AUTO_SLICE_PAIR_BYTES // pair_per_row
    return min(height, max(MIN_SLICE_ROWS, fit // 8 * 8))


def slice_bounds(rows: int, height: int) -> list[tuple[int, int]]:
    """Share a short tail with its neighbour without exceeding the cap."""
    bounds = [(i, min(i + height, rows)) for i in range(0, rows, height)]
    if len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] < MIN_SLICE_ROWS:
        start = bounds[-2][0]
        mid = (start + rows) // 2
        bounds[-2:] = [(start, mid), (mid, rows)]
    return bounds


def billed_rows(
    rows: int, *, heads: int = 0, keys: int = 0, head_dim: int = 256, planes: int = 1
) -> int:
    """Reserve both dense buffers, including for an unsliced short forward."""
    height = slice_height(heads, keys)
    if height <= 0 or rows <= height:
        return planes * rows
    if keys and (
        score_plane_bytes(heads, rows, keys) < _min_plane_bytes()
        or not _one_implementation(head_dim)
    ):
        return planes * rows
    tallest = max(stop - start for start, stop in slice_bounds(rows, height))
    # Stock SDPA also reserves a second slice for allocator lag.
    return min(rows * planes, 2 * tallest)


def applies(q: mx.array, k: mx.array, mask) -> bool:
    """Whether this dense attention call runs in query-row slices."""
    if not isinstance(mask, mx.array) or mask.dtype != mx.bool_:
        return False
    if q.ndim != 4 or k.ndim != 4:
        return False
    batch, heads, rows, _ = (int(d) for d in q.shape)
    keys = int(k.shape[2])
    height = slice_height(heads, keys, q.dtype.size)
    if batch != 1 or height <= 0 or rows <= height:
        return False
    if tuple(int(d) for d in mask.shape) != (1, 1, rows, keys):
        return False
    if score_plane_bytes(heads, rows, keys, q.dtype.size) < _min_plane_bytes():
        return False
    return one_implementation(q)


def sdpa(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    mask: mx.array,
    inner: Callable[..., mx.array],
) -> mx.array:
    """``inner(q, k, v, scale=scale, mask=mask)`` computed a slice of query
    rows at a time.  Callers check :func:`applies` first.

    ``inner`` is the attention call the site would have made.  Every slice is
    evaluated before the next one is built (see the module docstring), so this
    must not be called while a graph is being traced for ``mx.compile``.
    """

    height = slice_height(int(q.shape[1]), int(k.shape[2]), q.dtype.size)
    rows = int(q.shape[2])
    if height <= 0 or rows <= height:
        # Unset, the answer follows the memory MLX holds, which moves while a
        # forward runs: a call admitted a moment ago may find the slices off.
        return inner(q, k, v, scale=scale, mask=mask)
    outs: list[mx.array] = []
    for start, stop in slice_bounds(rows, height):
        out = inner(q[:, :, start:stop], k, v, scale=scale, mask=mask[:, :, start:stop])
        mx.eval(out)
        outs.append(out)
    _STATS["calls"] += 1
    _STATS["slices"] += len(outs)
    if not _ANNOUNCED:
        _ANNOUNCED.append(True)
        why = "its switch" if (os.environ.get(_ENV) or "").strip() else "memory left beside the model"
        print(
            f"[prefill-dense-rows] on: up to {height}-row slices at {k.shape[2]} keys "
            f"({why}, adaptive to key length)",
            file=sys.stderr,
            flush=True,
        )
    return mx.concatenate(outs, axis=2)
