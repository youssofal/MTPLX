"""First-use proof of the prefill indexer's faster block selectors.

Flash-Next sparse prefill picks, for every query row, the 512 blocks with the
largest indexer scores.  Three Metal selectors do that
(``mtplx.kernels.qsa_indexer_prefill``): the network selector, which every
GPU runs, and on tensor-unit GPUs the simd selector (rows shorter than 8,192
blocks) and the kept-keys selector (8,192 to 65,536 blocks), each several
times faster than the network one where it serves.  All three are exact, so
they agree on every element of every output.  That is proven per process, not
assumed: the first eager prefill call that a faster selector would serve runs
it and the network selector on the caller's own scores and compares the three
outputs element for element.  A difference or a compile failure switches that
selector off for the process, printed once and counted (demotions
``qsa_prefill_simd_selector_check_failed``,
``qsa_prefill_kept_selector_check_failed``), and the next one serves.  A call
from inside a compiled step's trace, where nothing can be evaluated, is
served by the network selector until an eager call has proven the faster one.

The proof lives here because the selector module is a pure graph builder: it
never evaluates, so it can sit inside a compiled graph.
"""

from __future__ import annotations

import mlx.core as mx

from mtplx.kernels import qsa_indexer_prefill as backend

__all__ = ["blocks_metal"]


def _traced() -> bool:
    try:
        from mtplx.compile_state import in_compiled_step_body

        return bool(in_compiled_step_body())
    except Exception:
        return False


def blocks_metal(q: mx.array, pooled: mx.array, **kwargs):
    """``qsa_indexer_prefill_blocks_metal`` with the first-use proof of the
    selector that would serve the call (the kept-keys selector on long rows,
    the simd one on shorter rows) in front of it."""

    select = backend.qsa_indexer_prefill_blocks_metal
    blocks = int(pooled.shape[1])
    if backend._kept_topk_applies("blocks", blocks):
        return _proven(
            select, q, pooled, kwargs, blocks,
            kernel="kept",
            proven=backend.kept_topk_proven,
            note=backend.note_kept_topk_proof,
            stats=backend._KEPT_TOPK_STATS,
            unchecked="kept_unchecked_calls",
        )
    if backend._simd_topk_applies("blocks", blocks):
        return _proven(
            select, q, pooled, kwargs, blocks,
            kernel="simd",
            proven=backend.simd_topk_proven,
            note=backend.note_simd_topk_proof,
            stats=backend._SIMD_TOPK_STATS,
            unchecked="simd_unchecked_calls",
        )
    return select(q, pooled, **kwargs)  # the network selector serves anyway


def _proven(select, q, pooled, kwargs, blocks, *, kernel, proven, note, stats, unchecked):
    """Serve the call, proving ``kernel`` against the network selector first if
    no eager call has yet."""

    if proven() is not None:
        return select(q, pooled, **kwargs)
    if _traced():
        stats[unchecked] += 1
        return select(q, pooled, topk_kernel="network", **kwargs)
    try:
        ours = select(q, pooled, topk_kernel=kernel, **kwargs)
        reference = select(q, pooled, topk_kernel="network", **kwargs)
        same = mx.all(
            mx.stack([mx.array_equal(a, b, equal_nan=True) for a, b in zip(ours, reference)])
        )
        mx.eval(*ours, *reference, same)
        equal = bool(same.item())
    except Exception as exc:  # a compile or dispatch failure on this GPU
        note(False, f"{type(exc).__name__}: {exc}")
        return select(q, pooled, **kwargs)
    if not equal:
        note(False, "its first call does not equal the network selector's")
        return reference
    note(
        True,
        "first call equals the network selector element for element over "
        f"{int(q.shape[1])} rows and {blocks} blocks",
    )
    return ours
