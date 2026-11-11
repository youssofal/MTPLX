"""First-use proof of the prefill indexer's simd block selector.

Flash-Next sparse prefill picks, for every query row, the 512 blocks with the
largest indexer scores.  Two Metal selectors do that
(``mtplx.kernels.qsa_indexer_prefill``): the network selector, which every
GPU runs, and the simd selector, which serves tensor-unit GPUs up to its block
limit and is several times faster there.  Both are exact, so they agree on
every element of every output.  That is proven per process, not assumed: the
first eager prefill call that the simd selector would serve runs both on the
caller's own scores and compares the three outputs element for element.  A
difference or a compile failure switches the simd selector off for the
process, printed once and counted (demotion
``qsa_prefill_simd_selector_check_failed``), and the network selector serves.
A call from inside a compiled step's trace, where nothing can be evaluated, is
served by the network selector until an eager call has proven the simd one.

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
    """``qsa_indexer_prefill_blocks_metal`` with the simd selector's first-use
    proof in front of it."""

    select = backend.qsa_indexer_prefill_blocks_metal
    if backend.simd_topk_proven() is not None:
        return select(q, pooled, **kwargs)
    blocks = int(pooled.shape[1])
    if not backend._simd_topk_applies("blocks", blocks):
        return select(q, pooled, **kwargs)  # the network selector serves anyway
    if _traced():
        backend._SIMD_TOPK_STATS["simd_unchecked_calls"] += 1
        return select(q, pooled, topk_kernel="network", **kwargs)
    try:
        ours = select(q, pooled, topk_kernel="simd", **kwargs)
        reference = select(q, pooled, topk_kernel="network", **kwargs)
        same = mx.all(
            mx.stack([mx.array_equal(a, b, equal_nan=True) for a, b in zip(ours, reference)])
        )
        mx.eval(*ours, *reference, same)
        equal = bool(same.item())
    except Exception as exc:  # a compile or dispatch failure on this GPU
        backend.note_simd_topk_proof(False, f"{type(exc).__name__}: {exc}")
        return select(q, pooled, **kwargs)
    if not equal:
        backend.note_simd_topk_proof(False, "its first call does not equal the network selector's")
        return reference
    backend.note_simd_topk_proof(
        True,
        "first call equals the network selector element for element over "
        f"{int(q.shape[1])} rows and {blocks} blocks",
    )
    return ours
