"""Startup compile probe for the QSA sparse-prefill MPP pipelines (issue #404).

The macOS 27 MetalPerformancePrimitives SDK rejects address-space-qualified
cooperative-tensor template operands at Metal *compile* time, so 2.10.1 armed
the QSA sparse prefill lane at startup and then answered the first 33K+ prompt
with a mid-request HTTP 500 (issues #404/#405/#407; fix credit mrmurphy +
sunnybluesea).  The kernel sources now strip the qualifier with
``metal::remove_addrspace_t`` like mlx's own ``steel/gemm/nax.h``, and this
probe is the second layer: if a future SDK still refuses to build the
pipeline, the lane must degrade to dense prefill with a diagnostic instead of
a mid-request 500.

This lives outside ``qsa_indexer_prefill.py`` deliberately: that backend
module is contractually sync-free (no ``mx.eval``), while a compile probe
must force compilation by dispatching once.  Issue-#400 precedent: only the
real pipeline proves anything, so the probe dispatches the production score
kernel on a minimal family-shaped dummy and caches the verdict for the
process lifetime.  All three QSA prefill pipelines share the same MPP
cooperative-tensor construction, so this compile gate is representative of
the failure class it exists for.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=1)
def qsa_prefill_mpp_compile_supported() -> bool:
    try:
        if not mx.metal.is_available() or mx.default_device() != mx.gpu:
            return False
        from mtplx.kernels import gdn_conv_norm
        from mtplx.kernels.qsa_indexer_prefill import (
            qsa_indexer_prefill_scores_mpp,
        )

        probe_dtype = gdn_conv_norm.gdn_probe_dtypes()[0]
        q = mx.zeros((1, 16, 4, 128), dtype=probe_dtype)
        pooled = mx.zeros((1, 32, 128), dtype=probe_dtype)
        mx.eval(qsa_indexer_prefill_scores_mpp(q, pooled))
    except Exception as exc:
        print(
            "[mtplx] QSA sparse prefill disabled: this Metal SDK cannot "
            f"compile the MPP score pipeline; using dense prefill ({exc})",
            flush=True,
        )
        return False
    # The lane is armed here, before its first prefill call or trace, so the
    # faster score kernel is proven before any graph could capture the slower one.
    qsa_prefill_score_reuse_proof()
    return True


# Seeded, so a proof is the same comparison on every Mac; its own key, so the
# process's random state is untouched.
_REUSE_PROOF_KEY = 20261112


def qsa_prefill_score_reuse_proof() -> bool:
    """First-use proof of the reuse score kernel against the tile kernel.

    Both kernels score the same random BF16 queries and pooled keys, at a shape
    with two full query groups and a partial third and two full key groups and
    a partial third, so every edge path runs; the reuse kernel serves only if
    every float32 score equals the tile kernel's bit for bit.  Once per process
    (the verdict is kept in ``qsa_indexer_prefill``); never raises; a failure is
    printed once and counted (demotion ``qsa_prefill_score_reuse_check_failed``).
    Must run eagerly: never call it from inside a compiled step's trace.
    """

    from mtplx.kernels import qsa_indexer_prefill as backend

    if not backend.score_reuse_requested():
        return False
    proven = backend.score_reuse_proven()
    if proven is not None:
        return bool(proven)
    simdgroups = backend._SCORE_REUSE_SIMDGROUPS
    key_tiles = backend._SCORE_REUSE_KEY_TILES
    rows = 2 * backend._SCORE_REUSE_QUERIES_PER_SIMDGROUP * simdgroups + 5
    blocks = 2 * 32 * key_tiles + 17
    try:
        from mtplx.kernels import gdn_conv_norm

        probe_dtype = gdn_conv_norm.gdn_probe_dtypes()[0]
        q_key, pooled_key = mx.random.split(mx.random.key(_REUSE_PROOF_KEY))
        q = (mx.random.normal((1, rows, 4, 128), key=q_key) * 0.5).astype(probe_dtype)
        pooled = (mx.random.normal((1, blocks, 128), key=pooled_key) * 0.5).astype(probe_dtype)
        ours = backend.qsa_indexer_prefill_scores_mpp_reuse(q, pooled)
        reference = backend.qsa_indexer_prefill_scores_mpp(q, pooled)
        same = mx.array_equal(ours, reference, equal_nan=True)
        mx.eval(ours, reference, same)
        equal = bool(same.item())
    except Exception as exc:  # a compile or dispatch failure on this GPU
        backend.note_score_reuse_proof(False, f"{type(exc).__name__}: {exc}")
        return False
    if not equal:
        backend.note_score_reuse_proof(
            False, f"its scores do not equal the tile kernel's over {rows} rows and {blocks} blocks"
        )
        return False
    backend.note_score_reuse_proof(
        True,
        f"equals the tile kernel bit for bit over {rows} rows and {blocks} blocks "
        f"(each query row read once for {key_tiles} key tiles, {simdgroups} simdgroups to a key tile)",
    )
    return True
