"""Draft-head history appends in a prefill loop evaluate the cache only.

A prefill loop appends every chunk to the MTP draft head's history so the
first draft step after the prompt can attend to it. ``_append_mtp_history``
then evaluated the head's output hidden, which nothing reads: the append only
exists for the keys and values it writes. On mlx-lm's Qwen3.5/3.6 head (one
full-attention decoder layer, ``mtp_patch._mtp_core``) the cache write comes
first (input norms, ``fc``, the q/k/v projections, rope), the attention over
the whole history, ``o_proj``, the routed and shared experts and the final
norm come after it and only feed the unused hidden.

MLX computes lazily, so naming the cache arrays in the eval instead of the
hidden runs exactly the kernels behind the cache write, on the same inputs:
the cache gets the same bits and the rest of the layer is never dispatched.
No model code changes (Flash-Next does the same inside its own head, commit
9760a15c).

Plain mlx-lm KVCache uses this path during prefill. Nano's single draft layer
also uses it for committed decode history. Its state includes the index cache
and, when present, an on-device position. Both must advance with the KV cache.

On by default: the cache is bit-identical to the full layer pass and the first
draft step after the prompt is unchanged (tests/test_mtp_history_cache_only.py),
so there is nothing to trade.  ``MTPLX_MTP_HISTORY_CACHE_ONLY=0`` evaluates the
hidden again.
"""

from __future__ import annotations

import os
from typing import Any

ENV = "MTPLX_MTP_HISTORY_CACHE_ONLY"


def mtp_history_cache_only_enabled() -> bool:
    """On unless ``MTPLX_MTP_HISTORY_CACHE_ONLY`` is set to a false value."""

    return os.environ.get(ENV, "").strip().lower() not in {"0", "false", "no", "off"}


def mtp_history_cache_arrays(mtp_cache: Any, *, nano: bool = False) -> list | None:
    """Return the complete set of cache writes, or fall back to the full head."""

    if not mtp_cache:
        return None
    if nano:
        from .models.nemochonk import NemoChonkDSACache

        entry = mtp_cache[0]
        if len(mtp_cache) == 1 and type(entry) is NemoChonkDSACache and entry.kv_cache is not None:
            return entry.state_leaves
        return None

    from mlx_lm.models.cache import KVCache

    arrays: list = []
    for entry in mtp_cache:
        if type(entry) is not KVCache or entry.keys is None or entry.values is None:
            return None
        arrays.extend((entry.keys, entry.values))
    return arrays
