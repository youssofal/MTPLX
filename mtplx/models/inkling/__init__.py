"""Inkling 2 Mini, using the publisher's mixed-precision checkpoint."""

import os


def default_draft_depth() -> int | None:
    """Default to principled cost-calibrated per-round draft depth (``None`` / ``auto``) unless
    pinned via ``MTPLX_INKLING_DEPTH`` (``fixed``/``off`` -> family default 3, or explicit ``1..7``)."""
    from mtplx.backends.descriptors import INKLING_DESCRIPTOR

    raw = os.environ.get("MTPLX_INKLING_DEPTH", "").strip().lower()
    if raw in ("", "auto"):
        return None
    if raw in ("fixed", "off", "default"):
        return INKLING_DESCRIPTOR.draft_semantics.default
    try:
        value = int(raw)
    except ValueError:
        return INKLING_DESCRIPTOR.draft_semantics.default
    return max(1, min(7, value))
