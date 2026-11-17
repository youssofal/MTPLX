"""The verify site of a hyper-connection trunk (Flash-Next's family).

What is this family's own: the site's name, the attribute that holds it, and
the routes a verify trace bakes in.  The site itself, its pins and the
``/health`` report are every family's (``sites.py``).
"""

from __future__ import annotations

from typing import Any

from . import sites
from .site import ReplaySite
from .sites import model_arrays, named_model_arrays, persistent_operands, process_report

VERIFY = "qwen4.verify"

# The process's sites under the name the tests and tools of this family use.
_SITES = sites.SITES


def verify_site(runtime: Any) -> ReplaySite:
    """The compiled verify forward (the fixed-M4 lane and its copy windows)."""

    return sites.site_for(
        runtime,
        "_mtplx_native_verify_site",
        VERIFY,
        weights=model_arrays,
        pin_operands=True,
        names=named_model_arrays,
        output_names=_verify_output_name,
    )


def _verify_output_name(index: int) -> str:
    if index == 0:
        return "logits"
    if index == 1:
        return "hidden"
    return f"output[{index}] (captures, then state leaves)"


def verify_key(
    *,
    width: int,
    hidden_variant: str | None,
    rows_gather: bool,
    exact: bool,
    donate: bool,
    capture_backend: str,
) -> tuple:
    """The routes a verify trace bakes in.

    The site adds the layout of the inputs itself (types, shapes, strides),
    which carries the bank capacity and whether the request has a rotary
    delta (an image request has one more input).  The model's own sizes need
    no place in the key: a site belongs to one loaded model.
    """

    return (
        int(width),
        str(hidden_variant or ""),
        bool(rows_gather),
        bool(exact),
        bool(donate),
        str(capture_backend),
    )


__all__ = [
    "VERIFY",
    "model_arrays",
    "named_model_arrays",
    "persistent_operands",
    "process_report",
    "verify_key",
    "verify_site",
]
