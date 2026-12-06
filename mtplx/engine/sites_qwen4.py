"""The verify site of a hyper-connection trunk (Flash-Next's family).

What is this family's own: the site's name, the attribute that holds it, and
the routes a verify trace bakes in.  The site itself, its pins and the
``/health`` report are every family's (``sites.py``).
"""

from __future__ import annotations

from typing import Any

from . import runtime as engine_runtime
from . import sites
from .site import ReplaySite
from .sites import model_arrays, named_model_arrays, persistent_operands, process_report

VERIFY = "qwen4.verify"

# The process's sites under the name the tests and tools of this family use.
_SITES = sites.SITES


def default_spin_lead_us() -> int:
    """Default spin-lead wait (us) for Qwen4 / Flash-Next replay sites.

    Reads ``MTPLX_SPIN_LEAD_US`` (or legacy ``MTPLX_NATIVE_ENGINE_SPIN_US``),
    defaulting to 150 us and safely clamped to ``[0, MAX_SPIN_LEAD_US]``.
    """

    return engine_runtime.resolve_spin_lead_us(
        default=engine_runtime.DEFAULT_QWEN4_SPIN_LEAD_US
    )


def ensure_spin_lead(engine: Any | None = None) -> int:
    """Enable low-jitter spin-lead wait on ``engine`` for Qwen4 replay sites.

    Never loads the native module when disabled or unavailable, and respects
    an explicit ``MTPLX_SPIN_LEAD_US=0`` / ``MTPLX_NATIVE_ENGINE_SPIN_US=0``.
    """

    if engine is None:
        if not engine_runtime.enabled():
            return 0
        try:
            engine = engine_runtime.engine()
        except Exception:  # noqa: BLE001 - optional optimization must never break serving
            return 0
    if getattr(engine, "_mtplx_qwen4_spin_configured", False):
        try:
            if hasattr(engine, "spin_lead_us"):
                return int(engine.spin_lead_us())
            native = getattr(engine, "_native", None)
            if native is not None and hasattr(native, "spin_lead_us"):
                return int(native.spin_lead_us())
        except Exception:  # noqa: BLE001
            return 0
        return int(getattr(engine, "spin_us", 0) or 0)
    try:
        if getattr(engine, "_spin_explicit", False) or engine_runtime.spin_lead_explicit():
            target = engine_runtime.resolve_spin_lead_us(default=0)
            if hasattr(engine, "set_spin_lead_us"):
                applied = int(engine.set_spin_lead_us(target))
            else:
                native = getattr(engine, "_native", None)
                if native is not None and hasattr(native, "set_spin_lead_us"):
                    native.set_spin_lead_us(target)
                applied = target
            engine._mtplx_qwen4_spin_configured = True
            return applied
        target = default_spin_lead_us() if engine_runtime.fast_step_enabled() else 0
        current = 0
        if hasattr(engine, "spin_lead_us"):
            current = int(engine.spin_lead_us())
        else:
            native = getattr(engine, "_native", None)
            if native is not None and hasattr(native, "spin_lead_us"):
                current = int(native.spin_lead_us())
        applied = current
        if current == 0 and target > 0:
            if hasattr(engine, "set_spin_lead_us"):
                applied = int(engine.set_spin_lead_us(target))
            else:
                native = getattr(engine, "_native", None)
                if native is not None and hasattr(native, "set_spin_lead_us"):
                    native.set_spin_lead_us(target)
                    applied = target
        engine._mtplx_qwen4_spin_configured = True
        return applied
    except Exception:  # noqa: BLE001 - optional optimization must never break serving
        return 0


def verify_site(runtime: Any) -> ReplaySite:
    """The compiled verify forward (the fixed-M4 lane and its copy windows)."""

    site = sites.site_for(
        runtime,
        "_mtplx_native_verify_site",
        VERIFY,
        weights=model_arrays,
        pin_operands=True,
        names=named_model_arrays,
        output_names=_verify_output_name,
        settle_copies=True,
    )
    eng = getattr(site, "_engine", None)
    if eng is not None:
        ensure_spin_lead(eng)
    elif engine_runtime._ENGINE is not None:
        ensure_spin_lead(engine_runtime._ENGINE)
    return site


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
    "default_spin_lead_us",
    "ensure_spin_lead",
    "model_arrays",
    "named_model_arrays",
    "persistent_operands",
    "process_report",
    "verify_key",
    "verify_site",
]
