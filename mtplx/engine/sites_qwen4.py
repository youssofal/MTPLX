"""The replay sites of a Flash-Next (qwen4_exp) decode round.

One site per fixed-shape function the round evaluates. A site belongs to the
loaded runtime, so its programs serve every request of the process; a request
reports its own share through a counter snapshot.
"""

from __future__ import annotations

import weakref
from typing import Any

from . import buffer_limits as _buffer_limits
from . import runtime as _runtime
from .site import ReplaySite, replay_allowed
from .switches import set_now

VERIFY = "qwen4.verify"

# Every site of the process, for /health.
_SITES: "weakref.WeakSet[ReplaySite]" = weakref.WeakSet()


def model_arrays(runtime: Any) -> list:
    """The model's weights: what a recorded launch reads and nothing writes."""

    from mlx.utils import tree_flatten

    model = getattr(runtime, "model", None)
    if model is None:
        return []
    arrays = []
    seen: set[int] = set()
    for _name, value in tree_flatten(model.parameters()):
        if hasattr(value, "nbytes") and id(value) not in seen:
            seen.add(id(value))
            arrays.append(value)
    return arrays


def named_model_arrays(runtime: Any) -> list[tuple[str, Any]]:
    """``(parameter path, array)`` for every weight: a census reads which layer
    and block a launch belongs to from the weights it binds."""

    from mlx.utils import tree_flatten

    model = getattr(runtime, "model", None)
    if model is None:
        return []
    return [(name, value) for name, value in tree_flatten(model.parameters()) if hasattr(value, "nbytes")]


def persistent_operands() -> list:
    """The small arrays a trace reads from memory and the process keeps for
    good (``mtplx/float32_operand.py``: the block-score divisor and its like).

    Pinned, a launch binds the array's own buffer. Unpinned, such a buffer is
    a constant of the program whose bytes are a snapshot taken while
    recording, and on 10 Nov that snapshot was seen to hold other bytes than
    the array did (the 8-byte divisor: 0.48 and 0.42 for sqrt(128) twice).
    """

    from .. import float32_operand

    return list(float32_operand._BUFFERS.values())


def _site(runtime: Any, attribute: str, name: str, output_names=None) -> ReplaySite:
    site = getattr(runtime, attribute, None)
    if site is None:
        site = ReplaySite(name, output_names=output_names)
        ref = weakref.ref(runtime)
        site.pin_from(lambda: model_arrays(ref()))
        site.name_pins_from(lambda: named_model_arrays(ref()))
        site.pin_before_each_recording(persistent_operands)
        setattr(runtime, attribute, site)
        _SITES.add(site)
    return site


def verify_site(runtime: Any) -> ReplaySite:
    """The compiled verify forward (the fixed-M4 lane and its copy windows)."""

    return _site(runtime, "_mtplx_native_verify_site", VERIFY, _verify_output_name)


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
    delta (an image request has one more input).
    """

    return (
        int(width),
        str(hidden_variant or ""),
        bool(rows_gather),
        bool(exact),
        bool(donate),
        str(capture_backend),
    )

def process_report() -> dict[str, Any]:
    """The engine's state and every site's totals, for /health."""

    report: dict[str, Any] = {
        "mode": _runtime.mode(),
        "replay": replay_allowed(),
        # Nothing has to be set for the engine to serve; whatever is set
        # (a rollback, a diagnostic, an unmeasured lever) is said here.
        "switches_set": set_now(),
        "sites": {site.name: site.report() for site in list(_SITES)},
        "buffer_rule": _buffer_limits.report(),
    }
    if _runtime.mode() == "0":
        # Off never loads the compiled module.
        report["available"] = None
        return report
    report["available"] = _runtime.available()
    reason = _runtime.unavailable()
    if reason:
        report["unavailable"] = reason
    else:
        report["module_version"] = _runtime.module_version()
        dump = _runtime.dump_dir()
        if dump is not None:
            report["dump_dir"] = str(dump)
        if any(site._engine is not None for site in list(_SITES)):
            # The executor's own totals (replays, refusals by reason, waits
            # for an input MLX had not let go of, working memory).
            try:
                report["executor"] = _runtime.engine().counters()
            except Exception as exc:  # noqa: BLE001 - /health must answer
                report["executor"] = {"error": repr(exc)[:200]}
    return report


__all__ = ["VERIFY", "model_arrays", "process_report", "verify_key", "verify_site"]
