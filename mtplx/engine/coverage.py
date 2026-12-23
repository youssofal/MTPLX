"""Which models the native Metal engine serves on this Mac.

A backend is listed when its product path installs an engine site: Inkling 2
Mini (``inkling2_loop``), whose decode step (verify panels, the pending anchor
and one-row decode) is a replay site (``mtplx/models/inkling/fast/engine_site.py``),
Flash-Next (``qwen4_exp``), Qwen 4 MoE (``qwen4_moe``), and Qwen 4 Dense
(``qwen4``), whose compiled verify steps are replay sites
(``mtplx/graphbank.py``, ``mtplx/engine/sites_qwen4.py``), and the Qwen 3.6
35B-A3B, whose default lane verifies on the generic compiled bank with its
replay site (``mtplx/engine/sites_qwen35.py``). Dense Qwen 3.5 trunks use the
same verifier with a separate site for their programs and request counters.
Mistral 5 Nano uses its own draft and verification replay sites in
``nemochonk_draft_program.py`` and ``graphbank.py``.

``status()`` asks the same functions the engine asks before it serves
(``runtime.mode()``, ``runtime.available()``): MLX and the compiled module
load and pass their start check. It loads no model.
"""

from __future__ import annotations

from typing import Any

from . import runtime as _runtime

# Backend id: the models it covers, as the CLI names them.
SERVED_BACKENDS: dict[str, str] = {
    "inkling2_loop": "Inkling 2 Mini",
    "qwen4_exp": "Qwen 3.8 Flash-Next",
    "qwen4_moe": "Qwen 4 MoE",
    "qwen4": "Qwen 4 Dense",
    # sites_qwen35.MODEL_TYPE (not imported here: this module loads no MLX).
    "qwen3_5_moe": "Qwen 3.6 35B-A3B",
    "qwen3_5": "Dense Qwen hybrid",
    "nemochonk": "Mistral 5 Nano",
}


def status() -> dict[str, Any]:
    """``serves`` lists the backends the engine serves on this Mac now;
    empty, with ``reason``, when it serves none."""

    mode = _runtime.mode()
    if mode != "auto":
        reason = "switched off (MTPLX_NATIVE_ENGINE=0)" if mode == "0" else "shadow mode compares, never serves"
        avail = None if mode == "0" else _runtime.available()
        return {
            "mode": mode,
            "active": False,
            "available": avail,
            "api": _runtime.module_api() if avail else None,
            "serves": [],
            "reason": reason,
        }
    available = _runtime.available()
    from ..backends.fences import DENSE_VERIFY_SHAPES

    return {
        "mode": mode,
        "active": bool(available),
        "available": available,
        "api": _runtime.module_api() if available else None,
        "serves": list(SERVED_BACKENDS) if available else [],
        "reason": "" if available else _runtime.unavailable(),
        "module_version": _runtime.module_version(),
        "dense_shapes": [list(shape) for shape in DENSE_VERIFY_SHAPES] if available else [],
    }
