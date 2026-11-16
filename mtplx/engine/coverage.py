"""Which models the native Metal engine serves on this Mac.

A backend is listed when its product path installs an engine site: Flash-Next
(``qwen4_exp``), whose compiled verify step is a replay site
(``mtplx/graphbank.py``, ``mtplx/engine/sites_qwen4.py``), and the Qwen 3.6
35B-A3B, whose default lane verifies on the generic compiled bank with its
replay site (``mtplx/engine/sites_qwen35.py``). The 35B is listed by its model
type, not its backend: the dense 27B shares that backend and has no site
(``sites_qwen35.serves`` takes a hybrid trunk only when every MLP is routed
through experts). A lane that gives another model a site adds it here, and the
app's V3 badge follows.

``status()`` asks the same functions the engine asks before it serves
(``runtime.mode()``, ``runtime.available()``): MLX and the compiled module
load and pass their start check. It loads no model.
"""

from __future__ import annotations

from typing import Any

from . import runtime as _runtime

# Backend id: the models it covers, as the CLI names them.
SERVED_BACKENDS: dict[str, str] = {
    "qwen4_exp": "Qwen 3.8 Flash-Next",
    # sites_qwen35.MODEL_TYPE (not imported here: this module loads no MLX).
    "qwen3_5_moe": "Qwen 3.6 35B-A3B",
}


def status() -> dict[str, Any]:
    """``serves`` lists the backends the engine serves on this Mac now;
    empty, with ``reason``, when it serves none."""

    mode = _runtime.mode()
    if mode != "auto":
        reason = "switched off (MTPLX_NATIVE_ENGINE=0)" if mode == "0" else "shadow mode compares, never serves"
        return {"mode": mode, "available": None if mode == "0" else _runtime.available(), "serves": [], "reason": reason}
    available = _runtime.available()
    return {
        "mode": mode,
        "available": available,
        "serves": list(SERVED_BACKENDS) if available else [],
        "reason": "" if available else _runtime.unavailable(),
        "module_version": _runtime.module_version(),
    }
