"""Verify HTTPS against the certificates this computer trusts."""

from __future__ import annotations

import os
from typing import Any

_SYSTEM_TRUST_STATE: dict[str, Any] = {"attempted": False, "active": False, "reason": None}


def use_system_trust_store() -> dict[str, Any]:
    """Verify TLS through the operating system when ``truststore`` is present.

    Behind a TLS-inspecting proxy the proxy's root certificate is in the macOS
    keychain and not in ``certifi``, so every download fails verification
    while curl works (#495). ``truststore`` hands verification to the system
    (Security.framework on macOS), which is what pip has done since 24.2. It
    is installed by default on macOS and remains optional on other platforms.
    If it is unavailable, the existing Python trust configuration is retained.

    Deliberately not done: building a CA bundle from ``security
    find-certificate``. That dumps every certificate in a keychain whatever
    its trust setting, so it would trust roots an administrator marked as
    never trusted.

    ``MTPLX_SYSTEM_TRUST=0`` switches it off. Idempotent: injecting twice would
    stack the ``ssl.SSLContext`` replacement.
    """

    state = _SYSTEM_TRUST_STATE
    if state["attempted"]:
        return dict(state)
    state["attempted"] = True
    raw = os.environ.get("MTPLX_SYSTEM_TRUST", "1").strip().lower()
    if raw in {"0", "off", "false", "no"}:
        state["reason"] = "disabled_by_env"
        return dict(state)
    try:
        import truststore
    except ImportError:
        state["reason"] = "truststore_not_installed"
        return dict(state)
    truststore.inject_into_ssl()
    state["active"] = True
    state["reason"] = "truststore"
    return dict(state)
