"""Codex ``ModelsResponse`` formatting for ``GET /v1/models``.

Codex CLI and Codex Desktop deserialize ``GET /v1/models?client_version=...``
into a Rust ``ModelsResponse`` (``{"models": [ModelInfo, ...]}``), whereas
standard OpenAI clients read ``{"object": "list", "data": [...]}``.

Stdlib plus MLX-free catalog lookup only so both ``mtplx.server.openai`` and
``mtplx.server.jit_router`` share one source of truth without importing MLX.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_CODEX_MODEL_DESCRIPTION = "Local model served by MTPLX."
CODEX_DEFAULT_REASONING_LEVEL = "medium"
CODEX_LOCAL_INSTRUCTIONS_TEMPLATE = (
    "You are a helpful coding assistant working locally via MTPLX. "
    "Use the available tools to inspect files, run commands, and make targeted, "
    "verified edits accurately and concisely."
)

CODEX_SUPPORTED_REASONING_LEVELS: tuple[dict[str, str], ...] = (
    {"effort": "low", "description": "Fast responses with lighter reasoning"},
    {
        "effort": "medium",
        "description": "Balances speed and reasoning depth for everyday tasks",
    },
    {
        "effort": "high",
        "description": "Greater reasoning depth for complex problems",
    },
    {
        "effort": "xhigh",
        "description": "Extra high reasoning depth for complex problems",
    },
)

_CODEX_VALID_EFFORTS = frozenset({"low", "medium", "high", "xhigh"})
_CODEX_LOW_ALIASES = frozenset({"off", "none", "minimal", "disable", "disabled"})


def is_codex_models_request(
    *,
    client_header: str | None = None,
    client_version: str | None = None,
) -> bool:
    """Return True when ``GET /v1/models`` comes from Codex CLI or Desktop."""
    if str(client_header or "").strip().lower() == "codex":
        return True
    if str(client_version or "").strip():
        return True
    return False


def normalize_codex_reasoning_level(
    level: str | None,
    *,
    default: str = CODEX_DEFAULT_REASONING_LEVEL,
) -> str:
    """Normalize a server reasoning-effort value into Codex's supported ladder."""
    fallback = default if default in _CODEX_VALID_EFFORTS else CODEX_DEFAULT_REASONING_LEVEL
    raw = str(level or "").strip().lower()
    if not raw or raw == "auto":
        return fallback
    if raw in _CODEX_VALID_EFFORTS:
        return raw
    if raw == "max":
        return "xhigh"
    if raw in _CODEX_LOW_ALIASES:
        return "low"
    return fallback


def _pack_stamp_display_name(model_path: str | Path | None) -> str | None:
    if not model_path:
        return None
    try:
        stamp_path = Path(str(model_path)).expanduser() / "mtplx-pack.json"
        if not stamp_path.is_file():
            return None
        parsed = json.loads(stamp_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            name = str(parsed.get("display_name") or "").strip()
            if name:
                return name
    except (OSError, ValueError):
        return None
    return None


def _paths_point_to_same_target(left: str | Path, right: str | Path) -> bool:
    try:
        left_path = Path(str(left)).expanduser()
        right_path = Path(str(right)).expanduser()
        if not left_path.exists() or not right_path.exists():
            return False
        return left_path.resolve() == right_path.resolve()
    except OSError:
        return False


def resolve_model_catalog_and_display(
    *,
    model_id: str,
    model_path: str | Path | None = None,
    model_ref: str | None = None,
) -> tuple[str, str, bool | None]:
    """Resolve ``(display_name, description, catalog_vision)`` for a served model.

    ``catalog_vision`` is ``True``/``False`` when matched against the official
    catalog, or ``None`` for non-catalog local checkpoints.
    """
    from mtplx.model_catalog import catalog_model_matching

    catalog = catalog_model_matching(model_id)
    if catalog is None and model_path is not None:
        catalog = catalog_model_matching(model_path)
    if catalog is None and model_ref is not None:
        if model_path is None or _paths_point_to_same_target(model_ref, model_path):
            catalog = catalog_model_matching(model_ref)

    if catalog is not None:
        return (
            catalog.display_name,
            catalog.detail or DEFAULT_CODEX_MODEL_DESCRIPTION,
            bool(catalog.vision_required),
        )

    stamped = _pack_stamp_display_name(model_path)
    if stamped is None and model_ref is not None and model_path is None:
        stamped = _pack_stamp_display_name(model_ref)
    if stamped:
        return stamped, DEFAULT_CODEX_MODEL_DESCRIPTION, None

    return model_id, DEFAULT_CODEX_MODEL_DESCRIPTION, None


def build_codex_model_info(
    *,
    slug: str,
    display_name: str | None = None,
    description: str | None = None,
    context_window: int | None = None,
    supports_vision: bool = False,
    default_reasoning_level: str | None = None,
    priority: int = 0,
) -> dict[str, Any]:
    """Build one Codex ``ModelInfo`` object accepted by Codex v0.174+ / v0.175+."""
    vision = bool(supports_vision)
    resolved_display = str(display_name or "").strip() or slug
    resolved_description = str(description or "").strip() or DEFAULT_CODEX_MODEL_DESCRIPTION
    resolved_effort = normalize_codex_reasoning_level(default_reasoning_level)

    info: dict[str, Any] = {
        "slug": slug,
        "display_name": resolved_display,
        "description": resolved_description,
        "default_reasoning_level": resolved_effort,
        "supported_reasoning_levels": [
            dict(level) for level in CODEX_SUPPORTED_REASONING_LEVELS
        ],
        "shell_type": "unified_exec",
        "visibility": "list",
        "supported_in_api": True,
        "priority": int(priority),
        "model_messages": {
            "instructions_template": CODEX_LOCAL_INSTRUCTIONS_TEMPLATE,
        },
        "default_reasoning_summary": "auto",
        "support_verbosity": False,
        "default_verbosity": None,
        "apply_patch_tool_type": "freeform",
        "web_search_tool_type": "text_and_image" if vision else "text",
        "truncation_policy": {"mode": "tokens", "limit": 10000},
        "supports_image_detail_original": vision,
        "effective_context_window_percent": 95,
        "input_modalities": ["text", "image"] if vision else ["text"],
        "supports_search_tool": False,
        "supports_reasoning_effort_updates": True,
        "experimental_supported_tools": [],
    }
    if context_window is not None:
        ctx = int(context_window)
        if ctx > 0:
            info["context_window"] = ctx
    return info
