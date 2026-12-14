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


def _runtime_json_dict(model_path: str | Path | None) -> dict[str, Any] | None:
    if not model_path:
        return None
    try:
        rt_path = Path(str(model_path)).expanduser() / "mtplx_runtime.json"
        if not rt_path.is_file():
            return None
        parsed = json.loads(rt_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except (OSError, ValueError):
        return None


_FORGED_PUBLIC_ID_TO_CATALOG_ID: dict[str, str] = {
    "mtplx-qwen4-35b-a3b-b4-lm4-g32": "qwen4-35b-a3b-bare-speed",
    "mtplx-qwen4-35b-a3b-b4-lm4-g32-fp16": "qwen4-35b-a3b-bare-speed-fp16",
    "mtplx-qwen4-35b-a3b-b4-plus-dn8": "qwen4-35b-a3b-optimized-speed",
    "mtplx-qwen4-35b-a3b-b4-plus-dn8-fp16": "qwen4-35b-a3b-optimized-speed-fp16",
    "mtplx-qwen4-optimized-quality": "qwen4-35b-a3b-optimized-quality",
    "mtplx-qwen4-optimized-quality-fp16": "qwen4-35b-a3b-optimized-quality-fp16",
}

_FORGED_RECIPE_TO_TIER: dict[str, str] = {
    "b4_lm4_g32": "bare-speed",
    "b4-lm4-g32": "bare-speed",
    "qwen4-bare-speed": "bare-speed",
    "bare-speed": "bare-speed",
    "bare_speed": "bare-speed",
    "b4_plus_dn8": "optimized-speed",
    "b4-plus-dn8": "optimized-speed",
    "qwen4-optimized-speed": "optimized-speed",
    "qwen4-optimized-speed-gdn8": "optimized-speed",
    "qwen4-optimized-speed-gdn16": "optimized-speed",
    "optimized-speed": "optimized-speed",
    "optimized_speed": "optimized-speed",
    "qwen4-optimized-quality": "optimized-quality",
    "optimized-quality": "optimized-quality",
    "optimized_quality": "optimized-quality",
}


def _catalog_from_forged_public_id(public_id: str | None):
    """Map forged pack public_model_id tokens (e.g. b4-lm4-g32) to catalog entries."""
    from mtplx.model_catalog import catalog_model_matching

    raw = str(public_id or "").strip().lower()
    if not raw:
        return None
    direct = _FORGED_PUBLIC_ID_TO_CATALOG_ID.get(raw)
    if direct:
        return catalog_model_matching(direct)
    is_fp16 = raw.endswith("-fp16")
    stem = raw[: -len("-fp16")] if is_fp16 else raw
    if stem.startswith("mtplx-qwen4-35b-a3b-"):
        suffix = stem[len("mtplx-qwen4-35b-a3b-") :]
        if suffix.startswith("b4-lm4"):
            tier = "bare-speed"
        elif suffix.startswith("b4-plus"):
            tier = "optimized-speed"
        else:
            tier = _FORGED_RECIPE_TO_TIER.get(suffix)
        if tier:
            return catalog_model_matching(
                f"qwen4-35b-a3b-{tier}{'-fp16' if is_fp16 else ''}"
            )
    return None


def _accept_catalog_for_dir(candidate, folder: Path | None):
    """Reject a catalog match whose required pack identity disagrees with ``folder``."""
    if candidate is None or folder is None or not folder.is_dir():
        return candidate
    from mtplx.model_catalog import pack_identity_problem

    if pack_identity_problem(folder, candidate):
        return None
    return candidate


def _catalog_from_folder_basename(path: str | Path | None):
    """Match versioned forged folder basenames (e.g. Qwen4-35B-A3B-MTPLX-Bare-Speed-v5-LM4-GPTQ).

    Preserves symlink basenames by NOT calling ``Path.resolve()``.
    """
    if not path:
        return None
    from mtplx.model_catalog import OFFICIAL_CATALOG

    folder = Path(str(path)).expanduser()
    name = Path(str(path)).name.strip().lower()
    if not name:
        return None
    if "--" in name:
        name = name.split("--", 1)[-1]
    is_fp16 = name.endswith("-fp16")
    best = None
    best_len = -1
    for model in OFFICIAL_CATALOG:
        model_is_fp16 = model.id.endswith("-fp16")
        if model_is_fp16 != is_fp16:
            continue
        repo_base = model.hf_model_id.rsplit("/", 1)[-1].lower()
        match_base = repo_base[: -len("-fp16")] if model_is_fp16 and repo_base.endswith("-fp16") else repo_base
        if name == repo_base or name.startswith(match_base + "-"):
            if name != repo_base:
                suffix = name[len(match_base) + 1 :]
                # A distinct V2 build (e.g. an experimental 5-bit V2 folder) must
                # never prefix-match a V1 catalog entry.
                if (suffix == "v2" or suffix.startswith("v2-")) and "-v2" not in match_base:
                    continue
            if _accept_catalog_for_dir(model, folder) is None:
                continue
            if len(match_base) > best_len:
                best = model
                best_len = len(match_base)
    return best


def _catalog_from_runtime_json(model_path: str | Path | None):
    """Resolve a catalog entry from ``mtplx_runtime.json`` metadata."""
    from mtplx.model_catalog import catalog_model_matching

    runtime = _runtime_json_dict(model_path)
    if not runtime:
        return None, None
    prov = runtime.get("forge_provenance")
    prov = prov if isinstance(prov, dict) else {}
    recipe = prov.get("forge_recipe")
    recipe = recipe if isinstance(recipe, dict) else {}

    published = prov.get("published_to_hf") or runtime.get("published_to_hf")
    if isinstance(published, str) and published.strip():
        matched = catalog_model_matching(published)
        if matched is not None:
            return matched, None

    pub_id = runtime.get("public_model_id") or runtime.get("model_id")
    if isinstance(pub_id, str) and pub_id.strip():
        matched = catalog_model_matching(pub_id) or _catalog_from_forged_public_id(pub_id)
        if matched is not None:
            return matched, None

    recipe_name = str(recipe.get("name") or "").strip().lower()
    tier = _FORGED_RECIPE_TO_TIER.get(recipe_name)
    if tier is None and recipe.get("bare_speed") is True:
        tier = "bare-speed"
    if tier:
        dtype_raw = str(recipe.get("body_dtype") or runtime.get("body_dtype") or "").strip().lower()
        is_fp16 = (
            dtype_raw in {"fp16", "float16", "f16"}
            or bool(prov.get("fp16_sibling_of"))
            or str(pub_id or "").strip().lower().endswith("-fp16")
            or (model_path is not None and Path(str(model_path)).name.lower().endswith("-fp16"))
        )
        family_hint = " ".join(
            str(v or "")
            for v in (
                runtime.get("base_trunk"),
                prov.get("source_repo"),
                runtime.get("source_repo"),
                runtime.get("model_family"),
                pub_id,
            )
        ).lower()
        family_id: str | None = None
        if "qwen4-35b-a3b" in family_hint or "qwen4_moe" in family_hint:
            family_id = "qwen4-35b-a3b"
        elif "flash-next" in family_hint or "qwen4_exp" in family_hint:
            family_id = "flash-next"
        elif "qwen3.8-27b" in family_hint or "qwen38-27b" in family_hint:
            family_id = "qwen38-27b"
        elif "inkling-2-mini" in family_hint or "inkling2-mini" in family_hint:
            family_id = "inkling2-mini"
        if family_id:
            matched = catalog_model_matching(
                f"{family_id}-{tier}{'-fp16' if is_fp16 else ''}"
            )
            if matched is not None:
                return matched, None

    explicit_display = str(runtime.get("display_name") or "").strip() or None
    return None, explicit_display


def _paths_point_to_same_target(left: str | Path, right: str | Path) -> bool:
    try:
        left_path = Path(str(left)).expanduser()
        right_path = Path(str(right)).expanduser()
        if not left_path.exists() or not right_path.exists():
            return False
        return left_path.resolve() == right_path.resolve()
    except OSError:
        return False


def _model_ref_matches_target(model_ref: str, model_path: str | Path | None) -> bool:
    if model_path is None:
        return True
    ref_path = Path(model_ref).expanduser()
    if ref_path.exists():
        return _paths_point_to_same_target(ref_path, model_path)
    # Non-path references (HF repo ids like Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed
    # or catalog aliases) cannot exist on the filesystem as relative paths.
    return not model_ref.startswith(("/", "./", "../", "~"))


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

    path_dir: Path | None = None
    for raw_path in (model_path, model_ref):
        if raw_path is None:
            continue
        candidate_dir = Path(str(raw_path)).expanduser()
        if candidate_dir.is_dir():
            path_dir = candidate_dir
            break

    catalog = _accept_catalog_for_dir(
        catalog_model_matching(model_id) or _catalog_from_forged_public_id(model_id),
        path_dir,
    )
    if catalog is None and model_path is not None:
        # Check model_path BEFORE realpath() so symlink basenames match directly.
        catalog = _accept_catalog_for_dir(
            catalog_model_matching(model_path) or _catalog_from_folder_basename(model_path),
            path_dir,
        )
    if catalog is None and model_ref is not None:
        if model_path is None or _paths_point_to_same_target(model_ref, model_path):
            # Symlinked model_ref pointing to model_path (e.g. ~/.mtplx/models/Youssofal--...)
            # preserves the symlink basename before realpath().
            catalog = _accept_catalog_for_dir(
                catalog_model_matching(model_ref) or _catalog_from_folder_basename(model_ref),
                path_dir,
            )

    runtime_display: str | None = None
    if catalog is None:
        meta_path = model_path if model_path is not None else model_ref
        rt_catalog, runtime_display = _catalog_from_runtime_json(meta_path)
        catalog = _accept_catalog_for_dir(rt_catalog, path_dir)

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
    if runtime_display:
        return runtime_display, DEFAULT_CODEX_MODEL_DESCRIPTION, None

    # Last resort: non-path repo/catalog reference (e.g. HF repo id passed via --model)
    # when the on-disk folder carried neither a catalog name nor an explicit stamp.
    if model_ref is not None and _model_ref_matches_target(model_ref, model_path):
        candidate = _accept_catalog_for_dir(catalog_model_matching(model_ref), path_dir)
        if candidate is not None:
            return (
                candidate.display_name,
                candidate.detail or DEFAULT_CODEX_MODEL_DESCRIPTION,
                bool(candidate.vision_required),
            )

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
