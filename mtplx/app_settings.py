"""Shared cross-surface access to the MTPLX app's persisted configuration.

The macOS app and CLI share
``~/Library/Application Support/MTPLX/settings.json`` with snake_case keys
(see ``AppConfiguration.swift`` ``CodingKeys`` — the sync source for the
field names read and written here).

Reads are lenient so a settings file written by any app version (or a
partially-written one) never breaks CLI startup. Writes are atomic
(write temp file in the same directory + ``fsync`` + ``os.replace``) and
strictly preserve every unknown key in ``settings.json`` so the CLI never
clobbers macOS app settings.

Shared cross-surface keys managed by both the app and CLI:
- ``hidden_models: list[str]`` (default ``[]``)
- ``model_order: list[str]`` (default ``[]``)
- ``fan_mode: str`` (default ``"default"``, enum ``"default" | "smart" | "max" | "overdrive"``)
- ``overdrive_mode: str`` (legacy alias, default ``"off"``, enum ``"off" | "balanced" | "max"``)

Dates in the file are Apple-epoch (seconds since 2001-01-01); convert with
``APPLE_EPOCH_OFFSET_S`` when a Unix timestamp is needed.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mtplx.fan_mode import (
    FAN_MODE_CHOICES,
    FAN_MODE_DEFAULT,
    FAN_MODE_OVERDRIVE,
    normalize_fan_mode as _normalize_fan_mode,
)

APPLE_EPOCH_OFFSET_S = 978_307_200
APP_SETTINGS_PATH_ENV = "MTPLX_APP_SETTINGS_PATH"
DEFAULT_APP_SETTINGS_PATH = Path(
    "~/Library/Application Support/MTPLX/settings.json"
)
DEFAULT_FAN_MODE = FAN_MODE_DEFAULT
FAN_MODE_ENV = "MTPLX_FAN_MODE"
OVERDRIVE_MODE_CHOICES: tuple[str, ...] = ("off", "balanced", "max")
DEFAULT_OVERDRIVE_MODE = "off"
OVERDRIVE_MODE_ENV = "MTPLX_OVERDRIVE_MODE"


@dataclass(frozen=True)
class AppSettings:
    """The subset of the app configuration the CLI acts on."""

    path: Path
    model: str | None
    host: str | None
    port: int | None
    api_key: str | None
    last_launch_target: str | None
    onboarding_completed_at: float | None  # Unix seconds
    raw: Mapping[str, Any]
    hidden_models: tuple[str, ...] = ()
    model_order: tuple[str, ...] = ()
    overdrive_mode: str = DEFAULT_OVERDRIVE_MODE
    fan_mode: str = DEFAULT_FAN_MODE

    @property
    def onboarding_completed(self) -> bool:
        return self.onboarding_completed_at is not None


def _clean_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _clean_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _apple_date_to_unix(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) + APPLE_EPOCH_OFFSET_S


def normalize_model_id_list(value: Any) -> list[str]:
    """Normalize a stored model ID list: trimmed, non-empty, first-seen unique.

    Mirrors ``MTPLXAppConfiguration.normalizedModelIDList``: user order is
    always preserved and wrong-typed elements are skipped leniently.
    """

    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        return []
    seen: set[str] = set()
    result: list[str] = []
    for entry in value:
        if not isinstance(entry, str):
            continue
        cleaned = entry.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
    return result


def normalize_fan_mode_setting(value: Any) -> str:
    """Leniently normalize a persisted ``fan_mode``, failing closed to ``default``."""

    if not isinstance(value, str):
        return DEFAULT_FAN_MODE
    try:
        return _normalize_fan_mode(value, default=DEFAULT_FAN_MODE)
    except ValueError:
        return DEFAULT_FAN_MODE


def validate_fan_mode_setting(value: Any) -> str:
    """Strictly validate an explicit ``fan_mode`` value for CLI/writes."""

    if not isinstance(value, str):
        raise ValueError(
            "fan mode must be one of: " + ", ".join(FAN_MODE_CHOICES)
        )
    try:
        return _normalize_fan_mode(value, default=DEFAULT_FAN_MODE)
    except ValueError as exc:
        raise ValueError(
            f"invalid fan mode {value!r}; must be one of: "
            + ", ".join(FAN_MODE_CHOICES)
        ) from exc


def resolve_effective_cooling_modes(
    raw_fan_mode: Any,
    raw_overdrive_mode: Any,
) -> tuple[str, str]:
    """Resolve ``(fan_mode, overdrive_mode)`` across unified 4-tier and legacy keys.

    - Legacy ``overdrive_mode`` in ``("balanced", "max")`` promotes ``fan_mode``
      to ``"overdrive"`` while preserving the legacy overdrive sub-mode.
    - Unified ``fan_mode == "overdrive"`` enables ``overdrive_mode = "max"``
      when legacy ``overdrive_mode`` is absent or ``"off"``.
    - ``fan_mode == "max"`` with ``overdrive_mode == "off"`` stays strictly
      ``("max", "off")`` (distinct from Overdrive).
    """

    fan = normalize_fan_mode_setting(raw_fan_mode)
    od = normalize_overdrive_mode(raw_overdrive_mode)
    if fan == FAN_MODE_OVERDRIVE:
        return (FAN_MODE_OVERDRIVE, od if od != DEFAULT_OVERDRIVE_MODE else "max")
    if od != DEFAULT_OVERDRIVE_MODE:
        return (FAN_MODE_OVERDRIVE, od)
    return (fan, DEFAULT_OVERDRIVE_MODE)


def normalize_overdrive_mode(value: Any) -> str:
    """Leniently normalize an ``overdrive_mode`` value, failing closed to ``off``."""

    if not isinstance(value, str):
        return DEFAULT_OVERDRIVE_MODE
    cleaned = value.strip().lower()
    if cleaned in OVERDRIVE_MODE_CHOICES:
        return cleaned
    return DEFAULT_OVERDRIVE_MODE


def validate_overdrive_mode(value: Any) -> str:
    """Strictly validate an explicit ``overdrive_mode`` value for CLI/writes."""

    if not isinstance(value, str):
        raise ValueError(
            "overdrive mode must be one of: " + ", ".join(OVERDRIVE_MODE_CHOICES)
        )
    cleaned = value.strip().lower()
    if cleaned not in OVERDRIVE_MODE_CHOICES:
        raise ValueError(
            f"invalid overdrive mode {value!r}; must be one of: "
            + ", ".join(OVERDRIVE_MODE_CHOICES)
        )
    return cleaned


def app_settings_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path).expanduser()
    env = os.environ.get(APP_SETTINGS_PATH_ENV)
    if env:
        return Path(env).expanduser()
    return DEFAULT_APP_SETTINGS_PATH.expanduser()


def read_app_settings(path: str | Path | None = None) -> AppSettings | None:
    """Parse the app's settings.json; ``None`` when absent or unreadable.

    Every field is optional: the reader degrades to ``None`` / defaults rather
    than raising, because a settings file written by any app version (or a
    partially-written one) must never break CLI startup.
    """

    settings_file = app_settings_path(path)
    try:
        data = json.loads(settings_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    resolved_fan_mode, resolved_overdrive_mode = resolve_effective_cooling_modes(
        data.get("fan_mode"),
        data.get("overdrive_mode"),
    )
    return AppSettings(
        path=settings_file,
        model=_clean_str(data.get("model")),
        host=_clean_str(data.get("host")),
        port=_clean_int(data.get("port")),
        api_key=_clean_str(data.get("api_key")),
        last_launch_target=_clean_str(data.get("last_launch_target")),
        onboarding_completed_at=_apple_date_to_unix(
            data.get("onboarding_completed_at")
        ),
        raw=data,
        hidden_models=tuple(normalize_model_id_list(data.get("hidden_models"))),
        model_order=tuple(normalize_model_id_list(data.get("model_order"))),
        overdrive_mode=resolved_overdrive_mode,
        fan_mode=resolved_fan_mode,
    )


def read_hidden_models(path: str | Path | None = None) -> list[str]:
    """Return the persisted ``hidden_models`` list (empty when absent)."""

    settings = read_app_settings(path)
    return list(settings.hidden_models) if settings is not None else []


def read_model_order(path: str | Path | None = None) -> list[str]:
    """Return the persisted ``model_order`` list (empty when absent)."""

    settings = read_app_settings(path)
    return list(settings.model_order) if settings is not None else []


def read_overdrive_mode(path: str | Path | None = None) -> str:
    """Return the persisted ``overdrive_mode`` (defaults to ``"off"``)."""

    settings = read_app_settings(path)
    return settings.overdrive_mode if settings is not None else DEFAULT_OVERDRIVE_MODE


def read_fan_mode(path: str | Path | None = None) -> str:
    """Return the resolved 4-tier ``fan_mode`` (defaults to ``"default"``)."""

    settings = read_app_settings(path)
    return settings.fan_mode if settings is not None else DEFAULT_FAN_MODE


def _atomic_write_json(target: Path, payload: Mapping[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    existing_mode: int | None = None
    try:
        existing_mode = target.stat().st_mode & 0o777
    except OSError:
        existing_mode = None
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        if existing_mode is not None:
            try:
                os.chmod(tmp_path, existing_mode)
            except OSError:
                pass
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def update_app_settings(
    updates: Mapping[str, Any],
    *,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Atomically merge ``updates`` into ``settings.json`` preserving unknown keys.

    Refuses to overwrite an existing file that cannot be parsed as a JSON
    object so malformed or concurrently corrupted app settings are never wiped.
    """

    settings_file = app_settings_path(path)
    if settings_file.exists():
        try:
            raw_text = settings_file.read_text(encoding="utf-8")
            existing = json.loads(raw_text)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(
                f"refusing to overwrite unreadable settings file {settings_file}: {exc}"
            ) from exc
        if not isinstance(existing, dict):
            raise ValueError(
                f"refusing to overwrite non-object settings file {settings_file}"
            )
        merged: dict[str, Any] = dict(existing)
    else:
        merged = {}

    for key, value in updates.items():
        if key in {"hidden_models", "model_order"}:
            merged[key] = normalize_model_id_list(value)
        elif key == "fan_mode":
            merged[key] = validate_fan_mode_setting(value)
        elif key == "overdrive_mode":
            merged[key] = validate_overdrive_mode(value)
        else:
            merged[key] = value

    _atomic_write_json(settings_file, merged)
    return merged


def write_hidden_models(
    hidden_models: Iterable[str],
    *,
    path: str | Path | None = None,
) -> list[str]:
    """Atomically persist ``hidden_models`` to ``settings.json``."""

    normalized = normalize_model_id_list(hidden_models)
    update_app_settings({"hidden_models": normalized}, path=path)
    return normalized


def write_model_order(
    model_order: Iterable[str],
    *,
    path: str | Path | None = None,
) -> list[str]:
    """Atomically persist ``model_order`` to ``settings.json``."""

    normalized = normalize_model_id_list(model_order)
    update_app_settings({"model_order": normalized}, path=path)
    return normalized


def write_overdrive_mode(
    mode: str,
    *,
    path: str | Path | None = None,
) -> str:
    """Atomically persist ``overdrive_mode`` to ``settings.json``."""

    validated = validate_overdrive_mode(mode)
    update_app_settings({"overdrive_mode": validated}, path=path)
    return validated


def write_fan_mode(
    mode: str,
    *,
    path: str | Path | None = None,
    sync_legacy_overdrive: bool = True,
) -> str:
    """Atomically persist the unified 4-tier ``fan_mode`` to ``settings.json``.

    When ``sync_legacy_overdrive`` is True (default), keeps the legacy
    ``overdrive_mode`` key aligned so older surfaces and subsequent reads agree
    (``"overdrive"`` -> ``"max"`` unless already ``"balanced"``; other tiers ->
    ``"off"``).
    """

    validated = validate_fan_mode_setting(mode)
    updates: dict[str, Any] = {"fan_mode": validated}
    if sync_legacy_overdrive:
        if validated == FAN_MODE_OVERDRIVE:
            existing = read_app_settings(path)
            prior_od = (
                normalize_overdrive_mode(existing.raw.get("overdrive_mode"))
                if existing is not None
                else DEFAULT_OVERDRIVE_MODE
            )
            updates["overdrive_mode"] = prior_od if prior_od == "balanced" else "max"
        else:
            updates["overdrive_mode"] = DEFAULT_OVERDRIVE_MODE
    update_app_settings(updates, path=path)
    return validated


def _normalized_id_key(value: str) -> str:
    return value.strip().lower().replace("\\", "/").replace("--", "/")


def remove_model_from_settings(
    identifiers: Iterable[str],
    *,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Remove any matching entries from ``hidden_models`` and ``model_order``.

    No-op when ``settings.json`` does not exist or neither list contains a
    matching identifier, so CLI-only runs never create an unneeded app settings
    file.
    """

    settings_file = app_settings_path(path)
    if not settings_file.exists():
        return {
            "updated": False,
            "removed_from_hidden": [],
            "removed_from_order": [],
        }
    settings = read_app_settings(settings_file)
    if settings is None:
        return {
            "updated": False,
            "removed_from_hidden": [],
            "removed_from_order": [],
        }
    exact_keys: set[str] = set()
    norm_keys: set[str] = set()
    for raw in identifiers:
        if not isinstance(raw, str):
            continue
        cleaned = raw.strip()
        if not cleaned:
            continue
        exact_keys.add(cleaned.lower())
        norm_keys.add(_normalized_id_key(cleaned))
    if not exact_keys:
        return {
            "updated": False,
            "removed_from_hidden": [],
            "removed_from_order": [],
        }

    def _matches(entry: str) -> bool:
        return (
            entry.strip().lower() in exact_keys
            or _normalized_id_key(entry) in norm_keys
        )

    old_hidden = list(settings.hidden_models)
    old_order = list(settings.model_order)
    removed_hidden = [entry for entry in old_hidden if _matches(entry)]
    removed_order = [entry for entry in old_order if _matches(entry)]
    if not removed_hidden and not removed_order:
        return {
            "updated": False,
            "removed_from_hidden": [],
            "removed_from_order": [],
        }
    updates: dict[str, Any] = {}
    if removed_hidden:
        updates["hidden_models"] = [
            entry for entry in old_hidden if not _matches(entry)
        ]
    if removed_order:
        updates["model_order"] = [
            entry for entry in old_order if not _matches(entry)
        ]
    update_app_settings(updates, path=settings_file)
    return {
        "updated": True,
        "removed_from_hidden": removed_hidden,
        "removed_from_order": removed_order,
    }
