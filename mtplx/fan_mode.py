"""Canonical MTPLX fan-mode values shared by CLI and server code."""

from __future__ import annotations

from typing import Any


FAN_MODE_DEFAULT = "default"
FAN_MODE_SMART = "smart"
FAN_MODE_MAX = "max"
FAN_MODE_OVERDRIVE = "overdrive"
FAN_MODES = (FAN_MODE_DEFAULT, FAN_MODE_SMART, FAN_MODE_MAX, FAN_MODE_OVERDRIVE)
FAN_MODE_CHOICES = FAN_MODES


def normalize_fan_mode(value: Any, *, default: str = FAN_MODE_DEFAULT) -> str:
    raw = str(value if value is not None else default).strip().lower()
    if raw in {"", "default", "auto", "apple", "apple-default", "system"}:
        return FAN_MODE_DEFAULT
    if raw in {"smart", "request", "request-scoped"}:
        return FAN_MODE_SMART
    if raw in {"max", "maximum", "performance", "sustained-max"}:
        return FAN_MODE_MAX
    if raw in {"overdrive", "od"}:
        return FAN_MODE_OVERDRIVE
    raise ValueError("fan mode must be default, smart, max, or overdrive")


def fan_mode_requires_max_fans(value: Any) -> bool:
    """True when the canonical cooling tier pins fans at 100% RPM."""
    return normalize_fan_mode(value) in {FAN_MODE_MAX, FAN_MODE_OVERDRIVE}


def fan_mode_from_args(args: Any) -> str:
    """The mode a command runs with. ``None`` means nobody chose one: Smart."""
    chosen = getattr(args, "fan_mode", FAN_MODE_DEFAULT)
    if bool(getattr(args, "max", False)):
        if normalize_fan_mode(chosen) not in {FAN_MODE_DEFAULT, FAN_MODE_MAX}:
            raise ValueError("--max cannot be combined with --fan-mode")
        return FAN_MODE_MAX
    return FAN_MODE_SMART if chosen is None else normalize_fan_mode(chosen)
