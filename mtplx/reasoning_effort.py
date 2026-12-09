"""Canonical MTPLX reasoning-effort vocabulary shared by CLI and server code.

Each model family declares the subset it supports through its
``ReasoningCodec.effort_levels``, and that subset is exactly what the app's
effort picker renders. Every *writing* surface — serve/CLI argparse,
``mtplx config set``, and the live-settings POST — must therefore accept this
whole vocabulary and leave the per-family narrowing to the one place that
knows which model is loaded (``_reasoning_effort_for_state``).

Surfaces that inline their own list go stale the moment a family ships a new
level. That is how 2.7.0 shipped with Qwen 3.8's ``xhigh`` bouncing back to
``medium``: the request path knew the level, the live-settings coercer did
not, and because that POST is all-or-nothing the app's whole settings payload
was rejected.

``_OPENAI_EFFORT_ALIASES`` widens only what arrives over the wire. The CLI
gates ``--reasoning-effort`` on ``REASONING_EFFORT_CHOICES`` through argparse
``choices`` and ``mtplx config set`` compares against the same tuple, so an
alias never reaches either; the canonical vocabulary is unchanged.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

_LOG = logging.getLogger(__name__)


# Ordered low to high.
REASONING_EFFORT_LEVELS = ("low", "medium", "high", "xhigh")
# "auto" is not a level; it means "use the loaded family's default_effort".
REASONING_EFFORT_AUTO = "auto"
REASONING_EFFORT_CHOICES = (REASONING_EFFORT_AUTO, *REASONING_EFFORT_LEVELS)

# Released Qwen4 / Qwen4 MoE effort ladder (ordered off to xhigh).
# Notice "medium" is absent from Qwen4's native ladder; client defaults that
# send "medium" map visibly to "high" via resolve_qwen4_reasoning_effort.
QWEN4_EFFORT_LEVELS = ("off", "low", "high", "xhigh")
QWEN4_DEFAULT_EFFORT = "high"

_QWEN4_OFF_ALIASES = frozenset({"off", "none", "disable", "disabled"})
_QWEN4_FAMILIES = frozenset({"qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"})

# OpenAI's off-ish effort values, which clients hardcode and give the user no
# way to change: Cherry Studio's translate pane sends one of these on every
# request and has no effort picker, so the whole pane 400s against MTPLX.
# None of them can mean "no reasoning" here -- that is `reasoning: off` or
# chat_template_kwargs.enable_thinking -- and this field can only answer with
# a level, so they resolve to the lowest one rather than rejecting the
# request. Junk values still raise.
_OPENAI_EFFORT_ALIASES = {
    **{
        alias: REASONING_EFFORT_LEVELS[0]
        for alias in ("minimal", "none", "off", "disable", "disabled")
    },
    "max": REASONING_EFFORT_LEVELS[-1],
}


@dataclass(frozen=True)
class ResolvedQwen4Effort:
    """Resolved Qwen4 reasoning effort and non-conflicting render kwargs."""

    effort: str
    enable_thinking: bool
    mapped_from: str | None = None
    note: str | None = None
    template_kwargs: dict[str, Any] = field(default_factory=dict)

    @property
    def system_directive(self) -> str:
        return f"Reasoning effort is set to {self.effort}."


def normalize_reasoning_effort(
    value: Any, *, default: str = REASONING_EFFORT_AUTO
) -> str:
    raw = str(value or default).strip().lower()
    effort = _OPENAI_EFFORT_ALIASES.get(raw, raw)
    if raw == "max":
        _LOG.info("Mapped requested reasoning_effort 'max' to %r.", effort)
    if effort not in REASONING_EFFORT_CHOICES:
        raise ValueError(
            "reasoning_effort must be one of: " + ", ".join(REASONING_EFFORT_CHOICES)
        )
    return effort


def resolve_qwen4_reasoning_effort(
    reasoning_effort: Any = None,
    enable_thinking: bool | None = None,
    *,
    default: str = QWEN4_DEFAULT_EFFORT,
    strict: bool = False,
    log: Callable[[str], None] | None = None,
) -> ResolvedQwen4Effort:
    """Resolve Qwen4's ``{xhigh, high, low, off}`` ladder cleanly.

    * Maps ``medium`` -> ``high`` with a visible log/receipt note so coding
      agent clients (such as Pi and Codex) that default to ``medium`` never
      crash or silently degrade.
    * Maps ``none`` / ``disable`` / ``disabled`` / ``off`` -> ``off``,
      ``minimal`` -> ``low``, and ``max`` -> ``xhigh``.
    * Never emits conflicting ``enable_thinking`` + ``reasoning_effort`` keys
      together: ``template_kwargs`` carries only ``{"reasoning_effort": effort}``.
    """

    default_norm = str(default or QWEN4_DEFAULT_EFFORT).strip().lower()
    if default_norm not in QWEN4_EFFORT_LEVELS:
        default_norm = QWEN4_DEFAULT_EFFORT

    raw = (
        None
        if reasoning_effort is None
        else str(reasoning_effort).strip().lower() or None
    )
    if raw == REASONING_EFFORT_AUTO:
        raw = None

    mapped_from: str | None = None
    notes: list[str] = []

    if raw is None:
        effort = "off" if enable_thinking is False else default_norm
    elif raw in QWEN4_EFFORT_LEVELS:
        effort = raw
    elif raw == "medium":
        effort = "high"
        mapped_from = "medium"
        notes.append(
            "Qwen4 reasoning_effort ladder is {xhigh, high, low, off}; "
            "mapped requested 'medium' to 'high'."
        )
    elif raw in _QWEN4_OFF_ALIASES:
        effort = "off"
        if raw != "off":
            mapped_from = raw
            notes.append(f"Mapped requested reasoning_effort {raw!r} to 'off'.")
    elif raw == "minimal":
        effort = "low"
        mapped_from = "minimal"
        notes.append("Mapped requested reasoning_effort 'minimal' to 'low'.")
    elif raw == "max":
        effort = "xhigh"
        mapped_from = "max"
        notes.append("Mapped requested reasoning_effort 'max' to 'xhigh'.")
    else:
        raise ValueError(
            f"Unsupported Qwen4 reasoning_effort {reasoning_effort!r}; "
            f"expected one of {', '.join(QWEN4_EFFORT_LEVELS)} (or 'auto'/'medium')."
        )

    # Resolve enable_thinking vs reasoning_effort without emitting contradictory kwargs.
    if enable_thinking is False and effort != "off":
        conflict = (
            f"Conflicting enable_thinking=False with reasoning_effort={raw!r}; "
            "resolved to reasoning_effort='off' (without emitting conflicting enable_thinking)."
        )
        if strict:
            raise ValueError(conflict)
        mapped_from = mapped_from or raw
        effort = "off"
        notes.append(conflict)
    elif enable_thinking is True and effort == "off":
        conflict = (
            f"Conflicting enable_thinking=True with reasoning_effort={raw!r}; "
            f"resolved to reasoning_effort={default_norm!r}."
        )
        if strict:
            raise ValueError(conflict)
        mapped_from = mapped_from or raw
        effort = default_norm
        notes.append(conflict)

    note = " ".join(notes) if notes else None
    if note:
        if log is not None:
            log(note)
        else:
            _LOG.info("[qwen4-reasoning-effort] %s", note)

    return ResolvedQwen4Effort(
        effort=effort,
        enable_thinking=(effort != "off"),
        mapped_from=mapped_from,
        note=note,
        template_kwargs={"reasoning_effort": effort},
    )


def effort_aware_prefix_anchor_key(
    base_key: str,
    *,
    family: str | None,
    effort: str | None,
) -> str:
    """Scope prefix-cache anchor keys by effective reasoning effort on Qwen4.

    Qwen4 places ``Reasoning effort is set to <effort>.`` near the very start
    of the system message (around token 5), so two requests with different
    effective efforts never share a KV prefix.
    """

    fam = str(family or "").strip().lower()
    if fam in _QWEN4_FAMILIES or fam.startswith("qwen4"):
        eff = str(effort or QWEN4_DEFAULT_EFFORT).strip().lower() or QWEN4_DEFAULT_EFFORT
        return f"{base_key}::effort={eff}"
    return base_key
