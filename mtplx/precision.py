"""The speed and quality dial: three positions over two engine parts.

    position    attention history    wide matrix operands    output
    quality     16-bit               16-bit                  the pack's own
    balanced     8-bit               16-bit                  lossy
    speed        8-bit                8-bit                  lossy

A position is a preset. The engine never sees one: it sees the ``Precision``
the position resolves to for one model on one Mac, and a part only moves where
the engine has a route for it there. So the same position can mean less on a
smaller machine (no tensor units on M1 to M4: Speed resolves to Balanced) or on
a model whose attention has no 8-bit history route (Flash-Next: Balanced
resolves to Quality), and the answer says so instead of pretending.

Quality is the default everywhere. A lossy precision is reached only by the
user choosing it, and it is part of a conversation's cache identity: history
read at one precision is never continued at another.

Exact speedups (the Metal engine, a block drafter, deeper MTP) are not on the
dial. They are on wherever they win.

This module is data and resolution only, with no MLX import, so the CLI, the
app's settings probe and the server can all ask it the same question.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from .backends.descriptors import (
    BackendDescriptor,
    kv_quant_policy_for_model,
    model_family_from_inspection,
)


class Position(str, Enum):
    QUALITY = "quality"
    BALANCED = "balanced"
    SPEED = "speed"


DEFAULT_POSITION = Position.QUALITY

# Paged-KV storage mode for each history width (``--kv-quant``'s vocabulary).
_KV_QUANTIZATION = {16: "off", 8: "q8", 4: "q4"}


@dataclass(frozen=True)
class Precision:
    """What the engine runs. 16 means the pack's own half precision."""

    history_bits: int = 16
    operand_bits: int = 16

    @classmethod
    def served(cls, kv_quantization: str, operand_bits: int = 16) -> "Precision":
        """The precision a running server has, from its history storage mode."""

        history = {mode: bits for bits, mode in _KV_QUANTIZATION.items()}
        return cls(history_bits=history[kv_quantization], operand_bits=operand_bits)

    @property
    def lossless(self) -> bool:
        return self.history_bits == 16 and self.operand_bits == 16

    @property
    def kv_quantization(self) -> str:
        return _KV_QUANTIZATION[self.history_bits]

    @property
    def identity(self) -> str:
        """This precision's share of a conversation's cache identity.

        Empty when lossless, so every conversation banked before the dial
        existed keeps the identity it was written with.
        """

        return "" if self.lossless else f"h{self.history_bits}o{self.operand_bits}"


PRESETS: dict[Position, Precision] = {
    Position.QUALITY: Precision(),
    Position.BALANCED: Precision(history_bits=8),
    Position.SPEED: Precision(history_bits=8, operand_bits=8),
}

# Families whose wide matrix products have an 8-bit operand kernel on the
# tensor units. A family enters with the scored row that shows the kernel at
# 1.5 times the 16-bit rate or better at the model's real shapes; under that
# it stays a prototype and Speed keeps resolving to Balanced.
OPERAND_INT8_FAMILIES: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Capability:
    """The widths the engine can run for one model on one Mac."""

    family: str
    history_bits: tuple[int, ...] = (16,)
    operand_bits: tuple[int, ...] = (16,)

    def clamp(self, wanted: Precision) -> Precision:
        return Precision(
            history_bits=_nearest_at_or_above(wanted.history_bits, self.history_bits),
            operand_bits=_nearest_at_or_above(wanted.operand_bits, self.operand_bits),
        )


def _nearest_at_or_above(wanted: int, available: tuple[int, ...]) -> int:
    """The narrowest available width that is not narrower than asked for."""

    return min(bits for bits in available if bits >= wanted)


def capability_for_model(
    model_ref: str | None = None,
    inspection: dict[str, Any] | None = None,
    descriptor: BackendDescriptor | None = None,
    *,
    tensor_units: bool,
) -> Capability:
    """What this model can run on a Mac with or without tensor units.

    History widths come from the family's KV policy, the one table that says
    which attention has a validated quantized-cache route. Eight-bit operands
    exist only on tensor units: the ordinary GPU pipe computes them in half
    precision, which costs the accuracy and returns no rate.
    """

    family = model_family_from_inspection(
        inspection, model_ref=model_ref, descriptor=descriptor
    )
    kv_policy = kv_quant_policy_for_model(model_ref, inspection, descriptor)
    quantized = kv_policy.modes if kv_policy.supported else ()
    history = tuple(
        bits
        for bits, mode in _KV_QUANTIZATION.items()
        if bits == 16 or mode in quantized
    )
    operands = (16, 8) if tensor_units and family in OPERAND_INT8_FAMILIES else (16,)
    return Capability(family=family, history_bits=history, operand_bits=operands)


@dataclass(frozen=True)
class Resolved:
    """One position on one model and Mac.

    ``effective`` is the lowest position that runs the same precision, so a
    surface can say "Speed equals Balanced on this Mac" from one comparison.
    """

    requested: Position
    effective: Position
    precision: Precision

    @property
    def does_something(self) -> bool:
        return self.requested == self.effective

    def to_dict(self) -> dict[str, Any]:
        """The fields a request-log row and a settings probe carry."""

        return {
            "precision": self.requested.value,
            "precision_effective": self.effective.value,
            "history_bits": self.precision.history_bits,
            "operand_bits": self.precision.operand_bits,
            "lossless": self.precision.lossless,
        }


def parse_position(value: object | None) -> Position:
    """A flag, setting or request value as a position; nothing means Quality."""

    text = str(value or "").strip().lower()
    if not text:
        return DEFAULT_POSITION
    try:
        return Position(text)
    except ValueError:
        choices = ", ".join(position.value for position in Position)
        raise ValueError(
            f"unknown precision {value!r}; expected one of: {choices}"
        ) from None


def resolve(position: Position, capability: Capability) -> Resolved:
    precision = capability.clamp(PRESETS[position])
    effective = next(
        lower for lower in Position if capability.clamp(PRESETS[lower]) == precision
    )
    return Resolved(requested=position, effective=effective, precision=precision)


def positions(capability: Capability) -> tuple[Resolved, ...]:
    """Every position for this model and Mac, in dial order."""

    return tuple(resolve(position, capability) for position in Position)
