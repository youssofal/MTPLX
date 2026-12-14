"""The block's two activations at every 16-bit input, made by the library itself.

An expert's activation ``silu(gate) * up`` and the shared expert's gate
``sigmoid(logit) * value`` are functions of one 16-bit value times a second
operand.  A kernel of ours reads the first factor from a table and does the
one multiply, so the factor is whatever this GPU's library computes, at every
input, and no exponential is evaluated in our kernels.

The gate has two tables.  Inside a compiled graph the library fuses the
sigmoid with the multiply that follows it and that lowering differs from the
standalone sigmoid at some inputs; an eager forward runs the standalone one.
``check`` compares each table with the stock expression in its own context at
all 65,536 inputs.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

import mlx.core as mx

#: Where a forward runs: traced into a compiled graph, or launched op by op.
COMPILED, EAGER = "compiled", "eager"
CONTEXTS = (COMPILED, EAGER)


def run(context: str, fn, *args):
    """``fn(*args)`` evaluated the way ``context`` runs a forward."""

    out = (mx.compile(fn) if context == COMPILED else fn)(*args)
    mx.eval(out)
    return out


def _values(dtype) -> mx.array:
    return mx.view(mx.arange(1 << 16, dtype=mx.uint32).astype(mx.uint16), dtype)


def _stock_activation(gate: mx.array, up: mx.array) -> mx.array:
    from mlx_lm.models.activations import swiglu

    return swiglu(gate, up)


def _stock_gate(logit: mx.array, value: mx.array) -> mx.array:
    return mx.sigmoid(logit) * value


_CACHED_ACTIVATION: dict[str, dict[Any, mx.array]] = {}
_CACHED_GATE: dict[str, dict[tuple[Any, str], mx.array]] = {}


def cached_tables() -> list[mx.array]:
    """Return already-built activation/gate lookup tables for the active device without creating new ones."""

    device = str(mx.default_device())
    return [
        *_CACHED_ACTIVATION.get(device, {}).values(),
        *_CACHED_GATE.get(device, {}).values(),
    ]


@lru_cache(maxsize=None)
def _activation(dtype, device: str) -> mx.array:
    table = _stock_activation(_values(dtype), mx.ones((1 << 16,), dtype=dtype))
    mx.eval(table)
    _CACHED_ACTIVATION.setdefault(device, {})[dtype] = table
    return table


def activation(dtype) -> mx.array:
    """``silu(gate)`` as the expert activation computes it, at every input of ``dtype``."""

    return _activation(dtype, str(mx.default_device()))


def _clear_activation() -> None:
    _activation.cache_clear()
    _CACHED_ACTIVATION.clear()


activation.cache_clear = _clear_activation  # type: ignore[attr-defined]
activation.cache_info = _activation.cache_info  # type: ignore[attr-defined]


@lru_cache(maxsize=None)
def _gate(dtype, context: str, device: str) -> mx.array:
    table = run(context, _stock_gate, _values(dtype), mx.ones((1 << 16,), dtype=dtype))
    _CACHED_GATE.setdefault(device, {})[(dtype, context)] = table
    return table


def gate(dtype, context: str) -> mx.array:
    """``sigmoid(logit)`` as ``context`` lowers the shared expert's gate, at every input."""

    return _gate(dtype, context, str(mx.default_device()))


def _clear_gate() -> None:
    _gate.cache_clear()
    _CACHED_GATE.clear()


gate.cache_clear = _clear_gate  # type: ignore[attr-defined]
gate.cache_info = _gate.cache_info  # type: ignore[attr-defined]


def _differs(want: mx.array, got: mx.array) -> bool:
    nan = mx.logical_or(mx.isnan(want.astype(mx.float32)), mx.isnan(got.astype(mx.float32)))
    equal = mx.view(want, mx.uint16) == mx.view(got, mx.uint16)
    return not bool(mx.all(mx.logical_or(equal, nan)).item())


@lru_cache(maxsize=None)
def _check(dtype, device: str) -> Optional[str]:
    values = _values(dtype)
    # A second operand that visits every value too, out of step with the first.
    other = mx.view(((mx.arange(1 << 16, dtype=mx.uint32) * 40503) % (1 << 16)).astype(mx.uint16), dtype)
    finite = mx.abs(other.astype(mx.float32)) < float("inf")
    other = mx.where(finite, other, mx.ones_like(other))

    def by_table(table: mx.array) -> mx.array:
        return (table.astype(mx.float32) * other.astype(mx.float32)).astype(dtype)

    for context in CONTEXTS:
        if _differs(run(context, _stock_activation, values, other), by_table(activation(dtype))):
            return f"the expert activation is not a table lookup and a multiply here ({context})"
        if _differs(run(context, _stock_gate, values, other), by_table(gate(dtype, context))):
            return f"the shared expert's gate is not a table lookup and a multiply here ({context})"
    return None


def check(dtype) -> Optional[str]:
    """None when a table lookup and one multiply give the stock expression's bits everywhere."""

    return _check(dtype, str(mx.default_device()))


check.cache_clear = _check.cache_clear  # type: ignore[attr-defined]
check.cache_info = _check.cache_info  # type: ignore[attr-defined]


__all__ = ["COMPILED", "CONTEXTS", "EAGER", "activation", "cached_tables", "check", "gate", "run"]
