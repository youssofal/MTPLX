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
from typing import Optional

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


_CACHED: dict[int, mx.array] = {}


def _remember(table: mx.array) -> mx.array:
    _CACHED[id(table)] = table
    return table


def cached_tables() -> list[mx.array]:
    """Return already-built activation/gate lookup tables without creating new ones."""

    return list(_CACHED.values())


@lru_cache(maxsize=None)
def activation(dtype) -> mx.array:
    """``silu(gate)`` as the expert activation computes it, at every input of ``dtype``."""

    table = _stock_activation(_values(dtype), mx.ones((1 << 16,), dtype=dtype))
    mx.eval(table)
    return _remember(table)


@lru_cache(maxsize=None)
def gate(dtype, context: str) -> mx.array:
    """``sigmoid(logit)`` as ``context`` lowers the shared expert's gate, at every input."""

    table = run(context, _stock_gate, _values(dtype), mx.ones((1 << 16,), dtype=dtype))
    return _remember(table)


def _differs(want: mx.array, got: mx.array) -> bool:
    nan = mx.logical_or(mx.isnan(want.astype(mx.float32)), mx.isnan(got.astype(mx.float32)))
    equal = mx.view(want, mx.uint16) == mx.view(got, mx.uint16)
    return not bool(mx.all(mx.logical_or(equal, nan)).item())


@lru_cache(maxsize=None)
def check(dtype) -> Optional[str]:
    """None when a table lookup and one multiply give the stock expression's bits everywhere."""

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


__all__ = ["COMPILED", "CONTEXTS", "EAGER", "activation", "cached_tables", "check", "gate", "run"]
