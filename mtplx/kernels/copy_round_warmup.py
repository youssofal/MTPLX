"""Build a copy round's kernel pipelines before the first copy round needs them.

A copy round verifies a block of 9 to 25 rows in one forward. Each wide lane that
serves it builds a Metal pipeline the first time it meets a shape: the wide
attention kernel once per window width, a product tile once per input width and
group size. On the Qwen 3.8 27B that is about a second, and it was paid inside
the first rewrite of every server process, where a 512-token answer never earns
it back (16 November 2026, window adense-1116-0843: 137.7 tok/s against 143.4
with the lanes on, although its rounds ran at 520 tok/s against 330 once the
pipelines existed). The server's warm-up calls this module instead. Metal keeps
a built pipeline on disk, so a later server start finds them built (0.04 s for
all of them against 2.7 s the first time, same Mac, same day).

Only pipelines are built. Every launch runs zeros of the served model's widths
and dtype through the dispatch a copy round itself takes, so the lanes that are
switched on are the lanes that get warmed, and nothing here can change an answer.
With no wide lane switched on there is nothing to do: the default routes build
theirs in about a tenth of a second.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .. import nax_verify
from ..attention_context import attention_phase
from ..attention_split import _env_enabled
from ..context_copy import context_copy_block_k, context_copy_probation_k, ladder_widths
from .sdpa_nax_flash_dsplit import sdpa_nax_flash_dsplit_wide

# A product kernel is built per input width and group size; the output count is
# a launch argument, so the fixture keeps one tile of outputs.
_FIXTURE_OUTPUTS = 32
# Keys the attention fixture holds: the capacity from which the verify lanes engage.
_FIXTURE_KEYS = 8192


@dataclass(frozen=True)
class ServedShapes:
    """What a copy round's kernels are specialized on, for the model being served."""

    dtype: mx.Dtype
    # (inputs, group size) of every 4-bit projection.
    products: frozenset[tuple[int, int]]
    # (query heads, key-value heads, head size) of its attention, when it has one.
    attention: tuple[int, int, int] | None
    portable_thresholds: dict[int, int] | None = None


_SERVED: ServedShapes | None = None


def note_served_model(model: Any) -> ServedShapes | None:
    """Remember the served model's shapes (called once, when a model is loaded)."""

    global _SERVED
    _SERVED = None  # A failed read must not warm the previous model's shapes.
    _SERVED = served_shapes(getattr(model, "language_model", model))
    return _SERVED


def served() -> ServedShapes | None:
    """Shapes recorded when the server loaded its current model."""
    return _SERVED


def served_shapes(model: Any) -> ServedShapes | None:
    products: set[tuple[int, int]] = set()
    dtype = None
    attention = None
    attention_dtype = None
    thresholds = None
    for _, module in model.named_modules():
        if isinstance(module, nn.QuantizedLinear):
            # The wide product tiles take 4-bit affine weights (floating scales) only.
            if mx.issubdtype(module.scales.dtype, mx.floating):
                dtype = dtype or module.scales.dtype
            if int(module.bits) == 4 and mx.issubdtype(module.scales.dtype, mx.floating):
                group_size = int(module.group_size)
                products.add((int(module.scales.shape[-1]) * group_size, group_size))
        elif attention is None and hasattr(module, "num_key_value_heads") and hasattr(module, "scale"):
            head_size = round(float(module.scale) ** -2)
            attention = (int(module.num_attention_heads), int(module.num_key_value_heads), head_size)
            thresholds = getattr(module, "_mtplx_portable_thresholds", None)
            projection = getattr(module, "q_proj", None)
            element = getattr(projection, "scales", None)
            if element is None:
                element = getattr(projection, "weight", None)
            if element is not None and mx.issubdtype(element.dtype, mx.floating):
                attention_dtype = element.dtype
    dtype = attention_dtype or dtype
    if dtype is None:
        return None
    return ServedShapes(dtype=dtype, products=frozenset(products), attention=attention, portable_thresholds=thresholds)


def wide_lane_on() -> bool:
    return (
        _env_enabled("MTPLX_NAX_FLASH_WIDE")
        or nax_verify.m16_pipelined_enabled()
        or nax_verify.m32_tile_enabled()
    )


def copy_round_widths() -> tuple[int, ...]:
    """Every verify width a copy round can forward on the wide lanes.

    A full block forwards one of the ladder's widths (9, 13, 17 and 25 at the
    default caps). A block cut short by the token budget, the end of the prompt
    or a grammar forwards any width under its own, and the attention kernel is
    built per width, so every width from the shortest full block's up is warmed.
    """

    full = ladder_widths((context_copy_block_k(), context_copy_probation_k()))
    return tuple(range(min(full), max(full) + 1))


def warm_copy_round_pipelines() -> dict[str, int]:
    """Launch each copy-round kernel once on zeros; returns the launches made.

    Empty when no model was noted or no wide lane is switched on. A launch that
    fails is left for the request that needs it: warming must never stop a server.
    """

    served = _SERVED
    if served is None or not wide_lane_on():
        return {}
    widths = copy_round_widths()
    made = {"products": 0, "attention": 0}
    try:
        made["products"] = _warm_products(served, widths)
        made["attention"] = _warm_attention(served, widths)
    except Exception:  # noqa: BLE001 - a pipeline that cannot be built here is built on demand
        pass
    return made


def _warm_products(served: ServedShapes, widths: tuple[int, ...]) -> int:
    launches = 0
    for inputs, group_size in sorted(served.products):
        layer = nn.QuantizedLinear.from_linear(
            nn.Linear(inputs, _FIXTURE_OUTPUTS, bias=False), group_size=group_size, bits=4
        )
        layer.set_dtype(served.dtype)
        with attention_phase("decode_verify"):
            outputs = [layer(mx.zeros((1, width, inputs), dtype=served.dtype)) for width in widths]
        mx.eval(outputs)
        launches += len(outputs)
    return launches


def _warm_attention(served: ServedShapes, widths: tuple[int, ...]) -> int:
    if served.attention is None or not _env_enabled("MTPLX_NAX_FLASH_WIDE"):
        return 0
    query_heads, kv_heads, head_size = served.attention
    history = mx.zeros((1, kv_heads, _FIXTURE_KEYS, head_size), dtype=served.dtype)
    launches = 0
    for width in widths:
        out = sdpa_nax_flash_dsplit_wide(
            queries=mx.zeros((1, query_heads, width, head_size), dtype=served.dtype),
            keys=history,
            values=history,
            offset=_FIXTURE_KEYS,
            scale=head_size**-0.5,
        )
        if out is not None:  # None: the kernel declined this geometry, as it would in a round
            mx.eval(out)
            launches += 1
    return launches
