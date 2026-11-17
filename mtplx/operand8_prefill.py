"""The dial's 8-bit operands on the projections a prompt chunk spends its time in.

Installed only when the server's resolved precision has ``operand_bits == 8``
(the Speed position, on a Mac with tensor units, for a family listed in
``precision.OPERAND_INT8_FAMILIES``); Quality, the default, never reaches this
module. The projections that carry most of a prompt chunk's arithmetic (the
recurrent layers' input and output projections, the attention projections and
the shared expert's three) run their prefill-width products through
``kernels/qmm_operand8.py``: the activations rounded to 8 bits per row and
weight group, the 4-bit weights as stored.

Left at 16 bits, as the 8-bit prompt-reading paths elsewhere leave them: the
routers and the shared-expert gate (they decide which experts run), the
recurrent layers' tiny gate projections, the head, the routed experts, the
draft head and the vision tower; and every forward narrower than 64 rows
(decode and verify are bound by bytes, where 8-bit operands buy nothing).
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn

#: Projection names (the last two parts of a module path) that take 8-bit operands.
_SELECTED = frozenset(
    {
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.out_proj",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "shared_expert.gate_proj",
        "shared_expert.up_proj",
        "shared_expert.down_proj",
    }
)
_EXCLUDED_PARTS = ("mtp", "vision", "visual", "lm_head", "embed")


def _prefill_phase() -> bool:
    from mtplx.attention_context import current_attention_phase

    return current_attention_phase() == "prefill"


class Operand8QuantizedLinear(nn.QuantizedLinear):
    """A 4-bit linear whose prompt-width products take 8-bit activation operands."""

    def __call__(self, x: mx.array) -> mx.array:
        from mtplx.kernels import qmm_operand8

        weight, scales, biases = self["weight"], self["scales"], self.get("biases")
        if _prefill_phase() and qmm_operand8.applies(
            x, weight, scales, biases,
            group_size=self.group_size, bits=self.bits, mode=getattr(self, "mode", "affine"),
        ):
            y = qmm_operand8.quantized_matmul(x, weight, scales, biases, group_size=self.group_size, bits=self.bits)
            if "bias" in self:
                y = y + self["bias"]
            return y
        return super().__call__(x)


def selected(path: str, module: Any) -> bool:
    if type(module) is not nn.QuantizedLinear:
        return False
    if any(part in path for part in _EXCLUDED_PARTS):
        return False
    tail = ".".join(path.split(".")[-2:])
    if tail not in _SELECTED:
        return False
    return int(getattr(module, "bits", 0)) == 4 and getattr(module, "mode", "affine") == "affine"


def install(model: Any) -> dict[str, Any]:
    """Give the selected projections of ``model`` 8-bit prompt-width operands.
    A class swap only (the parameters stay as loaded). Returns a count."""

    from mtplx.kernels import qmm_operand8

    if not qmm_operand8.available():
        return {"installed": 0, "reason": "no_tensor_units_or_switched_off"}
    swapped = 0
    for path, module in model.named_modules():
        if selected(path, module):
            module.__class__ = Operand8QuantizedLinear
            swapped += 1
    return {"installed": swapped}


__all__ = ["Operand8QuantizedLinear", "install", "selected"]
