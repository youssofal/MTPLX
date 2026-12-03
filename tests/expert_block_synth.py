"""Routed expert blocks with random weights, at any size and packing, for bit-identity tests.

The block is the model library's own (``Qwen3NextSparseMoeBlock``), quantized
the way a pack is: the router and the shared expert's gate at one bit width,
the experts at another.  No pack is loaded.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
from mlx import nn


def make_block(
    hidden: int = 1024,
    experts: int = 64,
    top_k: int = 8,
    inter: int = 512,
    *,
    shared_inter: int | None = None,
    bits: int = 4,
    router_bits: int = 8,
    group: int = 64,
    dtype=mx.bfloat16,
    norm_topk: bool = True,
    seed: int = 0,
):
    from mlx_lm.models.qwen3_next import Qwen3NextSparseMoeBlock

    args = SimpleNamespace(
        hidden_size=hidden,
        moe_intermediate_size=inter,
        shared_expert_intermediate_size=inter if shared_inter is None else shared_inter,
        norm_topk_prob=norm_topk,
        num_experts=experts,
        num_experts_per_tok=top_k,
    )
    mx.random.seed(seed)
    block = Qwen3NextSparseMoeBlock(args)
    block.set_dtype(dtype)

    def packing(path, module):
        if not hasattr(module, "to_quantized"):
            return False
        return {"group_size": group, "bits": router_bits if path in ("gate", "shared_expert_gate") else bits}

    nn.quantize(block, class_predicate=packing)
    mx.eval(block.parameters())
    return block


class Layer:
    """What the lane reads of a decoder layer: its expert block."""

    def __init__(self, block):
        self.mlp = block


def make_model(blocks):
    """A stand-in with the trunk's layer list where a loaded model keeps it."""

    return SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=[Layer(b) for b in blocks])))
