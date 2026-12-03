"""How a Flash-Next expert block is packed, as the expert-lane kernels see it.

The expert-block kernels (``qwen4_m4_routed_glu``, ``qwen4_m4_routed_down``,
``qwen4_m4_route``, ``moe_shared``, ``moe_rows``) transcribe MLX's own
quantized products, and a product's arithmetic depends on its packing.  Two
packings ship:

* Optimized Speed: routed experts 4-bit group 32; shared expert and its gate
  8-bit group 64;
* Bare Speed: routed experts 4-bit group 64; shared expert and its gate 4-bit
  group 64 (its draft head keeps 4-bit group 32 experts beside them).

The router is 8-bit group 64 in both.  A block's packing is the pair
``(routed group size, shared bits)``; every kernel is built for one pair, and
a block whose packs are anything else keeps the stock block.
"""

from __future__ import annotations

from typing import Any, NamedTuple


class ExpertPacking(NamedTuple):
    #: Group size of the routed experts' 4-bit packs (gate, up and down).
    routed_group: int
    #: Width of the shared expert's group-64 packs and of its gate.
    shared_bits: int


OPTIMIZED_SPEED = ExpertPacking(32, 8)
BARE_SPEED = ExpertPacking(64, 4)
ROUTED_GROUPS = (32, 64)
SHARED_BITS = (8, 4)
SHARED_GROUP = 64
ROUTER_BITS = 8
ROUTER_GROUP = 64


def supported(packing: ExpertPacking) -> bool:
    return packing.routed_group in ROUTED_GROUPS and packing.shared_bits in SHARED_BITS


def of_block(block: Any) -> ExpertPacking:
    """The block's packing, read from its owners; ValueError when no kernel serves it."""

    routed = getattr(block, "switch_mlp", None)
    shared = getattr(block, "shared_expert", None)
    try:
        packing = ExpertPacking(int(routed.group_size), int(shared.bits))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"the expert block's packing is not readable ({type(exc).__name__}: {exc})") from exc
    if not supported(packing):
        raise ValueError(
            f"routed experts at group {packing.routed_group} with a {packing.shared_bits}-bit shared expert "
            f"is not a packing the expert lane serves (routed groups {ROUTED_GROUPS}, shared bits {SHARED_BITS})"
        )
    return packing


def suffix(packing: ExpertPacking) -> str:
    """Kernel-name suffix: empty for Optimized Speed's (the shipped names), else ``_g64_s4`` and so on."""

    if packing == OPTIMIZED_SPEED:
        return ""
    return f"_g{packing.routed_group}_s{packing.shared_bits}"


__all__ = [
    "BARE_SPEED",
    "ExpertPacking",
    "OPTIMIZED_SPEED",
    "ROUTED_GROUPS",
    "ROUTER_BITS",
    "ROUTER_GROUP",
    "SHARED_BITS",
    "SHARED_GROUP",
    "of_block",
    "suffix",
    "supported",
]
