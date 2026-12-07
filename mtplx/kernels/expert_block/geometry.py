"""The sizes and packings of a routed expert block, read from the block itself.

Every kernel of this package takes its sizes from a ``Geometry``, so one source
serves any width, expert count, top-k, intermediate size, group size, bit width
and element type the library's quantized products exist for.  A block whose
packs are not the plain affine packs the kernels read is ``Unfit`` (it keeps
the library's launches and the reason is counted); a module that is not a
routed expert block at all is ``NotRouted`` (nothing to count: it is another
lane's, or a dense MLP).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

import mlx.core as mx

#: Element types the library's products are instantiated for and a 16-bit table can index.
DTYPES = (mx.bfloat16, mx.float16)
#: Bit widths the library's affine products exist for.
BITS = (2, 3, 4, 5, 6, 8)


class NotRouted(Exception):
    """The module is not a routed expert block with a shared expert."""


class Unfit(Exception):
    """A routed expert block the kernels cannot read; the message is the reason."""


@dataclass(frozen=True)
class Packing:
    group: int
    bits: int


@dataclass(frozen=True)
class Product:
    """One quantized matrix: ``outputs`` rows of ``inputs`` weights each."""

    inputs: int
    outputs: int
    packing: Packing

    @property
    def words(self) -> int:
        """32-bit words of weights in the matrix."""

        return self.outputs * self.inputs * self.packing.bits // 32

    @property
    def groups(self) -> int:
        """Scales (and biases) in the matrix."""

        return self.outputs * self.inputs // self.packing.group


@dataclass(frozen=True)
class Geometry:
    hidden: int
    experts: int
    top_k: int
    #: Renormalise the kept scores to sum to one.
    norm_topk: bool
    dtype: Any
    router: Product
    shared_gate: Product
    #: The shared expert's gate, up and down matrices.
    shared_in: Product
    shared_up: Product
    shared_down: Product
    #: One routed expert's gate, up and down matrices.
    routed_in: Product
    routed_up: Product
    routed_down: Product

    def __post_init__(self) -> None:
        # A geometry keys every kernel and plan lookup of an eager forward (forty a token in plain
        # decode): hash it once.
        object.__setattr__(self, "_key", hash(tuple(getattr(self, name) for name in self.__dataclass_fields__)))

    def __hash__(self) -> int:
        return self._key

    @property
    def inter(self) -> int:
        return self.routed_in.outputs

    @property
    def shared_inter(self) -> int:
        return self.shared_in.outputs

    def proof_shape(self) -> dict:
        """Identify every independently packed projection in a reusable first-use proof."""
        shape = {}
        for field in fields(self):
            value = getattr(self, field.name)
            shape[field.name] = asdict(value) if isinstance(value, Product) else value
        shape["dtype"] = str(self.dtype)
        return shape

    def describe(self) -> str:
        packs = {
            "router": self.router,
            "shared gate": self.shared_gate,
            "shared": self.shared_down,
            "routed": self.routed_down,
        }
        bits = ", ".join(f"{name} {p.packing.bits}-bit/{p.packing.group}" for name, p in packs.items())
        return (
            f"{self.hidden} wide, {self.experts} experts, top {self.top_k}, "
            f"intermediate {self.inter} (shared {self.shared_inter}), {bits}"
        )


def dense_product(module: Any, name: str) -> Product:
    """Describe an affine quantized matrix with one set of output rows."""
    return _product(module, name, experts=None)


def _product(module: Any, what: str, *, experts: int | None) -> Product:
    """The pack of a quantized linear layer (``experts`` of them for a routed one)."""

    mode = str(getattr(module, "mode", "affine"))
    if mode != "affine":
        raise Unfit(f"{what} is quantized in {mode!r} mode (affine required)")
    if module.get("lut4_weight") is not None or hasattr(module, "lut4_weight"):
        raise Unfit(f"{what} stores lut4_weight (non-affine pack)")
    weight, scales, biases = module.get("weight"), module.get("scales"), module.get("biases")
    if weight is None or scales is None:
        raise Unfit(f"{what} is not an affine quantized pack")
    if biases is None:
        raise Unfit(f"{what} has biases=None (scale-only non-affine pack)")
    if "bias" in module:
        raise Unfit(f"{what} has a bias")
    group, bits = int(module.group_size), int(module.bits)
    if bits not in BITS:
        raise Unfit(f"{what} is {bits}-bit")
    lead = () if experts is None else (experts,)
    if weight.dtype != mx.uint32 or weight.ndim != len(lead) + 2 or tuple(weight.shape[:-2]) != lead:
        raise Unfit(f"{what} has weights of shape {tuple(weight.shape)}")
    outputs = int(weight.shape[-2])
    inputs = int(scales.shape[-1]) * group
    if tuple(scales.shape) != (*lead, outputs, inputs // group) or tuple(module.biases.shape) != tuple(scales.shape):
        raise Unfit(f"{what} has scales of shape {tuple(scales.shape)}")
    if int(weight.shape[-1]) * 32 != inputs * bits:
        raise Unfit(f"{what} packs {int(weight.shape[-1])} words a row for {inputs} inputs at {bits} bits")
    if scales.dtype != module.biases.dtype:
        raise Unfit(f"{what} has scales and biases of two types")
    return Product(inputs, outputs, Packing(group, bits))


def of_block(block: Any) -> Geometry:
    """The geometry of a routed expert block, or ``NotRouted`` / ``Unfit``."""

    routed, shared = getattr(block, "switch_mlp", None), getattr(block, "shared_expert", None)
    router, shared_gate = getattr(block, "gate", None), getattr(block, "shared_expert_gate", None)
    parts = [router, shared_gate]
    for owner in (routed, shared):
        parts.extend(getattr(owner, name, None) for name in ("gate_proj", "up_proj", "down_proj"))
    if any(part is None or not hasattr(part, "get") for part in parts) or not hasattr(block, "top_k"):
        raise NotRouted()
    if getattr(block, "sharding_group", None) is not None:
        raise Unfit("the block is split across devices")
    if not hasattr(router, "bits"):
        raise Unfit("the router is not a quantized pack")
    router_p = _product(router, "the router", experts=None)
    experts, hidden = router_p.outputs, router_p.inputs
    gate_p = _product(shared_gate, "the shared expert's gate", experts=None)
    shared_in = _product(shared.gate_proj, "the shared expert's gate projection", experts=None)
    shared_up = _product(shared.up_proj, "the shared expert's up projection", experts=None)
    shared_down = _product(shared.down_proj, "the shared expert's down projection", experts=None)
    routed_in = _product(routed.gate_proj, "the routed gate projection", experts=experts)
    routed_up = _product(routed.up_proj, "the routed up projection", experts=experts)
    routed_down = _product(routed.down_proj, "the routed down projection", experts=experts)
    dtype = router.scales.dtype
    if dtype not in DTYPES:
        raise Unfit(f"the packs are {dtype}")
    for part in parts:
        if part.scales.dtype != dtype:
            raise Unfit("the packs' scales are of several types")
    top_k = int(block.top_k)
    shapes_ok = (
        gate_p.outputs == 1
        and gate_p.inputs == hidden
        and (shared_in.inputs, shared_up.inputs, shared_up.outputs) == (hidden, hidden, shared_in.outputs)
        and (shared_down.inputs, shared_down.outputs) == (shared_in.outputs, hidden)
        and (routed_in.inputs, routed_up.inputs, routed_up.outputs) == (hidden, hidden, routed_in.outputs)
        and (routed_down.inputs, routed_down.outputs) == (routed_in.outputs, hidden)
    )
    if not shapes_ok:
        raise Unfit("the block's matrices do not chain")
    if not 0 < top_k <= experts:
        raise Unfit(f"top {top_k} of {experts} experts")
    return Geometry(
        hidden=hidden,
        experts=experts,
        top_k=top_k,
        norm_topk=bool(getattr(block, "norm_topk_prob", False)),
        dtype=dtype,
        router=router_p,
        shared_gate=gate_p,
        shared_in=shared_in,
        shared_up=shared_up,
        shared_down=shared_down,
        routed_in=routed_in,
        routed_up=routed_up,
        routed_down=routed_down,
    )


def pack(module: Any) -> tuple[mx.array, mx.array, mx.array]:
    """The three arrays of a quantized layer, in the order every kernel takes them."""

    mode = str(getattr(module, "mode", "affine"))
    if mode != "affine" or hasattr(module, "lut4_weight") or module.get("lut4_weight") is not None:
        raise Unfit(f"pack() requires affine mode, got {mode!r}")
    if module.get("biases") is None:
        raise Unfit("pack() requires non-None biases (scale-only pack rejected)")
    return module["weight"], module["scales"], module["biases"]


__all__ = ["BITS", "DTYPES", "Geometry", "NotRouted", "Packing", "Product", "Unfit", "of_block", "pack"]
