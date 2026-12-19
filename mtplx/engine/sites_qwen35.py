"""The replay site of the Qwen 3.5 and 3.6 verify forward (first: the 35B-A3B).

The generic compiled verify bank (``graphbank.CompiledVerifyBank``) makes a
verify forward of these models a pure function of arrays: the token rows, the
rotary delta of an image request, and every state leaf of the trunk's cache
(a full-attention layer's keys, values and offset; a recurrent layer's
convolution tail and state). That function is fixed-shape for a width and a
bank capacity, so it is a replay site exactly like Flash-Next's fixed-width
step: recorded from what MLX launches, checked bit for bit at first use, and
from then on replayed by the native executor while the MLX function is not
called. The bank's own routing, promotion and fallbacks stay what they are.

Which models it serves is decided from what the loaded model is, not from a
name: a trunk whose layers mix gated delta-net and ordinary full attention
(the Qwen3-Next attention module, a plain KV cache) and route every MLP
through experts, or use dense SwiGLU. Each trunk owns its own programs.
"""

from __future__ import annotations

from itertools import chain
from typing import Any

from . import sites
from .site import ReplaySite, StateWindow

VERIFY = "qwen35.verify"
DRAFT = "qwen35.draft"
#: The model type of the trunks ``serves`` takes, the key under which the
#: engine's coverage list and the app's V3 badge name the expert trunk.
MODEL_TYPE = "qwen3_5_moe"
DENSE_MODEL_TYPE = "qwen3_5"
DENSE_VERIFY = "qwen35.dense.verify"
_ATTRIBUTE = "_mtplx_native_qwen35_verify_site"


def dense_verify_shapes() -> tuple[tuple[int, int], ...]:
    """All dense hybrid ``(hidden_size, intermediate_size)`` shapes eligible for ``qwen35.dense.verify``."""
    from ..backends.candidate_shapes import DENSE_VERIFY_SHAPES

    return DENSE_VERIFY_SHAPES


def serves_draft(runtime: Any) -> bool:
    """True when a loaded Qwen 3.5 / 3.6 MoE trunk (e.g. 35B-A3B) is eligible for ``qwen35.draft``."""
    if not serves(runtime):
        return False
    model = getattr(runtime, "model", None)
    text = getattr(model, "language_model", model)
    return getattr(text, "mtp", None) is not None or callable(getattr(text, "mtp_forward", None))


def serves(runtime: Any) -> bool:
    """True for a loaded hybrid trunk of ordinary attention and routed experts
    (the 35B-A3B)."""

    try:
        from mlx_lm.models.qwen3_next import Qwen3NextAttention
    except ImportError:  # an mlx-lm without the family serves no such model
        return False
    model = getattr(runtime, "model", None)
    text = getattr(getattr(model, "language_model", model), "model", None)
    layers = list(getattr(text, "layers", None) or ())
    attention = [layer for layer in layers if not getattr(layer, "is_linear", False)]
    if not attention or len(attention) == len(layers):
        return False
    ordinary = all(isinstance(getattr(layer, "self_attn", None), Qwen3NextAttention) for layer in attention)
    routed = all(hasattr(getattr(layer, "mlp", None), "switch_mlp") for layer in layers)
    return ordinary and routed


def serves_dense(model: Any) -> bool:
    """A loaded dense SwiGLU trunk with the two cache layouts this site records."""
    inner = getattr(getattr(model, "language_model", model), "model", None)
    layers = getattr(inner, "layers", ()) or ()
    linear = [layer for layer in layers if getattr(layer, "is_linear", False)]
    if not 0 < len(linear) < len(layers):
        return False
    try:
        from mlx_lm.models.qwen3_5 import GatedDeltaNet
        from mlx_lm.models.qwen3_next import Qwen3NextAttention, Qwen3NextMLP
    except ImportError:
        return False
    return (
        all(isinstance(getattr(layer, "mlp", None), Qwen3NextMLP) for layer in layers)
        and all(isinstance(getattr(layer, "linear_attn", None), GatedDeltaNet) for layer in linear)
        and all(isinstance(getattr(layer, "self_attn", None), Qwen3NextAttention)
                for layer in layers if not getattr(layer, "is_linear", False))
    )


def dense_pack_refusal(model: Any) -> str | None:
    """Check every packed matrix read by the dense verifier, including its target head."""
    from mlx import nn
    from ..kernels.expert_block.geometry import DTYPES, Unfit, dense_product

    text = getattr(model, "language_model", model)
    head = getattr(text, "lm_head", None)
    modules = chain(text.model.named_modules(), (("lm_head", head),) if head is not None else ())
    for path, module in modules:
        bits = getattr(module, "bits", None)
        scales = getattr(module, "scales", None)
        if bits is None and scales is None:
            if isinstance(module, (nn.Linear, nn.Embedding)):
                if type(module) not in (nn.Linear, nn.Embedding) or module.weight.dtype not in DTYPES:
                    return f"{path}:unproved {type(module).__name__} with {module.weight.dtype} weights"
            continue
        if type(module) not in (nn.QuantizedLinear, nn.QuantizedEmbedding):
            return f"{path}:unproved packed module {type(module).__name__}"
        group = getattr(module, "group_size", None)
        if bits not in (4, 5, 6, 8) or group not in (32, 64):
            return f"{path}:bits={bits},group={group}"
        if scales is None or scales.dtype not in DTYPES:
            return f"{path}:scale_dtype={getattr(scales, 'dtype', None)}"
        try:
            dense_product(module, path)
        except Unfit as exc:
            return str(exc)
    return None


def dense_lookup_tables(model: Any) -> list:
    """The installed cuts' immutable operands, shared by every checked width."""
    from ..kernels import gdn_rows_fused, recurrent_rows
    from ..kernels.expert_block import tables

    text = getattr(model, "language_model", model)
    found = {}
    for layer in getattr(getattr(text, "model", text), "layers", ()):
        mlp = getattr(layer, "_mtplx_dense_mlp", None)
        if mlp is not None and mlp.gate is not None:
            value = tables.activation(mlp.gate.matrices[0].scales.dtype)
            found[id(value)] = value
        gdn = getattr(layer, "linear_attn", None)
        binding = getattr(gdn, "_mtplx_recurrent_rows", None)
        if binding is not None and any(context == tables.COMPILED for _, context in binding.plans):
            dtype = binding.sizes.dtype
            for value in (gdn_rows_fused.beta_table(dtype), recurrent_rows.silu_table(dtype, tables.COMPILED),
                          recurrent_rows.gate_table(gdn, dtype)):
                found[id(value)] = value
    return list(found.values())


def serves_dense_shape(model: Any) -> bool:
    """True when ``model`` is a served dense SwiGLU hybrid matching 4B, 9B, or 27B verify geometry."""
    if not serves_dense(model):
        return False
    from ..backends.candidate_shapes import DENSE_VERIFY_GEOMETRIES

    text = getattr(model, "language_model", model)
    args = getattr(text, "args", None)
    shape = (getattr(args, "hidden_size", None), getattr(args, "intermediate_size", None))
    spec = DENSE_VERIFY_GEOMETRIES.get(shape)
    if spec is None:
        return False
    inner = getattr(text, "model", None)
    layers = getattr(inner, "layers", ()) or ()
    return len(layers) == int(spec["layers"])


def _dense_submission_size(model: Any) -> int | None:
    """The qualified FP16 verify submits shorter buffers to overlap encoding with the GPU."""
    import mlx.core as mx
    from ..backends.candidate_shapes import DENSE_9B_SHAPE, DENSE_27B_SHAPE

    text = getattr(model, "language_model", model)
    args = getattr(text, "args", None)
    shape = (getattr(args, "hidden_size", None), getattr(args, "intermediate_size", None))
    norm = getattr(getattr(text, "model", None), "norm", None)
    if shape in (DENSE_9B_SHAPE, DENSE_27B_SHAPE) and getattr(getattr(norm, "weight", None), "dtype", None) == mx.float16:
        return 64
    return None


def verify_weights(runtime: Any) -> list:
    """Model parameters plus installed lookup tables read by Qwen 3.5/3.6 verify kernels."""
    if runtime is None:
        return []
    arrays = list(sites.model_arrays(runtime))
    seen = {id(array) for array in arrays}
    for value in dense_lookup_tables(getattr(runtime, "model", None)):
        if id(value) not in seen:
            seen.add(id(value))
            arrays.append(value)
    return arrays


def verify_site(runtime: Any, *, dense: bool = False) -> ReplaySite:
    """The runtime's site (one per loaded model; its programs serve every request)."""

    # The model's weights pinned, and the process's persistent operands
    # before each recording: a verify trace reads both, as Flash-Next's does.
    # The weights' paths are for a census only.
    return sites.site_for(
        runtime,
        _ATTRIBUTE,
        DENSE_VERIFY if dense else VERIFY,
        weights=verify_weights,
        pin_operands=True,
        names=sites.named_model_arrays,
        output_names=_output_name,
        split=_dense_submission_size(runtime.model) if dense else None,
        settle_copies=True,
    )


def _output_name(index: int) -> str:
    if index == 0:
        return "logits"
    if index == 1:
        return "hidden"
    return f"output[{index}] (captures, then state leaves)"


def windows(
    spec: list[tuple[int, str, int]], first_state: int, width: int, *, first_output: int | None = None,
) -> list[StateWindow]:
    """The banks a verify call writes only its own rows of (``ReplaySite.begin``).

    A full-attention layer's leaves are its keys and values ``[1, heads,
    capacity, dim]`` and its offset (a scalar): the call writes ``width`` rows
    of each bank at the offset and reads them after, so its first-use check
    runs on the banks in place instead of copies whose size grows with the
    context. Recurrent state is small and is copied.
    """

    from ..graphbank import (
        VERIFY_SPEC_KIND_FULL_ATTN,
        VERIFY_SPEC_KIND_NEMOCHONK_DSA,
    )

    found: list[StateWindow] = []
    position = first_state
    for _layer, kind, leaves in spec:
        if kind == VERIFY_SPEC_KIND_FULL_ATTN and leaves == 3:
            offset = position + 2
            for bank in (position, position + 1):
                window = (bank, 2, offset, int(width))
                found.append(window if first_output is None else (*window, first_output + bank - first_state))
        elif kind == VERIFY_SPEC_KIND_NEMOCHONK_DSA and leaves == 3:
            offset = position + 2
            for bank in (position, position + 1):
                window = (bank, 1, offset, int(width))
                found.append(window if first_output is None else (*window, first_output + bank - first_state))
        elif kind == VERIFY_SPEC_KIND_NEMOCHONK_DSA and leaves == 2:
            offset = position + 1
            window = (position, 1, offset, int(width))
            found.append(window if first_output is None else (*window, first_output + position - first_state))
        position += int(leaves)
    return found


__all__ = [
    "DENSE_MODEL_TYPE",
    "DENSE_VERIFY",
    "DRAFT",
    "MODEL_TYPE",
    "VERIFY",
    "dense_verify_shapes",
    "serves",
    "serves_dense",
    "serves_dense_shape",
    "serves_draft",
    "verify_site",
    "verify_weights",
    "windows",
]
