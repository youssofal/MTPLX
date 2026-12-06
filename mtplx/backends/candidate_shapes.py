"""The shapes a Qwen 4 27B can take, each as the config a pack would carry.

No Qwen 4 weights are published.  What is known: Qwen 3.8 Flash-Next is its
architecture preview, a 27B open tier was announced, and the Qwen 3.8 27B is
the dense precedent.  Each shape below is one way those facts can combine,
written as the text config an upstream repository would ship, under a
``model_type`` no code has seen.  Every size is an estimate chosen to land
near 27 billion parameters; the point is the combination of blocks, not the
numbers, and every consumer reads the numbers from the config.

Each shape has a twin a few thousand times smaller with the same blocks: what
the test suite builds, runs and compares with the engine on and off.

The day the real config is published, ``nearest`` says which of these it is,
or which blocks no shape here has.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from . import signature
from .geometry import ATTENTION, RECURRENT, Geometry

#: The names an unseen release might use.  Deliberately not ours.
UNSEEN_MODEL_TYPE = "qwen_next_unseen"
UNSEEN_TEXT_MODEL_TYPE = "qwen_next_unseen_text"
UNSEEN_ARCHITECTURE = "QwenNextUnseenForConditionalGeneration"

_ROPE = {
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "partial_rotary_factor": 0.25,
    "rope_theta": 10_000_000,
    "rope_type": "default",
}

#: Flash-Next's published text config: the base every hyper-connection shape edits.
FLASH_NEXT_TEXT: dict[str, Any] = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 248_044,
    "dtype": "bfloat16",
    "eos_token_id": 248_044,
    "full_attention_interval": 4,
    "hc_count": 4,
    "hc_lowrank": 320,
    "head_dim": 256,
    "heads_per_ngram": 8,
    "hidden_act": "silu",
    "hidden_size": 2560,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "indexer_head_dim": 128,
    "indexer_kv_heads": 1,
    "indexer_n_heads": 4,
    "initializer_range": 0.02,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 48,
    "linear_value_head_dim": 128,
    "make_ngram_vocab_size_divisible_by": 128,
    "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 262_144,
    "model_type": "qwen4_exp_text",
    "moe_intermediate_size": 640,
    "mtp": {
        "hybrid": True,
        "layer_types": [ATTENTION],
        "mtp_use_hidden_state_from_layer": None,
        "num_hidden_layers": 1,
        "rope_theta": 10_000_000,
    },
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": False,
    "ngram_size": 3,
    "ngram_vocab_size_base": 20_000_000,
    "num_attention_heads": 24,
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "num_hidden_layers": 48,
    "num_key_value_heads": 2,
    "output_gate_type": "sigmoid",
    "output_router_logits": False,
    "pad_token_id": None,
    "partial_rotary_factor": 0.25,
    "ple_conv_kernel_size": 4,
    "ple_embed_dim": 2560,
    "ple_layer_ids": [2],
    "rms_norm_eps": 1e-06,
    "rope_parameters": dict(_ROPE),
    "router_aux_loss_coef": 0.001,
    "shared_expert_intermediate_size": 640,
    "split_ngram_parts": 128,
    "tie_word_embeddings": False,
    "use_cache": True,
    "vocab_size": 248_320,
}

#: Keys that only a block's presence gives meaning to; a shape without the
#: block drops them, as an upstream config would.
_EXPERT_KEYS = (
    "num_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
    "router_aux_loss_coef",
    "output_router_logits",
)
_NGRAM_KEYS = (
    "ple_layer_ids",
    "ple_embed_dim",
    "ple_conv_kernel_size",
    "ngram_size",
    "heads_per_ngram",
    "ngram_vocab_size_base",
    "make_ngram_vocab_size_divisible_by",
    "split_ngram_parts",
)
_SELECTED_ROW_KEYS = (
    "indexer_n_heads",
    "indexer_kv_heads",
    "indexer_head_dim",
    "indexer_budget",
    "indexer_compress_ratio",
)
_HYPER_CONNECTION_KEYS = ("hc_count", "hc_lowrank")

_TINY_VOCAB = 128
_TINY_ROPE = dict(_ROPE, mrope_section=[2, 1, 1])


@dataclass(frozen=True)
class Shape:
    """One candidate: which blocks, at release size and at suite size."""

    name: str
    what: str
    #: Edits to ``FLASH_NEXT_TEXT`` at release size.
    release: Mapping[str, Any]
    #: Edits on top of ``release`` for the suite-sized twin.
    tiny: Mapping[str, Any]
    #: Blocks of Flash-Next this shape does not have.
    without: tuple[str, ...] = ()
    model_type: str = UNSEEN_MODEL_TYPE
    text_model_type: str = UNSEEN_TEXT_MODEL_TYPE
    architecture: str = UNSEEN_ARCHITECTURE
    draft_layers: int = 1
    dropped_keys: tuple[str, ...] = field(default=(), repr=False)

    def text_config(self, *, tiny: bool = False) -> dict[str, Any]:
        """The text config a pack of this shape would carry."""

        text = dict(FLASH_NEXT_TEXT)
        for block in self.without:
            for key in _BLOCK_KEYS[block]:
                text.pop(key, None)
        for key in self.dropped_keys:
            text.pop(key, None)
        text.update(self.release)
        if tiny:
            text.update(self.tiny)
            text["vocab_size"] = _TINY_VOCAB
            text["rope_parameters"] = dict(_TINY_ROPE)
        text["model_type"] = self.text_model_type
        layers = int(text["num_hidden_layers"])
        interval = int(text["full_attention_interval"])
        text["layer_types"] = [RECURRENT if (index + 1) % interval else ATTENTION for index in range(layers)]
        if "mtp" in text:
            text["mtp"] = dict(text["mtp"], num_hidden_layers=self.draft_layers, layer_types=[ATTENTION] * self.draft_layers)
        text["mtp_num_hidden_layers"] = self.draft_layers
        return text

    def config(self, *, tiny: bool = False) -> dict[str, Any]:
        """The whole ``config.json``: text config, vision tower and token ids."""

        text = self.text_config(tiny=tiny)
        return {
            "architectures": [self.architecture],
            "model_type": self.model_type,
            "image_token_id": 248_056,
            "video_token_id": 248_057,
            "vision_start_token_id": 248_053,
            "vision_end_token_id": 248_054,
            "tie_word_embeddings": False,
            "text_config": text,
            "vision_config": vision_config(self.model_type, int(text["hidden_size"]), tiny=tiny),
        }

    def geometry(self, *, tiny: bool = False) -> Geometry:
        return Geometry.from_config(self.config(tiny=tiny))


_BLOCK_KEYS = {
    signature.ROUTED_EXPERTS: _EXPERT_KEYS,
    signature.NGRAM_ROWS: _NGRAM_KEYS,
    signature.SELECTED_ROW_ATTENTION: _SELECTED_ROW_KEYS,
    signature.HYPER_CONNECTIONS: _HYPER_CONNECTION_KEYS,
}


def vision_config(model_type: str, out_width: int, *, tiny: bool = False) -> dict[str, Any]:
    """The 27-block tower every vision pack of the line has carried so far,
    or a one-block twin of it for the suite."""

    tower = {
        "deepstack_visual_indexes": [],
        "depth": 27,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4304,
        "model_type": model_type,
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": out_width,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    }
    if tiny:
        tower.update(_TINY_TOWER)
    return tower


_TINY_TOWER = {
    "depth": 1,
    "hidden_size": 8,
    "intermediate_size": 16,
    "num_heads": 2,
    "num_position_embeddings": 4,
    "patch_size": 2,
    "temporal_patch_size": 1,
}


# Suite sizes: the smallest that every kernel MLX picks still accepts.  The
# recurrent key head stays 32 wide (MLX's gated-delta kernel gives each lane a
# 32nd of it), and an attention layer follows every recurrent one.
_TINY_TRUNK = {
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "full_attention_interval": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "linear_num_value_heads": 4,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 16,
    "eos_token_id": 0,
    "bos_token_id": 0,
}
_TINY_STREAMS = {"hc_count": 2, "hc_lowrank": 16}
_TINY_SELECTED_ROWS = {"indexer_n_heads": 2, "indexer_head_dim": 32, "indexer_budget": 8}
_TINY_NGRAM = {"ple_layer_ids": [1], "ple_embed_dim": 64, "heads_per_ngram": 2, "ngram_vocab_size_base": 128}
# Widths the forge can pack (a 4-bit product reads groups of 32 inputs, an
# 8-bit one groups of 64), and an expert width that is neither the trunk's
# nor half of it, so a packed gate-with-up tensor has one reading.
_TINY_EXPERTS = {
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 96,
    "shared_expert_intermediate_size": 128,
}
_TINY_DENSE = {"intermediate_size": 128}

# Release sizes of the dense candidates: the Qwen 3.8 27B's width, depth and
# heads, with the MLP narrowed by what four hyper-connection streams add.
DENSE_4B_SHAPE: tuple[int, int] = (2560, 9_216)
DENSE_9B_SHAPE: tuple[int, int] = (4096, 12_288)
DENSE_27B_SHAPE: tuple[int, int] = (5120, 17_408)
DENSE_VERIFY_SHAPES: tuple[tuple[int, int], ...] = (
    DENSE_4B_SHAPE,
    DENSE_9B_SHAPE,
    DENSE_27B_SHAPE,
)

#: Verified hybrid-attention & recurrent geometry specs per dense verify shape
#: ``(hidden_size, intermediate_size)`` (``qwen3_5`` / ``qwen3_8`` dense line).
DENSE_VERIFY_GEOMETRIES: Mapping[tuple[int, int], Mapping[str, Any]] = {
    DENSE_4B_SHAPE: {
        "layers": 32,
        "heads": 16,
        "kv_heads": 4,
        "head_dim": 256,
        "key_heads": 16,
        "value_heads": 32,
        "key_dim": 128,
        "value_dim": 128,
        "conv_kernel": 4,
    },
    DENSE_9B_SHAPE: {
        "layers": 32,
        "heads": 16,
        "kv_heads": 4,
        "head_dim": 256,
        "key_heads": 16,
        "value_heads": 32,
        "key_dim": 128,
        "value_dim": 128,
        "conv_kernel": 4,
    },
    DENSE_27B_SHAPE: {
        "layers": 64,
        "heads": 24,
        "kv_heads": 4,
        "head_dim": 256,
        "key_heads": 16,
        "value_heads": 48,
        "key_dim": 128,
        "value_dim": 128,
        "conv_kernel": 4,
    },
}

_DENSE_27B = {
    "hidden_size": 5120,
    "num_hidden_layers": 64,
    "num_key_value_heads": 4,
    "hc_lowrank": 640,
    "intermediate_size": 14_336,
}
_SMALL_NGRAM = {"ple_embed_dim": 5120, "ngram_vocab_size_base": 2_000_000}

FLASH_NEXT = Shape(
    name="flash-next",
    what="Qwen 3.8 Flash-Next as published: the reference every other shape is compared with",
    release={},
    tiny={**_TINY_TRUNK, **_TINY_STREAMS, **_TINY_SELECTED_ROWS, **_TINY_NGRAM, **_TINY_EXPERTS},
    model_type="qwen4_exp",
    text_model_type="qwen4_exp_text",
    architecture="Qwen4ExpForConditionalGeneration",
)

DENSE_NGRAM = Shape(
    name="dense-ngram",
    what="dense 27B on Flash-Next's blocks: hyper-connections, selected-row attention, a smaller n-gram table",
    release={**_DENSE_27B, **_SMALL_NGRAM},
    tiny={**_TINY_TRUNK, **_TINY_STREAMS, **_TINY_SELECTED_ROWS, **_TINY_NGRAM, **_TINY_DENSE},
    without=(signature.ROUTED_EXPERTS,),
)

DENSE_NARROW_NGRAM = Shape(
    name="dense-narrow-ngram",
    what="dense 27B on Flash-Next's blocks with n-gram rows half the trunk's width (Flash-Next's own 2,560)",
    release={**_DENSE_27B, "ple_embed_dim": 2560, "ngram_vocab_size_base": 2_000_000},
    # Twice the suite's usual width, so a row split into the release recipe's
    # hash heads is still one packing group of 32 (test_day_zero_tiny).
    tiny={**_TINY_TRUNK, **_TINY_STREAMS, **_TINY_SELECTED_ROWS, **_TINY_NGRAM, **_TINY_DENSE, "hidden_size": 128},
    without=(signature.ROUTED_EXPERTS,),
)

MIDSIZE_EXPERTS = Shape(
    name="midsize-experts",
    what="27B of routed experts with about 3B active: Flash-Next's blocks, narrower, fewer experts",
    release={
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "hc_lowrank": 256,
        "linear_num_value_heads": 32,
        "num_experts": 192,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "ple_embed_dim": 2048,
        "ngram_vocab_size_base": 2_000_000,
    },
    tiny={
        **_TINY_TRUNK,
        **_TINY_STREAMS,
        **_TINY_SELECTED_ROWS,
        **_TINY_NGRAM,
        "hc_count": 4,
        "hc_lowrank": 8,
        "linear_num_value_heads": 8,
        "num_experts": 6,
        "num_experts_per_tok": 3,
        "moe_intermediate_size": 160,
        "shared_expert_intermediate_size": 192,
    },
)

DENSE_NO_NGRAM = Shape(
    name="dense-no-ngram",
    what="dense 27B with hyper-connections and selected-row attention, no n-gram rows",
    release=dict(_DENSE_27B),
    tiny={**_TINY_TRUNK, **_TINY_STREAMS, **_TINY_SELECTED_ROWS, **_TINY_DENSE},
    without=(signature.ROUTED_EXPERTS, signature.NGRAM_ROWS),
)

DENSE_ORDINARY_ATTENTION = Shape(
    name="dense-ordinary-attention",
    what="dense 27B with hyper-connections only: every attention layer reads all its rows",
    release=dict(_DENSE_27B),
    tiny={**_TINY_TRUNK, **_TINY_STREAMS, **_TINY_DENSE},
    without=(signature.ROUTED_EXPERTS, signature.NGRAM_ROWS, signature.SELECTED_ROW_ATTENTION),
)

TWO_LAYER_HEAD = Shape(
    name="two-layer-head",
    what="the dense 27B with n-gram rows and a draft head of two layers",
    release={**_DENSE_27B, **_SMALL_NGRAM},
    tiny={**_TINY_TRUNK, **_TINY_STREAMS, **_TINY_SELECTED_ROWS, **_TINY_NGRAM, **_TINY_DENSE},
    without=(signature.ROUTED_EXPERTS,),
    draft_layers=2,
)

DENSE_PLAIN = Shape(
    name="dense-plain",
    what="the Qwen 3.8 27B's own trunk under a new name: no hyper-connections, no n-gram rows",
    release={
        "hidden_size": 5120,
        "num_hidden_layers": 64,
        "num_key_value_heads": 4,
        "intermediate_size": 17_408,
        "output_gate_type": "swish",
        "attn_output_gate": True,
    },
    tiny={**_TINY_TRUNK, **_TINY_DENSE},
    without=(
        signature.ROUTED_EXPERTS,
        signature.NGRAM_ROWS,
        signature.SELECTED_ROW_ATTENTION,
        signature.HYPER_CONNECTIONS,
    ),
    dropped_keys=("mtp",),
)

SHAPES: tuple[Shape, ...] = (
    FLASH_NEXT,
    DENSE_NGRAM,
    DENSE_NARROW_NGRAM,
    MIDSIZE_EXPERTS,
    DENSE_NO_NGRAM,
    DENSE_ORDINARY_ATTENTION,
    TWO_LAYER_HEAD,
    DENSE_PLAIN,
)
BY_NAME = {shape.name: shape for shape in SHAPES}


def nearest(config: Mapping[str, Any]) -> tuple[Shape | None, tuple[str, ...]]:
    """The candidate with the same blocks as ``config``, and what differs.

    Returns ``(shape, differences)``.  ``shape`` is None when no candidate
    has this combination of blocks; ``differences`` then names the blocks.
    With a shape, the differences are sizes only, which every consumer reads
    from the config, so an empty or a size-only answer means the pack is
    inside the matrix this build was tested on.
    """

    found = signature.read(config)
    if found is None:
        return None, ("not a hybrid trunk: no recurrent-layer sizes in the config",)
    theirs = Geometry.from_config(config)
    matches = [
        (shape, _size_differences(shape.geometry(), theirs))
        for shape in SHAPES
        if _same_blocks(shape, found, theirs)
    ]
    if not matches:
        blocks = ", ".join(sorted(found.blocks))
        return None, (f"no candidate has these blocks with a draft head of {theirs.draft_head.layers}: {blocks}",)
    return min(matches, key=lambda match: len(match[1]))


def _same_blocks(shape: Shape, found: signature.Signature, theirs: Geometry) -> bool:
    ours = signature.read(shape.config())
    return (
        ours.family == found.family
        and ours.blocks == found.blocks
        and shape.draft_layers == theirs.draft_head.layers
    )


def _size_differences(ours: Any, theirs: Any, prefix: str = "") -> tuple[str, ...]:
    """Every size of ``theirs`` that is not the candidate's, one line each."""

    from dataclasses import fields, is_dataclass

    out: list[str] = []
    for item in fields(ours):
        mine, other = getattr(ours, item.name), getattr(theirs, item.name)
        name = prefix + item.name
        if mine == other:
            continue
        if is_dataclass(mine) and is_dataclass(other):
            out.extend(_size_differences(mine, other, name + "."))
        elif item.name == "layer_kinds":
            out.append(f"layers: {len(other)} (candidate {len(mine)})")
        else:
            out.append(f"{name}: {other} (candidate {mine})")
    return tuple(out)


__all__ = [
    "BY_NAME",
    "DENSE_4B_SHAPE",
    "DENSE_9B_SHAPE",
    "DENSE_27B_SHAPE",
    "DENSE_VERIFY_GEOMETRIES",
    "DENSE_VERIFY_SHAPES",
    "DENSE_NGRAM",
    "DENSE_NO_NGRAM",
    "DENSE_ORDINARY_ATTENTION",
    "DENSE_PLAIN",
    "FLASH_NEXT",
    "FLASH_NEXT_TEXT",
    "MIDSIZE_EXPERTS",
    "SHAPES",
    "Shape",
    "TWO_LAYER_HEAD",
    "nearest",
    "vision_config",
]
