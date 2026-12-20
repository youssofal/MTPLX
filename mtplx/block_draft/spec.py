"""What an MTPLX block drafter checkpoint declares, read from its ``config.json``.

A block drafter is a small model that proposes a whole block (or tree) of tokens
in one forward pass. It sees the conversation only through hidden states tapped
from a few of the target's layers, and it borrows the target's embedding table
and LM head. Checkpoints share that backbone and differ in how the block's rows
become a chain or tree of tokens, so the spec names that part (``ProposalHead``)
and everything else is geometry.

The kind of checkpoint is read from the fields its config carries, never from
its repository name or declared class.
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Supported block-drafter backbone identifiers (MTPLX-native and compatible trunks).
SUPPORTED_BACKBONES: frozenset[str] = frozenset(
    {
        "mtplx_block_drafter",
        "qwen3",
        "qwen3_5",
        "qwen4",
        "qwen4_moe",
        "qwen4_exp",
        "nemochonk",
        "mistral_large5",
    }
)

SUPPORTED_TAP_MODES: frozenset[str] = frozenset(
    {
        "layer_output",
        "block_readout",
        "readout_norm",
        "next_attn_hc",
        "stream_mean",
    }
)


class DrafterSpecError(ValueError):
    """The checkpoint declares something this implementation does not run."""


class ProposalHead(enum.Enum):
    """How the block's rows become one chain of draft tokens."""

    #: Every row is sampled from its own logits; rows do not see each other.
    INDEPENDENT = "independent"
    #: The top candidates of each row are rescored by a low-rank term that
    #: pairs the candidate with the token chosen for the row before it.
    PAIRWISE = "pairwise"
    #: A code bridge writes each row's guess into its right neighbour after
    #: every layer; the last write is redone once per candidate predecessor.
    CODE_BRIDGE = "code_bridge"


@dataclass(frozen=True)
class LayerAttention:
    """Which keys one drafter layer's block rows attend to."""

    #: Context positions a row at position ``p`` sees: ``p - window < k``.
    #: ``None`` means the whole conversation.
    window: int | None
    #: Block rows see only themselves and the rows to their left.
    causal: bool
    #: Whether rotary positional embeddings apply to this layer's Q and K.
    use_rope: bool = True


@dataclass(frozen=True)
class CodeBridgeSpec:
    code_size: int
    rank: int
    eps: float


@dataclass(frozen=True)
class BlockDrafterSpec:
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    block_size: int
    mask_token_id: int
    #: Target layers whose outputs feed the drafter, in concatenation order.
    tap_layers: tuple[int, ...]
    #: Layers the target the drafter was trained for has, or None when omitted.
    target_layers: int | None
    layers: tuple[LayerAttention, ...]
    head: ProposalHead
    #: Candidates kept per row by the pairwise and code-bridge heads.
    candidates: int = 0
    #: Pairwise head: rank of the predecessor/successor term.
    selector_rank: int = 0
    #: Pairwise head: the gated convolution around each sublayer.
    conv_kernel: int = 0
    conv_group: int = 0
    bridge: CodeBridgeSpec | None = None
    #: Optional tap extraction mode (e.g. ``"block_readout"`` for wide-residual targets).
    tap_mode: str | None = None

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def context_window(self) -> int | None:
        """Context positions the drafter ever reads; ``None`` if unbounded."""

        windows = [layer.window for layer in self.layers]
        return None if any(w is None for w in windows) else max(windows)

    @property
    def all_sliding(self) -> bool:
        """True when every drafter layer is bounded by a sliding context window."""
        return bool(self.layers) and all(layer.window is not None for layer in self.layers)

    @property
    def all_causal(self) -> bool:
        """True when every drafter layer attends causally inside the draft block."""
        return bool(self.layers) and all(layer.causal for layer in self.layers)

    @property
    def drafts_per_block(self) -> int:
        return self.block_size - 1

    def check_target(self, *, hidden_size: int, num_layers: int, vocab_size: int) -> None:
        """Refuse a target this drafter was not trained against."""

        problems = []
        if hidden_size != self.hidden_size:
            problems.append(f"hidden size {hidden_size} != {self.hidden_size}")
        if self.target_layers is not None and num_layers != self.target_layers:
            problems.append(f"{num_layers} layers != {self.target_layers}")
        if any(layer < 0 or layer >= num_layers for layer in self.tap_layers):
            problems.append(
                f"tap layers {list(self.tap_layers)} exceed target layer count {num_layers}"
            )
        if vocab_size != self.vocab_size:
            problems.append(f"vocabulary {vocab_size} != {self.vocab_size}")
        if problems:
            raise DrafterSpecError("drafter does not fit this target: " + "; ".join(problems))

    def to_config_dict(self, *, model_type: str = "mtplx_block_drafter") -> dict[str, Any]:
        """Serialize this spec to a clean MTPLX-native ``config.json`` dictionary."""
        if model_type not in SUPPORTED_BACKBONES:
            raise DrafterSpecError(f"unsupported backbone {model_type!r}")
        draft: dict[str, Any] = {
            "block_size": int(self.block_size),
            "mask_token_id": int(self.mask_token_id),
            "target_layer_ids": [int(x) for x in self.tap_layers],
        }
        layer_types = [
            "sliding_attention" if layer.window is not None else "full_attention"
            for layer in self.layers
        ]
        windows = [layer.window for layer in self.layers if layer.window is not None]
        sliding_window = max(windows) if windows else None
        causal_flags = {layer.causal for layer in self.layers}
        config: dict[str, Any] = {
            "model_type": model_type,
            "hidden_size": int(self.hidden_size),
            "intermediate_size": int(self.intermediate_size),
            "num_attention_heads": int(self.num_heads),
            "num_key_value_heads": int(self.num_kv_heads),
            "head_dim": int(self.head_dim),
            "vocab_size": int(self.vocab_size),
            "rms_norm_eps": float(self.rms_norm_eps),
            "rope_parameters": {
                "rope_theta": float(self.rope_theta),
                "rope_type": "default",
            },
            "num_hidden_layers": int(self.num_layers),
            "num_target_layers": (
                int(self.target_layers) if self.target_layers is not None else None
            ),
            "layer_types": layer_types,
            "hidden_act": "silu",
            "attention_bias": False,
            "mtplx_block_drafter_version": 1,
            "block_drafting": draft,
        }
        if sliding_window is not None:
            config["sliding_window"] = int(sliding_window)
        if len(causal_flags) == 1:
            config["is_causal"] = next(iter(causal_flags))
        no_rope_layers = [
            idx for idx, layer in enumerate(self.layers) if not layer.use_rope
        ]
        if no_rope_layers:
            config["no_rope_layers"] = no_rope_layers
        if self.tap_mode is not None:
            draft["tap_mode"] = str(self.tap_mode)

        if self.head is ProposalHead.PAIRWISE:
            draft.update(
                selector_top_k=int(self.candidates),
                selector_rank=int(self.selector_rank),
                conv_kernel_size=int(self.conv_kernel),
                conv_group_size=int(self.conv_group),
            )
        elif self.head is ProposalHead.CODE_BRIDGE:
            assert self.bridge is not None
            draft.update(
                selected_prefix_code_bridge={
                    "code_size": int(self.bridge.code_size),
                    "rank": int(self.bridge.rank),
                    "eps": float(self.bridge.eps),
                },
                selected_prefix_feature_writes=True,
                selected_prefix_feature_write_mode="independent",
                selected_prefix_terminal=False,
                selected_prefix_decode_mode="serial",
                selected_prefix_feature_layers=list(range(1, self.num_layers + 1)),
                selected_prefix_last_write_refine={
                    "kind": "exact_sender",
                    "version": 1,
                    "head_topk": int(self.candidates),
                },
            )
            config["code_bridge_second_pass"] = {
                "mode": "serial_table",
                "first_exact": int(self.num_layers - 1),
                "head_topk": int(self.candidates),
            }
        return config


def load_spec(path: str | Path) -> BlockDrafterSpec:
    root = Path(path)
    config_path = root / "config.json" if root.is_dir() else root
    return spec_from_config(json.loads(config_path.read_text(encoding="utf-8")))


#: Fields every block drafter's draft section carries: the mask token that
#: fills the block and the target layers the drafter reads.
_DRAFT_SECTION_FIELDS = frozenset({"mask_token_id", "target_layer_ids"})


def _draft_section(raw: dict[str, Any]) -> dict[str, Any]:
    """The config's block-drafting section, found by the fields it holds, not by its key."""

    sections = [value for value in raw.values() if isinstance(value, dict) and _DRAFT_SECTION_FIELDS <= value.keys()]
    if not sections:
        raise DrafterSpecError("not a block drafter: the config has no draft section")
    _require(len(sections) == 1, "the config has more than one draft section")
    return sections[0]


def spec_from_config(raw: dict[str, Any]) -> BlockDrafterSpec:
    draft = _draft_section(raw)
    _require(
        raw.get("model_type") in SUPPORTED_BACKBONES,
        f"unsupported backbone {raw.get('model_type')!r}",
    )
    _require(raw.get("hidden_act", "silu") == "silu", "only SiLU feed-forward layers are supported")
    _require(not raw.get("attention_bias", False), "attention biases are not supported")

    head, extras = _proposal_head(raw, draft)
    num_layers = int(raw["num_hidden_layers"])
    raw_target_layers = raw.get("num_target_layers")
    if raw_target_layers is None:
        raw_target_layers = draft.get("num_target_layers")
    target_layers = int(raw_target_layers) if raw_target_layers is not None else None
    raw_tap_mode = draft.get("tap_mode")
    if raw_tap_mode is not None:
        tap_mode = str(raw_tap_mode).strip()
        _require(
            tap_mode in SUPPORTED_TAP_MODES,
            f"unsupported tap_mode {raw_tap_mode!r}",
        )
    else:
        tap_mode = None
    return BlockDrafterSpec(
        hidden_size=int(raw["hidden_size"]),
        intermediate_size=int(raw["intermediate_size"]),
        num_heads=int(raw["num_attention_heads"]),
        num_kv_heads=int(raw["num_key_value_heads"]),
        head_dim=int(raw["head_dim"]),
        vocab_size=int(raw["vocab_size"]),
        rms_norm_eps=float(raw["rms_norm_eps"]),
        rope_theta=_rope_theta(raw),
        block_size=int(raw.get("block_size") or draft["block_size"]),
        mask_token_id=int(draft["mask_token_id"]),
        tap_layers=tuple(int(x) for x in draft["target_layer_ids"]),
        target_layers=target_layers,
        layers=_layer_attention(raw, num_layers, draft=draft),
        head=head,
        tap_mode=tap_mode,
        **extras,
    )


def _proposal_head(raw: dict[str, Any], draft: dict[str, Any]) -> tuple[ProposalHead, dict[str, Any]]:
    bridge = draft.get("selected_prefix_code_bridge")
    if bridge is not None:
        return ProposalHead.CODE_BRIDGE, _code_bridge_fields(raw, draft, bridge)
    if draft.get("selector_top_k"):
        conv_k = int(draft.get("conv_kernel_size") or 0)
        _require(
            conv_k in (2, 4),
            "the pairwise head is implemented for two-tap or four-tap convolutions",
        )
        return ProposalHead.PAIRWISE, {
            "candidates": int(draft["selector_top_k"]),
            "selector_rank": int(draft["selector_rank"]),
            "conv_kernel": conv_k,
            "conv_group": int(draft["conv_group_size"]),
        }
    for key in ("conv_kernel_size", "projector_type", "attention_sink_bias"):
        _require(not draft.get(key), f"unsupported drafter field {key}")
    return ProposalHead.INDEPENDENT, {}


def _code_bridge_fields(raw: dict[str, Any], draft: dict[str, Any], bridge: dict[str, Any]) -> dict[str, Any]:
    num_layers = int(raw["num_hidden_layers"])
    # Every condition below is part of how the published weights were
    # trained; a checkpoint that differs in any of them needs its own code.
    _require(draft.get("selected_prefix_feature_writes") is True, "the code bridge must write after layers")
    _require(
        draft.get("selected_prefix_feature_write_mode") == "independent",
        "only independent bridge writes are supported",
    )
    _require(draft.get("selected_prefix_terminal") is False, "a terminal bridge projection is not supported")
    _require(draft.get("selected_prefix_decode_mode") == "serial", "only serial decoding is supported")
    _require(
        [int(x) - 1 for x in draft.get("selected_prefix_feature_layers", [])] == list(range(num_layers)),
        "the code bridge must write after every layer",
    )
    widths = set()
    refine = draft.get("selected_prefix_last_write_refine")
    if refine is not None:
        _require(refine.get("kind") == "exact_sender", "only the exact-sender refinement is supported")
        widths.add(int(refine["head_topk"]))
    second = raw.get("code_bridge_second_pass")
    if second is not None:
        _require(second.get("mode") == "serial_table", "only the serial table refinement is supported")
        _require(int(second.get("first_exact", -1)) == num_layers - 1, "the refinement redoes the last write only")
        widths.add(int(second["head_topk"]))
    _require(len(widths) == 1, f"the checkpoint names {sorted(widths) or 'no'} refinement widths")
    return {
        "candidates": widths.pop(),
        "bridge": CodeBridgeSpec(
            code_size=int(bridge["code_size"]),
            rank=int(bridge["rank"]),
            eps=float(bridge["eps"]),
        ),
    }


def _layer_attention(
    raw: dict[str, Any],
    num_layers: int,
    *,
    draft: dict[str, Any] | None = None,
) -> tuple[LayerAttention, ...]:
    window = raw.get("sliding_window") if raw.get("use_sliding_window", True) else None
    raw_kinds = raw.get("layer_types")
    if raw_kinds:
        kinds = list(raw_kinds)
    elif raw.get("use_sliding_window") is True and window is not None and int(window) > 0:
        kinds = ["sliding_attention"] * num_layers
    else:
        kinds = ["full_attention"] * num_layers
    _require(len(kinds) == num_layers, "layer_types does not match the layer count")
    declared = raw.get("is_causal")
    raw_no_rope = raw.get("no_rope_layers")
    if raw_no_rope is None and draft is not None:
        raw_no_rope = draft.get("no_rope_layers")
    no_rope_set: set[int] = set()
    if raw_no_rope is not None:
        _require(
            isinstance(raw_no_rope, (list, tuple)),
            "no_rope_layers must be a list of layer indices",
        )
        for item in raw_no_rope:
            idx = int(item)
            _require(
                0 <= idx < num_layers,
                f"no_rope_layers index {idx} out of range [0, {num_layers})",
            )
            no_rope_set.add(idx)
    layers = []
    for idx, kind in enumerate(kinds):
        _require(kind in {"sliding_attention", "full_attention"}, f"unsupported layer type {kind!r}")
        sliding = kind == "sliding_attention"
        # Without an explicit declaration, a checkpoint's sliding layers are
        # causal inside the block and its full layers see the whole block.
        causal = sliding if declared is None else bool(declared)
        layers.append(
            LayerAttention(
                window=int(window) if sliding and window else None,
                causal=causal,
                use_rope=(idx not in no_rope_set),
            )
        )
    return tuple(layers)


def _is_default_rope_dict(mapping: Any) -> bool:
    if mapping is None:
        return True
    if not isinstance(mapping, dict):
        return False
    if mapping.get("rope_type", "default") not in (None, "default"):
        return False
    if mapping.get("type", "default") not in (None, "default"):
        return False
    if float(mapping.get("partial_rotary_factor", 1.0)) != 1.0:
        return False
    if bool(mapping.get("use_fope", False)):
        return False
    factor = mapping.get("factor")
    if factor is not None and float(factor) != 1.0:
        return False
    if mapping.get("mrope_section") is not None:
        return False
    return True


def _rope_theta(raw: dict[str, Any]) -> float:
    params = raw.get("rope_parameters") or {}
    _require(_is_default_rope_dict(params), "only default rotary embeddings are supported")
    scaling = raw.get("rope_scaling")
    _require(_is_default_rope_dict(scaling), "rotary scaling is not supported")
    theta = raw.get(
        "rope_theta",
        params.get("rope_theta")
        if isinstance(params, dict) and params.get("rope_theta") is not None
        else (scaling.get("rope_theta") if isinstance(scaling, dict) else None),
    )
    _require(theta is not None, "the config names no rotary base")
    return float(theta)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DrafterSpecError(message)
