"""What a block drafter checkpoint declares, read from its ``config.json``.

A block drafter is a small model that proposes a whole block of tokens in one
forward pass. It sees the conversation only through hidden states tapped from
a few of the target's layers, and it borrows the target's embedding table and
LM head. Published checkpoints share that backbone and differ in how the
block's rows become one chain of tokens, so the spec names that part
(``ProposalHead``) and everything else is geometry.

The kind of checkpoint is read from the fields its config carries, never from
its name or declared class.
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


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
    #: Layers the target the drafter was trained for has.
    target_layers: int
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

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def context_window(self) -> int | None:
        """Context positions the drafter ever reads; ``None`` if unbounded."""

        windows = [layer.window for layer in self.layers]
        return None if any(w is None for w in windows) else max(windows)

    @property
    def drafts_per_block(self) -> int:
        return self.block_size - 1

    def check_target(self, *, hidden_size: int, num_layers: int, vocab_size: int) -> None:
        """Refuse a target this drafter was not trained against."""

        problems = []
        if hidden_size != self.hidden_size:
            problems.append(f"hidden size {hidden_size} != {self.hidden_size}")
        if num_layers != self.target_layers:
            problems.append(f"{num_layers} layers != {self.target_layers}")
        if vocab_size != self.vocab_size:
            problems.append(f"vocabulary {vocab_size} != {self.vocab_size}")
        if problems:
            raise DrafterSpecError("drafter does not fit this target: " + "; ".join(problems))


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
    _require(raw.get("model_type") == "qwen3", f"unsupported backbone {raw.get('model_type')!r}")
    _require(raw.get("hidden_act", "silu") == "silu", "only SiLU feed-forward layers are supported")
    _require(not raw.get("attention_bias", False), "attention biases are not supported")

    head, extras = _proposal_head(raw, draft)
    num_layers = int(raw["num_hidden_layers"])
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
        target_layers=int(raw["num_target_layers"]),
        layers=_layer_attention(raw, num_layers),
        head=head,
        **extras,
    )


def _proposal_head(raw: dict[str, Any], draft: dict[str, Any]) -> tuple[ProposalHead, dict[str, Any]]:
    bridge = draft.get("selected_prefix_code_bridge")
    if bridge is not None:
        return ProposalHead.CODE_BRIDGE, _code_bridge_fields(raw, draft, bridge)
    if draft.get("selector_top_k"):
        _require(
            int(draft.get("conv_kernel_size") or 0) == 2,
            "the pairwise head is implemented for two-tap convolutions",
        )
        return ProposalHead.PAIRWISE, {
            "candidates": int(draft["selector_top_k"]),
            "selector_rank": int(draft["selector_rank"]),
            "conv_kernel": int(draft["conv_kernel_size"]),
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


def _layer_attention(raw: dict[str, Any], num_layers: int) -> tuple[LayerAttention, ...]:
    kinds = list(raw.get("layer_types") or ["full_attention"] * num_layers)
    _require(len(kinds) == num_layers, "layer_types does not match the layer count")
    window = raw.get("sliding_window") if raw.get("use_sliding_window", True) else None
    declared = raw.get("is_causal")
    layers = []
    for kind in kinds:
        _require(kind in {"sliding_attention", "full_attention"}, f"unsupported layer type {kind!r}")
        sliding = kind == "sliding_attention"
        # Without an explicit declaration, a checkpoint's sliding layers are
        # causal inside the block and its full layers see the whole block.
        causal = sliding if declared is None else bool(declared)
        layers.append(LayerAttention(window=int(window) if sliding and window else None, causal=causal))
    return tuple(layers)


def _rope_theta(raw: dict[str, Any]) -> float:
    params = raw.get("rope_parameters") or {}
    _require(params.get("rope_type", "default") == "default", "only default rotary embeddings are supported")
    _require(raw.get("rope_scaling") is None, "rotary scaling is not supported")
    theta = raw.get("rope_theta", params.get("rope_theta"))
    _require(theta is not None, "the config names no rotary base")
    return float(theta)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DrafterSpecError(message)
