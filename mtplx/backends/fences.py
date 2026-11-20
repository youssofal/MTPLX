"""What each fast path is built for, as data, and what a pack gets of it.

A fused kernel has sizes compiled into its Metal source; a lane is proven at
the shapes it was measured on.  Both used to be an ``if width != 2560: return
False`` somewhere near the call, or one tuple of twenty-one numbers that
decided the whole lane, and a pack of any other size ran the slow path
without a word.  Here every such limit is a ``Fence``: a name, the sizes it is
built for, and what a pack runs without it.

Two questions are asked of a fence.  Before a model is loaded, ``plan`` asks
all of them about the pack's geometry and gets a ``LanePlan``: what the server
stamps, the lines it prints at startup, and the block ``/health`` shows.  At a
call, a kernel's own gate asks ``admits`` with the module's sizes; a refusal
is counted under the fence's name, so a fallback is a number somebody can
read and never a silence.

Widening a fence is a kernel change with its own proof; this file only says
where the fences stand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from . import signature
from .geometry import Geometry

_DECLINES: dict[str, dict[str, int]] = {}

#: ``(bits, group)`` of the n-gram table the verify step's staged gather is
#: validated at.  The forge writes this packing and the step refuses another,
#: so the two read it from here.
STAGED_NGRAM_LAYOUT = (4, 32)


@dataclass(frozen=True)
class Fence:
    """A fast path and the sizes it serves."""

    name: str
    #: What a pack on the wrong side of the fence runs instead.
    without: str
    #: Size (a name of ``Geometry.sizes``) -> the value the path has compiled
    #: in or is proven at.
    built_for: Mapping[str, Any] = field(default_factory=dict)
    #: For a limit that is not a list of sizes: the reason it declines, or "".
    check: Callable[[Geometry], str] | None = None

    def why_not(self, geometry: Geometry) -> str:
        """Why ``geometry`` is outside the fence; empty when it is inside."""

        if self.check is not None:
            return self.check(geometry)
        return _first_mismatch(self.built_for, geometry.sizes())

    def admits(self, **sizes: Any) -> bool:
        """A module's own sizes against the fence; a refusal is counted.

        The caller names the sizes its kernels depend on (a recurrent layer's
        convolution kernel does not care how many value heads follow it);
        each must be one the fence is built for.
        """

        why = _first_mismatch({name: self.built_for[name] for name in sizes}, sizes)
        if not why:
            return True
        count_decline(self.name, why)
        return False


def count_decline(fence: str, why: str) -> None:
    """Count one call ``fence``'s fast path turned away, by reason (``/health`` shows them)."""

    bucket = _DECLINES.setdefault(fence, {})
    bucket[why] = bucket.get(why, 0) + 1


def _first_mismatch(built_for: Mapping[str, Any], sizes: Mapping[str, Any]) -> str:
    for name, wanted in built_for.items():
        if sizes[name] != wanted:
            return f"{name.replace('_', ' ')} is {_plain(sizes[name])}, built for {_plain(wanted)}"
    return ""


def _plain(value: Any) -> str:
    return "absent" if value is None else str(value)


def _fixed_verify_limits(geometry: Geometry) -> str:
    """The compiled verify step is generic in every size; these are its shape limits."""

    if not geometry.recurrent_layers or not geometry.attention_layers:
        return "the step commits recurrent state and grows attention banks: it needs layers of both kinds"
    if geometry.selected_rows is None:
        # mtplx.graphbank.TensorOffsetQSACache is built from an attention
        # cache's key rows and pooled blocks, which only an indexer writes.
        return "attention without an indexer; the step's attention bank is built from an indexer's key rows"
    ngram = geometry.ngram
    if ngram is None:
        return ""
    if len(ngram.layers) != 1:
        return f"n-gram rows at {len(ngram.layers)} layers; the step stages the rows of one"
    if ngram.layers[0] not in geometry.recurrent_layers:
        return "the n-gram layer is an attention layer; the step stages rows into a recurrent layer's state"
    if ngram.size != 3:
        return f"n-grams of {ngram.size} tokens; the staged gather hashes a token with the two before it"
    if ngram.dim % (2 * ngram.heads):
        return f"n-gram rows {ngram.dim} wide do not split into {2 * ngram.heads} hash heads"
    # Rows of any other width are served: the step takes the gathered rows as
    # an input of their own width, and the layer's key and value projections
    # (ple_embed_dim -> trunk) are in the traced forward like every weight.
    return ""


#: The compiled verify step.  The native engine replays what this step
#: launches, so a pack outside it has no engine at all.
FIXED_VERIFY = Fence(
    name="fixed_verify",
    without="every decode round is built and encoded by MLX; the native engine has nothing to replay",
    check=_fixed_verify_limits,
)

#: Routed-expert kernels of the four-row verify forward and the draft rows.
EXPERT_LANE = Fence(
    name="expert_lane",
    without="routed experts run MLX's gather products: more launches and bytes in every expert block",
    built_for={
        "width": 2560,
        "streams": 4,
        "experts": 512,
        "experts_per_token": 10,
        "expert_width": 640,
        "shared_expert_width": 640,
    },
)

#: One-row and prefill reads of the hyper-connection streams.  The read at
#: verify widths (``mtplx.kernels.hc_verify_read``) takes its sizes from the
#: module and proves itself on the loaded weights, so it is not fenced here,
#: and it is what serves one row for a pack outside this fence.
STREAM_KERNELS = Fence(
    name="stream_kernels",
    without="the hyper-connection read runs its stock chain in prefill, and at one row "
    "wherever the verify-width read has not proved itself for one row on this pack",
    built_for={"width": 2560, "streams": 4, "stream_rank": 320},
)

#: Fused steps of a recurrent layer; they live in the layer's own head space
#: and do not depend on the trunk's width.
RECURRENT_KERNELS = Fence(
    name="recurrent_kernels",
    without="each recurrent layer runs its convolution, norm and state update as separate launches",
    built_for={
        "conv_width": 10_240,
        "key_width": 2048,
        "conv_kernel": 4,
        "key_head_dim": 128,
        "key_heads": 16,
        "value_heads": 48,
        "value_head_dim": 128,
    },
)

#: The recurrent layer's fused output projection, which also writes the trunk's width.
RECURRENT_OUTPUT_KERNEL = Fence(
    name="recurrent_output_kernel",
    without="the recurrent layer's gated norm and output projection stay two launches",
    built_for={"value_heads": 48, "value_head_dim": 128, "width": 2560},
)

def _selected_row_gather_limits(geometry: Geometry) -> str:
    """The gather copies a bank's rows at any head count and head dim and checks itself on the bank at bind;
    these are the limits of the lane it serves and of a four-wide copy."""

    selected = geometry.selected_rows
    if selected is not None and selected.ratio != 4:
        return f"selected ratio is {selected.ratio}, built for 4 (the rows-gather lane's)"
    if geometry.head_dim % 4:
        return f"head dim is {geometry.head_dim}: the gather copies four values a thread"
    if geometry.float_type not in ("bfloat16", "float16"):
        return f"float type is {geometry.float_type}: the gather copies 16-bit values"
    return ""


#: The verify step's one-launch gather of an attention layer's selected key
#: and value rows (``mtplx.kernels.qwen4_qsa_m4_fused_kv_gather``), stamped by
#: the server inside this fence.  It reads its sizes from the bank it is bound
#: to and checks one gather against the two stock ones there, so a bank it
#: cannot serve keeps them, counted here (``calls_declined``).
SELECTED_ROW_GATHER = Fence(
    name="selected_row_gather",
    without="each attention layer of the verify step gathers its selected key rows and value rows with MLX's own gathers",
    check=_selected_row_gather_limits,
)

#: Kernels built for bfloat16 alone, each checking its inputs' type at the call and keeping the stock chain on
#: another: the hyper-connection read at prefill width (``mtplx.kernels.hc_prefill``, ``prefill_hc_read``), the
#: recurrent layer's prefill prework and gated norm (``gdn_prefill_prework``, ``gdn_gated_norm``), the dense-band
#: prefill attention (``qsa_dense_band_sdpa``), the experts' prefill combine (``qwen4_moe_prefill_combine``), the
#: draft step's attention rows (``qsa_draft_rows``) and the routed experts' verify route (``qwen4_m4_route``). An FP16
#: sibling (M1 and M2) is outside all of them; this fence says so at startup instead of each call declining unseen.
BF16_KERNELS = Fence(
    name="bfloat16_kernels",
    without="prompts run the stock chains of the hyper-connection read, the recurrent layer's prework and gated norm, "
    "the dense-band attention and the experts' combine, and the draft step's attention and the experts' verify route "
    "are MLX's own",
    built_for={"float_type": "bfloat16"},
)

#: The draft head pruned to a ranked list of this tokenizer's ids.
DRAFT_VOCABULARY = Fence(
    name="draft_vocabulary",
    without="every draft step reads the whole vocabulary head",
    built_for={"vocab": 248_320},
)

# Shapes with a product-path comparison against the parent. The kernels take
# their dimensions from the loaded layer; this table bounds default admission.
DENSE_4B_SHAPE = (2560, 9216)
DENSE_9B_SHAPE = (4096, 12288)
DENSE_VERIFY_SHAPES = (DENSE_4B_SHAPE, DENSE_9B_SHAPE)


def _dense_verify_limits(geometry: Geometry) -> str:
    if (geometry.width, geometry.mlp_width) not in DENSE_VERIFY_SHAPES:
        return f"unproved dense MLP {geometry.width}x{geometry.mlp_width}"
    if (geometry.layers != 32 or geometry.heads != 16 or geometry.kv_heads != 4
            or geometry.head_dim != 256 or geometry.attention_layers != tuple(range(3, geometry.layers, 4))
            or geometry.streams != 1 or geometry.experts is not None):
        return "unproved hybrid attention geometry"
    r = geometry.recurrent
    if (r.key_heads, r.value_heads, r.key_dim, r.value_dim, r.conv_kernel) != (16, 32, 128, 128, 4):
        return "unproved recurrent geometry"
    return ""


DENSE_VERIFY = Fence(
    name="dense_verify",
    without="the pack keeps its established verify route",
    check=_dense_verify_limits,
)

#: The attention bank rounded up so its capacity recurs across requests.
ROUNDED_BANK = Fence(
    name="rounded_attention_bank",
    without="below 16K of context the verify step is traced again in every request, "
    "and the engine's programs do not carry over to the next one",
    built_for={"head_dim": 256},
)

FENCES: tuple[Fence, ...] = (
    FIXED_VERIFY,
    EXPERT_LANE,
    STREAM_KERNELS,
    RECURRENT_KERNELS,
    RECURRENT_OUTPUT_KERNEL,
    SELECTED_ROW_GATHER,
    DRAFT_VOCABULARY,
    ROUNDED_BANK,
    BF16_KERNELS,
)

#: Fences around a block: a pack without the block has nothing to lose.
_NEEDS_BLOCK = {EXPERT_LANE.name: "experts", SELECTED_ROW_GATHER.name: "selected_rows"}


@dataclass(frozen=True)
class Verdict:
    """One fence asked about one geometry."""

    fence: Fence
    #: Empty when the pack is inside the fence.
    why_not: str = ""
    #: The pack has no such block, so the fence has nothing to say.
    absent: bool = False

    @property
    def serves(self) -> bool:
        return not self.why_not and not self.absent


@dataclass(frozen=True)
class LanePlan:
    """Every fence's answer for one pack."""

    geometry: Geometry
    verdicts: tuple[Verdict, ...]

    def verdict(self, fence: Fence) -> Verdict:
        return next(verdict for verdict in self.verdicts if verdict.fence is fence)

    def serves(self, fence: Fence) -> bool:
        return self.verdict(fence).serves

    @property
    def declined(self) -> tuple[Verdict, ...]:
        return tuple(verdict for verdict in self.verdicts if verdict.why_not)

    def lines(self, *, besides: tuple[Fence, ...] = ()) -> list[str]:
        """What a server prints at startup: nothing for a pack inside every
        fence; otherwise the geometry, then each fast path it does not get.

        ``besides`` are fences the caller reports in its own words.
        """

        declined = [verdict for verdict in self.declined if verdict.fence not in besides]
        if not declined:
            return []
        return [f"[mtplx] pack geometry: {self.geometry.describe()}"] + [
            f"[mtplx] {verdict.fence.name} off for this pack: {verdict.why_not}. Without it, {verdict.fence.without}."
            for verdict in declined
        ]

    def report(self) -> dict[str, Any]:
        """The block ``/health`` shows, with the calls each fence turned away so far."""

        return {
            "geometry": self.geometry.describe(),
            "serves": [verdict.fence.name for verdict in self.verdicts if verdict.serves],
            "not_applicable": [verdict.fence.name for verdict in self.verdicts if verdict.absent],
            "declined": {
                verdict.fence.name: {"why": verdict.why_not, "without": verdict.fence.without}
                for verdict in self.declined
            },
            "calls_declined": declines(),
        }


def survey(geometry: Geometry) -> LanePlan:
    """Ask every fence about ``geometry``."""

    verdicts = []
    for fence in FENCES:
        block = _NEEDS_BLOCK.get(fence.name)
        if block is not None and getattr(geometry, block) is None:
            verdicts.append(Verdict(fence, absent=True))
        else:
            verdicts.append(Verdict(fence, why_not=fence.why_not(geometry)))
    return LanePlan(geometry=geometry, verdicts=tuple(verdicts))


def plan(config: Mapping[str, Any] | None) -> LanePlan | None:
    """The lane plan of a pack's config, or None when it is not a hyper-connection trunk."""

    if not signature.is_qwen4(config):
        return None
    return survey(Geometry.from_config(config))


def declines() -> dict[str, dict[str, int]]:
    """Calls each fence refused in this process, by reason."""

    return {name: dict(reasons) for name, reasons in _DECLINES.items()}


def reset_declines() -> None:
    _DECLINES.clear()


__all__ = [
    "BF16_KERNELS",
    "DRAFT_VOCABULARY",
    "EXPERT_LANE",
    "FENCES",
    "FIXED_VERIFY",
    "Fence",
    "LanePlan",
    "RECURRENT_KERNELS",
    "RECURRENT_OUTPUT_KERNEL",
    "ROUNDED_BANK",
    "SELECTED_ROW_GATHER",
    "STREAM_KERNELS",
    "Verdict",
    "count_decline",
    "declines",
    "plan",
    "reset_declines",
    "survey",
]
