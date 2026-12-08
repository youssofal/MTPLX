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
import logging
import re
from typing import Any, Callable, Mapping

from . import signature
from .geometry import Geometry

logger = logging.getLogger(__name__)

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
        if isinstance(wanted, tuple):
            if sizes[name] not in wanted:
                choices = " or ".join(_plain(item) for item in wanted)
                return f"{name.replace('_', ' ')} is {_plain(sizes[name])}, built for {choices}"
        elif sizes[name] != wanted:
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

def _expert_lane_limits(geometry: Geometry) -> str:
    """Routed-expert kernels of the four-row verify forward and the draft rows.

    Admits Flash-Next (width=2560, experts=512, top_k=10, expert_width=640),
    Qwen4-35B-A3B (width=2048, experts=256, top_k=8, expert_width=512), and any
    other MoE geometry matching the route, routed-GLU, routed-down, and
    shared-expert kernel alignment contracts.
    """

    experts = geometry.experts
    if experts is None:
        return "no routed experts"
    if geometry.streams != 4:
        return f"streams is {geometry.streams}, built for 4"
    if geometry.width <= 0 or geometry.width % 512 != 0:
        return f"width is {geometry.width}, built for a multiple of 512"
    if experts.count <= 0 or experts.count % 128 != 0 or experts.count > 4096:
        return f"experts is {experts.count}, built for a multiple of 128 (up to 4096)"
    if not (1 <= experts.per_token <= experts.count):
        return f"experts per token is {experts.per_token}, built for 1..{experts.count}"
    if experts.width <= 0 or experts.width % 8 != 0 or experts.width % 64 != 0:
        return f"expert width is {experts.width}, built for a multiple of 64"
    if experts.shared_width != experts.width:
        return (
            f"shared expert width is {experts.shared_width}, "
            f"built to match expert width {experts.width}"
        )
    tg_bytes = (
        (32 + 32) * 4
        + experts.count * 4
        + experts.count * 2
        + (experts.count // 128) * 4
        + experts.per_token * 4
    )
    if tg_bytes > 32768:
        return (
            f"experts {experts.count} / top-{experts.per_token} route tail "
            f"exceeds 32 KiB threadgroup memory ({tg_bytes} bytes)"
        )
    return ""


#: Routed-expert kernels of the four-row verify forward and the draft rows.
EXPERT_LANE = Fence(
    name="expert_lane",
    without="routed experts run MLX's gather products: more launches and bytes in every expert block",
    check=_expert_lane_limits,
)

#: Maximum verify row widths of the Qwen4 fast verify kernels:
#: - ``hc_verify_read_q8`` serves up to 15 verify rows (``M <= 15``);
#: - ``moe_grouped_verify`` serves 2..16 verify rows (``2 <= M <= 16``);
#: - ``v3_gqa_paged_attend`` serves 1..16 verify rows (``1 <= M <= 16``).
#: Because a context-copy verify window forwards ``M = 1 + block_k`` rows,
#: keeping ``block_k <= 14`` (and ladder rung ``block_k = 12`` -> ``M in {9, 13}``)
#: guarantees every copy round stays strictly inside ALL three fast kernels.
HC_VERIFY_READ_MAX_ROWS = 15
MOE_GROUPED_VERIFY_MIN_ROWS = 2
MOE_GROUPED_VERIFY_MAX_ROWS = 16
FAST_COPY_WINDOW_MAX_ROWS = min(HC_VERIFY_READ_MAX_ROWS, MOE_GROUPED_VERIFY_MAX_ROWS)
FAST_COPY_WINDOW_MAX_BLOCK_K = FAST_COPY_WINDOW_MAX_ROWS - 1
RECOMMENDED_FAST_COPY_BLOCK_K = 12


def _moe_grouped_verify_limits(geometry: Geometry) -> str:
    """Coalesced multi-row MoE verify lane (``mtplx.kernels.moe_grouped_verify``).

    Reads each unique active expert weight once across ``M in [2, 16]`` rows
    (1.32x-1.38x MoE speedup on Flash-Next and Qwen4-35B-A3B). Unlike the
    M=4-only stage3 route kernel, supports decoupled shared-expert widths and
    both BF16 and FP16 packs.
    """

    experts = geometry.experts
    if experts is None:
        return "no routed experts"
    if geometry.float_type not in ("bfloat16", "float16"):
        return f"float type is {geometry.float_type}, built for bfloat16 or float16"
    if geometry.width <= 0 or geometry.width % 64 != 0:
        return f"width is {geometry.width}, built for a multiple of 64"
    if experts.width <= 0 or experts.width % 8 != 0:
        return f"expert width is {experts.width}, built for a multiple of 8"
    if experts.shared_width <= 0 or experts.shared_width % 64 != 0:
        return f"shared expert width is {experts.shared_width}, built for a multiple of 64"
    if not (1 <= experts.per_token <= 16):
        return f"experts per token is {experts.per_token}, built for 1..16"
    if experts.count < experts.per_token:
        return f"experts is {experts.count}, fewer than top_k {experts.per_token}"
    return ""


#: Coalesced multi-row MoE verify kernels (``M in [2, 16]``).
MOE_GROUPED_VERIFY = Fence(
    name="moe_grouped_verify",
    without="multi-row verify reads duplicated expert weights per row instead of coalescing unique active experts",
    check=_moe_grouped_verify_limits,
)


def fast_copy_window_max_block_k(config_or_geometry: Mapping[str, Any] | Geometry | None) -> int:
    """Largest ``block_k`` whose ``1 + block_k`` verify window stays inside all fast verify kernels."""

    if config_or_geometry is None:
        return FAST_COPY_WINDOW_MAX_BLOCK_K
    geom = (
        config_or_geometry
        if isinstance(config_or_geometry, Geometry)
        else Geometry.from_config(config_or_geometry)
    )
    max_rows = MOE_GROUPED_VERIFY_MAX_ROWS
    if geom.streams >= 2:
        max_rows = min(max_rows, HC_VERIFY_READ_MAX_ROWS)
    return max(1, max_rows - 1)


def recommended_fast_copy_block_k(config_or_geometry: Mapping[str, Any] | Geometry | None) -> int:
    """Recommended copy-lane ``block_k`` (12 -> ladder widths {9, 13} <= 15) for Qwen4 / Flash-Next."""

    cap = fast_copy_window_max_block_k(config_or_geometry)
    return min(RECOMMENDED_FAST_COPY_BLOCK_K, cap)

#: One-row and prefill reads of the hyper-connection streams.  The read at
#: verify widths (``mtplx.kernels.hc_verify_read``) takes its sizes from the
#: module and proves itself on the loaded weights, so it is not fenced here,
#: and it is what serves one row for a pack outside this fence.
STREAM_KERNELS = Fence(
    name="stream_kernels",
    without="the hyper-connection read runs its stock chain in prefill, and at one row "
    "wherever the verify-width read has not proved itself for one row on this pack",
    built_for={"width": (2048, 2560), "streams": 4, "stream_rank": (256, 320)},
)

#: Fused steps of a recurrent layer; they live in the layer's own head space
#: and do not depend on the trunk's width.
RECURRENT_KERNELS = Fence(
    name="recurrent_kernels",
    without="each recurrent layer runs its convolution, norm and state update as separate launches",
    built_for={
        "conv_width": (8192, 10_240),
        "key_width": 2048,
        "conv_kernel": 4,
        "key_head_dim": 128,
        "key_heads": 16,
        "value_heads": (32, 48),
        "value_head_dim": 128,
    },
)

#: The recurrent layer's fused output projection, which also writes the trunk's width.
RECURRENT_OUTPUT_KERNEL = Fence(
    name="recurrent_output_kernel",
    without="the recurrent layer's gated norm and output projection stay two launches",
    built_for={"value_heads": (32, 48), "value_head_dim": 128, "width": (2048, 2560)},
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

#: Kernels built for 16-bit floats (``bfloat16`` and ``float16``), each checking its inputs' type at the call and
#: keeping the stock chain on another (such as ``float32``): the hyper-connection read at prefill width
#: (``mtplx.kernels.hc_prefill``, ``prefill_hc_read``), the recurrent layer's prefill prework and gated norm
#: (``gdn_prefill_prework``, ``gdn_gated_norm``), the dense-band prefill attention (``qsa_dense_band_sdpa``), the
#: experts' prefill combine (``qwen4_moe_prefill_combine``), the draft step's attention rows (``qsa_draft_rows``) and
#: the routed experts' verify route (``qwen4_m4_route``). Both BF16 packs and FP16 siblings (M1 and M2) are inside
#: this fence; a non-16-bit pack is reported at startup instead of each call declining unseen.
HALF_FLOAT_KERNELS = Fence(
    name="half_float_kernels",
    without="prompts run the stock chains of the hyper-connection read, the recurrent layer's prework and gated norm, "
    "the dense-band attention and the experts' combine, and the draft step's attention and the experts' verify route "
    "are MLX's own",
    built_for={"float_type": ("bfloat16", "float16")},
)
#: Backwards-compatible alias for :data:`HALF_FLOAT_KERNELS`.
BF16_KERNELS = HALF_FLOAT_KERNELS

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
DENSE_27B_SHAPE = (5120, 17408)
DENSE_VERIFY_SHAPES = (DENSE_4B_SHAPE, DENSE_9B_SHAPE, DENSE_27B_SHAPE)

#: Strict Law 2 cell-fence bounds for pure-Metal ``v3_dense_mlp`` multi-row GEMV:
#: measured on M5 Max across 4B/9B/27B (Q4/g32, Q4/g64, Q8/g64) — wins 1.1x-2.3x
#: on speculative verify rows ``4 <= M <= 8`` while preserving stock MLX / Class-A
#: ``dense_mlp`` on ``M == 1`` decode and MLX NAX QMM on ``M > 8`` prefill.
V3_DENSE_MLP_MIN_ROWS = 4
V3_DENSE_MLP_MAX_ROWS = 8
V3_DENSE_MLP_BITS = (4, 5, 6, 8)
V3_DENSE_MLP_GROUP_SIZES = (32, 64)

#: Canonical V3 pure-Metal model families covered by ``v3_plan``.
V3_SUPPORTED_FAMILIES: tuple[str, ...] = (
    "qwen3_5",
    "qwen3_5_moe",
    "qwen4",
    "qwen4_moe",
    "qwen4_exp",
    "inkling2_loop",
    "gemma4",
)

#: Model types sharing the Qwen 3.5/3.6/3.8 interleaved M-RoPE vision fast lane
#: (both dense and MoE siblings; Law 1 forbids ``image_request_not_dense``
#: declines on vision-capable MoE checkpoints).
QWEN_MROPE_VISION_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_6",
        "qwen3_6_text",
        "qwen3_6_moe",
        "qwen3_6_moe_text",
        "prism_hadamard_qwen35",
    }
)

#: Apple M1 (Apple7) hard threadgroup ceiling for non-NAX Metal pipelines.
M1_MAX_THREADS_PER_THREADGROUP = 704

#: Raw Metal GPU family enum values (``MTLDevice.h``).
#: ``MTLGPUFamilyMetal4`` (5002) is intentionally excluded from tier gating
#: because macOS 26/27 exposes it across M1-M6 regardless of BF16 or NAX support.
MTL_GPU_FAMILY_APPLE7 = 1007
MTL_GPU_FAMILY_APPLE8 = 1008
MTL_GPU_FAMILY_APPLE9 = 1009
MTL_GPU_FAMILY_APPLE10 = 1010
MTL_GPU_FAMILY_APPLE11 = 1011
MTL_GPU_FAMILY_METAL4 = 5002


@dataclass(frozen=True)
class AppleChipSpec:
    """Hardware-capability classification for an Apple Silicon Mac generation."""

    generation: str
    apple_family: str
    apple_family_id: int
    gpu_arch_prefix: str
    chip_tier: str  # "M1_M2" | "M3_M4" | "M5_NAX"
    supports_bfloat: bool
    is_nax: bool


APPLE_GENERATION_SPECS: Mapping[str, AppleChipSpec] = {
    "m1": AppleChipSpec("m1", "Apple7", MTL_GPU_FAMILY_APPLE7, "g13", "M1_M2", False, False),
    "m2": AppleChipSpec("m2", "Apple8", MTL_GPU_FAMILY_APPLE8, "g14", "M1_M2", False, False),
    "m3": AppleChipSpec("m3", "Apple9", MTL_GPU_FAMILY_APPLE9, "g15", "M3_M4", True, False),
    "m4": AppleChipSpec("m4", "Apple9", MTL_GPU_FAMILY_APPLE9, "g16", "M3_M4", True, False),
    "m5": AppleChipSpec("m5", "Apple10", MTL_GPU_FAMILY_APPLE10, "g17", "M5_NAX", True, True),
    "m6": AppleChipSpec("m6", "Apple11", MTL_GPU_FAMILY_APPLE11, "g18", "M5_NAX", True, True),
}

APPLE_GPU_FAMILY_SPECS: Mapping[int, AppleChipSpec] = {
    MTL_GPU_FAMILY_APPLE7: APPLE_GENERATION_SPECS["m1"],
    MTL_GPU_FAMILY_APPLE8: APPLE_GENERATION_SPECS["m2"],
    MTL_GPU_FAMILY_APPLE9: APPLE_GENERATION_SPECS["m3"],
    MTL_GPU_FAMILY_APPLE10: APPLE_GENERATION_SPECS["m5"],
    MTL_GPU_FAMILY_APPLE11: APPLE_GENERATION_SPECS["m6"],
}

_ARCH_GEN_RE = re.compile(r"g(\d{2})", re.IGNORECASE)
_DEVICE_M_RE = re.compile(r"\bm([1-9]\d*)\b", re.IGNORECASE)
_FAMILY_NAME_RE = re.compile(r"apple\s*(\d+)", re.IGNORECASE)


def classify_apple_chip_tier(
    *,
    gpu_family: int | str | None = None,
    gpu_arch: str | None = None,
    device_name: str | None = None,
    generation: str | None = None,
    supports_metal4: bool = False,
) -> AppleChipSpec | None:
    """Classify M1-M6 (``Apple7``..``Apple11``) into ``M1_M2``, ``M3_M4``, or ``M5_NAX``.

    Mirrors ``native/engine/v3_metal_registry.mm``: ``supports_metal4`` (raw
    ``MTLGPUFamilyMetal4 == 5002``) is explicitly ignored for BF16 and NAX
    gating because macOS 26/27 reports Metal 4 on M1-M6 alike.
    """
    del supports_metal4  # Never infer BF16 or NAX from MTLGPUFamilyMetal4 (5002).

    if generation is not None:
        gen_key = str(generation).strip().lower()
        if gen_key in APPLE_GENERATION_SPECS:
            return APPLE_GENERATION_SPECS[gen_key]

    if gpu_arch:
        m = _ARCH_GEN_RE.search(str(gpu_arch))
        if m:
            arch_num = int(m.group(1))
            by_arch = {
                13: "m1",
                14: "m2",
                15: "m3",
                16: "m4",
                17: "m5",
                18: "m6",
            }
            if arch_num in by_arch:
                return APPLE_GENERATION_SPECS[by_arch[arch_num]]
            if arch_num > 18:
                return AppleChipSpec(
                    f"m{arch_num - 12}",
                    f"Apple{arch_num - 7}",
                    1000 + (arch_num - 7),
                    f"g{arch_num}",
                    "M5_NAX",
                    True,
                    True,
                )

    if device_name:
        m = _DEVICE_M_RE.search(str(device_name))
        if m:
            gen_num = int(m.group(1))
            gen_key = f"m{gen_num}"
            if gen_key in APPLE_GENERATION_SPECS:
                return APPLE_GENERATION_SPECS[gen_key]
            if gen_num > 6:
                return AppleChipSpec(
                    gen_key,
                    f"Apple{gen_num + 5}",
                    1000 + gen_num + 5,
                    f"g{gen_num + 12}",
                    "M5_NAX",
                    True,
                    True,
                )

    if gpu_family is not None:
        fam_id: int | None = None
        if isinstance(gpu_family, int) and not isinstance(gpu_family, bool):
            fam_id = int(gpu_family)
        else:
            raw = str(gpu_family).strip()
            if raw.isdigit():
                fam_id = int(raw)
            else:
                fm = _FAMILY_NAME_RE.search(raw)
                if fm:
                    fam_id = 1000 + int(fm.group(1))
        if fam_id == MTL_GPU_FAMILY_METAL4:
            return None
        if fam_id in APPLE_GPU_FAMILY_SPECS:
            return APPLE_GPU_FAMILY_SPECS[fam_id]
        if fam_id is not None and fam_id > MTL_GPU_FAMILY_APPLE11 and fam_id < 2000:
            apple_num = fam_id - 1000
            return AppleChipSpec(
                f"m{apple_num - 5}",
                f"Apple{apple_num}",
                fam_id,
                f"g{apple_num + 7}",
                "M5_NAX",
                True,
                True,
            )

    return None


def _dense_verify_limits(geometry: Geometry) -> str:
    from .candidate_shapes import DENSE_VERIFY_GEOMETRIES

    shape = (geometry.width, geometry.mlp_width)
    if shape not in DENSE_VERIFY_SHAPES:
        return f"unproved dense MLP {geometry.width}x{geometry.mlp_width}"
    expected = DENSE_VERIFY_GEOMETRIES.get(shape)
    if expected is None:
        return f"unproved dense MLP {geometry.width}x{geometry.mlp_width}"
    if (
        geometry.layers != int(expected["layers"])
        or geometry.heads != int(expected["heads"])
        or geometry.kv_heads != int(expected["kv_heads"])
        or geometry.head_dim != int(expected["head_dim"])
        or geometry.attention_layers != tuple(range(3, geometry.layers, 4))
        or geometry.streams != 1
        or geometry.experts is not None
    ):
        return "unproved hybrid attention geometry"
    r = geometry.recurrent
    expected_rec = (
        int(expected["key_heads"]),
        int(expected["value_heads"]),
        int(expected["key_dim"]),
        int(expected["value_dim"]),
        int(expected["conv_kernel"]),
    )
    if (r.key_heads, r.value_heads, r.key_dim, r.value_dim, r.conv_kernel) != expected_rec:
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
    HALF_FLOAT_KERNELS,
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


# ---------------------------------------------------------------------------
# MTPLX v3 Pure-Metal Hardware-Capability Fences & Universal Route Plans
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V3KernelCapability:
    """Single V3 pure-Metal kernel capability verdict for a model family & Mac."""

    name: str
    family_applicable: bool
    admitted: bool
    backend: str
    exactness_class: str
    cell_fence: str = ""
    reason: str = ""

    @property
    def serves(self) -> bool:
        return self.family_applicable and self.admitted

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family_applicable": self.family_applicable,
            "admitted": self.admitted,
            "serves": self.serves,
            "backend": self.backend,
            "exactness_class": self.exactness_class,
            "cell_fence": self.cell_fence,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class V3RoutePlan:
    """Pure-Metal capability & route plan across all V3 model families."""

    family: str
    model_type: str
    is_nax: bool
    dual_die: bool
    compute_mode: str
    has_vision: bool
    float_type: str
    kernels: tuple[V3KernelCapability, ...]
    supports_bfloat: bool = True

    def capability(self, name: str) -> V3KernelCapability:
        for cap in self.kernels:
            if cap.name == name:
                return cap
        raise KeyError(f"Unknown V3 kernel capability: {name!r}")

    def serves(self, name: str) -> bool:
        return self.capability(name).serves

    @property
    def served_kernels(self) -> tuple[str, ...]:
        return tuple(cap.name for cap in self.kernels if cap.serves)

    @property
    def declined(self) -> tuple[V3KernelCapability, ...]:
        return tuple(
            cap for cap in self.kernels if cap.family_applicable and not cap.admitted
        )

    def lines(self) -> list[str]:
        backend_tag = (
            "metal4_nax_dual_die"
            if (self.is_nax and self.dual_die)
            else ("metal4_nax" if self.is_nax else "metal3_simd")
        )
        out = [
            f"[mtplx v3] family={self.family} model_type={self.model_type} "
            f"backend={backend_tag} compute_mode={self.compute_mode} "
            f"vision={'present' if self.has_vision else 'absent'} "
            f"served={','.join(self.served_kernels) or 'none'}"
        ]
        for cap in self.declined:
            out.append(
                f"[mtplx v3] {cap.name} declined for {self.family}: {cap.reason}"
            )
        return out

    def report(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "model_type": self.model_type,
            "is_nax": self.is_nax,
            "dual_die": self.dual_die,
            "supports_bfloat": self.supports_bfloat,
            "compute_mode": self.compute_mode,
            "has_vision": self.has_vision,
            "float_type": self.float_type,
            "serves": list(self.served_kernels),
            "not_applicable": [
                cap.name for cap in self.kernels if not cap.family_applicable
            ],
            "declined": {
                cap.name: {"reason": cap.reason, "cell_fence": cap.cell_fence}
                for cap in self.declined
            },
            "kernels": {cap.name: cap.to_dict() for cap in self.kernels},
            "calls_declined": declines(),
        }


def v3_family_of(config: Mapping[str, Any] | None) -> str | None:
    """Resolve canonical V3 family name from a checkpoint config, or None."""

    if not isinstance(config, Mapping):
        return None
    mt = str(config.get("model_type") or "").strip().lower()
    text = signature.text_section(config)
    text_mt = str(text.get("model_type") or "").strip().lower() if isinstance(text, Mapping) else ""

    if mt.startswith("inkling2_loop") or text_mt.startswith("inkling2_loop"):
        return "inkling2_loop"
    if mt in ("gemma4", "gemma4_text") or text_mt in ("gemma4", "gemma4_text"):
        return "gemma4"

    from . import qwen4_defaults as q4d

    q4_var = q4d.qwen4_variant(config)
    if q4_var in ("qwen4", "qwen4_moe", "qwen4_exp"):
        return q4_var
    if signature.is_qwen4(config):
        num_experts = int(text.get("num_experts") or 0) if isinstance(text, Mapping) else 0
        return "qwen4_moe" if num_experts > 0 else "qwen4"

    found = signature.read(config)
    if found is not None:
        if found.family == signature.QWEN3_5_MOE:
            return "qwen3_5_moe"
        if found.family == signature.QWEN3_5:
            return "qwen3_5"
        if found.family == signature.QWEN4:
            num_experts = int(text.get("num_experts") or 0) if isinstance(text, Mapping) else 0
            return "qwen4_moe" if num_experts > 0 else "qwen4"

    if mt in (
        "qwen3_5_mtp",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_6_moe",
        "qwen3_6_moe_text",
    ) or text_mt in (
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_6_moe",
        "qwen3_6_moe_text",
    ):
        return "qwen3_5_moe"
    if mt in (
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_6",
        "qwen3_6_text",
        "prism_hadamard_qwen35",
    ) or text_mt in (
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_6",
        "qwen3_6_text",
    ):
        return "qwen3_5"
    return None


def vision_fast_lane_family_admitted(
    config_or_family: Mapping[str, Any] | str | None,
) -> bool:
    """Whether ``config_or_family`` belongs to a Law 1 vision fast-lane family.

    Includes both dense and MoE Qwen 3.5/3.6/3.8 checkpoints (preventing
    ``image_request_not_dense`` drift), Qwen 4 dense/MoE/Flash-Next, Gemma 4,
    and Inkling 2 Mini.
    """

    if config_or_family is None:
        return False
    if isinstance(config_or_family, Mapping):
        if not isinstance(config_or_family.get("vision_config"), Mapping):
            return False
        fam = v3_family_of(config_or_family)
        if fam in V3_SUPPORTED_FAMILIES:
            return True
        mt = str(config_or_family.get("model_type") or "").strip().lower()
        text = signature.text_section(config_or_family)
        text_mt = str(text.get("model_type") or "").strip().lower() if isinstance(text, Mapping) else ""
        return mt in QWEN_MROPE_VISION_MODEL_TYPES or text_mt in QWEN_MROPE_VISION_MODEL_TYPES
    raw = str(config_or_family).strip().lower()
    if raw == "inkling_2_mini":
        return True
    return raw in V3_SUPPORTED_FAMILIES or raw in QWEN_MROPE_VISION_MODEL_TYPES


def _config_float_type(text: Mapping[str, Any], config: Mapping[str, Any]) -> str:
    """Return the first declared dtype across ``text`` then outer ``config``."""

    for section in (text, config):
        if not isinstance(section, Mapping):
            continue
        for key in ("dtype", "torch_dtype"):
            val = section.get(key)
            if isinstance(val, str) and val.strip():
                return _dtype_name(val)
    return "bfloat16"


def _dtype_name(dtype: Any) -> str:
    if isinstance(dtype, str):
        raw = dtype.strip().lower()
        return raw.split(".")[-1] if "." in raw else raw
    raw = str(dtype).strip().lower()
    return raw.split(".")[-1] if "." in raw else raw


def v3_dense_mlp_admitted(
    m_rows: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    bits: int,
    group_size: int,
    dtype: Any,
    min_rows: int = V3_DENSE_MLP_MIN_ROWS,
    max_rows: int = V3_DENSE_MLP_MAX_ROWS,
    record_decline: bool = True,
) -> tuple[bool, str | None]:
    """Strict Law 2 cell-fence for pure-Metal ``v3_dense_mlp`` GEMV.

    Admits verify batches ``min_rows <= M <= max_rows`` (default ``4..8``)
    across any quantized dense Qwen geometry (4B, 9B, 27B, Qwen4 Dense) with
    zero closed-set shape tables. Explicitly preserves stock MLX / Class-A
    ``dense_mlp`` on ``M == 1`` decode and MLX NAX QMM on ``M > max_rows``
    prefill so neither end ever regresses.
    """

    m = int(m_rows)
    h = int(hidden_size)
    i = int(intermediate_size)
    b = int(bits)
    gs = int(group_size)
    dt = _dtype_name(dtype)

    reason: str | None = None
    if m == 1:
        reason = "m1_stock_mlx_preserved"
    elif m < int(min_rows):
        reason = f"small_m_{m}_below_{int(min_rows)}_stock_preserved"
    elif m > int(max_rows):
        reason = f"wide_m_{m}_above_{int(max_rows)}_stock_nax_qmm_preserved"
    elif dt not in ("bfloat16", "float16"):
        reason = f"unsupported_dtype_{dt}"
    elif b not in V3_DENSE_MLP_BITS:
        reason = f"unsupported_bits_{b}"
    elif gs not in V3_DENSE_MLP_GROUP_SIZES:
        reason = f"unsupported_group_size_{gs}"
    elif h <= 0 or i <= 0 or (h % gs) != 0 or (i % gs) != 0:
        reason = f"unaligned_dims_{h}x{i}_g{gs}"

    if reason is not None:
        if record_decline:
            count_decline("v3_dense_mlp", reason)
        return False, reason
    return True, None


def _resolve_v3_hw(
    is_nax: bool | None,
    dual_die: bool | None,
    supports_bfloat: bool | None = None,
) -> tuple[bool, bool, bool]:
    if is_nax is not None and dual_die is not None and supports_bfloat is not None:
        return bool(is_nax), bool(dual_die), bool(supports_bfloat)
    det_nax = bool(is_nax) if is_nax is not None else False
    det_dual = bool(dual_die) if dual_die is not None else False
    # Preserve explicit is_nax callers when supports_bfloat is omitted.
    det_bf16 = True if supports_bfloat is None else bool(supports_bfloat)
    try:
        from mtplx import nax_detect

        if is_nax is None:
            det_nax = bool(nax_detect.nax_available())
        if dual_die is None:
            det_dual = bool(nax_detect.dual_die_gpu())
        if supports_bfloat is None and is_nax is None:
            spec = classify_apple_chip_tier(gpu_arch=nax_detect.gpu_architecture())
            if spec is not None:
                det_bf16 = bool(spec.supports_bfloat)
        return det_nax, det_dual, det_bf16
    except Exception as exc:
        reason = f"nax_detect_failed:{type(exc).__name__}"
        count_decline("v3_hw_detect", reason)
        logger.warning(
            "v3 hardware detection failed (%s: %s); falling back to portable non-NAX defaults",
            type(exc).__name__,
            exc,
        )
        return det_nax, det_dual, det_bf16


def _normalize_compute_mode(compute_mode: Any) -> str:
    if compute_mode is None:
        return "lossless"
    wire = getattr(compute_mode, "wire_name", None)
    if isinstance(wire, str) and wire:
        return wire
    raw = str(compute_mode).strip().lower()
    if raw in ("lossless", "off", "0", "none", ""):
        return "lossless"
    if raw in ("smode_extreme", "extreme"):
        return "smode_extreme"
    if raw in ("smode_standard", "smode", "standard", "1", "on", "true"):
        return "smode_standard"
    return raw


def v3_plan(
    config: Mapping[str, Any] | None,
    *,
    is_nax: bool | None = None,
    dual_die: bool | None = None,
    supports_bfloat: bool | None = None,
    compute_mode: Any = "lossless",
    verify_width: int = 4,
    context_len: int = 4096,
) -> V3RoutePlan | None:
    """Build the V3 pure-Metal capability & route plan for any V3 model family.

    Covers all canonical V3 families with zero Flash-Next-only closed-set shape
    fences: ``qwen3_5`` (4B/9B/27B, incl. dense Qwen 3.6/3.8), ``qwen3_5_moe``
    (35B-A3B, incl. MoE Qwen 3.6), ``qwen4`` (Dense), ``qwen4_moe``,
    ``qwen4_exp`` (Flash-Next), ``inkling2_loop``, and ``gemma4``.
    """

    family = v3_family_of(config)
    if family is None or not isinstance(config, Mapping):
        return None

    hw_nax, hw_dual, hw_bf16 = _resolve_v3_hw(is_nax, dual_die, supports_bfloat)
    mode_wire = _normalize_compute_mode(compute_mode)
    text = signature.text_section(config)
    model_type = str(config.get("model_type") or text.get("model_type") or family)
    has_vision = isinstance(config.get("vision_config"), Mapping)
    float_type = _config_float_type(text, config)
    bf16_blocked = (not hw_bf16) and float_type == "bfloat16"

    backend_name = (
        "metal4_nax_splitk"
        if (hw_nax and hw_dual)
        else ("metal4_nax" if hw_nax else "metal3_simd")
    )

    if family == "gemma4":
        smode_on = mode_wire != "lossless"
        caps = (
            V3KernelCapability(
                name="v3_gdn_tree",
                family_applicable=False,
                admitted=False,
                backend="not_applicable",
                exactness_class="C",
            ),
            V3KernelCapability(
                name="v3_gqa_paged_attend",
                family_applicable=False,
                admitted=False,
                backend="not_applicable",
                exactness_class="C",
                cell_fence="gemma4 uses native sliding+full attention route",
            ),
            V3KernelCapability(
                name="v3_dense_mlp",
                family_applicable=False,
                admitted=False,
                backend="not_applicable",
                exactness_class="C",
            ),
            V3KernelCapability(
                name="v3_affine_moe_panel",
                family_applicable=False,
                admitted=False,
                backend="not_applicable",
                exactness_class="C",
            ),
            V3KernelCapability(
                name="v3_hc_decode",
                family_applicable=False,
                admitted=False,
                backend="not_applicable",
                exactness_class="C",
            ),
            V3KernelCapability(
                name="v3_qsa_index",
                family_applicable=False,
                admitted=False,
                backend="not_applicable",
                exactness_class="C",
            ),
            V3KernelCapability(
                name="v3_inkling_loop",
                family_applicable=False,
                admitted=False,
                backend="not_applicable",
                exactness_class="A/B/C",
            ),
            V3KernelCapability(
                name="v3_vision_fast_lane",
                family_applicable=has_vision,
                admitted=has_vision,
                backend=(
                    "gemma4_vision_tower_untouched_bf16"
                    if float_type == "bfloat16"
                    else "gemma4_vision_tower_untouched_fp16"
                ),
                exactness_class="A",
                cell_fence="law1_vision_untouched_precision",
            ),
            V3KernelCapability(
                name="v3_smode_hooks",
                family_applicable=smode_on,
                admitted=smode_on,
                backend=mode_wire if smode_on else "off_zero_leak",
                exactness_class="lossy_opt_in" if smode_on else "A",
                cell_fence="strictly_opt_in_zero_overhead_when_lossless",
            ),
        )
        return V3RoutePlan(
            family=family,
            model_type=model_type,
            is_nax=hw_nax,
            dual_die=hw_dual,
            compute_mode=mode_wire,
            has_vision=has_vision,
            float_type=float_type,
            kernels=caps,
            supports_bfloat=hw_bf16,
        )

    if family == "inkling2_loop":
        head_dim = int(text.get("head_dim") or 128)
        inkling_reason = ""
        if head_dim != 128:
            inkling_reason = f"unsupported_head_dim_{head_dim}"
        elif bf16_blocked:
            inkling_reason = "bfloat16_requires_apple9_use_fp16_sibling"
        caps = (
            V3KernelCapability(
                name="v3_gdn_tree",
                family_applicable=False,
                admitted=False,
                backend="not_applicable",
                exactness_class="C",
            ),
            V3KernelCapability(
                name="v3_gqa_paged_attend",
                family_applicable=False,
                admitted=False,
                backend="not_applicable",
                exactness_class="C",
                cell_fence="inkling uses native attend_nax / draft_ring",
            ),
            V3KernelCapability(
                name="v3_dense_mlp",
                family_applicable=False,
                admitted=False,
                backend="not_applicable",
                exactness_class="C",
            ),
            V3KernelCapability(
                name="v3_affine_moe_panel",
                family_applicable=False,
                admitted=False,
                backend="not_applicable",
                exactness_class="C",
                cell_fence="inkling uses native fused expert stages",
            ),
            V3KernelCapability(
                name="v3_hc_decode",
                family_applicable=False,
                admitted=False,
                backend="not_applicable",
                exactness_class="C",
            ),
            V3KernelCapability(
                name="v3_qsa_index",
                family_applicable=False,
                admitted=False,
                backend="not_applicable",
                exactness_class="C",
            ),
            V3KernelCapability(
                name="v3_inkling_loop",
                family_applicable=True,
                admitted=(not inkling_reason),
                backend="nax_mpp_bfloat" if hw_nax else "simd_portable",
                exactness_class="A/B/C",
                cell_fence="w8_b1_default + toggleable(bfloat_mma,cached_residual_mix) + m5_8row_short_conv_guard + v3_grammar_gpu",
                reason=inkling_reason,
            ),
            V3KernelCapability(
                name="v3_vision_fast_lane",
                family_applicable=has_vision,
                admitted=has_vision,
                backend="inkling_vision_tower_untouched_bf16" if float_type == "bfloat16" else "inkling_vision_tower_untouched_fp16",
                exactness_class="A",
                cell_fence="law1_vision_untouched_precision",
            ),
            V3KernelCapability(
                name="v3_smode_hooks",
                family_applicable=(mode_wire != "lossless"),
                admitted=(mode_wire != "lossless"),
                backend=mode_wire if mode_wire != "lossless" else "off_zero_leak",
                exactness_class="lossy_opt_in" if mode_wire != "lossless" else "A",
                cell_fence="strictly_opt_in_zero_overhead_when_lossless",
            ),
        )
        return V3RoutePlan(
            family=family,
            model_type=model_type,
            is_nax=hw_nax,
            dual_die=hw_dual,
            compute_mode=mode_wire,
            has_vision=has_vision,
            float_type=float_type,
            kernels=caps,
            supports_bfloat=hw_bf16,
        )

    # Hybrid Qwen families (qwen3_5, qwen3_5_moe, qwen4, qwen4_moe, qwen4_exp).
    geom = Geometry.from_config(config)
    float_type = _dtype_name(geom.float_type)
    bf16_blocked = (not hw_bf16) and float_type == "bfloat16"

    # 1. v3_gdn_tree: zero closed-set shape fences (any B, Hv % Hk == 0, Dk <= 1024).
    rec = geom.recurrent
    gdn_applicable = bool(geom.recurrent_layers)
    gdn_reason = ""
    if gdn_applicable:
        if rec.key_heads <= 0 or rec.value_heads <= 0 or (rec.value_heads % rec.key_heads) != 0:
            gdn_reason = f"invalid_gdn_heads_{rec.value_heads}_{rec.key_heads}"
        elif rec.key_dim <= 0 or rec.value_dim <= 0 or rec.key_dim > 1024:
            gdn_reason = f"unsupported_gdn_dims_dk{rec.key_dim}_dv{rec.value_dim}"

    # 2. v3_gqa_paged_attend: DIM_MAJOR_V for dense KV, TOKEN_MAJOR for QSA;
    #    explicitly preserves M1-M4 FP16 64K+ 16/4/256 & small-Mac routes.
    attn_applicable = bool(geom.attention_layers)
    kv_layout_tag = "token_major" if geom.selected_rows is not None else "dim_major_v"
    attn_reason = ""
    if attn_applicable:
        if float_type not in ("bfloat16", "float16"):
            attn_reason = f"unsupported_dtype_{float_type}"
        elif bf16_blocked:
            attn_reason = "bfloat16_requires_apple9_use_fp16_sibling"
        elif geom.head_dim not in (64, 128, 256):
            attn_reason = f"unsupported_head_dim_{geom.head_dim}"
        elif geom.heads <= 0 or geom.kv_heads <= 0 or (geom.heads % geom.kv_heads) != 0:
            attn_reason = f"invalid_gqa_{geom.heads}_{geom.kv_heads}"
        elif not (1 <= int(verify_width) <= 16):
            attn_reason = f"unsupported_verify_width_{verify_width}"
        elif (
            not hw_nax
            and float_type == "float16"
            and int(context_len) >= 65536
            and (geom.heads, geom.kv_heads, geom.head_dim) == (16, 4, 256)
        ):
            attn_reason = "older_fp16_long_preserved"

    # 3. v3_dense_mlp: strict Law 2 cell-fenced (M in [4, 8] GEMV, M=1 & M>8 stock MLX).
    is_dense = geom.experts is None and geom.mlp_width is not None
    quant_cfg = (
        config.get("quantization")
        or config.get("quantization_config")
        or (
            (text.get("quantization") or text.get("quantization_config"))
            if isinstance(text, Mapping)
            else None
        )
    )
    q_bits = int(quant_cfg.get("bits", 4)) if isinstance(quant_cfg, Mapping) and quant_cfg.get("bits") else 4
    q_gs = int(quant_cfg.get("group_size", 64)) if isinstance(quant_cfg, Mapping) and quant_cfg.get("group_size") else 64
    dense_mlp_ok = False
    dense_mlp_reason = ""
    if is_dense:
        if bf16_blocked:
            dense_mlp_ok = False
            dense_mlp_reason = "bfloat16_requires_apple9_use_fp16_sibling"
        else:
            dense_mlp_ok, why_mlp = v3_dense_mlp_admitted(
                max(V3_DENSE_MLP_MIN_ROWS, min(int(verify_width), V3_DENSE_MLP_MAX_ROWS)),
                geom.width,
                int(geom.mlp_width or 0),
                bits=q_bits,
                group_size=q_gs,
                dtype=float_type,
                record_decline=False,
            )
            dense_mlp_reason = why_mlp or ""

    # 4. v3_affine_moe_panel: MoE trunks (qwen3_5_moe, qwen4_moe, qwen4_exp).
    is_moe = geom.experts is not None
    moe_reason = ""
    if is_moe:
        assert geom.experts is not None
        if float_type not in ("bfloat16", "float16"):
            moe_reason = f"unsupported_dtype_{float_type}"
        elif bf16_blocked:
            moe_reason = "bfloat16_requires_apple9_use_fp16_sibling"
        elif geom.experts.width % 32 != 0 or geom.width % 32 != 0:
            moe_reason = f"unaligned_moe_dims_{geom.width}x{geom.experts.width}"
    moe_grouped_ok = is_moe and not MOE_GROUPED_VERIFY.why_not(geom)
    moe_cell_fence = (
        f"preserve_classA_expert_block_on_35b_m1_to_m4+coalesced_verify_m{MOE_GROUPED_VERIFY_MIN_ROWS}_to_m{MOE_GROUPED_VERIFY_MAX_ROWS}"
        if (moe_grouped_ok and family in ("qwen4_exp", "qwen4_moe"))
        else "preserve_classA_expert_block_on_35b_m1_to_m4"
    )

    # 5. v3_hc_decode: 2-launch hyper-connection decode for ANY streams >= 2 (zero 2560 hardcode).
    hc_applicable = geom.streams >= 2
    hc_reason = ""
    if hc_applicable:
        if geom.stream_rank is None or int(geom.stream_rank) <= 0 or (geom.width % 32) != 0:
            hc_reason = f"unsupported_hc_dims_w{geom.width}_r{geom.stream_rank}"

    # 6. v3_qsa_index: pure-Metal QSA indexer for ANY QSA head count/dim/ratio (zero closed-set fences).
    qsa_applicable = geom.selected_rows is not None
    qsa_reason = ""
    if qsa_applicable:
        assert geom.selected_rows is not None
        if geom.selected_rows.head_dim <= 0 or (geom.selected_rows.head_dim % 32) != 0:
            qsa_reason = f"unsupported_qsa_head_dim_{geom.selected_rows.head_dim}"
        elif geom.selected_rows.ratio <= 0:
            qsa_reason = f"unsupported_qsa_ratio_{geom.selected_rows.ratio}"

    # 7. Law 1 vision fast lane (zero silent slow fallback; vision tower untouched BF16/FP16).
    vision_backend = (
        "qwen_mrope_fast_lane_bf16"
        if float_type == "bfloat16"
        else "qwen_mrope_fast_lane_fp16"
    )

    # 8. Opt-in S-Mode hooks (strictly OFF / zero-leak when lossless).
    smode_on = mode_wire != "lossless"
    smode_family_detail = (
        "qsa_rot8+gdn_dv+prefill_w4a8"
        if qsa_applicable
        else "tiered_rot_kv+gdn_dv+prefill_w4a8"
    )

    caps = (
        V3KernelCapability(
            name="v3_gdn_tree",
            family_applicable=gdn_applicable,
            admitted=gdn_applicable and not gdn_reason,
            backend=backend_name,
            exactness_class="C",
            cell_fence=f"hv={rec.value_heads},hk={rec.key_heads},dv={rec.value_dim},dk={rec.key_dim},zero_bleed_commit",
            reason=gdn_reason,
        ),
        V3KernelCapability(
            name="v3_gqa_paged_attend",
            family_applicable=attn_applicable,
            admitted=attn_applicable and not attn_reason,
            backend=f"{backend_name}:{kv_layout_tag}",
            exactness_class="C",
            cell_fence=f"layout={kv_layout_tag},split_kv={'ultra_160tg' if hw_dual else 'max_80tg'},preserve_m1_m4_fp16_64k",
            reason=attn_reason,
        ),
        V3KernelCapability(
            name="v3_dense_mlp",
            family_applicable=is_dense,
            admitted=is_dense and dense_mlp_ok,
            backend=f"{backend_name}:gemv_m{V3_DENSE_MLP_MIN_ROWS}_{V3_DENSE_MLP_MAX_ROWS}",
            exactness_class="C",
            cell_fence=f"M in [{V3_DENSE_MLP_MIN_ROWS},{V3_DENSE_MLP_MAX_ROWS}]; M=1_and_M>{V3_DENSE_MLP_MAX_ROWS}_stock_mlx",
            reason=dense_mlp_reason,
        ),
        V3KernelCapability(
            name="v3_affine_moe_panel",
            family_applicable=is_moe,
            admitted=is_moe and not moe_reason,
            backend=backend_name,
            exactness_class="C",
            cell_fence=moe_cell_fence,
            reason=moe_reason,
        ),
        V3KernelCapability(
            name="v3_hc_decode",
            family_applicable=hc_applicable,
            admitted=hc_applicable and not hc_reason,
            backend=backend_name,
            exactness_class="C",
            cell_fence=(
                f"streams={geom.streams},rank={geom.stream_rank},"
                f"width={geom.width},hc_verify_max_rows={HC_VERIFY_READ_MAX_ROWS}"
            ),
            reason=hc_reason,
        ),
        V3KernelCapability(
            name="v3_qsa_index",
            family_applicable=qsa_applicable,
            admitted=qsa_applicable and not qsa_reason,
            backend=backend_name,
            exactness_class="C",
            cell_fence=(
                f"h_idx={geom.selected_rows.heads},d_idx={geom.selected_rows.head_dim},ratio={geom.selected_rows.ratio}"
                if geom.selected_rows is not None
                else ""
            ),
            reason=qsa_reason,
        ),
        V3KernelCapability(
            name="v3_inkling_loop",
            family_applicable=False,
            admitted=False,
            backend="not_applicable",
            exactness_class="A/B/C",
        ),
        V3KernelCapability(
            name="v3_vision_fast_lane",
            family_applicable=has_vision,
            admitted=has_vision,
            backend=vision_backend,
            exactness_class="A",
            cell_fence="law1_vision_untouched_precision+mrope_fast_lane",
        ),
        V3KernelCapability(
            name="v3_smode_hooks",
            family_applicable=smode_on,
            admitted=smode_on,
            backend=f"{mode_wire}:{smode_family_detail}" if smode_on else "off_zero_leak",
            exactness_class="lossy_opt_in" if smode_on else "A",
            cell_fence="strictly_opt_in_zero_overhead_when_lossless",
        ),
    )

    return V3RoutePlan(
        family=family,
        model_type=model_type,
        is_nax=hw_nax,
        dual_die=hw_dual,
        compute_mode=mode_wire,
        has_vision=has_vision,
        float_type=float_type,
        kernels=caps,
        supports_bfloat=hw_bf16,
    )


__all__ = [
    "APPLE_GENERATION_SPECS",
    "APPLE_GPU_FAMILY_SPECS",
    "AppleChipSpec",
    "BF16_KERNELS",
    "DENSE_27B_SHAPE",
    "DENSE_4B_SHAPE",
    "DENSE_9B_SHAPE",
    "DENSE_VERIFY",
    "DENSE_VERIFY_SHAPES",
    "DRAFT_VOCABULARY",
    "EXPERT_LANE",
    "FAST_COPY_WINDOW_MAX_BLOCK_K",
    "FAST_COPY_WINDOW_MAX_ROWS",
    "FENCES",
    "FIXED_VERIFY",
    "Fence",
    "HALF_FLOAT_KERNELS",
    "HC_VERIFY_READ_MAX_ROWS",
    "LanePlan",
    "M1_MAX_THREADS_PER_THREADGROUP",
    "MOE_GROUPED_VERIFY",
    "MOE_GROUPED_VERIFY_MAX_ROWS",
    "MOE_GROUPED_VERIFY_MIN_ROWS",
    "MTL_GPU_FAMILY_APPLE10",
    "MTL_GPU_FAMILY_APPLE11",
    "MTL_GPU_FAMILY_APPLE7",
    "MTL_GPU_FAMILY_APPLE8",
    "MTL_GPU_FAMILY_APPLE9",
    "MTL_GPU_FAMILY_METAL4",
    "QWEN_MROPE_VISION_MODEL_TYPES",
    "RECOMMENDED_FAST_COPY_BLOCK_K",
    "RECURRENT_KERNELS",
    "RECURRENT_OUTPUT_KERNEL",
    "ROUNDED_BANK",
    "SELECTED_ROW_GATHER",
    "STREAM_KERNELS",
    "V3KernelCapability",
    "V3RoutePlan",
    "V3_DENSE_MLP_BITS",
    "V3_DENSE_MLP_GROUP_SIZES",
    "V3_DENSE_MLP_MAX_ROWS",
    "V3_DENSE_MLP_MIN_ROWS",
    "V3_SUPPORTED_FAMILIES",
    "Verdict",
    "classify_apple_chip_tier",
    "count_decline",
    "declines",
    "fast_copy_window_max_block_k",
    "plan",
    "recommended_fast_copy_block_k",
    "reset_declines",
    "survey",
    "v3_dense_mlp_admitted",
    "v3_family_of",
    "v3_plan",
    "vision_fast_lane_family_admitted",
]
