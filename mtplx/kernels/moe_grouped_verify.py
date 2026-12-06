# Portions of this file are adapted from MLX.
# Copyright (c) 2024 Apple Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Class-A bit-exact expert-coalesced + shared-fused MoE verify kernels.

Fuses routed experts, shared expert (``gate+up+SwiGLU``, ``shared_expert_gate``
sigmoid, and ``down``), weighted routed combine, and optional hyper-connection
residual write across decode and speculative verify widths ``M = 1..16``:

* **Narrow widths (``M <= 3``, ``E % 128 == 0``, ``E <= 512``) — 3 launches/layer:**
  1. ``route_logits``: router logits ``[M, E]`` (+ ``shared_logits [M]``).
  2. ``folded_route_glu_shared``: per-row inline ``softmax + top-k + renorm``
     (zero CSR overhead) + split routed ``gate+up+SwiGLU`` + appended
     lightweight shared ``gate+up+SwiGLU`` TGs on a 2D grid.
  3. ``fused_routed_down_shared``: single-launch routed down + parallel shared
     down SG + exact stride-8 combine + gated shared add + optional hyper
     residual write.
* **Verify widths (``4 <= M <= 10``) — 4 launches/layer:**
  1. ``route_logits`` (high-occupancy 1–4 rows/TG saturating all GPU cores).
  2. ``route_tail_grouped`` (single-TG fused softmax + top-K + CSR, including
     2-pass looping for ``E = 512`` at ``M = 9..16`` with zero extra launch).
  3. ``grouped_routed_glu_shared``: coalesced unique-expert routed
     ``gate+up+SwiGLU`` + appended lightweight shared ``gate+up+SwiGLU`` TGs.
  4. ``fused_routed_down_shared``: single-launch routed + shared down + combine
     + optional residual write (works across Q4/Q8, g32/g64, fast/plain,
     BF16/FP16, with or without residual or shared expert).
* **Wide copy-window widths (``11 <= M <= 16``) — 5 launches/layer:**
  Uses coalesced ``grouped_routed_down`` + ``reduce_shared_residual`` so each
  active expert's down weights are read once across all sharing rows.
* **Zero-copy 1-expert view binding (``one_expert_view``):**
  Binds ``mx.contiguous(w)[:1]`` (same ``MTLBuffer``, offset 0, full backing
  length) on 3D stacked ``[E, ...]`` expert tensors so MLX's command-buffer size
  limiter never fragments MoE layers into 40–87 command buffers on eager/fallback
  paths while preserving full pinned buffers inside native ``ReplaySite``.
* **Clean shared-expert fallback:**
  Automatically fuses shared expert weights when present and supported
  (including independent ``shared_expert_gate`` quantization), and cleanly runs
  routed-only fused kernels + stock shared fallback when a block has no shared
  expert or a differently quantized shared expert.

Preserves MLX 0.32.2's exact ``qmv_fast_impl`` / ``qmv_impl`` (at ``M = 1`` and
routed experts), ``qmv_wide_impl`` (at ``M >= 2`` router/shared),
``col_reduce_small`` stride-8 reduction, and 16-bit rounding boundaries
bit-for-bit (Class A, including ``-0.0`` sign and sharp cancelling inputs).

Supported architectures and packings:
* ``Qwen4-35B-A3B`` (``H=2048, I=512, shared_I=512, E=256, K=8``)
* ``Qwen3.8-Flash-Next`` (``H=2560, I=640/1024, shared_I=640/1024, E=512, K=10``)
* General ``(H, I, E, K)`` with ``H % 64 == 0``, ``I % 8 == 0``,
  ``1 <= K <= 16``, ``1 <= M <= 16``, ``M * K <= 256``
* ``bits in (4, 8)``, ``group_size in (32, 64)`` across ``bfloat16`` & ``float16``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, NamedTuple, Optional

import mlx.core as mx
import mlx.nn as nn

from mtplx import nax_detect
from mtplx.kernels import launch_cuts
from mtplx.kernels import moe_persistent_m27 as _m27
from mtplx.kernels import qwen4_m4_stage3 as _stage3_k
from mtplx.kernels.qwen4_stream_dtype import (
    SUPPORTED_STREAM_DTYPES as SUPPORTED_DTYPES,
    check_stream_dtype,
    kernel_suffix,
    specialize,
)

CUT = "moe_grouped_verify"

MIN_ROWS = 1
MAX_ROWS = 16
MIN_TOP_K = 1
MAX_TOP_K = 16
MAX_PAIRS = 256
#: Maximum width at which ``softmax + top-k`` folds directly into ``gate+up``.
FOLD_ROUTE_MAX_ROWS = 3
#: Row chunk width processed per register pass inside coalesced QMV kernels.
_CHUNK = 4

SUPPORTED_BITS = (4, 8)
SUPPORTED_GROUPS = (32, 64)

_ATTR = "_mtplx_moe_grouped_verify"
_PACKING_ATTR = "_mtplx_moe_grouped_packing"
_GEOM_ATTR = "_mtplx_moe_grouped_geom"
_DTYPE_ATTR = "_mtplx_moe_grouped_dtype"
_DOWN_MODE_ATTR = "_mtplx_moe_grouped_down_mode"
_VIEW1_ATTR = "_mtplx_moe_grouped_view1"

_ENGAGED: set[tuple[int, str, str]] = set()
_REPORT: dict[str, Any] = {}


class GroupedMoePacking(NamedTuple):
    """Quantization packing of an MoE block served by ``moe_grouped_verify``."""

    routed_bits: int = 4
    routed_group: int = 32
    shared_bits: int = 8
    shared_group: int = 64
    router_bits: int = 8
    router_group: int = 64
    shared_gate_bits: int = 0
    shared_gate_group: int = 0
    has_shared: bool = True
    routed_down_bits: Optional[int] = None
    routed_down_group: Optional[int] = None

    @property
    def eff_shared_gate_bits(self) -> int:
        return int(self.shared_gate_bits) if int(self.shared_gate_bits) else int(self.shared_bits)

    @property
    def eff_shared_gate_group(self) -> int:
        return int(self.shared_gate_group) if int(self.shared_gate_group) else int(self.shared_group)

    @property
    def eff_routed_down_bits(self) -> int:
        return int(self.routed_bits) if self.routed_down_bits is None else int(self.routed_down_bits)

    @property
    def eff_routed_down_group(self) -> int:
        return int(self.routed_group) if self.routed_down_group is None else int(self.routed_down_group)


BARE_SPEED = GroupedMoePacking(
    routed_bits=4, routed_group=64, shared_bits=4, shared_group=64
)
OPTIMIZED_SPEED = GroupedMoePacking(
    routed_bits=4, routed_group=32, shared_bits=8, shared_group=64
)
OPTIMIZED_QUALITY = GroupedMoePacking(
    routed_bits=8, routed_group=64, shared_bits=8, shared_group=64
)


class GroupedMoeGeometry(NamedTuple):
    """Static geometry of a verified MoE block."""

    hidden: int = 2048
    num_experts: int = 256
    top_k: int = 8
    inter: int = 512
    shared_inter: int = 512
    hc_count: int = 4
    norm_topk_prob: bool = True


class ExpertGroups(NamedTuple):
    """Compact CSR expert-grouping tables produced on GPU with static shapes."""

    unique_experts: mx.array  # [P] uint32
    pair_offsets: mx.array    # [P + 1] uint32
    pair_indices: mx.array    # [P] uint32 (flat pair_idx = row * K + k_slot)
    num_unique: mx.array      # [1] uint32


# ---------------------------------------------------------------------------
# Zero-copy 1-expert view binding (avoids MLX 50 MB CB fragmentation)
# ---------------------------------------------------------------------------


def one_expert_view(arr: mx.array) -> mx.array:
    """Return a zero-copy 1-expert slice ``arr[:1]`` over a contiguous 3D tensor.

    Ensures ``arr`` is row-contiguous *before* taking ``[:1]`` so MLX never
    materializes a truncated 1-expert copy of a strided/transposed tensor.
    For an already-contiguous ``[E, N, K]`` weight tensor, ``mx.contiguous`` is
    a zero-launch metadata no-op and ``[:1]`` shares the exact same ``MTLBuffer``
    at offset 0 with full backing buffer length (preserving ``ReplaySite``
    weight pinning while reducing MLX's command-buffer byte accounting by ``E``x).
    """

    if arr.ndim < 3 or int(arr.shape[0]) <= 1:
        return arr
    return mx.contiguous(arr)[:1]


def _maybe_view1(
    w: mx.array, s: mx.array, b: mx.array, *, use_one_expert_view: bool = True
) -> tuple[mx.array, mx.array, mx.array]:
    if not use_one_expert_view:
        return w, s, b
    return one_expert_view(w), one_expert_view(s), one_expert_view(b)


def _cached_routed_views(
    block: Any,
    *,
    use_one_expert_view: bool = True,
) -> tuple[tuple[mx.array, mx.array, mx.array], tuple[mx.array, mx.array, mx.array]]:
    """Return (gu_pack, down_pack) for ``block.switch_mlp``, caching evaluated ``[:1]`` views."""

    routed = block.switch_mlp
    raw_gu = (routed.gu_weight, routed.gu_scales, routed.gu_biases)
    raw_dn = (routed.down_proj.weight, routed.down_proj.scales, routed.down_proj.biases)
    if not use_one_expert_view:
        return raw_gu, raw_dn
    key = tuple(id(t) for t in (*raw_gu, *raw_dn))
    cached = getattr(block, _VIEW1_ATTR, None)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    gu_v1 = tuple(one_expert_view(t) for t in raw_gu)
    dn_v1 = tuple(one_expert_view(t) for t in raw_dn)
    return gu_v1, dn_v1


def _prime_routed_views(block: Any) -> None:
    """Pre-evaluate and cache ``[:1]`` views at install time (zero per-step slice ops)."""

    routed = block.switch_mlp
    raw_gu = (routed.gu_weight, routed.gu_scales, routed.gu_biases)
    raw_dn = (routed.down_proj.weight, routed.down_proj.scales, routed.down_proj.biases)
    gu_v1 = tuple(one_expert_view(t) for t in raw_gu)
    dn_v1 = tuple(one_expert_view(t) for t in raw_dn)
    mx.eval(*gu_v1, *dn_v1)
    key = tuple(id(t) for t in (*raw_gu, *raw_dn))
    setattr(block, _VIEW1_ATTR, (key, gu_v1, dn_v1))


# ---------------------------------------------------------------------------
# Activation and shared-gate lookup tables (exact at all 65,536 16-bit values)
# ---------------------------------------------------------------------------


def _all_16bit(dtype: Any) -> mx.array:
    check_stream_dtype(dtype, "moe_grouped_verify table dtype")
    return mx.view(mx.arange(1 << 16, dtype=mx.uint32).astype(mx.uint16), dtype)


@lru_cache(maxsize=4)
def silu_table(dtype: Any = mx.bfloat16, *, compiled: bool = True) -> mx.array:
    """``silu(gate)`` at every 16-bit input of ``dtype`` for the requested lowering."""

    values = _all_16bit(dtype)
    ones = mx.ones((1 << 16,), dtype=dtype)
    fn = (
        mx.compile(lambda g, u: nn.silu(g) * u)
        if compiled
        else (lambda g, u: nn.silu(g) * u)
    )
    table = fn(values, ones)
    mx.eval(table)
    return table


@lru_cache(maxsize=2)
def _silu_tables_agree(dtype: Any) -> bool:
    return launch_cuts.bits_equal(
        silu_table(dtype, compiled=True),
        silu_table(dtype, compiled=False),
    )


@lru_cache(maxsize=4)
def gate_table(dtype: Any = mx.bfloat16, *, fused: bool = True) -> mx.array:
    """Shared-expert gate sigmoid at every 16-bit input of ``dtype``."""

    values = _all_16bit(dtype)
    if fused:
        ones = mx.ones((1 << 16,), dtype=dtype)
        table = mx.compile(lambda x, o: mx.sigmoid(x) * o)(values, ones)
    else:
        table = mx.sigmoid(values)
    mx.eval(table)
    return table


def _tables_for_context(dtype: Any, context: Optional[str]) -> tuple[mx.array, mx.array]:
    if context is None:
        context = launch_cuts.call_context() or launch_cuts.COMPILED
    compiled = context == launch_cuts.COMPILED
    silu = silu_table(dtype, compiled=(True if _silu_tables_agree(dtype) else compiled))
    fused_gate = context != launch_cuts.EAGER_PLAIN
    gates = gate_table(dtype, fused=fused_gate)
    return silu, gates


# ---------------------------------------------------------------------------
# Geometry, packing, and capability helpers
# ---------------------------------------------------------------------------


def routed_uses_fast(in_dim: int, out_dim: int, bits: int) -> bool:
    """True when MLX 0.32.2's affine ``gather_qmm`` / ``qmv`` picks ``qmv_fast_impl``."""

    fast_block = 512 if int(bits) == 4 else 256
    return int(in_dim) % fast_block == 0 and int(out_dim) % 8 == 0


def can_fold_route(rows: int, num_experts: int) -> bool:
    """True when ``softmax + top-k`` folds directly into the ``gate+up`` launch."""

    m, e = int(rows), int(num_experts)
    return 1 <= m <= FOLD_ROUTE_MAX_ROWS and e % 128 == 0 and 128 <= e <= 512


def supported(
    hidden: int,
    intermediate: int,
    num_experts: int,
    top_k: int,
    *,
    rows: int = 4,
    routed_bits: int = 4,
    routed_group: int = 32,
    routed_down_bits: Optional[int] = None,
    routed_down_group: Optional[int] = None,
    shared_bits: int = 8,
    shared_group: int = 64,
    shared_inter: Optional[int] = None,
    router_bits: int = 8,
    router_group: int = 64,
    shared_gate_bits: Optional[int] = None,
    shared_gate_group: Optional[int] = None,
    has_shared: bool = True,
    hc_count: int = 4,
    dtype: Any = mx.bfloat16,
) -> bool:
    """Capability gate for coalesced + shared-fused MoE verify kernels."""

    h = int(hidden)
    inter = int(intermediate)
    e = int(num_experts)
    k = int(top_k)
    m = int(rows)
    rb, rg = int(routed_bits), int(routed_group)
    rdb = rb if routed_down_bits is None else int(routed_down_bits)
    rdg = rg if routed_down_group is None else int(routed_down_group)
    rtb, rtg = int(router_bits), int(router_group)
    hc = int(hc_count)

    if dtype not in SUPPORTED_DTYPES:
        return False
    if not (MIN_ROWS <= m <= MAX_ROWS):
        return False
    if not (MIN_TOP_K <= k <= MAX_TOP_K):
        return False
    if e <= 0 or k > e or m * k > MAX_PAIRS:
        return False
    if h <= 0 or h % 64 != 0:
        return False
    if inter <= 0 or inter % 8 != 0:
        return False
    if hc < 1:
        return False
    if rb not in SUPPORTED_BITS or rg not in SUPPORTED_GROUPS:
        return False
    if rdb not in SUPPORTED_BITS or rdg not in SUPPORTED_GROUPS:
        return False
    if rtb not in SUPPORTED_BITS or rtg not in SUPPORTED_GROUPS:
        return False
    if h % rg != 0 or inter % rdg != 0:
        return False
    if h % rtg != 0:
        return False
    if has_shared:
        si = inter if shared_inter is None else int(shared_inter)
        sb, sg = int(shared_bits), int(shared_group)
        sgb = sb if (shared_gate_bits is None or int(shared_gate_bits) == 0) else int(shared_gate_bits)
        sgg = sg if (shared_gate_group is None or int(shared_gate_group) == 0) else int(shared_gate_group)
        if si <= 0 or si % 8 != 0:
            return False
        if sb not in SUPPORTED_BITS or sg not in SUPPORTED_GROUPS:
            return False
        if sgb not in SUPPORTED_BITS or sgg not in SUPPORTED_GROUPS:
            return False
        if h % sg != 0 or si % sg != 0 or h % sgg != 0:
            return False
    return True


def _detect_shared_packing(block: Any, hidden: int, dtype: Any) -> tuple[bool, int, int, int, int, int]:
    """Detect whether ``block``'s shared expert + gate satisfy the fused contract.

    Returns ``(has_shared, shared_bits, shared_group, shared_gate_bits,
    shared_gate_group, shared_inter)``.  Returns ``has_shared=False`` cleanly
    whenever the shared expert is absent or quantized differently so the block
    still uses fused routed kernels with a stock shared fallback.
    """

    shared = getattr(block, "shared_expert", None)
    s_gate = getattr(block, "shared_expert_gate", None)
    if shared is None or s_gate is None:
        return (False, 8, 64, 8, 64, 0)
    sgu_w = getattr(shared, "gu_weight", None)
    sgu_s = getattr(shared, "gu_scales", None)
    sgu_b = getattr(shared, "gu_biases", None)
    s_down = getattr(shared, "down_proj", None)
    if sgu_w is None or sgu_s is None or sgu_b is None or s_down is None:
        return (False, 8, 64, 8, 64, 0)
    if getattr(sgu_w, "ndim", 0) != 2:
        return (False, 8, 64, 8, 64, 0)
    for owner in (shared, s_down, s_gate):
        if str(getattr(owner, "mode", "")) != "affine":
            return (False, 8, 64, 8, 64, 0)
        if isinstance(owner, nn.Module) and "bias" in owner:
            return (False, 8, 64, 8, 64, 0)
        if getattr(owner, "bias", None) is not None:
            return (False, 8, 64, 8, 64, 0)

    sb = int(getattr(shared, "bits", 0) or 0)
    sg = int(getattr(shared, "group_size", 0) or 0)
    if int(getattr(s_down, "bits", 0) or 0) != sb or int(getattr(s_down, "group_size", 0) or 0) != sg:
        return (False, 8, 64, 8, 64, 0)
    sgb = int(getattr(s_gate, "bits", 0) or 0)
    sgg = int(getattr(s_gate, "group_size", 0) or 0)
    if sb not in SUPPORTED_BITS or sg not in SUPPORTED_GROUPS:
        return (False, 8, 64, 8, 64, 0)
    if sgb not in SUPPORTED_BITS or sgg not in SUPPORTED_GROUPS:
        return (False, 8, 64, 8, 64, 0)

    si = int(sgu_w.shape[0]) // 2
    if si <= 0 or si % 8 != 0 or hidden % sg != 0 or si % sg != 0 or hidden % sgg != 0:
        return (False, 8, 64, 8, 64, 0)

    sg_w = getattr(s_gate, "weight", None)
    sg_s = getattr(s_gate, "scales", None)
    sg_b = getattr(s_gate, "biases", None)
    sd_w = getattr(s_down, "weight", None)
    sd_s = getattr(s_down, "scales", None)
    sd_b = getattr(s_down, "biases", None)
    if any(t is None for t in (sg_w, sg_s, sg_b, sd_w, sd_s, sd_b)):
        return (False, 8, 64, 8, 64, 0)

    checks = (
        (sg_w, (1, hidden * sgb // 32), mx.uint32),
        (sg_s, (1, hidden // sgg), dtype),
        (sg_b, (1, hidden // sgg), dtype),
        (sgu_w, (2 * si, hidden * sb // 32), mx.uint32),
        (sgu_s, (2 * si, hidden // sg), dtype),
        (sgu_b, (2 * si, hidden // sg), dtype),
        (sd_w, (hidden, si * sb // 32), mx.uint32),
        (sd_s, (hidden, si // sg), dtype),
        (sd_b, (hidden, si // sg), dtype),
    )
    for arr, want_shape, want_dtype in checks:
        if tuple(arr.shape) != want_shape or arr.dtype != want_dtype:
            return (False, 8, 64, 8, 64, 0)
    return (True, sb, sg, sgb, sgg, si)


def packing_of(block: Any) -> GroupedMoePacking:
    """Read ``GroupedMoePacking`` from a ``SparseMoeBlock``."""

    recorded = getattr(block, _PACKING_ATTR, None)
    if isinstance(recorded, GroupedMoePacking):
        return recorded
    routed = getattr(block, "switch_mlp", None)
    router = getattr(block, "gate", None)
    if routed is None or router is None:
        raise ValueError("moe_grouped_verify: block is missing switch_mlp or gate")
    routed_bits = int(getattr(routed, "bits", 0) or 0)
    routed_group = int(getattr(routed, "group_size", 0) or 0)
    down_proj = getattr(routed, "down_proj", None)
    if down_proj is None:
        raise ValueError("moe_grouped_verify: switch_mlp has no down_proj")
    down_bits = int(getattr(down_proj, "bits", 0) or 0)
    down_group = int(getattr(down_proj, "group_size", 0) or 0)
    router_bits = int(getattr(router, "bits", 0) or 0)
    router_group = int(getattr(router, "group_size", 0) or 0)
    if (
        routed_bits not in SUPPORTED_BITS
        or routed_group not in SUPPORTED_GROUPS
        or down_bits not in SUPPORTED_BITS
        or down_group not in SUPPORTED_GROUPS
        or router_bits not in SUPPORTED_BITS
        or router_group not in SUPPORTED_GROUPS
    ):
        raise ValueError(
            f"moe_grouped_verify: unsupported routed/down/router packing "
            f"(gate_up {routed_bits}b/g{routed_group}, down {down_bits}b/g{down_group}, "
            f"router {router_bits}b/g{router_group})"
        )

    rgu_w = getattr(routed, "gu_weight", None)
    if rgu_w is None or rgu_w.ndim != 3:
        raise ValueError("moe_grouped_verify: switch_mlp lacks fused 3D gu_weight")
    hidden = int(rgu_w.shape[2]) * (32 // routed_bits)
    dtype = _stream_dtype_of(block)
    has_shared, sb, sg, sgb, sgg, _si = _detect_shared_packing(block, hidden, dtype)
    return GroupedMoePacking(
        routed_bits=routed_bits,
        routed_group=routed_group,
        shared_bits=sb,
        shared_group=sg,
        router_bits=router_bits,
        router_group=router_group,
        shared_gate_bits=sgb,
        shared_gate_group=sgg,
        has_shared=has_shared,
        routed_down_bits=None if down_bits == routed_bits else down_bits,
        routed_down_group=None if down_group == routed_group else down_group,
    )


def geometry_of(
    block: Any,
    layer: Any = None,
    *,
    hc_count: Optional[int] = None,
) -> GroupedMoeGeometry:
    """Read ``GroupedMoeGeometry`` from a ``SparseMoeBlock``."""

    recorded = getattr(block, _GEOM_ATTR, None)
    if isinstance(recorded, GroupedMoeGeometry):
        if hc_count is not None and int(hc_count) != recorded.hc_count:
            return recorded._replace(hc_count=int(hc_count))
        return recorded
    packing = packing_of(block)
    routed = block.switch_mlp
    rgu_w = getattr(routed, "gu_weight", None)
    if rgu_w is None or rgu_w.ndim != 3:
        raise ValueError("moe_grouped_verify: switch_mlp lacks fused 3D gu_weight")
    num_experts = int(getattr(block, "num_experts", int(rgu_w.shape[0])))
    inter = int(rgu_w.shape[1]) // 2
    hidden = int(rgu_w.shape[2]) * (32 // packing.routed_bits)
    if packing.has_shared:
        shared_inter = int(block.shared_expert.gu_weight.shape[0]) // 2
    else:
        shared_inter = 0
    top_k = int(getattr(block, "top_k", 8))
    norm_topk = bool(getattr(block, "norm_topk_prob", True))
    if hc_count is not None:
        hc = int(hc_count)
    else:
        hc = int(getattr(getattr(layer, "mlp_hyper_connection", None), "hc_count", 4))
    return GroupedMoeGeometry(
        hidden=hidden,
        num_experts=num_experts,
        top_k=top_k,
        inter=inter,
        shared_inter=shared_inter,
        hc_count=hc,
        norm_topk_prob=norm_topk,
    )


def _stream_dtype_of(block: Any) -> Any:
    recorded = getattr(block, _DTYPE_ATTR, None)
    if recorded is not None:
        return recorded
    dtype = block.gate.scales.dtype
    return check_stream_dtype(dtype, "moe_grouped_verify block stream dtype")


def _block_contract_reason(block: Any, layer: Any = None, *, rows: int = 4) -> Optional[str]:
    """Return None when ``block`` satisfies all shape/dtype/mode contracts, else a reason."""

    if getattr(block, "sharding_group", None) is not None:
        return "sharded MoE block is unsupported"
    try:
        packing = packing_of(block)
        geom = geometry_of(block, layer=layer)
        dtype = _stream_dtype_of(block)
    except (AttributeError, TypeError, ValueError) as exc:
        return str(exc)

    if not supported(
        geom.hidden,
        geom.inter,
        geom.num_experts,
        geom.top_k,
        rows=rows,
        routed_bits=packing.routed_bits,
        routed_group=packing.routed_group,
        routed_down_bits=packing.eff_routed_down_bits,
        routed_down_group=packing.eff_routed_down_group,
        shared_bits=packing.shared_bits,
        shared_group=packing.shared_group,
        shared_inter=geom.shared_inter if packing.has_shared else None,
        router_bits=packing.router_bits,
        router_group=packing.router_group,
        shared_gate_bits=packing.eff_shared_gate_bits,
        shared_gate_group=packing.eff_shared_gate_group,
        has_shared=packing.has_shared,
        hc_count=geom.hc_count,
        dtype=dtype,
    ):
        return f"unsupported geometry/packing ({geom}, {packing}, rows={rows}, dtype={dtype})"

    routed = block.switch_mlp
    for name, owner in (
        ("gate", block.gate),
        ("switch_mlp", routed),
        ("switch_mlp.down_proj", routed.down_proj),
    ):
        if str(getattr(owner, "mode", "")) != "affine":
            return f"{name} is not affine quantized"
        if isinstance(owner, nn.Module) and "bias" in owner:
            return f"{name} has an additive bias"
        if getattr(owner, "bias", None) is not None:
            return f"{name} has an additive bias"

    h, e, inter = geom.hidden, geom.num_experts, geom.inter
    checks = [
        ("gate.weight", block.gate.weight, (e, h * packing.router_bits // 32), mx.uint32),
        ("gate.scales", block.gate.scales, (e, h // packing.router_group), dtype),
        ("gate.biases", block.gate.biases, (e, h // packing.router_group), dtype),
        ("routed.gu_weight", routed.gu_weight, (e, 2 * inter, h * packing.routed_bits // 32), mx.uint32),
        ("routed.gu_scales", routed.gu_scales, (e, 2 * inter, h // packing.routed_group), dtype),
        ("routed.gu_biases", routed.gu_biases, (e, 2 * inter, h // packing.routed_group), dtype),
        ("routed.down.weight", routed.down_proj.weight, (e, h, inter * packing.eff_routed_down_bits // 32), mx.uint32),
        ("routed.down.scales", routed.down_proj.scales, (e, h, inter // packing.eff_routed_down_group), dtype),
        ("routed.down.biases", routed.down_proj.biases, (e, h, inter // packing.eff_routed_down_group), dtype),
    ]
    for field, arr, want_shape, want_dtype in checks:
        if tuple(arr.shape) != want_shape or arr.dtype != want_dtype:
            return f"{field} is {tuple(arr.shape)} {arr.dtype}, want {want_shape} {want_dtype}"
    return None


# ---------------------------------------------------------------------------
# Shared Metal code-generation primitives (register-lean & bit-exact)
# ---------------------------------------------------------------------------

_COMMON_HEADER = """
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;
"""

_ROUTE_TAIL_HEADER = """
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;

    inline uint route_sort_key(bfloat v, uint idx) {
        const ushort u = as_type<ushort>(v);
        const ushort k = (u & 0x8000u) ? ushort(~u) : ushort(u | 0x8000u);
        return (uint(k) << 16) | idx;
    }
    inline bfloat decode_sort_key(uint key) {
        const ushort k = ushort(key >> 16);
        const ushort u = (k & 0x8000u) ? ushort(k & 0x7FFFu) : ushort(~k);
        return as_type<bfloat>(u);
    }
"""


def _qmv_wide_load_word(bits: int, wrow: str, k0: str, var: str) -> str:
    """Load 8 packed weights into 1-2 scalar uint registers (zero float[8] array!)."""

    if bits == 8:
        return f"const uint2 {var} = *(const device uint2*)({wrow} + {k0});"
    return f"const uint {var} = *(const device uint*)({wrow} + ({k0}) / 2u);"


def _qmv_wide_dot8_from_word(bits: int, var: str, sc: str, bi: str, xc: str, dst: str) -> str:
    """Accumulate an exact 8-element ``qmv_wide_impl`` dot from scalar packed word."""

    if bits == 8:
        return f"""{{
            float _a = 0.0f;
            _a += float({xc}[0]) * float({sc} * uchar({var}.x & 0xffu) + {bi});
            _a += float({xc}[1]) * float({sc} * uchar(({var}.x >> 8) & 0xffu) + {bi});
            _a += float({xc}[2]) * float({sc} * uchar(({var}.x >> 16) & 0xffu) + {bi});
            _a += float({xc}[3]) * float({sc} * uchar(({var}.x >> 24) & 0xffu) + {bi});
            _a += float({xc}[4]) * float({sc} * uchar({var}.y & 0xffu) + {bi});
            _a += float({xc}[5]) * float({sc} * uchar(({var}.y >> 8) & 0xffu) + {bi});
            _a += float({xc}[6]) * float({sc} * uchar(({var}.y >> 16) & 0xffu) + {bi});
            _a += float({xc}[7]) * float({sc} * uchar(({var}.y >> 24) & 0xffu) + {bi});
            {dst} += _a;
        }}"""
    return f"""{{
            const float _s1 = {sc} / 16.0f;
            const uchar _b0 = uchar({var} & 0xffu), _b1 = uchar(({var} >> 8) & 0xffu);
            const uchar _b2 = uchar(({var} >> 16) & 0xffu), _b3 = uchar(({var} >> 24) & 0xffu);
            float _a = 0.0f;
            _a += float({xc}[0]) * float({sc} * (_b0 & 0x0fu) + {bi});
            _a += float({xc}[1]) * float(_s1 * (_b0 & 0xf0u) + {bi});
            _a += float({xc}[2]) * float({sc} * (_b1 & 0x0fu) + {bi});
            _a += float({xc}[3]) * float(_s1 * (_b1 & 0xf0u) + {bi});
            _a += float({xc}[4]) * float({sc} * (_b2 & 0x0fu) + {bi});
            _a += float({xc}[5]) * float(_s1 * (_b2 & 0xf0u) + {bi});
            _a += float({xc}[6]) * float({sc} * (_b3 & 0x0fu) + {bi});
            _a += float({xc}[7]) * float(_s1 * (_b3 & 0xf0u) + {bi});
            {dst} += _a;
        }}"""


def _vec_lanes_for_rows(rows: int) -> int:
    r = int(rows)
    if r % 4 == 0:
        return 4
    if r % 2 == 0:
        return 2
    return 1


def _stream_qmv_helpers(bits: int, fast: bool, *, prefix: str = "") -> str:
    """Bit-exact streaming dot helpers matching MLX 0.32.2 ``qmv_fast_impl`` / ``qmv_impl``.

    Avoids holding a 16-float ``x_thread`` array across multi-row chunks,
    keeping register pressure low (~24-36 registers) while reading each active
    weight block once per chunk.
    """

    p = prefix
    if bits == 4 and fast:
        return f"""
    inline void {p}qdot_pair(
        const device bfloat* x,
        uint2 wa, float sca, float bia, thread float& ra,
        uint2 wb, float scb, float bib, thread float& rb
    ) {{
        const ushort a0 = ushort(wa.x & 0xffffu), a1 = ushort(wa.x >> 16);
        const ushort a2 = ushort(wa.y & 0xffffu), a3 = ushort(wa.y >> 16);
        const ushort b0 = ushort(wb.x & 0xffffu), b1 = ushort(wb.x >> 16);
        const ushort b2 = ushort(wb.y & 0xffffu), b3 = ushort(wb.y >> 16);
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        {{
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a0 & 0x000fu) + x1 * (a0 & 0x00f0u) + x2 * (a0 & 0x0f00u) + x3 * (a0 & 0xf000u));
            ab += (x0 * (b0 & 0x000fu) + x1 * (b0 & 0x00f0u) + x2 * (b0 & 0x0f00u) + x3 * (b0 & 0xf000u));
        }}
        {{
            const bfloat v0 = x[4], v1 = x[5], v2 = x[6], v3 = x[7];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a1 & 0x000fu) + x1 * (a1 & 0x00f0u) + x2 * (a1 & 0x0f00u) + x3 * (a1 & 0xf000u));
            ab += (x0 * (b1 & 0x000fu) + x1 * (b1 & 0x00f0u) + x2 * (b1 & 0x0f00u) + x3 * (b1 & 0xf000u));
        }}
        {{
            const bfloat v0 = x[8], v1 = x[9], v2 = x[10], v3 = x[11];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a2 & 0x000fu) + x1 * (a2 & 0x00f0u) + x2 * (a2 & 0x0f00u) + x3 * (a2 & 0xf000u));
            ab += (x0 * (b2 & 0x000fu) + x1 * (b2 & 0x00f0u) + x2 * (b2 & 0x0f00u) + x3 * (b2 & 0xf000u));
        }}
        {{
            const bfloat v0 = x[12], v1 = x[13], v2 = x[14], v3 = x[15];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a3 & 0x000fu) + x1 * (a3 & 0x00f0u) + x2 * (a3 & 0x0f00u) + x3 * (a3 & 0xf000u));
            ab += (x0 * (b3 & 0x000fu) + x1 * (b3 & 0x00f0u) + x2 * (b3 & 0x0f00u) + x3 * (b3 & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }}

    inline void {p}qdot_quad(
        const device bfloat* x,
        uint2 wa, float sca, float bia, thread float& ra,
        uint2 wb, float scb, float bib, thread float& rb,
        uint2 wc, float scc, float bic, thread float& rc,
        uint2 wd, float scd, float bid, thread float& rd
    ) {{
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        {{
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa.x & 0xffffu), qb = ushort(wb.x & 0xffffu);
            const ushort qc = ushort(wc.x & 0xffffu), qd = ushort(wd.x & 0xffffu);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }}
        {{
            const bfloat v0 = x[4], v1 = x[5], v2 = x[6], v3 = x[7];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa.x >> 16), qb = ushort(wb.x >> 16);
            const ushort qc = ushort(wc.x >> 16), qd = ushort(wd.x >> 16);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }}
        {{
            const bfloat v0 = x[8], v1 = x[9], v2 = x[10], v3 = x[11];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa.y & 0xffffu), qb = ushort(wb.y & 0xffffu);
            const ushort qc = ushort(wc.y & 0xffffu), qd = ushort(wd.y & 0xffffu);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }}
        {{
            const bfloat v0 = x[12], v1 = x[13], v2 = x[14], v3 = x[15];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa.y >> 16), qb = ushort(wb.y >> 16);
            const ushort qc = ushort(wc.y >> 16), qd = ushort(wd.y >> 16);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}
    """

    if bits == 4 and not fast:
        return f"""
    inline void {p}qdot_one(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra
    ) {{
        const ushort a0 = ushort(wa & 0xffffu), a1 = ushort(wa >> 16);
        float sum = 0.0f, aa = 0.0f;
        {{
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a0 & 0x000fu) + x1 * (a0 & 0x00f0u) + x2 * (a0 & 0x0f00u) + x3 * (a0 & 0xf000u));
        }}
        {{
            const bfloat v0 = x[4], v1 = x[5], v2 = x[6], v3 = x[7];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a1 & 0x000fu) + x1 * (a1 & 0x00f0u) + x2 * (a1 & 0x0f00u) + x3 * (a1 & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
    }}

    inline void {p}qdot_one_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra
    ) {{
        if (count >= 8) {{
            {p}qdot_one(x, wa, sca, bia, ra);
            return;
        }}
        float sum = 0.0f, aa = 0.0f;
        if (count >= 4) {{
            const ushort a0 = ushort(wa & 0xffffu);
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a0 & 0x000fu) + x1 * (a0 & 0x00f0u) + x2 * (a0 & 0x0f00u) + x3 * (a0 & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
    }}

    inline void {p}qdot_pair(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb
    ) {{
        const ushort a0 = ushort(wa & 0xffffu), a1 = ushort(wa >> 16);
        const ushort b0 = ushort(wb & 0xffffu), b1 = ushort(wb >> 16);
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        {{
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a0 & 0x000fu) + x1 * (a0 & 0x00f0u) + x2 * (a0 & 0x0f00u) + x3 * (a0 & 0xf000u));
            ab += (x0 * (b0 & 0x000fu) + x1 * (b0 & 0x00f0u) + x2 * (b0 & 0x0f00u) + x3 * (b0 & 0xf000u));
        }}
        {{
            const bfloat v0 = x[4], v1 = x[5], v2 = x[6], v3 = x[7];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a1 & 0x000fu) + x1 * (a1 & 0x00f0u) + x2 * (a1 & 0x0f00u) + x3 * (a1 & 0xf000u));
            ab += (x0 * (b1 & 0x000fu) + x1 * (b1 & 0x00f0u) + x2 * (b1 & 0x0f00u) + x3 * (b1 & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }}

    inline void {p}qdot_pair_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb
    ) {{
        if (count >= 8) {{
            {p}qdot_pair(x, wa, sca, bia, ra, wb, scb, bib, rb);
            return;
        }}
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        if (count >= 4) {{
            const ushort a0 = ushort(wa & 0xffffu), b0 = ushort(wb & 0xffffu);
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a0 & 0x000fu) + x1 * (a0 & 0x00f0u) + x2 * (a0 & 0x0f00u) + x3 * (a0 & 0xf000u));
            ab += (x0 * (b0 & 0x000fu) + x1 * (b0 & 0x00f0u) + x2 * (b0 & 0x0f00u) + x3 * (b0 & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }}

    inline void {p}qdot_quad(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {{
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        {{
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa & 0xffffu), qb = ushort(wb & 0xffffu);
            const ushort qc = ushort(wc & 0xffffu), qd = ushort(wd & 0xffffu);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }}
        {{
            const bfloat v0 = x[4], v1 = x[5], v2 = x[6], v3 = x[7];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa >> 16), qb = ushort(wb >> 16);
            const ushort qc = ushort(wc >> 16), qd = ushort(wd >> 16);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}

    inline void {p}qdot_quad_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {{
        if (count >= 8) {{
            {p}qdot_quad(x, wa, sca, bia, ra, wb, scb, bib, rb, wc, scc, bic, rc, wd, scd, bid, rd);
            return;
        }}
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        if (count >= 4) {{
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa & 0xffffu), qb = ushort(wb & 0xffffu);
            const ushort qc = ushort(wc & 0xffffu), qd = ushort(wd & 0xffffu);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}
    """

    if bits == 8 and fast:
        return f"""
    inline void {p}qdot_pair(
        const device bfloat* x,
        uint2 wa, float sca, float bia, thread float& ra,
        uint2 wb, float scb, float bib, thread float& rb
    ) {{
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        const float x4 = x[4], x5 = x[5], x6 = x[6], x7 = x[7];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        sum += x[4]; sum += x[5]; sum += x[6]; sum += x[7];
        aa += x0 * uchar(wa.x & 0xffu); aa += x1 * uchar((wa.x >> 8) & 0xffu);
        aa += x2 * uchar((wa.x >> 16) & 0xffu); aa += x3 * uchar((wa.x >> 24) & 0xffu);
        aa += x4 * uchar(wa.y & 0xffu); aa += x5 * uchar((wa.y >> 8) & 0xffu);
        aa += x6 * uchar((wa.y >> 16) & 0xffu); aa += x7 * uchar((wa.y >> 24) & 0xffu);
        ab += x0 * uchar(wb.x & 0xffu); ab += x1 * uchar((wb.x >> 8) & 0xffu);
        ab += x2 * uchar((wb.x >> 16) & 0xffu); ab += x3 * uchar((wb.x >> 24) & 0xffu);
        ab += x4 * uchar(wb.y & 0xffu); ab += x5 * uchar((wb.y >> 8) & 0xffu);
        ab += x6 * uchar((wb.y >> 16) & 0xffu); ab += x7 * uchar((wb.y >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }}

    inline void {p}qdot_quad(
        const device bfloat* x,
        uint2 wa, float sca, float bia, thread float& ra,
        uint2 wb, float scb, float bib, thread float& rb,
        uint2 wc, float scc, float bic, thread float& rc,
        uint2 wd, float scd, float bid, thread float& rd
    ) {{
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        const float x4 = x[4], x5 = x[5], x6 = x[6], x7 = x[7];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        sum += x[4]; sum += x[5]; sum += x[6]; sum += x[7];
        aa += x0 * uchar(wa.x & 0xffu); aa += x1 * uchar((wa.x >> 8) & 0xffu);
        aa += x2 * uchar((wa.x >> 16) & 0xffu); aa += x3 * uchar((wa.x >> 24) & 0xffu);
        aa += x4 * uchar(wa.y & 0xffu); aa += x5 * uchar((wa.y >> 8) & 0xffu);
        aa += x6 * uchar((wa.y >> 16) & 0xffu); aa += x7 * uchar((wa.y >> 24) & 0xffu);
        ab += x0 * uchar(wb.x & 0xffu); ab += x1 * uchar((wb.x >> 8) & 0xffu);
        ab += x2 * uchar((wb.x >> 16) & 0xffu); ab += x3 * uchar((wb.x >> 24) & 0xffu);
        ab += x4 * uchar(wb.y & 0xffu); ab += x5 * uchar((wb.y >> 8) & 0xffu);
        ab += x6 * uchar((wb.y >> 16) & 0xffu); ab += x7 * uchar((wb.y >> 24) & 0xffu);
        ac += x0 * uchar(wc.x & 0xffu); ac += x1 * uchar((wc.x >> 8) & 0xffu);
        ac += x2 * uchar((wc.x >> 16) & 0xffu); ac += x3 * uchar((wc.x >> 24) & 0xffu);
        ac += x4 * uchar(wc.y & 0xffu); ac += x5 * uchar((wc.y >> 8) & 0xffu);
        ac += x6 * uchar((wc.y >> 16) & 0xffu); ac += x7 * uchar((wc.y >> 24) & 0xffu);
        ad += x0 * uchar(wd.x & 0xffu); ad += x1 * uchar((wd.x >> 8) & 0xffu);
        ad += x2 * uchar((wd.x >> 16) & 0xffu); ad += x3 * uchar((wd.x >> 24) & 0xffu);
        ad += x4 * uchar(wd.y & 0xffu); ad += x5 * uchar((wd.y >> 8) & 0xffu);
        ad += x6 * uchar((wd.y >> 16) & 0xffu); ad += x7 * uchar((wd.y >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}
    """

    # bits == 8 and not fast: VPT=4, 4 bytes per lane = uint
    return f"""
    inline void {p}qdot_one(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra
    ) {{
        float sum = 0.0f, aa = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        aa += x0 * uchar(wa & 0xffu); aa += x1 * uchar((wa >> 8) & 0xffu);
        aa += x2 * uchar((wa >> 16) & 0xffu); aa += x3 * uchar((wa >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
    }}

    inline void {p}qdot_one_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra
    ) {{
        if (count >= 4) {{
            {p}qdot_one(x, wa, sca, bia, ra);
            return;
        }}
        float sum = 0.0f, aa = 0.0f;
        for (int i = 0; i < count; ++i) {{
            const float xv = x[i];
            sum += x[i];
            aa += xv * uchar((wa >> (8 * i)) & 0xffu);
        }}
        ra += sca * aa + sum * bia;
    }}

    inline void {p}qdot_pair(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb
    ) {{
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        aa += x0 * uchar(wa & 0xffu); aa += x1 * uchar((wa >> 8) & 0xffu);
        aa += x2 * uchar((wa >> 16) & 0xffu); aa += x3 * uchar((wa >> 24) & 0xffu);
        ab += x0 * uchar(wb & 0xffu); ab += x1 * uchar((wb >> 8) & 0xffu);
        ab += x2 * uchar((wb >> 16) & 0xffu); ab += x3 * uchar((wb >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }}

    inline void {p}qdot_pair_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb
    ) {{
        if (count >= 4) {{
            {p}qdot_pair(x, wa, sca, bia, ra, wb, scb, bib, rb);
            return;
        }}
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        for (int i = 0; i < count; ++i) {{
            const float xv = x[i];
            sum += x[i];
            aa += xv * uchar((wa >> (8 * i)) & 0xffu);
            ab += xv * uchar((wb >> (8 * i)) & 0xffu);
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }}

    inline void {p}qdot_quad(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {{
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        aa += x0 * uchar(wa & 0xffu); aa += x1 * uchar((wa >> 8) & 0xffu);
        aa += x2 * uchar((wa >> 16) & 0xffu); aa += x3 * uchar((wa >> 24) & 0xffu);
        ab += x0 * uchar(wb & 0xffu); ab += x1 * uchar((wb >> 8) & 0xffu);
        ab += x2 * uchar((wb >> 16) & 0xffu); ab += x3 * uchar((wb >> 24) & 0xffu);
        ac += x0 * uchar(wc & 0xffu); ac += x1 * uchar((wc >> 8) & 0xffu);
        ac += x2 * uchar((wc >> 16) & 0xffu); ac += x3 * uchar((wc >> 24) & 0xffu);
        ad += x0 * uchar(wd & 0xffu); ad += x1 * uchar((wd >> 8) & 0xffu);
        ad += x2 * uchar((wd >> 16) & 0xffu); ad += x3 * uchar((wd >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}

    inline void {p}qdot_quad_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {{
        if (count >= 4) {{
            {p}qdot_quad(x, wa, sca, bia, ra, wb, scb, bib, rb, wc, scc, bic, rc, wd, scd, bid, rd);
            return;
        }}
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        for (int i = 0; i < count; ++i) {{
            const float xv = x[i];
            sum += x[i];
            aa += xv * uchar((wa >> (8 * i)) & 0xffu);
            ab += xv * uchar((wb >> (8 * i)) & 0xffu);
            ac += xv * uchar((wc >> (8 * i)) & 0xffu);
            ad += xv * uchar((wd >> (8 * i)) & 0xffu);
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}
    """


def _q4_fast_single_row_helpers(prefix: str = "") -> str:
    """Single-row 4-bit fast QMV helper (loads x once, streams 1 weight row at a time)."""

    p = prefix
    return f"""
    inline float {p}load_q4_16(const device bfloat* x, thread float* xt) {{
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 16; i += 4) {{
            sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
            xt[i]     = x[i];
            xt[i + 1] = x[i + 1] / 16.0f;
            xt[i + 2] = x[i + 2] / 256.0f;
            xt[i + 3] = x[i + 3] / 4096.0f;
        }}
        return sum;
    }}
    inline float {p}qdot_q4_16(
        const device uchar* w,
        const thread float* xt,
        float sc,
        float bi,
        float sum
    ) {{
        const uint2 w2 = mtplx_stream_load((const device uint2*)w);
        const ushort ws[4] = {{
            ushort(w2.x & 0xffffu),
            ushort(w2.x >> 16),
            ushort(w2.y & 0xffffu),
            ushort(w2.y >> 16),
        }};
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {{
            acc += (xt[4 * i]     * (ws[i] & 0x000fu) +
                    xt[4 * i + 1] * (ws[i] & 0x00f0u) +
                    xt[4 * i + 2] * (ws[i] & 0x0f00u) +
                    xt[4 * i + 3] * (ws[i] & 0xf000u));
        }}
        return sc * acc + sum * bi;
    }}
    """


# ---------------------------------------------------------------------------
# Kernel 1: Fast Metal Expert-Grouping Pre-pass (CSR over unique experts)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _group_expert_pairs_kernel(pairs: int):
    p = int(pairs)
    threads = ((p + 31) // 32) * 32
    simds = threads // 32
    source = f"""
    constexpr uint P = {p}u;
    constexpr uint SIMDS = {simds}u;

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    threadgroup uint ids_tg[P];
    threadgroup uint sg_tmp[SIMDS];
    threadgroup uint grp_cnt[P];
    threadgroup uint grp_off[P + 1];

    if (tid < P) {{
        ids_tg[tid] = uint(expert_ids[tid]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool is_first = false;
    uint my_e = 0u;
    if (tid < P) {{
        my_e = ids_tg[tid];
        is_first = true;
        for (uint i = 0u; i < tid; ++i) {{
            if (ids_tg[i] == my_e) {{
                is_first = false;
                break;
            }}
        }}
    }}

    uint rank = simd_prefix_exclusive_sum(uint(is_first));
    const uint local_cnt = simd_sum(uint(is_first));
    if (lane == 0u) {{
        sg_tmp[sg] = local_cnt;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0u;
    uint total_unique = 0u;
    for (uint s = 0u; s < SIMDS; ++s) {{
        if (s < sg) sg_base += sg_tmp[s];
        total_unique += sg_tmp[s];
    }}
    rank += sg_base;

    if (tid == 0u) {{
        num_unique[0] = total_unique;
    }}

    if (is_first) {{
        uint cnt = 0u;
        for (uint i = tid; i < P; ++i) {{
            cnt += uint(ids_tg[i] == my_e);
        }}
        unique_experts[rank] = my_e;
        grp_cnt[rank] = cnt;
    }}
    if (tid < P && tid >= total_unique) {{
        unique_experts[tid] = 0u;
        grp_cnt[tid] = 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_val = (tid < total_unique) ? grp_cnt[tid] : 0u;
    const uint c_pre = simd_prefix_exclusive_sum(c_val);
    const uint c_sum = simd_sum(c_val);
    if (lane == 0u) {{
        sg_tmp[sg] = c_sum;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c_base = 0u;
    for (uint s = 0u; s < sg; ++s) {{
        c_base += sg_tmp[s];
    }}
    if (tid < P) {{
        const uint off = c_pre + c_base;
        grp_off[tid] = off;
        pair_offsets[tid] = off;
    }}
    if (tid == 0u) {{
        pair_offsets[P] = P;
        grp_off[P] = P;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_first) {{
        uint pos = grp_off[rank];
        for (uint i = tid; i < P; ++i) {{
            if (ids_tg[i] == my_e) {{
                pair_indices[pos++] = i;
            }}
        }}
    }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"mtplx_moe_grouped_pairs_p{p}",
        input_names=["expert_ids"],
        output_names=["unique_experts", "pair_offsets", "pair_indices", "num_unique"],
        header=_COMMON_HEADER,
        source=source,
        ensure_row_contiguous=True,
    )
    return kernel, threads


def group_expert_pairs(expert_ids: mx.array, num_experts: int) -> ExpertGroups:
    """Compact ``[M, K]`` routed expert IDs into static-shape CSR expert groups."""

    if expert_ids.ndim != 2:
        raise ValueError(f"group_expert_pairs expects 2D [M, K] expert_ids, got {tuple(expert_ids.shape)}")
    rows, top_k = int(expert_ids.shape[0]), int(expert_ids.shape[1])
    pairs = rows * top_k
    if rows <= 0 or top_k <= 0 or pairs > MAX_PAIRS:
        raise ValueError(
            f"group_expert_pairs requires 1 <= M * K <= {MAX_PAIRS}, got M={rows}, K={top_k}"
        )
    if int(num_experts) <= 0:
        raise ValueError(f"group_expert_pairs requires num_experts > 0, got {num_experts}")
    ids_u32 = expert_ids if expert_ids.dtype == mx.uint32 else expert_ids.astype(mx.uint32)
    kernel, threads = _group_expert_pairs_kernel(pairs)
    unique_experts, pair_offsets, pair_indices, num_unique = kernel(
        inputs=[ids_u32],
        grid=(threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(pairs,), (pairs + 1,), (pairs,), (1,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.uint32],
    )
    return ExpertGroups(unique_experts, pair_offsets, pair_indices, num_unique)


# ---------------------------------------------------------------------------
# Kernel 2a: High-occupancy Router Logits (+ optional Shared-Expert Gate)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _route_logits_kernel(
    rows: int,
    hidden: int,
    num_experts: int,
    router_bits: int,
    router_group: int,
    has_shared_gate: bool,
    shared_gate_bits: int,
    shared_gate_group: int,
    dtype: Any,
):
    """Compute ``logits [M, E]`` (and optional ``shared_logits [M]``) in 1 launch.

    Uses 1 simdgroup (32 threads) per TG so all GPU cores stay saturated even at
    ``E = 256``, zero ``float[8]`` dequant arrays, exact ``qmv_fast``/``qmv`` at
    ``M = 1`` and exact ``qmv_wide`` at ``M >= 2``.
    """

    r, h, e = int(rows), int(hidden), int(num_experts)
    rtb, rtg = int(router_bits), int(router_group)
    sgb, sgg = int(shared_gate_bits), int(shared_gate_group)

    if r == 1:
        # At M=1, MLX uses qmv_fast (when H % fast_blk == 0 and E % 8 == 0) or qmv
        # for router, and ALWAYS qmv (non-fast, since N=1) for shared_expert_gate.
        rt_fast = routed_uses_fast(h, e, rtb)
        rt_vpt = (16 if rt_fast else 8) if rtb == 4 else (8 if rt_fast else 4)
        rt_blk = rt_vpt * 32
        rt_wbytes = h * rtb // 8
        rt_gprow = h // rtg
        rt_bpt = rt_vpt * rtb // 8
        rt_sdiv = rtg // rt_vpt
        rt_wtype = "uint2" if rt_fast else "uint"

        sg_vpt = 8 if sgb == 4 else 4
        sg_blk = sg_vpt * 32
        sg_wbytes = h * sgb // 8
        sg_gprow = h // sgg
        sg_bpt = sg_vpt * sgb // 8
        sg_sdiv = sgg // sg_vpt

        header = _COMMON_HEADER + _stream_qmv_helpers(rtb, rt_fast, prefix="rt_")
        if has_shared_gate:
            header += _stream_qmv_helpers(sgb, False, prefix="sg_")

        if rt_fast:
            rt_loop = f"""
            for (uint k = 0u; k < {h}u; k += {rt_blk}u) {{
                const {rt_wtype} wa = *(const device {rt_wtype}*)w_p;
                const {rt_wtype} wb = *(const device {rt_wtype}*)(w_p + w_row1_off);
                rt_qdot_pair(x_p + k, wa, float(*s_p), float(*b_p), ra, wb, float(s_p[s_row1_off]), float(b_p[s_row1_off]), rb);
                w_p += {rt_blk * rtb // 8}u;
                s_p += {rt_blk // rtg}u;
                b_p += {rt_blk // rtg}u;
            }}"""
        else:
            rt_loop = f"""
            int k = 0;
            for (; k < {h - rt_blk}; k += {rt_blk}) {{
                const {rt_wtype} wa = *(const device {rt_wtype}*)w_p;
                const {rt_wtype} wb = *(const device {rt_wtype}*)(w_p + w_row1_off);
                rt_qdot_pair(x_p + k, wa, float(*s_p), float(*b_p), ra, wb, float(s_p[s_row1_off]), float(b_p[s_row1_off]), rb);
                w_p += {rt_blk * rtb // 8}u;
                s_p += {rt_blk // rtg}u;
                b_p += {rt_blk // rtg}u;
            }}
            const int rem = clamp({h} - k - int(lane * {rt_vpt}u), 0, {rt_vpt});
            if (rem > 0) {{
                const {rt_wtype} wa = *(const device {rt_wtype}*)w_p;
                const {rt_wtype} wb = *(const device {rt_wtype}*)(w_p + w_row1_off);
                rt_qdot_pair_safe(x_p + k, rem, wa, float(*s_p), float(*b_p), ra, wb, float(s_p[s_row1_off]), float(b_p[s_row1_off]), rb);
            }}"""

        rt_blocks = (e + 1) // 2
        total_blocks = rt_blocks + (1 if has_shared_gate else 0)
        sg_branch = ""
        if has_shared_gate:
            sg_branch = f"""
        if (blk == {rt_blocks}u) {{
            const device bfloat* x_p = x + lane * {sg_vpt}u;
            const device uchar* w_p = (const device uchar*)gate_weights + lane * {sg_bpt}u;
            const device bfloat* s_p = gate_scales + lane / {sg_sdiv}u;
            const device bfloat* b_p = gate_biases + lane / {sg_sdiv}u;
            float ra = 0.0f;
            int k = 0;
            for (; k < {h - sg_blk}; k += {sg_blk}) {{
                const uint wa = *(const device uint*)w_p;
                sg_qdot_one(x_p + k, wa, float(*s_p), float(*b_p), ra);
                w_p += {sg_blk * sgb // 8}u;
                s_p += {sg_blk // sgg}u;
                b_p += {sg_blk // sgg}u;
            }}
            const int rem = clamp({h} - k - int(lane * {sg_vpt}u), 0, {sg_vpt});
            if (rem > 0) {{
                const uint wa = *(const device uint*)w_p;
                sg_qdot_one_safe(x_p + k, rem, wa, float(*s_p), float(*b_p), ra);
            }}
            ra = simd_sum(ra);
            if (lane == 0u) shared_logits[0] = bfloat(ra);
            return;
        }}"""

        source = f"""
        const uint blk = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        {sg_branch}
        const uint row0 = blk * 2u;
        const bool has_row1 = (row0 + 1u < {e}u);
        const uint row1 = has_row1 ? (row0 + 1u) : row0;
        const size_t w_row1_off = has_row1 ? {rt_wbytes}u : 0u;
        const size_t s_row1_off = has_row1 ? {rt_gprow}u : 0u;
        const device bfloat* x_p = x + lane * {rt_vpt}u;
        const device uchar* w_p = (const device uchar*)router_weights + (size_t)row0 * {rt_wbytes}u + lane * {rt_bpt}u;
        const device bfloat* s_p = router_scales + (size_t)row0 * {rt_gprow}u + lane / {rt_sdiv}u;
        const device bfloat* b_p = router_biases + (size_t)row0 * {rt_gprow}u + lane / {rt_sdiv}u;
        float ra = 0.0f, rb = 0.0f;
        {rt_loop}
        ra = simd_sum(ra);
        rb = simd_sum(rb);
        if (lane == 0u) {{
            logits[row0] = bfloat(ra);
            if (row0 + 1u < {e}u) logits[row1] = bfloat(rb);
        }}
        """
        input_names = ["x", "router_weights", "router_scales", "router_biases"]
        output_names = ["logits"]
        if has_shared_gate:
            input_names.extend(["gate_weights", "gate_scales", "gate_biases"])
            output_names.append("shared_logits")
        tag = f"sg{sgb}g{sgg}" if has_shared_gate else "nosg"
        kernel = mx.fast.metal_kernel(
            name=f"mtplx_moe_grouped_rlog_m1_h{h}_e{e}_rb{rtb}g{rtg}_{tag}" + kernel_suffix(dtype),
            input_names=input_names,
            output_names=output_names,
            header=specialize(header, dtype),
            source=specialize(source, dtype),
            ensure_row_contiguous=True,
        )
        return kernel, ((total_blocks * 32, 1, 1), (32, 1, 1))

    # M >= 2: exact qmv_wide_impl, 1 SG (32 threads) per TG for full GPU core occupancy.
    vl = _vec_lanes_for_rows(r)
    rv = r // vl
    rpr = 8 * vl
    rps = 32 // rpr
    ntot = e + (1 if has_shared_gate else 0)
    total_blocks = (ntot + rps - 1) // rps

    r_w_stride = h * rtb // 8
    r_ng = h // rtg
    r_sub_cnt = rtg // 8
    sg_w_stride = h * sgb // 8
    sg_ng = h // sgg
    sg_sub_cnt = sgg // 8

    r_load = _qmv_wide_load_word(rtb, "wrow", "k0", "ww")
    r_dot = _qmv_wide_dot8_from_word(rtb, "ww", "scale", "bias", "xc", "result[j]")
    sg_load = _qmv_wide_load_word(sgb, "wrow", "k0", "ww")
    sg_dot = _qmv_wide_dot8_from_word(sgb, "ww", "scale", "bias", "xc", "result[j]")

    if (not has_shared_gate) or (rtb, rtg) == (sgb, sgg):
        loop_body = f"""
        for (uint g = k_lane; g < {r_ng}u; g += 8u) {{
            const float scale = float(srow[g]);
            const float bias = float(brow[g]);
            #pragma clang loop unroll(full)
            for (uint sc = 0u; sc < {r_sub_cnt}u; ++sc) {{
                const uint k0 = g * {rtg}u + sc * 8u;
                {r_load}
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < RV; ++j) {{
                    const uint v = v_lane * RV + j;
                    const device bfloat* xc = x + (size_t)v * RK + k0;
                    {r_dot}
                }}
            }}
        }}"""
    else:
        loop_body = f"""
        if (is_shared) {{
            for (uint g = k_lane; g < {sg_ng}u; g += 8u) {{
                const float scale = float(srow[g]);
                const float bias = float(brow[g]);
                #pragma clang loop unroll(full)
                for (uint sc = 0u; sc < {sg_sub_cnt}u; ++sc) {{
                    const uint k0 = g * {sgg}u + sc * 8u;
                    {sg_load}
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < RV; ++j) {{
                        const uint v = v_lane * RV + j;
                        const device bfloat* xc = x + (size_t)v * RK + k0;
                        {sg_dot}
                    }}
                }}
            }}
        }} else {{
            for (uint g = k_lane; g < {r_ng}u; g += 8u) {{
                const float scale = float(srow[g]);
                const float bias = float(brow[g]);
                #pragma clang loop unroll(full)
                for (uint sc = 0u; sc < {r_sub_cnt}u; ++sc) {{
                    const uint k0 = g * {rtg}u + sc * 8u;
                    {r_load}
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < RV; ++j) {{
                        const uint v = v_lane * RV + j;
                        const device bfloat* xc = x + (size_t)v * RK + k0;
                        {r_dot}
                    }}
                }}
            }}
        }}"""

    if has_shared_gate:
        ptr_setup = f"""
        const bool is_shared = (row == RNEXP);
        const device uchar* wrow = is_shared
            ? ((const device uchar*)gate_weights)
            : ((const device uchar*)router_weights + (size_t)row * {r_w_stride}u);
        const device bfloat* srow = is_shared
            ? gate_scales
            : (router_scales + (size_t)row * {r_ng}u);
        const device bfloat* brow = is_shared
            ? gate_biases
            : (router_biases + (size_t)row * {r_ng}u);"""
        write_stmt = """
                if (is_shared) {
                    shared_logits[v] = bfloat(result[j]);
                } else {
                    logits[(size_t)v * RNEXP + out_row] = bfloat(result[j]);
                }"""
    else:
        ptr_setup = f"""
        const device uchar* wrow = (const device uchar*)router_weights + (size_t)row * {r_w_stride}u;
        const device bfloat* srow = router_scales + (size_t)row * {r_ng}u;
        const device bfloat* brow = router_biases + (size_t)row * {r_ng}u;"""
        write_stmt = """
                logits[(size_t)v * RNEXP + out_row] = bfloat(result[j]);"""

    source = f"""
    constexpr uint RK = {h}u;
    constexpr uint RNEXP = {e}u;
    constexpr uint RNTOT = {ntot}u;
    constexpr uint RV = {rv}u;
    constexpr uint RPR = {rpr}u;
    constexpr uint RPS = {rps}u;

    const uint blk = threadgroup_position_in_grid.x;
    const uint slid = thread_index_in_simdgroup;
    const uint out_row = blk * RPS + slid / RPR;
    const uint rem = slid % RPR;
    const uint v_lane = rem / 8u;
    const uint k_lane = rem % 8u;
    const uint row = out_row < RNTOT ? out_row : (RNTOT - 1u);
    {ptr_setup}

    float result[RV];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < RV; ++j) result[j] = 0.0f;
    {loop_body}

    #pragma clang loop unroll(full)
    for (uint j = 0u; j < RV; ++j) {{
        result[j] += simd_shuffle_down(result[j], 4);
        result[j] += simd_shuffle_down(result[j], 2);
        result[j] += simd_shuffle_down(result[j], 1);
    }}
    if (k_lane == 0u && out_row < RNTOT) {{
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < RV; ++j) {{
            const uint v = v_lane * RV + j;
            {write_stmt}
        }}
    }}
    """
    input_names = ["x", "router_weights", "router_scales", "router_biases"]
    output_names = ["logits"]
    if has_shared_gate:
        input_names.extend(["gate_weights", "gate_scales", "gate_biases"])
        output_names.append("shared_logits")
    tag = f"sg{sgb}g{sgg}" if has_shared_gate else "nosg"
    kernel = mx.fast.metal_kernel(
        name=f"mtplx_moe_grouped_rlog_r{r}_h{h}_e{e}_rb{rtb}g{rtg}_{tag}" + kernel_suffix(dtype),
        input_names=input_names,
        output_names=output_names,
        header=specialize(_COMMON_HEADER, dtype),
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )
    return kernel, ((total_blocks * 32, 1, 1), (32, 1, 1))


def route_logits(
    x: mx.array,
    router: tuple[mx.array, mx.array, mx.array],
    gate: Optional[tuple[mx.array, mx.array, mx.array]] = None,
    *,
    packing: GroupedMoePacking,
    geom: GroupedMoeGeometry,
) -> tuple[mx.array, Optional[mx.array]]:
    """Compute ``(logits [M, E], shared_logits [M] | None)`` in one launch."""

    rows = int(x.shape[0])
    dtype = x.dtype
    has_sg = gate is not None
    kernel, (grid, tg) = _route_logits_kernel(
        rows,
        geom.hidden,
        geom.num_experts,
        packing.router_bits,
        packing.router_group,
        has_sg,
        packing.eff_shared_gate_bits,
        packing.eff_shared_gate_group,
        dtype,
    )
    if has_sg:
        logits, shared_logits = kernel(
            inputs=[x, *router, *gate],
            grid=grid,
            threadgroup=tg,
            output_shapes=[(rows, geom.num_experts), (rows,)],
            output_dtypes=[dtype, dtype],
        )
        return logits, shared_logits
    (logits,) = kernel(
        inputs=[x, *router],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(rows, geom.num_experts)],
        output_dtypes=[dtype],
    )
    return logits, None


@lru_cache(maxsize=64)
def _route_logits_shared_kernel(
    rows: int,
    hidden: int,
    num_experts: int,
    shared_inter: int,
    router_bits: int,
    router_group: int,
    shared_bits: int,
    shared_group: int,
    shared_gate_bits: int,
    shared_gate_group: int,
    dtype: Any,
):
    """Combined router logits + shared gate + shared gate/up + SwiGLU (legacy API)."""

    r, h, e, si = int(rows), int(hidden), int(num_experts), int(shared_inter)
    rtb, rtg = int(router_bits), int(router_group)
    sb, sg = int(shared_bits), int(shared_group)
    sgb, sgg = int(shared_gate_bits), int(shared_gate_group)

    vl = _vec_lanes_for_rows(r)
    rv = r // vl
    rpr = 8 * vl
    rps = 32 // rpr
    router_blocks = (e + 1 + 7) // 8
    pair_blocks = (si + 7) // 8
    threads = 64 * vl

    r_w_stride = h * rtb // 8
    sgate_w_stride = h * sgb // 8
    sgu_w_stride = h * sb // 8
    r_ng = h // rtg
    sgate_ng = h // sgg
    sgu_ng = h // sg
    r_sub_cnt = rtg // 8
    sgate_sub_cnt = sgg // 8
    sgu_sub_cnt = sg // 8

    r_load = _qmv_wide_load_word(rtb, "wrow", "k0", "ww")
    r_dot = _qmv_wide_dot8_from_word(rtb, "ww", "scale", "bias", "xc", "result[j]")
    sgate_load = _qmv_wide_load_word(sgb, "wrow", "k0", "ww")
    sgate_dot = _qmv_wide_dot8_from_word(sgb, "ww", "scale", "bias", "xc", "result[j]")
    pg_load = _qmv_wide_load_word(sb, "gate_row", "k0", "gw")
    pg_dot = _qmv_wide_dot8_from_word(sb, "gw", "gate_scale", "gate_bias", "xc", "gate_result[j]")
    pu_load = _qmv_wide_load_word(sb, "up_row", "k0", "uw")
    pu_dot = _qmv_wide_dot8_from_word(sb, "uw", "up_scale", "up_bias", "xc", "up_result[j]")

    if (rtb, rtg) == (sgb, sgg):
        router_loop = f"""
        for (uint g = k_lane; g < {r_ng}u; g += 8u) {{
            const float scale = float(srow[g]);
            const float bias = float(brow[g]);
            #pragma clang loop unroll(full)
            for (uint sc = 0u; sc < {r_sub_cnt}u; ++sc) {{
                const uint k0 = g * {rtg}u + sc * 8u;
                {r_load}
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < RV; ++j) {{
                    const uint v = v_lane * RV + j;
                    const device bfloat* xc = x + (size_t)v * RK + k0;
                    {r_dot}
                }}
            }}
        }}"""
    else:
        router_loop = f"""
        if (is_shared) {{
            for (uint g = k_lane; g < {sgate_ng}u; g += 8u) {{
                const float scale = float(srow[g]);
                const float bias = float(brow[g]);
                #pragma clang loop unroll(full)
                for (uint sc = 0u; sc < {sgate_sub_cnt}u; ++sc) {{
                    const uint k0 = g * {sgg}u + sc * 8u;
                    {sgate_load}
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < RV; ++j) {{
                        const uint v = v_lane * RV + j;
                        const device bfloat* xc = x + (size_t)v * RK + k0;
                        {sgate_dot}
                    }}
                }}
            }}
        }} else {{
            for (uint g = k_lane; g < {r_ng}u; g += 8u) {{
                const float scale = float(srow[g]);
                const float bias = float(brow[g]);
                #pragma clang loop unroll(full)
                for (uint sc = 0u; sc < {r_sub_cnt}u; ++sc) {{
                    const uint k0 = g * {rtg}u + sc * 8u;
                    {r_load}
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < RV; ++j) {{
                        const uint v = v_lane * RV + j;
                        const device bfloat* xc = x + (size_t)v * RK + k0;
                        {r_dot}
                    }}
                }}
            }}
        }}"""

    source = f"""
    constexpr uint ROUTER_BLOCKS = {router_blocks}u;
    constexpr uint RK = {h}u;
    constexpr uint RNEXP = {e}u;
    constexpr uint RNTOT = {e + 1}u;
    constexpr uint SI = {si}u;
    constexpr uint RV = {rv}u;
    constexpr uint RPR = {rpr}u;
    constexpr uint RPS = {rps}u;

    const uint moe_block = threadgroup_position_in_grid.x;
    const uint sgid = simdgroup_index_in_threadgroup;
    const uint slid = thread_index_in_simdgroup;
    const uint row_in_tg = sgid * RPS + slid / RPR;
    const uint rem = slid % RPR;
    const uint v_lane = rem / 8u;
    const uint k_lane = rem % 8u;

    if (moe_block < ROUTER_BLOCKS) {{
        const uint out_row = moe_block * 8u + row_in_tg;
        const uint row = out_row < RNTOT ? out_row : (RNTOT - 1u);
        const bool is_shared = (row == RNEXP);
        const device uchar* wrow = is_shared
            ? ((const device uchar*)gate_weights)
            : ((const device uchar*)router_weights + (size_t)row * {r_w_stride}u);
        const device bfloat* srow = is_shared
            ? gate_scales
            : (router_scales + (size_t)row * {r_ng}u);
        const device bfloat* brow = is_shared
            ? gate_biases
            : (router_biases + (size_t)row * {r_ng}u);

        float result[RV];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < RV; ++j) result[j] = 0.0f;
        {router_loop}

        #pragma clang loop unroll(full)
        for (uint j = 0u; j < RV; ++j) {{
            result[j] += simd_shuffle_down(result[j], 4);
            result[j] += simd_shuffle_down(result[j], 2);
            result[j] += simd_shuffle_down(result[j], 1);
        }}
        if (k_lane == 0u && out_row < RNTOT) {{
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < RV; ++j) {{
                const uint v = v_lane * RV + j;
                if (is_shared) {{
                    shared_logits[v] = bfloat(result[j]);
                }} else {{
                    logits[(size_t)v * RNEXP + out_row] = bfloat(result[j]);
                }}
            }}
        }}
    }} else {{
        const uint raw_pair = (moe_block - ROUTER_BLOCKS) * 8u + row_in_tg;
        const uint pair = raw_pair < SI ? raw_pair : (SI - 1u);
        const device uchar* gate_row = (const device uchar*)gu_weights + (size_t)pair * {sgu_w_stride}u;
        const device uchar* up_row = (const device uchar*)gu_weights + (size_t)(SI + pair) * {sgu_w_stride}u;
        const device bfloat* gate_srow = gu_scales + (size_t)pair * {sgu_ng}u;
        const device bfloat* gate_brow = gu_biases + (size_t)pair * {sgu_ng}u;
        const device bfloat* up_srow = gu_scales + (size_t)(SI + pair) * {sgu_ng}u;
        const device bfloat* up_brow = gu_biases + (size_t)(SI + pair) * {sgu_ng}u;

        float gate_result[RV];
        float up_result[RV];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < RV; ++j) {{
            gate_result[j] = 0.0f;
            up_result[j] = 0.0f;
        }}

        for (uint g = k_lane; g < {sgu_ng}u; g += 8u) {{
            const float gate_scale = float(gate_srow[g]);
            const float gate_bias = float(gate_brow[g]);
            const float up_scale = float(up_srow[g]);
            const float up_bias = float(up_brow[g]);
            #pragma clang loop unroll(full)
            for (uint sc = 0u; sc < {sgu_sub_cnt}u; ++sc) {{
                const uint k0 = g * {sg}u + sc * 8u;
                {pg_load}
                {pu_load}
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < RV; ++j) {{
                    const uint v = v_lane * RV + j;
                    const device bfloat* xc = x + (size_t)v * RK + k0;
                    {pg_dot}
                    {pu_dot}
                }}
            }}
        }}

        #pragma clang loop unroll(full)
        for (uint j = 0u; j < RV; ++j) {{
            gate_result[j] += simd_shuffle_down(gate_result[j], 4);
            gate_result[j] += simd_shuffle_down(gate_result[j], 2);
            gate_result[j] += simd_shuffle_down(gate_result[j], 1);
            up_result[j] += simd_shuffle_down(up_result[j], 4);
            up_result[j] += simd_shuffle_down(up_result[j], 2);
            up_result[j] += simd_shuffle_down(up_result[j], 1);
        }}

        if (k_lane == 0u && raw_pair < SI) {{
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < RV; ++j) {{
                const uint v = v_lane * RV + j;
                const bfloat gv = bfloat(gate_result[j]);
                const bfloat uv = bfloat(up_result[j]);
                const float silu = float(silu_table[as_type<ushort>(gv)]);
                shared_h[(size_t)v * SI + raw_pair] = bfloat(silu * float(uv));
            }}
        }}
    }}
    """
    name = (
        f"mtplx_moe_grouped_logits_r{r}_h{h}_e{e}_si{si}"
        f"_rb{rtb}g{rtg}_sb{sb}g{sg}_sgb{sgb}g{sgg}" + kernel_suffix(dtype)
    )
    kernel = mx.fast.metal_kernel(
        name=name,
        input_names=[
            "x",
            "router_weights", "router_scales", "router_biases",
            "gate_weights", "gate_scales", "gate_biases",
            "gu_weights", "gu_scales", "gu_biases",
            "silu_table",
        ],
        output_names=["logits", "shared_logits", "shared_h"],
        header=specialize(_COMMON_HEADER, dtype),
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )
    total_blocks = router_blocks + pair_blocks
    return kernel, ((threads * total_blocks, 1, 1), (threads, 1, 1))


def route_logits_shared(
    x: mx.array,
    router: tuple[mx.array, mx.array, mx.array],
    gate: tuple[mx.array, mx.array, mx.array],
    shared_gu: tuple[mx.array, mx.array, mx.array],
    silu_tbl: mx.array,
    *,
    packing: GroupedMoePacking,
    geom: GroupedMoeGeometry,
) -> tuple[mx.array, mx.array, mx.array]:
    """Compute ``(logits [M, E], shared_logits [M], shared_h [M, SI])`` in one launch."""

    rows = int(x.shape[0])
    dtype = x.dtype
    if rows == 1:
        logits, shared_logits = route_logits(x, router, gate, packing=packing, geom=geom)
        gu = mx.quantized_matmul(
            x, *shared_gu, transpose=True, group_size=packing.shared_group, bits=packing.shared_bits, mode="affine"
        )
        g, u = mx.split(gu, 2, axis=-1)
        shared_h = (silu_tbl[g.view(mx.uint16)].astype(mx.float32) * u.astype(mx.float32)).astype(dtype)
        return logits, shared_logits, shared_h
    kernel, (grid, tg) = _route_logits_shared_kernel(
        rows,
        geom.hidden,
        geom.num_experts,
        geom.shared_inter,
        packing.router_bits,
        packing.router_group,
        packing.shared_bits,
        packing.shared_group,
        packing.eff_shared_gate_bits,
        packing.eff_shared_gate_group,
        dtype,
    )
    return kernel(
        inputs=[x, *router, *gate, *shared_gu, silu_tbl],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(rows, geom.num_experts), (rows,), (rows, geom.shared_inter)],
        output_dtypes=[dtype, dtype, dtype],
    )


# ---------------------------------------------------------------------------
# Kernel 2b: Single-TG Fused Route Tail + CSR Grouping (supports multi-pass!)
# ---------------------------------------------------------------------------


def _route_tail_max_tg_threads() -> int:
    """Cap threadgroup size to 512 on non-NAX GPUs (M1-M4) to avoid M1/M2 TG aborts."""
    return 1024 if nax_detect.nax_available() else 512


def _route_tail_grouped_kernel(
    rows: int,
    num_experts: int,
    top_k: int,
    norm_topk: bool,
    has_shared: bool,
    dtype: Any,
    max_tg_threads: Optional[int] = None,
):
    cap = (
        _route_tail_max_tg_threads()
        if max_tg_threads is None
        else int(max_tg_threads)
    )
    return _route_tail_grouped_kernel_cached(
        int(rows),
        int(num_experts),
        int(top_k),
        bool(norm_topk),
        bool(has_shared),
        dtype,
        cap,
    )


@lru_cache(maxsize=128)
def _route_tail_grouped_kernel_cached(
    rows: int,
    num_experts: int,
    top_k: int,
    norm_topk: bool,
    has_shared: bool,
    dtype: Any,
    max_tg_threads: int,
):
    """Single-launch fused softmax + stable top-K + renorm + gate lookup + CSR grouping.

    Uses 1 simdgroup (32 threads) per row when ``E <= 256`` and ``M * 32 >= P``
    (zero threadgroup barriers inside softmax and top-K!) and falls back to
    ``ROW_THREADS = E // 4`` / multi-pass row looping for wider ``E = 512``
    (100% Class-A bit-exact in both cases).
    """

    m, e, k = int(rows), int(num_experts), int(top_k)
    cap = int(max_tg_threads)
    p = m * k
    use_1sg_per_row = (
        e % 32 == 0
        and 32 <= e <= 256
        and 1 <= m <= 32
        and m * 32 <= cap
        and p <= m * 32
    )
    use_bitmask_csr = (
        use_1sg_per_row
        and p <= 64
        and e <= 256
        and max(m * 32, e) <= cap
    )
    if use_bitmask_csr:
        total_threads = max(m * 32, e)
        total_simds = total_threads // 32
        ept = e // 32
        renorm_1sg = """
            bfloat total = bfloat(0.0f);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) total = kept_reg[j] + total;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept_reg[j] / total;
        """ if norm_topk else """
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept_reg[j];
        """
        shared_factor_1sg = (
            "shared_factor[row] = gate_table[as_type<ushort>(shared_logits[row])];"
            if has_shared
            else ""
        )
        source = f"""
        constexpr uint ROWS = {m}u;
        constexpr uint EXPERTS = {e}u;
        constexpr uint TOP_K = {k}u;
        constexpr uint P = {p}u;
        constexpr uint EPT = {ept}u;
        constexpr uint TOTAL_SIMDS = {total_simds}u;

        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;

        threadgroup atomic_uint mask_lo[EXPERTS];
        threadgroup atomic_uint mask_hi[EXPERTS];
        threadgroup uint sg_u[TOTAL_SIMDS];
        threadgroup uint sg_c[TOTAL_SIMDS];

        if (tid < EXPERTS) {{
            atomic_store_explicit(&mask_lo[tid], 0u, memory_order_relaxed);
            atomic_store_explicit(&mask_hi[tid], 0u, memory_order_relaxed);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < ROWS) {{
            const uint row = sg;
            const device bfloat* in = logits + (size_t)row * EXPERTS;
            float ld[EPT];
            float maxval = -metal::numeric_limits<float>::max();
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < EPT; ++i) {{
                const float v = float(in[i * 32u + lane]);
                ld[i] = v;
                maxval = (maxval < v) ? v : maxval;
            }}
            maxval = simd_max(maxval);
            float normalizer = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < EPT; ++i) {{
                const float ev = fast::exp(ld[i] - maxval);
                ld[i] = ev;
                normalizer += ev;
            }}
            normalizer = simd_sum(normalizer);
            const float inv_norm = 1.0f / normalizer;
            uint candidates[EPT];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < EPT; ++i) {{
                const bfloat g = bfloat(ld[i] * inv_norm);
                candidates[i] = route_sort_key(g, i * 32u + lane);
            }}
            bfloat kept_reg[TOP_K];
            for (uint s = 0u; s < TOP_K; ++s) {{
                uint best = 0u;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < EPT; ++i) best = max(best, candidates[i]);
                const uint winner = simd_max(best);
                const uint kslot = TOP_K - 1u - s;
                if (lane == 0u) {{
                    const uint slot = row * TOP_K + kslot;
                    const uint idx = winner & 0xFFFFu;
                    expert_ids[slot] = idx;
                    kept_reg[kslot] = decode_sort_key(winner);
                    if (slot < 32u) {{
                        atomic_fetch_or_explicit(&mask_lo[idx], 1u << slot, memory_order_relaxed);
                    }} else {{
                        atomic_fetch_or_explicit(&mask_hi[idx], 1u << (slot - 32u), memory_order_relaxed);
                    }}
                }}
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < EPT; ++i) {{
                    if (candidates[i] == winner) candidates[i] = 0u;
                }}
            }}
            if (lane == 0u) {{
                {renorm_1sg}
                {shared_factor_1sg}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint mlo = (tid < EXPERTS) ? atomic_load_explicit(&mask_lo[tid], memory_order_relaxed) : 0u;
        const uint mhi = (tid < EXPERTS) ? atomic_load_explicit(&mask_hi[tid], memory_order_relaxed) : 0u;
        const uint cnt = popcount(mlo) + popcount(mhi);
        const uint active = uint(cnt > 0u);

        const uint u_pre = simd_prefix_exclusive_sum(active);
        const uint u_sum = simd_sum(active);
        const uint c_pre = simd_prefix_exclusive_sum(cnt);
        const uint c_sum = simd_sum(cnt);
        if (lane == 0u) {{
            sg_u[sg] = u_sum;
            sg_c[sg] = c_sum;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint u_base = 0u, c_base = 0u, u_tot = 0u;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < TOTAL_SIMDS; ++s) {{
            if (s < sg) {{ u_base += sg_u[s]; c_base += sg_c[s]; }}
            u_tot += sg_u[s];
        }}

        if (tid == 0u) {{
            num_unique[0] = u_tot;
            pair_offsets[P] = P;
        }}
        if (active) {{
            const uint rank = u_base + u_pre;
            uint pos = c_base + c_pre;
            unique_experts[rank] = tid;
            pair_offsets[rank] = pos;
            uint b = mlo;
            while (b != 0u) {{
                const uint bit = ctz(b);
                pair_indices[pos++] = bit;
                b &= (b - 1u);
            }}
            b = mhi;
            while (b != 0u) {{
                const uint bit = ctz(b);
                pair_indices[pos++] = 32u + bit;
                b &= (b - 1u);
            }}
        }}
        if (tid < P && tid >= u_tot) {{
            unique_experts[tid] = 0u;
            pair_offsets[tid] = P;
        }}
        """
        input_names = ["logits"]
        output_names = ["expert_ids", "route_scores"]
        if has_shared:
            input_names.extend(["shared_logits", "gate_table"])
            output_names.append("shared_factor")
        output_names.extend(["unique_experts", "pair_offsets", "pair_indices", "num_unique"])
        sh_tag = "sh" if has_shared else "nosh"
        kernel = mx.fast.metal_kernel(
            name=f"mtplx_moe_grouped_route_tailbm_{sh_tag}_m{m}_e{e}_k{k}_n{int(norm_topk)}" + kernel_suffix(dtype),
            input_names=input_names,
            output_names=output_names,
            header=specialize(_ROUTE_TAIL_HEADER, dtype),
            source=specialize(source, dtype),
            ensure_row_contiguous=True,
        )
        return kernel, total_threads
    if use_1sg_per_row:
        total_threads = m * 32
        total_simds = m
        ept = e // 32
        renorm_1sg = """
            bfloat total = bfloat(0.0f);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) total = kept_reg[j] + total;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept_reg[j] / total;
        """ if norm_topk else """
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept_reg[j];
        """
        shared_factor_1sg = (
            "shared_factor[row] = gate_table[as_type<ushort>(shared_logits[row])];"
            if has_shared
            else ""
        )
        source = f"""
        constexpr uint ROWS = {m}u;
        constexpr uint EXPERTS = {e}u;
        constexpr uint TOP_K = {k}u;
        constexpr uint P = {p}u;
        constexpr uint EPT = {ept}u;
        constexpr uint TOTAL_SIMDS = {total_simds}u;

        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;

        threadgroup uint winners[P];
        threadgroup uint sg_tmp[TOTAL_SIMDS];
        threadgroup uint grp_cnt[P];
        threadgroup uint grp_off[P + 1];

        if (sg < ROWS) {{
            const uint row = sg;
            const device bfloat* in = logits + (size_t)row * EXPERTS;
            float ld[EPT];
            float maxval = -metal::numeric_limits<float>::max();
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < EPT; ++i) {{
                const float v = float(in[i * 32u + lane]);
                ld[i] = v;
                maxval = (maxval < v) ? v : maxval;
            }}
            maxval = simd_max(maxval);
            float normalizer = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < EPT; ++i) {{
                const float ev = fast::exp(ld[i] - maxval);
                ld[i] = ev;
                normalizer += ev;
            }}
            normalizer = simd_sum(normalizer);
            const float inv_norm = 1.0f / normalizer;
            uint candidates[EPT];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < EPT; ++i) {{
                const bfloat g = bfloat(ld[i] * inv_norm);
                candidates[i] = route_sort_key(g, i * 32u + lane);
            }}
            bfloat kept_reg[TOP_K];
            for (uint s = 0u; s < TOP_K; ++s) {{
                uint best = 0u;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < EPT; ++i) best = max(best, candidates[i]);
                const uint winner = simd_max(best);
                const uint kslot = TOP_K - 1u - s;
                if (lane == 0u) {{
                    const uint slot = row * TOP_K + kslot;
                    const uint idx = winner & 0xFFFFu;
                    winners[slot] = idx;
                    expert_ids[slot] = idx;
                    kept_reg[kslot] = decode_sort_key(winner);
                }}
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < EPT; ++i) {{
                    if (candidates[i] == winner) candidates[i] = 0u;
                }}
            }}
            if (lane == 0u) {{
                {renorm_1sg}
                {shared_factor_1sg}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool is_first = false;
        uint my_e = 0u;
        if (tid < P) {{
            my_e = winners[tid];
            is_first = true;
            for (uint i = 0u; i < tid; ++i) {{
                if (winners[i] == my_e) {{
                    is_first = false;
                    break;
                }}
            }}
        }}

        uint rank = simd_prefix_exclusive_sum(uint(is_first));
        const uint local_cnt = simd_sum(uint(is_first));
        if (lane == 0u) sg_tmp[sg] = local_cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_base = 0u;
        uint total_unique = 0u;
        for (uint s = 0u; s < TOTAL_SIMDS; ++s) {{
            if (s < sg) sg_base += sg_tmp[s];
            total_unique += sg_tmp[s];
        }}
        rank += sg_base;

        if (tid == 0u) num_unique[0] = total_unique;
        if (is_first) {{
            uint cnt = 0u;
            for (uint i = tid; i < P; ++i) cnt += uint(winners[i] == my_e);
            unique_experts[rank] = my_e;
            grp_cnt[rank] = cnt;
        }}
        if (tid < P && tid >= total_unique) {{
            unique_experts[tid] = 0u;
            grp_cnt[tid] = 0u;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint c_val = (tid < total_unique) ? grp_cnt[tid] : 0u;
        const uint c_pre = simd_prefix_exclusive_sum(c_val);
        const uint c_sum = simd_sum(c_val);
        if (lane == 0u) sg_tmp[sg] = c_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint c_base = 0u;
        for (uint s = 0u; s < sg; ++s) c_base += sg_tmp[s];
        if (tid < P) {{
            const uint off = c_pre + c_base;
            grp_off[tid] = off;
            pair_offsets[tid] = off;
        }}
        if (tid == 0u) {{
            pair_offsets[P] = P;
            grp_off[P] = P;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (is_first) {{
            uint pos = grp_off[rank];
            for (uint i = tid; i < P; ++i) {{
                if (winners[i] == my_e) pair_indices[pos++] = i;
            }}
        }}
        """
        input_names = ["logits"]
        output_names = ["expert_ids", "route_scores"]
        if has_shared:
            input_names.extend(["shared_logits", "gate_table"])
            output_names.append("shared_factor")
        output_names.extend(["unique_experts", "pair_offsets", "pair_indices", "num_unique"])
        sh_tag = "sh" if has_shared else "nosh"
        kernel = mx.fast.metal_kernel(
            name=f"mtplx_moe_grouped_route_tail1sg_{sh_tag}_m{m}_e{e}_k{k}_n{int(norm_topk)}" + kernel_suffix(dtype),
            input_names=input_names,
            output_names=output_names,
            header=specialize(_ROUTE_TAIL_HEADER, dtype),
            source=specialize(source, dtype),
            ensure_row_contiguous=True,
        )
        return kernel, total_threads

    row_threads = e // 4
    row_warps = row_threads // 32
    rows_per_pass = min(m, cap // row_threads)
    total_threads = rows_per_pass * row_threads
    total_simds = total_threads // 32
    assert e % 128 == 0 and row_threads <= cap and e < 65536 and p <= total_threads

    renorm_code = """
            bfloat total = bfloat(0.0f);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) total = kept[row * TOP_K + j] + total;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept[row * TOP_K + j] / total;
    """ if norm_topk else """
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept[row * TOP_K + j];
    """
    shared_factor_stmt = (
        "shared_factor[row] = gate_table[as_type<ushort>(shared_logits[row])];"
        if has_shared
        else ""
    )

    source = f"""
    constexpr uint ROWS = {m}u;
    constexpr uint ROWS_PER_PASS = {rows_per_pass}u;
    constexpr uint EXPERTS = {e}u;
    constexpr uint TOP_K = {k}u;
    constexpr uint P = {p}u;
    constexpr uint ROW_THREADS = {row_threads}u;
    constexpr uint ROW_WARPS = {row_warps}u;
    constexpr uint TOTAL_SIMDS = {total_simds}u;

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint slot_row = tid / ROW_THREADS;
    const uint local = tid % ROW_THREADS;
    const uint row_warp = local / 32u;

    threadgroup float local_max[ROWS_PER_PASS][32];
    threadgroup float local_norm[ROWS_PER_PASS][32];
    threadgroup uint row_partial[ROWS_PER_PASS * ROW_WARPS];
    threadgroup uint winners[P];
    threadgroup bfloat kept[P];
    threadgroup uint sg_tmp[TOTAL_SIMDS];
    threadgroup uint grp_cnt[P];
    threadgroup uint grp_off[P + 1];

    for (uint r_base = 0u; r_base < ROWS; r_base += ROWS_PER_PASS) {{
        const uint row = r_base + slot_row;
        const bool active = row < ROWS;

        float ld[4];
        if (active) {{
            const device bfloat* in = logits + (size_t)row * EXPERTS + local * 4u;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) ld[i] = float(in[i]);
        }} else {{
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) ld[i] = 0.0f;
        }}

        if (row_warp == 0u) {{
            local_max[slot_row][lane] = -metal::numeric_limits<float>::infinity();
            local_norm[slot_row][lane] = 0.0f;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {{
            float maxval = -metal::numeric_limits<float>::max();
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) maxval = (maxval < ld[i]) ? ld[i] : maxval;
            maxval = simd_max(maxval);
            if (lane == 0u) local_max[slot_row][row_warp] = maxval;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active && row_warp == 0u) {{
            float maxval = simd_max(local_max[slot_row][lane]);
            if (lane == 0u) local_max[slot_row][0] = maxval;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {{
            const float maxval = local_max[slot_row][0];
            float normalizer = 0.0f;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {{
                const float ev = fast::exp(ld[i] - maxval);
                ld[i] = ev;
                normalizer += ev;
            }}
            normalizer = simd_sum(normalizer);
            if (lane == 0u) local_norm[slot_row][row_warp] = normalizer;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active && row_warp == 0u) {{
            float normalizer = simd_sum(local_norm[slot_row][lane]);
            if (lane == 0u) local_norm[slot_row][0] = normalizer;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint candidates[4] = {{0u, 0u, 0u, 0u}};
        if (active) {{
            const float inv_norm = 1.0f / local_norm[slot_row][0];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {{
                const bfloat g = bfloat(ld[i] * inv_norm);
                candidates[i] = route_sort_key(g, local * 4u + i);
            }}
        }}

        for (uint s = 0u; s < TOP_K; ++s) {{
            if (active) {{
                uint best = max(max(candidates[0], candidates[1]), max(candidates[2], candidates[3]));
                best = simd_max(best);
                if (lane == 0u) row_partial[slot_row * ROW_WARPS + row_warp] = best;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {{
                uint winner = row_partial[slot_row * ROW_WARPS];
                for (uint w = 1u; w < ROW_WARPS; ++w) {{
                    winner = max(winner, row_partial[slot_row * ROW_WARPS + w]);
                }}
                if (local == 0u) {{
                    const uint slot = row * TOP_K + (TOP_K - 1u - s);
                    const uint idx = winner & 0xFFFFu;
                    winners[slot] = idx;
                    expert_ids[slot] = idx;
                    kept[slot] = decode_sort_key(winner);
                }}
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) {{
                    if (candidates[i] == winner) candidates[i] = 0u;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        if (active && local == 0u) {{
            {renorm_code}
            {shared_factor_stmt}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    // CSR expert grouping directly on TG-resident winners[0..P-1] (zero extra launch!)
    bool is_first = false;
    uint my_e = 0u;
    if (tid < P) {{
        my_e = winners[tid];
        is_first = true;
        for (uint i = 0u; i < tid; ++i) {{
            if (winners[i] == my_e) {{
                is_first = false;
                break;
            }}
        }}
    }}

    uint rank = simd_prefix_exclusive_sum(uint(is_first));
    const uint local_cnt = simd_sum(uint(is_first));
    if (lane == 0u) sg_tmp[sg] = local_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0u;
    uint total_unique = 0u;
    for (uint s = 0u; s < TOTAL_SIMDS; ++s) {{
        if (s < sg) sg_base += sg_tmp[s];
        total_unique += sg_tmp[s];
    }}
    rank += sg_base;

    if (tid == 0u) num_unique[0] = total_unique;
    if (is_first) {{
        uint cnt = 0u;
        for (uint i = tid; i < P; ++i) cnt += uint(winners[i] == my_e);
        unique_experts[rank] = my_e;
        grp_cnt[rank] = cnt;
    }}
    if (tid < P && tid >= total_unique) {{
        unique_experts[tid] = 0u;
        grp_cnt[tid] = 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_val = (tid < total_unique) ? grp_cnt[tid] : 0u;
    const uint c_pre = simd_prefix_exclusive_sum(c_val);
    const uint c_sum = simd_sum(c_val);
    if (lane == 0u) sg_tmp[sg] = c_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c_base = 0u;
    for (uint s = 0u; s < sg; ++s) c_base += sg_tmp[s];
    if (tid < P) {{
        const uint off = c_pre + c_base;
        grp_off[tid] = off;
        pair_offsets[tid] = off;
    }}
    if (tid == 0u) {{
        pair_offsets[P] = P;
        grp_off[P] = P;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_first) {{
        uint pos = grp_off[rank];
        for (uint i = tid; i < P; ++i) {{
            if (winners[i] == my_e) pair_indices[pos++] = i;
        }}
    }}
    """
    input_names = ["logits"]
    output_names = ["expert_ids", "route_scores"]
    if has_shared:
        input_names.extend(["shared_logits", "gate_table"])
        output_names.append("shared_factor")
    output_names.extend(["unique_experts", "pair_offsets", "pair_indices", "num_unique"])
    sh_tag = "sh" if has_shared else "nosh"
    tg_tag = "" if cap >= 1024 else f"_tg{cap}"
    kernel = mx.fast.metal_kernel(
        name=f"mtplx_moe_grouped_route_tail_{sh_tag}_m{m}_e{e}_k{k}_n{int(norm_topk)}{tg_tag}" + kernel_suffix(dtype),
        input_names=input_names,
        output_names=output_names,
        header=specialize(_ROUTE_TAIL_HEADER, dtype),
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )
    return kernel, total_threads


def route_tail_grouped(
    logits: mx.array,
    shared_logits: Optional[mx.array],
    gate_tbl: Optional[mx.array],
    *,
    top_k: int,
    norm_topk_prob: bool = True,
) -> tuple[mx.array, mx.array, Optional[mx.array], ExpertGroups]:
    """Compute ``(expert_ids, route_scores, shared_factor, groups)``.

    Fuses routing tail + CSR expert grouping into ONE Metal launch whenever
    ``E % 128 == 0`` and ``E // 4 <= 1024`` (ALL widths ``M = 1..16`` on both
    Qwen4-35B-A3B and Flash-Next!).
    """

    rows, num_experts = int(logits.shape[0]), int(logits.shape[1])
    k = int(top_k)
    dtype = logits.dtype
    pairs = rows * k
    has_shared = shared_logits is not None and gate_tbl is not None

    max_tg_threads = _route_tail_max_tg_threads()
    row_threads = num_experts // 4
    if (
        num_experts % 128 == 0
        and num_experts < 65536
        and 32 <= row_threads <= max_tg_threads
        and pairs <= min(rows, max_tg_threads // row_threads) * row_threads
    ):
        kernel, total_threads = _route_tail_grouped_kernel(
            rows,
            num_experts,
            k,
            bool(norm_topk_prob),
            has_shared,
            dtype,
            max_tg_threads,
        )
        inputs = [logits, shared_logits, gate_tbl] if has_shared else [logits]
        out_shapes = [(rows, k), (rows, k)]
        out_dtypes = [mx.uint32, dtype]
        if has_shared:
            out_shapes.append((rows,))
            out_dtypes.append(dtype)
        out_shapes.extend([(pairs,), (pairs + 1,), (pairs,), (1,)])
        out_dtypes.extend([mx.uint32, mx.uint32, mx.uint32, mx.uint32])
        outs = kernel(
            inputs=inputs,
            grid=(total_threads, 1, 1),
            threadgroup=(total_threads, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=out_dtypes,
        )
        if has_shared:
            eids, scores, sfactor, uexp, poff, pidx, nuniq = outs
            return eids, scores, sfactor, ExpertGroups(uexp, poff, pidx, nuniq)
        eids, scores, uexp, poff, pidx, nuniq = outs
        return eids, scores, None, ExpertGroups(uexp, poff, pidx, nuniq)

    # General fallback for arbitrary num_experts (still exact + static shapes).
    gates = mx.softmax(logits, axis=-1, precise=True)
    eids = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:].astype(mx.uint32)
    scores = mx.take_along_axis(gates, eids, axis=-1)
    if norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    sfactor = gate_tbl[shared_logits.view(mx.uint16)].astype(dtype) if has_shared else None
    groups = group_expert_pairs(eids, num_experts)
    return eids, scores.astype(dtype), sfactor, groups


# ---------------------------------------------------------------------------
# Kernel 3: Coalesced Paired Routed Gate/Up + SwiGLU
#   + Appended Shared Expert Gate/Up + SwiGLU (zero routed register bloat!)
#   + Optional Folded Softmax + Top-K (+ CSR) for narrow widths M <= 3
# ---------------------------------------------------------------------------


def _shared_glu_tg_snippet(
    rows: int,
    hidden: int,
    shared_inter: int,
    sb: int,
    sg: int,
    s_tile_expr: str,
    *,
    up_tg_name: str = "up_tg",
    pass_rows: int = 2,
) -> tuple[str, int]:
    """Return ``(metal_snippet, shared_tgs)`` for shared gate+up+SwiGLU TGs (4 SGs, 128 threads).

    Reuses the caller's ``threadgroup bfloat {up_tg_name}[2][...][pass_rows]`` buffer.
    When ``pass_rows == min(rows, 8)`` in ``_grouped_routed_glu_kernel``, reads
    ``shared_gu_w`` ONCE across all ``M <= 8`` verify rows (instead of 4x) while
    staying within the routed branch's 8-accumulator register budget.
    """

    m, h, si = int(rows), int(hidden), int(shared_inter)
    if m == 1:
        # M=1: exact qmv_fast / qmv matching MLX's quantized_matmul(x[1, H], shared_gu)
        s_fast = routed_uses_fast(h, 2 * si, sb)
        s_vpt = (16 if s_fast else 8) if sb == 4 else (8 if s_fast else 4)
        s_blk = s_vpt * 32
        s_wbytes = h * sb // 8
        s_gprow = h // sg
        s_bpt = s_vpt * sb // 8
        s_sdiv = sg // s_vpt
        s_wtype = "uint2" if s_fast else "uint"
        if s_fast:
            s_loop = f"""
            for (uint k = 0u; k < {h}u; k += {s_blk}u) {{
                const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
                const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
                s_qdot_pair(sx_p + k, wa, float(*ss_p), float(*sb_p), sr0a, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sr0b);
                sw_p += {s_blk * sb // 8}u;
                ss_p += {s_blk // sg}u;
                sb_p += {s_blk // sg}u;
            }}"""
        else:
            s_loop = f"""
            int k = 0;
            for (; k < {h - s_blk}; k += {s_blk}) {{
                const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
                const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
                s_qdot_pair(sx_p + k, wa, float(*ss_p), float(*sb_p), sr0a, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sr0b);
                sw_p += {s_blk * sb // 8}u;
                ss_p += {s_blk // sg}u;
                sb_p += {s_blk // sg}u;
            }}
            const int s_rem = clamp({h} - k - int(lane * {s_vpt}u), 0, {s_vpt});
            if (s_rem > 0) {{
                const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
                const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
                s_qdot_pair_safe(sx_p + k, s_rem, wa, float(*ss_p), float(*sb_p), sr0a, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sr0b);
            }}"""
        snippet = f"""
        const uint s_tile = {s_tile_expr};
        if (s_tile >= {si // 4}u) return;
        const uint scol0 = s_tile * 4u + sg * 2u;
        const uint srow_off = (is_up ? {si}u : 0u) + scol0;
        const device bfloat* sx_p = value + lane * {s_vpt}u;
        const device uchar* sw_p = (const device uchar*)shared_gu_w + (size_t)srow_off * {s_wbytes}u + lane * {s_bpt}u;
        const device bfloat* ss_p = shared_gu_s + (size_t)srow_off * {s_gprow}u + lane / {s_sdiv}u;
        const device bfloat* sb_p = shared_gu_b + (size_t)srow_off * {s_gprow}u + lane / {s_sdiv}u;
        float sr0a = 0.0f, sr0b = 0.0f;
        {s_loop}
        if (is_up) {{
            float ua = simd_sum(sr0a), ub = simd_sum(sr0b);
            if (lane == 0u) {{ {up_tg_name}[sg][0][0] = bfloat(ua); {up_tg_name}[sg][0][1] = bfloat(ub); }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!is_up) {{
            float ga = simd_sum(sr0a), gb = simd_sum(sr0b);
            if (lane == 0u) {{
                shared_h[scol0]      = bfloat(float(silu_table[as_type<ushort>(bfloat(ga))]) * float({up_tg_name}[sg][0][0]));
                shared_h[scol0 + 1u] = bfloat(float(silu_table[as_type<ushort>(bfloat(gb))]) * float({up_tg_name}[sg][0][1]));
            }}
        }}
        return;
        """
        return snippet, si // 4

    # M >= 2: exact qmv_wide_impl, 2 gate SGs + 2 up SGs = 8 pairs/TG (4 rows/SG x 8 k_lanes).
    s_wstride = h * sb // 8
    s_ng = h // sg
    s_sub = sg // 8
    pr = max(2, min(m, int(pass_rows)))
    s_load = _qmv_wide_load_word(sb, "sw_row", "k0", "sww")
    s_dot = _qmv_wide_dot8_from_word(sb, "sww", "s_sc", "s_bi", "sxc", "sres[j]")
    snippet = f"""
        const uint s_tile = {s_tile_expr};
        if (s_tile >= {si // 8}u) return;
        const uint row_in_sg = lane / 8u;
        const uint k_lane = lane % 8u;
        const uint pair_col = s_tile * 8u + sg * 4u + row_in_sg;
        const uint srow = (is_up ? {si}u : 0u) + pair_col;
        const device uchar* sw_row = (const device uchar*)shared_gu_w + (size_t)srow * {s_wstride}u;
        const device bfloat* ss_row = shared_gu_s + (size_t)srow * {s_ng}u;
        const device bfloat* sb_row = shared_gu_b + (size_t)srow * {s_ng}u;

        for (uint r_base = 0u; r_base < {m}u; r_base += {pr}u) {{
            float sres[{pr}];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < {pr}u; ++j) sres[j] = 0.0f;
            for (uint g = k_lane; g < {s_ng}u; g += 8u) {{
                const float s_sc = float(ss_row[g]);
                const float s_bi = float(sb_row[g]);
                for (uint sc = 0u; sc < {s_sub}u; ++sc) {{
                    const uint k0 = g * {sg}u + sc * 8u;
                    {s_load}
                    for (uint j = 0u; j < {pr}u; ++j) {{
                        const uint r_idx = r_base + j;
                        if (r_idx < {m}u) {{
                            const device bfloat* sxc = value + (size_t)r_idx * {h}u + k0;
                            {s_dot}
                        }}
                    }}
                }}
            }}
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < {pr}u; ++j) {{
                sres[j] += simd_shuffle_down(sres[j], 4);
                sres[j] += simd_shuffle_down(sres[j], 2);
                sres[j] += simd_shuffle_down(sres[j], 1);
            }}
            if (is_up && k_lane == 0u) {{
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < {pr}u; ++j) {{
                    {up_tg_name}[sg][row_in_sg][j] = bfloat(sres[j]);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!is_up && k_lane == 0u) {{
                for (uint j = 0u; j < {pr}u; ++j) {{
                    const uint r_idx = r_base + j;
                    if (r_idx < {m}u) {{
                        const bfloat gv = bfloat(sres[j]);
                        const float silu = float(silu_table[as_type<ushort>(gv)]);
                        shared_h[(size_t)r_idx * {si}u + pair_col] = bfloat(silu * float({up_tg_name}[sg][row_in_sg][j]));
                    }}
                }}
            }}
            if (r_base + {pr}u < {m}u) {{
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
        return;
    """
    return snippet, si // 8


def _grouped_routed_glu_sources(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    bits: int,
    group_size: int,
    has_shared: bool,
    shared_inter: int,
    shared_bits: int,
    shared_group: int,
    *,
    single_pass_gu: bool = False,
    stream_hint: bool = False,
) -> tuple[str, str, int, int, bool]:
    """Generate ``(header, source, col_tiles, shared_y, fast)`` for grouped routed GLU.

    When ``single_pass_gu=True`` (default ON for non-NAX M1-M4 Macs, toggleable
    via ``MTPLX_MOE_SINGLE_PASS_GU=0|1``), each of the 4 simdgroups (128 threads/TG,
    well below M1's 704-thread ceiling) evaluates 2 paired ``(gate, up)`` outputs
    ``(gate0, gate1, up0, up1)`` via ``r_qdot_quad`` -- computing row activation
    pre-scaling ``(xv, xsum)`` **once** across both ``gate_proj`` and ``up_proj``
    and executing SwiGLU inline with zero ``up_tg`` staging and zero routed loop
    ``threadgroup_barrier``s (Class-A bit-exact).
    """

    m, h, ni, tk = int(rows), int(hidden), int(inter), int(top_k)
    b, gs = int(bits), int(group_size)
    si, sb, sg = int(shared_inter), int(shared_bits), int(shared_group)
    sp = bool(single_pass_gu) and (ni % 8 == 0)
    chunk = min(m, _CHUNK)
    up_tg_rows = 4 if (has_shared and m >= 2) else chunk
    fast = routed_uses_fast(h, 2 * ni, b)
    vpt = (16 if fast else 8) if b == 4 else (8 if fast else 4)
    blk = vpt * 32
    wbytes = h * b // 8
    gprow = h // gs
    bpt = vpt * b // 8
    scale_div = gs // vpt
    wtype = "uint2" if fast else "uint"
    col_tiles = (ni // 8) if sp else (ni // 4)
    pairs = m * tk

    header = f"""
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;
    {_m27.stream_load_metal_header(stream_hint)}
    constant constexpr uint HIDDEN = {h}u;
    constant constexpr uint INTER = {ni}u;
    constant constexpr uint FUSED_OUT = {2 * ni}u;
    constant constexpr uint TOP_K = {tk}u;
    constant constexpr uint GROUP_SIZE = {gs}u;
    constant constexpr uint VPT = {vpt}u;
    constant constexpr uint BLK = {blk}u;
    constant constexpr uint WBYTES = {wbytes}u;
    constant constexpr uint GPROW = {gprow}u;
    constant constexpr uint BPT = {bpt}u;
    {_stream_qmv_helpers(b, fast, prefix="r_")}
    """
    if has_shared and m == 1:
        s_fast = routed_uses_fast(h, 2 * si, sb)
        header += _stream_qmv_helpers(sb, s_fast, prefix="s_")

    p_loads = "\n        ".join(
        f"const uint p{c} = {('pair_indices[base]' if c == 0 else f'(cnt > {c}u) ? pair_indices[base + {c}u] : p0')};"
        for c in range(chunk)
    )
    x_ptrs = "\n        ".join(
        f"const device bfloat* x{c} = value + (size_t)(p{c} / TOP_K) * HIDDEN + lane * VPT;"
        for c in range(chunk)
    )

    shared_branch = ""
    shared_y = 0
    sh_pass = min(m, 8) if (has_shared and m >= 2) else 2
    up_tg_cols = max(2, sh_pass)
    if has_shared:
        s_code, shared_tgs = _shared_glu_tg_snippet(
            m, h, si, sb, sg, f"(group_idx - {pairs}u) * {col_tiles}u + col_tile",
            pass_rows=sh_pass,
        )
        shared_y = (shared_tgs + col_tiles - 1) // col_tiles
        shared_branch = f"""
    if (group_idx >= {pairs}u) {{
        {s_code}
    }}"""

    if sp:
        acc_decls = "\n        ".join(
            f"float g{c}a = 0.0f, g{c}b = 0.0f, u{c}a = 0.0f, u{c}b = 0.0f;"
            for c in range(chunk)
        )
        qdot_calls = "\n            ".join(
            f"{'' if c == 0 else f'if (cnt > {c}u) '}r_qdot_quad(x{c} + k, wg0, sg0, bg0, g{c}a, wg1, sg1, bg1, g{c}b, wu0, su0, bu0, u{c}a, wu1, su1, bu1, u{c}b);"
            for c in range(chunk)
        )
        qdot_safe_calls = "\n            ".join(
            f"{'' if c == 0 else f'if (cnt > {c}u) '}r_qdot_quad_safe(x{c} + k, remaining, wg0, sg0, bg0, g{c}a, wg1, sg1, bg1, g{c}b, wu0, su0, bu0, u{c}a, wu1, su1, bu1, u{c}b);"
            for c in range(chunk)
        )
        glu_writes = "\n        ".join(
            f"{'' if c == 0 else f'if (cnt > {c}u) '}WRITE_SP_GLU2(p{c}, g{c}a, g{c}b, u{c}a, u{c}b);"
            for c in range(chunk)
        )
        if fast:
            k_loop = f"""
        for (uint k = 0u; k < HIDDEN; k += BLK) {{
            const {wtype} wg0 = mtplx_stream_load((const device {wtype}*)gw_p);
            const {wtype} wg1 = mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES));
            const {wtype} wu0 = mtplx_stream_load((const device {wtype}*)uw_p);
            const {wtype} wu1 = mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES));
            const float sg0 = float(*gs_p), bg0 = float(*gb_p);
            const float sg1 = float(gs_p[GPROW]), bg1 = float(gb_p[GPROW]);
            const float su0 = float(*us_p), bu0 = float(*ub_p);
            const float su1 = float(us_p[GPROW]), bu1 = float(ub_p[GPROW]);
            {qdot_calls}
            gw_p += BLK * {b}u / 8u;
            uw_p += BLK * {b}u / 8u;
            gs_p += BLK / GROUP_SIZE;
            gb_p += BLK / GROUP_SIZE;
            us_p += BLK / GROUP_SIZE;
            ub_p += BLK / GROUP_SIZE;
        }}"""
        else:
            k_loop = f"""
        int k = 0;
        for (; k < int(HIDDEN) - int(BLK); k += int(BLK)) {{
            const {wtype} wg0 = mtplx_stream_load((const device {wtype}*)gw_p);
            const {wtype} wg1 = mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES));
            const {wtype} wu0 = mtplx_stream_load((const device {wtype}*)uw_p);
            const {wtype} wu1 = mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES));
            const float sg0 = float(*gs_p), bg0 = float(*gb_p);
            const float sg1 = float(gs_p[GPROW]), bg1 = float(gb_p[GPROW]);
            const float su0 = float(*us_p), bu0 = float(*ub_p);
            const float su1 = float(us_p[GPROW]), bu1 = float(ub_p[GPROW]);
            {qdot_calls}
            gw_p += BLK * {b}u / 8u;
            uw_p += BLK * {b}u / 8u;
            gs_p += BLK / GROUP_SIZE;
            gb_p += BLK / GROUP_SIZE;
            us_p += BLK / GROUP_SIZE;
            ub_p += BLK / GROUP_SIZE;
        }}
        const int remaining = clamp(int(HIDDEN) - k - int(lane * VPT), 0, int(VPT));
        if (remaining > 0) {{
            const {wtype} wg0 = mtplx_stream_load((const device {wtype}*)gw_p);
            const {wtype} wg1 = mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES));
            const {wtype} wu0 = mtplx_stream_load((const device {wtype}*)uw_p);
            const {wtype} wu1 = mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES));
            const float sg0 = float(*gs_p), bg0 = float(*gb_p);
            const float sg1 = float(gs_p[GPROW]), bg1 = float(gb_p[GPROW]);
            const float su0 = float(*us_p), bu0 = float(*ub_p);
            const float su1 = float(us_p[GPROW]), bu1 = float(ub_p[GPROW]);
            {qdot_safe_calls}
        }}"""
        shared_preamble = (
            f"""const bool is_up = sg_full >= 2u;
    const uint sg = sg_full & 1u;
    threadgroup bfloat up_tg[2][{up_tg_rows}][{up_tg_cols}];
    {shared_branch}"""
            if has_shared
            else ""
        )
        source = f"""
    const uint col_tile = threadgroup_position_in_grid.x;
    const uint group_idx = threadgroup_position_in_grid.y;
    const uint sg_full = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    {shared_preamble}

    if (group_idx >= num_unique[0]) return;
    const uint start = pair_offsets[group_idx];
    const uint end = pair_offsets[group_idx + 1u];
    if (start >= end) return;

    // Single-pass gate+up: each simdgroup owns 2 (gate, up) pairs sharing (xv, xsum),
    // zero up_tg staging, zero threadgroup_barrier inside the routed loop.
    const uint col0 = col_tile * 8u + sg_full * 2u;
    const uint expert = unique_experts[group_idx];

    const size_t exp_w = (size_t)expert * FUSED_OUT * WBYTES;
    const size_t exp_m = (size_t)expert * FUSED_OUT * GPROW;
    const device uchar* gw_row0 = (const device uchar*)weights + exp_w + (size_t)col0 * WBYTES + lane * BPT;
    const device uchar* uw_row0 = (const device uchar*)weights + exp_w + (size_t)(INTER + col0) * WBYTES + lane * BPT;
    const device bfloat* gs_row0 = scales + exp_m + (size_t)col0 * GPROW + lane / {scale_div}u;
    const device bfloat* gb_row0 = biases + exp_m + (size_t)col0 * GPROW + lane / {scale_div}u;
    const device bfloat* us_row0 = scales + exp_m + (size_t)(INTER + col0) * GPROW + lane / {scale_div}u;
    const device bfloat* ub_row0 = biases + exp_m + (size_t)(INTER + col0) * GPROW + lane / {scale_div}u;

    for (uint base = start; base < end; base += {chunk}u) {{
        const uint cnt = min({chunk}u, end - base);
        (void)cnt;
        {p_loads}
        {x_ptrs}

        const device uchar* gw_p = gw_row0;
        const device uchar* uw_p = uw_row0;
        const device bfloat* gs_p = gs_row0;
        const device bfloat* gb_p = gb_row0;
        const device bfloat* us_p = us_row0;
        const device bfloat* ub_p = ub_row0;

        {acc_decls}
        {k_loop}

        #define WRITE_SP_GLU2(pvar, ga_v, gb_v, ua_v, ub_v) {{ \\
            const float ga = simd_sum(ga_v), gb = simd_sum(gb_v); \\
            const float ua = simd_sum(ua_v), ub = simd_sum(ub_v); \\
            if (lane == 0u) {{ \\
                const size_t dst = (size_t)(pvar) * INTER + col0; \\
                routed_h[dst]      = bfloat(float(silu_table[as_type<ushort>(bfloat(ga))]) * float(bfloat(ua))); \\
                routed_h[dst + 1u] = bfloat(float(silu_table[as_type<ushort>(bfloat(gb))]) * float(bfloat(ub))); \\
            }} \\
        }}
        {glu_writes}
        #undef WRITE_SP_GLU2
    }}
    """
        return header, source, col_tiles, shared_y, fast

    acc_decls = "\n        ".join(
        f"float r{c}a = 0.0f, r{c}b = 0.0f;" for c in range(chunk)
    )
    qdot_calls = "\n            ".join(
        f"{'' if c == 0 else f'if (cnt > {c}u) '}r_qdot_pair(x{c} + k, wa, sca, bia, r{c}a, wb, scb, bib, r{c}b);"
        for c in range(chunk)
    )
    qdot_safe_calls = "\n            ".join(
        f"{'' if c == 0 else f'if (cnt > {c}u) '}r_qdot_pair_safe(x{c} + k, remaining, wa, sca, bia, r{c}a, wb, scb, bib, r{c}b);"
        for c in range(chunk)
    )
    up_writes = "\n            ".join(
        f"{'' if c == 0 else f'if (cnt > {c}u) '}{{ float ua = simd_sum(r{c}a), ub = simd_sum(r{c}b); if (lane == 0u) {{ up_tg[sg][{c}][0] = bfloat(ua); up_tg[sg][{c}][1] = bfloat(ub); }} }}"
        for c in range(chunk)
    )
    glu_writes = "\n            ".join(
        f"{'' if c == 0 else f'if (cnt > {c}u) '}WRITE_GLU2({c}, p{c}, r{c}a, r{c}b);"
        for c in range(chunk)
    )

    if fast:
        k_loop = f"""
        for (uint k = 0u; k < HIDDEN; k += BLK) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            const float sca = float(*s_p), bia = float(*b_p);
            const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
            {qdot_calls}
            w_p += BLK * {b}u / 8u;
            s_p += BLK / GROUP_SIZE;
            b_p += BLK / GROUP_SIZE;
        }}"""
    else:
        k_loop = f"""
        int k = 0;
        for (; k < int(HIDDEN) - int(BLK); k += int(BLK)) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            const float sca = float(*s_p), bia = float(*b_p);
            const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
            {qdot_calls}
            w_p += BLK * {b}u / 8u;
            s_p += BLK / GROUP_SIZE;
            b_p += BLK / GROUP_SIZE;
        }}
        const int remaining = clamp(int(HIDDEN) - k - int(lane * VPT), 0, int(VPT));
        if (remaining > 0) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            const float sca = float(*s_p), bia = float(*b_p);
            const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
            {qdot_safe_calls}
        }}"""

    source = f"""
    const uint col_tile = threadgroup_position_in_grid.x;
    const uint group_idx = threadgroup_position_in_grid.y;
    const uint sg_full = simdgroup_index_in_threadgroup;
    const bool is_up = sg_full >= 2u;
    const uint sg = sg_full & 1u;
    const uint lane = thread_index_in_simdgroup;
    threadgroup bfloat up_tg[2][{up_tg_rows}][{up_tg_cols}];
    {shared_branch}

    if (group_idx >= num_unique[0]) return;
    const uint start = pair_offsets[group_idx];
    const uint end = pair_offsets[group_idx + 1u];
    if (start >= end) return;

    const uint col0 = col_tile * 4u + sg * 2u;
    const uint row_off = (is_up ? INTER : 0u) + col0;
    const uint expert = unique_experts[group_idx];

    const size_t exp_w = (size_t)expert * FUSED_OUT * WBYTES;
    const size_t exp_m = (size_t)expert * FUSED_OUT * GPROW;
    const device uchar* w_row0 = (const device uchar*)weights + exp_w + (size_t)row_off * WBYTES + lane * BPT;
    const device bfloat* s_row0 = scales + exp_m + (size_t)row_off * GPROW + lane / {scale_div}u;
    const device bfloat* b_row0 = biases + exp_m + (size_t)row_off * GPROW + lane / {scale_div}u;

    for (uint base = start; base < end; base += {chunk}u) {{
        const uint cnt = min({chunk}u, end - base);
        (void)cnt;
        {p_loads}
        {x_ptrs}

        const device uchar* w_p = w_row0;
        const device bfloat* s_p = s_row0;
        const device bfloat* b_p = b_row0;

        {acc_decls}
        {k_loop}

        if (is_up) {{
            {up_writes}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!is_up) {{
            #define WRITE_GLU2(idx, pvar, ra, rb) {{ \\
                float ga = simd_sum(ra), gb = simd_sum(rb); \\
                if (lane == 0u) {{ \\
                    const size_t dst = (size_t)(pvar) * INTER + col0; \\
                    routed_h[dst]      = bfloat(float(silu_table[as_type<ushort>(bfloat(ga))]) * float(up_tg[sg][idx][0])); \\
                    routed_h[dst + 1u] = bfloat(float(silu_table[as_type<ushort>(bfloat(gb))]) * float(up_tg[sg][idx][1])); \\
                }} \\
            }}
            {glu_writes}
            #undef WRITE_GLU2
        }}
        if (base + {chunk}u < end) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
    """
    return header, source, col_tiles, shared_y, fast


def grouped_routed_glu_standalone_metal(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    bits: int,
    group_size: int,
    *,
    has_shared: bool = False,
    shared_inter: int = 512,
    shared_bits: int = 8,
    shared_group: int = 64,
    single_pass_gu: bool = True,
    stream_hint: bool = True,
    dtype: Any = mx.bfloat16,
) -> str:
    """Emit a standalone compilable ``.metal`` unit for offline compiler verification."""

    dtype = check_stream_dtype(dtype, "moe_grouped_verify")
    hdr, body, _, _, _ = _grouped_routed_glu_sources(
        rows, hidden, inter, top_k, bits, group_size,
        has_shared, shared_inter, shared_bits, shared_group,
        single_pass_gu=single_pass_gu, stream_hint=stream_hint,
    )
    params = [
        "    const device bfloat* value [[buffer(0)]]",
        "    const device uint* weights [[buffer(1)]]",
        "    const device bfloat* scales [[buffer(2)]]",
        "    const device bfloat* biases [[buffer(3)]]",
        "    const device uint* unique_experts [[buffer(4)]]",
        "    const device uint* pair_offsets [[buffer(5)]]",
        "    const device uint* pair_indices [[buffer(6)]]",
        "    const device uint* num_unique [[buffer(7)]]",
        "    const device bfloat* silu_table [[buffer(8)]]",
    ]
    slot = 9
    if has_shared:
        params.extend(
            [
                f"    const device uint* shared_gu_w [[buffer({slot})]]",
                f"    const device bfloat* shared_gu_s [[buffer({slot + 1})]]",
                f"    const device bfloat* shared_gu_b [[buffer({slot + 2})]]",
            ]
        )
        slot += 3
    params.append(f"    device bfloat* routed_h [[buffer({slot})]]")
    slot += 1
    if has_shared:
        params.append(f"    device bfloat* shared_h [[buffer({slot})]]")
    params.extend(
        [
            "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
            "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
            "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
        ]
    )
    full = (
        f"{hdr}\n"
        "[[kernel, max_total_threads_per_threadgroup(128)]]\n"
        "void mtplx_moe_grouped_glu_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )
    return specialize(full, dtype)


@lru_cache(maxsize=128)
def _grouped_routed_glu_kernel(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    bits: int,
    group_size: int,
    has_shared: bool,
    shared_inter: int,
    shared_bits: int,
    shared_group: int,
    dtype: Any,
    single_pass_gu: bool = False,
    stream_hint: bool = False,
):
    """Coalesced routed gate/up + SwiGLU, optionally with appended shared expert TGs on a 2D grid."""

    m, h, ni, tk = int(rows), int(hidden), int(inter), int(top_k)
    b, gs = int(bits), int(group_size)
    si, sb, sg = int(shared_inter), int(shared_bits), int(shared_group)
    sp = bool(single_pass_gu) and (ni % 8 == 0)
    sh = bool(stream_hint)
    pairs = m * tk
    header, source, col_tiles, shared_y, fast = _grouped_routed_glu_sources(
        m, h, ni, tk, b, gs, has_shared, si, sb, sg,
        single_pass_gu=sp, stream_hint=sh,
    )
    tag = "fast" if fast else "plain"
    input_names = [
        "value", "weights", "scales", "biases",
        "unique_experts", "pair_offsets", "pair_indices", "num_unique",
        "silu_table",
    ]
    output_names = ["routed_h"]
    sh_tag = ""
    if has_shared:
        input_names.extend(["shared_gu_w", "shared_gu_s", "shared_gu_b"])
        output_names.append("shared_h")
        sh_tag = f"_sh_si{si}_sb{sb}g{sg}"
    sp_tag = "_sp" if sp else ""
    st_tag = "_st" if sh else ""
    kernel = mx.fast.metal_kernel(
        name=f"mtplx_moe_grouped_glu_{tag}_m{m}_h{h}_i{ni}_k{tk}_b{b}g{gs}{sh_tag}{sp_tag}{st_tag}" + kernel_suffix(dtype),
        input_names=input_names,
        output_names=output_names,
        header=specialize(header, dtype),
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )
    return kernel, (col_tiles * 128, pairs + shared_y, 1)


def grouped_routed_glu(
    value: mx.array,
    weights: mx.array,
    scales: mx.array,
    biases: mx.array,
    groups: ExpertGroups,
    *,
    top_k: int,
    bits: int = 4,
    group_size: int = 32,
    silu_tbl: Optional[mx.array] = None,
    use_one_expert_view: bool = True,
    single_pass_gu: Optional[bool] = None,
    stream_hint: Optional[bool] = None,
) -> mx.array:
    """Coalesced paired routed gate/up + exact SwiGLU, returning ``[M, K, I]``."""

    rows = int(value.shape[0])
    hidden = int(value.shape[1])
    inter = int(weights.shape[1]) // 2
    tk = int(top_k)
    dtype = value.dtype
    tbl = silu_table(dtype, compiled=True) if silu_tbl is None else silu_tbl
    w_in, s_in, b_in = _maybe_view1(weights, scales, biases, use_one_expert_view=use_one_expert_view)
    use_sp = _m27.single_pass_gu_enabled() if single_pass_gu is None else bool(single_pass_gu)
    use_st = _m27.stream_weight_hint_enabled() if stream_hint is None else bool(stream_hint)
    kernel, grid = _grouped_routed_glu_kernel(
        rows, hidden, inter, tk, int(bits), int(group_size), False, 0, 8, 64, dtype,
        use_sp, use_st,
    )
    (routed_h,) = kernel(
        inputs=[
            value, w_in, s_in, b_in,
            groups.unique_experts, groups.pair_offsets, groups.pair_indices, groups.num_unique,
            tbl,
        ],
        grid=grid,
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, tk, inter)],
        output_dtypes=[dtype],
    )
    return routed_h


def grouped_routed_glu_shared(
    value: mx.array,
    routed_gu: tuple[mx.array, mx.array, mx.array],
    groups: ExpertGroups,
    shared_gu: Optional[tuple[mx.array, mx.array, mx.array]],
    *,
    top_k: int,
    routed_bits: int = 4,
    routed_group: int = 32,
    shared_bits: int = 8,
    shared_group: int = 64,
    silu_tbl: Optional[mx.array] = None,
    use_one_expert_view: bool = True,
    single_pass_gu: Optional[bool] = None,
    stream_hint: Optional[bool] = None,
) -> tuple[mx.array, Optional[mx.array]]:
    """Coalesced routed gate/up + SwiGLU with appended shared-expert TGs in 1 launch."""

    rows = int(value.shape[0])
    hidden = int(value.shape[1])
    w, s, b = routed_gu
    inter = int(w.shape[1]) // 2
    tk = int(top_k)
    dtype = value.dtype
    tbl = silu_table(dtype, compiled=True) if silu_tbl is None else silu_tbl
    w_in, s_in, b_in = _maybe_view1(w, s, b, use_one_expert_view=use_one_expert_view)
    use_sp = _m27.single_pass_gu_enabled() if single_pass_gu is None else bool(single_pass_gu)
    use_st = _m27.stream_weight_hint_enabled() if stream_hint is None else bool(stream_hint)

    if shared_gu is None:
        rh = grouped_routed_glu(
            value, w_in, s_in, b_in, groups,
            top_k=tk, bits=routed_bits, group_size=routed_group, silu_tbl=tbl,
            use_one_expert_view=False,
            single_pass_gu=use_sp,
            stream_hint=use_st,
        )
        return rh, None

    si = int(shared_gu[0].shape[0]) // 2
    kernel, grid = _grouped_routed_glu_kernel(
        rows, hidden, inter, tk, int(routed_bits), int(routed_group),
        True, si, int(shared_bits), int(shared_group), dtype,
        use_sp, use_st,
    )
    routed_h, shared_h = kernel(
        inputs=[
            value, w_in, s_in, b_in,
            groups.unique_experts, groups.pair_offsets, groups.pair_indices, groups.num_unique,
            tbl, *shared_gu,
        ],
        grid=grid,
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, tk, inter), (rows, si)],
        output_dtypes=[dtype, dtype],
    )
    return routed_h, shared_h


# ---------------------------------------------------------------------------
# Kernel 3-Folded (M <= 3): Per-Row Softmax + Top-K + Routed GLU + Shared GLU
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def _folded_route_glu_shared_kernel(
    rows: int,
    hidden: int,
    inter: int,
    num_experts: int,
    top_k: int,
    norm_topk: bool,
    routed_bits: int,
    routed_group: int,
    has_shared: bool,
    shared_inter: int,
    shared_bits: int,
    shared_group: int,
    dtype: Any,
    single_pass_gu: bool = False,
    stream_hint: bool = False,
):
    """Single launch for narrow widths ``M <= 3``: per-row inline ``softmax + top-k``
    (zero CSR overhead) + split routed GLU + appended lightweight shared GLU.

    When ``single_pass_gu=True`` (default ON on non-NAX M1-M4 Macs), each of
    the 4 simdgroups evaluates 2 paired ``(gate, up)`` outputs via ``r_qdot_quad``
    -- sharing ``(xv, xsum)`` once across ``gate_proj`` and ``up_proj``, halving
    redundant inline softmax+top-K TGs (``ni // 8`` vs ``ni // 4``), and removing
    all per-slot ``threadgroup_barrier``s (100% Class-A bit-exact).
    """

    m, h, ni, e, tk = int(rows), int(hidden), int(inter), int(num_experts), int(top_k)
    rb, rg = int(routed_bits), int(routed_group)
    si, sb, sg = int(shared_inter), int(shared_bits), int(shared_group)
    sp = bool(single_pass_gu) and (ni % 8 == 0)
    sh = bool(stream_hint)
    assert can_fold_route(m, e)
    splits = 2 if (tk >= 4 and tk % 2 == 0) else 1
    slots_per_tg = tk // splits
    col_tiles = (ni // 8) if sp else (ni // 4)
    routed_y = m * splits
    row_threads = e // 4
    row_warps = row_threads // 32
    up_tg_rows = 4 if (has_shared and m >= 2) else 1

    fast = routed_uses_fast(h, 2 * ni, rb)
    vpt = (16 if fast else 8) if rb == 4 else (8 if fast else 4)
    blk = vpt * 32
    wbytes = h * rb // 8
    gprow = h // rg
    bpt = vpt * rb // 8
    scale_div = rg // vpt
    wtype = "uint2" if fast else "uint"

    header = f"""
    {_ROUTE_TAIL_HEADER}
    {_m27.stream_load_metal_header(sh)}
    constant constexpr uint ROWS = {m}u;
    constant constexpr uint EXPERTS = {e}u;
    constant constexpr uint ROW_WARPS = {row_warps}u;
    constant constexpr uint HIDDEN = {h}u;
    constant constexpr uint INTER = {ni}u;
    constant constexpr uint FUSED_OUT = {2 * ni}u;
    constant constexpr uint TOP_K = {tk}u;
    constant constexpr uint SPLITS = {splits}u;
    constant constexpr uint SLOTS_PER_TG = {slots_per_tg}u;
    constant constexpr uint GROUP_SIZE = {rg}u;
    constant constexpr uint VPT = {vpt}u;
    constant constexpr uint BLK = {blk}u;
    constant constexpr uint WBYTES = {wbytes}u;
    constant constexpr uint GPROW = {gprow}u;
    constant constexpr uint BPT = {bpt}u;
    {_stream_qmv_helpers(rb, fast, prefix="r_")}
    """
    if has_shared and m == 1:
        s_fast = routed_uses_fast(h, 2 * si, sb)
        header += _stream_qmv_helpers(sb, s_fast, prefix="s_")

    shared_branch = ""
    shared_y = 0
    if has_shared:
        s_code, shared_tgs = _shared_glu_tg_snippet(
            m, h, si, sb, sg, f"(y_id - {routed_y}u) * {col_tiles}u + col_tile"
        )
        shared_y = (shared_tgs + col_tiles - 1) // col_tiles
        shared_branch = f"""
    if (y_id >= {routed_y}u) {{
        {s_code}
    }}"""

    renorm_code = """
        bfloat total = bfloat(0.0f);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < TOP_K; ++j) total = kept[j] + total;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < TOP_K; ++j) {
            expert_ids[row * TOP_K + j] = winners[j];
            route_scores[row * TOP_K + j] = kept[j] / total;
        }
    """ if norm_topk else """
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < TOP_K; ++j) {
            expert_ids[row * TOP_K + j] = winners[j];
            route_scores[row * TOP_K + j] = kept[j];
        }
    """

    shared_factor_write = (
        "shared_factor[row] = gate_table[as_type<ushort>(shared_logits[row])];"
        if has_shared
        else ""
    )

    if sp:
        if fast:
            sp_k_loop = f"""
        for (uint k = 0u; k < HIDDEN; k += BLK) {{
            const {wtype} wg0 = mtplx_stream_load((const device {wtype}*)gw_p);
            const {wtype} wg1 = mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES));
            const {wtype} wu0 = mtplx_stream_load((const device {wtype}*)uw_p);
            const {wtype} wu1 = mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES));
            r_qdot_quad(x_p + k, wg0, float(*gs_p), float(*gb_p), ga, wg1, float(gs_p[GPROW]), float(gb_p[GPROW]), gb, wu0, float(*us_p), float(*ub_p), ua, wu1, float(us_p[GPROW]), float(ub_p[GPROW]), ub);
            gw_p += BLK * {rb}u / 8u; uw_p += BLK * {rb}u / 8u;
            gs_p += BLK / GROUP_SIZE; gb_p += BLK / GROUP_SIZE;
            us_p += BLK / GROUP_SIZE; ub_p += BLK / GROUP_SIZE;
        }}"""
        else:
            sp_k_loop = f"""
        int k = 0;
        for (; k < int(HIDDEN) - int(BLK); k += int(BLK)) {{
            const {wtype} wg0 = mtplx_stream_load((const device {wtype}*)gw_p);
            const {wtype} wg1 = mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES));
            const {wtype} wu0 = mtplx_stream_load((const device {wtype}*)uw_p);
            const {wtype} wu1 = mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES));
            r_qdot_quad(x_p + k, wg0, float(*gs_p), float(*gb_p), ga, wg1, float(gs_p[GPROW]), float(gb_p[GPROW]), gb, wu0, float(*us_p), float(*ub_p), ua, wu1, float(us_p[GPROW]), float(ub_p[GPROW]), ub);
            gw_p += BLK * {rb}u / 8u; uw_p += BLK * {rb}u / 8u;
            gs_p += BLK / GROUP_SIZE; gb_p += BLK / GROUP_SIZE;
            us_p += BLK / GROUP_SIZE; ub_p += BLK / GROUP_SIZE;
        }}
        const int remaining = clamp(int(HIDDEN) - k - int(lane * VPT), 0, int(VPT));
        if (remaining > 0) {{
            const {wtype} wg0 = mtplx_stream_load((const device {wtype}*)gw_p);
            const {wtype} wg1 = mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES));
            const {wtype} wu0 = mtplx_stream_load((const device {wtype}*)uw_p);
            const {wtype} wu1 = mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES));
            r_qdot_quad_safe(x_p + k, remaining, wg0, float(*gs_p), float(*gb_p), ga, wg1, float(gs_p[GPROW]), float(gb_p[GPROW]), gb, wu0, float(*us_p), float(*ub_p), ua, wu1, float(us_p[GPROW]), float(ub_p[GPROW]), ub);
        }}"""
        routed_slot_loop = f"""
    const uint col0 = col_tile * 8u + sg_full * 2u;
    const device bfloat* x_p = value + (size_t)row * HIDDEN + lane * VPT;
    const uint slot_begin = split * SLOTS_PER_TG;
    for (uint s = 0u; s < SLOTS_PER_TG; ++s) {{
        const uint slot = slot_begin + s;
        const uint expert = winners[slot];
        const size_t exp_w = (size_t)expert * FUSED_OUT * WBYTES;
        const size_t exp_m = (size_t)expert * FUSED_OUT * GPROW;
        const device uchar* gw_p = (const device uchar*)weights + exp_w + (size_t)col0 * WBYTES + lane * BPT;
        const device uchar* uw_p = (const device uchar*)weights + exp_w + (size_t)(INTER + col0) * WBYTES + lane * BPT;
        const device bfloat* gs_p = scales + exp_m + (size_t)col0 * GPROW + lane / {scale_div}u;
        const device bfloat* gb_p = biases + exp_m + (size_t)col0 * GPROW + lane / {scale_div}u;
        const device bfloat* us_p = scales + exp_m + (size_t)(INTER + col0) * GPROW + lane / {scale_div}u;
        const device bfloat* ub_p = biases + exp_m + (size_t)(INTER + col0) * GPROW + lane / {scale_div}u;
        float ga = 0.0f, gb = 0.0f, ua = 0.0f, ub = 0.0f;
        {sp_k_loop}
        ga = simd_sum(ga); gb = simd_sum(gb); ua = simd_sum(ua); ub = simd_sum(ub);
        if (lane == 0u) {{
            const size_t dst = (size_t)(row * TOP_K + slot) * INTER + col0;
            routed_h[dst]      = bfloat(float(silu_table[as_type<ushort>(bfloat(ga))]) * float(bfloat(ua)));
            routed_h[dst + 1u] = bfloat(float(silu_table[as_type<ushort>(bfloat(gb))]) * float(bfloat(ub)));
        }}
    }}"""
    else:
        if fast:
            k_loop = f"""
        for (uint k = 0u; k < HIDDEN; k += BLK) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            r_qdot_pair(x_p + k, wa, float(*s_p), float(*b_p), ra, wb, float(s_p[GPROW]), float(b_p[GPROW]), rb);
            w_p += BLK * {rb}u / 8u;
            s_p += BLK / GROUP_SIZE;
            b_p += BLK / GROUP_SIZE;
        }}"""
        else:
            k_loop = f"""
        int k = 0;
        for (; k < int(HIDDEN) - int(BLK); k += int(BLK)) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            r_qdot_pair(x_p + k, wa, float(*s_p), float(*b_p), ra, wb, float(s_p[GPROW]), float(b_p[GPROW]), rb);
            w_p += BLK * {rb}u / 8u;
            s_p += BLK / GROUP_SIZE;
            b_p += BLK / GROUP_SIZE;
        }}
        const int remaining = clamp(int(HIDDEN) - k - int(lane * VPT), 0, int(VPT));
        if (remaining > 0) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            r_qdot_pair_safe(x_p + k, remaining, wa, float(*s_p), float(*b_p), ra, wb, float(s_p[GPROW]), float(b_p[GPROW]), rb);
        }}"""
        routed_slot_loop = f"""
    const uint col0 = col_tile * 4u + sg * 2u;
    const uint row_off = (is_up ? INTER : 0u) + col0;
    const device bfloat* x_p = value + (size_t)row * HIDDEN + lane * VPT;

    const uint slot_begin = split * SLOTS_PER_TG;
    for (uint s = 0u; s < SLOTS_PER_TG; ++s) {{
        const uint slot = slot_begin + s;
        const uint expert = winners[slot];
        const size_t exp_w = (size_t)expert * FUSED_OUT * WBYTES;
        const size_t exp_m = (size_t)expert * FUSED_OUT * GPROW;
        const device uchar* w_p = (const device uchar*)weights + exp_w + (size_t)row_off * WBYTES + lane * BPT;
        const device bfloat* s_p = scales + exp_m + (size_t)row_off * GPROW + lane / {scale_div}u;
        const device bfloat* b_p = biases + exp_m + (size_t)row_off * GPROW + lane / {scale_div}u;
        float ra = 0.0f, rb = 0.0f;
        {k_loop}
        if (is_up) {{
            float ua = simd_sum(ra), ub = simd_sum(rb);
            if (lane == 0u) {{ up_tg[sg][0][0] = bfloat(ua); up_tg[sg][0][1] = bfloat(ub); }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!is_up) {{
            float ga = simd_sum(ra), gb = simd_sum(rb);
            if (lane == 0u) {{
                const size_t dst = (size_t)(row * TOP_K + slot) * INTER + col0;
                routed_h[dst]      = bfloat(float(silu_table[as_type<ushort>(bfloat(ga))]) * float(up_tg[sg][0][0]));
                routed_h[dst + 1u] = bfloat(float(silu_table[as_type<ushort>(bfloat(gb))]) * float(up_tg[sg][0][1]));
            }}
        }}
        if (s + 1u < SLOTS_PER_TG) threadgroup_barrier(mem_flags::mem_threadgroup);
    }}"""

    source = f"""
    const uint col_tile = threadgroup_position_in_grid.x;
    const uint y_id = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg_full = simdgroup_index_in_threadgroup;
    const bool is_up = sg_full >= 2u;
    const uint sg = sg_full & 1u;
    const uint lane = thread_index_in_simdgroup;
    threadgroup bfloat up_tg[2][{up_tg_rows}][2];
    {shared_branch}

    const uint row = y_id / SPLITS;
    const uint split = y_id % SPLITS;

    // Per-row exact softmax + stable top-K (zero CSR, 15-30x less routing ALU)
    threadgroup float local_max[32];
    threadgroup float local_norm[32];
    threadgroup uint row_partial[ROW_WARPS];
    threadgroup uint winners[TOP_K];
    threadgroup bfloat kept[TOP_K];

    const bool rt_active = sg_full < ROW_WARPS;
    float ld[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    if (rt_active) {{
        const device bfloat* in = logits + (size_t)row * EXPERTS + tid * 4u;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) ld[i] = float(in[i]);
    }}
    if (sg_full == 0u) {{
        local_max[lane] = -metal::numeric_limits<float>::infinity();
        local_norm[lane] = 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (rt_active) {{
        float maxval = -metal::numeric_limits<float>::max();
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) maxval = (maxval < ld[i]) ? ld[i] : maxval;
        maxval = simd_max(maxval);
        if (lane == 0u) local_max[sg_full] = maxval;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_full == 0u) {{
        float maxval = simd_max(local_max[lane]);
        if (lane == 0u) local_max[0] = maxval;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (rt_active) {{
        const float maxval = local_max[0];
        float normalizer = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {{
            const float ev = fast::exp(ld[i] - maxval);
            ld[i] = ev;
            normalizer += ev;
        }}
        normalizer = simd_sum(normalizer);
        if (lane == 0u) local_norm[sg_full] = normalizer;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_full == 0u) {{
        float normalizer = simd_sum(local_norm[lane]);
        if (lane == 0u) local_norm[0] = normalizer;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint candidates[4] = {{0u, 0u, 0u, 0u}};
    if (rt_active) {{
        const float inv_norm = 1.0f / local_norm[0];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {{
            const bfloat g = bfloat(ld[i] * inv_norm);
            candidates[i] = route_sort_key(g, tid * 4u + i);
        }}
    }}
    for (uint s = 0u; s < TOP_K; ++s) {{
        if (rt_active) {{
            uint best = max(max(candidates[0], candidates[1]), max(candidates[2], candidates[3]));
            best = simd_max(best);
            if (lane == 0u) row_partial[sg_full] = best;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rt_active) {{
            uint winner = row_partial[0];
            for (uint w = 1u; w < ROW_WARPS; ++w) winner = max(winner, row_partial[w]);
            if (tid == 0u) {{
                const uint slot = TOP_K - 1u - s;
                winners[slot] = winner & 0xFFFFu;
                kept[slot] = decode_sort_key(winner);
            }}
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {{
                if (candidates[i] == winner) candidates[i] = 0u;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (col_tile == 0u && split == 0u && tid == 0u) {{
        {renorm_code}
        {shared_factor_write}
    }}

    {routed_slot_loop}
    """
    input_names = ["value", "logits", "weights", "scales", "biases", "silu_table"]
    output_names = ["routed_h", "expert_ids", "route_scores"]
    if has_shared:
        input_names.extend(["shared_logits", "shared_gu_w", "shared_gu_s", "shared_gu_b", "gate_table"])
        output_names.extend(["shared_h", "shared_factor"])
    tag = "fast" if fast else "plain"
    sh_tag = f"_sh_si{si}_sb{sb}g{sg}" if has_shared else "_nosh"
    sp_tag = "_sp" if sp else ""
    st_tag = "_st" if sh else ""
    kernel = mx.fast.metal_kernel(
        name=f"mtplx_moe_folded_rglu_{tag}_m{m}_h{h}_i{ni}_e{e}_k{tk}_n{int(norm_topk)}_b{rb}g{rg}{sh_tag}{sp_tag}{st_tag}" + kernel_suffix(dtype),
        input_names=input_names,
        output_names=output_names,
        header=specialize(header, dtype),
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )
    return kernel, (col_tiles * 128, routed_y + shared_y, 1)


def folded_route_glu_shared(
    value: mx.array,
    logits: mx.array,
    routed_gu: tuple[mx.array, mx.array, mx.array],
    shared_logits: Optional[mx.array],
    shared_gu: Optional[tuple[mx.array, mx.array, mx.array]],
    silu_tbl: mx.array,
    gate_tbl: Optional[mx.array],
    *,
    top_k: int,
    norm_topk_prob: bool = True,
    routed_bits: int = 4,
    routed_group: int = 32,
    shared_bits: int = 8,
    shared_group: int = 64,
    use_one_expert_view: bool = True,
) -> tuple[mx.array, mx.array, mx.array, Optional[mx.array], Optional[mx.array]]:
    """Single-launch per-row folded ``softmax + top-k`` + routed GLU + shared GLU for ``M <= 3``."""

    rows, hidden = int(value.shape[0]), int(value.shape[1])
    num_experts = int(logits.shape[1])
    w, s, b = routed_gu
    inter = int(w.shape[1]) // 2
    tk = int(top_k)
    dtype = value.dtype
    has_shared = shared_gu is not None and shared_logits is not None and gate_tbl is not None
    si = int(shared_gu[0].shape[0]) // 2 if has_shared else 0
    w_in, s_in, b_in = _maybe_view1(w, s, b, use_one_expert_view=use_one_expert_view)

    kernel, grid = _folded_route_glu_shared_kernel(
        rows, hidden, inter, num_experts, tk, bool(norm_topk_prob),
        int(routed_bits), int(routed_group),
        has_shared, si, int(shared_bits), int(shared_group),
        dtype,
        _m27.single_pass_gu_enabled(),
        _m27.stream_weight_hint_enabled(),
    )
    inputs: list[mx.array] = [value, logits, w_in, s_in, b_in, silu_tbl]
    out_shapes: list[tuple[int, ...]] = [(rows, tk, inter), (rows, tk), (rows, tk)]
    out_dtypes: list[Any] = [dtype, mx.uint32, dtype]
    if has_shared:
        inputs.extend([shared_logits, *shared_gu, gate_tbl])
        out_shapes.extend([(rows, si), (rows,)])
        out_dtypes.extend([dtype, dtype])

    outs = kernel(
        inputs=inputs,
        grid=grid,
        threadgroup=(128, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    routed_h, expert_ids, route_scores = outs[0], outs[1], outs[2]
    if has_shared:
        return routed_h, expert_ids, route_scores, outs[3], outs[4]
    return routed_h, expert_ids, route_scores, None, None


# ---------------------------------------------------------------------------
# Kernel 4a (Single-Launch Fused Down + Shared Down + Combine + Residual)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def _fused_routed_down_shared_kernel(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    routed_bits: int,
    routed_group: int,
    has_shared: bool,
    shared_inter: int,
    shared_bits: int,
    shared_group: int,
    hc_count: int,
    has_residual: bool,
    use_gate_table: bool,
    dtype: Any,
    stream_hint: bool = False,
):
    """Single-launch fused routed down + parallel shared down SG + exact combine + residual.

    Supports ALL packings (``Q4/g64``, ``Q4/g32``, ``Q8/g64``, ``Q8/g32``),
    both ``fast`` and ``plain`` routed/shared down, ``M = 1`` (exact
    ``qmv_fast``/``qmv`` for shared down) and ``M = 2..16`` (exact zero-array
    ``qmv_wide`` for shared down), ``bfloat16`` and ``float16``, with or
    without hyper-connection residual, and with or without shared expert.
    """

    m, h, ni, tk = int(rows), int(hidden), int(inter), int(top_k)
    rb, rg = int(routed_bits), int(routed_group)
    si, sb, sg = int(shared_inter), int(shared_bits), int(shared_group)
    hc = int(hc_count)

    fast = routed_uses_fast(ni, h, rb)
    vpt = (16 if fast else 8) if rb == 4 else (8 if fast else 4)
    blk = vpt * 32
    wbytes = ni * rb // 8
    gprow = ni // rg
    bpt = vpt * rb // 8
    scale_div = rg // vpt
    wtype = "uint2" if fast else "uint"

    routed_sgs = 5 if tk == 10 else min(tk, 4)
    total_sgs = routed_sgs + (1 if has_shared else 0)
    threads = total_sgs * 32

    use_q4_load = (rb == 4 and fast)
    header = f"""
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;
    {_m27.stream_load_metal_header(bool(stream_hint))}
    constant constexpr uint ROWS = {m}u;
    constant constexpr uint HIDDEN = {h}u;
    constant constexpr uint INTER = {ni}u;
    constant constexpr uint TOP_K = {tk}u;
    constant constexpr uint GROUP_SIZE = {rg}u;
    constant constexpr uint VPT = {vpt}u;
    constant constexpr uint BLK = {blk}u;
    constant constexpr uint WBYTES = {wbytes}u;
    constant constexpr uint GPROW = {gprow}u;
    constant constexpr uint BPT = {bpt}u;
    constant constexpr uint ROUTED_SGS = {routed_sgs}u;
    """
    if use_q4_load:
        header += _q4_fast_single_row_helpers(prefix="r_")
    else:
        header += _stream_qmv_helpers(rb, fast, prefix="r_")

    if has_shared and m == 1:
        s_fast = routed_uses_fast(si, h, sb)
        header += _stream_qmv_helpers(sb, s_fast, prefix="s_")

    if use_q4_load:
        routed_body = f"""
            float res[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
            for (uint k = 0u; k < INTER; k += 512u) {{
                float xt[16];
                float sum = r_load_q4_16(x_p + k, xt);
                #pragma clang loop unroll(full)
                for (uint out = 0u; out < 4u; ++out) {{
                    res[out] += r_qdot_q4_16(w_p + out * WBYTES, xt, float(s_p[out * GPROW]), float(b_p[out * GPROW]), sum);
                }}
                w_p += 256u;
                s_p += 512u / GROUP_SIZE;
                b_p += 512u / GROUP_SIZE;
            }}
            #pragma clang loop unroll(full)
            for (uint out = 0u; out < 4u; ++out) res[out] = simd_sum(res[out]);
            if (lane == 0u) {{
                #pragma clang loop unroll(full)
                for (uint out = 0u; out < 4u; ++out) dots[slot][out] = bfloat(res[out]);
            }}"""
    elif fast:
        routed_body = f"""
            float ra = 0.0f, rb = 0.0f, rc = 0.0f, rd = 0.0f;
            for (uint k = 0u; k < INTER; k += BLK) {{
                const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
                const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
                const {wtype} wc = mtplx_stream_load((const device {wtype}*)(w_p + 2u * WBYTES));
                const {wtype} wd = mtplx_stream_load((const device {wtype}*)(w_p + 3u * WBYTES));
                const float sca = float(*s_p), bia = float(*b_p);
                const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
                const float scc = float(s_p[2u * GPROW]), bic = float(b_p[2u * GPROW]);
                const float scd = float(s_p[3u * GPROW]), bid = float(b_p[3u * GPROW]);
                r_qdot_quad(x_p + k, wa, sca, bia, ra, wb, scb, bib, rb, wc, scc, bic, rc, wd, scd, bid, rd);
                w_p += BLK * {rb}u / 8u;
                s_p += BLK / GROUP_SIZE;
                b_p += BLK / GROUP_SIZE;
            }}
            float da = simd_sum(ra), db = simd_sum(rb), dc = simd_sum(rc), dd = simd_sum(rd);
            if (lane == 0u) {{
                dots[slot][0] = bfloat(da); dots[slot][1] = bfloat(db);
                dots[slot][2] = bfloat(dc); dots[slot][3] = bfloat(dd);
            }}"""
    else:
        routed_body = f"""
            float ra = 0.0f, rb = 0.0f, rc = 0.0f, rd = 0.0f;
            int k = 0;
            for (; k < int(INTER) - int(BLK); k += int(BLK)) {{
                const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
                const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
                const {wtype} wc = mtplx_stream_load((const device {wtype}*)(w_p + 2u * WBYTES));
                const {wtype} wd = mtplx_stream_load((const device {wtype}*)(w_p + 3u * WBYTES));
                const float sca = float(*s_p), bia = float(*b_p);
                const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
                const float scc = float(s_p[2u * GPROW]), bic = float(b_p[2u * GPROW]);
                const float scd = float(s_p[3u * GPROW]), bid = float(b_p[3u * GPROW]);
                r_qdot_quad(x_p + k, wa, sca, bia, ra, wb, scb, bib, rb, wc, scc, bic, rc, wd, scd, bid, rd);
                w_p += BLK * {rb}u / 8u;
                s_p += BLK / GROUP_SIZE;
                b_p += BLK / GROUP_SIZE;
            }}
            const int remaining = clamp(int(INTER) - k - int(lane * VPT), 0, int(VPT));
            if (remaining > 0) {{
                const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
                const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
                const {wtype} wc = mtplx_stream_load((const device {wtype}*)(w_p + 2u * WBYTES));
                const {wtype} wd = mtplx_stream_load((const device {wtype}*)(w_p + 3u * WBYTES));
                const float sca = float(*s_p), bia = float(*b_p);
                const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
                const float scc = float(s_p[2u * GPROW]), bic = float(b_p[2u * GPROW]);
                const float scd = float(s_p[3u * GPROW]), bid = float(b_p[3u * GPROW]);
                r_qdot_quad_safe(x_p + k, remaining, wa, sca, bia, ra, wb, scb, bib, rb, wc, scc, bic, rc, wd, scd, bid, rd);
            }}
            float da = simd_sum(ra), db = simd_sum(rb), dc = simd_sum(rc), dd = simd_sum(rd);
            if (lane == 0u) {{
                dots[slot][0] = bfloat(da); dots[slot][1] = bfloat(db);
                dots[slot][2] = bfloat(dc); dots[slot][3] = bfloat(dd);
            }}"""

    shared_decl = "threadgroup bfloat sh_dots[4];" if has_shared else ""
    shared_sg_code = ""
    if has_shared:
        if m == 1:
            s_fast = routed_uses_fast(si, h, sb)
            s_vpt = (16 if s_fast else 8) if sb == 4 else (8 if s_fast else 4)
            s_blk = s_vpt * 32
            s_wbytes = si * sb // 8
            s_gprow = si // sg
            s_bpt = s_vpt * sb // 8
            s_sdiv = sg // s_vpt
            s_wtype = "uint2" if s_fast else "uint"
            if s_fast:
                s_kloop = f"""
            for (uint k = 0u; k < {si}u; k += {s_blk}u) {{
                const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
                const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
                const {s_wtype} wc = *(const device {s_wtype}*)(sw_p + 2u * {s_wbytes}u);
                const {s_wtype} wd = *(const device {s_wtype}*)(sw_p + 3u * {s_wbytes}u);
                s_qdot_quad(sx_p + k, wa, float(*ss_p), float(*sb_p), sa, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sbb, wc, float(ss_p[2u * {s_gprow}u]), float(sb_p[2u * {s_gprow}u]), sc, wd, float(ss_p[3u * {s_gprow}u]), float(sb_p[3u * {s_gprow}u]), sd);
                sw_p += {s_blk * sb // 8}u;
                ss_p += {s_blk // sg}u;
                sb_p += {s_blk // sg}u;
            }}"""
            else:
                s_kloop = f"""
            int k = 0;
            for (; k < {si - s_blk}; k += {s_blk}) {{
                const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
                const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
                const {s_wtype} wc = *(const device {s_wtype}*)(sw_p + 2u * {s_wbytes}u);
                const {s_wtype} wd = *(const device {s_wtype}*)(sw_p + 3u * {s_wbytes}u);
                s_qdot_quad(sx_p + k, wa, float(*ss_p), float(*sb_p), sa, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sbb, wc, float(ss_p[2u * {s_gprow}u]), float(sb_p[2u * {s_gprow}u]), sc, wd, float(ss_p[3u * {s_gprow}u]), float(sb_p[3u * {s_gprow}u]), sd);
                sw_p += {s_blk * sb // 8}u;
                ss_p += {s_blk // sg}u;
                sb_p += {s_blk // sg}u;
            }}
            const int s_rem = clamp({si} - k - int(lane * {s_vpt}u), 0, {s_vpt});
            if (s_rem > 0) {{
                const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
                const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
                const {s_wtype} wc = *(const device {s_wtype}*)(sw_p + 2u * {s_wbytes}u);
                const {s_wtype} wd = *(const device {s_wtype}*)(sw_p + 3u * {s_wbytes}u);
                s_qdot_quad_safe(sx_p + k, s_rem, wa, float(*ss_p), float(*sb_p), sa, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sbb, wc, float(ss_p[2u * {s_gprow}u]), float(sb_p[2u * {s_gprow}u]), sc, wd, float(ss_p[3u * {s_gprow}u]), float(sb_p[3u * {s_gprow}u]), sd);
            }}"""
            shared_sg_code = f"""
    }} else {{
        const device bfloat* sx_p = shared_h + lane * {s_vpt}u;
        const device uchar* sw_p = (const device uchar*)shared_w + (size_t)col0 * {s_wbytes}u + lane * {s_bpt}u;
        const device bfloat* ss_p = shared_s + (size_t)col0 * {s_gprow}u + lane / {s_sdiv}u;
        const device bfloat* sb_p = shared_b + (size_t)col0 * {s_gprow}u + lane / {s_sdiv}u;
        float sa = 0.0f, sbb = 0.0f, sc = 0.0f, sd = 0.0f;
        {s_kloop}
        sa = simd_sum(sa); sbb = simd_sum(sbb); sc = simd_sum(sc); sd = simd_sum(sd);
        if (lane == 0u) {{
            sh_dots[0] = bfloat(sa); sh_dots[1] = bfloat(sbb);
            sh_dots[2] = bfloat(sc); sh_dots[3] = bfloat(sd);
        }}"""
        else:
            dng = si // sg
            sub_cnt = sg // 8
            sw_stride = si * sb // 8
            sh_load = _qmv_wide_load_word(sb, "wrow", "k0", "sww")
            sh_dot = _qmv_wide_dot8_from_word(sb, "sww", "sc", "bi", "xc", "sh_res")
            shared_sg_code = f"""
    }} else {{
        const uint d_out = lane / 8u;
        const uint k_lane = lane % 8u;
        const uint col_sh = col0 + d_out;
        const device uchar* wrow = (const device uchar*)shared_w + (size_t)col_sh * {sw_stride}u;
        const device bfloat* srow = shared_s + (size_t)col_sh * {dng}u;
        const device bfloat* brow = shared_b + (size_t)col_sh * {dng}u;
        const device bfloat* x_sh = shared_h + (size_t)row * {si}u;
        float sh_res = 0.0f;
        for (uint g = k_lane; g < {dng}u; g += 8u) {{
            const float sc = float(srow[g]);
            const float bi = float(brow[g]);
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < {sub_cnt}u; ++sub) {{
                const uint k0 = g * {sg}u + sub * 8u;
                const device bfloat* xc = x_sh + k0;
                {sh_load}
                {sh_dot}
            }}
        }}
        sh_res += simd_shuffle_down(sh_res, 4);
        sh_res += simd_shuffle_down(sh_res, 2);
        sh_res += simd_shuffle_down(sh_res, 1);
        if (k_lane == 0u) sh_dots[d_out] = bfloat(sh_res);"""

    if has_shared:
        factor_expr = (
            "gate_table[as_type<ushort>(shared_factor[row])]"
            if use_gate_table
            else "shared_factor[row]"
        )
        combine_shared_code = f"""
        const bfloat gate_val = {factor_expr};
        const bfloat gated_shared = bfloat(float(gate_val) * float(sh_dots[out]));
        const bfloat block_out = bfloat(float(routed_value) + float(gated_shared));"""
    else:
        combine_shared_code = """
        const bfloat block_out = routed_value;"""

    if has_residual:
        write_code = f"""
        for (uint stream = 0u; stream < {hc}u; ++stream) {{
            const size_t h_idx = ((size_t)row * {hc}u + stream) * HIDDEN + col;
            const bfloat prod = bfloat(float(block_out) * float(inject[row * {hc}u + stream]));
            output[h_idx] = bfloat(float(hyper[h_idx]) + float(prod));
        }}"""
    else:
        write_code = """
        output[(size_t)row * HIDDEN + col] = block_out;"""

    source = f"""
    const uint col0 = threadgroup_position_in_grid.x * 4u;
    const uint row = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup bfloat dots[TOP_K][4];
    {shared_decl}

    if (sg < ROUTED_SGS) {{
        for (uint slot = sg; slot < TOP_K; slot += ROUTED_SGS) {{
            const uint pair = row * TOP_K + slot;
            const uint expert = expert_ids[pair];
            const device bfloat* x_p = routed_h + (size_t)pair * INTER + lane * VPT;
            const size_t row_base = (size_t)expert * HIDDEN + col0;
            const device uchar* w_p = (const device uchar*)weights + row_base * WBYTES + lane * BPT;
            const device bfloat* s_p = scales + row_base * GPROW + lane / {scale_div}u;
            const device bfloat* b_p = biases + row_base * GPROW + lane / {scale_div}u;
            {routed_body}
        }}
    {shared_sg_code}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out = sg * 32u + lane;
    if (out < 4u) {{
        bfloat routed_value = bfloat(0.0f);
        for (uint first = 0u; first < min(TOP_K, 8u); ++first) {{
            bfloat part = bfloat(0.0f);
            for (uint slot = first; slot < TOP_K; slot += 8u) {{
                const bfloat prod = bfloat(float(dots[slot][out]) * float(route_scores[row * TOP_K + slot]));
                part = bfloat(float(prod) + float(part));
            }}
            routed_value = (first == 0u) ? part : bfloat(float(part) + float(routed_value));
        }}
        {combine_shared_code}
        const uint col = col0 + out;
        {write_code}
    }}
    """
    input_names = ["routed_h", "weights", "scales", "biases", "expert_ids", "route_scores"]
    if has_shared:
        input_names.extend(["shared_h", "shared_w", "shared_s", "shared_b", "shared_factor"])
        if use_gate_table:
            input_names.append("gate_table")
    if has_residual:
        input_names.extend(["hyper", "inject"])
    tag = f"res{hc}" if has_residual else "blk"
    sh_tag = f"_si{si}_sb{sb}g{sg}{'_gt' if use_gate_table else ''}" if has_shared else "_nosh"
    m_tag = "m1" if m == 1 else "mw"
    st_tag = "_st" if bool(stream_hint) else ""
    kernel = mx.fast.metal_kernel(
        name=f"mtplx_moe_fused_down_{tag}_{m_tag}_h{h}_i{ni}_k{tk}_b{rb}g{rg}{sh_tag}{st_tag}" + kernel_suffix(dtype),
        input_names=input_names,
        output_names=["output"],
        header=specialize(header, dtype),
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )
    return kernel, threads


def fused_routed_down_shared(
    routed_h: mx.array,
    routed_down: tuple[mx.array, mx.array, mx.array],
    expert_ids: mx.array,
    route_scores: mx.array,
    shared_h: Optional[mx.array] = None,
    shared_down: Optional[tuple[mx.array, mx.array, mx.array]] = None,
    shared_factor: Optional[mx.array] = None,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
    *,
    routed_bits: int = 4,
    routed_group: int = 32,
    shared_bits: int = 8,
    shared_group: int = 64,
    gate_tbl: Optional[mx.array] = None,
    use_one_expert_view: bool = True,
) -> mx.array:
    """Single-launch fused routed down + shared down + combine + optional hyper residual."""

    rows, top_k, inter = int(routed_h.shape[0]), int(routed_h.shape[1]), int(routed_h.shape[2])
    w, s, b = routed_down
    hidden = int(w.shape[1])
    dtype = routed_h.dtype
    has_shared = shared_h is not None and shared_down is not None and shared_factor is not None
    shared_inter = int(shared_h.shape[-1]) if has_shared else 0
    has_residual = hyper is not None and inject is not None
    hc_count = int(inject.shape[-1]) if has_residual else 1
    use_gate_table = has_shared and gate_tbl is not None
    w_in, s_in, b_in = _maybe_view1(w, s, b, use_one_expert_view=use_one_expert_view)

    kernel, threads = _fused_routed_down_shared_kernel(
        rows, hidden, inter, top_k,
        int(routed_bits), int(routed_group),
        has_shared, shared_inter, int(shared_bits), int(shared_group),
        hc_count, has_residual, use_gate_table, dtype,
        _m27.stream_weight_hint_enabled(),
    )
    inputs: list[mx.array] = [routed_h, w_in, s_in, b_in, expert_ids, route_scores]
    if has_shared:
        inputs.extend([shared_h, *shared_down, shared_factor])
        if use_gate_table:
            inputs.append(gate_tbl)
    if has_residual:
        inputs.extend([hyper, inject])
        out_shape = (rows, hc_count * hidden)
    else:
        out_shape = (rows, hidden)

    (output,) = kernel(
        inputs=inputs,
        grid=((hidden // 4) * threads, rows, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[dtype],
    )
    return output.reshape(*hyper.shape) if has_residual else output


# ---------------------------------------------------------------------------
# Kernel 4b: Coalesced Routed Down Projection (for wide copy windows M >= 11)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _grouped_routed_down_kernel(
    hidden: int,
    inter: int,
    bits: int,
    group_size: int,
    dtype: Any,
    stream_hint: bool = False,
):
    """2 SGs (64 threads, 8 outputs/TG, 4 outputs/SG) coalesced routed down."""

    h, ni = int(hidden), int(inter)
    b, gs = int(bits), int(group_size)
    fast = routed_uses_fast(ni, h, b)
    vpt = (16 if fast else 8) if b == 4 else (8 if fast else 4)
    blk = vpt * 32
    wbytes = ni * b // 8
    gprow = ni // gs
    bpt = vpt * b // 8
    scale_div = gs // vpt
    wtype = "uint2" if fast else "uint"

    header = f"""
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;
    {_m27.stream_load_metal_header(bool(stream_hint))}
    constant constexpr uint HIDDEN = {h}u;
    constant constexpr uint INTER = {ni}u;
    constant constexpr uint GROUP_SIZE = {gs}u;
    constant constexpr uint VPT = {vpt}u;
    constant constexpr uint BLK = {blk}u;
    constant constexpr uint WBYTES = {wbytes}u;
    constant constexpr uint GPROW = {gprow}u;
    constant constexpr uint BPT = {bpt}u;
    {_stream_qmv_helpers(b, fast)}
    """

    if fast:
        k_loop = f"""
        for (uint k = 0u; k < INTER; k += BLK) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            const {wtype} wc = mtplx_stream_load((const device {wtype}*)(w_p + 2u * WBYTES));
            const {wtype} wd = mtplx_stream_load((const device {wtype}*)(w_p + 3u * WBYTES));
            const float sca = float(*s_p), bia = float(*b_p);
            const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
            const float scc = float(s_p[2u * GPROW]), bic = float(b_p[2u * GPROW]);
            const float scd = float(s_p[3u * GPROW]), bid = float(b_p[3u * GPROW]);

            qdot_quad(x0 + k, wa, sca, bia, r0a, wb, scb, bib, r0b, wc, scc, bic, r0c, wd, scd, bid, r0d);
            if (cnt > 1u) qdot_quad(x1 + k, wa, sca, bia, r1a, wb, scb, bib, r1b, wc, scc, bic, r1c, wd, scd, bid, r1d);
            if (cnt > 2u) qdot_quad(x2 + k, wa, sca, bia, r2a, wb, scb, bib, r2b, wc, scc, bic, r2c, wd, scd, bid, r2d);
            if (cnt > 3u) qdot_quad(x3 + k, wa, sca, bia, r3a, wb, scb, bib, r3b, wc, scc, bic, r3c, wd, scd, bid, r3d);

            w_p += BLK * {b}u / 8u;
            s_p += BLK / GROUP_SIZE;
            b_p += BLK / GROUP_SIZE;
        }}"""
    else:
        k_loop = f"""
        int k = 0;
        for (; k < int(INTER) - int(BLK); k += int(BLK)) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            const {wtype} wc = mtplx_stream_load((const device {wtype}*)(w_p + 2u * WBYTES));
            const {wtype} wd = mtplx_stream_load((const device {wtype}*)(w_p + 3u * WBYTES));
            const float sca = float(*s_p), bia = float(*b_p);
            const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
            const float scc = float(s_p[2u * GPROW]), bic = float(b_p[2u * GPROW]);
            const float scd = float(s_p[3u * GPROW]), bid = float(b_p[3u * GPROW]);

            qdot_quad(x0 + k, wa, sca, bia, r0a, wb, scb, bib, r0b, wc, scc, bic, r0c, wd, scd, bid, r0d);
            if (cnt > 1u) qdot_quad(x1 + k, wa, sca, bia, r1a, wb, scb, bib, r1b, wc, scc, bic, r1c, wd, scd, bid, r1d);
            if (cnt > 2u) qdot_quad(x2 + k, wa, sca, bia, r2a, wb, scb, bib, r2b, wc, scc, bic, r2c, wd, scd, bid, r2d);
            if (cnt > 3u) qdot_quad(x3 + k, wa, sca, bia, r3a, wb, scb, bib, r3b, wc, scc, bic, r3c, wd, scd, bid, r3d);

            w_p += BLK * {b}u / 8u;
            s_p += BLK / GROUP_SIZE;
            b_p += BLK / GROUP_SIZE;
        }}
        const int remaining = clamp(int(INTER) - k - int(lane * VPT), 0, int(VPT));
        if (remaining > 0) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            const {wtype} wc = mtplx_stream_load((const device {wtype}*)(w_p + 2u * WBYTES));
            const {wtype} wd = mtplx_stream_load((const device {wtype}*)(w_p + 3u * WBYTES));
            const float sca = float(*s_p), bia = float(*b_p);
            const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
            const float scc = float(s_p[2u * GPROW]), bic = float(b_p[2u * GPROW]);
            const float scd = float(s_p[3u * GPROW]), bid = float(b_p[3u * GPROW]);

            qdot_quad_safe(x0 + k, remaining, wa, sca, bia, r0a, wb, scb, bib, r0b, wc, scc, bic, r0c, wd, scd, bid, r0d);
            if (cnt > 1u) qdot_quad_safe(x1 + k, remaining, wa, sca, bia, r1a, wb, scb, bib, r1b, wc, scc, bic, r1c, wd, scd, bid, r1d);
            if (cnt > 2u) qdot_quad_safe(x2 + k, remaining, wa, sca, bia, r2a, wb, scb, bib, r2b, wc, scc, bic, r2c, wd, scd, bid, r2d);
            if (cnt > 3u) qdot_quad_safe(x3 + k, remaining, wa, sca, bia, r3a, wb, scb, bib, r3b, wc, scc, bic, r3c, wd, scd, bid, r3d);
        }}"""

    source = f"""
    const uint group_idx = threadgroup_position_in_grid.y;
    if (group_idx >= num_unique[0]) return;

    const uint start = pair_offsets[group_idx];
    const uint end = pair_offsets[group_idx + 1u];
    if (start >= end) return;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint col0 = threadgroup_position_in_grid.x * 8u + sg * 4u;
    const uint expert = unique_experts[group_idx];

    const size_t row_base = (size_t)expert * HIDDEN + col0;
    const device uchar* w_row0 = (const device uchar*)weights + row_base * WBYTES + lane * BPT;
    const device bfloat* s_row0 = scales + row_base * GPROW + lane / {scale_div}u;
    const device bfloat* b_row0 = biases + row_base * GPROW + lane / {scale_div}u;

    for (uint base = start; base < end; base += 4u) {{
        const uint cnt = min(4u, end - base);
        const uint p0 = pair_indices[base];
        const uint p1 = (cnt > 1u) ? pair_indices[base + 1u] : p0;
        const uint p2 = (cnt > 2u) ? pair_indices[base + 2u] : p0;
        const uint p3 = (cnt > 3u) ? pair_indices[base + 3u] : p0;
        const device bfloat* x0 = routed_h + (size_t)p0 * INTER + lane * VPT;
        const device bfloat* x1 = routed_h + (size_t)p1 * INTER + lane * VPT;
        const device bfloat* x2 = routed_h + (size_t)p2 * INTER + lane * VPT;
        const device bfloat* x3 = routed_h + (size_t)p3 * INTER + lane * VPT;

        const device uchar* w_p = w_row0;
        const device bfloat* s_p = s_row0;
        const device bfloat* b_p = b_row0;

        float r0a = 0.0f, r0b = 0.0f, r0c = 0.0f, r0d = 0.0f;
        float r1a = 0.0f, r1b = 0.0f, r1c = 0.0f, r1d = 0.0f;
        float r2a = 0.0f, r2b = 0.0f, r2c = 0.0f, r2d = 0.0f;
        float r3a = 0.0f, r3b = 0.0f, r3c = 0.0f, r3d = 0.0f;
        {k_loop}

        #define WRITE_DN4(pvar, ra, rb, rc, rd) {{ \\
            float da = simd_sum(ra), db = simd_sum(rb), dc = simd_sum(rc), dd = simd_sum(rd); \\
            if (lane == 0u) {{ \\
                const size_t dst = (size_t)(pvar) * HIDDEN + col0; \\
                down_buf[dst]      = bfloat(da); \\
                down_buf[dst + 1u] = bfloat(db); \\
                down_buf[dst + 2u] = bfloat(dc); \\
                down_buf[dst + 3u] = bfloat(dd); \\
            }} \\
        }}
        WRITE_DN4(p0, r0a, r0b, r0c, r0d);
        if (cnt > 1u) WRITE_DN4(p1, r1a, r1b, r1c, r1d);
        if (cnt > 2u) WRITE_DN4(p2, r2a, r2b, r2c, r2d);
        if (cnt > 3u) WRITE_DN4(p3, r3a, r3b, r3c, r3d);
        #undef WRITE_DN4
    }}
    """
    tag = "fast" if fast else "plain"
    st_tag = "_st" if bool(stream_hint) else ""
    return mx.fast.metal_kernel(
        name=f"mtplx_moe_grouped_down_{tag}_h{h}_i{ni}_b{b}_g{gs}{st_tag}" + kernel_suffix(dtype),
        input_names=[
            "routed_h", "weights", "scales", "biases",
            "unique_experts", "pair_offsets", "pair_indices", "num_unique",
        ],
        output_names=["down_buf"],
        header=specialize(header, dtype),
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )


def grouped_routed_down(
    routed_h: mx.array,
    weights: mx.array,
    scales: mx.array,
    biases: mx.array,
    groups: ExpertGroups,
    *,
    bits: int = 4,
    group_size: int = 32,
    use_one_expert_view: bool = True,
) -> mx.array:
    """Coalesced routed down projection, returning ``down_buf [M, K, H]``."""

    rows, top_k, inter = int(routed_h.shape[0]), int(routed_h.shape[1]), int(routed_h.shape[2])
    hidden = int(weights.shape[1])
    pairs = rows * top_k
    dtype = routed_h.dtype
    w_in, s_in, b_in = _maybe_view1(weights, scales, biases, use_one_expert_view=use_one_expert_view)
    kernel = _grouped_routed_down_kernel(
        hidden, inter, int(bits), int(group_size), dtype, _m27.stream_weight_hint_enabled()
    )
    (down_buf,) = kernel(
        inputs=[
            routed_h, w_in, s_in, b_in,
            groups.unique_experts, groups.pair_offsets, groups.pair_indices, groups.num_unique,
        ],
        grid=((hidden // 8) * 64, pairs, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(rows, top_k, hidden)],
        output_dtypes=[dtype],
    )
    return down_buf


# ---------------------------------------------------------------------------
# Kernel 5: Coalesced Reduce + Inline Shared Down + Optional Residual Write
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def _reduce_shared_residual_kernel(
    rows: int,
    hidden: int,
    top_k: int,
    has_shared: bool,
    shared_inter: int,
    shared_bits: int,
    shared_group: int,
    hc_count: int,
    has_residual: bool,
    use_gate_table: bool,
    dtype: Any,
):
    """Coalesced 32-column TG: inline shared down + exact col_reduce_small + residual.

    Supports ``M = 1`` (exact ``qmv_fast``/``qmv`` for shared down), ``M = 2..16``
    (zero-array ``qmv_wide`` for shared down), and ``has_shared = False``!
    """

    m, h, tk, si = int(rows), int(hidden), int(top_k), int(shared_inter)
    sb, sg, hc = int(shared_bits), int(shared_group), int(hc_count)
    rows_per_y = m if m <= 8 else 4
    y_tiles = (m + rows_per_y - 1) // rows_per_y

    header = _COMMON_HEADER
    if has_shared and m == 1:
        s_fast = routed_uses_fast(si, h, sb)
        header += _stream_qmv_helpers(sb, s_fast, prefix="s_")

    if has_residual:
        write_code = f"""
        for (uint stream = 0u; stream < {hc}u; ++stream) {{
            const size_t h_idx = ((size_t)r * {hc}u + stream) * HIDDEN + col;
            const bfloat prod = bfloat(float(block_out) * float(inject[r * {hc}u + stream]));
            output[h_idx] = bfloat(float(hyper[h_idx]) + float(prod));
        }}"""
    else:
        write_code = """
        output[(size_t)r * HIDDEN + col] = block_out;"""

    if has_shared:
        factor_expr = (
            "gate_table[as_type<ushort>(shared_factor[r])]"
            if use_gate_table
            else "shared_factor[r]"
        )
        if m == 1:
            s_fast = routed_uses_fast(si, h, sb)
            s_vpt = (16 if s_fast else 8) if sb == 4 else (8 if s_fast else 4)
            s_blk = s_vpt * 32
            s_wbytes = si * sb // 8
            s_gprow = si // sg
            s_bpt = s_vpt * sb // 8
            s_sdiv = sg // s_vpt
            s_wtype = "uint2" if s_fast else "uint"
            if s_fast:
                s_kloop = f"""
    for (uint k = 0u; k < {si}u; k += {s_blk}u) {{
        const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
        const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
        const {s_wtype} wc = *(const device {s_wtype}*)(sw_p + 2u * {s_wbytes}u);
        const {s_wtype} wd = *(const device {s_wtype}*)(sw_p + 3u * {s_wbytes}u);
        s_qdot_quad(sx_p + k, wa, float(*ss_p), float(*sb_p), sa, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sbb, wc, float(ss_p[2u * {s_gprow}u]), float(sb_p[2u * {s_gprow}u]), sc, wd, float(ss_p[3u * {s_gprow}u]), float(sb_p[3u * {s_gprow}u]), sd);
        sw_p += {s_blk * sb // 8}u;
        ss_p += {s_blk // sg}u;
        sb_p += {s_blk // sg}u;
    }}"""
            else:
                s_kloop = f"""
    int k = 0;
    for (; k < {si - s_blk}; k += {s_blk}) {{
        const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
        const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
        const {s_wtype} wc = *(const device {s_wtype}*)(sw_p + 2u * {s_wbytes}u);
        const {s_wtype} wd = *(const device {s_wtype}*)(sw_p + 3u * {s_wbytes}u);
        s_qdot_quad(sx_p + k, wa, float(*ss_p), float(*sb_p), sa, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sbb, wc, float(ss_p[2u * {s_gprow}u]), float(sb_p[2u * {s_gprow}u]), sc, wd, float(ss_p[3u * {s_gprow}u]), float(sb_p[3u * {s_gprow}u]), sd);
        sw_p += {s_blk * sb // 8}u;
        ss_p += {s_blk // sg}u;
        sb_p += {s_blk // sg}u;
    }}
    const int s_rem = clamp({si} - k - int(lane * {s_vpt}u), 0, {s_vpt});
    if (s_rem > 0) {{
        const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
        const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
        const {s_wtype} wc = *(const device {s_wtype}*)(sw_p + 2u * {s_wbytes}u);
        const {s_wtype} wd = *(const device {s_wtype}*)(sw_p + 3u * {s_wbytes}u);
        s_qdot_quad_safe(sx_p + k, s_rem, wa, float(*ss_p), float(*sb_p), sa, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sbb, wc, float(ss_p[2u * {s_gprow}u]), float(sb_p[2u * {s_gprow}u]), sc, wd, float(ss_p[3u * {s_gprow}u]), float(sb_p[3u * {s_gprow}u]), sd);
    }}"""
            shared_compute = f"""
    threadgroup bfloat sh_tg[1][32];
    const uint col_sh0 = tg * 32u + sg * 4u;
    const device bfloat* sx_p = shared_h + lane * {s_vpt}u;
    const device uchar* sw_p = (const device uchar*)shared_w + (size_t)col_sh0 * {s_wbytes}u + lane * {s_bpt}u;
    const device bfloat* ss_p = shared_s + (size_t)col_sh0 * {s_gprow}u + lane / {s_sdiv}u;
    const device bfloat* sb_p = shared_b + (size_t)col_sh0 * {s_gprow}u + lane / {s_sdiv}u;
    float sa = 0.0f, sbb = 0.0f, sc = 0.0f, sd = 0.0f;
    {s_kloop}
    sa = simd_sum(sa); sbb = simd_sum(sbb); sc = simd_sum(sc); sd = simd_sum(sd);
    if (lane == 0u) {{
        sh_tg[0][sg * 4u]      = bfloat(sa);
        sh_tg[0][sg * 4u + 1u] = bfloat(sbb);
        sh_tg[0][sg * 4u + 2u] = bfloat(sc);
        sh_tg[0][sg * 4u + 3u] = bfloat(sd);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);"""
        else:
            dng = si // sg
            sub_cnt = sg // 8
            w_stride = si * sb // 8
            sh_load = _qmv_wide_load_word(sb, "wrow", "k0", "sww")
            sh_dot = _qmv_wide_dot8_from_word(sb, "sww", "sc", "bi", "xc", "sh_res[j]")
            shared_compute = f"""
    const uint sg_row = lane / 8u;
    const uint k_lane = lane % 8u;
    const uint local_col = sg * 4u + sg_row;
    const uint col_sh = tg * 32u + local_col;

    const device uchar* wrow = (const device uchar*)shared_w + (size_t)col_sh * {w_stride}u;
    const device bfloat* srow = shared_s + (size_t)col_sh * {dng}u;
    const device bfloat* brow = shared_b + (size_t)col_sh * {dng}u;

    threadgroup bfloat sh_tg[RPY][32];
    float sh_res[RPY];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < RPY; ++j) sh_res[j] = 0.0f;

    for (uint g = k_lane; g < {dng}u; g += 8u) {{
        const float sc = float(srow[g]);
        const float bi = float(brow[g]);
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < {sub_cnt}u; ++sub) {{
            const uint k0 = g * {sg}u + sub * 8u;
            {sh_load}
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < RPY; ++j) {{
                if (j < rcnt) {{
                    const device bfloat* xc = shared_h + (size_t)(r0 + j) * {si}u + k0;
                    {sh_dot}
                }}
            }}
        }}
    }}

    #pragma clang loop unroll(full)
    for (uint j = 0u; j < RPY; ++j) {{
        sh_res[j] += simd_shuffle_down(sh_res[j], 4);
        sh_res[j] += simd_shuffle_down(sh_res[j], 2);
        sh_res[j] += simd_shuffle_down(sh_res[j], 1);
    }}
    if (k_lane == 0u) {{
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < RPY; ++j) {{
            if (j < rcnt) sh_tg[j][local_col] = bfloat(sh_res[j]);
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);"""
        shared_combine = f"""
        const bfloat gate_val = {factor_expr};
        const bfloat gated_shared = bfloat(float(gate_val) * float(sh_tg[sg][lane]));
        const bfloat block_out = bfloat(float(routed_value) + float(gated_shared));"""
    else:
        shared_compute = ""
        shared_combine = """
        const bfloat block_out = routed_value;"""

    source = f"""
    constexpr uint ROWS = {m}u;
    constexpr uint RPY = {rows_per_y}u;
    constexpr uint HIDDEN = {h}u;
    constexpr uint TOP_K = {tk}u;

    const uint tg = threadgroup_position_in_grid.x;
    const uint r0 = threadgroup_position_in_grid.y * RPY;
    const uint rcnt = min(RPY, ROWS - r0);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    {shared_compute}

    // Coalesced across lane 0..31 -> 32 consecutive columns (64B cache line) per simdgroup.
    const uint col = tg * 32u + lane;
    if (sg < rcnt) {{
        const uint r = r0 + sg;
        bfloat routed_value = bfloat(0.0f);
        for (uint first = 0u; first < min(TOP_K, 8u); ++first) {{
            bfloat part = bfloat(0.0f);
            for (uint slot = first; slot < TOP_K; slot += 8u) {{
                const uint pair = r * TOP_K + slot;
                const bfloat dv = down_buf[(size_t)pair * HIDDEN + col];
                const bfloat prod = bfloat(float(dv) * float(route_scores[pair]));
                part = bfloat(float(prod) + float(part));
            }}
            routed_value = (first == 0u) ? part : bfloat(float(part) + float(routed_value));
        }}
        {shared_combine}
        {write_code}
    }}
    """
    input_names = ["down_buf", "route_scores"]
    if has_shared:
        input_names.extend(["shared_h", "shared_w", "shared_s", "shared_b", "shared_factor"])
        if use_gate_table:
            input_names.append("gate_table")
    if has_residual:
        input_names.extend(["hyper", "inject"])
    tag = f"res{hc}" if has_residual else "blk"
    sh_tag = f"_si{si}_sb{sb}g{sg}{'_gt' if use_gate_table else ''}" if has_shared else "_nosh"
    kernel = mx.fast.metal_kernel(
        name=f"mtplx_moe_grouped_reduce_{tag}_m{m}_h{h}_k{tk}{sh_tag}" + kernel_suffix(dtype),
        input_names=input_names,
        output_names=["output"],
        header=specialize(header, dtype),
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )
    return kernel, y_tiles


def reduce_shared_residual(
    down_buf: mx.array,
    route_scores: mx.array,
    shared_h: Optional[mx.array] = None,
    shared_down: Optional[tuple[mx.array, mx.array, mx.array]] = None,
    shared_factor: Optional[mx.array] = None,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
    *,
    shared_bits: int = 8,
    shared_group: int = 64,
    gate_tbl: Optional[mx.array] = None,
) -> mx.array:
    """Exact ``col_reduce_small`` + optional inline ``shared_down`` + optional hyper residual."""

    rows, top_k, hidden = int(down_buf.shape[0]), int(down_buf.shape[1]), int(down_buf.shape[2])
    has_shared = shared_h is not None and shared_down is not None and shared_factor is not None
    shared_inter = int(shared_h.shape[-1]) if has_shared else 0
    dtype = down_buf.dtype
    has_residual = hyper is not None and inject is not None
    hc_count = int(inject.shape[-1]) if has_residual else 1
    use_gate_table = has_shared and gate_tbl is not None

    kernel, y_tiles = _reduce_shared_residual_kernel(
        rows, hidden, top_k,
        has_shared, shared_inter, int(shared_bits), int(shared_group),
        hc_count, has_residual, use_gate_table, dtype,
    )
    inputs: list[mx.array] = [down_buf, route_scores]
    if has_shared:
        inputs.extend([shared_h, *shared_down, shared_factor])
        if use_gate_table:
            inputs.append(gate_tbl)
    if has_residual:
        inputs.extend([hyper, inject])
        out_shape = (rows, hc_count * hidden)
    else:
        out_shape = (rows, hidden)

    (output,) = kernel(
        inputs=inputs,
        grid=((hidden // 32) * 256, y_tiles, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[dtype],
    )
    return output.reshape(*hyper.shape) if has_residual else output


# ---------------------------------------------------------------------------
# High-level forward, stock oracle, install, and serves APIs
# ---------------------------------------------------------------------------


def _resolve_down_mode(
    down_mode: str,
    rows: int,
    packing: GroupedMoePacking,
    geom: GroupedMoeGeometry,
    dtype: Any,
    has_residual: bool,
) -> str:
    """Select ``"fused"`` (1-launch) or ``"grouped"`` (2-launch coalesced) for down + combine."""

    mode = str(down_mode).lower()
    if mode not in ("auto", "fused", "hybrid", "grouped"):
        raise ValueError(f"moe_grouped_verify: invalid down_mode={down_mode!r}")
    if mode == "grouped":
        return "grouped"
    if mode in ("fused", "hybrid"):
        return "fused"
    # "auto": measured winners on Apple Silicon across all packings & geometries:
    # - M <= 10 (all decode and typical speculative verify widths): generalized
    #   single-launch ``fused_routed_down_shared`` (works for Q4/Q8, g32/g64,
    #   fast/plain, BF16/FP16, with or without residual or shared expert),
    #   saving 1 full Metal launch/layer (-40 to -48 launches/rd) and avoiding
    #   the down_buf DRAM round-trip.
    # - M >= 11 (wide copy-window widths M = 12, 13, 16): coalesced 2-launch
    #   ``grouped_routed_down`` + ``reduce_shared_residual`` saves >60% down
    #   weight reads.
    if int(rows) <= 10:
        return "fused"
    return "grouped"


def _stock_shared_fallback(block: Any, x: mx.array, context: Optional[str]) -> Optional[mx.array]:
    """Compute stock shared expert output when ``packing.has_shared`` is False."""

    shared = getattr(block, "shared_expert", None)
    if shared is None:
        return None
    shared_out = shared(x)
    s_gate = getattr(block, "shared_expert_gate", None)
    if s_gate is None:
        return shared_out
    if context is None:
        context = launch_cuts.call_context() or launch_cuts.COMPILED
    if context != launch_cuts.EAGER_PLAIN:
        from mtplx.attention_math import attention_gate

        return attention_gate(shared_out, s_gate(x))
    return mx.sigmoid(s_gate(x)) * shared_out


def forward(
    block: Any,
    x: mx.array,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
    *,
    context: Optional[str] = None,
    down_mode: str = "auto",
    use_one_expert_view: bool = True,
) -> mx.array:
    """Run an MoE block (plus optional hyper-connection residual write).

    - ``M <= 3`` (with ``E % 128 == 0, E <= 512``): **3 Metal launches**
      (``route_logits`` -> ``folded_route_glu_shared`` -> ``fused_routed_down_shared``).
    - ``4 <= M <= 10``: **4 Metal launches**
      (``route_logits`` -> ``route_tail_grouped`` -> ``grouped_routed_glu_shared``
      -> ``fused_routed_down_shared``).
    - ``11 <= M <= 16`` (or ``down_mode="grouped"``): **5 Metal launches**
      (coalesced ``grouped_routed_down`` + ``reduce_shared_residual``).
    - Clean fallback when ``shared_expert`` is absent or quantized differently.
    """

    hc_override = int(inject.shape[-1]) if (hyper is not None and inject is not None) else None
    geom = geometry_of(block, hc_count=hc_override)
    packing = packing_of(block)
    dtype = x.dtype
    rows = int(x.size // geom.hidden)
    flat_x = x.reshape(rows, geom.hidden)
    silu_tbl, gate_tbl = _tables_for_context(dtype, context)

    router_pack = (block.gate.weight, block.gate.scales, block.gate.biases)
    rgu_pack, rdown_pack = _cached_routed_views(block, use_one_expert_view=use_one_expert_view)

    has_shared = bool(packing.has_shared)
    has_unfused_shared = (not has_shared) and (getattr(block, "shared_expert", None) is not None)
    if has_shared:
        shared = block.shared_expert
        sgate_pack: Optional[tuple[mx.array, mx.array, mx.array]] = (
            block.shared_expert_gate.weight,
            block.shared_expert_gate.scales,
            block.shared_expert_gate.biases,
        )
        sgu_pack: Optional[tuple[mx.array, mx.array, mx.array]] = (
            shared.gu_weight,
            shared.gu_scales,
            shared.gu_biases,
        )
        sdown_pack: Optional[tuple[mx.array, mx.array, mx.array]] = (
            shared.down_proj.weight,
            shared.down_proj.scales,
            shared.down_proj.biases,
        )
        smode_gu = getattr(shared, "_mtplx_smode_q4_gu_pack", None)
        smode_dn = getattr(shared, "_mtplx_smode_q4_down_pack", None)
        if smode_gu is not None and smode_dn is not None:
            from mtplx.kernels.nax_verify_qmm import smode_nax_verify_active

            if smode_nax_verify_active():
                sgu_pack = (smode_gu[0], smode_gu[1], smode_gu[2])
                sdown_pack = (smode_dn[0], smode_dn[1], smode_dn[2])
                q4_gs = int(smode_gu[3])
                packing = packing._replace(shared_bits=4, shared_group=q4_gs)
    else:
        sgate_pack = None
        sgu_pack = None
        sdown_pack = None

    has_residual = hyper is not None and inject is not None
    # Optional runtime-gated macOS 27 single-dispatch persistent MoE fast path.
    # Strictly OFF by default (MTPLX_MOE_PERSISTENT_M27=0) and falls back cleanly
    # to the split pipeline below on macOS 14-26 and M1/M2 GPUs.
    if (
        down_mode == "auto"
        and not has_unfused_shared
        and _m27.persistent_moe_available(
            geom.hidden,
            geom.inter,
            geom.num_experts,
            geom.top_k,
            rows=rows,
            routed_bits=packing.routed_bits,
            routed_group=packing.routed_group,
            routed_down_bits=packing.eff_routed_down_bits,
            routed_down_group=packing.eff_routed_down_group,
            shared_bits=packing.shared_bits,
            shared_group=packing.shared_group,
            shared_inter=geom.shared_inter,
            router_bits=packing.router_bits,
            router_group=packing.router_group,
            shared_gate_bits=packing.eff_shared_gate_bits,
            shared_gate_group=packing.eff_shared_gate_group,
            has_shared=has_shared,
            hc_count=geom.hc_count,
            dtype=dtype,
        )
    ):
        out = _m27.forward_tensors(
            flat_x,
            router_pack,
            rgu_pack,
            rdown_pack,
            silu_tbl,
            num_experts=geom.num_experts,
            top_k=geom.top_k,
            inter=geom.inter,
            norm_topk=geom.norm_topk_prob,
            routed_bits=packing.routed_bits,
            routed_group=packing.routed_group,
            routed_down_bits=packing.eff_routed_down_bits,
            routed_down_group=packing.eff_routed_down_group,
            router_bits=packing.router_bits,
            router_group=packing.router_group,
            sgate_pack=sgate_pack if has_shared else None,
            sgu_pack=sgu_pack if has_shared else None,
            sdn_pack=sdown_pack if has_shared else None,
            gate_tbl=gate_tbl if has_shared else None,
            shared_inter=geom.shared_inter if has_shared else 0,
            shared_bits=packing.shared_bits,
            shared_group=packing.shared_group,
            shared_gate_bits=packing.eff_shared_gate_bits,
            shared_gate_group=packing.eff_shared_gate_group,
            hyper=hyper if has_residual else None,
            inject=inject if has_residual else None,
        )
        launch_cuts.engaged(CUT)
        return out if has_residual else out.reshape(*x.shape)

    # When falling back to a separate stock shared expert, fuse residual after adding shared_y.
    fuse_res_in_down = has_residual and not has_unfused_shared
    chosen = getattr(block, _DOWN_MODE_ATTR, None) if down_mode == "auto" else None
    resolved = _resolve_down_mode(
        chosen or down_mode, rows, packing, geom, dtype, fuse_res_in_down
    )

    # Launch 1: high-occupancy router logits (+ optional shared_expert_gate logit).
    logits, shared_logits = route_logits(
        flat_x, router_pack, sgate_pack, packing=packing, geom=geom
    )

    # Narrow widths M <= 3 in fused mode: fold per-row softmax + top-k directly into gate+up!
    groups: Optional[ExpertGroups] = None
    if resolved == "fused" and can_fold_route(rows, geom.num_experts):
        routed_h, expert_ids, route_scores, shared_h, shared_factor = folded_route_glu_shared(
            flat_x,
            logits,
            rgu_pack,
            shared_logits,
            sgu_pack,
            silu_tbl,
            gate_tbl if has_shared else None,
            top_k=geom.top_k,
            norm_topk_prob=geom.norm_topk_prob,
            routed_bits=packing.routed_bits,
            routed_group=packing.routed_group,
            shared_bits=packing.shared_bits,
            shared_group=packing.shared_group,
            use_one_expert_view=False,  # already viewed via _cached_routed_views
        )
    else:
        # Launch 2: single-TG fused softmax + top-K + renorm + shared gate + CSR grouping.
        expert_ids, route_scores, shared_factor, groups = route_tail_grouped(
            logits,
            shared_logits,
            gate_tbl if has_shared else None,
            top_k=geom.top_k,
            norm_topk_prob=geom.norm_topk_prob,
        )
        # Launch 3: coalesced paired routed gate/up + SwiGLU + appended shared expert TGs.
        routed_h, shared_h = grouped_routed_glu_shared(
            flat_x,
            rgu_pack,
            groups,
            sgu_pack,
            top_k=geom.top_k,
            routed_bits=packing.routed_bits,
            routed_group=packing.routed_group,
            shared_bits=packing.shared_bits,
            shared_group=packing.shared_group,
            silu_tbl=silu_tbl,
            use_one_expert_view=False,  # already viewed via _cached_routed_views
        )

    if resolved == "fused":
        # Launch 3 (M <= 3) or Launch 4 (M >= 4): single-launch down + shared + combine + residual.
        out = fused_routed_down_shared(
            routed_h,
            rdown_pack,
            expert_ids,
            route_scores,
            shared_h if has_shared else None,
            sdown_pack if has_shared else None,
            shared_factor if has_shared else None,
            hyper if fuse_res_in_down else None,
            inject if fuse_res_in_down else None,
            routed_bits=packing.eff_routed_down_bits,
            routed_group=packing.eff_routed_down_group,
            shared_bits=packing.shared_bits,
            shared_group=packing.shared_group,
            use_one_expert_view=False,  # already viewed via _cached_routed_views
        )
    else:
        assert groups is not None
        down_buf = grouped_routed_down(
            routed_h,
            *rdown_pack,
            groups,
            bits=packing.eff_routed_down_bits,
            group_size=packing.eff_routed_down_group,
            use_one_expert_view=False,
        )
        out = reduce_shared_residual(
            down_buf,
            route_scores,
            shared_h if has_shared else None,
            sdown_pack if has_shared else None,
            shared_factor if has_shared else None,
            hyper if fuse_res_in_down else None,
            inject if fuse_res_in_down else None,
            shared_bits=packing.shared_bits,
            shared_group=packing.shared_group,
        )

    if has_unfused_shared:
        shared_y = _stock_shared_fallback(block, x, context)
        if has_residual:
            launch_cuts.engaged(CUT)
            return _stage3_k.bind_add_residual(
                rows=rows, hidden=geom.hidden, hc_count=geom.hc_count
            )(out, shared_y, hyper, inject)
        block_out = out.reshape(*x.shape) + shared_y
        launch_cuts.engaged(CUT)
        return block_out

    launch_cuts.engaged(CUT)
    return out if has_residual else out.reshape(*x.shape)


def _stock_block_forward(
    block: Any,
    x: mx.array,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
) -> mx.array:
    from mtplx.models.qwen4_exp import SparseMoeBlock, _hyper_residual_write

    if getattr(block, "shared_expert", None) is None:
        gates = mx.softmax(block.gate(x), axis=-1, precise=True)
        k = int(block.top_k)
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if bool(getattr(block, "norm_topk_prob", True)):
            scores = scores / scores.sum(axis=-1, keepdims=True)
        y = block.switch_mlp(x, inds)
        block_out = (y * scores[..., None]).sum(axis=-2)
    else:
        block_out = SparseMoeBlock.__call__(block, x)
    if hyper is not None and inject is not None:
        return _hyper_residual_write(hyper, block_out, inject)
    return block_out


def _run_in_context(context: str, fn, *args):
    from mtplx.attention_context import attention_phase
    from mtplx.compile_state import compiled_step_body

    # Self-check against stock MLX quantized_matmul (bypassing any non-bit-exact
    # QuantizedLinear monkey-patch installed for turbo verify widths M=4..6).
    prev_qlinear_call = None
    try:
        from mtplx.nax_verify import _QLINEAR_PATCH

        orig_qlinear = _QLINEAR_PATCH.get("original")
        if _QLINEAR_PATCH.get("installed") and callable(orig_qlinear):
            prev_qlinear_call = nn.QuantizedLinear.__call__
            nn.QuantizedLinear.__call__ = orig_qlinear
    except Exception:
        prev_qlinear_call = None

    try:
        if context == launch_cuts.COMPILED:
            with attention_phase("decode_verify"), compiled_step_body():
                out = mx.compile(fn)(*args)
                mx.eval(out)
            return out
        phase = "decode_verify" if context == launch_cuts.EAGER_VERIFY else "ar_decode"
        with attention_phase(phase):
            out = fn(*args)
            mx.eval(out)
        return out
    finally:
        if prev_qlinear_call is not None:
            nn.QuantizedLinear.__call__ = prev_qlinear_call


def install(
    layers,
    *,
    rows: tuple[int, ...] = (4,),
    down_mode: str = "auto",
) -> dict[str, Any]:
    """Validate and self-check each layer's own packs, binding passing layers.

    Automatically fuses shared expert weights when present and supported, and
    cleanly binds routed-only fused kernels + stock shared fallback when shared
    expert weights are absent or quantized differently.
    """

    layers_t = tuple(layers)
    report: dict[str, Any] = {
        "cut": CUT,
        "layers": len(layers_t),
        "bound": 0,
        "shared_fused": 0,
        "shared_fallback": 0,
        "rows": tuple(int(r) for r in rows),
        "down_mode": str(down_mode),
        "declined": {},
    }
    if not layers_t:
        return report
    if not launch_cuts.on_gpu():
        report["declined"]["Metal GPU unavailable"] = len(layers_t)
        return report

    for index, layer in enumerate(layers_t):
        block = getattr(layer, "mlp", layer)
        has_hc = getattr(layer, "mlp_hyper_connection", None) is not None
        why: Optional[str] = None
        for m in rows:
            why = _block_contract_reason(block, layer=layer, rows=int(m))
            if why is not None:
                break
        if why is None:
            packing = packing_of(block)
            geom = geometry_of(block, layer=layer)
            dtype = _stream_dtype_of(block)
            for m in rows:
                keys = mx.random.split(mx.random.key(6100 + index * 19 + int(m)), 3)
                x = (mx.random.normal((1, int(m), geom.hidden), key=keys[0]) * 2.0).astype(dtype)
                if has_hc:
                    hyper = mx.random.normal((1, int(m), geom.hc_count * geom.hidden), key=keys[1]).astype(dtype)
                    inject = mx.random.normal((1, int(m), geom.hc_count), key=keys[2]).astype(dtype)
                else:
                    hyper, inject = None, None
                try:
                    want = _run_in_context(
                        launch_cuts.COMPILED,
                        lambda a, b, c: _stock_block_forward(block, a, b, c),
                        x, hyper, inject,
                    )
                    got = _run_in_context(
                        launch_cuts.COMPILED,
                        lambda a, b, c: forward(block, a, b, c, context=launch_cuts.COMPILED, down_mode=down_mode),
                        x, hyper, inject,
                    )
                    if not launch_cuts.bits_equal(want, got):
                        why = f"bit mismatch at M={m} ({down_mode})"
                        break
                except Exception as exc:  # noqa: BLE001
                    why = f"{type(exc).__name__}: {exc}"
                    break
        if why is None:
            setattr(block, _ATTR, tuple(int(m) for m in rows))
            setattr(block, _PACKING_ATTR, packing)
            setattr(block, _GEOM_ATTR, geom)
            setattr(block, _DTYPE_ATTR, dtype)
            setattr(block, _DOWN_MODE_ATTR, str(down_mode))
            _prime_routed_views(block)
            report["bound"] += 1
            if packing.has_shared:
                report["shared_fused"] += 1
            else:
                report["shared_fallback"] += 1
        else:
            setattr(block, _ATTR, None)
            report["declined"][why] = report["declined"].get(why, 0) + 1
            launch_cuts.declined(CUT, why, at_install=True)

    _REPORT.clear()
    _REPORT.update(report)
    return report


def serves(block: Any, rows: Optional[int] = None, dtype: Any = None) -> bool:
    """True when ``block`` was bound by :func:`install` and supports ``(rows, dtype)``."""

    bound_rows = getattr(block, _ATTR, None)
    if not bound_rows:
        return False
    if rows is not None and int(rows) not in bound_rows:
        return False
    if dtype is not None and dtype != getattr(block, _DTYPE_ATTR, None):
        return False
    return launch_cuts.on_gpu()


def reset_state() -> None:
    _ENGAGED.clear()
    _REPORT.clear()


def _probe() -> Optional[str]:
    """Lightweight synthetic probe verifying CSR grouping + coalesced GLU/down/reduce."""

    keys = mx.random.split(mx.random.key(6201), 6)
    m, h, inter, e, k = 4, 2048, 512, 16, 8
    eids = mx.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [0, 1, 2, 8, 9, 10, 11, 12],
            [0, 2, 4, 6, 8, 10, 12, 14],
            [1, 3, 5, 7, 9, 11, 13, 15],
        ],
        dtype=mx.uint32,
    )
    groups = group_expert_pairs(eids, e)
    mx.eval(groups.num_unique)
    if int(groups.num_unique.item()) != 16:
        return f"grouping num_unique={int(groups.num_unique.item())}, expected 16"
    x = (mx.random.normal((m, h), key=keys[0]) * 2.0).astype(mx.bfloat16)
    gu_w = mx.random.randint(-(2**31), 2**31 - 1, (e, 2 * inter, h // 8), dtype=mx.int32, key=keys[1]).view(mx.uint32)
    gu_s = (mx.random.uniform(shape=(e, 2 * inter, h // 32), key=keys[2]) * 0.05).astype(mx.bfloat16)
    gu_b = (-mx.random.uniform(shape=(e, 2 * inter, h // 32), key=keys[3]) * 0.05).astype(mx.bfloat16)
    got_rh = grouped_routed_glu(x, gu_w, gu_s, gu_b, groups, top_k=k, bits=4, group_size=32)
    gu_ref = mx.gather_qmm(
        x[:, None, None, :], gu_w, gu_s, gu_b,
        rhs_indices=eids, transpose=True, group_size=32, bits=4, mode="affine", sorted_indices=False,
    )
    g_ref, u_ref = mx.split(gu_ref, 2, axis=-1)
    want_rh = (nn.silu(g_ref) * u_ref).reshape(m, k, inter)
    mx.eval(got_rh, want_rh)
    if not launch_cuts.bits_equal(want_rh, got_rh):
        return "coalesced routed GLU differs from stock gather_qmm + silu"
    # Verify wide E=512, M=8 single-TG route_tail_grouped dispatch (tests the
    # 512-thread non-NAX cap on M1/M2 and 1024-thread NAX path on M5).
    for probe_dtype in SUPPORTED_DTYPES:
        rt_logits = (mx.random.normal((8, 512), key=keys[4]) * 1.5).astype(probe_dtype)
        rt_ids, rt_scores, _, rt_groups = route_tail_grouped(
            rt_logits, None, None, top_k=10, norm_topk_prob=True
        )
        ref_gates = mx.softmax(rt_logits, axis=-1, precise=True)
        ref_ids = mx.argpartition(ref_gates, kth=-10, axis=-1)[..., -10:].astype(mx.uint32)
        ref_scores = mx.take_along_axis(ref_gates, ref_ids, axis=-1)
        ref_scores = (ref_scores / ref_scores.sum(axis=-1, keepdims=True)).astype(probe_dtype)
        mx.eval(rt_ids, rt_scores, rt_groups.num_unique, ref_ids, ref_scores)
        if not launch_cuts.bits_equal(ref_ids, rt_ids):
            return f"route_tail_grouped (e=512, m=8, {probe_dtype}) expert_ids differ from stock"
        if not launch_cuts.bits_equal(ref_scores, rt_scores):
            return f"route_tail_grouped (e=512, m=8, {probe_dtype}) route_scores differ from stock"
    return None


launch_cuts.register(
    CUT,
    "A",
    "expert-coalesced + shared-fused MoE verify kernels (3L M<=3, 4L M=4..10, 5L M=11..16)",
    _probe,
)


__all__ = [
    "BARE_SPEED",
    "CUT",
    "ExpertGroups",
    "FOLD_ROUTE_MAX_ROWS",
    "GroupedMoeGeometry",
    "GroupedMoePacking",
    "MAX_PAIRS",
    "MAX_ROWS",
    "MAX_TOP_K",
    "MIN_ROWS",
    "MIN_TOP_K",
    "OPTIMIZED_QUALITY",
    "OPTIMIZED_SPEED",
    "SUPPORTED_BITS",
    "SUPPORTED_DTYPES",
    "SUPPORTED_GROUPS",
    "can_fold_route",
    "folded_route_glu_shared",
    "forward",
    "fused_routed_down_shared",
    "gate_table",
    "geometry_of",
    "group_expert_pairs",
    "grouped_routed_down",
    "grouped_routed_glu",
    "grouped_routed_glu_shared",
    "install",
    "one_expert_view",
    "packing_of",
    "reduce_shared_residual",
    "reset_state",
    "route_logits",
    "route_logits_shared",
    "route_tail_grouped",
    "routed_uses_fast",
    "serves",
    "silu_table",
    "supported",
]
