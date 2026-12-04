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

"""Class-A bit-exact expert-coalesced MoE verify kernels for Qwen4 architectures.

At verify widths ``M = 2..16`` (especially ``M = 4`` and copy-window widths
``M = 8, 9, 13, 16``), rows routed to the same expert share the same quantized
weight matrices.  Per-pair dispatch reads every duplicated expert's gate, up,
and down weights from memory multiple times per layer.

This module coalesces all ``(row, k_slot)`` pairs that share an expert so each
active expert's quantized weight block is loaded once per chunk and accumulated
in registers across all rows sharing that expert, preserving MLX 0.32.2's exact
``qmv_fast_impl`` / ``qmv_impl`` lane order, ``qmv_wide_impl`` shared/router
products, ``col_reduce_small`` stride-8 reduction, and 16-bit rounding
boundaries bit-for-bit (including ``-0.0`` sign and sharp cancelling inputs).

Every kernel uses static output shapes and static dispatch grids derived purely
from ``(M, K, H, I)`` with early-exit threadgroups for ``group_idx >=
num_unique[0]``, requiring zero host synchronization and working seamlessly
inside ``mx.compile`` and native replay sites.

Supported architectures and packings:
* ``Qwen4-35B-A3B`` (``H=2048, I=512, E=256, K=8``)
* ``Flash-Next`` (``H=2560, I=640, E=512, K=10``)
* General ``(H, I, E, K)`` with ``H % 64 == 0``, ``I % 8 == 0``, ``1 <= K <= 16``,
  ``2 <= M <= 16``, ``M * K <= 256``
* Bare Speed (routed ``4-bit/g64``, shared ``4-bit/g64``),
  Optimized Speed (routed ``4-bit/g32``, shared ``8-bit/g64``),
  Optimized Quality (routed ``8-bit/g64``, shared ``8-bit/g64``),
  and general ``bits in (4, 8)``, ``group_size in (32, 64)``
* Stream dtypes ``bfloat16`` and ``float16``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, NamedTuple, Optional

import mlx.core as mx
import mlx.nn as nn

from mtplx.kernels import expert_packing as _packing
from mtplx.kernels import launch_cuts
from mtplx.kernels import moe_shared as _shared
from mtplx.kernels.qwen4_stream_dtype import (
    SUPPORTED_STREAM_DTYPES as SUPPORTED_DTYPES,
    check_stream_dtype,
    kernel_suffix,
    specialize,
)

CUT = "moe_grouped_verify"

MIN_ROWS = 2
MAX_ROWS = 16
MIN_TOP_K = 1
MAX_TOP_K = 16
MAX_PAIRS = 256
#: Row chunk width processed per register pass inside coalesced QMV kernels.
_CHUNK = 4

SUPPORTED_BITS = (4, 8)
SUPPORTED_GROUPS = (32, 64)

_ATTR = "_mtplx_moe_grouped_verify"
_PACKING_ATTR = "_mtplx_moe_grouped_packing"
_GEOM_ATTR = "_mtplx_moe_grouped_geom"
_DTYPE_ATTR = "_mtplx_moe_grouped_dtype"
_DOWN_MODE_ATTR = "_mtplx_moe_grouped_down_mode"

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
    """True when MLX 0.32.2's affine ``gather_qmm`` picks ``qmv_fast_impl``."""

    fast_block = 512 if int(bits) == 4 else 256
    return int(in_dim) % fast_block == 0 and int(out_dim) % 8 == 0


def supported(
    hidden: int,
    intermediate: int,
    num_experts: int,
    top_k: int,
    *,
    rows: int = 4,
    routed_bits: int = 4,
    routed_group: int = 32,
    shared_bits: int = 8,
    shared_group: int = 64,
    shared_inter: Optional[int] = None,
    router_bits: int = 8,
    router_group: int = 64,
    hc_count: int = 4,
    dtype: Any = mx.bfloat16,
) -> bool:
    """Capability gate for coalesced MoE verify kernels."""

    h = int(hidden)
    inter = int(intermediate)
    si = inter if shared_inter is None else int(shared_inter)
    e = int(num_experts)
    k = int(top_k)
    m = int(rows)
    rb, rg = int(routed_bits), int(routed_group)
    sb, sg = int(shared_bits), int(shared_group)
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
    if si <= 0 or si % 8 != 0:
        return False
    if hc < 1:
        return False
    if rb not in SUPPORTED_BITS or rg not in SUPPORTED_GROUPS:
        return False
    if sb not in SUPPORTED_BITS or sg not in SUPPORTED_GROUPS:
        return False
    if rtb not in SUPPORTED_BITS or rtg not in SUPPORTED_GROUPS:
        return False
    if h % rg != 0 or inter % rg != 0:
        return False
    if h % sg != 0 or si % sg != 0:
        return False
    if h % rtg != 0:
        return False
    return True


def packing_of(block: Any) -> GroupedMoePacking:
    """Read ``GroupedMoePacking`` from a ``SparseMoeBlock``."""

    recorded = getattr(block, _PACKING_ATTR, None)
    if isinstance(recorded, GroupedMoePacking):
        return recorded
    routed = getattr(block, "switch_mlp", None)
    shared = getattr(block, "shared_expert", None)
    router = getattr(block, "gate", None)
    if routed is None or shared is None or router is None:
        raise ValueError("moe_grouped_verify: block is missing switch_mlp, shared_expert, or gate")
    routed_bits = int(getattr(routed, "bits", 0))
    routed_group = int(getattr(routed, "group_size", 0))
    down_proj = getattr(routed, "down_proj", None)
    if down_proj is None:
        raise ValueError("moe_grouped_verify: switch_mlp has no down_proj")
    if int(getattr(down_proj, "bits", 0)) != routed_bits or int(getattr(down_proj, "group_size", 0)) != routed_group:
        raise ValueError("moe_grouped_verify: routed gate/up and down_proj packings differ")
    shared_bits = int(getattr(shared, "bits", 0))
    shared_group = int(getattr(shared, "group_size", 0))
    s_down = getattr(shared, "down_proj", None)
    s_gate = getattr(block, "shared_expert_gate", None)
    if s_down is None or s_gate is None:
        raise ValueError("moe_grouped_verify: missing shared_expert.down_proj or shared_expert_gate")
    if int(getattr(s_down, "bits", 0)) != shared_bits or int(getattr(s_down, "group_size", 0)) != shared_group:
        raise ValueError("moe_grouped_verify: shared gate/up and down_proj packings differ")
    if int(getattr(s_gate, "bits", 0)) != shared_bits or int(getattr(s_gate, "group_size", 0)) != shared_group:
        raise ValueError("moe_grouped_verify: shared_expert_gate packing differs from shared_expert")
    router_bits = int(getattr(router, "bits", 0))
    router_group = int(getattr(router, "group_size", 0))
    packing = GroupedMoePacking(
        routed_bits=routed_bits,
        routed_group=routed_group,
        shared_bits=shared_bits,
        shared_group=shared_group,
        router_bits=router_bits,
        router_group=router_group,
    )
    if (
        packing.routed_bits not in SUPPORTED_BITS
        or packing.routed_group not in SUPPORTED_GROUPS
        or packing.shared_bits not in SUPPORTED_BITS
        or packing.shared_group not in SUPPORTED_GROUPS
        or packing.router_bits not in SUPPORTED_BITS
        or packing.router_group not in SUPPORTED_GROUPS
    ):
        raise ValueError(f"moe_grouped_verify: unsupported packing {packing}")
    return packing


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
    shared = block.shared_expert
    rgu_w = getattr(routed, "gu_weight", None)
    if rgu_w is None or rgu_w.ndim != 3:
        raise ValueError("moe_grouped_verify: switch_mlp lacks fused 3D gu_weight")
    sgu_w = getattr(shared, "gu_weight", None)
    if sgu_w is None or sgu_w.ndim != 2:
        raise ValueError("moe_grouped_verify: shared_expert lacks fused 2D gu_weight")
    num_experts = int(getattr(block, "num_experts", int(rgu_w.shape[0])))
    inter = int(rgu_w.shape[1]) // 2
    hidden = int(rgu_w.shape[2]) * (32 // packing.routed_bits)
    shared_inter = int(sgu_w.shape[0]) // 2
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
        shared_bits=packing.shared_bits,
        shared_group=packing.shared_group,
        shared_inter=geom.shared_inter,
        router_bits=packing.router_bits,
        router_group=packing.router_group,
        hc_count=geom.hc_count,
        dtype=dtype,
    ):
        return f"unsupported geometry/packing ({geom}, {packing}, rows={rows}, dtype={dtype})"

    routed = block.switch_mlp
    shared = block.shared_expert
    for name, owner in (
        ("gate", block.gate),
        ("shared_expert_gate", block.shared_expert_gate),
        ("switch_mlp", routed),
        ("switch_mlp.down_proj", routed.down_proj),
        ("shared_expert", shared),
        ("shared_expert.down_proj", shared.down_proj),
    ):
        if str(getattr(owner, "mode", "")) != "affine":
            return f"{name} is not affine quantized"
        if "bias" in owner:
            return f"{name} has an additive bias"

    h, e, inter, si = geom.hidden, geom.num_experts, geom.inter, geom.shared_inter
    checks = (
        ("gate.weight", block.gate.weight, (e, h * packing.router_bits // 32), mx.uint32),
        ("gate.scales", block.gate.scales, (e, h // packing.router_group), dtype),
        ("gate.biases", block.gate.biases, (e, h // packing.router_group), dtype),
        ("shared_gate.weight", block.shared_expert_gate.weight, (1, h * packing.shared_bits // 32), mx.uint32),
        ("shared_gate.scales", block.shared_expert_gate.scales, (1, h // packing.shared_group), dtype),
        ("shared_gate.biases", block.shared_expert_gate.biases, (1, h // packing.shared_group), dtype),
        ("routed.gu_weight", routed.gu_weight, (e, 2 * inter, h * packing.routed_bits // 32), mx.uint32),
        ("routed.gu_scales", routed.gu_scales, (e, 2 * inter, h // packing.routed_group), dtype),
        ("routed.gu_biases", routed.gu_biases, (e, 2 * inter, h // packing.routed_group), dtype),
        ("routed.down.weight", routed.down_proj.weight, (e, h, inter * packing.routed_bits // 32), mx.uint32),
        ("routed.down.scales", routed.down_proj.scales, (e, h, inter // packing.routed_group), dtype),
        ("routed.down.biases", routed.down_proj.biases, (e, h, inter // packing.routed_group), dtype),
        ("shared.gu_weight", shared.gu_weight, (2 * si, h * packing.shared_bits // 32), mx.uint32),
        ("shared.gu_scales", shared.gu_scales, (2 * si, h // packing.shared_group), dtype),
        ("shared.gu_biases", shared.gu_biases, (2 * si, h // packing.shared_group), dtype),
        ("shared.down.weight", shared.down_proj.weight, (h, si * packing.shared_bits // 32), mx.uint32),
        ("shared.down.scales", shared.down_proj.scales, (h, si // packing.shared_group), dtype),
        ("shared.down.biases", shared.down_proj.biases, (h, si // packing.shared_group), dtype),
    )
    for field, arr, want_shape, want_dtype in checks:
        if tuple(arr.shape) != want_shape or arr.dtype != want_dtype:
            return f"{field} is {tuple(arr.shape)} {arr.dtype}, want {want_shape} {want_dtype}"
    return None


# ---------------------------------------------------------------------------
# Kernel 1: Fast Metal Expert-Grouping Pre-pass (CSR over unique experts)
# ---------------------------------------------------------------------------

_COMMON_HEADER = """
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;
"""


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
    """Compact ``[M, K]`` routed expert IDs into static-shape CSR expert groups.

    Runs in one single threadgroup (``<= 256`` threads, ``< 2 us``) with zero
    host synchronization.  Downstream kernels launch static grids of ``P = M * K``
    groups and early-return whenever ``group_idx >= num_unique[0]``.
    """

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
# Kernel 2a & 2b: Router logits + shared gate/up, and fused route-tail + group
# ---------------------------------------------------------------------------


def _qmv_wide_dequant_snippet(bits: int, wrow: str, k0: str, sc: str, bi: str, dq: str) -> str:
    if bits == 8:
        return f"""
                const uint2 {dq}_w2 = *(const device uint2*)({wrow} + {k0});
                float {dq}[8];
                {dq}[0] = float({sc} * uchar({dq}_w2.x & 0xffu) + {bi});
                {dq}[1] = float({sc} * uchar(({dq}_w2.x >> 8) & 0xffu) + {bi});
                {dq}[2] = float({sc} * uchar(({dq}_w2.x >> 16) & 0xffu) + {bi});
                {dq}[3] = float({sc} * uchar(({dq}_w2.x >> 24) & 0xffu) + {bi});
                {dq}[4] = float({sc} * uchar({dq}_w2.y & 0xffu) + {bi});
                {dq}[5] = float({sc} * uchar(({dq}_w2.y >> 8) & 0xffu) + {bi});
                {dq}[6] = float({sc} * uchar(({dq}_w2.y >> 16) & 0xffu) + {bi});
                {dq}[7] = float({sc} * uchar(({dq}_w2.y >> 24) & 0xffu) + {bi});
        """
    return f"""
                const uint {dq}_w1 = *(const device uint*)({wrow} + ({k0}) / 2u);
                float {dq}[8];
                const float {dq}_sc1 = {sc} / 16.0f;
                const uchar {dq}_b0 = uchar({dq}_w1 & 0xffu), {dq}_b1 = uchar(({dq}_w1 >> 8) & 0xffu);
                const uchar {dq}_b2 = uchar(({dq}_w1 >> 16) & 0xffu), {dq}_b3 = uchar(({dq}_w1 >> 24) & 0xffu);
                {dq}[0] = float({sc} * ({dq}_b0 & 0x0fu) + {bi});
                {dq}[1] = float({dq}_sc1 * ({dq}_b0 & 0xf0u) + {bi});
                {dq}[2] = float({sc} * ({dq}_b1 & 0x0fu) + {bi});
                {dq}[3] = float({dq}_sc1 * ({dq}_b1 & 0xf0u) + {bi});
                {dq}[4] = float({sc} * ({dq}_b2 & 0x0fu) + {bi});
                {dq}[5] = float({dq}_sc1 * ({dq}_b2 & 0xf0u) + {bi});
                {dq}[6] = float({sc} * ({dq}_b3 & 0x0fu) + {bi});
                {dq}[7] = float({dq}_sc1 * ({dq}_b3 & 0xf0u) + {bi});
    """


def _vec_lanes_for_rows(rows: int) -> int:
    r = int(rows)
    if r % 4 == 0:
        return 4
    if r % 2 == 0:
        return 2
    return 1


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
    dtype: Any,
):
    r, h, e, si = int(rows), int(hidden), int(num_experts), int(shared_inter)
    rtb, rtg = int(router_bits), int(router_group)
    sb, sg = int(shared_bits), int(shared_group)
    vl = _vec_lanes_for_rows(r)
    rv = r // vl
    rpr = 8 * vl
    rps = 32 // rpr
    router_blocks = (e + 1 + 7) // 8
    pair_blocks = (si + 7) // 8
    threads = 64 * vl

    r_w_stride = h * rtb // 8
    sg_w_stride = h * sb // 8
    r_ng = h // rtg
    sg_ng = h // sg
    r_sub_cnt = rtg // 8
    sg_sub_cnt = sg // 8

    # Router & folded shared-gate row decode: handle matching or differing (bits, group)
    router_dq = _qmv_wide_dequant_snippet(rtb, "wrow", "k0", "scale", "bias", "w_dq")
    sgate_dq = _qmv_wide_dequant_snippet(sb, "wrow", "k0", "scale", "bias", "w_dq")
    pair_gate_dq = _qmv_wide_dequant_snippet(sb, "gate_row", "k0", "gate_scale", "gate_bias", "gate_dq")
    pair_up_dq = _qmv_wide_dequant_snippet(sb, "up_row", "k0", "up_scale", "up_bias", "up_dq")

    if (rtb, rtg) == (sb, sg):
        router_loop = f"""
        for (uint g = k_lane; g < {r_ng}u; g += 8u) {{
            const float scale = float(srow[g]);
            const float bias = float(brow[g]);
            #pragma clang loop unroll(full)
            for (uint sc = 0u; sc < {r_sub_cnt}u; ++sc) {{
                const uint k0 = g * {rtg}u + sc * 8u;
                {router_dq}
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < RV; ++j) {{
                    const uint v = v_lane * RV + j;
                    const device bfloat* xc = x + (size_t)v * RK + k0;
                    float acc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 8; ++i) acc += float(xc[i]) * w_dq[i];
                    result[j] += acc;
                }}
            }}
        }}"""
    else:
        router_loop = f"""
        if (is_shared) {{
            for (uint g = k_lane; g < {sg_ng}u; g += 8u) {{
                const float scale = float(srow[g]);
                const float bias = float(brow[g]);
                #pragma clang loop unroll(full)
                for (uint sc = 0u; sc < {sg_sub_cnt}u; ++sc) {{
                    const uint k0 = g * {sg}u + sc * 8u;
                    {sgate_dq}
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < RV; ++j) {{
                        const uint v = v_lane * RV + j;
                        const device bfloat* xc = x + (size_t)v * RK + k0;
                        float acc = 0.0f;
                        #pragma clang loop unroll(full)
                        for (int i = 0; i < 8; ++i) acc += float(xc[i]) * w_dq[i];
                        result[j] += acc;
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
                    {router_dq}
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < RV; ++j) {{
                        const uint v = v_lane * RV + j;
                        const device bfloat* xc = x + (size_t)v * RK + k0;
                        float acc = 0.0f;
                        #pragma clang loop unroll(full)
                        for (int i = 0; i < 8; ++i) acc += float(xc[i]) * w_dq[i];
                        result[j] += acc;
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
        const device uchar* gate_row = (const device uchar*)gu_weights + (size_t)pair * {sg_w_stride}u;
        const device uchar* up_row = (const device uchar*)gu_weights + (size_t)(SI + pair) * {sg_w_stride}u;
        const device bfloat* gate_srow = gu_scales + (size_t)pair * {sg_ng}u;
        const device bfloat* gate_brow = gu_biases + (size_t)pair * {sg_ng}u;
        const device bfloat* up_srow = gu_scales + (size_t)(SI + pair) * {sg_ng}u;
        const device bfloat* up_brow = gu_biases + (size_t)(SI + pair) * {sg_ng}u;

        float gate_result[RV];
        float up_result[RV];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < RV; ++j) {{
            gate_result[j] = 0.0f;
            up_result[j] = 0.0f;
        }}

        for (uint g = k_lane; g < {sg_ng}u; g += 8u) {{
            const float gate_scale = float(gate_srow[g]);
            const float gate_bias = float(gate_brow[g]);
            const float up_scale = float(up_srow[g]);
            const float up_bias = float(up_brow[g]);
            #pragma clang loop unroll(full)
            for (uint sc = 0u; sc < {sg_sub_cnt}u; ++sc) {{
                const uint k0 = g * {sg}u + sc * 8u;
                {pair_gate_dq}
                {pair_up_dq}
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < RV; ++j) {{
                    const uint v = v_lane * RV + j;
                    const device bfloat* xc = x + (size_t)v * RK + k0;
                    float g_acc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 8; ++i) g_acc += float(xc[i]) * gate_dq[i];
                    gate_result[j] += g_acc;
                    float u_acc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 8; ++i) u_acc += float(xc[i]) * up_dq[i];
                    up_result[j] += u_acc;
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
        f"_rb{rtb}g{rtg}_sb{sb}g{sg}" + kernel_suffix(dtype)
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
    kernel, (grid, tg) = _route_logits_shared_kernel(
        rows,
        geom.hidden,
        geom.num_experts,
        geom.shared_inter,
        packing.router_bits,
        packing.router_group,
        packing.shared_bits,
        packing.shared_group,
        dtype,
    )
    return kernel(
        inputs=[x, *router, *gate, *shared_gu, silu_tbl],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(rows, geom.num_experts), (rows,), (rows, geom.shared_inter)],
        output_dtypes=[dtype, dtype, dtype],
    )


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


@lru_cache(maxsize=64)
def _route_tail_grouped_kernel(
    rows: int,
    num_experts: int,
    top_k: int,
    norm_topk: bool,
    dtype: Any,
):
    """Single-launch fused softmax + stable top-K + renorm + gate lookup + CSR grouping."""

    m, e, k = int(rows), int(num_experts), int(top_k)
    p = m * k
    row_threads = e // 4
    row_warps = row_threads // 32
    total_threads = m * row_threads
    total_simds = total_threads // 32
    assert e % 128 == 0 and total_threads <= 1024 and e < 65536 and p <= total_threads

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

    source = f"""
    constexpr uint ROWS = {m}u;
    constexpr uint EXPERTS = {e}u;
    constexpr uint TOP_K = {k}u;
    constexpr uint P = {p}u;
    constexpr uint ROW_THREADS = {row_threads}u;
    constexpr uint ROW_WARPS = {row_warps}u;
    constexpr uint TOTAL_SIMDS = {total_simds}u;

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = tid / ROW_THREADS;
    const uint local = tid % ROW_THREADS;
    const uint row_warp = local / 32u;

    threadgroup float local_max[ROWS][32];
    threadgroup float local_norm[ROWS][32];
    threadgroup uint row_partial[ROWS * ROW_WARPS];
    threadgroup uint winners[P];
    threadgroup bfloat kept[P];
    threadgroup uint sg_tmp[TOTAL_SIMDS];
    threadgroup uint grp_cnt[P];
    threadgroup uint grp_off[P + 1];

    const device bfloat* in = logits + (size_t)row * EXPERTS + local * 4u;
    float ld[4];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) ld[i] = float(in[i]);

    if (row_warp == 0u) {{
        local_max[row][lane] = -metal::numeric_limits<float>::infinity();
        local_norm[row][lane] = 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float maxval = -metal::numeric_limits<float>::max();
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) maxval = (maxval < ld[i]) ? ld[i] : maxval;
    maxval = simd_max(maxval);
    if (lane == 0u) local_max[row][row_warp] = maxval;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_warp == 0u) {{
        maxval = simd_max(local_max[row][lane]);
        if (lane == 0u) local_max[row][0] = maxval;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maxval = local_max[row][0];

    float normalizer = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {{
        const float ev = fast::exp(ld[i] - maxval);
        ld[i] = ev;
        normalizer += ev;
    }}
    normalizer = simd_sum(normalizer);
    if (lane == 0u) local_norm[row][row_warp] = normalizer;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_warp == 0u) {{
        normalizer = simd_sum(local_norm[row][lane]);
        if (lane == 0u) local_norm[row][0] = normalizer;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    normalizer = 1.0f / local_norm[row][0];

    uint candidates[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {{
        const bfloat g = bfloat(ld[i] * normalizer);
        candidates[i] = route_sort_key(g, local * 4u + i);
    }}

    for (uint s = 0u; s < TOP_K; ++s) {{
        uint best = max(max(candidates[0], candidates[1]), max(candidates[2], candidates[3]));
        best = simd_max(best);
        if (lane == 0u) row_partial[row * ROW_WARPS + row_warp] = best;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint winner = row_partial[row * ROW_WARPS];
        for (uint w = 1u; w < ROW_WARPS; ++w) {{
            winner = max(winner, row_partial[row * ROW_WARPS + w]);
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (local == 0u) {{
        {renorm_code}
        shared_factor[row] = gate_table[as_type<ushort>(shared_logits[row])];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
    kernel = mx.fast.metal_kernel(
        name=f"mtplx_moe_grouped_route_tail_m{m}_e{e}_k{k}_n{int(norm_topk)}" + kernel_suffix(dtype),
        input_names=["logits", "shared_logits", "gate_table"],
        output_names=[
            "expert_ids", "route_scores", "shared_factor",
            "unique_experts", "pair_offsets", "pair_indices", "num_unique",
        ],
        header=specialize(_ROUTE_TAIL_HEADER, dtype),
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )
    return kernel, total_threads


@lru_cache(maxsize=64)
def _route_tail_only_kernel(
    num_experts: int,
    top_k: int,
    norm_topk: bool,
    dtype: Any,
):
    """Per-row route tail when ``M * (E // 4) > 1024`` (e.g. Flash-Next at M=9..16)."""

    e, k = int(num_experts), int(top_k)
    row_threads = e // 4
    row_warps = row_threads // 32
    assert e % 128 == 0 and row_threads <= 1024 and e < 65536

    renorm_code = """
        bfloat total = bfloat(0.0f);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < TOP_K; ++j) total = kept[j] + total;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept[j] / total;
    """ if norm_topk else """
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept[j];
    """

    source = f"""
    constexpr uint EXPERTS = {e}u;
    constexpr uint TOP_K = {k}u;
    constexpr uint ROW_WARPS = {row_warps}u;

    const uint row = threadgroup_position_in_grid.x;
    const uint local = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint row_warp = simdgroup_index_in_threadgroup;

    threadgroup float local_max[32];
    threadgroup float local_norm[32];
    threadgroup uint row_partial[ROW_WARPS];
    threadgroup bfloat kept[TOP_K];

    const device bfloat* in = logits + (size_t)row * EXPERTS + local * 4u;
    float ld[4];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) ld[i] = float(in[i]);

    if (row_warp == 0u) {{
        local_max[lane] = -metal::numeric_limits<float>::infinity();
        local_norm[lane] = 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float maxval = -metal::numeric_limits<float>::max();
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) maxval = (maxval < ld[i]) ? ld[i] : maxval;
    maxval = simd_max(maxval);
    if (lane == 0u) local_max[row_warp] = maxval;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_warp == 0u) {{
        maxval = simd_max(local_max[lane]);
        if (lane == 0u) local_max[0] = maxval;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maxval = local_max[0];

    float normalizer = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {{
        const float ev = fast::exp(ld[i] - maxval);
        ld[i] = ev;
        normalizer += ev;
    }}
    normalizer = simd_sum(normalizer);
    if (lane == 0u) local_norm[row_warp] = normalizer;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_warp == 0u) {{
        normalizer = simd_sum(local_norm[lane]);
        if (lane == 0u) local_norm[0] = normalizer;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    normalizer = 1.0f / local_norm[0];

    uint candidates[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {{
        const bfloat g = bfloat(ld[i] * normalizer);
        candidates[i] = route_sort_key(g, local * 4u + i);
    }}

    for (uint s = 0u; s < TOP_K; ++s) {{
        uint best = max(max(candidates[0], candidates[1]), max(candidates[2], candidates[3]));
        best = simd_max(best);
        if (lane == 0u) row_partial[row_warp] = best;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint winner = row_partial[0];
        for (uint w = 1u; w < ROW_WARPS; ++w) winner = max(winner, row_partial[w]);
        if (local == 0u) {{
            const uint slot = TOP_K - 1u - s;
            expert_ids[row * TOP_K + slot] = winner & 0xFFFFu;
            kept[slot] = decode_sort_key(winner);
        }}
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {{
            if (candidates[i] == winner) candidates[i] = 0u;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (local == 0u) {{
        {renorm_code}
        shared_factor[row] = gate_table[as_type<ushort>(shared_logits[row])];
    }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"mtplx_moe_grouped_route_tail_split_e{e}_k{k}_n{int(norm_topk)}" + kernel_suffix(dtype),
        input_names=["logits", "shared_logits", "gate_table"],
        output_names=["expert_ids", "route_scores", "shared_factor"],
        header=specialize(_ROUTE_TAIL_HEADER, dtype),
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )
    return kernel, row_threads


def route_tail_grouped(
    logits: mx.array,
    shared_logits: mx.array,
    gate_tbl: mx.array,
    *,
    top_k: int,
    norm_topk_prob: bool = True,
) -> tuple[mx.array, mx.array, mx.array, ExpertGroups]:
    """Compute ``(expert_ids, route_scores, shared_factor, groups)``.

    Fuses routing tail + CSR expert grouping into ONE Metal launch whenever
    ``E % 128 == 0`` and ``M * (E // 4) <= 1024`` (all ``M=2..16`` on
    Qwen4-35B-A3B, and ``M=2..8`` on Flash-Next).
    """

    rows, num_experts = int(logits.shape[0]), int(logits.shape[1])
    k = int(top_k)
    dtype = logits.dtype
    pairs = rows * k

    if (
        num_experts % 128 == 0
        and num_experts < 65536
        and rows * (num_experts // 4) <= 1024
        and pairs <= rows * (num_experts // 4)
    ):
        kernel, total_threads = _route_tail_grouped_kernel(
            rows, num_experts, k, bool(norm_topk_prob), dtype
        )
        eids, scores, sfactor, uexp, poff, pidx, nuniq = kernel(
            inputs=[logits, shared_logits, gate_tbl],
            grid=(total_threads, 1, 1),
            threadgroup=(total_threads, 1, 1),
            output_shapes=[
                (rows, k), (rows, k), (rows,),
                (pairs,), (pairs + 1,), (pairs,), (1,),
            ],
            output_dtypes=[
                mx.uint32, dtype, dtype,
                mx.uint32, mx.uint32, mx.uint32, mx.uint32,
            ],
        )
        return eids, scores, sfactor, ExpertGroups(uexp, poff, pidx, nuniq)

    if num_experts % 128 == 0 and num_experts < 65536 and (num_experts // 4) <= 1024:
        kernel, row_threads = _route_tail_only_kernel(
            num_experts, k, bool(norm_topk_prob), dtype
        )
        eids, scores, sfactor = kernel(
            inputs=[logits, shared_logits, gate_tbl],
            grid=(rows * row_threads, 1, 1),
            threadgroup=(row_threads, 1, 1),
            output_shapes=[(rows, k), (rows, k), (rows,)],
            output_dtypes=[mx.uint32, dtype, dtype],
        )
        groups = group_expert_pairs(eids, num_experts)
        return eids, scores, sfactor, groups

    # General fallback for arbitrary num_experts (still exact + static shapes).
    gates = mx.softmax(logits, axis=-1, precise=True)
    eids = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:].astype(mx.uint32)
    scores = mx.take_along_axis(gates, eids, axis=-1)
    if norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    sfactor = gate_tbl[shared_logits.view(mx.uint16)]
    groups = group_expert_pairs(eids, num_experts)
    return eids, scores.astype(dtype), sfactor.astype(dtype), groups


# ---------------------------------------------------------------------------
# Streaming bit-exact QMV helpers (qmv_fast_impl & qmv_impl, 4-bit & 8-bit)
# ---------------------------------------------------------------------------


def _stream_qmv_helpers(bits: int, fast: bool) -> str:
    """Bit-exact streaming dot helpers matching MLX 0.32.2 ``qmv_fast_impl`` / ``qmv_impl``.

    Each helper avoids holding a 16-float ``x_thread`` array across outputs,
    keeping register pressure low (~24-38 registers) so Apple GPUs stay at high
    simdgroup occupancy while still reading every weight block once per chunk.
    """

    if bits == 4 and fast:
        # VPT=16, 8 bytes per lane = uint2
        return """
    inline void qdot_pair(
        const device bfloat* x,
        uint2 wa, float sca, float bia, thread float& ra,
        uint2 wb, float scb, float bib, thread float& rb
    ) {
        const ushort a0 = ushort(wa.x & 0xffffu), a1 = ushort(wa.x >> 16);
        const ushort a2 = ushort(wa.y & 0xffffu), a3 = ushort(wa.y >> 16);
        const ushort b0 = ushort(wb.x & 0xffffu), b1 = ushort(wb.x >> 16);
        const ushort b2 = ushort(wb.y & 0xffffu), b3 = ushort(wb.y >> 16);
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        {
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a0 & 0x000fu) + x1 * (a0 & 0x00f0u) + x2 * (a0 & 0x0f00u) + x3 * (a0 & 0xf000u));
            ab += (x0 * (b0 & 0x000fu) + x1 * (b0 & 0x00f0u) + x2 * (b0 & 0x0f00u) + x3 * (b0 & 0xf000u));
        }
        {
            const bfloat v0 = x[4], v1 = x[5], v2 = x[6], v3 = x[7];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a1 & 0x000fu) + x1 * (a1 & 0x00f0u) + x2 * (a1 & 0x0f00u) + x3 * (a1 & 0xf000u));
            ab += (x0 * (b1 & 0x000fu) + x1 * (b1 & 0x00f0u) + x2 * (b1 & 0x0f00u) + x3 * (b1 & 0xf000u));
        }
        {
            const bfloat v0 = x[8], v1 = x[9], v2 = x[10], v3 = x[11];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a2 & 0x000fu) + x1 * (a2 & 0x00f0u) + x2 * (a2 & 0x0f00u) + x3 * (a2 & 0xf000u));
            ab += (x0 * (b2 & 0x000fu) + x1 * (b2 & 0x00f0u) + x2 * (b2 & 0x0f00u) + x3 * (b2 & 0xf000u));
        }
        {
            const bfloat v0 = x[12], v1 = x[13], v2 = x[14], v3 = x[15];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a3 & 0x000fu) + x1 * (a3 & 0x00f0u) + x2 * (a3 & 0x0f00u) + x3 * (a3 & 0xf000u));
            ab += (x0 * (b3 & 0x000fu) + x1 * (b3 & 0x00f0u) + x2 * (b3 & 0x0f00u) + x3 * (b3 & 0xf000u));
        }
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }

    inline void qdot_quad(
        const device bfloat* x,
        uint2 wa, float sca, float bia, thread float& ra,
        uint2 wb, float scb, float bib, thread float& rb,
        uint2 wc, float scc, float bic, thread float& rc,
        uint2 wd, float scd, float bid, thread float& rd
    ) {
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        {
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa.x & 0xffffu), qb = ushort(wb.x & 0xffffu);
            const ushort qc = ushort(wc.x & 0xffffu), qd = ushort(wd.x & 0xffffu);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }
        {
            const bfloat v0 = x[4], v1 = x[5], v2 = x[6], v3 = x[7];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa.x >> 16), qb = ushort(wb.x >> 16);
            const ushort qc = ushort(wc.x >> 16), qd = ushort(wd.x >> 16);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }
        {
            const bfloat v0 = x[8], v1 = x[9], v2 = x[10], v3 = x[11];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa.y & 0xffffu), qb = ushort(wb.y & 0xffffu);
            const ushort qc = ushort(wc.y & 0xffffu), qd = ushort(wd.y & 0xffffu);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }
        {
            const bfloat v0 = x[12], v1 = x[13], v2 = x[14], v3 = x[15];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa.y >> 16), qb = ushort(wb.y >> 16);
            const ushort qc = ushort(wc.y >> 16), qd = ushort(wd.y >> 16);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }
    """

    if bits == 4 and not fast:
        # VPT=8, 4 bytes per lane = uint
        return """
    inline void qdot_pair(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb
    ) {
        const ushort a0 = ushort(wa & 0xffffu), a1 = ushort(wa >> 16);
        const ushort b0 = ushort(wb & 0xffffu), b1 = ushort(wb >> 16);
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        {
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a0 & 0x000fu) + x1 * (a0 & 0x00f0u) + x2 * (a0 & 0x0f00u) + x3 * (a0 & 0xf000u));
            ab += (x0 * (b0 & 0x000fu) + x1 * (b0 & 0x00f0u) + x2 * (b0 & 0x0f00u) + x3 * (b0 & 0xf000u));
        }
        {
            const bfloat v0 = x[4], v1 = x[5], v2 = x[6], v3 = x[7];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a1 & 0x000fu) + x1 * (a1 & 0x00f0u) + x2 * (a1 & 0x0f00u) + x3 * (a1 & 0xf000u));
            ab += (x0 * (b1 & 0x000fu) + x1 * (b1 & 0x00f0u) + x2 * (b1 & 0x0f00u) + x3 * (b1 & 0xf000u));
        }
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }

    inline void qdot_pair_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb
    ) {
        if (count >= 8) {
            qdot_pair(x, wa, sca, bia, ra, wb, scb, bib, rb);
            return;
        }
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        if (count >= 4) {
            const ushort a0 = ushort(wa & 0xffffu), b0 = ushort(wb & 0xffffu);
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a0 & 0x000fu) + x1 * (a0 & 0x00f0u) + x2 * (a0 & 0x0f00u) + x3 * (a0 & 0xf000u));
            ab += (x0 * (b0 & 0x000fu) + x1 * (b0 & 0x00f0u) + x2 * (b0 & 0x0f00u) + x3 * (b0 & 0xf000u));
        }
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }

    inline void qdot_quad(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        {
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa & 0xffffu), qb = ushort(wb & 0xffffu);
            const ushort qc = ushort(wc & 0xffffu), qd = ushort(wd & 0xffffu);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }
        {
            const bfloat v0 = x[4], v1 = x[5], v2 = x[6], v3 = x[7];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa >> 16), qb = ushort(wb >> 16);
            const ushort qc = ushort(wc >> 16), qd = ushort(wd >> 16);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }

    inline void qdot_quad_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {
        if (count >= 8) {
            qdot_quad(x, wa, sca, bia, ra, wb, scb, bib, rb, wc, scc, bic, rc, wd, scd, bid, rd);
            return;
        }
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        if (count >= 4) {
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa & 0xffffu), qb = ushort(wb & 0xffffu);
            const ushort qc = ushort(wc & 0xffffu), qd = ushort(wd & 0xffffu);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }
    """

    if bits == 8 and fast:
        # VPT=8, 8 bytes per lane = uint2
        return """
    inline void qdot_pair(
        const device bfloat* x,
        uint2 wa, float sca, float bia, thread float& ra,
        uint2 wb, float scb, float bib, thread float& rb
    ) {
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
    }

    inline void qdot_quad(
        const device bfloat* x,
        uint2 wa, float sca, float bia, thread float& ra,
        uint2 wb, float scb, float bib, thread float& rb,
        uint2 wc, float scc, float bic, thread float& rc,
        uint2 wd, float scd, float bid, thread float& rd
    ) {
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
    }
    """

    # bits == 8 and not fast: VPT=4, 4 bytes per lane = uint
    return """
    inline void qdot_pair(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb
    ) {
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        aa += x0 * uchar(wa & 0xffu); aa += x1 * uchar((wa >> 8) & 0xffu);
        aa += x2 * uchar((wa >> 16) & 0xffu); aa += x3 * uchar((wa >> 24) & 0xffu);
        ab += x0 * uchar(wb & 0xffu); ab += x1 * uchar((wb >> 8) & 0xffu);
        ab += x2 * uchar((wb >> 16) & 0xffu); ab += x3 * uchar((wb >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }

    inline void qdot_pair_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb
    ) {
        if (count >= 4) {
            qdot_pair(x, wa, sca, bia, ra, wb, scb, bib, rb);
            return;
        }
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float xv = x[i];
            sum += x[i];
            aa += xv * uchar((wa >> (8 * i)) & 0xffu);
            ab += xv * uchar((wb >> (8 * i)) & 0xffu);
        }
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }

    inline void qdot_quad(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {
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
    }

    inline void qdot_quad_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {
        if (count >= 4) {
            qdot_quad(x, wa, sca, bia, ra, wb, scb, bib, rb, wc, scc, bic, rc, wd, scd, bid, rd);
            return;
        }
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float xv = x[i];
            sum += x[i];
            aa += xv * uchar((wa >> (8 * i)) & 0xffu);
            ab += xv * uchar((wb >> (8 * i)) & 0xffu);
            ac += xv * uchar((wc >> (8 * i)) & 0xffu);
            ad += xv * uchar((wd >> (8 * i)) & 0xffu);
        }
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }
    """


# ---------------------------------------------------------------------------
# Kernel 3: Coalesced Paired Routed Gate/Up + SwiGLU
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _grouped_routed_glu_kernel(
    hidden: int,
    inter: int,
    top_k: int,
    bits: int,
    group_size: int,
    dtype: Any,
):
    """4 SGs (128 threads, 4 intermediate outputs/TG: 2 gate SGs + 2 up SGs)."""

    h, ni, tk = int(hidden), int(inter), int(top_k)
    b, gs = int(bits), int(group_size)
    fast = routed_uses_fast(h, 2 * ni, b)
    if b == 4:
        vpt = 16 if fast else 8
    else:
        vpt = 8 if fast else 4
    blk = vpt * 32
    wbytes = h * b // 8
    gprow = h // gs
    bpt = vpt * b // 8
    scale_div = gs // vpt
    wtype = "uint2" if fast else "uint"

    header = f"""
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;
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
    {_stream_qmv_helpers(b, fast)}
    """

    if fast:
        k_loop = f"""
        for (uint k = 0u; k < HIDDEN; k += BLK) {{
            const {wtype} wa = *(const device {wtype}*)w_p;
            const {wtype} wb = *(const device {wtype}*)(w_p + WBYTES);
            const float sca = float(*s_p), bia = float(*b_p);
            const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);

            qdot_pair(x0 + k, wa, sca, bia, r0a, wb, scb, bib, r0b);
            if (cnt > 1u) qdot_pair(x1 + k, wa, sca, bia, r1a, wb, scb, bib, r1b);
            if (cnt > 2u) qdot_pair(x2 + k, wa, sca, bia, r2a, wb, scb, bib, r2b);
            if (cnt > 3u) qdot_pair(x3 + k, wa, sca, bia, r3a, wb, scb, bib, r3b);

            w_p += BLK * {b}u / 8u;
            s_p += BLK / GROUP_SIZE;
            b_p += BLK / GROUP_SIZE;
        }}"""
    else:
        k_loop = f"""
        int k = 0;
        for (; k < int(HIDDEN) - int(BLK); k += int(BLK)) {{
            const {wtype} wa = *(const device {wtype}*)w_p;
            const {wtype} wb = *(const device {wtype}*)(w_p + WBYTES);
            const float sca = float(*s_p), bia = float(*b_p);
            const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);

            qdot_pair(x0 + k, wa, sca, bia, r0a, wb, scb, bib, r0b);
            if (cnt > 1u) qdot_pair(x1 + k, wa, sca, bia, r1a, wb, scb, bib, r1b);
            if (cnt > 2u) qdot_pair(x2 + k, wa, sca, bia, r2a, wb, scb, bib, r2b);
            if (cnt > 3u) qdot_pair(x3 + k, wa, sca, bia, r3a, wb, scb, bib, r3b);

            w_p += BLK * {b}u / 8u;
            s_p += BLK / GROUP_SIZE;
            b_p += BLK / GROUP_SIZE;
        }}
        const int remaining = clamp(int(HIDDEN) - k - int(lane * VPT), 0, int(VPT));
        if (remaining > 0) {{
            const {wtype} wa = *(const device {wtype}*)w_p;
            const {wtype} wb = *(const device {wtype}*)(w_p + WBYTES);
            const float sca = float(*s_p), bia = float(*b_p);
            const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);

            qdot_pair_safe(x0 + k, remaining, wa, sca, bia, r0a, wb, scb, bib, r0b);
            if (cnt > 1u) qdot_pair_safe(x1 + k, remaining, wa, sca, bia, r1a, wb, scb, bib, r1b);
            if (cnt > 2u) qdot_pair_safe(x2 + k, remaining, wa, sca, bia, r2a, wb, scb, bib, r2b);
            if (cnt > 3u) qdot_pair_safe(x3 + k, remaining, wa, sca, bia, r3a, wb, scb, bib, r3b);
        }}"""

    source = f"""
    const uint group_idx = threadgroup_position_in_grid.y;
    if (group_idx >= num_unique[0]) return;

    const uint start = pair_offsets[group_idx];
    const uint end = pair_offsets[group_idx + 1u];
    if (start >= end) return;

    const uint sg_full = simdgroup_index_in_threadgroup;
    const bool is_up = sg_full >= 2u;
    const uint sg = sg_full & 1u;
    const uint lane = thread_index_in_simdgroup;
    const uint col0 = threadgroup_position_in_grid.x * 4u + sg * 2u;
    const uint row_off = (is_up ? INTER : 0u) + col0;
    const uint expert = unique_experts[group_idx];

    const size_t exp_w = (size_t)expert * FUSED_OUT * WBYTES;
    const size_t exp_m = (size_t)expert * FUSED_OUT * GPROW;
    const device uchar* w_row0 = (const device uchar*)weights + exp_w + (size_t)row_off * WBYTES + lane * BPT;
    const device bfloat* s_row0 = scales + exp_m + (size_t)row_off * GPROW + lane / {scale_div}u;
    const device bfloat* b_row0 = biases + exp_m + (size_t)row_off * GPROW + lane / {scale_div}u;

    threadgroup bfloat up_tg[2][4][2];

    for (uint base = start; base < end; base += 4u) {{
        const uint cnt = min(4u, end - base);
        const uint p0 = pair_indices[base];
        const uint p1 = (cnt > 1u) ? pair_indices[base + 1u] : p0;
        const uint p2 = (cnt > 2u) ? pair_indices[base + 2u] : p0;
        const uint p3 = (cnt > 3u) ? pair_indices[base + 3u] : p0;

        const device bfloat* x0 = value + (size_t)(p0 / TOP_K) * HIDDEN + lane * VPT;
        const device bfloat* x1 = value + (size_t)(p1 / TOP_K) * HIDDEN + lane * VPT;
        const device bfloat* x2 = value + (size_t)(p2 / TOP_K) * HIDDEN + lane * VPT;
        const device bfloat* x3 = value + (size_t)(p3 / TOP_K) * HIDDEN + lane * VPT;

        const device uchar* w_p = w_row0;
        const device bfloat* s_p = s_row0;
        const device bfloat* b_p = b_row0;

        float r0a = 0.0f, r0b = 0.0f;
        float r1a = 0.0f, r1b = 0.0f;
        float r2a = 0.0f, r2b = 0.0f;
        float r3a = 0.0f, r3b = 0.0f;
        {k_loop}

        if (is_up) {{
            float ua = simd_sum(r0a), ub = simd_sum(r0b);
            if (lane == 0u) {{ up_tg[sg][0][0] = bfloat(ua); up_tg[sg][0][1] = bfloat(ub); }}
            if (cnt > 1u) {{ ua = simd_sum(r1a); ub = simd_sum(r1b); if (lane == 0u) {{ up_tg[sg][1][0] = bfloat(ua); up_tg[sg][1][1] = bfloat(ub); }} }}
            if (cnt > 2u) {{ ua = simd_sum(r2a); ub = simd_sum(r2b); if (lane == 0u) {{ up_tg[sg][2][0] = bfloat(ua); up_tg[sg][2][1] = bfloat(ub); }} }}
            if (cnt > 3u) {{ ua = simd_sum(r3a); ub = simd_sum(r3b); if (lane == 0u) {{ up_tg[sg][3][0] = bfloat(ua); up_tg[sg][3][1] = bfloat(ub); }} }}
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
            WRITE_GLU2(0, p0, r0a, r0b);
            if (cnt > 1u) WRITE_GLU2(1, p1, r1a, r1b);
            if (cnt > 2u) WRITE_GLU2(2, p2, r2a, r2b);
            if (cnt > 3u) WRITE_GLU2(3, p3, r3a, r3b);
            #undef WRITE_GLU2
        }}
        if (base + 4u < end) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
    """
    tag = "fast" if fast else "plain"
    return mx.fast.metal_kernel(
        name=f"mtplx_moe_grouped_glu_{tag}_h{h}_i{ni}_k{tk}_b{b}_g{gs}" + kernel_suffix(dtype),
        input_names=[
            "value", "weights", "scales", "biases",
            "unique_experts", "pair_offsets", "pair_indices", "num_unique",
            "silu_table",
        ],
        output_names=["routed_h"],
        header=specialize(header, dtype),
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )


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
) -> mx.array:
    """Coalesced paired routed gate/up + exact SwiGLU, returning ``[M, K, I]``."""

    rows = int(value.shape[0])
    hidden = int(value.shape[1])
    inter = int(weights.shape[1]) // 2
    tk = int(top_k)
    pairs = rows * tk
    dtype = value.dtype
    tbl = silu_table(dtype, compiled=True) if silu_tbl is None else silu_tbl
    kernel = _grouped_routed_glu_kernel(hidden, inter, tk, int(bits), int(group_size), dtype)
    (routed_h,) = kernel(
        inputs=[
            value, weights, scales, biases,
            groups.unique_experts, groups.pair_offsets, groups.pair_indices, groups.num_unique,
            tbl,
        ],
        grid=((inter // 4) * 128, pairs, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, tk, inter)],
        output_dtypes=[dtype],
    )
    return routed_h


# ---------------------------------------------------------------------------
# Kernel 4: Coalesced Routed Down Projection
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _grouped_routed_down_kernel(
    hidden: int,
    inter: int,
    bits: int,
    group_size: int,
    dtype: Any,
):
    """2 SGs (64 threads, 8 outputs/TG, 4 outputs/SG) coalesced routed down."""

    h, ni = int(hidden), int(inter)
    b, gs = int(bits), int(group_size)
    fast = routed_uses_fast(ni, h, b)
    if b == 4:
        vpt = 16 if fast else 8
    else:
        vpt = 8 if fast else 4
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
            const {wtype} wa = *(const device {wtype}*)w_p;
            const {wtype} wb = *(const device {wtype}*)(w_p + WBYTES);
            const {wtype} wc = *(const device {wtype}*)(w_p + 2u * WBYTES);
            const {wtype} wd = *(const device {wtype}*)(w_p + 3u * WBYTES);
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
            const {wtype} wa = *(const device {wtype}*)w_p;
            const {wtype} wb = *(const device {wtype}*)(w_p + WBYTES);
            const {wtype} wc = *(const device {wtype}*)(w_p + 2u * WBYTES);
            const {wtype} wd = *(const device {wtype}*)(w_p + 3u * WBYTES);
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
            const {wtype} wa = *(const device {wtype}*)w_p;
            const {wtype} wb = *(const device {wtype}*)(w_p + WBYTES);
            const {wtype} wc = *(const device {wtype}*)(w_p + 2u * WBYTES);
            const {wtype} wd = *(const device {wtype}*)(w_p + 3u * WBYTES);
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
    return mx.fast.metal_kernel(
        name=f"mtplx_moe_grouped_down_{tag}_h{h}_i{ni}_b{b}_g{gs}" + kernel_suffix(dtype),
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
) -> mx.array:
    """Coalesced routed down projection, returning ``down_buf [M, K, H]``."""

    rows, top_k, inter = int(routed_h.shape[0]), int(routed_h.shape[1]), int(routed_h.shape[2])
    hidden = int(weights.shape[1])
    pairs = rows * top_k
    dtype = routed_h.dtype
    kernel = _grouped_routed_down_kernel(hidden, inter, int(bits), int(group_size), dtype)
    (down_buf,) = kernel(
        inputs=[
            routed_h, weights, scales, biases,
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
    shared_inter: int,
    shared_bits: int,
    shared_group: int,
    hc_count: int,
    has_residual: bool,
    use_gate_table: bool,
    dtype: Any,
):
    """Coalesced 32-column TG: inline shared down + exact col_reduce_small + residual.

    For ``rows <= 8``, each TG processes all ``rows`` in one pass (``y_tiles = 1``)
    so ``shared_down`` weights are read once.  For ``rows > 8``, rows are split
    into tiles of 4 across ``grid.y`` to avoid register pressure on ``sh_res``
    and keep all GPU cores saturated.
    """

    m, h, tk, si = int(rows), int(hidden), int(top_k), int(shared_inter)
    sb, sg, hc = int(shared_bits), int(shared_group), int(hc_count)
    rows_per_y = m if m <= 8 else 4
    y_tiles = (m + rows_per_y - 1) // rows_per_y
    dng = si // sg
    sub_cnt = sg // 8
    w_stride = si * sb // 8
    dq = _qmv_wide_dequant_snippet(sb, "wrow", "k0", "sc", "bi", "w_dq")

    factor_expr = (
        "gate_table[as_type<ushort>(shared_factor[r])]"
        if use_gate_table
        else "shared_factor[r]"
    )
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

    source = f"""
    constexpr uint ROWS = {m}u;
    constexpr uint RPY = {rows_per_y}u;
    constexpr uint HIDDEN = {h}u;
    constexpr uint TOP_K = {tk}u;
    constexpr uint DK = {si}u;
    constexpr uint DNG = {dng}u;

    const uint tg = threadgroup_position_in_grid.x;
    const uint r0 = threadgroup_position_in_grid.y * RPY;
    const uint rcnt = min(RPY, ROWS - r0);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_row = lane / 8u;
    const uint k_lane = lane % 8u;
    const uint local_col = sg * 4u + sg_row;
    const uint col_sh = tg * 32u + local_col;

    const device uchar* wrow = (const device uchar*)shared_w + (size_t)col_sh * {w_stride}u;
    const device bfloat* srow = shared_s + (size_t)col_sh * DNG;
    const device bfloat* brow = shared_b + (size_t)col_sh * DNG;

    threadgroup bfloat sh_tg[RPY][32];
    float sh_res[RPY];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < RPY; ++j) sh_res[j] = 0.0f;

    for (uint g = k_lane; g < DNG; g += 8u) {{
        const float sc = float(srow[g]);
        const float bi = float(brow[g]);
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < {sub_cnt}u; ++sub) {{
            const uint k0 = g * {sg}u + sub * 8u;
            {dq}
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < RPY; ++j) {{
                if (j < rcnt) {{
                    const device bfloat* xc = shared_h + (size_t)(r0 + j) * DK + k0;
                    float acc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 8; ++i) acc += float(xc[i]) * w_dq[i];
                    sh_res[j] += acc;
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
        const bfloat gate_val = {factor_expr};
        const bfloat gated_shared = bfloat(float(gate_val) * float(sh_tg[sg][lane]));
        const bfloat block_out = bfloat(float(routed_value) + float(gated_shared));
        {write_code}
    }}
    """
    input_names = [
        "down_buf", "route_scores",
        "shared_h", "shared_w", "shared_s", "shared_b",
        "shared_factor",
    ]
    if use_gate_table:
        input_names.append("gate_table")
    if has_residual:
        input_names.extend(["hyper", "inject"])
    tag = f"res{hc}" if has_residual else "blk"
    gt_tag = "_gt" if use_gate_table else ""
    kernel = mx.fast.metal_kernel(
        name=f"mtplx_moe_grouped_reduce_{tag}{gt_tag}_m{m}_h{h}_k{tk}_si{si}_sb{sb}g{sg}" + kernel_suffix(dtype),
        input_names=input_names,
        output_names=["output"],
        header=specialize(_COMMON_HEADER, dtype),
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )
    return kernel, y_tiles


def reduce_shared_residual(
    down_buf: mx.array,
    route_scores: mx.array,
    shared_h: mx.array,
    shared_down: tuple[mx.array, mx.array, mx.array],
    shared_factor: mx.array,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
    *,
    shared_bits: int = 8,
    shared_group: int = 64,
    gate_tbl: Optional[mx.array] = None,
) -> mx.array:
    """Exact ``col_reduce_small`` + inline ``shared_down`` + optional hyper residual tail.

    When ``gate_tbl`` is supplied, ``shared_factor`` carries raw ``shared_logits``
    and the gate sigmoid is read from ``gate_tbl``; otherwise ``shared_factor``
    is used directly.  When ``hyper`` and ``inject`` are provided, returns
    ``hyper + (block_out * inject)`` reshaped to ``hyper.shape``; otherwise
    returns ``block_out`` of shape ``[M, H]``.
    """

    rows, top_k, hidden = int(down_buf.shape[0]), int(down_buf.shape[1]), int(down_buf.shape[2])
    shared_inter = int(shared_h.shape[-1])
    dtype = down_buf.dtype
    has_residual = hyper is not None and inject is not None
    hc_count = int(inject.shape[-1]) if has_residual else 1
    use_gate_table = gate_tbl is not None

    kernel, y_tiles = _reduce_shared_residual_kernel(
        rows,
        hidden,
        top_k,
        shared_inter,
        int(shared_bits),
        int(shared_group),
        hc_count,
        has_residual,
        use_gate_table,
        dtype,
    )
    inputs: list[mx.array] = [
        down_buf, route_scores, shared_h, *shared_down, shared_factor,
    ]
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


def _can_use_hybrid_down(
    packing: GroupedMoePacking,
    geom: GroupedMoeGeometry,
    dtype: Any,
    has_residual: bool,
) -> bool:
    """True when ``moe_shared.routed_down_shared`` can serve the down+residual stage."""

    if not has_residual or dtype != mx.bfloat16:
        return False
    if packing.routed_bits != 4 or packing.routed_group not in _packing.ROUTED_GROUPS:
        return False
    if packing.shared_bits not in _packing.SHARED_BITS or packing.shared_group != _packing.SHARED_GROUP:
        return False
    if geom.hidden % 8 != 0 or geom.inter % packing.routed_group != 0 or geom.shared_inter % 64 != 0:
        return False
    return True


def _resolve_down_mode(
    down_mode: str,
    rows: int,
    packing: GroupedMoePacking,
    geom: GroupedMoeGeometry,
    dtype: Any,
    has_residual: bool,
) -> str:
    """Select ``"grouped"`` or ``"hybrid"`` for the down + combine stage."""

    mode = str(down_mode).lower()
    if mode not in ("auto", "grouped", "hybrid"):
        raise ValueError(f"moe_grouped_verify: invalid down_mode={down_mode!r}")
    if mode == "grouped":
        return "grouped"
    can_hybrid = _can_use_hybrid_down(packing, geom, dtype, has_residual)
    if mode == "hybrid":
        if not can_hybrid:
            raise ValueError(
                f"moe_grouped_verify: hybrid down_mode is unsupported for {packing}, {geom}, {dtype}"
            )
        return "hybrid"
    # "auto": select the measured winner per regime on Apple Silicon:
    # - Q4 BF16 with residual, fast-path down (I % 512 == 0, e.g. 35B), and M <= 10:
    #   "hybrid" (4 launches, avoids down_buf round-trip when active Q4 down fits L2).
    # - Q8 routed (Optimized Quality), plain-path down (e.g. Flash-Next I=640),
    #   wide copy-window widths (M >= 11), FP16, or no-residual: "grouped" (5 launches).
    if can_hybrid and routed_uses_fast(geom.inter, geom.hidden, packing.routed_bits) and rows <= 10:
        return "hybrid"
    return "grouped"


def forward(
    block: Any,
    x: mx.array,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
    *,
    context: Optional[str] = None,
    down_mode: str = "auto",
) -> mx.array:
    """Run an MoE block (plus optional hyper-connection residual write) with expert coalescing.

    Accepts ``x`` of shape ``[..., M, H]`` (or ``[M, H]``).  Returns ``hyper +
    (block_out * inject)`` reshaped to ``hyper.shape`` when ``hyper`` and
    ``inject`` are supplied, else ``block_out`` reshaped to ``x.shape``.
    """

    hc_override = int(inject.shape[-1]) if (hyper is not None and inject is not None) else None
    geom = geometry_of(block, hc_count=hc_override)
    packing = packing_of(block)
    dtype = x.dtype
    rows = int(x.size // geom.hidden)
    flat_x = x.reshape(rows, geom.hidden)
    silu_tbl, gate_tbl = _tables_for_context(dtype, context)

    routed = block.switch_mlp
    shared = block.shared_expert
    router_pack = (block.gate.weight, block.gate.scales, block.gate.biases)
    sgate_pack = (
        block.shared_expert_gate.weight,
        block.shared_expert_gate.scales,
        block.shared_expert_gate.biases,
    )
    sgu_pack = (shared.gu_weight, shared.gu_scales, shared.gu_biases)
    rdown_pack = (routed.down_proj.weight, routed.down_proj.scales, routed.down_proj.biases)
    sdown_pack = (shared.down_proj.weight, shared.down_proj.scales, shared.down_proj.biases)

    # Launch 1: router logits + shared gate logit + shared gate/up + SwiGLU.
    logits, shared_logits, shared_h = route_logits_shared(
        flat_x, router_pack, sgate_pack, sgu_pack, silu_tbl, packing=packing, geom=geom
    )

    # Launch 2: fused softmax + stable top-K + renorm + shared gate + CSR expert grouping.
    expert_ids, route_scores, shared_factor, groups = route_tail_grouped(
        logits,
        shared_logits,
        gate_tbl,
        top_k=geom.top_k,
        norm_topk_prob=geom.norm_topk_prob,
    )

    # Launch 3: coalesced paired routed gate/up + SwiGLU.
    routed_h = grouped_routed_glu(
        flat_x,
        routed.gu_weight,
        routed.gu_scales,
        routed.gu_biases,
        groups,
        top_k=geom.top_k,
        bits=packing.routed_bits,
        group_size=packing.routed_group,
        silu_tbl=silu_tbl,
    )

    has_residual = hyper is not None and inject is not None
    chosen = getattr(block, _DOWN_MODE_ATTR, None) if down_mode == "auto" else None
    resolved = _resolve_down_mode(
        chosen or down_mode, rows, packing, geom, dtype, has_residual
    )

    if resolved == "hybrid":
        out = _shared.routed_down_shared(
            routed_h,
            rdown_pack,
            expert_ids,
            route_scores,
            shared_h,
            sdown_pack,
            shared_factor,
            hyper,
            inject,
            packing=_packing.ExpertPacking(packing.routed_group, packing.shared_bits),
        )
        launch_cuts.engaged(CUT)
        return out

    # Launch 4: coalesced routed down projection.
    down_buf = grouped_routed_down(
        routed_h,
        routed.down_proj.weight,
        routed.down_proj.scales,
        routed.down_proj.biases,
        groups,
        bits=packing.routed_bits,
        group_size=packing.routed_group,
    )

    # Launch 5: coalesced stride-8 weighted reduce + inline shared down + residual write.
    out = reduce_shared_residual(
        down_buf,
        route_scores,
        shared_h,
        sdown_pack,
        shared_factor,
        hyper if has_residual else None,
        inject if has_residual else None,
        shared_bits=packing.shared_bits,
        shared_group=packing.shared_group,
    )
    launch_cuts.engaged(CUT)
    return out if has_residual else out.reshape(*x.shape)


def _stock_block_forward(
    block: Any,
    x: mx.array,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
) -> mx.array:
    from mtplx.models.qwen4_exp import SparseMoeBlock, _hyper_residual_write

    block_out = SparseMoeBlock.__call__(block, x)
    if hyper is not None and inject is not None:
        return _hyper_residual_write(hyper, block_out, inject)
    return block_out


def _run_in_context(context: str, fn, *args):
    from mtplx.attention_context import attention_phase
    from mtplx.compile_state import compiled_step_body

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


def install(
    layers,
    *,
    rows: tuple[int, ...] = (4,),
    down_mode: str = "auto",
) -> dict[str, Any]:
    """Validate and self-check each layer's own packs, binding passing layers."""

    layers_t = tuple(layers)
    report: dict[str, Any] = {
        "cut": CUT,
        "layers": len(layers_t),
        "bound": 0,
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
                hyper = mx.random.normal((1, int(m), geom.hc_count * geom.hidden), key=keys[1]).astype(dtype)
                inject = mx.random.normal((1, int(m), geom.hc_count), key=keys[2]).astype(dtype)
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
            report["bound"] += 1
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
    return None


launch_cuts.register(
    CUT,
    "A",
    "expert-coalesced MoE verify kernels (each active expert weight read once per chunk)",
    _probe,
)


__all__ = [
    "BARE_SPEED",
    "CUT",
    "ExpertGroups",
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
    "forward",
    "gate_table",
    "geometry_of",
    "group_expert_pairs",
    "grouped_routed_down",
    "grouped_routed_glu",
    "install",
    "packing_of",
    "reduce_shared_residual",
    "reset_state",
    "route_logits_shared",
    "route_tail_grouped",
    "routed_uses_fast",
    "serves",
    "silu_table",
    "supported",
]
