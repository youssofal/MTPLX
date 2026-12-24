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

"""The shared expert inside the two launches around it (launch cut ``moe_shared``, class A).

At the verify width an expert block is seven launches: router logits, router
tail, routed gate+up, the shared expert's gate+up product, its activation, its
down product, and the routed-down kernel that sums everything into the
streams.  The three in the middle are small (a 1,280 x 2,560 and a 2,560 x 640
8-bit product and a 640-wide activation, 12.7, 9.2 and 2.5 microseconds of GPU
time on the real pack): most of each is its launch.  Here they ride on their
neighbours:

* the gate+up product and the activation join the router-logits launch: same
  input rows, and the same 8-bit group-64 product that kernel already computes
  row for row the way MLX's own kernel does;
* the down product joins the routed-down launch, as a third pass of the
  threadgroup that already owns those four outputs.

Four launches a block.

EXACTNESS.  Bit for bit with the seven-launch form:

* the router rows are the shipped router-logits source, unchanged, in the same
  threadgroups;
* a shared gate or up row is accumulated with the same statements, lane for
  lane (8 lanes a row, each owning every eighth group of 64 weights,
  dequantized eight at a time, a three-step shuffle ladder), so it rounds where
  MLX's product rounds;
* the activation is not evaluated: ``silu(gate)`` is read from a table holding
  the live lowering's own result at every 16-bit input, and its product with
  ``up`` is exact in float32 and rounded once, as the fused multiply rounds it;
* the down row uses the same statements at 640 inputs (10 groups; lanes 0 and 1
  own two groups, the others one).

Nothing here is trusted from argument alone.  ``_probe`` checks the table at
all 65,536 inputs and both kernels against MLX's products on random packs at
the real shapes; ``install`` repeats the check on every layer's own packs
before a layer is bound.  A layer that fails keeps the seven launches.

Scope: the 4-row expert lane (``mtplx/qwen4_m4_stage3.py``) with the router
kernels on, which is where the neighbours exist.  Text and image turns take
the same expert lane.  Both shipped packings (``expert_packing``): Optimized
Speed's 8-bit shared expert, whose kernels are the sources above, and Bare
Speed's 4-bit one, whose kernels are the same sources with each 8-bit decode
replaced by the decode ``qmv_wide_impl`` applies to a 4-bit group of 64 (two
values a byte, low nibble first, at ``{s, s / 16}``), the product rows then
accumulated by the same statements.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, NamedTuple, Optional

import mlx.core as mx

from mtplx.kernels import expert_packing as _packing
from mtplx.kernels import gdn_conv_norm, launch_cuts
from mtplx.kernels import qwen4_m4_route as _route
from mtplx.kernels import qwen4_m4_routed_down as _down
from mtplx.kernels import qwen4_m4_stage3 as _stage3_k
from mtplx.kernels.qwen4_stream_dtype import (
    SUPPORTED_STREAM_DTYPES,
    check_stream_dtype,
    kernel_suffix,
    specialize,
)

CUT = "moe_shared"

ROWS = 4
TOP_K = 10
HIDDEN = 2560
INTERMEDIATE = 640
GROUP_SIZE = 64
BITS = 8
ROUTER_BLOCKS = (_route.NTOT + _route.ROWS_PER_TG - 1) // _route.ROWS_PER_TG  # 65
PAIR_BLOCKS = INTERMEDIATE // _route.ROWS_PER_TG  # 80

_ATTR = "_mtplx_moe_shared"
_PACKING_ATTR = "_mtplx_moe_shared_packing"
_GEOM_ATTR = "_mtplx_moe_shared_geom"


class MoeGeometry(NamedTuple):
    """Dynamic MoE block geometry for ``moe_shared`` and ``moe_rows``."""

    hidden: int = HIDDEN
    num_experts: int = _route.NUM_EXPERTS
    top_k: int = TOP_K
    inter: int = INTERMEDIATE
    shared_inter: int = INTERMEDIATE
    hc_count: int = 4


DEFAULT_GEOMETRY = MoeGeometry()


def router_blocks_for(num_experts: int) -> int:
    ntot = int(num_experts) + 1
    return (ntot + _route.ROWS_PER_TG - 1) // _route.ROWS_PER_TG


def pair_blocks_for(intermediate: int) -> int:
    return int(intermediate) // _route.ROWS_PER_TG


def shared_simdgroup_for(top_k: int) -> int:
    return _stage3_k.routed_down_parallel_simdgroups(int(top_k))


def down_threads_for(top_k: int) -> int:
    return 32 * (shared_simdgroup_for(top_k) + 1)


@lru_cache(maxsize=None)
def route_tail_kernel(
    dtype: Any = mx.bfloat16,
    *,
    num_experts: int = _route.NUM_EXPERTS,
    top_k: int = TOP_K,
):
    """Return the compiled route-tail kernel for any supported ``(num_experts, top_k)``."""

    e, k = int(num_experts), int(top_k)
    if (e, k) == (_route.NUM_EXPERTS, _route.TOP_K):
        return _route.tail_kernel(dtype)
    body = _route.tail_source(num_experts=e, top_k=k)[len(_route._TAIL_HEADER) :]
    return mx.fast.metal_kernel(
        name=f"mtplx_qwen4_m4_route_tail_e{e}_k{k}" + kernel_suffix(dtype),
        input_names=["logits", "shared_logits"],
        output_names=["expert_ids", "route_scores", "shared_factor"],
        header=specialize(_route._TAIL_HEADER, dtype),
        source=specialize(body, dtype),
        ensure_row_contiguous=True,
    )


def geometry_of(
    block: Any,
    layer: Any = None,
    *,
    hc_count: Optional[int] = None,
) -> MoeGeometry:
    """Read ``MoeGeometry`` from a block (cached on ``_GEOM_ATTR`` once bound)."""

    recorded = getattr(block, _GEOM_ATTR, None)
    if isinstance(recorded, MoeGeometry):
        if hc_count is not None and int(hc_count) != recorded.hc_count:
            return recorded._replace(hc_count=int(hc_count))
        return recorded
    shared = getattr(block, "shared_expert", None)
    routed = getattr(block, "switch_mlp", None)
    gate = getattr(block, "gate", None)
    routed_gu = getattr(routed, "gu_weight", None)
    shared_gu = getattr(shared, "gu_weight", None)
    shared_bits = int(getattr(shared, "bits", BITS))
    shared_per_word = 32 // shared_bits if shared_bits in _packing.SHARED_BITS else 4
    if routed_gu is not None:
        routed_bits = int(getattr(routed, "bits", BITS))
        routed_per_word = 32 // routed_bits if routed_bits in (2, 4, 8) else 8
        hidden = int(routed_gu.shape[2]) * routed_per_word
        inter = int(routed_gu.shape[1]) // 2
    elif shared_gu is not None:
        hidden = int(shared_gu.shape[1]) * shared_per_word
        inter = int(shared_gu.shape[0]) // 2
    elif gate is not None and getattr(gate, "weight", None) is not None:
        gate_bits = int(getattr(gate, "bits", BITS))
        hidden = int(gate.weight.shape[1]) * (32 // gate_bits)
        inter = INTERMEDIATE
    else:
        hidden = HIDDEN
        inter = INTERMEDIATE
    shared_inter = int(shared_gu.shape[0]) // 2 if shared_gu is not None else inter
    if hasattr(block, "num_experts"):
        num_experts = int(block.num_experts)
    elif gate is not None and getattr(gate, "weight", None) is not None:
        num_experts = int(gate.weight.shape[0])
    else:
        num_experts = _route.NUM_EXPERTS
    top_k = int(getattr(block, "top_k", TOP_K))
    if hc_count is not None:
        hc = int(hc_count)
    else:
        hc = int(getattr(getattr(layer, "mlp_hyper_connection", None), "hc_count", 4))
    return MoeGeometry(
        hidden=hidden,
        num_experts=num_experts,
        top_k=top_k,
        inter=inter,
        shared_inter=shared_inter,
        hc_count=hc,
    )


def _edit(source: str, edits, what: str) -> str:
    for before, after in edits:
        if source.count(before) != 1:
            raise RuntimeError(f"moe_shared: the {what} source changed; an edit no longer applies once")
        source = source.replace(before, after)
    return source

# ---------------------------------------------------------------------------
# Kernel 1: router logits (the shipped source, in its own threadgroups) and,
# in 80 more threadgroups, the shared expert's gate and up rows as pairs with
# the activation applied.
# ---------------------------------------------------------------------------

_PAIR_SOURCE = """
        constexpr int SK = 2560;
        constexpr int SGS = 64;
        constexpr int SNG = SK / SGS;                // 40 groups a row
        constexpr int SSUB = 8;
        constexpr int SKLANES = 8;
        constexpr int SVECS = 4;
        constexpr int SI = 640;                      // pairs: gate row p, up row SI + p
        constexpr int SVL = VEC_LANES;
        constexpr int SRV = SVECS / SVL;             // vectors per lane
        constexpr int SPR = SKLANES * SVL;           // threads per pair
        constexpr int SPS = 32 / SPR;                // pairs per simdgroup

        const uint s_sgid = simdgroup_index_in_threadgroup;
        const uint s_slid = thread_index_in_simdgroup;
        const int s_row_in_tg = int(s_sgid) * SPS + int(s_slid) / SPR;
        const int s_rem = int(s_slid) % SPR;
        const int s_v_lane = s_rem / SKLANES;
        const int s_k_lane = s_rem % SKLANES;
        const int pair = int(moe_block - ROUTER_BLOCKS) * 8 + s_row_in_tg;

        const device uchar* gate_row =
            (const device uchar*)gu_weights + (size_t)pair * SK;
        const device uchar* up_row =
            (const device uchar*)gu_weights + (size_t)(SI + pair) * SK;
        const device bfloat* gate_srow = gu_scales + (size_t)pair * SNG;
        const device bfloat* gate_brow = gu_biases + (size_t)pair * SNG;
        const device bfloat* up_srow = gu_scales + (size_t)(SI + pair) * SNG;
        const device bfloat* up_brow = gu_biases + (size_t)(SI + pair) * SNG;

        float gate_result[SRV];
        float up_result[SRV];
        #pragma clang loop unroll(full)
        for (int j = 0; j < SRV; ++j) {
            gate_result[j] = 0.0f;
            up_result[j] = 0.0f;
        }

        // Each row exactly as the router rows above accumulate theirs.
        for (int g = s_k_lane; g < SNG; g += SKLANES) {
            const float gate_scale = float(gate_srow[g]);
            const float gate_bias = float(gate_brow[g]);
            const float up_scale = float(up_srow[g]);
            const float up_bias = float(up_brow[g]);
            #pragma clang loop unroll(full)
            for (int sc = 0; sc < SGS / SSUB; ++sc) {
                const int k0 = g * SGS + sc * SSUB;
                const device uchar* gate_wc = gate_row + k0;
                const device uchar* up_wc = up_row + k0;
                float gate_dq[SSUB];
                float up_dq[SSUB];
                #pragma clang loop unroll(full)
                for (int i = 0; i < SSUB; ++i) {
                    gate_dq[i] = float(gate_scale * gate_wc[i] + gate_bias);
                }
                #pragma clang loop unroll(full)
                for (int i = 0; i < SSUB; ++i) {
                    up_dq[i] = float(up_scale * up_wc[i] + up_bias);
                }
                #pragma clang loop unroll(full)
                for (int j = 0; j < SRV; ++j) {
                    const int v = s_v_lane * SRV + j;
                    const device bfloat* xc = x + (size_t)v * SK + k0;
                    float gate_acc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < SSUB; ++i) {
                        gate_acc += float(xc[i]) * gate_dq[i];
                    }
                    gate_result[j] += gate_acc;
                    float up_acc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < SSUB; ++i) {
                        up_acc += float(xc[i]) * up_dq[i];
                    }
                    up_result[j] += up_acc;
                }
            }
        }

        #pragma clang loop unroll(full)
        for (int j = 0; j < SRV; ++j) {
            gate_result[j] += simd_shuffle_down(gate_result[j], 4);
            gate_result[j] += simd_shuffle_down(gate_result[j], 2);
            gate_result[j] += simd_shuffle_down(gate_result[j], 1);
            up_result[j] += simd_shuffle_down(up_result[j], 4);
            up_result[j] += simd_shuffle_down(up_result[j], 2);
            up_result[j] += simd_shuffle_down(up_result[j], 1);
        }

        if (s_k_lane == 0) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < SRV; ++j) {
                const int v = s_v_lane * SRV + j;
                // Both products round to the element type where MLX stores
                // them; silu(gate) is the lowering's own value, from the table.
                const bfloat gate_value = bfloat(gate_result[j]);
                const bfloat up_value = bfloat(up_result[j]);
                const float silu = float(silu_table[as_type<ushort>(gate_value)]);
                shared_h[(size_t)v * SI + pair] = bfloat(silu * float(up_value));
            }
        }
"""


_PAIR_Q4_EDITS = (
    (
        "(const device uchar*)gu_weights + (size_t)pair * SK;",
        "(const device uchar*)gu_weights + (size_t)pair * (SK / 2);",
    ),
    (
        "(const device uchar*)gu_weights + (size_t)(SI + pair) * SK;",
        "(const device uchar*)gu_weights + (size_t)(SI + pair) * (SK / 2);",
    ),
    (
        """                const device uchar* gate_wc = gate_row + k0;
                const device uchar* up_wc = up_row + k0;
                float gate_dq[SSUB];
                float up_dq[SSUB];
                #pragma clang loop unroll(full)
                for (int i = 0; i < SSUB; ++i) {
                    gate_dq[i] = float(gate_scale * gate_wc[i] + gate_bias);
                }
                #pragma clang loop unroll(full)
                for (int i = 0; i < SSUB; ++i) {
                    up_dq[i] = float(up_scale * up_wc[i] + up_bias);
                }
""",
        """                const device uchar* gate_wc = gate_row + k0 / 2;
                const device uchar* up_wc = up_row + k0 / 2;
                float gate_dq[SSUB];
                float up_dq[SSUB];
                // dequantize<float, 8, 4>: two values a byte at {s, s / 16}
                const float gate_sc4[2] = {gate_scale, gate_scale / 16.0f};
                const float up_sc4[2] = {up_scale, up_scale / 16.0f};
                #pragma clang loop unroll(full)
                for (int i = 0; i < SSUB / 2; ++i) {
                    gate_dq[2 * i] = float(gate_sc4[0] * (gate_wc[i] & 0x0f) + gate_bias);
                    gate_dq[2 * i + 1] = float(gate_sc4[1] * (gate_wc[i] & 0xf0) + gate_bias);
                }
                #pragma clang loop unroll(full)
                for (int i = 0; i < SSUB / 2; ++i) {
                    up_dq[2 * i] = float(up_sc4[0] * (up_wc[i] & 0x0f) + up_bias);
                    up_dq[2 * i + 1] = float(up_sc4[1] * (up_wc[i] & 0xf0) + up_bias);
                }
""",
    ),
)


def _check_shared_bits(shared_bits: int) -> int:
    if int(shared_bits) not in _packing.SHARED_BITS:
        raise ValueError(f"moe_shared: shared bits {shared_bits} is not one of {_packing.SHARED_BITS}")
    return int(shared_bits)


def pair_source(
    shared_bits: int = 8,
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    intermediate: int = INTERMEDIATE,
) -> str:
    """The shared gate and up rows' source at the shared expert's width (8: the shipped text)."""

    base = _PAIR_SOURCE if _check_shared_bits(shared_bits) == 8 else _edit(_PAIR_SOURCE, _PAIR_Q4_EDITS, "shared gate and up rows")
    r, h, i = int(rows), int(hidden), int(intermediate)
    if (r, h, i) == (ROWS, HIDDEN, INTERMEDIATE):
        return base
    edits = []
    if h != HIDDEN:
        edits.append(("constexpr int SK = 2560;", f"constexpr int SK = {h};"))
    if i != INTERMEDIATE:
        edits.append(("constexpr int SI = 640;", f"constexpr int SI = {i};"))
    if r != ROWS:
        edits.append(("constexpr int SVECS = 4;", f"constexpr int SVECS = {r};"))
    return _edit(base, tuple(edits), "shared gate and up rows")


def logits_shared_source(
    shared_bits: int = 8,
    *,
    rows: int = ROWS,
    hidden: int = HIDDEN,
    num_experts: int = _route.NUM_EXPERTS,
    intermediate: int = INTERMEDIATE,
) -> str:
    """Kernel 1's body: the shipped router source, then the pair rows."""

    r, h, e, i = int(rows), int(hidden), int(num_experts), int(intermediate)
    r_blocks = router_blocks_for(e)
    if (r, h, e) == (ROWS, HIDDEN, _route.NUM_EXPERTS):
        router_body = _route.logits_body(shared_bits)
    else:
        router_body = _route.logits_source(
            shared_bits, rows=r, hidden=h, num_experts=e, group_size=GROUP_SIZE
        )[len(_route._LOGITS_HEADER) :]
    return (
        f"""
    constexpr uint ROUTER_BLOCKS = {r_blocks}u;
    const uint moe_block = threadgroup_position_in_grid.x;
    if (moe_block < ROUTER_BLOCKS) {{
"""
        + router_body
        + """
    } else {
"""
        + pair_source(shared_bits, rows=r, hidden=h, intermediate=i)
        + """
    }
"""
    )


def _bits_suffix(shared_bits: int) -> str:
    return "" if _check_shared_bits(shared_bits) == 8 else f"_s{int(shared_bits)}"


@lru_cache(maxsize=None)
def _logits_shared_kernel(
    shared_bits: int = 8,
    *,
    hidden: int = HIDDEN,
    num_experts: int = _route.NUM_EXPERTS,
    intermediate: int = INTERMEDIATE,
    dtype: Any = mx.bfloat16,
):
    dtype = check_stream_dtype(dtype, "moe_shared")
    h, e, i = int(hidden), int(num_experts), int(intermediate)
    geom_suffix = "" if (h, e, i) == (HIDDEN, _route.NUM_EXPERTS, INTERMEDIATE) else f"_h{h}_e{e}_i{i}"
    return mx.fast.metal_kernel(
        name="mtplx_moe_route_logits_shared" + _bits_suffix(shared_bits) + geom_suffix + kernel_suffix(dtype),
        input_names=[
            "x",
            "router_weights",
            "router_scales",
            "router_biases",
            "gate_weights",
            "gate_scales",
            "gate_biases",
            "gu_weights",
            "gu_scales",
            "gu_biases",
            "silu_table",
        ],
        output_names=["logits", "shared_logits", "shared_h"],
        header=specialize(_route._LOGITS_HEADER, dtype),
        source=specialize(
            logits_shared_source(shared_bits, hidden=h, num_experts=e, intermediate=i),
            dtype,
        ),
        ensure_row_contiguous=True,
    )


def logits_shared_geometry(
    vec_lanes: int,
    *,
    num_experts: int = _route.NUM_EXPERTS,
    intermediate: int = INTERMEDIATE,
):
    threads = _route.ROWS_PER_TG * _route.K_LANES * int(vec_lanes)
    total_blocks = router_blocks_for(num_experts) + pair_blocks_for(intermediate)
    return ((threads * total_blocks, 1, 1), (threads, 1, 1))


def route_shared(
    x,
    router,
    gate,
    gu,
    table,
    *,
    vec_lanes: int,
    shared_bits: int = 8,
    hidden: Optional[int] = None,
    num_experts: Optional[int] = None,
    top_k: int = TOP_K,
    intermediate: Optional[int] = None,
):
    """``(expert_ids, route_scores, shared_factor, shared_h)`` in two launches.

    ``router``, ``gate`` and ``gu`` are ``(weight, scales, biases)`` of the
    router, the shared-expert gate and the shared expert's fused gate+up pack;
    ``shared_bits`` is the width of the last two.
    """

    dtype = check_stream_dtype(x.dtype, "moe_shared")
    rows = int(x.shape[0])
    h = int(x.shape[-1]) if hidden is None else int(hidden)
    e = int(router[0].shape[0]) if num_experts is None else int(num_experts)
    i = int(gu[0].shape[0]) // 2 if intermediate is None else int(intermediate)
    k = int(top_k)
    grid, threadgroup = logits_shared_geometry(
        vec_lanes, num_experts=e, intermediate=i
    )
    logits, shared_logits, shared_h = _logits_shared_kernel(
        int(shared_bits), hidden=h, num_experts=e, intermediate=i, dtype=dtype
    )(
        inputs=[x, *router, *gate, *gu, table],
        template=[("VEC_LANES", int(vec_lanes))],
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[(rows, e), (rows,), (rows, i)],
        output_dtypes=[dtype, dtype, dtype],
    )
    tail_grid, tail_threadgroup = _route.tail_geometry(rows=rows, num_experts=e)
    expert_ids, route_scores, shared_factor = route_tail_kernel(
        logits.dtype, num_experts=e, top_k=k
    )(
        inputs=[logits, shared_logits],
        grid=tail_grid,
        threadgroup=tail_threadgroup,
        output_shapes=[(rows, k), (rows, k), (rows,)],
        output_dtypes=[mx.uint32, dtype, dtype],
    )
    return expert_ids, route_scores, shared_factor, shared_h


# ---------------------------------------------------------------------------
# Kernel 2: the shipped routed-down kernel with the shared expert's down
# product as a third pass.  Its source is the shipped one with three edits,
# each checked to apply exactly once.
# ---------------------------------------------------------------------------

#: The shared pass has its own simdgroup, the sixth of the threadgroup: the
#: five that own the ten routed slots keep their two passes and the shared
#: product runs beside them instead of after them, so the threadgroup is not
#: held any longer than the shipped kernel holds it.
SHARED_SIMDGROUP = _down.PARALLEL_SIMDGROUPS  # 5: the first one past the routed five
THREADS = 32 * (_down.PARALLEL_SIMDGROUPS + 1)

_SHARED_PASS = """
    if (simd_group == SHARED_SIMDGROUP) {
        // The shared expert's down product for these four outputs: the 8-bit
        // group-64 product at 640 inputs, one output per lane octet.
        constexpr int DK = 640;
        constexpr int DGS = 64;
        constexpr int DNG = DK / DGS;                // 10 groups a row
        constexpr int DSUB = 8;
        constexpr int DKLANES = 8;
        const int d_out = int(lane) / DKLANES;
        const int d_k_lane = int(lane) % DKLANES;
        const size_t d_column = (size_t)(output_base + uint(d_out));
        const device uchar* d_wrow =
            (const device uchar*)shared_weights + d_column * DK;
        const device bfloat* d_srow = shared_scales + d_column * DNG;
        const device bfloat* d_brow = shared_biases + d_column * DNG;
        const device bfloat* d_x = shared_h + (size_t)row * DK;
        float d_result = 0.0f;
        for (int g = d_k_lane; g < DNG; g += DKLANES) {
            const float d_scale = float(d_srow[g]);
            const float d_bias = float(d_brow[g]);
            #pragma clang loop unroll(full)
            for (int sc = 0; sc < DGS / DSUB; ++sc) {
                const int k0 = g * DGS + sc * DSUB;
                const device uchar* d_wc = d_wrow + k0;
                float d_dq[DSUB];
                #pragma clang loop unroll(full)
                for (int i = 0; i < DSUB; ++i) {
                    d_dq[i] = float(d_scale * d_wc[i] + d_bias);
                }
                const device bfloat* d_xc = d_x + k0;
                float d_acc = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < DSUB; ++i) {
                    d_acc += float(d_xc[i]) * d_dq[i];
                }
                d_result += d_acc;
            }
        }
        d_result += simd_shuffle_down(d_result, 4);
        d_result += simd_shuffle_down(d_result, 2);
        d_result += simd_shuffle_down(d_result, 1);
        if (d_k_lane == 0) {
            shared_dots[d_out] = d_result;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""

_DOWN_EDITS = (
    (
        "threadgroup float dots[TOP_K][OUTPUTS_PER_SIMD];",
        "threadgroup float dots[TOP_K][OUTPUTS_PER_SIMD];\n"
        "    threadgroup float shared_dots[OUTPUTS_PER_SIMD];\n"
        f"    constexpr uint SHARED_SIMDGROUP = {SHARED_SIMDGROUP}u;",
    ),
    # The routed passes belong to the five routed simdgroups only.
    (
        "    for (uint pass = 0; pass < TOP_K / 5; ++pass) {\n",
        "    for (uint pass = 0; pass < (simd_group < SHARED_SIMDGROUP ? TOP_K / 5 : 0u); ++pass) {\n",
    ),
    ("    threadgroup_barrier(mem_flags::mem_threadgroup);\n", _SHARED_PASS),
    (
        "float(shared_factor[row]) * float(shared_down[index])",
        # MLX stores the product as the element type; so does this.
        "float(shared_factor[row]) * float(bfloat(shared_dots[out]))",
    ),
)


_SHARED_PASS_Q4_EDITS = (
    (
        """        // The shared expert's down product for these four outputs: the 8-bit
        // group-64 product at 640 inputs, one output per lane octet.""",
        """        // The shared expert's down product for these four outputs: the 4-bit
        // group-64 product at 640 inputs, one output per lane octet.""",
    ),
    (
        "(const device uchar*)shared_weights + d_column * DK;",
        "(const device uchar*)shared_weights + d_column * (DK / 2);",
    ),
    (
        """                const device uchar* d_wc = d_wrow + k0;
                float d_dq[DSUB];
                #pragma clang loop unroll(full)
                for (int i = 0; i < DSUB; ++i) {
                    d_dq[i] = float(d_scale * d_wc[i] + d_bias);
                }
""",
        """                const device uchar* d_wc = d_wrow + k0 / 2;
                float d_dq[DSUB];
                // dequantize<float, 8, 4>: two values a byte at {s, s / 16}
                const float d_sc4[2] = {d_scale, d_scale / 16.0f};
                #pragma clang loop unroll(full)
                for (int i = 0; i < DSUB / 2; ++i) {
                    d_dq[2 * i] = float(d_sc4[0] * (d_wc[i] & 0x0f) + d_bias);
                    d_dq[2 * i + 1] = float(d_sc4[1] * (d_wc[i] & 0xf0) + d_bias);
                }
""",
    ),
)


def shared_pass(shared_bits: int = 8, *, shared_inter: int = INTERMEDIATE) -> str:
    """The routed-down kernel's shared pass at the shared expert's width (8: the shipped text)."""

    base = _SHARED_PASS if _check_shared_bits(shared_bits) == 8 else _edit(_SHARED_PASS, _SHARED_PASS_Q4_EDITS, "shared down pass")
    si = int(shared_inter)
    if si == INTERMEDIATE:
        return base
    return _edit(base, (("constexpr int DK = 640;", f"constexpr int DK = {si};"),), "shared down pass")


def down_edits(
    shared_bits: int = 8,
    *,
    top_k: int = TOP_K,
    shared_inter: int = INTERMEDIATE,
):
    """``_DOWN_EDITS`` with the shared pass at the shared expert's width."""

    tk, si = int(top_k), int(shared_inter)
    sp = shared_pass(shared_bits, shared_inter=si)
    if tk == TOP_K and si == INTERMEDIATE:
        return tuple(
            (before, sp if after is _SHARED_PASS else after)
            for before, after in _DOWN_EDITS
        )
    psg = shared_simdgroup_for(tk)
    return (
        (
            "threadgroup float dots[TOP_K][OUTPUTS_PER_SIMD];",
            "threadgroup float dots[TOP_K][OUTPUTS_PER_SIMD];\n"
            "    threadgroup float shared_dots[OUTPUTS_PER_SIMD];\n"
            f"    constexpr uint SHARED_SIMDGROUP = {psg}u;",
        ),
        (
            f"    for (uint pass = 0; pass < TOP_K / {psg}; ++pass) {{\n",
            f"    for (uint pass = 0; pass < (simd_group < SHARED_SIMDGROUP ? TOP_K / {psg} : 0u); ++pass) {{\n",
        ),
        ("    threadgroup_barrier(mem_flags::mem_threadgroup);\n", sp),
        (
            "float(shared_factor[row]) * float(shared_down[index])",
            "float(shared_factor[row]) * float(bfloat(shared_dots[out]))",
        ),
    )


def routed_down_shared_source(
    shared_bits: int = 8,
    *,
    top_k: int = TOP_K,
    k: int = INTERMEDIATE,
    hidden: int = HIDDEN,
    shared_inter: Optional[int] = None,
    hc_count: int = 4,
) -> str:
    tk, ki, h, hc = int(top_k), int(k), int(hidden), int(hc_count)
    si = ki if shared_inter is None else int(shared_inter)
    base = _stage3_k.routed_down_parallel_body(
        top_k=tk, k=ki, hidden=h, hc_count=hc, residual=True
    )
    return _edit(base, down_edits(shared_bits, top_k=tk, shared_inter=si), "routed-down")


@lru_cache(maxsize=None)
def _routed_down_shared_kernel(
    routed_group: int = 32,
    shared_bits: int = 8,
    *,
    hidden: int = HIDDEN,
    top_k: int = TOP_K,
    k: int = INTERMEDIATE,
    shared_inter: int = INTERMEDIATE,
    hc_count: int = 4,
    dtype: Any = mx.bfloat16,
):
    dtype = check_stream_dtype(dtype, "moe_shared")
    packing = _packing.ExpertPacking(int(routed_group), int(shared_bits))
    h, tk, ki, si, hc = int(hidden), int(top_k), int(k), int(shared_inter), int(hc_count)
    is_default = (h, tk, ki, si, hc) == (HIDDEN, TOP_K, INTERMEDIATE, INTERMEDIATE, 4)
    geom_suffix = "" if is_default else f"_h{h}_k{tk}_d{ki}_si{si}_hc{hc}"
    return mx.fast.metal_kernel(
        name="mtplx_moe_routed_down_shared_residual_tail" + _packing.suffix(packing) + geom_suffix + kernel_suffix(dtype),
        input_names=[
            "routed_h",
            "weights",
            "scales",
            "biases",
            "expert_ids",
            "route_scores",
            "shared_h",
            "shared_weights",
            "shared_scales",
            "shared_biases",
            "shared_factor",
            "hyper",
            "inject",
        ],
        output_names=["output"],
        header=specialize(
            _stage3_k.routed_down_header(
                packing.routed_group, rows=ROWS, top_k=tk, k=ki, hidden=h
            ),
            dtype,
        ),
        source=specialize(
            routed_down_shared_source(
                packing.shared_bits, top_k=tk, k=ki, hidden=h, shared_inter=si, hc_count=hc
            ),
            dtype,
        ),
        ensure_row_contiguous=True,
    )


def routed_down_shared(
    routed_h,
    down,
    expert_ids,
    route_scores,
    shared_h,
    shared_down,
    shared_factor,
    hyper,
    inject,
    packing: _packing.ExpertPacking = _packing.OPTIMIZED_SPEED,
):
    """The streams after the block: routed sum, shared expert, inject, residual.

    ``down`` and ``shared_down`` are ``(weight, scales, biases)`` of the routed
    and the shared down packs, packed as ``packing`` says.
    """

    dtype = check_stream_dtype(hyper.dtype, "moe_shared")
    rows = int(routed_h.shape[0])
    top_k = int(routed_h.shape[1])
    k = int(routed_h.shape[2])
    shared_inter = int(shared_h.shape[-1])
    hc_count = int(inject.shape[-1])
    hidden = int(hyper.shape[-1]) // hc_count
    threads = down_threads_for(top_k)
    grid, threadgroup = ((hidden // 4 * threads, rows, 1), (threads, 1, 1))
    (output,) = _routed_down_shared_kernel(
        int(packing.routed_group),
        int(packing.shared_bits),
        hidden=hidden,
        top_k=top_k,
        k=k,
        shared_inter=shared_inter,
        hc_count=hc_count,
        dtype=dtype,
    )(
        inputs=[
            routed_h,
            *down,
            expert_ids,
            route_scores,
            shared_h,
            *shared_down,
            shared_factor,
            hyper,
            inject,
        ],
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[(rows, hc_count * hidden)],
        output_dtypes=[dtype],
    )
    return output.reshape(*hyper.shape)


# ---------------------------------------------------------------------------
# The activation table, and the stock forms the kernels are checked against.
# ---------------------------------------------------------------------------


def _stock_activation(gate: mx.array, up: mx.array) -> mx.array:
    import mlx.nn as nn

    return nn.silu(gate) * up


def _all_values(dtype: Any = mx.bfloat16) -> mx.array:
    dtype = check_stream_dtype(dtype, "moe_shared")
    return mx.view(mx.arange(1 << 16, dtype=mx.uint32).astype(mx.uint16), dtype)


@lru_cache(maxsize=4)
def silu_table(compiled: bool, dtype: Any = mx.bfloat16) -> mx.array:
    """``silu(gate)`` as the block's activation computes it, at every 16-bit input of ``dtype``.

    Made by the activation itself with ``up`` at one.  ``compiled`` picks the
    lowering inside a compiled step (the two operations fuse); the other is the
    eager one.
    """

    dtype = check_stream_dtype(dtype, "moe_shared")
    values = _all_values(dtype)
    ones = mx.ones((1 << 16,), dtype=dtype)
    fn = mx.compile(_stock_activation) if compiled else _stock_activation
    table = fn(values, ones)
    mx.eval(table)
    return table


@lru_cache(maxsize=2)
def _tables_agree(dtype: Any = mx.bfloat16) -> bool:
    dtype = check_stream_dtype(dtype, "moe_shared")
    a = mx.view(silu_table(True, dtype), mx.uint16)
    b = mx.view(silu_table(False, dtype), mx.uint16)
    return bool(mx.all(a == b).item())


def _table_for_call(dtype: Any = mx.bfloat16) -> mx.array:
    from mtplx.compile_state import in_compiled_step_body

    dtype = check_stream_dtype(dtype, "moe_shared")
    return silu_table(True if _tables_agree(dtype) else bool(in_compiled_step_body()), dtype)


def _stock_shared_h(x: mx.array, gu, compiled: bool, shared_bits: int = BITS) -> mx.array:
    """The seven-launch form's shared activation rows, ``[rows, shared_inter]``."""

    hidden = int(x.shape[-1])
    rows = int(x.size // hidden)
    shared_inter = int(gu[0].shape[0]) // 2

    def body(row_batch):
        product = mx.quantized_matmul(
            row_batch, gu[0], gu[1], gu[2], transpose=True, group_size=GROUP_SIZE, bits=int(shared_bits), mode="affine"
        )
        gate, up = mx.split(product, 2, axis=-1)
        return _stock_activation(gate, up)

    out = (mx.compile(body) if compiled else body)(x.reshape(1, rows, hidden))
    return out.reshape(rows, shared_inter)


def _stock_shared_down(shared_h: mx.array, shared_down, shared_bits: int = BITS) -> mx.array:
    shared_inter = int(shared_h.shape[-1])
    rows = int(shared_h.size // shared_inter)
    hidden = int(shared_down[0].shape[0])
    return mx.quantized_matmul(
        shared_h.reshape(1, rows, shared_inter),
        shared_down[0],
        shared_down[1],
        shared_down[2],
        transpose=True,
        group_size=GROUP_SIZE,
        bits=int(shared_bits),
        mode="affine",
    ).reshape(rows, hidden)


def _pack(key, rows: int, columns: int, *, bits: int, group: int, spread: float, dtype: Any = mx.bfloat16):
    """A random affine pack ``(weight, scales, biases)`` in MLX's layout."""

    dtype = check_stream_dtype(dtype, "moe_shared")
    keys = mx.random.split(key, 3)
    per_word = 32 // bits
    words = mx.zeros((rows, columns // per_word), dtype=mx.uint32)
    values = mx.random.randint(0, 1 << bits, (rows, columns), key=keys[0]).astype(mx.uint32)
    for position in range(per_word):
        words = words | (values[:, position::per_word] << (bits * position))
    span = spread * (0.7 + 0.6 * mx.random.uniform(shape=(rows, columns // group), key=keys[1]))
    scales = (2.0 * span / float((1 << bits) - 1)).astype(dtype)
    biases = (-span * (0.9 + 0.2 * mx.random.uniform(shape=(rows, columns // group), key=keys[2]))).astype(dtype)
    mx.eval(words, scales, biases)
    return words, scales, biases


def _check_packs(
    x,
    router,
    gate,
    gu,
    down,
    shared_down,
    expert_ids,
    route_scores,
    hyper,
    inject,
    *,
    vec_lanes,
    routed_h=None,
    packing: _packing.ExpertPacking = _packing.OPTIMIZED_SPEED,
    top_k: Optional[int] = None,
) -> Optional[str]:
    """Both kernels against the seven-launch form on these packs; None when equal.

    ``routed_h`` defaults to a row pattern derived from ``x`` (the routed-down
    kernel's arithmetic does not depend on where its activations came from).
    """

    dtype = check_stream_dtype(x.dtype, "moe_shared")
    shared_bits = int(packing.shared_bits)
    rows = int(x.shape[0])
    hidden = int(x.shape[-1])
    num_experts = int(router[0].shape[0])
    shared_inter = int(gu[0].shape[0]) // 2
    inter = int(down[0].shape[-1]) * 8
    hc_count = int(inject.shape[-1])
    if top_k is not None:
        tk = int(top_k)
    elif routed_h is not None:
        tk = int(routed_h.shape[1])
    elif expert_ids is not None:
        tk = int(expert_ids.shape[1])
    else:
        tk = TOP_K
    stock_route = _route.bind(
        vec_lanes=vec_lanes,
        shared_gate_bits=shared_bits,
        rows=rows,
        hidden=hidden,
        num_experts=num_experts,
        top_k=tk,
    )
    want_ids, want_scores, want_factor = stock_route(x, *router, *gate)
    for compiled in ((True,) if _tables_agree(dtype) else (True, False)):
        table = silu_table(compiled, dtype)
        ids, scores, factor, shared_h = route_shared(
            x,
            router,
            gate,
            gu,
            table,
            vec_lanes=vec_lanes,
            shared_bits=shared_bits,
            hidden=hidden,
            num_experts=num_experts,
            top_k=tk,
            intermediate=shared_inter,
        )
        want_h = _stock_shared_h(x, gu, compiled, shared_bits)
        mx.eval(want_ids, want_scores, want_factor, ids, scores, factor, shared_h, want_h)
        for name, want, got in (
            ("expert ids", want_ids, ids),
            ("route scores", want_scores, scores),
            ("shared factor", want_factor, factor),
            ("shared activation", want_h, shared_h),
        ):
            if not launch_cuts.bits_equal(want, got):
                return f"{name} differ ({'compiled' if compiled else 'eager'} lowering)"
        if routed_h is None:
            if shared_inter == inter:
                base_h = want_h
            else:
                reps = (inter + shared_inter - 1) // shared_inter
                base_h = mx.tile(want_h, (1, reps))[:, :inter]
            routed_h = mx.repeat(base_h[:, None, :], tk, axis=1)
            routed_h = (routed_h.astype(mx.float32) * (1.0 + 0.125 * mx.arange(tk)[None, :, None])).astype(dtype)
        use_ids = want_ids if expert_ids is None else expert_ids
        use_scores = want_scores if route_scores is None else route_scores
        stock_tail = _stage3_k.bind_routed_down_residual_tail(
            int(packing.routed_group),
            rows=rows,
            top_k=tk,
            k=inter,
            hidden=hidden,
            hc_count=hc_count,
        )
        want_out = stock_tail(
            routed_h,
            *down,
            use_ids,
            use_scores,
            _stock_shared_down(want_h, shared_down, shared_bits),
            want_factor,
            hyper,
            inject,
        )
        got_out = routed_down_shared(
            routed_h, down, use_ids, use_scores, shared_h, shared_down, factor, hyper, inject, packing=packing
        )
        mx.eval(want_out, got_out)
        if not launch_cuts.bits_equal(want_out, got_out):
            return f"block output differs ({'compiled' if compiled else 'eager'} lowering)"
    return None


_PROBED_DEFAULT_DTYPES: set[Any] = set()


def _default_probe_dtype() -> Any:
    """Prefer float16 on M1/M2 (non-native BF16 / fallback), bfloat16 on M3+."""

    from mtplx.kernels.hc_prefill import device_threadgroup_cap

    return mx.float16 if device_threadgroup_cap() < 1024 else mx.bfloat16


def _probe() -> Optional[str]:
    """The table at every input, then both kernels on random packs at the real shapes.

    The packs are Optimized Speed's; another packing, geometry or stream dtype is
    probed on random packs of its own once, when a model carrying it is installed
    (``_probe_packing``).
    """

    for dtype in gdn_conv_norm.gdn_probe_dtypes():
        for compiled in (True, False):
            values = _all_values(dtype)
            other = mx.view(((mx.arange(1 << 16, dtype=mx.uint32) * 40503) % (1 << 16)).astype(mx.uint16), dtype)
            fn = mx.compile(_stock_activation) if compiled else _stock_activation
            want = fn(values, other)
            got = (silu_table(compiled, dtype).astype(mx.float32) * other.astype(mx.float32)).astype(dtype)
            nan = mx.logical_or(mx.isnan(want.astype(mx.float32)), mx.isnan(got.astype(mx.float32)))
            same = mx.view(want, mx.uint16) == mx.view(got, mx.uint16)
            ok = mx.all(mx.logical_or(same, nan))
            mx.eval(ok)
            if not bool(ok.item()):
                return f"the activation no longer matches its table ({dtype}, {'compiled' if compiled else 'eager'})"
    default_dtype = _default_probe_dtype()
    why = _random_pack_cases(_packing.OPTIMIZED_SPEED, dtype=default_dtype)
    if why is None:
        _PROBED_DEFAULT_DTYPES.add(default_dtype)
    return why


def _random_pack_cases(
    packing: _packing.ExpertPacking,
    *,
    geom: MoeGeometry = DEFAULT_GEOMETRY,
    dtype: Any = mx.bfloat16,
) -> Optional[str]:
    """Both kernels against the seven-launch form on random packs of ``packing`` and ``geom``."""

    dtype = check_stream_dtype(dtype, "moe_shared")
    sb, rg = int(packing.shared_bits), int(packing.routed_group)
    h, e, tk, ki, si, hc = (
        int(geom.hidden),
        int(geom.num_experts),
        int(geom.top_k),
        int(geom.inter),
        int(geom.shared_inter),
        int(geom.hc_count),
    )
    experts = 4  # expert ids below stay under this; the kernel indexes the pack by id
    for seed in range(3):
        keys = mx.random.split(mx.random.key(4100 + seed), 12)
        scale = (0.25, 1.0, 6.0)[seed]
        x = (mx.random.normal((ROWS, h), key=keys[0]) * scale).astype(dtype)
        router = _pack(keys[1], e, h, bits=8, group=64, spread=0.05, dtype=dtype)
        gate = _pack(keys[2], 1, h, bits=sb, group=64, spread=0.05, dtype=dtype)
        gu = _pack(keys[3], 2 * si, h, bits=sb, group=64, spread=0.03, dtype=dtype)
        shared_down = _pack(keys[4], h, si, bits=sb, group=64, spread=0.05, dtype=dtype)
        weight, scales, biases = _pack(keys[5], experts * h, ki, bits=4, group=rg, spread=0.05, dtype=dtype)
        down = (weight, scales, biases)
        expert_ids = mx.random.randint(0, experts, (ROWS, tk), key=keys[6]).astype(mx.uint32)
        route_scores = mx.softmax(mx.random.normal((ROWS, tk), key=keys[7]), axis=-1).astype(dtype)
        hyper = (mx.random.normal((1, ROWS, hc * h), key=keys[8]) * scale).astype(dtype)
        inject = mx.random.normal((1, ROWS, hc), key=keys[9]).astype(dtype)
        routed_h = (mx.random.normal((ROWS, tk, ki), key=keys[10]) * scale).astype(dtype)
        for vec_lanes in _route.VEC_LANES_CHOICES:
            why = _check_packs(
                x, router, gate, gu, down, shared_down, expert_ids, route_scores, hyper, inject,
                vec_lanes=vec_lanes, routed_h=routed_h, packing=packing, top_k=tk,
            )
            if why is not None:
                return f"{why} (random packs {tuple(packing)}, geom {tuple(geom)}, dtype {dtype}, seed {seed}, vector lanes {vec_lanes})"
    return None


@lru_cache(maxsize=None)
def _probe_packing(
    packing: _packing.ExpertPacking,
    geom: MoeGeometry = DEFAULT_GEOMETRY,
    dtype: Any = mx.bfloat16,
) -> Optional[str]:
    """``_probe``'s random-pack cases for a packing, geometry or dtype other than default, once a process."""

    try:
        return _random_pack_cases(packing, geom=geom, dtype=dtype)
    except Exception as exc:  # noqa: BLE001 - a kernel that cannot build leaves the stock form serving
        return f"probe raised {type(exc).__name__}: {exc}"


launch_cuts.register(
    CUT,
    "A",
    "shared expert inside the router-logits and routed-down launches (expert block: 7 launches to 4)",
    _probe,
)


# ---------------------------------------------------------------------------
# The model side.
# ---------------------------------------------------------------------------


def _fields(projection: Any):
    return projection.weight, projection.scales, projection.biases


def _block_packs(block: Any):
    shared = block.shared_expert
    return (
        _fields(block.gate),
        _fields(block.shared_expert_gate),
        (shared.gu_weight, shared.gu_scales, shared.gu_biases),
        _fields(block.switch_mlp.down_proj),
        _fields(shared.down_proj),
    )


def _contract(block: Any) -> Optional[str]:
    """Why this block cannot take the cut, from its packs; None when it can."""

    shared = getattr(block, "shared_expert", None)
    if shared is None or getattr(shared, "gu_weight", None) is None:
        return "the shared expert's gate and up are not one pack"
    bits = int(getattr(shared, "bits", 0))
    if bits not in _packing.SHARED_BITS or int(getattr(shared, "group_size", 0)) != GROUP_SIZE:
        return "shared gate+up is not 8-bit or 4-bit group 64"
    if str(getattr(shared, "mode", "")) != "affine":
        return "shared gate+up is not affine"
    down = shared.down_proj
    if int(getattr(down, "bits", 0)) != bits or int(getattr(down, "group_size", 0)) != GROUP_SIZE:
        return "shared down is not packed like shared gate+up"
    if "bias" in down:
        return "shared down has a bias"
    shared_gate = getattr(block, "shared_expert_gate", None)
    if int(getattr(shared_gate, "bits", 0)) != bits or int(getattr(shared_gate, "group_size", GROUP_SIZE)) != GROUP_SIZE:
        return "the shared expert's gate is not packed like the shared expert"
    per_word = 32 // bits
    gu_shape = tuple(shared.gu_weight.shape)
    if len(gu_shape) != 2 or gu_shape[0] <= 0 or gu_shape[0] % 2 != 0 or gu_shape[1] <= 0:
        return f"shared gate+up weight has unexpected shape {gu_shape}"
    shared_inter = int(gu_shape[0]) // 2
    hidden = int(gu_shape[1]) * per_word
    if hidden % GROUP_SIZE != 0 or shared_inter % GROUP_SIZE != 0:
        return f"shared geometry ({hidden}, {shared_inter}) is not divisible by group size {GROUP_SIZE}"
    router = getattr(block, "gate", None)
    if router is not None and getattr(router, "weight", None) is not None:
        num_experts = int(getattr(block, "num_experts", int(router.weight.shape[0])))
        top_k = int(getattr(block, "top_k", TOP_K))
        if not _route.route_geometry_supported(
            ROWS, hidden, num_experts, top_k, group_size=GROUP_SIZE, bits=BITS
        ):
            return f"routing geometry (hidden={hidden}, num_experts={num_experts}, top_k={top_k}) is unsupported"
        if tuple(router.weight.shape) != (num_experts, hidden // 4):
            return f"router weight is {tuple(router.weight.shape)}, want {(num_experts, hidden // 4)}"
    stream_dtype = shared.gu_scales.dtype
    if stream_dtype not in SUPPORTED_STREAM_DTYPES:
        return f"shared gate+up scales dtype is {stream_dtype}, want one of {SUPPORTED_STREAM_DTYPES}"
    shapes = (
        (shared.gu_weight, (2 * shared_inter, hidden // per_word), mx.uint32),
        (shared.gu_scales, (2 * shared_inter, hidden // GROUP_SIZE), stream_dtype),
        (shared.gu_biases, (2 * shared_inter, hidden // GROUP_SIZE), stream_dtype),
        (down.weight, (hidden, shared_inter // per_word), mx.uint32),
        (down.scales, (hidden, shared_inter // GROUP_SIZE), stream_dtype),
        (down.biases, (hidden, shared_inter // GROUP_SIZE), stream_dtype),
    )
    for array, shape, dtype in shapes:
        if tuple(array.shape) != shape or array.dtype != dtype:
            return f"a shared pack is {tuple(array.shape)} {array.dtype}, want {shape} {dtype}"
    return None


def install(layers, *, routed_glu, vec_lanes: Optional[int]) -> dict[str, Any]:
    """Check every layer's own packs, bind the layers that pass.  Model build, no trace.

    ``routed_glu`` is the bound routed gate+up kernel and ``vec_lanes`` the
    router kernel's lane count (None when the router kernels are off: the cut
    has no launch to ride on and no layer is bound).
    """

    report: dict[str, Any] = {"cut": CUT, "layers": 0, "bound": 0, "declined": {}}
    if vec_lanes is None or routed_glu is None:
        report["declined"]["the router kernels are off"] = len(tuple(layers))
        return report
    if not launch_cuts.serves(CUT):
        report["declined"]["switch off or probe failed"] = len(tuple(layers))
        return report
    for index, layer in enumerate(layers):
        block = layer.mlp
        report["layers"] += 1
        why = _contract(block)
        packing = None
        geom = None
        stream_dtype = _default_probe_dtype()
        if why is None:
            try:
                packing = _packing.of_block(block)
                geom = geometry_of(block, layer)
                stream_dtype = check_stream_dtype(block.shared_expert.gu_scales.dtype, "moe_shared")
            except ValueError as exc:
                why = str(exc)
        if why is None and (
            packing != _packing.OPTIMIZED_SPEED
            or geom != DEFAULT_GEOMETRY
            or stream_dtype not in _PROBED_DEFAULT_DTYPES
        ):
            why = _probe_packing(packing, geom, stream_dtype)
        if why is None:
            router, gate, gu, down, shared_down = _block_packs(block)
            keys = mx.random.split(mx.random.key(7700 + index), 3)
            x = (mx.random.normal((ROWS, geom.hidden), key=keys[0]) * 2.0).astype(stream_dtype)
            hyper = mx.random.normal((1, ROWS, geom.hc_count * geom.hidden), key=keys[1]).astype(stream_dtype)
            inject = mx.random.normal((1, ROWS, geom.hc_count), key=keys[2]).astype(stream_dtype)
            # The routed activations of this layer's own experts on this input.
            ids, _scores, _factor = _route.bind(
                vec_lanes=vec_lanes,
                shared_gate_bits=packing.shared_bits,
                rows=ROWS,
                hidden=geom.hidden,
                num_experts=geom.num_experts,
                top_k=geom.top_k,
            )(x, *router, *gate)
            routed = block.switch_mlp
            routed_h = routed_glu(x, routed.gu_weight, routed.gu_scales, routed.gu_biases, ids)
            why = _check_packs(
                x, router, gate, gu, down, shared_down, None, None, hyper, inject,
                vec_lanes=vec_lanes, routed_h=routed_h, packing=packing, top_k=geom.top_k,
            )
        if why is None:
            setattr(block, _ATTR, int(vec_lanes))
            setattr(block, _PACKING_ATTR, packing)
            setattr(block, _GEOM_ATTR, geom)
            report["bound"] += 1
        else:
            setattr(block, _ATTR, None)
            report["declined"][why] = report["declined"].get(why, 0) + 1
            launch_cuts.declined(CUT, why)
    if report["declined"]:
        print(f"[mtplx] launch cut {CUT}: {report['bound']} of {report['layers']} layers bound; kept the stock form for {report['declined']}", flush=True)
    return report


def serves(block: Any) -> bool:
    """True when this block's forward takes the four-launch form."""

    return getattr(block, _ATTR, None) is not None and launch_cuts.serves(CUT)


def forward(block: Any, rows: mx.array, routed_glu, hyper: mx.array, inject: mx.array) -> mx.array:
    """The expert block at the verify width in four launches."""

    dtype = check_stream_dtype(rows.dtype, "moe_shared")
    vec_lanes = int(getattr(block, _ATTR))
    packing = getattr(block, _PACKING_ATTR, None) or _packing.OPTIMIZED_SPEED
    geom = geometry_of(block, hc_count=int(inject.shape[-1]))
    router, gate, gu, down, shared_down = _block_packs(block)
    expert_ids, route_scores, shared_factor, shared_h = route_shared(
        rows,
        router,
        gate,
        gu,
        _table_for_call(dtype),
        vec_lanes=vec_lanes,
        shared_bits=packing.shared_bits,
        hidden=geom.hidden,
        num_experts=geom.num_experts,
        top_k=geom.top_k,
        intermediate=geom.shared_inter,
    )
    from mtplx.kernels import expert_count

    expert_count.collect(expert_ids)  # measuring switch; nothing unless it is set
    routed = block.switch_mlp
    routed_h = routed_glu(rows, routed.gu_weight, routed.gu_scales, routed.gu_biases, expert_ids)
    launch_cuts.engaged(CUT)
    return routed_down_shared(
        routed_h,
        down,
        expert_ids,
        route_scores.astype(dtype),
        shared_h,
        shared_down,
        shared_factor.astype(dtype),
        hyper,
        inject,
        packing=packing,
    )
