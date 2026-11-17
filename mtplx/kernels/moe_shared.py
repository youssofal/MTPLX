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
from typing import Any, Optional

import mlx.core as mx

from mtplx.kernels import expert_packing as _packing
from mtplx.kernels import launch_cuts
from mtplx.kernels import qwen4_m4_route as _route
from mtplx.kernels import qwen4_m4_routed_down as _down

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


def pair_source(shared_bits: int = 8) -> str:
    """The shared gate and up rows' source at the shared expert's width (8: the shipped text)."""

    if _check_shared_bits(shared_bits) == 8:
        return _PAIR_SOURCE
    return _edit(_PAIR_SOURCE, _PAIR_Q4_EDITS, "shared gate and up rows")


def logits_shared_source(shared_bits: int = 8) -> str:
    """Kernel 1's body: the shipped router source, then the pair rows."""

    return (
        f"""
    constexpr uint ROUTER_BLOCKS = {ROUTER_BLOCKS}u;
    const uint moe_block = threadgroup_position_in_grid.x;
    if (moe_block < ROUTER_BLOCKS) {{
"""
        + _route.logits_body(shared_bits)
        + """
    } else {
"""
        + pair_source(shared_bits)
        + """
    }
"""
    )


def _bits_suffix(shared_bits: int) -> str:
    return "" if _check_shared_bits(shared_bits) == 8 else f"_s{int(shared_bits)}"


@lru_cache(maxsize=None)
def _logits_shared_kernel(shared_bits: int = 8):
    return mx.fast.metal_kernel(
        name="mtplx_moe_route_logits_shared" + _bits_suffix(shared_bits),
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
        header=_route._LOGITS_HEADER,
        source=logits_shared_source(shared_bits),
        ensure_row_contiguous=True,
    )


def logits_shared_geometry(vec_lanes: int):
    threads = _route.ROWS_PER_TG * _route.K_LANES * int(vec_lanes)
    return ((threads * (ROUTER_BLOCKS + PAIR_BLOCKS), 1, 1), (threads, 1, 1))


def route_shared(x, router, gate, gu, table, *, vec_lanes: int, shared_bits: int = 8):
    """``(expert_ids, route_scores, shared_factor, shared_h)`` in two launches.

    ``router``, ``gate`` and ``gu`` are ``(weight, scales, biases)`` of the
    router, the shared-expert gate and the shared expert's fused gate+up pack;
    ``shared_bits`` is the width of the last two.
    """

    grid, threadgroup = logits_shared_geometry(vec_lanes)
    logits, shared_logits, shared_h = _logits_shared_kernel(int(shared_bits))(
        inputs=[x, *router, *gate, *gu, table],
        template=[("VEC_LANES", int(vec_lanes))],
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[(ROWS, _route.NUM_EXPERTS), (ROWS,), (ROWS, INTERMEDIATE)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
    )
    _route.bind(vec_lanes=vec_lanes)  # builds the shipped tail kernel once
    tail_grid, tail_threadgroup = _route.tail_geometry()
    expert_ids, route_scores, shared_factor = _route._TAIL_KERNEL(
        inputs=[logits, shared_logits],
        grid=tail_grid,
        threadgroup=tail_threadgroup,
        output_shapes=[(ROWS, TOP_K), (ROWS, TOP_K), (ROWS,)],
        output_dtypes=[mx.uint32, mx.bfloat16, mx.bfloat16],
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


def shared_pass(shared_bits: int = 8) -> str:
    """The routed-down kernel's shared pass at the shared expert's width (8: the shipped text)."""

    if _check_shared_bits(shared_bits) == 8:
        return _SHARED_PASS
    return _edit(_SHARED_PASS, _SHARED_PASS_Q4_EDITS, "shared down pass")


def down_edits(shared_bits: int = 8):
    """``_DOWN_EDITS`` with the shared pass at the shared expert's width."""

    return tuple(
        (before, shared_pass(shared_bits) if after is _SHARED_PASS else after)
        for before, after in _DOWN_EDITS
    )


def routed_down_shared_source(shared_bits: int = 8) -> str:
    return _edit(_down._PARALLEL_RESIDUAL_SOURCE, down_edits(shared_bits), "routed-down")


@lru_cache(maxsize=None)
def _routed_down_shared_kernel(routed_group: int = 32, shared_bits: int = 8):
    packing = _packing.ExpertPacking(int(routed_group), int(shared_bits))
    return mx.fast.metal_kernel(
        name="mtplx_moe_routed_down_shared_residual_tail" + _packing.suffix(packing),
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
        header=_down.header(packing.routed_group),
        source=routed_down_shared_source(packing.shared_bits),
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

    grid, threadgroup = ((HIDDEN // 4 * THREADS, ROWS, 1), (THREADS, 1, 1))
    (output,) = _routed_down_shared_kernel(int(packing.routed_group), int(packing.shared_bits))(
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
        output_shapes=[(ROWS, 4 * HIDDEN)],
        output_dtypes=[mx.bfloat16],
    )
    return output.reshape(*hyper.shape)


# ---------------------------------------------------------------------------
# The activation table, and the stock forms the kernels are checked against.
# ---------------------------------------------------------------------------


def _stock_activation(gate: mx.array, up: mx.array) -> mx.array:
    import mlx.nn as nn

    return nn.silu(gate) * up


def _all_values() -> mx.array:
    return mx.view(mx.arange(1 << 16, dtype=mx.uint32).astype(mx.uint16), mx.bfloat16)


@lru_cache(maxsize=2)
def silu_table(compiled: bool) -> mx.array:
    """``silu(gate)`` as the block's activation computes it, at every bfloat16 input.

    Made by the activation itself with ``up`` at one.  ``compiled`` picks the
    lowering inside a compiled step (the two operations fuse); the other is the
    eager one.
    """

    values = _all_values()
    ones = mx.ones((1 << 16,), dtype=mx.bfloat16)
    fn = mx.compile(_stock_activation) if compiled else _stock_activation
    table = fn(values, ones)
    mx.eval(table)
    return table


@lru_cache(maxsize=1)
def _tables_agree() -> bool:
    a = mx.view(silu_table(True), mx.uint16)
    b = mx.view(silu_table(False), mx.uint16)
    return bool(mx.all(a == b).item())


def _table_for_call() -> mx.array:
    from mtplx.compile_state import in_compiled_step_body

    return silu_table(True if _tables_agree() else bool(in_compiled_step_body()))


def _stock_shared_h(x: mx.array, gu, compiled: bool, shared_bits: int = BITS) -> mx.array:
    """The seven-launch form's shared activation rows, ``[4, 640]``."""

    def body(rows):
        product = mx.quantized_matmul(
            rows, gu[0], gu[1], gu[2], transpose=True, group_size=GROUP_SIZE, bits=int(shared_bits), mode="affine"
        )
        gate, up = mx.split(product, 2, axis=-1)
        return _stock_activation(gate, up)

    out = (mx.compile(body) if compiled else body)(x.reshape(1, ROWS, HIDDEN))
    return out.reshape(ROWS, INTERMEDIATE)


def _stock_shared_down(shared_h: mx.array, shared_down, shared_bits: int = BITS) -> mx.array:
    return mx.quantized_matmul(
        shared_h.reshape(1, ROWS, INTERMEDIATE),
        shared_down[0],
        shared_down[1],
        shared_down[2],
        transpose=True,
        group_size=GROUP_SIZE,
        bits=int(shared_bits),
        mode="affine",
    ).reshape(ROWS, HIDDEN)


def _pack(key, rows: int, columns: int, *, bits: int, group: int, spread: float):
    """A random affine pack ``(weight, scales, biases)`` in MLX's layout."""

    keys = mx.random.split(key, 3)
    per_word = 32 // bits
    words = mx.zeros((rows, columns // per_word), dtype=mx.uint32)
    values = mx.random.randint(0, 1 << bits, (rows, columns), key=keys[0]).astype(mx.uint32)
    for position in range(per_word):
        words = words | (values[:, position::per_word] << (bits * position))
    span = spread * (0.7 + 0.6 * mx.random.uniform(shape=(rows, columns // group), key=keys[1]))
    scales = (2.0 * span / float((1 << bits) - 1)).astype(mx.bfloat16)
    biases = (-span * (0.9 + 0.2 * mx.random.uniform(shape=(rows, columns // group), key=keys[2]))).astype(mx.bfloat16)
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
) -> Optional[str]:
    """Both kernels against the seven-launch form on these packs; None when equal.

    ``routed_h`` defaults to a row pattern derived from ``x`` (the routed-down
    kernel's arithmetic does not depend on where its activations came from).
    """

    shared_bits = int(packing.shared_bits)
    stock_route = _route.bind(vec_lanes=vec_lanes, shared_gate_bits=shared_bits)
    want_ids, want_scores, want_factor = stock_route(x, *router, *gate)
    for compiled in ((True,) if _tables_agree() else (True, False)):
        table = silu_table(compiled)
        ids, scores, factor, shared_h = route_shared(
            x, router, gate, gu, table, vec_lanes=vec_lanes, shared_bits=shared_bits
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
            routed_h = mx.repeat(want_h[:, None, :], TOP_K, axis=1)
            routed_h = (routed_h.astype(mx.float32) * (1.0 + 0.125 * mx.arange(TOP_K)[None, :, None])).astype(mx.bfloat16)
        use_ids = want_ids if expert_ids is None else expert_ids
        use_scores = want_scores if route_scores is None else route_scores
        stock_tail = _down.bind_residual_tail(int(packing.routed_group))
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


def _probe() -> Optional[str]:
    """The table at every input, then both kernels on random packs at the real shapes.

    The packs are Optimized Speed's; another packing is probed on random packs
    of its own once, when a model carrying it is installed (``_probe_packing``).
    """

    for compiled in (True, False):
        values = _all_values()
        other = mx.view(((mx.arange(1 << 16, dtype=mx.uint32) * 40503) % (1 << 16)).astype(mx.uint16), mx.bfloat16)
        fn = mx.compile(_stock_activation) if compiled else _stock_activation
        want = fn(values, other)
        got = (silu_table(compiled).astype(mx.float32) * other.astype(mx.float32)).astype(mx.bfloat16)
        nan = mx.logical_or(mx.isnan(want.astype(mx.float32)), mx.isnan(got.astype(mx.float32)))
        same = mx.view(want, mx.uint16) == mx.view(got, mx.uint16)
        ok = mx.all(mx.logical_or(same, nan))
        mx.eval(ok)
        if not bool(ok.item()):
            return f"the activation no longer matches its table ({'compiled' if compiled else 'eager'})"
    return _random_pack_cases(_packing.OPTIMIZED_SPEED)


def _random_pack_cases(packing: _packing.ExpertPacking) -> Optional[str]:
    """Both kernels against the seven-launch form on random packs of ``packing``."""

    sb, rg = int(packing.shared_bits), int(packing.routed_group)
    experts = 4  # expert ids below stay under this; the kernel indexes the pack by id
    for seed in range(3):
        keys = mx.random.split(mx.random.key(4100 + seed), 12)
        scale = (0.25, 1.0, 6.0)[seed]
        x = (mx.random.normal((ROWS, HIDDEN), key=keys[0]) * scale).astype(mx.bfloat16)
        router = _pack(keys[1], _route.NUM_EXPERTS, HIDDEN, bits=8, group=64, spread=0.05)
        gate = _pack(keys[2], 1, HIDDEN, bits=sb, group=64, spread=0.05)
        gu = _pack(keys[3], 2 * INTERMEDIATE, HIDDEN, bits=sb, group=64, spread=0.03)
        shared_down = _pack(keys[4], HIDDEN, INTERMEDIATE, bits=sb, group=64, spread=0.05)
        weight, scales, biases = _pack(keys[5], experts * HIDDEN, INTERMEDIATE, bits=4, group=rg, spread=0.05)
        down = (weight, scales, biases)
        expert_ids = mx.random.randint(0, experts, (ROWS, TOP_K), key=keys[6]).astype(mx.uint32)
        route_scores = mx.softmax(mx.random.normal((ROWS, TOP_K), key=keys[7]), axis=-1).astype(mx.bfloat16)
        hyper = (mx.random.normal((1, ROWS, 4 * HIDDEN), key=keys[8]) * scale).astype(mx.bfloat16)
        inject = mx.random.normal((1, ROWS, 4), key=keys[9]).astype(mx.bfloat16)
        routed_h = (mx.random.normal((ROWS, TOP_K, INTERMEDIATE), key=keys[10]) * scale).astype(mx.bfloat16)
        for vec_lanes in _route.VEC_LANES_CHOICES:
            why = _check_packs(
                x, router, gate, gu, down, shared_down, expert_ids, route_scores, hyper, inject,
                vec_lanes=vec_lanes, routed_h=routed_h, packing=packing,
            )
            if why is not None:
                return f"{why} (random packs {tuple(packing)}, seed {seed}, vector lanes {vec_lanes})"
    return None


@lru_cache(maxsize=None)
def _probe_packing(packing: _packing.ExpertPacking) -> Optional[str]:
    """``_probe``'s random-pack cases for a packing other than Optimized Speed's, once a process."""

    try:
        return _random_pack_cases(packing)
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
    if int(getattr(shared_gate, "bits", 0)) != bits:
        return "the shared expert's gate is not packed like the shared expert"
    per_word = 32 // bits
    shapes = (
        (shared.gu_weight, (2 * INTERMEDIATE, HIDDEN // per_word), mx.uint32),
        (shared.gu_scales, (2 * INTERMEDIATE, HIDDEN // GROUP_SIZE), mx.bfloat16),
        (shared.gu_biases, (2 * INTERMEDIATE, HIDDEN // GROUP_SIZE), mx.bfloat16),
        (down.weight, (HIDDEN, INTERMEDIATE // per_word), mx.uint32),
        (down.scales, (HIDDEN, INTERMEDIATE // GROUP_SIZE), mx.bfloat16),
        (down.biases, (HIDDEN, INTERMEDIATE // GROUP_SIZE), mx.bfloat16),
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
        if why is None:
            try:
                packing = _packing.of_block(block)
            except ValueError as exc:
                why = str(exc)
        if why is None and packing != _packing.OPTIMIZED_SPEED:
            why = _probe_packing(packing)
        if why is None:
            router, gate, gu, down, shared_down = _block_packs(block)
            keys = mx.random.split(mx.random.key(7700 + index), 3)
            x = (mx.random.normal((ROWS, HIDDEN), key=keys[0]) * 2.0).astype(mx.bfloat16)
            hyper = mx.random.normal((1, ROWS, 4 * HIDDEN), key=keys[1]).astype(mx.bfloat16)
            inject = mx.random.normal((1, ROWS, 4), key=keys[2]).astype(mx.bfloat16)
            # The routed activations of this layer's own experts on this input.
            ids, _scores, _factor = _route.bind(vec_lanes=vec_lanes, shared_gate_bits=packing.shared_bits)(
                x, *router, *gate
            )
            routed = block.switch_mlp
            routed_h = routed_glu(x, routed.gu_weight, routed.gu_scales, routed.gu_biases, ids)
            why = _check_packs(
                x, router, gate, gu, down, shared_down, None, None, hyper, inject,
                vec_lanes=vec_lanes, routed_h=routed_h, packing=packing,
            )
        if why is None:
            setattr(block, _ATTR, int(vec_lanes))
            setattr(block, _PACKING_ATTR, packing)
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

    vec_lanes = int(getattr(block, _ATTR))
    packing = getattr(block, _PACKING_ATTR, None) or _packing.OPTIMIZED_SPEED
    router, gate, gu, down, shared_down = _block_packs(block)
    expert_ids, route_scores, shared_factor, shared_h = route_shared(
        rows, router, gate, gu, _table_for_call(), vec_lanes=vec_lanes, shared_bits=packing.shared_bits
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
        route_scores.astype(mx.bfloat16),
        shared_h,
        shared_down,
        shared_factor.astype(mx.bfloat16),
        hyper,
        inject,
        packing=packing,
    )
