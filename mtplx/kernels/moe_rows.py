"""The expert block's fused launches at every decode width (launch cut ``decode_widths``, class A).

The four-row verify forward runs an expert block in four launches of ours
(``mtplx/qwen4_m4_stage3.py`` with launch cut ``moe_shared``): router logits
with the shared expert's gate and up rows, the router tail, the paired routed
gate and up, and the routed down product with the weighted sum, the shared
expert and the residual write.  Every other width ran the stock block: about
twenty launches a layer at one row, which is plain decode.

This module runs those kernels at 1 to 8 rows.  Nothing new is computed: the
kernels are the shipped sources with the row count as a parameter, in one of
two forms per width:

* ``merged``: the four launches of the four-row lane, the router and shared
  rows accumulated for ``rows`` vectors instead of four (2 rows and more,
  where the library's own product is the wide one those rows repeat);
* ``joined`` (one row, launch cut ``moe_one_row``): four launches as well, but
  the router, shared gate, shared gate/up and shared down products are the
  library's own one-vector templates called inside two launches of ours (the
  library's one-vector product sums in another order than its wide one, so
  the merged form's rows are not its rows); ``joined_front`` keeps the shared
  down product as the library's own launch;
* ``library``: the router, the shared gate and the shared expert stay the
  library's own products at that width (whatever kernel it picks there, so
  they are the stock values by construction), and the shipped tail, routed
  gate and up, and routed down kernels run around them.  One row falls back
  to this form when the joined one is switched off or does not prove itself.

EXACTNESS.  Bit for bit with the stock block and its residual write at that
width, in the context of the call (``launch_cuts.call_context``).  Two values
are read from tables of the stock lowering instead of being evaluated: the
routed activation ``silu(gate)`` and the shared expert's gate sigmoid, which
is the fused lowering in a compiled step and in the eager verify forward and
the standalone one in the eager one-row decode forward.  ``install`` checks
both tables at all 65,536 inputs and then each (width, context, form) against
the stock block on two layers' own packs; a width that does not pass in a
context keeps the stock block there and is counted.

The four-row lane itself is not touched.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

import mlx.core as mx

from mtplx.kernels import expert_packing as _packing
from mtplx.kernels import launch_cuts
from mtplx.kernels import moe_persistent_m27 as _m27
from mtplx.kernels import moe_shared as _shared
from mtplx.kernels import qwen4_m4_route as _route
from mtplx.kernels import qwen4_m4_routed_down as _down
from mtplx.kernels import qwen4_m4_routed_glu as _glu
from mtplx.kernels import qwen4_m4_stage3 as _stage3_k
from mtplx.kernels.qwen4_stream_dtype import (
    SUPPORTED_STREAM_DTYPES,
    check_stream_dtype,
    kernel_suffix,
    specialize,
)

CUT = launch_cuts.WIDTHS_CUT
TOP_K = 10
HIDDEN = 2560
INTERMEDIATE = 640
FORMS = ("merged", "joined", "joined_front", "library")
#: The switch of the one-row joined form (class A); without it one row keeps the library form.
JOINED_CUT = "moe_one_row"

#: (rows, context) -> form, for the widths ``install`` proved.
_SERVED: dict[tuple[int, str], str] = {}
_ENGAGED: set[tuple[int, str]] = set()
_REPORT: dict[str, Any] = {}
_CHECKED_TABLE_DTYPES: set[Any] = set()


def _edited(source: str, edits, what: str) -> str:
    for before, after in edits:
        if source.count(before) != 1:
            raise RuntimeError(f"moe_rows: the {what} source changed; an edit no longer applies once")
        source = source.replace(before, after)
    return source


# ---------------------------------------------------------------------------
# Routed gate and up: the shipped kernel with the activation read from the
# stock lowering's table (as the shared rows of ``moe_shared`` read theirs).
# ---------------------------------------------------------------------------

_GLU_EDITS = (
    (
        """            auto sigmoid_y = 1 / (1 + metal::exp(metal::abs(gate_value)));
            bfloat sigmoid_value = gate_value < bfloat(0.0f)
                ? bfloat(sigmoid_y) : bfloat(1 - sigmoid_y);
            bfloat silu = bfloat(gate_value * sigmoid_value);
            routed_h[selected * INTERMEDIATE + output_base + out] =
                bfloat(silu * up_value);
""",
        """            const float silu = float(silu_table[as_type<ushort>(gate_value)]);
            routed_h[selected * INTERMEDIATE + output_base + out] =
                bfloat(silu * float(up_value));
""",
    ),
)


def _packing_of(block: Any) -> _packing.ExpertPacking:
    """The block's packing: as the four-row lane recorded it, else read from its packs."""

    recorded = getattr(block, _shared._PACKING_ATTR, None)
    return recorded if recorded is not None else _packing.of_block(block)


def _geom_of(
    block: Any,
    *,
    layer: Any = None,
    inject: Optional[mx.array] = None,
) -> _shared.MoeGeometry:
    hc = int(inject.shape[-1]) if inject is not None else None
    return _shared.geometry_of(block, layer=layer, hc_count=hc)


def _block_dtype(block: Any) -> Any:
    """Return the block's 16-bit stream dtype (bfloat16 or float16)."""

    shared = getattr(block, "shared_expert", None)
    scales = getattr(shared, "gu_scales", None)
    if scales is not None and scales.dtype in SUPPORTED_STREAM_DTYPES:
        return scales.dtype
    gate = getattr(block, "gate", None)
    g_scales = getattr(gate, "scales", None)
    if g_scales is not None and g_scales.dtype in SUPPORTED_STREAM_DTYPES:
        return g_scales.dtype
    return mx.bfloat16


@lru_cache(maxsize=None)
def _glu_kernel(
    routed_group: int = 32,
    *,
    hidden: int = HIDDEN,
    top_k: int = TOP_K,
    intermediate: int = INTERMEDIATE,
    dtype: Any = mx.bfloat16,
    stream_hint: Optional[bool] = None,
):
    dtype = check_stream_dtype(dtype, "moe_rows")
    rg, h, tk, i = int(routed_group), int(hidden), int(top_k), int(intermediate)
    use_hint = _m27.stream_weight_hint_enabled() if stream_hint is None else bool(stream_hint)
    name = "mtplx_moe_rows_paired_routed_glu"
    if rg != 32:
        name = f"{name}_g{rg}"
    if (h, tk, i) != (HIDDEN, TOP_K, INTERMEDIATE):
        name = f"{name}_h{h}_k{tk}_i{i}"
    if use_hint != _m27.agx3_or_newer():
        name = f"{name}_{'stream' if use_hint else 'nostream'}"
    name += kernel_suffix(dtype)
    return mx.fast.metal_kernel(
        name=name,
        input_names=["value", "weights", "scales", "biases", "expert_ids", "silu_table"],
        output_names=["routed_h"],
        header=specialize(
            _glu._header_for(
                rows=4, top_k=tk, hidden=h, intermediate=i, group_size=rg, stream_hint=use_hint
            ),
            dtype,
        ),
        source=specialize(_edited(_glu._SOURCE, _GLU_EDITS, "routed gate and up"), dtype),
        ensure_row_contiguous=True,
    )


def routed_glu(
    x,
    weights,
    scales,
    biases,
    expert_ids,
    table,
    rows: int,
    routed_group: int = 32,
    *,
    hidden: int = HIDDEN,
    top_k: int = TOP_K,
    intermediate: int = INTERMEDIATE,
):
    dtype = check_stream_dtype(x.dtype, "moe_rows")
    h, tk, i = int(hidden), int(top_k), int(intermediate)
    (routed_h,) = _glu_kernel(
        int(routed_group),
        hidden=h,
        top_k=tk,
        intermediate=i,
        dtype=dtype,
        stream_hint=_m27.stream_weight_hint_enabled(),
    )(
        inputs=[x, weights, scales, biases, expert_ids, table],
        grid=(i // _glu.OUTPUTS_PER_THREADGROUP * _glu.THREADS, int(rows) * tk, 1),
        threadgroup=(_glu.THREADS, 1, 1),
        output_shapes=[(int(rows), tk, i)],
        output_dtypes=[dtype],
    )
    return routed_h


# ---------------------------------------------------------------------------
# Single-pass non-NAX paired routed gate+up sharing pre-scaled (xv, xsum)
# across BOTH bits=4 (g32/g64) and bits=8 (g32/g64), BF16 & FP16, TG = 64.
# ---------------------------------------------------------------------------


def routed_glu_single_pass_source(
    *,
    hidden: int = HIDDEN,
    intermediate: int = INTERMEDIATE,
    top_k: int = TOP_K,
    bits: int = 4,
    group_size: int = 64,
    stream_hint: Optional[bool] = None,
) -> tuple[str, str]:
    """Return ``(header, source)`` for exact single-pass ``gate+up+SwiGLU`` (TG=64).

    Computes the per-lane activation pre-scaling ``(xv, xsum)`` **once** per
    K-block and reuses it across all 4 ``gate_proj`` rows AND all 4 paired
    ``up_proj`` rows inside the same simdgroup (zero TG memory, zero barrier).
    """

    h, ni, tk = int(hidden), int(intermediate), int(top_k)
    b, gs = int(bits), int(group_size)
    if b not in (4, 8) or gs not in (32, 64):
        raise ValueError(f"routed_glu_single_pass requires bits in (4,8), group_size in (32,64); got ({b}, {gs})")
    fast_blk = 512 if b == 4 else 256
    if h % fast_blk != 0 or ni % 8 != 0:
        raise ValueError(f"unsupported single-pass routed_glu geometry: H={h}, I={ni}, bits={b}")
    vpt = 16 if b == 4 else 8
    wbytes = h * b // 8
    gprow = h // gs
    scale_div = gs // vpt

    if b == 4:
        dot_helpers = """
    inline float sp_load_xv_xsum(const device bfloat* x, thread float* xv) {
        float xsum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 16; i += 4) {
            const bfloat v0 = x[i], v1 = x[i + 1], v2 = x[i + 2], v3 = x[i + 3];
            xsum += v0 + v1 + v2 + v3;
            xv[i]     = v0;
            xv[i + 1] = v1 / 16.0f;
            xv[i + 2] = v2 / 256.0f;
            xv[i + 3] = v3 / 4096.0f;
        }
        return xsum;
    }
    inline float sp_qdot(const device uchar* w, const thread float* xv, float sc, float bi, float xsum) {
        const uint2 w2 = mtplx_stream_load((const device uint2*)w);
        const ushort ws[4] = {
            ushort(w2.x & 0xffffu), ushort(w2.x >> 16),
            ushort(w2.y & 0xffffu), ushort(w2.y >> 16),
        };
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            acc += (xv[4 * i]     * (ws[i] & 0x000fu) +
                    xv[4 * i + 1] * (ws[i] & 0x00f0u) +
                    xv[4 * i + 2] * (ws[i] & 0x0f00u) +
                    xv[4 * i + 3] * (ws[i] & 0xf000u));
        }
        return sc * acc + xsum * bi;
    }
"""
    else:
        dot_helpers = """
    inline float sp_load_xv_xsum(const device bfloat* x, thread float* xv) {
        float xsum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            xv[i] = x[i];
            xsum += x[i];
        }
        return xsum;
    }
    inline float sp_qdot(const device uchar* w, const thread float* xv, float sc, float bi, float xsum) {
        const uint2 w2 = mtplx_stream_load((const device uint2*)w);
        float acc = 0.0f;
        acc += xv[0] * uchar(w2.x & 0xffu);
        acc += xv[1] * uchar((w2.x >> 8) & 0xffu);
        acc += xv[2] * uchar((w2.x >> 16) & 0xffu);
        acc += xv[3] * uchar((w2.x >> 24) & 0xffu);
        acc += xv[4] * uchar(w2.y & 0xffu);
        acc += xv[5] * uchar((w2.y >> 8) & 0xffu);
        acc += xv[6] * uchar((w2.y >> 16) & 0xffu);
        acc += xv[7] * uchar((w2.y >> 24) & 0xffu);
        return sc * acc + xsum * bi;
    }
"""
    hdr = f"""
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;
    {_m27.stream_load_metal_header(stream_hint)}
    constant constexpr uint SP_HIDDEN = {h}u;
    constant constexpr uint SP_INTER = {ni}u;
    constant constexpr uint SP_FUSED = {2 * ni}u;
    constant constexpr uint SP_TOP_K = {tk}u;
    constant constexpr uint SP_VPT = {vpt}u;
    constant constexpr uint SP_BLK = {fast_blk}u;
    constant constexpr uint SP_WBYTES = {wbytes}u;
    constant constexpr uint SP_GPROW = {gprow}u;
    constant constexpr uint SP_STEP_W = {fast_blk * b // 8}u;
    constant constexpr uint SP_STEP_S = {fast_blk // gs}u;
    constant constexpr uint SP_SDIV = {scale_div}u;
    {dot_helpers}
"""
    src = """
    const uint out_tile = threadgroup_position_in_grid.x;
    const uint selected = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint out_base = out_tile * 8u + sg * 4u;
    const uint row = selected / SP_TOP_K;
    const uint expert = expert_ids[selected];

    const device bfloat* x = value + (size_t)row * SP_HIDDEN + lane * SP_VPT;
    const size_t ew = (size_t)expert * SP_FUSED * SP_WBYTES;
    const size_t em = (size_t)expert * SP_FUSED * SP_GPROW;
    const device uchar* gw = (const device uchar*)weights + ew + (size_t)out_base * SP_WBYTES + lane * 8u;
    const device uchar* uw = (const device uchar*)weights + ew + (size_t)(SP_INTER + out_base) * SP_WBYTES + lane * 8u;
    const device bfloat* gs_p = scales + em + (size_t)out_base * SP_GPROW + lane / SP_SDIV;
    const device bfloat* gb_p = biases + em + (size_t)out_base * SP_GPROW + lane / SP_SDIV;
    const device bfloat* us_p = scales + em + (size_t)(SP_INTER + out_base) * SP_GPROW + lane / SP_SDIV;
    const device bfloat* ub_p = biases + em + (size_t)(SP_INTER + out_base) * SP_GPROW + lane / SP_SDIV;

    float g_res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < SP_HIDDEN; k += SP_BLK) {
        float xv[SP_VPT];
        const float xsum = sp_load_xv_xsum(x, xv);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            g_res[j] += sp_qdot(gw + j * SP_WBYTES, xv, float(gs_p[j * SP_GPROW]), float(gb_p[j * SP_GPROW]), xsum);
            u_res[j] += sp_qdot(uw + j * SP_WBYTES, xv, float(us_p[j * SP_GPROW]), float(ub_p[j * SP_GPROW]), xsum);
        }
        x += SP_BLK;
        gw += SP_STEP_W; uw += SP_STEP_W;
        gs_p += SP_STEP_S; gb_p += SP_STEP_S;
        us_p += SP_STEP_S; ub_p += SP_STEP_S;
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        g_res[j] = simd_sum(g_res[j]);
        u_res[j] = simd_sum(u_res[j]);
    }
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const bfloat gv = bfloat(g_res[j]);
            const bfloat uv = bfloat(u_res[j]);
            const float silu = float(silu_table[as_type<ushort>(gv)]);
            routed_h[(size_t)selected * SP_INTER + out_base + j] = bfloat(silu * float(uv));
        }
    }
"""
    return hdr, src


@lru_cache(maxsize=None)
def _routed_glu_sp_kernel(
    hidden: int,
    intermediate: int,
    top_k: int,
    bits: int,
    group_size: int,
    dtype: Any,
    stream_hint: bool,
):
    dtype = check_stream_dtype(dtype, "moe_rows")
    hdr, src = routed_glu_single_pass_source(
        hidden=hidden,
        intermediate=intermediate,
        top_k=top_k,
        bits=bits,
        group_size=group_size,
        stream_hint=stream_hint,
    )
    st_tag = "_st" if stream_hint else ""
    return mx.fast.metal_kernel(
        name=f"mtplx_moe_rows_sp_glu_h{hidden}_i{intermediate}_k{top_k}_b{bits}g{group_size}{st_tag}{kernel_suffix(dtype)}",
        input_names=["value", "weights", "scales", "biases", "expert_ids", "silu_table"],
        output_names=["routed_h"],
        header=specialize(hdr, dtype),
        source=specialize(src, dtype),
        ensure_row_contiguous=True,
    )


def routed_glu_single_pass(
    x: mx.array,
    weights: mx.array,
    scales: mx.array,
    biases: mx.array,
    expert_ids: mx.array,
    table: mx.array,
    rows: int,
    *,
    bits: int = 4,
    group_size: int = 64,
    hidden: int = HIDDEN,
    top_k: int = TOP_K,
    intermediate: int = INTERMEDIATE,
    stream_hint: Optional[bool] = None,
) -> mx.array:
    """Single-pass non-NAX routed ``gate+up+SwiGLU`` sharing ``(xv, xsum)`` (Q4 & Q8)."""

    dtype = check_stream_dtype(x.dtype, "moe_rows")
    use_hint = _m27.stream_weight_hint_enabled() if stream_hint is None else bool(stream_hint)
    h, tk, ni = int(hidden), int(top_k), int(intermediate)
    (routed_h,) = _routed_glu_sp_kernel(
        h, ni, tk, int(bits), int(group_size), dtype, use_hint
    )(
        inputs=[x, weights, scales, biases, expert_ids, table],
        grid=((ni // 8) * 64, int(rows) * tk, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(int(rows), tk, ni)],
        output_dtypes=[dtype],
    )
    return routed_h


# ---------------------------------------------------------------------------
# Routed down, weighted sum, shared expert, residual write: the shipped
# kernels with the shared gate's sigmoid read from the context's table.  The
# ``shared_factor`` input carries the gate's logits.
# ---------------------------------------------------------------------------

_FACTOR_TABLE = "float(gate_table[as_type<ushort>(shared_factor[row])])"


@lru_cache(maxsize=None)
def _down_kernel(
    merged: bool,
    packing: _packing.ExpertPacking = _packing.OPTIMIZED_SPEED,
    *,
    hidden: int = HIDDEN,
    top_k: int = TOP_K,
    k: int = INTERMEDIATE,
    shared_inter: int = INTERMEDIATE,
    hc_count: int = 4,
    dtype: Any = mx.bfloat16,
):
    dtype = check_stream_dtype(dtype, "moe_rows")
    h, tk, ki, si, hc = int(hidden), int(top_k), int(k), int(shared_inter), int(hc_count)
    if merged:
        source = _edited(
            _shared.routed_down_shared_source(
                packing.shared_bits, top_k=tk, k=ki, hidden=h, shared_inter=si, hc_count=hc
            ),
            (("float(shared_factor[row]) * float(bfloat(shared_dots[out]))", _FACTOR_TABLE + " * float(bfloat(shared_dots[out]))"),),
            "routed down with the shared pass",
        )
        names = [
            "routed_h", "weights", "scales", "biases", "expert_ids", "route_scores",
            "shared_h", "shared_weights", "shared_scales", "shared_biases",
            "shared_factor", "hyper", "inject", "gate_table",
        ]
    else:
        source = _edited(
            _stage3_k.routed_down_parallel_body(
                top_k=tk, k=ki, hidden=h, hc_count=hc, residual=True
            ),
            (("float(shared_factor[row]) * float(shared_down[index])", _FACTOR_TABLE + " * float(shared_down[index])"),),
            "routed down",
        )
        names = [
            "routed_h", "weights", "scales", "biases", "expert_ids", "route_scores",
            "shared_down", "shared_factor", "hyper", "inject", "gate_table",
        ]
    # The unmerged form has no shared pass: only the routed group size enters it.
    suffix = _packing.suffix(packing) if merged else ("" if packing.routed_group == 32 else f"_g{packing.routed_group}")
    is_default = (h, tk, ki, si if merged else INTERMEDIATE, hc) == (HIDDEN, TOP_K, INTERMEDIATE, INTERMEDIATE, 4)
    geom_suffix = "" if is_default else (
        f"_h{h}_k{tk}_d{ki}_si{si}_hc{hc}" if merged else f"_h{h}_k{tk}_d{ki}_hc{hc}"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_moe_rows_routed_down_{'shared_' if merged else ''}residual_tail{suffix}{geom_suffix}{kernel_suffix(dtype)}",
        input_names=names,
        output_names=["output"],
        header=specialize(
            _stage3_k.routed_down_header(
                packing.routed_group, rows=4, top_k=tk, k=ki, hidden=h
            ),
            dtype,
        ),
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )


def _routed_down(
    inputs,
    rows: int,
    merged: bool,
    shape,
    packing: _packing.ExpertPacking = _packing.OPTIMIZED_SPEED,
    *,
    geom: _shared.MoeGeometry = _shared.DEFAULT_GEOMETRY,
):
    dtype = check_stream_dtype(inputs[0].dtype, "moe_rows")
    psg = _stage3_k.routed_down_parallel_simdgroups(geom.top_k)
    threads = 32 * (psg + 1) if merged else 32 * psg
    (output,) = _down_kernel(
        merged,
        packing,
        hidden=geom.hidden,
        top_k=geom.top_k,
        k=geom.inter,
        shared_inter=geom.shared_inter,
        hc_count=geom.hc_count,
        dtype=dtype,
    )(
        inputs=inputs,
        grid=(geom.hidden // 4 * threads, int(rows), 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(int(rows), geom.hc_count * geom.hidden)],
        output_dtypes=[dtype],
    )
    return output.reshape(*shape)


# ---------------------------------------------------------------------------
# Router logits with the shared gate and up rows (the merged form): the
# four-row source with its vector count set to ``rows``.
# ---------------------------------------------------------------------------


def _vec_lanes(rows: int) -> int:
    """Lanes a vector is spread over: a scheduling choice that must divide ``rows``."""

    return 4 if rows % 4 == 0 else (2 if rows % 2 == 0 else 1)


@lru_cache(maxsize=None)
def _logits_kernel(
    rows: int,
    shared_bits: int = 8,
    *,
    hidden: int = HIDDEN,
    num_experts: int = _route.NUM_EXPERTS,
    intermediate: int = INTERMEDIATE,
    dtype: Any = mx.bfloat16,
):
    dtype = check_stream_dtype(dtype, "moe_rows")
    r, sb, h, e, i = int(rows), int(shared_bits), int(hidden), int(num_experts), int(intermediate)
    source = _shared.logits_shared_source(
        sb, rows=r, hidden=h, num_experts=e, intermediate=i
    )
    suffix = "" if sb == 8 else f"_s{sb}"
    geom_suffix = "" if (h, e, i) == (HIDDEN, _route.NUM_EXPERTS, INTERMEDIATE) else f"_h{h}_e{e}_i{i}"
    return mx.fast.metal_kernel(
        name=f"mtplx_moe_rows_route_logits_shared_r{r}{suffix}{geom_suffix}{kernel_suffix(dtype)}",
        input_names=[
            "x", "router_weights", "router_scales", "router_biases",
            "gate_weights", "gate_scales", "gate_biases",
            "gu_weights", "gu_scales", "gu_biases", "silu_table",
        ],
        output_names=["logits", "shared_logits", "shared_h"],
        header=specialize(_route._LOGITS_HEADER, dtype),
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )


def _tail(
    logits,
    shared_logits,
    rows: int,
    *,
    num_experts: int = _route.NUM_EXPERTS,
    top_k: int = TOP_K,
):
    dtype = check_stream_dtype(logits.dtype, "moe_rows")
    e, tk = int(num_experts), int(top_k)
    grid, threadgroup = _route.tail_geometry(rows=int(rows), num_experts=e)
    return _shared.route_tail_kernel(dtype, num_experts=e, top_k=tk)(
        inputs=[logits, shared_logits],
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[(int(rows), tk), (int(rows), tk), (int(rows),)],
        output_dtypes=[mx.uint32, dtype, dtype],
    )


# ---------------------------------------------------------------------------
# One row, the ``joined`` form: the router rows, the shared gate row, the
# shared expert's gate and up rows and its activation in one launch.
#
# At one row those are five launches of the library form: three quantized
# products that read the same input row, a fused activation, and the tail's
# own launch after them.  A kernel of ours in place of one library product is
# not worth a launch, but here one launch replaces five, and the products are
# still the library's: the kernel calls the installed MLX's own one-vector
# templates (``qmv_fast_impl`` for the router rows and the 1,280 gate and
# up rows, ``qmv_impl`` for the single shared-gate row: the kernels MLX picks
# for those shapes), read from its ``quantized.h`` when the kernel is built;
# no copy lives in this tree.  A simdgroup that owns four gate rows then runs
# the same template on the four up rows that pair with them, and its first
# lane applies the activation from the table, as the four-row lane does.
# ---------------------------------------------------------------------------

_QMV_HEADER = "mlx/backend/metal/kernels/quantized.h"
JOINED_THREADS = 64  # two simdgroups, the library's own layout for these products


@lru_cache(maxsize=1)
def _qmv_templates() -> tuple[Optional[str], Optional[str]]:
    """``(source, None)`` with the installed library's one-vector quantized
    product templates and their helpers, or ``(None, reason)``."""

    from pathlib import Path

    try:
        root = Path(mx.__file__).resolve().parent / "include"
        text = (root / _QMV_HEADER).read_text()
        define = text.index("#define MLX_MTL_CONST")
        macro = text[define : text.index("\n", define) + 1]
        start = text.index("MLX_MTL_CONST int SIMD_SIZE")
        stop = text.index("METAL_FUNC void qvm_impl(")
        stop = text.rindex("template <", 0, stop)
    except (OSError, ValueError) as exc:
        return None, f"the installed MLX quantized header is not readable here ({type(exc).__name__}: {exc})"
    body = macro + text[start:stop]
    for needle in ("METAL_FUNC void qmv_fast_impl(", "METAL_FUNC void qmv_impl(", "const constant int& in_vec_size"):
        if needle not in body:
            return None, f"the installed quantized header has no {needle!r}"
    if "#include" in body or "function_constant" in body or "\\" in macro:
        return None, "the installed quantized header's product templates are not self-contained"
    return body, None


_JOINED_PAIR_4_SOURCE = r"""        const uint first = pair * 8u + sg * 4u;
        const uint j_wbytes = (uint)JOINED_IN / 2u;
        const uint j_gprow = (uint)JOINED_IN / (uint)JOINED_GROUP;
        const uint j_sdiv = (uint)JOINED_GROUP / 16u;
        const device T* xp = x + lane * 16u;
        const device uchar* gw = (const device uchar*)gu_weights + (size_t)first * j_wbytes + lane * 8u;
        const device uchar* uw = (const device uchar*)gu_weights + (size_t)(JOINED_SI + first) * j_wbytes + lane * 8u;
        const device T* gs_p = gu_scales + (size_t)first * j_gprow + lane / j_sdiv;
        const device T* gb_p = gu_biases + (size_t)first * j_gprow + lane / j_sdiv;
        const device T* us_p = gu_scales + (size_t)(JOINED_SI + first) * j_gprow + lane / j_sdiv;
        const device T* ub_p = gu_biases + (size_t)(JOINED_SI + first) * j_gprow + lane / j_sdiv;
        float g_res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u_res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = 0u; k < (uint)JOINED_IN; k += 512u) {
            float xv[16];
            float xsum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 16u; i += 4u) {
                const T v0 = xp[i], v1 = xp[i + 1u], v2 = xp[i + 2u], v3 = xp[i + 3u];
                xsum += v0 + v1 + v2 + v3;
                xv[i]      = v0;
                xv[i + 1u] = v1 / 16.0f;
                xv[i + 2u] = v2 / 256.0f;
                xv[i + 3u] = v3 / 4096.0f;
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint2 gw2 = mtplx_stream_load((const device uint2*)(gw + j * j_wbytes));
                const uint2 uw2 = mtplx_stream_load((const device uint2*)(uw + j * j_wbytes));
                const ushort gws[4] = {
                    ushort(gw2.x & 0xffffu), ushort(gw2.x >> 16),
                    ushort(gw2.y & 0xffffu), ushort(gw2.y >> 16),
                };
                const ushort uws[4] = {
                    ushort(uw2.x & 0xffffu), ushort(uw2.x >> 16),
                    ushort(uw2.y & 0xffffu), ushort(uw2.y >> 16),
                };
                float ga = 0.0f, ua = 0.0f;
                #pragma clang loop unroll(full)
                for (uint p = 0u; p < 4u; ++p) {
                    ga += (xv[4u * p]      * (gws[p] & 0x000fu) +
                           xv[4u * p + 1u] * (gws[p] & 0x00f0u) +
                           xv[4u * p + 2u] * (gws[p] & 0x0f00u) +
                           xv[4u * p + 3u] * (gws[p] & 0xf000u));
                    ua += (xv[4u * p]      * (uws[p] & 0x000fu) +
                           xv[4u * p + 1u] * (uws[p] & 0x00f0u) +
                           xv[4u * p + 2u] * (uws[p] & 0x0f00u) +
                           xv[4u * p + 3u] * (uws[p] & 0xf000u));
                }
                g_res[j] += float(gs_p[j * j_gprow]) * ga + xsum * float(gb_p[j * j_gprow]);
                u_res[j] += float(us_p[j * j_gprow]) * ua + xsum * float(ub_p[j * j_gprow]);
            }
            xp += 512u;
            gw += 256u;
            uw += 256u;
            gs_p += 512u / (uint)JOINED_GROUP;
            gb_p += 512u / (uint)JOINED_GROUP;
            us_p += 512u / (uint)JOINED_GROUP;
            ub_p += 512u / (uint)JOINED_GROUP;
        }"""

_JOINED_PAIR_8_SOURCE = r"""        const uint first = pair * 8u + sg * 4u;
        const uint j_wbytes = (uint)JOINED_IN;
        const uint j_gprow = (uint)JOINED_IN / (uint)JOINED_GROUP;
        const uint j_sdiv = (uint)JOINED_GROUP / 8u;
        const device T* xp = x + lane * 8u;
        const device uchar* gw = (const device uchar*)gu_weights + (size_t)first * j_wbytes + lane * 8u;
        const device uchar* uw = (const device uchar*)gu_weights + (size_t)(JOINED_SI + first) * j_wbytes + lane * 8u;
        const device T* gs_p = gu_scales + (size_t)first * j_gprow + lane / j_sdiv;
        const device T* gb_p = gu_biases + (size_t)first * j_gprow + lane / j_sdiv;
        const device T* us_p = gu_scales + (size_t)(JOINED_SI + first) * j_gprow + lane / j_sdiv;
        const device T* ub_p = gu_biases + (size_t)(JOINED_SI + first) * j_gprow + lane / j_sdiv;
        float g_res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u_res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = 0u; k < (uint)JOINED_IN; k += 256u) {
            float xv[8];
            float xsum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                xv[i] = xp[i];
                xsum += xp[i];
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint2 gw2 = mtplx_stream_load((const device uint2*)(gw + j * j_wbytes));
                const uint2 uw2 = mtplx_stream_load((const device uint2*)(uw + j * j_wbytes));
                float ga = 0.0f, ua = 0.0f;
                ga += xv[0] * uchar(gw2.x & 0xffu);
                ga += xv[1] * uchar((gw2.x >> 8) & 0xffu);
                ga += xv[2] * uchar((gw2.x >> 16) & 0xffu);
                ga += xv[3] * uchar((gw2.x >> 24) & 0xffu);
                ga += xv[4] * uchar(gw2.y & 0xffu);
                ga += xv[5] * uchar((gw2.y >> 8) & 0xffu);
                ga += xv[6] * uchar((gw2.y >> 16) & 0xffu);
                ga += xv[7] * uchar((gw2.y >> 24) & 0xffu);
                ua += xv[0] * uchar(uw2.x & 0xffu);
                ua += xv[1] * uchar((uw2.x >> 8) & 0xffu);
                ua += xv[2] * uchar((uw2.x >> 16) & 0xffu);
                ua += xv[3] * uchar((uw2.x >> 24) & 0xffu);
                ua += xv[4] * uchar(uw2.y & 0xffu);
                ua += xv[5] * uchar((uw2.y >> 8) & 0xffu);
                ua += xv[6] * uchar((uw2.y >> 16) & 0xffu);
                ua += xv[7] * uchar((uw2.y >> 24) & 0xffu);
                g_res[j] += float(gs_p[j * j_gprow]) * ga + xsum * float(gb_p[j * j_gprow]);
                u_res[j] += float(us_p[j * j_gprow]) * ua + xsum * float(ub_p[j * j_gprow]);
            }
            xp += 256u;
            gw += 256u;
            uw += 256u;
            gs_p += 256u / (uint)JOINED_GROUP;
            gb_p += 256u / (uint)JOINED_GROUP;
            us_p += 256u / (uint)JOINED_GROUP;
            ub_p += 256u / (uint)JOINED_GROUP;
        }"""

_JOINED_SOURCE = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint block = threadgroup_position_in_grid.y;
    if (block < JOINED_ROUTER_BLOCKS) {
        qmv_fast_impl<T, JOINED_GROUP, JOINED_BITS>(
            router_weights, router_scales, router_biases, x, logits,
            JOINED_IN, JOINED_ROUTER, uint3(0, block, 0), sg, lane);
    } else if (block < JOINED_ROUTER_BLOCKS + JOINED_PAIR_BLOCKS) {
        const uint pair = block - JOINED_ROUTER_BLOCKS;
        // Single-pass shared gate+up+SwiGLU: compute pre-scaled (xv, xsum)
        // ONCE per K-block across all 4 gate rows and all 4 paired up rows,
        // eliminating 2x x loads and the intermediate gu_raw DRAM round-trip.
__JOINED_PAIR_LOOP__
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            g_res[j] = simd_sum(g_res[j]);
            u_res[j] = simd_sum(u_res[j]);
        }
        if (lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const T gate_value = T(g_res[j]);
                const T up_value = T(u_res[j]);
                const float silu = float(silu_table[as_type<ushort>(gate_value)]);
                shared_h[first + j] = T(silu * float(up_value));
            }
        }
    } else {
        qmv_impl<T, JOINED_GROUP, JOINED_BITS>(
            gate_weights, gate_scales, gate_biases, x, shared_logits,
            JOINED_IN, JOINED_ONE, uint3(0, 0, 0), sg, lane);
    }
"""


#: The joined form with the router's own template arguments, for packs whose
#: shared expert is narrower than the router (Bare Speed: router 8-bit, shared
#: expert and its gate 4-bit, all group 64).  The same statements; only the
#: router rows' product reads JOINED_ROUTER_GROUP and JOINED_ROUTER_BITS.
_JOINED_ROUTER_EDIT = (
    """        qmv_fast_impl<T, JOINED_GROUP, JOINED_BITS>(
            router_weights, router_scales, router_biases, x, logits,""",
    """        qmv_fast_impl<T, JOINED_ROUTER_GROUP, JOINED_ROUTER_BITS>(
            router_weights, router_scales, router_biases, x, logits,""",
)


@lru_cache(maxsize=None)
def _joined_kernel(
    group_size: int,
    bits: int,
    router_group: Optional[int] = None,
    router_bits: Optional[int] = None,
    *,
    hidden: int = HIDDEN,
    num_experts: int = _route.NUM_EXPERTS,
    shared_inter: int = INTERMEDIATE,
    stream_hint: Optional[bool] = None,
):
    """The joined launch; ``group_size`` and ``bits`` are the shared gate's and
    the shared gate+up pack's, ``router_*`` the router's when they differ."""

    templates, why = _qmv_templates()
    if templates is None:
        raise RuntimeError(why)
    h, e, si = int(hidden), int(num_experts), int(shared_inter)
    mixed = router_group is not None and (int(router_group), int(router_bits)) != (int(group_size), int(bits))
    pair_loop = _JOINED_PAIR_4_SOURCE if int(bits) == 4 else _JOINED_PAIR_8_SOURCE
    source = _JOINED_SOURCE.replace("__JOINED_PAIR_LOOP__", pair_loop, 1)
    if mixed:
        source = _edited(source, (_JOINED_ROUTER_EDIT,), "joined launch")
    router_lines = (
        f"constant constexpr int JOINED_ROUTER_GROUP = {int(router_group)};\n"
        f"constant constexpr int JOINED_ROUTER_BITS = {int(router_bits)};\n"
        if mixed
        else ""
    )
    header = templates + _m27.stream_load_metal_header(stream_hint) + router_lines + (
        f"constant int JOINED_IN = {h};\n"
        f"constant int JOINED_ROUTER = {e};\n"
        f"constant int JOINED_ONE = 1;\n"
        f"constant constexpr int JOINED_GROUP = {int(group_size)};\n"
        f"constant constexpr int JOINED_BITS = {int(bits)};\n"
        f"constant constexpr uint JOINED_SI = {si}u;\n"
        f"constant constexpr uint JOINED_ROUTER_BLOCKS = {e // 8}u;\n"
        f"constant constexpr uint JOINED_PAIR_BLOCKS = {si // 8}u;\n"
    )
    name = f"mtplx_moe_rows_joined_one_row_g{int(group_size)}_b{int(bits)}"
    if mixed:
        name += f"_router_g{int(router_group)}_b{int(router_bits)}"
    if (h, e, si) != (HIDDEN, _route.NUM_EXPERTS, INTERMEDIATE):
        name += f"_h{h}_e{e}_si{si}"
    if stream_hint is not None and bool(stream_hint) != _m27.agx3_or_newer():
        name += "_stream" if stream_hint else "_nostream"
    return mx.fast.metal_kernel(
        name=name,
        input_names=[
            "x", "router_weights", "router_scales", "router_biases",
            "gate_weights", "gate_scales", "gate_biases",
            "gu_weights", "gu_scales", "gu_biases", "silu_table",
        ],
        output_names=["logits", "shared_logits", "shared_h"],
        header=header,
        source=source,
    )


def _joined_reason(block: Any) -> Optional[str]:
    """Why this block's packs are not the shapes the joined launch calls the library for, or None.

    The shared gate and the shared expert's gate+up pack share one packing;
    the router has the same one, or is the 8-bit group-64 router beside a
    4-bit shared expert (Bare Speed), whose rows the joined launch then runs
    through the library's template at the router's own arguments.
    """

    shared = block.shared_expert
    router = (int(block.gate.group_size), int(block.gate.bits))
    first = (int(block.shared_expert_gate.group_size), int(block.shared_expert_gate.bits))
    if router != first and not (router == (_packing.ROUTER_GROUP, _packing.ROUTER_BITS) and first == (64, 4)):
        return "the router, shared gate and shared expert packs differ in quantization"
    num_experts = int(block.gate.weight.shape[0])
    shared_gu_rows = int(shared.gu_weight.shape[0])
    if num_experts <= 0 or num_experts % 8 != 0 or shared_gu_rows <= 0 or shared_gu_rows % 16 != 0:
        return "a pack has a bias or another row count"
    if hasattr(block, "num_experts") and int(block.num_experts) != num_experts:
        return "a pack has a bias or another row count"
    packs = (
        (block.gate, block.gate.weight, num_experts),
        (block.shared_expert_gate, block.shared_expert_gate.weight, 1),
        (shared, shared.gu_weight, shared_gu_rows),
    )
    for owner, weight, rows in packs:
        want = router if owner is block.gate else first
        if (int(owner.group_size), int(owner.bits)) != want or getattr(owner, "mode", "affine") != "affine":
            return "the router, shared gate and shared expert packs differ in quantization"
        if "bias" in owner or int(weight.shape[0]) != rows:
            return "a pack has a bias or another row count"
    if first[1] not in (4, 8) or router[1] not in (4, 8):
        return "the library serves these shapes with other kernels"
    if hasattr(block.gate, "scales"):
        hidden = int(block.gate.weight.shape[1]) * (32 // router[1])
        shared_fast_block = 512 if first[1] == 4 else 256
        router_fast_block = 512 if router[1] == 4 else 256
        if (
            hidden <= 0
            or hidden % shared_fast_block != 0
            or hidden % router_fast_block != 0
            or int(block.shared_expert_gate.weight.shape[1]) * (32 // first[1]) != hidden
            or int(shared.gu_weight.shape[1]) * (32 // first[1]) != hidden
        ):
            return "the library serves these shapes with other kernels"
    elif HIDDEN % 512 != 0:
        return "the library serves these shapes with other kernels"
    return None


def _joined_kernel_for(
    block: Any,
    *,
    hidden: int = HIDDEN,
    num_experts: int = _route.NUM_EXPERTS,
    shared_inter: int = INTERMEDIATE,
):
    shared = (int(block.shared_expert_gate.group_size), int(block.shared_expert_gate.bits))
    router = (int(block.gate.group_size), int(block.gate.bits))
    use_hint = _m27.stream_weight_hint_enabled()
    if router == shared:
        return _joined_kernel(
            *shared, hidden=hidden, num_experts=num_experts, shared_inter=shared_inter, stream_hint=use_hint
        )
    return _joined_kernel(
        *shared, *router, hidden=hidden, num_experts=num_experts, shared_inter=shared_inter, stream_hint=use_hint
    )


def joined_logits(block: Any, flat: mx.array, silu: mx.array):
    """``(logits [1, experts], shared_logits [1], shared_h [1, shared_inter])`` of one row, one launch."""

    router, gate, gu, _down_pack, _shared_down = _shared._block_packs(block)
    hidden = int(flat.shape[-1])
    num_experts = int(router[0].shape[0])
    shared_inter = int(gu[0].shape[0]) // 2
    blocks = num_experts // 8 + shared_inter // 8 + 1
    logits, shared_logits, shared_h = _joined_kernel_for(
        block, hidden=hidden, num_experts=num_experts, shared_inter=shared_inter
    )(
        inputs=[flat.reshape(-1), *router, *gate, *gu, silu],
        template=[("T", flat.dtype)],
        grid=(JOINED_THREADS, blocks, 1),
        threadgroup=(JOINED_THREADS, 1, 1),
        output_shapes=[(1, num_experts), (1,), (1, shared_inter)],
        output_dtypes=[flat.dtype] * 3,
    )
    return logits, shared_logits, shared_h


# The joined form's last launch: the routed down product, the weighted sum and
# the residual write, with the shared expert's down product beside them in the
# extra simdgroup, as the four-row lane has it.  At one row that product is
# the library's one-vector ``qmv_fast_impl`` (when ``shared_inter`` is a whole
# fast-block multiple, e.g. 512) or ``qmv_impl`` (otherwise, e.g. 640), called
# through the installed template for the four outputs this threadgroup owns;
# its first lane then hands the four stored values to the tail.
_ONE_ROW_SHARED_PASS = """
    if (simd_group == SHARED_SIMDGROUP) {
        qmv_impl<bfloat, JOINED_GROUP, JOINED_BITS>(
            (const device uint32_t*)shared_weights, shared_scales, shared_biases, shared_h, shared_raw,
            JOINED_DK, JOINED_DOUT, uint3(0, output_base / 8u, 0), (output_base % 8u) / 4u, lane);
        if (lane == 0u) {
            for (uint j = 0; j < OUTPUTS_PER_SIMD; ++j) {
                shared_dots[j] = float(shared_raw[output_base + j]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""


def _one_row_shared_down_uses_fast(shared_inter: int, hidden: int, bits: int) -> bool:
    """True when MLX's one-row ``quantized_matmul`` picks ``qmv_fast_impl``."""

    fast_block = 512 if int(bits) == 4 else 256
    return int(shared_inter) % fast_block == 0 and int(hidden) % 8 == 0


@lru_cache(maxsize=None)
def _joined_down_kernel(
    group_size: int,
    bits: int,
    routed_group: int = 32,
    *,
    hidden: int = HIDDEN,
    top_k: int = TOP_K,
    k: int = INTERMEDIATE,
    shared_inter: int = INTERMEDIATE,
    hc_count: int = 4,
    dtype: Any = mx.bfloat16,
):
    """``group_size`` and ``bits`` are the shared down pack's; ``routed_group`` the routed down pack's."""

    dtype = check_stream_dtype(dtype, "moe_rows")
    templates, why = _qmv_templates()
    if templates is None:
        raise RuntimeError(why)
    h, tk, ki, si, hc = int(hidden), int(top_k), int(k), int(shared_inter), int(hc_count)
    use_fast_shared = _one_row_shared_down_uses_fast(si, h, bits)
    one_row_pass = (
        _ONE_ROW_SHARED_PASS.replace("qmv_impl<", "qmv_fast_impl<", 1)
        if use_fast_shared
        else _ONE_ROW_SHARED_PASS
    )
    base_edits = _shared.down_edits(int(bits), top_k=tk, shared_inter=si)
    edits = []
    swapped = 0
    for before, after in base_edits:
        if before == "    threadgroup_barrier(mem_flags::mem_threadgroup);\n":
            after = one_row_pass
            swapped += 1
        edits.append((before, after))
    if swapped != 1:
        raise RuntimeError("the four-row routed-down edits no longer carry the shared pass this kernel replaces")
    edits.append(("float(shared_factor[row]) * float(bfloat(shared_dots[out]))", _FACTOR_TABLE + " * float(bfloat(shared_dots[out]))"))
    source = _stage3_k.routed_down_parallel_body(
        top_k=tk, k=ki, hidden=h, hc_count=hc, residual=True
    )
    for before, after in edits:
        if source.count(before) != 1:
            raise RuntimeError("the routed-down source changed; an edit of the one-row form no longer applies once")
        source = source.replace(before, after)
    header = specialize(
        _stage3_k.routed_down_header(
            routed_group, rows=4, top_k=tk, k=ki, hidden=h
        ),
        dtype,
    ) + templates + (
        f"constant int JOINED_DK = {si};\n"
        f"constant int JOINED_DOUT = {h};\n"
        f"constant constexpr int JOINED_GROUP = {int(group_size)};\n"
        f"constant constexpr int JOINED_BITS = {int(bits)};\n"
    )
    routed_suffix = "" if int(routed_group) == 32 else f"_routed_g{int(routed_group)}"
    is_default = (h, tk, ki, si, hc) == (HIDDEN, TOP_K, INTERMEDIATE, INTERMEDIATE, 4)
    geom_suffix = "" if is_default else f"_h{h}_k{tk}_d{ki}_si{si}_hc{hc}"
    fast_suffix = "_fast" if use_fast_shared else ""
    return mx.fast.metal_kernel(
        name=f"mtplx_moe_rows_routed_down_shared_one_row_g{int(group_size)}_b{int(bits)}{routed_suffix}{geom_suffix}{fast_suffix}{kernel_suffix(dtype)}",
        input_names=[
            "routed_h", "weights", "scales", "biases", "expert_ids", "route_scores",
            "shared_h", "shared_weights", "shared_scales", "shared_biases",
            "shared_factor", "hyper", "inject", "gate_table",
        ],
        output_names=["output", "shared_raw"],
        header=header,
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )


def _joined_down_reason(block: Any) -> Optional[str]:
    proj = block.shared_expert.down_proj
    if getattr(proj, "mode", "affine") != "affine" or "bias" in proj:
        return "the shared expert's down pack has a bias or another quantization mode"
    bits = int(proj.bits)
    if bits not in (4, 8):
        return "the shared expert's down pack has another shape"
    hidden = int(proj.weight.shape[0])
    shared_inter = int(proj.weight.shape[1]) * (32 // bits)
    if hidden <= 0 or hidden % 8 != 0 or shared_inter <= 0 or shared_inter % int(proj.group_size) != 0:
        return "the shared expert's down pack has another shape"
    return None


def _joined_routed_down(
    block: Any,
    inputs,
    shape,
    *,
    geom: _shared.MoeGeometry = _shared.DEFAULT_GEOMETRY,
):
    dtype = check_stream_dtype(inputs[0].dtype, "moe_rows")
    proj = block.shared_expert.down_proj
    routed_group = int(block.switch_mlp.down_proj.group_size)
    threads = _shared.down_threads_for(geom.top_k)
    output, _shared_raw = _joined_down_kernel(
        int(proj.group_size),
        int(proj.bits),
        routed_group,
        hidden=geom.hidden,
        top_k=geom.top_k,
        k=geom.inter,
        shared_inter=geom.shared_inter,
        hc_count=geom.hc_count,
        dtype=dtype,
    )(
        inputs=inputs,
        grid=(geom.hidden // 4 * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(1, geom.hc_count * geom.hidden), (geom.hidden,)],
        output_dtypes=[dtype, dtype],
    )
    return output.reshape(*shape)


def _library_one_row(x, router, gate, gu, *, group_size: int, bits: int, router_group: Optional[int] = None, router_bits: Optional[int] = None):
    """The three library products and the stock activation of one row: what the joined launch replaces."""

    import mlx.nn as nn

    def product(pack, g=group_size, b=bits):
        return mx.quantized_matmul(x, *pack, transpose=True, group_size=g, bits=b)

    logits = product(router, router_group or group_size, router_bits or bits)
    shared_logits = product(gate)
    gate_rows, up_rows = mx.split(product(gu), 2, axis=-1)
    return logits.reshape(1, -1), shared_logits.reshape(1), (nn.silu(gate_rows) * up_rows).reshape(1, -1)


def _joined_probe(
    *,
    hidden: int = HIDDEN,
    num_experts: int = _route.NUM_EXPERTS,
    shared_inter: int = INTERMEDIATE,
    dtypes: tuple[Any, ...] = SUPPORTED_STREAM_DTYPES,
) -> Optional[str]:
    """None when the joined launch gives the library's bits on random packs here, compiled and eager."""

    _templates, why = _qmv_templates()
    if why is not None:
        return why
    h, e, si = int(hidden), int(num_experts), int(shared_inter)

    class _Pack:
        def __init__(self, weight, scales, biases, group_size, bits):
            self.weight, self.scales, self.biases = weight, scales, biases
            self.gu_weight, self.gu_scales, self.gu_biases = weight, scales, biases
            self.group_size, self.bits, self.mode = group_size, bits, "affine"

        def __contains__(self, name):
            return False

    # (shared group, shared bits, router group, router bits): uniform packs, and
    # Bare Speed's 8-bit router beside its 4-bit shared expert.
    for dtype in dtypes:
        dtype = check_stream_dtype(dtype, "moe_rows")
        for group_size, bits, router_group, router_bits in ((64, 8, 64, 8), (32, 4, 32, 4), (64, 4, 64, 8)):
            for seed in (1, 2):
                keys = mx.random.split(mx.random.key(9100 + seed + bits + (router_bits != bits)), 4)
                packs = []
                for key, rows in zip(keys[:3], (e, 1, 2 * si)):
                    g, b = (router_group, router_bits) if rows == e else (group_size, bits)
                    dense = mx.random.normal((rows, h), key=key) * 0.05
                    weight, scales, biases = mx.quantize(dense, group_size=g, bits=b)
                    packs.append(_Pack(weight, scales.astype(dtype), biases.astype(dtype), g, b))
                x = (mx.random.normal((1, 1, h), key=keys[3]) * (2.0 if seed == 1 else 30.0)).astype(dtype)

                class _Block:
                    gate, shared_expert_gate, shared_expert = packs

                    class switch_mlp:  # noqa: N801 - only its down pack's fields are read
                        down_proj = packs[0]

                _Block.shared_expert.down_proj = packs[0]
                fields = [(pack.weight, pack.scales, pack.biases) for pack in packs]
                for context in (launch_cuts.COMPILED, launch_cuts.EAGER_PLAIN):
                    silu, _gates = _tables(context, dtype)
                    want = _in_context(
                        context,
                        lambda a: _library_one_row(
                            a, *fields, group_size=group_size, bits=bits, router_group=router_group, router_bits=router_bits
                        ),
                        x,
                    )
                    got = _in_context(context, lambda a: joined_logits(_Block, a.reshape(1, h), silu), x)
                    for name, left, right in zip(("router logits", "shared gate logit", "shared activation"), want, got):
                        if not launch_cuts.bits_equal(left, right):
                            return f"{name} differs from the library's product ({dtype}, {bits}-bit, {context})"
    return None


launch_cuts.register(
    JOINED_CUT,
    "A",
    "one-row expert block: router, shared gate, shared gate/up rows and the activation in one launch of the library's own product templates",
    _joined_probe,
)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def gate_table(fused: bool, dtype: Any = mx.bfloat16) -> mx.array:
    """The shared gate's sigmoid at every 16-bit input of ``dtype``, in one lowering."""

    from mtplx.kernels import hc_verify_read

    dtype = check_stream_dtype(dtype, "moe_rows")
    table = hc_verify_read.sigmoid_table(dtype)
    half = mx.contiguous(table[: 1 << 16] if fused else table[1 << 16 :])
    mx.eval(half)
    return half


def _tables(context: str, dtype: Any = mx.bfloat16):
    dtype = check_stream_dtype(dtype, "moe_rows")
    compiled = context == launch_cuts.COMPILED
    silu = _shared.silu_table(True if _shared._tables_agree(dtype) else compiled, dtype)
    return silu, gate_table(context != launch_cuts.EAGER_PLAIN, dtype)


def _tables_check(dtype: Any = mx.bfloat16) -> Optional[str]:
    """Each gate table against the stock lowering that reads it, at every input."""

    from mtplx.attention_context import attention_phase
    from mtplx.attention_math import attention_gate

    dtype = check_stream_dtype(dtype, "moe_rows")
    values = _shared._all_values(dtype)
    other = mx.view(((mx.arange(1 << 16, dtype=mx.uint32) * 40503) % (1 << 16)).astype(mx.uint16), dtype)
    finite = mx.abs(values.astype(mx.float32)) < float("inf")
    for fused, phase in ((True, "decode_verify"), (False, "ar_decode")):
        with attention_phase(phase):
            want = attention_gate(other, values)
        got = (gate_table(fused, dtype).astype(mx.float32) * other.astype(mx.float32)).astype(dtype)
        nan = mx.logical_or(mx.isnan(want.astype(mx.float32)), mx.isnan(got.astype(mx.float32)))
        same = mx.view(want, mx.uint16) == mx.view(got, mx.uint16)
        ok = mx.all(mx.logical_or(mx.logical_or(same, nan), mx.logical_not(finite)))
        mx.eval(ok)
        if not bool(ok.item()):
            return f"the shared gate no longer matches its table ({dtype}, {phase})"
    return None


# ---------------------------------------------------------------------------
# The block
# ---------------------------------------------------------------------------


def forward(block: Any, x: mx.array, hyper: mx.array, inject: mx.array, context: str, form: str) -> mx.array:
    """The streams after the expert block: ``x`` is ``[1, rows, hidden]``."""

    from mtplx.compile_state import in_compiled_step_body

    if context == launch_cuts.EAGER_PLAIN and in_compiled_step_body():
        context = launch_cuts.COMPILED
    dtype = check_stream_dtype(x.dtype, "moe_rows")
    geom = _geom_of(block, inject=inject)
    rows = int(x.size // geom.hidden)
    flat = x.reshape(rows, geom.hidden)
    silu, gates = _tables(context, dtype)
    router, gate, gu, down, shared_down = _shared._block_packs(block)
    routed = block.switch_mlp
    packing = _packing_of(block)
    if form == "merged":
        vec_lanes = _vec_lanes(rows)
        threads = _route.ROWS_PER_TG * _route.K_LANES * vec_lanes
        total_blocks = _shared.router_blocks_for(geom.num_experts) + _shared.pair_blocks_for(geom.shared_inter)
        logits, shared_logits, shared_h = _logits_kernel(
            rows,
            packing.shared_bits,
            hidden=geom.hidden,
            num_experts=geom.num_experts,
            intermediate=geom.shared_inter,
            dtype=dtype,
        )(
            inputs=[flat, *router, *gate, *gu, silu],
            template=[("VEC_LANES", vec_lanes)],
            grid=(threads * total_blocks, 1, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(rows, geom.num_experts), (rows,), (rows, geom.shared_inter)],
            output_dtypes=[dtype, dtype, dtype],
        )
    elif form in ("joined", "joined_front"):
        launch_cuts.engaged(JOINED_CUT)
        logits, shared_logits, shared_h = joined_logits(block, flat, silu)
    else:
        logits = block.gate(x).reshape(rows, geom.num_experts)
        shared_logits = block.shared_expert_gate(x).reshape(rows)
    expert_ids, route_scores, _standalone_factor = _tail(
        logits, shared_logits, rows, num_experts=geom.num_experts, top_k=geom.top_k
    )

    from mtplx.kernels import expert_count

    expert_count.collect(expert_ids)  # measuring switch; nothing unless it is set
    routed_h = routed_glu(
        flat,
        routed.gu_weight,
        routed.gu_scales,
        routed.gu_biases,
        expert_ids,
        silu,
        rows,
        packing.routed_group,
        hidden=geom.hidden,
        top_k=geom.top_k,
        intermediate=geom.inter,
    )
    if form == "merged":
        inputs = [routed_h, *down, expert_ids, route_scores, shared_h, *shared_down, shared_logits, hyper, inject, gates]
    elif form == "joined":
        inputs = [routed_h, *down, expert_ids, route_scores, shared_h, *shared_down, shared_logits, hyper, inject, gates]
        return _joined_routed_down(block, inputs, hyper.shape, geom=geom)
    else:
        if form == "joined_front":
            # The shared expert's down product stays the library's own.
            from mtplx.models.qwen4_exp import _linear

            stock_shared = _linear(
                block.shared_expert.down_proj, shared_h.reshape(1, rows, geom.shared_inter)
            ).reshape(rows, geom.hidden)
        else:
            stock_shared = block.shared_expert(x).reshape(rows, geom.hidden)
        inputs = [routed_h, *down, expert_ids, route_scores, stock_shared, shared_logits, hyper, inject, gates]
    return _routed_down(inputs, rows, form == "merged", hyper.shape, packing, geom=geom)


def _stock(block: Any, x: mx.array, hyper: mx.array, inject: mx.array) -> mx.array:
    from mtplx.models.qwen4_exp import SparseMoeBlock, _hyper_residual_write

    return _hyper_residual_write(hyper, SparseMoeBlock.__call__(block, x), inject)


def _in_context(context: str, fn, *args):
    """``fn(*args)`` as ``context`` runs it."""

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


def _probe_case(
    block: Any,
    rows: int,
    context: str,
    form: str,
    seed: int,
    *,
    geom: Optional[_shared.MoeGeometry] = None,
) -> Optional[str]:
    g = geom or _geom_of(block)
    dtype = _block_dtype(block)
    keys = mx.random.split(mx.random.key(seed), 3)
    x = (mx.random.normal((1, rows, g.hidden), key=keys[0]) * 2.0).astype(dtype)
    hyper = mx.random.normal((1, rows, g.hc_count * g.hidden), key=keys[1]).astype(dtype)
    inject = mx.random.normal((1, rows, g.hc_count), key=keys[2]).astype(dtype)
    want = _in_context(context, lambda a, b, c: _stock(block, a, b, c), x, hyper, inject)
    got = _in_context(context, lambda a, b, c: forward(block, a, b, c, context, form), x, hyper, inject)
    if not launch_cuts.bits_equal(want, got):
        return f"the block's output differs from the stock block ({form} form)"
    return None


def _ensure_tables_ready(dtype: Any = mx.bfloat16) -> Optional[str]:
    """Lazily verify and initialize sigmoid and SiLU tables for ``dtype``."""

    stream_dtype = check_stream_dtype(dtype, "moe_rows")
    if stream_dtype not in _CHECKED_TABLE_DTYPES:
        why = _tables_check(stream_dtype)
        if why is not None:
            return why
        _CHECKED_TABLE_DTYPES.add(stream_dtype)
    _tables(launch_cuts.EAGER_PLAIN, stream_dtype)
    return None


def reset_state() -> None:
    _SERVED.clear()
    _ENGAGED.clear()
    _REPORT.clear()
    _CHECKED_TABLE_DTYPES.clear()
    _DRAFT.update(
        bound=False,
        reason="not installed",
        engaged=0,
        compiled_bound=False,
        compiled_reason="not installed",
        compiled_engaged=0,
    )


def install(layers) -> dict[str, Any]:
    """Prove each decode width in each context, on the first and last layers' own packs.

    Called after the four-row lane and ``moe_shared`` are installed (model
    build, no trace).  A layer's packs were checked by those installs; what a
    width adds is which product the library runs there, which does not depend
    on the layer, so two layers' packs are the sample.
    """

    reset_state()
    layers = tuple(layers)
    report: dict[str, Any] = {"cut": CUT, "served": {}, "declined": {}}
    _REPORT.update(report)
    if not launch_cuts.serves(CUT):
        report["declined"]["all"] = "switch off"
        return report
    bound = [layer for layer in layers if getattr(layer.mlp, _shared._ATTR, None) is not None]
    if not bound or len(bound) != len(layers):
        report["declined"]["all"] = "the four-row expert lane with its shared rows is not on every layer"
        return report
    stream_dtype = _block_dtype(layers[0].mlp)
    try:
        why = _ensure_tables_ready(stream_dtype)
    except Exception as exc:  # noqa: BLE001 - a table that cannot be checked leaves the stock block serving
        why = f"{type(exc).__name__}: {exc}"
    if why is not None:
        report["declined"]["all"] = why
        launch_cuts.declined(CUT, f"expert block: {why}")
        return report
    sample = (layers[0], layers[-1])
    seed = 8800
    for rows in launch_cuts.DECODE_WIDTHS:
        if rows == 4:
            continue  # the shipped lane
        for context in launch_cuts.CONTEXTS:
            if context == launch_cuts.EAGER_PLAIN and rows != 1:
                continue
            reasons = []
            for form in FORMS:
                if form == "merged" and rows < 2:
                    continue
                if form in ("joined", "joined_front"):
                    if rows != 1 or not launch_cuts.serves(JOINED_CUT):
                        continue
                    checks = [_joined_reason] + ([_joined_down_reason] if form == "joined" else [])
                    unfit = [why for layer in layers for check in checks if (why := check(layer.mlp))]
                    if unfit:
                        reasons.append(unfit[0])
                        continue
                why = None
                for layer in sample:
                    block = layer.mlp
                    geom = _geom_of(block, layer=layer)
                    seed += 1
                    try:
                        why = _probe_case(block, rows, context, form, seed, geom=geom)
                    except Exception as exc:  # noqa: BLE001 - a build failure or a refused dispatch
                        why = f"{type(exc).__name__}: {exc}"
                    if why is not None:
                        break
                if why is None:
                    _SERVED[(rows, context)] = form
                    report["served"][f"{rows} rows, {context}"] = form
                    break
                reasons.append(why)
            if (rows, context) not in _SERVED:
                reason = "; ".join(reasons)
                report["declined"][f"{rows} rows, {context}"] = reason
                launch_cuts.declined(CUT, f"expert block {context} {rows} rows: {reason}")
    print(
        f"[mtplx] expert block at more widths: {report['served']}; "
        f"kept the stock block for {report['declined']}",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# The draft head's layer (launch cut ``moe_draft_row``, class A).
#
# A draft step runs the head's one decoder layer at one row, three times a
# round, eagerly on MLX's path, where every launch costs host time.  Its
# expert block was the stock chain: 26 launches.  With the head's gate and up
# packs fused at load (``qwen4_exp._fuse_mtp_gate_up``) the block is the
# trunk's block, and the one-row joined form serves it in 4.
#
# A draft forward runs outside the decode phases (phase ``unknown``), where
# the stock block lowers its gates as the eager one-row decode forward does
# (``attention_math.attention_gate``: only ``decode_verify`` fuses), so the
# form is the ``eager_plain`` one.  It is proven here on the head's own packs
# in that phase, bit for bit, before the layer is bound; the proposal law
# would hold either way (speculative acceptance is exact for any proposal).
# ---------------------------------------------------------------------------

DRAFT_CUT = "moe_draft_row"
_DRAFT_ATTR = "_mtplx_moe_draft_row"
_DRAFT_COMPILED_ATTR = "_mtplx_moe_draft_row_compiled"
_DRAFT: dict[str, Any] = {
    "bound": False,
    "reason": "not installed",
    "engaged": 0,
    "compiled_bound": False,
    "compiled_reason": "not installed",
    "compiled_engaged": 0,
}


def _draft_probe() -> Optional[str]:
    """None when the one-row joined form is this GPU's (its own cut proved it against the library)."""

    if not launch_cuts.serves(JOINED_CUT):
        return "the one-row joined form is off or unproven here"
    return None


launch_cuts.register(
    DRAFT_CUT,
    "A",
    "the draft head's expert block at one row in the joined form (22 launches fewer per draft step)",
    _draft_probe,
)


def _draft_case(
    block: Any,
    seed: int,
    *,
    geom: Optional[_shared.MoeGeometry] = None,
) -> Optional[str]:
    """The joined form against the stock block on its own packs, in the phase a draft step runs in."""

    from mtplx.attention_context import attention_phase

    g = geom or _geom_of(block)
    dtype = _block_dtype(block)
    keys = mx.random.split(mx.random.key(seed), 3)
    x = (mx.random.normal((1, 1, g.hidden), key=keys[0]) * 2.0).astype(dtype)
    hyper = mx.random.normal((1, 1, g.hc_count * g.hidden), key=keys[1]).astype(dtype)
    inject = mx.random.normal((1, 1, g.hc_count), key=keys[2]).astype(dtype)
    with attention_phase("unknown"):
        want = _stock(block, x, hyper, inject)
        got = forward(block, x, hyper, inject, launch_cuts.EAGER_PLAIN, "joined")
        mx.eval(want, got)
    if not launch_cuts.bits_equal(want, got):
        return "the block's output differs from the stock block (joined form, draft phase)"
    return None


def _draft_case_compiled(
    block: Any,
    seed: int,
    *,
    geom: Optional[_shared.MoeGeometry] = None,
) -> Optional[str]:
    """The joined form against the compiled stock block in the native draft chain phase."""

    from mtplx.attention_context import attention_phase
    from mtplx.compile_state import compiled_step_body

    g = geom or _geom_of(block)
    dtype = _block_dtype(block)
    keys = mx.random.split(mx.random.key(seed), 3)
    x = (mx.random.normal((1, 1, g.hidden), key=keys[0]) * 2.0).astype(dtype)
    hyper = mx.random.normal((1, 1, g.hc_count * g.hidden), key=keys[1]).astype(dtype)
    inject = mx.random.normal((1, 1, g.hc_count), key=keys[2]).astype(dtype)
    with attention_phase("unknown"), compiled_step_body():
        want = mx.compile(lambda a, b, c: _stock(block, a, b, c))(x, hyper, inject)
        got = mx.compile(
            lambda a, b, c: forward(block, a, b, c, launch_cuts.COMPILED, "joined")
        )(x, hyper, inject)
        mx.eval(want, got)
    if not launch_cuts.bits_equal(want, got):
        return (
            "the block's output differs from the compiled stock block "
            "(joined form, compiled draft phase)"
        )
    return None


def install_draft_layer(layer: Any) -> dict[str, Any]:
    """Bind the draft head's layer to the one-row joined form when its own packs prove it.

    Proves and binds ``mtp.layers[0]`` standalone for both eager and compiled
    (``qwen4.draft``) contexts, lazily verifying and initializing the SiLU and
    sigmoid tables for the head's stream dtype so 8-bit and mixed-bit trunks do
    not block the 4-launch draft head lane. Model build, no trace.
    """

    report: dict[str, Any] = {"cut": DRAFT_CUT, "bound": False, "reason": None}
    _DRAFT.update(
        bound=False,
        reason=None,
        engaged=0,
        compiled_bound=False,
        compiled_reason=None,
        compiled_engaged=0,
    )
    if layer is not None:
        setattr(layer, _DRAFT_ATTR, None)
        setattr(layer, _DRAFT_COMPILED_ATTR, None)
    why: Optional[str] = None
    compiled_why: Optional[str] = None
    if layer is None:
        why = "no draft head layer"
    elif not launch_cuts.serves(DRAFT_CUT):
        why = "switch off or probe failed"
    else:
        block = getattr(layer, "mlp", None)
        if block is None:
            why = "no draft head expert block"
        else:
            try:
                from mtplx.qwen4_m4_stage3 import _validate_block_contract

                setattr(block, _shared._PACKING_ATTR, _validate_block_contract(block, index=0))
                geom = _shared.geometry_of(block, layer=layer)
                setattr(block, _shared._GEOM_ATTR, geom)
                why = _shared._contract(block) or _joined_reason(block) or _joined_down_reason(block)
                stream_dtype = _block_dtype(block)
                if why is None:
                    why = _ensure_tables_ready(stream_dtype)
                if why is None:
                    for seed in (8901, 8902, 8903):
                        why = _draft_case(block, seed, geom=geom)
                        if why is not None:
                            break
                if why is None:
                    try:
                        _tables(launch_cuts.COMPILED, stream_dtype)
                        for seed in (8901, 8902, 8903):
                            compiled_why = _draft_case_compiled(block, seed, geom=geom)
                            if compiled_why is not None:
                                break
                    except Exception as exc:  # noqa: BLE001 - unproven compiled draft stays on stock chain
                        compiled_why = f"{type(exc).__name__}: {exc}"
            except Exception as exc:  # noqa: BLE001 - a block that cannot be proven keeps the stock chain
                why = f"{type(exc).__name__}: {exc}"
    if why is None:
        setattr(layer, _DRAFT_ATTR, "joined")
        compiled_ok = compiled_why is None
        if compiled_ok:
            setattr(layer, _DRAFT_COMPILED_ATTR, "joined")
        report["bound"] = True
        _DRAFT.update(
            bound=True,
            reason=None,
            compiled_bound=compiled_ok,
            compiled_reason=compiled_why,
        )
        scope = "eager+compiled" if compiled_ok else "eager-only"
        print(
            f"[mtplx] draft head expert block bound at one row (joined form, 4 launches, {scope})",
            flush=True,
        )
    else:
        report["reason"] = why
        _DRAFT.update(bound=False, reason=why, compiled_bound=False, compiled_reason=why)
        if layer is not None and launch_cuts.requested(DRAFT_CUT):
            launch_cuts.declined(DRAFT_CUT, f"install: {why}")
            print(f"[mtplx] launch cut {DRAFT_CUT}: the draft head keeps the stock expert block: {why}", flush=True)
    return report


def draft_form(layer: Any, rows: int, dtype) -> Optional[str]:
    """``"joined"`` when this call of the draft head's layer takes the one-row lane, else None."""

    if rows != 1 or dtype not in SUPPORTED_STREAM_DTYPES or not launch_cuts.requested(DRAFT_CUT):
        return None
    from mtplx.attention_context import current_attention_phase
    from mtplx.compile_state import in_compiled_step_body

    in_compiled = in_compiled_step_body()
    attr = _DRAFT_COMPILED_ATTR if in_compiled else _DRAFT_ATTR
    if getattr(layer, attr, None) is None:
        if in_compiled and getattr(layer, _DRAFT_ATTR, None) is not None:
            launch_cuts.declined(DRAFT_CUT, "compiled draft lowering not proven")
        return None
    if current_attention_phase() != "unknown":
        # A prefill tail or non-draft decode phase keeps the stock chain.
        launch_cuts.declined(DRAFT_CUT, "a draft layer call outside the draft phase")
        return None
    from mtplx.models.qwen4_exp import _fused_moe_decode_enabled, _fused_moe_verify_enabled

    if _fused_moe_decode_enabled() or _fused_moe_verify_enabled():
        return None  # an operator's own expert lane keeps its calls
    return "joined"


def note_draft_engaged() -> None:
    from mtplx.compile_state import in_compiled_step_body

    _DRAFT["engaged"] += 1
    if in_compiled_step_body():
        _DRAFT["compiled_engaged"] = int(_DRAFT.get("compiled_engaged", 0)) + 1
    launch_cuts.engaged(DRAFT_CUT)
    if _DRAFT["engaged"] == 1:
        print("[mtplx] draft head expert block engaged at one row (joined form)", flush=True)


def draft_engagement() -> dict[str, Any]:
    return dict(_DRAFT)


def form_for(layer: Any, rows: int) -> Optional[tuple[str, str]]:
    """``(context, form)`` when this layer's expert block is served at ``rows`` here."""

    if not _SERVED:
        return None
    context = launch_cuts.call_context()
    form = _SERVED.get((rows, context))
    if form is None or not launch_cuts.requested(CUT):
        return None
    if getattr(layer.mlp, _shared._ATTR, None) is None:
        return None
    from mtplx.models.qwen4_exp import _fused_moe_decode_enabled, _fused_moe_verify_enabled

    if _fused_moe_decode_enabled() or _fused_moe_verify_enabled():
        return None  # an operator's own expert lane keeps its calls
    return context, form


def note_engaged(rows: int, context: str, form: str) -> None:
    launch_cuts.note_width(rows)
    if (rows, context) not in _ENGAGED:
        _ENGAGED.add((rows, context))
        print(
            f"[mtplx] expert block engaged at {rows} row{'s' if rows != 1 else ''} "
            f"({context}, {form} form)",
            flush=True,
        )


def engagement() -> dict[str, Any]:
    return {
        "served": {f"{rows} rows, {context}": form for (rows, context), form in sorted(_SERVED.items())},
        "engaged": sorted(f"{rows} rows, {context}" for rows, context in _ENGAGED),
        "declined": dict(_REPORT.get("declined", {})),
    }


__all__ = [
    "CUT",
    "DRAFT_CUT",
    "draft_engagement",
    "draft_form",
    "engagement",
    "form_for",
    "forward",
    "install",
    "install_draft_layer",
    "note_draft_engaged",
    "note_engaged",
    "reset_state",
]
