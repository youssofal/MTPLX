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
from mtplx.kernels import moe_shared as _shared
from mtplx.kernels import qwen4_m4_route as _route
from mtplx.kernels import qwen4_m4_routed_down as _down
from mtplx.kernels import qwen4_m4_routed_glu as _glu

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


@lru_cache(maxsize=None)
def _glu_kernel(routed_group: int = 32):
    name = "mtplx_moe_rows_paired_routed_glu"
    return mx.fast.metal_kernel(
        name=name if int(routed_group) == 32 else f"{name}_g{int(routed_group)}",
        input_names=["value", "weights", "scales", "biases", "expert_ids", "silu_table"],
        output_names=["routed_h"],
        header=_glu.header(routed_group),
        source=_edited(_glu._SOURCE, _GLU_EDITS, "routed gate and up"),
        ensure_row_contiguous=True,
    )


def routed_glu(x, weights, scales, biases, expert_ids, table, rows: int, routed_group: int = 32):
    (routed_h,) = _glu_kernel(int(routed_group))(
        inputs=[x, weights, scales, biases, expert_ids, table],
        grid=(INTERMEDIATE // _glu.OUTPUTS_PER_THREADGROUP * _glu.THREADS, rows * TOP_K, 1),
        threadgroup=(_glu.THREADS, 1, 1),
        output_shapes=[(rows, TOP_K, INTERMEDIATE)],
        output_dtypes=[mx.bfloat16],
    )
    return routed_h


# ---------------------------------------------------------------------------
# Routed down, weighted sum, shared expert, residual write: the shipped
# kernels with the shared gate's sigmoid read from the context's table.  The
# ``shared_factor`` input carries the gate's logits.
# ---------------------------------------------------------------------------

_FACTOR_TABLE = "float(gate_table[as_type<ushort>(shared_factor[row])])"


@lru_cache(maxsize=None)
def _down_kernel(merged: bool, packing: _packing.ExpertPacking = _packing.OPTIMIZED_SPEED):
    if merged:
        source = _edited(
            _shared.routed_down_shared_source(packing.shared_bits),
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
            _down._PARALLEL_RESIDUAL_SOURCE,
            (("float(shared_factor[row]) * float(shared_down[index])", _FACTOR_TABLE + " * float(shared_down[index])"),),
            "routed down",
        )
        names = [
            "routed_h", "weights", "scales", "biases", "expert_ids", "route_scores",
            "shared_down", "shared_factor", "hyper", "inject", "gate_table",
        ]
    # The unmerged form has no shared pass: only the routed group size enters it.
    suffix = _packing.suffix(packing) if merged else ("" if packing.routed_group == 32 else f"_g{packing.routed_group}")
    return mx.fast.metal_kernel(
        name=f"mtplx_moe_rows_routed_down_{'shared_' if merged else ''}residual_tail{suffix}",
        input_names=names,
        output_names=["output"],
        header=_down.header(packing.routed_group),
        source=source,
        ensure_row_contiguous=True,
    )


def _routed_down(inputs, rows: int, merged: bool, shape, packing: _packing.ExpertPacking = _packing.OPTIMIZED_SPEED):
    threads = _shared.THREADS if merged else _down.PARALLEL_THREADS
    (output,) = _down_kernel(merged, packing)(
        inputs=inputs,
        grid=(HIDDEN // 4 * threads, rows, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, 4 * HIDDEN)],
        output_dtypes=[mx.bfloat16],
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
def _logits_kernel(rows: int, shared_bits: int = 8):
    source = _edited(
        _shared.logits_shared_source(shared_bits),
        (
            ("constexpr int RVECS = 4;", f"constexpr int RVECS = {rows};"),
            ("constexpr int SVECS = 4;", f"constexpr int SVECS = {rows};"),
        ),
        "router logits with the shared rows",
    )
    suffix = "" if int(shared_bits) == 8 else f"_s{int(shared_bits)}"
    return mx.fast.metal_kernel(
        name=f"mtplx_moe_rows_route_logits_shared_r{rows}{suffix}",
        input_names=[
            "x", "router_weights", "router_scales", "router_biases",
            "gate_weights", "gate_scales", "gate_biases",
            "gu_weights", "gu_scales", "gu_biases", "silu_table",
        ],
        output_names=["logits", "shared_logits", "shared_h"],
        header=_route._LOGITS_HEADER,
        source=source,
        ensure_row_contiguous=True,
    )


def _tail(logits, shared_logits, rows: int):
    _route.bind()  # builds the shipped tail kernel once
    return _route._TAIL_KERNEL(
        inputs=[logits, shared_logits],
        grid=(_route.TAIL_THREADS * rows, 1, 1),
        threadgroup=(_route.TAIL_THREADS, 1, 1),
        output_shapes=[(rows, TOP_K), (rows, TOP_K), (rows,)],
        output_dtypes=[mx.uint32, mx.bfloat16, mx.bfloat16],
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
        // this simdgroup's four gate rows, then the four up rows they pair with
        qmv_fast_impl<T, JOINED_GROUP, JOINED_BITS>(
            gu_weights, gu_scales, gu_biases, x, gu_raw,
            JOINED_IN, JOINED_GU, uint3(0, pair, 0), sg, lane);
        qmv_fast_impl<T, JOINED_GROUP, JOINED_BITS>(
            gu_weights, gu_scales, gu_biases, x, gu_raw,
            JOINED_IN, JOINED_GU, uint3(0, JOINED_PAIR_BLOCKS + pair, 0), sg, lane);
        if (lane == 0u) {
            const uint first = pair * 8u + sg * 4u;
            for (uint j = 0; j < 4u; ++j) {
                const T gate_value = gu_raw[first + j];
                const T up_value = gu_raw[JOINED_SI + first + j];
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
def _joined_kernel(group_size: int, bits: int, router_group: Optional[int] = None, router_bits: Optional[int] = None):
    """The joined launch; ``group_size`` and ``bits`` are the shared gate's and
    the shared gate+up pack's, ``router_*`` the router's when they differ."""

    templates, why = _qmv_templates()
    if templates is None:
        raise RuntimeError(why)
    mixed = router_group is not None and (int(router_group), int(router_bits)) != (int(group_size), int(bits))
    source = _edited(_JOINED_SOURCE, (_JOINED_ROUTER_EDIT,), "joined launch") if mixed else _JOINED_SOURCE
    router_lines = (
        f"constant constexpr int JOINED_ROUTER_GROUP = {int(router_group)};\n"
        f"constant constexpr int JOINED_ROUTER_BITS = {int(router_bits)};\n"
        if mixed
        else ""
    )
    header = templates + router_lines + (
        f"constant int JOINED_IN = {HIDDEN};\n"
        f"constant int JOINED_ROUTER = {_route.NUM_EXPERTS};\n"
        f"constant int JOINED_GU = {2 * INTERMEDIATE};\n"
        f"constant int JOINED_ONE = 1;\n"
        f"constant constexpr int JOINED_GROUP = {int(group_size)};\n"
        f"constant constexpr int JOINED_BITS = {int(bits)};\n"
        f"constant constexpr uint JOINED_SI = {INTERMEDIATE}u;\n"
        f"constant constexpr uint JOINED_ROUTER_BLOCKS = {_route.NUM_EXPERTS // 8}u;\n"
        f"constant constexpr uint JOINED_PAIR_BLOCKS = {INTERMEDIATE // 8}u;\n"
    )
    name = f"mtplx_moe_rows_joined_one_row_g{int(group_size)}_b{int(bits)}"
    if mixed:
        name += f"_router_g{int(router_group)}_b{int(router_bits)}"
    return mx.fast.metal_kernel(
        name=name,
        input_names=[
            "x", "router_weights", "router_scales", "router_biases",
            "gate_weights", "gate_scales", "gate_biases",
            "gu_weights", "gu_scales", "gu_biases", "silu_table",
        ],
        output_names=["logits", "shared_logits", "shared_h", "gu_raw"],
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
    packs = (
        (block.gate, block.gate.weight, _route.NUM_EXPERTS),
        (block.shared_expert_gate, block.shared_expert_gate.weight, 1),
        (shared, shared.gu_weight, 2 * INTERMEDIATE),
    )
    router = (int(block.gate.group_size), int(block.gate.bits))
    first = (int(block.shared_expert_gate.group_size), int(block.shared_expert_gate.bits))
    if router != first and not (router == (_packing.ROUTER_GROUP, _packing.ROUTER_BITS) and first == (64, 4)):
        return "the router, shared gate and shared expert packs differ in quantization"
    for owner, weight, rows in packs:
        want = router if owner is block.gate else first
        if (int(owner.group_size), int(owner.bits)) != want or getattr(owner, "mode", "affine") != "affine":
            return "the router, shared gate and shared expert packs differ in quantization"
        if "bias" in owner or int(weight.shape[0]) != rows:
            return "a pack has a bias or another row count"
    if first[1] not in (4, 8) or router[1] not in (4, 8) or HIDDEN % 512 != 0:
        return "the library serves these shapes with other kernels"
    return None


def _joined_kernel_for(block: Any):
    shared = (int(block.shared_expert_gate.group_size), int(block.shared_expert_gate.bits))
    router = (int(block.gate.group_size), int(block.gate.bits))
    if router == shared:
        return _joined_kernel(*shared)
    return _joined_kernel(*shared, *router)


def joined_logits(block: Any, flat: mx.array, silu: mx.array):
    """``(logits [1, experts], shared_logits [1], shared_h [1, 640])`` of one row, one launch."""

    router, gate, gu, _down_pack, _shared_down = _shared._block_packs(block)
    blocks = _route.NUM_EXPERTS // 8 + INTERMEDIATE // 8 + 1
    logits, shared_logits, shared_h, _gu_raw = _joined_kernel_for(block)(
        inputs=[flat.reshape(-1), *router, *gate, *gu, silu],
        template=[("T", flat.dtype)],
        grid=(JOINED_THREADS, blocks, 1),
        threadgroup=(JOINED_THREADS, 1, 1),
        output_shapes=[(1, _route.NUM_EXPERTS), (1,), (1, INTERMEDIATE), (2 * INTERMEDIATE,)],
        output_dtypes=[flat.dtype] * 4,
    )
    return logits, shared_logits, shared_h


# The joined form's last launch: the routed down product, the weighted sum and
# the residual write, with the shared expert's down product beside them in the
# threadgroup's sixth simdgroup, as the four-row lane has it.  At one row that
# product is the library's one-vector ``qmv_impl`` (the kernel MLX picks at 640
# inputs), called through the installed template for the four outputs this
# threadgroup owns; its first lane then hands the four stored values to the tail.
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


@lru_cache(maxsize=None)
def _joined_down_kernel(group_size: int, bits: int, routed_group: int = 32):
    """``group_size`` and ``bits`` are the shared down pack's; ``routed_group`` the routed down pack's."""

    templates, why = _qmv_templates()
    if templates is None:
        raise RuntimeError(why)
    edits = []
    swapped = 0
    for before, after in _shared._DOWN_EDITS:
        if after is _shared._SHARED_PASS:
            after = _ONE_ROW_SHARED_PASS
            swapped += 1
        edits.append((before, after))
    if swapped != 1:
        raise RuntimeError("the four-row routed-down edits no longer carry the shared pass this kernel replaces")
    edits.append(("float(shared_factor[row]) * float(bfloat(shared_dots[out]))", _FACTOR_TABLE + " * float(bfloat(shared_dots[out]))"))
    source = _down._PARALLEL_RESIDUAL_SOURCE
    for before, after in edits:
        if source.count(before) != 1:
            raise RuntimeError("the routed-down source changed; an edit of the one-row form no longer applies once")
        source = source.replace(before, after)
    header = _down.header(routed_group) + templates + (
        f"constant int JOINED_DK = {INTERMEDIATE};\n"
        f"constant int JOINED_DOUT = {HIDDEN};\n"
        f"constant constexpr int JOINED_GROUP = {int(group_size)};\n"
        f"constant constexpr int JOINED_BITS = {int(bits)};\n"
    )
    routed_suffix = "" if int(routed_group) == 32 else f"_routed_g{int(routed_group)}"
    return mx.fast.metal_kernel(
        name=f"mtplx_moe_rows_routed_down_shared_one_row_g{int(group_size)}_b{int(bits)}{routed_suffix}",
        input_names=[
            "routed_h", "weights", "scales", "biases", "expert_ids", "route_scores",
            "shared_h", "shared_weights", "shared_scales", "shared_biases",
            "shared_factor", "hyper", "inject", "gate_table",
        ],
        output_names=["output", "shared_raw"],
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )


def _joined_down_reason(block: Any) -> Optional[str]:
    proj = block.shared_expert.down_proj
    if getattr(proj, "mode", "affine") != "affine" or "bias" in proj:
        return "the shared expert's down pack has a bias or another quantization mode"
    if tuple(proj.weight.shape)[0] != HIDDEN or int(proj.bits) not in (4, 8):
        return "the shared expert's down pack has another shape"
    if INTERMEDIATE % 512 == 0:
        return "the library serves the shared down product with its other one-vector kernel"
    return None


def _joined_routed_down(block: Any, inputs, shape):
    proj = block.shared_expert.down_proj
    routed_group = int(block.switch_mlp.down_proj.group_size)
    output, _shared_raw = _joined_down_kernel(int(proj.group_size), int(proj.bits), routed_group)(
        inputs=inputs,
        grid=(HIDDEN // 4 * _shared.THREADS, 1, 1),
        threadgroup=(_shared.THREADS, 1, 1),
        output_shapes=[(1, 4 * HIDDEN), (HIDDEN,)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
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


def _joined_probe() -> Optional[str]:
    """None when the joined launch gives the library's bits on random packs here, compiled and eager."""

    _templates, why = _qmv_templates()
    if why is not None:
        return why

    class _Pack:
        def __init__(self, weight, scales, biases, group_size, bits):
            self.weight, self.scales, self.biases = weight, scales, biases
            self.gu_weight, self.gu_scales, self.gu_biases = weight, scales, biases
            self.group_size, self.bits, self.mode = group_size, bits, "affine"

        def __contains__(self, name):
            return False

    # (shared group, shared bits, router group, router bits): uniform packs, and
    # Bare Speed's 8-bit router beside its 4-bit shared expert.
    for group_size, bits, router_group, router_bits in ((64, 8, 64, 8), (32, 4, 32, 4), (64, 4, 64, 8)):
        for seed in (1, 2):
            keys = mx.random.split(mx.random.key(9100 + seed + bits + (router_bits != bits)), 4)
            packs = []
            for key, rows in zip(keys[:3], (_route.NUM_EXPERTS, 1, 2 * INTERMEDIATE)):
                g, b = (router_group, router_bits) if rows == _route.NUM_EXPERTS else (group_size, bits)
                dense = mx.random.normal((rows, HIDDEN), key=key) * 0.05
                weight, scales, biases = mx.quantize(dense, group_size=g, bits=b)
                packs.append(_Pack(weight, scales.astype(mx.bfloat16), biases.astype(mx.bfloat16), g, b))
            x = (mx.random.normal((1, 1, HIDDEN), key=keys[3]) * (2.0 if seed == 1 else 30.0)).astype(mx.bfloat16)

            class _Block:
                gate, shared_expert_gate, shared_expert = packs

                class switch_mlp:  # noqa: N801 - only its down pack's fields are read
                    down_proj = packs[0]

            _Block.shared_expert.down_proj = packs[0]
            fields = [(pack.weight, pack.scales, pack.biases) for pack in packs]
            for context in (launch_cuts.COMPILED, launch_cuts.EAGER_PLAIN):
                silu, _gates = _tables(context)
                want = _in_context(
                    context,
                    lambda a: _library_one_row(
                        a, *fields, group_size=group_size, bits=bits, router_group=router_group, router_bits=router_bits
                    ),
                    x,
                )
                got = _in_context(context, lambda a: joined_logits(_Block, a.reshape(1, HIDDEN), silu), x)
                for name, left, right in zip(("router logits", "shared gate logit", "shared activation"), want, got):
                    if not launch_cuts.bits_equal(left, right):
                        return f"{name} differs from the library's product ({bits}-bit, {context})"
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


@lru_cache(maxsize=2)
def gate_table(fused: bool) -> mx.array:
    """The shared gate's sigmoid at every bfloat16 input, in one lowering."""

    from mtplx.kernels import hc_verify_read

    table = hc_verify_read.sigmoid_table(mx.bfloat16)
    half = mx.contiguous(table[: 1 << 16] if fused else table[1 << 16 :])
    mx.eval(half)
    return half


def _tables(context: str):
    compiled = context == launch_cuts.COMPILED
    silu = _shared.silu_table(True if _shared._tables_agree() else compiled)
    return silu, gate_table(context != launch_cuts.EAGER_PLAIN)


def _tables_check() -> Optional[str]:
    """Each gate table against the stock lowering that reads it, at every input."""

    from mtplx.attention_context import attention_phase
    from mtplx.attention_math import attention_gate

    values = _shared._all_values()
    other = mx.view(((mx.arange(1 << 16, dtype=mx.uint32) * 40503) % (1 << 16)).astype(mx.uint16), mx.bfloat16)
    finite = mx.abs(values.astype(mx.float32)) < float("inf")
    for fused, phase in ((True, "decode_verify"), (False, "ar_decode")):
        with attention_phase(phase):
            want = attention_gate(other, values)
        got = (gate_table(fused).astype(mx.float32) * other.astype(mx.float32)).astype(mx.bfloat16)
        nan = mx.logical_or(mx.isnan(want.astype(mx.float32)), mx.isnan(got.astype(mx.float32)))
        same = mx.view(want, mx.uint16) == mx.view(got, mx.uint16)
        ok = mx.all(mx.logical_or(mx.logical_or(same, nan), mx.logical_not(finite)))
        mx.eval(ok)
        if not bool(ok.item()):
            return f"the shared gate no longer matches its table ({phase})"
    return None


# ---------------------------------------------------------------------------
# The block
# ---------------------------------------------------------------------------


def forward(block: Any, x: mx.array, hyper: mx.array, inject: mx.array, context: str, form: str) -> mx.array:
    """The streams after the expert block: ``x`` is ``[1, rows, 2560]``."""

    rows = int(x.size // HIDDEN)
    flat = x.reshape(rows, HIDDEN)
    silu, gates = _tables(context)
    router, gate, gu, down, shared_down = _shared._block_packs(block)
    routed = block.switch_mlp
    packing = _packing_of(block)
    if form == "merged":
        vec_lanes = _vec_lanes(rows)
        threads = _route.ROWS_PER_TG * _route.K_LANES * vec_lanes
        logits, shared_logits, shared_h = _logits_kernel(rows, packing.shared_bits)(
            inputs=[flat, *router, *gate, *gu, silu],
            template=[("VEC_LANES", vec_lanes)],
            grid=(threads * (_shared.ROUTER_BLOCKS + _shared.PAIR_BLOCKS), 1, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(rows, _route.NUM_EXPERTS), (rows,), (rows, INTERMEDIATE)],
            output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
        )
    elif form in ("joined", "joined_front"):
        launch_cuts.engaged(JOINED_CUT)
        logits, shared_logits, shared_h = joined_logits(block, flat, silu)
    else:
        logits = block.gate(x).reshape(rows, _route.NUM_EXPERTS)
        shared_logits = block.shared_expert_gate(x).reshape(rows)
    expert_ids, route_scores, _standalone_factor = _tail(logits, shared_logits, rows)

    from mtplx.kernels import expert_count

    expert_count.collect(expert_ids)  # measuring switch; nothing unless it is set
    routed_h = routed_glu(
        flat, routed.gu_weight, routed.gu_scales, routed.gu_biases, expert_ids, silu, rows, packing.routed_group
    )
    if form == "merged":
        inputs = [routed_h, *down, expert_ids, route_scores, shared_h, *shared_down, shared_logits, hyper, inject, gates]
    elif form == "joined":
        inputs = [routed_h, *down, expert_ids, route_scores, shared_h, *shared_down, shared_logits, hyper, inject, gates]
        return _joined_routed_down(block, inputs, hyper.shape)
    else:
        if form == "joined_front":
            # The shared expert's down product stays the library's own.
            from mtplx.models.qwen4_exp import _linear

            stock_shared = _linear(
                block.shared_expert.down_proj, shared_h.reshape(1, rows, INTERMEDIATE)
            ).reshape(rows, HIDDEN)
        else:
            stock_shared = block.shared_expert(x).reshape(rows, HIDDEN)
        inputs = [routed_h, *down, expert_ids, route_scores, stock_shared, shared_logits, hyper, inject, gates]
    return _routed_down(inputs, rows, form == "merged", hyper.shape, packing)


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


def _probe_case(block: Any, rows: int, context: str, form: str, seed: int) -> Optional[str]:
    keys = mx.random.split(mx.random.key(seed), 3)
    x = (mx.random.normal((1, rows, HIDDEN), key=keys[0]) * 2.0).astype(mx.bfloat16)
    hyper = mx.random.normal((1, rows, 4 * HIDDEN), key=keys[1]).astype(mx.bfloat16)
    inject = mx.random.normal((1, rows, 4), key=keys[2]).astype(mx.bfloat16)
    want = _in_context(context, lambda a, b, c: _stock(block, a, b, c), x, hyper, inject)
    got = _in_context(context, lambda a, b, c: forward(block, a, b, c, context, form), x, hyper, inject)
    if not launch_cuts.bits_equal(want, got):
        return f"the block's output differs from the stock block ({form} form)"
    return None


def reset_state() -> None:
    _SERVED.clear()
    _ENGAGED.clear()
    _REPORT.clear()
    _DRAFT.update(bound=False, reason="not installed", engaged=0)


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
    try:
        why = _tables_check()
    except Exception as exc:  # noqa: BLE001 - a table that cannot be checked leaves the stock block serving
        why = f"{type(exc).__name__}: {exc}"
    if why is not None:
        report["declined"]["all"] = why
        launch_cuts.declined(CUT, f"expert block: {why}")
        return report
    sample = (layers[0].mlp, layers[-1].mlp)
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
                for block in sample:
                    seed += 1
                    try:
                        why = _probe_case(block, rows, context, form, seed)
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
_DRAFT: dict[str, Any] = {"bound": False, "reason": "not installed", "engaged": 0}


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


def _draft_case(block: Any, seed: int) -> Optional[str]:
    """The joined form against the stock block on its own packs, in the phase a draft step runs in."""

    from mtplx.attention_context import attention_phase

    keys = mx.random.split(mx.random.key(seed), 3)
    x = (mx.random.normal((1, 1, HIDDEN), key=keys[0]) * 2.0).astype(mx.bfloat16)
    hyper = mx.random.normal((1, 1, 4 * HIDDEN), key=keys[1]).astype(mx.bfloat16)
    inject = mx.random.normal((1, 1, 4), key=keys[2]).astype(mx.bfloat16)
    with attention_phase("unknown"):
        want = _stock(block, x, hyper, inject)
        got = forward(block, x, hyper, inject, launch_cuts.EAGER_PLAIN, "joined")
        mx.eval(want, got)
    if not launch_cuts.bits_equal(want, got):
        return "the block's output differs from the stock block (joined form, draft phase)"
    return None


def install_draft_layer(layer: Any) -> dict[str, Any]:
    """Bind the draft head's layer to the one-row joined form when its own packs prove it.

    Called after ``install`` (the tables and the joined form are proven on
    the trunk first).  Model build, no trace.
    """

    report: dict[str, Any] = {"cut": DRAFT_CUT, "bound": False, "reason": None}
    _DRAFT.update(bound=False, reason=None, engaged=0)
    if layer is not None:
        setattr(layer, _DRAFT_ATTR, None)
    why: Optional[str] = None
    if layer is None:
        why = "no draft head layer"
    elif not launch_cuts.serves(DRAFT_CUT):
        why = "switch off or probe failed"
    elif _SERVED.get((1, launch_cuts.EAGER_PLAIN)) != "joined":
        why = "the trunk's one-row joined form is not served here"
    else:
        block = getattr(layer, "mlp", None)
        try:
            from mtplx.qwen4_m4_stage3 import _validate_block_contract

            setattr(block, _shared._PACKING_ATTR, _validate_block_contract(block, index=0))
            why = _shared._contract(block) or _joined_reason(block) or _joined_down_reason(block)
            if why is None:
                for seed in (8901, 8902, 8903):
                    why = _draft_case(block, seed)
                    if why is not None:
                        break
        except Exception as exc:  # noqa: BLE001 - a block that cannot be proven keeps the stock chain
            why = f"{type(exc).__name__}: {exc}"
    if why is None:
        setattr(layer, _DRAFT_ATTR, "joined")
        report["bound"] = True
        _DRAFT.update(bound=True, reason=None)
        print("[mtplx] draft head expert block bound at one row (joined form, 4 launches)", flush=True)
    else:
        report["reason"] = why
        _DRAFT.update(bound=False, reason=why)
        if layer is not None and launch_cuts.requested(DRAFT_CUT):
            launch_cuts.declined(DRAFT_CUT, f"install: {why}")
            print(f"[mtplx] launch cut {DRAFT_CUT}: the draft head keeps the stock expert block: {why}", flush=True)
    return report


def draft_form(layer: Any, rows: int, dtype) -> Optional[str]:
    """``"joined"`` when this call of the draft head's layer takes the one-row lane, else None."""

    if rows != 1 or getattr(layer, _DRAFT_ATTR, None) is None:
        return None
    if dtype != mx.bfloat16 or not launch_cuts.requested(DRAFT_CUT):
        return None
    from mtplx.attention_context import current_attention_phase
    from mtplx.compile_state import in_compiled_step_body

    if in_compiled_step_body() or current_attention_phase() != "unknown":
        # Another lowering of the gates, or a prefill tail: the stock chain.
        launch_cuts.declined(DRAFT_CUT, "a draft layer call outside the draft phase")
        return None
    from mtplx.models.qwen4_exp import _fused_moe_decode_enabled, _fused_moe_verify_enabled

    if _fused_moe_decode_enabled() or _fused_moe_verify_enabled():
        return None  # an operator's own expert lane keeps its calls
    return "joined"


def note_draft_engaged() -> None:
    _DRAFT["engaged"] += 1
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
