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
* ``library``: the router, the shared gate and the shared expert stay the
  library's own products at that width (whatever kernel it picks there, so
  they are the stock values by construction), and the shipped tail, routed
  gate and up, and routed down kernels run around them.  This is the one-row
  form: the library's one-vector product sums in another order than its wide
  one, and replacing one of its products with one kernel of ours is not worth
  a launch.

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

from mtplx.kernels import launch_cuts
from mtplx.kernels import moe_shared as _shared
from mtplx.kernels import qwen4_m4_route as _route
from mtplx.kernels import qwen4_m4_routed_down as _down
from mtplx.kernels import qwen4_m4_routed_glu as _glu

CUT = launch_cuts.WIDTHS_CUT
TOP_K = 10
HIDDEN = 2560
INTERMEDIATE = 640
FORMS = ("merged", "library")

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


@lru_cache(maxsize=1)
def _glu_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_moe_rows_paired_routed_glu",
        input_names=["value", "weights", "scales", "biases", "expert_ids", "silu_table"],
        output_names=["routed_h"],
        header=_glu._HEADER,
        source=_edited(_glu._SOURCE, _GLU_EDITS, "routed gate and up"),
        ensure_row_contiguous=True,
    )


def routed_glu(x, weights, scales, biases, expert_ids, table, rows: int):
    (routed_h,) = _glu_kernel()(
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


@lru_cache(maxsize=2)
def _down_kernel(merged: bool):
    if merged:
        source = _edited(
            _shared.routed_down_shared_source(),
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
    return mx.fast.metal_kernel(
        name=f"mtplx_moe_rows_routed_down_{'shared_' if merged else ''}residual_tail",
        input_names=names,
        output_names=["output"],
        header=_down._HEADER,
        source=source,
        ensure_row_contiguous=True,
    )


def _routed_down(inputs, rows: int, merged: bool, shape):
    threads = _shared.THREADS if merged else _down.PARALLEL_THREADS
    (output,) = _down_kernel(merged)(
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
def _logits_kernel(rows: int):
    source = _edited(
        _shared.logits_shared_source(),
        (
            ("constexpr int RVECS = 4;", f"constexpr int RVECS = {rows};"),
            ("constexpr int SVECS = 4;", f"constexpr int SVECS = {rows};"),
        ),
        "router logits with the shared rows",
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_moe_rows_route_logits_shared_r{rows}",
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
    if form == "merged":
        vec_lanes = _vec_lanes(rows)
        threads = _route.ROWS_PER_TG * _route.K_LANES * vec_lanes
        logits, shared_logits, shared_h = _logits_kernel(rows)(
            inputs=[flat, *router, *gate, *gu, silu],
            template=[("VEC_LANES", vec_lanes)],
            grid=(threads * (_shared.ROUTER_BLOCKS + _shared.PAIR_BLOCKS), 1, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(rows, _route.NUM_EXPERTS), (rows,), (rows, INTERMEDIATE)],
            output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
        )
    else:
        logits = block.gate(x).reshape(rows, _route.NUM_EXPERTS)
        shared_logits = block.shared_expert_gate(x).reshape(rows)
    expert_ids, route_scores, _standalone_factor = _tail(logits, shared_logits, rows)

    from mtplx.kernels import expert_count

    expert_count.collect(expert_ids)  # measuring switch; nothing unless it is set
    routed_h = routed_glu(flat, routed.gu_weight, routed.gu_scales, routed.gu_biases, expert_ids, silu, rows)
    if form == "merged":
        inputs = [routed_h, *down, expert_ids, route_scores, shared_h, *shared_down, shared_logits, hyper, inject, gates]
    else:
        stock_shared = block.shared_expert(x).reshape(rows, HIDDEN)
        inputs = [routed_h, *down, expert_ids, route_scores, stock_shared, shared_logits, hyper, inject, gates]
    return _routed_down(inputs, rows, form == "merged", hyper.shape)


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


__all__ = ["CUT", "engagement", "form_for", "forward", "install", "note_engaged", "reset_state"]
