"""A routed expert block in four launches (launch cut ``expert_block``, class A).

A decoder layer of a mixture-of-experts trunk ends with ``h + mlp(norm(h))``,
where the block routes each row to ``k`` of its experts and adds one shared
expert.  As the model library writes it, that is about twenty launches a
layer at the handful of rows a decode forward carries, most of them small.
Here it is four, each the library's own arithmetic:

1. ``front``:  the router, the shared expert's gate and its gate and up
   projections with their activation: everything that reads only the input;
2. ``tail``:   softmax, the top ``k``, the renormalised scores;
3. ``routed``: the routed experts' gate and up projections and activation;
4. ``ending``: the routed down products, the weighted sum, the shared
   expert's down product and gate, and the write (the add to the residual
   stream, or to several streams, or the block's output alone).

Sizes are arguments (``geometry``): width, experts, top-k, intermediate sizes,
group size, bit width of every pack on its own, element type.  Every product
is the installed library's template for that bit width (``products``), so a
4-bit pack and a 6-bit pack run the same source, and nothing is repacked or
concatenated at load: a launch reads the packs where the model holds them.

A bound layer is reached two ways.  The verify forward ends each layer with
``layer_output(layer, h, x)``, which folds the residual add into the last
launch.  Every other caller goes through the block itself, whose class
``install`` replaces with one that tries the lane first (plain decode: the
model library's own layer adds the residual after it).

EXACTNESS.  Class A: every output bit equals the stock block (and its residual
add).  ``install`` proves it when the model is built, on this GPU, on the first
and last layers that share a geometry, at the supported row widths and
in both contexts a forward runs in (eager, or traced into a compiled graph):
eager, each stage against the library's launches it replaces and then the
whole block against the stock block; traced, the whole block against the stock
block as a compiled graph (and stage by stage if that fails).  A stage that
cannot be proven keeps the library's launches for that width; a width whose
block cannot be proven keeps the stock block.  Both are counted under the cut's name in ``/health``.  A forward that
is neither a marked compiled step nor an eager decode forward (a prefill
chunk's tail, anything traced elsewhere) keeps the stock block: which lowering
of the shared gate the library takes there is not known to the lane.

One exception, for a forward that is already lost: a row whose router logits
hold a NaN.  The library's sort puts NaNs last; the tail's count does not
reproduce that, so the experts it names can differ.  Every score of such a row
is NaN either way, and so is the row the block writes.
"""

from __future__ import annotations

import time
from collections import defaultdict
from functools import lru_cache
from typing import Any, Optional

import mlx.core as mx
from mlx.utils import tree_flatten

from mtplx.attention_context import row_stable_verify_required
from mtplx.kernels import launch_cuts, library_source
from mtplx.kernels.first_use import Incomplete, Mismatch, ProofCache, gpu_minima
from mtplx.kernels.expert_block import cohort, ending, front, geometry, products, routed, routing, tables, tail, v3_panel
from mtplx.kernels.expert_block.geometry import Geometry, NotRouted, Unfit
from mtplx.kernels.expert_block.tables import COMPILED, EAGER
from mtplx.kernels.expert_block.v3_panel import forward_v3_panel

CUT = "expert_block"
WIDE = "verify_expert_widths"
#: Rows of a decode forward: plain decode's one, a draft depth's two to four, copy windows to six.
WIDTHS = (1, 2, 3, 4, 5, 6)
#: From this many (row, expert) pairs the model library sorts its gathers: another path.
_SORTED_PAIRS = 64
_ATTR = "_mtplx_expert_block"
#: Where the model library defines its block classes.  The cut binds blocks of those classes.  A trunk whose
#: block class is defined elsewhere belongs to a model family with lanes of its own for the block, and the cut
#: has no real-pack row there: ``install`` leaves it alone and says so in its report (``fenced``).
_LIBRARY = "mlx_lm."
#: The prefill combine's stand-in for a library block (``mtplx/moe_prefill_combine.py``, installed before this
#: lane): its call in the prefill phase is the one-kernel prefill tail, and every other call is the library
#: block's, bit for bit.  The lane binds it like the library's class and leaves the prefill phase to it.
_PREFILL_COMBINE = "mtplx.moe_prefill_combine"
#: On a block class made by ``_served``: the class it stands in for.
_BASE = "_mtplx_expert_block_base"

_ENGAGED: set[tuple[int, str]] = set()
_REPORT: dict[str, Any] = {}


class Plan:
    """How one width of a block runs: each stage as our kernel (with the
    library forms its products settled on) or as the library's own launches
    (``None``, ``False`` for the tail)."""

    __slots__ = ("front", "tail", "routed", "ending")

    def __init__(self, front_, tail_, routed_, ending_):
        self.front: Optional[dict[str, str]] = front_
        self.tail: bool = bool(tail_)
        self.routed: Optional[dict[str, str]] = routed_
        self.ending: Optional[dict[str, str]] = ending_

    @property
    def kernels(self) -> int:
        return sum(stage is not None for stage in (self.front, self.routed, self.ending)) + int(self.tail)

    def library_stages(self) -> list[str]:
        named = (("front", self.front), ("tail", self.tail or None), ("routed", self.routed), ("ending", self.ending))
        return [name for name, stage in named if stage is None]


def widths(g: Geometry) -> tuple[int, ...]:
    """The widths the lane can serve for this geometry."""

    return tuple(rows for rows in WIDTHS if rows * g.top_k < _SORTED_PAIRS)


def forward(
    block: Any,
    g: Geometry,
    plan: Plan,
    context: str,
    h: Optional[mx.array],
    x: mx.array,
    *,
    layer: Optional[int] = None,
    live_tile: int | None = None,
) -> mx.array:
    """``h + block(x)`` for ``h`` and ``x`` of shape ``[1, rows, hidden]``; ``block(x)`` when ``h`` is None.

    ``layer`` is the layer's index, for the routing record of a measuring run.
    """

    rows = int(x.shape[1])
    flat = x.reshape(rows, g.hidden)
    if plan.front is not None:
        logits, shared_logit, shared_h = front.launch(block, g, plan.front, flat)[:3]
    else:
        logits, shared_logit, shared_h = front.library(block, g, flat)[:3]
    if live_tile is not None:
        from . import live_tiles
        expert_ids, scores, _, routed_h, _, _ = live_tiles.launch(block, g, plan.routed, flat, logits, live_tile)
    else:
        expert_ids, scores = (tail.launch(g, logits) if plan.tail else tail.library(g, logits))[:2]
        if plan.routed is not None:
            routed_h = routed.launch(block, g, plan.routed, flat, expert_ids)[0]
        else:
            routed_h = routed.library(block, g, flat, expert_ids)[0]
    if layer is not None and context == EAGER and routing.folder() is not None:
        routing.record(layer, expert_ids)
    residual = None if h is None else h.reshape(rows, g.hidden)
    operands = (routed_h, expert_ids, scores, shared_h, shared_logit, residual)
    if plan.ending is not None:
        out = ending.launch(block, g, plan.ending, context, *operands)[0]
    else:
        out = ending.library(block, g, *operands)[0]
    return out.reshape(x.shape)


def stock(block: Any, x: mx.array) -> mx.array:
    """The block as the model library runs it, whatever class ``install`` gave it."""

    return getattr(type(block), _BASE, type(block)).__call__(block, x)


def _operands(g: Geometry, rows: int, seed: int) -> tuple[mx.array, mx.array]:
    keys = mx.random.split(mx.random.key(seed), 2)
    h = (mx.random.normal((1, rows, g.hidden), key=keys[0]) * 4.0).astype(g.dtype)
    x = (mx.random.normal((1, rows, g.hidden), key=keys[1]) * 2.0).astype(g.dtype)
    return h, x


def _whole(block: Any, g: Geometry, plan: Plan, rows: int, context: str, seed: int, *, sets: int = 2) -> Optional[str]:
    """None when the block under ``plan`` gives the stock block's bits on ``block``, with and without the residual,
    on ``sets`` sets of operands."""

    for offset in range(sets):
        h, x = _operands(g, rows, seed + offset)
        want = tables.run(context, lambda a, b: a + stock(block, b), h, x)
        got = tables.run(context, lambda a, b: forward(block, g, plan, context, a, b), h, x)
        if not products.same(want, got):
            return "the block's output and residual add differ from the stock block"
        want = tables.run(context, lambda b: stock(block, b), x)
        got = tables.run(context, lambda b: forward(block, g, plan, context, None, b), x)
        if not products.same(want, got):
            return "the block's output differs from the stock block"
    return None


def prove(block: Any, g: Geometry, rows: int, context: str, seed: int) -> tuple[Optional[Plan], dict[str, str]]:
    """The plan this block is proven under at ``rows`` in ``context``, and why any stage is not ours.

    Each stage is proven against the library launches it replaces, on the
    operands the block's own earlier stages produce, then the whole block
    against the stock block.  ``(None, {...})`` when nothing of ours serves.
    """

    notes: dict[str, str] = {}
    _h, x = _operands(g, rows, seed)
    flat = x.reshape(rows, g.hidden)
    front_forms, why = front.prove(block, g, rows, context, seed + 10)
    if why is not None:
        notes["front"] = why
    logits, shared_logit, shared_h = tables.run(context, lambda a: front.library(block, g, a), flat)[:3]
    why = tail.prove(g, rows, context, seed + 20, real=logits)
    if why is not None:
        notes["tail"] = why
    expert_ids, scores = tables.run(context, lambda a: tail.library(g, a), logits)[:2]
    routed_forms, why = routed.prove(block, g, rows, context, seed + 30)
    if why is not None:
        notes["routed"] = why
    routed_h = tables.run(context, lambda a, b: routed.library(block, g, a, b), flat, expert_ids)[0]
    feed = (routed_h, expert_ids, scores, shared_h, shared_logit)
    ending_forms, why = ending.prove(block, g, rows, context, seed + 40, [feed])
    if why is not None:
        notes["ending"] = why
    plan = Plan(front_forms, "tail" not in notes, routed_forms, ending_forms)
    if plan.kernels == 0:
        return None, notes
    why = _whole(block, g, plan, rows, context, seed + 50)
    if why is not None:
        notes["block"] = why
        return None, notes
    return plan, notes


def _context() -> Optional[str]:
    """How the stock block would lower here, or None when the lane cannot tell."""

    where = launch_cuts.call_context()
    if where == launch_cuts.COMPILED:
        return COMPILED
    return None if where is None else EAGER  # an eager verify forward or plain decode's


class _Binding:
    """A layer's expert block bound to the lane.

    ``counts`` is True on one bound layer of a model: a reason that holds for
    a whole forward (its phase, its operands' type) is counted there, once a
    forward, and not once a layer.
    """

    __slots__ = ("block", "geometry", "widths", "layer", "served", "counts", "draft", "plans", "refused", "wide", "live_tiles")

    def __init__(self, block: Any, g: Geometry, layer: int, served: type, counts: bool, draft: bool, plans, refused):
        self.block, self.geometry, self.widths, self.layer = block, g, widths(g), layer
        self.served, self.counts, self.draft = served, counts, draft
        self.plans, self.refused = plans, refused
        self.wide = {}
        self.live_tiles = {}

    def _declined(self, why: str) -> None:
        if self.counts:
            launch_cuts.declined("draft_expert_block" if self.draft else CUT, why)

    def _row_stable_plan(self, rows: int, context: str) -> Optional[Plan]:
        if rows not in WIDTHS or rows * self.geometry.top_k >= _SORTED_PAIRS:
            return None
        plan = self.plans.get((1, context))
        if plan is None or plan.kernels != 4:
            return None
        forms = (*plan.front.values(), *plan.routed.values(), *plan.ending.values())
        if any(form not in (products.FAST, products.PLAIN) for form in forms):
            return None
        return plan

    def __call__(self, h: Optional[mx.array], x: mx.array, *, draft: bool = False) -> Optional[mx.array]:
        """``h + block(x)`` (``block(x)`` when ``h`` is None) on the lane, or None: the stock block serves."""

        g = self.geometry
        if x.ndim != 3 or int(x.shape[0]) != 1 or int(x.shape[1]) not in self.widths:
            if draft or launch_cuts.call_context() is not None:
                self._declined("decode input outside the proven row or batch sizes")
            return None
        if not launch_cuts.requested(CUT) or (self.draft and not launch_cuts.requested("draft_expert_block")):
            self._declined("switch off")
            return None
        rows = int(x.shape[1])
        if type(self.block) is not self.served:
            # Another lane gave the block a class of its own after the proof: that lane serves it.
            self._declined(f"{rows} rows: the block's class changed after the proof ({type(self.block).__name__})")
            return None
        if x.dtype != g.dtype or (h is not None and (h.dtype != g.dtype or tuple(h.shape) != tuple(x.shape))):
            self._declined(f"{rows} rows: operands are not the packs' element type and shape")
            return None
        context = _context()
        if context is None and (draft or self.draft):
            # With no explicit position offset the MTP head calls the library
            # decoder layer directly. Its bound block is still a draft forward.
            context = EAGER
        if context is None:
            from mtplx.attention_context import current_attention_phase

            phase = current_attention_phase()
            if phase != "prefill":  # a prompt's last rows are not a decode forward: nothing to count
                self._declined(f"{rows} rows: a forward outside the decode phases ({phase})")
            return None
        row_stable = rows > 1 and row_stable_verify_required()
        if row_stable:
            plan = self._row_stable_plan(rows, context)
            if plan is None:
                self._declined(f"{rows} rows, {context}: no row-stable 1-row expert plan")
                return None
        elif rows not in WIDTHS:
            if not launch_cuts.requested(WIDE):
                return None
            plan = self.wide.get((rows, context))
            if plan is None:
                if self.counts:
                    launch_cuts.declined(WIDE, f"{rows} rows, {context}: width did not pass its first-use check")
                return None
            launch_cuts.engaged(WIDE)
        else:
            plan = self.plans.get((rows, context))
        if plan is None:
            why = self.refused.get((rows, context), "not proven at model build")
            self._declined(f"{rows} rows, {context}: {why}")
            return None
        launch_cuts.engaged("draft_expert_block" if self.draft else CUT)
        if (rows, context) not in _ENGAGED:
            _ENGAGED.add((rows, context))
            kept = plan.library_stages()
            print(
                f"[mtplx] expert block engaged at {rows} row{'s' if rows != 1 else ''} ({context}): "
                f"{plan.kernels} of 4 stages on kernels of ours"
                + (f", the library's launches for {', '.join(kept)}" if kept else ""),
                flush=True,
            )
        tile = None
        priced = None if row_stable else self.live_tiles.get((rows, context))
        if priced is not None:
            from .live_tiles import CUT as grid_cut
            if launch_cuts.requested(grid_cut):
                if plan.tail and plan.routed and tuple(sorted(plan.routed.items())) == priced[1]:
                    tile = priced[0]
                    launch_cuts.engaged(grid_cut)
                else:
                    launch_cuts.declined(grid_cut, "the proven expert products changed")
        return forward(self.block, g, plan, context, h, x, layer=self.layer, live_tile=tile)


def layer_output(layer: Any, h: mx.array, x: mx.array, *, draft: bool = False) -> mx.array:
    """``h + layer.mlp(x)``, the end of a decoder layer.

    In the block's four launches where the layer is bound and this width is
    proven; the stock block everywhere else.
    """

    bound = getattr(layer, _ATTR, None)
    if bound is None:
        return h + layer.mlp(x)
    out = bound(h, x, draft=draft)
    return h + stock(bound.block, x) if out is None else out


def _bindable(cls: type) -> bool:
    """A block class the lane binds: the model library's own, or the prefill combine's stand-in for one."""

    if cls.__module__.startswith(_LIBRARY):
        return True
    return cls.__module__ == _PREFILL_COMBINE and any(base.__module__.startswith(_LIBRARY) for base in cls.__mro__[1:])


@lru_cache(maxsize=None)
def _served(base: type) -> type:
    """``base`` with a call that tries the lane first: the class of a bound block.

    Callers that never heard of the lane (the model library's own layer in
    plain decode) reach it through the block; they add the residual
    themselves.
    """

    def call(self, x):
        bound = getattr(self, _ATTR, None)
        out = None if bound is None else bound(None, x)
        return base.__call__(self, x) if out is None else out

    return type(base.__name__, (base,), {"__call__": call, _BASE: base, "__module__": base.__module__})


def _unbind(layer: Any) -> None:
    block = getattr(layer, "mlp", None)
    if block is not None and hasattr(type(block), _BASE):
        block.__class__ = getattr(type(block), _BASE)
        setattr(block, _ATTR, None)
    if getattr(layer, _ATTR, None) is not None:
        setattr(layer, _ATTR, None)


def _trunk_layers(model: Any) -> list[Any]:
    text = getattr(model, "language_model", model)
    return list(getattr(getattr(text, "model", text), "layers", None) or ())


def _wide_decision(g, bindings, rows, context, proofs):
    first, last = bindings[0].block, bindings[-1].block
    seed = 8800 + rows

    def check():
        plan, notes = prove(first, g, rows, context, seed)
        for stage, note in notes.items():
            if isinstance(note, Incomplete):
                return None, Incomplete(f"{stage}: {note}")
        if plan is None or plan.kernels != 4:
            return None, str(notes)
        # At the sorting boundary the stock block permutes (row, expert) pairs.
        # Compare its final output after it restores their order, including the residual.
        why = _whole(last, g, plan, rows, context, seed + 17)
        if why:
            return None, Mismatch(why)
        return [plan.front, plan.tail, plan.routed, plan.ending], None

    def race(data):
        plan = Plan(*data)

        def original(h, x):
            return h + stock(first, x)

        def candidate(h, x):
            return forward(first, g, plan, context, h, x)

        if context == COMPILED:
            original, candidate = mx.compile(original), mx.compile(candidate)
        h, x = _operands(g, rows, seed + 5)
        weights = [v for _, v in tree_flatten(first.parameters())]
        return gpu_minima(original, candidate, [h, x], pinned=weights)

    return proofs.decide(WIDE, [g.proof_shape(), rows, context], check, race=race)


def install_wide(layers, proofs):
    if not launch_cuts.serves(WIDE):
        return
    groups = defaultdict(list)
    for layer in layers:
        binding = getattr(layer, _ATTR, None)
        if binding is not None:
            groups[binding.geometry].append(binding)
    if not groups:
        launch_cuts.declined(WIDE, "no proven routed expert block")
    for geometry, bindings in groups.items():
        widths = tuple(n for n in launch_cuts.DECODE_WIDTHS if n not in WIDTHS)
        plans = {}
        for rows in widths:
            if rows * geometry.top_k > _SORTED_PAIRS:
                launch_cuts.declined(WIDE, f"install, {rows} rows: beyond the proven gathered-pair range")
                continue
            for context in (EAGER, COMPILED):
                data, why = _wide_decision(geometry, bindings, rows, context, proofs)
                if data is None:
                    launch_cuts.declined(WIDE, f"install, {rows} rows, {context}: {why}")
                else:
                    plans[rows, context] = Plan(*data)
        for binding in bindings:
            binding.widths = tuple(dict.fromkeys((*binding.widths, *widths)))
            binding.wide = plans


def bind_experts(hybrid):
    from . import live_tiles

    install_wide(hybrid.layers, hybrid.proofs)
    live_tiles.install(hybrid.layers, hybrid.proofs)


def reset_state() -> None:
    _ENGAGED.clear()
    _REPORT.clear()


def _width_plan(first, last, g, rows, context, seed, whole_eager):
    # Eager and compiled use the same product forms, but the fused gate differs.
    plan, notes = None, {}
    if context == COMPILED and whole_eager is not None:
        if _whole(first, g, whole_eager, rows, context, seed + 50, sets=1) is None:
            plan = whole_eager
    if plan is None:
        plan, notes = prove(first, g, rows, context, seed)
    for stage, note in notes.items():
        if isinstance(note, Incomplete):
            return None, Incomplete(f"{stage}: {note}")
    why = notes.get("block")
    if plan is not None and last is not first:
        why = _whole(last, g, plan, rows, context, seed + 60, sets=2 if context == EAGER else 1)
    if plan is None or why:
        return None, Mismatch(why or "; ".join(f"{stage}: {note}" for stage, note in notes.items()))
    return [[plan.front, plan.tail, plan.routed, plan.ending], notes], None


def install(model: Any, *, include_draft: bool = False, proofs=None) -> dict[str, Any]:
    """Prove the lane on this model's routed expert blocks and bind the layers it serves.

    Called once the model is built, outside any trace.  A model without routed
    expert blocks of the shape ``geometry`` reads is left alone and nothing is
    counted for it.
    """

    started = time.perf_counter()
    report: dict[str, Any] = {
        "cut": CUT,
        "layers": 0,
        "geometries": [],
        "served": {},
        "library": {},
        "declined": {},
        "fenced": {},
        "proof_seconds": 0.0,
    }
    proofs = proofs or ProofCache(None, None)
    by_geometry: dict[tuple[Geometry, bool], list[tuple[int, Any]]] = {}
    unfit: dict[str, int] = {}
    fenced: dict[str, int] = {}
    layers = _trunk_layers(model)
    trunk_count = len(layers)
    text = getattr(model, "language_model", model)
    if include_draft:
        if getattr(text, "_mtp_full_attention_layer", None) is not None:
            layers.extend(getattr(getattr(text, "mtp", None), "layers", ()))
        if len(layers) == trunk_count:
            launch_cuts.model_verdict("draft_expert_block", "no bound full-attention draft layer")
    report["draft_layers"] = 0
    for index, layer in enumerate(layers):
        _unbind(layer)
        block = getattr(layer, "mlp", None)
        try:
            g = geometry.of_block(block)
        except NotRouted:
            continue
        except Unfit as why:
            if index >= trunk_count:
                launch_cuts.model_verdict("draft_expert_block", str(why))
            unfit[str(why)] = unfit.get(str(why), 0) + 1
            continue
        if not _bindable(type(block)):
            where = f"the block's class is {type(block).__module__}.{type(block).__name__}: that family's own lanes serve it"
            fenced[where] = fenced.get(where, 0) + 1
            if index >= trunk_count:
                launch_cuts.model_verdict("draft_expert_block", where)
            continue
        by_geometry.setdefault((g, index >= trunk_count), []).append((index, layer))
    report["fenced"] = {f"{count} layer(s)": where for where, count in fenced.items()}
    if not by_geometry and not unfit:
        return report
    _REPORT.clear()
    _REPORT.update(report)
    if not launch_cuts.requested(CUT):
        report["declined"]["all"] = "switch off"
        return report
    for why, count in unfit.items():
        report["declined"][f"{count} layer(s)"] = why
        launch_cuts.declined(CUT, f"install: {why}")
    if by_geometry and not launch_cuts.serves(CUT):
        report["declined"]["all"] = launch_cuts.report()[CUT]["off_reason"] or "not served on this device"
        return report
    seed = 9300
    for (g, is_draft), layers in by_geometry.items():
        cut = "draft_expert_block" if is_draft else CUT
        plans, refused = {}, {}
        def check_tables():
            reason = tables.check(g.dtype)
            return (None, Mismatch(reason)) if reason else (True, None)
        _, why = proofs.decide(CUT, ["tables", str(g.dtype)], check_tables)
        if why is not None:
            report["declined"][g.describe()] = why
            launch_cuts.model_verdict(cut, f"install: {why}")
            continue
        # Proof records contain arithmetic choices, not device arrays. A warm
        # boot must rebuild the activation tables before a compiled forward.
        try:
            tables.activation(g.dtype)
            for context in (EAGER, COMPILED):
                tables.gate(g.dtype, context)
        except (RuntimeError, ValueError) as exc:
            reason = f"activation table preparation: {exc}"
            report["declined"][g.describe()] = reason
            launch_cuts.model_verdict(cut, reason)
            continue
        first, last = layers[0][1].mlp, layers[-1][1].mlp
        served = 0
        for rows in widths(g):
            whole_eager: Optional[Plan] = None  # this width's eager plan, when all four stages of it are ours
            for context in (EAGER, COMPILED):
                seed += 100
                key = (rows, context)
                label = f"{'draft, ' if is_draft else ''}{rows} rows, {context}"
                selected, reason = proofs.decide(
                    cut, [repr(g), rows, context, [layers[0][0], layers[-1][0]]],
                    lambda: _width_plan(first, last, g, rows, context, seed, whole_eager),
                )
                if reason:
                    refused[key] = reason
                    report["declined"][label] = reason
                    launch_cuts.model_verdict(cut, f"install, {label}: {reason}")
                    continue
                fields, notes = selected
                plan = Plan(*fields)
                if context == EAGER and plan.kernels == 4:
                    whole_eager = plan
                plans[key] = plan
                launch_cuts.model_verdict(cut, None)
                served += 1
                report["served"][label] = plan.kernels
                for stage in plan.library_stages():
                    report["library"][f"{label}, {stage}"] = notes[stage]
                    launch_cuts.declined(cut, f"install, {label}: {stage} keeps the library's launches: {notes[stage]}")
        if served:
            for index, layer in layers:
                served_class = _served(type(layer.mlp))
                bound = _Binding(layer.mlp, g, index, served_class, index == layers[0][0], is_draft, plans, refused)
                if index >= trunk_count:
                    report["draft_layers"] += 1
                setattr(layer, _ATTR, bound)
                layer.mlp.__class__ = served_class
                setattr(layer.mlp, _ATTR, bound)
            report["layers"] += len(layers)
            report["geometries"].append(g.describe())
    report["proof_seconds"] = round(time.perf_counter() - started, 3)
    _REPORT.update(report)
    print(
        f"[mtplx] expert block: {report['layers']} layer(s) bound ({'; '.join(report['geometries']) or 'none'}) "
        f"after {report['proof_seconds']} s of proofs; "
        f"stages on kernels of ours by width: {report['served']}; "
        f"library launches kept: {report['library'] or 'none'}; stock block kept: {report['declined'] or 'none'}"
        + (f"; left to their own lanes: {report['fenced']}" if report["fenced"] else ""),
        flush=True,
    )
    return report


def engagement() -> dict[str, Any]:
    """What ``install`` proved and which widths have run."""

    return {
        "layers": _REPORT.get("layers", 0),
        "served": dict(_REPORT.get("served", {})),
        "library": dict(_REPORT.get("library", {})),
        "declined": dict(_REPORT.get("declined", {})),
        "engaged": sorted(f"{rows} rows, {context}" for rows, context in _ENGAGED),
    }


def _probe() -> Optional[str]:
    """None when the installed library's product templates can be read here."""

    _templates, why = library_source.products()
    return why


launch_cuts.register(
    CUT,
    "A",
    "a routed expert block at verified widths in four launches built on the library's own quantized products "
    "(about 16 launches fewer a layer; a row whose router logits hold a NaN may name other experts, "
    "and is NaN either way)",
    _probe,
)
launch_cuts.register(
    cohort.CUT, "A", "verify independent requests in one checked Metal command buffer",
    cohort.check_grouping, replay_markers=("mtplx_cohort_expert_product",),
    replay_components=tuple((kind, f"mtplx_expert_block_{kind}_") for kind in cohort.OUTPUT_PROJECTIONS),
)

launch_cuts.register(WIDE, "A", "four expert-block dispatches at wider verify widths, including sorted stock gathers",
                     _probe, bind_hybrid=bind_experts, replay_markers=tuple(
                         f"mtplx_expert_block_front_r{n}_" for n in launch_cuts.DECODE_WIDTHS if n not in WIDTHS
                     ))

__all__ = [
    "CUT",
    "Plan",
    "WIDTHS",
    "engagement",
    "forward",
    "forward_v3_panel",
    "install",
    "layer_output",
    "prove",
    "reset_state",
    "stock",
    "v3_panel",
    "widths",
]
