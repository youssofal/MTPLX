"""The draft step as one compiled program with its own read (K12).

A draft step of the capture-commit lane is built by Python every step: the
draft head's forward (embedding, two norms, the input product, one attention
layer, the expert block, a norm, the output head) is about seventy MLX
operations put together op by op, then evaluated, then read twice (the depth
choice's top values, then the sampler's support), each read a trip to the GPU
(1.76 ms a round at depth 1 on the 35B-A3B, bars-1117-0448).

Here the whole step is one ``mx.compile`` program over shapes that do not move
from step to step: the draft history's key and value buffers are handed in at
their capacity with the history's length as an array (``graphbank.
TensorOffsetKVCache``, the adapter the compiled verify bank uses), so the
attention writes its row at that offset and reads the rows before it under a
mask. The program returns the step's logits, its next hidden row, the updated
history buffers, the depth choice's top values and the sampler's support read
(``fast_sampling.step_read``), and one evaluation brings all of it back. The
host then draws the token from that support exactly as the separate read's
caller does (``fast_sampling.row_distribution_from_step_read``): same
distribution, same draw.

Exactness (class B, draft side only; the lead's ruling, V3 night 2, 06:47).
The program attends over the history's whole capacity under a mask; the stock
eager step attended over the exact history with no mask, and MLX's vector
attention gives other bits for the two whenever the key length and the
capacity fall in different attention classes (``graphbank._DENSE_CLASS_FROM``).
So inside an admitted request every one-row eager draft step attends and
rotates the program's way too (``CapacityView``, ``capacity_view_scope``).
The two are still not one computation in their last bits: compiled, a sigmoid
fuses with its multiply and MLX's JIT library lowers it with the fast exp,
where the eager step runs the precompiled precise one (``attention_math``; the
draft head's attention gate is such a pair). So the check, at the first call
of every capacity (on a copy of the history) and every ``RECHECK_STEPS`` steps
after, holds the rows the step writes into the history to the eager step bit
for bit and its logits and next hidden row within ``CHECK_TOLERANCE``; a
failure keeps that capacity eager, counted, and the request record carries how
many checks were bit-identical and the largest distance seen.

Why the target's distribution cannot move: the draft only proposes. Every
proposed token is kept or rejected by the exact test against the target's own
distribution (keep with probability min(1, p/q), else draw from the normalised
max(0, p - q)), and that test returns tokens distributed exactly as the
target's p for any q. This change alters q only, in its last bits, so which
tokens a seed gives may change and how often a draft is kept may move; the
distribution of every answer stays the target's. Acceptance by step is
measured against today's on fixed sequences before it goes on.

The native executor (``MTPLX_DRAFT_PROGRAM_NATIVE=1``, off until measured):
the program is a fixed-shape function of its inputs for a history capacity,
so it is a replay site like the verify forward (``DRAFT_SITE``): recorded from
what MLX launches, checked bit for bit at first use against the compiled MLX
step (the history banks checked in place: ``_WINDOWS``), then replayed as one
command buffer while the Python graph is not built. The weights it binds are
pinned, the draft output head's included (``_pins``: the head is kept under a
name the model's parameter list leaves out). The eager check above still runs
on the replayed step at each capacity's first call and every
``RECHECK_STEPS`` steps.

Image requests: while the draft head is aligned with the prompt, the eager
step's position adapter rotates every row past the prompt at its index plus
the request's delta; the program takes that delta as an input and rotates at
the history offset plus it (``_step_fn_delta``), checked against the eager
step like the text form (its own sides). Not here yet: the batched draft of
the copy lane.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
from typing import Any

import mlx.core as mx
import numpy as np

SWITCH = "MTPLX_DRAFT_PROGRAM"  # "1": draft steps as one program; off until its real-pack proof
NATIVE_SWITCH = "MTPLX_DRAFT_PROGRAM_NATIVE"  # "1": the program replayed by the native executor
#: "0": no check against the eager step (a diagnostic, for timing the program
#: where its masked attention and the eager step's exact one round apart: the
#: draft side only, the target's distribution untouched; never a default).
CHECK_SWITCH = "MTPLX_DRAFT_PROGRAM_CHECK"
#: The draft step's replay site, one per loaded model.
DRAFT_SITE = "qwen35.draft"
_SITE_ATTRIBUTE = "_mtplx_native_draft_site"
#: The history banks a step writes one row of, at the offset input:
#: (input, axis, offset input, rows) for keys and values (``ReplaySite.begin``).
_WINDOWS = [(2, 2, 4, 1), (3, 2, 4, 1)]
#: Rows the draft history's buffers grow by while the program serves a long
#: history: a new capacity is a new compiled shape and a new first-use check,
#: so it should be rare; at most this many rows of padding (2 KiB a row on the
#: 35B).
HISTORY_STEP = 4096
class CapacityView:
    """A stock draft history seen by a one-row draft step as its whole buffer
    under a mask: the attention the draft program (and the compiled verify
    bank) runs, so the eager step and the program give the same bits.

    The stock cache hands a one-row step the exact history and no mask; MLX's
    vector attention over the exact history and over the buffer under a mask
    round apart (window ``layersw3``: three capacities failed their bit check
    and two answers moved). Draft side only: the target's distribution never
    depends on how the draft is computed (``module docstring``). Used only
    while the draft program is on and the buffer has room for the row (a
    full history grows on the stock path, where the program declines too).
    """

    __slots__ = ("entry",)

    def __init__(self, entry: Any) -> None:
        self.entry = entry

    @property
    def offset(self):
        # The rotation reads this, as a host integer: an image request's
        # position adapter (``dense_mrope.DenseMRopeAdapter``) shifts a host
        # offset by the request's delta and takes an array offset as a
        # compiled route's own origin, so an array here rotated an image
        # turn's draft rows without the delta (the tiny-pack image test,
        # 08:44). The program rotates at an array offset (plus the delta);
        # MLX's rope gives the same bits at an int and an array offset, eager
        # and compiled (``census/sdpa-probe.json``, 10 of 10 offsets).
        return self.entry.offset

    @property
    def keys(self):
        return self.entry.keys

    @property
    def values(self):
        return self.entry.values

    @property
    def state(self):
        return self.entry.state

    def make_mask(self, N: int, window_size=None, return_array: bool = False):
        # The same rows as ``graphbank.TensorOffsetKVCache.make_mask`` with a
        # host offset: query row i sees the keys up to offset + i.
        del window_size, return_array
        capacity = int(self.entry.keys.shape[2])
        rinds = mx.arange(capacity)
        linds = int(self.entry.offset) + mx.arange(N)
        return linds[:, None] >= rinds[None, :]

    def update_and_fetch(self, keys, values):
        self.entry.update_and_fetch(keys, values)
        return self.entry.keys, self.entry.values


#: True inside ``capacity_view_scope(True)``: the one-row draft steps of a
#: request the program admitted (its eager steps where the program declines),
#: the program's check reference, the one-row replay of a program arm.
_VIEW_SCOPE: contextvars.ContextVar[bool] = contextvars.ContextVar("mtplx_draft_capacity_view", default=False)


@contextlib.contextmanager
def capacity_view_scope(active: bool):
    """One-row draft steps inside see their history through ``CapacityView``
    when ``active`` and the program is on. Every other draft step (a request
    the program did not admit, a history update, another generation path)
    keeps the stock arithmetic and pays no masked rows."""

    token = _VIEW_SCOPE.set(bool(active))
    try:
        yield
    finally:
        _VIEW_SCOPE.reset(token)


def capacity_views(caches: list) -> list:
    """``caches`` with each stock history that has room for one more row seen
    through ``CapacityView`` inside an active ``capacity_view_scope`` while the
    draft program is on; as they are otherwise."""

    if not _VIEW_SCOPE.get() or not enabled():
        return caches
    out = []
    for entry in caches:
        keys = getattr(entry, "keys", None)
        offset = getattr(entry, "offset", None)
        if (
            keys is not None
            and isinstance(offset, int)
            and not isinstance(entry, CapacityView)
            and offset + 1 <= int(keys.shape[2])
            and hasattr(entry, "update_and_fetch")
            and type(entry).__name__ == "KVCache"
        ):
            out.append(CapacityView(entry))
        else:
            out.append(entry)
    return out
#: Steps between two checks of one capacity against the eager step.
RECHECK_STEPS = 2048
#: The depth choice's top values (``generation._draft_confidence_metrics``).
POLICY_TOPK = 8

#: The check's bound on the program's logits and next hidden row against the
#: eager step, as a relative distance (norm of the difference over the norm of
#: the eager step's). The two are not one computation in their last bits on
#: MLX 0.32.2: inside a compiled program a sigmoid fuses with its multiply and
#: the JIT library lowers it with the fast exp, while the eager step runs the
#: precompiled sigmoid with the precise one (``mtplx/attention_math.py``
#: measured it on the verify gate; the draft head has the same gate). That moves
#: some outputs by an ulp and the logits by about a thousandth of their norm.
#: A wrong row, offset, mask or weight moves them by tenths. The rows the step
#: writes into the history (projections taken before any sigmoid) are held to
#: the eager step bit for bit.
CHECK_TOLERANCE = 2e-2

_REPORT: dict[str, Any] = {
    "steps": 0,
    "checks": 0,
    "declined": {},
    "capacities_refused": [],
    "checks_bit_identical": 0,
    "check_max_relative": 0.0,
    "check_max_total_variation": 0.0,
}


def report() -> dict[str, Any]:
    """Process totals: program steps served, checks made, eager steps by reason,
    checks whose every output was the eager step's bit for bit, and the largest
    relative distance a check saw."""

    return {
        "steps": int(_REPORT["steps"]),
        "checks": int(_REPORT["checks"]),
        "declined": dict(_REPORT["declined"]),
        "capacities_refused": list(_REPORT["capacities_refused"]),
        "checks_bit_identical": int(_REPORT["checks_bit_identical"]),
        "check_max_relative": float(_REPORT["check_max_relative"]),
        "check_max_total_variation": float(_REPORT["check_max_total_variation"]),
    }


def _check_tolerance() -> float:
    raw = os.environ.get("MTPLX_DRAFT_PROGRAM_CHECK_TOLERANCE", "").strip()
    try:
        return max(0.0, float(raw)) if raw else CHECK_TOLERANCE
    except ValueError:
        return CHECK_TOLERANCE


def _decline(reason: str) -> None:
    bucket = _REPORT["declined"]
    bucket[reason] = bucket.get(reason, 0) + 1
    return None


def count_eager(reason: str) -> None:
    """Count a draft step the caller kept on the eager path for ``reason``."""

    _decline(reason)


def enabled() -> bool:
    # Off by default until the same-answer window on the real pack and the
    # step time are in (then it turns on for every request it serves).
    return os.environ.get(SWITCH, "").strip().lower() in {"1", "on", "true", "yes"}


def checks_enabled() -> bool:
    return os.environ.get(CHECK_SWITCH, "").strip().lower() not in {"0", "off", "false", "no"}


def native_enabled() -> bool:
    return os.environ.get(NATIVE_SWITCH, "").strip().lower() in {"1", "on", "true", "yes"}


def _output_name(index: int) -> str:
    names = ("logits", "hidden", "history keys", "history values", "depth choice top values")
    return names[index] if index < len(names) else f"read[{index - len(names)}]"


def _pins(rt: Any) -> list:
    """What the draft step binds and nothing writes: the model's weights,
    the draft output head's (``text._mtplx_draft_lm_head``, a name the model's
    parameter list skips, so ``sites_qwen4.model_arrays`` alone leaves it out
    and a recording would hold its bytes as a constant), and shared dense/draft
    lookup tables so cross-site pinning never turns a const slot into a pinned
    slot between recordings."""

    from mlx.utils import tree_flatten

    from .engine import sites_qwen35, sites_qwen4
    from .kernels.expert_block import tables as _eb_tables
    from .mtp_patch import _text_model

    if rt is None:
        return []
    arrays = list(sites_qwen4.model_arrays(rt))
    seen = {id(array) for array in arrays}

    def _add(value: Any) -> None:
        if hasattr(value, "nbytes") and id(value) not in seen:
            seen.add(id(value))
            arrays.append(value)

    text = _text_model(rt.model)
    head = getattr(text, "_mtplx_draft_lm_head", None)
    if head is not None:
        if hasattr(head, "parameters"):
            for _name, value in tree_flatten(head.parameters()):
                _add(value)
        _add(getattr(head, "_ids", None))
        inner_head = getattr(head, "head", None)
        if inner_head is not None:
            _add(getattr(inner_head, "ids", None))
            proj = getattr(inner_head, "projection", None)
            if proj is not None and hasattr(proj, "parameters"):
                for _name, value in tree_flatten(proj.parameters()):
                    _add(value)
    for value in _eb_tables.cached_tables():
        _add(value)
    try:
        for value in sites_qwen35.dense_lookup_tables(rt.model):
            _add(value)
    except Exception:  # noqa: BLE001
        pass
    mtp = getattr(text, "mtp", None)
    for layer in getattr(mtp, "layers", ()) or ():
        mlp = getattr(layer, "_mtplx_dense_mlp", None)
        if mlp is not None and getattr(mlp, "gate", None) is not None:
            try:
                _add(_eb_tables.activation(mlp.gate.matrices[0].scales.dtype))
            except Exception:  # noqa: BLE001
                pass
    return arrays


def draft_site(rt: Any):
    """The runtime's draft-step replay site (its programs serve every request)."""

    import weakref

    from .engine import sites_qwen4
    from .engine.site import ReplaySite

    site = getattr(rt, _SITE_ATTRIBUTE, None)
    if site is None:
        ref = weakref.ref(rt)
        site = ReplaySite(DRAFT_SITE, output_names=_output_name, settle_copies=True)
        site.pin_from(lambda: _pins(ref()))
        site.pin_before_each_recording(sites_qwen4.persistent_operands)
        setattr(rt, _SITE_ATTRIBUTE, site)
        sites_qwen4._SITES.add(site)
    return site


def _min_history() -> int:
    raw = os.environ.get("MTPLX_DRAFT_PROGRAM_MIN_HISTORY", "").strip()
    try:
        return max(0, int(raw)) if raw else 0
    except ValueError:
        return 0


def _history_step(default: int = HISTORY_STEP) -> int:
    """The growth step (``MTPLX_DRAFT_PROGRAM_HISTORY_STEP``: tests)."""

    raw = os.environ.get("MTPLX_DRAFT_PROGRAM_HISTORY_STEP", "").strip()
    try:
        return max(16, int(raw)) if raw else default
    except ValueError:
        return default


class DraftStep:
    """What one program step brings back, read on the host."""

    __slots__ = ("logits", "hidden", "metrics", "distribution")

    def __init__(self, logits, hidden, metrics, distribution) -> None:
        self.logits = logits
        self.hidden = hidden
        self.metrics = metrics
        self.distribution = distribution


class DraftProgram:
    """The compiled draft step of one runtime, under one draft sampler.

    ``step`` returns a ``DraftStep`` or None (the caller then runs the eager
    step as before, and the reason is counted in ``report``).
    """

    def __init__(self, rt: Any, *, sampler: Any, hidden_variant: str, concat_order: str, read_plan: tuple) -> None:
        from .mtp_patch import _text_model

        self.rt = rt
        self.sampler = sampler
        self.hidden_variant = hidden_variant
        self.concat_order = concat_order
        self.read_plan = tuple(read_plan)
        self._text = _text_model(rt.model)
        self._cut_routes = {}
        step = self._step_fn
        image_step = self._step_fn_delta
        draft_layers = getattr(getattr(self._text, "mtp", None), "layers", ())
        if any(getattr(layer, "_mtplx_expert_block", None) is not None for layer in draft_layers):
            from .kernels.launch_cuts import traced_body

            step = traced_body()(step)
            image_step = traced_body()(image_step)
        self._fn = mx.compile(step)
        # An image step includes the history offset and position delta.
        self._fn_delta = mx.compile(image_step)
        # (capacity, image delta) -> steps since its last check; the refused.
        self._proven: dict[tuple[int, bool], int] = {}
        self._refused: set[tuple[int, bool]] = set()
        self._broken = ""
        # The site's geometry: the program without its history capacity (the
        # site adds the inputs' layout, so each capacity is its own program
        # of one family).
        self._geometry = ("draft_step", hidden_variant, concat_order, self.read_plan)

    # ------------------------------------------------------------ the program

    def _step_fn(self, hidden, token, keys, values, offset):
        return self._step(hidden, token, keys, values, offset, None)

    def _step_fn_delta(self, hidden, token, keys, values, offset, delta):
        return self._step(hidden, token, keys, values, offset, delta)

    def _step(self, hidden, token, keys, values, offset, delta):
        from .fast_sampling import step_read
        from .graphbank import TensorOffsetKVCache

        history = TensorOffsetKVCache(keys, values, offset)
        from .kernels import launch_cuts
        with launch_cuts.capture_forward() as routes:
            logits, hidden_next = self._text._mtp_core(
                hidden,
                token,
                mtp_cache=[history],
                concat_order=self.concat_order,
                mtp_hidden_variant=self.hidden_variant,
                # Text: the history's own offset (the stock layer). An image
                # request whose draft head is aligned with the prompt: the offset
                # plus its delta, where the eager step's position adapter shifts
                # every row past the prompt (``dense_mrope.DenseMRopeAdapter``).
                position_offset=None if delta is None else offset + delta,
                emit_logits=True,
            )
        self._cut_routes[int(keys.shape[2]), delta is not None] = routes
        row = logits[:, -1, :]
        top = mx.topk(row.reshape(-1).astype(mx.float32), POLICY_TOPK)
        read = step_read(row, self.read_plan)
        return (logits, hidden_next, history.keys, history.values, top, *read)

    # --------------------------------------------------------------- serving

    def step(
        self,
        hidden: mx.array,
        token: int,
        mtp_cache: Any,
        *,
        depth: int,
        committed: int | None = None,
        rope_delta: int | None = None,
    ) -> DraftStep | None:
        """One draft step on ``mtp_cache`` (the request's draft history, one
        stock ``KVCache`` per draft layer), or None for the eager step.
        ``committed`` is the answer's length so far (the native site records
        nothing in an answer's first tokens). ``rope_delta`` is an image
        request's delta while its draft head is aligned with the prompt
        (``generation._dense_draft_rope_delta``), None otherwise."""

        if self._broken:
            return _decline(self._broken)
        if not mtp_cache or len(mtp_cache) != 1:
            return _decline("draft_layers")
        entry = mtp_cache[0]
        keys, values = getattr(entry, "keys", None), getattr(entry, "values", None)
        if keys is None or values is None or not isinstance(getattr(entry, "offset", None), int):
            return _decline("history_empty")
        length = int(entry.offset)
        capacity = int(keys.shape[2])
        if length < _min_history():
            return _decline("history_short")
        # The eager step grows a full history by this step: a new capacity is
        # a new compiled shape and a new check, so the steps are long.
        wanted_step = _history_step()
        if int(getattr(entry, "step", 0) or 0) != wanted_step:
            entry.step = wanted_step
        if length + 1 > capacity:
            return _decline("history_full")
        side = (capacity, rope_delta is not None)
        if side in self._refused:
            return _decline("capacity_refused")
        since = self._proven.get(side)
        check = (since is None or since >= RECHECK_STEPS) and checks_enabled()
        if since is None and not check:
            since = 0
        reference = None
        if check:
            from .kernels import launch_cuts
            with launch_cuts.capture_forward() as reference_routes:
                reference = self._eager_reference(hidden, token, entry, depth)
        token_array = mx.array([[int(token)]], dtype=mx.int32)
        offset = mx.array(length, dtype=mx.int32)
        # The history's buffers go to the program alone, so its row is written
        # in place (MLX donates a buffer nothing else holds; the native
        # executor writes into an input only its caller holds).
        inputs = [hidden, token_array, keys, values, offset]
        fn, geometry = self._fn, self._geometry
        if rope_delta is not None:
            inputs.append(mx.array(int(rope_delta), dtype=mx.int32))
            fn, geometry = self._fn_delta, (*self._geometry, "rope_delta")
        entry.keys = entry.values = None
        del keys, values
        native = self._native_begin(inputs, committed, geometry)
        if native is not None and native.native:
            outputs = native.outputs
        else:
            try:
                outputs = fn(*inputs)
            except Exception as exc:  # noqa: BLE001 - a trace that cannot be made leaves the eager step serving
                entry.keys, entry.values = inputs[2], inputs[3]
                self._broken = f"trace_failed:{type(exc).__name__}"
                print(f"[mtplx] draft program off for this process: {exc!r}"[:300], flush=True)
                return _decline(self._broken)
        inputs.clear()
        if native is not None:
            # A recorded or checked call is evaluated here, under the site's
            # recorder; a replayed one closes its times.
            native.finish(outputs)
        logits, hidden_next, new_keys, new_values, top, *read = outputs
        mx.eval(top, *read, hidden_next, new_keys, new_values)
        entry.keys, entry.values = new_keys, new_values
        entry.offset = length + 1
        if reference is not None:
            same = self._same(reference, logits, hidden_next, new_keys, new_values, length)
            _REPORT["checks"] += 1
            if not same:
                print(f"[mtplx] draft program: check at {side}: {self._last_check}", flush=True)
                # The history takes the eager step's row and this step the
                # eager step's result (read the usual way by the caller): the
                # step is the eager one, and this capacity stays eager.
                self._refused.add(side)
                _REPORT["capacities_refused"].append(list(side))
                ref_logits, ref_hidden, ref_keys, ref_values = reference
                entry.keys, entry.values = ref_keys, ref_values
                _decline("check_differs")
                print(f"[mtplx] draft program: capacity {side} differs from the eager step; eager there", flush=True)
                reference_routes.publish()
                return DraftStep(ref_logits, ref_hidden, None, None)
            self._proven[side] = 0
        else:
            self._proven[side] = since + 1
        from .fast_sampling import row_distribution_from_step_read
        from .generation import _confidence_metrics_from_top_values

        distribution = row_distribution_from_step_read(
            tuple(read), self.read_plan, self.sampler, int(logits.shape[-1]), logits.dtype
        )
        if reference is not None and distribution is not None:
            # In the sampler's terms (the review of 28d48b70): with the
            # program's distribution used for the draw and the test, how often
            # a draft is kept can move by at most the total variation distance
            # between it and the eager step's distribution of the same logits.
            self._record_total_variation(reference[0], distribution)
        routes = self._cut_routes.get(side)
        if routes is not None:
            routes.publish()
        _REPORT["steps"] += 1
        return DraftStep(logits, hidden_next, _confidence_metrics_from_top_values(top), distribution)

    def _record_total_variation(self, ref_logits, distribution) -> None:
        """The eager step's draft distribution of its logits (the same read
        and sampler) against the program's: half the summed difference."""

        from .fast_sampling import row_distribution_from_step_read, step_read

        row = ref_logits[:, -1, :]
        ref_read = step_read(row, self.read_plan)
        if not ref_read:
            return
        mx.eval(*ref_read)
        eager = row_distribution_from_step_read(
            tuple(ref_read), self.read_plan, self.sampler, int(ref_logits.shape[-1]), ref_logits.dtype
        )
        if eager is None:
            return
        mass: dict[int, float] = {}
        for token, prob in zip(np.asarray(distribution.token_ids).tolist(), np.asarray(distribution.probs).tolist()):
            mass[int(token)] = mass.get(int(token), 0.0) + float(prob)
        for token, prob in zip(np.asarray(eager.token_ids).tolist(), np.asarray(eager.probs).tolist()):
            mass[int(token)] = mass.get(int(token), 0.0) - float(prob)
        tv = 0.5 * sum(abs(v) for v in mass.values())
        _REPORT["check_max_total_variation"] = max(float(_REPORT["check_max_total_variation"]), tv)

    def _native_begin(self, inputs: list, committed: int | None, geometry: tuple):
        """The draft site's ticket when it takes this step (``begin``), or None."""

        if not native_enabled():
            return None
        site = draft_site(self.rt)
        quiet = True if committed is None else site.quiet_start(int(committed), geometry)
        if not site.plan(geometry, quiet=quiet, family=geometry):
            return None
        return site.begin(geometry, inputs, extra_refs=1, quiet=quiet, planned=True, windows=_WINDOWS)

    def _eager_reference(self, hidden, token: int, entry: Any, depth: int):
        """The eager step on a copy of the history: (logits, hidden, keys, values)."""

        from mlx_lm.models.cache import KVCache

        twin = KVCache()
        twin.step = int(getattr(entry, "step", 256) or 256)
        twin.keys = mx.array(entry.keys)
        twin.values = mx.array(entry.values)
        twin.offset = int(entry.offset)
        with capacity_view_scope(True):
            logits, hidden_next = self.rt.draft_mtp(
                hidden,
                mx.array([[int(token)]]),
                mtp_cache=[twin],
                return_hidden=True,
                mtp_hidden_variant=self.hidden_variant,
                mtp_depth=depth,
                position_offset=None,
            )
        mx.eval(logits, hidden_next, twin.keys, twin.values)
        return logits, hidden_next, twin.keys, twin.values

    _last_check: dict[str, Any] = {}

    def _same(self, reference, logits, hidden, keys, values, length: int) -> bool:
        """The step against the eager step (class B's check): the written key
        and value rows bit for bit, the logits and the next hidden row within
        ``CHECK_TOLERANCE`` (relative), the largest distance and whether every
        output was bit-identical recorded."""

        ref_logits, ref_hidden, ref_keys, ref_values = reference

        def bits(array):
            array = mx.contiguous(array)
            if array.dtype in (mx.bfloat16, mx.float16):
                return np.asarray(array.view(mx.uint16))
            return np.asarray(array.view(mx.uint32) if array.dtype == mx.float32 else array)

        def relative(a, b) -> float:
            a32, b32 = a.astype(mx.float32), b.astype(mx.float32)
            scale = float(mx.sqrt(mx.sum(b32 * b32)).item())
            gap = float(mx.sqrt(mx.sum((a32 - b32) * (a32 - b32))).item())
            return gap / scale if scale > 0 else (0.0 if gap == 0 else float("inf"))

        row = slice(length, length + 1)
        rows_same = all(
            a.shape == b.shape and np.array_equal(bits(a), bits(b))
            for a, b in (
                (keys[:, :, row, :], ref_keys[:, :, row, :]),
                (values[:, :, row, :], ref_values[:, :, row, :]),
            )
        )
        shapes = logits.shape == ref_logits.shape and hidden.shape == ref_hidden.shape
        identical = (
            rows_same
            and shapes
            and np.array_equal(bits(logits), bits(ref_logits))
            and np.array_equal(bits(hidden), bits(ref_hidden))
        )
        if identical:
            _REPORT["checks_bit_identical"] += 1
            self._last_check = {"identical": True}
            return True
        distance = max(relative(logits, ref_logits), relative(hidden, ref_hidden)) if shapes else float("inf")
        _REPORT["check_max_relative"] = max(float(_REPORT["check_max_relative"]), distance)
        self._last_check = {"identical": False, "rows_same": rows_same, "relative": distance}
        return rows_same and distance <= _check_tolerance()


def for_request(rt: Any, *, sampler: Any, draft_sampler: Any, hidden_variant: str | None, why_not: dict) -> DraftProgram | None:
    """The request's draft program, or None with the reason in ``why_not``."""

    def refuse(reason: str) -> None:
        why_not["reason"] = reason
        _decline(reason)
        return None

    if not enabled():
        return refuse("switched_off")
    if draft_sampler is None or float(draft_sampler.temperature) <= 0 or int(draft_sampler.top_k) <= 0:
        return refuse("greedy_draft")
    from .fast_sampling import step_read_plan

    plan = step_read_plan(draft_sampler)
    if plan is None:
        return refuse("no_read_plan")
    contract = getattr(rt, "contract", None)
    variant = (
        getattr(contract, "hidden_variant", "post_norm")
        if hidden_variant in {None, "auto", "contract"}
        else str(hidden_variant)
    )
    order = getattr(contract, "concat_order", "embedding_hidden") or "embedding_hidden"
    cached = getattr(rt, "_mtplx_draft_programs", None)
    if cached is None:
        cached = {}
        setattr(rt, "_mtplx_draft_programs", cached)
    key = (variant, order, plan, float(draft_sampler.top_p))
    program = cached.get(key)
    if program is None:
        program = cached[key] = DraftProgram(
            rt, sampler=draft_sampler, hidden_variant=variant, concat_order=order, read_plan=plan
        )
    program.sampler = draft_sampler
    why_not["reason"] = "admitted"
    return program


__all__ = ["DRAFT_SITE", "DraftProgram", "DraftStep", "NATIVE_SWITCH", "SWITCH", "count_eager", "draft_site", "enabled",
           "for_request", "native_enabled", "report"]
