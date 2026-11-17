"""The draft step as one compiled program with its own read (K12, first form).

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

Exactness. The program runs the draft head's own modules (``_mtp_core``) and
differs from the eager step in one place: attention over the history's whole
capacity under a mask instead of over a slice of its exact length. Rows past
the length contribute nothing, and the attention kernel MLX picks keeps each
row in the same lane and order as long as both calls take the same kernel
form, which they do when the history and the capacity are on the same side of
its one-pass/two-pass line. That is not assumed: the first call of every
capacity on each side of the line is checked against the eager step on a copy
of the history (logits, next hidden row and the written history row, bit for
bit), and checked again every ``RECHECK_STEPS`` steps. A difference keeps that
capacity on the eager step for the rest of the process, counted. The program
is class A where it serves.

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

import os
from typing import Any

import mlx.core as mx
import numpy as np

SWITCH = "MTPLX_DRAFT_PROGRAM"  # "1": draft steps as one program; off until its real-pack proof
NATIVE_SWITCH = "MTPLX_DRAFT_PROGRAM_NATIVE"  # "1": the program replayed by the native executor
#: The draft step's replay site, one per loaded model.
DRAFT_SITE = "qwen35.draft"
_SITE_ATTRIBUTE = "_mtplx_native_draft_site"
#: The history banks a step writes one row of, at the offset input:
#: (input, axis, offset input, rows) for keys and values (``ReplaySite.begin``).
_WINDOWS = [(2, 2, 4, 1), (3, 2, 4, 1)]
#: Rows the draft history's buffers grow by while the program serves: a new
#: capacity is a new compiled shape and a new first-use check, so it should be
#: rare; at most this many rows of padding (2 KiB a row on the 35B).
HISTORY_STEP = 4096
#: The history length from which MLX's vector attention takes its two-pass
#: form on the GPUs it was measured on (a shorter history and a capacity past
#: it would take two different forms, so the check is keyed on this side).
TWO_PASS_FROM = 1024
#: Steps between two checks of one capacity against the eager step.
RECHECK_STEPS = 2048
#: The depth choice's top values (``generation._draft_confidence_metrics``).
POLICY_TOPK = 8

_REPORT: dict[str, Any] = {"steps": 0, "checks": 0, "declined": {}, "capacities_refused": []}


def report() -> dict[str, Any]:
    """Process totals: program steps served, checks made, eager steps by reason."""

    return {
        "steps": int(_REPORT["steps"]),
        "checks": int(_REPORT["checks"]),
        "declined": dict(_REPORT["declined"]),
        "capacities_refused": list(_REPORT["capacities_refused"]),
    }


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


def native_enabled() -> bool:
    return os.environ.get(NATIVE_SWITCH, "").strip().lower() in {"1", "on", "true", "yes"}


def _output_name(index: int) -> str:
    names = ("logits", "hidden", "history keys", "history values", "depth choice top values")
    return names[index] if index < len(names) else f"read[{index - len(names)}]"


def _pins(rt: Any) -> list:
    """What the draft step binds and nothing writes: the model's weights and
    the draft output head's (``text._mtplx_draft_lm_head``, a name the model's
    parameter list skips, so ``sites_qwen4.model_arrays`` alone leaves it out
    and a recording would hold its bytes as a constant)."""

    from mlx.utils import tree_flatten

    from .engine import sites_qwen4
    from .mtp_patch import _text_model

    if rt is None:
        return []
    arrays = list(sites_qwen4.model_arrays(rt))
    seen = {id(array) for array in arrays}
    head = getattr(_text_model(rt.model), "_mtplx_draft_lm_head", None)
    if head is not None and hasattr(head, "parameters"):
        for _name, value in tree_flatten(head.parameters()):
            if hasattr(value, "nbytes") and id(value) not in seen:
                seen.add(id(value))
                arrays.append(value)
    return arrays


def draft_site(rt: Any):
    """The runtime's draft-step replay site (its programs serve every request)."""

    import weakref

    from .engine import sites_qwen4
    from .engine.site import ReplaySite

    site = getattr(rt, _SITE_ATTRIBUTE, None)
    if site is None:
        ref = weakref.ref(rt)
        site = ReplaySite(DRAFT_SITE, output_names=_output_name)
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


def _history_step() -> int:
    raw = os.environ.get("MTPLX_DRAFT_PROGRAM_HISTORY_STEP", "").strip()
    try:
        return max(16, int(raw)) if raw else HISTORY_STEP
    except ValueError:
        return HISTORY_STEP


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
        self._fn = mx.compile(self._step_fn)
        # An image request's step rotates at the history offset plus the
        # request's delta (a sixth input), so one trace serves every delta.
        self._fn_delta = mx.compile(self._step_fn_delta)
        # (capacity, two-pass side, image delta) -> steps since its last
        # check; the refused ones.
        self._proven: dict[tuple[int, bool, bool], int] = {}
        self._refused: set[tuple[int, bool, bool]] = set()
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
        if length + 1 > capacity:
            # The eager step grows the buffers by the history's step.
            if int(getattr(entry, "step", 0) or 0) < _history_step():
                entry.step = _history_step()
            return _decline("history_full")
        if int(getattr(entry, "step", 0) or 0) < _history_step():
            entry.step = _history_step()
        side = (capacity, length >= TWO_PASS_FROM, rope_delta is not None)
        if side in self._refused:
            return _decline("capacity_refused")
        since = self._proven.get(side)
        check = since is None or since >= RECHECK_STEPS
        reference = self._eager_reference(hidden, token, entry, depth) if check else None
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
                # The history takes the eager step's row and this step the
                # eager step's result (read the usual way by the caller): the
                # step is the eager one, and this capacity stays eager.
                self._refused.add(side)
                _REPORT["capacities_refused"].append(list(side))
                ref_logits, ref_hidden, ref_keys, ref_values = reference
                entry.keys, entry.values = ref_keys, ref_values
                _decline("check_differs")
                print(f"[mtplx] draft program: capacity {side} differs from the eager step; eager there", flush=True)
                return DraftStep(ref_logits, ref_hidden, None, None)
            self._proven[side] = 0
        else:
            self._proven[side] = since + 1
        from .fast_sampling import row_distribution_from_step_read
        from .generation import _confidence_metrics_from_top_values

        distribution = row_distribution_from_step_read(
            tuple(read), self.read_plan, self.sampler, int(logits.shape[-1]), logits.dtype
        )
        _REPORT["steps"] += 1
        return DraftStep(logits, hidden_next, _confidence_metrics_from_top_values(top), distribution)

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

    @staticmethod
    def _same(reference, logits, hidden, keys, values, length: int) -> bool:
        ref_logits, ref_hidden, ref_keys, ref_values = reference

        def bits(array):
            array = mx.contiguous(array)
            if array.dtype in (mx.bfloat16, mx.float16):
                return np.asarray(array.view(mx.uint16))
            return np.asarray(array.view(mx.uint32) if array.dtype == mx.float32 else array)

        row = slice(length, length + 1)
        pairs = (
            (logits, ref_logits),
            (hidden, ref_hidden),
            (keys[:, :, row, :], ref_keys[:, :, row, :]),
            (values[:, :, row, :], ref_values[:, :, row, :]),
        )
        return all(a.shape == b.shape and np.array_equal(bits(a), bits(b)) for a, b in pairs)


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
