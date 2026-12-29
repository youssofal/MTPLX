"""Replay sites of a loaded model, whatever the model.

A site is one fixed-shape function a decode round evaluates: the verify step,
the commit of a rejected window.  The native executor records what the
function launches, checks the recording bit for bit on a later call and from
then on replays it as one command buffer; none of that knows a model.  A
family brings three small things: the attribute that holds its site, the name
the site goes by in ``/health``, and the key that says which routes one
call's trace bakes in.  Everything else is here, so a family's file is a few
lines (``sites_qwen4.py``, ``commit_qwen4.py``) and a new family writes the
same few.

A site belongs to the loaded model, so its programs serve every request of
the process; a request reports its own share through a counter snapshot.
"""

from __future__ import annotations

import threading
import weakref
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Iterator, Mapping

from . import buffer_limits as _buffer_limits
from . import runtime as _runtime
from .contracts import compute_native_round_pct, compute_stage_native_pct
from .coverage import SERVED_BACKENDS
from .site import MONOTONIC_COUNTER_KEYS, ReplaySite, quiet_start, replay_allowed
from .switches import set_now

#: Every site of the process, for /health.
SITES: "weakref.WeakSet[ReplaySite]" = weakref.WeakSet()


@dataclass
class _PrefillSteps:
    native: int = 0
    total: int = 0
    qwen4_total: int = 0
    qwen4_missed: int = 0
    nemochonk_total: int = 0
    nemochonk_missed: int = 0
    extra_declines: dict[str, int] = field(default_factory=dict)

    def snapshot(self) -> "_PrefillSteps":
        return _PrefillSteps(
            native=self.native,
            total=self.total,
            qwen4_total=self.qwen4_total,
            qwen4_missed=self.qwen4_missed,
            nemochonk_total=self.nemochonk_total,
            nemochonk_missed=self.nemochonk_missed,
            extra_declines=dict(self.extra_declines),
        )

    def declines(self) -> dict[str, int]:
        out = {k: int(v) for k, v in self.extra_declines.items() if int(v) > 0}
        if self.qwen4_missed:
            out["qwen4_prefill_incomplete"] = int(self.qwen4_missed)
        if self.nemochonk_missed:
            out["nemochonk_prefill_incomplete"] = int(self.nemochonk_missed)
        return dict(sorted(out.items()))


_PREFILL_STEPS_LOCK = threading.Lock()
_PREFILL_STEPS = _PrefillSteps()
_WARMUP_STEPS = _PrefillSteps()


def record_prefill_steps(
    native_steps: int,
    total_steps: int,
    *,
    warmup: bool = False,
    qwen4: bool = False,
    family: str | None = None,
    declines: Mapping[str, int] | None = None,
) -> None:
    """Accumulate user and internal prompt forwards and family declines separately for /health."""
    tot = max(0, int(total_steps))
    nat = max(0, min(tot, int(native_steps))) if tot > 0 else 0
    extra = {
        str(k): int(v)
        for k, v in (declines or {}).items()
        if int(v or 0) > 0
        and str(k) not in ("qwen4_prefill_incomplete", "nemochonk_prefill_incomplete")
    }
    if tot == 0 and not extra:
        return
    with _PREFILL_STEPS_LOCK:
        scope = _WARMUP_STEPS if warmup else _PREFILL_STEPS
        if tot > 0:
            scope.native += nat
            scope.total += tot
            if qwen4:
                scope.qwen4_total += tot
                scope.qwen4_missed += tot - nat
            elif family == "nemochonk":
                scope.nemochonk_total += tot
                scope.nemochonk_missed += tot - nat
        for key, val in extra.items():
            scope.extra_declines[key] = scope.extra_declines.get(key, 0) + val


def prefill_step_totals() -> tuple[int, int]:
    """Return user (native, total) prefill steps since load."""
    with _PREFILL_STEPS_LOCK:
        return _PREFILL_STEPS.native, _PREFILL_STEPS.total


def reset_prefill_steps() -> None:
    """Zero both prefill scopes (diagnostics/tests)."""
    global _PREFILL_STEPS, _WARMUP_STEPS
    with _PREFILL_STEPS_LOCK:
        _PREFILL_STEPS, _WARMUP_STEPS = _PrefillSteps(), _PrefillSteps()


#: What a site's report says of the rounds it ran. The rest of it is about its programs.
_ROUND_COUNTS = ("calls", "native", "native_calls", "compiled_calls", "eager_calls", "resting_calls")


def _rounds_since(now: Mapping[str, Any], then: Mapping[str, Any]) -> dict[str, Any]:
    before = then.get("fallback") or {}
    fallback = {why: n - before.get(why, 0) for why, n in (now.get("fallback") or {}).items()}
    return {
        **{key: int(now.get(key) or 0) - int(then.get(key) or 0) for key in _ROUND_COUNTS},
        "fallback": {why: n for why, n in fallback.items() if n > 0},
    }


class _Rehearsed:
    """Keeps the rounds of warm-ups and rehearsals apart from those of answers, as /health does for
    prompts: the engine learns a step in them so that no answer has to wait for it."""

    def __init__(self) -> None:
        self.depth = 0
        self.rounds: Mapping[ReplaySite, dict[str, Any]] = {}  # of all that have ended
        self.answers: Mapping[ReplaySite, dict[str, Any]] | None = None  # as they stood when this one began

    def answers_of(self, site: ReplaySite, report: Mapping[str, Any]) -> dict[str, Any]:
        """The part of a site's rounds that answers ran. A rehearsal has the model's thread to itself."""

        answers = self.answers  # read once: /health asks from another thread
        if answers is not None:
            return answers.get(site) or _rounds_since(report, report)
        return _rounds_since(report, self.rounds.get(site) or {})


_REHEARSED = _Rehearsed()


@contextmanager
def rehearsed() -> Iterator[None]:
    """The rounds inside are a warm-up's or a rehearsal's (``mtplx/rehearsal.py``)."""

    apart = _REHEARSED
    if apart.depth == 0:
        apart.answers = weakref.WeakKeyDictionary({s: apart.answers_of(s, s.report()) for s in list(SITES)})
    apart.depth += 1
    try:
        yield
    finally:
        apart.depth -= 1
        if apart.depth == 0:
            apart.rounds = weakref.WeakKeyDictionary(
                {s: _rounds_since(s.report(), apart.answers.get(s) or {}) for s in list(SITES)}
            )
            apart.answers = None


def module_weights(module: Any) -> list:
    """A module's parameters, each array once: what a recorded launch reads
    and nothing writes."""

    if module is None:
        return []
    from mlx.utils import tree_flatten

    arrays = []
    seen: set[int] = set()
    for _name, value in tree_flatten(module.parameters()):
        if hasattr(value, "nbytes") and id(value) not in seen:
            seen.add(id(value))
            arrays.append(value)
    # Include pre-packed read-only kernel weight tuples (e.g., 8-bit HC verify
    # packs) stored on submodules so native ReplaySite pins their buffers
    # directly instead of copying them into program constants.
    if hasattr(module, "named_modules"):
        for _mname, sub in module.named_modules():
            for attr in (
                "_q8_verify_pack",
                "_q4_verify_pack",
                "_mtplx_smode_q4_pack",
                "_mtplx_smode_q4_gu_pack",
                "_mtplx_smode_q4_down_pack",
                "_v3_pack",
                "_mtplx_packed_arrays",
                "_mtplx_hc_mixer_row",
                "_inv_freq",
                "_mrope_axes",
            ):
                pack = getattr(sub, attr, None)
                if isinstance(pack, (tuple, list)):
                    for value in pack:
                        if hasattr(value, "nbytes") and id(value) not in seen:
                            seen.add(id(value))
                            arrays.append(value)
                elif hasattr(pack, "nbytes") and id(pack) not in seen:
                    seen.add(id(pack))
                    arrays.append(pack)
            shortlist = getattr(sub, "_draft_shortlist_head", None)
            if shortlist is not None and hasattr(shortlist, "parameters"):
                for _sname, sval in tree_flatten(shortlist.parameters()):
                    if hasattr(sval, "nbytes") and id(sval) not in seen:
                        seen.add(id(sval))
                        arrays.append(sval)
    return arrays


def model_arrays(runtime: Any) -> list:
    """The weights of a runtime's model."""

    return module_weights(getattr(runtime, "model", None))


def named_model_arrays(runtime: Any) -> list[tuple[str, Any]]:
    """``(parameter path, array)`` for every weight: a census reads which layer
    and block a launch belongs to from the weights it binds."""

    model = getattr(runtime, "model", None)
    if model is None:
        return []
    from mlx.utils import tree_flatten

    return [(name, value) for name, value in tree_flatten(model.parameters()) if hasattr(value, "nbytes")]


def persistent_operands() -> list:
    """The small arrays a trace reads from memory and the process keeps for
    good (``mtplx/float32_operand.py``: the block-score divisor and its like,
    plus ``hc_verify_read`` lookup tables when populated).

    Pinned, a launch binds the array's own buffer. Unpinned, such a buffer is
    a constant of the program whose bytes are a snapshot taken while
    recording, and on 10 Nov that snapshot was seen to hold other bytes than
    the array did (the 8-byte divisor: 0.48 and 0.42 for sqrt(128) twice).
    Including ``hc_verify_read`` tables avoids cross-site pin races where
    another site pins the lookup table between two recordings of
    ``qwen4.verify``.
    """

    from .. import float32_operand

    arrays: list = []
    seen: set[int] = set()
    for value in float32_operand._BUFFERS.values():
        if id(value) not in seen:
            seen.add(id(value))
            arrays.append(value)
    try:
        from ..kernels import hc_verify_read

        state = getattr(hc_verify_read, "_STATE", None)
        if isinstance(state, Mapping):
            for key in ("sigmoid", "_mtplx_hc_mixer_row"):
                val = state.get(key)
                if hasattr(val, "nbytes") and id(val) not in seen:
                    seen.add(id(val))
                    arrays.append(val)
        mixer_val = getattr(hc_verify_read, "_mtplx_hc_mixer_row", None)
        if hasattr(mixer_val, "nbytes") and id(mixer_val) not in seen:
            seen.add(id(mixer_val))
            arrays.append(mixer_val)
    except Exception:  # noqa: BLE001
        pass
    try:
        from ..kernels.expert_block import tables as _eb_tables

        for val in _eb_tables.cached_tables():
            if hasattr(val, "nbytes") and id(val) not in seen:
                seen.add(id(val))
                arrays.append(val)
    except Exception:  # noqa: BLE001
        pass
    try:
        from ..decensor import decensor_weight_tables

        for val in decensor_weight_tables():
            if hasattr(val, "nbytes") and id(val) not in seen:
                seen.add(id(val))
                arrays.append(val)
    except Exception:  # noqa: BLE001
        pass
    return arrays


def site_for(
    owner: Any,
    attribute: str,
    name: str,
    *,
    weights: Callable[[Any], list],
    pin_operands: bool = False,
    names: Callable[[Any], list] | None = None,
    **site_options: Any,
) -> ReplaySite:
    """The site ``owner`` keeps under ``attribute``, made on first use.

    ``owner`` is what the site's programs live as long as: a runtime, or the
    module whose function is replayed.  ``weights(owner)`` are pinned (looked
    up through a weak reference, so the site never keeps its owner alive);
    ``pin_operands`` also pins the process's persistent operands before each
    recording, for a function whose trace reads them.  ``names(owner)`` gives
    ``(path, array)`` for the pinned weights, read only by a census
    (``ReplaySite.name_pins_from``).  ``site_options`` go to ``ReplaySite``
    (``output_names``, ``fence_strided``, ``dispatch``).
    """

    site = getattr(owner, attribute, None)
    if site is None:
        site = ReplaySite(name, **site_options)
        ref = weakref.ref(owner)
        site.pin_from(lambda: weights(ref()))
        if names is not None:
            site.name_pins_from(lambda: names(ref()))
        if pin_operands:
            site.pin_before_each_recording(persistent_operands)
        # A module files what is assigned to it as a child; a site is neither
        # a parameter nor a submodule.
        object.__setattr__(owner, attribute, site)
        SITES.add(site)
    return site


def commit_recurrent(
    site: ReplaySite | None,
    items: list[tuple[Any, tuple, Any]],
    replay: Callable[[Any, tuple, Any], tuple],
    *,
    keep_tokens: int,
    verified_tokens: int,
    committed_tokens: int | None = None,
) -> list[tuple]:
    """``(conv tail, state)`` after the kept rows for every recurrent layer, in order.

    ``items`` are ``(layer, rows, pre)``: a recurrent layer, the arrays its
    verify forward captured and its state before the verify.
    ``replay(layer, rows, pre)`` is the model's own lazy replay of one layer.
    ``committed_tokens`` is the length of the answer so far (None: unknown):
    nothing is recorded or checked inside an answer's first tokens.

    When ``site`` serves, the results are evaluated arrays and ``replay`` is
    not called. Otherwise (no site, a key warming, being recorded or refused)
    they are ``replay``'s lazy results, and on a call the site records or
    checks they are evaluated here before it returns.
    """

    ticket = None
    inputs: list = []
    if site is not None and not site.declined():
        for _layer, rows, pre in items:
            inputs.extend(rows)
            inputs.extend(pre[:2])
        if all(hasattr(value, "nbytes") for value in inputs):
            row_arity = len(items[0][1]) if items else 0
            key = (int(keep_tokens), int(verified_tokens), len(items), row_arity)
            ticket = site.begin(
                key,
                inputs,
                quiet=False if committed_tokens is None else quiet_start(committed_tokens),
            )
    if ticket is not None and ticket.native:
        flat = ticket.outputs
    else:
        flat = []
        for layer, rows, pre in items:
            flat.extend(replay(layer, rows, pre))
    if ticket is not None:
        # A recorded or checked call evaluates the model's graph here and
        # closes; a native call closes its times; any other does nothing.
        ticket.finish(flat)
    del inputs
    return [(flat[2 * index], flat[2 * index + 1]) for index in range(len(items))]


def monotonic_totals(sites_iter: Iterable[ReplaySite] | None = None) -> dict[str, int]:
    """Sum lifetime monotonic site counters across active replay sites."""
    totals = {key: 0 for key in MONOTONIC_COUNTER_KEYS}
    for site in list(SITES if sites_iter is None else sites_iter):
        counts = site.monotonic_counters()
        for key in MONOTONIC_COUNTER_KEYS:
            totals[key] += int(counts.get(key, 0))
    return totals


def dispatch_totals(sites_iter: Iterable[ReplaySite] | None = None) -> dict[str, Any]:
    """Snapshot lifetime native dispatch and command-buffer counters across active sites."""
    per_site: dict[str, dict[str, int]] = {}
    total_runs = 0
    total_launches = 0
    total_custom = 0
    total_mlx = 0
    total_cbs = 0
    for site in list(SITES if sites_iter is None else sites_iter):
        fn = getattr(site, "dispatch_counters", None)
        if callable(fn):
            dc = fn()
        else:
            c = getattr(site, "counters", None) or {}
            launches = max(0, int(c.get("launches", 0) or 0))
            custom = max(0, min(launches, int(c.get("custom_launches", 0) or 0)))
            dc = {
                "native_runs": max(0, int(c.get("native", 0) or 0)),
                "launches": launches,
                "custom_launches": custom,
                "mlx_recorded_launches": max(0, launches - custom),
                "command_buffers": max(0, int(c.get("command_buffers", 0) or 0)),
            }
        runs = max(0, int(dc.get("native_runs", 0) or 0))
        launches = max(0, int(dc.get("launches", 0) or 0))
        custom = max(0, min(launches, int(dc.get("custom_launches", 0) or 0)))
        mlx_rec = max(0, launches - custom)
        cbs = max(0, int(dc.get("command_buffers", 0) or 0))
        total_runs += runs
        total_launches += launches
        total_custom += custom
        total_mlx += mlx_rec
        total_cbs += cbs
        sname = str(getattr(site, "name", "unknown") or "unknown")
        bucket = per_site.setdefault(
            sname,
            {
                "native_runs": 0,
                "launches": 0,
                "custom_launches": 0,
                "mlx_recorded_launches": 0,
                "command_buffers": 0,
            },
        )
        bucket["native_runs"] += runs
        bucket["launches"] += launches
        bucket["custom_launches"] += custom
        bucket["mlx_recorded_launches"] += mlx_rec
        bucket["command_buffers"] += cbs
    return {
        "native_runs": total_runs,
        "native_program_launches": total_launches,
        "custom_metal_dispatches": total_custom,
        "mlx_recorded_dispatches": total_mlx,
        "native_command_buffers": total_cbs,
        "per_site": per_site,
    }


def delta_dispatch_totals(
    before: Mapping[str, Any] | None,
    sites_iter: Iterable[ReplaySite] | None = None,
) -> dict[str, Any]:
    """Compute non-negative per-request delta across active ``ReplaySite`` counters."""
    after = dispatch_totals(sites_iter)
    if not isinstance(before, Mapping):
        before = {}
    before_sites = before.get("per_site") if isinstance(before.get("per_site"), Mapping) else {}
    per_site: dict[str, dict[str, Any]] = {}
    total_runs = 0
    total_launches = 0
    total_custom = 0
    total_mlx = 0
    total_cbs = 0
    for sname, cur in sorted(after["per_site"].items()):
        prev = before_sites.get(sname) if isinstance(before_sites.get(sname), Mapping) else {}
        runs = max(0, int(cur.get("native_runs", 0)) - int(prev.get("native_runs", 0) or 0))
        launches = max(0, int(cur.get("launches", 0)) - int(prev.get("launches", 0) or 0))
        custom = max(0, int(cur.get("custom_launches", 0)) - int(prev.get("custom_launches", 0) or 0))
        custom = min(custom, launches)
        mlx_rec = max(0, launches - custom)
        cbs = max(0, int(cur.get("command_buffers", 0)) - int(prev.get("command_buffers", 0) or 0))
        if runs <= 0 and launches <= 0 and cbs <= 0:
            continue
        total_runs += runs
        total_launches += launches
        total_custom += custom
        total_mlx += mlx_rec
        total_cbs += cbs
        entry: dict[str, Any] = {
            "native_runs": runs,
            "launches": launches,
            "custom_launches": custom,
            "mlx_recorded_launches": mlx_rec,
            "command_buffers": cbs,
        }
        if runs > 0:
            entry["launches_per_run"] = round(launches / runs, 2)
            entry["command_buffers_per_run"] = round(cbs / runs, 2)
        per_site[sname] = entry
    return {
        "native_runs": total_runs,
        "native_program_launches": total_launches,
        "custom_metal_dispatches": total_custom,
        "mlx_recorded_dispatches": total_mlx,
        "native_command_buffers": total_cbs,
        "per_site": per_site,
    }


def _classify_site_stage(site_name: str) -> str | None:
    lowered = str(site_name or "").strip().lower()
    if "prefill" in lowered:
        return "prefill"
    if (
        lowered == "round"
        or lowered.endswith(".round")
        or ".round." in lowered
        or lowered.endswith("_round")
    ):
        return "round"
    if (
        any(token in lowered for token in ("verify", "decode", "step"))
        or lowered in ("ar", "ar_ssd")
        or lowered.endswith(".ar")
        or lowered.endswith(".ar_ssd")
        or ".ar." in lowered
        or ".ar_ssd." in lowered
    ):
        return "verify"
    if any(token in lowered for token in ("draft", "propose")):
        return "draft"
    return None


_SUM_INT_KEYS = (
    "calls",
    "native",
    "native_calls",
    "compiled_calls",
    "eager_calls",
    "resting_calls",
    "rerecord_count",
    "programs_built",
    "programs_live",
    "programs_refused",
    "programs_evicted",
    "programs_held",
    "keys",
    "keys_created",
    "keys_last_minute",
)
_OPTIONAL_SUM_INT_KEYS = (
    "shadow_checks",
    "shadow_mismatches",
    "inputs_grown",
    "inputs_grown_bytes",
    "inputs_relaxed",
    "checks_in_place",
    "relocated_bank_checks",
    "stability_checked",
    "stability_not_comparable",
    "steady_by_kin",
    "programs_rerecorded",
    "rechecks",
    "rests",
    "copies_settled",
    "copies_settled_rechecked",
    "abandoned",
    "launches_total",
    "custom_launches_total",
    "mlx_recorded_launches_total",
    "command_buffers_total",
)
_WEIGHTED_PER_RUN_KEYS = (
    ("launches_per_run", 2),
    ("command_buffers_per_run", 2),
    ("encode_ms_per_run", 4),
    ("gpu_ms_per_run", 4),
    ("cpu_ms_per_run", 4),
    ("native_wall_ms_per_run", 4),
)


def _merge_site_reports(name: str, group: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge multiple live site reports sharing ``name`` without dropping counts."""
    if len(group) == 1:
        return group[0]
    first = group[0]
    merged: dict[str, Any] = {
        "site": name,
        "owners": len(group),
        "mode": first.get("mode"),
        "replay": any(bool(rep.get("replay")) for rep in group),
    }
    avails = [rep.get("available") for rep in group if "available" in rep]
    if any(v is True for v in avails):
        merged["available"] = True
    elif any(v is False for v in avails):
        merged["available"] = False
    else:
        merged["available"] = None

    for key in _SUM_INT_KEYS:
        merged[key] = sum(max(0, int(rep.get(key) or 0)) for rep in group)
    merged["native_calls"] = max(merged["native_calls"], merged["native"])
    calls = merged["calls"]
    native = merged["native"]
    merged["native_share"] = round(native / calls, 4) if calls else None

    fallback: dict[str, int] = {}
    cut_dispatches: dict[str, int] = {}
    for rep in group:
        raw_fb = rep.get("fallback")
        if isinstance(raw_fb, Mapping):
            for reason, count in raw_fb.items():
                inc = max(0, int(count or 0))
                if inc > 0:
                    fallback[str(reason)] = fallback.get(str(reason), 0) + inc
        raw_cut = rep.get("cut_dispatches")
        if isinstance(raw_cut, Mapping):
            for cut, count in raw_cut.items():
                inc = max(0, int(count or 0))
                if inc > 0:
                    cut_dispatches[str(cut)] = cut_dispatches.get(str(cut), 0) + inc
    merged["fallback"] = dict(sorted(fallback.items()))
    answers = [rep["answers"] for rep in group]
    merged["answers"] = {key: sum(part[key] for part in answers) for key in _ROUND_COUNTS}
    merged["answers"]["fallback"] = dict(sum((Counter(part["fallback"]) for part in answers), Counter()))
    if cut_dispatches:
        merged["cut_dispatches"] = dict(sorted(cut_dispatches.items()))

    if any("programs_mb" in rep for rep in group):
        merged["programs_mb"] = round(
            sum(float(rep.get("programs_mb") or 0.0) for rep in group), 1
        )
    if any("programs_budget_mb" in rep for rep in group):
        merged["programs_budget_mb"] = max(
            int(rep.get("programs_budget_mb") or 0) for rep in group
        )
    for key in _OPTIONAL_SUM_INT_KEYS:
        total = sum(max(0, int(rep.get(key) or 0)) for rep in group)
        if total:
            merged[key] = total
    for key in ("record_s", "seal_s", "verify_s"):
        total_s = sum(float(rep.get(key) or 0.0) for rep in group)
        if total_s:
            merged[key] = round(total_s, 6)
    if native > 0:
        for key, digits in _WEIGHTED_PER_RUN_KEYS:
            w_num = 0.0
            w_den = 0
            for rep in group:
                rn = max(0, int(rep.get("native") or 0))
                val = rep.get(key)
                if rn > 0 and val is not None:
                    w_num += float(val) * rn
                    w_den += rn
            if w_den > 0:
                merged[key] = round(w_num / w_den, digits)
    unavail = next((rep.get("unavailable") for rep in group if rep.get("unavailable")), None)
    if unavail:
        merged["unavailable"] = unavail
    last_refusal = None
    refusals: list[Any] = []
    for rep in group:
        if rep.get("last_refusal") is not None:
            last_refusal = rep["last_refusal"]
        if isinstance(rep.get("refusals"), list):
            refusals.extend(rep["refusals"])
    if last_refusal is not None:
        merged["last_refusal"] = last_refusal
    if refusals:
        merged["refusals"] = refusals[-8:]
    return merged


def _collect_site_reports(
    sites_iter: Iterable[ReplaySite] | None = None,
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for site in list(SITES if sites_iter is None else sites_iter):
        report = site.report()
        report["answers"] = _REHEARSED.answers_of(site, report)
        grouped.setdefault(site.name, []).append(report)
    return {name: _merge_site_reports(name, reps) for name, reps in grouped.items()}


def aggregate_stage_counts(
    site_reports: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    prefill_native_steps: int | None = None,
    prefill_total_steps: int | None = None,
) -> dict[str, Any]:
    """Aggregate honest per-stage native/total counters and decline reasons across sites.

    A live report splits off the rounds that ``answers`` ran: those are counted, not the warm-ups'."""
    live_lookup = site_reports is None
    reports = _collect_site_reports() if live_lookup else site_reports
    prefill_native = prefill_total = 0
    draft_native = draft_total = 0
    verify_native = verify_total = 0
    has_draft_site = False
    declines: dict[str, int] = {}
    totals = {key: 0 for key in MONOTONIC_COUNTER_KEYS}

    for name, rep in reports.items():
        if not isinstance(rep, Mapping):
            continue
        rounds = rep.get("answers") or rep
        calls = max(0, int(rounds.get("calls") or 0))
        native = max(0, int(rounds.get("native") or 0))
        stage = _classify_site_stage(name)
        if stage == "prefill":
            prefill_native += native
            prefill_total += calls
        elif stage == "round":
            has_draft_site = True
            draft_native += native
            draft_total += calls
            verify_native += native
            verify_total += calls
        elif stage == "draft":
            has_draft_site = True
            draft_native += native
            draft_total += calls
        elif stage == "verify":
            verify_native += native
            verify_total += calls
        raw_fb = rounds.get("fallback")
        if isinstance(raw_fb, Mapping):
            for reason, count in raw_fb.items():
                inc = max(0, int(count or 0))
                if inc > 0:
                    key = str(reason)
                    declines[key] = declines.get(key, 0) + inc
        for key in MONOTONIC_COUNTER_KEYS:
            totals[key] += max(0, int(rep.get(key) or 0))

    out_prefill_native: int | None = prefill_native
    if prefill_total_steps is not None:
        ext_total = max(0, int(prefill_total_steps))
        if prefill_total == 0 and ext_total > 0:
            prefill_total = ext_total
            if prefill_native_steps is None:
                out_prefill_native = None
            else:
                out_prefill_native = max(0, min(ext_total, int(prefill_native_steps)))
        elif ext_total > 0 and prefill_native_steps is not None:
            prefill_total += ext_total
            out_prefill_native = prefill_native + max(
                0, min(ext_total, int(prefill_native_steps))
            )
    elif live_lookup and prefill_total == 0:
        with _PREFILL_STEPS_LOCK:
            out_prefill_native = _PREFILL_STEPS.native
            prefill_total = _PREFILL_STEPS.total
            declines.update(_PREFILL_STEPS.declines())

    prefill_pct = (
        compute_stage_native_pct(out_prefill_native, prefill_total)
        if out_prefill_native is not None
        else None
    )
    draft_pct = compute_stage_native_pct(draft_native, draft_total)
    verify_pct = compute_stage_native_pct(verify_native, verify_total)
    round_pct = compute_native_round_pct(
        draft_native_rounds=draft_native,
        draft_total_rounds=draft_total,
        verify_native_rounds=verify_native,
        verify_total_rounds=verify_total,
        require_draft=has_draft_site,
    )
    return {
        "prefill_native_steps": out_prefill_native,
        "prefill_total_steps": prefill_total,
        "prefill_native_pct": round(prefill_pct, 4) if prefill_pct is not None else None,
        "draft_native_rounds": draft_native,
        "draft_total_rounds": draft_total,
        "draft_native_pct": round(draft_pct, 4) if draft_pct is not None else None,
        "verify_native_rounds": verify_native,
        "verify_total_rounds": verify_total,
        "verify_native_pct": round(verify_pct, 4) if verify_pct is not None else None,
        "native_round_pct": round(round_pct, 4) if round_pct is not None else None,
        "decline_counters": dict(sorted(declines.items())),
        "monotonic_counters": totals,
    }


def process_report() -> dict[str, Any]:
    """The engine's state and every site's totals, for /health."""

    live_sites = list(SITES)
    site_reports = _collect_site_reports(live_sites)
    with _PREFILL_STEPS_LOCK:
        user, warmup = _PREFILL_STEPS.snapshot(), _WARMUP_STEPS.snapshot()
    stage_summary = aggregate_stage_counts(
        site_reports,
        prefill_native_steps=user.native,
        prefill_total_steps=user.total,
    )
    user_declines = user.declines()
    for _dk, _dv in user_declines.items():
        stage_summary["decline_counters"][_dk] = (
            int(stage_summary["decline_counters"].get(_dk, 0)) + int(_dv)
        )
    stage_summary["decline_counters"] = dict(sorted(stage_summary["decline_counters"].items()))
    if user_declines:
        stage_summary["prefill_decline_counters"] = dict(user_declines)
    if (
        user.qwen4_total
        or warmup.qwen4_total
        or user.nemochonk_total
        or warmup.nemochonk_total
    ):
        stage_summary["prefill_coverage_basis"] = "custom_kernel_chunks"
    if warmup.total or warmup.extra_declines:
        stage_summary["prefill_warmup"] = {
            "prefill_native_steps": warmup.native,
            "prefill_total_steps": warmup.total,
            "prefill_native_pct": (
                round(100 * warmup.native / warmup.total, 4)
                if warmup.total
                else None
            ),
            "decline_counters": warmup.declines(),
        }
    report: dict[str, Any] = {
        "mode": _runtime.mode(),
        "replay": replay_allowed(),
        # Nothing has to be set for the engine to serve; whatever is set
        # (a rollback, a diagnostic, an unmeasured lever) is said here.
        "switches_set": set_now(),
        "sites": site_reports,
        "buffer_rule": _buffer_limits.report(),
        "served_backends": [],
        **stage_summary,
    }
    if _runtime.mode() == "0":
        # Off never loads the compiled module.
        report["available"] = None
        report["active"] = False
        report["api"] = None
        report["reason"] = "switched off (MTPLX_NATIVE_ENGINE=0)"
        return report
    report["available"] = _runtime.available()
    reason = _runtime.unavailable()
    if reason:
        report["unavailable"] = reason
        report["active"] = False
        report["api"] = None
        report["reason"] = reason
    else:
        report["module_version"] = _runtime.module_version()
        report["api"] = _runtime.module_api()
        is_shadow = _runtime.mode() == "shadow"
        report["active"] = not is_shadow
        report["served_backends"] = list(SERVED_BACKENDS) if not is_shadow else []
        report["reason"] = "shadow mode compares, never serves" if is_shadow else None
        dump = _runtime.dump_dir()
        if dump is not None:
            report["dump_dir"] = str(dump)
        if any(site._engine is not None for site in live_sites):
            # The executor's own totals (replays, refusals by reason, waits
            # for an input MLX had not let go of, working memory).
            try:
                report["executor"] = _runtime.engine().counters()
            except Exception as exc:  # noqa: BLE001 - /health must answer
                report["executor"] = {"error": repr(exc)[:200]}
    return report


__all__ = [
    "SITES",
    "aggregate_stage_counts",
    "commit_recurrent",
    "delta_dispatch_totals",
    "dispatch_totals",
    "model_arrays",
    "module_weights",
    "monotonic_totals",
    "named_model_arrays",
    "persistent_operands",
    "prefill_step_totals",
    "process_report",
    "record_prefill_steps",
    "rehearsed",
    "reset_prefill_steps",
    "site_for",
]
