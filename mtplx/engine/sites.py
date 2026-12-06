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

import weakref
from typing import Any, Callable, Iterable, Mapping

from . import buffer_limits as _buffer_limits
from . import runtime as _runtime
from .contracts import compute_native_round_pct, compute_stage_native_pct
from .coverage import SERVED_BACKENDS
from .site import MONOTONIC_COUNTER_KEYS, ReplaySite, quiet_start, replay_allowed
from .switches import set_now

#: Every site of the process, for /health.
SITES: "weakref.WeakSet[ReplaySite]" = weakref.WeakSet()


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
    good (``mtplx/float32_operand.py``: the block-score divisor and its like).

    Pinned, a launch binds the array's own buffer. Unpinned, such a buffer is
    a constant of the program whose bytes are a snapshot taken while
    recording, and on 10 Nov that snapshot was seen to hold other bytes than
    the array did (the 8-byte divisor: 0.48 and 0.42 for sqrt(128) twice).
    """

    from .. import float32_operand

    return list(float32_operand._BUFFERS.values())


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


def _classify_site_stage(site_name: str) -> str | None:
    lowered = str(site_name or "").strip().lower()
    if "prefill" in lowered:
        return "prefill"
    if "draft" in lowered:
        return "draft"
    if any(token in lowered for token in ("verify", "round", "decode", "step")):
        return "verify"
    return None


def aggregate_stage_counts(
    site_reports: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate honest per-stage native/total counters and decline reasons across sites."""
    reports = (
        {site.name: site.report() for site in list(SITES)}
        if site_reports is None
        else site_reports
    )
    prefill_native = prefill_total = 0
    draft_native = draft_total = 0
    verify_native = verify_total = 0
    declines: dict[str, int] = {}
    totals = {key: 0 for key in MONOTONIC_COUNTER_KEYS}

    for name, rep in reports.items():
        if not isinstance(rep, Mapping):
            continue
        calls = max(0, int(rep.get("calls") or 0))
        native = max(0, int(rep.get("native") or 0))
        stage = _classify_site_stage(name)
        if stage == "prefill":
            prefill_native += native
            prefill_total += calls
        elif stage == "draft":
            draft_native += native
            draft_total += calls
        elif stage == "verify":
            verify_native += native
            verify_total += calls
        raw_fb = rep.get("fallback")
        if isinstance(raw_fb, Mapping):
            for reason, count in raw_fb.items():
                inc = max(0, int(count or 0))
                if inc > 0:
                    key = str(reason)
                    declines[key] = declines.get(key, 0) + inc
        for key in MONOTONIC_COUNTER_KEYS:
            totals[key] += max(0, int(rep.get(key) or 0))

    prefill_pct = compute_stage_native_pct(prefill_native, prefill_total)
    draft_pct = compute_stage_native_pct(draft_native, draft_total)
    verify_pct = compute_stage_native_pct(verify_native, verify_total)
    round_pct = compute_native_round_pct(
        draft_native_rounds=draft_native,
        draft_total_rounds=draft_total,
        verify_native_rounds=verify_native,
        verify_total_rounds=verify_total,
    )
    return {
        "prefill_native_steps": prefill_native,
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

    site_reports = {site.name: site.report() for site in list(SITES)}
    stage_summary = aggregate_stage_counts(site_reports)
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
        if any(site._engine is not None for site in list(SITES)):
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
    "model_arrays",
    "module_weights",
    "monotonic_totals",
    "named_model_arrays",
    "persistent_operands",
    "process_report",
    "site_for",
]
