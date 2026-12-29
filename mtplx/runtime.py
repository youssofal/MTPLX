"""High-level MTPLX runtime loading primitives."""

from __future__ import annotations

import contextvars
import hashlib
import inspect as py_inspect
import json
import logging
import os
import re
import subprocess
import sys
import weakref
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import draft_replay, thread_class
from .artifacts import (
    inspect_model,
    load_config,
    mtp_weights_present_on_disk,
    text_config,
)
from .backends import signature as _signature
from .backends.registry import (
    ARCHITECTURE_DECLARED_MODULES,
    ModelCompatibilityError,
    engine_version_blocker,
)
from .metal_files import broken_install
from .mtp_adapters import (
    install_saved_mtp_lora_adapter,
    merge_installed_mtp_lora_adapters,
    mtp_adapter_depth,
)
from .mtp_patch import MTPContract, inject_mtp_support, validate_mtp_support
from .prefill_profile import forward_scope as _prefill_profile_scope
from .kernels.launch_cuts import counted_forward

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .a3b_compiled_target_prefix import A3BCompiledTargetPrefixFactory


def _detect_total_system_memory_bytes() -> int | None:
    try:
        import psutil

        total = int(psutil.virtual_memory().total)
        if total > 0:
            return total
    except Exception:
        pass
    if sys.platform == "darwin":
        try:
            total = int(
                subprocess.check_output(
                    ["/usr/sbin/sysctl", "-n", "hw.memsize"],
                    text=True,
                ).strip()
            )
            if total > 0:
                return total
        except Exception:
            pass
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        pages = int(os.sysconf("SC_PHYS_PAGES"))
        total = page_size * pages
        return total if total > 0 else None
    except (AttributeError, OSError, TypeError, ValueError):
        return None


from .ple_row_gather import (
    PIN_META_ENV as _PLE_PIN_META_ENV,
    PLE_PIN_METADATA_AUTO_OFF_RAM_BYTES,
    PlePinDecision,
    active_ple_pin_decision,
    clear_active_ple_pin_decision,
    resolve_ple_pin_policy,
    set_active_ple_pin_decision,
)

_LOAD_SCOPED_PLE_PIN_DECISION: contextvars.ContextVar[PlePinDecision | None] = (
    contextvars.ContextVar("_LOAD_SCOPED_PLE_PIN_DECISION", default=None)
)

PLE_NOCACHE_AUTO_ON_RAM_BYTES = 36 * 1024**3
_PLE_NOCACHE_ENV = "MTPLX_PLE_NOCACHE"


def pin_metadata_enabled(total_memory_bytes: int | None = None) -> bool:
    """Return whether PLE/n-gram scale and bias RAM pinning is enabled.

    Unified onto :func:`mtplx.ple_row_gather.resolve_ple_pin_policy`. Explicit
    ``MTPLX_PLE_PIN_META`` overrides always win. When unset and an active
    pre-load :class:`PlePinDecision` is published (with ``total_memory_bytes``
    not explicitly overridden), returns that decision; otherwise auto-OFF on
    Macs with ``<= 32 GiB`` physical RAM.
    """

    raw = os.environ.get(_PLE_PIN_META_ENV)
    if raw is not None and raw.strip() != "":
        return resolve_ple_pin_policy(
            total_ram_bytes=total_memory_bytes,
            model_weights_bytes=0,
            ngram_path=None,
            explicit_env=raw,
        ).pin_metadata
    if total_memory_bytes is None:
        active = active_ple_pin_decision()
        if active is not None:
            return bool(active.pin_metadata)
        total = _detect_total_system_memory_bytes()
    else:
        total = int(total_memory_bytes)
    return resolve_ple_pin_policy(
        total_ram_bytes=total,
        model_weights_bytes=0,
        ngram_path=None,
    ).pin_metadata


def _apply_small_mac_ple_pin_default(total_memory_bytes: int | None = None) -> bool:
    """Default ``MTPLX_PLE_PIN_META=0`` before load on <= 32 GiB Macs when unset."""

    raw = os.environ.get(_PLE_PIN_META_ENV)
    if raw is not None and raw.strip() != "":
        return pin_metadata_enabled(total_memory_bytes)
    total = (
        _detect_total_system_memory_bytes()
        if total_memory_bytes is None
        else int(total_memory_bytes)
    )
    enabled = resolve_ple_pin_policy(
        total_ram_bytes=total,
        model_weights_bytes=0,
        ngram_path=None,
    ).pin_metadata
    if not enabled:
        os.environ[_PLE_PIN_META_ENV] = "0"
    return enabled


def _model_weights_bytes_on_disk(model_path: Path) -> int:
    if not model_path.is_dir():
        return 0
    total = 0
    for sf in model_path.glob("*.safetensors"):
        if sf.name.startswith("ngram-table"):
            continue
        try:
            total += int(sf.stat().st_size)
        except OSError:
            continue
    return total


def _apply_preload_ple_pin_policy(
    model_path: Path | str,
    *,
    total_memory_bytes: int | None = None,
    memory_limit_bytes: int | None = None,
    allow_scoped_auto_unpin: bool = True,
    ple_pin_decision: PlePinDecision | None = None,
) -> PlePinDecision:
    """Resolve and publish the load-scoped pre-load PLE pin/layout/prewarm policy.

    Always resolves fresh against current environment variables
    (``MTPLX_PLE_PIN_META``, ``MTPLX_NGRAM_ROW_FILE``,
    ``MTPLX_MEMORY_LIMIT_BYTES``), memory limits, and on-disk cache validity
    unless the caller supplied a load-scoped ``ple_pin_decision`` directly.
    Never reuses a stale process-global active decision across loads.
    """

    if ple_pin_decision is not None:
        return set_active_ple_pin_decision(ple_pin_decision)

    clear_active_ple_pin_decision()
    path = Path(model_path).expanduser()
    total = (
        _detect_total_system_memory_bytes()
        if total_memory_bytes is None
        else int(total_memory_bytes)
    )
    weights_bytes = _model_weights_bytes_on_disk(path)
    from .ngram_row_layout import find_model_ngram_source

    has_ngram = path.exists() and find_model_ngram_source(path)["kind"] != "missing"
    decision = resolve_ple_pin_policy(
        total_ram_bytes=total,
        model_weights_bytes=weights_bytes,
        ngram_path=path if has_ngram else None,
        allow_scoped_auto_unpin=allow_scoped_auto_unpin,
        memory_limit_bytes=memory_limit_bytes,
    )
    return set_active_ple_pin_decision(decision)


def _callable_accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = py_inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == py_inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name and param.kind in (
            py_inspect.Parameter.POSITIONAL_OR_KEYWORD,
            py_inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _invoke_post_weight_load(
    model: Any,
    path: Path,
    *,
    ple_pin_decision: PlePinDecision | None = None,
) -> None:
    post_load = getattr(model, "post_weight_load", None)
    if not callable(post_load):
        return
    if ple_pin_decision is not None and _callable_accepts_kwarg(
        post_load, "ple_pin_decision"
    ):
        post_load(path, ple_pin_decision=ple_pin_decision)
    else:
        post_load(path)


def ple_nocache_enabled(total_memory_bytes: int | None = None) -> bool:
    """Return whether PLE/n-gram SSD reads enable ``F_NOCACHE=1``.

    Explicit ``MTPLX_PLE_NOCACHE`` overrides always win. When unset, auto-ON on
    Macs with <= 36 GiB physical RAM so page-cache fill never crowds model
    weights, and auto-OFF on >= 48 GiB Macs so OS page cache serves warm hits
    without GPU-wired RAM.
    """

    raw = os.environ.get(_PLE_NOCACHE_ENV)
    if raw is not None and raw.strip() != "":
        norm = raw.strip().lower()
        if norm in {"1", "true", "yes", "on"}:
            return True
        if norm in {"0", "false", "no", "off"}:
            return False
    total = (
        _detect_total_system_memory_bytes()
        if total_memory_bytes is None
        else int(total_memory_bytes)
    )
    if total is not None and total <= PLE_NOCACHE_AUTO_ON_RAM_BYTES:
        return True
    return False


def _apply_small_mac_ple_nocache_default(total_memory_bytes: int | None = None) -> bool:
    """Default ``MTPLX_PLE_NOCACHE=1`` before load on <= 36 GiB Macs when unset."""

    raw = os.environ.get(_PLE_NOCACHE_ENV)
    if raw is not None and raw.strip() != "":
        return ple_nocache_enabled(total_memory_bytes)
    enabled = ple_nocache_enabled(total_memory_bytes)
    if enabled:
        os.environ[_PLE_NOCACHE_ENV] = "1"
    return enabled


def _qwen4_moe_layers(runtime_or_model: Any) -> tuple[Any, ...]:
    model = getattr(runtime_or_model, "model", runtime_or_model)
    text_m = getattr(model, "language_model", model)
    inner_m = getattr(text_m, "model", text_m)
    layers_m = getattr(inner_m, "layers", ())
    return tuple(
        layer
        for layer in layers_m
        if getattr(getattr(layer, "mlp", None), "switch_mlp", None) is not None
    )


def _warn_refused_expert_rows(which: str, report: dict[str, Any]) -> None:
    """Say it on the console when a width of the fast expert step is refused: such a check runs the slow chain."""

    reasons = report.get("partial_rows_declined") or {}
    refused = sorted(set(report.get("rows") or ()) - set(report.get("bound_rows") or ()))
    if reasons and refused:
        message = (
            f"[mtplx] WARNING: the fast expert step refused checks of {', '.join(map(str, refused))} rows on the {which} "
            f"model; they run the slow chain. First of {len(reasons)} reasons: {next(iter(reasons))}"
        )
        print(message, file=sys.stderr, flush=True)


def _install_qwen4_moe_grouped_verify(
    runtime: Any,
    *,
    proofs=None,
    rows: tuple[int, ...] | None = None,
) -> dict[str, Any] | None:
    """Install ``moe_grouped_verify`` across all Qwen4 MoE layers without env gating.

    Runs by default across bare ``mtplx serve``, ``mtplx start``, and app
    launches unless ``MTPLX_QWEN4_MOE_COALESCED`` explicitly opts out. Keeps
    boot-time proving fast at ``M=1..16`` when ``rows`` is omitted; wider
    widths up to ``moe_grouped_verify.MAX_ROWS`` (64) can be bound directly via
    ``rows`` or on demand via :func:`extend_qwen4_moe_grouped_verify`. Logs a
    loud warning whenever any Qwen4 MoE layer declines binding.
    """

    raw_coalesced = os.environ.get("MTPLX_QWEN4_MOE_COALESCED")
    if raw_coalesced is not None and raw_coalesced.strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }:
        return None
    from .kernels import moe_grouped_verify, rotated_rows

    text_m = getattr(runtime.model, "language_model", runtime.model)
    moe_layers_m = _qwen4_moe_layers(runtime)
    coalesced_report: dict[str, Any] | None = None
    if moe_layers_m:
        if rows is None:
            target_rows = tuple(range(1, 17))
        else:
            target_rows = tuple(
                sorted(
                    {
                        int(r)
                        for r in rows
                        if moe_grouped_verify.MIN_ROWS <= int(r) <= moe_grouped_verify.MAX_ROWS
                    }
                )
            )
            if not target_rows:
                return None
        down_mode = (
            os.environ.get("MTPLX_QWEN4_MOE_COALESCED_DOWN", "auto")
            .strip()
            .lower()
            or "auto"
        )
        runtime._mtplx_moe_grouped_down_mode = down_mode
        if proofs is not None:
            runtime._mtplx_moe_grouped_proofs = proofs
        existing = getattr(runtime, "qwen4_moe_coalesced_report", None)
        already_covered = (
            isinstance(existing, dict)
            and int(existing.get("layers") or 0) == len(moe_layers_m)
            and int(existing.get("bound") or 0) == len(moe_layers_m)
            and str(existing.get("down_mode") or "") == down_mode
            and set(target_rows).issubset(set(existing.get("rows") or ()))
        )
        can_extend = (
            not already_covered
            and isinstance(existing, dict)
            and int(existing.get("layers") or 0) == len(moe_layers_m)
            and int(existing.get("bound") or 0) == len(moe_layers_m)
            and str(existing.get("down_mode") or "") == down_mode
            and all(getattr(layer.mlp, moe_grouped_verify._ATTR, None) for layer in moe_layers_m)
        )
        if already_covered:
            coalesced_report = existing
        elif can_extend:
            ext_report = extend_qwen4_moe_grouped_verify(
                runtime,
                target_rows,
                down_mode=down_mode,
                proofs=proofs,
            )
            coalesced_report = existing
            if (
                isinstance(coalesced_report, dict)
                and isinstance(ext_report, dict)
                and (
                    coalesced_report is not getattr(runtime, "qwen4_moe_coalesced_report", None)
                    or ext_report.get("already_covered")
                )
            ):
                coalesced_report["last_extend"] = moe_grouped_verify._clone_report_snapshot(
                    ext_report
                )
        else:
            rotated_rows.race([layer.mlp for layer in moe_layers_m], target_rows, proofs)  # M1 and M2 only
            coalesced_report = moe_grouped_verify.install(
                moe_layers_m,
                rows=target_rows,
                down_mode=down_mode,
                **({"proofs": proofs} if proofs is not None else {}),
            )
            runtime.qwen4_moe_coalesced_report = coalesced_report
            bound = int(coalesced_report.get("bound") or 0)
            total = int(coalesced_report.get("layers") or len(moe_layers_m))
            partial_rows = coalesced_report.get("partial_rows_declined") or {}
            bound_rows = coalesced_report.get("bound_rows")
            partial_suffix = (
                f" bound_rows={bound_rows} skipped_rows={sorted(partial_rows.keys())}"
                if partial_rows
                else ""
            )
            if proofs is not None:
                partial_suffix += f" lut4_checks={proofs.checks} lut4_hits={proofs.hits}"
            print(
                "[mtplx] moe_grouped_verify installed: "
                f"bound={bound}/{total} "
                f"down_mode={down_mode}{partial_suffix}",
                flush=True,
            )
            _warn_refused_expert_rows("target", coalesced_report)
            staged_decl = coalesced_report.get("staged_nax_declined") or {}
            if staged_decl:
                logger.warning(
                    "[mtplx] WARNING: moe_grouped_verify declined staged NAX on "
                    "Qwen4 MoE layer(s) (staged_nax_declined=%s)",
                    staged_decl,
                )
            if bound < total:
                declined = coalesced_report.get("declined") or {}
                warn_msg = (
                    f"[mtplx] WARNING: moe_grouped_verify declined binding on "
                    f"{total - bound}/{total} Qwen4 MoE layer(s) "
                    f"(bound={bound}/{total}, down_mode={down_mode}, declined={declined})"
                )
                logger.warning(warn_msg)
                print(warn_msg, file=sys.stderr, flush=True)
    mtp_m = getattr(text_m, "mtp", None)
    mtp_layers_m = getattr(mtp_m, "layers", ()) if mtp_m is not None else ()
    mtp_moe_layers_m = tuple(
        layer
        for layer in mtp_layers_m
        if getattr(getattr(layer, "mlp", None), "switch_mlp", None) is not None
    )
    mtp_coalesced_report: dict[str, Any] | None = None
    if mtp_moe_layers_m:
        mtp_down_mode = (
            os.environ.get("MTPLX_QWEN4_MOE_COALESCED_DOWN", "auto")
            .strip()
            .lower()
            or "auto"
        )
        mtp_coalesced_report = moe_grouped_verify.install(
            mtp_moe_layers_m,
            rows=(1, 2, 3, 4, 5, 6),
            down_mode=mtp_down_mode,
            **({"proofs": proofs} if proofs is not None else {}),
        )
        runtime.qwen4_mtp_moe_coalesced_report = mtp_coalesced_report
        mtp_bound = int(mtp_coalesced_report.get("bound") or 0)
        mtp_total = int(mtp_coalesced_report.get("layers") or len(mtp_moe_layers_m))
        mtp_partial = mtp_coalesced_report.get("partial_rows_declined") or {}
        mtp_bound_rows = mtp_coalesced_report.get("bound_rows")
        mtp_partial_suffix = (
            f" bound_rows={mtp_bound_rows} skipped_rows={sorted(mtp_partial.keys())}"
            if mtp_partial
            else ""
        )
        print(
            "[mtplx] moe_grouped_verify (mtp draft) installed: "
            f"bound={mtp_bound}/{mtp_total} rows=(1..6) down_mode={mtp_down_mode}{mtp_partial_suffix}",
            flush=True,
        )
        _warn_refused_expert_rows("draft", mtp_coalesced_report)
        if mtp_bound < mtp_total:
            declined = mtp_coalesced_report.get("declined") or {}
            warn_msg = (
                f"[mtplx] WARNING: moe_grouped_verify (mtp draft) declined binding on "
                f"{mtp_total - mtp_bound}/{mtp_total} layer(s) (declined={declined})"
            )
            logger.warning(warn_msg)
            print(warn_msg, file=sys.stderr, flush=True)
    _s3_rep = getattr(runtime, "qwen4_m4_stage3_report", None)
    if (moe_layers_m or mtp_moe_layers_m) and not (
        isinstance(_s3_rep, dict) and (_s3_rep.get("moe_draft_row") or {}).get("bound")
    ):
        skip_reason = _legacy_draft_row_skip_reason(mtp_moe_layers_m, mtp_coalesced_report)
        if skip_reason is not None:
            runtime.qwen4_draft_row_report = {
                "cut": "moe_draft_row",
                "bound": False,
                "skipped": True,
                "reason": skip_reason,
            }
        else:
            from .qwen4_m4_stage3 import install_draft_row_layer

            runtime.qwen4_draft_row_report = install_draft_row_layer(text_m)
    return coalesced_report


def extend_qwen4_moe_grouped_verify(
    runtime_or_model: Any,
    rows: Any,
    *,
    down_mode: str | None = None,
    proofs=None,
    should_stop=None,
) -> dict[str, Any] | None:
    """Prove and append wider widths (up to ``MAX_ROWS=64``) on bound Qwen4 MoE layers.

    Keeps boot-time proving fast at ``M=1..16``. The idle server proves ``17..64``
    (``batching/group_rehearsal.py``), a layer at a time: ``should_stop`` is asked before
    each, and the report says ``stopped`` when a request came first.
    """

    raw_coalesced = os.environ.get("MTPLX_QWEN4_MOE_COALESCED")
    if raw_coalesced is not None and raw_coalesced.strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }:
        return None
    from .kernels import moe_grouped_verify, moe_wide

    moe_layers_m = _qwen4_moe_layers(runtime_or_model)
    if not moe_layers_m:
        return None
    asked = tuple(
        sorted(
            {
                int(r)
                for r in rows
                if moe_grouped_verify.MIN_ROWS <= int(r) <= moe_grouped_verify.MAX_ROWS
                # One wide kernel serves all its widths: a new group size has nothing to prove.
                and not all(moe_wide.serves(layer.mlp, int(r)) for layer in moe_layers_m)
            }
        )
    )
    if not asked:
        return None
    bound_layers = tuple(
        layer
        for layer in moe_layers_m
        if getattr(layer.mlp, moe_grouped_verify._ATTR, None)
    )
    if not bound_layers:
        return None
    missing = tuple(
        r
        for r in asked
        if any(not moe_grouped_verify.checked(layer.mlp, r) for layer in bound_layers)
    )
    if not missing:
        return {
            "cut": moe_grouped_verify.CUT,
            "layers": len(bound_layers),
            "asked": asked,
            "extended": 0,
            "declined": {},
            "staged_nax_declined": {},
            "already_covered": True,
        }
    eff_mode = (
        down_mode
        if down_mode is not None
        else getattr(runtime_or_model, "_mtplx_moe_grouped_down_mode", None)
    )
    eff_proofs = (
        proofs
        if proofs is not None
        else getattr(runtime_or_model, "_mtplx_moe_grouped_proofs", None)
    )
    ext_kwargs: dict[str, Any] = {"rows": missing}
    if eff_mode is not None:
        ext_kwargs["down_mode"] = eff_mode
    if eff_proofs is not None:
        ext_kwargs["proofs"] = eff_proofs
    if should_stop is not None:
        ext_kwargs["should_stop"] = should_stop
    ext_report = moe_grouped_verify.extend(bound_layers, **ext_kwargs)
    existing = getattr(runtime_or_model, "qwen4_moe_coalesced_report", None)
    if isinstance(existing, dict):
        if ext_report.get("extended"):
            common: set[int] | None = None
            common_staged: set[int] | None = None
            for layer in bound_layers:
                b_rows = set(getattr(layer.mlp, moe_grouped_verify._ATTR, None) or ())
                common = b_rows if common is None else (common & b_rows)
                s_rows = set(
                    moe_grouped_verify._existing_staged_nax_rows(
                        layer.mlp, tuple(sorted(b_rows))
                    )
                )
                common_staged = (
                    s_rows if common_staged is None else (common_staged & s_rows)
                )
            if common is not None:
                merged_rows = tuple(sorted(common))
                existing["bound_rows"] = merged_rows
                existing["rows"] = tuple(
                    sorted(set(existing.get("rows") or ()) | set(merged_rows))
                )
            if common_staged is not None:
                existing["staged_nax_rows"] = tuple(sorted(common_staged))
        if ext_report.get("declined"):
            pdecl = existing.setdefault("partial_rows_declined", {})
            for k_why, cnt in (ext_report.get("declined") or {}).items():
                pdecl[k_why] = pdecl.get(k_why, 0) + cnt
        if ext_report.get("staged_nax_declined"):
            sdecl = existing.setdefault("staged_nax_declined", {})
            for k_why, cnt in (ext_report.get("staged_nax_declined") or {}).items():
                sdecl[k_why] = sdecl.get(k_why, 0) + cnt
            logger.warning(
                "[mtplx] WARNING: moe_grouped_verify extend declined staged NAX on "
                "Qwen4 MoE layer(s) (asked=%s, staged_nax_declined=%s)",
                missing,
                ext_report["staged_nax_declined"],
            )
        existing["last_extend"] = moe_grouped_verify._clone_report_snapshot(ext_report)
    return ext_report


def _legacy_draft_row_skip_reason(
    mtp_moe_layers: tuple[Any, ...],
    mtp_coalesced_report: dict[str, Any] | None,
) -> str | None:
    """Return a skip reason when legacy 4-bit-only ``moe_draft_row`` is unneeded.

    ``moe_draft_row`` is a legacy 4-bit 1-row MTP cut. Skip it (avoiding noisy
    fallback warnings) when ``moe_grouped_verify (mtp draft)`` already bound
    every MTP MoE layer for row 1, or when any MTP MoE layer uses non-4-bit
    routed weights (for example 8-bit Optimized-Quality packs).
    """

    if not mtp_moe_layers:
        return None
    if isinstance(mtp_coalesced_report, dict):
        mtp_bound = int(mtp_coalesced_report.get("bound") or 0)
        mtp_total = int(mtp_coalesced_report.get("layers") or len(mtp_moe_layers))
        if mtp_total > 0 and mtp_bound >= mtp_total:
            row1_covered = True
            for layer in mtp_moe_layers:
                bound_rows = getattr(
                    getattr(layer, "mlp", None), "_mtplx_moe_grouped_verify", None
                )
                if bound_rows is not None and 1 not in bound_rows:
                    row1_covered = False
                    break
            if row1_covered:
                return "covered by moe_grouped_verify (mtp draft)"
    for layer in mtp_moe_layers:
        mlp = getattr(layer, "mlp", None)
        packing = getattr(mlp, "_mtplx_moe_grouped_packing", None)
        if packing is not None:
            routed_bits = getattr(packing, "routed_bits", None)
            down_bits = getattr(packing, "eff_routed_down_bits", None)
            if (isinstance(routed_bits, int) and routed_bits != 4) or (
                isinstance(down_bits, int) and down_bits != 4
            ):
                return f"non-4-bit MTP draft layer ({routed_bits}/{down_bits}-bit)"
        switch_mlp = getattr(mlp, "switch_mlp", None)
        for proj in (
            switch_mlp,
            getattr(switch_mlp, "gate_proj", None),
            getattr(switch_mlp, "up_proj", None),
            getattr(switch_mlp, "down_proj", None),
        ):
            bits = getattr(proj, "bits", None)
            if isinstance(bits, int) and not isinstance(bits, bool) and bits != 4:
                return f"non-4-bit MTP draft layer ({bits}-bit)"
    return None


def _preflight_laguna_system_memory(config: dict[str, Any]) -> None:
    if not _is_laguna_s_2_1_mlx_4bit_config(config):
        return
    from .models.laguna_config import LAGUNA_S_2_1_MIN_RESIDENT_BYTES

    system_reserve = 16 * 1024**3
    total = _detect_total_system_memory_bytes()
    if total is None or total >= LAGUNA_S_2_1_MIN_RESIDENT_BYTES + system_reserve:
        return
    required = LAGUNA_S_2_1_MIN_RESIDENT_BYTES + system_reserve
    raise RuntimeError(
        "Laguna-S-2.1 requires at least "
        f"{required / 1024**3:.1f} GiB unified memory "
        "for weights, runtime headroom, and the system reserve"
    )


#: Per function: (the keyword names it takes, whether it takes ``**kwargs``).
_KEYWORDS: "weakref.WeakKeyDictionary[Any, tuple[frozenset[str], bool]]" = weakref.WeakKeyDictionary()


def _keywords(fn: Any) -> tuple[frozenset[str], bool]:
    """The parameter names ``fn`` takes and whether it takes ``**kwargs``.

    Read once per function. The draft entry points ask before every draft
    step and every history append, and building a signature each time was 5
    microseconds of host time per call (the answer cannot change: a function
    replaced by another one is another key).
    """

    key = getattr(fn, "__func__", fn)
    try:
        return _KEYWORDS[key]
    except (KeyError, TypeError):
        pass
    try:
        params = py_inspect.signature(fn).parameters
    except Exception:
        params = {}
    view = (
        frozenset(params),
        any(param.kind == py_inspect.Parameter.VAR_KEYWORD for param in params.values()),
    )
    try:
        _KEYWORDS[key] = view
    except TypeError:
        pass  # not weakly referenceable: asked again at the next call
    return view


@dataclass
class MTPLXRuntime:
    model: Any
    tokenizer: Any
    model_path: Path
    mtp_enabled: bool
    contract: MTPContract
    backend_id: str | None = field(default=None, kw_only=True)
    config: dict[str, Any] | None = field(default=None, kw_only=True)
    dense_verify_default: bool = field(default=False, kw_only=True)
    compiled_verify_default: bool = field(default=False, kw_only=True)
    dense_round_default: bool = field(default=False, kw_only=True)
    kernel_proofs: Any = field(default=None, kw_only=True, repr=False)
    routed_moe_lane: bool = field(default=False, kw_only=True)
    sampled_draft_chain_default: bool = field(default=False, kw_only=True)
    draft_vocabulary: str | None = field(default=None, kw_only=True)
    mtp_adapter_path: Path | None = None
    mtp_adapter_metadata: dict[str, Any] | None = None
    mtp_adapter_merge_report: dict[str, Any] | None = None
    deepseek_v4_o_lora_report: dict[str, Any] | None = None
    deepseek_v4_attn_proj_wide_m3_report: dict[str, Any] | None = None
    deepseek_v4_attention_island_report: dict[str, Any] | None = None
    a3b_compiled_target_prefix_factory: A3BCompiledTargetPrefixFactory | None = None
    a3b_whole_moe_installed: bool = False
    qwen4_relaxed_draft_ties: bool = False
    qwen_row_owned_router_report: dict[str, Any] = field(default_factory=dict)
    decensor_plan: Any = field(default=None, kw_only=True, repr=False)
    _a3b_whole_moe_request_preflights: dict[str, dict[str, Any]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    _a3b_whole_moe_request_geometry_keys: dict[
        tuple[int, str, str], str
    ] = field(default_factory=dict, init=False, repr=False)
    diagnostic_counters: dict[str, int] = field(default_factory=dict)
    _forward_ar_supports_emit_logits: bool | None = field(default=None, init=False, repr=False)
    _forward_ar_supports_logits_keep: bool | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        # The field's None would hide the backend a runtime class names, as InklingRuntime does.
        self.backend_id = self.backend_id or type(self).backend_id
        if self.backend_id == "nemochonk":
            self.compiled_verify_default = True

    def _count(self, key: str, amount: int = 1) -> None:
        self.diagnostic_counters[key] = int(self.diagnostic_counters.get(key, 0)) + int(amount)

    @staticmethod
    def _sequence_len(input_ids: Any) -> int:
        shape = getattr(input_ids, "shape", ())
        if len(shape) >= 2:
            return int(shape[1])
        if shape:
            return int(shape[0])
        return 1

    def _forward_ar_capabilities(self) -> tuple[bool, bool]:
        if (
            self._forward_ar_supports_emit_logits is None
            or self._forward_ar_supports_logits_keep is None
        ):
            try:
                params = py_inspect.signature(self.model.__call__).parameters
            except Exception:
                params = {}
            accepts_kwargs = any(
                param.kind == py_inspect.Parameter.VAR_KEYWORD
                for param in params.values()
            )
            patched_kwargs = bool(self.mtp_enabled and accepts_kwargs)
            self._forward_ar_supports_emit_logits = (
                "emit_logits" in params or patched_kwargs
            )
            self._forward_ar_supports_logits_keep = (
                "logits_keep" in params or patched_kwargs
            )
        return (
            bool(self._forward_ar_supports_emit_logits),
            bool(self._forward_ar_supports_logits_keep),
        )

    def embed_tokens(self, input_ids):
        """Embed token ids with the text model's embedding table."""

        text_model = getattr(self.model, "language_model", self.model)
        return text_model.model.embed_tokens(input_ids)

    @counted_forward
    def forward_ar(
        self,
        input_ids,
        cache=None,
        return_hidden: bool = False,
        hidden_variant: str | None = None,
        emit_logits: bool = True,
        logits_keep: int | None = None,
        input_embeddings=None,
    ):
        self._count("forward_ar_hidden_calls" if return_hidden else "forward_ar_plain_calls")
        if not self.mtp_enabled and return_hidden:
            raise RuntimeError("return_hidden requires an MTP-patched runtime")
        if input_embeddings is not None and not self.mtp_enabled:
            call_params, _ = _keywords(self.model.__call__)
            if "input_embeddings" not in call_params:
                raise RuntimeError("vision splice requires the MTP-patched runtime")
        kwargs = {}
        if hidden_variant is not None:
            kwargs["hidden_variant"] = hidden_variant
        if input_embeddings is not None:
            # Vision splice path: the patched text model takes the rows
            # directly; ids still travel for mask construction.
            kwargs["input_embeddings"] = input_embeddings
        supports_emit_logits, supports_logits_keep = self._forward_ar_capabilities()
        if supports_emit_logits:
            kwargs["emit_logits"] = bool(emit_logits)
        elif not emit_logits:
            self._count("forward_ar_emit_logits_unsupported")
        if logits_keep is not None and supports_logits_keep:
            kwargs["logits_keep"] = int(logits_keep)
        elif logits_keep is not None:
            self._count("forward_ar_logits_keep_unsupported")
        sequence_len = self._sequence_len(input_ids)
        if bool(emit_logits) or not supports_emit_logits:
            if logits_keep is not None and supports_logits_keep:
                emitted = min(sequence_len, max(1, int(logits_keep)))
            else:
                emitted = sequence_len
            self._count("logits_tokens_emitted", emitted)
            if emitted == 1:
                self._count("final_logits_tokens_emitted", 1)
            else:
                self._count("full_logits_tokens_emitted", emitted)
        # kwargs == {"emit_logits": True} is semantically the plain call —
        # MTP-patched wrappers advertise emit_logits via **kwargs, so on MTP
        # runtimes the bare-kwargs case never occurs and the compiled hook
        # must accept the default-emit form too.
        plain_call = not kwargs or (
            set(kwargs) == {"emit_logits"} and kwargs["emit_logits"] is True
        )
        if not return_hidden and hidden_variant is None and plain_call:
            # Decode-only (seq_len == 1). Prefill is multi-token over an
            # unprimed cache: seeding the compiled graph from its None KV
            # leaves throws, and its shape differs from a single-token decode
            # step, forcing a retrace. Prefill stays eager.
            compiled = (
                self._compiled_ar_forward(cache) if sequence_len == 1 else None
            )
            if compiled is not None:
                # Engagement proof: arm A (flag off) must report 0 here,
                # arm B (on) > 0 — the A/B credits nothing without it.
                self._count("compiled_forward_calls")
                return compiled(input_ids, cache)
            if not kwargs:
                with _prefill_profile_scope(self, sequence_len, cache):
                    return self.model(input_ids, cache=cache)
        # A nullcontext unless MTPLX_PREFILL_PROFILE names a folder
        # (mtplx.prefill_profile): then one wide and one narrow prefill
        # forward per process are profiled module by module.
        with _prefill_profile_scope(self, sequence_len, cache):
            return self.model(
                input_ids,
                cache=cache,
                return_hidden=return_hidden,
                **kwargs,
            )

    def _compiled_ar_forward(self, cache):
        """Compiled target forward (MTPLX_COMPILE_AR_FORWARD).

        Kills the per-token Python graph rebuild by tracing the full trunk
        forward once (CompiledARForward, KV state threaded). Applies to
        fully-resident loads with a standard per-layer KV cache; a host-sync
        buried in the model forward surfaces as an error on the first traced
        call rather than silently degrading. Rebuilds per cache identity so a
        new generation gets fresh threaded state. Returns None (the eager
        path) otherwise.
        """
        from .compiled_forward import CompiledARForward, compile_forward_enabled

        if not compile_forward_enabled() or not cache:
            return None
        from .dense_mrope import dense_mrope_state

        if dense_mrope_state() is not None:
            # An image request roped at grid positions: the compiled trunk
            # carries a tensor offset and cannot slice the position table,
            # so this request stays on the eager forward.
            return None
        # An unprimed cache (empty context / first token) has None KV leaves
        # that would crash the compiled graph. Only compile once the cache
        # holds real keys, and only for the plain growable KVCache shape the
        # fixed-buffer conversion understands.
        first = cache[0]
        if getattr(first, "keys", None) is None:
            return None
        if any(
            not hasattr(entry, "keys")
            or not hasattr(entry, "values")
            or not hasattr(entry, "offset")
            for entry in cache
        ):
            return None
        cache_key = id(first)
        if (
            getattr(self, "_compiled_ar", None) is None
            or getattr(self, "_compiled_ar_key", None) != cache_key
        ):
            import os as _os

            reserve = int(_os.environ.get("MTPLX_COMPILE_AR_RESERVE_TOKENS", "4096"))
            self._compiled_ar = CompiledARForward(self.model, reserve_tokens=reserve)
            self._compiled_ar_key = cache_key
        return self._compiled_ar

    @counted_forward
    def forward_ar_capture(
        self,
        input_ids,
        cache=None,
        return_hidden: bool = False,
        hidden_variant: str | None = None,
        capture_backend: str | None = None,
    ):
        text_model = getattr(self.model, "language_model", self.model)
        inner = getattr(text_model, "model", None)
        call_params, _ = _keywords(self.model.__call__)
        if "capture_rollback" in call_params:
            # Families with self-contained O(1) recurrent rollback buffers
            # (e.g. Mistral 5 Nano GDP + DSA) capture rollback state directly
            # on their cache entries and unwind via entry.trim(n).
            self._count("forward_ar_capture_native_rollback_calls")
            if return_hidden:
                logits, hidden = self.model(
                    input_ids,
                    cache=cache,
                    return_hidden=True,
                    capture_rollback=True,
                )
                return logits, hidden, {}
            logits = self.model(
                input_ids,
                cache=cache,
                capture_rollback=True,
            )
            return logits, {}
        if not (hasattr(inner, "fa_idx") and hasattr(inner, "ssm_idx")):
            # Uniform full-attention model (e.g. hy_v3): every layer is plain
            # causal attention, so there is no GDN/recurrent state to capture
            # and forward_with_gdn_capture's hybrid layout (fa_idx/ssm_idx,
            # layer.is_linear) does not exist. The verify forward is just the
            # plain AR forward; commit_captured_prefix with empty captures
            # commits by trimming the standard (trimmable) KV caches, which is
            # the correct prefix commit for pure-attention layers.
            self._count("forward_ar_capture_plain_attention_calls")
            if return_hidden:
                logits, hidden = self.forward_ar(
                    input_ids,
                    cache=cache,
                    return_hidden=True,
                    hidden_variant=hidden_variant,
                )
                return logits, hidden, {}
            logits = self.forward_ar(input_ids, cache=cache)
            return logits, {}

        from .gdn_capture import forward_with_gdn_capture

        return forward_with_gdn_capture(
            self.model,
            input_ids,
            cache=cache,
            return_hidden=return_hidden,
            hidden_variant=hidden_variant,
            capture_backend=capture_backend,
        )

    def _forward_ar_capture_a3b_postconv(
        self,
        input_ids,
        *,
        cache,
        hidden_variant: str | None,
        postconv_implementations: tuple[Callable[..., Any], ...],
    ):
        from .gdn_capture import forward_with_a3b_gdn_postconv_capture

        return forward_with_a3b_gdn_postconv_capture(
            self.model,
            input_ids,
            cache=cache,
            hidden_variant=hidden_variant,
            postconv_implementations=postconv_implementations,
        )

    @counted_forward
    def draft_mtp(
        self,
        hidden_states,
        next_token_ids,
        mtp_cache=None,
        concat_order: str | None = None,
        return_hidden: bool = False,
        mtp_hidden_variant: str | None = None,
        mtp_depth: int | None = None,
        position_offset: int | None = None,
        joined_inputs=None,
    ):
        if not self.mtp_enabled:
            raise RuntimeError("MTP is not enabled for this runtime")
        self._count("draft_mtp_calls")
        resolved_hidden_variant = (
            self.contract.hidden_variant
            if mtp_hidden_variant in {None, "auto", "contract"}
            else str(mtp_hidden_variant)
        )
        resolved_concat_order = (
            self.contract.concat_order if concat_order in {None, "auto", "contract"} else concat_order
        )
        with mtp_adapter_depth(self.model, mtp_depth):
            kwargs = {
                "mtp_cache": mtp_cache,
                "concat_order": resolved_concat_order,
                "return_hidden": return_hidden,
                "mtp_hidden_variant": resolved_hidden_variant,
                "position_offset": position_offset,
            }
            params, accepts_kwargs = _keywords(self.model.mtp_forward)
            if joined_inputs is not None and (accepts_kwargs or "joined_inputs" in params):
                kwargs["joined_inputs"] = joined_inputs
            if "mtp_depth" in params:
                kwargs["mtp_depth"] = mtp_depth
            recording = draft_replay.recording()
            offset = draft_replay.cache_length(mtp_cache) if recording else 0
            exact = getattr(self, "_mtplx_exact_draft", None)
            step = None if exact is None else exact.run(self, hidden_states, next_token_ids, mtp_cache,
                                                         resolved_concat_order, resolved_hidden_variant, position_offset)
            if step is None:
                result = self.model.mtp_forward(hidden_states, next_token_ids, **kwargs)
            else:
                result = step if return_hidden else step[0]
        if recording:
            draft_replay.record(
                hidden_states, next_token_ids, offset=offset, position=position_offset, depth=mtp_depth
            )
        return result

    @counted_forward
    def update_mtp_cache(
        self,
        hidden_states,
        next_token_ids,
        mtp_cache=None,
        concat_order: str | None = None,
        mtp_hidden_variant: str | None = None,
        position_offset: int | None = None,
        input_embeddings=None,
        joined_inputs=None,
    ):
        if not self.mtp_enabled:
            raise RuntimeError("MTP is not enabled for this runtime")
        self._count("update_mtp_cache_calls")
        resolved_hidden_variant = (
            self.contract.hidden_variant
            if mtp_hidden_variant in {None, "auto", "contract"}
            else str(mtp_hidden_variant)
        )
        resolved_concat_order = (
            self.contract.concat_order if concat_order in {None, "auto", "contract"} else concat_order
        )
        update = getattr(self.model, "mtp_update_cache", None)
        if update is not None:
            params, accepts_kwargs = _keywords(update)
            candidates = {
                "mtp_cache": mtp_cache,
                "concat_order": resolved_concat_order,
                "mtp_hidden_variant": resolved_hidden_variant,
                "position_offset": position_offset,
                "input_embeddings": input_embeddings,
            }
            if joined_inputs is not None:
                candidates["joined_inputs"] = joined_inputs
            kwargs = {
                key: value
                for key, value in candidates.items()
                if accepts_kwargs or key in params
            }
            if input_embeddings is not None and "input_embeddings" not in kwargs:
                # Silently dropping the spliced vision rows would rebuild the
                # exact draft-history corruption this parameter fixes (#103).
                raise RuntimeError(
                    "this MTP backend does not accept input_embeddings; "
                    "vision history append is unsupported for it"
                )
            if "mtp_depth" in params:
                kwargs["mtp_depth"] = None
            return update(hidden_states, next_token_ids, **kwargs)
        if input_embeddings is not None:
            raise RuntimeError(
                "mtp_forward fallback does not accept input_embeddings; "
                "vision history append is unsupported for it"
            )
        _logits, hidden = self.model.mtp_forward(
            hidden_states,
            next_token_ids,
            mtp_cache=mtp_cache,
            concat_order=resolved_concat_order,
            return_hidden=True,
            mtp_hidden_variant=resolved_hidden_variant,
            position_offset=position_offset,
        )
        return hidden

    def make_cache(self):
        inner = getattr(self.model, "language_model", self.model)
        if hasattr(inner, "make_cache"):
            cache = inner.make_cache()
        else:
            # Plain mlx-lm models (the generic AR fallback lane) declare no
            # custom cache; mlx-lm's own factory builds their default
            # KVCache list, exactly as mlx_lm.generate would.
            from mlx_lm.models.cache import make_prompt_cache

            cache = make_prompt_cache(inner)
        from .cache_state import (
            configure_owned_recurrent_state_cache,
            configure_tail_owned_attention_kv_cache,
        )

        configure_owned_recurrent_state_cache(cache)
        configure_tail_owned_attention_kv_cache(cache)
        return cache

    def repage_target_prefill_cache(self, cache: Any) -> bool:
        """Install the runtime's decode cache layout after contiguous prefill."""

        from .cache_state import configure_tail_owned_attention_kv_cache

        configure_tail_owned_attention_kv_cache(cache)
        return True

    def make_mtp_cache(self):
        if not self.mtp_enabled:
            raise RuntimeError("MTP is not enabled for this runtime")
        self._count("make_mtp_cache_calls")
        cache = self.model.make_mtp_cache()
        from .cache_state import configure_mtp_attention_kv_cache

        configure_mtp_attention_kv_cache(cache)
        return cache


class LagunaARRuntime(MTPLXRuntime):
    """Target-only runtime that preserves Laguna's native cache ownership."""

    def forward_ar(
        self,
        input_ids,
        cache=None,
        return_hidden: bool = False,
        hidden_variant: str | None = None,
        emit_logits: bool = True,
        logits_keep: int | None = None,
        input_embeddings=None,
    ):
        del return_hidden, hidden_variant
        return self.model(
            input_ids,
            cache=cache,
            input_embeddings=input_embeddings,
            emit_logits=emit_logits,
            logits_keep=logits_keep,
        )

    def make_cache(self):
        inner = getattr(self.model, "language_model", self.model)
        return inner.make_cache()

    def repage_target_prefill_cache(self, cache: Any) -> bool:
        del cache
        return False


# HF class name (as declared in config ``architectures``) -> mlx-lm module
# implementing it. The table lives in backends.registry (single source of
# truth shared with the compatibility verdicts); extend it only with
# verified schema-compatible pairs — an architecture absent there keeps the
# fail-loud unknown-model_type behavior.
_ARCHITECTURE_DECLARED_MODULES = ARCHITECTURE_DECLARED_MODULES


def _install_architectures_declared_module_alias(config: dict[str, Any]) -> bool:
    """Alias ``mlx_lm.models.<model_type>`` to the module implementing the
    checkpoint's declared ``architectures`` class, when mlx-lm has no module
    for the model_type itself.

    ``mlx_lm.utils.load`` resolves the model class from ``model_type`` alone,
    so a schema-compatible checkpoint under a fresh model_type string (the
    Qwen3.6 -> "qwen3_5" precedent, expected again for Qwen3.8) would
    hard-fail even though the checkpoint itself names the implementing class.
    This honors that declaration — transformers' own class resolution works
    the same way — and logs loudly so an alias load is never silent.
    Returns True when an alias was installed.
    """
    import importlib
    import importlib.util

    tcfg = text_config(config)
    model_type = str(config.get("model_type") or tcfg.get("model_type") or "").strip()
    if not model_type:
        return False
    alias_name = f"mlx_lm.models.{model_type}"
    if alias_name in sys.modules:
        return False
    try:
        if importlib.util.find_spec(alias_name) is not None:
            return False  # mlx-lm knows this model_type natively
    except (ImportError, ValueError):
        return False
    architectures: list[str] = []
    for source in (config, tcfg):
        raw = source.get("architectures")
        if isinstance(raw, list):
            architectures.extend(str(item) for item in raw)
    for arch in architectures:
        target = _ARCHITECTURE_DECLARED_MODULES.get(arch)
        if target is None:
            continue
        try:
            module = importlib.import_module(f"mlx_lm.models.{target}")
        except ImportError:
            continue
        sys.modules[alias_name] = module
        logger.warning(
            "[model-alias] model_type %r has no mlx-lm module; loading via the "
            "checkpoint's declared architecture %s (mlx_lm.models.%s)",
            model_type,
            arch,
            target,
        )
        return True
    # Neither its model_type nor its architectures name a class of ours. Its
    # contents can: a hybrid trunk whose every key the module reads.
    signed = _signature.renamed_plain_trunk(config)
    if signed is not None:
        try:
            module = importlib.import_module(f"mlx_lm.models.{signed}")
        except ImportError:
            return False
        sys.modules[alias_name] = module
        logger.warning(
            "[model-signature] model_type %r is not one this build knows; its "
            "config has the blocks of mlx_lm.models.%s and every key in it is "
            "read, so it loads through that module",
            model_type,
            signed,
        )
        return True
    return False


DERIVED_DENSE_KV_BYTES_ENV = "MTPLX_DENSE_KV_BYTES_PER_TOKEN_DERIVED"


def _export_derived_model_geometry(config: dict[str, Any] | None) -> int | None:
    """Publish the served model's dense KV bytes per token, from config.json.

    ``generation._dense_decode_max_context`` has no runtime handle (env is
    the plumbing in that module), and before this export nothing told it
    the model's geometry: Flash-Next's dense-decode ceiling was budgeted
    with the 27B's 65,536 bytes per token against a true 24,576. The value
    is DERIVED (never typed) and the operator's own
    MTPLX_DENSE_KV_BYTES_PER_TOKEN still wins. A config that does not
    describe its attention clears the key, so a second load in one process
    never inherits the previous model's geometry.
    """

    import os as _os

    from .memory_plan import dense_kv_bytes_per_token_from_config

    derived = dense_kv_bytes_per_token_from_config(config)
    if derived and derived > 0:
        _os.environ[DERIVED_DENSE_KV_BYTES_ENV] = str(int(derived))
        return int(derived)
    _os.environ.pop(DERIVED_DENSE_KV_BYTES_ENV, None)
    return None



def load(
    model_path: Path | str,
    *,
    mtp: bool = True,
    contract: MTPContract | None = None,
    mtp_adapter: Path | str | None = None,
    merge_mtp_adapter: bool = False,
    gemma4_draft_block_size: int | None = None,
    gemma4_target_distribution_mode: str | None = None,
    proj_quant: str | None = None,
    proj_requant: str | None = None,
    defer_draft_lm_head: bool = False,
    ple_pin_decision: PlePinDecision | None = None,
    decensor: str | None = None,
    decensor_dir: str | None = None,
    decensor_repo: str | None = None,
    decensor_strength: float = 1.0,
    decensor_mode: str = "project",
    decensor_layer_range: tuple[int, int] | None = None,
    offline: bool = False,
) -> MTPLXRuntime:
    """Load an MLX model and optionally inject native MTP support.

    ``proj_quant`` / ``proj_requant`` (or the ``MTPLX_PROJ_QUANT`` /
    ``MTPLX_PROJ_REQUANT`` environment variables) quantize the trunk
    ``*_proj`` Linears at load time — see :mod:`mtplx.proj_quant`. Applied
    to the trunk only, before MTP injection, so a draft head's precision is
    never reduced. The loader also prepares a routed pack's recommended
    compact output head. Launchers that install their own spec can defer
    that step to their existing startup stage.
    """
    # Whoever loads the model runs it from here on, in a one-shot command as in the server.
    if name := thread_class.chosen():
        thread_class.give_this_thread(name)
    path = Path(model_path)
    # Before anything can take a slower path because a kernel module does not import.
    if problem := broken_install():
        raise ModelCompatibilityError(problem)
    resolved_ple_decision = _apply_preload_ple_pin_policy(
        path,
        ple_pin_decision=ple_pin_decision,
    )
    if ple_pin_decision is None:
        _apply_small_mac_ple_pin_default()
    _apply_small_mac_ple_nocache_default()
    # The native executor (mtplx/engine) learns each Metal kernel at the
    # moment MLX compiles it, so its module has to be in the process before
    # the first kernel of this load is built. Never raises; with
    # MTPLX_NATIVE_ENGINE=0 nothing is loaded.
    from . import kernel_prebuild
    from .engine.site import load_early as _load_native_engine_early

    kernel_prebuild.begin(path)
    _load_native_engine_early()
    # M1 and M2 only: a check of several rows reads the weights once, not once per row.
    from .kernels.one_read_rows import install as _install_one_read_rows
    from .kernels.prompt_rows import install as _install_prompt_rows

    _install_one_read_rows()
    _install_prompt_rows()  # and a prompt's packed products run in tiles that never wait
    # Before any model can run a forward: mlx-lm's switch layers get the
    # sorted-rows guard and the row-map SwiGLU route
    # (mtplx.moe_sorted_gather; each a no-op where it cannot apply).
    from .moe_sorted_gather import install_switch_glu_rows, install_switch_linear_guard

    install_switch_linear_guard()
    install_switch_glu_rows()
    engine_blocker = engine_version_blocker(_load_runtime_metadata(path))
    if engine_blocker:
        raise ModelCompatibilityError(engine_blocker)
    from .gemma4_pair import resolve_gemma4_pair_paths

    gemma4_pair = resolve_gemma4_pair_paths(path)
    if gemma4_pair is not None:
        if mtp:
            from .backends.gemma4_assistant import (
                DEFAULT_DRAFT_BLOCK_SIZE,
                Gemma4AssistantRuntimeConfig,
                load_gemma4_assistant_pair,
            )

            metadata = gemma4_pair["metadata"]
            benchmark = (
                metadata.get("benchmark") if isinstance(metadata, dict) else {}
            )
            draft_block_size = DEFAULT_DRAFT_BLOCK_SIZE
            if isinstance(benchmark, dict):
                try:
                    draft_block_size = int(
                        benchmark.get("best_block_size") or draft_block_size
                    )
                except (TypeError, ValueError):
                    draft_block_size = DEFAULT_DRAFT_BLOCK_SIZE
            if gemma4_draft_block_size is not None:
                draft_block_size = int(gemma4_draft_block_size)
            runtime = load_gemma4_assistant_pair(
                Gemma4AssistantRuntimeConfig.from_paths(
                    target_model_path=gemma4_pair["target_model"],
                    assistant_model_path=gemma4_pair["assistant_model"],
                    draft_block_size=draft_block_size,
                    target_distribution_mode=gemma4_target_distribution_mode,
                )
            )
            runtime.model_path = path
            runtime.path = path
            runtime.bundle_path = path
            return runtime
        path = Path(gemma4_pair["target_model"])
    config = load_config(path)
    _export_derived_model_geometry(config)
    from .decensor import DecensorParams, apply_decensor_to_runtime, is_offline_mode, parse_decensor_spec

    raw_decensor_spec = os.environ.get("MTPLX_DECENSOR") if decensor is None else decensor
    norm_decensor_spec = parse_decensor_spec(raw_decensor_spec)
    decensor_params = (
        DecensorParams(
            spec=norm_decensor_spec,
            cache_dir=decensor_dir or os.environ.get("MTPLX_DECENSOR_CACHE") or None,
            hf_repo=decensor_repo or os.environ.get("MTPLX_DECENSOR_REPO") or None,
            hf_token=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None,
            strength=decensor_strength,
            mode=decensor_mode,
            layer_range=decensor_layer_range,
            offline=is_offline_mode(offline),
        )
        if norm_decensor_spec
        else None
    )
    if config.get("model_type") == "inkling2_loop":
        from .models.inkling.runtime import InklingRuntime

        if any((mtp_adapter, merge_mtp_adapter, proj_quant, proj_requant)):
            raise ValueError("Inkling uses its published target and DSpark precision")
        return InklingRuntime(
            path,
            mtp=mtp,
            contract=contract,
            decensor_params=decensor_params,
        )
    if _signature.is_nemochonk(config):
        if any((mtp_adapter, merge_mtp_adapter)):
            raise ValueError(
                "Mistral 5 Nano uses its embedded d=3 MTP head or DFlash2 drafter; "
                "external MTP adapters are not supported"
            )
        return _load_nemochonk_runtime(
            path,
            config,
            mtp=mtp,
            contract=contract,
            proj_quant=proj_quant,
            proj_requant=proj_requant,
            decensor_params=decensor_params,
        )
    from .a3b_whole_moe import validate_a3b_whole_moe_load_options

    validate_a3b_whole_moe_load_options(
        mtp_adapter=mtp_adapter,
        merge_mtp_adapter=merge_mtp_adapter,
    )
    if mtp and _is_laguna_s_2_1_mlx_4bit_config(config):
        raise ValueError(
            "Laguna-S-2.1 has no native MTP head; "
            "load it with mtp=False (CLI: --no-mtp)."
        )
    _preflight_laguna_system_memory(config)
    from .step3p5_mtp_patch import is_step3p5_mtp_config
    from .qwen3_5_mtp_patch import (
        install_qwen3_5_mtp_trunk_shim,
        is_qwen3_5_mtp_config,
    )

    # Qwen3.5-MoE MTP exports carry model_type ``qwen3_5_mtp`` (no mlx-lm module);
    # the trunk is a vanilla ``qwen3_5_moe``. Alias it so the trunk loads.
    if is_qwen3_5_mtp_config(config):
        install_qwen3_5_mtp_trunk_shim()

    # hy_v3 has no model class in any released mlx-lm; register the vendored
    # one (kept MTP head) before mlx_lm.utils.load resolves the model type.
    from .hy_v3_mtp_patch import install_hy_v3_model_shim, is_hy_v3_config

    if is_hy_v3_config(config):
        install_hy_v3_model_shim()

    # A checkpoint whose model_type has no mlx-lm module may still declare the
    # implementing class in ``architectures`` — new Qwen generations reuse the
    # qwen3_5 schema under fresh model_type strings (Qwen3.6 shipped as
    # qwen3_5; Qwen3.8-Max FP8 reuses the same classes). Honor the
    # checkpoint's own declaration instead of hard-failing the load.
    _install_architectures_declared_module_alias(config)

    if is_step3p5_mtp_config(config):
        from mlx_lm.utils import load_model

        tokenizer = _load_tokenizer_resilient(path, config)
        model, _loaded_config = load_model(path)
    else:
        _ple_scope_token = _LOAD_SCOPED_PLE_PIN_DECISION.set(resolved_ple_decision)
        try:
            model, tokenizer = _load_base_model(path, config)
        finally:
            _LOAD_SCOPED_PLE_PIN_DECISION.reset(_ple_scope_token)
    import os as _os

    proj_quant = proj_quant or _os.environ.get("MTPLX_PROJ_QUANT") or None
    proj_requant = proj_requant or _os.environ.get("MTPLX_PROJ_REQUANT") or None
    if proj_quant or proj_requant:
        from .proj_quant import quantize_projections, requantize_projections

        if proj_quant:
            touched = quantize_projections(model, proj_quant)
            logger.info(
                "[proj-quant] quantized %d trunk *_proj modules to %s",
                len(touched), proj_quant,
            )
        if proj_requant:
            touched = requantize_projections(model, proj_requant)
            logger.info(
                "[proj-quant] requantized %d trunk *_proj modules to %s",
                len(touched), proj_requant,
            )
    deepseek_v4_attn_proj_wide_m3_report = None
    if str((config or {}).get("model_type") or "").lower() == "deepseek_v4":
        from .models.deepseek_v4 import configure_deepseek_v4_moe_tail

        configure_deepseek_v4_moe_tail(model, config)
        from .deepseek_v4_attn_proj_wide_m3 import (
            deepseek_v4_attn_proj_wide_m3_enabled,
        )

        if deepseek_v4_attn_proj_wide_m3_enabled():
            from .deepseek_v4_attn_proj_wide_m3 import (
                install_deepseek_v4_attn_proj_wide_m3,
            )

            deepseek_v4_attn_proj_wide_m3_report = (
                install_deepseek_v4_attn_proj_wide_m3(model, config)
            )
            logger.info(
                "[deepseek-v4-attn-proj-wide-m3] %s",
                deepseek_v4_attn_proj_wide_m3_report,
            )
    runtime_metadata = _load_runtime_metadata(path)
    from .backends.fences import DRAFT_VOCABULARY
    from .kernels import launch_cuts
    from .kernels.first_use import ProofCache, moe_geometry

    geometry = moe_geometry(config)
    routed_moe_lane = geometry is not None and launch_cuts.on_gpu()
    proofs = None
    if routed_moe_lane:
        # In-memory weight edits have no immutable pack identity.
        proofs = ProofCache(None, None) if proj_quant or proj_requant or mtp_adapter else ProofCache.for_pack(path)
    dense_trunk = compact_dense_draft = False
    dense_refusal = None
    contract = (
        (contract or MTPContract())
        .with_runtime_metadata(runtime_metadata, preserve_explicit=True)
        .with_config_defaults(config)
    )
    mtp_enabled = False
    if mtp:
        from .deepseek_mtp_patch import inject_deepseek_mtp_support, is_deepseek_mtp_config
        from .glm_mtp_patch import inject_glm_mtp_support, is_glm_mtp_config
        from .mimo_mtp_patch import inject_mimo_mtp_support, is_mimo_mtp_config
        from .nemotron_h_mtp_patch import inject_nemotron_h_mtp_support, is_nemotron_h_mtp_config
        from .step3p5_mtp_patch import inject_step3p5_mtp_support
        from .hy_v3_mtp_patch import inject_hy_v3_mtp_support, is_hy_v3_mtp_config
        from .models.deepseek_v4 import (
            inject_deepseek_v4_mtp_support,
            is_deepseek_v4_mtp_config,
        )
        from .models.qwen4_exp import (
            inject_qwen4_exp_mtp_support,
            is_qwen4_exp_mtp_config,
        )
        from .qwen3_5_mtp_patch import inject_qwen3_5_mtp_support

        if is_deepseek_v4_mtp_config(config):
            # Native draft head: the block binds through the ordinary load path
            # and the model already carries the runtime surface, so this only
            # publishes it. Placed ahead of is_deepseek_mtp_config defensively --
            # that predicate keys on model_type in {deepseek_v3, deepseek_v32,
            # glm_moe_dsa}, so it cannot match a deepseek_v4 config today, but it
            # is the arm that would build a V3 head if the sets ever overlap.
            mtp_enabled = inject_deepseek_v4_mtp_support(model, path, config, contract)
        elif is_nemotron_h_mtp_config(config):
            mtp_enabled = inject_nemotron_h_mtp_support(model, path, config, contract)
        elif is_mimo_mtp_config(config):
            mtp_enabled = inject_mimo_mtp_support(model, path, config, contract)
        elif is_glm_mtp_config(config):
            mtp_enabled = inject_glm_mtp_support(model, path, config, contract)
        elif is_step3p5_mtp_config(config):
            mtp_enabled = inject_step3p5_mtp_support(model, path, config, contract)
        elif is_hy_v3_mtp_config(config):
            mtp_enabled = inject_hy_v3_mtp_support(model, path, config, contract)
        elif is_qwen4_exp_mtp_config(config):
            # Flash-Next native draft head: attach_mtp builds it from the
            # pack's self-describing mtp.safetensors sidecar and publishes
            # the runtime surface on language_model.
            mtp_enabled = inject_qwen4_exp_mtp_support(model, path, config, contract)
        elif is_qwen3_5_mtp_config(config):
            mtp_enabled = inject_qwen3_5_mtp_support(model, path, config, contract)
        elif is_deepseek_mtp_config(config):
            mtp_enabled = inject_deepseek_mtp_support(model, path, config, contract)
        else:
            mtp_enabled = inject_mtp_support(model, path, config, contract)
        if mtp_enabled:
            if not validate_mtp_support(model):
                raise RuntimeError(f"MTP injection failed for {path}")
        elif mtp_weights_present_on_disk(path, config):
            # MTP weights ship with the model but injection could not use
            # them: a genuine failure the operator should see.
            raise RuntimeError(f"MTP injection failed for {path}")
        else:
            # The config declares MTP layers but no MTP weights are present on
            # disk (e.g. a quant conversion that dropped the draft head).
            # Degrade to autoregressive rather than failing the load.
            logger.warning(
                "[MTP] %s declares MTP layer(s) but ships no MTP weights; "
                "serving autoregressive (no speculative draft head).",
                path,
            )
    compiled_target_factory = None
    whole_moe_plan = None
    selfcheck_report = None
    router_report: dict[str, Any] = {}
    # Laguna skips the qwen3-next kernel stack entirely; its own env-gated
    # fused lanes install right before runtime construction below.
    if not _is_laguna_s_2_1_mlx_4bit_config(config):
        from .attention_split import configure_split_full_attention
        from .moe_packed_projections import (
            configure_moe_packed_projections,
            moe_pack_gate_up_enabled,
        )
        from .native_mlp import configure_native_mlp

        thresholds = None
        attention_budget = None
        if routed_moe_lane:
            from .kernels.sdpa_gqa_packed import model_thresholds

            thresholds, attention_budget = model_thresholds(model, path, config, geometry, proofs)
            configure_split_full_attention(model, portable_thresholds=thresholds, count_verify=True,
                                           packed_verify=attention_budget is not None)
        else:
            configure_split_full_attention(model)
        configure_native_mlp(model)
        from .dense_mrope import configure_dense_mrope

        # Dense Qwen3.5 / Qwen3.8 packs with a vision tower: image requests
        # rope image tokens at their (t, h, w) grid positions. Runs after MTP
        # injection so the draft head's attention is covered too. Text-only
        # packs, other families and MTPLX_DENSE_MROPE=0 are left untouched.
        dense_mrope_install = configure_dense_mrope(model, config)
        if dense_mrope_install is not None:
            # Not installed on a dense vision pack means every image request
            # falls back to sequential positions (and is counted): say so.
            (logger.info if dense_mrope_install.installed else logger.warning)(
                "[dense-mrope] %s", dense_mrope_install
            )
        from .lfm2_fast import is_lfm2_config, install_lfm2_fast

        # LFM2 (LiquidAI) dense hybrid: bit-exact decode fast-path that fuses
        # the ShortConv sliding window (see mtplx/lfm2_fast.py). Decode-only;
        # prefill and masked steps fall back to stock. Toggle: MTPLX_LFM2_FAST=0.
        if is_lfm2_config(config) and os.environ.get("MTPLX_LFM2_FAST", "1") != "0":
            lfm2_report = install_lfm2_fast(model)
            logger.info("[lfm2-fast] %s", lfm2_report)
        # Construction-time only: replaces the MoE gate/up projections with one
        # packed matmul each. Must run after MTP injection so the draft block's
        # MoE layer is packed too, and after load-coverage validation so the
        # packed parameter tree is never compared against checkpoint keys.
        if mtp_enabled and routed_moe_lane and launch_cuts.requested("compact_draft_weights"):
            from .mtp_patch import compact_dense_draft_weights

            compacted = compact_dense_draft_weights(model, geometry, proofs)
            logger.info("[draft] compact dense products: %s", compacted)
        if moe_pack_gate_up_enabled():
            pack_report = configure_moe_packed_projections(model)
            logger.info("[moe-pack] %s", pack_report)
        # Must run after MTP injection and after load-coverage validation.
        from .proj_fusion import (
            configure_fused_projections,
            fuse_projections_enabled,
        )

        if fuse_projections_enabled():
            fuse_report = configure_fused_projections(model)
            logger.info("[proj-fusion] %s", fuse_report)
        from .nax_verify import install_nax_qlinear_patch, nax_env_enabled

        if nax_env_enabled():
            nax_report = install_nax_qlinear_patch()
            logger.info("[nax-verify] %s", nax_report)
        from .kernels.gdn_recurrence_wide import serve_stock_hybrid_experts

        # Class C retains its existing tensor-unit default and explicit operator override.
        wide_recurrence_report = serve_stock_hybrid_experts(model)
        if wide_recurrence_report.get("served"):
            logger.info("[gdn-wide-recurrence] %s", wide_recurrence_report)
        from .qwen_row_owned_router import (
            install_qwen_row_owned_routers,
            prepare_qwen_row_owned_routers,
        )
        from .a3b_whole_moe import (
            install_a3b_whole_moe,
            prepare_a3b_whole_moe,
            run_a3b_whole_moe_selfcheck,
        )

        from .gdn_capture import (
            install_a3b_gdn_postconv,
            prepare_a3b_gdn_postconv,
        )
        from .a3b_compiled_target_prefix import (
            preflight_a3b_k1_target_prefix_load_graph,
            prepare_a3b_compiled_target_prefix,
        )

        whole_moe_plan = prepare_a3b_whole_moe(model, config=config)
        router_plan = prepare_qwen_row_owned_routers(model, config=config)
        postconv_plan = prepare_a3b_gdn_postconv(model, config=config)
        postconv_factory = None
        from .kernel_selfcheck import maybe_run_model_selfcheck

        selfcheck_report = (maybe_run_model_selfcheck(model, geometry=geometry, proofs=proofs, attention_budget=attention_budget)
                            if routed_moe_lane else maybe_run_model_selfcheck(model))
        if attention_budget is not None and thresholds is None and selfcheck_report is None:
            launch_cuts.model_verdict("packed_verify_attention", "tensor-unit attention selfcheck unavailable")
            configure_split_full_attention(model, portable_thresholds={}, count_verify=True, packed_verify=False)
        # The sampler's top-k read by selection proves its kernels here, once
        # a process, so no request's first sampled read carries the probe.
        from .fast_sampling import prove_selected_read

        prove_selected_read()
        if whole_moe_plan is not None and router_plan is None:
            from .a3b_whole_moe import A3BWholeMoeConfigError

            raise A3BWholeMoeConfigError(
                "whole-MoE target M2 requires the accepted row-owned router/combine route"
            )
        if router_plan is not None:
            router_report = install_qwen_row_owned_routers(router_plan, selfcheck_report)
            logger.info("[qwen-row-owned-router] %s", router_report)
        if whole_moe_plan is not None:
            selfcheck_report = run_a3b_whole_moe_selfcheck(
                whole_moe_plan,
                selfcheck_report,
            )
        if postconv_plan is not None:
            postconv_factory = install_a3b_gdn_postconv(
                postconv_plan, selfcheck_report
            )
            from .gdn_capture import gdn_postconv_stats

            logger.info("[a3b-gdn-postconv] %s", gdn_postconv_stats())
        compiled_target_factory = prepare_a3b_compiled_target_prefix(
            model,
            config=config,
            gdn_postconv_factory=postconv_factory,
        )
        # Last, so routes that take a MoE block for themselves (the row-owned
        # router, the whole-MoE fusion) keep theirs: every stock Qwen 3.5/3.6
        # MoE block left gets the one-kernel prefill tail (class A, from #558).
        from .moe_prefill_combine import install as _install_moe_prefill_combine

        combine_report = _install_moe_prefill_combine(model, proofs=proofs)
        if combine_report.get("installed"):
            logger.info("[moe-prefill-combine] %s", combine_report)
        # A trunk of routed expert blocks runs each block's decode rows in
        # four launches where this GPU proves them bit for bit (launch cut
        # expert_block); every other model is left alone.  After every lane
        # above that rewrites a block or its router, so the proof is made on
        # the block that will serve; and after the prefill combine, whose
        # block it binds: decode rows take the four launches, a prefill chunk
        # stays the combine's (installed the other way round, the combine
        # would skip every block this lane had taken).
        from .kernels import expert_block

        expert_block_report = expert_block.install(
            model, include_draft=bool(mtp_enabled and routed_moe_lane and launch_cuts.requested("draft_expert_block")),
            proofs=proofs,
        )
        if expert_block_report["layers"] or expert_block_report["declined"] or expert_block_report["fenced"]:
            logger.info("[expert-block] %s", expert_block_report)
        from .backends import signature
        from .engine.sites_qwen35 import dense_pack_refusal, serves_dense

        if signature.family(config) == signature.QWEN3_5 and serves_dense(model):
            from .backends import fences
            from .backends.geometry import Geometry

            # The loaded argument object has resolved any omitted config
            # defaults. Individual matrices still carry their own quantization.
            text = getattr(model, "language_model", model)
            geometry = Geometry.from_config(vars(text.args))
            dense_refusal = fences.DENSE_VERIFY.why_not(geometry) or dense_pack_refusal(model)
            dense_trunk = dense_refusal is None
            if dense_refusal:
                fences.count_decline(fences.DENSE_VERIFY.name, dense_refusal)
                logger.info("[dense-verify] %s", dense_refusal)
        if dense_trunk:
            proofs = ProofCache(None, None) if proj_quant or proj_requant or mtp_adapter else ProofCache.for_pack(path)
            for index in geometry.recurrent_layers:
                object.__setattr__(text.model.layers[index].linear_attn, "_mtplx_dense_commit", True)
            compact_dense_draft = (
                len(getattr(getattr(text, "mtp", None), "layers", ())) == 1
                and fences.DRAFT_VOCABULARY.admits(vocab=geometry.vocab)
            )
    adapter_path = Path(mtp_adapter) if mtp_adapter is not None else None
    adapter_metadata = None
    adapter_merge_report = None
    if adapter_path is not None:
        if not mtp_enabled:
            raise RuntimeError("MTP adapter requires mtp=True")
        adapter_metadata = install_saved_mtp_lora_adapter(model, adapter_path)
        if merge_mtp_adapter:
            adapter_merge_report = merge_installed_mtp_lora_adapters(model)
    elif merge_mtp_adapter:
        raise RuntimeError("merge_mtp_adapter requires mtp_adapter")
    if dense_trunk:
        from .kernels import dense_mlp

        # Prove the final matrices, including any attached or merged draft
        # adapter. A wrapped projection must execute its own forward.
        logger.info("[dense-mlp] %d layers bound", dense_mlp.install(model, proof_cache=proofs))
    deepseek_v4_o_lora_report = None
    deepseek_v4_attention_island_report = None
    if str(config.get("model_type") or "").lower() == "deepseek_v4":
        from .models.deepseek_v4 import (
            _o_lora_mode_from_env,
            install_deepseek_v4_o_lora_routes,
        )

        selected_o_lora_mode = _o_lora_mode_from_env()
        # The canonical mixed route hard-validates the exact DeepSeek-V4-Flash
        # topology (43 body layers, rank-1024 Q4/g64 wo_a/wo_b, one dense-BF16
        # MTP block) and refuses anything else. That strictness is correct for
        # the explicit gather_qmm opt-in, but the default "cached" mode must
        # keep loading every DSV4 MTP artifact (8-bit/bf16 user conversions,
        # other group sizes) exactly as v2.4.2 did via the per-module dense
        # route — which is bit-identical on the canonical artifact anyway
        # (test_cached_dequant_is_bit_identical).
        canonical_mixed_route = bool(
            mtp_enabled and selected_o_lora_mode == "gather_qmm"
        )
        if not mtp_enabled:
            # An artifact that declared but did not ship MTP weights already
            # degraded to AR above. It has no dense MTP module to validate or
            # route, so bind the trunk's explicit stock/cached construction.
            selected_o_lora_mode = "cached"
        deepseek_v4_o_lora_report = install_deepseek_v4_o_lora_routes(
            model,
            mode=selected_o_lora_mode,
            canonical_mixed_route=canonical_mixed_route,
        )
        logger.info("[deepseek-v4-o-lora] %s", deepseek_v4_o_lora_report)
        from .deepseek_v4_attention_island import (
            deepseek_v4_attention_island_enabled,
            install_deepseek_v4_attention_island,
        )

        if deepseek_v4_attention_island_enabled():
            deepseek_v4_attention_island_report = (
                install_deepseek_v4_attention_island(model, config)
            )
            logger.info(
                "[deepseek-v4-attention-island] %s",
                deepseek_v4_attention_island_report,
            )
    fused_report: list[dict[str, Any]] = []
    if _is_laguna_s_2_1_mlx_4bit_config(config):
        # Env-gated fused decode paths (MTPLX_LAGUNA_*): with no switches set
        # this returns an empty report and changes nothing, so default serving
        # behavior is untouched; a serving wrapper that exports the measured
        # stack gets it engaged at load.
        from .models.laguna_fused import install_from_env as _laguna_install_fused

        fused_report = _laguna_install_fused(model)
        if fused_report:
            logger.info("[laguna-fused] %s", fused_report)
    runtime_class = (
        LagunaARRuntime
        if _is_laguna_s_2_1_mlx_4bit_config(config)
        else MTPLXRuntime
    )
    vocabulary = ("builtin:qwen38-code-64k" if mtp_enabled and compact_dense_draft
                  and launch_cuts.requested("compact_draft_vocabulary") else None)
    if mtp_enabled and routed_moe_lane and launch_cuts.requested("compact_draft_vocabulary"):
        why = DRAFT_VOCABULARY.why_not(geometry)
        if why:
            launch_cuts.model_verdict("compact_draft_vocabulary", why)
        else:
            vocabulary = "builtin:qwen38-code-64k"
    runtime = runtime_class(
        model,
        tokenizer,
        path,
        mtp_enabled,
        contract,
        dense_verify_default=dense_trunk,
        kernel_proofs=proofs,
        routed_moe_lane=routed_moe_lane,
        sampled_draft_chain_default=bool(
            mtp_enabled and (routed_moe_lane or compact_dense_draft)
            and launch_cuts.requested("sampled_draft_chain")
        ),
        draft_vocabulary=vocabulary,
        mtp_adapter_path=adapter_path,
        mtp_adapter_metadata=adapter_metadata,
        mtp_adapter_merge_report=adapter_merge_report,
        deepseek_v4_o_lora_report=deepseek_v4_o_lora_report,
        deepseek_v4_attn_proj_wide_m3_report=deepseek_v4_attn_proj_wide_m3_report,
        deepseek_v4_attention_island_report=deepseek_v4_attention_island_report,
        a3b_compiled_target_prefix_factory=compiled_target_factory,
        a3b_whole_moe_installed=False,
        qwen_row_owned_router_report=router_report,
    )
    runtime.dense_verify_refusal = dense_refusal
    # Attach runtime decensoring BEFORE any native graph warmup or compilation
    # so compiled decode runs and replayed Metal graphs include the projection.
    if decensor_params is not None:
        apply_decensor_to_runtime(runtime, decensor_params, config=config, model_path=path)
    if routed_moe_lane and vocabulary and not defer_draft_lm_head:
        from .draft_lm_head import _install_draft_lm_head, draft_lm_head_spec_from_runtime_contract
        from .profiles import get_profile

        spec = None
        try:
            spec = draft_lm_head_spec_from_runtime_contract(runtime_metadata)
            if spec is None:
                requirement = get_profile((runtime_metadata or {}).get("recommended_profile")).draft_lm_head
                spec = asdict(requirement) if requirement is not None else None
        except (AttributeError, TypeError, ValueError) as exc:
            launch_cuts.model_verdict("compact_draft_vocabulary", f"unusable draft head recommendation: {exc}")
        if spec is not None:
            _install_draft_lm_head(runtime, **spec)
    from .kernels import verify_cut
    # Use the routed model's existing proof store. A modified dense trunk
    # also needs live proofs for the weights its forward will actually read.
    hybrid_proofs = proofs
    if hybrid_proofs is None and (proj_quant or proj_requant or mtp_adapter):
        hybrid_proofs = ProofCache(None, None)
    installed = verify_cut.install_hybrid(runtime, config, path, proofs=hybrid_proofs)
    if installed is not None:
        runtime.kernel_proofs = installed
    if dense_trunk and installed is not None:
        from .engine.dense_decode import qualified_default

        runtime.dense_round_default = bool(vocabulary and qualified_default(config, installed))
        runtime.dense_proof_report = {
            "checks": installed.checks, "cache_hits": installed.hits,
            "recurrent_layout_gpu_ns": installed.race_report("dense_recurrent_rows"),
            "dense_mlp_races": {cut: installed.race_report(cut) for cut in ("dense_gate_up", "dense_down_residual")},
        }
    if _signature.is_qwen4(config):
        from .backends import fences as _fences

        runtime.qwen4_lane_plan = _fences.plan(config)
        for line in runtime.qwen4_lane_plan.lines():
            logger.info(line)
        relaxed_draft_ties = (
            os.environ.get("MTPLX_QWEN4_RELAXED_DRAFT_TIES", "").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        if relaxed_draft_ties:
            if not mtp_enabled:
                raise RuntimeError("relaxed Qwen4 draft ties require native MTP")
            if adapter_path is not None:
                raise RuntimeError("relaxed Qwen4 draft ties do not accept adapters")
            runtime.qwen4_relaxed_draft_ties = True
            # Engagement receipt: the flag only swaps the cycle draft reader
            # inside generate_mtpk, so the load log is where an A/B proves
            # the relaxed-tie arm is the one serving.
            logger.info(
                "[qwen4-relaxed-draft-ties] installed: cycle draft reader will "
                "use sparse_distribution_from_mlx_logits_relaxed_ties"
            )
        compiled_mtp_prepare = (
            os.environ.get("MTPLX_QWEN4_COMPILED_MTP_PREPARE", "")
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
        )
        if compiled_mtp_prepare:
            if adapter_path is not None:
                raise RuntimeError(
                    "compiled Qwen4 MTP preparation requires the native draft head"
                )
            text_model = getattr(model, "language_model", model)
            mtp_module = getattr(text_model, "mtp", None)
            install_prepare = getattr(mtp_module, "install_compiled_prepare", None)
            if install_prepare is None:
                raise RuntimeError(
                    "compiled Qwen4 MTP preparation is unavailable on this model"
                )
            runtime.qwen4_compiled_mtp_prepare_report = install_prepare()
            logger.info(
                "[qwen4-compiled-MTP-prepare] %s",
                runtime.qwen4_compiled_mtp_prepare_report,
            )
        from .qwen4_fixed_verify import (
            install_qwen4_fixed_verify_route,
            qwen4_fixed_verify_enabled,
        )

        # The checks of this load are read back where an earlier start of the same build made them on this
        # Mac. A transformed trunk has no stable on-disk identity to remember them by.
        from .kernels.first_use import loading

        load_proofs = None if proj_quant or proj_requant or mtp_adapter else ProofCache.for_pack(path)
        if qwen4_fixed_verify_enabled():
            with loading(load_proofs):
                qwen4_verify_report = install_qwen4_fixed_verify_route(runtime)
            runtime.qwen4_fixed_verify_report = qwen4_verify_report
            logger.info("[qwen4-fixed-M4-verify] %s", qwen4_verify_report)
        from .qwen4_m4_stage3 import (
            install_qwen4_m4_stage3,
            qwen4_m4_stage3_flags,
        )

        (
            m4_stage3_enabled,
            routed_reduce_enabled,
            residual_tail_enabled,
            routed_glu_enabled,
        ) = qwen4_m4_stage3_flags()
        # Its kernels bind all of a layer's experts. Where some are on the SSD the grouped ones below serve every width.
        if m4_stage3_enabled and getattr(model, "expert_stream", None) is None:
            qwen4_m4_stage3_report = install_qwen4_m4_stage3(
                runtime,
                routed_down_reduce_enabled=routed_reduce_enabled,
                routed_down_residual_tail_enabled=residual_tail_enabled,
                routed_glu_enabled=routed_glu_enabled,
            )
            logger.info("[qwen4-M4-stage3] %s", qwen4_m4_stage3_report)
        lut4_proofs = None
        quant = config.get("quantization") or {}
        if isinstance(quant, dict) and any(
            isinstance(q, dict) and q.get("mode") == "lut4_lm" for q in quant.values()
        ):
            lut4_proofs = load_proofs
        with loading(load_proofs):
            _install_qwen4_moe_grouped_verify(runtime, proofs=lut4_proofs)
        if load_proofs is not None:
            print(f"[mtplx] load checks: {load_proofs.checks} made, {load_proofs.hits} read back from an earlier start", flush=True)
        from .kernels import moe_wide

        proofs = load_proofs or ProofCache.for_pack(path)
        moe_layers = _qwen4_moe_layers(runtime)
        runtime.qwen4_moe_wide_report = moe_wide.install(moe_layers, proofs)
        logger.info("[qwen4-moe-wide] %s", runtime.qwen4_moe_wide_report)
        from .kernels.qwen4_qproduct import install_exact_kernels, install_qwen4_qproduct, qwen4_qproduct_enabled

        if qwen4_qproduct_enabled():
            runtime.qwen4_qproduct_report = install_qwen4_qproduct(runtime.model)
            logger.info("[qwen4-qproduct] %s", runtime.qwen4_qproduct_report)
            if moe_layers:
                # A router nobody quantized (the original weights) has no scales: its weight is in the pack's own type.
                gate = moe_layers[0].mlp.gate
                runtime.qwen4_group_kernels_report = install_exact_kernels(
                    getattr(gate, "scales", gate.weight).dtype, proofs,
                    # The whole-model comparison of the kernel that rounds differently ran on 4-bit experts.
                    scored=getattr(moe_layers[0].mlp.switch_mlp, "bits", None) == 4,
                )
                for kernel, verdict in runtime.qwen4_group_kernels_report.items():
                    if "refused" in verdict:
                        logger.warning("[qwen4-kernels] checks keep a slower kernel, %s: %s", kernel, verdict["refused"])
        # Decode steps on MLX's graph bind whole weight tensors, so MLX's
        # command-buffer size rule closes a buffer after nearly every launch;
        # prefill keeps the rule (mtplx/engine/buffer_limits.py).
        from .engine import buffer_limits as _buffer_limits

        runtime.qwen4_buffer_rule_report = _buffer_limits.enable(_signature.QWEN4)
        logger.info("[qwen4-buffer-rule] %s", runtime.qwen4_buffer_rule_report)
        from .ple_prefill_lookahead import install_low_entropy_lookahead

        if install_low_entropy_lookahead(runtime.model):
            logger.info("[ple-lookahead] low-entropy async bypass + double-buffer installed")
        runtime.qwen4_prefill_warmup_report = _warmup_qwen4_prefill_kernels(
            runtime.model, config
        )
        if runtime.qwen4_prefill_warmup_report.get("lut4_verified") or runtime.qwen4_prefill_warmup_report.get("gdn_wy_verified"):
            logger.info("[prefill-warmup] %s", runtime.qwen4_prefill_warmup_report)
    if whole_moe_plan is not None:
        if compiled_target_factory is None:
            from .a3b_whole_moe import A3BWholeMoeConfigError

            raise A3BWholeMoeConfigError(
                "whole-MoE requires exact compiled target-prefix construction"
            )
        whole_moe_report = install_a3b_whole_moe(
            whole_moe_plan,
            selfcheck_report,
            compiled_preflight=lambda: preflight_a3b_k1_target_prefix_load_graph(
                runtime, compiled_target_factory
            ),
        )
        runtime.a3b_whole_moe_installed = True
        logger.info("[a3b-whole-moe] %s", whole_moe_report)
    # The server prints this as its startup engagement receipt; logger.info
    # alone is invisible under `python -m mtplx.server.openai` (no handler).
    runtime.laguna_fused_report = fused_report
    # Gate on the object that actually runs the layer loop, not the config
    # string: dense Qwen3.8 loads as plain `qwen3_5`, and mtp_patch shadows
    # the TextModel class with its own loop — but the layers stay stock
    # `qwen3_5.DecoderLayer`, which is what the rung wrapper patches.
    try:
        from mlx_lm.models import qwen3_5 as _qwen3_5_module

        _inner_text = getattr(
            getattr(model, "language_model", model), "model", None
        )
        if isinstance(_inner_text, _qwen3_5_module.Qwen3_5TextModel):
            from .packed_concats import install_qwen3_next_packed_concats
            from .prefill_rungs import install_qwen3_5_prefill_rungs

            # Env-gated (MTPLX_PREFILL_ASYNC_RUNGS); no-op without a stride.
            install_qwen3_5_prefill_rungs()
            # Env-gated (MTPLX_PACKED_PROJ_CONCATS); no-op unless enabled.
            install_qwen3_next_packed_concats(model)
    except ImportError:
        pass
    from .kernels.prompt_rows import prove_at_load as _prove_prompt_rows

    _prove_prompt_rows(runtime.model)  # M1 and M2
    if getattr(model, "expert_stream", None) is not None:
        model.expert_stream.rehearse(False)
    return runtime


def _resolve_qwen4_activation_dtype(inner: Any, text_cfg: dict[str, Any]) -> Any:
    """Infer the unquantized activation dtype (``bfloat16`` or ``float16``) without eval."""
    import mlx.core as mx

    layers = getattr(inner, "layers", None) or ()
    for layer in layers:
        for attr in ("input_layernorm", "post_attention_layernorm"):
            norm = getattr(layer, attr, None)
            w = getattr(norm, "weight", None)
            dt = getattr(w, "dtype", None)
            if isinstance(dt, mx.Dtype) and dt in (mx.bfloat16, mx.float16):
                return dt
    final_w = getattr(getattr(inner, "norm", None), "weight", None)
    fdt = getattr(final_w, "dtype", None)
    if isinstance(fdt, mx.Dtype) and fdt in (mx.bfloat16, mx.float16):
        return fdt
    raw = str(text_cfg.get("dtype") or text_cfg.get("torch_dtype") or "").strip().lower()
    if raw in ("float16", "fp16", "half"):
        return mx.float16
    if raw in ("bfloat16", "bf16"):
        return mx.bfloat16
    return mx.bfloat16


def _warmup_qwen4_prefill_kernels(model: Any, config: dict[str, Any] | None) -> dict[str, Any]:
    """Hoist cold Metal 4 prefill shader compiles and tiny canaries into model load.

    No-op when ``MTPLX_SKIP_PREFILL_WARMUP=1``, on CPU or on tiny synthetic test
    models (``hidden_size < 256`` or ``layers < 4``).  A Mac without tensor units
    (M1-M4) builds and proves its prompt attention here and nothing else.
    Allocates only tiny ``<= 2 MB`` synthetic buffers and never forces weight loads.
    """
    skip_raw = (os.environ.get("MTPLX_SKIP_PREFILL_WARMUP") or "").strip().lower()
    if skip_raw in {"1", "true", "yes", "on"}:
        return {"skipped": "env", "lut4_verified": 0, "gdn_wy_verified": 0}
    import time

    import mlx.core as mx

    try:
        if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
            return {"skipped": "no_gpu", "lut4_verified": 0, "gdn_wy_verified": 0}
    except Exception:
        return {"skipped": "no_gpu", "lut4_verified": 0, "gdn_wy_verified": 0}
    from . import nax_detect

    cfg = config or {}
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    text_model = getattr(model, "language_model", model)
    inner = getattr(text_model, "model", text_model)
    layers = getattr(inner, "layers", None) or ()
    if not nax_detect.nax_available():
        from .kernels import prompt_attention

        prompt_attention.prove_at_load(layers, _resolve_qwen4_activation_dtype(inner, tc))
        return {"skipped": "no_nax", "lut4_verified": 0, "gdn_wy_verified": 0}

    hidden_cfg = int(tc.get("hidden_size") or 0)
    num_layers_cfg = int(tc.get("num_hidden_layers") or len(layers))
    if len(layers) < 4 or num_layers_cfg < 4 or (hidden_cfg and hidden_cfg < 256):
        return {"skipped": "tiny_model", "lut4_verified": 0, "gdn_wy_verified": 0}

    top_k = max(1, int(tc.get("num_experts_per_tok") or 8))
    act_dtype = _resolve_qwen4_activation_dtype(inner, tc)
    rows_samples = (256 * top_k, 4096 * top_k, 8192 * top_k)

    # Group distinct lut4_lm and affine MoE geometries from module metadata only.
    from .kernels import gdn_chunked_wy_nax, prefill_moe_tiles, prompt_seen, qsa_indexer_prefill_proof

    fused_h32_on = prefill_moe_tiles.fused_out_h32_enabled()
    lut4_groups: dict[tuple, dict[str, Any]] = {}
    affine_groups: dict[tuple, dict[str, Any]] = {}
    qsa_geoms: set[tuple[int, int, int, int]] = set()
    gdn_geoms: set[tuple[int, int, int, int]] = set()
    heads_a_key: set[int] = set()
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        sw = getattr(mlp, "switch_mlp", None)
        if sw is not None and str(getattr(sw, "mode", "affine")) == "affine":
            gu_w = getattr(sw, "gu_weight", None)
            if isinstance(gu_w, mx.array) and gu_w.ndim == 3:
                gs = int(getattr(sw, "group_size", 64) or 64)
                bits = int(getattr(sw, "bits", 4) or 4)
                if bits in (4, 8) and gs in (32, 64):
                    pack_factor = 32 // bits
                    # Kernels for a layer's slots are built for the whole count of its experts (mtplx.expert_stream_qwen4).
                    slots = getattr(sw, "stream", None)
                    experts = int(gu_w.shape[0]) if slots is None else slots.stream.table.experts
                    inter = int(gu_w.shape[1]) // 2
                    hidden = int(gu_w.shape[2]) * pack_factor
                    if hidden >= 256 and inter >= 64:
                        akey = (str(act_dtype), gs, bits, experts, hidden, inter)
                        aslot = affine_groups.setdefault(
                            akey,
                            {"dtype": act_dtype, "warm_down": False},
                        )
                        dp = getattr(sw, "down_proj", None)
                        if (
                            dp is not None
                            and str(getattr(dp, "mode", "affine")) == "affine"
                            and int(getattr(dp, "bits", 0) or 0) == bits
                            and int(getattr(dp, "group_size", 0) or 0) == gs
                        ):
                            aslot["warm_down"] = True
        if sw is not None and str(getattr(sw, "mode", "affine")) == "lut4_lm":
            gu_w = getattr(sw, "gu_lut4_weight", None)
            gu_s = getattr(sw, "gu_scales", None)
            if isinstance(gu_w, mx.array) and isinstance(gu_s, mx.array) and gu_w.ndim == 3:
                experts = int(gu_w.shape[0])
                inter = int(gu_w.shape[1]) // 2
                hidden = int(gu_w.shape[2]) * 8
                gs = int(getattr(sw, "group_size", 32) or 32)
                bits = int(getattr(sw, "bits", 4) or 4)
                if hidden >= 256 and inter >= 64:
                    gkey = (str(act_dtype), str(gu_s.dtype), gs, bits, experts, hidden, inter)
                    slot = lut4_groups.setdefault(
                        gkey,
                        {
                            "dtype": act_dtype,
                            "scale_dtype": gu_s.dtype,
                            "in_signs": {},
                            "out_specs": {},
                            "warm_down": False,
                        },
                    )
                    in_s = getattr(sw, "gu_hadamard_in_signs", None)
                    in_dt = in_s.dtype if isinstance(in_s, mx.array) else None
                    slot["in_signs"][None if in_dt is None else str(in_dt)] = in_dt
                    # Also warm HAS_SIGNS=False alongside live pack's sign dtype so
                    # un-signed callers never stall mid-request.
                    slot["in_signs"][None] = None
                    dp = getattr(sw, "down_proj", None)
                    dp_is_lut4 = dp is not None and str(getattr(dp, "mode", "affine")) == "lut4_lm"
                    if dp_is_lut4:
                        slot["warm_down"] = True
                        dp_hb = int(getattr(dp, "hadamard_block", 0) or 0)
                        dp_s = getattr(dp, "hadamard_in_signs", None)
                        dp_dt = dp_s.dtype if isinstance(dp_s, mx.array) else None
                        if fused_h32_on and dp_hb == 32 and str(getattr(dp, "sign_mode", "pre")) == "pre":
                            slot["out_specs"][(True, None if dp_dt is None else str(dp_dt))] = (True, dp_dt)
                        else:
                            slot["out_specs"][(False, None)] = (False, None)
                            slot["in_signs"][None if dp_dt is None else str(dp_dt)] = dp_dt
                    else:
                        slot["out_specs"][(False, None)] = (False, None)
        lin = getattr(layer, "linear_attn", None)
        if lin is not None:
            hk = int(getattr(lin, "num_k_heads", 0) or 0)
            dk = int(getattr(lin, "head_k_dim", 0) or 0)
            hv = int(getattr(lin, "num_v_heads", 0) or 0)
            dv = int(getattr(lin, "head_v_dim", 0) or 0)
            if hk > 0 and hv > 0 and dk > 0 and dv > 0:
                gdn_geoms.add((hk, dk, hv, dv))
        attn = getattr(layer, "self_attn", None)
        indexer = getattr(attn, "indexer", None)
        if indexer is not None:
            nh = int(getattr(indexer, "n_heads", 0) or 0)
            hd = int(getattr(indexer, "head_dim", 0) or 0)
            ratio = int(getattr(attn, "compress_ratio", 4) or 4)
            topk_b = int(getattr(attn, "indexer_topk", 512) or 512)
            if nh > 0 and hd > 0 and ratio > 0 and topk_b > 0:
                qsa_geoms.add((nh, hd, ratio, topk_b))
            if int(getattr(attn, "head_dim", 0) or 0) == 256:
                heads_a_key.add(int(attn.n_heads) // int(attn.n_kv_heads))

    t0 = time.perf_counter()
    lut4_verified = 0
    affine_verified = 0
    qsa_proofs_warmed = 0
    gdn_wy_verified = 0
    errors: list[str] = []
    for (_dt_s, _sdt_s, gs, bits, experts, hidden, inter), slot in lut4_groups.items():
        try:
            in_sdts = tuple(
                slot["in_signs"][k]
                for k in sorted(slot["in_signs"], key=lambda x: (x is None, str(x)))
            )
            out_specs = tuple(
                slot["out_specs"][k]
                for k in sorted(slot["out_specs"], key=lambda x: (not x[0], x[1] is None, str(x[1])))
            )
            lut4_verified += int(
                prefill_moe_tiles.warmup_lut4_canary(
                    dtype=slot["dtype"],
                    scale_dtype=slot["scale_dtype"],
                    group_size=gs,
                    bits=bits,
                    experts=experts,
                    hidden_size=hidden,
                    inter_size=inter,
                    rows_samples=rows_samples,
                    in_sign_dtypes=in_sdts,
                    out_h32_specs=out_specs,
                    warm_down=bool(slot["warm_down"]),
                )
            )
        except Exception as exc:
            errors.append(f"lut4:{type(exc).__name__}:{exc}")
            logger.warning("[prefill-warmup] lut4_lm warmup skipped after error: %s", exc)

    for (_dt_s, gs, bits, experts, hidden, inter), slot in affine_groups.items():
        try:
            affine_verified += int(
                prefill_moe_tiles.warmup_affine_canary(
                    dtype=slot["dtype"],
                    group_size=gs,
                    bits=bits,
                    experts=experts,
                    hidden_size=hidden,
                    inter_size=inter,
                    rows_samples=rows_samples,
                    warm_down=bool(slot["warm_down"]),
                )
            )
        except Exception as exc:
            errors.append(f"affine:{type(exc).__name__}:{exc}")
            logger.warning("[prefill-warmup] affine prefill_moe_tiles warmup skipped after error: %s", exc)

    for nh, hd, ratio, topk_b in sorted(qsa_geoms):
        try:
            res = qsa_indexer_prefill_proof.warmup_proofs(
                num_heads=nh,
                head_dim=hd,
                ratio=ratio,
                topk=topk_b,
                dtype=act_dtype,
            )
            if any(v is True for v in res.values()):
                qsa_proofs_warmed += 1
        except Exception as exc:
            errors.append(f"qsa_proof:{type(exc).__name__}:{exc}")
            logger.warning("[prefill-warmup] qsa_indexer_prefill_proof warmup skipped: %s", exc)

    for heads in sorted(heads_a_key):
        try:
            qsa_proofs_warmed += int(prompt_seen.ready(heads, act_dtype))
        except Exception as exc:
            errors.append(f"prompt_seen:{type(exc).__name__}:{exc}")
            logger.warning("[prefill-warmup] short reads' attention warmup skipped: %s", exc)

    if gdn_chunked_wy_nax.enabled():
        for hk, dk, hv, dv in sorted(gdn_geoms):
            try:
                if gdn_chunked_wy_nax.warmup_chunked_wy_nax(
                    dtype=act_dtype,
                    key_heads=hk,
                    key_dim=dk,
                    value_heads=hv,
                    value_dim=dv,
                    gate_dtype=mx.float32,
                    beta_dtype=act_dtype,
                    is_log_g=True,
                ):
                    gdn_wy_verified += 1
            except Exception as exc:
                errors.append(f"gdn_wy:{type(exc).__name__}:{exc}")
                logger.warning("[prefill-warmup] gdn_chunked_wy_nax warmup skipped: %s", exc)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    report: dict[str, Any] = {
        "skipped": None,
        "dtype": str(act_dtype),
        "lut4_verified": lut4_verified,
        "lut4_geoms": len(lut4_groups),
        "affine_verified": affine_verified,
        "affine_geoms": len(affine_groups),
        "qsa_proofs_warmed": qsa_proofs_warmed,
        "gdn_wy_verified": gdn_wy_verified,
        "gdn_geoms": len(gdn_geoms),
        "elapsed_ms": elapsed_ms,
    }
    if errors:
        report["errors"] = errors
    return report


def inspect(path: Path | str):
    return inspect_model(path)


def _is_laguna_s_2_1_mlx_4bit_config(config: dict[str, Any]) -> bool:
    from .models.laguna_config import is_laguna_s_2_1_mlx_4bit_config

    return is_laguna_s_2_1_mlx_4bit_config(config)


def _deepseek_v4_model_classes() -> tuple[type, type]:
    from .models.deepseek_v4 import Model, ModelArgs

    return Model, ModelArgs


def _qwen4_exp_model_classes() -> tuple[type, type]:
    from .models.qwen4_exp import Model, ModelArgs

    return Model, ModelArgs


def _prism_hadamard_qwen35_model_classes() -> tuple[type, type]:
    from .models.prism_hadamard_qwen35 import Model, ModelArgs

    return Model, ModelArgs


def _nemochonk_model_classes() -> tuple[type, type]:
    from .models.nemochonk import Model, ModelArgs

    return Model, ModelArgs


def _nemochonk_shard_paths(path: Path) -> list[Path]:
    for index_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        index_path = path / index_name
        if index_path.is_file():
            data = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = data.get("weight_map") if isinstance(data, dict) else None
            if isinstance(weight_map, dict) and weight_map:
                shards = sorted({str(shard) for shard in weight_map.values()})
                return [path / shard for shard in shards]
    shards = [
        candidate
        for candidate in sorted(path.glob("*.safetensors"))
        if candidate.is_file() and candidate.name != "ngram-table.safetensors"
    ]
    if not shards:
        raise FileNotFoundError(f"No safetensors shards found under {path}")
    return shards


def _load_nemochonk_runtime(
    path: Path,
    config: dict[str, Any],
    *,
    mtp: bool = True,
    contract: MTPContract | None = None,
    proj_quant: str | None = None,
    proj_requant: str | None = None,
    decensor_params: Any = None,
) -> MTPLXRuntime:
    """Load raw official or forged Mistral 5 Nano checkpoints via ``mtplx.models.nemochonk``.

    A pack that does not fit in this Mac's memory keeps part of its experts on
    the SSD (``mtplx.expert_stream``). One that cannot run at all is refused
    here, before any weight is read.
    """
    import gc
    import os as _os

    import mlx.core as mx

    from . import expert_stream
    from .models.nemochonk import Model, ModelArgs, _is_vision_weight_key

    shard_paths = _nemochonk_shard_paths(path)
    slots = expert_stream.slots_for_this_mac(config, shard_paths)
    tokenizer = _tokenizer_beside_the_weights(path, config)
    args = ModelArgs.from_dict(config)
    model = Model(args)

    raw_weights: dict[str, mx.array] = {}
    saw_mtp_weights = False
    for shard_path in shard_paths:
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing Mistral 5 Nano weight shard: {shard_path}")
        shard_tensors = mx.load(str(shard_path))
        for key, tensor in shard_tensors.items():
            if _is_vision_weight_key(key):
                continue
            if slots and expert_stream.is_trunk_expert(key):
                continue
            if key.startswith(("mtp_", "mtp.")):
                saw_mtp_weights = True
                if not mtp:
                    continue
            raw_weights[key] = tensor
        del shard_tensors

    sanitized = model.sanitize(
        raw_weights,
        skip_mtp=not mtp,
        drop_vision=True,
    )
    del raw_weights
    if slots:
        stream = expert_stream.open_stream(shard_paths, slots, args.moe_num_experts_per_tok)
        sanitized.update(model.attach_expert_stream(stream))
    model.load_weights(list(sanitized.items()), strict=True)
    del sanitized
    model.eval()
    mx.eval(model.parameters())
    gc.collect()
    if slots:
        stream.fill()

    proj_quant = proj_quant or _os.environ.get("MTPLX_PROJ_QUANT") or None
    proj_requant = proj_requant or _os.environ.get("MTPLX_PROJ_REQUANT") or None
    if proj_quant or proj_requant:
        from .proj_quant import quantize_projections, requantize_projections

        if proj_quant:
            quantize_projections(model, proj_quant)
        if proj_requant:
            requantize_projections(model, proj_requant)

    mtp_enabled = bool(mtp and model.has_mtp and model.mtp is not None)
    if mtp and saw_mtp_weights and not mtp_enabled:
        raise RuntimeError(
            f"Mistral 5 Nano MTP weights present under {path} failed to bind onto model.mtp"
        )
    if mtp_enabled and not validate_mtp_support(model):
        raise RuntimeError(
            f"Mistral 5 Nano model under {path} failed MTP contract validation"
        )
    # Install Class-B lossless 4-bit draft-only shortlist head (+ exact top-64 rerank)
    # on large-vocab (262K) Nano checkpoints across Opt-Quality (dense), Opt-Speed
    # (8-bit H32 rotated), and Bare-Speed (4-bit H32 zero-copy alias) so MTP draft
    # steps avoid full 262K FP32 projection + argpartition every round.
    from .memory_plan import resolve_nemochonk_draft_head_layout

    shortlist_layout = resolve_nemochonk_draft_head_layout(
        config,
        model=model,
        mtp_enabled=mtp_enabled,
        pre_install=True,
    )
    if shortlist_layout.shared_shortlist_active:
        shortlist = model.install_draft_shortlist_head(
            bits=shortlist_layout.shared_shortlist_bits,
            group_size=shortlist_layout.shared_shortlist_group_size,
            shortlist_k=64,
        )
        mx.eval(
            shortlist.shortlist_weight,
            shortlist.shortlist_scales,
            shortlist.shortlist_biases,
        )

    resolved_contract = contract if contract is not None else MTPContract()
    runtime = MTPLXRuntime(
        model,
        tokenizer(),
        path,
        mtp_enabled,
        resolved_contract,
        backend_id="nemochonk",
        config=dict(config),
        compiled_verify_default=True,
    )
    if slots:
        runtime.prefill_working_bytes = stream.prompt_working_bytes
    if decensor_params is not None:
        from .decensor import apply_decensor_to_runtime

        apply_decensor_to_runtime(runtime, decensor_params, config=config, model_path=path)
    return runtime


# model_type -> loader of MTPLX-owned (Model, ModelArgs) classes for
# architectures the pinned mlx-lm does not implement. A new in-tree
# architecture (e.g. the Qwen3.8-Flash-Next backend) registers its loader
# here AND its model_type in backends.registry._INTREE_MODEL_TYPES, keeping
# the compatibility verdict and the loader in lockstep. Laguna stays a
# geometry-gated special case below because its match is not model_type-keyed.
_INTREE_MODEL_CLASS_LOADERS: dict[str, Callable[[], tuple[type, type]]] = {
    "deepseek_v4": _deepseek_v4_model_classes,
    "nemochonk": _nemochonk_model_classes,
    "nemochonk_text": _nemochonk_model_classes,
    "nemochonk_mtp": _nemochonk_model_classes,
    "mistral_large5": _nemochonk_model_classes,
    "mistral_large5_text": _nemochonk_model_classes,
    "qwen4": _qwen4_exp_model_classes,
    "qwen4_text": _qwen4_exp_model_classes,
    "qwen4_moe": _qwen4_exp_model_classes,
    "qwen4_moe_text": _qwen4_exp_model_classes,
    "qwen4_exp": _qwen4_exp_model_classes,
    # Text-config spelling of the same family: inspection prefers the nested
    # text_config.model_type for multimodal checkpoints, and text-only
    # re-exports carry it at top level. Same trunk, same classes.
    "qwen4_exp_text": _qwen4_exp_model_classes,
    # Prism ML's rotated ternary packs of the Qwen3.5-family trunk (Ternary
    # Bonsai 2 27B). A stock loader would run them without the activation
    # transform and return wrong output, so the model_type is owned here.
    "prism_hadamard_qwen35": _prism_hadamard_qwen35_model_classes,
}


def _model_classes_for_config(config: dict[str, Any]) -> tuple[type, type] | None:
    """Return MTPLX-owned model classes for architectures missing in mlx-lm."""

    loader = _INTREE_MODEL_CLASS_LOADERS.get(
        str(config.get("model_type") or "").lower()
    )
    if loader is not None:
        return loader()
    if _signature.is_nemochonk(config):
        return _nemochonk_model_classes()
    if _signature.is_qwen4(config):
        # A hyper-connection trunk under a model_type this table has not
        # seen: its config's contents say which class builds it.
        logger.warning(
            "[model-signature] model_type %r is not one this build knows; its "
            "config has the blocks of the hyper-connection trunk and every "
            "key in it is read, so it loads through mtplx.models.qwen4_exp",
            config.get("model_type"),
        )
        return _qwen4_exp_model_classes()
    if not _is_laguna_s_2_1_mlx_4bit_config(config):
        return None
    from .models.laguna import Model, ModelArgs

    return Model, ModelArgs


def _load_base_model(
    path: Path,
    config: dict[str, Any],
    *,
    ple_pin_decision: PlePinDecision | None = None,
) -> tuple[Any, Any]:
    if (
        config.get("architectures") == ["LagunaForCausalLM"]
        and str(config.get("model_type") or "").lower() == "laguna"
        and "model_file" in config
    ):
        raise ValueError("Laguna model_file execution is not permitted")
    model_classes = _model_classes_for_config(config)
    if model_classes is not None:
        from mlx_lm.utils import load_model

        from .models.laguna_config import laguna_module_quantization

        tokenizer = _tokenizer_beside_the_weights(path, config)
        load_kwargs: dict[str, Any] = {
            "get_model_classes": lambda config: model_classes,
        }
        module_quantization = laguna_module_quantization(config)
        if module_quantization is not None:
            # The pinned oQ4e checkpoint keys its mixed-precision quantization
            # dict by the ``language_model.``-prefixed export path. Strip the
            # prefix so mlx-lm's config-driven quantizer addresses each module
            # by its tree path (the BF16 routers carry no entry and stay
            # unquantized). mlx-lm reads this from config["quantization"], not
            # from any model-level predicate.
            load_kwargs["model_config"] = {
                "quantization": module_quantization,
                "quantization_config": module_quantization,
            }
        stream = _expert_stream_for(path, config)
        if stream is not None:
            model_class, args_class = model_classes
            load_kwargs["get_model_classes"] = lambda config: (partial(model_class, expert_stream=stream), args_class)
        model, _loaded_config = load_model(path, **load_kwargs)
        if stream is not None:
            stream.fill()
            stream.rehearse(True)  # until the kernel checks of this load, on invented rows, are through
        # In-tree models with SSD-resident sidecars (e.g. the qwen4_exp
        # n-gram table) finish wiring here — after weights, before serving.
        effective_ple_decision = (
            ple_pin_decision
            if ple_pin_decision is not None
            else _LOAD_SCOPED_PLE_PIN_DECISION.get()
        )
        _invoke_post_weight_load(
            model,
            path,
            ple_pin_decision=effective_ple_decision,
        )
        return model, tokenizer()

    from mlx_lm.utils import load as mlx_lm_load

    model, tokenizer = mlx_lm_load(str(_mtp_alias_load_path(path, config)))
    _refuse_double_shifted_trunk_norms(model, config)
    return model, tokenizer


def _expert_stream_for(path: Path, config: dict[str, Any]) -> Any | None:
    """The reader of a Flash-Next pack this Mac cannot hold (``mtplx.expert_stream``), None when it can.

    A Mac too small to run it at all is refused here, before any weight is read."""

    from . import expert_stream
    from .engine_session import _is_ngram_table_filename
    from .expert_stream_qwen4 import RoutedStream

    shards = [shard for shard in sorted(path.glob("*.safetensors")) if not _is_ngram_table_filename(shard.name)]
    slots = expert_stream.slots_for_this_mac(config, shards)
    if not slots:
        return None
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    # One prompt can read more experts than such a Mac has memory: through the page cache
    # they would push out everything else that lies there.
    return expert_stream.open_stream(shards, slots, int(text["num_experts_per_tok"]), kind=RoutedStream, uncached=True)


def _refuse_double_shifted_trunk_norms(model: Any, config: dict[str, Any]) -> None:
    """Fail loud on a +1.0 double-shifted trunk (#306), never serve it slow.

    mlx-lm's qwen3.5-family sanitize keys the +1.0 delta restoration on the
    bare PRESENCE of mtp.* keys in the shards, so an artifact that embeds an
    already-absolute MTP head gets every trunk RMSNorm shifted a second time
    — the model loads and generates, just badly (the #306 reports measured
    0.9-6.7% acceptance and blamed the engine). Healthy absolute q-norm
    means sit in the 1.74-1.83 fleet band; a double shift lands ~2.79. One
    tensor mean decides it. Refusal with the cause beats silently serving a
    corrupted trunk — the hide-nothing law.
    """
    # By contents too: a plain trunk published under a new name is loaded by
    # the same sanitize and can be double-shifted the same way.
    family = _signature.family(config) or str(config.get("model_type") or "").lower()
    if family not in {"qwen3_5", "qwen3_next", "qwen3next"}:
        return
    weight = None
    try:
        layers = getattr(getattr(model, "model", model), "layers", None) or []
        for layer in layers:
            candidate = getattr(
                getattr(layer, "self_attn", None), "q_norm", None
            )
            weight = getattr(candidate, "weight", None)
            if weight is not None:
                break
        if weight is None or getattr(weight, "ndim", None) != 1:
            return
        mean = float(weight.mean().item())
    except Exception:
        return
    if mean > 2.4:
        raise ValueError(
            "trunk RMSNorm weights read double-shifted "
            f"(q_norm mean {mean:.2f}; healthy packs sit near 1.79): this "
            "artifact embeds mtp.* keys in its shards with absolute gains, "
            "and mlx-lm's presence-keyed sanitize added +1.0 to an "
            "already-absolute trunk (issue #306). Rebuild the pack with the "
            "MTP head as a standalone mtp.safetensors (mtplx forge does "
            "this), or strip the embedded mtp.* tensors from the shards."
        )


# A chat_template that is nothing but a Jinja ``{% include %}`` redirect to a
# sidecar file. The pinned Laguna-S-2.1 oQ4e checkpoint ships the 35-char stub
# ``{% include 'chat_template.jinja' %}`` in tokenizer_config.json. transformers
# compiles embedded chat templates in a loader-less Jinja Environment, so any
# apply_chat_template on such a stub raises
# ``TypeError('no loader for this environment specified')`` — the failure the
# 2026-07-22 laguna serving window hit on both the one-shot and server paths.
_JINJA_INCLUDE_CHAT_TEMPLATE_RE = re.compile(r"\{%-?\s*include\b")


def _is_jinja_include_chat_template(chat_template: Any) -> bool:
    """True when ``chat_template`` is a string carrying a Jinja include."""

    return isinstance(chat_template, str) and bool(
        _JINJA_INCLUDE_CHAT_TEMPLATE_RE.search(chat_template)
    )


def _pinned_chat_template_text(model_path: Path) -> str | None:
    """Contents of the sidecar chat_template.jinja pinned next to the model.

    Checks root ``chat_template.jinja`` first, then
    ``tokenizer-compat/chat_template.jinja`` (used by released Qwen4 packs).
    Returns None when absent or empty. The file is only read, never mutated
    so its sha256 stays intact for artifact-integrity checks.
    """

    for jinja in (
        model_path / "chat_template.jinja",
        model_path / "tokenizer-compat" / "chat_template.jinja",
    ):
        if not jinja.is_file():
            continue
        text = jinja.read_text(encoding="utf-8")
        if text.strip():
            return text
    return None


def _repair_included_chat_template(tokenizer: Any, model_path: Path) -> None:
    """Swap an include-stub or missing chat_template for the pinned sidecar contents.

    The oQ4e tokenizer_config.json redirects its chat_template to a sidecar via
    ``{% include 'chat_template.jinja' %}``. transformers cannot resolve the
    include (no Jinja loader), so apply_chat_template raises the moment it runs.
    The real template (self-contained, no include/import/extends) lives in
    chat_template.jinja beside the weights; substitute its contents in memory.
    Setting ``tokenizer.chat_template`` on the mlx-lm TokenizerWrapper forwards
    to the underlying HF tokenizer, which is what apply_chat_template renders.
    """

    current = getattr(tokenizer, "chat_template", None)
    if current is not None and not _is_jinja_include_chat_template(current):
        return
    replacement = _pinned_chat_template_text(model_path)
    if replacement is None:
        return
    tokenizer.chat_template = replacement


def _released_qwen4_model_type_for_tokenizer(
    model_path: Path, config: dict[str, Any] | None
) -> str | None:
    """Return the released Qwen4 model_type for clean-room chat encoding, or None.

    Matches ``openai._qwen4_model_type_for_state``: stamps released Qwen4
    checkpoints (``qwen4``, ``qwen4_text``, ``qwen4_moe``, ``qwen4_moe_text``)
    that do not ship their own root ``chat_template.jinja``, while leaving
    Flash-Next (``qwen4_exp`` / ``qwen4_exp_text``) and non-Qwen4 models
    untouched.
    """

    from .backends.qwen4_defaults import QWEN4_RELEASED_MODEL_TYPES

    root_jinja = model_path / "chat_template.jinja"
    try:
        if root_jinja.is_file() and root_jinja.stat().st_size > 0:
            return None
    except OSError:
        pass
    cfg = config if isinstance(config, dict) else {}
    if not cfg:
        cfg_path = model_path / "config.json"
        if cfg_path.is_file():
            try:
                loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cfg = loaded
            except Exception:  # noqa: BLE001
                cfg = {}
    text_cfg = cfg.get("text_config")
    for raw in (
        cfg.get("model_type"),
        text_cfg.get("model_type") if isinstance(text_cfg, dict) else None,
    ):
        if isinstance(raw, str):
            norm = raw.strip().lower()
            if norm in QWEN4_RELEASED_MODEL_TYPES:
                return norm
    return None


def _stamp_qwen4_model_type(
    tokenizer: Any, model_path: Path, config: dict[str, Any] | None
) -> None:
    qwen4_mt = _released_qwen4_model_type_for_tokenizer(model_path, config)
    if qwen4_mt is not None:
        tokenizer.qwen4_model_type = qwen4_mt


# The pre-tokenizer regex every Qwen3-generation tokenizer.json ships (Qwen3.5,
# 3.6, 3.8 and Flash-Next): letters and their combining marks stay in one word,
# ``[\p{L}\p{M}]+``. transformers' ``Qwen2Tokenizer`` rebuilds the fast
# backend from its own Qwen2-era regex (``\p{L}+``) and ignores the file, so
# through AutoTokenizer a Devanagari, Thai or vowelled Arabic word is split at
# every mark: Hindi 32 tokens instead of 20, Thai 17 instead of 9, Arabic 45
# instead of 31 on the same sentence (measured on the shipped app runtime,
# transformers 5.14.1, 2026-09-08). Latin, CJK and code are identical. The
# model was trained on the file's regex, so the loader restores it.
_QWEN3_PRETOKENIZER_SPLIT = (
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}|"
    " ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
)
_LEGACY_QWEN2_PRETOKENIZER_SPLIT = (
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
)
_QWEN3_PRETOKENIZER_FAMILY_PREFIXES = ("qwen3_5", "qwen3_next", "qwen4")


def _pretokenizer_split_pattern(pre_tokenizer: Any) -> str | None:
    """The Split regex inside a serialized ``tokenizers`` pre-tokenizer."""

    if isinstance(pre_tokenizer, dict):
        pattern = pre_tokenizer.get("pattern")
        if isinstance(pattern, dict) and isinstance(pattern.get("Regex"), str):
            return str(pattern["Regex"])
        for value in pre_tokenizer.values():
            found = _pretokenizer_split_pattern(value)
            if found is not None:
                return found
    elif isinstance(pre_tokenizer, list):
        for value in pre_tokenizer:
            found = _pretokenizer_split_pattern(value)
            if found is not None:
                return found
    return None


def _pretokenizer_byte_level(pre_tokenizer: Any) -> dict[str, Any]:
    """The ByteLevel settings inside a serialized pre-tokenizer (or defaults)."""

    if isinstance(pre_tokenizer, dict):
        if pre_tokenizer.get("type") == "ByteLevel":
            return {
                "add_prefix_space": bool(pre_tokenizer.get("add_prefix_space", False)),
                "trim_offsets": bool(pre_tokenizer.get("trim_offsets", False)),
                "use_regex": bool(pre_tokenizer.get("use_regex", False)),
            }
        for value in pre_tokenizer.values():
            found = _pretokenizer_byte_level(value)
            if found:
                return found
    elif isinstance(pre_tokenizer, list):
        for value in pre_tokenizer:
            found = _pretokenizer_byte_level(value)
            if found:
                return found
    return {}


def _fast_tokenizer_backend(tokenizer: Any) -> Any | None:
    """The ``tokenizers.Tokenizer`` under an mlx-lm wrapper / HF fast tokenizer."""

    for candidate in (tokenizer, getattr(tokenizer, "_tokenizer", None)):
        if candidate is None:
            continue
        backend = getattr(candidate, "backend_tokenizer", None)
        if backend is None:
            inner = getattr(candidate, "_tokenizer", None)
            if inner is not None and hasattr(inner, "pre_tokenizer"):
                backend = inner
        if backend is not None and hasattr(backend, "pre_tokenizer"):
            return backend
    return None


def _model_family_for_tokenizer(config: dict[str, Any] | None) -> str:
    config = config or {}
    model_type = str(config.get("model_type") or "")
    if not model_type:
        model_type = str((config.get("text_config") or {}).get("model_type") or "")
    return model_type


def restore_qwen3_pretokenizer(
    tokenizer: Any, model_path: Path, config: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Make the loaded fast tokenizer split words the way the model was trained.

    Two repairs, both only when they apply:
    * the loaded backend's Split regex differs from the pack's tokenizer.json
      (transformers rebuilt it from its class's own regex): install the file's;
    * the file itself carries the Qwen2-era regex on a Qwen3-generation
      family (the 27B packs were re-saved through ``Qwen2Tokenizer`` and
      shipped that way): install the canonical Qwen3 regex.
    Returns a receipt when something changed, else None. Never raises.
    """

    try:
        from .tokenizers.qwen4_encoder import resolve_tokenizer_json_path

        backend = _fast_tokenizer_backend(tokenizer)
        if backend is None:
            return None
        tokenizer_json = resolve_tokenizer_json_path(model_path)
        if tokenizer_json is None:
            return None
        file_pre = json.loads(tokenizer_json.read_text(encoding="utf-8")).get("pre_tokenizer")
        file_pattern = _pretokenizer_split_pattern(file_pre)
        if file_pattern is None:
            return None
        loaded_pattern = _pretokenizer_split_pattern(
            json.loads(bytes(backend.pre_tokenizer.__getstate__()).decode("utf-8"))
        )
        family = _model_family_for_tokenizer(config)
        wanted = file_pattern
        reason = "tokenizer.json"
        if file_pattern == _LEGACY_QWEN2_PRETOKENIZER_SPLIT and family.startswith(
            _QWEN3_PRETOKENIZER_FAMILY_PREFIXES
        ):
            wanted = _QWEN3_PRETOKENIZER_SPLIT
            reason = f"{family} family (tokenizer.json carries the Qwen2 regex)"
        if loaded_pattern == wanted:
            return None
        from tokenizers import Regex, pre_tokenizers

        byte_level = _pretokenizer_byte_level(file_pre)
        backend.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(wanted), behavior="isolated", invert=False),
                pre_tokenizers.ByteLevel(
                    add_prefix_space=byte_level.get("add_prefix_space", False),
                    trim_offsets=byte_level.get("trim_offsets", False),
                    use_regex=byte_level.get("use_regex", False),
                ),
            ]
        )
        receipt = {
            "source": reason,
            "combining_marks_kept": "\\p{M}" in wanted,
            "was": "qwen2" if loaded_pattern == _LEGACY_QWEN2_PRETOKENIZER_SPLIT else "other",
        }
        logger.warning(
            "[tokenizer] restored the pre-tokenizer regex from %s: the loaded "
            "tokenizer split combining marks off their letters (Devanagari, "
            "Thai, vowelled Arabic tokenized 25-90%% longer than the model was "
            "trained on)",
            reason,
        )
        return receipt
    except Exception as exc:  # noqa: BLE001 - a repair must never block a load
        logger.warning("[tokenizer] pre-tokenizer repair skipped: %s", exc)
        return None


def _tokenizer_beside_the_weights(path: Path, config: dict[str, Any]) -> Callable[[], Any]:
    """Load the tokenizer on its own thread while the weights come off the disk.

    It takes about a second of one core and nothing of the GPU. What the first prompt
    would otherwise wait for is built there too. Call the result for the tokenizer.
    """

    from concurrent.futures import ThreadPoolExecutor

    if not (_signature.is_qwen4(config) or _signature.is_nemochonk(config)):
        # A pack from elsewhere may bring a tokenizer that does not load: say so before
        # its weights are read.
        tokenizer = _load_tokenizer_resilient(path, config)
        return lambda: tokenizer

    def load() -> Any:
        tokenizer = _load_tokenizer_resilient(path, config)
        if getattr(tokenizer, "qwen4_model_type", None):
            from .tokenizers.qwen4_encoder import prepare_encoder

            prepare_encoder(tokenizer)
        return tokenizer

    side = ThreadPoolExecutor(1, thread_name_prefix="mtplx-tokenizer")
    try:
        return side.submit(load).result
    finally:
        side.shutdown(wait=False)


def _load_tokenizer_resilient(model_path: Path, config: dict[str, Any]) -> Any:
    from mlx_lm.utils import load_tokenizer
    from .tokenizers.qwen4_encoder import (
        assert_ignore_merges_preserved,
        resolve_tokenizer_json_path,
    )

    if (model_path / "tekken.json").is_file() and (
        _signature.is_nemochonk(config)
        or resolve_tokenizer_json_path(model_path) is None
    ):
        from .tokenizers.tekken_v15 import TekkenV15Tokenizer

        return TekkenV15Tokenizer.from_file(model_path)

    tcfg_path = model_path / "tokenizer_config.json"
    skip_auto_tokenizer = False
    if tcfg_path.is_file():
        try:
            raw_tcfg = json.loads(tcfg_path.read_text(encoding="utf-8"))
            if isinstance(raw_tcfg, dict) and raw_tcfg.get("auto_map") and resolve_tokenizer_json_path(model_path) is not None:
                # Never trigger transformers' interactive trust_remote_code [y/N]
                # prompt on a native Qwen4 checkpoint that ships tokenizer-compat/tokenizer.json.
                skip_auto_tokenizer = True
        except Exception:  # noqa: BLE001
            pass

    if not skip_auto_tokenizer:
        try:
            tokenizer = load_tokenizer(model_path)
        except Exception as exc:  # noqa: BLE001 - transformers raises several strict-config errors
            logger.warning(
                "[tokenizer] AutoTokenizer parse failed (%s); using tokenizer.json fallback",
                exc,
            )
        else:
            _repair_included_chat_template(tokenizer, model_path)
            restore_qwen3_pretokenizer(tokenizer, model_path, config)
            assert_ignore_merges_preserved(tokenizer, model_path, config)
            _stamp_qwen4_model_type(tokenizer, model_path, config)
            return tokenizer

    from mlx_lm.tokenizer_utils import TokenizerWrapper
    from transformers import PreTrainedTokenizerFast

    tokenizer_json_path = resolve_tokenizer_json_path(model_path)
    if tokenizer_json_path is None:
        raise FileNotFoundError(
            f"No tokenizer.json or tokenizer-compat/tokenizer.json found under {model_path}"
        )
    tcfg_path = model_path / "tokenizer_config.json"
    tcfg = json.loads(tcfg_path.read_text(encoding="utf-8")) if tcfg_path.exists() else {}
    passthrough = {
        key: tcfg[key]
        for key in ("bos_token", "eos_token", "pad_token", "unk_token", "additional_special_tokens")
        if key in tcfg
    }
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_json_path),
        **passthrough,
    )
    chat_template = tcfg.get("chat_template")
    # An include-stub is not a usable template (transformers has no loader for
    # it); treat it as absent so the pinned sidecar below supplies the real one.
    if _is_jinja_include_chat_template(chat_template):
        chat_template = None
    if not chat_template:
        replacement = _pinned_chat_template_text(model_path)
        if replacement is not None:
            chat_template = replacement
    if chat_template:
        hf_tokenizer.chat_template = chat_template
    eos = config.get("eos_token_id")
    if eos is None:
        eos = (config.get("text_config") or {}).get("eos_token_id")
    if isinstance(eos, int):
        eos_ids = [eos]
    elif isinstance(eos, (list, tuple)):
        eos_ids = list(eos)
    else:
        eos_ids = None
    wrapped = TokenizerWrapper(
        hf_tokenizer,
        eos_token_ids=eos_ids,
        chat_template=None,
    )
    restore_qwen3_pretokenizer(wrapped, model_path, config)
    assert_ignore_merges_preserved(wrapped, model_path, config)
    _stamp_qwen4_model_type(wrapped, model_path, config)
    return wrapped


def _mtp_alias_load_path(path: Path, config: dict[str, Any] | None) -> Path:
    """Loadable path for `*_mtp`-typed checkpoints (issue #147).

    Upstream MTP checkpoints may ship config.json with model_type like
    ``qwen3_5_mtp``: the trunk is the plain base architecture plus an
    embedded MTP head. mlx_lm's class table has no ``*_mtp`` modules, so
    handing it the raw dir fails with "Model type ... not supported" even
    though the forge probe correctly reports the family as supported. When
    the stripped base module exists in mlx_lm and the full name does not,
    build a symlink wrapper with a patched config.json (model_type=base)
    and load through it; MTP injection later picks the head up from the
    original weights. Everything else returns the path untouched.
    """

    model_type = str((config or {}).get("model_type") or "")
    if not model_type.endswith("_mtp"):
        return path
    base_type = model_type[: -len("_mtp")]
    import importlib.util

    def _mlx_lm_has(model_type_name: str) -> bool:
        return (
            importlib.util.find_spec(f"mlx_lm.models.{model_type_name}")
            is not None
        )

    if _mlx_lm_has(model_type) or not _mlx_lm_has(base_type):
        return path
    try:
        wrapper_root = Path.home() / ".mtplx" / "build-cache" / "mtp-alias-load"
        digest = hashlib.sha256(
            f"{path.resolve()}::{base_type}".encode("utf-8")
        ).hexdigest()[:16]
        wrapper = wrapper_root / f"{path.name}-{base_type}-{digest}"
        patched_config = dict(config or {})
        patched_config["model_type"] = base_type
        marker = wrapper / ".mtplx-alias-source"
        if not marker.exists() or marker.read_text(encoding="utf-8") != str(
            path.resolve()
        ):
            wrapper.mkdir(parents=True, exist_ok=True)
            for item in path.iterdir():
                if item.name in {"config.json", ".mtplx-alias-source"}:
                    continue
                link = wrapper / item.name
                if link.is_symlink() or link.exists():
                    continue
                link.symlink_to(item)
            marker.write_text(str(path.resolve()), encoding="utf-8")
        # Rewrite the config every time: the source config may have changed.
        (wrapper / "config.json").write_text(
            json.dumps(patched_config, indent=2), encoding="utf-8"
        )
        return wrapper
    except Exception:
        # Wrapper construction is best-effort; the raw path preserves the
        # original (informative) mlx_lm error.
        return path


def _load_runtime_metadata(path: Path) -> dict[str, Any] | None:
    runtime_path = path / "mtplx_runtime.json"
    if not runtime_path.exists():
        return None
    try:
        data = json.loads(runtime_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None
