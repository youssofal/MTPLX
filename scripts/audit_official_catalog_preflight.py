#!/usr/bin/env python3
"""Audit official catalog preflight verdicts against local runtime rules and live HF metadata.

Sister to ``scripts/audit_catalog_sizes.py``. Fails non-zero if any official
catalog pack fails Hugging Face preflight, asks the user for
``--unsafe-force-unverified``, reports ``needs-grafting`` / broken MTP, or
drops below its expected verification contract.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mtplx.backends.registry import (
    EXIT_VERIFIED,
    SUPPORT_QUALIFICATION_PENDING,
    TIER_ARCH_COMPATIBLE_UNVERIFIED,
    TIER_AR_ONLY,
    TIER_FAMILY_COMPATIBLE_UNVERIFIED,
    TIER_VERIFIED,
)
from mtplx.model_catalog import OFFICIAL_CATALOG, CatalogModel

#: Official packs still awaiting full-load exactness qualification.
QUALIFICATION_PENDING_OFFICIAL_IDS = frozenset({"flash-next-optimized-quality"})

#: May-2026 preview packs explicitly promoted by founder decision (#98).
#: Verification stays a non-blocking label, while MTP inspection must still pass.
USER_PROMOTED_LEGACY_OFFICIAL_IDS = frozenset(
    {"optimized-quality", "optimized-quality-fp16"}
)

_FORBIDDEN_RUNTIME_COMPATIBILITIES = frozenset(
    {
        "needs-grafting",
        "needs-contract",
        "unsupported",
        "invalid-base-tensor-layout",
        "pinned-artifact-integrity-failed",
        "missing-mtp-weights",
        "trust-remote-code-required",
        "unsupported-quant-bits",
        "missing-model-weights",
    }
)

_FORBIDDEN_MESSAGE_PHRASES = (
    "--unsafe-force-unverified",
    "no trunk weights are loadable",
    "repair it with forge",
)


def validate_official_pack_verdict(
    entry: CatalogModel,
    inspection: dict[str, Any],
) -> list[str]:
    """Return all preflight contract violations for one official catalog pack."""

    violations: list[str] = []
    compat = inspection.get("compatibility")
    if not isinstance(compat, dict) or not compat:
        return ["missing compatibility verdict"]

    tier = compat.get("tier")
    can_run = compat.get("can_run")
    unsafe_force_required = compat.get("unsafe_force_required")
    runtime_compat = compat.get("runtime_compatibility")
    exit_code = compat.get("exit_code")
    support_level = compat.get("support_level")
    mtp_supported = compat.get("mtp_supported")
    supported = compat.get("supported")
    message = str(compat.get("message") or "")
    lowered_message = message.lower()

    if can_run is not True:
        violations.append(f"can_run={can_run!r} (expected True)")
    if unsafe_force_required is True:
        violations.append("unsafe_force_required=True (official pack flagged unsafe)")
    if runtime_compat in _FORBIDDEN_RUNTIME_COMPATIBILITIES:
        violations.append(f"forbidden runtime_compatibility={runtime_compat!r}")
    if not entry.ar_only and runtime_compat == "native-ar-only-mtp-unsupported":
        violations.append(
            "runtime_compatibility='native-ar-only-mtp-unsupported' on MTP pack"
        )
    for phrase in _FORBIDDEN_MESSAGE_PHRASES:
        if phrase in lowered_message:
            violations.append(f"message contains forbidden phrase {phrase!r}: {message}")

    if entry.ar_only:
        if tier != TIER_AR_ONLY:
            violations.append(f"tier={tier!r} (expected {TIER_AR_ONLY!r})")
        if exit_code != EXIT_VERIFIED:
            violations.append(f"exit_code={exit_code!r} (expected {EXIT_VERIFIED})")
    elif entry.id in QUALIFICATION_PENDING_OFFICIAL_IDS:
        if tier != TIER_FAMILY_COMPATIBLE_UNVERIFIED:
            violations.append(
                f"tier={tier!r} (expected {TIER_FAMILY_COMPATIBLE_UNVERIFIED!r})"
            )
        if support_level != SUPPORT_QUALIFICATION_PENDING:
            violations.append(
                f"support_level={support_level!r} "
                f"(expected {SUPPORT_QUALIFICATION_PENDING!r})"
            )
        if exit_code != EXIT_VERIFIED:
            violations.append(f"exit_code={exit_code!r} (expected {EXIT_VERIFIED})")
        if mtp_supported != "yes":
            violations.append(f"mtp_supported={mtp_supported!r} (expected 'yes')")
    elif entry.id in USER_PROMOTED_LEGACY_OFFICIAL_IDS:
        if tier != TIER_ARCH_COMPATIBLE_UNVERIFIED:
            violations.append(
                f"tier={tier!r} (expected {TIER_ARCH_COMPATIBLE_UNVERIFIED!r})"
            )
        if runtime_compat != "runtime-contract-unverified":
            violations.append(
                f"runtime_compatibility={runtime_compat!r} "
                "(expected 'runtime-contract-unverified')"
            )
        if unsafe_force_required is not False:
            violations.append(
                f"unsafe_force_required={unsafe_force_required!r} (expected False)"
            )
        mtp_info = inspection.get("mtp") or {}
        if not bool(mtp_info.get("exists")) or not bool(mtp_info.get("passes_tensor_gate")):
            violations.append(
                f"legacy promoted pack failed MTP inspection: {mtp_info!r}"
            )
    else:
        if tier != TIER_VERIFIED:
            violations.append(f"tier={tier!r} (expected {TIER_VERIFIED!r})")
        if supported is not True:
            violations.append(f"supported={supported!r} (expected True)")
        if exit_code != EXIT_VERIFIED:
            violations.append(f"exit_code={exit_code!r} (expected {EXIT_VERIFIED})")
        if mtp_supported != "yes":
            violations.append(f"mtp_supported={mtp_supported!r} (expected 'yes')")

    return violations


def audit_catalog(
    *,
    not_yet_published: Iterable[str] = (),
    inspect_fn: Callable[[str], Any] | None = None,
) -> tuple[list[tuple[CatalogModel, dict[str, Any], list[str]]], int]:
    """Run ``inspect_model`` + verdict checks across ``OFFICIAL_CATALOG``."""

    if inspect_fn is None:
        from mtplx.artifacts import inspect_model

        inspect_fn = inspect_model

    unpublished = set(not_yet_published)
    rows: list[tuple[CatalogModel, dict[str, Any], list[str]]] = []
    failures = 0

    for entry in OFFICIAL_CATALOG:
        repo = entry.hf_model_id
        try:
            raw = inspect_fn(repo)
            payload = raw.to_dict() if hasattr(raw, "to_dict") else dict(raw)
        except Exception as exc:
            if repo in unpublished:
                rows.append(
                    (
                        entry,
                        {"compatibility": {"tier": "not-yet-published", "can_run": None}},
                        [],
                    )
                )
                continue
            failures += 1
            rows.append((entry, {}, [f"inspect_model raised: {exc}"]))
            continue

        violations = validate_official_pack_verdict(entry, payload)
        if violations:
            failures += 1
        rows.append((entry, payload, violations))

    return rows, failures


def main(argv: list[str] | None = None) -> int:
    from scripts.model_release_policy import add_not_yet_published_argument

    parser = argparse.ArgumentParser(description=__doc__)
    add_not_yet_published_argument(parser)
    args = parser.parse_args(argv)

    rows, failures = audit_catalog(not_yet_published=args.not_yet_published)
    for entry, payload, violations in rows:
        compat = payload.get("compatibility") or {}
        tier = compat.get("tier") or "error"
        can_run = compat.get("can_run")
        rc = compat.get("runtime_compatibility")
        status = "FAIL" if violations else "OK  "
        print(
            f"[{status}] {entry.id:38s} | {entry.hf_model_id:54s} | "
            f"tier={tier} can_run={can_run} rc={rc}"
        )
        for violation in violations:
            print(f"       -> {violation}")

    total = len(rows)
    if failures:
        print(
            f"\nFAILED: {failures}/{total} official catalog pack(s) violated preflight invariants.",
            file=sys.stderr,
        )
        return 1
    print(f"\nPASSED: {total}/{total} official catalog packs satisfy preflight invariants.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
