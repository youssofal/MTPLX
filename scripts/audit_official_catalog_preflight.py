#!/usr/bin/env python3
"""Audit official catalog preflight verdicts against local runtime rules and live HF metadata.

Sister to ``scripts/audit_catalog_sizes.py``. Fails non-zero if any official
catalog pack fails Hugging Face preflight, asks the user for
``--unsafe-force-unverified``, reports ``needs-grafting`` / broken MTP, or
drops below its expected verification contract.
"""

from __future__ import annotations

import argparse
import re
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
QUALIFICATION_PENDING_OFFICIAL_IDS = frozenset(
    {
        "flash-next-optimized-quality",
        # Both live Qwen 4 35B-A3B Optimized Quality runtime contracts still carry
        # exactness_baseline status pending_full_load. A verified contract also
        # passes, so publishing the measured stamp needs no change here.
        "qwen4-35b-a3b-optimized-quality",
        "qwen4-35b-a3b-optimized-quality-fp16",
    }
)

#: May-2026 preview packs explicitly promoted by founder decision (#98).
#: Verification stays a non-blocking label, while MTP inspection must still pass.
USER_PROMOTED_LEGACY_OFFICIAL_IDS = frozenset(
    {"optimized-quality", "optimized-quality-fp16"}
)

#: Narrow, explicit debt allowlist for ALREADY-PUBLISHED live Hugging Face repos
#: that predate Law 1 vision enforcement and require a fresh HF weight upload.
#: NEVER silently hide these in model_catalog.py: catalog entries declare their
#: true Law 1 contract, default audit logs loud [WARN][LAW1_DEBT] lines ONLY
#: when the observed state matches the exact known debt below, and --strict-law1
#: fails on every entry in this table.
KNOWN_LIVE_HF_VISION_DEBT: dict[str, dict[str, str]] = {
    "qwen35-4b-optimized-speed": {
        "repo_id": "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed",
        "kind": "missing_vision_tower",
        "reason": "live HF repo currently lacks vision_config and 297 BF16 vision tensors (requires re-upload)",
    },
    "qwen35-4b-optimized-quality": {
        "repo_id": "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Quality",
        "kind": "missing_vision_tower",
        "reason": "live HF repo currently lacks vision_config and 297 BF16 vision tensors (requires re-upload)",
    },
    "qwen35-9b-optimized-speed-fp16": {
        "repo_id": "Youssofal/Qwen3.5-9B-MTPLX-Optimized-Speed-FP16",
        "kind": "missing_vision_tower",
        "reason": "live HF repo currently lacks vision_config and 333 F16 vision tensors (requires re-upload)",
    },
    "optimized-speed-v2": {
        "repo_id": "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed-V2",
        "kind": "missing_vision_tower",
        "reason": "live HF repo currently lacks vision_config and 333 BF16 vision tensors (requires re-upload)",
    },
    "gemma4-optimized-speed": {
        "repo_id": "Youssofal/Gemma4-MTPLX-Optimized-Speed",
        "kind": "missing_vision_tower",
        "reason": "live HF repo currently lacks the target vision_config and 356 BF16 vision tensors (requires re-upload)",
    },
    "qwen38-27b-bare-speed-fp16": {
        "repo_id": "Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed-FP16",
        "kind": "bf16_vision_tower_on_fp16_pack",
        "reason": "live HF FP16 repo currently ships BF16 vision tower tensors instead of F16 (requires FP16 cast + re-upload)",
    },
    "qwen38-27b-optimized-speed-fp16": {
        "repo_id": "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed-FP16",
        "kind": "bf16_vision_tower_on_fp16_pack",
        "reason": "live HF FP16 repo currently ships BF16 vision tower tensors instead of F16 (requires FP16 cast + re-upload)",
    },
    "qwen38-27b-optimized-quality-fp16": {
        "repo_id": "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality-FP16",
        "kind": "bf16_vision_tower_on_fp16_pack",
        "reason": "live HF FP16 repo currently ships BF16 vision tower tensors instead of F16 (requires FP16 cast + re-upload)",
    },
}

_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_NON_404_STATUS_RE = re.compile(r"\b(401|403|429|500|502|503|504)\b")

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


def _is_mtp_sidecar_entry(name: str) -> bool:
    text = str(name).strip()
    while text.startswith("./"):
        text = text[2:]
    text = text.lstrip("/")
    if text == "mtp/weights.safetensors":
        return True
    return text.rsplit("/", 1)[-1] in {"mtp.safetensors", "model-mtp.safetensors"}


_PAIR_TOKENIZER_FILENAMES = frozenset(
    {
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "spiece.model",
        "vocab.json",
    }
)

_FILE_404_CLASS_NAMES = frozenset(
    {
        "HFMissingArtifactFileError",
        "EntryNotFoundError",
        "RemoteEntryNotFoundError",
        "LocalEntryNotFoundError",
        "FileNotFoundError",
    }
)


def _exception_http_status_code(exc: BaseException) -> int | None:
    """Return the first HTTP status code attached to ``exc`` or its cause chain."""
    seen: set[int] = set()
    cursor: BaseException | None = exc
    while cursor is not None and id(cursor) not in seen:
        seen.add(id(cursor))
        for raw in (
            getattr(getattr(cursor, "response", None), "status_code", None),
            getattr(cursor, "status_code", None),
            getattr(cursor, "code", None),
        ):
            if isinstance(raw, int) and not isinstance(raw, bool) and 100 <= raw <= 599:
                return raw
        cursor = cursor.__cause__ or cursor.__context__
    return None


def _is_confirmed_repo_not_found(exc: BaseException) -> bool:
    """True only when ``exc`` confirms the HF repository itself is absent (HTTP 404).

    Never treats HTTP 401/403 auth/gated errors, file-level 404s (e.g. an
    existing repo missing ``config.json``), or transient/server errors as an
    unpublished repository.
    """
    from mtplx.artifacts import HFMissingArtifactFileError, HFRepositoryNotFoundError

    if isinstance(exc, HFMissingArtifactFileError):
        return False

    # Check HTTP status BEFORE RepositoryNotFoundError / GatedRepoError:
    # HF Hub raises RepositoryNotFoundError with HTTP 401/403 on auth failures
    # or private repos, and GatedRepoError is an access error, NEVER 404.
    status_code = _exception_http_status_code(exc)
    if status_code is not None and status_code != 404:
        return False

    text = str(exc).lower()
    if _NON_404_STATUS_RE.search(text):
        return False
    if any(
        auth_or_transient in text
        for auth_or_transient in (
            "unauthorized",
            "forbidden",
            "gatedrepoerror",
            "gated repo",
            "access to model",
            "cannot access gated",
            "invalid username or password",
            "invalid token",
            "timeout",
            "timed out",
            "connection",
            "temporary failure",
            "rate limit",
        )
    ):
        return False

    # Explicitly reject file-level 404s before inspecting exception types.
    if any(
        file_marker in text
        for file_marker in (
            "entry not found",
            "entrynotfounderror",
            "missing config.json",
            "config.json unavailable",
            "config.json not found",
            "file not found",
            "not found in existing repository",
            "in existing repository",
        )
    ):
        return False

    try:
        from huggingface_hub.errors import (
            EntryNotFoundError,
            GatedRepoError,
            LocalEntryNotFoundError,
            RemoteEntryNotFoundError,
            RepositoryNotFoundError,
        )

        if isinstance(
            exc,
            (
                EntryNotFoundError,
                RemoteEntryNotFoundError,
                LocalEntryNotFoundError,
                GatedRepoError,
            ),
        ):
            return False
        if isinstance(exc, RepositoryNotFoundError):
            return status_code == 404 if status_code is not None else True
    except Exception:
        pass

    if isinstance(exc, HFRepositoryNotFoundError):
        return True

    exc_type_name = type(exc).__name__
    if exc_type_name in _FILE_404_CLASS_NAMES or exc_type_name == "GatedRepoError":
        return False
    if exc_type_name == "RepositoryNotFoundError":
        return status_code == 404 if status_code is not None else True

    if isinstance(status_code, int):
        # status_code is guaranteed == 404 here; require repo-not-found confirmation.
        return any(
            marker in text
            for marker in (
                "repository not found",
                "repo not found",
                "repositorynotfounderror",
            )
        )

    return any(
        marker in text
        for marker in (
            "repository not found",
            "repo not found",
            "repositorynotfounderror",
        )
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

    # Release preflight must pin every remote HF inspection to a real immutable
    # 40-hex commit SHA (fail closed on timeout or unresolved revision).
    if inspection.get("source", "hf") == "hf":
        resolved_rev = inspection.get("resolved_revision")
        if not (isinstance(resolved_rev, str) and _COMMIT_SHA_RE.fullmatch(resolved_rev.strip())):
            violations.append(
                f"missing or non-immutable resolved_revision={resolved_rev!r} "
                "(release preflight requires a 40-hex commit SHA)"
            )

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

    # Artifact completeness invariants: every official pack must carry
    # non-empty trunk weight shards, no missing indexed shards, actual MTP
    # head evidence (or assistant-pair weights) when non-AR, and intact vision
    # tower + processor metadata whenever vision_config is declared (Law 1).
    model_files = [str(name) for name in (inspection.get("model_files") or ())]
    repo_files = [str(name) for name in (inspection.get("repo_files") or ())]
    sidecars = inspection.get("sidecars") or {}
    is_assistant_pair = (
        runtime_compat == "assistant-pair-native"
        or bool(sidecars.get("mtplx_pair.json"))
        or "mtplx_pair.json" in repo_files
    )
    missing_index_shards = list(inspection.get("missing_index_shards") or ())
    if missing_index_shards:
        violations.append(
            f"weight index references missing shard(s): {missing_index_shards!r}"
        )

    if is_assistant_pair:
        gemma4_pair = inspection.get("gemma4_pair")
        if (
            isinstance(gemma4_pair, dict)
            and isinstance(gemma4_pair.get("target"), dict)
            and isinstance(gemma4_pair.get("assistant"), dict)
        ):
            for half_name in ("target", "assistant"):
                half = gemma4_pair[half_name]
                if not half.get("config_exists"):
                    violations.append(
                        f"assistant-pair pack missing {half_name}/config.json"
                    )
                if not half.get("has_tokenizer"):
                    violations.append(
                        f"assistant-pair pack missing tokenizer files under {half_name}/"
                    )
                half_missing = list(half.get("missing_index_shards") or ())
                if half_missing:
                    violations.append(
                        f"assistant-pair {half_name}/ index references missing shard(s): {half_missing!r}"
                    )
                half_shards = [
                    str(s)
                    for s in (half.get("weight_shards") or ())
                    if str(s).endswith(".safetensors")
                ]
                if not half_shards:
                    violations.append(
                        f"assistant-pair pack has no complete {half_name}/*.safetensors weights"
                    )
                if half.get("index_error"):
                    violations.append(
                        f"assistant-pair {half_name}/ index error: {half.get('index_error')}"
                    )
                if not half.get("complete"):
                    violations.append(
                        f"assistant-pair {half_name}/ half is incomplete: {half.get('issues') or half!r}"
                    )
            if not gemma4_pair.get("complete"):
                violations.append("assistant-pair pack gemma4_pair.complete is not True")
        else:
            all_names = set((*model_files, *repo_files))
            for half_name in ("target", "assistant"):
                prefix = f"{half_name}/"
                if f"{prefix}config.json" not in all_names:
                    violations.append(
                        f"assistant-pair pack missing {prefix}config.json"
                    )
                has_tok = any(
                    name.startswith(prefix)
                    and name[len(prefix) :] in _PAIR_TOKENIZER_FILENAMES
                    for name in all_names
                )
                if not has_tok:
                    violations.append(
                        f"assistant-pair pack missing tokenizer files under {prefix}"
                    )
                has_weights = any(
                    name.startswith(prefix) and name.endswith(".safetensors")
                    for name in all_names
                )
                if not has_weights:
                    violations.append(
                        f"assistant-pair pack has no {prefix}*.safetensors weights"
                    )
    else:
        trunk_shards = [
            name
            for name in model_files
            if name.endswith(".safetensors") and not _is_mtp_sidecar_entry(name)
        ]
        if not trunk_shards:
            violations.append("pack has zero trunk weight shards (model_files is empty)")

    if not entry.ar_only and not is_assistant_pair:
        mtp_info = inspection.get("mtp") or {}
        if mtp_info.get("error"):
            violations.append(f"MTP sidecar inspection error: {mtp_info['error']}")
        if not bool(mtp_info.get("exists")):
            violations.append(f"missing required MTP head/sidecar: {mtp_info!r}")
        elif not bool(mtp_info.get("passes_tensor_gate")) or int(mtp_info.get("tensor_count") or 0) <= 0:
            violations.append(
                f"MTP head failed tensor gate: {mtp_info!r}"
            )

    vision = inspection.get("vision") or {}
    if entry.vision_required:
        if not bool(vision.get("declared")):
            violations.append(
                f"Law 1 vision violation: {entry.id} must carry a vision tower, "
                "but config.json stripped/omitted vision_config"
            )
        if not bool(vision.get("capable")):
            violations.append(
                f"Law 1 vision violation: {entry.id} vision is not capable "
                f"(tower_tensors={vision.get('tower_tensors')!r}, "
                f"expected={entry.expected_vision_tensors!r}, "
                f"missing_expected_count={vision.get('missing_expected_count')!r}, "
                f"preprocessor_config={vision.get('preprocessor_config')!r}, "
                f"header_error={vision.get('header_error')!r})"
            )
        if not bool(vision.get("header_verified")):
            violations.append(
                f"Law 1 vision violation: {entry.id} vision safetensors shard header "
                f"was not verified (header_error={vision.get('header_error')!r})"
            )
        if vision.get("header_error"):
            violations.append(
                f"Law 1 vision violation: {entry.id} vision header error: {vision.get('header_error')}"
            )
        observed_tensors = int(vision.get("tower_tensors") or 0)
        if (
            entry.expected_vision_tensors is not None
            and observed_tensors < entry.expected_vision_tensors
        ):
            violations.append(
                f"Law 1 vision violation: {entry.id} has {observed_tensors} vision tower "
                f"tensors (expected at least {entry.expected_vision_tensors})"
            )
        if (
            "index_tower_tensors" in vision
            and entry.expected_vision_tensors is not None
            and int(vision.get("index_tower_tensors") or 0) < entry.expected_vision_tensors
        ):
            violations.append(
                f"Law 1 vision violation: {entry.id} weight index lists "
                f"{int(vision.get('index_tower_tensors') or 0)} vision tower tensors "
                f"(expected at least {entry.expected_vision_tensors})"
            )
        if int(vision.get("missing_expected_count") or 0) > 0:
            violations.append(
                f"Law 1 vision violation: {entry.id} is missing "
                f"{vision.get('missing_expected_count')} expected vision tower keys "
                f"(sample={vision.get('missing_expected_keys')!r})"
            )
        if entry.expected_vision_dtypes:
            observed_dtypes = {
                str(d).upper() for d in (vision.get("dtypes") or ()) if str(d).strip()
            }
            if not observed_dtypes:
                violations.append(
                    f"Law 1 vision violation: {entry.id} reported no vision tensor dtypes "
                    f"(expected subset of {sorted(entry.expected_vision_dtypes)!r})"
                )
            elif not observed_dtypes.issubset(entry.expected_vision_dtypes):
                violations.append(
                    f"Law 1 vision violation: {entry.id} vision tower dtypes "
                    f"{sorted(observed_dtypes)!r} outside expected "
                    f"{sorted(entry.expected_vision_dtypes)!r}"
                )
    elif bool(vision.get("declared")) and not bool(vision.get("capable")):
        violations.append(
            "Law 1 vision violation: vision_config declared but vision is not capable "
            f"(tower_tensors={vision.get('tower_tensors')!r}, "
            f"preprocessor_config={vision.get('preprocessor_config')!r})"
        )

    is_verified = (
        tier == TIER_VERIFIED
        and supported is True
        and exit_code == EXIT_VERIFIED
        and mtp_supported == "yes"
    )

    if entry.ar_only:
        if tier != TIER_AR_ONLY:
            violations.append(f"tier={tier!r} (expected {TIER_AR_ONLY!r})")
        if exit_code != EXIT_VERIFIED:
            violations.append(f"exit_code={exit_code!r} (expected {EXIT_VERIFIED})")
    elif entry.id in QUALIFICATION_PENDING_OFFICIAL_IDS:
        # Minimum floor: qualification-pending OR upgraded to verified passes.
        if not is_verified:
            if tier != TIER_FAMILY_COMPATIBLE_UNVERIFIED:
                violations.append(
                    f"tier={tier!r} (expected {TIER_FAMILY_COMPATIBLE_UNVERIFIED!r} or {TIER_VERIFIED!r})"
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
        # Minimum floor: user-promoted legacy OR upgraded to verified passes.
        if not is_verified:
            if tier != TIER_ARCH_COMPATIBLE_UNVERIFIED:
                violations.append(
                    f"tier={tier!r} (expected {TIER_ARCH_COMPATIBLE_UNVERIFIED!r} or {TIER_VERIFIED!r})"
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


def partition_known_live_law1_debt(
    entry: CatalogModel,
    inspection: dict[str, Any],
    violations: list[str],
) -> tuple[list[str], list[str]]:
    """Split ``violations`` into ``(remaining_failures, known_debt_warnings)``.

    ONLY downgrades violations matching an exact entry in
    ``KNOWN_LIVE_HF_VISION_DEBT`` AND matching that entry's exact documented
    live HF state. Any other repo, any non-vision violation, or any regression
    beyond the documented debt remains a hard failure.
    """
    debt = KNOWN_LIVE_HF_VISION_DEBT.get(entry.id)
    if debt is None or debt["repo_id"].casefold() != entry.hf_model_id.casefold():
        return list(violations), []

    vision = inspection.get("vision") or {}
    kind = debt["kind"]
    observed_dtypes = {
        str(d).upper() for d in (vision.get("dtypes") or ()) if str(d).strip()
    }

    if kind == "missing_vision_tower":
        matches_exact_debt = (
            not bool(vision.get("declared"))
            and int(vision.get("tower_tensors") or 0) == 0
            and int(vision.get("index_tower_tensors") or 0) == 0
            and vision.get("header_error") is None
        )
        if not matches_exact_debt:
            return list(violations), []
        remaining = [v for v in violations if not v.startswith("Law 1 vision violation:")]
        waived = [v for v in violations if v.startswith("Law 1 vision violation:")]
        if not waived:
            return remaining, []
        warnings = [
            f"[WARN][LAW1_DEBT] {entry.id} ({entry.hf_model_id}): {debt['reason']} "
            f"[expected >= {entry.expected_vision_tensors} {sorted(entry.expected_vision_dtypes)} tensors; "
            f"re-run with --strict-law1 to fail]"
        ]
        return remaining, warnings

    if kind == "bf16_vision_tower_on_fp16_pack":
        expected_count = int(entry.expected_vision_tensors or 0)
        matches_exact_debt = (
            bool(vision.get("declared"))
            and bool(vision.get("capable"))
            and bool(vision.get("header_verified"))
            and vision.get("header_error") is None
            and int(vision.get("missing_expected_count") or 0) == 0
            and int(vision.get("tower_tensors") or 0) >= expected_count
            and int(vision.get("index_tower_tensors") or 0) >= expected_count
            and observed_dtypes == {"BF16"}
        )
        if not matches_exact_debt:
            return list(violations), []
        remaining: list[str] = []
        waived_dtype = False
        for v in violations:
            if v.startswith("Law 1 vision violation:") and "vision tower dtypes" in v:
                waived_dtype = True
            else:
                remaining.append(v)
        if not waived_dtype:
            return remaining, []
        warnings = [
            f"[WARN][LAW1_DEBT] {entry.id} ({entry.hf_model_id}): {debt['reason']} "
            f"[observed={sorted(observed_dtypes)} expected={sorted(entry.expected_vision_dtypes)}; "
            f"re-run with --strict-law1 to fail]"
        ]
        return remaining, warnings

    return list(violations), []


def audit_catalog(
    *,
    entries: Iterable[CatalogModel] | None = None,
    not_yet_published: Iterable[str] = (),
    inspect_fn: Callable[[str], Any] | None = None,
    strict_law1: bool = False,
) -> tuple[list[tuple[CatalogModel, dict[str, Any], list[str]]], int]:
    """Run ``inspect_model`` + verdict checks across ``OFFICIAL_CATALOG``."""

    if inspect_fn is None:
        from mtplx.artifacts import inspect_model

        inspect_fn = inspect_model

    catalog_entries = list(OFFICIAL_CATALOG if entries is None else entries)
    unpublished = set(not_yet_published)
    rows: list[tuple[CatalogModel, dict[str, Any], list[str]]] = []
    failures = 0

    for entry in catalog_entries:
        repo = entry.hf_model_id
        try:
            raw = inspect_fn(repo)
            payload = raw.to_dict() if hasattr(raw, "to_dict") else dict(raw)
        except Exception as exc:
            if (repo in unpublished or entry.id in unpublished) and _is_confirmed_repo_not_found(exc):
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
        debt_warnings: list[str] = []
        if violations and not strict_law1:
            violations, debt_warnings = partition_known_live_law1_debt(
                entry, payload, violations
            )
        if debt_warnings:
            payload = {**payload, "law1_debt_warnings": debt_warnings}
        if violations:
            failures += 1
        rows.append((entry, payload, violations))

    return rows, failures


def main(argv: list[str] | None = None) -> int:
    from scripts.model_release_policy import add_not_yet_published_argument

    parser = argparse.ArgumentParser(description=__doc__)
    add_not_yet_published_argument(parser)
    parser.add_argument(
        "--strict-law1",
        action="store_true",
        help=(
            "Fail on all KNOWN_LIVE_HF_VISION_DEBT entries instead of logging "
            "[WARN][LAW1_DEBT] warnings."
        ),
    )
    args = parser.parse_args(argv)

    rows, failures = audit_catalog(
        not_yet_published=args.not_yet_published,
        strict_law1=bool(args.strict_law1),
    )
    debt_count = 0
    for entry, payload, violations in rows:
        compat = payload.get("compatibility") or {}
        tier = compat.get("tier") or "error"
        can_run = compat.get("can_run")
        rc = compat.get("runtime_compatibility")
        debt_warnings = list(payload.get("law1_debt_warnings") or ())
        if debt_warnings:
            debt_count += 1
        status = "FAIL" if violations else ("WARN" if debt_warnings else "OK  ")
        print(
            f"[{status}] {entry.id:38s} | {entry.hf_model_id:54s} | "
            f"tier={tier} can_run={can_run} rc={rc}"
        )
        for warning in debt_warnings:
            print(f"       {warning}")
        for violation in violations:
            print(f"       -> {violation}")

    total = len(rows)
    if failures:
        print(
            f"\nFAILED: {failures}/{total} official catalog pack(s) violated preflight invariants.",
            file=sys.stderr,
        )
        return 1
    if debt_count:
        print(
            f"\nPASSED WITH LAW 1 DEBT WARNINGS: {total}/{total} packs passed "
            f"({debt_count} known live HF vision debt warning(s); run with --strict-law1 to enforce)."
        )
    else:
        print(f"\nPASSED: {total}/{total} official catalog packs satisfy preflight invariants.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
