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
QUALIFICATION_PENDING_OFFICIAL_IDS = frozenset({"flash-next-optimized-quality"})

#: Official packs verified by native family gate + first-load smoke (no fake mtplx_runtime.json).
FAMILY_GATED_OFFICIAL_IDS = frozenset(
    {
        "inkling2-mini-bare-speed-v2",
        "inkling2-mini-optimized-speed-v2",
    }
)

#: May-2026 preview packs explicitly promoted by founder decision (#98).
#: Verification stays a non-blocking label, while MTP inspection must still pass.
USER_PROMOTED_LEGACY_OFFICIAL_IDS = frozenset(
    {"optimized-quality", "optimized-quality-fp16"}
)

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


def _non_bool_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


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

    raw_vision = inspection.get("vision")
    vision = raw_vision if isinstance(raw_vision, dict) else {}
    if entry.vision_required:
        expected_count = _non_bool_int(entry.expected_vision_tensors)
        expected_dtypes = {
            str(d).upper() for d in (entry.expected_vision_dtypes or ()) if str(d).strip()
        }
        if expected_count is None or expected_count <= 0:
            violations.append(
                f"Law 1 vision violation: {entry.id} marks vision_required=True without a "
                f"positive expected_vision_tensors count ({entry.expected_vision_tensors!r})"
            )
        if not expected_dtypes:
            violations.append(
                f"Law 1 vision violation: {entry.id} marks vision_required=True without "
                "expected_vision_dtypes"
            )
        if vision.get("declared") is not True:
            violations.append(
                f"Law 1 vision violation: {entry.id} must carry a vision tower, "
                "but config.json stripped/omitted vision_config"
            )
        if vision.get("preprocessor_config") is not True:
            violations.append(
                f"Law 1 vision violation: {entry.id} is missing image processor metadata "
                f"(preprocessor_config={vision.get('preprocessor_config')!r})"
            )
        if vision.get("capable") is not True:
            violations.append(
                f"Law 1 vision violation: {entry.id} vision is not capable "
                f"(tower_tensors={vision.get('tower_tensors')!r}, "
                f"expected={entry.expected_vision_tensors!r}, "
                f"missing_expected_count={vision.get('missing_expected_count')!r}, "
                f"preprocessor_config={vision.get('preprocessor_config')!r}, "
                f"header_error={vision.get('header_error')!r})"
            )
        if vision.get("header_verified") is not True:
            violations.append(
                f"Law 1 vision violation: {entry.id} vision safetensors shard header "
                f"was not verified (header_error={vision.get('header_error')!r})"
            )
        if vision.get("header_error"):
            violations.append(
                f"Law 1 vision violation: {entry.id} vision header error: {vision.get('header_error')}"
            )
        config_expected = _non_bool_int(vision.get("expected_tower_tensors"))
        if expected_count is not None and (
            config_expected is None or config_expected < expected_count
        ):
            violations.append(
                f"Law 1 vision violation: {entry.id} vision_config implies "
                f"expected_tower_tensors={vision.get('expected_tower_tensors')!r} "
                f"(expected at least {expected_count})"
            )
        observed_tensors = _non_bool_int(vision.get("tower_tensors"))
        if expected_count is not None and (
            observed_tensors is None or observed_tensors < expected_count
        ):
            violations.append(
                f"Law 1 vision violation: {entry.id} has {vision.get('tower_tensors')!r} "
                f"vision tower tensors (expected at least {expected_count})"
            )
        index_tensors = _non_bool_int(vision.get("index_tower_tensors"))
        if expected_count is not None and (
            index_tensors is None or index_tensors < expected_count
        ):
            violations.append(
                f"Law 1 vision violation: {entry.id} weight index lists "
                f"{vision.get('index_tower_tensors')!r} vision tower tensors "
                f"(expected at least {expected_count})"
            )
        missing_count = _non_bool_int(vision.get("missing_expected_count"))
        missing_keys = vision.get("missing_expected_keys") or ()
        if missing_count is None or missing_count != 0 or bool(missing_keys):
            violations.append(
                f"Law 1 vision violation: {entry.id} is missing "
                f"{vision.get('missing_expected_count')!r} expected vision tower keys "
                f"(sample={vision.get('missing_expected_keys')!r})"
            )
        if expected_dtypes:
            observed_dtypes = {
                str(d).upper() for d in (vision.get("dtypes") or ()) if str(d).strip()
            }
            if not observed_dtypes:
                violations.append(
                    f"Law 1 vision violation: {entry.id} reported no vision tensor dtypes "
                    f"(expected subset of {sorted(expected_dtypes)!r})"
                )
            elif not observed_dtypes.issubset(expected_dtypes):
                violations.append(
                    f"Law 1 vision violation: {entry.id} vision tower dtypes "
                    f"{sorted(observed_dtypes)!r} outside expected "
                    f"{sorted(expected_dtypes)!r}"
                )
    elif bool(vision.get("declared")) and (
        vision.get("capable") is not True
        or vision.get("header_verified") is not True
        or bool(vision.get("header_error"))
    ):
        violations.append(
            "Law 1 vision violation: vision_config declared but vision is not capable "
            f"(tower_tensors={vision.get('tower_tensors')!r}, "
            f"preprocessor_config={vision.get('preprocessor_config')!r}, "
            f"header_verified={vision.get('header_verified')!r}, "
            f"header_error={vision.get('header_error')!r})"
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
    elif entry.id in FAMILY_GATED_OFFICIAL_IDS:
        # Minimum floor: native family gate (first-load auto-smoke, no fake
        # mtplx_runtime.json) OR upgraded to verified once a contract is published.
        if not is_verified:
            if tier != TIER_FAMILY_COMPATIBLE_UNVERIFIED:
                violations.append(
                    f"tier={tier!r} (expected {TIER_FAMILY_COMPATIBLE_UNVERIFIED!r} or {TIER_VERIFIED!r})"
                )
            if supported is not True:
                violations.append(f"supported={supported!r} (expected True)")
            if runtime_compat != "native-family-gated":
                violations.append(
                    f"runtime_compatibility={runtime_compat!r} "
                    "(expected 'native-family-gated')"
                )
            if support_level != "native-family-auto-smoke":
                violations.append(
                    f"support_level={support_level!r} "
                    "(expected 'native-family-auto-smoke')"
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


def audit_catalog(
    *,
    entries: Iterable[CatalogModel] | None = None,
    not_yet_published: Iterable[str] = (),
    inspect_fn: Callable[[str], Any] | None = None,
    strict_law1: bool = True,
) -> tuple[list[tuple[CatalogModel, dict[str, Any], list[str]]], int]:
    """Run ``inspect_model`` + strict Law 1 verdict checks across ``OFFICIAL_CATALOG``.

    ``strict_law1`` is retained for caller compatibility; Law 1 vision invariants
    are enforced unconditionally with zero allowlist exceptions.
    """
    _ = strict_law1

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
            "Retained for compatibility; Law 1 vision invariants are enforced "
            "strictly for every official catalog pack by default."
        ),
    )
    args = parser.parse_args(argv)

    rows, failures = audit_catalog(
        not_yet_published=args.not_yet_published,
        strict_law1=True,
    )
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
