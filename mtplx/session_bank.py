"""Warm-prefix state reuse for MTPLX target prefill.

SessionBank is deliberately conservative in this first version: it stores
exact token-prefix entries in memory, restores cloned cache state into a fresh
runtime cache, then forwards only the suffix tokens. The benchmark gate compares
the warm result against a cold full prefill before any generation path uses it.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import logging
import math
import operator
import os
import sys
import threading
import time
import weakref
from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, Sequence

import mlx.core as mx
import numpy as np

from . import copied_text
from .cache_state import (
    CacheSnapshot,
    _clone_tree,
    _is_trimmable,
    _lazy_state_view,
    restore_boundary_aux_state,
    restore_cache,
    snapshot_boundary_aux_state,
    snapshot_cache,
    snapshot_cache_lazy_hybrid,
    snapshot_untrimmable_cache,
)
from .cache_bank.chat_save import REST_S, ChatSave, point_for_writing
from .cache_bank.codec import ColdEncodeInterrupted
from .checkpoint_anchors import (
    NEIGHBOUR_TOKENS,
    PARTING_MIN_TOKENS,
    AnchorPlan,
    budget_bytes_for,
    default_tail_backoff,
    first_answer_start,
    last_prompt_left_at,
    next_prompt_leaves_at,
    record_nbytes,
    retain_checkpoints,
    system_segment_end,
    user_turn_start,
)
from .runtime import MTPLXRuntime
from .token_ids import TokenTuple, as_token_tuple, token_id_bytes, token_numbers
from .runtime_options import block_prefix_restore_enabled
from .token_prefix import common_prefix_len


def _policy_uses_committed_history(policy: str | None) -> bool:
    """Mirror generation._mtp_history_uses_committed_cache exactly.

    (Normalization mirrors generation._normalize_mtp_history_policy: lower,
    strip, dashes to underscores, aliases full/lastwindow/window.)
    """
    normalized = (policy or "cycle").strip().lower().replace("-", "_")
    normalized = {
        "full": "committed",
        "lastwindow": "last_window",
        "window": "last_window",
    }.get(normalized, normalized)
    return normalized in {"committed", "last_window"}


def _entry_has_committed_mtp_history(entry: Any) -> bool:
    """Whether ``entry`` holds committed MTP history state in RAM (snapshot or live ref)."""
    return (
        getattr(entry, "mtp_history_snapshot", None) is not None
        or getattr(entry, "mtp_history_cache_ref", None) is not None
    )


def _committed_mtp_history_required(
    mtp_history_policy: str | None,
    require_mtp_history: bool | None = None,
) -> bool:
    """Whether a lookup requires committed MTP history on the restored entry."""
    if require_mtp_history is not None:
        return bool(require_mtp_history)
    return _policy_uses_committed_history(mtp_history_policy)


def _runtime_has_block_draft_ring(
    runtime: Any | None,
    tokens: tuple[int, ...],
) -> bool:
    """Whether ``runtime`` holds an in-memory block-draft context ring for ``tokens``."""
    target_len = len(tokens)
    if target_len <= 0 or runtime is None:
        return False
    store = getattr(runtime, "_mtplx_block_draft_ring_cache", None)
    return isinstance(store, Mapping) and store.get((target_len, hash(tokens))) is not None


def _entry_has_block_draft_ring(
    entry: Any,
    tokens: tuple[int, ...],
    runtime: Any | None = None,
) -> bool:
    """Whether an equal-length block-draft resume has a saved context ring for ``tokens``."""
    target_len = len(tokens)
    if target_len <= 0:
        return False
    if _runtime_has_block_draft_ring(runtime, tokens):
        return True
    try:
        from .block_draft.serve_loop import extract_ring_snapshot_from_entry

        return extract_ring_snapshot_from_entry(entry, target_len) is not None
    except Exception:
        return False


_RESTORE_IDENTITY_EXTRA_KEYS = frozenset(
    {
        "require_mtp_history",
        "require_block_draft_ring",
        "has_runtime_block_draft_ring",
    }
)


# Session-bank snapshot schema version (v3 / Contract C5):
# v2 = legacy v2.13 snapshots (implicit token-major KV, no compute-mode stamp)
# v3 = explicit BANK_SCHEMA_VERSION + execution_profile_digest capturing KV
#      layout (dim_major_v vs token_major vs tiered S-Mode) and immutable
#      compute mode (lossless / smode_std / smode_extreme). Mismatches trigger
#      a counted clean re-read rather than silently restoring corrupt state.
LEGACY_BANK_SCHEMA_VERSION: int = 2
BANK_SCHEMA_VERSION: int = 3

_FINGERPRINT_KEY_SCHEMA = "bsv"
_FINGERPRINT_KEY_PROFILE = "epd"
_FINGERPRINT_KEY_KV_LAYOUT = "kv_layout"
_FINGERPRINT_KEY_COMPUTE_MODE = "compute_mode"

# How every release keeps a chat unless S-Mode packs its rows. A name says nothing about it: 3.1.0 has no words for mode
# and layout, and with them 3.2 passed over every chat 3.1.0 had saved. The digest in the name tells the modes apart.
_PLAIN_COMPUTE_MODE = "lossless"
_PLAIN_KV_LAYOUT = "token_major"
_SPELLED_OUT = f";{_FINGERPRINT_KEY_COMPUTE_MODE}={_PLAIN_COMPUTE_MODE};{_FINGERPRINT_KEY_KV_LAYOUT}={_PLAIN_KV_LAYOUT};{_FINGERPRINT_KEY_PROFILE}="


def plain_name(fingerprint: str | None) -> str | None:
    """``fingerprint`` as a release writes it. The test builds between 3.1.0 and 3.2.0 spelled the plain mode and layout out."""

    return fingerprint.replace(_SPELLED_OUT, f";{_FINGERPRINT_KEY_PROFILE}=") if fingerprint else fingerprint


@dataclass(frozen=True)
class BankSnapshotHeader:
    """Versioned snapshot header & match identity for RAM and SSD bank entries."""

    bank_schema_version: int = BANK_SCHEMA_VERSION
    execution_profile_digest: str | None = None
    kv_layout: str | None = None
    compute_mode: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bank_schema_version": int(self.bank_schema_version),
            "execution_profile_digest": self.execution_profile_digest,
            "kv_layout": self.kv_layout,
            "compute_mode": self.compute_mode,
        }


def compute_execution_profile_digest(
    *,
    model_path: str = "",
    kv_layout: str = "token_major",
    compute_mode: str = "lossless",
    bank_schema_version: int = BANK_SCHEMA_VERSION,
    extra: dict[str, Any] | None = None,
) -> str:
    """Deterministic SHA-256 digest capturing KV layout, compute mode, and schema."""
    import json

    payload: dict[str, Any] = {
        "bank_schema_version": int(bank_schema_version),
        "model_path": str(model_path),
        "kv_layout": str(kv_layout or "token_major").strip().lower(),
        "compute_mode": str(compute_mode or "lossless").strip().lower(),
    }
    if extra:
        payload["extra"] = {str(k): extra[k] for k in sorted(extra)}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@functools.lru_cache(maxsize=512)
def parse_bank_header_from_fingerprint(
    fingerprint: str | None,
    *,
    default_schema_version: int = LEGACY_BANK_SCHEMA_VERSION,
) -> BankSnapshotHeader:
    """Extract versioned bank header tokens embedded in a policy_fingerprint string."""
    parts: dict[str, str] = {}
    for segment in str(fingerprint or "").split(";"):
        key, sep, value = segment.partition("=")
        if sep and key:
            parts[key.strip()] = value.strip()
    raw_ver = parts.get(_FINGERPRINT_KEY_SCHEMA)
    if raw_ver is not None:
        try:
            schema_ver = int(raw_ver)
        except (TypeError, ValueError):
            schema_ver = default_schema_version
    else:
        schema_ver = default_schema_version
    digest = parts.get(_FINGERPRINT_KEY_PROFILE) or None
    layout = parts.get(_FINGERPRINT_KEY_KV_LAYOUT) or None
    mode = parts.get(_FINGERPRINT_KEY_COMPUTE_MODE) or None
    if raw_ver is not None and digest is not None and layout is None and mode is None:
        layout, mode = _PLAIN_KV_LAYOUT, _PLAIN_COMPUTE_MODE
    return BankSnapshotHeader(
        bank_schema_version=schema_ver,
        execution_profile_digest=digest,
        kv_layout=layout,
        compute_mode=mode,
    )


def extract_bank_header(
    policy_fingerprint: str | None,
    *,
    metadata: Mapping[str, Any] | None = None,
    strict_v3: bool = False,
) -> BankSnapshotHeader:
    """Resolve effective v3 bank header from ``policy_fingerprint`` and optional metadata.

    Single canonical parser shared across RAM restores, SSD cold restores, and
    SSD exact/partial metadata probes (reads ``bsv``, ``epd``, ``kv_layout``,
    ``compute_mode`` via :func:`parse_bank_header_from_fingerprint`).
    """
    meta = metadata if isinstance(metadata, Mapping) else {}
    meta_schema = meta.get("bank_schema_version")
    fp_source = (
        policy_fingerprint
        if policy_fingerprint is not None
        else meta.get("policy_fingerprint")
    )
    default_schema = (
        int(meta_schema)
        if meta_schema is not None
        else (LEGACY_BANK_SCHEMA_VERSION if strict_v3 else BANK_SCHEMA_VERSION)
    )
    parsed = parse_bank_header_from_fingerprint(
        fp_source, default_schema_version=default_schema
    )
    record_schema = (
        int(meta_schema) if meta_schema is not None else int(parsed.bank_schema_version)
    )
    raw_digest = meta.get("execution_profile_digest") or parsed.execution_profile_digest
    raw_layout = meta.get("kv_layout") or parsed.kv_layout
    raw_mode = meta.get("compute_mode") or parsed.compute_mode
    return BankSnapshotHeader(
        bank_schema_version=record_schema,
        execution_profile_digest=str(raw_digest) if raw_digest is not None else None,
        kv_layout=str(raw_layout).strip().lower() if raw_layout is not None else None,
        compute_mode=str(raw_mode).strip().lower() if raw_mode is not None else None,
    )


def bank_header_mismatch_reason(
    policy_fingerprint: str | None,
    *,
    metadata: Mapping[str, Any] | None = None,
    expected_schema_version: int | None = None,
    execution_profile_digest: str | None = None,
    kv_layout: str | None = None,
    compute_mode: str | None = None,
    strict_v3: bool = False,
) -> str | None:
    """Validate a stamped bank header against expected v3 profile identity.

    Returns the canonical :class:`CacheMissReason` value on mismatch, or ``None``
    when compatible. Shared by RAM, cold-tier metadata probes, and full/near SSD
    restores so fingerprint stamp parsing never drifts.
    """
    if (
        expected_schema_version is None
        and execution_profile_digest is None
        and kv_layout is None
        and compute_mode is None
    ):
        return None
    eff_strict = bool(
        strict_v3
        or execution_profile_digest is not None
        or kv_layout is not None
        or compute_mode is not None
    )
    header = extract_bank_header(
        policy_fingerprint, metadata=metadata, strict_v3=eff_strict
    )
    if (
        expected_schema_version is not None
        and int(header.bank_schema_version) != int(expected_schema_version)
    ):
        return CacheMissReason.SCHEMA_VERSION_MISMATCH.value
    if (
        execution_profile_digest is not None
        and header.execution_profile_digest != str(execution_profile_digest)
    ):
        return CacheMissReason.PROFILE_DIGEST_MISMATCH.value
    if (
        kv_layout is not None
        and header.kv_layout != str(kv_layout).strip().lower()
    ):
        return CacheMissReason.PROFILE_DIGEST_MISMATCH.value
    if (
        compute_mode is not None
        and header.compute_mode != str(compute_mode).strip().lower()
    ):
        return CacheMissReason.PROFILE_DIGEST_MISMATCH.value
    return None


_MIXED_QSA_KV_LAYOUT = "mixed"


def _infer_qsa_payload_kv_layout(
    *,
    cache: Sequence[Any] | None = None,
    cache_snapshot: Any | None = None,
) -> str | None:
    """Return actual QSA KV layout (``'qsa_sym_int8'``, ``'token_major'``, or ``'mixed'``), or None."""
    cache_layout: str | None = None
    if cache is not None:
        qsa_layers = [
            entry
            for entry in cache
            # A chat that lives in a group's page pool has them too, and asking would copy it out.
            if entry is not None and hasattr(entry, "kv_i8")
            and (hasattr(type(entry), "bring_home") or hasattr(entry, "raw_keys"))
        ]
        if qsa_layers:
            packed = sum(
                1 for entry in qsa_layers if getattr(entry, "kv_i8", None) is not None
            )
            if packed == len(qsa_layers):
                cache_layout = "qsa_sym_int8"
            elif packed == 0:
                cache_layout = "token_major"
            else:
                return _MIXED_QSA_KV_LAYOUT
    snap_layout: str | None = None
    if cache_snapshot is not None:
        states = getattr(cache_snapshot, "states", None) or ()
        meta_states = getattr(cache_snapshot, "meta_states", None) or ()
        qsa_i8_found = False
        qsa_dense_found = False
        for idx, st in enumerate(states):
            meta = meta_states[idx] if idx < len(meta_states) else None
            if (
                isinstance(meta, (tuple, list))
                and len(meta) >= 2
                and str(meta[0]) == "qsa_sym_int8_v1"
            ):
                qsa_i8_found = True
            elif isinstance(st, (tuple, list)) and len(st) == 6:
                first = st[0]
                if hasattr(first, "dtype") and first.dtype == mx.int8:
                    qsa_i8_found = True
                elif getattr(st[4], "ndim", 0) == 3:
                    qsa_dense_found = True
            elif isinstance(st, (tuple, list)) and len(st) == 4:
                k_leaf, v_leaf, raw_leaf = st[0], st[1], st[2]
                if (
                    getattr(k_leaf, "ndim", 0) == 4
                    and getattr(v_leaf, "ndim", 0) == 4
                    and getattr(raw_leaf, "ndim", 0) == 3
                ):
                    qsa_dense_found = True
        if qsa_i8_found and qsa_dense_found:
            return _MIXED_QSA_KV_LAYOUT
        if qsa_i8_found:
            snap_layout = "qsa_sym_int8"
        elif qsa_dense_found:
            snap_layout = "token_major"
    if cache_layout is not None and snap_layout is not None and cache_layout != snap_layout:
        return _MIXED_QSA_KV_LAYOUT
    return cache_layout or snap_layout


def build_bank_policy_fingerprint(
    base_fingerprint: str | None = None,
    *,
    bank_schema_version: int | None = None,
    execution_profile_digest: str | None = None,
    kv_layout: str | None = None,
    compute_mode: str | None = None,
) -> str | None:
    """Compose ``policy_fingerprint`` carrying v3 schema & profile digest keys.

    Returns ``base_fingerprint`` unchanged when no v3 identity fields are given
    so legacy callers keep byte-identical fingerprint strings. Beside a digest
    the plain mode and layout stay unsaid (``plain_name``).
    """
    if (
        bank_schema_version is None
        and execution_profile_digest is None
        and kv_layout is None
        and compute_mode is None
    ):
        return base_fingerprint
    ordered: list[tuple[str, str]] = []
    seen: set[str] = set()
    v3_keys = {
        _FINGERPRINT_KEY_SCHEMA,
        _FINGERPRINT_KEY_PROFILE,
        _FINGERPRINT_KEY_KV_LAYOUT,
        _FINGERPRINT_KEY_COMPUTE_MODE,
    }
    if base_fingerprint:
        for segment in str(base_fingerprint).split(";"):
            if not segment:
                continue
            key, sep, value = segment.partition("=")
            if sep and key.strip() in v3_keys:
                continue
            if sep:
                ordered.append((key.strip(), value.strip()))
                seen.add(key.strip())
            else:
                ordered.append((segment, ""))
    if bank_schema_version is not None:
        ordered.append((_FINGERPRINT_KEY_SCHEMA, str(int(bank_schema_version))))
    if compute_mode is not None:
        ordered.append((_FINGERPRINT_KEY_COMPUTE_MODE, str(compute_mode).strip().lower()))
    if kv_layout is not None:
        ordered.append((_FINGERPRINT_KEY_KV_LAYOUT, str(kv_layout).strip().lower()))
    if execution_profile_digest is not None:
        ordered.append((_FINGERPRINT_KEY_PROFILE, str(execution_profile_digest).strip()))
    return plain_name(";".join(f"{k}={v}" if v != "" else k for k, v in ordered))


_DECODE_ONLY_FINGERPRINT_KEYS = frozenset(
    {
        "depth",
        "adaptive",
        "proposal_cache",
        "online_hidden",
        "generation_mode",
    }
)
_MTP_STATE_FINGERPRINT_KEYS = frozenset(
    {
        "draft_head",
        "mtp_history_policy",
    }
)
_V3_HEADER_FINGERPRINT_KEYS = frozenset(
    {
        _FINGERPRINT_KEY_SCHEMA,
        _FINGERPRINT_KEY_PROFILE,
        _FINGERPRINT_KEY_KV_LAYOUT,
        _FINGERPRINT_KEY_COMPUTE_MODE,
    }
)


def _strip_fingerprint_keys(
    fingerprint: str | None, drop_keys: frozenset[str]
) -> str | None:
    if fingerprint is None:
        return None
    raw = str(fingerprint)
    if "=" not in raw:
        return raw
    kept: list[str] = []
    for segment in raw.split(";"):
        if not segment:
            continue
        key, sep, _value = segment.partition("=")
        if sep and key.strip() in drop_keys:
            continue
        kept.append(segment)
    return ";".join(kept)


def derive_trunk_fingerprint(policy_fingerprint: str | None) -> str | None:
    """Derive the trunk-KV-only identity by stripping decode-only, MTP-only,
    and v3 snapshot header keys from a ``key=value;...`` policy fingerprint.

    Opaque fingerprints without ``=`` (e.g. ``"policy-A"``) are returned
    unchanged so exact string tests never collide.
    """
    return _strip_fingerprint_keys(
        policy_fingerprint,
        _DECODE_ONLY_FINGERPRINT_KEYS
        | _MTP_STATE_FINGERPRINT_KEYS
        | _V3_HEADER_FINGERPRINT_KEYS,
    )


def _decode_invariant_policy_fingerprint(
    policy_fingerprint: str | None,
) -> str | None:
    return _strip_fingerprint_keys(policy_fingerprint, _DECODE_ONLY_FINGERPRINT_KEYS)


def _has_decode_only_fingerprint_keys(fingerprint: str | None) -> bool:
    if not fingerprint or "=" not in fingerprint:
        return False
    for segment in str(fingerprint).split(";"):
        key, sep, _value = segment.partition("=")
        if sep and key.strip() in _DECODE_ONLY_FINGERPRINT_KEYS:
            return True
    return False


def _mtp_state_fingerprint(
    policy_fingerprint: str | None,
) -> tuple[tuple[str, str], ...]:
    if not policy_fingerprint or "=" not in policy_fingerprint:
        return ()
    parts: dict[str, str] = {}
    for segment in str(policy_fingerprint).split(";"):
        key, sep, value = segment.partition("=")
        if not sep:
            continue
        k = key.strip()
        if k not in _MTP_STATE_FINGERPRINT_KEYS:
            continue
        v = value.strip()
        if k == "mtp_history_policy" and v in _COMMITTED_CACHE_POLICIES:
            v = "committed"
        parts[k] = v
    return tuple(sorted(parts.items()))


def _entry_trunk_fingerprint(entry: Any) -> str | None:
    explicit = getattr(entry, "trunk_fingerprint", None)
    if explicit is not None:
        return str(explicit)
    return derive_trunk_fingerprint(getattr(entry, "policy_fingerprint", None))


def _evaluate_fingerprint_match(
    entry: Any,
    *,
    policy_fingerprint: str | None,
    trunk_fingerprint: str | None,
    mtp_history_policy: str | None,
    draft_head_identity: str | None,
) -> tuple[bool, bool]:
    """Check trunk KV and MTP state compatibility separately.

    Returns ``(trunk_ok, mtp_ok)``:
    - When ``trunk_fingerprint`` is provided, trunk KV + GDN state matches on
      ``trunk_fingerprint`` alone; differences in ``draft_head_identity``,
      ``mtp_history_policy``, or MTP-only fingerprint keys yield
      ``(True, False)`` so callers reuse trunk KV and reset only MTP state.
    - When ``trunk_fingerprint`` is ``None``, legacy strict checks apply for
      ``mtp_history_policy`` and ``draft_head_identity``, while purely
      decode-only keys (``depth``, ``adaptive``, ``proposal_cache``,
      ``online_hidden``, ``generation_mode``) inside ``policy_fingerprint``
      never invalidate trunk KV reuse.
    """
    if trunk_fingerprint is not None:
        entry_trunk = _entry_trunk_fingerprint(entry)
        lookup_trunk = str(trunk_fingerprint)
        if entry_trunk != lookup_trunk and (
            entry_trunk is None
            or _strip_fingerprint_keys(entry_trunk, _V3_HEADER_FINGERPRINT_KEYS)
            != _strip_fingerprint_keys(lookup_trunk, _V3_HEADER_FINGERPRINT_KEYS)
        ):
            return False, False
        mtp_policy_ok = mtp_history_policy is None or _mtp_history_policy_compatible(
            getattr(entry, "mtp_history_policy", None), mtp_history_policy
        )
        draft_head_ok = (
            draft_head_identity is None
            or getattr(entry, "draft_head_identity", None) == draft_head_identity
        )
        entry_fp = getattr(entry, "policy_fingerprint", None)
        mtp_fp_ok = (
            policy_fingerprint is None
            or entry_fp is None
            or _mtp_state_fingerprint(entry_fp)
            == _mtp_state_fingerprint(policy_fingerprint)
        )
        return True, bool(mtp_policy_ok and draft_head_ok and mtp_fp_ok)
    if mtp_history_policy is not None and not _mtp_history_policy_compatible(
        getattr(entry, "mtp_history_policy", None), mtp_history_policy
    ):
        return False, False
    if (
        draft_head_identity is not None
        and getattr(entry, "draft_head_identity", None) != draft_head_identity
    ):
        return False, False
    if policy_fingerprint is not None:
        entry_fp = plain_name(getattr(entry, "policy_fingerprint", None))
        if entry_fp != policy_fingerprint:
            if (
                entry_fp is None
                or entry_fp == ""
                or policy_fingerprint == ""
                or not (
                    _has_decode_only_fingerprint_keys(entry_fp)
                    or _has_decode_only_fingerprint_keys(policy_fingerprint)
                )
                or _decode_invariant_policy_fingerprint(entry_fp)
                != _decode_invariant_policy_fingerprint(policy_fingerprint)
            ):
                return False, False
    return True, True


def _restore_identity_compatible(
    entry: "SessionBankEntry",
    *,
    model_path: str | None,
    mtp_enabled: bool | None,
    hidden_variant: str | None,
    template_hash: str | None,
    mtp_history_policy: str | None,
    draft_head_identity: str | None,
    policy_fingerprint: str | None,
    trunk_fingerprint: str | None = None,
    bank_schema_version: int | None = None,
    execution_profile_digest: str | None = None,
    kv_layout: str | None = None,
    compute_mode: str | None = None,
) -> bool:
    """Mirror restore()'s identity gates (None parameter = wildcard)."""
    if model_path is not None and entry.model_path != str(model_path):
        return False
    if mtp_enabled is not None and bool(entry.mtp_enabled) != bool(mtp_enabled):
        return False
    if hidden_variant is not None and entry.hidden_variant != hidden_variant:
        return False
    if template_hash is not None and entry.template_hash != template_hash:
        return False
    if (
        bank_schema_version is not None
        and int(getattr(entry, "bank_schema_version", LEGACY_BANK_SCHEMA_VERSION))
        != int(bank_schema_version)
    ):
        return False
    if (
        execution_profile_digest is not None
        and getattr(entry, "execution_profile_digest", None) != execution_profile_digest
    ):
        return False
    if kv_layout is not None and getattr(entry, "kv_layout", None) != kv_layout:
        return False
    if compute_mode is not None and getattr(entry, "compute_mode", None) != compute_mode:
        return False
    trunk_ok, _mtp_ok = _evaluate_fingerprint_match(
        entry,
        policy_fingerprint=policy_fingerprint,
        trunk_fingerprint=trunk_fingerprint,
        mtp_history_policy=mtp_history_policy,
        draft_head_identity=draft_head_identity,
    )
    if not trunk_ok:
        return False
    return True


def _lazy_snapshot_enabled() -> bool:
    """Zero-copy KV snapshots at commit (kvcache-v2). Off-switch only."""
    raw = str(os.environ.get("MTPLX_SESSION_LAZY_SNAPSHOT", "1")).strip().lower()
    return raw not in {"0", "false", "off", "no"}


def _snapshot_settle_enabled() -> bool:
    """Idle-lane owner-copy settling of the lazy snapshot after a put.

    Motivation: every unevaluated snapshot view holds a reference to a
    live cache buffer, blocking donation, so the next turn's first write
    pays a full COW divergence copy (measured: first slice_update with an
    alias alive = 66 ms/GB + doubled memory; plain mx.eval of a
    full-range view ALIASES and releases nothing, so only owner copies
    decouple).

    DEFAULT OFF — falsified as a default by the 2026-08-30 phase-3 A/B
    (settle_on/settle_off x2, warm 91K turns): stall magnitude is
    dominated by idle-lane/SSD scheduling nondeterminism (the next
    request queues behind multi-GB cold encodes), and adding the settle
    copy to that lane produced the worst observed stall (27.6 s) instead
    of removing the class. Kept as an opt-in instrument; the structural
    fix for the stall class is the #391-style fixed-capacity banks (no
    per-turn multi-GB snapshot at all) plus a preemptible idle lane.
    """
    raw = str(os.environ.get("MTPLX_SESSION_SNAPSHOT_SETTLE", "0")).strip().lower()
    return raw not in {"0", "false", "off", "no"}


def _near_prefix_tiny_gap_limit() -> int:
    """Token gap treated as tokenizer-boundary drift (long-shipped tolerance)."""
    raw = os.environ.get("MTPLX_SESSION_NEAR_PREFIX_MAX_TOKEN_GAP")
    try:
        return max(0, int(str(raw).strip())) if raw is not None else 8
    except (TypeError, ValueError):
        return 8


def _boundary_true_restore_enabled() -> bool:
    """Fail-closed recurrent-boundary restores (kvcache-v2). Off-switch only.

    When ON, a sub-prefix restore of an entry whose model carries recurrent
    (non-trimmable) state requires a stored recurrent boundary at or below the
    match point; without one the entry is skipped instead of silently reusing
    recurrent state from a later boundary (the pre-v2 behavior that Desktop QA
    observed "degrading the visible answer").
    """
    raw = str(os.environ.get("MTPLX_SESSION_BOUNDARY_TRUE_RESTORE", "1")).strip().lower()
    return raw not in {"0", "false", "off", "no"}


SESSION_BANK_SHED_BOUNDARIES_ENV = "MTPLX_SESSION_BANK_SHED_BOUNDARIES"


def _shed_boundaries_enabled() -> bool:
    """Shed GDN boundary records to fit, instead of dropping the whole entry.

    THE BUG, measured 2026-09-01 (PR #391 receipts/ttft/control.json).
    A three-scenario TTFT screen on Qwen3.8 Flash-Next: a 19,022-token cold
    turn, the same conversation with the model's own reply appended (0.217 s
    visible TTFT, exact restore), and the same turn with the prior assistant
    message re-rendered -- which took **15.79 s, cached=0, cold, on all three
    repeats**. A 70x cliff on exactly the traffic shape the near-prefix lane
    exists for.

    The chain, from the receipt:

    * The bank auto-sized to its 1 GiB FLOOR ("session-bank budget: 1.0G total
      (auto: machine memory plan...), model weights 107.1G" -- the same
      resolution production gets on this box).
    * A 19K-token entry's base snapshot is ~711 MB. Its GDN boundary records
      cost ~87-101 MB EACH, and MTPLX_GDN_BOUNDARY_MAX is 8, so the boundary
      payload alone is ~700-810 MB.
    * ``put`` counts that payload into ``entry_nbytes`` and then refuses the
      ENTIRE entry: eviction_log shows ``skipped_oversized_snapshot`` at
      nbytes=1,398,321,776 and 1,520,850,304 against a 1,073,741,824 budget --
      while the same turn's boundary-LESS commit (710,255,120) was admitted.
    * So the bank only ever held boundary-less entries. The one survivor in the
      receipt reports ``gdn_boundaries: []``.
    * ``recurrent_boundary_at_or_below()`` returns None on such an entry, so
      ``_restore_near_prefix_prompt_state`` rejects every candidate
      (``boundary_not_better:0``), the request falls through to ``restore()``,
      the SSD lookup misses, and the response reports ``ssd_prefix_miss`` --
      which MASKS the real RAM-lane reason and is why this read as an SSD
      problem rather than an admission one.

    Boundary records are the *sheddable* part of an entry: they are pure
    acceleration, reconstructible by re-prefill, and an entry with FEWER
    boundaries still serves every restore an entry with none can. Dropping the
    entry to protect the budget therefore trades a 0.5 s restore for a 15.8 s
    cold prefill in order to save bytes it could have saved by keeping three
    fewer records.

    With shedding, the prompt-boundary entry is admitted with as many records
    as fit; ``put``'s existing ``prefix_donor`` inheritance then carries those
    records onto the generation-final commit, ``_supersede_contained_prefixes``
    collapses the pair (a boundary-carrying container legitimately dominates
    its contained prefixes), and the single entry the 1 GiB budget allows is a
    boundary-carrying one.

    Note the corollary: under this bug, raising MTPLX_GDN_BOUNDARY_MAX from 8 --
    the audit's "cheapest lever" -- makes things WORSE, because it enlarges the
    payload that triggers the refusal.

    Default OFF; read at SessionBank construction (see __init__) so one bank
    keeps one admission policy for its whole life and an A/B arm cannot drift
    mid-run.
    """
    raw = str(os.environ.get(SESSION_BANK_SHED_BOUNDARIES_ENV, "0")).strip().lower()
    return raw in {"1", "true", "yes", "on"}


SESSION_BANK_PROTECTED_TERMINAL_ENV = "MTPLX_SESSION_BANK_PROTECTED_TERMINAL"


def _protected_terminal_enabled() -> bool:
    """Protected-terminal eviction order.

    Two candidates compete under one byte ceiling -- the longer *matching
    terminal* (a banked turn that strictly extends the incoming prompt) and the
    shorter *input-prompt fallback* (the prompt itself, being published now).
    Publishing the fallback must never be what evicts the terminal that extends
    it: the terminal can serve every restore the fallback can (exact hits trim;
    boundary-true restores pick a boundary <= the matched point) plus the tail
    the fallback cannot, so trading it for the fallback strictly loses coverage.
    Keep the NEWEST such terminal, deliberately not letting length override
    insertion recency (``_newest_extending_entry``), and count the deflections
    (``protected_rejections``).

    This is an eviction ORDER change and nothing else. It adds no byte ceiling
    (effective_max_bytes() and the per-session cap already exist and are
    model-aware), no background work, and no idle lane -- see the phase-3
    falsification recorded at _snapshot_settle_enabled above and in commit
    b5fac4ac: on this box, adding work to the idle lane produced the WORST
    observed stall (27.6 s) across a warm 91K-turn A/B.

    Default OFF; read at SessionBank construction (see __init__), so one bank
    keeps one policy for its whole life and an A/B arm cannot drift mid-run.
    """
    raw = str(os.environ.get(SESSION_BANK_PROTECTED_TERMINAL_ENV, "0")).strip().lower()
    return raw in {"1", "true", "yes", "on"}


GIB = 1024**3
# Tool sessions store ~3 entries per turn (prompt-prefix commit, postcommit,
# generation-final); an 8-entry cap churned the whole bank every ~3 turns and
# pushed warm boundary-carrying entries to the SSD tier, which does not yet
# persist recurrent boundaries — the next divergent turn then fail-closed to
# a stale short prefix (#121, measured 2026-07-16). Memory stays bounded by
# max_bytes; the count cap only bounds scan cost.
DEFAULT_MAX_ENTRIES = 64
HIGH_MEMORY_MAX_ENTRIES = 64


def auto_max_entries(
    max_lanes: int | None = None,
    *,
    explicit_override: int | None = None,
) -> int:
    """Automatic RAM entry ceiling: ``>= max(64, 3 * max_lanes)``.

    Honors any explicit positive user override (including smaller caps).
    """
    if explicit_override is not None:
        resolved = int(explicit_override)
        if resolved < 1:
            raise ValueError("max_entries must be >= 1")
        return resolved
    lanes = max(1, int(max_lanes or 1))
    return max(int(DEFAULT_MAX_ENTRIES), 3 * lanes)


def _collect_mlx_arrays(node: Any, out: list[Any]) -> None:
    """The arrays of ``node``, for whoever has to evaluate them. A module's function and not a nested one: one that
    calls itself through its own closure keeps ``out``, arrays and all, until Python's collector comes by."""

    if isinstance(node, mx.array):
        out.append(node)
    elif isinstance(node, (list, tuple)):
        for item in node:
            _collect_mlx_arrays(item, out)
    elif isinstance(node, dict):
        for item in node.values():
            _collect_mlx_arrays(item, out)


def _copy_snapshot_tree_owned(value: Any, copy_leaf_fn: Callable[[Any], Any]) -> Any:
    if value is None:
        return None
    if isinstance(value, CacheSnapshot):
        return CacheSnapshot(
            states=_copy_snapshot_tree_owned(value.states, copy_leaf_fn),
            meta_states=_copy_snapshot_tree_owned(value.meta_states, copy_leaf_fn),
        )
    if isinstance(value, mx.array):
        owned = copy_leaf_fn(value)
        mx.eval(owned)
        return owned
    if isinstance(value, tuple):
        return tuple(_copy_snapshot_tree_owned(item, copy_leaf_fn) for item in value)
    if isinstance(value, list):
        return [_copy_snapshot_tree_owned(item, copy_leaf_fn) for item in value]
    if isinstance(value, dict):
        return {
            key: _copy_snapshot_tree_owned(item, copy_leaf_fn)
            for key, item in value.items()
        }
    return value


def _is_reply_fold_aux(aux_val: Any) -> bool:
    return isinstance(aux_val, Mapping) and bool(aux_val.get("reply_fold"))
# Flat fallbacks for a machine whose RAM cannot be detected and that has no
# memory plan. Every detected machine sizes the bank from the plan
# (engine_session.resolve_session_bank_max_bytes) and the per-session cap
# from the plan's play (resolve_session_bank_per_session_bytes), so raising
# these would only raise the gate on the one machine we know nothing about.
DEFAULT_MAX_BYTES = 24 * GIB
DEFAULT_PER_SESSION_MAX_BYTES = 8 * GIB
DEFAULT_IDLE_TTL_S = 60 * 60
DEFAULT_PREFIX_BLOCK_SIZE = 256
# ``SessionBank.learn_parting_place``: how far before the place its checkpoint stands (the next prompt may leave a few tokens
# earlier: another path in the same line), and how many places are remembered.
PARTING_MARGIN = 64
PARTING_PLACES_KEPT = 16
DEFAULT_BLOCK_PREFIX_MIN_MATCH_TOKENS = 512
DEFAULT_ACTIVE_SESSION_PIN_TTL_S = 600.0
DEFAULT_ANON_ACTIVE_SESSION_PIN_TTL_S = 60.0
DEFAULT_PER_SESSION_MAX_ENTRIES = 3
EVICT_LIVE_REF_CLEAR_CACHE_MIN_BYTES = 256 * 1024 * 1024
# A release writes a chat the SSD does not have yet before it lets go of it
# (release_sessions, write_out_before_release). A Mac's own SSD takes 0.86 GB/s
# of it, hashing included (#795), and 0.37 when the Mac is busy: of two chats of
# Flash-Next one was written a quarter of a second before the limit of half that
# speed (26 December 2026). A disk slower than this is given up on and the chat
# dropped, so none holds a request for half as long as reading the chat again.
RELEASE_WRITE_OUT_BYTES_PER_S = 340_000_000

# Every save writes the chat's newest recurrent states, 64 MB each on the 35B, and its next turn makes them old. 3.2.0
# saved a chat after every turn that left the engine half a second: 9 GB in seven minutes with five agents, on a Mac that
# had room for all of them. While the store has room a chat rests this long before the SSD gets it, which is what a crash
# or a power cut can cost. When the server stops, or memory wants its place, it is saved at once.
LONG_REST_S = 300.0
# A chat that never rests so long is saved this often, then in its first quiet moment.
LONGEST_UNSAVED_S = 1800.0
# From this part of what it may hold on the store is short of room: a chat may have to leave any moment, and is saved as
# soon as it rests (``REST_S``), so that it can go at once.
SHORT_OF_ROOM = 0.75
# A state this large costs minutes to prefill again, so the long rest that spares smaller states from write wear costs
# more than the write itself. 2027-01-02: a 6.9 GB live-ref state rested LONG_REST_S across turns that kept moving its
# window, and was then evicted without ever reaching the drive — the next request re-prefilled all of it.
LARGE_STATE_REST_S = 60.0
LARGE_STATE_MIN_NBYTES = 1 << 30
LARGE_STATE_MIN_TOKENS = 100_000
# A write-out that runs past its deadline by less than the grace had nearly all of its bytes on the drive's doorstep;
# abandoning it there loses the chat to save a moment of memory wait. 2027-01-02: write-outs of 6.9 GB and 8.3 GB died
# past their deadlines by 11 and 53 ms, each losing the conversation it was saving. The grace is bounded so the wait
# under memory pressure stays predictable.
WRITE_OUT_GRACE_FRACTION = 0.15
WRITE_OUT_GRACE_CAP_S = 10.0


def _is_a_costly_state(entry: "SessionBankEntry") -> bool:
    """Whether losing ``entry`` costs minutes to prefill again rather than seconds."""

    return (
        int(entry.prefix_len) >= LARGE_STATE_MIN_TOKENS
        or int(entry.held_nbytes or entry.nbytes) >= LARGE_STATE_MIN_NBYTES
    )


def _release_write_out_max_s(entry: "SessionBankEntry") -> float:
    return 1.0 + int(entry.held_nbytes or entry.nbytes) / RELEASE_WRITE_OUT_BYTES_PER_S


def _last_way_out_write_max_s(entry: "SessionBankEntry") -> float:
    """Allow a slower external drive when dropping the donor would force a full prefill."""
    try:
        limit = float(os.environ.get("MTPLX_LAST_WAY_OUT_SSD_MAX_S", "90"))
    except ValueError:
        limit = 90.0
    if not math.isfinite(limit) or limit <= 0:
        limit = 90.0
    return min(limit, 1.0 + int(entry.held_nbytes or entry.nbytes) / 85_000_000)


def _per_session_max_entries() -> int:
    """Retention cap on RAM entries per session (count, not bytes).

    2026-08-01 live leak: agent turns whose canonical transcripts diverge
    mid-stream (scoped thinking / tool-call rendering) bank one ~1.7GB
    sibling per turn that is NOT a strict prefix of the next — supersede
    never fires, so one OpenCode session accumulated 5 near-duplicate
    snapshots (8.8GB) inside its byte budget and allocator pressure added
    25-40ms/tick to every verify call. Newest-K retention bounds that while
    keeping a couple of older boundary entries for divergent restores.
    0 disables (byte budgets alone).
    """
    raw = os.environ.get("MTPLX_SESSION_BANK_PER_SESSION_MAX_ENTRIES")
    if raw is None or not str(raw).strip():
        return DEFAULT_PER_SESSION_MAX_ENTRIES
    try:
        return max(0, int(str(raw).strip()))
    except (TypeError, ValueError):
        return DEFAULT_PER_SESSION_MAX_ENTRIES


def _active_session_pin_ttl_s() -> float:
    """Sessions that touched the bank within this window are eviction-last.

    2026-07-31 live incident: a long coding session's warm entry was
    LRU-evicted by cross-session pressure mid-run, forcing an 85.6k-token
    full re-prefill on the very next turn. Recently-active sessions are
    exactly the ones about to be extended, so cross-session eviction now
    prefers idle victims. Activity-TTL rather than explicit pin/unpin so a
    cancelled or crashed request can never leak a pin. 0 disables.
    """
    raw = os.environ.get("MTPLX_SESSION_BANK_ACTIVE_PIN_TTL_S")
    if raw is None or not str(raw).strip():
        return DEFAULT_ACTIVE_SESSION_PIN_TTL_S
    try:
        return max(0.0, float(str(raw).strip()))
    except (TypeError, ValueError):
        return DEFAULT_ACTIVE_SESSION_PIN_TTL_S


def _anon_active_session_pin_ttl_s() -> float:
    """Shorter activity-TTL for anonymous ``anon-*`` sessions (default 60 s).

    Anonymous sessions can proliferate rapidly during side requests or prefix
    forks; keeping them pinned for 600 s blocked budget reclamation and left
    tens of GB of stale anonymous leases stuck in RAM. 0 disables active
    pinning for ``anon-*`` sessions.
    """
    raw = os.environ.get("MTPLX_ANON_ACTIVE_SESSION_PIN_TTL_S")
    if raw is None or not str(raw).strip():
        return DEFAULT_ANON_ACTIVE_SESSION_PIN_TTL_S
    try:
        return max(0.0, float(str(raw).strip()))
    except (TypeError, ValueError):
        return DEFAULT_ANON_ACTIVE_SESSION_PIN_TTL_S


def _is_anon_session_id(session_id: str | None) -> bool:
    return bool(session_id) and str(session_id).startswith("anon-")


#: What stands between a chat's session id and an agent's in the agent's session id.
AGENT_SESSION = ":agent:"


def _main_session(session_id: str) -> str:
    """The chat an agent works for. Any other chat works for itself."""

    return session_id.partition(AGENT_SESSION)[0]


# How long an agent has to be silent, while its main chat goes on, before its chat may leave memory. In the founder's
# evening of 25 December none of 106 pauses between two turns of an agent was longer than 10 s.
FINISHED_AGENT_S = 120.0


def _is_finished_agent(session_id: str, used: Mapping[str, float]) -> bool:
    """Whether ``session_id`` is an agent's chat and its main chat went on after the agent's last word."""

    main = _main_session(session_id)
    return main != session_id and used.get(main, 0.0) > used[session_id] + REST_S


def _clear_mlx_cache_after_lease_eviction(released_bytes: int) -> bool:
    """Return freed Metal buffers to macOS after evicting >= 256 MiB of live-ref leases for memory.

    Not when a chat's newer state takes over from its older one: the allocator hands those rows
    to the next turn, within its own limit. Given back, 3.5 GB had to be allocated again while
    four agents waited.

    Skips when Metal is unavailable or the MLX allocator holds no cached
    buffers (e.g. CPU-only or mock-KV unit tests) so tests remain fast and
    deterministic.
    """
    if int(released_bytes) < EVICT_LIVE_REF_CLEAR_CACHE_MIN_BYTES:
        return False
    try:
        metal = getattr(mx, "metal", None)
        if metal is not None and callable(getattr(metal, "is_available", None)):
            if not metal.is_available():
                return False
        get_cache_mem = getattr(mx, "get_cache_memory", None)
        if callable(get_cache_mem) and int(get_cache_mem() or 0) <= 0:
            return False
        clear_cache = getattr(mx, "clear_cache", None)
        if callable(clear_cache):
            clear_cache()
            return True
    except Exception:
        return False
    return False


class CacheMissReason(str, Enum):
    NEW_SESSION = "new_session"
    PREFIX_DIVERGENCE_AT_TOKEN = "prefix_divergence_at_token"
    MODEL_MISMATCH = "model_mismatch"
    TEMPLATE_MISMATCH = "template_mismatch"
    POLICY_MISMATCH = "policy_mismatch"
    SCHEMA_VERSION_MISMATCH = "schema_version_mismatch"
    PROFILE_DIGEST_MISMATCH = "profile_digest_mismatch"
    EVICTED = "evicted"
    BACKGROUND_BYPASS = "background_bypass"
    SESSION_BUSY = "session_busy"
    SNAPSHOT_DESYNC = "snapshot_desync"
    NO_SNAPSHOT_COVERAGE = "no_snapshot_coverage"
    OVERSIZED_SNAPSHOT_SKIPPED = "oversized_snapshot_skipped"


def token_prefix_hash(token_ids: list[int] | tuple[int, ...]) -> str:
    return hashlib.sha256(token_id_bytes(token_ids)).hexdigest()


_SHARED_LEN_MEMO_MAX = 128
_shared_len_memo: dict[tuple[int, int], tuple[Any, Any, int]] = {}
_shared_len_memo_lock = threading.Lock()


def shared_prefix_len(tokens: Any, prefix: Any) -> int:
    """``common_prefix_len`` that remembers its answer per (prompt, entry).

    One request asks the same question of every RAM entry several times (the
    dominant-prefix estimate, the exact lookup, the near-prefix lane, its
    diagnostics, the reread receipt); at 80K tokens each pass costs ~0.45 ms
    per entry. Both inputs are immutable ``TokenTuple`` objects, so the answer
    is keyed on their identity; the memo holds both objects, which keeps the
    identities from being reused while an answer is stored. Anything else
    takes the plain compare.
    """
    if type(tokens) is not TokenTuple or type(prefix) is not TokenTuple:
        return common_prefix_len(tokens, prefix)
    key = (id(tokens), id(prefix))
    with _shared_len_memo_lock:
        hit = _shared_len_memo.get(key)
    if hit is not None and hit[0] is tokens and hit[1] is prefix:
        return hit[2]
    matched = common_prefix_len(tokens, prefix)
    with _shared_len_memo_lock:
        if len(_shared_len_memo) >= _SHARED_LEN_MEMO_MAX:
            _shared_len_memo.pop(next(iter(_shared_len_memo)), None)
        _shared_len_memo[key] = (tokens, prefix, matched)
    return matched


def block_aligned_prefix_len(matched_tokens: int, *, block_size: int) -> int:
    block = max(1, int(block_size))
    matched = max(0, int(matched_tokens))
    return (matched // block) * block


def block_prefix_skip_reason(
    *,
    matched_tokens: int,
    block_prefix_allowed: bool,
    exact_capable: bool,
    block_min_matched_tokens: int,
) -> str:
    """Why the block-prefix lane passed over an entry.

    Recorded as ``ram_miss_reason`` in the prefix diagnostic. Without it a
    RAM-lane refusal only surfaced as the cold tier's ``ssd_prefix_miss``
    (the SSD lookup that runs afterwards), which hid the actual cause.
    """
    if matched_tokens <= 0:
        return CacheMissReason.PREFIX_DIVERGENCE_AT_TOKEN.value
    if not block_prefix_allowed:
        return "block_prefix_disabled"
    if not exact_capable and matched_tokens >= block_min_matched_tokens:
        # Hybrid entry without stored GDN boundaries: the restore point
        # rounds down to a block edge that falls below the minimum.
        return "no_gdn_boundaries"
    return f"below_block_min_match:{int(block_min_matched_tokens)}"


# Policies that share the committed-mtp-cache representation. An entry stored
# under any of these policies can be safely reused for a lookup that requests
# any other policy in this set, because the cache snapshot shape is identical
# (``last_window`` is just a runtime trim of the same committed cache).
_COMMITTED_CACHE_POLICIES = frozenset({"committed", "last_window"})


def _mtp_history_policy_compatible(
    entry_policy: str | None, lookup_policy: str | None
) -> bool:
    """Return True if a bank entry stored under ``entry_policy`` may be reused
    for a lookup that resolved to ``lookup_policy``.

    Equality is always compatible. Beyond that, ``committed`` and
    ``last_window`` are treated as interchangeable because both rely on the
    same committed mtp-history cache shape; the only difference between them
    is a runtime trim that is applied during prefill, which is moot once the
    cache is being restored from a stored snapshot.
    """
    if entry_policy == lookup_policy:
        return True
    if entry_policy is None or lookup_policy is None:
        return False
    return (
        entry_policy in _COMMITTED_CACHE_POLICIES
        and lookup_policy in _COMMITTED_CACHE_POLICIES
    )


class SavedDraftRows(tuple):
    """Detached, submitted draft rows. Never install these into a writable cache."""

    @classmethod
    def view(cls, rows):
        return cls(a[...] for a in rows)


def _inkling_ring(aux):
    ring = aux.get("block_draft_ring") if isinstance(aux, dict) else None
    return ring if isinstance(ring, dict) and ring.get("family") == "inkling_dflash2" else None


def _ssd_boundary_aux(record):
    """The codec returns tuples. Mark the SSD-owned ring immutable before any donor can inherit it."""
    result = dict(getattr(record, "boundary_aux_state", None) or {})
    for pos, aux in result.items():
        ring = _inkling_ring(aux)
        if ring and all(
            isinstance(ring.get(k), (tuple, list)) and all(isinstance(a, mx.array) for a in ring[k])
            for k in ("keys", "values")
        ):
            rows = {k: SavedDraftRows.view(ring[k]) for k in ("keys", "values")}
            result[pos] = {**aux, "block_draft_ring": {**ring, **rows}}
    return result


def _clone_boundary_aux(aux):
    """Share only frozen ring storage. Keep distinct array handles and clone everything else."""
    ring = _inkling_ring(aux)
    if not ring or not all(
        isinstance(ring.get(k), SavedDraftRows) for k in ("keys", "values")
    ):
        return _clone_tree(aux)
    copied = {k: _clone_tree(v) for k, v in aux.items() if k != "block_draft_ring"}
    copied["block_draft_ring"] = {
        k: SavedDraftRows.view(v) if k in ("keys", "values") else _clone_tree(v)
        for k, v in ring.items()
    }
    return copied


def _tree_nbytes(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, (mx.array, CacheSnapshot)):
        return int(value.nbytes)
    if isinstance(value, (list, tuple)):
        return sum(_tree_nbytes(item) for item in value)
    if isinstance(value, dict):
        return sum(_tree_nbytes(item) for item in value.values())
    if _is_saved_layer(value):
        return int(value.nbytes)
    return 0


def _is_saved_layer(state: Any) -> bool:
    """Whether a saved state is a cache layer: rows in the page pool of the group its chat left, or rows that were
    there and had to leave."""

    return hasattr(type(state), "state_for_writing")


def _snapshot_nbytes(snapshot: CacheSnapshot) -> int:
    return snapshot.nbytes


def _with_the_state_at_its_end(
    snapshot: CacheSnapshot, cache: Sequence[Any], records: Iterable[Any], end: int
) -> tuple[CacheSnapshot, Any | None]:
    """``snapshot`` with the recurrent layers of the caller's checkpoint at ``end``, and that checkpoint.

    A prompt is saved together with a checkpoint at its last token, which is the very state ``cache`` has now. The
    entry reads that one: a copy of its own was 64 MB on Qwen4 35B for every saved prompt.
    """

    point = next((record[1] for record in records if int(record[0]) == end), None)
    theirs = tuple(getattr(point, "states", None) or ())
    if len(theirs) != len(snapshot.states):
        return snapshot, None
    states = tuple(
        own if state is None or _is_trimmable(layer) else _lazy_state_view(state)
        for layer, own, state in zip(cache, snapshot.states, theirs)
    )
    return replace(snapshot, states=states), point


def _live_cache_nbytes(cache: list[Any] | None) -> int:
    """Bytes a list of LIVE cache objects keeps allocated (0 when unknown).

    Reads each object's ``nbytes``: the real allocation, capacity overhang
    included, which is what a live-reference lease pins (a paged KV reserves
    ``prompt + 16384`` tokens). Every real cache class implements it (mlx-lm's
    and MTPLX's paged and tensor-offset ones), and none of them materialize
    arrays to answer, unlike ``state`` on the paged classes. For custom cache
    objects that hold MLX arrays without exposing ``nbytes``, falls back to
    summing non-materializing tensor attributes (never ``state``). An opaque
    object reports 0 and the caller falls back to the refused snapshot's size.
    """

    total = 0
    for item in cache or ():
        item_nbytes = 0
        try:
            item_nbytes = int(getattr(item, "nbytes", 0) or 0)
        except NotImplementedError:
            item_nbytes = 0
        if item_nbytes > 0:
            total += item_nbytes
            continue
        for attr in (
            "keys",
            "values",
            "key_cache",
            "value_cache",
            "cache",
            "raw_keys",
            "pooled",
            "kv_i8",
        ):
            val = getattr(item, attr, None)
            if val is not None:
                if attr == "kv_i8":
                    item_nbytes += int(getattr(val, "nbytes", 0) or 0)
                else:
                    item_nbytes += _tree_nbytes(val)
        if item_nbytes == 0:
            kv = getattr(item, "kv", None)
            if kv is not None and kv is not item:
                item_nbytes += _live_cache_nbytes([kv])
        total += item_nbytes
    return total


def _persistence_capabilities(entry: Any) -> list[str]:
    """What an entry's SSD copy can serve: an insert always, the MTP draft
    state when the entry carries its logits and hidden state."""

    capabilities = ["ar_insert"]
    logits = getattr(entry, "logits", None)
    if logits is not None and getattr(entry, "hidden", None) is not None:
        capabilities.append("mtp_full")
    return capabilities


def cold_persistence_key(entry: Any) -> str:
    """The idle-lane coalesce key of an entry's SSD persistence work.

    One constructor for every dispatch site and for the memory guard's cancel,
    so a key written one way can never be cancelled under another (newest-wins
    coalescing keeps at most one pending job per key).
    """

    session_id = getattr(entry, "session_id", None)
    if session_id:
        return f"ssd_cold:{session_id}"
    return f"ssd_cold:hash:{getattr(entry, 'token_hash', '')}"


def _near_prefix_knobs() -> dict[str, int]:
    """The near-prefix lane's matching knobs, read as the restore reads them
    (generation._restore_near_prefix_prompt_state)."""

    def env_int(name: str, default: int) -> int:
        raw = os.environ.get(name)
        try:
            return int(str(raw).strip()) if raw is not None and str(raw).strip() else default
        except ValueError:
            return default

    block = max(1, env_int("MTPLX_SESSION_PREFIX_BLOCK_SIZE", DEFAULT_PREFIX_BLOCK_SIZE))
    return {
        "gap_limit": max(0, env_int("MTPLX_SESSION_NEAR_PREFIX_MAX_TOKEN_GAP", 8)),
        "min_match": max(1, env_int("MTPLX_SESSION_NEAR_PREFIX_MIN_MATCH_TOKENS", 64)),
        "block": block,
        "block_min_match": max(
            block,
            env_int(
                "MTPLX_SESSION_BLOCK_PREFIX_MIN_MATCH_TOKENS",
                DEFAULT_BLOCK_PREFIX_MIN_MATCH_TOKENS,
            ),
        ),
    }


def _near_prefix_candidate_len(
    entry: Any,
    tokens: tuple[int, ...],
    *,
    gap_limit: int,
    min_match: int,
    block: int,
    block_min_match: int,
    allow_block_prefix: bool,
    allow_equal_length_retry: bool = False,
    diag: dict[str, Any] | None = None,
) -> int | None:
    """The restore point one RAM entry offers a prompt on the near-prefix
    lane, or None: the tiny-gap path (tokenizer drift at the stored end),
    else the block path (token-granular for entries that can restore at any
    offset, block-aligned for recurrent entries without boundaries; it needs
    ``block_min_match`` matched tokens unless the prompt ends where one of
    the entry's own prompts ended). With
    ``diag``, a block-lane refusal records why as ``ram_miss_reason``
    (block_prefix_skip_reason), so a RAM-lane miss is not hidden behind the
    SSD tier's later ``ssd_prefix_miss``."""

    prefix = entry.token_ids
    if not prefix:
        return None
    matched = shared_prefix_len(tokens, prefix)
    # An image prompt is matched in its content-keyed view: the match is
    # content-true, but a restore never cuts an image (image_safe_restore_len).
    # A cut back to an image's start is no tiny gap; the block rules judge it.
    from .vision.splice import image_key_runs, image_safe_restore_len, inside_image

    whole = image_safe_restore_len(
        tokens, matched, reforwards_last_token=not entry.has_recurrent
    )
    cut_before_image = whole != matched
    matched = whole
    gap = len(prefix) - matched
    required_match = min(min_match, max(1, len(prefix) - gap_limit))
    # A stored prefix may include assistant output after the exact prompt
    # boundary; a prompt wholly contained in it is not a tiny-gap restore.
    if (
        not cut_before_image
        and 0 <= gap <= gap_limit
        and matched >= required_match
        and matched < len(tokens)
    ):
        return int(matched)
    if not allow_block_prefix:
        if diag is not None:
            diag["ram_miss_reason"] = block_prefix_skip_reason(
                matched_tokens=matched,
                block_prefix_allowed=False,
                exact_capable=False,
                block_min_matched_tokens=block_min_match,
            )
        return None
    safe_block = min(
        block_aligned_prefix_len(matched, block_size=block), len(prefix), len(tokens)
    )
    if inside_image(tokens, safe_block):
        # Block rounding landed inside an image span that matched in full:
        # snap forward to the clean post-image edge instead of pulling back
        # before the image and throwing away the cached vision prefix.
        for span_start, span_end in image_key_runs(tokens):
            if span_start < safe_block < span_end:
                if span_end <= matched:
                    safe_block = (
                        min(matched, span_end + 1)
                        if (not entry.has_recurrent and span_end < matched)
                        else span_end
                    )
                else:
                    safe_block = span_start
                break
    exact_capable = (not entry.has_recurrent) or bool(
        entry.gdn_boundaries or getattr(entry, "gdn_boundary_loader", None)
    )
    candidate_len = matched if exact_capable else safe_block
    # A prompt that ends where a prompt of the stored conversation ended is
    # that prompt asked again (a retry, a board's repeated question).
    # Everything it needs is stored, so its length is no reason to read it
    # again: a 76-token prompt was, at 0.23 s to first text every time (12
    # November). A prompt that merely lies inside what the entry holds is not
    # served by this: the rest of the entry may be text the model wrote.
    asked_again = matched == len(tokens) and (
        _a_prefill_ended_at(entry, matched)
        or (allow_equal_length_retry and matched == len(prefix))
    )
    if candidate_len < block_min_match and not asked_again:
        if diag is not None:
            diag["ram_miss_reason"] = block_prefix_skip_reason(
                matched_tokens=matched,
                block_prefix_allowed=True,
                exact_capable=exact_capable,
                block_min_matched_tokens=block_min_match,
            )
        return None
    if candidate_len < 2 or candidate_len > matched:
        return None
    if candidate_len == len(tokens) and _end_checkpoint_without_logits(
        entry, candidate_len
    ):
        candidate_len -= 1
    return int(candidate_len)


def _end_checkpoint_without_logits(entry: Any, prompt_len: int) -> bool:
    """Whether the checkpoint at a repeated prompt's own end has no logits to
    start an answer from while an older one could serve.

    The recurrent state there has read the last token already, so nothing can
    be read again to get them. The newest checkpoint at or below the match was
    the only one asked, and 28,000 of 28,000 tokens were read again (23
    December 2026).
    """

    if not entry.has_recurrent or _has_valid_boundary_logits(entry, prompt_len):
        return False
    record = _recurrent_boundary_record(entry, prompt_len)
    return (
        record is not None
        and int(record[0]) == int(prompt_len)
        and _recurrent_boundary_record(entry, prompt_len - 1) is not None
    )


def _a_prefill_ended_at(entry: Any, length: int) -> bool:
    """Whether a prompt of the stored conversation was ``length`` tokens long.

    The entry does not record its prompts' lengths, but a prefill does leave
    its mark: recurrent checkpoints are taken while a prompt is read, and the
    last one of every read is one token before the prompt's end (the last
    token's own forward gives the logits). So a checkpoint at ``length - 1``
    says a prompt ended here. The one checkpoint not taken inside a read is
    where a read took over the stored conversation (a lease's own end, the
    end of an earlier finished turn): a conversation's boundary too, and the
    state every continuation of it restores. An entry without checkpoints in
    memory (a model with no recurrent state, or one whose checkpoints are
    still on SSD) cannot say, and is taken not to.
    """

    return any(
        int(record[0]) in (int(length) - 1, int(length))
        for record in getattr(entry, "gdn_boundaries", None) or ()
    )


def _recurrent_boundary_record(entry: Any, matched: int) -> tuple[Any, ...] | None:
    """Newest in-RAM restorable recurrent boundary record at or below ``matched``."""

    best: tuple[Any, ...] | None = None
    best_pos = 0
    for record in getattr(entry, "gdn_boundaries", None) or ():
        boundary = int(record[0])
        if (
            boundary <= int(matched)
            and boundary > best_pos
            and _restorable_boundary(entry.token_ids, boundary)
        ):
            best = record
            best_pos = boundary
    return best


def _saved_rows(state: Any) -> int | None:
    """Rows of a saved attention state, or None when it does not say."""

    if _is_saved_layer(state):
        return int(state.offset)
    if not isinstance(state, (tuple, list)) or len(state) < 2:
        return None
    keys = state[0]
    if isinstance(keys, (tuple, list)) and keys:
        keys = keys[0]
    shape = getattr(keys, "shape", None)
    return int(shape[2]) if shape is not None and len(shape) == 4 else None


def _entry_mtp_rows(entry: Any) -> int | None:
    """Concrete retained MTP draft-history row count on ``entry``, or None if opaque."""

    mtp_ref = getattr(entry, "mtp_history_cache_ref", None)
    if mtp_ref is not None:
        if not mtp_ref:
            return 0
        current = (
            _concrete_cache_kv_offset(mtp_ref)
            if bool(getattr(entry, "lease_mtp_offset_is_tensor", False))
            else _cache_kv_offset(mtp_ref)
        )
        if current is None:
            current = _concrete_cache_kv_offset(mtp_ref)
        if current is None:
            return None
        advance = (
            _mtp_lease_advance(entry)
            if getattr(entry, "live_ref_only", False)
            else 0
        )
        return max(0, int(current) - int(advance))
    mtp_snap = getattr(entry, "mtp_history_snapshot", None)
    if mtp_snap is not None:
        held = [
            rows
            for state in getattr(mtp_snap, "states", ()) or ()
            if (rows := _saved_rows(state)) is not None
        ]
        if held:
            return min(held)
        recorded = getattr(entry, "mtp_history_snapshot_prefix_len", None)
        if recorded is not None:
            return max(0, int(recorded))
    return None


def _mtp_history_rewindable_to(entry: Any, restore_point: int) -> bool:
    """Whether ``entry``'s retained MTP history rows can rewind to ``restore_point``."""

    mtp_trim = _mtp_trim_tokens_for_entry(entry, restore_point)
    if mtp_trim is None:
        return False
    mtp_ref = getattr(entry, "mtp_history_cache_ref", None)
    if mtp_ref is not None:
        mtp_rewind = (
            _mtp_lease_advance(entry) if getattr(entry, "live_ref_only", False) else 0
        )
        return _cache_ref_trimmable_by(mtp_ref, mtp_rewind + int(mtp_trim))
    mtp_snap = getattr(entry, "mtp_history_snapshot", None)
    if mtp_snap is not None and int(mtp_trim) > 0:
        for state in getattr(mtp_snap, "states", ()) or ():
            rows = _saved_rows(state)
            if rows is not None and rows < int(mtp_trim):
                return False
    return True


def _committed_mtp_checkpoint_serves(
    entry: Any,
    restore_point: int,
    record: tuple[Any, ...] | None = None,
) -> bool:
    """Whether a recurrent checkpoint at ``restore_point`` serves a committed-MTP restore."""

    if record is not None and (len(record) <= 2 or record[2] is None):
        return False
    return _mtp_history_rewindable_to(entry, restore_point)


def _recurrent_restore_point(entry: Any, matched: int) -> int:
    """Where a partial restore of a recurrent entry lands: the newest stored
    recurrent boundary at or below ``matched``. Boundaries still behind the
    SSD loader are not read here (no disk I/O on the admission path); such an
    entry is taken to reach ``matched``, which only ever protects more."""

    records = list(getattr(entry, "gdn_boundaries", None) or ())
    if not records:
        return int(matched) if getattr(entry, "gdn_boundary_loader", None) else 0
    record = _recurrent_boundary_record(entry, matched)
    return int(record[0]) if record is not None else 0


def _restorable_boundary(token_ids: Any, boundary: int) -> bool:
    """Whether a recurrent boundary may be restored at: never inside one of
    the entry's images (``vision.splice.image_safe_restore_len``). An image
    entry is keyed by its content view, where image rows are marked; a text
    entry has none and every boundary stays restorable."""

    from .vision.splice import inside_image

    return not inside_image(token_ids or (), int(boundary))


def _has_valid_boundary_logits(entry: Any, restore_point: int) -> bool:
    """Whether ``entry`` carries a non-None boundary_logits payload at ``restore_point``."""
    bl = getattr(entry, "boundary_logits", None)
    if bl is None or not isinstance(bl, (tuple, list)) or len(bl) < 2:
        return False
    try:
        pos = int(bl[0])
    except (TypeError, ValueError):
        return False
    return pos == int(restore_point) and bl[1] is not None


def _near_candidate_serves(
    entry: Any,
    matched: int,
    *,
    floor: int,
    identity: dict[str, Any],
    prompt_len: int | None = None,
    require_mtp_history: bool | None = None,
    require_suffix_token: bool = False,
) -> bool:
    """Mirror the restore's gates for one near-prefix candidate
    (generation._restore_near_prefix_prompt_state), reading only RAM."""

    matched = int(matched)
    if matched <= int(floor):
        return False
    equal_len_fallback = (
        require_suffix_token
        and prompt_len is not None
        and matched == int(prompt_len)
        and matched == int(entry.prefix_len)
    )
    if (
        matched < 2
        or matched > int(entry.prefix_len)
        or (matched == int(entry.prefix_len) and not equal_len_fallback)
    ):
        return False
    if entry.live_ref_only and entry.cache_ref is None:
        return False  # a lease a restore already consumed
    if entry.live_ref_only and _lent_advance(entry) is None:
        return False  # a lease whose cache was trimmed behind it
    if _live_entry_missing_mtp_state(entry):
        return False
    effective_require_mtp = (
        require_mtp_history
        if require_mtp_history is not None
        else identity.get("require_mtp_history")
    )
    compat_identity = (
        {
            k: v
            for k, v in identity.items()
            if k not in _RESTORE_IDENTITY_EXTRA_KEYS
        }
        if any(k in identity for k in _RESTORE_IDENTITY_EXTRA_KEYS)
        else identity
    )
    if not _restore_identity_compatible(entry, **compat_identity):
        return False
    has_mtp = _entry_has_committed_mtp_history(entry)
    committed_required = _committed_mtp_history_required(
        compat_identity.get("mtp_history_policy"), effective_require_mtp
    )
    if committed_required and not has_mtp:
        return False
    if (
        entry.mtp_snapshot_epoch is not None
        and int(entry.mtp_snapshot_epoch) != int(entry.snapshot_epoch)
    ):
        return False
    if entry.has_recurrent:
        probe_cap = (
            min(matched, int(prompt_len) - 1)
            if require_suffix_token and prompt_len is not None
            else matched
        )
        record = _recurrent_boundary_record(entry, probe_cap)
        restore_point = (
            int(record[0])
            if record is not None
            else _recurrent_restore_point(entry, probe_cap)
        )
        if restore_point <= int(floor):
            return False
        if (
            require_suffix_token
            and prompt_len is not None
            and restore_point >= int(prompt_len)
        ):
            return False
        if (
            prompt_len is not None
            and restore_point == int(prompt_len)
            and not _has_valid_boundary_logits(entry, restore_point)
        ):
            return False
        if committed_required and not _committed_mtp_checkpoint_serves(
            entry, restore_point, record
        ):
            return False
    else:
        # The restore trims the cache to one slot short of the match (the seed
        # slot); a cache that cannot reach that far fails the trim and the
        # request runs cold, so the plan must not price it warm.
        effective_point = (
            min(matched, int(prompt_len)) - 1
            if require_suffix_token and prompt_len is not None
            else matched - 1
        )
        if require_suffix_token and effective_point <= int(floor):
            return False
        if effective_point < int(getattr(entry, "restore_floor_tokens", 0) or 0):
            return False
        if committed_required and not _mtp_history_rewindable_to(entry, matched):
            return False
    return True


def _one_copy_cache(cache: list[Any] | None) -> bool:
    """Whether ``cache`` is kept by the one-copy conversation store.

    Such a cache is banked as a lease on the live buffers, never as views of
    them: a view shares the buffer, so MLX could no longer write the next
    turn in place and would copy the whole history (mtplx/one_copy.py).
    """

    from .one_copy import one_copy_store_cache

    return one_copy_store_cache(cache)


def _decoded_for_one_request(entry: Any) -> bool:
    """Whether ``entry`` is a snapshot the SSD tier decoded for one lookup and
    the bank never held (``_cold_near_prefix_candidate``): its arrays are
    referenced by nothing else, so a restore may take them instead of
    copying them. The caller checks the bank does not hold it."""

    return bool(getattr(entry, "decoded_for_request", False))


def _cache_kv_offset(cache: list[Any] | None) -> int | None:
    """Tokens the attention layers of a stock cache hold, or None."""

    for entry in cache or ():
        if entry is None or not _is_trimmable(entry):
            continue
        offset = getattr(entry, "offset", None)
        if isinstance(offset, (int, np.integer)):
            return int(offset)
    return None


def _concrete_cache_kv_offset(cache: list[Any] | None) -> int | None:
    """Materialized KV offset across trimmable layers (supports TensorOffset* adapters)."""

    found: int | None = None
    for entry in cache or ():
        if entry is None or not _is_trimmable(entry) or not hasattr(entry, "offset"):
            continue
        concrete = _concrete_cache_entry_offset(entry)
        if concrete is None:
            return None
        if found is None:
            found = int(concrete)
    return found


def _lease_advance(entry: Any) -> int | None:
    """Tokens a leased cache ran past its entry: 0, a count, or None if invalid.

    A one-copy lease taken when a prompt's prefill ends keeps pointing at the
    live cache while the answer decodes into it; if the answer is never
    committed (cancelled, refused as unsafe) that lease is the conversation's
    only copy, and it is ahead of its own tokens. A restore rewinds it: the
    attention layers trim, and the recurrent layers take the anchor recorded
    at the entry's own length. None means the cache is behind the entry
    (something trimmed it) or no longer says where it is (a verifier's
    tensor-offset adapter left in it by a round that raised), so the lease
    can serve nothing.
    """

    recorded = getattr(entry, "lease_kv_offset", None)
    cache = getattr(entry, "cache_ref", None)
    if cache is None:
        return 0
    if recorded is None:
        if bool(getattr(entry, "live_ref_only", False)) and any(
            layer is not None and _is_trimmable(layer) and hasattr(layer, "offset")
            for layer in (cache or ())
        ):
            return None
        return 0
    if bool(getattr(entry, "lease_kv_offset_is_tensor", False)):
        current = _concrete_cache_kv_offset(cache)
    else:
        current = _cache_kv_offset(cache)
    if current is None:
        # The offset was readable when the lease was taken. Reading its
        # rows as the entry's own would resume a recurrent state the answer
        # already advanced.
        return None
    if current < int(recorded):
        return None
    return current - int(recorded)


def _lent_advance(entry: Any) -> int | None:
    """``_lease_advance`` for somebody who copies the entry's first rows. A running answer has left the entry's end
    behind, and its cache counts in a tensor that only the thread that writes may read."""

    return 1 if getattr(entry, "being_written", False) else _lease_advance(entry)


def _mtp_lease_advance(entry: Any) -> int:
    """Rows a leased draft history ran past its entry (0 when unknown)."""

    recorded = getattr(entry, "lease_mtp_offset", None)
    cache = getattr(entry, "mtp_history_cache_ref", None)
    if recorded is None or cache is None:
        return 0
    current = (
        _concrete_cache_kv_offset(cache)
        if bool(getattr(entry, "lease_mtp_offset_is_tensor", False))
        else _cache_kv_offset(cache)
    )
    if current is None:
        return 0
    return max(0, current - int(recorded))


def _kv_lease_advance_strict(entry: Any) -> int | None:
    """Rows a leased target cache ran past its entry, or None if invalid/shrunk.

    Checks EVERY trimmable layer so a ragged target cache (e.g. layers at 40
    and 39 rows for a 40-row lease) fails closed instead of relying on layer 0.
    """

    cache = getattr(entry, "cache_ref", None)
    if cache is None:
        return None
    trimmable = [
        layer
        for layer in (cache or ())
        if layer is not None and _is_trimmable(layer) and hasattr(layer, "offset")
    ]
    recorded = getattr(entry, "lease_kv_offset", None)
    if recorded is None:
        return _lease_advance(entry)
    if not trimmable:
        return _lease_advance(entry)
    recorded_int = int(recorded)
    is_tensor = bool(getattr(entry, "lease_kv_offset_is_tensor", False))
    max_offset: int | None = None
    for layer in trimmable:
        if is_tensor:
            offset = _concrete_cache_entry_offset(layer)
        else:
            raw_off = getattr(layer, "offset", None)
            offset = (
                int(raw_off)
                if isinstance(raw_off, (int, np.integer)) and not isinstance(raw_off, bool)
                else _concrete_cache_entry_offset(layer)
            )
        if offset is None or offset < recorded_int:
            return None
        if max_offset is None or offset > max_offset:
            max_offset = offset
    assert max_offset is not None
    return max_offset - recorded_int


def _mtp_lease_advance_strict(entry: Any) -> int | None:
    """Rows a leased draft history ran past its entry, or None if invalid/shrunk.

    Checks EVERY trimmable layer so a ragged cache (e.g. layers at 39 and 38
    rows for a 39-row lease) fails closed instead of relying on layer 0 alone.
    """

    cache = getattr(entry, "mtp_history_cache_ref", None)
    if cache is None:
        return 0
    trimmable = [
        layer
        for layer in (cache or ())
        if layer is not None and _is_trimmable(layer) and hasattr(layer, "offset")
    ]
    recorded = getattr(entry, "lease_mtp_offset", None)
    if recorded is None:
        return None if trimmable else 0
    if not trimmable:
        return 0
    recorded_int = int(recorded)
    is_tensor = bool(getattr(entry, "lease_mtp_offset_is_tensor", False))
    max_offset: int | None = None
    for layer in trimmable:
        if is_tensor:
            offset = _concrete_cache_entry_offset(layer)
        else:
            raw_off = getattr(layer, "offset", None)
            offset = (
                int(raw_off)
                if isinstance(raw_off, (int, np.integer)) and not isinstance(raw_off, bool)
                else _concrete_cache_entry_offset(layer)
            )
        if offset is None or offset < recorded_int:
            return None
        if max_offset is None or offset > max_offset:
            max_offset = offset
    assert max_offset is not None
    return max_offset - recorded_int


def _slice_kv_leaf_lazy(leaf: Any, axis: int, target_len: int) -> tuple[bool, Any]:
    """Non-mutating lazy slice along ``axis`` to ``:target_len`` for KV leaves."""

    if isinstance(leaf, mx.array):
        if leaf.ndim <= axis or int(leaf.shape[axis]) < target_len:
            return False, None
        slices = [slice(None)] * leaf.ndim
        slices[axis] = slice(0, target_len)
        return True, leaf[tuple(slices)]
    if isinstance(leaf, tuple) and leaf and all(isinstance(x, mx.array) for x in leaf):
        sliced: list[Any] = []
        for item in leaf:
            if item.ndim <= axis or int(item.shape[axis]) < target_len:
                return False, None
            slices = [slice(None)] * item.ndim
            slices[axis] = slice(0, target_len)
            sliced.append(item[tuple(slices)])
        return True, tuple(sliced)
    return False, None


def _lazy_rewind_trimmable_layer(layer: Any, target_offset: int) -> tuple[bool, Any, Any]:
    """Build a non-mutating lazy (state, meta_state) snapshot rewound to ``target_offset``.

    Never mutates ``layer`` in place. Returns ``(False, None, None)`` for any
    layer shape or metadata that cannot be safely rewound by prefix slicing
    (e.g., rotating ring buffers, active speculative bookmarks, tensor-offset
    adapters, or unrecognized metadata layouts).
    """

    target_offset = int(target_offset)
    if target_offset < 0:
        return False, None, None
    raw_offset = getattr(layer, "offset", None)
    if isinstance(raw_offset, mx.array):
        return False, None, None
    if bool(getattr(layer, "_spec_stack", None)):
        return False, None, None
    if hasattr(layer, "max_size") or callable(getattr(layer, "restore_floor_tokens", None)):
        return False, None, None
    if hasattr(type(layer), "lend"):
        if layer.offset < target_offset:
            return False, None, None
        loan = layer.lend()
        loan.trim(layer.offset - target_offset)
        return True, loan, None
    current_offset: int | None = None
    if raw_offset is not None:
        if not isinstance(raw_offset, (int, np.integer)):
            return False, None, None
        current_offset = int(raw_offset)
        if current_offset < target_offset:
            return False, None, None
    raw_state = getattr(layer, "state", None)
    raw_meta = getattr(layer, "meta_state", None)
    if current_offset is not None and current_offset == target_offset:
        return True, _lazy_state_view(raw_state), _clone_tree(raw_meta)

    if raw_meta is None or raw_meta == "" or raw_meta == () or raw_meta == [] or raw_meta == {}:
        rewound_meta = _clone_tree(raw_meta)
    elif isinstance(raw_meta, dict) and set(raw_meta.keys()) == {"offset"}:
        rewound_meta = {"offset": target_offset}
    elif isinstance(raw_meta, tuple) and len(raw_meta) == 3:
        if raw_meta[0] == "qsa_sym_int8_v1":
            rewound_meta = _clone_tree(raw_meta)
        elif hasattr(layer, "group_size") and hasattr(layer, "bits"):
            rewound_meta = (str(target_offset), str(raw_meta[1]), str(raw_meta[2]))
        elif hasattr(layer, "step") and hasattr(layer, "mode"):
            rewound_meta = (str(raw_meta[0]), str(target_offset), str(raw_meta[2]))
        elif hasattr(layer, "block_size") and hasattr(layer, "num_blocks"):
            rewound_meta = (str(raw_meta[0]), str(raw_meta[1]), str(target_offset))
        else:
            return False, None, None
    else:
        return False, None, None

    if raw_state is None:
        return (True, None, rewound_meta) if target_offset == 0 else (False, None, None)

    if isinstance(raw_state, (tuple, list)) and len(raw_state) == 2:
        k, v = raw_state
        if k is None and v is None:
            if target_offset != 0:
                return False, None, None
            empty_pair: Any = (None, None) if isinstance(raw_state, tuple) else [None, None]
            return True, empty_pair, rewound_meta
        ok_k, new_k = _slice_kv_leaf_lazy(k, 2, target_offset)
        ok_v, new_v = _slice_kv_leaf_lazy(v, 2, target_offset)
        if not (ok_k and ok_v):
            return False, None, None
        rewound_state: Any = (
            (new_k, new_v) if isinstance(raw_state, tuple) else [new_k, new_v]
        )
        return True, rewound_state, rewound_meta

    if (
        isinstance(raw_state, tuple)
        and len(raw_state) == 4
        and hasattr(layer, "ratio")
        and hasattr(layer, "raw_keys")
    ):
        k, v, raw_k, pooled = raw_state
        if k is None and v is None:
            if target_offset != 0:
                return False, None, None
            return True, (None, None, None, None), rewound_meta
        ok_k, new_k = _slice_kv_leaf_lazy(k, 2, target_offset)
        ok_v, new_v = _slice_kv_leaf_lazy(v, 2, target_offset)
        if not (ok_k and ok_v):
            return False, None, None
        if raw_k is None:
            new_raw = None
        else:
            ok_raw, new_raw = _slice_kv_leaf_lazy(raw_k, 1, target_offset)
            if not ok_raw:
                return False, None, None
        ratio = max(1, int(getattr(layer, "ratio", 4) or 4))
        target_nb = target_offset // ratio
        if pooled is None or target_nb <= 0:
            new_pooled = None
        else:
            if not isinstance(pooled, mx.array) or pooled.ndim < 2:
                return False, None, None
            keep_nb = min(int(pooled.shape[1]), target_nb)
            new_pooled = None if keep_nb <= 0 else pooled[:, :keep_nb, :]
        return True, (new_k, new_v, new_raw, new_pooled), rewound_meta

    if (
        isinstance(raw_state, tuple)
        and len(raw_state) == 6
        and hasattr(layer, "ratio")
        and hasattr(layer, "raw_keys")
    ):
        k_i8, k_sc, v_i8, v_sc, raw_k, pooled = raw_state
        ok_ki, new_ki = _slice_kv_leaf_lazy(k_i8, 1, target_offset)
        ok_ks, new_ks = _slice_kv_leaf_lazy(k_sc, 1, target_offset)
        ok_vi, new_vi = _slice_kv_leaf_lazy(v_i8, 1, target_offset)
        ok_vs, new_vs = _slice_kv_leaf_lazy(v_sc, 1, target_offset)
        if not (ok_ki and ok_ks and ok_vi and ok_vs):
            return False, None, None
        if raw_k is None:
            new_raw = None
        else:
            ok_raw, new_raw = _slice_kv_leaf_lazy(raw_k, 1, target_offset)
            if not ok_raw:
                return False, None, None
        ratio = max(1, int(getattr(layer, "ratio", 4) or 4))
        target_nb = target_offset // ratio
        if pooled is None or target_nb <= 0:
            new_pooled = None
        else:
            if not isinstance(pooled, mx.array) or pooled.ndim < 2:
                return False, None, None
            keep_nb = min(int(pooled.shape[1]), target_nb)
            new_pooled = None if keep_nb <= 0 else pooled[:, :keep_nb, :]
        return True, (new_ki, new_ks, new_vi, new_vs, new_raw, new_pooled), rewound_meta

    return False, None, None


def _lease_mtp_rows(entry: Any) -> int:
    """Rows a lease's draft history holds at the entry's own state.

    A full history holds one row per prefix token but the last. An answer
    whose appends cross generation's live bound on the draft history
    (``MTPLX_MTP_HISTORY_LIVE_RESET_THRESHOLD``) restarts it, and the history
    the answer hands over holds only the rows written since the restart: the
    lease recorded that many when it was taken (``lease_mtp_offset``). A
    restore rewinds the history to those rows. Asking for the full count
    refused every such lease, and the next turn re-read the whole answer
    (2026-10-02: a 32,350-token answer, then 51,649 tokens re-read).
    """

    full = int(entry.prefix_len) - 1
    recorded = getattr(entry, "lease_mtp_offset", None)
    return full if recorded is None else min(full, int(recorded))


def _lease_rewind_anchor(entry: Any, *, lent: bool = False) -> tuple[int, Any, Any] | None | bool:
    """The anchor an advanced lease restores its recurrent state from.

    False when the lease has not advanced (the live state is the entry's own),
    the anchor at exactly the entry's length when it has, None when it has
    advanced without one (or is invalid): then it cannot serve an exact
    restore. ``lent``: to somebody who takes a copy (``_lent_advance``).
    """

    advance = _lent_advance(entry) if lent else _lease_advance(entry)
    if advance == 0:
        return False
    if advance is None:
        return None
    anchor = entry.recurrent_boundary_at_or_below(entry.prefix_len)
    if anchor is None or int(anchor[0]) != int(entry.prefix_len):
        return None
    return anchor


def _lease_owned_by(entry: Any, session_id: str | None) -> bool:
    """Whether a request of ``session_id`` may take ``entry``'s lease itself.

    A lease is its conversation's only copy. The conversation's own next
    turn takes it in place; any other request (another session sharing a
    prefix: a subagent, a forked chat) is served a copy of the prefix it
    shares (``_lease_view_snapshot``) and the owner keeps its lease. An entry
    or a request without a session id takes the lease, as before.
    """

    owner = getattr(entry, "session_id", None)
    return owner is None or session_id is None or str(owner) == str(session_id)


def _rows_of_a_writer(cache: list[Any], tokens: int) -> dict[int, tuple]:
    """The first ``tokens`` rows of each attention layer that a running answer writes into, by layer.

    Saved rows never change, but they have to be arrays of their own, and now: the writer's next round works in place
    only while nobody else reads its buffers, and would copy the whole chat otherwise.
    """

    from .engine.site import private_copy

    rows: dict[int, tuple] = {}
    for index, layer in enumerate(cache):
        if getattr(layer, "raw_keys", None) is None or hasattr(type(layer), "lend_to"):
            continue
        if getattr(layer, "kv_i8", None) is not None:
            raise RuntimeError("a chat with 8-bit rows does not lend them while it is written")
        blocks = tokens // layer.ratio
        cut = (
            layer.kv.keys[:, :, :tokens, :],
            layer.kv.values[:, :, :tokens, :],
            layer.raw_keys[:, :tokens, :],
            layer.pooled[:, :blocks, :] if blocks else None,
        )
        rows[index] = tuple(None if leaf is None else private_copy(leaf) for leaf in cut)
    mx.eval([leaf for state in rows.values() for leaf in state if leaf is not None])
    return rows


def _lease_view_snapshot(
    entry: Any, *, include_mtp: bool = True, tokens: int | None = None
) -> tuple[CacheSnapshot, CacheSnapshot | None] | None:
    """Views of a lease's live buffers, at the entry's own state, for a copy.

    What a restore by copy reads instead of the snapshot a lease never holds:
    the attention layers as views (the borrower's first write copies them
    into buffers of its own, so the owner's in-place writes stay free), the
    recurrent layers cloned, from the entry's anchor when an answer ran the
    lease past its entry. The draft history comes back as views too. None
    when the lease cannot serve its own state. While its answer is being
    written, the copy of the first ``tokens`` rows is made here.
    """

    cache = getattr(entry, "cache_ref", None)
    if cache is None:
        return None
    anchor = _lease_rewind_anchor(entry, lent=True)
    if anchor is None:
        return None
    if anchor is not False and not _snapshot_structurally_valid(anchor[1], cache):
        return None
    try:
        written = _rows_of_a_writer(cache, int(tokens)) if entry.being_written and tokens else {}
        snapshot = _views_or_loans([None if i in written else layer for i, layer in enumerate(cache)])
        if written:
            snapshot = CacheSnapshot(
                states=tuple(written.get(i, state) for i, state in enumerate(snapshot.states)),
                meta_states=snapshot.meta_states,
            )
    except RuntimeError:
        return None
    if anchor is not False:
        states = tuple(
            anchored if anchored is not None else state
            for state, anchored in zip(snapshot.states, anchor[1].states)
        )
        meta = tuple(
            anchored if anchored is not None else state
            for state, anchored in zip(snapshot.meta_states, anchor[1].meta_states)
        )
        snapshot = CacheSnapshot(states=states, meta_states=meta)
    mtp_ref = getattr(entry, "mtp_history_cache_ref", None) if include_mtp else None
    try:
        mtp_snapshot = _views_or_loans(mtp_ref) if mtp_ref is not None else None
    except RuntimeError:
        return None
    return snapshot, mtp_snapshot


def _keep_shared_rows(copy: list[Any]) -> None:
    """Cut a trimmed copy of a saved chat to its own rows.

    The copy reads the chat's buffers until its first write, which copies everything it can read, and a trim
    moves only the counter. A helper that shares 9,400 tokens with a chat of 250,000 copied the whole chat.
    A layer in a group's pages needs no cut: its trim gives the other pages back.
    """

    from mlx_lm.models.cache import KVCache

    from .models.qwen4_exp import QSACache

    for layer in copy:
        if isinstance(layer, (KVCache, QSACache)) and not hasattr(type(layer), "lend_to"):
            layer.state = layer.state


def _held_for_writing(cache: list[Any]) -> CacheSnapshot:
    """``cache`` for the SSD writer. A chat that lives in a group's pages stays there, on a hold of its own, and
    the writer copies it out one layer at a time (``TreeCodec.encode``)."""

    snapshot = _views_or_loans(cache)
    states = tuple(state.lend() if hasattr(type(state), "lend") else state for state in snapshot.states)
    return CacheSnapshot(states=states, meta_states=snapshot.meta_states)


def _views_or_loans(cache: list[Any]) -> CacheSnapshot:
    """A chat that still lives in a group's page pools lends its pages; the others give views."""

    lent = {i: layer for i, layer in enumerate(cache) if hasattr(type(layer), "lend_to")}
    snapshot = snapshot_cache_lazy_hybrid([None if i in lent else layer for i, layer in enumerate(cache)])
    if not lent:
        return snapshot
    states = tuple(lent.get(i, state) for i, state in enumerate(snapshot.states))
    return CacheSnapshot(states=states, meta_states=snapshot.meta_states)


def _session_snapshot_matches_prefix(runtime, snapshot, tokens: int) -> bool:
    check = getattr(runtime, "session_snapshot_matches_prefix", None)
    return snapshot is None or check is None or check(snapshot, tokens)


def _live_entry_missing_mtp_state(entry: Any) -> bool:
    """Whether a live-ref entry claims an MTP epoch without any MTP state."""

    return (
        bool(getattr(entry, "live_ref_only", False))
        and getattr(entry, "mtp_snapshot_epoch", None) is not None
        and getattr(entry, "mtp_history_snapshot", None) is None
        and getattr(entry, "mtp_history_cache_ref", None) is None
    )


def _snapshot_structurally_valid(
    snapshot: Any, cache: Sequence[Any] | None = None
) -> bool:
    """Whether ``snapshot`` carries paired ``states`` and ``meta_states`` sequences.

    When ``cache`` is supplied, also validate that the snapshot layer count
    matches ``len(cache)`` and every non-trimmable (recurrent) layer in
    ``cache`` has a non-None state in ``snapshot.states``.
    """

    if snapshot is None:
        return False
    states = getattr(snapshot, "states", None)
    meta_states = getattr(snapshot, "meta_states", None)
    if not isinstance(states, (tuple, list)) or not isinstance(
        meta_states, (tuple, list)
    ):
        return False
    if len(states) != len(meta_states):
        return False
    if cache is not None:
        if len(states) != len(cache):
            return False
        for layer, layer_state in zip(cache, states):
            if layer is not None and not _is_trimmable(layer) and layer_state is None:
                return False
    return True


def _recurrent_state_populated(state: Any) -> bool:
    """Return True when a recurrent cache state holds no empty/``None`` slots."""

    if state is None:
        return False
    if isinstance(state, (list, tuple)):
        return bool(state) and all(_recurrent_state_populated(item) for item in state)
    return True


def _restored_cache_reaches_prefix(
    cache: Sequence[Any] | None,
    target_prefix_len: int,
    *,
    snapshot: Any | None = None,
) -> bool:
    """Verify every attention cursor lands at ``target_prefix_len`` and recurrent slots are populated.

    Fails closed before publishing or crediting a restore when a persisted,
    truncated, or overlong snapshot installed a different logical attention
    cursor than the advertised prefix (including full non-trimmable rolling
    windows, without touching ``layer.state`` on offset-bearing / paged KV
    layers) or left any required recurrent layer slot ``None``. Backing buffer
    capacity and rolling-window storage (``max_size`` / ``restore_floor_tokens``)
    remain distinct from the logical offset cursor ``layer.offset``.
    """

    target = max(0, int(target_prefix_len))
    if target <= 0 or not cache:
        return True
    snap_states = (
        getattr(snapshot, "states", None) if snapshot is not None else None
    )
    has_snap_states = isinstance(snap_states, (tuple, list)) and len(snap_states) == len(cache)
    for idx, layer in enumerate(cache):
        if layer is None:
            continue
        if hasattr(layer, "offset"):
            current = _concrete_cache_entry_offset(layer)
            if current is None or current != target:
                return False
            if not _is_trimmable(layer):
                continue
        elif not _is_trimmable(layer):
            if hasattr(layer, "state") and not _recurrent_state_populated(
                getattr(layer, "state", None)
            ):
                return False
            continue
        if (
            has_snap_states
            and not hasattr(layer, "max_size")
            and not callable(getattr(layer, "restore_floor_tokens", None))
        ):
            layer_state = snap_states[idx]
            if isinstance(layer_state, (tuple, list)) and len(layer_state) >= 2:
                k = layer_state[0]
                if isinstance(k, (tuple, list)) and len(k) > 0:
                    k = k[0]
                shape = getattr(k, "shape", None)
                if shape is not None and len(shape) == 4 and int(shape[2]) < target:
                    return False
                if (
                    len(layer_state) == 6
                    and shape is not None
                    and len(shape) == 3
                    and getattr(k, "dtype", None) == mx.int8
                    and int(shape[1]) < target
                ):
                    return False
    return True


def _concrete_cache_entry_offset(entry: Any) -> int | None:
    """Return ``entry``'s materialized integer offset, or ``None`` if unreadable.

    Supports stock Python/NumPy integer offsets, ``__index__`` int-like
    objects, and materialized 0-d scalar arrays (such as ``TensorOffsetKVCache``
    outside an ``mx.compile`` trace) while rejecting booleans, tracers,
    multi-element arrays, and malformed non-integer offsets.
    """

    concrete_fn = getattr(entry, "_concrete_offset", None)
    if callable(concrete_fn):
        val = concrete_fn()
        if (
            val is None
            or isinstance(val, bool)
            or not isinstance(val, (int, np.integer))
        ):
            return None
        return int(val)
    raw_offset = getattr(entry, "offset", None)
    if raw_offset is None or isinstance(raw_offset, bool):
        return None
    if isinstance(raw_offset, (int, np.integer)):
        return int(raw_offset)
    item_fn = getattr(raw_offset, "item", None)
    if callable(item_fn):
        shape = getattr(raw_offset, "shape", None)
        if shape is not None and tuple(shape) != ():
            return None
        try:
            scalar = item_fn()
        except Exception:
            return None
        if isinstance(scalar, bool) or not isinstance(scalar, (int, np.integer)):
            return None
        return int(scalar)
    index_fn = getattr(type(raw_offset), "__index__", None)
    if callable(index_fn):
        try:
            return int(operator.index(raw_offset))
        except Exception:
            return None
    return None


def _mtp_trim_tokens_for_entry(entry: Any, restore_point: int) -> int | None:
    """Tokens to trim from an entry's MTP history to reach ``restore_point``.

    Single source of truth shared by ``near_prefix_candidates`` and
    ``restore_entry_prefix_cache``. Returns ``None`` when a recorded
    ``mtp_history_snapshot_prefix_len`` cannot cover ``max(0, restore_point - 1)``.
    """

    target = max(0, int(restore_point))
    mtp_prefix_recorded = getattr(entry, "mtp_history_snapshot_prefix_len", None)
    if mtp_prefix_recorded is None:
        return max(0, int(entry.prefix_len) - target)
    mtp_snapshot_prefix_len = int(mtp_prefix_recorded)
    needed = max(0, target - 1)
    if mtp_snapshot_prefix_len < needed:
        return None
    return max(0, mtp_snapshot_prefix_len - needed)


def _can_trim(entry: Any, delta: int) -> bool:
    limit = getattr(entry, "max_rollback", None)
    return callable(getattr(entry, "trim", None)) and (limit is None or delta <= int(limit))


def _cache_trim_plan(
    cache: list[Any],
    target_offset: int,
    boundary: CacheSnapshot | None = None,
    *,
    pretrimmed: bool = False,
) -> list[tuple[Callable[[int], int], int]] | None:
    """Validate every layer before consuming a lease or moving the first cursor."""
    target = max(0, int(target_offset))
    trims = []
    for i, entry in enumerate(cache):
        if not hasattr(entry, "offset"):
            continue
        # A recurrent layer can expose trim for speculative verification only.
        # Its session checkpoint restores both state and offset in restore_cache.
        if boundary is not None:
            check = getattr(entry, "can_restore_boundary", None)
            if callable(check):
                if not check(boundary.states[i], boundary.meta_states[i], target):
                    return None
                continue
        if pretrimmed:
            continue
        current = _concrete_cache_entry_offset(entry)
        if current is None or current < target:
            return None
        if current > target:
            if not _can_trim(entry, current - target):
                return None
            trims.append((entry.trim, current - target))
    return trims


def _cache_ref_trimmable_to(
    cache: list[Any] | None, target_offset: int, boundary: CacheSnapshot | None = None,
) -> bool:
    return bool(cache) and _cache_trim_plan(cache, target_offset, boundary) is not None


def _cache_ref_trimmable_by(cache: list[Any] | None, tokens: int) -> bool:
    """Whether every entry of ``cache`` can trim ``tokens`` rows (validation)."""

    if not cache:
        return False
    tokens = max(0, int(tokens))
    if tokens == 0:
        return True
    for entry in cache:
        if not _can_trim(entry, tokens):
            return False
        if hasattr(entry, "offset") and getattr(entry, "offset", None) is not None:
            current = _concrete_cache_entry_offset(entry)
            if current is None or current < tokens:
                return False
    return True


def _exact_restore_serves(
    entry: Any,
    identity: dict[str, Any],
    *,
    require_mtp_history: bool | None = None,
) -> bool:
    """Mirror restore()'s gates for an exact-prefix candidate entry."""

    if entry.live_ref_only and entry.cache_ref is None:
        return False
    if entry.live_ref_only and _lease_rewind_anchor(entry, lent=True) is None:
        return False
    effective_require_mtp = (
        require_mtp_history
        if require_mtp_history is not None
        else identity.get("require_mtp_history")
    )
    compat_identity = (
        {
            k: v
            for k, v in identity.items()
            if k not in _RESTORE_IDENTITY_EXTRA_KEYS
        }
        if any(k in identity for k in _RESTORE_IDENTITY_EXTRA_KEYS)
        else identity
    )
    if not _restore_identity_compatible(entry, **compat_identity):
        return False
    _trunk_ok, mtp_ok = _evaluate_fingerprint_match(
        entry,
        policy_fingerprint=compat_identity.get("policy_fingerprint"),
        trunk_fingerprint=compat_identity.get("trunk_fingerprint"),
        mtp_history_policy=compat_identity.get("mtp_history_policy"),
        draft_head_identity=compat_identity.get("draft_head_identity"),
    )
    committed_required = _committed_mtp_history_required(
        compat_identity.get("mtp_history_policy"), effective_require_mtp
    )
    if mtp_ok:
        if _live_entry_missing_mtp_state(entry):
            return False
        if (
            entry.mtp_snapshot_epoch is not None
            and int(entry.mtp_snapshot_epoch) != int(entry.snapshot_epoch)
        ):
            return False
        if committed_required and not _entry_has_committed_mtp_history(entry):
            return False
    elif effective_require_mtp is True:
        return False
    return True


def _preserve_pinned_checkpoints(
    all_records: list[tuple[int, CacheSnapshot, Any]],
    retained: list[tuple[int, CacheSnapshot, Any]],
    *,
    pinned_positions: set[int],
    plan: AnchorPlan,
    rotatable_positions: set[int] | None = None,
    rollback_positions: set[int] | None = None,
) -> list[tuple[int, CacheSnapshot, Any]]:
    """Keep permanent preamble/system and live rollback anchors ahead of
    rotatable reply-end pins and logarithmic grid anchors within the same byte
    budget.

    Priority order:
    1. Live rollback points (prompt rewind anchor for an active live-ref lease,
       ``boundary_logits`` position) and permanent ``system+tools`` / preamble pins.
    2. Core structural anchors from ``plan`` (``prompt_end_anchor``,
       ``pre_image[-1]``, current user turn, ``restore_point``, ``system_end``,
       ``newest``).
    3. Newest rotatable reply-end pins (rotating old reply ends out as turns
       advance so 16+ turn sessions never freeze after turn 8).
    4. Remaining retained anchors from ``retain_checkpoints`` (logarithmic grid).
    5. Older rotatable reply-end pins if budget still remains.
    """
    rotatable_set = set(rotatable_positions or ())
    rollback_set = set(rollback_positions or ())
    if not pinned_positions and not rotatable_set and not rollback_set:
        return retained
    if not all_records:
        return retained
    by_pos = {
        int(rec[0]): rec
        for rec in all_records
        if int(rec[0]) > 0 and (plan.admits(int(rec[0])) or int(rec[0]) in rollback_set)
    }
    if not by_pos:
        return retained
    valid_rollback = sorted((pos for pos in rollback_set if pos in by_pos), reverse=True)
    valid_pinned = sorted(
        (pos for pos in pinned_positions if pos in by_pos and pos not in rollback_set),
        reverse=True,
    )
    if plan.system_end is not None and int(plan.system_end) in valid_pinned:
        sys_pos = int(plan.system_end)
        valid_pinned = [sys_pos, *(p for p in valid_pinned if p != sys_pos)]
    valid_rotatable = sorted(
        (
            pos
            for pos in rotatable_set
            if pos in by_pos
            and pos not in pinned_positions
            and pos not in rollback_set
        ),
        reverse=True,
    )
    if not valid_rollback and not valid_pinned and not valid_rotatable:
        return retained
    retained_positions = {int(rec[0]) for rec in retained}
    if (
        not valid_rotatable
        and all(pos in retained_positions for pos in valid_rollback)
        and all(pos in retained_positions for pos in valid_pinned)
    ):
        return retained
    positions = sorted(by_pos)
    newest = positions[-1]
    first_image = plan.first_image_start
    pre_image = (
        [pos for pos in positions if pos <= first_image]
        if first_image is not None
        else []
    )
    turn = (
        [pos for pos in positions if pos <= int(plan.turn_start)]
        if plan.turn_start is not None
        else []
    )
    structural: list[int] = []
    for raw_pos in (
        plan.prompt_end_anchor(positions),
        pre_image[-1] if pre_image else None,
        turn[-1] if turn else None,
        plan.restore_point,
        plan.system_anchor(positions),
        newest,
        *plan.parting,
        plan.front_anchor(positions),
    ):
        if raw_pos is None:
            continue
        pos = int(raw_pos)
        if pos in by_pos and pos not in structural:
            structural.append(pos)
    budget = budget_bytes_for(by_pos.values(), plan)
    kept: list[int] = []
    kept_set: set[int] = set()
    spent = 0

    def _try_keep(pos: int) -> None:
        nonlocal spent
        if pos in kept_set or pos not in by_pos:
            return
        size = record_nbytes(by_pos[pos])
        if spent + size <= budget:
            kept.append(pos)
            kept_set.add(pos)
            spent += size

    for pos in valid_rollback:
        _try_keep(pos)
    for pos in valid_pinned:
        _try_keep(pos)
    for pos in structural:
        _try_keep(pos)
    # Keep newest rotatable reply ends ahead of older logarithmic grid points,
    # then fill with the retained logarithmic grid and any older rotatable pins.
    for pos in valid_rotatable[:2]:
        _try_keep(pos)
    for rec in reversed(retained):
        _try_keep(int(rec[0]))
    for pos in valid_rotatable[2:]:
        _try_keep(pos)
    return [by_pos[pos] for pos in sorted(kept)]


def _pinned_digest_map(
    tokens: tuple[int, ...], positions: set[int]
) -> dict[int, str]:
    return {
        int(pos): token_prefix_hash(tokens[: int(pos)])
        for pos in positions
        if 0 < int(pos) <= len(tokens)
    }


def _pinned_boundary_refcounts(
    entries: Sequence["SessionBankEntry"],
) -> dict[tuple[str, str | None, int, str], int]:
    counts: dict[tuple[str, str | None, int, str], int] = {}
    for entry in entries:
        positions = getattr(entry, "pinned_boundary_positions", None)
        if not positions:
            continue
        digests = getattr(entry, "_pinned_prefix_digests", None)
        trunk_fp = _entry_trunk_fingerprint(entry)
        for pos in positions:
            p = int(pos)
            if p <= 0 or p > entry.prefix_len:
                continue
            digest = (
                digests.get(p)
                if isinstance(digests, dict) and p in digests
                else token_prefix_hash(entry.token_ids[:p])
            )
            key = (entry.model_path, trunk_fp, p, digest)
            counts[key] = counts.get(key, 0) + 1
    return counts


def _entry_pinned_priority(
    entry: "SessionBankEntry",
    refcounts: dict[tuple[str, str | None, int, str], int],
) -> tuple[bool, bool]:
    """Higher tuple => protected longer during eviction.

    Element 0: explicit standalone pinned preamble entry (``pinned_preamble``).
    Element 1: entry is the sole resident holder of at least one pinned
    ``system+tools`` boundary position (so redundant older copies evict LRU
    first, while the last surviving holder stays ahead of unpinned turns).
    """
    is_preamble = bool(getattr(entry, "pinned_preamble", False))
    positions = getattr(entry, "pinned_boundary_positions", None)
    if not positions:
        return (is_preamble, False)
    digests = getattr(entry, "_pinned_prefix_digests", None)
    trunk_fp = _entry_trunk_fingerprint(entry)
    for pos in positions:
        p = int(pos)
        if p <= 0 or p > entry.prefix_len:
            continue
        digest = (
            digests.get(p)
            if isinstance(digests, dict) and p in digests
            else token_prefix_hash(entry.token_ids[:p])
        )
        if refcounts.get((entry.model_path, trunk_fp, p, digest), 0) <= 1:
            return (is_preamble, True)
    return (is_preamble, False)


@dataclass(eq=False)
class HistoryRows:
    """The buffers the attention rows of a chat live in, shared by every state
    of that chat the bank holds (``SessionBank._hold_rows_once``)."""

    nbytes: int
    payer: int = 0  # the id of the entry that is charged for them
    in_pages: int = 0  # the part of them in the pages an answer is written in
    names: Sequence[Any] = ()  # of their whole pages, layer by layer: who goes on from them shares the pages (``name_rows``)


@dataclass
class SessionBankEntry:
    token_ids: tuple[int, ...]
    token_hash: str
    model_path: str
    mtp_enabled: bool
    hidden_variant: str | None
    cache_snapshot: CacheSnapshot
    logits: Any
    hidden: Any | None
    cache_ref: list[Any] | None = None
    mtp_history_cache_ref: list[Any] | None = None
    live_ref_only: bool = False
    # Set while the answer to this prompt is being written into the leased cache. Its own conversation cannot ask for
    # it then; others copy its first rows (``_rows_of_a_writer``).
    being_written: bool = False
    # Live-ref leases store nbytes=0 (no snapshot copy exists), which blinds
    # byte projections that scale from `longest_prefix().nbytes` — the
    # postcommit's oversized-snapshot estimate read 0 once a lease became the
    # session's longest banked prefix and then materialized a multi-GiB
    # snapshot just to have put() reject it again (the #255 freeze family).
    # Record the rejected snapshot size that forced the lease so projections
    # stay honest across the whole oversized regime.
    oversized_nbytes: int = 0
    # What a lease really holds, recorded once at put() time (#456). A lease
    # has no snapshot, so ``nbytes`` stays 0 and keeps meaning "snapshot
    # bytes" for the per-session budget, but the lease still keeps memory
    # alive: ``lease_pinned_nbytes`` is the live cache it pins until a restore
    # consumes it, ``lease_aux_nbytes`` is what it owns outright (logits,
    # hidden, recurrent boundary records) and keeps after consumption.
    # ``held_nbytes`` adds them up; every budget and guard reads that.
    lease_pinned_nbytes: int = 0
    lease_aux_nbytes: int = 0
    # Attention rows only grow at the end, so the older states of a chat read
    # theirs from the buffers of its longest one (``_hold_rows_once``).
    # ``attention_layers`` are the cache layers that hold such rows, ``rows``
    # the buffers, ``rows_nbytes`` what this state alone would need of them.
    # ``at_rest`` marks a lease nobody writes into before a restore takes it.
    # ``shared_nbytes`` is the part of this entry's size that a newer state of
    # the chat holds too and is charged for (``_charge_shared_once``).
    attention_layers: tuple[int, ...] = ()
    rows: HistoryRows | None = None
    rows_nbytes: int = 0
    at_rest: bool = False
    shared_nbytes: int = 0
    # One-copy leases (mtplx/one_copy.py): the attention offset of the leased
    # trunk cache and the draft history's offset when the lease was taken.
    # The cache may run past them afterwards (a prompt lease while its answer
    # decodes); a restore rewinds to them (``_lease_advance``).
    lease_kv_offset: int | None = None
    lease_mtp_offset: int | None = None
    lease_kv_offset_is_tensor: bool = False
    lease_mtp_offset_is_tensor: bool = False
    # A lease a stopped prefill gave back (return_lease): it has no logits for
    # its last position, so it serves only prompts that extend it.
    extension_only: bool = False
    boundary_logits: tuple[int, Any] | None = None
    # Passive probe: monotonic time this ENTRY OBJECT's cold-tier encode
    # completed (the encode evals the entry's lazy roots in place), or None.
    # Kept on the exact object — Site A and Site B can create distinct
    # entries with the SAME token hash, and an old entry finishing its
    # encode must never report a newer lazy replacement as settled.
    cold_encode_completed_at: float | None = None
    # Monotonic time the idle-lane settle evaluated this entry's lazy
    # snapshot views (releasing their references to live cache buffers so
    # the next turn's writes can donate), or None. Same exact-object
    # contract as cold_encode_completed_at.
    snapshot_settled_at: float | None = None
    created_at_s: float = field(default_factory=time.time)
    last_access_s: float = field(default_factory=time.time)
    hits: int = 0
    _bank_counted_hits: int = field(default=0, repr=False, compare=False)
    nbytes: int = 0
    session_id: str | None = None
    template_hash: str | None = None
    mtp_history_policy: str | None = None
    draft_head_identity: str | None = None
    policy_fingerprint: str | None = None
    # Split trunk-KV identity (weights, precision, template, vision/QSA, effort,
    # scope) without decode-only or MTP-only knobs (depth, adaptive, draft_head).
    trunk_fingerprint: str | None = None
    # V3 snapshot header (Contract C5):
    # Explicit bank schema version and execution profile digest (capturing KV
    # layout and immutable compute mode) prevent v2.13 or cross-mode state
    # corruption on restore.
    bank_schema_version: int = BANK_SCHEMA_VERSION
    execution_profile_digest: str | None = None
    kv_layout: str | None = None
    compute_mode: str | None = None
    mtp_history_snapshot: Any | None = None
    snapshot_epoch: int = 0
    mtp_snapshot_epoch: int | None = None
    eviction_reason: str | None = None
    extra_state: dict[str, Any] | None = None
    # kvcache-v2: KV states held as zero-copy lazy views (recurrent still
    # cloned). Restores install fresh zero-copy views of the stored states —
    # never the stored objects themselves, which would hand the borrower's
    # in-place writes back into this entry (issue #247).
    lazy_kv: bool = False
    # kvcache-v2: whether the source cache carried non-trimmable (recurrent)
    # entries — recorded at put() time from the live cache, because only the
    # producer knows the container classes.
    has_recurrent: bool = False
    # The shortest prefix a near-prefix restore can trim this entry's cache
    # back to exactly, recorded when the entry is built from live cache
    # objects (``_cache_restore_floor``). 0 for caches that trim to any
    # depth; Gemma 4's sliding caches after a chunked prefill keep their
    # window plus the last chunk, so a deeper rewrite cannot restore.
    restore_floor_tokens: int = 0
    # Bytes held by those same partial-history layers (``_cache_window_nbytes``):
    # what a restore of this entry copies of its windows, which a chunked
    # prefill at a wider chunk leaves larger than the admission's default.
    window_nbytes: int = 0
    # kvcache-v2: (token_count, recurrent-only CacheSnapshot, hidden_last)
    # captured at interior prefill boundaries, sorted ascending. Enables exact
    # sub-prefix restores on hybrid (GDN/conv) models: trim KV to boundary
    # b <= match, install recurrent state at b, re-prefill (b, prompt_end].
    # hidden_last (base hidden of token b-1, may be None) lets committed MTP
    # history resume at b without a seed re-forward — re-running token b-1
    # would advance recurrent state twice and break exactness.
    gdn_boundaries: list[tuple[int, CacheSnapshot, Any]] = field(default_factory=list)
    # Pinned boundary token offsets (e.g. immediately after system + tools
    # preamble) preserved ahead of unpinned checkpoints during retention,
    # boundary shedding, and eviction so compaction keeps 100% preamble reuse.
    pinned_boundary_positions: set[int] = field(default_factory=set)
    # Replaceable reply-end boundary positions that rotate with their aux state
    # and logits under the existing checkpoint budget as turns accumulate.
    rotatable_pinned_positions: set[int] = field(default_factory=set)
    # Marks a dedicated pinned preamble entry prioritized during eviction.
    pinned_preamble: bool = False
    # Per-boundary auxiliary state (e.g. QSA indexer pending raw keys /
    # M-RoPE tail positions, trimmable conv history) keyed by token offset.
    boundary_aux_state: dict[int, dict[str, Any]] = field(default_factory=dict)
    _pinned_prefix_digests: dict[int, str] = field(
        default_factory=dict, repr=False, compare=False
    )
    # kvcache-v2: SSD-restored entries defer boundary decode (exact restores
    # never need them); the loader fills gdn_boundaries on first partial use.
    gdn_boundary_loader: Any = None
    # SSD block-prefix restores may hydrate only the cache state required for
    # the boundary they will serve.  ``prefix_len`` remains the full token
    # identity used for candidate matching; these fields describe the actual
    # materialized state spans.
    cache_snapshot_prefix_len: int | None = None
    mtp_history_snapshot_prefix_len: int | None = None
    # Chosen to leave memory: why, and its last use at that moment. It leaves
    # once the SSD has it, unless somebody has used it again by then.
    leaving: tuple[str, float] | None = None
    # The SSD had no room for it, or its write failed.
    save_refused: bool = False
    # The index of its words for copied text: shared by every chat that begins the same way, gone with the last of them.
    copied_index: Any = field(default=None, repr=False, compare=False)

    @property
    def leaves(self) -> bool:
        return self.leaving is not None and self.leaving[1] == self.last_access_s

    @property
    def prefix_len(self) -> int:
        return len(self.token_ids)

    @property
    def snapshot_header(self) -> BankSnapshotHeader:
        return BankSnapshotHeader(
            bank_schema_version=int(self.bank_schema_version),
            execution_profile_digest=self.execution_profile_digest,
            kv_layout=self.kv_layout,
            compute_mode=self.compute_mode,
        )

    @property
    def whole_nbytes(self) -> int:
        """Its size with nothing shared: what a copy of it takes, on the SSD too."""

        if not self.live_ref_only:
            return int(self.nbytes)
        if self.cache_ref is None:
            return int(self.lease_aux_nbytes)
        return max(int(self.lease_pinned_nbytes) + int(self.lease_aux_nbytes), int(self.oversized_nbytes))

    @property
    def held_nbytes(self) -> int:
        """Bytes of memory this entry keeps alive right now.

        A durable entry holds its snapshot (``nbytes``; a lazy snapshot shares
        its buffers with any live reference it also keeps). A lease holds the
        live cache it pins until a restore takes the reference, and what it
        owns outright after that. The refused snapshot's size is the floor for
        a live lease whose cache objects cannot report their allocation.
        What several states of one chat hold together counts once, and rows
        that the chat's running answer has in its group's pages not at all:
        they stay when this entry goes.
        """

        held = self.whole_nbytes
        if self.rows is not None and self.rows.payer == id(self) and self._chat_writes_on():
            held -= int(self.rows.in_pages)
        return max(0, held - int(self.shared_nbytes))

    def _chat_writes_on(self) -> bool:
        """Whether a running answer goes on in the very pages this state reads. Any thread may ask."""

        layers = (self.cache_ref if self.live_ref_only else self.cache_snapshot.states) or ()
        layer = layers[self.attention_layers[0]] if layers and self.attention_layers else None
        pool = getattr(layer, "__dict__", {}).get("_pool")
        return pool is not None and pool.writes_on(layer)

    def release_live_refs(self) -> None:
        """Drop the references to the live caches (eviction, clear).

        An entry object outlives the bank's dict whenever a finished request's
        outcome still points at it; the cache it pinned must not.
        """

        self.cache_ref = None
        self.mtp_history_cache_ref = None

    def release_evicted_payload(self, *, keep_logits: bool = False) -> None:
        """Drop all GPU array references held by an evicted entry.

        ``release_live_refs`` clears only ``cache_ref`` and
        ``mtp_history_cache_ref``; for one-copy leases or snapshots whose
        Python object outlives removal from ``_entries``, ``gdn_boundaries``
        (180+ MiB each), ``logits``, ``hidden``, ``boundary_logits``, and
        ``cache_snapshot`` otherwise remain pinned in unified memory.
        """

        self.release_live_refs()
        self.gdn_boundaries = []
        self.pinned_boundary_positions = set()
        self.rotatable_pinned_positions = set()
        self.boundary_aux_state = {}
        self._pinned_prefix_digests = {}
        self.gdn_boundary_loader = None
        if not keep_logits:
            self.logits = None
        self.hidden = None
        self.boundary_logits = None
        self.mtp_history_snapshot = None
        self.cache_snapshot = CacheSnapshot(states=(), meta_states=())
        self.extra_state = None
        self.lease_pinned_nbytes = 0
        self.lease_aux_nbytes = 0

    def _ensure_boundaries_loaded(
        self, *, should_abort: Callable[[], bool] | None = None
    ) -> None:
        """Hydrate the lazily loaded boundary records.

        ``should_abort`` is for the idle-lane persistence jobs only: they
        hydrate on the model-owner thread before encoding, so a waiting
        request interrupts them between records (ColdEncodeInterrupted). The
        loader is put back first, because an entry that lost it would persist
        without boundaries and downgrade its whole lineage on the next
        restart. Restores pass nothing and are never interrupted.
        """
        if self.gdn_boundaries or self.gdn_boundary_loader is None:
            return
        loader, self.gdn_boundary_loader = self.gdn_boundary_loader, None
        try:
            if should_abort is None:
                records = loader()
            else:
                try:
                    records = loader(should_abort=should_abort)
                except TypeError:
                    # A loader that predates the interrupt contract.
                    records = loader()
            self.gdn_boundaries = [
                (int(r[0]), r[1], r[2] if len(r) > 2 else None) for r in records or ()
            ]
        except ColdEncodeInterrupted:
            self.gdn_boundary_loader = loader
            raise
        except Exception:
            # Fail closed: a missing/corrupt boundary payload just means the
            # partial-restore path declines, exactly as if none were stored.
            self.gdn_boundaries = []

    def recurrent_boundary_at_or_below(
        self, matched: int
    ) -> tuple[int, CacheSnapshot, Any] | None:
        """Newest stored recurrent boundary b <= matched, if any. A boundary
        inside one of the entry's images is never a restore point
        (``_restorable_boundary``)."""
        self._ensure_boundaries_loaded()
        best: tuple[int, CacheSnapshot, Any] | None = None
        for record in self.gdn_boundaries:
            boundary, snapshot = int(record[0]), record[1]
            hidden = record[2] if len(record) > 2 else None
            if (
                boundary <= int(matched)
                and (best is None or boundary > best[0])
                and _restorable_boundary(self.token_ids, boundary)
            ):
                best = (boundary, snapshot, hidden)
        return best


# What must agree for one entry's state to stand in for another's.
_entry_identity = operator.attrgetter(
    "model_path",
    "mtp_enabled",
    "hidden_variant",
    "template_hash",
    "policy_fingerprint",
    "trunk_fingerprint",
    "bank_schema_version",
    "execution_profile_digest",
    "kv_layout",
    "compute_mode",
    "mtp_history_policy",
    "draft_head_identity",
)


def _attention_layers(cache: Sequence[Any] | None) -> tuple[int, ...]:
    return tuple(
        index
        for index, layer in enumerate(cache or ())
        if layer is not None and _is_trimmable(layer)
    )


def _begins_with(longer: SessionBankEntry, shorter: SessionBankEntry) -> bool:
    """Whether ``longer``'s tokens begin with ``shorter``'s. States that read
    their rows from one buffer are lengths of one history, which saves
    comparing them (a millisecond or more at 150,000 tokens)."""

    size = shorter.prefix_len
    return longer.prefix_len >= size and (
        (longer.rows is not None and longer.rows is shorter.rows)
        or longer.token_ids[:size] == shorter.token_ids
    )


def _in_a_groups_pages(layer: Any) -> bool:
    """Whether a layer's rows still live in the page pool of the group its chat
    left. Asking such a layer for its state copies them out."""

    return hasattr(type(layer), "lend_to")


def _attention_states(entry: SessionBankEntry) -> tuple[list[Any], list[Any]]:
    """What an entry's attention layers and draft history hold: their states,
    or for a layer in a group's pages the layer itself."""

    def held(layers: Iterable[Any]) -> list[Any]:
        return [
            layer if _in_a_groups_pages(layer) else getattr(layer, "state", layer)
            for layer in layers
        ]

    layers = entry.cache_ref if entry.live_ref_only else entry.cache_snapshot.states
    draft = entry.mtp_history_cache_ref if entry.live_ref_only else None
    if draft is None:
        draft = getattr(entry.mtp_history_snapshot, "states", None)
    return held(layers[index] for index in entry.attention_layers), held(draft or ())


def _first_rows(longer: Any, shorter: Any, long_rows: int, short_rows: int) -> Any | None:
    """``shorter`` as views of the first rows of ``longer``, or None.

    Both are held by the same attention layer. The first leaf must hold one
    row per token from the start of the chat, so a sliding window never
    qualifies, and nothing but the row count may differ. Rows in a group's
    pages are lent instead: a hold on the first of those pages.
    """

    if _in_a_groups_pages(longer):
        if longer.offset != long_rows or _saved_rows(shorter) != short_rows:
            return None
        if _in_a_groups_pages(shorter):
            blocks = int(shorter.pooled_len)
        elif len(shorter) == 4 and shorter[2] is not None:
            blocks = 0 if shorter[3] is None else int(shorter[3].shape[1])
        else:
            return None
        loan = longer.lend()
        loan.trim(long_rows - short_rows)
        return loan if loan.pooled_len >= blocks else None
    if _in_a_groups_pages(shorter):
        if len(longer) != 4 or int(longer[0].shape[2]) != long_rows or shorter.offset != short_rows:
            return None
        keys, values, raw, pooled = longer
        if raw is None:  # no indexer rows to lend
            return None
        blocks = int(shorter.pooled_len)
        return (
            keys[:, :, :short_rows],
            values[:, :, :short_rows],
            raw[:, :short_rows],
            pooled[:, :blocks] if blocks else None,
        )
    if type(longer) is not type(shorter) or not isinstance(shorter, (tuple, list)):
        return None
    if not shorter or len(longer) != len(shorter):
        return None
    views: list[Any] = []
    for position, (source, leaf) in enumerate(zip(longer, shorter)):
        if leaf is None and position > 0:
            views.append(None)
            continue
        if not isinstance(leaf, mx.array) or not isinstance(source, mx.array):
            return None
        if source.ndim != leaf.ndim or source.dtype != leaf.dtype:
            return None
        grown = [
            axis for axis in range(leaf.ndim) if source.shape[axis] != leaf.shape[axis]
        ]
        if len(grown) > 1 or (position == 0 and not grown):
            return None
        if not grown:
            views.append(source[...])
            continue
        axis = grown[0]
        rows = int(leaf.shape[axis])
        if int(source.shape[axis]) < rows:
            return None
        if position == 0 and (int(source.shape[axis]), rows) != (long_rows, short_rows):
            return None
        views.append(source[(slice(None),) * axis + (slice(0, rows),)])
    return type(shorter)(views)


def _first_draft_rows(longer: Any, shorter: Any, long_tokens: int, short_tokens: int) -> Any | None:
    """:func:`_first_rows` for the draft histories of two states of a chat, of ``long_tokens`` and ``short_tokens``.

    A history begins in the middle of the chat when its start was read, or its last turns were written, by a lane that
    keeps none. Both must begin at the same token.
    """

    rows, fewer = _saved_rows(longer), _saved_rows(shorter)
    if not rows or not fewer or long_tokens - rows != short_tokens - fewer:
        return None
    return _first_rows(longer, shorter, rows, fewer)


def _point_layers_at(
    layers: list[Any], indexes: Iterable[int], states: Sequence[Any]
) -> None:
    """Give live cache layers other buffers with the same rows."""

    for index, state in zip(indexes, states):
        layer = layers[index]
        positions = getattr(layer, "position_ids", None)
        table_end = getattr(layer, "_vision_table_end", 0)
        begins = getattr(layer, "_mtplx_mtp_position_base", None)
        if _in_a_groups_pages(state):
            layer = layers[index] = state
        else:
            if _in_a_groups_pages(layer):
                # An ordinary layer takes its place, and its pages go back.
                from .models.qwen4_exp import QSACache

                layer = layers[index] = QSACache(layer.ratio)
            layer.state = state
        if positions is not None:
            # A picture's positions are not part of the state.
            layer.position_ids, layer._vision_table_end = positions, table_end
        if begins is not None:  # nor is the token a draft history begins after
            layer._mtplx_mtp_position_base = begins


def _empty_cache_snapshot(cache: list[Any] | None) -> CacheSnapshot:
    size = len(cache or [])
    return CacheSnapshot(states=tuple(None for _ in range(size)), meta_states=tuple(None for _ in range(size)))


def _cache_restore_floor(cache: list[Any] | None) -> int:
    """The shortest prefix every layer of ``cache`` can be trimmed back to
    exactly. A layer that keeps only part of its history answers for itself
    (``restore_floor_tokens``: Gemma 4's sliding caches); the rest trim to
    any depth."""

    floor = 0
    for layer in cache or ():
        answer = getattr(layer, "restore_floor_tokens", None)
        if callable(answer):
            floor = max(floor, int(answer()))
    return floor


def _cache_window_nbytes(cache: list[Any] | None) -> int:
    """Bytes held by the layers of ``cache`` that keep only part of their
    history (the ones answering ``restore_floor_tokens``)."""

    total = 0
    for layer in cache or ():
        if callable(getattr(layer, "restore_floor_tokens", None)):
            total += int(getattr(layer, "nbytes", 0) or 0)
    return total


def _trim_cache_ref_to_tokens(
    cache: list[Any] | None,
    tokens: int,
    boundary: CacheSnapshot | None = None,
    *,
    pretrimmed: bool = False,
) -> bool:
    if cache is None:
        return False
    trims = _cache_trim_plan(cache, tokens, boundary, pretrimmed=pretrimmed)
    return trims is not None and all(int(trim(delta)) == delta for trim, delta in trims)


def _trim_cache_ref_by_tokens(cache: list[Any] | None, tokens: int) -> bool:
    if cache is None:
        return False
    delta = max(0, int(tokens))
    if not delta or not cache:
        return True
    return _cache_ref_trimmable_by(cache, delta) and all(
        int(entry.trim(delta)) == delta for entry in cache
    )


@dataclass
class SessionBankRestore:
    entry: SessionBankEntry
    cache: list[Any]
    logits: Any
    hidden: Any | None
    restored_nbytes: int
    restore_mode: str = "clone"
    cache_miss_reason: str | None = None
    mtp_history_snapshot: Any | None = None
    mtp_history_cache: list[Any] | None = None
    cache_source: str = "ram"
    ssd_cache_hit: bool = False
    ssd_cached_tokens: int = 0
    ssd_restore_s: float = 0.0
    extra_state: dict[str, Any] | None = None
    # True when trunk KV + GDN state was reused via trunk_fingerprint match
    # while incompatible MTP state (e.g. different draft head or policy) was
    # cleanly reset instead of triggering a full re-prefill.
    mtp_state_reset: bool = False


class QueuedPersistenceCancelError(RuntimeError):
    """The idle lane failed to cancel queued jobs that hold released entries.

    A queued settle or SSD encode keeps its entry's arrays until it runs or
    is cancelled. A cancel that raised left the job queued, so its entry
    stays tracked (``queued_persistence`` still counts what it holds) and the
    failure reaches the caller instead of passing as memory given back (the
    review of 23a94abf: the tracking was dropped before the cancel, whose
    error was swallowed, and a queued closure kept 1 GiB while the queued
    bytes read zero). ``failures`` pairs each key with its error;
    ``receipt`` is what the operation did before raising.
    """

    def __init__(
        self,
        failures: list[tuple[str, str]],
        *,
        cancelled: int = 0,
        keys: set[str] | None = None,
    ) -> None:
        self.failures = list(failures)
        self.cancelled = int(cancelled)
        self.keys = set(keys or ())
        self.receipt: Any = None
        first = self.failures[0] if self.failures else ("", "")
        super().__init__(
            f"{len(self.failures)} queued persistence job(s) could not be "
            f"cancelled (first: {first[0]}: {first[1]})"
        )


_PREFETCH_UNSET = object()


def compute_ple_file_cache_headroom_bytes(
    streamed_table_bytes: int,
    total_ram_bytes: int | None = None,
) -> int:
    """OS page-cache headroom reserved so macOS never evicts an SSD-streamed PLE table.

    On a 128 GiB Mac with an 11.9 GiB streamed PLE n-gram table, reserves >= 14 GiB
    so wired allocations + SessionBank RAM never starve ``file_backed_bytes`` and
    trigger NVMe pagein storms or Level-4 pressure trims.
    """
    streamed = max(0, int(streamed_table_bytes or 0))
    if streamed <= 0:
        return 0
    gib = 1024**3
    target = max(14 * gib, streamed + 2 * gib) if streamed >= 8 * gib else (streamed + 2 * gib)
    if total_ram_bytes is not None and int(total_ram_bytes) > 0:
        target = min(target, max(0, int(total_ram_bytes) // 4))
    return int(target)


def compute_ple_aware_bank_ceiling_bytes(
    base_ceiling_bytes: int,
    *,
    bank_total_bytes: int,
    ple_headroom_bytes: int,
    available_bytes: int | None = None,
    resident_footprint_bytes: int | None = None,
    memory_limit_bytes: int | None = None,
    total_ram_bytes: int | None = None,
    model_weights_bytes: int = 0,
    min_floor_bytes: int = 512 * 1024**2,
) -> int:
    """Tighten SessionBank RAM ceiling to preserve OS file-cache headroom for streamed PLE.

    Uses process physical footprint (``resident_footprint_bytes``) against the real
    RAM/memory-limit envelope when provided because macOS ``available_bytes`` counts
    purgeable PLE file-cache pages as available and misses PLE starvation storms.
    """
    cap = max(1, int(base_ceiling_bytes))
    reserve = max(0, int(ple_headroom_bytes or 0))
    if reserve <= 0:
        return cap
    gib = 1024**3
    floor = max(1, min(cap, int(min_floor_bytes)))
    if (
        total_ram_bytes is not None
        and int(total_ram_bytes) > 0
        and int(model_weights_bytes or 0) > 0
    ):
        os_reserve = min(16 * gib, max(4 * gib, int(total_ram_bytes) // 8))
        static_cap = max(
            floor,
            int(total_ram_bytes) - int(model_weights_bytes) - reserve - os_reserve,
        )
        cap = min(cap, static_cap)
    if resident_footprint_bytes is not None and int(resident_footprint_bytes) > 0:
        envelopes: list[int] = []
        if (
            memory_limit_bytes is not None
            and not isinstance(memory_limit_bytes, bool)
            and int(memory_limit_bytes) > 0
        ):
            envelopes.append(int(memory_limit_bytes))
        if (
            total_ram_bytes is not None
            and not isinstance(total_ram_bytes, bool)
            and int(total_ram_bytes) > 0
        ):
            fp_os_reserve = min(36 * gib, max(8 * gib, int(int(total_ram_bytes) * 0.28)))
            envelopes.append(max(0, int(total_ram_bytes) - fp_os_reserve))
        if envelopes:
            fp_ceiling = max(0, min(envelopes) - reserve - 2 * gib)
            fp_margin = fp_ceiling - int(resident_footprint_bytes)
            fp_cap = max(floor, int(bank_total_bytes) + fp_margin)
            cap = min(cap, fp_cap)
    if available_bytes is not None:
        # Keep available_bytes (free + file_backed) >= ple_headroom_bytes + 2 GiB
        # so file_backed_bytes stays comfortably above the streamed PLE table.
        avail_margin = int(available_bytes) - (reserve + 2 * gib)
        live_cap = max(floor, int(bank_total_bytes) + avail_margin)
        cap = min(cap, live_cap)
    return max(1, int(cap))


class SessionBank:
    """In-memory exact prefix table for warm target prefill."""

    def __init__(
        self,
        *,
        max_entries: int | None = None,
        max_lanes: int | None = None,
        max_bytes: int = DEFAULT_MAX_BYTES,
        per_session_max_bytes: int = DEFAULT_PER_SESSION_MAX_BYTES,
        idle_ttl_s: float = DEFAULT_IDLE_TTL_S,
        cold_tier: Any | None = None,
        checkpoint_budget_bytes: int | None = None,
        runtime: Any | None = None,
        bank_schema_version: int = BANK_SCHEMA_VERSION,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        strict_schema_version: bool = False,
    ) -> None:
        resolved_max_entries = auto_max_entries(
            max_lanes=max_lanes, explicit_override=max_entries
        )
        if checkpoint_budget_bytes is not None and checkpoint_budget_bytes < 0:
            raise ValueError("checkpoint_budget_bytes must be >= 0")
        if max_bytes < 1:
            raise ValueError("max_bytes must be >= 1")
        if per_session_max_bytes < 1:
            raise ValueError("per_session_max_bytes must be >= 1")
        if idle_ttl_s <= 0:
            raise ValueError("idle_ttl_s must be > 0")
        self.max_entries = int(resolved_max_entries)
        self.max_bytes = int(max_bytes)
        self.per_session_max_bytes = int(per_session_max_bytes)
        # Bytes of recurrent checkpoints (GDN boundary records) one entry's
        # set may hold: every prefill's checkpoint list, every inherited
        # set and every stored entry keeps its anchors within it
        # (mtplx.checkpoint_anchors). None keeps what the prefill memory plan
        # has always priced, MTPLX_GDN_BOUNDARY_MAX (8) checkpoints of the
        # model at hand; the engine sets it from the memory budget.
        self.checkpoint_budget_bytes: int | None = (
            None if checkpoint_budget_bytes is None else int(checkpoint_budget_bytes)
        )
        self.idle_ttl_s = float(idle_ttl_s)
        self._entries: dict[tuple[int, ...], SessionBankEntry] = {}
        # The beginnings that conversations shared when they left each other (``learn_parting_place``), oldest first.
        self._parting_places: tuple[Any, ...] = ()
        self.last_miss_reason: str | None = None
        self.last_put_nbytes: int = 0
        self.last_put_skipped_oversized_snapshot: bool = False
        # Sessions whose latest generation-final snapshot was refused for size
        # (issue #499, 2026-09-16 repro): the next restore of that conversation
        # names the refusal as the miss instead of the cold tier's prefix miss,
        # which only says the SSD had nothing either.
        self._oversized_skips: dict[str | None, dict[str, Any]] = {}
        self.last_oversized_skip: dict[str, Any] | None = None
        self._oversized_warned_sessions: set[str | None] = set()
        # Bounded: appended on every eviction/skip for the daemon's lifetime;
        # health snapshots only ever read the newest entries, so an unbounded
        # list is pure retention on long-running agent servers.
        self.eviction_log: deque[dict[str, Any]] = deque(maxlen=256)
        # Cumulative prefix restore counters (RAM and SSD) and routine
        # same-session lease handoffs, kept distinct from real evictions.
        self.ram_hits: int = 0
        self.ssd_hits: int = 0
        self.lease_handoffs: int = 0
        self._session_hits: dict[str, int] = {}
        self.active_pin_ttl_s = _active_session_pin_ttl_s()
        self.anon_active_pin_ttl_s = _anon_active_session_pin_ttl_s()
        self._session_last_active: dict[str, float] = {}
        self.per_session_max_entries = _per_session_max_entries()
        self._maintenance = threading.local()
        self.cold_tier = cold_tier
        self._runtime_validators: dict[str, Any] = {}
        self._block_draft_runtimes: dict[int, Any] = {}
        if runtime is not None:
            self._remember_runtime_validator(runtime)
        # Optional idle-lane dispatcher for SSD cold-tier enqueues. Post-#169
        # put_entry encodes the full-KV payload at enqueue time, so calling it
        # synchronously from a request/stream tail pays the byte conversion
        # there. The server wires this to the model scheduler's idle lane;
        # when unset (tests, CLI paths without a scheduler) the enqueue stays
        # synchronous, preserving legacy behavior.
        self.cold_enqueue_dispatch: Callable[[Callable[[], None]], Any] | None = None
        # The chat on its way to the SSD while the engine works for others.
        self._chat_save: ChatSave | None = None
        self._save_next: SessionBankEntry | None = None
        self._next_save_look = 0.0
        # Cancels the PENDING idle-lane persistence job filed under a
        # coalesce key (cold_persistence_key) and returns how many it dropped.
        # The server wires it to the model scheduler; the memory guard calls it
        # when it releases an idle session whose newest entry is not on disk
        # yet, because the queued job holds that entry's arrays until it runs.
        self.cold_enqueue_cancel: Callable[[str], int] | None = None
        # Ends the rest of queued saves (``hurry_idle_persistence``). Without it no chat rests longer than ``REST_S``.
        self.cold_enqueue_hurry: Callable[..., None] | None = None
        self._server_stops = False
        self._mac_is_short = False
        # Agents whose last answer called no tool: it was their report, and as a rule nobody goes on from there.
        self._reported: set[str] = set()
        # The beginnings agents share that the SSD has (``SessionBankEntry._pinned_prefix_digests``).
        self._beginnings_saved: set[str] = set()
        # The entry each coalesce key's PENDING persistence job was filed
        # for (the dispatcher keeps only the newest job per key). A release
        # cancels a key only when this entry is among the ones it frees, so
        # a kept sibling never loses its scheduled durable copy.
        self._persistence_pending: dict[str, "weakref.ref[SessionBankEntry]"] = {}
        # Unique per-dispatch identity token and pinning flag paired with each key in
        # ``_persistence_pending``: tokens prevent an async worker that starts before
        # dispatch returns from leaving a stale pending row behind, and pinning flags
        # keep ``pins=False`` live-ref jobs from blocking evicted payload release.
        self._persistence_pending_token: dict[str, object] = {}
        self._persistence_pending_pins: dict[str, bool] = {}
        # Since when the chat under each key has had something the SSD does not have.
        self._persistence_pending_since: dict[str, float] = {}
        # Guards every read-then-write of that map (a job starting, a
        # dispatch, a cancel, a job the dispatcher dropped): a leaf lock,
        # never held while calling out.
        self._persistence_pending_lock = threading.Lock()
        # Monotonic per-key persistence generation and in-flight tracking so
        # stale async canonical SSD saves or interrupted retries never
        # overwrite a newer generation and flush_persistence() drains cleanly.
        self._persistence_generation: dict[str, int] = {}
        self._persistence_in_flight: int = 0
        self._persistence_active: dict[int, int] = {}
        self._persistence_active_refs: dict[int, SessionBankEntry] = {}
        self._persistence_deferred_release: dict[int, tuple[SessionBankEntry, bool]] = {}
        self._persistence_futures: set[Any] = set()
        self._persistence_done_cv = threading.Condition(self._persistence_pending_lock)
        self.last_restore_source: str | None = None
        self.last_ssd_restore_s: float = 0.0
        self.last_prefix_diagnostic: dict[str, Any] | None = None
        # Dynamic budget ceiling (memory_plan.bank_dynamic_ceiling): the
        # bank takes all free memory while live KV is small and yields as a
        # long-context request's KV actually materializes — the #305 fix's
        # "guard that turns on". None (tests, CLI without a plan) keeps
        # max_bytes as the only bound, byte-identical to legacy behavior.
        self.dynamic_ceiling_fn: Callable[[], int] | None = None
        # The group driver, whose page pools chats that ended beside others still live in.
        self.page_pools: Any = None
        self.last_dynamic_ceiling_bytes: int | None = None
        self.ceiling_before_rehearsal: int | None = None
        self.dynamic_ceiling_errors: int = 0
        # Chats that left memory because a request that begins like them, or an answer under way, had no other room, and how
        # many of those the SSD could not take: they are read again.
        self.last_way_out_chats: int = 0
        self.last_way_out_unsaved: int = 0
        self.file_cache_headroom_bytes: int = 0
        # MTPLX_SESSION_BANK_PROTECTED_TERMINAL, resolved ONCE here so a bank keeps
        # one eviction policy for its whole life (see the gate's docstring).
        self.protect_newest_extending: bool = _protected_terminal_enabled()
        # Deflections: how many times publishing a shorter input-prompt
        # fallback would have evicted the newest terminal extending it and
        # took another victim instead.
        self.protected_rejections: int = 0
        # MTPLX_SESSION_BANK_SHED_BOUNDARIES, resolved ONCE here (see the gate's
        # docstring for the 2026-09-01 15.79 s receipt this exists to fix).
        self.shed_gdn_boundaries_to_fit: bool = _shed_boundaries_enabled()
        self.boundary_shed_puts: int = 0
        self.boundary_shed_records: int = 0
        # V3 immutable bank schema & execution-profile identity (Contract C5 / P2-3 / B8).
        self.bank_schema_version: int = int(bank_schema_version)
        self.execution_profile_digest: str | None = (
            str(execution_profile_digest) if execution_profile_digest is not None else None
        )
        self.kv_layout: str | None = (
            str(kv_layout).strip().lower() if kv_layout is not None else None
        )
        self.compute_mode: str | None = (
            str(compute_mode).strip().lower() if compute_mode is not None else None
        )
        self.strict_schema_version: bool = bool(
            strict_schema_version
            or self.execution_profile_digest is not None
            or self.kv_layout is not None
            or self.compute_mode is not None
        )
        # Counted clean re-read telemetry on schema version or profile digest mismatch.
        self.schema_mismatch_rereads: int = 0
        self.profile_digest_mismatch_rereads: int = 0
        # Ref-counted active borrower / donor holds (Stage 0 guarantee):
        # entries under an active hold are spared through insertion,
        # retirement, supersession, retention, and admission shrinking, and
        # any deferred retirement runs automatically when the last hold drops.
        self._donor_holds_lock = threading.Lock()
        self._donor_holds: dict[tuple[int, ...], int] = {}
        self._read_along_counts: dict[str, int] = {}
        self.read_along_parents: frozenset[str] = frozenset()
        self._deferred_donor_retirements: dict[tuple[int, ...], dict[str, Any]] = {}

    def _resolve_v3_identity(
        self,
        *,
        policy_fingerprint: str | None,
        bank_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        for_write: bool = False,
    ) -> tuple[int, str | None, str | None, str | None, str | None, bool]:
        """Resolve effective (schema_ver, digest, kv_layout, compute_mode, policy_fp, strict)."""
        eff_digest = (
            str(execution_profile_digest)
            if execution_profile_digest is not None
            else self.execution_profile_digest
        )
        eff_layout = (
            str(kv_layout).strip().lower() if kv_layout is not None else self.kv_layout
        )
        eff_mode = (
            str(compute_mode).strip().lower() if compute_mode is not None else self.compute_mode
        )
        explicit_v3 = (
            bank_schema_version is not None
            or eff_digest is not None
            or eff_layout is not None
            or eff_mode is not None
            or self.strict_schema_version
        )
        eff_schema = (
            int(bank_schema_version)
            if bank_schema_version is not None
            else int(self.bank_schema_version)
        )
        if explicit_v3 and (for_write or eff_digest is not None or eff_layout is not None or eff_mode is not None or self.strict_schema_version or bank_schema_version is not None):
            eff_fp = build_bank_policy_fingerprint(
                policy_fingerprint,
                bank_schema_version=eff_schema,
                execution_profile_digest=eff_digest,
                kv_layout=eff_layout,
                compute_mode=eff_mode,
            )
        else:
            eff_fp = policy_fingerprint
        return eff_schema, eff_digest, eff_layout, eff_mode, eff_fp, explicit_v3

    def matches_restore_identity(
        self,
        entry: SessionBankEntry,
        *,
        model_path: str | None = None,
        mtp_enabled: bool | None = None,
        hidden_variant: str | None = None,
        template_hash: str | None = None,
        mtp_history_policy: str | None = None,
        draft_head_identity: str | None = None,
        policy_fingerprint: str | None = None,
        trunk_fingerprint: str | None = None,
        bank_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
    ) -> bool:
        """Canonical restore identity predicate using the bank's V3 profile stamping."""
        (
            eff_schema_ver,
            eff_profile_digest,
            eff_kv_layout,
            eff_compute_mode,
            eff_policy_fp,
            _strict_v3,
        ) = self._resolve_v3_identity(
            policy_fingerprint=policy_fingerprint,
            bank_schema_version=bank_schema_version,
            execution_profile_digest=execution_profile_digest,
            kv_layout=kv_layout,
            compute_mode=compute_mode,
            for_write=False,
        )
        return _restore_identity_compatible(
            entry,
            model_path=model_path,
            mtp_enabled=mtp_enabled,
            hidden_variant=hidden_variant,
            template_hash=template_hash,
            mtp_history_policy=mtp_history_policy,
            draft_head_identity=draft_head_identity,
            policy_fingerprint=eff_policy_fp,
            trunk_fingerprint=trunk_fingerprint,
            bank_schema_version=eff_schema_ver,
            execution_profile_digest=eff_profile_digest,
            kv_layout=eff_kv_layout,
            compute_mode=eff_compute_mode,
        )

    def _check_entry_v3_header(
        self,
        entry: SessionBankEntry,
        *,
        expected_schema_version: int,
        execution_profile_digest: str | None,
        kv_layout: str | None,
        compute_mode: str | None,
        count_mismatch: bool = True,
    ) -> str | None:
        """Validate entry schema version & profile digest; return miss reason or None."""
        entry_schema = int(getattr(entry, "bank_schema_version", LEGACY_BANK_SCHEMA_VERSION))
        if entry_schema != int(expected_schema_version):
            if count_mismatch:
                self.schema_mismatch_rereads += 1
            return CacheMissReason.SCHEMA_VERSION_MISMATCH.value
        if (
            execution_profile_digest is not None
            and getattr(entry, "execution_profile_digest", None) != execution_profile_digest
        ):
            if count_mismatch:
                self.profile_digest_mismatch_rereads += 1
            return CacheMissReason.PROFILE_DIGEST_MISMATCH.value
        if kv_layout is not None and getattr(entry, "kv_layout", None) != kv_layout:
            if count_mismatch:
                self.profile_digest_mismatch_rereads += 1
            return CacheMissReason.PROFILE_DIGEST_MISMATCH.value
        if compute_mode is not None and getattr(entry, "compute_mode", None) != compute_mode:
            if count_mismatch:
                self.profile_digest_mismatch_rereads += 1
            return CacheMissReason.PROFILE_DIGEST_MISMATCH.value
        return None

    # Capability marker for generation: near_prefix_candidates accepts
    # min_restore_tokens so resident-duplicate eligibility mirrors the
    # caller's serve gates. Explicit attribute; no signature inspection.
    SUPPORTS_NEAR_PREFIX_MIN_RESTORE = True

    def _remember_runtime_validator(self, runtime: Any) -> None:
        if runtime is None:
            return
        try:
            self._block_draft_runtimes[id(runtime)] = weakref.ref(runtime)
        except TypeError:
            pass
        if callable(getattr(runtime, "can_restore_session_boundary", None)) or callable(
            getattr(runtime, "session_snapshot_matches_prefix", None)
        ):
            model_path = getattr(runtime, "model_path", None)
            if model_path is not None:
                self._runtime_validators[str(model_path)] = runtime

    def _release_unbounded_block_draft_rings_for(
        self,
        *,
        entry: SessionBankEntry | None = None,
        token_keys: Sequence[tuple[int, int]] = (),
        session_ids: Iterable[str] = (),
        release_all_unbounded: bool = False,
    ) -> int:
        if not self._block_draft_runtimes:
            return 0
        keys = list(token_keys)
        sids = [str(sid) for sid in session_ids if sid]
        if entry is not None:
            tids = tuple(entry.token_ids)
            keys.append((len(tids), hash(tids)))
            if entry.session_id and not self.has_session_entries(entry.session_id):
                sids.append(str(entry.session_id))
        if not release_all_unbounded and not keys and not sids:
            return 0
        from .generation import _release_unbounded_block_draft_rings

        freed = 0
        for rt_id, ref in list(self._block_draft_runtimes.items()):
            rt = ref()
            if rt is None:
                self._block_draft_runtimes.pop(rt_id, None)
                continue
            try:
                freed += int(
                    _release_unbounded_block_draft_rings(
                        rt,
                        token_keys=keys,
                        session_ids=sids,
                        release_all_unbounded=release_all_unbounded,
                    )
                    or 0
                )
            except Exception:
                pass
        return freed

    def _resolve_boundary_runtime(
        self, runtime: Any | None, model_path: str | None
    ) -> Any | None:
        if runtime is not None:
            return runtime
        if model_path is not None:
            return self._runtime_validators.get(str(model_path))
        return None

    def __len__(self) -> int:
        return len(self._entries)

    def has_resident_prefix(self, token_ids: Sequence[int]) -> bool:
        """True when an exact or covering RAM-resident snapshot already covers ``token_ids``.

        For recurrent entries strictly longer than ``token_ids``, requires an
        already-resident restorable checkpoint at the exact length ``len(token_ids)``
        without forcing lazy boundary hydration.
        """
        prefix = tuple(int(t) for t in token_ids)
        if not prefix:
            return False
        if prefix in self._entries:
            return True
        plen = len(prefix)
        for key, entry in list(self._entries.items()):
            if len(key) < plen or key[:plen] != prefix:
                continue
            entry_tokens = getattr(entry, "token_ids", key)
            if not getattr(entry, "has_recurrent", False):
                if _restorable_boundary(entry_tokens, plen):
                    return True
                continue
            # Pure residency check: inspect only already-resident gdn_boundaries
            # without triggering lazy gdn_boundary_loader hydration.
            for record in getattr(entry, "gdn_boundaries", None) or ():
                if (
                    record
                    and int(record[0]) == plen
                    and len(record) > 1
                    and record[1] is not None
                    and _restorable_boundary(entry_tokens, plen)
                ):
                    return True
        return False

    @property
    def total_nbytes(self) -> int:
        # Snapshot the values: /health reads this from a server thread while
        # the model owner mutates the dict inside put() (#487 -- a
        # "dictionary changed size during iteration" 500 counts as a
        # watchdog miss in the app). list() of a dict is atomic under the GIL.
        #
        # held_nbytes, not nbytes (#456): a live-reference lease has no
        # snapshot and recorded 0 here while pinning a whole paged KV. Every
        # reader of this total is a memory guard, and each one failed the same
        # way: the admission shed (gated on a non-zero total) reported
        # "nothing sheddable", shrink_to_bytes never entered its loop, and the
        # dynamic ceiling (working set = active - weights - this total) took
        # the lease for working set and evicted the durable snapshots instead.
        return sum(entry.held_nbytes for entry in list(self._entries.values()))

    @property
    def lease_entries(self) -> int:
        return sum(1 for entry in list(self._entries.values()) if entry.live_ref_only)

    @property
    def lease_nbytes(self) -> int:
        """The part of ``total_nbytes`` held by live-reference leases."""
        return sum(
            entry.held_nbytes
            for entry in list(self._entries.values())
            if entry.live_ref_only
        )

    def _sync_entry_hits(self, entry: SessionBankEntry) -> None:
        """Fold direct ``entry.hits += 1`` increments from near-prefix or
        batched callers into the bank's cumulative hit counters once."""
        current = int(getattr(entry, "hits", 0) or 0)
        counted = int(getattr(entry, "_bank_counted_hits", 0) or 0)
        delta = current - counted
        if delta <= 0:
            return
        entry._bank_counted_hits = current
        source = (
            "ssd"
            if bool(getattr(entry, "ssd_cache_hit", False))
            or str(getattr(entry, "cache_source", "ram") or "ram") == "ssd"
            else "ram"
        )
        if source == "ssd":
            self.ssd_hits += delta
        else:
            self.ram_hits += delta
        if entry.session_id:
            sid = str(entry.session_id)
            self._session_hits[sid] = int(self._session_hits.get(sid, 0)) + delta

    def _record_entry_hit(
        self, entry: SessionBankEntry, *, source: str = "ram"
    ) -> None:
        """Increment hit counters on ``entry`` and bank-wide cumulative totals."""
        self._sync_entry_hits(entry)
        entry.hits = int(getattr(entry, "hits", 0) or 0) + 1
        entry._bank_counted_hits = int(entry.hits)
        if source == "ssd":
            self.ssd_hits += 1
        else:
            self.ram_hits += 1
        if entry.session_id:
            sid = str(entry.session_id)
            self._session_hits[sid] = int(self._session_hits.get(sid, 0)) + 1

    def mark_prefix_hit(
        self, entry: SessionBankEntry, *, source: str = "ram"
    ) -> None:
        """Public helper for callers recording a restore hit on an entry."""
        is_ssd = (
            source == "ssd"
            or bool(getattr(entry, "ssd_cache_hit", False))
            or str(getattr(entry, "cache_source", "ram") or "ram") == "ssd"
        )
        eff_source = "ssd" if is_ssd else source
        if eff_source == "ssd":
            if bool(getattr(entry, "_ssd_hit_credited", False)):
                return
            setattr(entry, "_ssd_hit_credited", True)
        self._record_entry_hit(entry, source=eff_source)
        if eff_source == "ssd":
            self._commit_deferred_cold_hit(entry)

    def _commit_deferred_cold_hit(self, entry: SessionBankEntry) -> None:
        if not bool(getattr(entry, "_cold_hit_deferred", False)):
            return
        setattr(entry, "_cold_hit_deferred", False)
        cold = self.cold_tier
        commit = getattr(cold, "record_accepted_restore", None) if cold is not None else None
        if callable(commit):
            commit(
                str(getattr(entry, "_cold_entry_id", "") or ""),
                exact_point_taken=bool(getattr(entry, "_cold_exact_point_taken", False)),
            )

    def _cache_ref_is_donor_held(self, cache: list[Any] | None) -> bool:
        """Whether any actively held donor points at ``cache``."""
        if cache is None:
            return False
        held = self.protected_donor_keys()
        if not held:
            return False
        for key in held:
            held_entry = self._entries.get(key)
            if held_entry is not None and held_entry.cache_ref is cache:
                return True
        return False

    @contextmanager
    def protect_read_along_parent(self, session_id: str) -> Iterator[None]:
        """Protect a chat while an OpenCode side request runs on a separate slot.

        Unlike a donor hold, this follows the session across commits and lets
        its own next turn take the live lease. Publish immutable snapshots so
        memory checks need neither the registry lock nor a generation slot.
        """
        with self._donor_holds_lock:
            self._read_along_counts[session_id] = self._read_along_counts.get(session_id, 0) + 1
            self.read_along_parents = frozenset(self._read_along_counts)
        try:
            protect = getattr(self.cold_tier, "protect_read_along_parent", None)
            with protect(session_id) if callable(protect) else nullcontext():
                yield
        finally:
            became_unprotected = False
            with self._donor_holds_lock:
                self._read_along_counts[session_id] -= 1
                if not self._read_along_counts[session_id]:
                    del self._read_along_counts[session_id]
                    self.read_along_parents = frozenset(self._read_along_counts)
                    became_unprotected = True
            if became_unprotected:
                # Entries spared while the summary ran must re-enter normal
                # session and bank budgets as soon as its last reader exits.
                current = [
                    entry for entry in list(self._entries.values())
                    if entry.session_id == session_id
                ]
                newest = max(current, key=lambda entry: entry.prefix_len, default=None)
                if newest is not None:
                    self._enforce_session_entry_retention(session_id, protected_tokens=())
                    self._release_stale_session_leases(newest)
                self._evict_if_needed()

    def acquire_donor_hold(self, key: Sequence[int]) -> Callable[[], None]:
        """Hold ``key`` against retirement/eviction while a borrower uses it.

        Returns an idempotent release callback. When the last hold on ``key``
        drops, any deferred retirement re-evaluates coverage and transfers
        required state (seed logits, pins, aux, hits) before retiring, and
        budget enforcement runs so excess memory never stays resident.
        """
        norm_key = as_token_tuple(key)
        with self._donor_holds_lock:
            self._donor_holds[norm_key] = int(self._donor_holds.get(norm_key, 0)) + 1
        released = False

        def _release() -> None:
            nonlocal released
            deferred: dict[str, Any] | None = None
            last_hold_dropped = False
            with self._donor_holds_lock:
                if released:
                    return
                released = True
                count = int(self._donor_holds.get(norm_key, 0))
                if count <= 1:
                    self._donor_holds.pop(norm_key, None)
                    deferred = self._deferred_donor_retirements.pop(norm_key, None)
                    last_hold_dropped = True
                else:
                    self._donor_holds[norm_key] = count - 1
            if not last_hold_dropped:
                return
            if deferred is not None:
                entry: SessionBankEntry = deferred["entry"]
                reason = str(deferred["reason"])
                is_routine = bool(deferred["routine"])
                requires_cover = bool(deferred["requires_cover"])
                preferred_target: SessionBankEntry | None = deferred.get("preferred_target")
                enforce_retention = bool(deferred.get("enforce_retention", False))
                if self._entries.get(entry.token_ids) is entry:
                    should_retire = False
                    keep_logits = False
                    if requires_cover:
                        if not self._entry_is_usable_donor(entry):
                            should_retire = True
                        else:
                            cover = self._any_other_resident_covers(
                                entry, preferred=preferred_target
                            )
                            if cover is not None:
                                keep_logits = self._transfer_superseded_state(cover, entry)
                                should_retire = True
                    elif reason != "session_entry_retention":
                        if (
                            preferred_target is not None
                            and self._entries.get(preferred_target.token_ids)
                            is preferred_target
                        ):
                            if (
                                preferred_target.live_ref_only
                                and preferred_target.boundary_logits is None
                                and entry.cache_ref is preferred_target.cache_ref
                                and entry.logits is not None
                                and preferred_target.token_ids[: entry.prefix_len]
                                == entry.token_ids
                                and any(
                                    int(r[0]) == entry.prefix_len
                                    for r in preferred_target.gdn_boundaries
                                )
                            ):
                                preferred_target.boundary_logits = (
                                    entry.prefix_len,
                                    entry.logits,
                                )
                                preferred_target.lease_aux_nbytes += _tree_nbytes(
                                    entry.logits
                                )
                                keep_logits = True
                            if entry.session_id == preferred_target.session_id:
                                self._inherit_entry_hits(preferred_target, entry)
                        should_retire = True
                    if should_retire:
                        if is_routine:
                            self._retire_superseded_lease(entry, keep_logits=keep_logits)
                        else:
                            self._evict_entry(
                                entry, reason=reason, keep_logits=keep_logits
                            )
                if enforce_retention and self._entries.get(entry.token_ids) is entry:
                    self._enforce_session_entry_retention(
                        entry.session_id, protected_tokens=()
                    )
            # Re-enforce RAM/entry/per-session budgets once the hold is gone so
            # entries temporarily spared alongside the held donor never stay over budget.
            self._evict_if_needed()

        return _release

    @contextmanager
    def hold_donor(self, key: Sequence[int]) -> Iterator[None]:
        release = self.acquire_donor_hold(key)
        try:
            yield
        finally:
            release()

    @contextmanager
    def hold_donors(self, keys: Sequence[Sequence[int]] | set[tuple[int, ...]]) -> Iterator[None]:
        releases = [self.acquire_donor_hold(key) for key in (keys or ())]
        try:
            yield
        finally:
            for release in reversed(releases):
                release()

    def protected_donor_keys(self) -> frozenset[tuple[int, ...]]:
        """Keys currently held by active borrowers."""
        with self._donor_holds_lock:
            return frozenset(self._donor_holds.keys())

    def _is_donor_held(self, key: tuple[int, ...]) -> bool:
        with self._donor_holds_lock:
            return int(self._donor_holds.get(key, 0)) > 0

    def _defer_donor_retirement(
        self,
        entry: SessionBankEntry,
        *,
        reason: str,
        routine: bool = False,
        requires_cover: bool = False,
        preferred_target: SessionBankEntry | None = None,
    ) -> bool:
        """Record a deferred retirement while ``entry`` is held by a borrower.

        Returns True if the entry is held and retirement was deferred, False if
        no hold is active so the caller should retire it now.
        """
        key = entry.token_ids
        with self._donor_holds_lock:
            if int(self._donor_holds.get(key, 0)) <= 0:
                return False
            existing = self._deferred_donor_retirements.get(key)
            if existing is not None and existing.get("entry") is entry:
                if reason == "session_entry_retention":
                    existing["enforce_retention"] = True
                    return True
                if (
                    reason == "superseded_by_longer_prefix"
                    and existing.get("reason") == "superseded_session_lease"
                ):
                    if preferred_target is not None:
                        existing["preferred_target"] = preferred_target
                    return True
                existing["reason"] = str(reason)
                existing["routine"] = bool(routine)
                existing["requires_cover"] = bool(requires_cover)
                if preferred_target is not None:
                    existing["preferred_target"] = preferred_target
                return True
            self._deferred_donor_retirements[key] = {
                "entry": entry,
                "reason": str(reason),
                "routine": bool(routine),
                "requires_cover": bool(requires_cover),
                "preferred_target": preferred_target,
                "enforce_retention": reason == "session_entry_retention",
            }
            return True

    def _inherit_entry_hits(
        self, target: SessionBankEntry, donor: SessionBankEntry
    ) -> None:
        """Carry hit counts from a replaced/superseded same-session entry onto
        its successor without double-counting in cumulative bank totals."""
        self._sync_entry_hits(donor)
        self._sync_entry_hits(target)
        donor_hits = int(getattr(donor, "hits", 0) or 0)
        if donor_hits > 0:
            target.hits = int(getattr(target, "hits", 0) or 0) + donor_hits
            target._bank_counted_hits = (
                int(getattr(target, "_bank_counted_hits", 0) or 0) + donor_hits
            )

    def _seed_entry_hits_on_insert(
        self, tokens: tuple[int, ...], entry: SessionBankEntry
    ) -> None:
        """Preserve per-session hit continuity on same-key replacement or when
        a session re-enters RAM after an unbanked one-copy SSD restore."""
        prior = self._entries.get(tokens)
        if prior is not None and prior is not entry and prior.session_id == entry.session_id:
            self._inherit_entry_hits(entry, prior)
            return
        if entry.session_id:
            sid = str(entry.session_id)
            prior_session_hits = int(self._session_hits.get(sid, 0) or 0)
            if prior_session_hits > int(getattr(entry, "hits", 0) or 0) and not any(
                existing.session_id == sid for existing in list(self._entries.values())
            ):
                entry.hits = prior_session_hits
                entry._bank_counted_hits = prior_session_hits

    @property
    def total_hits(self) -> int:
        for entry in list(self._entries.values()):
            self._sync_entry_hits(entry)
        return int(self.ram_hits + self.ssd_hits)

    def rehearse(self, on: bool) -> None:
        """While an invented chat runs (``rehearsal.spare``) its memory is no reason for a saved one to leave. It asked
        the Mac and the engine for its room before it began, and gives it back in a second or two."""

        self.ceiling_before_rehearsal = None
        if on:
            self.ceiling_before_rehearsal = self.effective_max_bytes()

    def effective_max_bytes(self) -> int:
        """The byte budget in force right now.

        min(configured max, dynamic ceiling). A failing ceiling read must
        never take a put or an eviction down with it — the budget falls
        back to the static max and the failure is counted, not swallowed
        invisibly (dynamic_ceiling_errors rides the health snapshot).
        """
        limit = int(self.max_bytes)
        fn = self.dynamic_ceiling_fn
        if fn is None:
            return limit
        if self.ceiling_before_rehearsal is not None:
            return self.ceiling_before_rehearsal
        try:
            ceiling = int(fn())
        except Exception:
            self.dynamic_ceiling_errors += 1
            return limit
        self.last_dynamic_ceiling_bytes = ceiling
        # Pages of dropped chats that their group's pool gives back between two rounds. The ceiling takes them for
        # somebody's working memory, and without this every chat would go when one is enough.
        spare = 0 if self.page_pools is None else self.page_pools.spare_page_bytes()
        return max(1, min(limit, ceiling + spare))

    def _give_pages_back(self) -> None:
        """Memory is short, and chats went for it. What one of them had in its group's page pool goes back to the
        Mac only when that pool shrinks. Never for a chat that went for another reason: the group would move its
        pages at every turn, and again when the next agent comes."""

        if self.page_pools is not None:
            self.page_pools.give_pages_back()

    def _over_its_plan(self) -> bool:
        """Whether the engine holds more than the Mac's memory allows it, everything counted."""

        try:
            return self.dynamic_ceiling_fn is not None and self.total_nbytes > int(self.dynamic_ceiling_fn())
        except Exception:
            return False  # ``effective_max_bytes`` counts the failure

    def touch_sessions(self, session_ids: Any) -> None:
        """Re-stamp the active pin for in-flight sessions.

        The pin is otherwise touched only at restore() and put() time, so a
        single generation longer than the 600 s TTL lost dynamic-ceiling
        protection mid-turn — the memory guard calls this each tick with
        the live requests' sessions (xhigh turns measured 618-624 s on
        2026-08-28, already past the TTL).
        """
        for session_id in session_ids or ():
            self._touch_session(str(session_id))
            self._reported.discard(str(session_id))  # it was asked again

    @contextmanager
    def maintenance_reads(self) -> Iterator[None]:
        """Restores in this block (this thread only) keep the entry's recency.

        The async postcommit re-renders a turn's history by restoring the
        turn's own prompt-prefix entry. That read is bank maintenance, not a
        client using the entry: letting it refresh last_access_s ranked the
        superseded prompt prefix above a sibling lineage under the
        per-session retention cap, and evicted the entry the next
        tool-fed retry needed.
        """
        depth = getattr(self._maintenance, "depth", 0)
        self._maintenance.depth = depth + 1
        try:
            yield
        finally:
            self._maintenance.depth = depth

    def _touch_session(self, session_id: str | None) -> None:
        if not session_id or self.active_pin_ttl_s <= 0:
            return
        now = time.monotonic()
        self._session_last_active[str(session_id)] = now
        if len(self._session_last_active) > 512:
            named_cutoff = now - self.active_pin_ttl_s
            anon_ttl = float(self.anon_active_pin_ttl_s)
            anon_cutoff = now - anon_ttl if anon_ttl > 0 else None
            self._session_last_active = {
                sid: ts
                for sid, ts in self._session_last_active.items()
                if (
                    (anon_cutoff is not None and ts >= anon_cutoff)
                    if _is_anon_session_id(sid)
                    else ts >= named_cutoff
                )
            }

    def _active_session_ids(self) -> set[str]:
        if self.active_pin_ttl_s <= 0 or not self._session_last_active:
            return set()
        now = time.monotonic()
        named_cutoff = now - self.active_pin_ttl_s
        anon_ttl = float(self.anon_active_pin_ttl_s)
        anon_cutoff = now - anon_ttl if anon_ttl > 0 else None
        active: set[str] = set()
        for sid, ts in list(self._session_last_active.items()):
            if _is_anon_session_id(sid):
                if anon_cutoff is not None and ts >= anon_cutoff:
                    active.add(sid)
            elif ts >= named_cutoff:
                active.add(sid)
        # A chat that waits for its agents is as active as they are.
        return active | {_main_session(sid) for sid in active}

    def warn_oversized_snapshot_skip(
        self, session_id: str | None, *, needed_nbytes: int
    ) -> None:
        """Loud once per session (#229): the point where a long conversation
        stops getting durable snapshots (a live-ref lease survives only until
        restart/displacement) and users read the resulting cold prefill as
        "the cache broke". Say exactly which knob raises the ceiling. Shared
        by put()'s oversized branch and the postcommit's byte projection so
        the ceiling is never silent regardless of which gate hits first.
        """
        if session_id in self._oversized_warned_sessions:
            return
        self._oversized_warned_sessions.add(session_id)
        print(
            "[mtplx] session-bank snapshot skipped: session "
            f"{session_id or 'anon'} needs "
            f"{int(needed_nbytes) / 2**30:.1f} GiB but the "
            "per-session cap is "
            f"{self.per_session_max_bytes / 2**30:.1f} GiB — longer "
            "contexts will re-prefill after restart/eviction. Raise "
            "MTPLX_SESSION_BANK_PER_SESSION_BYTES (e.g. "
            f"{max(1, int(needed_nbytes * 1.5) >> 30)}G) to keep "
            "caching this session.",
            flush=True,
        )

    def _effective_write_kv_layout(
        self,
        *,
        requested_kv_layout: str | None,
        bank_schema_version: int | None,
        execution_profile_digest: str | None,
        compute_mode: str | None,
        cache: Sequence[Any] | None = None,
        cache_snapshot: Any | None = None,
    ) -> str | None:
        """Bind published ``kv_layout`` to the actual QSA payload representation."""
        payload_layout = _infer_qsa_payload_kv_layout(
            cache=cache,
            cache_snapshot=cache_snapshot,
        )
        if payload_layout is None:
            return requested_kv_layout
        if payload_layout == _MIXED_QSA_KV_LAYOUT:
            return _MIXED_QSA_KV_LAYOUT
        has_v3_header = (
            requested_kv_layout is not None
            or self.kv_layout is not None
            or self.execution_profile_digest is not None
            or self.compute_mode is not None
            or self.strict_schema_version
            or bank_schema_version is not None
            or execution_profile_digest is not None
            or compute_mode is not None
        )
        if payload_layout == "qsa_sym_int8":
            return "qsa_sym_int8"
        # Dense QSA payload ("token_major"): never let a dense payload be mis-stamped as
        # "qsa_sym_int8", while preserving explicit dense layouts such as "dim_major_v".
        effective_target = (
            requested_kv_layout if requested_kv_layout is not None else self.kv_layout
        )
        effective_norm = (
            str(effective_target).strip().lower()
            if effective_target is not None and str(effective_target).strip()
            else None
        )
        if effective_norm == "qsa_sym_int8":
            return payload_layout
        if effective_norm is not None:
            return requested_kv_layout
        if has_v3_header:
            return payload_layout
        return requested_kv_layout

    def put(
        self,
        *,
        runtime: MTPLXRuntime,
        token_ids: list[int] | tuple[int, ...],
        cache: list[Any],
        logits: Any,
        hidden: Any | None,
        hidden_variant: str | None = None,
        keep_live_ref: bool = False,
        session_id: str | None = None,
        template_hash: str | None = None,
        mtp_history_policy: str | None = None,
        draft_head_identity: str | None = None,
        policy_fingerprint: str | None = None,
        trunk_fingerprint: str | None = None,
        bank_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        mtp_history_snapshot: Any | None = None,
        mtp_history_cache_ref: list[Any] | None = None,
        snapshot_epoch: int = 0,
        mtp_snapshot_epoch: int | None = None,
        nbytes_override: int | None = None,
        extra_state: dict[str, Any] | None = None,
        gdn_boundaries: list[tuple[int, CacheSnapshot]] | None = None,
        pinned_boundaries: Sequence[int] | None = None,
        rotatable_pinned_boundaries: Sequence[int] | None = None,
        system_tools_end: int | None = None,
        pinned_preamble: bool = False,
        boundary_aux_state: dict[int, dict[str, Any]] | None = None,
        timing_out: dict[str, Any] | None = None,
        lease_kv_offset: int | None = None,
        lease_mtp_offset: int | None = None,
        resumed_at: int | None = None,
        boundary_logits: tuple[int, Any] | None = None,
    ) -> SessionBankEntry | None:
        raw_policy_fp = policy_fingerprint
        resolved_write_layout = self._effective_write_kv_layout(
            requested_kv_layout=kv_layout,
            bank_schema_version=bank_schema_version,
            execution_profile_digest=execution_profile_digest,
            compute_mode=compute_mode,
            cache=cache,
        )
        if resolved_write_layout == _MIXED_QSA_KV_LAYOUT:
            self.last_put_nbytes = 0
            self.last_put_skipped_oversized_snapshot = False
            self.eviction_log.append(
                {
                    "reason": "skipped_mixed_qsa_kv_layout",
                    "session_id": session_id,
                    "prefix_len": len(token_ids),
                }
            )
            return None
        (
            eff_schema_ver,
            eff_profile_digest,
            eff_kv_layout,
            eff_compute_mode,
            eff_policy_fp,
            _strict_v3,
        ) = self._resolve_v3_identity(
            policy_fingerprint=policy_fingerprint,
            bank_schema_version=bank_schema_version,
            execution_profile_digest=execution_profile_digest,
            kv_layout=resolved_write_layout,
            compute_mode=compute_mode,
            for_write=True,
        )
        policy_fingerprint = eff_policy_fp
        eff_trunk_fp = (
            str(trunk_fingerprint)
            if trunk_fingerprint is not None
            else derive_trunk_fingerprint(raw_policy_fp)
        )
        # lease_kv_offset / lease_mtp_offset: where the entry's own tokens end
        # in a leased cache that already ran past them (return_lease); by
        # default, where the cache is now.
        # resumed_at: where the prefill behind this entry resumed a stored
        # conversation. A checkpoint there is kept ahead of the grid: it is
        # where the next turn resumes when this one's message is replaced.
        # timing_out: optional request-local dict the CALLER owns (never
        # shared bank state — puts run concurrently across the foreground,
        # postcommit, and batched lanes). Keys are written progressively as
        # phases are reached: trunk_snapshot_s, entry_build_s, cold_enqueue
        # {enabled, skip_reason, deferred, dispatch_elapsed_s,
        # synchronous_serialize_elapsed_s}. Early returns leave later keys
        # absent. Deferred cold-tier serialization is never charged here —
        # only the dispatch span is; the job itself runs on the idle lane.
        tokens = as_token_tuple(token_ids)
        if not tokens:
            raise ValueError("cannot store an empty prefix")
        if mtp_snapshot_epoch is not None and int(mtp_snapshot_epoch) != int(snapshot_epoch):
            raise ValueError("trunk and MTP snapshots must share the same commit boundary")
        self._remember_runtime_validator(runtime)
        self.last_put_nbytes = 0
        self.last_put_skipped_oversized_snapshot = False
        self._touch_session(session_id)
        cache_has_recurrent = any(not _is_trimmable(entry) for entry in (cache or []))
        cache_restore_floor = _cache_restore_floor(cache)
        cache_window_nbytes = _cache_window_nbytes(cache)
        attention_layers = _attention_layers(cache)
        normalized_boundaries = sorted(
            (
                (int(r[0]), r[1], r[2] if len(r) > 2 else None)
                for r in (gdn_boundaries or [])
                if int(r[0]) > 0
            ),
            key=lambda item: item[0],
        )
        if os.environ.get("MTPLX_DEBUG_PREFIX_DIVERGENCE"):
            print(
                f"[mtplx] bank-put: len={len(tokens)} "
                f"boundaries={[b[0] for b in normalized_boundaries]} "
                f"session={session_id}",
                file=sys.stderr,
                flush=True,
            )
        # The reader of records a donor still holds on disk. Only a put that
        # supplies no records can inherit one. A put whose own records are all
        # shed to fit its budget stores none and reads none back (#696).
        inherited_loader = None
        pinned_set: set[int] = {
            int(p)
            for p in (pinned_boundaries or ())
            if 0 < int(p) <= len(tokens) and _restorable_boundary(tokens, int(p))
        }
        rotatable_pinned_set: set[int] = {
            int(p)
            for p in (rotatable_pinned_boundaries or ())
            if 0 < int(p) <= len(tokens) and _restorable_boundary(tokens, int(p))
        }
        explicit_sys_end = (
            int(system_tools_end)
            if system_tools_end is not None and 0 < int(system_tools_end) <= len(tokens)
            else None
        )
        protected_permanent_positions: set[int] = set()
        if explicit_sys_end is not None and _restorable_boundary(tokens, explicit_sys_end):
            pinned_set.add(explicit_sys_end)
            protected_permanent_positions.add(explicit_sys_end)
        if pinned_preamble and _restorable_boundary(tokens, len(tokens)):
            pinned_set.add(len(tokens))
            protected_permanent_positions.add(len(tokens))
        merged_aux: dict[int, dict[str, Any]] = {}
        if boundary_aux_state:
            for raw_pos, aux_val in boundary_aux_state.items():
                pos = int(raw_pos)
                if 0 < pos <= len(tokens) and aux_val and _restorable_boundary(tokens, pos):
                    merged_aux[pos] = _clone_boundary_aux(aux_val)

        def _donor_compatible(candidate: SessionBankEntry) -> bool:
            return _restore_identity_compatible(
                candidate,
                model_path=str(runtime.model_path),
                mtp_enabled=bool(runtime.mtp_enabled),
                hidden_variant=hidden_variant,
                template_hash=template_hash,
                mtp_history_policy=mtp_history_policy,
                draft_head_identity=draft_head_identity,
                policy_fingerprint=policy_fingerprint,
                trunk_fingerprint=trunk_fingerprint,
                bank_schema_version=eff_schema_ver,
                execution_profile_digest=eff_profile_digest,
                kv_layout=eff_kv_layout,
                compute_mode=eff_compute_mode,
            )

        def _inherit_pinned_and_aux(donor: SessionBankEntry) -> None:
            for p in getattr(donor, "pinned_boundary_positions", None) or ():
                pos = int(p)
                if 0 < pos <= len(tokens) and _restorable_boundary(tokens, pos):
                    pinned_set.add(pos)
            for p in getattr(donor, "rotatable_pinned_positions", None) or ():
                pos = int(p)
                if 0 < pos <= len(tokens) and _restorable_boundary(tokens, pos):
                    rotatable_pinned_set.add(pos)
            donor_aux = getattr(donor, "boundary_aux_state", None)
            if isinstance(donor_aux, dict):
                for raw_pos, aux_val in donor_aux.items():
                    pos = int(raw_pos)
                    if (
                        0 < pos <= len(tokens)
                        and pos not in merged_aux
                        and aux_val
                        and _restorable_boundary(tokens, pos)
                    ):
                        merged_aux[pos] = _clone_boundary_aux(aux_val)

        if not normalized_boundaries:
            # Same-key replacement must not lose interior boundaries: the idle
            # postcommit re-put of a prompt-boundary entry (which restores
            # instead of re-prefilling, so it captures none) would otherwise
            # strip the store-on-prefill entry's boundaries and push the next
            # RAG-shape turn to a fail-closed cold prefill (found 2026-07-03).
            # Boundaries describe the token prefix, so an identical key keeps
            # them valid.
            prior = self._entries.get(tokens)
            if prior is not None and _donor_compatible(prior):
                if prior.gdn_boundaries:
                    normalized_boundaries = list(prior.gdn_boundaries)
                inherited_loader = getattr(prior, "gdn_boundary_loader", None)
                _inherit_pinned_and_aux(prior)
            if not normalized_boundaries and inherited_loader is None:
                # Prefix-entry inheritance (#121, 2026-07-16): walk matching
                # prefixes longest-first so a mismatched-effort/scope entry
                # never hides a valid shorter prefix donor (C2).
                prefix_donor = self.longest_prefix(tokens, predicate=_donor_compatible)
                if prefix_donor is not None:
                    normalized_boundaries = list(prefix_donor.gdn_boundaries)
                    inherited_loader = getattr(
                        prefix_donor, "gdn_boundary_loader", None
                    )
                    _inherit_pinned_and_aux(prefix_donor)
        else:
            # Merge missing checkpoints and pinned system+tools anchors from
            # the longest identity-compatible stored prefix donor.
            prefix_donor = self.longest_prefix(
                tokens,
                predicate=lambda cand: (
                    bool(
                        cand.gdn_boundaries
                        or cand.pinned_boundary_positions
                        or getattr(cand, "rotatable_pinned_positions", None)
                        or cand.boundary_aux_state
                    )
                    and getattr(cand, "gdn_boundary_loader", None) is None
                    and _donor_compatible(cand)
                ),
            )
            if prefix_donor is not None:
                if prefix_donor.gdn_boundaries:
                    supplied = {position for position, _state, _hidden in normalized_boundaries}
                    normalized_boundaries = sorted(
                        normalized_boundaries
                        + [
                            (int(r[0]), r[1], r[2] if len(r) > 2 else None)
                            for r in prefix_donor.gdn_boundaries
                            if 0 < int(r[0]) <= len(tokens) and int(r[0]) not in supplied
                        ],
                        key=lambda item: item[0],
                    )
                _inherit_pinned_and_aux(prefix_donor)
        normalized_boundaries = self._points_held_once(tokens, normalized_boundaries, _donor_compatible)
        detected_sys_end = (
            explicit_sys_end if explicit_sys_end is not None else system_segment_end(tokens)
        )
        if (
            detected_sys_end is not None
            and any(int(r[0]) == detected_sys_end for r in normalized_boundaries)
            and _restorable_boundary(tokens, detected_sys_end)
        ):
            pinned_set.add(int(detected_sys_end))
            protected_permanent_positions.add(int(detected_sys_end))
        # Separate replaceable reply-end pins from permanent preamble/system pins.
        # Legacy callers and persisted entries tagged reply ends via pinned_boundaries
        # with ``reply_fold`` in boundary_aux_state: classify them as rotatable so
        # multi-turn sessions rotate recent reply ends instead of freezing after turn 8.
        for pos in list(pinned_set):
            if pos not in protected_permanent_positions and (
                pos in rotatable_pinned_set or _is_reply_fold_aux(merged_aux.get(pos))
            ):
                pinned_set.discard(pos)
                rotatable_pinned_set.add(pos)
        rotatable_pinned_set -= pinned_set
        # Transient live rollback anchors for THIS entry (not inherited into future
        # turns): protect the prompt rewind anchor at len(tokens) on active leases
        # (_lease_rewind_anchor) and any boundary_logits anchor.
        rollback_positions: set[int] = set()
        if keep_live_ref and any(int(r[0]) == len(tokens) for r in normalized_boundaries):
            rollback_positions.add(len(tokens))
        if boundary_logits is not None and boundary_logits[1] is not None:
            bl_pos_cand = int(boundary_logits[0])
            if 0 < bl_pos_cand < len(tokens):
                rollback_positions.add(bl_pos_cand)
        if normalized_boundaries:
            # Every stored set keeps its anchors within the checkpoint budget,
            # whatever produced it (a prefill, an inheriting commit, a set
            # read back from disk, the batched lane's plain list), and the
            # one at the end of the system prompt, where a new session of the
            # same client resumes. A set already within it is kept whole.
            from .vision.splice import image_key_runs

            img_spans = tuple(image_key_runs(tokens))
            prompt_end_pos = len(tokens) - 1
            tail_backoff = default_tail_backoff()
            if img_spans:
                last_img_end = int(img_spans[-1][1])
                if prompt_end_pos - tail_backoff < last_img_end <= len(tokens):
                    prompt_end_pos = len(tokens)
                    tail_backoff = 0
            latest_reply_end = (
                max(
                    (
                        pos
                        for pos in rotatable_pinned_set
                        if any(int(r[0]) == pos for r in normalized_boundaries)
                    ),
                    default=None,
                )
            )
            goes_on_at = next_prompt_leaves_at(tokens)
            if img_spans and goes_on_at is not None:
                # A read with pictures is not cut there: the next turn goes on from the end of
                # the prompt, the first place behind. A short answer left it unprotected.
                goes_on_at = min((int(r[0]) for r in normalized_boundaries if int(r[0]) >= goes_on_at), default=None)
            anchor_plan = AnchorPlan(
                budget_bytes=self.checkpoint_budget_bytes,
                prompt_end=prompt_end_pos,
                tail_backoff=tail_backoff,
                restore_point=resumed_at or None,
                stable_prefix=goes_on_at,
                image_spans=img_spans,
                system_end=detected_sys_end,
                turn_start=user_turn_start(tokens),
                reply_end=latest_reply_end,
                parting=self.parting_places(tokens),
            )
            all_boundaries = list(normalized_boundaries)
            # Charge projected rows together with the target checkpoint that
            # makes them usable. Keep the original byte budget and payloads.
            rings = {p: ring for p, aux in merged_aux.items() if (ring := _inkling_ring(aux))}
            if rings:
                anchor_plan = replace(anchor_plan, budget_bytes=budget_bytes_for(all_boundaries, anchor_plan))
                all_boundaries = [(p, snap, (h, rings.get(p))) for p, snap, h in all_boundaries]
            retained_boundaries = retain_checkpoints(all_boundaries, anchor_plan)
            normalized_boundaries = _preserve_pinned_checkpoints(
                all_boundaries,
                retained_boundaries,
                pinned_positions=pinned_set,
                rotatable_positions=rotatable_pinned_set,
                rollback_positions=rollback_positions,
                plan=anchor_plan,
            )
            if rings:
                normalized_boundaries = [(p, snap, h) for p, snap, (h, _) in normalized_boundaries]

        def _valid_boundary_logits(
            boundaries: list[Any],
        ) -> tuple[int, Any] | None:
            if boundary_logits is None:
                return None
            pos, bl_val = boundary_logits
            pos = int(pos)
            if (
                bl_val is None
                or not (0 < pos < len(tokens))
                or not any(int(r[0]) == pos for r in boundaries)
            ):
                return None
            return (pos, _clone_tree(bl_val))

        def live_ref_entry(reason: str, nbytes: int) -> SessionBankEntry | None:
            if not keep_live_ref or not cache:
                return None
            if reason == "one_copy_lease":
                from .one_copy import (
                    qsa_entries as _qsa_entries,
                    trim_oversized_window_caches,
                )

                if not _qsa_entries(cache):
                    trim_oversized_window_caches(cache)
            # The draft head's committed history (#499). A caller hands it
            # over either as a live reference or as a snapshot, and the
            # server's generation-final commit always uses the snapshot.
            # The lease used to drop that snapshot while keeping its epoch,
            # so with MTP on it could never be restored: the restore took
            # the trunk reference, found no history and failed with
            # no_snapshot_coverage, and the idle-lane spill wrote an SSD
            # copy that _restore_cold refuses (ssd_missing_mtp_history).
            # Every turn past the per-session budget then prefilled cold
            # (570 s at 150K tokens in the report). The history is one
            # attention layer, small next to the trunk that made the
            # snapshot oversized, and trunk reference plus history
            # snapshot is the pairing every durable generation-final
            # entry already restores with. A live reference, when the
            # caller gave one, serves instead and no copy is held.
            kept_mtp_history = (
                None
                if mtp_history_cache_ref is not None
                else _clone_tree(mtp_history_snapshot)
            )
            lease_boundaries = list(normalized_boundaries)
            if reason == "one_copy_lease" and len(lease_boundaries) > 1:
                boundary_sizes = [
                    _snapshot_nbytes(r[1]) + _tree_nbytes(r[2])
                    for r in lease_boundaries
                ]
                avg_boundary = sum(boundary_sizes) // len(boundary_sizes)
                if (
                    len(tokens) < 8192
                    and avg_boundary >= 64 * 1024 * 1024
                    and len(lease_boundaries) > 2
                ):
                    # Short prompts with heavy checkpoints (e.g. 180 MiB each)
                    # must not accumulate 4-8 redundant copies inside a <8K
                    # span: keep the newest anchor plus the best earlier anchor
                    # (preserving any boundary_logits position).
                    bl_pos = (
                        int(boundary_logits[0])
                        if boundary_logits is not None
                        else None
                    )
                    newest_boundary = lease_boundaries[-1]
                    earlier_boundaries = lease_boundaries[:-1]
                    earlier_pick = next(
                        (
                            r
                            for r in reversed(earlier_boundaries)
                            if (bl_pos is not None and int(r[0]) == bl_pos)
                            or int(r[0]) in pinned_set
                        ),
                        earlier_boundaries[-1],
                    )
                    lease_boundaries = [earlier_pick, newest_boundary]
            pinned_nbytes = (
                _live_cache_nbytes(cache)
                + _live_cache_nbytes(mtp_history_cache_ref)
            )
            kept_boundary_logits = _valid_boundary_logits(lease_boundaries)
            lease_aux_map = {
                pos: val
                for pos, val in merged_aux.items()
                if pos == len(tokens) or any(int(r[0]) == pos for r in lease_boundaries)
            }
            base_aux_nbytes = (
                _tree_nbytes(logits)
                + _tree_nbytes(hidden)
                + _tree_nbytes(kept_mtp_history)
                + _tree_nbytes(lease_aux_map)
            )
            boundary_logits_nbytes = (
                _tree_nbytes(kept_boundary_logits[1])
                if kept_boundary_logits is not None
                else 0
            )
            boundaries_nbytes = sum(
                _snapshot_nbytes(r[1]) + _tree_nbytes(r[2])
                for r in lease_boundaries
            )
            if reason == "one_copy_lease" and len(lease_boundaries) > 1:
                # What the answers at work hold lowers the store's limit, these very rows among it. They are the store's
                # now, so they count once: counted twice, a chat on a tight Mac kept no point its client could go back to.
                lease_budget = min(
                    int(self.per_session_max_bytes),
                    int(self.max_bytes),
                    int(self.effective_max_bytes()) + int(pinned_nbytes),
                )
                if (
                    pinned_nbytes
                    + base_aux_nbytes
                    + boundary_logits_nbytes
                    + boundaries_nbytes
                    > lease_budget
                ):
                    while (
                        len(lease_boundaries) > 1
                        and pinned_nbytes
                        + base_aux_nbytes
                        + boundary_logits_nbytes
                        + boundaries_nbytes
                        > lease_budget
                    ):
                        # First whoever stands right behind another point, the closest first, then the oldest.
                        places = [int(rec[0]) for rec in lease_boundaries]
                        spare = pinned_set | rollback_positions | {next_prompt_leaves_at(tokens), places[-1]}
                        behind = [place - before for before, place in zip([0, *places], places)]
                        drop_idx = min(
                            (idx for idx, place in enumerate(places) if place not in spare),
                            key=lambda idx: (min(behind[idx], NEIGHBOUR_TOKENS + 1), idx),
                            default=0,
                        )
                        dropped = lease_boundaries.pop(drop_idx)
                        boundaries_nbytes -= _snapshot_nbytes(
                            dropped[1]
                        ) + _tree_nbytes(dropped[2])
                    kept_boundary_logits = _valid_boundary_logits(lease_boundaries)
                    boundary_logits_nbytes = (
                        _tree_nbytes(kept_boundary_logits[1])
                        if kept_boundary_logits is not None
                        else 0
                    )
                    lease_aux_map = {
                        pos: val
                        for pos, val in merged_aux.items()
                        if pos == len(tokens)
                        or any(int(r[0]) == pos for r in lease_boundaries)
                    }
                    base_aux_nbytes = (
                        _tree_nbytes(logits)
                        + _tree_nbytes(hidden)
                        + _tree_nbytes(kept_mtp_history)
                        + _tree_nbytes(lease_aux_map)
                    )
            if lease_kv_offset is not None:
                recorded_kv_offset: int | None = int(lease_kv_offset)
                recorded_kv_is_tensor = False
            else:
                stock_kv_offset = _cache_kv_offset(cache)
                if stock_kv_offset is not None:
                    recorded_kv_offset = int(stock_kv_offset)
                    recorded_kv_is_tensor = False
                else:
                    tensor_kv_offset = _concrete_cache_kv_offset(cache)
                    recorded_kv_offset = (
                        int(tensor_kv_offset)
                        if tensor_kv_offset is not None
                        else None
                    )
                    recorded_kv_is_tensor = tensor_kv_offset is not None
            if lease_mtp_offset is not None:
                recorded_mtp_offset: int | None = int(lease_mtp_offset)
                recorded_mtp_is_tensor = False
            elif mtp_history_cache_ref is not None:
                stock_mtp_offset = _cache_kv_offset(mtp_history_cache_ref)
                if stock_mtp_offset is not None:
                    recorded_mtp_offset = int(stock_mtp_offset)
                    recorded_mtp_is_tensor = False
                else:
                    tensor_mtp_offset = _concrete_cache_kv_offset(mtp_history_cache_ref)
                    recorded_mtp_offset = (
                        int(tensor_mtp_offset)
                        if tensor_mtp_offset is not None
                        else None
                    )
                    recorded_mtp_is_tensor = tensor_mtp_offset is not None
            else:
                recorded_mtp_offset = None
                recorded_mtp_is_tensor = False
            lease_kept_positions = {int(r[0]) for r in lease_boundaries}
            lease_pinned = {
                p
                for p in pinned_set
                if p in lease_kept_positions
                or (pinned_preamble and p == len(tokens))
                or (not cache_has_recurrent and p <= len(tokens))
            }
            lease_rotatable = {
                p
                for p in rotatable_pinned_set
                if p in lease_kept_positions
                or (not cache_has_recurrent and p <= len(tokens))
            }
            lease_rotatable -= lease_pinned
            # Any other lease (a paged cache too large for a snapshot) refuses
            # to show its rows, so nobody can read them from it.
            lease_layers = attention_layers if reason == "one_copy_lease" else ()
            lease_rows_nbytes = (
                _live_cache_nbytes([cache[index] for index in lease_layers])
                + _live_cache_nbytes(mtp_history_cache_ref)
                + _tree_nbytes(kept_mtp_history)
            )
            entry = SessionBankEntry(
                token_ids=tokens,
                copied_index=copied_text.index_of(runtime, tokens),
                token_hash=token_prefix_hash(tokens),
                model_path=str(runtime.model_path),
                mtp_enabled=bool(runtime.mtp_enabled),
                hidden_variant=hidden_variant,
                cache_snapshot=_empty_cache_snapshot(cache),
                logits=_clone_tree(logits),
                hidden=_clone_tree(hidden),
                cache_ref=cache,
                mtp_history_cache_ref=mtp_history_cache_ref,
                live_ref_only=True,
                nbytes=0,
                oversized_nbytes=max(0, int(nbytes)),
                lease_pinned_nbytes=pinned_nbytes,
                lease_aux_nbytes=(
                    base_aux_nbytes
                    + boundary_logits_nbytes
                    + max(0, int(boundaries_nbytes))
                ),
                boundary_logits=kept_boundary_logits,
                session_id=session_id,
                template_hash=template_hash,
                mtp_history_policy=mtp_history_policy,
                draft_head_identity=draft_head_identity,
                policy_fingerprint=policy_fingerprint,
                trunk_fingerprint=eff_trunk_fp,
                bank_schema_version=eff_schema_ver,
                execution_profile_digest=eff_profile_digest,
                kv_layout=eff_kv_layout,
                compute_mode=eff_compute_mode,
                mtp_history_snapshot=kept_mtp_history,
                snapshot_epoch=int(snapshot_epoch),
                mtp_snapshot_epoch=(
                    int(mtp_snapshot_epoch)
                    if mtp_snapshot_epoch is not None
                    else (
                        int(snapshot_epoch)
                        if mtp_history_cache_ref is not None
                        or kept_mtp_history is not None
                        else None
                    )
                ),
                extra_state=_clone_tree(extra_state),
                has_recurrent=cache_has_recurrent,
                restore_floor_tokens=cache_restore_floor,
                window_nbytes=cache_window_nbytes,
                gdn_boundaries=list(lease_boundaries),
                pinned_boundary_positions=lease_pinned,
                rotatable_pinned_positions=lease_rotatable,
                pinned_preamble=bool(pinned_preamble),
                boundary_aux_state=lease_aux_map,
                _pinned_prefix_digests=_pinned_digest_map(tokens, lease_pinned),
                lease_kv_offset=recorded_kv_offset,
                lease_mtp_offset=recorded_mtp_offset,
                lease_kv_offset_is_tensor=recorded_kv_is_tensor,
                lease_mtp_offset_is_tensor=recorded_mtp_is_tensor,
                attention_layers=lease_layers,
                rows=HistoryRows(lease_rows_nbytes),
                rows_nbytes=lease_rows_nbytes,
                # Only a prompt's lease says where its prefill resumed, and its
                # answer is written into the same buffers next.
                at_rest=resumed_at is None,
            )
            # Record the fallback before any evictions caused by this insertion.
            if reason != "one_copy_lease":
                self.eviction_log.append(
                    {
                        "reason": reason,
                        "session_id": session_id,
                        "prefix_len": len(tokens),
                        "token_hash": entry.token_hash,
                        "nbytes": int(nbytes),
                        "budget": int(self.per_session_max_bytes),
                        "fallback": "live_reference_lease",
                    }
                )
            self._insert_entry(entry)
            return entry

        if keep_live_ref and cache and _one_copy_cache(cache):
            # One-copy store: the live cache IS the entry. No snapshot views:
            # a view would share the buffers, and the next turn's first write
            # would then copy the whole history instead of writing in place
            # (the 09-29 duplicate that switched the compiled route off).
            live_entry = live_ref_entry("one_copy_lease", 0)
            if live_entry is not None:
                self.last_put_nbytes = int(live_entry.held_nbytes)
                if timing_out is not None:
                    timing_out["one_copy_lease"] = True
                self._schedule_live_ref_spill(live_entry)
                return live_entry
        if nbytes_override is not None and int(nbytes_override) > self.per_session_max_bytes:
            self.last_put_nbytes = int(nbytes_override)
            self.last_put_skipped_oversized_snapshot = True
            self.warn_oversized_snapshot_skip(
                session_id, needed_nbytes=int(nbytes_override)
            )
            live_entry = live_ref_entry(
                "skipped_oversized_snapshot_live_ref",
                int(nbytes_override),
            )
            if live_entry is not None:
                self._schedule_live_ref_spill(live_entry)
                return live_entry
            self.eviction_log.append(
                {
                    "reason": "skipped_oversized_snapshot",
                    "session_id": session_id,
                    "prefix_len": len(tokens),
                    "token_hash": token_prefix_hash(tokens),
                    "nbytes": int(nbytes_override),
                    "budget": int(self.per_session_max_bytes),
                }
            )
            self._record_oversized_skip(session_id, tokens, int(nbytes_override))
            return None
        lazy_kv = _lazy_snapshot_enabled()
        trunk_snapshot_started = time.perf_counter()
        try:
            snapshot = (
                snapshot_cache_lazy_hybrid(cache) if lazy_kv else snapshot_cache(cache)
            )
        except RuntimeError as exc:
            if "materialize active K/V arrays" not in str(exc):
                raise
            self.last_put_skipped_oversized_snapshot = True
            live_entry = live_ref_entry(
                "skipped_dense_materializing_snapshot_live_ref",
                0,
            )
            if live_entry is not None:
                self._schedule_live_ref_spill(live_entry)
                return live_entry
            self.eviction_log.append(
                {
                    "reason": "skipped_dense_materializing_snapshot",
                    "session_id": session_id,
                    "prefix_len": len(tokens),
                    "token_hash": token_prefix_hash(tokens),
                    "nbytes": 0,
                    "budget": int(self.per_session_max_bytes),
                    "error": str(exc),
                }
            )
            return None
        end_point = None
        if cache_has_recurrent:
            snapshot, end_point = _with_the_state_at_its_end(snapshot, cache, gdn_boundaries or (), len(tokens))
            # Materialize cloned recurrent leaves now (leaving trimmable lazy KV
            # views untouched) so unevaluated ``value + 0`` graph edges never pin
            # the live GDN buffers as non-donatable during native verify.
            rec_leaves: list[Any] = []
            for entry_obj, state_obj in zip(cache or (), snapshot.states):
                if state_obj is not None and not _is_trimmable(entry_obj):
                    _collect_mlx_arrays(state_obj, rec_leaves)
            if rec_leaves:
                mx.eval(*rec_leaves)
        if (
            not keep_live_ref
            and mtp_history_snapshot is None
            and mtp_history_cache_ref is not None
        ):
            # A snapshot entry keeps no live reference, so it owns its draft
            # history too. One-copy callers hand the history by reference for
            # the lease; when this put keeps none (OpenCode's snapshot-only
            # policy, an anonymous API session, a postcommit without a lease)
            # dropping the reference left an entry the committed policy can
            # never resume, and every turn prefilled cold (#591, #616, #649).
            mtp_history_snapshot = snapshot_cache(mtp_history_cache_ref)
        trunk_snapshot_done = time.perf_counter()
        if timing_out is not None:
            timing_out["trunk_snapshot_s"] = trunk_snapshot_done - trunk_snapshot_started
        kept_boundary_logits = _valid_boundary_logits(normalized_boundaries)
        boundary_logits_nbytes = (
            _tree_nbytes(kept_boundary_logits[1])
            if kept_boundary_logits is not None
            else 0
        )
        kept_aux_map = {
            pos: val
            for pos, val in merged_aux.items()
            if pos == len(tokens)
            or any(int(r[0]) == pos for r in normalized_boundaries)
            or (not cache_has_recurrent and pos in pinned_set)
        }
        aux_nbytes = _tree_nbytes(kept_aux_map)
        computed_nbytes = (
            _snapshot_nbytes(snapshot)
            + _tree_nbytes(logits)
            + _tree_nbytes(hidden)
            + _tree_nbytes(mtp_history_snapshot)
            + boundary_logits_nbytes
            + aux_nbytes
            + sum(
                _snapshot_nbytes(r[1]) + _tree_nbytes(r[2])
                for r in normalized_boundaries
            )
            - sum(_snapshot_nbytes(r[1]) for r in normalized_boundaries if r[1] is end_point)
        )
        entry_nbytes = int(nbytes_override if nbytes_override is not None else computed_nbytes)
        # The budget an entry must fit to stay in RAM: its session's cap, and
        # never more than the whole bank's. An explicit
        # MTPLX_SESSION_BANK_MAX_BYTES below the per-session cap (2 GiB
        # against the 8 GiB RAM-tier default in #690) left the bank the
        # tighter one, and an entry over it was stored whole, its SSD write
        # queued, and evicted at once by _evict_if_needed: the conversation's
        # next turn re-read everything (67 to 106 s on an M1 Max). Such an
        # entry sheds boundary records to fit the bank whatever
        # MTPLX_SESSION_BANK_SHED_BOUNDARIES says (whole, it cannot stay);
        # otherwise that gate decides, as before.
        shed_budget = min(int(self.per_session_max_bytes), int(self.max_bytes))
        bank_is_tighter = int(self.max_bytes) < int(self.per_session_max_bytes)
        if (
            (self.shed_gdn_boundaries_to_fit or bank_is_tighter)
            and nbytes_override is None
            and normalized_boundaries
            and entry_nbytes > shed_budget
        ):
            # The checkpoint at the end is the entry's own state: letting go of it frees nothing.
            kept, shed_nbytes, shed = self._shed_boundaries_to_fit(
                [r for r in normalized_boundaries if r[1] is not end_point],
                entry_nbytes,
                budget=shed_budget,
                pinned_positions=pinned_set | rollback_positions,
            )
            kept += [r for r in normalized_boundaries if r[1] is end_point]
            # Only apply a shed that actually rescues the entry. When the BASE
            # snapshot alone is over budget, dropping records changes nothing
            # about the outcome, so leave the entry exactly as it was and let
            # the unchanged checks below handle it.
            if shed and shed_nbytes <= shed_budget:
                normalized_boundaries, entry_nbytes = kept, shed_nbytes
                if kept_boundary_logits is not None and not any(
                    int(r[0]) == kept_boundary_logits[0] for r in normalized_boundaries
                ):
                    kept_boundary_logits = None
                    entry_nbytes = max(0, int(entry_nbytes) - boundary_logits_nbytes)
                kept_b_positions = {int(r[0]) for r in normalized_boundaries}
                new_aux_map = {
                    pos: val
                    for pos, val in kept_aux_map.items()
                    if pos == len(tokens)
                    or pos in kept_b_positions
                    or (not cache_has_recurrent and pos in pinned_set)
                }
                if len(new_aux_map) != len(kept_aux_map):
                    dropped_aux_bytes = aux_nbytes - _tree_nbytes(new_aux_map)
                    kept_aux_map = new_aux_map
                    entry_nbytes = max(0, int(entry_nbytes) - max(0, dropped_aux_bytes))
                self.boundary_shed_puts += 1
                self.boundary_shed_records += shed
                self.eviction_log.append(
                    {
                        "reason": "shed_gdn_boundaries",
                        "session_id": session_id,
                        "prefix_len": len(tokens),
                        "token_hash": token_prefix_hash(tokens),
                        "nbytes": int(entry_nbytes),
                        "budget": int(shed_budget),
                        "boundaries_shed": int(shed),
                        "boundaries_kept": len(normalized_boundaries),
                    }
                )
        self.last_put_nbytes = int(entry_nbytes)
        if entry_nbytes > self.per_session_max_bytes:
            self.last_put_skipped_oversized_snapshot = True
            live_entry = live_ref_entry(
                "skipped_oversized_snapshot_live_ref",
                int(entry_nbytes),
            )
            if live_entry is not None:
                self._schedule_live_ref_spill(live_entry)
                return live_entry
            self.eviction_log.append(
                {
                    "reason": "skipped_oversized_snapshot",
                    "session_id": session_id,
                    "prefix_len": len(tokens),
                    "token_hash": token_prefix_hash(tokens),
                    "nbytes": int(entry_nbytes),
                    "budget": int(self.per_session_max_bytes),
                }
            )
            self._record_oversized_skip(session_id, tokens, int(entry_nbytes))
            return None
        kept_boundary_pos_set = {int(r[0]) for r in normalized_boundaries}
        final_pinned = {
            p
            for p in pinned_set
            if p in kept_boundary_pos_set
            or (pinned_preamble and p == len(tokens))
            or (not cache_has_recurrent and p <= len(tokens))
        }
        final_rotatable = {
            p
            for p in rotatable_pinned_set
            if p in kept_boundary_pos_set
            or (not cache_has_recurrent and p <= len(tokens))
        }
        final_rotatable -= final_pinned
        rows_nbytes = _tree_nbytes(mtp_history_snapshot) + _tree_nbytes(
            [snapshot.states[index] for index in attention_layers]
        )
        entry = SessionBankEntry(
            token_ids=tokens,
            copied_index=copied_text.index_of(runtime, tokens),
            token_hash=token_prefix_hash(tokens),
            model_path=str(runtime.model_path),
            mtp_enabled=bool(runtime.mtp_enabled),
            hidden_variant=hidden_variant,
            cache_snapshot=snapshot,
            logits=_clone_tree(logits),
            hidden=_clone_tree(hidden),
            cache_ref=cache if keep_live_ref else None,
            mtp_history_cache_ref=mtp_history_cache_ref if keep_live_ref else None,
            nbytes=int(entry_nbytes),
            session_id=session_id,
            template_hash=template_hash,
            mtp_history_policy=mtp_history_policy,
            draft_head_identity=draft_head_identity,
            policy_fingerprint=policy_fingerprint,
            trunk_fingerprint=eff_trunk_fp,
            bank_schema_version=eff_schema_ver,
            execution_profile_digest=eff_profile_digest,
            kv_layout=eff_kv_layout,
            compute_mode=eff_compute_mode,
            mtp_history_snapshot=_clone_tree(mtp_history_snapshot),
            snapshot_epoch=int(snapshot_epoch),
            mtp_snapshot_epoch=(
                int(mtp_snapshot_epoch)
                if mtp_snapshot_epoch is not None
                else (int(snapshot_epoch) if mtp_history_snapshot is not None else None)
            ),
            extra_state=_clone_tree(extra_state),
            lazy_kv=lazy_kv,
            has_recurrent=cache_has_recurrent,
            restore_floor_tokens=cache_restore_floor,
            window_nbytes=cache_window_nbytes,
            boundary_logits=kept_boundary_logits,
            gdn_boundaries=list(normalized_boundaries),
            pinned_boundary_positions=final_pinned,
            rotatable_pinned_positions=final_rotatable,
            pinned_preamble=bool(pinned_preamble),
            boundary_aux_state=kept_aux_map,
            _pinned_prefix_digests=_pinned_digest_map(tokens, final_pinned),
            gdn_boundary_loader=(
                inherited_loader if not normalized_boundaries else None
            ),
            attention_layers=attention_layers,
            rows=HistoryRows(rows_nbytes),
            rows_nbytes=rows_nbytes,
            at_rest=True,
        )
        if timing_out is not None:
            timing_out["entry_build_s"] = time.perf_counter() - trunk_snapshot_done
        if lazy_kv:
            self._schedule_snapshot_settle(entry, timing_out=timing_out)
        self._enqueue_cold_entry(entry, timing_out=timing_out)
        self._insert_entry(entry)
        return entry

    def put_snapshot(
        self,
        *,
        runtime: MTPLXRuntime,
        token_ids: list[int] | tuple[int, ...],
        cache_snapshot: CacheSnapshot,
        logits: Any = None,
        hidden: Any | None = None,
        hidden_variant: str | None = None,
        keep_live_ref: bool = False,
        cache_ref: list[Any] | None = None,
        session_id: str | None = None,
        template_hash: str | None = None,
        mtp_history_policy: str | None = None,
        draft_head_identity: str | None = None,
        policy_fingerprint: str | None = None,
        trunk_fingerprint: str | None = None,
        bank_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        mtp_history_snapshot: Any | None = None,
        snapshot_epoch: int = 0,
        mtp_snapshot_epoch: int | None = None,
        nbytes_override: int | None = None,
        gdn_boundaries: list[tuple[int, CacheSnapshot, Any]] | None = None,
        has_recurrent: bool = False,
        pinned_boundaries: Sequence[int] | None = None,
        rotatable_pinned_boundaries: Sequence[int] | None = None,
        system_tools_end: int | None = None,
        pinned_preamble: bool = False,
        boundary_aux_state: dict[int, dict[str, Any]] | None = None,
    ) -> SessionBankEntry | None:
        raw_policy_fp = policy_fingerprint
        resolved_write_layout = self._effective_write_kv_layout(
            requested_kv_layout=kv_layout,
            bank_schema_version=bank_schema_version,
            execution_profile_digest=execution_profile_digest,
            compute_mode=compute_mode,
            cache=cache_ref,
            cache_snapshot=cache_snapshot,
        )
        if resolved_write_layout == _MIXED_QSA_KV_LAYOUT:
            self.last_put_nbytes = 0
            self.last_put_skipped_oversized_snapshot = False
            self.eviction_log.append(
                {
                    "reason": "skipped_mixed_qsa_kv_layout",
                    "session_id": session_id,
                    "prefix_len": len(token_ids),
                }
            )
            return None
        (
            eff_schema_ver,
            eff_profile_digest,
            eff_kv_layout,
            eff_compute_mode,
            eff_policy_fp,
            _strict_v3,
        ) = self._resolve_v3_identity(
            policy_fingerprint=policy_fingerprint,
            bank_schema_version=bank_schema_version,
            execution_profile_digest=execution_profile_digest,
            kv_layout=resolved_write_layout,
            compute_mode=compute_mode,
            for_write=True,
        )
        policy_fingerprint = eff_policy_fp
        eff_trunk_fp = (
            str(trunk_fingerprint)
            if trunk_fingerprint is not None
            else derive_trunk_fingerprint(raw_policy_fp)
        )
        tokens = as_token_tuple(token_ids)
        if not tokens:
            raise ValueError("cannot store an empty prefix")
        if mtp_snapshot_epoch is not None and int(mtp_snapshot_epoch) != int(snapshot_epoch):
            raise ValueError("trunk and MTP snapshots must share the same commit boundary")
        self._remember_runtime_validator(runtime)
        self.last_put_nbytes = 0
        self.last_put_skipped_oversized_snapshot = False
        self._touch_session(session_id)
        norm_boundaries = sorted(
            (
                (int(r[0]), r[1], r[2] if len(r) > 2 else None)
                for r in (gdn_boundaries or ())
                if 0 < int(r[0]) <= len(tokens)
            ),
            key=lambda item: item[0],
        )
        snap_aux = {
            int(k): _clone_boundary_aux(v)
            for k, v in (boundary_aux_state or {}).items()
            if 0 < int(k) <= len(tokens) and v and _restorable_boundary(tokens, int(k))
        }
        snap_pinned = {
            int(p)
            for p in (pinned_boundaries or ())
            if 0 < int(p) <= len(tokens) and _restorable_boundary(tokens, int(p))
        }
        snap_rotatable = {
            int(p)
            for p in (rotatable_pinned_boundaries or ())
            if 0 < int(p) <= len(tokens) and _restorable_boundary(tokens, int(p))
        }
        snap_perm: set[int] = set()
        if (
            system_tools_end is not None
            and 0 < int(system_tools_end) <= len(tokens)
            and _restorable_boundary(tokens, int(system_tools_end))
        ):
            snap_pinned.add(int(system_tools_end))
            snap_perm.add(int(system_tools_end))
        if pinned_preamble and _restorable_boundary(tokens, len(tokens)):
            snap_pinned.add(len(tokens))
            snap_perm.add(len(tokens))
        for pos in list(snap_pinned):
            if pos not in snap_perm and (
                pos in snap_rotatable or _is_reply_fold_aux(snap_aux.get(pos))
            ):
                snap_pinned.discard(pos)
                snap_rotatable.add(pos)
        snap_rotatable -= snap_pinned
        computed_nbytes = (
            _snapshot_nbytes(cache_snapshot)
            + _tree_nbytes(logits)
            + _tree_nbytes(hidden)
            + _tree_nbytes(mtp_history_snapshot)
            + _tree_nbytes(snap_aux)
            + sum(_snapshot_nbytes(r[1]) + _tree_nbytes(r[2]) for r in norm_boundaries)
        )
        entry_nbytes = int(nbytes_override if nbytes_override is not None else computed_nbytes)
        self.last_put_nbytes = int(entry_nbytes)
        if entry_nbytes > self.per_session_max_bytes:
            self.last_put_skipped_oversized_snapshot = True
            self.eviction_log.append(
                {
                    "reason": "skipped_oversized_snapshot",
                    "session_id": session_id,
                    "prefix_len": len(tokens),
                    "token_hash": token_prefix_hash(tokens),
                    "nbytes": int(entry_nbytes),
                    "budget": int(self.per_session_max_bytes),
                }
            )
            self._record_oversized_skip(session_id, tokens, int(entry_nbytes))
            return None
        snapshot = CacheSnapshot(
            states=tuple(_clone_tree(item) for item in cache_snapshot.states),
            meta_states=tuple(_clone_tree(item) for item in cache_snapshot.meta_states),
        )
        entry = SessionBankEntry(
            token_ids=tokens,
            token_hash=token_prefix_hash(tokens),
            model_path=str(runtime.model_path),
            mtp_enabled=bool(runtime.mtp_enabled),
            hidden_variant=hidden_variant,
            cache_snapshot=snapshot,
            logits=_clone_tree(logits),
            hidden=_clone_tree(hidden),
            cache_ref=cache_ref if keep_live_ref else None,
            nbytes=int(entry_nbytes),
            session_id=session_id,
            template_hash=template_hash,
            mtp_history_policy=mtp_history_policy,
            draft_head_identity=draft_head_identity,
            policy_fingerprint=policy_fingerprint,
            trunk_fingerprint=eff_trunk_fp,
            bank_schema_version=eff_schema_ver,
            execution_profile_digest=eff_profile_digest,
            kv_layout=eff_kv_layout,
            compute_mode=eff_compute_mode,
            mtp_history_snapshot=_clone_tree(mtp_history_snapshot),
            snapshot_epoch=int(snapshot_epoch),
            mtp_snapshot_epoch=(
                int(mtp_snapshot_epoch)
                if mtp_snapshot_epoch is not None
                else (int(snapshot_epoch) if mtp_history_snapshot is not None else None)
            ),
            has_recurrent=bool(has_recurrent or norm_boundaries),
            gdn_boundaries=norm_boundaries,
            pinned_boundary_positions=snap_pinned,
            rotatable_pinned_positions=snap_rotatable,
            pinned_preamble=bool(pinned_preamble),
            boundary_aux_state=snap_aux,
            _pinned_prefix_digests=_pinned_digest_map(tokens, snap_pinned),
        )
        self._enqueue_cold_entry(entry)
        self._insert_entry(entry)
        return entry

    def attach_boundary_aux(
        self,
        entry: SessionBankEntry | None,
        pos: int,
        key: str,
        payload: Any,
    ) -> bool:
        """Attach a bounded auxiliary payload (e.g. packed DFlash2 ring) onto a live entry.

        Enforces the bank's effective memory ceiling and updates ``nbytes`` or
        ``lease_aux_nbytes`` honestly so memory budgets and eviction stay exact.
        """
        if (
            entry is None
            or not isinstance(entry, SessionBankEntry)
            or payload is None
            or not key
        ):
            return False
        pos_i = int(pos)
        if pos_i <= 0 or pos_i > entry.prefix_len:
            return False
        if self._entries.get(entry.token_ids) is not entry:
            return False
        cloned = _clone_tree(payload)
        existing_pos = entry.boundary_aux_state.get(pos_i)
        prev_val = existing_pos.get(key) if isinstance(existing_pos, dict) else None
        delta = _tree_nbytes(cloned) - _tree_nbytes(prev_val)
        if delta > 0 and (self.total_nbytes + delta) > self.effective_max_bytes():
            return False
        if not isinstance(existing_pos, dict):
            existing_pos = {}
            entry.boundary_aux_state[pos_i] = existing_pos
        existing_pos[str(key)] = cloned
        if entry.live_ref_only:
            entry.lease_aux_nbytes = max(0, int(entry.lease_aux_nbytes) + delta)
        else:
            entry.nbytes = max(0, int(entry.nbytes) + delta)
        return True

    def pin_system_tools_boundary(
        self,
        *,
        runtime: MTPLXRuntime,
        token_ids: list[int] | tuple[int, ...],
        cache: list[Any],
        logits: Any = None,
        hidden: Any | None = None,
        system_tools_end: int | None = None,
        hidden_variant: str | None = None,
        session_id: str | None = None,
        template_hash: str | None = None,
        mtp_history_policy: str | None = None,
        draft_head_identity: str | None = None,
        policy_fingerprint: str | None = None,
        trunk_fingerprint: str | None = None,
        bank_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        mtp_history_snapshot: Any | None = None,
        snapshot_epoch: int | None = None,
        mtp_snapshot_epoch: int | None = None,
        extra_state: dict[str, Any] | None = None,
    ) -> SessionBankEntry | None:
        """Capture and pin a GDN + auxiliary state (conv history + QSA indexer
        pending keys) boundary right after the ``system + tools`` preamble.

        Pinned preamble boundaries are kept ahead of unpinned checkpoints
        during retention, shedding, and entry eviction so context compaction
        (``/compact``) hits 100% of ``system + tools``.
        """
        tokens = as_token_tuple(token_ids)
        if not tokens:
            raise ValueError("cannot pin an empty system+tools preamble")
        pin_pos = len(tokens) if system_tools_end is None else int(system_tools_end)
        if not (0 < pin_pos <= len(tokens)):
            raise ValueError(
                f"system_tools_end ({pin_pos}) must be in 1..{len(tokens)}"
            )
        if not _restorable_boundary(tokens, pin_pos):
            return None
        has_rec = any(not _is_trimmable(layer) for layer in (cache or ()))
        boundaries: list[tuple[int, CacheSnapshot, Any]] = []
        if has_rec and pin_pos == len(tokens):
            boundaries.append(
                (pin_pos, snapshot_untrimmable_cache(cache), _clone_tree(hidden))
            )
        aux = snapshot_boundary_aux_state(cache, position=pin_pos)
        aux_map = {pin_pos: aux} if aux else None
        epoch = len(tokens) if snapshot_epoch is None else int(snapshot_epoch)
        return self.put(
            runtime=runtime,
            token_ids=tokens,
            cache=cache,
            logits=logits,
            hidden=hidden,
            hidden_variant=hidden_variant,
            keep_live_ref=False,
            session_id=session_id,
            template_hash=template_hash,
            mtp_history_policy=mtp_history_policy,
            draft_head_identity=draft_head_identity,
            policy_fingerprint=policy_fingerprint,
            trunk_fingerprint=trunk_fingerprint,
            bank_schema_version=bank_schema_version,
            execution_profile_digest=execution_profile_digest,
            kv_layout=kv_layout,
            compute_mode=compute_mode,
            mtp_history_snapshot=mtp_history_snapshot,
            snapshot_epoch=epoch,
            mtp_snapshot_epoch=mtp_snapshot_epoch,
            extra_state=extra_state,
            gdn_boundaries=boundaries or None,
            pinned_boundaries=(pin_pos,),
            system_tools_end=pin_pos,
            pinned_preamble=(pin_pos == len(tokens)),
            boundary_aux_state=aux_map,
        )

    def fold_reply_boundary(
        self,
        *,
        runtime: MTPLXRuntime,
        token_ids: list[int] | tuple[int, ...],
        cache: list[Any],
        logits: Any = None,
        hidden: Any | None = None,
        hidden_variant: str | None = None,
        session_id: str | None = None,
        template_hash: str | None = None,
        mtp_history_policy: str | None = None,
        draft_head_identity: str | None = None,
        policy_fingerprint: str | None = None,
        trunk_fingerprint: str | None = None,
        bank_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        mtp_history_snapshot: Any | None = None,
        mtp_history_cache_ref: list[Any] | None = None,
        snapshot_epoch: int | None = None,
        mtp_snapshot_epoch: int | None = None,
        keep_live_ref: bool = False,
        extra_state: dict[str, Any] | None = None,
        gdn_boundaries: Sequence[tuple[int, CacheSnapshot, Any]] | None = None,
        system_tools_end: int | None = None,
        system_tools_boundary: tuple[int, CacheSnapshot, Any] | None = None,
        boundary_aux_state: dict[int, dict[str, Any]] | None = None,
        timing_out: dict[str, Any] | None = None,
    ) -> SessionBankEntry | None:
        """Fold clean assistant reply-boundary state (KV + GDN recurrent state
        + conv history + QSA indexer pending keys) at assistant turn end.

        Avoids re-prefilling the generated assistant reply on the next turn of
        a multi-turn tool loop while automatically inheriting any pinned
        ``system + tools`` boundary from the session's prefix donor.
        """
        tokens = as_token_tuple(token_ids)
        if not tokens:
            raise ValueError("cannot fold an empty reply boundary")
        reply_pos = len(tokens)
        boundaries: list[tuple[int, CacheSnapshot, Any]] = [
            (int(r[0]), r[1], r[2] if len(r) > 2 else None)
            for r in (gdn_boundaries or ())
            if 0 < int(r[0]) <= reply_pos
        ]
        pinned: list[int] = []
        if system_tools_boundary is not None:
            stb_pos = int(system_tools_boundary[0])
            if 0 < stb_pos <= reply_pos and _restorable_boundary(tokens, stb_pos):
                boundaries = [r for r in boundaries if int(r[0]) != stb_pos]
                boundaries.append(
                    (
                        stb_pos,
                        system_tools_boundary[1],
                        system_tools_boundary[2]
                        if len(system_tools_boundary) > 2
                        else None,
                    )
                )
                pinned.append(stb_pos)
        if system_tools_end is not None:
            pinned.append(int(system_tools_end))
        has_rec = any(not _is_trimmable(layer) for layer in (cache or ()))
        if has_rec and _restorable_boundary(tokens, reply_pos):
            boundaries = [r for r in boundaries if int(r[0]) != reply_pos]
            boundaries.append(
                (reply_pos, snapshot_untrimmable_cache(cache), _clone_tree(hidden))
            )
        aux_map: dict[int, dict[str, Any]] = {}
        if boundary_aux_state:
            for k, v in boundary_aux_state.items():
                if v:
                    aux_map[int(k)] = v
        if _restorable_boundary(tokens, reply_pos):
            reply_aux = snapshot_boundary_aux_state(cache, position=reply_pos)
            if reply_aux:
                aux_map[reply_pos] = reply_aux
        epoch = reply_pos if snapshot_epoch is None else int(snapshot_epoch)
        return self.put(
            runtime=runtime,
            token_ids=tokens,
            cache=cache,
            logits=logits,
            hidden=hidden,
            hidden_variant=hidden_variant,
            keep_live_ref=keep_live_ref,
            session_id=session_id,
            template_hash=template_hash,
            mtp_history_policy=mtp_history_policy,
            draft_head_identity=draft_head_identity,
            policy_fingerprint=policy_fingerprint,
            trunk_fingerprint=trunk_fingerprint,
            bank_schema_version=bank_schema_version,
            execution_profile_digest=execution_profile_digest,
            kv_layout=kv_layout,
            compute_mode=compute_mode,
            mtp_history_snapshot=mtp_history_snapshot,
            mtp_history_cache_ref=mtp_history_cache_ref,
            snapshot_epoch=epoch,
            mtp_snapshot_epoch=mtp_snapshot_epoch,
            extra_state=extra_state,
            gdn_boundaries=boundaries or None,
            pinned_boundaries=pinned or None,
            rotatable_pinned_boundaries=(
                [reply_pos]
                if _restorable_boundary(tokens, reply_pos) and reply_pos not in pinned
                else None
            ),
            system_tools_end=system_tools_end,
            boundary_aux_state=aux_map or None,
            timing_out=timing_out,
        )

    def shares_ram_prefix(
        self, token_ids: list[int] | tuple[int, ...], *, min_tokens: int
    ) -> bool:
        """Whether any RAM entry shares at least ``min_tokens`` of prefix.

        The cheap question a request-arrival optimisation needs: will the
        prefill start at token 0, or will a restore (exact, near, or block
        prefix -- any of them begins by matching this many tokens) move its
        start past the first chunk?  One tuple-slice compare per entry, no
        cold-tier scan, no lookup side effects.
        """
        n = max(1, int(min_tokens))
        if len(token_ids) < n:
            return False
        head = tuple(int(token) for token in token_ids[:n])
        for prefix in list(self._entries):
            if len(prefix) >= n and prefix[:n] == head:
                return True
        return False

    def longest_shared_prefix_tokens(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        session_id: str | None = None,
    ) -> int:
        """Longest common prefix, in tokens, between ``token_ids`` and any RAM
        entry (optionally only this session's entries).

        The restore path serves prompts that no entry is an exact prefix of:
        a block-prefix restore rewinds to the last safe boundary under the
        common prefix and re-prefills the tail (an agent follow-up after a
        forced tool round, a retokenized tail). A memory estimate that asks
        only ``longest_prefix`` (exact containment) reads 0 for such prompts
        and calls the session compacted. One compare per entry, no cold-tier
        scan, no lookup side effects.
        """
        tokens = as_token_tuple(token_ids)
        best = 0
        for prefix, entry in list(self._entries.items()):
            if session_id is not None and entry.session_id != session_id:
                continue
            matched = shared_prefix_len(tokens, prefix)
            if matched > best:
                best = matched
        return best

    def learn_parting_place(
        self, token_ids: list[int] | tuple[int, ...], restored: int, others: Sequence[Sequence[int]] = ()
    ) -> tuple[int, ...]:
        """``parting_places`` of a prompt that goes on from token ``restored``. ``others``: prompts that wait to be read.

        A new session in another folder, or an agent of another kind, has the same rules and tools as a saved chat up to a
        place inside its system prompt. No checkpoint stands there, so everything after an earlier one is read again: up to
        5,839 tokens for each OpenCode, 4,611 for each Hermes. This prompt is the first one that shows the place; its read
        records a checkpoint there, and every chat with that beginning keeps it, so the next one goes on from it. The end of
        the system prompt and the opened answer have one of their own.
        """
        head = first_answer_start(token_ids)
        if head is not None and head - restored > PARTING_MIN_TOKENS:
            tokens = as_token_tuple(token_ids)
            shared = max((shared_prefix_len(tokens, other) for other in (*list(self._entries), *others)), default=0)
            system = system_segment_end(tokens) or 0
            kept, place = max(restored, system if system <= shared else 0), shared - PARTING_MARGIN
            new = place not in self.parting_places(tokens, last=PARTING_PLACES_KEPT)
            if new and shared < head and place - kept >= PARTING_MIN_TOKENS:
                self._parting_places = (*self._parting_places, token_numbers(tokens)[:place].copy())[-PARTING_PLACES_KEPT:]
        return self.parting_places(token_ids)

    def parting_places(self, token_ids: list[int] | tuple[int, ...], *, last: int = 2) -> tuple[int, ...]:
        """Where conversations that begin like this prompt have left each other: the ``last`` such places in it, and where
        its own last prompt ended. OpenCode has its chat summed up from there, when the chat is a turn further already:
        16,500 to 21,000 tokens were read again for each summary on a Mac of up to 48 GB."""
        before = last_prompt_left_at(token_ids)
        ids = token_numbers(token_ids) if self._parting_places else ()
        found = {len(p) for p in self._parting_places if len(p) < len(ids) and (ids[: len(p)] == p).all()}
        return tuple(sorted({*sorted(found)[-last:], *(() if before is None else (before,))}))

    def iter_prefixes(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        predicate: Callable[[SessionBankEntry], bool] | None = None,
    ) -> list[SessionBankEntry]:
        """Return every RAM entry that is an exact token prefix of ``token_ids``,
        ordered longest-first (most recently accessed first on a tie)."""
        tokens = as_token_tuple(token_ids)
        token_len = len(tokens)
        matches = [
            entry
            for prefix, entry in list(self._entries.items())
            if len(prefix) <= token_len and tokens[: len(prefix)] == prefix
        ]
        if len(matches) > 1:
            matches.sort(
                key=lambda entry: (
                    entry.prefix_len,
                    entry.last_access_s,
                    entry.created_at_s,
                ),
                reverse=True,
            )
        if predicate is not None:
            matches = [entry for entry in matches if predicate(entry)]
        return matches

    def longest_prefix(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        predicate: Callable[[SessionBankEntry], bool] | None = None,
    ) -> SessionBankEntry | None:
        tokens = as_token_tuple(token_ids)
        best: SessionBankEntry | None = None
        for prefix, entry in list(self._entries.items()):
            if len(prefix) > len(tokens):
                continue
            if tokens[: len(prefix)] != prefix:
                continue
            if predicate is not None and not predicate(entry):
                continue
            if best is None or len(prefix) > len(best.token_ids):
                best = entry
        return best

    def session_streams(
        self,
        session_id: str | None,
        *,
        model_path: str,
        prompt: list[int] | tuple[int, ...],
        limit: int = 4,
    ) -> list[tuple[int, ...]]:
        """The stored entries of conversation ``session_id`` (RAM and the SSD
        manifest) that share the longest prefix with ``prompt``, as token ids,
        the longer first on a tie; [] when neither holds one. For a gate whose
        conversation is not in the session registry (a restart, an idle
        eviction) or whose registry stream is another branch of it: the ids it
        may re-express a resent history in. Nothing is restored here.
        """
        if not session_id or limit < 1:
            return []
        tokens = as_token_tuple(prompt)
        candidates = [
            tuple(entry.token_ids)
            for entry in list(self._entries.values())
            if entry.session_id == session_id and entry.model_path == str(model_path)
        ]
        probe = getattr(self.cold_tier, "session_streams", None)
        if callable(probe):
            candidates += [
                tuple(stream)
                for stream in probe(session_id, model_path=str(model_path), prompt=tokens, limit=limit) or ()
            ]
        ranked = sorted(
            {stream: None for stream in candidates if stream},
            key=lambda stream: (common_prefix_len(tokens, stream), len(stream)),
            reverse=True,
        )
        return ranked[:limit]

    def session_stream(
        self,
        session_id: str | None,
        *,
        model_path: str,
        prompt: list[int] | tuple[int, ...],
    ) -> tuple[int, ...]:
        """The first of ``session_streams``; () when there is none."""
        streams = self.session_streams(session_id, model_path=model_path, prompt=prompt, limit=1)
        return streams[0] if streams else ()

    def shared_streams(
        self,
        prompt: list[int] | tuple[int, ...],
        *,
        model_path: str,
        min_shared: int,
        limit: int = 4,
    ) -> list[tuple[int, ...]]:
        """The stored entries of any conversation (RAM and the SSD manifest)
        that share at least ``min_shared`` tokens with ``prompt``, as token
        ids, the longest shared prefix first (the longer on a tie); [] when
        none does. For a gate whose conversation has no stream under its own
        id (``session_streams`` found none): a client that sends no session id
        after a restart, a fork under a new id. Nothing is restored here.
        """
        if limit < 1:
            return []
        tokens = as_token_tuple(prompt)
        floor = max(1, int(min_shared))
        if len(tokens) < floor:
            return []
        candidates = [
            tuple(entry.token_ids)
            for entry in list(self._entries.values())
            if entry.model_path == str(model_path) and len(entry.token_ids) >= floor
        ]
        probe = getattr(self.cold_tier, "shared_streams", None)
        if callable(probe):
            candidates += [
                tuple(stream)
                for stream in probe(tokens, model_path=str(model_path), min_shared=floor, limit=limit) or ()
            ]
        ranked = []
        for stream in {stream: None for stream in candidates if stream}:
            shared = common_prefix_len(tokens, stream)
            if shared >= floor:
                ranked.append((shared, len(stream), stream))
        ranked.sort(key=lambda item: item[:2], reverse=True)
        return [stream for _shared, _length, stream in ranked[:limit]]

    def cold_exact_prefix_len(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        model_path: str,
        mtp_enabled: bool,
        hidden_variant: str | None = None,
        template_hash: str | None = None,
        mtp_history_policy: str | None = None,
        draft_head_identity: str | None = None,
        policy_fingerprint: str | None = None,
        trunk_fingerprint: str | None = None,
        require_mtp_history: bool | None = None,
    ) -> int:
        """Longest SSD entry that is a whole prefix of ``token_ids`` (0 when
        none, or without a cold tier). Manifest only: nothing is hydrated."""
        probe = getattr(self.cold_tier, "exact_prefix_len", None)
        if not callable(probe):
            return 0
        extra_kwargs: dict[str, Any] = {}
        if trunk_fingerprint is not None and getattr(
            self.cold_tier, "SUPPORTS_TRUNK_FINGERPRINT", False
        ):
            extra_kwargs["trunk_fingerprint"] = trunk_fingerprint
        if require_mtp_history is not None:
            try:
                sig = inspect.signature(probe)
                if "require_mtp_history" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                ):
                    extra_kwargs["require_mtp_history"] = bool(require_mtp_history)
            except (TypeError, ValueError):
                pass
        return int(
            probe(
                token_ids,
                model_path=model_path,
                mtp_enabled=mtp_enabled,
                hidden_variant=hidden_variant,
                template_hash=template_hash,
                mtp_history_policy=mtp_history_policy,
                draft_head_identity=draft_head_identity,
                policy_fingerprint=policy_fingerprint,
                **extra_kwargs,
            )
            or 0
        )

    def cold_exact_prefix_metadata(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        model_path: str,
        mtp_enabled: bool,
        hidden_variant: str | None = None,
        template_hash: str | None = None,
        mtp_history_policy: str | None = None,
        draft_head_identity: str | None = None,
        policy_fingerprint: str | None = None,
        trunk_fingerprint: str | None = None,
        bank_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        require_mtp_history: bool | None = None,
        require_block_draft_ring: bool = False,
        has_runtime_block_draft_ring: bool = False,
        min_prefix_len: int = 0,
        verify_payload: bool = True,
    ) -> dict[str, Any] | None:
        """Zero-tensor-I/O probe for the longest usable complete SSD prefix.

        Returns metadata dict (``entry_id``, ``prefix_len``, ``restore_point``,
        ``has_recurrent``, ``has_logits``, ``restore_mode="full"``, ...) or None.
        Never reads tensor blobs and never mutates SSD hit/miss counters.
        """
        if self.cold_tier is None:
            return None
        (
            eff_schema_ver,
            eff_profile_digest,
            eff_kv_layout,
            eff_compute_mode,
            eff_policy_fp,
            strict_v3,
        ) = self._resolve_v3_identity(
            policy_fingerprint=policy_fingerprint,
            bank_schema_version=bank_schema_version,
            execution_profile_digest=execution_profile_digest,
            kv_layout=kv_layout,
            compute_mode=compute_mode,
            for_write=False,
        )
        probe = getattr(self.cold_tier, "best_exact_prefix_metadata", None)
        if callable(probe):
            return probe(
                token_ids,
                model_path=model_path,
                mtp_enabled=mtp_enabled,
                hidden_variant=hidden_variant,
                template_hash=template_hash,
                mtp_history_policy=mtp_history_policy,
                draft_head_identity=draft_head_identity,
                policy_fingerprint=eff_policy_fp,
                trunk_fingerprint=trunk_fingerprint,
                require_mtp_history=require_mtp_history,
                require_block_draft_ring=require_block_draft_ring,
                has_runtime_block_draft_ring=has_runtime_block_draft_ring,
                min_prefix_len=int(min_prefix_len),
                expected_schema_version=eff_schema_ver if strict_v3 else None,
                execution_profile_digest=eff_profile_digest,
                kv_layout=eff_kv_layout,
                compute_mode=eff_compute_mode,
                strict_v3=strict_v3,
                verify_payload=verify_payload,
            )
        exact_len = self.cold_exact_prefix_len(
            token_ids,
            model_path=model_path,
            mtp_enabled=mtp_enabled,
            hidden_variant=hidden_variant,
            template_hash=template_hash,
            mtp_history_policy=mtp_history_policy,
            draft_head_identity=draft_head_identity,
            policy_fingerprint=eff_policy_fp,
            trunk_fingerprint=trunk_fingerprint,
            require_mtp_history=require_mtp_history,
        )
        if exact_len <= 0 or exact_len < int(min_prefix_len):
            return None
        tokens = as_token_tuple(token_ids)
        return {
            "entry_id": "",
            "token_hash": "",
            "prefix_len": int(exact_len),
            "restore_point": int(exact_len),
            "has_recurrent": False,
            "has_logits": True,
            "has_hidden": True,
            "has_mtp_history": False,
            "nbytes": 0,
            "session_id": None,
            "source": "ssd",
            "restore_mode": "full",
            "exact_length": int(exact_len) == len(tokens),
        }

    @property
    def cold_tier_epoch(self) -> int:
        """Monotonic epoch of the backing SSD cold tier (bumps only on cold commit/evict)."""
        cold = self.cold_tier
        if cold is None:
            return 0
        gen = getattr(cold, "store_generation", None)
        if isinstance(gen, int):
            return gen
        gen_fn = getattr(cold, "_generation_now", None)
        if callable(gen_fn):
            try:
                return int(gen_fn())
            except Exception:
                return 0
        return 0

    def plan_restore(
        self,
        token_ids: list[int] | tuple[int, ...] | None,
        *,
        runtime: Any | None = None,
        model_path: str | None = None,
        mtp_enabled: bool | None = None,
        hidden_variant: str | None = None,
        template_hash: str | None = None,
        mtp_history_policy: str | None = None,
        draft_head_identity: str | None = None,
        policy_fingerprint: str | None = None,
        trunk_fingerprint: str | None = None,
        bank_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        near_prefix: bool = True,
        require_mtp_history: bool | None = None,
        require_block_draft_ring: bool = False,
        has_runtime_block_draft_ring: bool = False,
        max_token_gap: int = 8,
        min_matched_tokens: int = 64,
        block_size: int = DEFAULT_PREFIX_BLOCK_SIZE,
        block_min_matched_tokens: int = DEFAULT_BLOCK_PREFIX_MIN_MATCH_TOKENS,
        allow_block_prefix: bool = True,
        cow_reuse_tokens: int = 0,
        min_partial_remaining_tokens: int = 0,
    ) -> dict[str, Any]:
        """Compare usable RAM vs SSD (full and partial) restore positions
        BEFORE consuming any lease or reading any SSD tensor blobs.

        Callers (exact/near restore, generation, V3 server) can inspect the
        returned plan to route a winning complete SSD prefix through validated
        full restore (``restore_cold_exact``) even when a shorter RAM match
        exists, and use partial SSD restore only at real checkpoints.
        """
        eff_model_path = (
            str(model_path)
            if model_path is not None
            else (
                str(getattr(runtime, "model_path"))
                if runtime is not None and getattr(runtime, "model_path", None) is not None
                else None
            )
        )
        eff_mtp_enabled = (
            bool(mtp_enabled)
            if mtp_enabled is not None
            else (
                bool(getattr(runtime, "mtp_enabled"))
                if runtime is not None and hasattr(runtime, "mtp_enabled")
                else None
            )
        )
        ram_plan = self.restore_plan(
            token_ids,
            model_path=eff_model_path,
            mtp_enabled=eff_mtp_enabled,
            hidden_variant=hidden_variant,
            template_hash=template_hash,
            mtp_history_policy=mtp_history_policy,
            draft_head_identity=draft_head_identity,
            policy_fingerprint=policy_fingerprint,
            trunk_fingerprint=trunk_fingerprint,
            bank_schema_version=bank_schema_version,
            execution_profile_digest=execution_profile_digest,
            kv_layout=kv_layout,
            compute_mode=compute_mode,
            near_prefix=near_prefix,
            require_mtp_history=require_mtp_history,
            require_block_draft_ring=require_block_draft_ring,
            has_runtime_block_draft_ring=has_runtime_block_draft_ring,
            runtime=runtime,
        )
        ram_reuse = int(ram_plan["reuse_tokens"])
        ssd_full: dict[str, Any] | None = None
        ssd_partial: dict[str, Any] | None = None
        if (
            token_ids
            and self.cold_tier is not None
            and eff_model_path is not None
            and eff_mtp_enabled is not None
        ):
            ssd_full = self.cold_exact_prefix_metadata(
                token_ids,
                model_path=eff_model_path,
                mtp_enabled=eff_mtp_enabled,
                hidden_variant=hidden_variant,
                template_hash=template_hash,
                mtp_history_policy=mtp_history_policy,
                draft_head_identity=draft_head_identity,
                policy_fingerprint=policy_fingerprint,
                trunk_fingerprint=trunk_fingerprint,
                bank_schema_version=bank_schema_version,
                execution_profile_digest=execution_profile_digest,
                kv_layout=kv_layout,
                compute_mode=compute_mode,
                require_mtp_history=require_mtp_history,
                require_block_draft_ring=require_block_draft_ring,
                has_runtime_block_draft_ring=has_runtime_block_draft_ring,
            )
            ram_or_cow_reuse = max(ram_reuse, max(0, int(cow_reuse_tokens or 0)))
            remaining_after_ram = max(0, len(token_ids) - ram_or_cow_reuse)
            skip_partial_small_tail = (
                int(min_partial_remaining_tokens or 0) > 0
                and remaining_after_ram < int(min_partial_remaining_tokens)
            )
            if near_prefix and not skip_partial_small_tail and block_prefix_restore_enabled():
                partial_probe = getattr(
                    self.cold_tier, "best_partial_prefix_metadata", None
                )
                partial_floor = max(
                    ram_or_cow_reuse + 1,
                    int(ssd_full["restore_point"]) + 1 if ssd_full is not None else 0,
                )
                if callable(partial_probe) and partial_floor < len(token_ids):
                    (
                        eff_schema_ver,
                        eff_profile_digest,
                        eff_kv_layout,
                        eff_compute_mode,
                        eff_policy_fp,
                        strict_v3,
                    ) = self._resolve_v3_identity(
                        policy_fingerprint=policy_fingerprint,
                        bank_schema_version=bank_schema_version,
                        execution_profile_digest=execution_profile_digest,
                        kv_layout=kv_layout,
                        compute_mode=compute_mode,
                        for_write=False,
                    )
                    ssd_partial = partial_probe(
                        token_ids,
                        model_path=eff_model_path,
                        mtp_enabled=eff_mtp_enabled,
                        hidden_variant=hidden_variant,
                        template_hash=template_hash,
                        mtp_history_policy=mtp_history_policy,
                        draft_head_identity=draft_head_identity,
                        policy_fingerprint=eff_policy_fp,
                        trunk_fingerprint=trunk_fingerprint,
                        require_mtp_history=require_mtp_history,
                        require_block_draft_ring=require_block_draft_ring,
                        expected_schema_version=eff_schema_ver if strict_v3 else None,
                        execution_profile_digest=eff_profile_digest,
                        kv_layout=eff_kv_layout,
                        compute_mode=eff_compute_mode,
                        strict_v3=strict_v3,
                        max_token_gap=max_token_gap,
                        min_matched_tokens=min_matched_tokens,
                        block_size=block_size,
                        block_min_matched_tokens=block_min_matched_tokens,
                        allow_block_prefix=allow_block_prefix,
                        min_restore_point=partial_floor,
                    )
        # Rank candidates by (usable_tokens, ram_over_ssd, full_over_partial).
        best_rank = (0, -1, -1)
        chosen_source = "none"
        chosen_mode = "none"
        chosen_tokens = 0
        selected_ssd: dict[str, Any] | None = None
        if ram_reuse > 0:
            ram_mode = str(ram_plan["mode"])
            best_rank = (ram_reuse, 1, 1 if ram_mode == "exact" else 0)
            chosen_source = "ram"
            chosen_mode = ram_mode
            chosen_tokens = ram_reuse
        if ssd_full is not None:
            full_tokens = int(ssd_full["restore_point"])
            rank = (full_tokens, 0, 1)
            if rank > best_rank:
                best_rank = rank
                chosen_source = "ssd"
                chosen_mode = "full"
                chosen_tokens = full_tokens
                selected_ssd = ssd_full
        if ssd_partial is not None:
            partial_tokens = int(ssd_partial["restore_point"])
            partial_mode = str(ssd_partial.get("restore_mode") or "partial")
            rank = (partial_tokens, 0, 1 if partial_mode == "full" else 0)
            if rank > best_rank:
                best_rank = rank
                chosen_source = "ssd"
                chosen_mode = partial_mode
                chosen_tokens = partial_tokens
                selected_ssd = ssd_partial
        return {
            "source": chosen_source,
            "restore_mode": chosen_mode,
            "reuse_tokens": int(chosen_tokens),
            "ram_reuse_tokens": ram_reuse,
            "ram_mode": str(ram_plan["mode"]),
            "ram_source": ram_plan["source"],
            "ram_keys": set(ram_plan["keys"]),
            "ssd_full": ssd_full,
            "ssd_partial": ssd_partial,
            "selected_ssd": selected_ssd,
            "should_prefer_ssd_full": bool(
                chosen_source == "ssd" and chosen_mode == "full"
            ),
        }

    def restore_cold_exact(
        self,
        runtime: MTPLXRuntime,
        token_ids: list[int] | tuple[int, ...],
        *,
        session_id: str | None = None,
        hidden_variant: str | None = None,
        template_hash: str | None = None,
        mtp_history_policy: str | None = None,
        draft_head_identity: str | None = None,
        policy_fingerprint: str | None = None,
        trunk_fingerprint: str | None = None,
        bank_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        cache_factory: Callable[[], list[Any]] | None = None,
        mtp_cache_factory: Callable[[], list[Any]] | None = None,
        require_mtp_history: bool | None = None,
        require_block_draft_ring: bool = False,
        min_prefix_len: int = 0,
        entry_id: str | None = None,
        excluded_entry_ids: set[str] | frozenset[str] | None = None,
        excluded_exact_prefix_lens: set[int] | frozenset[int] | None = None,
        rejected_entry_ids_out: set[str] | None = None,
        prefetched_record: Any = _PREFETCH_UNSET,
        allow_owner_fallback_lookup: bool = True,
    ) -> SessionBankRestore | None:
        """Execute a validated full SSD restore without touching RAM leases.

        Used when ``plan_restore`` selects a complete SSD prefix that beats RAM.
        Commits SSD hit accounting ONLY when validation and restore succeed.
        """
        (
            eff_schema_ver,
            eff_profile_digest,
            eff_kv_layout,
            eff_compute_mode,
            eff_policy_fp,
            strict_v3,
        ) = self._resolve_v3_identity(
            policy_fingerprint=policy_fingerprint,
            bank_schema_version=bank_schema_version,
            execution_profile_digest=execution_profile_digest,
            kv_layout=kv_layout,
            compute_mode=compute_mode,
            for_write=False,
        )
        self._remember_runtime_validator(runtime)
        self._touch_session(session_id)
        return self._restore_cold(
            runtime,
            token_ids,
            session_id=session_id,
            hidden_variant=hidden_variant,
            template_hash=template_hash,
            mtp_history_policy=mtp_history_policy,
            draft_head_identity=draft_head_identity,
            policy_fingerprint=eff_policy_fp,
            trunk_fingerprint=trunk_fingerprint,
            bank_schema_version=eff_schema_ver,
            execution_profile_digest=eff_profile_digest,
            kv_layout=eff_kv_layout,
            compute_mode=eff_compute_mode,
            strict_v3=strict_v3,
            cache_factory=cache_factory,
            mtp_cache_factory=mtp_cache_factory,
            require_mtp_history=require_mtp_history,
            require_block_draft_ring=require_block_draft_ring,
            min_prefix_len=int(min_prefix_len),
            entry_id=entry_id,
            excluded_entry_ids=excluded_entry_ids,
            excluded_exact_prefix_lens=excluded_exact_prefix_lens,
            rejected_entry_ids_out=rejected_entry_ids_out,
            prefetched_record=prefetched_record,
            allow_owner_fallback_lookup=allow_owner_fallback_lookup,
        )

    def prepare_cold_exact_prefetch(
        self,
        runtime: MTPLXRuntime,
        token_ids: list[int] | tuple[int, ...],
        *,
        hidden_variant: str | None = None,
        template_hash: str | None = None,
        mtp_history_policy: str | None = None,
        draft_head_identity: str | None = None,
        policy_fingerprint: str | None = None,
        trunk_fingerprint: str | None = None,
        bank_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        require_mtp_history: bool | None = None,
        require_block_draft_ring: bool = False,
        min_prefix_len: int = 0,
        entry_id: str | None = None,
        excluded_entry_ids: set[str] | frozenset[str] | None = None,
        decode_stream: Any = mx.cpu,
    ) -> Callable[[], Any] | None:
        """Build a bank-detached, thread-safe thunk that reads & decodes one full SSD record.

        Must be called on the owner thread; the returned thunk holds ZERO references to
        ``SessionBank`` or ``runtime`` and may run safely on a background worker thread.
        """
        cold = self.cold_tier
        if cold is None:
            return None
        lookup = getattr(cold, "lookup", None)
        if not callable(lookup):
            return None
        (
            eff_schema_ver,
            eff_profile_digest,
            eff_kv_layout,
            eff_compute_mode,
            eff_policy_fp,
            strict_v3,
        ) = self._resolve_v3_identity(
            policy_fingerprint=policy_fingerprint,
            bank_schema_version=bank_schema_version,
            execution_profile_digest=execution_profile_digest,
            kv_layout=kv_layout,
            compute_mode=compute_mode,
            for_write=False,
        )
        lookup_tokens = as_token_tuple(token_ids)
        model_path = str(getattr(runtime, "model_path", "") or "")
        mtp_enabled = bool(getattr(runtime, "mtp_enabled", True))
        kw: dict[str, Any] = {
            "model_path": model_path,
            "mtp_enabled": mtp_enabled,
            "hidden_variant": hidden_variant,
            "template_hash": template_hash,
            "mtp_history_policy": mtp_history_policy,
            "draft_head_identity": draft_head_identity,
            "policy_fingerprint": eff_policy_fp,
        }
        if trunk_fingerprint is not None and getattr(cold, "SUPPORTS_TRUNK_FINGERPRINT", False):
            kw["trunk_fingerprint"] = trunk_fingerprint
        if int(min_prefix_len) > 0 and getattr(cold, "SUPPORTS_MIN_PREFIX_LEN", False):
            kw["min_prefix_len"] = int(min_prefix_len)
        if getattr(cold, "SUPPORTS_DEFERRED_HIT_ACCOUNTING", False):
            kw["defer_hit_accounting"] = True
        if decode_stream is not None and getattr(cold, "SUPPORTS_DECODE_STREAM", False):
            kw["decode_stream"] = decode_stream
        if bool(getattr(cold, "SUPPORTS_EXACT_ROW_FILTERS", False)):
            kw["require_block_draft_ring"] = bool(require_block_draft_ring)
            kw["has_runtime_block_draft_ring"] = _runtime_has_block_draft_ring(
                runtime, lookup_tokens
            )
            kw["expected_schema_version"] = eff_schema_ver
            kw["execution_profile_digest"] = eff_profile_digest
            kw["kv_layout"] = eff_kv_layout
            kw["compute_mode"] = eff_compute_mode
            kw["strict_v3"] = bool(strict_v3)
            excl_set = frozenset(str(e) for e in (excluded_entry_ids or ()) if e)
            if excl_set:
                kw["excluded_entry_ids"] = excl_set
            if entry_id and str(entry_id) not in excl_set:
                kw["preferred_entry_id"] = str(entry_id)
        if require_mtp_history is not None:
            try:
                sig = inspect.signature(lookup)
                if "require_mtp_history" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                ):
                    kw["require_mtp_history"] = bool(require_mtp_history)
            except (TypeError, ValueError):
                pass

        def _fetch() -> Any:
            return lookup(lookup_tokens, **kw)

        return _fetch

    def prepare_cold_near_prefetch(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        max_token_gap: int = 8,
        min_matched_tokens: int = 64,
        block_size: int = DEFAULT_PREFIX_BLOCK_SIZE,
        block_min_matched_tokens: int = DEFAULT_BLOCK_PREFIX_MIN_MATCH_TOKENS,
        allow_block_prefix: bool = True,
        model_path: str | None = None,
        mtp_enabled: bool | None = None,
        hidden_variant: str | None = None,
        template_hash: str | None = None,
        mtp_history_policy: str | None = None,
        draft_head_identity: str | None = None,
        policy_fingerprint: str | None = None,
        trunk_fingerprint: str | None = None,
        bank_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        min_restore_tokens: int = 0,
        require_mtp_history: bool | None = None,
        require_suffix_token: bool = False,
        excluded_entry_ids: set[str] | frozenset[str] | None = None,
        decode_stream: Any = mx.cpu,
    ) -> Callable[[], Any] | None:
        """Build a bank-detached, thread-safe thunk that reads & decodes one partial SSD boundary."""
        cold = self.cold_tier
        if cold is None or model_path is None or mtp_enabled is None:
            return None
        if not block_prefix_restore_enabled():
            return None
        lookup = getattr(cold, "lookup_prefix_boundary", None)
        if not callable(lookup):
            return None
        (
            eff_schema_ver,
            eff_profile_digest,
            eff_kv_layout,
            eff_compute_mode,
            eff_policy_fp,
            strict_v3,
        ) = self._resolve_v3_identity(
            policy_fingerprint=policy_fingerprint,
            bank_schema_version=bank_schema_version,
            execution_profile_digest=execution_profile_digest,
            kv_layout=kv_layout,
            compute_mode=compute_mode,
            for_write=False,
        )
        tokens = as_token_tuple(token_ids)
        gap_limit = max(0, int(max_token_gap))
        min_match = max(1, int(min_matched_tokens))
        block = max(1, int(block_size))
        block_min_match = max(block, int(block_min_matched_tokens))
        floor = max(0, int(min_restore_tokens))
        kw: dict[str, Any] = {
            "model_path": str(model_path),
            "mtp_enabled": bool(mtp_enabled),
            "hidden_variant": hidden_variant,
            "template_hash": template_hash,
            "mtp_history_policy": mtp_history_policy,
            "draft_head_identity": draft_head_identity,
            "policy_fingerprint": eff_policy_fp,
            "max_token_gap": gap_limit,
            "min_matched_tokens": min_match,
            "block_size": block,
            "block_min_matched_tokens": block_min_match,
            "allow_block_prefix": bool(allow_block_prefix),
        }
        if floor > 0 and getattr(cold, "SUPPORTS_MIN_RESTORE_POINT", False):
            kw["min_restore_point"] = floor
        if trunk_fingerprint is not None and getattr(cold, "SUPPORTS_TRUNK_FINGERPRINT", False):
            kw["trunk_fingerprint"] = trunk_fingerprint
        if getattr(cold, "SUPPORTS_DEFERRED_HIT_ACCOUNTING", False):
            kw["defer_hit_accounting"] = True
        if decode_stream is not None and getattr(cold, "SUPPORTS_DECODE_STREAM", False):
            kw["decode_stream"] = decode_stream
        if require_mtp_history is not None and getattr(cold, "SUPPORTS_REQUIRE_MTP_HISTORY", False):
            kw["require_mtp_history"] = bool(require_mtp_history)
        if getattr(cold, "SUPPORTS_REQUIRE_SUFFIX_TOKEN", False):
            kw["require_suffix_token"] = bool(require_suffix_token)
        if getattr(cold, "SUPPORTS_EXACT_ROW_FILTERS", False):
            kw["expected_schema_version"] = eff_schema_ver
            kw["execution_profile_digest"] = eff_profile_digest
            kw["kv_layout"] = eff_kv_layout
            kw["compute_mode"] = eff_compute_mode
            kw["strict_v3"] = bool(strict_v3)
        if excluded_entry_ids and getattr(cold, "SUPPORTS_NEAR_EXCLUDED_ENTRY_IDS", False):
            excl_near = frozenset(str(e) for e in excluded_entry_ids if e)
            if excl_near:
                kw["excluded_entry_ids"] = excl_near

        def _fetch() -> Any:
            return lookup(tokens, **kw)

        return _fetch

    def near_prefix_candidates(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        max_token_gap: int = 8,
        min_matched_tokens: int = 64,
        block_size: int = DEFAULT_PREFIX_BLOCK_SIZE,
        block_min_matched_tokens: int = DEFAULT_BLOCK_PREFIX_MIN_MATCH_TOKENS,
        allow_block_prefix: bool = True,
        model_path: str | None = None,
        mtp_enabled: bool | None = None,
        hidden_variant: str | None = None,
        template_hash: str | None = None,
        mtp_history_policy: str | None = None,
        draft_head_identity: str | None = None,
        policy_fingerprint: str | None = None,
        trunk_fingerprint: str | None = None,
        bank_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        min_restore_tokens: int = 0,
        runtime: Any | None = None,
        require_mtp_history: bool | None = None,
        require_suffix_token: bool = False,
        can_resume_without_suffix: Callable[[SessionBankEntry], bool] | None = None,
        excluded_entry_ids: set[str] | frozenset[str] | None = None,
        excluded_exact_prefix_lens: set[int] | frozenset[int] | None = None,
        prefetched_cold_near: Any = _PREFETCH_UNSET,
    ) -> list[tuple[SessionBankEntry, int]]:
        """Return entries whose divergence can be restored from a safe boundary.

        The tiny-gap path covers tokenizer-boundary drift at the very end of a
        stored transcript. The block-prefix path covers real agent follow-ups:
        if a new prompt shares a large stable token prefix, restore to the last
        full block and prefill only the changed suffix.
        """
        (
            eff_schema_ver,
            eff_profile_digest,
            eff_kv_layout,
            eff_compute_mode,
            eff_policy_fp,
            strict_v3,
        ) = self._resolve_v3_identity(
            policy_fingerprint=policy_fingerprint,
            bank_schema_version=bank_schema_version,
            execution_profile_digest=execution_profile_digest,
            kv_layout=kv_layout,
            compute_mode=compute_mode,
            for_write=False,
        )
        policy_fingerprint = eff_policy_fp
        tokens = as_token_tuple(token_ids)
        gap_limit = max(0, int(max_token_gap))
        min_match = max(1, int(min_matched_tokens))
        block = max(1, int(block_size))
        block_min_match = max(block, int(block_min_matched_tokens))
        matches: list[tuple[SessionBankEntry, int]] = []
        best_diag: dict[str, Any] | None = None
        self._purge_expired()
        for entry in list(self._entries.values()):
            prefix = entry.token_ids
            if not prefix:
                continue
            if _live_entry_missing_mtp_state(entry):
                # Live lease stamped with mtp_snapshot_epoch but carrying no
                # MTP cache or snapshot can never restore; filter it out before
                # matching so it cannot win selection or trigger KV mutation.
                continue
            matched = shared_prefix_len(tokens, prefix)
            gap = len(prefix) - matched
            safe_block = min(
                block_aligned_prefix_len(matched, block_size=block),
                len(prefix),
                len(tokens),
            )
            diag = {
                "prompt_len": len(tokens),
                "session_id": entry.session_id,
                "stored_prefix_len": len(prefix),
                "common_prefix_tokens": int(matched),
                "nearest_boundary_tokens": int(safe_block),
                "near_prefix_gap": int(gap),
                "token_hash": entry.token_hash,
            }
            if best_diag is None or (
                int(diag["common_prefix_tokens"]),
                int(diag["nearest_boundary_tokens"]),
                int(diag["stored_prefix_len"]),
            ) > (
                int(best_diag["common_prefix_tokens"]),
                int(best_diag["nearest_boundary_tokens"]),
                int(best_diag["stored_prefix_len"]),
            ):
                best_diag = diag

            # A stored prefix may include assistant output after the exact
            # prompt boundary. If the requested prompt is wholly contained in
            # that longer continuation, restoring at `matched` can leave decode
            # sitting on a post-answer/EOS boundary: unsafe for the tiny-gap
            # path, while long prompts can still use a block-aligned restore
            # and re-prefill the tail to the real prompt end. kvcache-v2
            # token-granularity: entries that can restore exactly at any
            # offset (pure-attention models) or that carry interior recurrent
            # boundaries no longer quantize the match to block edges; legacy
            # hybrid entries without boundaries keep the block-aligned value
            # (restore fails closed on them when boundary-true is on). One
            # matcher (_near_prefix_candidate_len) serves this lane and the
            # memory guard's restore-source selection.
            candidate_len = _near_prefix_candidate_len(
                entry,
                tokens,
                gap_limit=gap_limit,
                min_match=min_match,
                block=block,
                block_min_match=block_min_match,
                allow_block_prefix=allow_block_prefix,
                allow_equal_length_retry=require_suffix_token,
                diag=diag,
            )
            if candidate_len is not None:
                matches.append((entry, candidate_len))

        # Serve-equivalent RESIDENT twins of possible cold rows, built ONLY
        # from the computed matches above and only from candidates that
        # generation would ACTUALLY serve — mirroring its gates exactly:
        # min_restore_tokens, matched range, identity, committed-MTP
        # presence when the policy requires it, snapshot-epoch sync, and
        # the recurrent achievable-boundary threshold. Raw RAM matches are
        # NOT a floor: an entry generation would reject must never suppress
        # a valid cold candidate or cold-only recovery. When no eligible
        # twin exists the cold lookup runs exactly as before.
        committed_required = (
            _policy_uses_committed_history(mtp_history_policy)
            if require_mtp_history is None
            else bool(require_mtp_history)
        )
        floor = int(min_restore_tokens)
        boundary_runtime = self._resolve_boundary_runtime(runtime, model_path)
        resident_duplicates: dict[str, dict[str, Any]] | None = None
        serve_compatible_best_matched = 0
        kept_matches: list[tuple[SessionBankEntry, int]] = []
        effective_scores: dict[int, int] = {}

        def _evaluate_ram_candidate(
            _entry: SessionBankEntry, _candidate_len: int
        ) -> tuple[bool, int, bool, bool]:
            """Mirror restore_entry_prefix_cache + generation gates without mutation.

            Returns ``(servable, effective_matched, has_mtp, drop_malformed)``.
            ``drop_malformed`` is True for exact-length repeats carrying a
            null-payload ``boundary_logits=(pos, None)`` tuple that would crash
            generation on ``None[:, None]`` if allowed to win candidate selection,
            or live leases stamped with an MTP epoch without MTP state.
            """
            _cand = int(_candidate_len)
            _effective = _cand
            _has_mtp = (
                _entry.mtp_history_snapshot is not None
                or getattr(_entry, "mtp_history_cache_ref", None) is not None
            )

            # Reject malformed live-ref entries missing MTP state immediately
            # before any lazy boundary loader or candidate ranking.
            if _live_entry_missing_mtp_state(_entry):
                return False, 0, _has_mtp, True

            # Apply cheap floor, range, live-ref, model-identity, committed-MTP,
            # and epoch-sync rejection gates BEFORE invoking any lazy
            # boundary-tensor loader (recurrent_boundary_at_or_below /
            # _lease_rewind_anchor).
            _equal_len_fallback = (
                require_suffix_token
                and _cand == len(tokens)
                and _cand == int(_entry.prefix_len)
            )
            if (
                _cand <= floor
                or _cand < 2
                or _cand > int(_entry.prefix_len)
                or (_cand == int(_entry.prefix_len) and not _equal_len_fallback)
            ):
                return False, _effective, _has_mtp, False
            if _entry.live_ref_only:
                if (
                    _entry.cache_ref is None
                    or not _entry.has_recurrent
                    or _lent_advance(_entry) is None
                ):
                    return False, _effective, _has_mtp, False
            if not _restore_identity_compatible(
                _entry,
                model_path=model_path,
                mtp_enabled=mtp_enabled,
                hidden_variant=hidden_variant,
                template_hash=template_hash,
                mtp_history_policy=mtp_history_policy,
                draft_head_identity=draft_head_identity,
                policy_fingerprint=policy_fingerprint,
                trunk_fingerprint=trunk_fingerprint,
                bank_schema_version=eff_schema_ver,
                execution_profile_digest=eff_profile_digest,
                kv_layout=eff_kv_layout,
                compute_mode=eff_compute_mode,
            ):
                return False, _effective, _has_mtp, False
            if committed_required and not _has_mtp:
                return False, _effective, _has_mtp, False
            if (
                _entry.mtp_snapshot_epoch is not None
                and int(_entry.mtp_snapshot_epoch) != int(_entry.snapshot_epoch)
            ):
                return False, _effective, _has_mtp, False

            if _entry.live_ref_only:
                _rewind = _lease_rewind_anchor(_entry, lent=True)
                if _rewind is None or (
                    _rewind is not False
                    and not _snapshot_structurally_valid(_rewind[1], _entry.cache_ref)
                ):
                    return False, 0, _has_mtp, False

            # Resolve recurrent boundary whenever the entry is recurrent — even
            # when the legacy boundary switch is OFF — because
            # restore_entry_prefix_cache still uses an available boundary and an
            # exact-length repeat with boundary_logits=(pos, None) must NEVER
            # survive candidate selection to reach None[:, None].
            _boundary: tuple[int, Any, Any] | None = None
            _boundary_snapshot: Any = None
            _boundary_checked = False
            if _entry.has_recurrent:
                _gap = int(_entry.prefix_len) - _cand
                _probe = getattr(_entry, "recurrent_boundary_at_or_below", None)
                _probe_cap = _cand
                if require_suffix_token and _cand == len(tokens):
                    if can_resume_without_suffix is None or not can_resume_without_suffix(_entry):
                        _probe_cap -= 1
                _boundary = _probe(_probe_cap) if callable(_probe) else None
                if _boundary is not None:
                    _boundary_checked = True
                    _achievable = int(_boundary[0])
                    _effective = _achievable
                    _boundary_snapshot = _boundary[1]
                    if _achievable > _probe_cap:
                        return False, _effective, _has_mtp, False
                    if _achievable == len(tokens) and not _has_valid_boundary_logits(
                        _entry, _achievable
                    ):
                        _bl = getattr(_entry, "boundary_logits", None)
                        _is_malformed_bl = _bl is not None and (
                            not isinstance(_bl, (tuple, list))
                            or len(_bl) < 2
                            or _bl[1] is None
                        )
                        # Drop live-reference leases before candidate selection so
                        # generation never consumes/trims their cache_ref on an
                        # exact-length repeat lacking valid boundary_logits, while
                        # keeping non-lease snapshots visible for decline telemetry
                        # unless their boundary_logits tuple itself is malformed.
                        return (
                            False,
                            _effective,
                            _has_mtp,
                            bool(_entry.live_ref_only or _is_malformed_bl),
                        )
                elif (
                    _entry.live_ref_only
                    or _gap > gap_limit
                    or _boundary_true_restore_enabled()
                ):
                    return False, 0, _has_mtp, False

            if _boundary_checked:
                _target_cache = _entry.cache_ref if _entry.live_ref_only else None
                if not _snapshot_structurally_valid(_boundary_snapshot, _target_cache):
                    return False, _effective, _has_mtp, False
                if (
                    not _entry.live_ref_only
                    and _entry.cache_snapshot is not None
                    and isinstance(
                        getattr(_entry.cache_snapshot, "states", None), (tuple, list)
                    )
                    and len(_entry.cache_snapshot.states) > 0
                    and len(_boundary_snapshot.states)
                    != len(_entry.cache_snapshot.states)
                ):
                    return False, _effective, _has_mtp, False
                if (
                    not _entry.live_ref_only
                    and _entry.has_recurrent
                    and len(_boundary_snapshot.states) > 0
                    and not any(s is not None for s in _boundary_snapshot.states)
                ):
                    return False, _effective, _has_mtp, False
                if committed_required and not (
                    _boundary is not None and len(_boundary) > 2 and _boundary[2] is not None
                ):
                    return False, _effective, _has_mtp, False
                if _effective <= floor or _effective < 1:
                    return False, _effective, _has_mtp, False
                if _effective < int(getattr(_entry, "restore_floor_tokens", 0) or 0):
                    return False, _effective, _has_mtp, False
                _cache_snap_len = int(
                    getattr(_entry, "cache_snapshot_prefix_len", None)
                    or _entry.prefix_len
                )
                if _cache_snap_len < _effective:
                    return False, _effective, _has_mtp, False
                if boundary_runtime is not None:
                    _check_boundary = getattr(
                        boundary_runtime, "can_restore_session_boundary", None
                    )
                    if callable(_check_boundary) and not _check_boundary(
                        _entry, _boundary_snapshot
                    ):
                        return False, _effective, _has_mtp, False
                    if not _session_snapshot_matches_prefix(
                        boundary_runtime, _boundary_snapshot, _effective
                    ):
                        return False, _effective, _has_mtp, False
                if _effective == len(tokens) and not _has_valid_boundary_logits(
                    _entry, _effective
                ):
                    return False, _effective, _has_mtp, True
                _trunk_only = require_mtp_history is False
                _mtp_trim = (
                    None if _trunk_only else _mtp_trim_tokens_for_entry(_entry, _effective)
                )
                if not _trunk_only:
                    if _has_mtp and _mtp_trim is None:
                        return False, _effective, _has_mtp, False
                    if committed_required and not _mtp_history_rewindable_to(
                        _entry, _effective
                    ):
                        return False, _effective, _has_mtp, False
                if _entry.live_ref_only:
                    if not _cache_ref_trimmable_to(_entry.cache_ref, _effective, _boundary_snapshot):
                        return False, _effective, _has_mtp, False
                    if not _trunk_only:
                        _mtp_ref = getattr(_entry, "mtp_history_cache_ref", None)
                        if _mtp_ref is not None:
                            if _mtp_trim is None or not _cache_ref_trimmable_by(
                                _mtp_ref,
                                _mtp_lease_advance(_entry) + _mtp_trim,
                            ):
                                return False, _effective, _has_mtp, False
            else:
                if require_suffix_token:
                    _effective = min(_cand, len(tokens)) - 1
                    if _effective <= floor or _effective < int(
                        getattr(_entry, "restore_floor_tokens", 0) or 0
                    ):
                        return False, _effective, _has_mtp, False
                if require_mtp_history is not False:
                    _mtp_trim = _mtp_trim_tokens_for_entry(_entry, _cand)
                    if _has_mtp and _mtp_trim is None:
                        return False, _effective, _has_mtp, False
                    if committed_required and not _mtp_history_rewindable_to(_entry, _cand):
                        return False, _effective, _has_mtp, False

            return True, _effective, _has_mtp, False

        for _entry, _candidate_len in matches:
            _servable, _effective_matched, _has_mtp, _drop_malformed = (
                _evaluate_ram_candidate(_entry, _candidate_len)
            )
            if _drop_malformed:
                continue
            kept_matches.append((_entry, _candidate_len))
            effective_scores[id(_entry)] = _effective_matched
            if not _servable:
                continue
            if resident_duplicates is None:
                resident_duplicates = {}
            resident_duplicates[str(_entry.token_hash)] = {
                "prefix_len": int(_entry.prefix_len),
                "has_mtp_history": _has_mtp,
                "achievable_tokens": int(_effective_matched),
            }
            # Entries surviving every gate above are serve-usable for THIS
            # request; only they may raise the bar a cold candidate must beat,
            # and recurrent entries only raise it to their achievable boundary
            # (never raw prefix overlap).
            serve_compatible_best_matched = max(
                serve_compatible_best_matched, _effective_matched
            )
        matches = kept_matches
        # The best SERVE-COMPATIBLE RAM achievable match is the bar a cold
        # candidate must beat: a cold row with strictly smaller achievable
        # tokens can never win against an entry that can actually serve this
        # request, while a cold row with a strictly higher boundary beats a
        # sparse-checkpoint RAM lease.
        ram_best_matched = int(serve_compatible_best_matched)
        if floor > 0:
            # The caller's own gate discards every near/block candidate with
            # matched <= min_restore_tokens (its exact-prefix RAM entry
            # already serves that much), so a cold row at or below the floor
            # can never be served through this lane -- hydrating it is a
            # multi-GB SSD decode on the request thread for a candidate the
            # sort discards unread. Measured 0.59-0.66 s of unattributed
            # prompt-state wall on EVERY warm agent turn (py-spy on the
            # 2026-09-03 candidate daemon: the exact entry was skipped by
            # the `_cand <= floor` guard above, so the bar read 0 and the
            # same turn's own SSD twin hydrated each time). Strictly-better
            # cold rows and cold-only recovery (floor 0) are unchanged.
            ram_best_matched = max(ram_best_matched, floor + 1)
        # No SSD row can improve on a fully usable prompt, even if it
        # contains a different answer and would not count as a duplicate.
        full_retry = (
            require_suffix_token
            and can_resume_without_suffix is not None
            and serve_compatible_best_matched == len(tokens)
        )
        cold_match = None if full_retry else self._cold_near_prefix_candidate(
            tokens,
            max_token_gap=gap_limit,
            min_matched_tokens=min_match,
            block_size=block,
            block_min_matched_tokens=block_min_match,
            allow_block_prefix=allow_block_prefix,
            resident_duplicates=resident_duplicates,
            min_useful_matched_tokens=ram_best_matched,
            # A hybrid row's restore lands at its recurrent boundary, below
            # the match, and no caller uses one below its floor. A boundary
            # at the floor itself still decodes: the batched lane serves it,
            # the serial near lane refuses it.
            min_restore_point=floor,
            model_path=model_path,
            mtp_enabled=mtp_enabled,
            hidden_variant=hidden_variant,
            template_hash=template_hash,
            mtp_history_policy=mtp_history_policy,
            draft_head_identity=draft_head_identity,
            policy_fingerprint=policy_fingerprint,
            trunk_fingerprint=trunk_fingerprint,
            bank_schema_version=eff_schema_ver,
            execution_profile_digest=eff_profile_digest,
            kv_layout=eff_kv_layout,
            compute_mode=eff_compute_mode,
            strict_v3=strict_v3,
            require_mtp_history=require_mtp_history,
            require_suffix_token=bool(require_suffix_token),
            excluded_entry_ids=excluded_entry_ids,
            excluded_exact_prefix_lens=excluded_exact_prefix_lens,
            prefetched_cold_near=prefetched_cold_near,
        )
        if cold_match is not None:
            cold_entry, cold_matched = cold_match
            cold_effective = int(cold_matched)
            cold_usable = True
            cold_is_complete_full = (
                getattr(cold_entry, "cache_snapshot_prefix_len", None) is None
                and int(cold_matched) == int(cold_entry.prefix_len)
                and int(cold_entry.prefix_len) < len(tokens)
                and tokens[: int(cold_entry.prefix_len)] == cold_entry.token_ids
            )
            if committed_required and not _entry_has_committed_mtp_history(cold_entry):
                cold_usable = False
            if cold_usable and cold_entry.has_recurrent and not cold_is_complete_full:
                cold_probe = getattr(cold_entry, "recurrent_boundary_at_or_below", None)
                cold_b = None
                if callable(cold_probe):
                    cold_probe_cap = (
                        min(cold_matched, len(tokens) - 1)
                        if len(tokens) > 1
                        else cold_matched
                    )
                    cold_b = cold_probe(cold_probe_cap)
                if cold_b is not None:
                    cold_effective = int(cold_b[0])
                    if committed_required and (
                        len(cold_b) <= 2 or cold_b[2] is None
                    ):
                        cold_usable = False
                    elif cold_effective >= len(tokens) and (
                        require_suffix_token
                        or not _has_valid_boundary_logits(cold_entry, cold_effective)
                    ):
                        cold_usable = False
                elif _boundary_true_restore_enabled():
                    cold_usable = False
            elif cold_usable and cold_is_complete_full:
                if committed_required and getattr(cold_entry, "hidden", None) is None:
                    cold_usable = False
                elif require_suffix_token and cold_effective >= len(tokens):
                    cold_usable = False
                elif cold_effective == len(tokens) and getattr(cold_entry, "logits", None) is None:
                    cold_usable = False
            if cold_usable and committed_required and not _mtp_history_rewindable_to(
                cold_entry, cold_effective
            ):
                cold_usable = False
            if cold_usable and floor > 0 and cold_effective < floor:
                cold_usable = False
            if cold_usable:
                effective_scores[id(cold_entry)] = cold_effective
                matches.append(cold_match)
        matches.sort(
            key=lambda item: (
                effective_scores.get(id(item[0]), int(item[1])),
                item[0].prefix_len,
            ),
            reverse=True,
        )
        if matches:
            entry, matched = matches[0]
            cache_source = str(getattr(entry, "cache_source", "ram") or "ram")
            self.last_prefix_diagnostic = {
                "prompt_len": len(tokens),
                "session_id": entry.session_id,
                "stored_prefix_len": entry.prefix_len,
                "common_prefix_tokens": int(shared_prefix_len(tokens, entry.token_ids)),
                "nearest_boundary_tokens": int(matched),
                "new_prefill_tokens": max(0, len(tokens) - int(matched)),
                "miss_reason": None,
                "restore_kind": (
                    "near_boundary"
                    if entry.prefix_len - int(matched) <= gap_limit
                    else "block_prefix"
                ),
                "cache_source": cache_source,
            }
        else:
            best = best_diag or {
                "prompt_len": len(tokens),
                "session_id": None,
                "stored_prefix_len": 0,
                "common_prefix_tokens": 0,
                "nearest_boundary_tokens": 0,
            }
            best["miss_reason"] = (
                CacheMissReason.PREFIX_DIVERGENCE_AT_TOKEN.value
                if self._entries
                else CacheMissReason.NEW_SESSION.value
            )
            best.setdefault("ram_miss_reason", best["miss_reason"])
            self.last_prefix_diagnostic = best
        return matches

    def _cold_near_prefix_candidate(
        self,
        tokens: tuple[int, ...],
        *,
        max_token_gap: int,
        min_matched_tokens: int,
        block_size: int,
        block_min_matched_tokens: int,
        allow_block_prefix: bool,
        model_path: str | None,
        mtp_enabled: bool | None,
        hidden_variant: str | None,
        template_hash: str | None,
        mtp_history_policy: str | None,
        draft_head_identity: str | None,
        policy_fingerprint: str | None,
        trunk_fingerprint: str | None = None,
        bank_schema_version: int = BANK_SCHEMA_VERSION,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        strict_v3: bool = False,
        resident_duplicates: dict[str, dict[str, Any]] | None = None,
        min_useful_matched_tokens: int = 0,
        min_restore_point: int = 0,
        require_mtp_history: bool | None = None,
        require_suffix_token: bool = False,
        excluded_entry_ids: set[str] | frozenset[str] | None = None,
        excluded_exact_prefix_lens: set[int] | frozenset[int] | None = None,
        prefetched_cold_near: Any = _PREFETCH_UNSET,
    ) -> tuple[SessionBankEntry, int] | None:
        if self.cold_tier is None:
            return None
        if model_path is None or mtp_enabled is None:
            return None
        if not block_prefix_restore_enabled():
            return None
        lookup = getattr(self.cold_tier, "lookup_prefix_boundary", None)
        if not callable(lookup):
            return None
        # Capability detection happens BEFORE the call via an explicit tier
        # attribute (no per-request signature inspection, never an
        # exception/retry probe after work): duck-typed tiers without the
        # marker get the pre-shadow call shape and simply hydrate as before.
        lookup_kwargs: dict[str, Any] = {}
        if resident_duplicates and getattr(
            self.cold_tier, "SUPPORTS_RESIDENT_DUPLICATE_SHADOW", False
        ):
            lookup_kwargs["resident_duplicates"] = resident_duplicates
        if min_useful_matched_tokens > 0 and getattr(
            self.cold_tier, "SUPPORTS_MIN_USEFUL_MATCHED_TOKENS", False
        ):
            lookup_kwargs["min_useful_matched_tokens"] = int(
                min_useful_matched_tokens
            )
        if min_restore_point > 0 and getattr(
            self.cold_tier, "SUPPORTS_MIN_RESTORE_POINT", False
        ):
            lookup_kwargs["min_restore_point"] = int(min_restore_point)
        if trunk_fingerprint is not None and getattr(
            self.cold_tier, "SUPPORTS_TRUNK_FINGERPRINT", False
        ):
            lookup_kwargs["trunk_fingerprint"] = trunk_fingerprint
        if getattr(self.cold_tier, "SUPPORTS_DEFERRED_HIT_ACCOUNTING", False):
            lookup_kwargs["defer_hit_accounting"] = True
        if require_mtp_history is not None and getattr(
            self.cold_tier, "SUPPORTS_REQUIRE_MTP_HISTORY", False
        ):
            lookup_kwargs["require_mtp_history"] = bool(require_mtp_history)
        if getattr(self.cold_tier, "SUPPORTS_REQUIRE_SUFFIX_TOKEN", False):
            lookup_kwargs["require_suffix_token"] = bool(require_suffix_token)
        if getattr(self.cold_tier, "SUPPORTS_EXACT_ROW_FILTERS", False):
            lookup_kwargs["expected_schema_version"] = bank_schema_version
            lookup_kwargs["execution_profile_digest"] = execution_profile_digest
            lookup_kwargs["kv_layout"] = kv_layout
            lookup_kwargs["compute_mode"] = compute_mode
            lookup_kwargs["strict_v3"] = bool(strict_v3)
        if getattr(self.cold_tier, "SUPPORTS_NEAR_EXCLUDED_ENTRY_IDS", False):
            if excluded_entry_ids:
                lookup_kwargs["excluded_entry_ids"] = frozenset(excluded_entry_ids)
            if excluded_exact_prefix_lens:
                lookup_kwargs["excluded_exact_prefix_lens"] = frozenset(
                    excluded_exact_prefix_lens
                )
        if prefetched_cold_near is not _PREFETCH_UNSET:
            result = prefetched_cold_near
        else:
            result = lookup(
                tokens,
                model_path=model_path,
                mtp_enabled=bool(mtp_enabled),
                hidden_variant=hidden_variant,
                template_hash=template_hash,
                mtp_history_policy=mtp_history_policy,
                draft_head_identity=draft_head_identity,
                policy_fingerprint=policy_fingerprint,
                max_token_gap=max_token_gap,
                min_matched_tokens=min_matched_tokens,
                block_size=block_size,
                block_min_matched_tokens=block_min_matched_tokens,
                allow_block_prefix=allow_block_prefix,
                **lookup_kwargs,
            )
        if result is None:
            cold_miss = getattr(self.cold_tier, "last_miss_reason", None)
            if cold_miss == CacheMissReason.SCHEMA_VERSION_MISMATCH.value:
                self.schema_mismatch_rereads += 1
                self.last_miss_reason = cold_miss
            elif cold_miss == CacheMissReason.PROFILE_DIGEST_MISMATCH.value:
                self.profile_digest_mismatch_rereads += 1
                self.last_miss_reason = cold_miss
            return None
        record = getattr(result, "record", None)
        matched = int(getattr(result, "matched_tokens", 0) or 0)
        if record is None or matched <= 0:
            return None
        metadata = dict(getattr(record, "metadata", {}) or {})
        header = extract_bank_header(
            metadata.get("policy_fingerprint"), metadata=metadata, strict_v3=strict_v3
        )
        record_schema = int(header.bank_schema_version)
        record_digest = header.execution_profile_digest
        record_kv_layout = header.kv_layout
        record_compute_mode = header.compute_mode
        header_miss = bank_header_mismatch_reason(
            metadata.get("policy_fingerprint"),
            metadata=metadata,
            expected_schema_version=bank_schema_version,
            execution_profile_digest=execution_profile_digest,
            kv_layout=kv_layout,
            compute_mode=compute_mode,
            strict_v3=strict_v3,
        )
        if header_miss is not None:
            if header_miss == CacheMissReason.SCHEMA_VERSION_MISMATCH.value:
                self.schema_mismatch_rereads += 1
            else:
                self.profile_digest_mismatch_rereads += 1
            self.last_miss_reason = header_miss
            return None
        record_boundaries = list(getattr(record, "gdn_boundaries", None) or [])
        record_nbytes = int(getattr(record, "nbytes", 0) or 0)
        if record_nbytes <= 0:
            record_nbytes = (
                _snapshot_nbytes(record.cache_snapshot)
                + _tree_nbytes(record.logits)
                + _tree_nbytes(record.hidden)
                + _tree_nbytes(record.mtp_history_snapshot)
                + sum(
                    _snapshot_nbytes(r[1]) + _tree_nbytes(r[2] if len(r) > 2 else None)
                    for r in record_boundaries
                )
            )
        cold_tokens = as_token_tuple(record.token_ids)
        if matched > len(cold_tokens) or matched > len(tokens) or tokens[:matched] != cold_tokens[:matched]:
            return None
        cold_aux = _ssd_boundary_aux(record)
        cold_pinned = {
            int(p)
            for p in (getattr(record, "pinned_boundary_positions", ()) or ())
            if 0 < int(p) <= len(cold_tokens)
        }
        cold_rotatable = {
            int(p)
            for p in (getattr(record, "rotatable_pinned_positions", ()) or ())
            if 0 < int(p) <= len(cold_tokens)
        }
        cold_sys_end = system_segment_end(cold_tokens)
        cold_is_preamble = bool(getattr(record, "pinned_preamble", False))
        for pos in list(cold_pinned):
            if (
                pos != cold_sys_end
                and not (cold_is_preamble and pos == len(cold_tokens))
                and (pos in cold_rotatable or _is_reply_fold_aux(cold_aux.get(pos)))
            ):
                cold_pinned.discard(pos)
                cold_rotatable.add(pos)
        cold_rotatable -= cold_pinned
        entry = SessionBankEntry(
            token_ids=cold_tokens,
            token_hash=metadata.get("token_hash") or token_prefix_hash(record.token_ids),
            has_recurrent=bool(
                getattr(record, "has_recurrent", False)
                or metadata.get("has_recurrent", False)
            ),
            gdn_boundaries=record_boundaries,
            pinned_boundary_positions=cold_pinned,
            rotatable_pinned_positions=cold_rotatable,
            pinned_preamble=cold_is_preamble,
            boundary_aux_state=cold_aux,
            _pinned_prefix_digests=_pinned_digest_map(cold_tokens, cold_pinned),
            gdn_boundary_loader=getattr(record, "gdn_boundary_loader", None),
            model_path=str(metadata.get("model_path") or model_path),
            mtp_enabled=bool(metadata.get("mtp_enabled", mtp_enabled)),
            hidden_variant=metadata.get("hidden_variant"),
            cache_snapshot=record.cache_snapshot,
            logits=_clone_tree(record.logits),
            hidden=_clone_tree(record.hidden),
            nbytes=int(record_nbytes),
            session_id=metadata.get("session_id"),
            template_hash=metadata.get("template_hash"),
            mtp_history_policy=metadata.get("mtp_history_policy"),
            draft_head_identity=metadata.get("draft_head_identity"),
            policy_fingerprint=metadata.get("policy_fingerprint"),
            trunk_fingerprint=(
                metadata.get("trunk_fingerprint")
                or derive_trunk_fingerprint(metadata.get("policy_fingerprint"))
            ),
            bank_schema_version=record_schema,
            execution_profile_digest=record_digest,
            kv_layout=record_kv_layout,
            compute_mode=record_compute_mode,
            mtp_history_snapshot=_clone_tree(record.mtp_history_snapshot),
            cache_snapshot_prefix_len=(
                int(record.cache_snapshot_prefix_len)
                if getattr(record, "cache_snapshot_prefix_len", None) is not None
                else None
            ),
            mtp_history_snapshot_prefix_len=(
                int(record.mtp_history_snapshot_prefix_len)
                if getattr(record, "mtp_history_snapshot_prefix_len", None)
                is not None
                else None
            ),
            snapshot_epoch=int(metadata.get("snapshot_epoch") or len(record.token_ids)),
            mtp_snapshot_epoch=(
                int(metadata["mtp_snapshot_epoch"])
                if metadata.get("mtp_snapshot_epoch") is not None
                else (
                    int(metadata.get("snapshot_epoch") or len(record.token_ids))
                    if record.mtp_history_snapshot is not None
                    else None
                )
            ),
        )
        setattr(entry, "cache_source", "ssd")
        setattr(entry, "ssd_cache_hit", True)
        setattr(entry, "ssd_cached_tokens", matched)
        setattr(entry, "ssd_restore_s", float(getattr(record, "restore_s", 0.0) or 0.0))
        # Decoded for this lookup alone and never put in the bank: its restore
        # takes the arrays rather than copying them (restore_entry_prefix_cache).
        setattr(entry, "decoded_for_request", True)
        setattr(entry, "_cold_entry_id", str(getattr(record, "entry_id", "") or ""))
        self._beginnings_saved.update(entry._pinned_prefix_digests.values())
        setattr(
            entry,
            "_cold_hit_deferred",
            bool(getattr(record, "hit_accounting_deferred", False)),
        )
        setattr(
            entry,
            "_cold_exact_point_taken",
            bool(getattr(record, "exact_point_taken", False)),
        )
        setattr(entry, "_cold_lookup_len", len(tokens))
        setattr(entry, "_cold_require_suffix_token", bool(require_suffix_token))
        return entry, matched

    def _record_oversized_skip(
        self, session_id: str | None, tokens: tuple[int, ...] | list[int], nbytes: int
    ) -> None:
        record = {
            "session_id": session_id,
            "prefix_len": len(tokens),
            "token_hash": token_prefix_hash(tokens),
            "nbytes": int(nbytes),
            "budget": int(self.per_session_max_bytes),
            "at_s": time.time(),
        }
        self._oversized_skips[session_id] = record
        self.last_oversized_skip = dict(record)

    def _oversized_skip_covering(
        self, session_id: str | None, token_ids: list[int] | tuple[int, ...]
    ) -> dict[str, Any] | None:
        record = self._oversized_skips.get(session_id)
        if record is None:
            return None
        n = int(record["prefix_len"])
        tokens = as_token_tuple(token_ids)
        if len(tokens) < n or token_prefix_hash(tokens[:n]) != record["token_hash"]:
            return None
        return record

    def _explain_cold_miss(
        self,
        cold_miss: str,
        *,
        ram_reason: str | None,
        session_id: str | None,
        token_ids: list[int] | tuple[int, ...],
    ) -> str:
        """Say what a plain SSD miss meant, instead of naming the last tier.

        The cold tier reports ``ssd_prefix_miss`` whenever it holds nothing
        reusable, which is the normal answer for a new conversation or for a
        prompt that shares less than the reuse minimum with what is stored. The
        reason this lookup reports is, in order: ``evicted`` when this
        conversation's own earlier turn left RAM and is not on the SSD,
        ``new_session`` when the bank held nothing, and
        ``prefix_divergence_at_token`` when it held other conversations but no
        shared prefix long enough to reuse. A real SSD failure
        (``ssd_restore_error:*`` and the like) is passed through unchanged, and
        so is ``ssd_prefix_miss`` when the RAM lane refused a prefix for some
        other reason (that refusal is in ``last_ram_miss_reason``).
        """
        if cold_miss != "ssd_prefix_miss":
            return cold_miss
        if self._own_turn_evicted(session_id, token_ids):
            return CacheMissReason.EVICTED.value
        if ram_reason == CacheMissReason.NEW_SESSION.value:
            return ram_reason
        if ram_reason == CacheMissReason.PREFIX_DIVERGENCE_AT_TOKEN.value or str(
            ram_reason or ""
        ).startswith("below_block_min_match"):
            return CacheMissReason.PREFIX_DIVERGENCE_AT_TOKEN.value
        return cold_miss

    def _own_turn_evicted(
        self, session_id: str | None, token_ids: list[int] | tuple[int, ...]
    ) -> bool:
        """True when the eviction log holds this conversation's earlier turn
        (a prefix of the prompt) as evicted from RAM."""
        if not session_id:
            return False
        tokens = tuple(int(token) for token in token_ids)
        for record in reversed(self.eviction_log):
            if (
                record.get("reason") != CacheMissReason.EVICTED.value
                or record.get("session_id") != session_id
            ):
                continue
            n = int(record.get("prefix_len") or 0)
            if 0 < n <= len(tokens) and token_prefix_hash(tokens[:n]) == record.get(
                "token_hash"
            ):
                return True
        return False

    def _note_oversized_miss(
        self, session_id: str | None, token_ids: list[int] | tuple[int, ...]
    ) -> bool:
        """A miss on a conversation whose snapshot was refused for size is
        reported as that refusal, not as the cold tier's prefix miss."""
        record = self._oversized_skip_covering(session_id, token_ids)
        if record is None:
            return False
        self.last_miss_reason = CacheMissReason.OVERSIZED_SNAPSHOT_SKIPPED.value
        if self.last_prefix_diagnostic is not None:
            self.last_prefix_diagnostic["miss_reason"] = self.last_miss_reason
            self.last_prefix_diagnostic["oversized_skip"] = dict(record)
        return True

    def restore(
        self,
        runtime: MTPLXRuntime,
        token_ids: list[int] | tuple[int, ...],
        *,
        mode: str = "clone",
        session_id: str | None = None,
        hidden_variant: str | None = None,
        template_hash: str | None = None,
        mtp_history_policy: str | None = None,
        draft_head_identity: str | None = None,
        policy_fingerprint: str | None = None,
        trunk_fingerprint: str | None = None,
        bank_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        cache_factory: Callable[[], list[Any]] | None = None,
        mtp_cache_factory: Callable[[], list[Any]] | None = None,
        require_mtp_history: bool | None = None,
        require_block_draft_ring: bool = False,
        prefer_longer_ssd: bool = True,
        allow_cold_fallback: bool = True,
        excluded_entry_ids: set[str] | frozenset[str] | None = None,
        excluded_exact_prefix_lens: set[int] | frozenset[int] | None = None,
        rejected_entry_ids_out: set[str] | None = None,
    ) -> SessionBankRestore | None:
        (
            eff_schema_ver,
            eff_profile_digest,
            eff_kv_layout,
            eff_compute_mode,
            eff_policy_fp,
            strict_v3,
        ) = self._resolve_v3_identity(
            policy_fingerprint=policy_fingerprint,
            bank_schema_version=bank_schema_version,
            execution_profile_digest=execution_profile_digest,
            kv_layout=kv_layout,
            compute_mode=compute_mode,
            for_write=False,
        )
        policy_fingerprint = eff_policy_fp
        mode = str(mode).replace("-", "_")
        if mode == "reference_lease":
            mode = "reference"
        if mode not in {"clone", "reference"}:
            raise ValueError("mode must be 'clone', 'reference', or 'reference_lease'")
        self.last_miss_reason = None
        self._remember_runtime_validator(runtime)
        self._purge_expired()
        self._touch_session(session_id)
        if isinstance(self.last_prefix_diagnostic, dict):
            # A refusal is this lookup's to report, never an earlier one's.
            self.last_prefix_diagnostic.pop("ram_refused_prefix_len", None)
            self.last_prefix_diagnostic.pop("ram_refused_session_id", None)
        refused: SessionBankEntry | None = None

        def cold_fallback() -> SessionBankRestore | None:
            if not allow_cold_fallback:
                return None
            # Past the lookup, a fallback is the RAM lane refusing the longest
            # prefix it holds. The refusal stays on the record whatever the
            # cold tier serves next (prefill_plan.reread_facts reads it): the
            # cold restore also releases a refused lease of the session, and
            # without this the turn read as if nothing longer had been saved.
            ram_refusal = (
                None
                if refused is None
                else {
                    "ram_miss_reason": self.last_miss_reason,
                    "ram_refused_prefix_len": int(refused.prefix_len),
                    "ram_refused_session_id": refused.session_id,
                }
            )
            return self._restore_cold(
                runtime,
                token_ids,
                session_id=session_id,
                hidden_variant=hidden_variant,
                template_hash=template_hash,
                mtp_history_policy=mtp_history_policy,
                draft_head_identity=draft_head_identity,
                policy_fingerprint=policy_fingerprint,
                trunk_fingerprint=trunk_fingerprint,
                bank_schema_version=eff_schema_ver,
                execution_profile_digest=eff_profile_digest,
                kv_layout=eff_kv_layout,
                compute_mode=eff_compute_mode,
                strict_v3=strict_v3,
                ram_refusal=ram_refusal,
                cache_factory=cache_factory,
                mtp_cache_factory=mtp_cache_factory,
                require_mtp_history=require_mtp_history,
                require_block_draft_ring=require_block_draft_ring,
                excluded_entry_ids=excluded_entry_ids,
                excluded_exact_prefix_lens=excluded_exact_prefix_lens,
                rejected_entry_ids_out=rejected_entry_ids_out,
            )

        tokens = as_token_tuple(token_ids)
        lookup_len = len(tokens)
        candidates = self.iter_prefixes(tokens)
        if not candidates:
            self.last_miss_reason = (
                CacheMissReason.PREFIX_DIVERGENCE_AT_TOKEN.value
                if self._entries
                else CacheMissReason.NEW_SESSION.value
            )
            if self.last_prefix_diagnostic is not None:
                self.last_prefix_diagnostic["miss_reason"] = self.last_miss_reason
            return cold_fallback()

        first_refused: SessionBankEntry | None = None
        first_refusal_reason: str | None = None
        skipped_count = 0

        def _note_refusal(candidate: SessionBankEntry, reason: str) -> None:
            nonlocal first_refused, first_refusal_reason, skipped_count
            skipped_count += 1
            if first_refused is None:
                first_refused = candidate
                first_refusal_reason = reason

        # Filtered longest-first prefix walk (C2): never stop at the first
        # unfiltered longest prefix when a shorter compatible RAM entry matches
        # scope, policy/trunk fingerprint, image safety, and GDN lease state.
        for entry in candidates:
            if entry.model_path != str(runtime.model_path):
                _note_refusal(entry, CacheMissReason.MODEL_MISMATCH.value)
                continue
            if hidden_variant is not None and entry.hidden_variant != hidden_variant:
                _note_refusal(entry, CacheMissReason.POLICY_MISMATCH.value)
                continue
            if template_hash is not None and entry.template_hash != template_hash:
                _note_refusal(entry, CacheMissReason.TEMPLATE_MISMATCH.value)
                continue
            header_miss = self._check_entry_v3_header(
                entry,
                expected_schema_version=eff_schema_ver,
                execution_profile_digest=eff_profile_digest,
                kv_layout=eff_kv_layout,
                compute_mode=eff_compute_mode,
                count_mismatch=False,
            )
            if header_miss is not None:
                _note_refusal(entry, header_miss)
                continue
            trunk_ok, mtp_ok = _evaluate_fingerprint_match(
                entry,
                policy_fingerprint=policy_fingerprint,
                trunk_fingerprint=trunk_fingerprint,
                mtp_history_policy=mtp_history_policy,
                draft_head_identity=draft_head_identity,
            )
            if not trunk_ok:
                _note_refusal(entry, CacheMissReason.POLICY_MISMATCH.value)
                continue
            if entry.prefix_len < lookup_len and not _restorable_boundary(
                tokens, entry.prefix_len
            ):
                # Never restore an exact prefix that ends strictly inside an
                # image span of the incoming keyed prompt.
                _note_refusal(entry, CacheMissReason.NO_SNAPSHOT_COVERAGE.value)
                continue
            committed_required = _committed_mtp_history_required(
                mtp_history_policy, require_mtp_history
            )
            if mtp_ok:
                if (
                    entry.mtp_snapshot_epoch is not None
                    and int(entry.mtp_snapshot_epoch) != int(entry.snapshot_epoch)
                ):
                    _note_refusal(entry, CacheMissReason.SNAPSHOT_DESYNC.value)
                    continue
                if _live_entry_missing_mtp_state(entry):
                    _note_refusal(entry, CacheMissReason.NO_SNAPSHOT_COVERAGE.value)
                    continue
                if committed_required and not _entry_has_committed_mtp_history(entry):
                    _note_refusal(entry, CacheMissReason.NO_SNAPSHOT_COVERAGE.value)
                    continue
            elif require_mtp_history is True:
                _note_refusal(entry, CacheMissReason.NO_SNAPSHOT_COVERAGE.value)
                continue
            if lookup_len <= entry.prefix_len and entry.extension_only:
                # A returned lease (return_lease) has no logits for its last
                # position: it serves prompts that extend it, never its own.
                _note_refusal(entry, CacheMissReason.NO_SNAPSHOT_COVERAGE.value)
                continue
            if (
                require_block_draft_ring
                and lookup_len <= entry.prefix_len
                and (
                    getattr(entry, "logits", None) is None
                    or not _entry_has_block_draft_ring(entry, tokens, runtime=runtime)
                )
            ):
                # Equal-length block-draft resume needs both seed logits and a
                # saved context ring; refuse before taking the owner's lease so
                # near-prefix fallback can restore an earlier checkpoint.
                _note_refusal(entry, CacheMissReason.NO_SNAPSHOT_COVERAGE.value)
                continue
            if not _session_snapshot_matches_prefix(
                runtime, entry.cache_snapshot, entry.prefix_len
            ):
                _note_refusal(entry, CacheMissReason.SNAPSHOT_DESYNC.value)
                continue
            # Compare usable RAM vs complete SSD prefix BEFORE consuming this
            # RAM lease: if SSD holds a strictly longer complete prefix, route
            # through validated full SSD restore first and fall back to this
            # untouched RAM entry if SSD decode or validation fails.
            if (
                prefer_longer_ssd
                and self.cold_tier is not None
                and entry.prefix_len < lookup_len
                and callable(getattr(self.cold_tier, "best_exact_prefix_metadata", None))
            ):
                ssd_meta = self.cold_exact_prefix_metadata(
                    tokens,
                    model_path=str(runtime.model_path),
                    mtp_enabled=bool(runtime.mtp_enabled),
                    hidden_variant=hidden_variant,
                    template_hash=template_hash,
                    mtp_history_policy=mtp_history_policy,
                    draft_head_identity=draft_head_identity,
                    policy_fingerprint=policy_fingerprint,
                    trunk_fingerprint=trunk_fingerprint,
                    bank_schema_version=eff_schema_ver if strict_v3 else None,
                    execution_profile_digest=eff_profile_digest,
                    kv_layout=eff_kv_layout,
                    compute_mode=eff_compute_mode,
                    require_mtp_history=require_mtp_history,
                    require_block_draft_ring=require_block_draft_ring,
                    has_runtime_block_draft_ring=_runtime_has_block_draft_ring(
                        runtime, tokens
                    ),
                    min_prefix_len=entry.prefix_len + 1,
                )
                if ssd_meta is not None and int(ssd_meta["prefix_len"]) > int(
                    entry.prefix_len
                ):
                    cold_win = self._restore_cold(
                        runtime,
                        tokens,
                        session_id=session_id,
                        hidden_variant=hidden_variant,
                        template_hash=template_hash,
                        mtp_history_policy=mtp_history_policy,
                        draft_head_identity=draft_head_identity,
                        policy_fingerprint=policy_fingerprint,
                        trunk_fingerprint=trunk_fingerprint,
                        bank_schema_version=eff_schema_ver,
                        execution_profile_digest=eff_profile_digest,
                        kv_layout=eff_kv_layout,
                        compute_mode=eff_compute_mode,
                        strict_v3=strict_v3,
                        cache_factory=cache_factory,
                        mtp_cache_factory=mtp_cache_factory,
                        require_mtp_history=require_mtp_history,
                        require_block_draft_ring=require_block_draft_ring,
                        min_prefix_len=entry.prefix_len + 1,
                        entry_id=str(ssd_meta.get("entry_id") or "") or None,
                        excluded_entry_ids=excluded_entry_ids,
                        excluded_exact_prefix_lens=excluded_exact_prefix_lens,
                        rejected_entry_ids_out=rejected_entry_ids_out,
                    )
                    if cold_win is not None:
                        return cold_win
                    # SSD candidate failed validation/decode: clear miss note
                    # and continue seamlessly with the untouched RAM entry.
                    self.last_miss_reason = None
            actual_restore_mode = "clone"
            rewind_anchor: Any = False
            # A lease is taken in place only by its own conversation when no
            # borrower holds the donor or its underlying cache; any other
            # request (or a request arriving while held) is served a COW copy.
            take_lease = (
                mode == "reference"
                and entry.cache_ref is not None
                and (not entry.live_ref_only or _lease_owned_by(entry, session_id))
                and (entry.session_id == session_id or entry.session_id not in self.read_along_parents)
                and not self._is_donor_held(entry.token_ids)
                and not self._cache_ref_is_donor_held(entry.cache_ref)
            )
            lease_views = None
            if take_lease:
                cache = entry.cache_ref
                target = entry.prefix_len
                # Validate everything before the lease is taken so a failed
                # candidate leaves its live state intact and allows trying the
                # next shorter compatible prefix.
                rewind_anchor = (
                    _lease_rewind_anchor(entry) if entry.live_ref_only else False
                )
                anchor = rewind_anchor[1] if rewind_anchor else None
                mtp_ref = entry.mtp_history_cache_ref if mtp_ok else None
                if (
                    rewind_anchor is None
                    or (
                        rewind_anchor is not False
                        and (
                            not _snapshot_structurally_valid(rewind_anchor[1], cache)
                            or not _session_snapshot_matches_prefix(
                                runtime, rewind_anchor[1], target
                            )
                        )
                    )
                    or not _cache_ref_trimmable_to(cache, target, anchor)
                    or (
                        mtp_ref is not None
                        and not _cache_ref_trimmable_to(mtp_ref, _lease_mtp_rows(entry))
                    )
                ):
                    _note_refusal(entry, CacheMissReason.NO_SNAPSHOT_COVERAGE.value)
                    continue
                entry.cache_ref = None
                self._release_shared_leases(cache, keep=entry)
                trimmed = _trim_cache_ref_to_tokens(cache, target, anchor)
                if not trimmed:
                    raise RuntimeError(
                        "session bank lease trim failed after validation "
                        f"(prefix_len={entry.prefix_len}, target={target})"
                    )
                if rewind_anchor is not False:
                    # The lease ran past its entry (an answer decoded into it
                    # and was never committed): restore recurrent GDN layers to
                    # the anchor recorded at the entry's own length.
                    restore_cache(cache, rewind_anchor[1])
                actual_restore_mode = "reference_lease"
            elif entry.live_ref_only:
                # A copy of the lease at the entry's own state, as a snapshot
                # would have served it; the lease stays with its conversation.
                lease_views = _lease_view_snapshot(entry, tokens=entry.prefix_len)
                if lease_views is None:
                    _note_refusal(entry, CacheMissReason.NO_SNAPSHOT_COVERAGE.value)
                    continue
                cache = (
                    cache_factory() if cache_factory is not None else runtime.make_cache()
                )
                restore_cache(
                    cache,
                    lease_views[0],
                    restore_meta_state=cache_factory is None,
                    clone_states=False,
                )
                if not _trim_cache_ref_to_tokens(cache, entry.prefix_len):
                    _note_refusal(entry, CacheMissReason.NO_SNAPSHOT_COVERAGE.value)
                    continue
                _keep_shared_rows(cache)
                if not _restored_cache_reaches_prefix(cache, entry.prefix_len):
                    _note_refusal(entry, CacheMissReason.SNAPSHOT_DESYNC.value)
                    continue
            else:
                cache = (
                    cache_factory() if cache_factory is not None else runtime.make_cache()
                )
                try:
                    restore_cache(
                        cache,
                        entry.cache_snapshot,
                        restore_meta_state=cache_factory is None,
                        clone_states=not entry.lazy_kv,
                    )
                except (ValueError, TypeError, RuntimeError):
                    _note_refusal(entry, CacheMissReason.SNAPSHOT_DESYNC.value)
                    continue
                if not _restored_cache_reaches_prefix(
                    cache, entry.prefix_len, snapshot=entry.cache_snapshot
                ):
                    _note_refusal(entry, CacheMissReason.SNAPSHOT_DESYNC.value)
                    continue
            entry_aux = getattr(entry, "boundary_aux_state", None)
            if isinstance(entry_aux, dict):
                aux_at_end = entry_aux.get(int(entry.prefix_len))
                if aux_at_end:
                    restore_boundary_aux_state(cache, aux_at_end)

            mtp_history_cache = None
            mtp_state_reset = not mtp_ok
            if not mtp_ok:
                # C3 split fingerprint: trunk KV + GDN state match exactly;
                # drop only incompatible MTP state so the caller re-seeds MTP
                # without re-prefilling the trunk.
                if take_lease and entry.mtp_history_cache_ref is not None:
                    entry.mtp_history_cache_ref = None
                restored_mtp_snapshot = None
            else:
                if take_lease and entry.mtp_history_cache_ref is not None:
                    mtp_history_cache = entry.mtp_history_cache_ref
                    entry.mtp_history_cache_ref = None
                    if not _trim_cache_ref_to_tokens(
                        mtp_history_cache, _lease_mtp_rows(entry)
                    ):
                        _note_refusal(entry, CacheMissReason.NO_SNAPSHOT_COVERAGE.value)
                        continue
                elif lease_views is not None and lease_views[1] is not None:
                    mtp_history_cache = (
                        mtp_cache_factory()
                        if mtp_cache_factory is not None
                        else runtime.make_mtp_cache()
                    )
                    restore_cache(mtp_history_cache, lease_views[1], clone_states=False)
                    if not _trim_cache_ref_by_tokens(
                        mtp_history_cache, _mtp_lease_advance(entry)
                    ):
                        _note_refusal(entry, CacheMissReason.NO_SNAPSHOT_COVERAGE.value)
                        continue
                    _keep_shared_rows(mtp_history_cache)
                elif entry.mtp_history_snapshot is not None:
                    mtp_history_cache = (
                        mtp_cache_factory()
                        if mtp_cache_factory is not None
                        else runtime.make_mtp_cache()
                    )
                    restore_cache(mtp_history_cache, entry.mtp_history_snapshot)
                elif entry.live_ref_only and entry.mtp_snapshot_epoch is not None:
                    _note_refusal(entry, CacheMissReason.NO_SNAPSHOT_COVERAGE.value)
                    continue
                restored_mtp_snapshot = _clone_tree(entry.mtp_history_snapshot)

            self._record_entry_hit(entry, source="ram")
            if not getattr(self._maintenance, "depth", 0):
                entry.last_access_s = time.time()
            self.last_restore_source = "ram"
            self.last_ssd_restore_s = 0.0
            self.last_miss_reason = None
            diag: dict[str, Any] = {
                "prompt_len": lookup_len,
                "session_id": entry.session_id,
                "stored_prefix_len": entry.prefix_len,
                "common_prefix_tokens": entry.prefix_len,
                "nearest_boundary_tokens": entry.prefix_len,
                "new_prefill_tokens": max(0, lookup_len - entry.prefix_len),
                "miss_reason": None,
                "restore_kind": "exact_prefix",
            }
            if skipped_count > 0:
                diag["skipped_ram_candidates"] = int(skipped_count)
            if mtp_state_reset:
                diag["mtp_state_reset"] = True
            self.last_prefix_diagnostic = diag
            return SessionBankRestore(
                entry=entry,
                cache=cache,
                logits=_clone_tree(entry.logits),
                hidden=_clone_tree(entry.hidden),
                restored_nbytes=int(
                    entry.nbytes
                    or entry.lease_pinned_nbytes
                    + entry.lease_aux_nbytes
                    or entry.oversized_nbytes
                ),
                restore_mode=actual_restore_mode,
                mtp_history_snapshot=restored_mtp_snapshot,
                mtp_history_cache=mtp_history_cache,
                cache_source="ram",
                extra_state=_clone_tree(entry.extra_state),
                mtp_state_reset=mtp_state_reset,
            )

        refused = first_refused
        self.last_miss_reason = first_refusal_reason
        if first_refusal_reason == CacheMissReason.SCHEMA_VERSION_MISMATCH.value:
            self.schema_mismatch_rereads += 1
        elif first_refusal_reason == CacheMissReason.PROFILE_DIGEST_MISMATCH.value:
            self.profile_digest_mismatch_rereads += 1
        return cold_fallback()

    def restore_entry_prefix_cache(
        self,
        runtime: MTPLXRuntime,
        entry: SessionBankEntry,
        prefix_len: int,
        *,
        mode: str = "clone",
        cache_factory: Callable[[], list[Any]] | None = None,
        mtp_cache_factory: Callable[[], list[Any]] | None = None,
        served_out: dict[str, Any] | None = None,
        session_id: str | None = None,
        restore_mtp: bool = True,
        commit_hit: bool = True,
    ) -> tuple[list[Any], list[Any] | None, str] | None:
        """Restore a cached entry to an earlier safe prefix boundary.

        Exact ``restore()`` only works when the stored token prefix is a
        literal prefix of the next prompt. Real agent transcripts often diverge
        at the assistant-generation marker while sharing almost the entire long
        user/workspace prefix. This helper lets the generation layer restore a
        block-aligned boundary from the same entry and prefill only the suffix.
        """

        mode = str(mode).replace("-", "_")
        if mode == "reference_lease":
            mode = "reference"
        if mode not in {"clone", "reference"}:
            raise ValueError("mode must be 'clone', 'reference', or 'reference_lease'")
        self._remember_runtime_validator(runtime)
        matched = int(prefix_len)
        if matched < 1 or matched > int(entry.prefix_len):
            return None
        if _live_entry_missing_mtp_state(entry):
            self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
            return None

        # kvcache-v2 boundary-true restore: on hybrid models a sub-prefix
        # restore must land on a token where the recurrent state is *known*,
        # not merely where the KV can trim. Restoring KV to `matched` while
        # recurrent state stays at the stored end silently degrades answers
        # (Desktop QA, pre-v2). The attention KV can be trimmed exactly for
        # any gap; the GDN/conv state cannot be trimmed at all, so on a
        # recurrent entry EVERY partial restore -- including the 1-8 token
        # "tokenizer drift" seams a re-rendered agent turn produces -- must
        # land on a stored recurrent boundary <= matched, with the caller
        # re-prefilling (boundary, prompt_end]. Until 2026-09-08 gaps up to
        # the near-prefix limit kept the KV-only tolerance on hybrid entries
        # too, which decoded the whole turn on GDN state that had consumed up
        # to eight tokens the new prompt does not contain plus one token
        # twice (three audits reproduced it; the tolerance only ever held on
        # attention-only models, where the trim IS the boundary).
        restore_point = matched
        boundary_snapshot: CacheSnapshot | None = None
        boundary_hidden: Any | None = None
        # A complete full-decoded recurrent snapshot (e.g. a complete SSD entry
        # restored via decode_payload where cache_snapshot_prefix_len is None)
        # already carries the exact final recurrent state at entry.prefix_len
        # and does not need to rewind to an older interior checkpoint. Keep
        # live_ref_only RAM leases on the boundary/COW path so cross-session
        # clones (including batch cohort hooks) always validate their anchor.
        is_complete_full_recurrent = (
            bool(entry.has_recurrent)
            and not entry.live_ref_only
            and matched == int(entry.prefix_len)
            and getattr(entry, "cache_snapshot_prefix_len", None) is None
        )
        needs_boundary = bool(entry.has_recurrent) and not is_complete_full_recurrent
        if needs_boundary:
            boundary = entry.recurrent_boundary_at_or_below(matched)
            if boundary is None:
                if os.environ.get("MTPLX_DEBUG_PREFIX_DIVERGENCE"):
                    positions = [
                        int(record[0])
                        for record in (entry.gdn_boundaries or [])
                    ]
                    print(
                        f"[mtplx] boundary-miss: entry_len={entry.prefix_len} "
                        f"matched={matched} boundary_positions={positions}",
                        file=sys.stderr,
                        flush=True,
                    )
                if _boundary_true_restore_enabled():
                    self.last_miss_reason = (
                        CacheMissReason.NO_SNAPSHOT_COVERAGE.value
                    )
                    return None
                # Legacy escape hatch (env off-switch): pre-v2 behavior.
            else:
                restore_point, boundary_snapshot, boundary_hidden = boundary
                if restore_point < 1 or not _snapshot_structurally_valid(
                    boundary_snapshot
                ):
                    self.last_miss_reason = (
                        CacheMissReason.NO_SNAPSHOT_COVERAGE.value
                    )
                    return None

        # A cold block-prefix candidate can represent the long entry's token
        # identity while only hydrating KV blocks through the safe restore
        # point.  Never ask restore_cache to trim bytes that were purposely
        # not read from SSD; a malformed partial record fails closed.
        cache_snapshot_prefix_len = int(
            getattr(entry, "cache_snapshot_prefix_len", None)
            or entry.prefix_len
        )
        required_cache_prefix_len = (
            restore_point
            if (boundary_snapshot is not None or is_complete_full_recurrent)
            else restore_point - 1
        )
        check_boundary = getattr(runtime, "can_restore_session_boundary", None)
        if (
            matched < entry.prefix_len
            and callable(check_boundary)
            and not check_boundary(entry, boundary_snapshot)
        ):
            self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
            return None
        snapshot_to_check = (
            entry.cache_snapshot if is_complete_full_recurrent else boundary_snapshot
        )
        if not _session_snapshot_matches_prefix(runtime, snapshot_to_check, restore_point):
            self.last_miss_reason = CacheMissReason.SNAPSHOT_DESYNC.value
            return None
        if cache_snapshot_prefix_len < required_cache_prefix_len:
            self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
            return None
        if cache_snapshot_prefix_len != required_cache_prefix_len and (
            required_cache_prefix_len < int(getattr(entry, "restore_floor_tokens", 0) or 0)
        ):
            # The trim cannot reach the restore point (``restore_plan``
            # prices this candidate cold for the same reason): refuse before
            # the restore copies the snapshot or takes the entry's lease.
            self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
            return None
        mtp_trim_opt = _mtp_trim_tokens_for_entry(entry, restore_point) if restore_mtp else 0
        has_mtp_state = restore_mtp and (
            entry.mtp_history_snapshot is not None
            or entry.mtp_history_cache_ref is not None
        )
        if _live_entry_missing_mtp_state(entry):
            self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
            return None
        if has_mtp_state and mtp_trim_opt is None:
            self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
            return None

        actual_restore_mode = "clone"
        mtp_history_trim_tokens = 0 if mtp_trim_opt is None else int(mtp_trim_opt)
        # Passive-probe maintenance splits: CPU-side perf_counter spans only,
        # written into the caller-owned served_out dict (request-local, same
        # non-shared contract as put's timing_out). No evaluation points are
        # added or moved — the lazy graph is observed, never perturbed.
        _mnt: dict[str, Any] | None = None
        if served_out is not None:
            _mnt = {}
            served_out["maintenance"] = _mnt
        mtp_rewind = 0
        # A lease is taken in place only by its own conversation when no
        # borrower holds the donor or its underlying cache; any other request
        # (or a request arriving while held) is served a COW copy. A live
        # cache beside a snapshot also goes to a request of another name that
        # goes on from the chat, not to a helper that shares its beginning.
        take_lease = (
            mode == "reference"
            and entry.cache_ref is not None
            and (
                _lease_owned_by(entry, session_id)
                or (not entry.live_ref_only and 2 * restore_point >= int(entry.prefix_len))
            )
            and (entry.session_id == session_id or entry.session_id not in self.read_along_parents)
            and not self._is_donor_held(entry.token_ids)
            and not self._cache_ref_is_donor_held(entry.cache_ref)
        )
        lease_views = None
        if take_lease:
            cache = entry.cache_ref
            advance = _lease_advance(entry) if entry.live_ref_only else 0
            mtp_ref = entry.mtp_history_cache_ref if restore_mtp else None
            mtp_rewind = (
                (_mtp_lease_advance(entry) if entry.live_ref_only else 0)
                if restore_mtp
                else 0
            )
            # Validate before the lease is taken (see restore()). A lease that
            # ran past its entry is only served through a recurrent boundary:
            # the attention layers trim, the recurrent ones cannot. Also validate
            # paired boundary snapshot layer counts / non-empty recurrent states
            # against the destination cache BEFORE clearing cache_ref or mutating KV.
            if (
                advance is None
                or (advance and boundary_snapshot is None)
                or (
                    boundary_snapshot is not None
                    and not _snapshot_structurally_valid(boundary_snapshot, cache)
                )
                or not cache
                or (
                    mtp_ref is not None
                    and not _cache_ref_trimmable_by(
                        mtp_ref, mtp_rewind + mtp_history_trim_tokens
                    )
                )
            ):
                self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
                return None
            lease_trims = _cache_trim_plan(cache, required_cache_prefix_len, boundary_snapshot)
            if lease_trims is None:
                self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
                return None
        elif entry.live_ref_only:
            # A copy of the lease's prefix; the lease stays with its owner.
            if boundary_snapshot is None or not _snapshot_structurally_valid(
                boundary_snapshot, entry.cache_ref
            ):
                self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
                return None
            lease_views = _lease_view_snapshot(entry, include_mtp=restore_mtp, tokens=restore_point)
            if lease_views is None:
                self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
                return None
            mtp_rewind = _mtp_lease_advance(entry) if restore_mtp else 0
            _factory_started = time.perf_counter()
            cache = cache_factory() if cache_factory is not None else runtime.make_cache()
            if not _snapshot_structurally_valid(boundary_snapshot, cache):
                self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
                return None
            _install_started = time.perf_counter()
            try:
                restore_cache(
                    cache,
                    lease_views[0],
                    restore_meta_state=cache_factory is None,
                    clone_states=False,
                )
            except (ValueError, TypeError, RuntimeError):
                self.last_miss_reason = CacheMissReason.SNAPSHOT_DESYNC.value
                return None
            _trim_started = time.perf_counter()
            if not _trim_cache_ref_to_tokens(cache, restore_point, boundary_snapshot):
                self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
                return None
            _keep_shared_rows(cache)
            if _mnt is not None:
                _mnt["factory_s"] = _install_started - _factory_started
                _mnt["install_s"] = _trim_started - _install_started
                _mnt["trim_s"] = time.perf_counter() - _trim_started
        else:
            _factory_started = time.perf_counter()
            cache = cache_factory() if cache_factory is not None else runtime.make_cache()
            if boundary_snapshot is not None and not _snapshot_structurally_valid(
                boundary_snapshot, cache
            ):
                self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
                return None
            _install_started = time.perf_counter()
            # A candidate the SSD tier decoded for this request alone hands its
            # arrays to the request's cache: nothing else holds them, so a copy
            # would only sit beside them until the entry went (window n4l2,
            # 2026-11-12: a 247,546-token follow-up restored from SSD held the
            # decoded 8.66 GB and a copy of it, and stopped past the engine's
            # limit). The entry lets go of them here, so the cache's first
            # write may take the buffers in place.
            private = _decoded_for_one_request(entry) and (
                self._entries.get(entry.token_ids) is not entry
            )
            try:
                restore_cache(
                    cache,
                    entry.cache_snapshot,
                    restore_meta_state=cache_factory is None,
                    clone_states=not (entry.lazy_kv or private),
                    paired_boundary_snapshot=boundary_snapshot,
                )
            except (ValueError, TypeError, RuntimeError):
                self.last_miss_reason = CacheMissReason.SNAPSHOT_DESYNC.value
                return None
            _trim_started = time.perf_counter()
            if not _trim_cache_ref_to_tokens(
                cache, required_cache_prefix_len, boundary_snapshot,
                # A partial SSD decode already supplied exactly the requested KV.
                pretrimmed=cache_snapshot_prefix_len == required_cache_prefix_len,
            ):
                self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
                return None
            if private:
                entry.cache_snapshot = None
            elif entry.lazy_kv:
                _keep_shared_rows(cache)
            if _mnt is not None:
                _mnt["factory_s"] = _install_started - _factory_started
                _mnt["install_s"] = _trim_started - _install_started
                _mnt["trim_s"] = time.perf_counter() - _trim_started
        # A lease can have snapshot-only draft history. Resolve it before
        # releasing shared trunk references so a short draft leaves them intact.
        mtp_history_cache = None
        if restore_mtp:
            if take_lease and entry.mtp_history_cache_ref is not None:
                mtp_history_cache = entry.mtp_history_cache_ref
                # A lease's draft history first goes back to where it stood when
                # the lease was taken, then by the prompt-prefix gap as before.
                if not _trim_cache_ref_by_tokens(
                    mtp_history_cache,
                    mtp_rewind + mtp_history_trim_tokens,
                ):
                    self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
                    return None
            elif lease_views is not None and lease_views[1] is not None:
                mtp_history_cache = (
                    mtp_cache_factory()
                    if mtp_cache_factory is not None
                    else runtime.make_mtp_cache()
                )
                try:
                    restore_cache(mtp_history_cache, lease_views[1], clone_states=False)
                except (ValueError, TypeError, RuntimeError):
                    self.last_miss_reason = CacheMissReason.SNAPSHOT_DESYNC.value
                    return None
                if not _trim_cache_ref_by_tokens(
                    mtp_history_cache,
                    mtp_rewind + mtp_history_trim_tokens,
                ):
                    self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
                    return None
                _keep_shared_rows(mtp_history_cache)
            elif entry.mtp_history_snapshot is not None:
                _mtp_started = time.perf_counter()
                mtp_history_cache = (
                    mtp_cache_factory()
                    if mtp_cache_factory is not None
                    else runtime.make_mtp_cache()
                )
                private = _decoded_for_one_request(entry) and (
                    self._entries.get(entry.token_ids) is not entry
                )
                try:
                    restore_cache(
                        mtp_history_cache,
                        entry.mtp_history_snapshot,
                        clone_states=not (entry.lazy_kv or private),
                    )
                except (ValueError, TypeError, RuntimeError):
                    self.last_miss_reason = CacheMissReason.SNAPSHOT_DESYNC.value
                    return None
                if not _trim_cache_ref_by_tokens(
                    mtp_history_cache,
                    mtp_history_trim_tokens,
                ):
                    self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
                    return None
                if private:
                    entry.mtp_history_snapshot = None
                elif entry.lazy_kv:
                    _keep_shared_rows(mtp_history_cache)
                if _mnt is not None:
                    _mnt["mtp_install_s"] = time.perf_counter() - _mtp_started
            elif entry.live_ref_only and entry.mtp_snapshot_epoch is not None:
                self.last_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
                return None

        if take_lease:
            entry.cache_ref = None
            entry.mtp_history_cache_ref = None
            self._release_shared_leases(cache, keep=entry)
            _trim_started = time.perf_counter()
            if not all(int(trim(delta)) == delta for trim, delta in lease_trims):
                raise RuntimeError(
                    "session bank lease trim failed after validation "
                    f"(prefix_len={entry.prefix_len}, restore_point={restore_point})"
                )
            if not entry.live_ref_only and 2 * restore_point < int(entry.prefix_len):
                # A compacted chat. The saved one still reads these buffers, so
                # the first write copies them: below half, only what is kept.
                _keep_shared_rows(cache)
                _keep_shared_rows(mtp_history_cache or [])
            if _mnt is not None:
                _mnt["trim_s"] = time.perf_counter() - _trim_started
            actual_restore_mode = "reference_lease"
        if boundary_snapshot is not None:
            # Overwrite recurrent (non-trimmable) states with the interior
            # boundary capture; trimmable entries are None in these snapshots.
            _overwrite_started = time.perf_counter()
            try:
                restore_cache(
                    cache,
                    boundary_snapshot,
                    # Prefix-decoded cold entries intentionally omitted the
                    # full-entry meta state.  Their recurrent metadata must come
                    # from the selected boundary together with its state.  A
                    # custom factory only changes how the target cache is made;
                    # it must not suppress this boundary-specific metadata.
                    restore_meta_state=(
                        getattr(entry, "cache_snapshot_prefix_len", None) is not None
                    ),
                )
            except (ValueError, TypeError, RuntimeError):
                self.last_miss_reason = CacheMissReason.SNAPSHOT_DESYNC.value
                return None
            if _mnt is not None:
                _mnt["recurrent_overwrite_s"] = (
                    time.perf_counter() - _overwrite_started
                )
        if not _restored_cache_reaches_prefix(cache, required_cache_prefix_len):
            self.last_miss_reason = CacheMissReason.SNAPSHOT_DESYNC.value
            return None
        entry_aux = getattr(entry, "boundary_aux_state", None)
        if isinstance(entry_aux, dict):
            aux_at_point = entry_aux.get(int(restore_point))
            if aux_at_point:
                restore_boundary_aux_state(cache, aux_at_point)

        resolved_hidden = (
            boundary_hidden
            if boundary_snapshot is not None
            else (entry.hidden if is_complete_full_recurrent else None)
        )
        is_boundary_used = bool(
            boundary_snapshot is not None or is_complete_full_recurrent
        )
        if commit_hit and (
            bool(getattr(entry, "ssd_cache_hit", False))
            or str(getattr(entry, "cache_source", "ram") or "ram") == "ssd"
        ):
            # Only credit an SSD near-prefix hit when the restored payload
            # satisfies committed draft-history, boundary-hidden, and suffix
            # eligibility gates; otherwise leave hit accounting deferred so
            # rejected candidates never increment bank, tier, or SQLite hits.
            entry_needs_committed = bool(
                restore_mtp
                and _committed_mtp_history_required(entry.mtp_history_policy, None)
            )
            missing_committed_state = entry_needs_committed and (
                mtp_history_cache is None
                or (is_boundary_used and resolved_hidden is None)
            )
            cold_lookup_len = int(getattr(entry, "_cold_lookup_len", 0) or 0)
            cold_needs_suffix = bool(getattr(entry, "_cold_require_suffix_token", False))
            missing_required_suffix = (
                cold_lookup_len > 0
                and int(restore_point) >= cold_lookup_len
                and (
                    cold_needs_suffix
                    or not _has_valid_boundary_logits(entry, int(restore_point))
                )
            )
            if (
                not missing_committed_state
                and not missing_required_suffix
                and not bool(getattr(entry, "_ssd_hit_credited", False))
            ):
                setattr(entry, "_ssd_hit_credited", True)
                self._record_entry_hit(entry, source="ssd")
                self._commit_deferred_cold_hit(entry)
        if served_out is not None:
            served_out["restore_point"] = int(restore_point)
            served_out["boundary_used"] = is_boundary_used
            served_out["cache_offset"] = int(required_cache_prefix_len)
            served_out["mode"] = actual_restore_mode
        return (
            cache,
            mtp_history_cache,
            actual_restore_mode,
            restore_point,
            resolved_hidden,
        )

    def clear(self, *, session_id: str | None = None) -> int:
        # Cleared entries let go of their live caches like evicted ones do
        # (see _evict_entry): /admin/cache/clear and the admission shed's
        # superseded-session clear are both expected to give memory back.
        if (save := self._chat_save) is not None and session_id in (None, save.entry.session_id):
            save.give_up()
        if session_id is None:
            count = len(self._entries)
            for entry in list(self._entries.values()):
                self._sync_entry_hits(entry)
                entry.release_live_refs()
            self._entries.clear()
            self._parting_places = ()
            self._release_unbounded_block_draft_rings_for(release_all_unbounded=True)
            self._session_hits.clear()
            self._oversized_skips.clear()
            self._oversized_warned_sessions.clear()
            self._session_last_active.clear()
            with _shared_len_memo_lock:
                _shared_len_memo.clear()
            return count
        victims = [
            tokens
            for tokens, entry in list(self._entries.items())
            if entry.session_id == session_id
        ]
        removed_ring_keys: list[tuple[int, int]] = []
        for tokens in victims:
            entry = self._entries.pop(tokens, None)
            if entry is not None:
                removed_ring_keys.append((len(entry.token_ids), hash(tuple(entry.token_ids))))
                self._sync_entry_hits(entry)
                entry.release_live_refs()
        self._release_unbounded_block_draft_rings_for(
            token_keys=removed_ring_keys,
            session_ids=(str(session_id),),
        )
        self._session_hits.pop(str(session_id), None)
        self._oversized_skips.pop(session_id, None)
        self._oversized_warned_sessions.discard(session_id)
        self._session_last_active.pop(str(session_id), None)
        return len(victims)

    def archive_cold_tier(self) -> dict[str, Any]:
        if self.cold_tier is None:
            return {"archived": False, "reason": "ssd_cache_disabled"}
        archive = getattr(self.cold_tier, "archive", None)
        if not callable(archive):
            return {"archived": False, "reason": "ssd_cache_archive_unavailable"}
        return archive()

    def flush_cold_tier(self, *, timeout_s: float = 30.0) -> bool:
        if self.cold_tier is None:
            return True
        started = time.monotonic()
        if (save := self._chat_save) is not None:
            save.join(timeout_s)
        flush = getattr(self.cold_tier, "flush", None)
        if not callable(flush):
            return True
        return bool(flush(timeout_s=max(0.1, timeout_s - (time.monotonic() - started))))

    def to_dict(self) -> dict[str, Any]:
        entries = list(self._entries.values())
        for entry in entries:
            self._sync_entry_hits(entry)
        return {
            "max_entries": self.max_entries,
            "max_bytes": self.max_bytes,
            "effective_max_bytes": self.effective_max_bytes(),
            "dynamic_ceiling_bytes": self.last_dynamic_ceiling_bytes,
            "dynamic_ceiling_errors": self.dynamic_ceiling_errors,
            "last_way_out_chats": int(self.last_way_out_chats),
            "last_way_out_unsaved": int(self.last_way_out_unsaved),
            "file_cache_headroom_bytes": int(self.file_cache_headroom_bytes),
            # Engagement receipt for MTPLX_SESSION_BANK_PROTECTED_TERMINAL: a lane
            # that reads flat in an A/B must still be able to prove it ran.
            "protect_newest_extending": bool(self.protect_newest_extending),
            "protected_rejections": int(self.protected_rejections),
            # MTPLX_SESSION_BANK_SHED_BOUNDARIES: boundary_shed_puts > 0 is the
            # proof that entries which used to be refused wholesale are now
            # being admitted with a reduced boundary set.
            "shed_gdn_boundaries_to_fit": bool(self.shed_gdn_boundaries_to_fit),
            "checkpoint_budget_bytes": self.checkpoint_budget_bytes,
            "boundary_shed_puts": int(self.boundary_shed_puts),
            "boundary_shed_records": int(self.boundary_shed_records),
            "bank_schema_version": int(self.bank_schema_version),
            "execution_profile_digest": self.execution_profile_digest,
            "kv_layout": self.kv_layout,
            "compute_mode": self.compute_mode,
            "schema_mismatch_rereads": int(self.schema_mismatch_rereads),
            "profile_digest_mismatch_rereads": int(self.profile_digest_mismatch_rereads),
            "per_session_max_bytes": self.per_session_max_bytes,
            "idle_ttl_s": self.idle_ttl_s,
            "entries": len(entries),
            "total_nbytes": self.total_nbytes,
            "held_nbytes": self.total_nbytes,
            "hits": int(self.ram_hits + self.ssd_hits),
            "cumulative_hits": int(self.ram_hits + self.ssd_hits),
            "ram_hits": int(self.ram_hits),
            "ssd_hits": int(self.ssd_hits),
            "lease_handoffs": int(self.lease_handoffs),
            # #456: leases were invisible here ("entries: 4, total_nbytes: 0"
            # was the only outside sign of a pinned paged KV per turn).
            "lease_entries": self.lease_entries,
            "lease_nbytes": self.lease_nbytes,
            "last_miss_reason": self.last_miss_reason,
            # Why the RAM lane could not serve the last lookup; last_miss_reason
            # may name the cold tier's miss that ran afterwards instead.
            "last_ram_miss_reason": (self.last_prefix_diagnostic or {}).get(
                "ram_miss_reason"
            ),
            "last_oversized_skip": self.last_oversized_skip,
            "last_restore_source": self.last_restore_source,
            "last_ssd_restore_s": self.last_ssd_restore_s,
            "last_prefix_diagnostic": self.last_prefix_diagnostic,
            "active_pin_ttl_s": self.active_pin_ttl_s,
            "anon_active_pin_ttl_s": self.anon_active_pin_ttl_s,
            "active_sessions": sorted(self._active_session_ids()),
            "recent_evictions": list(self.eviction_log)[-8:],
            "cold_tier": (
                self.cold_tier.stats()
                if self.cold_tier is not None and hasattr(self.cold_tier, "stats")
                else {"enabled": False}
            ),
            "prefixes": [
                {
                    "session_id": entry.session_id,
                    "prefix_len": entry.prefix_len,
                    "token_hash": entry.token_hash,
                    "model_path": entry.model_path,
                    "mtp_enabled": entry.mtp_enabled,
                    "hidden_variant": entry.hidden_variant,
                    "template_hash": entry.template_hash,
                    "mtp_history_policy": entry.mtp_history_policy,
                    "draft_head_identity": entry.draft_head_identity,
                    "policy_fingerprint": entry.policy_fingerprint,
                    "trunk_fingerprint": entry.trunk_fingerprint,
                    "bank_schema_version": int(entry.bank_schema_version),
                    "execution_profile_digest": entry.execution_profile_digest,
                    "kv_layout": entry.kv_layout,
                    "compute_mode": entry.compute_mode,
                    "hits": int(entry.hits),
                    "cumulative_hits": int(entry.hits),
                    "nbytes": int(entry.held_nbytes),
                    "snapshot_nbytes": int(entry.nbytes),
                    "held_nbytes": int(entry.held_nbytes),
                    "created_at_s": entry.created_at_s,
                    "last_access_s": entry.last_access_s,
                    "has_live_ref": entry.cache_ref is not None,
                    "has_mtp_history_live_ref": entry.mtp_history_cache_ref is not None,
                    "live_ref_only": bool(entry.live_ref_only),
                    "snapshot_epoch": entry.snapshot_epoch,
                    "mtp_snapshot_epoch": entry.mtp_snapshot_epoch,
                    "lazy_kv": bool(getattr(entry, "lazy_kv", False)),
                    "has_recurrent": bool(getattr(entry, "has_recurrent", False)),
                    "gdn_boundaries": [
                        int(record[0])
                        for record in (getattr(entry, "gdn_boundaries", None) or [])
                    ],
                    "pinned_preamble": bool(getattr(entry, "pinned_preamble", False)),
                    "pinned_boundary_positions": sorted(
                        int(pos)
                        for pos in (getattr(entry, "pinned_boundary_positions", None) or ())
                    ),
                    "rotatable_pinned_positions": sorted(
                        int(pos)
                        for pos in (getattr(entry, "rotatable_pinned_positions", None) or ())
                    ),
                }
                for entry in sorted(entries, key=lambda item: item.prefix_len)
            ],
            "eviction_log": list(self.eviction_log)[-16:],
        }

    def _schedule_snapshot_settle(
        self,
        entry: SessionBankEntry,
        timing_out: dict[str, Any] | None = None,
    ) -> None:
        """Materialize the entry's lazy snapshot views off the request tail.

        Runs on the same model-owner idle lane as the cold encode, dispatched
        FIRST so the views settle before the (much heavier, coalesced) SSD
        serialize touches them. No dispatch lane means no settle — the lazy
        contract stays exactly as before rather than paying a synchronous
        eval on the response tail. Per-array evals keep any foreground
        request that lands mid-settle waiting at most one array (~10 ms),
        not the whole snapshot.
        """
        if entry.live_ref_only or not _snapshot_settle_enabled():
            return
        dispatch = self.cold_enqueue_dispatch
        if dispatch is None:
            if timing_out is not None:
                timing_out["snapshot_settle"] = {"dispatched": False}
            return

        def _settle_job() -> None:
            # Plain mx.eval of a full-range lazy view ALIASES the source
            # buffer (measured 2026-08-30: eval(base[...]) allocates
            # nothing, and mx.contiguous no-ops on already-contiguous
            # inputs), so the donation-blocking reference survives eval.
            # Only an owner copy (metal_copy_leaf) actually decouples the
            # snapshot from the live buffers; each leaf is copied and
            # evaluated individually so a foreground request that lands
            # mid-settle waits at most one leaf.
            try:
                from mtplx.kernels.copy_leaf import metal_copy_leaf

                # Field-at-a-time rebinding: every intermediate state is
                # valid (same values, different buffers), so a concurrent
                # restore reading the entry mid-settle stays correct.
                entry.cache_snapshot = _copy_snapshot_tree_owned(
                    entry.cache_snapshot, metal_copy_leaf
                )
                entry.mtp_history_snapshot = _copy_snapshot_tree_owned(
                    entry.mtp_history_snapshot, metal_copy_leaf
                )
                entry.logits = _copy_snapshot_tree_owned(entry.logits, metal_copy_leaf)
                entry.hidden = _copy_snapshot_tree_owned(entry.hidden, metal_copy_leaf)
                entry.snapshot_settled_at = time.monotonic()
            except Exception as exc:
                self.eviction_log.append(
                    {
                        "reason": "snapshot_settle_error",
                        "session_id": entry.session_id,
                        "prefix_len": entry.prefix_len,
                        "token_hash": entry.token_hash,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

        # Newest-wins per session: settling a superseded entry's snapshot
        # is pure waste, and the key namespace is disjoint from the SSD
        # encode's so a settle never coalesces away a persist (or vice
        # versa). Filed through the pending map like the encode: a queued
        # settle holds its entry's arrays too, and an eviction under memory
        # pressure must be able to find and cancel it.
        settle_key = (
            f"snapshot_settle:{entry.session_id}"
            if entry.session_id
            else f"snapshot_settle:hash:{entry.token_hash}"
        )
        try:
            self._dispatch_persistence(entry, _settle_job, key=settle_key)
            if timing_out is not None:
                timing_out["snapshot_settle"] = {"dispatched": True}
        except BaseException as exc:
            self.eviction_log.append(
                {
                    "reason": "snapshot_settle_dispatch_error",
                    "session_id": entry.session_id,
                    "prefix_len": entry.prefix_len,
                    "token_hash": entry.token_hash,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    def _enqueue_cold_entry(
        self,
        entry: SessionBankEntry,
        timing_out: dict[str, Any] | None = None,
    ) -> None:
        cold: dict[str, Any] | None = None
        if timing_out is not None:
            cold = {}
            timing_out["cold_enqueue"] = cold
        if entry.live_ref_only:
            if cold is not None:
                cold["enabled"] = False
                cold["skip_reason"] = "live_ref_only"
            # #323: live-ref-only entries used to end here — the SSD tier
            # never saw the exact sessions whose re-prefill costs minutes.
            # The streaming spill re-derives a snapshot at idle time.
            self._schedule_live_ref_spill(entry)
            return
        if self.cold_tier is None:
            if cold is not None:
                cold["enabled"] = False
                cold["skip_reason"] = "no_cold_tier"
            return
        put_entry = getattr(self.cold_tier, "put_entry", None)
        if not callable(put_entry):
            if cold is not None:
                cold["enabled"] = False
                cold["skip_reason"] = "no_put_entry"
            return
        if cold is not None:
            cold["enabled"] = True
        dispatch = self.cold_enqueue_dispatch
        if dispatch is not None:
            # Idle-lane path: the job reads the immutable bank entry (its
            # arrays are settled snapshot copies, so buffer donation on the
            # live cache cannot corrupt what gets encoded) on the model
            # owner thread, keeping the full-KV byte encode out of the
            # request/stream tail.
            dispatch_started = time.perf_counter()
            try:
                # Stable logical key for newest-wins coalescing of PENDING
                # persistence work: each queued job pins its entry's
                # GB-scale snapshot until it runs, and under continuous
                # traffic the idle window may not arrive for many turns.
                # Per-session, only the newest entry's encode stays queued.
                # Attribute-carried so legacy dispatch wirings that ignore
                # it keep their exact behavior.
                key = cold_persistence_key(entry)
                gen = self._bump_persistence_generation(key)
                self._dispatch_persistence(
                    entry,
                    lambda entry=entry, put=put_entry, gen=gen: self._cold_enqueue_job(
                        entry, put, generation=gen
                    ),
                    key=key,
                    generation=gen,
                    rest_s=self._rest_before_a_save(key, self._has_room(), entry),
                )
                if cold is not None:
                    cold["deferred"] = True
                    cold["dispatch_elapsed_s"] = (
                        time.perf_counter() - dispatch_started
                    )
                return
            except BaseException as exc:
                self.eviction_log.append(
                    {
                        "reason": "ssd_enqueue_dispatch_error",
                        "session_id": entry.session_id,
                        "prefix_len": entry.prefix_len,
                        "token_hash": entry.token_hash,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                if cold is not None:
                    cold["dispatch_elapsed_s"] = (
                        time.perf_counter() - dispatch_started
                    )
                    cold["dispatch_error"] = True
                # Fall through to the synchronous path.
        sync_started = time.perf_counter()
        self._cold_enqueue_job(entry, put_entry)
        if cold is not None:
            cold["deferred"] = False
            cold["synchronous_serialize_elapsed_s"] = (
                time.perf_counter() - sync_started
            )

    def _hydrate_boundaries_for_persistence(self, entry: SessionBankEntry) -> None:
        """Boundary hydration for the idle-lane persistence jobs.

        It runs on the model-owner thread like the encode that follows it, so
        it polls the cold tier's foreground signal between records and raises
        ColdEncodeInterrupted for the job's re-dispatch. Tiers without the
        accessor (test doubles, older tiers) hydrate uninterrupted.
        """
        should_abort: Callable[[], bool] | None = None
        accessor = getattr(self.cold_tier, "encode_should_abort", None)
        if callable(accessor):
            try:
                should_abort = accessor()
            except Exception:
                should_abort = None
        try:
            entry._ensure_boundaries_loaded(should_abort=should_abort)
        except ColdEncodeInterrupted:
            note = getattr(self.cold_tier, "note_encode_yield", None)
            if callable(note):
                note()
            raise

    def _cold_enqueue_job(
        self,
        entry: SessionBankEntry,
        put_entry: Callable[..., Any],
        *,
        generation: int | None = None,
    ) -> None:
        key = cold_persistence_key(entry)
        if not self._persistence_generation_current(key, generation) or self._is_being_saved(entry):
            return
        if self._needs_no_copy(entry):
            return
        if entry.cold_encode_completed_at is not None and self.entry_is_durable(entry):
            return  # it was written beside other work
        # The tier serializes only MATERIALIZED boundary records. An entry
        # whose records still sit behind the lazy loader (inherited from an
        # SSD-restored donor) would persist a boundary-less package and
        # silently downgrade its whole lineage on the next restart — so
        # hydrate first. Runs on the postcommit/idle lane; the loader fails
        # closed on a corrupt payload.
        capabilities = _persistence_capabilities(entry)
        # Entries at/above the tier's staged-queue backlog budget could
        # never persist through put_entry (the fully encoded payload would
        # not fit the queue) — stream them instead. Same on-disk format.
        spill = getattr(self.cold_tier, "spill_entry", None)
        spill_threshold = getattr(self.cold_tier, "spill_threshold_bytes", None)
        use_spill = (
            callable(spill)
            and isinstance(spill_threshold, int)
            and int(entry.nbytes) >= int(spill_threshold)
        )
        try:
            # Hydration is part of the same owner-thread job, so it takes the
            # same foreground signal and the same re-dispatch as the encode
            # (issue #505: it ran before the try, unchecked).
            self._hydrate_boundaries_for_persistence(entry)
            if not self._persistence_generation_current(key, generation):
                return
            try:
                if use_spill:
                    stored = spill(
                        entry, capabilities=capabilities, raise_on_yield=True
                    )
                else:
                    stored = put_entry(
                        entry, capabilities=capabilities, raise_on_yield=True
                    )
            except TypeError:
                # Cold tiers predating the foreground-yield contract (or test
                # doubles) take no raise_on_yield kwarg.
                stored = put_entry(entry, capabilities=capabilities)
            if stored:
                self._note_saved(entry)
        except ColdEncodeInterrupted:
            # A foreground request arrived mid-encode; the encode aborted at a
            # tensor boundary. Re-dispatch the same job ONLY if no newer
            # generation has superseded this session's persistence key.
            if (
                self.cold_enqueue_dispatch is not None
                and self._persistence_generation_current(key, generation)
            ):
                try:
                    self._dispatch_persistence(
                        entry,
                        lambda entry=entry, put=put_entry, gen=generation: self._cold_enqueue_job(
                            entry, put, generation=gen
                        ),
                        key=key,
                        generation=generation,
                    )
                except Exception:
                    pass
            return
        except Exception as exc:
            self.eviction_log.append(
                {
                    "reason": "ssd_enqueue_error",
                    "session_id": entry.session_id,
                    "prefix_len": entry.prefix_len,
                    "token_hash": entry.token_hash,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    def _schedule_live_ref_spill(self, entry: SessionBankEntry) -> None:
        """Queue an idle-lane streaming spill for a live-ref-only session.

        Issue #323 + #305 durability: oversized sessions hold only a live
        reference lease — displacement or restart used to cost a FULL
        re-prefill (514 s at 134k tokens in the #305 traces) because
        nothing durable ever existed. The job re-derives a lazy COW
        snapshot from the live cache AT RUN TIME (epoch- and generation-guarded,
        so a superseded commit is skipped) and streams it to the SSD tier
        tensor-by-tensor. Without an idle dispatcher there is no safe
        window for the encode, so the skip is recorded, not silent.
        """
        cold = self.cold_tier
        if cold is None or not callable(getattr(cold, "spill_entry", None)):
            return
        if self.cold_enqueue_dispatch is None:
            self.eviction_log.append(
                {
                    "reason": "ssd_spill_no_dispatch",
                    "session_id": entry.session_id,
                    "prefix_len": entry.prefix_len,
                    "token_hash": entry.token_hash,
                }
            )
            return
        token_ids = tuple(entry.token_ids)
        epoch = int(entry.snapshot_epoch)
        key = cold_persistence_key(entry)
        gen = self._bump_persistence_generation(key)
        try:
            self._dispatch_persistence(
                entry,
                lambda tids=token_ids, ep=epoch, gen=gen: self.run_live_ref_spill(
                    tids, ep, generation=gen
                ),
                key=key,
                pins=False,
                generation=gen,
                rest_s=self._rest_before_a_save(key, self._has_room(), entry),
            )
        except BaseException as exc:
            self.eviction_log.append(
                {
                    "reason": "ssd_spill_dispatch_error",
                    "session_id": entry.session_id,
                    "prefix_len": entry.prefix_len,
                    "token_hash": entry.token_hash,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    def _live_ref_can_spill(self, entry: SessionBankEntry) -> bool:
        """Whether a live-ref lease can be snapshotted (directly or via lazy rewind)."""

        cache = entry.cache_ref
        if cache is None:
            return False
        advance = _lease_advance(entry)
        if advance is None:
            return False
        if entry.mtp_history_snapshot is None and entry.mtp_history_cache_ref is not None:
            mtp_advance = _mtp_lease_advance_strict(entry)
            if mtp_advance is None:
                return False
            if mtp_advance > 0 and (
                getattr(entry, "lease_mtp_offset", None) is None
                or any(
                    layer is not None and not _is_trimmable(layer)
                    for layer in entry.mtp_history_cache_ref
                )
            ):
                return False
        if advance > 0:
            if getattr(entry, "lease_kv_offset", None) is None:
                return False
            has_recurrent = bool(getattr(entry, "has_recurrent", False)) or any(
                layer is not None and not _is_trimmable(layer) for layer in cache
            )
            if has_recurrent:
                anchor = entry.recurrent_boundary_at_or_below(entry.prefix_len)
                if anchor is None or int(anchor[0]) != int(entry.prefix_len):
                    if entry.gdn_boundary_loader is None:
                        return False
        return True

    def _snapshot_live_ref_for_spill(
        self,
        entry: SessionBankEntry,
        *,
        hydrate_boundaries: Callable[[], None] | None = None,
    ) -> tuple[CacheSnapshot, CacheSnapshot | None] | None:
        """Build a non-mutating lazy ``(cache_snapshot, mtp_snapshot)`` for spilling.

        Unadvanced leases take zero-copy views directly. Prompt-prefix leases
        whose live cache ran ahead (e.g. a stop-string request that skipped
        generation-final postcommit) lazily slice attention KV layers to
        ``lease_kv_offset`` without mutating ``cache_ref``, splice the exact
        recorded recurrent anchor at ``entry.prefix_len`` when recurrent layers
        exist, and lazily slice ``mtp_history_cache_ref`` to ``lease_mtp_offset``
        (or reuse ``entry.mtp_history_snapshot`` if present). Returns ``None``
        whenever the lease cannot be safely rewound without mutation.
        """

        cache = entry.cache_ref
        if cache is None:
            return None
        advance = _kv_lease_advance_strict(entry)
        if advance is None:
            return None
        if entry.mtp_history_snapshot is not None:
            mtp_mode = "existing"
            mtp_advance: int | None = 0
        elif entry.mtp_history_cache_ref is not None:
            mtp_mode = "live"
            mtp_advance = _mtp_lease_advance_strict(entry)
            if mtp_advance is None:
                return None
        else:
            mtp_mode = "none"
            mtp_advance = 0

        if advance == 0 and mtp_advance == 0:
            snapshot = _held_for_writing(cache)
            if mtp_mode == "existing":
                mtp_snapshot = entry.mtp_history_snapshot
            elif mtp_mode == "live":
                mtp_snapshot = _held_for_writing(entry.mtp_history_cache_ref)
            else:
                mtp_snapshot = None
            if hydrate_boundaries is not None:
                hydrate_boundaries()
            return snapshot, mtp_snapshot

        if hydrate_boundaries is not None:
            hydrate_boundaries()

        if advance == 0:
            snapshot = _held_for_writing(cache)
        else:
            target_offset = getattr(entry, "lease_kv_offset", None)
            if target_offset is None or int(target_offset) < 0:
                return None
            target_offset = int(target_offset)
            has_recurrent = bool(getattr(entry, "has_recurrent", False)) or any(
                layer is not None and not _is_trimmable(layer) for layer in cache
            )
            anchor_snap: CacheSnapshot | None = None
            if has_recurrent:
                anchor = entry.recurrent_boundary_at_or_below(entry.prefix_len)
                if anchor is None or int(anchor[0]) != int(entry.prefix_len):
                    return None
                anchor_snap = anchor[1]
                if not _snapshot_structurally_valid(anchor_snap, cache):
                    return None
            states: list[Any] = []
            meta_states: list[Any] = []
            for idx, layer in enumerate(cache):
                if layer is None:
                    states.append(None)
                    meta_states.append(None)
                elif not _is_trimmable(layer):
                    if anchor_snap is None or anchor_snap.states[idx] is None:
                        return None
                    states.append(anchor_snap.states[idx])
                    meta_states.append(anchor_snap.meta_states[idx])
                else:
                    ok, rewound_state, rewound_meta = _lazy_rewind_trimmable_layer(
                        layer, target_offset
                    )
                    if not ok:
                        return None
                    states.append(rewound_state)
                    meta_states.append(rewound_meta)
            snapshot = CacheSnapshot(
                states=tuple(states), meta_states=tuple(meta_states)
            )

        if mtp_mode == "existing":
            mtp_snapshot = entry.mtp_history_snapshot
        elif mtp_mode == "none":
            mtp_snapshot = None
        elif mtp_advance == 0:
            mtp_snapshot = _held_for_writing(entry.mtp_history_cache_ref)
        else:
            mtp_cache = entry.mtp_history_cache_ref
            mtp_target = getattr(entry, "lease_mtp_offset", None)
            if mtp_cache is None or mtp_target is None or int(mtp_target) < 0:
                return None
            mtp_target = int(mtp_target)
            mtp_states: list[Any] = []
            mtp_meta_states: list[Any] = []
            for layer in mtp_cache:
                if layer is None:
                    mtp_states.append(None)
                    mtp_meta_states.append(None)
                elif not _is_trimmable(layer):
                    return None
                else:
                    ok, rewound_state, rewound_meta = _lazy_rewind_trimmable_layer(
                        layer, mtp_target
                    )
                    if not ok:
                        return None
                    mtp_states.append(rewound_state)
                    mtp_meta_states.append(rewound_meta)
            mtp_snapshot = CacheSnapshot(
                states=tuple(mtp_states), meta_states=tuple(mtp_meta_states)
            )

        return snapshot, mtp_snapshot

    def run_live_ref_spill(
        self,
        token_ids: tuple[int, ...],
        snapshot_epoch: int,
        *,
        generation: int | None = None,
    ) -> bool:
        """Idle-lane body of the live-ref spill; safe to call directly.

        Looks up the CURRENT entry (never a captured one — holding the
        entry in the closure would pin a superseded session's whole KV in
        RAM), verifies the commit epoch and persistence generation, snapshots
        lazily (zero-copy COW views: later cache writes cannot mutate what
        gets encoded — the lazy-snapshot COW pin covers this), and streams to
        disk.
        """
        entry = self._entries.get(as_token_tuple(token_ids))
        if entry is None or not entry.live_ref_only or entry.cache_ref is None:
            return False
        if self._is_being_saved(entry) or self._needs_no_copy(entry):
            return False
        key = cold_persistence_key(entry)
        if not self._persistence_generation_current(key, generation):
            return False
        if int(entry.snapshot_epoch) != int(snapshot_epoch):
            # Superseded: the newer commit scheduled its own (coalesced) job.
            return False
        cold = self.cold_tier
        spill = getattr(cold, "spill_entry", None) if cold is not None else None
        if not callable(spill):
            return False
        rewound = None
        snapshot = None
        mtp_snapshot = None
        view = None
        try:
            try:
                rewound = self._snapshot_live_ref_for_spill(
                    entry,
                    hydrate_boundaries=lambda: self._hydrate_boundaries_for_persistence(
                        entry
                    ),
                )
            except ColdEncodeInterrupted:
                raise
            except RuntimeError as exc:
                # e.g. the paged long-context guard refuses to materialize
                # active K/V arrays; recorded so trace can show why this
                # session stays restart-volatile.
                self.eviction_log.append(
                    {
                        "reason": "ssd_spill_snapshot_unavailable",
                        "session_id": entry.session_id,
                        "prefix_len": entry.prefix_len,
                        "token_hash": entry.token_hash,
                        "error": str(exc),
                    }
                )
                return False
            if rewound is None:
                # Lease offset is invalid/shrunk/tensor-offset, missing a
                # required prompt-end recurrent anchor, or cannot be lazily
                # rewound without mutating the live cache.
                self.eviction_log.append(
                    {
                        "reason": "ssd_spill_lease_advanced",
                        "session_id": entry.session_id,
                        "prefix_len": entry.prefix_len,
                        "token_hash": entry.token_hash,
                    }
                )
                return False
            snapshot, mtp_snapshot = rewound
            if not self._layout_is_the_entrys(entry, snapshot):
                self.eviction_log.append(
                    {
                        "reason": "ssd_spill_layout_mismatch",
                        "session_id": entry.session_id,
                        "prefix_len": entry.prefix_len,
                        "token_hash": entry.token_hash,
                        "entry_kv_layout": entry.kv_layout,
                        "snapshot_kv_layout": _infer_qsa_payload_kv_layout(
                            cache_snapshot=snapshot
                        ),
                    }
                )
                return False
            if not self._persistence_generation_current(key, generation):
                return False
            view = replace(
                entry,
                cache_snapshot=snapshot,
                mtp_history_snapshot=mtp_snapshot,
                nbytes=int(entry.whole_nbytes or entry.oversized_nbytes),
                gdn_boundaries=[
                    (at, point_for_writing(entry, at, point, snapshot), hidden) for at, point, hidden in entry.gdn_boundaries
                ],
                live_ref_only=False,
                cache_ref=None,
                mtp_history_cache_ref=None,
            )
            stored = spill(
                view, capabilities=_persistence_capabilities(view), raise_on_yield=True
            )
        except ColdEncodeInterrupted:
            # A foreground request arrived mid-encode. Re-dispatch ONLY if no
            # newer generation has superseded this session's persistence key.
            if (
                self.cold_enqueue_dispatch is not None
                and self._persistence_generation_current(key, generation)
            ):
                try:
                    self._dispatch_persistence(
                        entry,
                        lambda tids=token_ids, ep=snapshot_epoch, gen=generation: self.run_live_ref_spill(
                            tids, ep, generation=gen
                        ),
                        key=key,
                        pins=False,
                        generation=generation,
                    )
                except Exception:
                    pass
            return False
        except Exception as exc:
            self.eviction_log.append(
                {
                    "reason": "ssd_spill_error",
                    "session_id": entry.session_id,
                    "prefix_len": entry.prefix_len,
                    "token_hash": entry.token_hash,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            return False
        finally:
            rewound = None
            snapshot = None
            mtp_snapshot = None
            view = None
        if stored:
            self._note_saved(entry)
        return bool(stored)

    def save_between_rounds(self, busy: Callable[[], set[str]], clear: Callable[[], bool] = lambda: True) -> None:
        """The model's thread is between two rounds of somebody's answer: hand the running save its next rows, or start
        one. ``busy`` names the chats a request is running for. Rows are copied only when ``clear()`` says that nothing
        is under way on the GPU. A lone answer has its next round there by now: it looks at ``save_waits`` and leaves
        a gap."""

        if self._chat_save is None and self._save_next is None and (now := time.monotonic()) >= self._next_save_look:
            self._next_save_look = now + 1.0
            self._save_next = self._next_to_save(busy())
        if not self.save_waits or not clear():
            return
        if (save := self._chat_save) is not None:
            if not save.done:
                save.answer()
                return
            self._finish_save(save)
            self._save_next = self._next_to_save(busy())
        while (entry := self._save_next) is not None:
            self._save_next = None if self._start_save(entry) else self._next_to_save(busy())

    @property
    def save_waits(self) -> bool:
        """Whether a save needs the model's thread at a boundary with nothing under way."""

        return self._save_next is not None or ((save := self._chat_save) is not None and (save.waits or save.done))

    @property
    def chat_on_its_way(self) -> bool:
        return (save := self._chat_save) is not None and not save.done

    def _next_to_save(self, busy: set[str]) -> SessionBankEntry | None:
        return next(self._to_save(busy), None)

    def _to_save(self, busy: set[str]) -> Iterator[SessionBankEntry]:
        """The chats the SSD should have, in this order: those that wait for that to leave memory, the one used last
        first, for the Mac may stop waiting. Then those that have rested, longest first. When the server stops all of
        them have, and the longest chat comes first: it takes the most to read again, and the time may not do for all."""

        tier = self.cold_tier
        if not getattr(tier, "enabled", False):
            return
        now, stops, has_room = time.time(), self._server_stops, self._has_room()
        waiting = [
            entry
            for entry in list(self._entries.values())
            if entry.leaves
            or (
                (stops or entry.session_id)
                and entry.session_id not in busy
                and entry.cold_encode_completed_at is None
                and not entry.save_refused
                and not self._needs_no_copy(entry)
                and entry.prefix_len >= tier.min_prefix_tokens
                and (entry.cache_ref is not None or not entry.live_ref_only)
            )
        ]
        waiting.sort(key=lambda e: -e.prefix_len if stops else (not e.leaves, -e.last_access_s if e.leaves else e.last_access_s))
        for entry in waiting:
            if entry.leaves or (
                now - entry.last_access_s >= self._rest_before_a_save(cold_persistence_key(entry), has_room, entry)
                and not self._has_a_newer_state(entry)
            ):
                yield entry

    def _has_room(self) -> bool:
        """Whether no chat has to leave memory soon."""

        return not self._mac_is_short and self.total_nbytes <= SHORT_OF_ROOM * self.effective_max_bytes()

    def _rest_before_a_save(self, key: str, has_room: bool, entry: "SessionBankEntry | None" = None) -> float:
        """How long the chat under ``key`` rests before the SSD gets it, while nothing asks it to leave memory."""

        if self._server_stops:
            return 0.0
        if not has_room or self.cold_enqueue_hurry is None:
            return REST_S
        long_rest = LARGE_STATE_REST_S if entry is not None and _is_a_costly_state(entry) else LONG_REST_S
        now = time.monotonic()
        unsaved_s = now - self._persistence_pending_since.get(key, now)
        return max(0.0, min(long_rest, LONGEST_UNSAVED_S - unsaved_s))

    def hurry_saves(self, *, mac_is_short: bool = False) -> None:
        """Have the chats saved that rest while room got short, in the store or on the whole Mac: in the middle of a
        prompt a chat goes without a save when other apps take the last memory. The memory guard asks every few seconds."""

        self._mac_is_short = mac_is_short
        if self.cold_enqueue_hurry is not None and self._persistence_pending and not self._has_room():
            self.cold_enqueue_hurry(REST_S)

    def save_all(self) -> int:
        """The server stops: every chat is due now. Returns how many are left to write, with those that left memory and
        whose save is queued; ask again until none is."""

        self._server_stops = True
        left = sum(1 for _entry in self._to_save(set()))
        if left and not self.save_waits and not self.chat_on_its_way:
            self._next_save_look = 0.0
            self._wake_saver()
        return left + len(self._queued_holders())

    def _start_save(self, entry: SessionBankEntry) -> bool:
        def states() -> tuple[CacheSnapshot, CacheSnapshot | None] | None:
            if self._entries.get(entry.token_ids) is not entry:
                return None
            if entry.live_ref_only:
                return self._snapshot_live_ref_for_spill(entry)
            return entry.cache_snapshot, entry.mtp_history_snapshot

        try:
            entry._ensure_boundaries_loaded()  # a chat that came back from the SSD may have left them there
            if (current := states()) is not None and self._layout_is_the_entrys(entry, current[0]):
                self._chat_save = ChatSave(
                    entry,
                    tier=self.cold_tier,
                    states=states,
                    wake=self._wake_saver,
                    capabilities=_persistence_capabilities(entry),
                )
                return True
        except RuntimeError as exc:  # e.g. a paged long context that must not be materialized
            self._log_save_error("ssd_spill_snapshot_unavailable", entry, exc)
        self._saved(entry, False)
        return False

    def _finish_save(self, save: ChatSave) -> None:
        self._chat_save = None
        if save.error is not None:
            self._log_save_error("ssd_spill_error", save.entry, save.error)
        if save.stored is not None:  # else its next turn took the chat first
            self._saved(save.entry, save.stored)

    def _saved(self, entry: SessionBankEntry, stored: bool) -> None:
        """The SSD has ``entry``, or cannot have it. If it only waited for that to leave memory, it goes now."""

        if stored:
            self._note_saved(entry)
            self._persistence_pending_since.pop(cold_persistence_key(entry), None)
        else:
            entry.save_refused = True
        if entry.leaves and self._entries.get(entry.token_ids) is entry:
            if entry.session_id in self.read_along_parents:
                entry.leaving = None
                return
            reason, held_nbytes = entry.leaving[0], int(entry.held_nbytes)
            short = reason != CacheMissReason.EVICTED.value or self._over_its_plan()
            self._evict_entry(entry, reason=reason, cancel_queued_persistence=True)
            if short:
                self._give_pages_back()
            _clear_mlx_cache_after_lease_eviction(held_nbytes)

    def _note_saved(self, entry: SessionBankEntry) -> None:
        # On the exact entry object, never a hash-keyed map (a
        # replaced entry with the same token hash must stay lazy).
        entry.cold_encode_completed_at = time.monotonic()
        self._beginnings_saved.update(entry._pinned_prefix_digests.values())

    def _wake_saver(self) -> None:
        """Have the model's thread look after the save as soon as it has nothing else to do. A busy one does so between
        two rounds."""

        def look() -> None:
            self.save_between_rounds(set)

        look.immediate_persistence, look.coalesce_key = True, "chat_save"
        if self.cold_enqueue_dispatch is not None:
            self.cold_enqueue_dispatch(look)

    def _is_being_saved(self, entry: SessionBankEntry) -> bool:
        return (save := self._chat_save) is not None and save.entry is entry and not save.done

    def _log_save_error(self, reason: str, entry: SessionBankEntry, exc: BaseException) -> None:
        self.eviction_log.append(
            {
                "reason": reason,
                "session_id": entry.session_id,
                "prefix_len": entry.prefix_len,
                "token_hash": entry.token_hash,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )

    @staticmethod
    def _layout_is_the_entrys(entry: SessionBankEntry, snapshot: CacheSnapshot) -> bool:
        """Whether the rows are kept the way the entry says. Written under another name they could never be read."""

        layout = _infer_qsa_payload_kv_layout(cache_snapshot=snapshot)
        named = str(entry.kv_layout or "").strip().lower()
        return layout != _MIXED_QSA_KV_LAYOUT and (
            layout is None or not named or (layout == "qsa_sym_int8") == (named == "qsa_sym_int8")
        )

    def _restore_cold(
        self,
        runtime: MTPLXRuntime,
        token_ids: list[int] | tuple[int, ...],
        *,
        session_id: str | None,
        hidden_variant: str | None,
        template_hash: str | None,
        mtp_history_policy: str | None,
        draft_head_identity: str | None,
        policy_fingerprint: str | None,
        trunk_fingerprint: str | None = None,
        bank_schema_version: int = BANK_SCHEMA_VERSION,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        strict_v3: bool = False,
        ram_refusal: dict[str, Any] | None = None,
        cache_factory: Callable[[], list[Any]] | None = None,
        mtp_cache_factory: Callable[[], list[Any]] | None = None,
        require_mtp_history: bool | None = None,
        require_block_draft_ring: bool = False,
        min_prefix_len: int = 0,
        entry_id: str | None = None,
        excluded_entry_ids: set[str] | frozenset[str] | None = None,
        excluded_exact_prefix_lens: set[int] | frozenset[int] | None = None,
        rejected_entry_ids_out: set[str] | None = None,
        prefetched_record: Any = _PREFETCH_UNSET,
        allow_owner_fallback_lookup: bool = True,
    ) -> SessionBankRestore | None:
        # cache_factory / mtp_cache_factory: the request's cache layout, the same
        # factories restore() hands to its RAM restore.
        #
        # ram_refusal: restore() refused this lookup's longest RAM prefix
        # (ram_miss_reason, ram_refused_prefix_len, ram_refused_session_id).
        # It stays in the diagnostic whatever this lookup finds.
        if ram_refusal is not None:
            self.last_prefix_diagnostic = {
                "prompt_len": len(token_ids),
                "session_id": ram_refusal.get("ram_refused_session_id"),
                "stored_prefix_len": int(ram_refusal.get("ram_refused_prefix_len") or 0),
                "miss_reason": ram_refusal.get("ram_miss_reason"),
                "restore_kind": "exact_prefix_refused",
                **ram_refusal,
            }
        if self.cold_tier is None:
            self._note_oversized_miss(session_id, token_ids)
            return None
        lookup = getattr(self.cold_tier, "lookup", None)
        if not callable(lookup):
            self._note_oversized_miss(session_id, token_ids)
            return None
        lookup_tokens = as_token_tuple(token_ids)
        lookup_len = len(lookup_tokens)
        supports_row_filters = bool(
            getattr(self.cold_tier, "SUPPORTS_EXACT_ROW_FILTERS", False)
        )
        cold_lookup_kwargs: dict[str, Any] = {}
        if trunk_fingerprint is not None and getattr(
            self.cold_tier, "SUPPORTS_TRUNK_FINGERPRINT", False
        ):
            cold_lookup_kwargs["trunk_fingerprint"] = trunk_fingerprint
        if int(min_prefix_len) > 0 and getattr(
            self.cold_tier, "SUPPORTS_MIN_PREFIX_LEN", False
        ):
            cold_lookup_kwargs["min_prefix_len"] = int(min_prefix_len)
        if getattr(self.cold_tier, "SUPPORTS_DEFERRED_HIT_ACCOUNTING", False):
            cold_lookup_kwargs["defer_hit_accounting"] = True
        if supports_row_filters:
            cold_lookup_kwargs["require_block_draft_ring"] = bool(
                require_block_draft_ring
            )
            cold_lookup_kwargs["has_runtime_block_draft_ring"] = (
                _runtime_has_block_draft_ring(runtime, lookup_tokens)
            )
            cold_lookup_kwargs["expected_schema_version"] = bank_schema_version
            cold_lookup_kwargs["execution_profile_digest"] = execution_profile_digest
            cold_lookup_kwargs["kv_layout"] = kv_layout
            cold_lookup_kwargs["compute_mode"] = compute_mode
            cold_lookup_kwargs["strict_v3"] = bool(strict_v3)
        if require_mtp_history is not None:
            try:
                sig = inspect.signature(lookup)
                if "require_mtp_history" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                ):
                    cold_lookup_kwargs["require_mtp_history"] = bool(
                        require_mtp_history
                    )
            except (TypeError, ValueError):
                pass

        excluded_ids: set[str] = {
            str(eid) for eid in (excluded_entry_ids or ()) if eid
        }
        excluded_lens: frozenset[int] = frozenset(
            int(x) for x in (excluded_exact_prefix_lens or ()) if int(x) > 0
        )
        supports_rejected_ids_out = bool(
            getattr(self.cold_tier, "SUPPORTS_REJECTED_ENTRY_IDS_OUT", False)
        )
        preferred_id = str(entry_id or "") or None
        if preferred_id and preferred_id in excluded_ids:
            preferred_id = None
        first_fail_reason: str | None = None
        need_mtp_hidden = require_mtp_history is not False
        committed_history_required = _committed_mtp_history_required(
            mtp_history_policy, require_mtp_history
        )

        def _finish_cold_failure(reason: str | None) -> None:
            if reason == CacheMissReason.SCHEMA_VERSION_MISMATCH.value:
                self.schema_mismatch_rereads += 1
            elif reason == CacheMissReason.PROFILE_DIGEST_MISMATCH.value:
                self.profile_digest_mismatch_rereads += 1
            if reason:
                self.last_miss_reason = self._explain_cold_miss(
                    str(reason),
                    ram_reason=(
                        (ram_refusal or {}).get("ram_miss_reason")
                        if ram_refusal is not None
                        else self.last_miss_reason
                    ),
                    session_id=session_id,
                    token_ids=token_ids,
                )
                if self.last_prefix_diagnostic is not None:
                    self.last_prefix_diagnostic["miss_reason"] = self.last_miss_reason
            self._note_oversized_miss(session_id, token_ids)

        used_prefetched = False
        while True:
            if prefetched_record is not _PREFETCH_UNSET:
                record = prefetched_record
                prefetched_record = _PREFETCH_UNSET
                used_prefetched = True
            else:
                attempt_kwargs = dict(cold_lookup_kwargs)
                if supports_row_filters:
                    if preferred_id:
                        attempt_kwargs["preferred_entry_id"] = preferred_id
                    if excluded_ids:
                        attempt_kwargs["excluded_entry_ids"] = frozenset(excluded_ids)
                    elif excluded_lens and supports_rejected_ids_out:
                        attempt_kwargs["excluded_exact_prefix_lens"] = excluded_lens
                    if supports_rejected_ids_out and rejected_entry_ids_out is not None:
                        attempt_kwargs["rejected_entry_ids_out"] = rejected_entry_ids_out
                record = lookup(
                    token_ids,
                    model_path=str(runtime.model_path),
                    mtp_enabled=bool(runtime.mtp_enabled),
                    hidden_variant=hidden_variant,
                    template_hash=template_hash,
                    mtp_history_policy=mtp_history_policy,
                    draft_head_identity=draft_head_identity,
                    policy_fingerprint=policy_fingerprint,
                    **attempt_kwargs,
                )
            if record is None:
                # Read the miss reason through the cheap accessor: stats() is the
                # observability surface and may schedule a store reconciliation
                # walk, which has no place on a lookup miss (a 41 s walk per cold
                # miss on a large bank, 2026-08-15). Duck-typed doubles that only
                # expose stats() keep working.
                if hasattr(self.cold_tier, "last_miss_reason"):
                    cold_miss = self.cold_tier.last_miss_reason
                elif hasattr(self.cold_tier, "stats"):
                    cold_miss = self.cold_tier.stats().get("last_miss_reason")
                else:
                    cold_miss = None
                _finish_cold_failure(first_fail_reason or (str(cold_miss) if cold_miss else None))
                return None

            rec_id = str(getattr(record, "entry_id", "") or "")
            preferred_id = None

            def _reject_record(reason: str) -> bool:
                nonlocal first_fail_reason
                if first_fail_reason is None:
                    first_fail_reason = reason
                if rec_id and rejected_entry_ids_out is not None:
                    rejected_entry_ids_out.add(rec_id)
                if used_prefetched and not allow_owner_fallback_lookup:
                    _finish_cold_failure(first_fail_reason)
                    return False
                if (
                    supports_row_filters
                    and rec_id
                    and rec_id not in excluded_ids
                ):
                    excluded_ids.add(rec_id)
                    return True
                _finish_cold_failure(first_fail_reason)
                return False

            cold_tokens = as_token_tuple(record.token_ids)
            record_len = len(cold_tokens)
            if (
                record_len <= 0
                or record_len > lookup_len
                or lookup_tokens[:record_len] != cold_tokens
            ):
                if _reject_record("ssd_prefix_token_mismatch"):
                    continue
                return None
            if rec_id and rec_id in excluded_ids:
                if _reject_record("ssd_prefix_excluded"):
                    continue
                return None
            if not excluded_ids and excluded_lens and record_len in excluded_lens:
                if _reject_record("ssd_prefix_excluded"):
                    continue
                return None
            need_seed_logits = need_mtp_hidden or lookup_len <= record_len
            if hidden_variant is not None and (
                (need_seed_logits and getattr(record, "logits", None) is None)
                or (need_mtp_hidden and getattr(record, "hidden", None) is None)
            ):
                if _reject_record("ssd_missing_mtp_generation_state"):
                    continue
                return None
            metadata = dict(getattr(record, "metadata", {}) or {})
            cold_mtp_ok = True
            if trunk_fingerprint is not None:
                cold_mtp_policy_ok = (
                    mtp_history_policy is None
                    or _mtp_history_policy_compatible(
                        metadata.get("mtp_history_policy"), mtp_history_policy
                    )
                )
                cold_draft_ok = (
                    draft_head_identity is None
                    or metadata.get("draft_head_identity") == draft_head_identity
                )
                cold_fp = metadata.get("policy_fingerprint")
                cold_fp_ok = (
                    policy_fingerprint is None
                    or cold_fp is None
                    or _mtp_state_fingerprint(cold_fp)
                    == _mtp_state_fingerprint(policy_fingerprint)
                )
                cold_mtp_ok = bool(cold_mtp_policy_ok and cold_draft_ok and cold_fp_ok)
            if (
                cold_mtp_ok
                and committed_history_required
                and getattr(record, "mtp_history_snapshot", None) is None
            ):
                if _reject_record("ssd_missing_mtp_history"):
                    continue
                return None
            header = extract_bank_header(
                metadata.get("policy_fingerprint"), metadata=metadata, strict_v3=strict_v3
            )
            record_schema = int(header.bank_schema_version)
            record_digest = header.execution_profile_digest
            record_kv_layout = header.kv_layout
            record_compute_mode = header.compute_mode
            header_miss = bank_header_mismatch_reason(
                metadata.get("policy_fingerprint"),
                metadata=metadata,
                expected_schema_version=bank_schema_version,
                execution_profile_digest=execution_profile_digest,
                kv_layout=kv_layout,
                compute_mode=compute_mode,
                strict_v3=strict_v3,
            )
            if header_miss is not None:
                if _reject_record(header_miss):
                    continue
                return None
            if int(min_prefix_len) > 0 and record_len < int(min_prefix_len):
                if _reject_record("ssd_prefix_not_better_than_ram"):
                    continue
                return None
            record_boundaries = list(getattr(record, "gdn_boundaries", None) or [])
            record_nbytes = int(getattr(record, "nbytes", 0) or 0)
            if record_nbytes <= 0:
                record_nbytes = (
                    _snapshot_nbytes(record.cache_snapshot)
                    + _tree_nbytes(record.logits)
                    + _tree_nbytes(record.hidden)
                    + _tree_nbytes(record.mtp_history_snapshot)
                    + sum(
                        _snapshot_nbytes(r[1]) + _tree_nbytes(r[2] if len(r) > 2 else None)
                        for r in record_boundaries
                    )
                )
            cold_aux = _ssd_boundary_aux(record)
            cold_pinned = {
                int(p)
                for p in (getattr(record, "pinned_boundary_positions", ()) or ())
                if 0 < int(p) <= record_len
            }
            cold_rotatable = {
                int(p)
                for p in (getattr(record, "rotatable_pinned_positions", ()) or ())
                if 0 < int(p) <= record_len
            }
            cold_sys_end = system_segment_end(cold_tokens)
            cold_is_preamble = bool(getattr(record, "pinned_preamble", False))
            for pos in list(cold_pinned):
                if (
                    pos != cold_sys_end
                    and not (cold_is_preamble and pos == record_len)
                    and (pos in cold_rotatable or _is_reply_fold_aux(cold_aux.get(pos)))
                ):
                    cold_pinned.discard(pos)
                    cold_rotatable.add(pos)
            cold_rotatable -= cold_pinned
            entry = SessionBankEntry(
                token_ids=cold_tokens,
                token_hash=metadata.get("token_hash") or token_prefix_hash(record.token_ids),
                has_recurrent=bool(
                    getattr(record, "has_recurrent", False)
                    or metadata.get("has_recurrent", False)
                ),
                gdn_boundaries=record_boundaries,
                pinned_boundary_positions=cold_pinned,
                rotatable_pinned_positions=cold_rotatable,
                pinned_preamble=cold_is_preamble,
                boundary_aux_state=cold_aux,
                _pinned_prefix_digests=_pinned_digest_map(cold_tokens, cold_pinned),
                gdn_boundary_loader=getattr(record, "gdn_boundary_loader", None),
                model_path=str(metadata.get("model_path") or runtime.model_path),
                mtp_enabled=bool(metadata.get("mtp_enabled", runtime.mtp_enabled)),
                hidden_variant=metadata.get("hidden_variant"),
                cache_snapshot=record.cache_snapshot,
                logits=_clone_tree(record.logits),
                hidden=_clone_tree(record.hidden),
                nbytes=int(record_nbytes),
                session_id=session_id or metadata.get("session_id"),
                template_hash=metadata.get("template_hash"),
                mtp_history_policy=metadata.get("mtp_history_policy"),
                draft_head_identity=metadata.get("draft_head_identity"),
                policy_fingerprint=metadata.get("policy_fingerprint"),
                trunk_fingerprint=(
                    metadata.get("trunk_fingerprint")
                    or derive_trunk_fingerprint(metadata.get("policy_fingerprint"))
                ),
                bank_schema_version=record_schema,
                execution_profile_digest=record_digest,
                kv_layout=record_kv_layout,
                compute_mode=record_compute_mode,
                mtp_history_snapshot=_clone_tree(record.mtp_history_snapshot),
                snapshot_epoch=int(metadata.get("snapshot_epoch") or record_len),
                mtp_snapshot_epoch=(
                    int(metadata["mtp_snapshot_epoch"])
                    if metadata.get("mtp_snapshot_epoch") is not None
                    else (
                        int(metadata.get("snapshot_epoch") or record_len)
                        if record.mtp_history_snapshot is not None
                        else None
                    )
                ),
            )
            if rec_id:
                setattr(entry, "_cold_entry_id", rec_id)
            self._beginnings_saved.update(entry._pinned_prefix_digests.values())
            if (
                cold_mtp_ok
                and entry.mtp_snapshot_epoch is not None
                and int(entry.mtp_snapshot_epoch) != int(entry.snapshot_epoch)
            ):
                if _reject_record(CacheMissReason.SNAPSHOT_DESYNC.value):
                    continue
                return None
            if not _session_snapshot_matches_prefix(runtime, entry.cache_snapshot, entry.prefix_len):
                if _reject_record(CacheMissReason.SNAPSHOT_DESYNC.value):
                    continue
                return None
            if (
                require_block_draft_ring
                and lookup_len <= entry.prefix_len
                and (
                    getattr(entry, "logits", None) is None
                    or not _entry_has_block_draft_ring(
                        entry, lookup_tokens, runtime=runtime
                    )
                )
            ):
                if _reject_record(CacheMissReason.NO_SNAPSHOT_COVERAGE.value):
                    continue
                return None
            # The request's cache layout, exactly as a RAM restore builds it (restore() above).
            # runtime.make_cache() is the default layout, which for a long context is the paged
            # KV cache: about 5x slower prefill and slower decode than the dense cache the request
            # asked for (Qwen3.8 27B, 2026-10-08: first token after an SSD restore at 50K and 80K
            # 16 to 48 s with the default layout, 5 to 8 s with the request's). As in the RAM
            # restore, the stored meta state is not imposed on the request's cache.
            cache = cache_factory() if cache_factory is not None else runtime.make_cache()
            # The one-copy store (mtplx/one_copy.py) keeps a conversation once: the
            # request's cache takes the decoded arrays, and the bank does not keep
            # them beside it, since the prefill publishes the prompt as a lease on
            # that same cache. Kept, the decoded entry and the request's copy were
            # the conversation twice for the whole turn: at 247K, 8.66 GB of entry
            # beside 8.2 GB of request, past the engine's limit on a 128 GB Mac
            # (window n4l2, 2026-11-12, the same shape in the near-prefix lane).
            # A turn with nothing past the stored prefix inherits the entry's
            # recurrent boundaries from the banked entry at its final commit, so
            # there they are read now and reach the commit through the prompt
            # state; a turn that prefills a suffix commits its own boundaries,
            # beside which a banked entry's loader was never merged. Other caches
            # keep the banked entry and a copy, as before.
            one_copy = _one_copy_cache(cache)
            if not _snapshot_structurally_valid(entry.cache_snapshot):
                if _reject_record(CacheMissReason.SNAPSHOT_DESYNC.value):
                    continue
                return None
            try:
                restore_cache(
                    cache,
                    entry.cache_snapshot,
                    restore_meta_state=cache_factory is None,
                    clone_states=not one_copy,
                )
            except (ValueError, TypeError, RuntimeError):
                if _reject_record(CacheMissReason.SNAPSHOT_DESYNC.value):
                    continue
                return None
            if not _restored_cache_reaches_prefix(
                cache, entry.prefix_len, snapshot=entry.cache_snapshot
            ):
                if _reject_record(CacheMissReason.SNAPSHOT_DESYNC.value):
                    continue
                return None
            if entry.boundary_aux_state:
                cold_aux_end = entry.boundary_aux_state.get(int(entry.prefix_len))
                if cold_aux_end:
                    restore_boundary_aux_state(cache, cold_aux_end)
            # Read back from disk, the entry's floor is its restored caches'.
            entry.restore_floor_tokens = _cache_restore_floor(cache)
            entry.window_nbytes = _cache_window_nbytes(cache)
            mtp_history_cache = None
            if cold_mtp_ok and entry.mtp_history_snapshot is not None:
                mtp_history_cache = (
                    mtp_cache_factory()
                    if mtp_cache_factory is not None
                    else runtime.make_mtp_cache()
                )
                if not _snapshot_structurally_valid(entry.mtp_history_snapshot):
                    if _reject_record(CacheMissReason.SNAPSHOT_DESYNC.value):
                        continue
                    return None
                try:
                    restore_cache(
                        mtp_history_cache,
                        entry.mtp_history_snapshot,
                        clone_states=not one_copy,
                    )
                except (ValueError, TypeError, RuntimeError):
                    if _reject_record(CacheMissReason.SNAPSHOT_DESYNC.value):
                        continue
                    return None
            self._record_entry_hit(entry, source="ssd")
            if bool(getattr(record, "hit_accounting_deferred", False)):
                commit_hit = getattr(self.cold_tier, "record_accepted_restore", None)
                if callable(commit_hit):
                    commit_hit(
                        rec_id,
                        exact_point_taken=bool(getattr(record, "exact_point_taken", False)),
                    )
            entry.last_access_s = time.time()
            if one_copy:
                if lookup_len <= entry.prefix_len:
                    entry._ensure_boundaries_loaded()
                entry.cache_snapshot = None
                entry.mtp_history_snapshot = None
                # As at an insertion: a lease the session still holds pins a
                # cache this turn is not using (#456).
                self._release_stale_session_leases(entry)
            elif not getattr(self._maintenance, "depth", 0):
                # Promote foreground SSD hits only. A background clone can be
                # cancelled before commit and must not evict the owner's retry.
                self._insert_entry(entry, supersede=False)
            self.last_restore_source = "ssd"
            self.last_ssd_restore_s = float(getattr(record, "restore_s", 0.0) or 0.0)
            self.last_miss_reason = None
            self.last_prefix_diagnostic = {
                "prompt_len": lookup_len,
                "session_id": entry.session_id,
                "stored_prefix_len": entry.prefix_len,
                "common_prefix_tokens": entry.prefix_len,
                "nearest_boundary_tokens": entry.prefix_len,
                "new_prefill_tokens": max(0, lookup_len - entry.prefix_len),
                "miss_reason": None,
                "restore_kind": "ssd_prefix",
                **(ram_refusal or {}),
            }
            return SessionBankRestore(
                entry=entry,
                cache=cache,
                logits=_clone_tree(entry.logits),
                hidden=_clone_tree(entry.hidden),
                restored_nbytes=int(entry.held_nbytes or entry.nbytes),
                restore_mode="ssd_clone",
                mtp_history_snapshot=(
                    _clone_tree(entry.mtp_history_snapshot) if cold_mtp_ok else None
                ),
                mtp_history_cache=mtp_history_cache,
                cache_source="ssd",
                ssd_cache_hit=True,
                ssd_cached_tokens=entry.prefix_len,
                ssd_restore_s=self.last_ssd_restore_s,
                extra_state=_clone_tree(entry.extra_state),
                mtp_state_reset=not cold_mtp_ok,
            )

    def _expired(self, entry: SessionBankEntry, now: float) -> bool:
        """Idle past ``idle_ttl_s``: the next lookup or restore drops it."""

        if self.idle_ttl_s <= 0 or entry.session_id in self.read_along_parents:
            return False
        return now - float(entry.last_access_s) > self.idle_ttl_s

    def _purge_expired(self) -> None:
        now = time.time()
        expired = [
            entry for entry in list(self._entries.values()) if self._expired(entry, now)
        ]
        for entry in expired:
            self._evict_entry(entry, reason=CacheMissReason.EVICTED.value)

    def _session_nbytes(self, session_id: str | None) -> int:
        return sum(
            int(entry.held_nbytes)
            for entry in list(self._entries.values())
            if entry.session_id == session_id
        )

    def _session_over_budget(self, session_id: str | None) -> bool:
        """Whether ``session_id`` exceeds ``per_session_max_bytes``.

        A single live-reference lease is exempt from the per-session snapshot
        cap (it exists precisely for a single conversation larger than that cap
        and is governed by ``effective_max_bytes()`` and
        ``_release_stale_session_leases``). Multiple entries under one session
        (including anonymous ``session_id=None`` leases) are summed by
        ``held_nbytes`` so repeated leases cannot accumulate past the cap.
        """
        entries = [
            entry
            for entry in list(self._entries.values())
            if entry.session_id == session_id and not entry.leaves
        ]
        if len(entries) == 1 and entries[0].live_ref_only:
            return False
        return (
            sum(int(entry.held_nbytes) for entry in entries)
            > self.per_session_max_bytes
        )

    def _release_shared_leases(
        self, cache: list[Any], *, keep: SessionBankEntry
    ) -> None:
        """A restore took ``cache``: every other lease on it is void.

        The taker will trim and overwrite rows past its restore point, so no
        other entry may keep serving from the same buffers. The entries stay
        (they keep their recurrent anchors for inheritance), only their
        references go, exactly like a consumed lease.
        """

        for other in list(self._entries.values()):
            if other is keep:
                continue
            if other.cache_ref is cache:
                other.release_live_refs()
        # The taker writes its next rows into these buffers in place, and a
        # second reader would turn that write into a copy of the whole chat.
        # The older states leave their recurrent state and logits with the
        # taken one, which hands them to the prefill as its checkpoints. In a
        # group's pages they stay: the taker's rows are copied out of there.
        readers = [
            other
            for other in list(self._entries.values())
            if other is not keep and other.rows is not None and other.rows is keep.rows
        ] if not any(map(_in_a_groups_pages, cache)) else []
        if keep.live_ref_only and all(
            other.prefix_len < keep.prefix_len
            and not self._is_donor_held(other.token_ids)
            for other in readers
        ):
            for other in readers:
                self._leave_checkpoint(other, keep)
                keep_logits = self._transfer_superseded_state(keep, other)
                self._evict_entry(
                    other, reason="rows_taken_by_next_turn", keep_logits=keep_logits
                )
        self._charge_shared_once(keep.session_id)

    @staticmethod
    def _leave_checkpoint(entry: SessionBankEntry, keep: SessionBankEntry) -> None:
        """Give ``keep`` the recurrent state at the end of an older state of its chat."""

        position = entry.prefix_len
        if not entry.has_recurrent or any(
            int(record[0]) == position for record in keep.gdn_boundaries
        ):
            return
        if entry.live_ref_only:
            if entry.cache_ref is None:
                return
            snapshot = snapshot_untrimmable_cache(entry.cache_ref)
        else:
            attention = set(entry.attention_layers)
            snapshot = CacheSnapshot(
                states=tuple(
                    None if index in attention else state
                    for index, state in enumerate(entry.cache_snapshot.states)
                ),
                meta_states=tuple(
                    None if index in attention else state
                    for index, state in enumerate(entry.cache_snapshot.meta_states)
                ),
            )
        record = (position, snapshot, entry.hidden)
        keep.gdn_boundaries = sorted(
            [*keep.gdn_boundaries, record], key=lambda item: int(item[0])
        )
        keep.lease_aux_nbytes += _snapshot_nbytes(snapshot) + _tree_nbytes(entry.hidden)

    def return_lease(
        self,
        runtime: Any,
        *,
        token_ids: list[int] | tuple[int, ...],
        cache: list[Any],
        mtp_history_cache: Any | None,
        anchor: tuple[int, CacheSnapshot, Any],
        kv_offset: int,
        mtp_offset: int | None,
        source: SessionBankEntry,
        boundaries: Any = (),
    ) -> SessionBankEntry | None:
        """Bank a lease again when the prefill that took it stops early.

        A one-copy lease is its conversation's only copy, and a warm prefill
        takes it. A prefill that stops part-way (a client cancel, a
        postcommit that yields to the next request, an error) used to drop it
        with the request, and the next turn re-read the whole conversation
        (the copying store kept a snapshot beside every lease, which hid
        this). The lease comes back as an entry for the tokens it was
        restored at (``token_ids``, its restore point), with the recurrent
        ``anchor`` recorded there and the attention and draft-history offsets
        of that point: the cache may have run past it, and a restore rewinds
        it (``_lease_advance``). The entry keeps ``source``'s identity. It has
        no logits, so it serves only prompts that extend it. Returns None for
        a cache the one-copy store does not keep.
        """

        if not _one_copy_cache(cache):
            return None
        position = int(anchor[0])
        if position != len(token_ids):
            raise ValueError("a returned lease's anchor must sit at its own length")
        kept = [
            record for record in (boundaries or ())
            if int(record[0]) < position
        ]
        _has_v3_stamp = (
            source.execution_profile_digest is not None
            or source.kv_layout is not None
            or source.compute_mode is not None
            or f"{_FINGERPRINT_KEY_SCHEMA}=" in str(source.policy_fingerprint or "")
        )
        entry = self.put(
            runtime=runtime,
            token_ids=list(token_ids),
            cache=cache,
            logits=None,
            hidden=anchor[2],
            hidden_variant=source.hidden_variant,
            keep_live_ref=True,
            session_id=source.session_id,
            template_hash=source.template_hash,
            mtp_history_policy=source.mtp_history_policy,
            draft_head_identity=source.draft_head_identity,
            policy_fingerprint=source.policy_fingerprint,
            trunk_fingerprint=source.trunk_fingerprint,
            bank_schema_version=(
                source.bank_schema_version if _has_v3_stamp else None
            ),
            execution_profile_digest=source.execution_profile_digest,
            kv_layout=source.kv_layout,
            compute_mode=source.compute_mode,
            mtp_history_cache_ref=mtp_history_cache,
            snapshot_epoch=position,
            mtp_snapshot_epoch=position if mtp_history_cache is not None else None,
            gdn_boundaries=[*kept, anchor],
            pinned_boundaries=sorted(
                int(p)
                for p in (getattr(source, "pinned_boundary_positions", None) or ())
                if 0 < int(p) <= position
            )
            or None,
            rotatable_pinned_boundaries=sorted(
                int(p)
                for p in (getattr(source, "rotatable_pinned_positions", None) or ())
                if 0 < int(p) <= position
            )
            or None,
            boundary_aux_state={
                int(k): v
                for k, v in (getattr(source, "boundary_aux_state", None) or {}).items()
                if 0 < int(k) <= position
            }
            or None,
            lease_kv_offset=int(kv_offset),
            lease_mtp_offset=mtp_offset,
        )
        if entry is not None:
            entry.extension_only = True
        return entry

    def _entry_is_usable_donor(self, entry: SessionBankEntry) -> bool:
        """Whether ``entry`` is currently usable as a live restore donor."""
        if entry.live_ref_only:
            if entry.cache_ref is None:
                return False
            if _lease_rewind_anchor(entry) is None:
                return False
            if not _cache_ref_trimmable_to(entry.cache_ref, entry.prefix_len):
                return False
            mtp_ref = getattr(entry, "mtp_history_cache_ref", None)
            if mtp_ref is not None and not _cache_ref_trimmable_to(
                mtp_ref, _lease_mtp_rows(entry)
            ):
                return False
        if _live_entry_missing_mtp_state(entry):
            return False
        if (
            entry.mtp_snapshot_epoch is not None
            and int(entry.mtp_snapshot_epoch) != int(entry.snapshot_epoch)
        ):
            return False
        return True

    def _replacement_covers_victim(
        self,
        container: SessionBankEntry,
        victim: SessionBankEntry,
        *,
        allow_transfer_logits: bool = True,
    ) -> bool:
        """Whether ``container`` can equivalently serve every restore that
        ``victim`` serves, including recurrent boundaries, shifted/committed
        draft history, boundary hidden states, seed logits, and draft rings."""
        if container is victim:
            return False
        if victim.live_ref_only and victim.cache_ref is None:
            return True
        if victim.cache_ref is not None and victim.cache_ref is container.cache_ref:
            return True
        if not self._entry_is_usable_donor(container):
            return False
        if not _begins_with(container, victim):
            return False
        if _entry_identity(victim) != _entry_identity(container):
            return False
        if int(getattr(container, "restore_floor_tokens", 0) or 0) > victim.prefix_len:
            return False
        strictly_longer = container.prefix_len > victim.prefix_len
        needs_recurrent = bool(victim.has_recurrent or container.has_recurrent)
        covering_end_boundary: Any | None = None
        if needs_recurrent:
            if victim.gdn_boundary_loader is not None:
                return False
            victim_pinned = set(getattr(victim, "pinned_boundary_positions", None) or ())
            if getattr(victim, "pinned_preamble", False):
                victim_pinned.add(victim.prefix_len)
            required_points = {
                victim.prefix_len,
                *(int(r[0]) for r in (victim.gdn_boundaries or ())),
                *victim_pinned,
            }
            for point in required_points:
                if point == container.prefix_len:
                    continue
                boundary = container.recurrent_boundary_at_or_below(point)
                if (
                    boundary is None
                    or int(boundary[0]) != point
                    or not _snapshot_structurally_valid(boundary[1])
                ):
                    return False
                if point == victim.prefix_len:
                    covering_end_boundary = boundary
        # Shifted / committed draft history coverage.
        victim_has_mtp = _entry_has_committed_mtp_history(
            victim
        ) and not _live_entry_missing_mtp_state(victim)
        if victim_has_mtp:
            if not _entry_has_committed_mtp_history(
                container
            ) or _live_entry_missing_mtp_state(container):
                return False
            mtp_trim = _mtp_trim_tokens_for_entry(container, victim.prefix_len)
            if mtp_trim is None or not _mtp_history_rewindable_to(
                container, victim.prefix_len
            ):
                return False
            if container.live_ref_only and container.mtp_history_cache_ref is not None:
                if not _cache_ref_trimmable_by(
                    container.mtp_history_cache_ref,
                    _mtp_lease_advance(container) + int(mtp_trim),
                ):
                    return False
            # Verify the surviving donor retains a nonempty usable draft window
            # after rewinding to victim.prefix_len (supports legitimate shorter
            # nonempty windows while refusing a rewind that leaves 0 rows).
            victim_mtp_rows = _entry_mtp_rows(victim)
            container_mtp_rows = _entry_mtp_rows(container)
            if (
                victim_mtp_rows is not None
                and victim_mtp_rows > 0
                and container_mtp_rows is not None
                and (container_mtp_rows - int(mtp_trim)) <= 0
            ):
                return False
            if needs_recurrent and strictly_longer:
                if (
                    covering_end_boundary is None
                    or len(covering_end_boundary) <= 2
                    or covering_end_boundary[2] is None
                ):
                    return False
        if (
            victim.hidden is not None
            and needs_recurrent
            and strictly_longer
            and (
                covering_end_boundary is None
                or len(covering_end_boundary) <= 2
                or covering_end_boundary[2] is None
            )
        ):
            return False
        # Seed logits & boundary_logits coverage.
        if victim.logits is not None and strictly_longer:
            if not _has_valid_boundary_logits(container, victim.prefix_len):
                can_transfer = (
                    allow_transfer_logits
                    and container.boundary_logits is None
                    and (not needs_recurrent or covering_end_boundary is not None)
                )
                if not can_transfer:
                    return False
        victim_bl = getattr(victim, "boundary_logits", None)
        if victim_bl is not None and len(victim_bl) >= 2 and victim_bl[1] is not None:
            v_pos = int(victim_bl[0])
            if not _has_valid_boundary_logits(container, v_pos):
                can_transfer_bl = (
                    allow_transfer_logits
                    and container.boundary_logits is None
                    and victim.logits is None
                    and (
                        not needs_recurrent
                        or (
                            (b_bl := container.recurrent_boundary_at_or_below(v_pos))
                            is not None
                            and int(b_bl[0]) == v_pos
                        )
                    )
                )
                if not can_transfer_bl:
                    return False
        # Block-draft context ring coverage at victim.prefix_len.
        victim_aux = getattr(victim, "boundary_aux_state", None)
        if isinstance(victim_aux, dict):
            end_aux = victim_aux.get(victim.prefix_len)
            if isinstance(end_aux, Mapping) and end_aux.get("block_draft_ring") is not None:
                c_aux = getattr(container, "boundary_aux_state", None)
                c_end_aux = c_aux.get(victim.prefix_len) if isinstance(c_aux, dict) else None
                if isinstance(c_end_aux, Mapping) and c_end_aux.get("block_draft_ring") is not None:
                    pass
                elif c_end_aux is not None:
                    # Existing non-ring aux dict occupies the slot.
                    return False
        return True

    def _any_other_resident_covers(
        self,
        victim: SessionBankEntry,
        *,
        preferred: SessionBankEntry | None = None,
    ) -> SessionBankEntry | None:
        if preferred is not None and preferred is not victim:
            if self._entries.get(preferred.token_ids) is preferred and self._replacement_covers_victim(
                preferred, victim
            ):
                return preferred
        for cand in list(self._entries.values()):
            if cand is victim or cand is preferred:
                continue
            if self._replacement_covers_victim(cand, victim):
                return cand
        return None

    def _transfer_victim_logits_if_needed(
        self, target: SessionBankEntry, victim: SessionBankEntry
    ) -> bool:
        """Carry ``victim``'s seed logits onto ``target.boundary_logits`` when
        needed so ``target`` can serve exact-length restores at ``victim.prefix_len``."""
        if target.boundary_logits is not None or target.prefix_len <= victim.prefix_len:
            return False
        src_pos: int | None = None
        src_logits: Any = None
        if victim.logits is not None:
            src_pos = victim.prefix_len
            src_logits = victim.logits
        else:
            v_bl = getattr(victim, "boundary_logits", None)
            if v_bl is not None and len(v_bl) >= 2 and v_bl[1] is not None:
                src_pos = int(v_bl[0])
                src_logits = v_bl[1]
        if src_pos is None or src_logits is None:
            return False
        if target.has_recurrent and not any(
            int(r[0]) == src_pos for r in (target.gdn_boundaries or ())
        ):
            return False
        target.boundary_logits = (src_pos, src_logits)
        delta = _tree_nbytes(src_logits)
        if target.live_ref_only:
            target.lease_aux_nbytes = max(0, int(target.lease_aux_nbytes) + delta)
        else:
            target.nbytes = max(0, int(target.nbytes) + delta)
        return True

    def _transfer_superseded_state(
        self, container: SessionBankEntry, victim: SessionBankEntry
    ) -> bool:
        """Transfer seed logits, pins, rotatable pins, boundary aux, and hits from
        ``victim`` onto its covering ``container``. Returns ``keep_logits``."""
        transferred_logits = self._transfer_victim_logits_if_needed(container, victim)
        entry_pinned = set(getattr(victim, "pinned_boundary_positions", None) or ())
        if getattr(victim, "pinned_preamble", False):
            entry_pinned.add(victim.prefix_len)
        entry_rotatable = set(getattr(victim, "rotatable_pinned_positions", None) or ())
        if entry_pinned:
            for p in entry_pinned:
                if (
                    0 < int(p) <= container.prefix_len
                    and _restorable_boundary(container.token_ids, int(p))
                    and (
                        not container.has_recurrent
                        or any(int(r[0]) == int(p) for r in container.gdn_boundaries)
                    )
                ):
                    container.pinned_boundary_positions.add(int(p))
                    container._pinned_prefix_digests[int(p)] = token_prefix_hash(
                        container.token_ids[: int(p)]
                    )
        if entry_rotatable:
            for p in entry_rotatable:
                pos = int(p)
                if (
                    0 < pos <= container.prefix_len
                    and pos not in container.pinned_boundary_positions
                    and _restorable_boundary(container.token_ids, pos)
                    and (
                        not container.has_recurrent
                        or any(int(r[0]) == pos for r in container.gdn_boundaries)
                    )
                ):
                    container.rotatable_pinned_positions.add(pos)
        entry_aux = getattr(victim, "boundary_aux_state", None)
        if isinstance(entry_aux, dict):
            donor_freed = (
                int(victim.lease_aux_nbytes)
                if victim.live_ref_only and victim.cache_ref is container.cache_ref
                else int(victim.held_nbytes)
            )
            max_bytes = self.effective_max_bytes()
            for raw_pos, aux_val in entry_aux.items():
                pos = int(raw_pos)
                if (
                    0 < pos <= container.prefix_len
                    and pos not in container.boundary_aux_state
                    and aux_val
                ):
                    delta = _tree_nbytes(aux_val)
                    released = donor_freed
                    if _inkling_ring(aux_val):
                        released = victim.held_nbytes
                        freed = (
                            released if victim.session_id == container.session_id else 0
                        )
                        projected = (
                            self._session_nbytes(container.session_id) + delta - freed
                        )
                        if projected > self.per_session_max_bytes:
                            continue
                        if self.checkpoint_budget_bytes is not None:
                            used = sum(
                                record_nbytes(r) for r in container.gdn_boundaries
                            )
                            used += _tree_nbytes(container.boundary_aux_state)
                            if used + delta > self.checkpoint_budget_bytes:
                                continue
                    projected_total = self.total_nbytes + delta - released
                    if delta > 0 and projected_total > max_bytes:
                        continue
                    container.boundary_aux_state[pos] = _clone_boundary_aux(aux_val)
                    if container.live_ref_only:
                        container.lease_aux_nbytes = max(
                            0, int(container.lease_aux_nbytes) + delta
                        )
                    else:
                        container.nbytes = max(0, int(container.nbytes) + delta)
        if victim.session_id == container.session_id:
            self._inherit_entry_hits(container, victim)
        else:
            self._sync_entry_hits(victim)
        return bool(
            transferred_logits
            or (
                container.boundary_logits is not None
                and container.boundary_logits[1] is victim.logits
            )
        )

    def _release_stale_session_leases(self, newest: SessionBankEntry) -> None:
        """Retire obsolete same-session leases while respecting active borrower
        holds and equivalent restore coverage for sole usable donors."""

        session_id = newest.session_id
        if not session_id:
            return
        stale = [
            entry
            for entry in list(self._entries.values())
            if entry is not newest
            and entry.live_ref_only
            and entry.session_id == session_id
        ]
        newest_is_resident = self._entries.get(newest.token_ids) is newest
        for entry in stale:
            is_consumed_or_same_cache = (
                entry.cache_ref is None or entry.cache_ref is newest.cache_ref
            )
            extends_entry = (
                newest.prefix_len > entry.prefix_len
                and _begins_with(newest, entry)
            )
            # Active borrower hold: preserve the selected donor state until the
            # borrower releases, then re-evaluate coverage and transfer state
            # before completing deferred retirement cleanly.
            if self._is_donor_held(entry.token_ids):
                if is_consumed_or_same_cache or not extends_entry:
                    self._defer_donor_retirement(
                        entry,
                        reason="superseded_session_lease",
                        routine=is_consumed_or_same_cache,
                        requires_cover=False,
                        preferred_target=newest if newest_is_resident else None,
                    )
                else:
                    cover = self._any_other_resident_covers(entry, preferred=newest)
                    if cover is not None:
                        self._defer_donor_retirement(
                            entry,
                            reason="superseded_session_lease",
                            routine=True,
                            requires_cover=True,
                            preferred_target=cover,
                        )
                continue
            cover_target: SessionBankEntry | None = None
            keep_logits = False
            if not is_consumed_or_same_cache and extends_entry and self._entry_is_usable_donor(entry):
                # Distinct live cache extended by ``newest`` on the same session:
                # only retire when ``newest`` (or another resident entry)
                # equivalently covers ``entry``'s restore points, seed logits,
                # and shifted draft history; otherwise ``entry`` is the sole
                # usable donor for its prefix and must remain available.
                cover_target = self._any_other_resident_covers(entry, preferred=newest)
                if cover_target is None:
                    continue
                keep_logits = self._transfer_superseded_state(cover_target, entry)
            elif (
                newest.live_ref_only
                and newest.boundary_logits is None
                and entry.cache_ref is newest.cache_ref
                and entry.logits is not None
                and _begins_with(newest, entry)
                and any(int(r[0]) == entry.prefix_len for r in newest.gdn_boundaries)
            ):
                newest.boundary_logits = (entry.prefix_len, entry.logits)
                newest.lease_aux_nbytes += _tree_nbytes(entry.logits)
                keep_logits = True
            if cover_target is None:
                if newest_is_resident:
                    self._inherit_entry_hits(newest, entry)
                else:
                    self._sync_entry_hits(entry)
            is_routine_handoff = is_consumed_or_same_cache or (
                extends_entry and cover_target is not None
            )
            if is_routine_handoff:
                self._retire_superseded_lease(entry, keep_logits=keep_logits)
            else:
                self._evict_entry(entry, reason="superseded_session_lease")

    def _retire_superseded_lease(
        self, entry: SessionBankEntry, *, keep_logits: bool = False
    ) -> None:
        """Retire a superseded same-session lease without logging a false eviction."""
        entry.eviction_reason = "superseded_session_lease"
        self._sync_entry_hits(entry)
        if self._entries.pop(entry.token_ids, None) is None:
            for key, value in list(self._entries.items()):
                if value is entry:
                    self._entries.pop(key, None)
                    break
        self._release_unbounded_block_draft_rings_for(entry=entry)
        if not self._release_evicted_entry_payload(entry, keep_logits=keep_logits):
            if not self._persistence_active_for(entry):
                entry.release_live_refs()
        entry.shared_nbytes = 0
        self._charge_shared_once(entry.session_id)
        self.lease_handoffs += 1

    def _supersede_contained_prefixes(self, tokens: tuple[int, ...]) -> None:
        """Evict RAM entries that are strict token-prefixes of a new entry.

        Agent sessions bank one entry per round, and each round's canonical
        transcript strictly extends the last — measured 2026-07-04: a single
        OpenCode conversation held 13/16 RAM slots (20.6 of 24 GB), a third of
        them strict prefixes of a newer entry. Multitasking across projects
        then churned every other project out of RAM ("sometimes I see a long
        prefill"). A container entry dominates its contained prefixes for
        every restore shape (exact hits trim; boundary-true restores pick a
        boundary <= the matched point), so the contained entries are pure
        redundancy — but only when the restore-compat identity (model,
        template, policy fingerprint, MTP policy, draft head, hidden variant)
        matches; a differing fingerprint can serve requests the container
        cannot. The SSD cold tier is untouched: superseded prefixes remain
        restorable from disk.
        """
        container = self._entries.get(tokens)
        if container is None:
            return
        if container.live_ref_only:
            # A consumed live-reference shell cannot stand in for any entry;
            # an active live-reference lease supersedes strictly shorter
            # live-reference leases (including across anon-* session IDs)
            # without erasing reusable durable snapshots.
            if container.cache_ref is None:
                return
        elif container.has_recurrent and not (
            container.gdn_boundaries or container.gdn_boundary_loader is not None
        ):
            # Without recurrent boundaries a durable container cannot serve
            # sub-prefix restores, so contained durable entries still add coverage.
            return
        victims = [
            entry
            for key, entry in list(self._entries.items())
            if key != tokens
            and entry.prefix_len < len(tokens)
            and (entry.session_id == container.session_id or entry.session_id not in self.read_along_parents)
            and _begins_with(container, entry)
            and (
                (
                    entry.live_ref_only
                    and entry.cache_ref is not container.cache_ref
                    and not getattr(entry, "pinned_preamble", False)
                    and (
                        not entry.session_id
                        or _is_anon_session_id(entry.session_id)
                        or entry.session_id == container.session_id
                    )
                )
                if container.live_ref_only
                else (entry.live_ref_only or entry.cache_ref is None)
            )
            and _entry_identity(entry) == _entry_identity(container)
        ]
        for entry in victims:
            # Never blindly exempt anon-* or same-session leases from restore
            # coverage: verify equivalent coverage (recurrent boundaries,
            # shifted draft history, hidden_last, seed logits, draft rings) and
            # respect active borrower holds before retiring any live donor.
            if not self._replacement_covers_victim(container, entry):
                continue
            if self._is_donor_held(entry.token_ids):
                self._defer_donor_retirement(
                    entry,
                    reason="superseded_by_longer_prefix",
                    routine=False,
                    requires_cover=True,
                    preferred_target=container,
                )
                continue
            keep_logits = self._transfer_superseded_state(container, entry)
            self._evict_entry(
                entry,
                reason="superseded_by_longer_prefix",
                keep_logits=keep_logits,
                cancel_queued_persistence=True,  # the longer one is saved, with all this one has
            )

    def _insert_entry(
        self, entry: SessionBankEntry, *, supersede: bool = True
    ) -> None:
        """Store ``entry`` in RAM and enforce lease, supersede, retention, and budget rules."""
        tokens = entry.token_ids
        existing = self._entries.get(tokens)
        if (
            existing is not None
            and existing is not entry
            and (self._is_donor_held(tokens) or (
                existing.session_id != entry.session_id and existing.session_id in self.read_along_parents
            ))
            and self._entry_is_usable_donor(existing)
        ):
            # Keep an actively held donor resident and intact through borrower
            # transfer so a same-key write (e.g. from another session lacking
            # committed draft history) can never displace it.
            return
        self._seed_entry_hits_on_insert(tokens, entry)
        self._entries[tokens] = entry
        self._hold_rows_once(entry)
        self._charge_shared_once(entry.session_id)
        self._release_stale_session_leases(entry)
        if supersede:
            self._supersede_contained_prefixes(tokens)
        self._enforce_session_entry_retention(
            entry.session_id, protected_tokens=tokens
        )
        self._evict_if_needed(protected_tokens=tokens)

    def _points_held_once(
        self, tokens: tuple[int, ...], records: list[Any], compatible: Callable[[SessionBankEntry], bool]
    ) -> list[Any]:
        """``records`` of a chat being saved, with the recurrent states that other chats keep for the same tokens.

        Agents that begin alike each read the end of what they share, and each kept a state of its own for that place:
        64 MB on the 35B for every one of them. The point at the end of ``tokens`` is this chat's own state and stays.
        """

        wanted = {int(record[0]): at for at, record in enumerate(records) if int(record[0]) < len(tokens)}
        for entry in reversed(list(self._entries.values())):
            common = None  # asked once a chat: agents of one kind have their points at the same numbers
            for theirs in entry.gdn_boundaries or ():
                if (at := wanted.get(int(theirs[0]))) is None:
                    continue
                (place, state, hidden), theirs = records[at], (*theirs, None)[:3]
                if theirs[1] is not state:
                    if common is None:
                        common = shared_prefix_len(tokens, entry.token_ids)
                    if common < place or (hidden is not None and theirs[2] is None) or not compatible(entry):
                        continue
                records[at] = theirs
                del wanted[place]
            if not wanted:
                break
        return records

    def _hold_rows_once(self, newest: SessionBankEntry) -> None:
        """Let every state of ``newest``'s chat read its rows from one buffer.

        With several agents each turn left two states behind, the prompt's
        snapshot and the answer's lease, each with buffers of its own, and the
        three newest of either kind stay: one 23,487-token chat was held six
        times (23 December 2026). The states differ in what is small, the
        recurrent state, logits and hidden; the rows of a shorter one are the
        first rows of a longer one. They become views of the longest state's
        buffers here and the old buffers go. An answer that ends beside other
        agents leaves its rows in the group's pages; the older states of its
        chat then hold the first of those pages. Every entry keeps its key and
        its checkpoints and serves the restores it served before.

        A prompt's lease is never read by others this way: its answer is
        written into the same buffers, and MLX and the compiled steps copy a
        buffer that somebody else holds before they write.
        """

        session_id = newest.session_id
        if not session_id or self._entries.get(newest.token_ids) is not newest:
            return
        chat = sorted(
            (
                entry
                for entry in list(self._entries.values())
                if entry.session_id == session_id
                and entry.attention_layers == newest.attention_layers
                and entry.rows is not None
                and (not entry.live_ref_only or entry.cache_ref is not None)
                and entry.cache_snapshot_prefix_len is None
                and _entry_identity(entry) == _entry_identity(newest)
            ),
            key=lambda entry: entry.prefix_len,
            reverse=True,
        )
        width = newest.prefix_len
        head = next(
            (
                entry
                for entry in chat
                if entry.at_rest and entry.token_ids[:width] == newest.token_ids
            ),
            None,
        )
        if head is None or not head.attention_layers:
            return
        head_states: tuple[list[Any], list[Any]] | None = None
        same_history = {id(head.rows)}
        for entry in chat:
            size = entry.prefix_len
            if entry is head or size >= head.prefix_len or entry.rows is head.rows:
                continue
            # A prompt being answered keeps its buffers: its next step writes into them.
            if not entry.at_rest:
                continue
            # Two states on one buffer are prefixes of one history, so the
            # longer one's comparison answers for the shorter.
            if id(entry.rows) not in same_history:
                if head.token_ids[:size] != entry.token_ids:
                    continue
                same_history.add(id(entry.rows))
            if entry.live_ref_only and (
                _kv_lease_advance_strict(entry) != 0
                or _mtp_lease_advance_strict(entry) != 0
                or any(
                    getattr(entry.cache_ref[index], "_spec_stack", None)
                    for index in entry.attention_layers
                )
            ):
                continue
            if head_states is None:
                head_states = _attention_states(head)
            head_rows, head_draft = head_states
            own_rows, own_draft = _attention_states(entry)
            rows = [
                _first_rows(longer, shorter, head.prefix_len, size)
                for longer, shorter in zip(head_rows, own_rows)
            ]
            if any(state is None for state in rows):
                continue
            draft = [
                _first_draft_rows(longer, shorter, head.prefix_len, size)
                for longer, shorter in zip(head_draft, own_draft)
            ]
            if len(draft) != len(own_draft) or any(state is None for state in draft):
                draft = []  # a draft history that began again elsewhere keeps its own rows
            self._read_rows_from(entry, head.rows, rows, draft)

    def rows_are_in_pages(
        self, entry: SessionBankEntry, keep: Callable[[int, Any], Any | None]
    ) -> bool:
        """The answer to ``entry``'s prompt is being written, and the prompt's
        rows are in the pages of its group too. The saved prompt, and every
        older state that reads the same buffers, reads those pages from here
        on, and the buffers go: five agents had each of their chats in memory
        twice while they wrote, 11 GB on the 35B (26 December 2026).

        ``keep(layer, saved, rows)`` is the group's hold on the first ``rows``
        rows of one attention layer, of which ``saved`` is a second copy, or
        None when it has no page to spare. Then all stays. The draft
        history's layers are asked for as ~0, ~1 and so on; it stays by
        itself when the group has none.
        """

        if (
            self._entries.get(entry.token_ids) is not entry
            or entry.live_ref_only
            or entry.rows is None
            or entry.cache_snapshot_prefix_len is not None
        ):
            return False

        def hold(layer: int, state: Any, rows: int) -> Any | None:
            plain = isinstance(state, (tuple, list)) and len(state) == 4 and state[2] is not None
            return keep(layer, state, rows) if plain and rows and _saved_rows(state) == rows else None

        trunk, draft = _attention_states(entry)
        holds = [hold(index, state, entry.prefix_len) for index, state in zip(entry.attention_layers, trunk)]
        if any(kept is None for kept in holds):
            return False
        return self._read_the_running_chat(
            entry, holds, [hold(~index, state, _saved_rows(state)) for index, state in enumerate(draft)]
        )

    def rows_wait_with_their_chat(
        self, entry: SessionBankEntry, chat: Sequence[Any], drafts: Sequence[Any] = ()
    ) -> None:
        """Memory is short, and the chat that writes on from ``entry`` waits
        with its rows, ``chat`` and the draft history ``drafts``, still in its
        group's pages. Nobody writes there now, so all that is saved of these
        rows reads the chat's own, and leaves the pages with them: once, not
        a second time for the bank.
        """

        if self._entries.get(entry.token_ids) is not entry or entry.rows is None or entry.live_ref_only:
            return
        saved, history = _attention_states(entry)
        layers = [chat[index] for index in entry.attention_layers]
        if not all(map(_in_a_groups_pages, layers)):
            return
        if not all(map(_in_a_groups_pages, drafts)):
            drafts = ()
        self._read_the_running_chat(
            entry,
            [_first_rows(own, state, int(own.offset), entry.prefix_len) for own, state in zip(layers, saved)],
            [
                _first_draft_rows(own, state, int(own.offset) + 1 + getattr(drafts[0], "_mtplx_mtp_position_base", 0), entry.prefix_len)
                for own, state in zip(drafts, history)
            ],
        )

    def _read_the_running_chat(
        self, entry: SessionBankEntry, holds: list[Any | None], history: list[Any | None]
    ) -> bool:
        """``entry``, and the older states on its buffers, read ``holds`` from here on, one for each attention layer,
        and ``history``, the draft history's."""

        if not holds or any(hold is None for hold in holds):
            return False
        if any(hold is None for hold in history):
            history = []
        old, pages = entry.rows, _tree_nbytes(holds) + _tree_nbytes(history)
        rows = HistoryRows(pages, payer=id(entry), in_pages=pages)

        def first_of(first: Callable[..., Any | None], kept: list[Any], own: list[Any], tokens: int) -> list[Any]:
            views = [first(hold, state, entry.prefix_len, tokens) for hold, state in zip(kept, own)]
            return views if len(views) == len(own) and all(view is not None for view in views) else []

        for state in [other for other in list(self._entries.values()) if other.rows is old]:
            own, own_history = _attention_states(state)
            if state is entry:
                trunk, draft = holds, history
            else:
                trunk = first_of(_first_rows, holds, own, state.prefix_len)
                draft = first_of(_first_draft_rows, history, own_history, state.prefix_len)
            if not trunk:
                continue
            # A draft history that cannot come along stays in the buffer these states share already.
            left = 0 if draft else max(0, state.rows_nbytes - _tree_nbytes(own))
            self._read_rows_from(state, rows, trunk, draft)
            state.rows_nbytes += left
            if state is entry:
                rows.nbytes += left
        self._charge_shared_once(entry.session_id)
        return True

    @staticmethod
    def _read_rows_from(
        entry: SessionBankEntry,
        shared: HistoryRows,
        rows: list[Any],
        draft: list[Any],
    ) -> None:
        # Views are made here and read later, by a restore or by the SSD writer. Either may run
        # on another thread, and a stream belongs to the thread that made it.
        mx.eval(
            [
                leaf
                for state in (*rows, *draft)
                if not _in_a_groups_pages(state)
                for leaf in state
                if leaf is not None
            ]
        )
        shared_nbytes = _tree_nbytes(rows) + _tree_nbytes(draft)
        if draft and entry.live_ref_only and entry.mtp_history_cache_ref is not None:
            _point_layers_at(entry.mtp_history_cache_ref, range(len(draft)), draft)
        elif draft:
            entry.mtp_history_snapshot = replace(
                entry.mtp_history_snapshot, states=tuple(draft)
            )
        if entry.live_ref_only:
            _point_layers_at(entry.cache_ref, entry.attention_layers, rows)
            entry.lease_pinned_nbytes = _live_cache_nbytes(
                entry.cache_ref
            ) + _live_cache_nbytes(entry.mtp_history_cache_ref)
        else:
            states = list(entry.cache_snapshot.states)
            for index, state in zip(entry.attention_layers, rows):
                states[index] = state
            entry.cache_snapshot = replace(entry.cache_snapshot, states=tuple(states))
            # A live reference beside the snapshot is the old buffers.
            entry.release_live_refs()
            # Pages are counted whole, and ``nbytes`` counts the rows alone.
            shared_nbytes = min(shared_nbytes, entry.rows_nbytes)
        entry.rows, entry.rows_nbytes = shared, shared_nbytes

    def _charge_shared_once(self, session_id: str | None) -> None:
        """Charge what the states of one chat hold together to the newest of
        them: its buffers of attention rows and the recurrent checkpoints a
        turn inherits from the one before."""

        if not session_id:
            return
        charged: set[int] = set()
        for entry in reversed(list(self._entries.values())):
            if entry.session_id != session_id:
                continue
            shared = 0
            if entry.rows is not None and (
                not entry.live_ref_only or entry.cache_ref is not None
            ):
                if id(entry.rows) in charged:
                    shared += int(entry.rows_nbytes)
                else:
                    charged.add(id(entry.rows))
                    entry.rows.payer = id(entry)
                    shared -= max(0, int(entry.rows.nbytes) - int(entry.rows_nbytes))
            for record in entry.gdn_boundaries or ():
                if id(record[1]) in charged:
                    shared += _snapshot_nbytes(record[1])
                else:
                    charged.add(id(record[1]))
            entry.shared_nbytes = shared

    def _enforce_session_entry_retention(
        self, session_id: str | None, *, protected_tokens: tuple[int, ...]
    ) -> None:
        """Keep only the newest-K RAM entries per session (see
        _per_session_max_entries). Enforces the cap across durable snapshots
        and across live-reference leases independently so a single live lease
        can still coexist with durable checkpoints while neither bucket can
        accumulate unbounded entries.
        """
        cap = self.per_session_max_entries
        if not session_id or cap <= 0:
            return
        for is_live_ref in (False, True):
            entries = [
                entry
                for entry in list(self._entries.values())
                if entry.session_id == session_id
                and bool(entry.live_ref_only) is is_live_ref
            ]
            if len(entries) <= cap:
                continue
            refcounts = _pinned_boundary_refcounts(list(self._entries.values()))
            held_donors = self.protected_donor_keys()
            # Prefer evicting redundant/unusable entries first, then entries
            # without committed draft history, before evicting a sole committed
            # donor — while still capping total entries at ``cap``.
            redundant_ids: set[int] = set()
            usable_committed_ids: set[int] = set()
            for cand in entries:
                usable = self._entry_is_usable_donor(cand)
                if not usable or any(
                    other is not cand and self._replacement_covers_victim(other, cand)
                    for other in entries
                ):
                    redundant_ids.add(id(cand))
                if (
                    usable
                    and _entry_has_committed_mtp_history(cand)
                    and not _live_entry_missing_mtp_state(cand)
                ):
                    usable_committed_ids.add(id(cand))
            entries.sort(
                key=lambda entry: (
                    entry.token_ids == protected_tokens,
                    entry.token_ids in held_donors,
                    id(entry) not in redundant_ids,
                    id(entry) in usable_committed_ids,
                    *_entry_pinned_priority(entry, refcounts),
                    entry.last_access_s,
                    entry.created_at_s,
                ),
                reverse=True,
            )
            survivors = entries[:cap]
            for entry in entries[cap:]:
                if self._is_donor_held(entry.token_ids):
                    self._defer_donor_retirement(
                        entry, reason="session_entry_retention", routine=False
                    )
                    continue
                keep_logits = False
                for survivor in survivors:
                    if (
                        self._entries.get(survivor.token_ids) is survivor
                        and self._replacement_covers_victim(survivor, entry)
                    ):
                        keep_logits = self._transfer_superseded_state(survivor, entry)
                        break
                self._evict_entry(
                    entry,
                    reason="session_entry_retention",
                    keep_logits=keep_logits,
                )

    def _shed_boundaries_to_fit(
        self,
        boundaries: list[tuple[int, CacheSnapshot, Any]],
        entry_nbytes: int,
        budget: int | None = None,
        *,
        pinned_positions: Sequence[int] | set[int] | frozenset[int] | None = None,
    ) -> tuple[list[tuple[int, CacheSnapshot, Any]], int, int]:
        """Drop boundary records until the entry fits ``budget`` (by default
        its per-session budget).

        Returns ``(kept, nbytes, shed_count)``. ``kept`` keeps the input's
        ascending-position ordering, so callers see the same shape they passed.

        Unpinned records are dropped FURTHEST-FROM-THE-TAIL first. When
        ``pinned_positions`` is supplied (e.g. a pinned ``system + tools``
        boundary), pinned records are spared until every unpinned record has
        been shed; if the entry still exceeds ``budget``, pinned records are
        then shed furthest-from-tail first so the entry can fit without OOM.
        """

        budget = int(self.per_session_max_bytes if budget is None else budget)
        pinned_set = (
            {int(p) for p in pinned_positions}
            if pinned_positions
            else set()
        )
        sizes = [
            _snapshot_nbytes(record[1]) + _tree_nbytes(record[2])
            for record in boundaries
        ]
        total = int(entry_nbytes)
        kept = list(boundaries)
        kept_sizes = list(sizes)
        shed = 0
        # kept/kept_sizes are sorted ascending by position (put normalizes
        # them), so the lowest unpinned index is furthest from the tail.
        while kept and total > budget:
            if pinned_set:
                drop_idx = next(
                    (
                        idx
                        for idx, rec in enumerate(kept)
                        if int(rec[0]) not in pinned_set
                    ),
                    0,
                )
            else:
                drop_idx = 0
            total -= kept_sizes.pop(drop_idx)
            kept.pop(drop_idx)
            shed += 1
        return kept, int(total), int(shed)

    def _newest_extending_entry(
        self, tokens: tuple[int, ...] | None
    ) -> SessionBankEntry | None:
        """The newest banked entry that STRICTLY extends ``tokens``.

        Insertion recency wins, deliberately NOT length -- a longer but older
        branch of a diverged transcript is not the branch the client is on.
        ``self._entries`` is an insertion-ordered dict, so ``reversed()`` walks
        newest-first.

        Returns None when the gate is off, so the whole rule costs one boolean
        read on the default path.
        """

        if not self.protect_newest_extending or not tokens:
            return None
        width = len(tokens)
        for key, entry in reversed(list(self._entries.items())):
            if len(key) > width and key[:width] == tokens:
                return entry
        return None

    def _drop_order(self) -> Callable[[SessionBankEntry], tuple[Any, ...]]:
        """What memory lets go of first: an older state of a chat that has a newer one, then the chat of an agent
        whose main chat went on without it, then the others by age. A main chat is as recent as the newest of its
        agents, and what every new chat begins with goes last."""

        entries, active = list(self._entries.values()), self._active_session_ids()
        refcounts = _pinned_boundary_refcounts(entries)
        used = self._last_used(entries)
        agents: dict[str, float] = {}
        for sid, at in used.items():
            if (main := _main_session(sid)) != sid:
                agents[main] = max(agents.get(main, 0.0), at)

        def order(entry: SessionBankEntry) -> tuple[Any, ...]:
            sid = entry.session_id or ""
            main = _main_session(sid)
            return (
                *_entry_pinned_priority(entry, refcounts),
                0 if self._has_a_newer_state(entry) else 1 if _is_finished_agent(sid, used) else 2,
                sid in active and not _is_anon_session_id(sid),
                max(entry.last_access_s, agents.get(sid, 0.0)),
                main == sid,
                -entry.held_nbytes,
                entry.created_at_s,
            )

        return order

    def _last_used(self, entries: Iterable[SessionBankEntry]) -> dict[str, float]:
        """When each chat was used last."""

        since = time.time() - time.monotonic()
        used = {sid: since + at for sid, at in list(self._session_last_active.items())}
        for entry in entries:
            if sid := entry.session_id:
                used[sid] = max(used.get(sid, 0.0), entry.last_access_s)
        return used

    def finished_agents(self) -> list[str]:
        """The chats of agents that are done, once the SSD has them or need not have them. Any thread may ask.

        Each takes 1 to 4 GB on the 35B, and a client starts agent after agent: until 3.2 they stayed until the store
        was full or the Mac short of memory. An agent that is called again after all comes back from the SSD, in about a
        second at 60,000 tokens; one that gave its report is not written, and stays longer instead (``LONG_REST_S``).
        The last chat that holds what every new agent begins with stays."""

        staying, now, held = list(self._entries.values()), time.time(), self.protected_donor_keys()
        used, done = self._last_used(staying), []
        for sid in {entry.session_id for entry in staying if entry.session_id}:
            if sid in self.read_along_parents:
                continue
            if now - used[sid] < FINISHED_AGENT_S or not _is_finished_agent(sid, used):
                continue
            refcounts = _pinned_boundary_refcounts(staying)
            chat = [entry for entry in staying if entry.session_id == sid]
            if any(
                entry.token_ids in held
                or self._persistence_active_for(entry)
                or any(_entry_pinned_priority(entry, refcounts))
                for entry in chat
            ):
                continue
            if all(
                self._has_a_newer_state(entry)
                or self.entry_is_durable(entry)
                or now - used[sid] >= LONG_REST_S and self._needs_no_copy(entry)
                for entry in chat
            ):
                done.append(sid)
                staying = [entry for entry in staying if entry.session_id != sid]
        return done

    def let_finished_agents_go(self) -> int:
        """Take them out of memory, on the model's thread like everything else that is not urgent. Returns how many
        states went."""

        done = set(self.finished_agents())
        chats = [entry for entry in list(self._entries.values()) if entry.session_id in done]
        for entry in chats:
            self._evict_entry(entry, reason="agent_finished", cancel_queued_persistence=True)
        return len(chats)

    def _has_a_newer_state(self, entry: SessionBankEntry) -> bool:
        """Whether the chat went on from ``entry``: a later state of it holds nine tenths of these tokens."""

        return bool(entry.session_id) and any(
            other.session_id == entry.session_id
            and other.created_at_s > entry.created_at_s
            and (other.cache_ref is not None or not other.live_ref_only)
            and shared_prefix_len(other.token_ids, entry.token_ids) >= 0.9 * entry.prefix_len
            for other in list(self._entries.values())
        )

    def _only_copy(self, entry: SessionBankEntry) -> bool:
        """Whether a chat would have to be read again if memory let go of ``entry`` now, and the SSD can still have it."""

        tier = self.cold_tier
        return (
            self.cold_enqueue_dispatch is not None
            and bool(getattr(tier, "enabled", False))
            and not entry.save_refused
            and entry.prefix_len >= tier.min_prefix_tokens
            and (not entry.live_ref_only or self._live_ref_can_spill(entry))
            and not self._has_a_newer_state(entry)
            and not self._needs_no_copy(entry)
            and not self.entry_is_durable(entry)
        )

    def note_answer(self, session_id: str | None, *, final: bool) -> None:
        """A chat's answer has ended. ``final``: it calls no tool. For an agent that is its report."""

        if session_id and _main_session(session_id) != session_id:
            (self._reported.add if final else self._reported.discard)(session_id)

    def _needs_no_copy(self, entry: SessionBankEntry) -> bool:
        """Whether the SSD need not have this chat: an agent's that gave its report, once the SSD has what the next agent
        begins with. On the 35B such a chat is 0.3 to 1.3 GB, and nobody goes on from it as a rule."""

        return entry.session_id in self._reported and self._beginnings_saved.issuperset(entry._pinned_prefix_digests.values())

    def _let_go(self, entry: SessionBankEntry, *, reason: str, cancel_queued_persistence: bool = False) -> bool:
        """Take ``entry`` out of memory, and return whether it is gone. The only copy of a chat goes once the SSD has
        it (:meth:`_saved`). Until then it serves its chat as before, and a chat that comes back in time keeps it."""

        if self._only_copy(entry):
            entry.leaving = (reason, entry.last_access_s)
            self._next_save_look = 0.0
            self._wake_saver()
            return False
        self._evict_entry(entry, reason=reason, cancel_queued_persistence=cancel_queued_persistence)
        return True

    def stop_waiting_for_the_ssd(self) -> int:
        """Memory cannot wait any longer: what was to leave once it is written goes now."""

        leaving = [
            entry for entry in list(self._entries.values())
            if entry.leaves and entry.session_id not in self.read_along_parents
        ]
        for entry in leaving:
            self._evict_entry(entry, reason=entry.leaving[0], cancel_queued_persistence=True)
        if leaving:
            self._give_pages_back()
        return len(leaving)

    @property
    def leaving_nbytes(self) -> int:
        return sum(
            entry.held_nbytes for entry in list(self._entries.values())
            if entry.leaves and entry.session_id not in self.read_along_parents
        )

    def _evict_if_needed(self, *, protected_tokens: tuple[int, ...] | None = None) -> None:
        freed_live_ref_bytes, memory_short = 0, False
        reason = CacheMissReason.EVICTED.value

        def let_go(entry: SessionBankEntry) -> None:
            nonlocal freed_live_ref_bytes
            lease_nbytes = int(entry.held_nbytes) if entry.live_ref_only and entry.cache_ref is not None else 0
            if self._let_go(entry, reason=reason):
                freed_live_ref_bytes += lease_nbytes

        try:
            while True:
                candidates = [entry for entry in list(self._entries.values()) if not entry.leaves]
                if len(candidates) > self.max_entries:
                    pass
                elif sum(entry.held_nbytes for entry in candidates) > (limit := self.effective_max_bytes()):
                    if limit < int(self.max_bytes) and self.page_pools is not None:
                        # The Mac's memory sets the limit. Pages the groups can spare go before any chat does, and
                        # those of a chat that goes count as gone from here on.
                        self.page_pools.ask_pages_back()
                        if not memory_short:
                            memory_short = True
                            continue
                else:
                    candidates = [entry for entry in candidates if self._session_over_budget(entry.session_id)]
                    if not candidates:
                        return

                candidates = [entry for entry in candidates if entry.session_id not in self.read_along_parents]
                held_donors = self.protected_donor_keys()
                unprotected = [
                    entry
                    for entry in candidates
                    if (protected_tokens is None or entry.token_ids != protected_tokens)
                    and entry.token_ids not in held_donors
                ]
                if unprotected:
                    candidates = unprotected
                else:
                    # Only protected_tokens and/or actively held donors remain:
                    # never evict an active borrower hold; only evict an
                    # oversized lone non-held entry.
                    non_held = [
                        entry for entry in candidates if entry.token_ids not in held_donors
                    ]
                    if len(non_held) == 1:
                        entry = non_held[0]
                        if (
                            entry.nbytes > self.per_session_max_bytes
                            or entry.nbytes > self.max_bytes
                        ):
                            let_go(entry)
                            continue
                    return
                order = self._drop_order()
                victim = min(candidates, key=order)
                terminal = self._newest_extending_entry(protected_tokens)
                if terminal is not None and victim is terminal and len(candidates) > 1:
                    # Protected-terminal rule (see _protected_terminal_enabled):
                    # the shorter fallback being published must not be what evicts
                    # the newest terminal extending it. Order only -- if the
                    # terminal is the LAST candidate standing it is still evicted,
                    # because the budget has to be met and refusing here would
                    # spin this loop forever.
                    self.protected_rejections += 1
                    victim = min((entry for entry in candidates if entry is not terminal), key=order)
                let_go(victim)
        finally:
            if memory_short:
                self._give_pages_back()
            _clear_mlx_cache_after_lease_eviction(freed_live_ref_bytes)

    def shrink_to_bytes(
        self,
        target_bytes: int,
        *,
        reason: str = "memory_pressure",
        protect_active: bool = False,
        protect_keys: Any = None,
        protected_donor_keys: Any = None,
        protect_session_ids: Any = None,
        cancel_queued_persistence: bool = True,
    ) -> int:
        """Let entries go (``_drop_order``) until what stays fits the target.

        The memory-pressure guard calls this when macOS reports system-wide
        pressure (issue #144: a 64 GB Mac swapping 60 GB while the bank sat
        on its full budget). Returns the number of entries gone; the only copy
        of a chat follows once the SSD has it (``_let_go``).

        ``protect_active=True`` (the dynamic-ceiling caller) protects active
        named sessions — the bank may stay above the target rather than
        evicting a named session mid-run (2026-08-28 receipt: a 93k session's
        bank was walked to 0 bytes mid-request, TTFT 54-57 s after). When
        filtering out active sessions leaves zero victims while over budget,
        it falls back to evicting oldest ``anon-*`` entries (outside
        ``protect_keys``/``protect_session_ids``) so stale anonymous leases
        cannot trap tens of GB in RAM; ``reason="prefill_admission"`` keeps
        active ``anon-*`` entries for its subsequent write-out release step.
        Real macOS pressure keeps take-anything semantics.

        ``protect_keys`` (entries a prompt is about to restore from, whatever
        session owns them) and ``protect_session_ids`` (sessions generating
        or being released) are never taken: the admission's LRU step used to
        pin only the incoming session, and evicted another idle session's
        entry that was this prompt's restore source (the review of
        9c96dd9c).

        Every caller shrinks to give memory back (the pressure loop's trims,
        the dynamic ceiling, the allocation-failure shed, the admission), so
        each evicted entry's own queued settle and SSD encode are cancelled
        with it (``_evict_entry``); ``cancel_queued_persistence=False`` keeps
        them.
        """

        evicted = 0
        freed_live_ref_bytes = 0
        cancel_failure: QueuedPersistenceCancelError | None = None
        target = max(0, int(target_bytes))
        active = self._active_session_ids()
        keep_keys = {as_token_tuple(key) for key in (protect_keys or ())}
        keep_keys |= {as_token_tuple(key) for key in (protected_donor_keys or ())}
        keep_keys |= set(self.protected_donor_keys())
        keep_sessions = {str(sid) for sid in (protect_session_ids or ()) if sid}
        try:
            while True:
                staying = [(key, entry) for key, entry in list(self._entries.items()) if not entry.leaves]
                if sum(entry.held_nbytes for _key, entry in staying) <= target:
                    break
                eligible = [
                    entry
                    for key, entry in staying
                    if key not in keep_keys
                    and entry.session_id not in self.read_along_parents
                    and not (entry.session_id and entry.session_id in keep_sessions)
                ]
                candidates = eligible
                if protect_active and active:
                    candidates = [
                        entry
                        for entry in eligible
                        if entry.session_id not in active
                    ]
                    if not candidates and reason != "prefill_admission":
                        candidates = [
                            entry
                            for entry in eligible
                            if _is_anon_session_id(entry.session_id)
                        ]
                if not candidates:
                    break
                victim = min(candidates, key=self._drop_order())
                before = len(self._entries)
                victim_live_ref_bytes = (
                    int(victim.held_nbytes)
                    if victim.live_ref_only and victim.cache_ref is not None
                    else 0
                )
                try:
                    if not self._let_go(
                        victim,
                        reason=reason,
                        cancel_queued_persistence=cancel_queued_persistence,
                    ):
                        continue
                except QueuedPersistenceCancelError as exc:
                    # The entry left RAM; its queued job did not. Keep giving
                    # memory back, then report the failure.
                    cancel_failure = cancel_failure or exc
                if len(self._entries) >= before:
                    # Defensive: an entry whose dict key drifted from its
                    # token_ids would make this loop spin forever while
                    # total_nbytes never shrinks (allocating an eviction-log
                    # record per iteration). Should be unreachable — put() keys
                    # strictly by token_ids — but an infinite allocator loop is
                    # never an acceptable failure mode for a pressure responder.
                    break
                freed_live_ref_bytes += victim_live_ref_bytes
                evicted += 1
        finally:
            if evicted:
                self._give_pages_back()
            _clear_mlx_cache_after_lease_eviction(freed_live_ref_bytes)
        if cancel_failure is not None:
            cancel_failure.receipt = evicted
            raise cancel_failure
        return evicted

    def restore_plan(
        self,
        prompt_tokens: list[int] | tuple[int, ...] | None,
        *,
        model_path: str | None = None,
        mtp_enabled: bool | None = None,
        hidden_variant: str | None = None,
        template_hash: str | None = None,
        mtp_history_policy: str | None = None,
        draft_head_identity: str | None = None,
        policy_fingerprint: str | None = None,
        trunk_fingerprint: str | None = None,
        bank_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        near_prefix: bool = True,
        require_mtp_history: bool | None = None,
        require_block_draft_ring: bool = False,
        has_runtime_block_draft_ring: bool = False,
        runtime: Any | None = None,
    ) -> dict[str, Any]:
        """What the prompt's restore would read from RAM, by its own rules.

        The restore (generation.restore_or_prefill_prompt_state) tries, in
        order: a near-prefix candidate that restores more than the exact
        prefix, then the exact prefix (``restore``), then, only when the
        exact prefix does not serve, any near-prefix candidate. Each lane
        has its gates: identity and policy
        compatibility, snapshot epochs, a lease not already consumed, the
        draft head's committed history when the policy needs it, and for a
        recurrent entry the newest stored boundary at or below the match
        (``_near_candidate_serves``). The entries of the lanes that would
        run and pass are returned as ``keys`` (reclamation spares every one
        of them, at most two); ``reuse_tokens`` is the most the restore reaches and
        ``source`` the entry that reaches it. RAM only: no SSD lookup, no
        boundary load, no diagnostic state. Identity fields left None match
        anything, which only ever protects more.

        Replaces a token-overlap rule that protected the entry with the
        longest block-rounded common prefix: a longer recurrent entry with
        no usable boundary displaced the valid shorter exact prefix, which
        the release then evicted (the 2026-09-27 review's reproduction).

        An entry idle past ``idle_ttl_s`` is never a source: ``restore`` and
        the near-prefix lookup purge expired entries before matching, so the
        restore cannot read it.
        """

        keys: set[tuple[int, ...]] = set()
        plan: dict[str, Any] = {
            "keys": keys,
            "reuse_tokens": 0,
            "source": None,
            "mode": "none",
        }
        if not prompt_tokens or not self._entries:
            return plan
        tokens = as_token_tuple(prompt_tokens)
        (
            eff_schema_ver,
            eff_profile_digest,
            eff_kv_layout,
            eff_compute_mode,
            eff_policy_fp,
            _strict_v3,
        ) = self._resolve_v3_identity(
            policy_fingerprint=policy_fingerprint,
            bank_schema_version=bank_schema_version,
            execution_profile_digest=execution_profile_digest,
            kv_layout=kv_layout,
            compute_mode=compute_mode,
            for_write=False,
        )
        identity = {
            "model_path": model_path,
            "mtp_enabled": mtp_enabled,
            "hidden_variant": hidden_variant,
            "template_hash": template_hash,
            "mtp_history_policy": mtp_history_policy,
            "draft_head_identity": draft_head_identity,
            "policy_fingerprint": eff_policy_fp,
            "trunk_fingerprint": trunk_fingerprint,
            "bank_schema_version": eff_schema_ver,
            "execution_profile_digest": eff_profile_digest,
            "kv_layout": eff_kv_layout,
            "compute_mode": eff_compute_mode,
        }

        def take(entry: SessionBankEntry, reuse: int, mode: str) -> None:
            keys.add(entry.token_ids)
            if int(reuse) > int(plan["reuse_tokens"]):
                plan["reuse_tokens"] = int(reuse)
                plan["source"] = entry
                plan["mode"] = mode

        now = time.time()
        live = [
            entry
            for entry in list(self._entries.values())
            if not self._expired(entry, now)
        ]
        exact_candidates = sorted(
            (
                entry
                for entry in live
                if len(entry.token_ids) <= len(tokens)
                and shared_prefix_len(tokens, entry.token_ids) == len(entry.token_ids)
            ),
            key=lambda entry: (entry.prefix_len, entry.last_access_s, entry.created_at_s),
            reverse=True,
        )
        exact: SessionBankEntry | None = None
        for cand in exact_candidates:
            if (
                _exact_restore_serves(
                    cand,
                    identity,
                    require_mtp_history=require_mtp_history,
                )
                and (cand.prefix_len < len(tokens) or not cand.extension_only)
                and (
                    not require_block_draft_ring
                    or cand.prefix_len < len(tokens)
                    or (
                        getattr(cand, "logits", None) is not None
                        and (
                            has_runtime_block_draft_ring
                            or _entry_has_block_draft_ring(
                                cand, tokens, runtime=runtime
                            )
                        )
                    )
                )
                and (
                    cand.prefix_len >= len(tokens)
                    or _restorable_boundary(tokens, cand.prefix_len)
                )
            ):
                exact = cand
                break
        exact_len = int(exact.prefix_len) if exact is not None else 0
        exact_serves = exact is not None
        if exact_serves:
            assert exact is not None
            take(exact, exact_len, "exact")
        if not near_prefix or len(tokens) < 2:
            return plan
        knobs = _near_prefix_knobs()
        matches: list[tuple[SessionBankEntry, int]] = []
        for entry in live:
            candidate = _near_prefix_candidate_len(
                entry,
                tokens,
                allow_block_prefix=True,
                allow_equal_length_retry=bool(require_block_draft_ring),
                **knobs,
            )
            if candidate is not None:
                matches.append((entry, candidate))

        def reach(entry: SessionBankEntry, candidate: int) -> int:
            most = min(candidate, len(tokens) - 1) if require_block_draft_ring else candidate
            return _recurrent_restore_point(entry, most) if entry.has_recurrent else most

        # Agents share their beginning with many chats. The one with the checkpoint nearest to where they part comes first.
        matches.sort(key=lambda item: (reach(*item), item[0].prefix_len), reverse=True)
        # First lane: only a candidate that beats the exact prefix (tried
        # when the exact prefix is shorter than the prompt). Last lane: any
        # candidate, reached only when the exact restore does not serve.
        floors: list[int] = []
        if exact_len < len(tokens):
            floors.append(exact_len)
        if not exact_serves:
            floors.append(0 if exact_len < len(tokens) else exact_len)
        for floor in floors:
            for entry, candidate in matches:
                if _near_candidate_serves(
                    entry,
                    candidate,
                    floor=floor,
                    identity=identity,
                    prompt_len=len(tokens),
                    require_mtp_history=require_mtp_history,
                    require_suffix_token=bool(require_block_draft_ring),
                ):
                    take(entry, reach(entry, candidate), "near_prefix")
                    break
        return plan

    def exact_boundary_ram_candidate(
        self,
        prompt_tokens: list[int] | tuple[int, ...],
        *,
        runtime: Any | None = None,
        require_mtp_history: bool | None = None,
        require_no_mtp_history: bool = False,
        **identity: Any,
    ) -> SessionBankEntry | None:
        """Best longer RAM entry restoring ``prompt_tokens`` at its exact boundary
        without suffix prefill, or None when an exact warm RAM entry already serves
        or no longer RAM entry qualifies. RAM only (zero SSD I/O)."""

        n = len(prompt_tokens) if prompt_tokens else 0
        if n < 2:
            return None
        first, last = int(prompt_tokens[0]), int(prompt_tokens[n - 1])
        now = time.time()
        candidates = [
            e for e in list(self._entries.values())
            if e.has_recurrent and len(e.token_ids) > n
            and e.token_ids[0] == first and e.token_ids[n - 1] == last
            and _has_valid_boundary_logits(e, n) and not self._expired(e, now)
            and not (require_no_mtp_history and _entry_has_committed_mtp_history(e))
        ]
        if not candidates:
            return None
        tokens = as_token_tuple(prompt_tokens)
        if not _restorable_boundary(tokens, n):
            return None
        schema, digest, layout, mode, eff_fp, _ = self._resolve_v3_identity(
            policy_fingerprint=identity.get("policy_fingerprint"),
            bank_schema_version=identity.get("bank_schema_version"),
            execution_profile_digest=identity.get("execution_profile_digest"),
            kv_layout=identity.get("kv_layout"),
            compute_mode=identity.get("compute_mode"),
            for_write=False,
        )
        resolved = {
            **{k: identity.get(k) for k in (
                "model_path", "mtp_enabled", "hidden_variant", "template_hash",
                "mtp_history_policy", "draft_head_identity", "trunk_fingerprint",
            )},
            "policy_fingerprint": eff_fp, "bank_schema_version": schema,
            "execution_profile_digest": digest, "kv_layout": layout, "compute_mode": mode,
        }
        exact = self._entries.get(tokens)
        if (
            exact is not None and not self._expired(exact, now)
            and not exact.extension_only and getattr(exact, "logits", None) is not None
            and not (require_no_mtp_history and _entry_has_committed_mtp_history(exact))
            and _exact_restore_serves(exact, resolved, require_mtp_history=require_mtp_history)
        ):
            return None
        boundary_rt = self._resolve_boundary_runtime(runtime, resolved["model_path"])
        check_boundary = getattr(boundary_rt, "can_restore_session_boundary", None)
        for entry in sorted(
            candidates, key=lambda e: (e.last_access_s, e.created_at_s, e.prefix_len), reverse=True
        ):
            if not _near_candidate_serves(
                entry, n, floor=n - 1, identity=resolved, prompt_len=n,
                require_mtp_history=require_mtp_history, require_suffix_token=False,
            ):
                continue
            record = _recurrent_boundary_record(entry, n)
            if record is None or int(record[0]) != n:
                continue
            snap = record[1]
            if (
                n < int(getattr(entry, "restore_floor_tokens", 0) or 0)
                or not _snapshot_structurally_valid(snap, entry.cache_ref if entry.live_ref_only else None)
            ):
                continue
            if entry.live_ref_only:
                rewind = _lease_rewind_anchor(entry)
                if (
                    rewind is None
                    or (rewind is not False and not _snapshot_structurally_valid(rewind[1], entry.cache_ref))
                    or not _cache_ref_trimmable_to(entry.cache_ref, n, snap)
                ):
                    continue
            else:
                snap_states = getattr(entry.cache_snapshot, "states", None)
                if (
                    int(getattr(entry, "cache_snapshot_prefix_len", None) or entry.prefix_len) < n
                    or (
                        isinstance(snap_states, (tuple, list)) and len(snap_states) > 0
                        and (len(snap.states) != len(snap_states) or not any(s is not None for s in snap.states))
                    )
                ):
                    continue
            if boundary_rt is not None and (
                (callable(check_boundary) and not check_boundary(entry, snap))
                or not _session_snapshot_matches_prefix(boundary_rt, snap, n)
            ):
                continue
            if entry.token_ids[:n] == tokens:
                return entry
        return None

    def cycle_boundary_logits_snapshot(
        self,
    ) -> dict[str, tuple[tuple[int, ...], tuple[int, Any]]]:
        """RAM-only map of ``token_hash -> (token_ids, (pos, logits))`` for cycle entries.

        An answer of one word is kept as its prompt alone: the entry's own logits are the prompt's.
        """
        out: dict[str, tuple[tuple[int, ...], tuple[int, Any]]] = {}
        for entry in list(self._entries.values()):
            if entry.mtp_history_policy != "cycle":
                continue
            bl = getattr(entry, "boundary_logits", None) or (entry.prefix_len, entry.logits)
            if isinstance(bl, (tuple, list)) and len(bl) >= 2 and bl[1] is not None:
                out[entry.token_hash] = (entry.token_ids, (int(bl[0]), bl[1]))
        return out

    def restore_source_keys(
        self, protect_tokens: list[int] | tuple[int, ...] | None, **identity: Any
    ) -> set[tuple[int, ...]]:
        """The RAM entries the prompt's restore may read (``restore_plan``)."""

        return set(self.restore_plan(protect_tokens, **identity)["keys"])

    def restore_source_key(
        self, protect_tokens: list[int] | tuple[int, ...] | None, **identity: Any
    ) -> tuple[int, ...] | None:
        """The entry the restore reaches furthest with, or None."""

        source = self.restore_plan(protect_tokens, **identity)["source"]
        return None if source is None else source.token_ids

    def reclaimable_nbytes(
        self,
        *,
        keep_session_ids: Any = (),
        protect_tokens: list[int] | tuple[int, ...] | None = None,
        protect_keys: Any = None,
        protected_donor_keys: Any = None,
    ) -> int:
        """Bytes the bank can give back to one request, at most.

        Excludes busy sessions (``keep_session_ids``), restore sources for
        ``protect_tokens``, explicit ``protect_keys`` / ``protected_donor_keys``,
        internally held active borrower donors, and entries whose payload is
        currently being read by an active SSD writer (whose release is deferred
        until the writer exits). Queued-but-inactive persistence jobs remain
        reclaimable and cancellable under genuine pressure.
        """

        keep = {str(sid) for sid in (keep_session_ids or ()) if sid}
        keep.update(self.read_along_parents)
        protected = set(self.restore_source_keys(protect_tokens)) if protect_tokens else set()
        protected |= {as_token_tuple(key) for key in (protect_keys or ())}
        protected |= {as_token_tuple(key) for key in (protected_donor_keys or ())}
        protected |= set(self.protected_donor_keys())
        total = 0
        for key, entry in list(self._entries.items()):
            if entry.session_id and str(entry.session_id) in keep:
                continue
            if key in protected:
                continue
            if self._persistence_active_for(entry):
                continue
            total += int(entry.held_nbytes)
        return total

    def room_a_next_state_makes(self, session_id: str | None, busy: Iterable[str]) -> int:
        """Bytes that go when the next state of ``session_id`` is kept: its earlier ones, and chats at rest. ``busy``:
        the sessions that are being answered; their states stay."""

        own = self._session_nbytes(session_id) if session_id else 0
        return own + self.reclaimable_nbytes(keep_session_ids={*busy, session_id})

    def has_session_entries(self, session_id: str | None) -> bool:
        """Whether any RAM entry belongs to ``session_id``."""

        if not session_id:
            return False
        return any(
            entry.session_id == session_id for entry in list(self._entries.values())
        )

    def cached_session_ids(self) -> set[str]:
        """Session ids that currently own at least one entry in this RAM bank."""

        return {
            str(entry.session_id)
            for entry in list(self._entries.values())
            if entry.session_id
        }

    def persisting_session_ids(self) -> set[str]:
        """Session ids with queued or active cold-tier persistence work."""

        sids: set[str] = set()
        with self._persistence_pending_lock:
            for entry in self._persistence_active_refs.values():
                if entry.session_id:
                    sids.add(str(entry.session_id))
            for ref in self._persistence_pending.values():
                entry = ref()
                if entry is not None and entry.session_id:
                    sids.add(str(entry.session_id))
        return sids

    def forget_session_metadata(self, session_id: str | None) -> None:
        """Drop per-session RAM diagnostic metadata once a session has no RAM entries."""

        if not session_id:
            return
        sid = str(session_id)
        if self.has_session_entries(sid):
            return
        self._session_hits.pop(sid, None)
        self._reported.discard(sid)
        self._oversized_skips.pop(sid, None)
        self._oversized_warned_sessions.discard(sid)
        self._session_last_active.pop(sid, None)

    def session_entry_keys(self, session_id: str | None) -> list[tuple[int, ...]]:
        """The keys of ``session_id``'s RAM entries."""

        if not session_id:
            return []
        return [
            key
            for key, entry in list(self._entries.items())
            if entry.session_id == session_id
        ]

    def session_coverage_tokens(
        self,
        session_id: str | None,
        prompt_tokens: list[int] | tuple[int, ...],
        *,
        mtp_history_policy: str | None = None,
        require_mtp_history: bool | None = None,
        require_block_draft_ring: bool = False,
        has_runtime_block_draft_ring: bool = False,
        runtime: Any | None = None,
    ) -> int:
        """How much of the prompt this session's RAM entries still cover:
        the longest exact prefix, or the furthest near-prefix restore point.
        A session record keeps its committed tokens after the bank lets go of
        the state behind them; the admission estimate reads this instead."""

        if not session_id or not prompt_tokens:
            return 0
        tokens = as_token_tuple(prompt_tokens)
        knobs = _near_prefix_knobs()
        committed_required = _committed_mtp_history_required(
            mtp_history_policy, require_mtp_history
        )
        best = 0
        for key, entry in list(self._entries.items()):
            if entry.session_id != session_id:
                continue
            if entry.live_ref_only and entry.cache_ref is None:
                continue
            if _live_entry_missing_mtp_state(entry):
                continue
            if (
                entry.mtp_snapshot_epoch is not None
                and int(entry.mtp_snapshot_epoch) != int(entry.snapshot_epoch)
            ):
                continue
            if committed_required and not _entry_has_committed_mtp_history(entry):
                continue
            if len(key) <= len(tokens) and tokens[: len(key)] == key:
                equal_usable = len(key) < len(tokens) or (
                    not entry.extension_only
                    and (
                        not require_block_draft_ring
                        or (
                            getattr(entry, "logits", None) is not None
                            and (
                                has_runtime_block_draft_ring
                                or _entry_has_block_draft_ring(
                                    entry, tokens, runtime=runtime
                                )
                            )
                        )
                    )
                )
                if equal_usable:
                    best = max(best, len(key))
                    continue
                if len(key) == len(tokens) and require_block_draft_ring and len(tokens) >= 2:
                    if entry.has_recurrent:
                        record = _recurrent_boundary_record(entry, len(tokens) - 1)
                        reach = (
                            int(record[0])
                            if record is not None
                            else _recurrent_restore_point(entry, len(tokens) - 1)
                        )
                        if not committed_required or (
                            reach > 0
                            and _committed_mtp_checkpoint_serves(entry, reach, record)
                        ):
                            best = max(best, reach)
                    elif len(tokens) - 1 >= int(
                        getattr(entry, "restore_floor_tokens", 0) or 0
                    ):
                        if not committed_required or _mtp_history_rewindable_to(
                            entry, len(tokens)
                        ):
                            best = max(best, len(tokens) - 1)
                continue
            candidate = _near_prefix_candidate_len(
                entry, tokens, allow_block_prefix=True, **knobs
            )
            if candidate is None:
                continue
            if entry.has_recurrent:
                probe_cap = (
                    min(int(candidate), len(tokens) - 1)
                    if require_block_draft_ring
                    else int(candidate)
                )
                record = _recurrent_boundary_record(entry, probe_cap)
                reach = (
                    int(record[0])
                    if record is not None
                    else _recurrent_restore_point(entry, probe_cap)
                )
                if committed_required and (
                    reach <= 0
                    or not _committed_mtp_checkpoint_serves(entry, reach, record)
                ):
                    continue
            else:
                reach = (
                    min(int(candidate), len(tokens) - 1)
                    if require_block_draft_ring and int(candidate) >= len(tokens)
                    else int(candidate)
                )
                if committed_required and not _mtp_history_rewindable_to(
                    entry, int(candidate)
                ):
                    continue
            best = max(best, reach)
        return int(best)

    def same_conversation_entries(
        self,
        session_id: str | None,
        prompt_tokens: list[int] | tuple[int, ...] | None,
    ) -> list[dict[str, Any]]:
        """This session's entries that hold the same conversation as the
        prompt: in RAM, or out of RAM with their SSD write still queued, and
        sharing at least half of their own tokens with it.

        The prefill admission keeps them through reclamation. A prompt that
        diverges from its session's entry late in the history (a re-encoded
        tool call, a screenshot turn the restore cannot splice) still has
        that entry as the conversation's newest state; clearing it as
        "superseded" turned a 4 GB warm entry into four cold 123K-138K
        prefills on 2026-09-29. An entry that shares less than half of itself
        with the prompt is a rewritten history (agent compaction) and stays
        reclaimable like any other.
        """

        if not session_id or not prompt_tokens:
            return []
        tokens = as_token_tuple(prompt_tokens)
        candidates: list[tuple[SessionBankEntry, bool]] = [
            (entry, True)
            for entry in list(self._entries.values())
            if entry.session_id == session_id
        ]
        candidates.extend(
            (row["entry"], False)
            for row in self._queued_holders()
            if row["entry"].session_id == session_id
        )
        rows: list[dict[str, Any]] = []
        seen: set[int] = set()
        for entry, resident in candidates:
            if id(entry) in seen:
                continue
            seen.add(id(entry))
            length = len(entry.token_ids)
            shared = shared_prefix_len(tokens, entry.token_ids)
            if length <= 0 or shared <= 0 or 2 * shared < length:
                continue
            rows.append(
                {
                    "key": entry.token_ids,
                    "tokens": int(length),
                    "shared_tokens": int(shared),
                    "held_bytes": int(entry.held_nbytes if resident else entry.nbytes),
                    "resident": bool(resident),
                    "durable": self.entry_is_durable(entry),
                    "ssd_write_pending": self._persistence_pending_for(entry),
                }
            )
        return rows

    def _persistence_active_for(self, entry: SessionBankEntry) -> bool:
        """Whether an SSD persistence worker is actively encoding ``entry`` right now."""

        entry_id = id(entry)
        with self._persistence_pending_lock:
            return int(self._persistence_active.get(entry_id, 0)) > 0

    def _persistence_pending_for(self, entry: SessionBankEntry) -> bool:
        """Whether ``entry`` has a queued OR actively running persistence job."""

        key = cold_persistence_key(entry)
        entry_id = id(entry)
        with self._persistence_pending_lock:
            if int(self._persistence_active.get(entry_id, 0)) > 0:
                return True
            entry_ref = self._persistence_pending.get(key)
            if entry_ref is not None and entry_ref() is entry:
                return True
            return any(ref() is entry for ref in self._persistence_pending.values())

    def _release_evicted_entry_payload(
        self, entry: SessionBankEntry, *, keep_logits: bool = False
    ) -> bool:
        """Release an evicted entry's GPU payload, deferring if an SSD writer is active.

        Returns True if the payload was released immediately, False if a queued
        or actively running persistence worker still needs it. When a worker is
        actively reading ``entry``, the release is deferred atomically under
        ``_persistence_pending_lock`` and executed as soon as the last writer
        for ``entry`` exits.
        """

        entry_id = id(entry)
        with self._persistence_pending_lock:
            if int(self._persistence_active.get(entry_id, 0)) > 0:
                prev = self._persistence_deferred_release.get(entry_id)
                merged_keep = bool(keep_logits) if prev is None else (bool(prev[1]) and bool(keep_logits))
                self._persistence_deferred_release[entry_id] = (entry, merged_keep)
                return False
            if any(
                self._persistence_pending_pins.get(k, True) and ref() is entry
                for k, ref in self._persistence_pending.items()
            ):
                return False
        entry.release_evicted_payload(keep_logits=keep_logits)
        return True

    def _awaits_queued_write(self, entry: SessionBankEntry) -> bool:
        """Whether RAM holds the only copy of ``entry`` while its own SSD
        write waits in the idle lane or for its next rows: not published, the
        newest queued write under its key is its own, not already actively
        writing, and either a snapshot or an unadvanced live-reference lease
        whose live cache can still be spilled."""

        if self._persistence_active_for(entry) or self._needs_no_copy(entry):
            return False
        waits = self._persistence_pending_for(entry) or self._is_being_saved(entry)
        if not waits or self.entry_is_durable(entry):
            return False
        if not entry.live_ref_only:
            return True
        return self._live_ref_can_spill(entry)

    def _write_out_before_release(
        self, entry: SessionBankEntry, *, reason: str, last_way_out: bool = False
    ) -> bool:
        """Write ``entry`` to the SSD cache now, on the caller's (model-owner)
        thread, before a release lets it go. Returns whether it is published.

        The release would otherwise cancel the entry's queued write and lose
        the conversation: the idle lane runs that write only in a quiet
        window, and two clients taking turns on one server leave none, so
        the next turn re-reads the whole conversation (2026-10-10: seven
        idle sessions of 7.5 to 9.9 GB dropped this way, each followed by a
        re-read of 80K to 103K tokens). The write streams through
        ``spill_entry`` whatever the entry's size: one tensor's bytes at a
        time, never the payload staged in RAM, so it adds little to the
        memory the release is about to give back. Live-reference leases
        (one-copy / oversized sessions) derive a lazy COW view just like
        ``run_live_ref_spill``. Admission and last-resort donor writes share a deadline policy. A tier that
        refuses the write (hourly budget, disk room) or stops leaves the
        entry to be dropped as before."""

        admission = last_way_out or reason.startswith("prefill_admission_") or reason == "qwen4_batch_growth"
        budget = _last_way_out_write_max_s(entry) if admission else _release_write_out_max_s(entry)
        grace = min(budget * WRITE_OUT_GRACE_FRACTION, WRITE_OUT_GRACE_CAP_S)
        started = time.perf_counter()

        def failed(outcome: str) -> bool:
            logging.getLogger(__name__).warning(
                "release_write_out outcome=%s reason=%s last_way_out=%s tokens=%d bytes=%d "
                "elapsed_s=%.3f budget_s=%.3f grace_s=%.3f",
                outcome, reason, last_way_out, entry.prefix_len, entry.held_nbytes or entry.nbytes,
                time.perf_counter() - started, budget, grace,
            )
            return False

        tier = self.cold_tier
        spill = getattr(tier, "spill_entry", None) if tier is not None else None
        if not callable(spill) or not getattr(tier, "SUPPORTS_SPILL_DEADLINE", False):
            return failed("unavailable")
        deadline = time.monotonic() + budget + grace

        def should_abort() -> bool:
            return time.monotonic() >= deadline

        outcome = "written"
        error: str | None = None
        rewound = None
        snapshot = None
        mtp_snapshot = None
        target = None
        try:
            target = entry
            if entry.live_ref_only:
                rewound = self._snapshot_live_ref_for_spill(
                    entry,
                    hydrate_boundaries=lambda: entry._ensure_boundaries_loaded(
                        should_abort=should_abort
                    ),
                )
                if rewound is None:
                    return failed("snapshot_unavailable")
                snapshot, mtp_snapshot = rewound
                target = replace(
                    entry,
                    cache_snapshot=snapshot,
                    mtp_history_snapshot=mtp_snapshot,
                    nbytes=int(entry.whole_nbytes or entry.oversized_nbytes),
                    gdn_boundaries=[
                        (at, point_for_writing(entry, at, point, snapshot), hidden)
                        for at, point, hidden in entry.gdn_boundaries
                    ],
                    live_ref_only=False,
                    cache_ref=None,
                    mtp_history_cache_ref=None,
                )
            else:
                # The boundary records are part of the copy (_cold_enqueue_job).
                entry._ensure_boundaries_loaded(should_abort=should_abort)
            stored = bool(
                spill(
                    target,
                    capabilities=_persistence_capabilities(target),
                    raise_on_yield=True,
                    give_up_at_s=deadline,
                )
            )
        except ColdEncodeInterrupted:
            stored, outcome = False, "deadline"
        except Exception as exc:  # noqa: BLE001
            # Any failure leaves the release as it was: the entry is dropped.
            stored, outcome = False, "error"
            error = f"{type(exc).__name__}: {exc}"
        finally:
            rewound = None
            snapshot = None
            mtp_snapshot = None
            target = None
        if stored:
            self._note_saved(entry)
            stored = self.entry_is_durable(entry)
        if not stored and outcome == "written":
            outcome = "refused"
        record = {
            "reason": "release_write_out",
            "release_reason": reason,
            "session_id": entry.session_id,
            "prefix_len": entry.prefix_len,
            "token_hash": entry.token_hash,
            "nbytes": int(entry.nbytes or entry.held_nbytes or 0),
            "outcome": outcome,
            "elapsed_s": round(time.perf_counter() - started, 3),
        }
        if error is not None:
            record["error"] = error
        self.eviction_log.append(record)
        if not stored:
            return failed(outcome)
        return True

    def move_durable_entries_to_ssd(
        self, keys: Any, *, reason: str = "moved_to_ssd", write_first: bool = False
    ) -> dict[str, Any]:
        """Let RAM go of each of these entries the cold tier has published:
        a restore reads it back from disk. An entry not on disk yet stays, and
        no queued write is cancelled. Returns what left RAM.

        ``write_first``: one whose own write still waits is written now. That
        write runs when the engine rests; the request that asks is the reason
        it does not."""

        moved = 0
        held = 0
        longest = 0
        written_out = 0
        for key in keys or ():
            entry = self._entries.get(tuple(key))
            if entry is None or entry.session_id in self.read_along_parents:
                continue
            written = (
                write_first
                and self._awaits_queued_write(entry)
                and self._write_out_before_release(entry, reason=reason)
            )
            if not written and not self.entry_is_durable(entry):
                continue
            held += int(entry.held_nbytes)
            longest = max(longest, len(entry.token_ids))
            self._evict_entry(entry, reason=reason, cancel_queued_persistence=written)
            moved += 1
            written_out += bool(written)
        return {
            "entries": moved,
            "held_bytes": held,
            "written_out": written_out,
            "longest_prefix_tokens": longest,
        }

    def entries_no_disk_can_take_bytes(self, keys: Any) -> int:
        """RAM bytes held by ``keys`` that ``release_entries_no_disk_can_take`` would free."""

        total = 0
        seen: set[int] = set()
        for key in keys or ():
            entry = self._entries.get(tuple(key))
            if entry is None or id(entry) in seen or self.entry_is_durable(entry):
                continue
            if entry.session_id in self.read_along_parents:
                continue
            if self._persistence_pending_for(entry):
                continue
            seen.add(id(entry))
            total += int(entry.held_nbytes)
        return total

    def release_entries_no_disk_can_take(
        self, keys: Any, *, reason: str = "released_no_ssd"
    ) -> dict[str, Any]:
        """Let RAM go of each of these entries that nothing will put on disk.

        An entry the cold tier has not published and holds no queued write
        for (the SSD cache is off, full, or refused it) can never leave RAM
        any other way; kept, it would refuse every request of its
        conversation that does not fit beside it. Returns what was released.
        """

        released = 0
        held = 0
        longest = 0
        for key in keys or ():
            entry = self._entries.get(tuple(key))
            if entry is None or entry.session_id in self.read_along_parents or self.entry_is_durable(entry):
                continue
            if self._persistence_pending_for(entry):
                continue
            held += int(entry.held_nbytes)
            longest = max(longest, len(entry.token_ids))
            self._evict_entry(entry, reason=reason, cancel_queued_persistence=False)
            released += 1
        return {"entries": released, "held_bytes": held, "longest_prefix_tokens": longest}

    def entries_held_bytes(
        self,
        keys: Any,
        *,
        keep_session_ids: Any = (),
    ) -> int:
        """Total RAM bytes held by ``keys`` excluding entries owned by ``keep_session_ids``."""

        kept = {str(sid) for sid in (keep_session_ids or ()) if sid}
        kept.update(self.read_along_parents)
        total = 0
        seen: set[int] = set()
        for key in keys or ():
            entry = self._entries.get(tuple(key))
            if entry is None or id(entry) in seen:
                continue
            if entry.session_id and str(entry.session_id) in kept:
                continue
            seen.add(id(entry))
            total += int(entry.held_nbytes)
        return total

    def release_entries_by_keys(
        self,
        keys: Any,
        *,
        keep_session_ids: Any = (),
        reason: str = "prefill_admission_restore_source",
        write_out_before_release: bool = False,
    ) -> dict[str, Any]:
        """Last-resort RAM release of specific keys before returning HTTP 507.

        Used when every unprotected idle entry has already been reclaimed and
        a protected restore source is holding more RAM than cold prefill adds
        (e.g. a multi-GiB banked conversation matching only a tiny shared
        system prefix). Never evicts entries owned by ``keep_session_ids``
        (in-flight sessions). Optionally writes unwritten entries out to the
        SSD tier (``_release_write_out_max_s``) before freeing RAM.
        """

        kept = {str(sid) for sid in (keep_session_ids or ()) if sid}
        kept.update(self.read_along_parents)
        targets: list[SessionBankEntry] = []
        seen: set[int] = set()
        for key in keys or ():
            entry = self._entries.get(tuple(key))
            if entry is None or id(entry) in seen:
                continue
            if entry.session_id and str(entry.session_id) in kept:
                continue
            seen.add(id(entry))
            targets.append(entry)

        released = 0
        held = 0
        written_out = 0
        longest = 0
        for entry in targets:
            if write_out_before_release and self._awaits_queued_write(entry):
                if self._write_out_before_release(entry, reason=reason):
                    written_out += 1
            if self._entries.get(entry.token_ids) is not entry:
                continue
            held += int(entry.held_nbytes)
            longest = max(longest, len(entry.token_ids))
            self._evict_entry(entry, reason=reason, cancel_queued_persistence=True)
            released += 1
        if released:
            self._give_pages_back()
        return {
            "entries": released,
            "held_bytes": held,
            "written_out": written_out,
            "longest_prefix_tokens": longest,
        }

    def held_by_session(self) -> list[dict[str, Any]]:
        """What each session's RAM entries hold, largest first (the 507's
        holder list and the admission receipt read it)."""

        rows: dict[str, dict[str, Any]] = {}
        for entry in list(self._entries.values()):
            group = entry.session_id or f"anon:{entry.token_hash}"
            row = rows.setdefault(
                group,
                {
                    "session_id": entry.session_id,
                    "entries": 0,
                    "held_bytes": 0,
                    "leases": 0,
                    "live_cache_refs": 0,
                    "longest_prefix_tokens": 0,
                },
            )
            row["entries"] += 1
            row["held_bytes"] += int(entry.held_nbytes)
            row["leases"] += int(bool(entry.live_ref_only))
            row["live_cache_refs"] += int(entry.cache_ref is not None)
            row["longest_prefix_tokens"] = max(
                int(row["longest_prefix_tokens"]), int(entry.prefix_len)
            )
        return sorted(rows.values(), key=lambda row: -int(row["held_bytes"]))

    def _bump_persistence_generation(self, key: str) -> int:
        with self._persistence_pending_lock:
            gen = int(self._persistence_generation.get(key, 0)) + 1
            self._persistence_generation[key] = gen
            return gen

    def persistence_generation(self, entry_or_key: Any) -> int:
        key = (
            str(entry_or_key)
            if isinstance(entry_or_key, str)
            else cold_persistence_key(entry_or_key)
        )
        with self._persistence_pending_lock:
            return int(self._persistence_generation.get(key, 0))

    def _persistence_generation_current(
        self, key: str, generation: int | None
    ) -> bool:
        if generation is None:
            return True
        with self._persistence_pending_lock:
            return int(self._persistence_generation.get(key, 0)) == int(generation)

    def flush_persistence(self, *, timeout_s: float = 30.0) -> bool:
        """Wait for queued/in-flight async persistence jobs and flush SSD writes.

        Never holds ``_persistence_pending_lock`` while waiting on futures or
        calling into ``cold_tier.flush()``, keeping lock ordering acyclic.
        """
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            with self._persistence_pending_lock:
                futures = [
                    fut
                    for fut in list(self._persistence_futures)
                    if not fut.done()
                ]
                in_flight = int(self._persistence_in_flight)
            if not futures and in_flight <= 0:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            if futures:
                fut = futures[0]
                try:
                    fut.result(timeout=min(remaining, 0.25))
                except BaseException:
                    pass
                continue
            with self._persistence_done_cv:
                if self._persistence_in_flight > 0:
                    self._persistence_done_cv.wait(timeout=min(remaining, 0.1))
        tier = self.cold_tier
        flush = getattr(tier, "flush", None) if tier is not None else None
        if callable(flush):
            remaining = max(0.0, deadline - time.monotonic())
            return bool(flush(timeout_s=remaining))
        return True

    def _dispatch_persistence(
        self,
        entry: SessionBankEntry,
        body: Callable[[], Any],
        *,
        key: str | None = None,
        pins: bool = True,
        generation: int | None = None,
        rest_s: float = 0.0,
    ) -> bool:
        """File one idle-lane job for ``entry`` (raises what the dispatcher
        raises): its SSD encode, keyed by ``cold_persistence_key``, or its
        snapshot settle (``key``). The dispatcher keeps only the newest per
        key, and the pending map records which entry that newest job is
        for: every queued job holds its entry's arrays until it runs.
        ``pins`` is False for a job whose body holds no arrays (a live-ref
        spill carries token ids and an epoch); the others carry the entry's
        size as ``pinned_bytes`` for the dispatcher's pending-bytes budget.
        When ``generation`` is provided and no longer matches the key's
        latest generation, the stale dispatch is skipped and returns False.
        The job stays queued for ``rest_s`` before it may run."""

        key = cold_persistence_key(entry) if key is None else str(key)
        if not self._persistence_generation_current(key, generation):
            return False
        # A weak reference: the map and ``pins=False`` jobs must never strongly pin
        # an entry that can be superseded in RAM (live-ref spill jobs carry only
        # token ids and an epoch).
        entry_ref = weakref.ref(entry)
        pinned_entry: SessionBankEntry | None = entry if pins else None
        job_token = object()
        pinned_token_ids = entry.token_ids if pins else None
        pinned_nbytes = (
            int(
                getattr(entry, "held_nbytes", 0)
                or getattr(entry, "oversized_nbytes", 0)
                or getattr(entry, "nbytes", 0)
            )
            if pins
            else 0
        )

        def job() -> Any:
            target = pinned_entry if pinned_entry is not None else entry_ref()
            stale_deferred: tuple[SessionBankEntry, bool] | None = None
            with self._persistence_done_cv:
                # Atomically transfer queued -> writing under lock for THIS exact
                # job token so an async worker can never outrun registration or
                # retire a newer job filed under the same key.
                if self._persistence_pending_token.get(key) is job_token:
                    self._persistence_pending_token.pop(key, None)
                    self._persistence_pending_pins.pop(key, None)
                    self._persistence_pending.pop(key, None)
                    self._persistence_pending_since.pop(key, None)
                if target is None:
                    return False
                target_id = id(target)
                gen_stale = (
                    generation is not None
                    and int(self._persistence_generation.get(key, 0)) != int(generation)
                )
                lease_superseded = (
                    not pins and self._entries.get(target.token_ids) is not target
                )
                if gen_stale or lease_superseded:
                    no_other_holder = (
                        int(self._persistence_active.get(target_id, 0)) <= 0
                        and not any(
                            self._persistence_pending_pins.get(k, True)
                            and ref() is target
                            for k, ref in self._persistence_pending.items()
                        )
                    )
                    if no_other_holder:
                        stale_deferred = self._persistence_deferred_release.pop(
                            target_id, None
                        )
                    stale = True
                else:
                    stale = False
                    self._persistence_in_flight += 1
                    self._persistence_active[target_id] = (
                        int(self._persistence_active.get(target_id, 0)) + 1
                    )
                    self._persistence_active_refs[target_id] = target
            if stale:
                if stale_deferred is not None:
                    deferred_entry, keep_logits = stale_deferred
                    if self._entries.get(deferred_entry.token_ids) is not deferred_entry:
                        deferred_entry.release_evicted_payload(keep_logits=keep_logits)
                return False
            try:
                return body()
            finally:
                deferred: tuple[SessionBankEntry, bool] | None = None
                with self._persistence_done_cv:
                    remaining = int(self._persistence_active.get(target_id, 1)) - 1
                    if remaining > 0:
                        self._persistence_active[target_id] = remaining
                    else:
                        self._persistence_active.pop(target_id, None)
                        self._persistence_active_refs.pop(target_id, None)
                        pending_still = any(
                            self._persistence_pending_pins.get(k, True)
                            and ref() is target
                            for k, ref in self._persistence_pending.items()
                        )
                        if not pending_still:
                            deferred = self._persistence_deferred_release.pop(
                                target_id, None
                            )
                try:
                    if deferred is not None:
                        deferred_entry, keep_logits = deferred
                        if self._entries.get(deferred_entry.token_ids) is not deferred_entry:
                            deferred_entry.release_evicted_payload(
                                keep_logits=keep_logits
                            )
                finally:
                    with self._persistence_done_cv:
                        self._persistence_in_flight = max(
                            0, self._persistence_in_flight - 1
                        )
                        self._persistence_done_cv.notify_all()

        job.coalesce_key = key
        job.rest_s = rest_s
        if pins:
            # Counted against the dispatcher's pending budget only once the
            # bank has let the entry go: while the bank holds it, the job
            # pins nothing extra and cancelling it only loses the SSD copy
            # (a resident main session's persist must survive another
            # session's commit).
            job.pinned_bytes = lambda: (
                0 if self._entries.get(pinned_token_ids) is entry_ref() else pinned_nbytes
            )
        else:
            job.pinned_bytes = 0
        dispatch = self.cold_enqueue_dispatch
        if dispatch is None:
            raise RuntimeError("no idle-lane dispatcher")
        # Register the unique job token BEFORE dispatching so an asynchronous
        # worker that starts immediately sees and retires its exact token, and
        # never gets stranded with a late pending entry after completion.
        with self._persistence_pending_lock:
            if (
                generation is not None
                and int(self._persistence_generation.get(key, 0)) != int(generation)
            ):
                return False
            self._persistence_pending[key] = entry_ref
            self._persistence_pending_token[key] = job_token
            self._persistence_pending_pins[key] = bool(pins)
            self._persistence_pending_since.setdefault(key, time.monotonic())
        try:
            future = dispatch(job)
        except BaseException:
            self._retire_persistence_pending(
                key,
                entry_ref,
                job_token=job_token,
            )
            raise
        # A job the dispatcher drops unrun (its pending-bytes budget, or a
        # newer job under the same key) never reaches its own retirement
        # above: its cancelled future retires it here, only while the map
        # still names this exact job token (the review of 4c9da1ba: 100 sessions
        # through the budget left 99 dead rows behind).
        add_done_callback = getattr(future, "add_done_callback", None)
        if callable(add_done_callback):
            with self._persistence_pending_lock:
                self._persistence_futures.add(future)

            def on_done(done: Any) -> None:
                if done.cancelled():
                    self._retire_persistence_pending(
                        key,
                        entry_ref,
                        job_token=job_token,
                    )
                with self._persistence_done_cv:
                    self._persistence_futures.discard(done)
                    self._persistence_done_cv.notify_all()

            add_done_callback(on_done)
        return True

    def _retire_persistence_pending(
        self,
        key: str,
        entry_ref: "weakref.ref[SessionBankEntry]",
        *,
        job_token: object | None = None,
    ) -> None:
        """Forget ``key``'s pending job if the map still names ``job_token``
        (or ``entry_ref`` when no token is provided); a newer job keeps its row."""

        deferred: tuple[SessionBankEntry, bool] | None = None
        with self._persistence_pending_lock:
            if job_token is not None:
                matches = self._persistence_pending_token.get(key) is job_token
            else:
                matches = self._persistence_pending.get(key) is entry_ref
            if matches:
                self._persistence_pending.pop(key, None)
                self._persistence_pending_token.pop(key, None)
                self._persistence_pending_pins.pop(key, None)
                self._persistence_pending_since.pop(key, None)
            entry = entry_ref()
            if entry is not None:
                entry_id = id(entry)
                no_other_holder = (
                    int(self._persistence_active.get(entry_id, 0)) <= 0
                    and not any(
                        self._persistence_pending_pins.get(k, True) and ref() is entry
                        for k, ref in self._persistence_pending.items()
                    )
                )
                if no_other_holder:
                    deferred = self._persistence_deferred_release.pop(entry_id, None)
        if deferred is not None:
            deferred_entry, keep_logits = deferred
            if self._entries.get(deferred_entry.token_ids) is not deferred_entry:
                deferred_entry.release_evicted_payload(keep_logits=keep_logits)

    def _cancel_queued_persistence(self, released: set[int]) -> tuple[int, set[str]]:
        """Cancel the pending persistence jobs filed for released entries.

        ``released`` holds ``id()`` of the entries a release frees. A key is
        cancelled only when its pending job is for one of them, never for a
        kept sibling's. Cancelling touches only a job that has not started:
        a running encode finishes, and a cold-tier write lands in a temporary
        directory that is renamed into place with its manifest row, so an
        SSD copy is whole or absent. Returns (jobs cancelled, keys cancelled).
        """

        cancel = self.cold_enqueue_cancel
        cancelled = 0
        keys: set[str] = set()
        failures: list[tuple[str, str]] = []
        with self._persistence_pending_lock:
            pending = [
                (k, ref, self._persistence_pending_token.get(k))
                for k, ref in self._persistence_pending.items()
            ]
        for key, entry_ref, job_token in pending:
            entry = entry_ref()
            if entry is None:
                # Nothing holds it: the job ran or was dropped.
                self._retire_persistence_pending(key, entry_ref, job_token=job_token)
                continue
            if id(entry) not in released:
                continue
            if not callable(cancel):
                # Nothing can cancel it: the job keeps the entry's arrays
                # until the idle lane runs it, and stays counted until then.
                continue
            try:
                count = int(cancel(key) or 0)
            except Exception as exc:
                # Still queued, still holding the arrays: it stays tracked,
                # and the caller hears about it.
                error = f"{type(exc).__name__}: {exc}"
                failures.append((key, error))
                self.eviction_log.append(
                    {
                        "reason": "release_persistence_cancel_error",
                        "session_id": entry.session_id,
                        "error": error,
                    }
                )
                continue
            # Cancelled, or no longer queued under the key (it ran, or was
            # dropped): no queued job holds the entry for it any more.
            self._retire_persistence_pending(key, entry_ref, job_token=job_token)
            cancelled += count
            keys.add(key)
        if failures:
            raise QueuedPersistenceCancelError(failures, cancelled=cancelled, keys=keys)
        return cancelled, keys

    def cancel_queued_saves(self) -> int:
        """The cache is being cleared. Each save that waits for a quiet moment holds its chat's rows until then: 1.5 GB
        of two chats on the 35B were still there after a clear."""

        with self._persistence_pending_lock:
            waiting = [entry for ref in self._persistence_pending.values() if (entry := ref()) is not None]
        return self._cancel_queued_persistence({id(entry) for entry in waiting})[0]

    def _queued_holders(self) -> list[dict[str, Any]]:
        """Entries out of RAM that a queued job still holds, one row each."""

        rows: dict[int, dict[str, Any]] = {}
        with self._persistence_pending_lock:
            pending = [
                (
                    k,
                    ref,
                    self._persistence_pending_token.get(k),
                    self._persistence_pending_pins.get(k, True),
                )
                for k, ref in self._persistence_pending.items()
            ]
        for key, entry_ref, job_token, pins_entry in pending:
            entry = entry_ref()
            if entry is None:
                # Nothing holds the entry any more: its job ran or was
                # dropped, so the row is only history.
                self._retire_persistence_pending(key, entry_ref, job_token=job_token)
                continue
            if not pins_entry:
                continue
            if self._entries.get(entry.token_ids) is entry:
                continue
            row = rows.setdefault(id(entry), {"entry": entry, "keys": []})
            row["keys"].append(key)
        return list(rows.values())

    def queued_persistence(self) -> list[dict[str, Any]]:
        """What queued jobs hold for entries no longer in RAM: an entry an
        eviction kept the SSD encode of (budget, supersede), until the idle
        lane runs it. The snapshot's own bytes; a lazy view can pin a larger
        live buffer, which the admission's measurement sees."""

        return [
            {
                "session_id": row["entry"].session_id,
                "prefix_len": int(row["entry"].prefix_len),
                "nbytes": int(
                    row["entry"].held_nbytes
                    or row["entry"].oversized_nbytes
                    or row["entry"].nbytes
                ),
                "keys": sorted(row["keys"]),
                "last_access_s": float(row["entry"].last_access_s),
            }
            for row in self._queued_holders()
        ]

    @property
    def queued_persistence_bytes(self) -> int:
        return int(sum(row["nbytes"] for row in self.queued_persistence()))

    def cancel_queued_persistence(
        self,
        target_bytes: int | None = None,
        *,
        keep_session_ids: Any = (),
        reason: str = "queued_persistence_release",
    ) -> dict[str, Any]:
        """Cancel queued jobs that hold entries already out of RAM, least
        recently used first, until ``target_bytes`` of snapshots are let go
        (all of them for None), never a session in ``keep_session_ids``.
        Each costs that entry's SSD copy: it was no longer in RAM, and its
        encode had not run. Returns what was cancelled."""

        kept = {str(sid) for sid in (keep_session_ids or ()) if sid}
        kept.update(self.read_along_parents)
        target = None if target_bytes is None else max(0, int(target_bytes))
        rows = [
            row
            for row in self._queued_holders()
            if not (row["entry"].session_id and row["entry"].session_id in kept)
        ]
        rows.sort(key=lambda row: float(row["entry"].last_access_s))
        chosen: list[dict[str, Any]] = []
        planned = 0
        for row in rows:
            if target is not None and planned >= target:
                break
            chosen.append(row)
            planned += int(
                row["entry"].held_nbytes
                or row["entry"].oversized_nbytes
                or row["entry"].nbytes
            )
        failure: QueuedPersistenceCancelError | None = None
        try:
            cancelled, keys = self._cancel_queued_persistence(
                {id(row["entry"]) for row in chosen}
            )
        except QueuedPersistenceCancelError as exc:
            failure = exc
            cancelled, keys = exc.cancelled, exc.keys
        # Let go = no queued job holds the entry any more: a failed cancel,
        # or a bank with no canceller, keeps it held and counted.
        still_held = {id(row["entry"]) for row in self._queued_holders()}
        let_go = [row for row in chosen if id(row["entry"]) not in still_held]
        freed = int(
            sum(
                int(
                    row["entry"].held_nbytes
                    or row["entry"].oversized_nbytes
                    or row["entry"].nbytes
                )
                for row in let_go
            )
        )
        for row in let_go:
            self._release_evicted_entry_payload(row["entry"])
        if let_go:
            self._give_pages_back()
        if chosen:
            self.eviction_log.append(
                {
                    "reason": reason,
                    "entries": len(let_go),
                    "held_bytes": freed,
                    "persistence_cancelled": int(cancelled),
                    "persistence_cancel_failures": (
                        len(failure.failures) if failure is not None else 0
                    ),
                }
            )
        result = {
            "entries": len(let_go),
            "held_bytes": freed,
            "persistence_cancelled": int(cancelled),
            "keys": sorted(keys),
            "sessions": [row["entry"].session_id for row in let_go][:16],
        }
        if failure is not None:
            result["persistence_cancel_failures"] = len(failure.failures)
            failure.receipt = result
            raise failure
        return result

    def entry_is_durable(self, entry: SessionBankEntry) -> bool:
        """Whether the cold tier has PUBLISHED this entry (its manifest row
        landed), so a restore finds it on disk. An encode that returned, a
        write still in the writer's queue, or a write that failed are not."""

        tier = self.cold_tier
        published = getattr(tier, "is_published", None) if tier is not None else None
        if not callable(published):
            return False
        try:
            return bool(published(entry))
        except Exception:
            return False

    def release_sessions(
        self,
        target_bytes: int | None,
        *,
        keep_session_ids: Any = (),
        only_session_ids: Any = None,
        protect_tokens: list[int] | tuple[int, ...] | None = None,
        restore_identity: dict[str, Any] | None = None,
        hold_session: Callable[[str], Callable[[], None] | None] | None = None,
        reason: str = "idle_session_release",
        protect_keys: Any = (),
        protected_donor_keys: Any = (),
        write_out_before_release: bool = False,
        durable_only: bool = False,
        max_session_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Release whole sessions' RAM state until ``target_bytes`` is freed.

        ``durable_only`` stops before the first session that has anything
        not published to the cold tier: only conversations a restore can
        read back from disk leave RAM, nothing is dropped (the admission's
        step before it narrows a prefill chunk). ``max_session_bytes`` skips
        a session that holds more than that in RAM.

        The last reclamation step before the server refuses a prompt that
        does not fit. A chosen session gives up every RAM entry it owns
        (durable snapshots, snapshots that also hold a live cache reference,
        live-reference leases), whatever the byte target, so nothing is left
        that advertises a prefix the rest no longer backs. Never a session in
        ``keep_session_ids`` (the caller's in-flight and incoming sessions)
        and never an entry the prompt's restore may read (``restore_plan``
        with ``restore_identity``). Sessions whose every entry the cold tier
        has published go first, least recently used first, so a released
        conversation restores from disk when it comes back; then the rest,
        least recently used first, their entries dropped. An entry not
        published yet loses its queued SSD encode when that job is its own
        (``_cancel_queued_persistence``). With ``write_out_before_release``
        (the memory guard's releases on the model-owner thread: the
        admission's and the prefill shed's, of idle conversations and of the
        request's own siblings) that entry is first written to the SSD cache
        on this thread, streamed one tensor at a time and bounded by
        ``_release_write_out_max_s``, so the conversation restores from disk
        when it comes back instead of being re-read
        (``_write_out_before_release``); a write that fails or runs out of
        time leaves the drop as it was. When a kept entry of the same session
        had its job coalesced away, it is filed again.

        ``hold_session(session_id)`` makes the eviction atomic with request
        ownership: it returns a releaser once the caller holds that session
        (its generation slot), or None when the session is busy and must be
        skipped. ``only_session_ids`` limits the release to those sessions
        (the caller's own conversation, whose non-source entries go last).
        ``protect_keys`` names more entries that stay, in RAM or held by their
        queued SSD write, with that write (the admission's same-conversation
        entries, ``same_conversation_entries``).

        Bytes are the entries' ``held_nbytes``: what the bank believes it
        gives back. The caller re-measures the allocator afterwards; only
        that measurement decides admission. ``target_bytes=None`` releases
        every idle session.
        """

        target = None if target_bytes is None else max(0, int(target_bytes))
        kept = {str(session_id) for session_id in (keep_session_ids or ()) if session_id}
        kept.update(self.read_along_parents)
        only = (
            None
            if only_session_ids is None
            else {str(session_id) for session_id in only_session_ids if session_id}
        )
        plan = self.restore_plan(protect_tokens, **(restore_identity or {}))
        protected_keys: set[tuple[int, ...]] = set(plan["keys"])
        protected_keys.update(as_token_tuple(key) for key in (protect_keys or ()))
        protected_keys.update(as_token_tuple(key) for key in (protected_donor_keys or ()))
        protected_keys.update(self.protected_donor_keys())

        def group_of(entry: SessionBankEntry) -> str:
            return entry.session_id or f"anon:{entry.token_hash}"

        groups: dict[str, list[SessionBankEntry]] = {}
        for key, entry in list(self._entries.items()):
            if entry.session_id and entry.session_id in kept:
                continue
            if only is not None and entry.session_id not in only:
                continue
            groups.setdefault(group_of(entry), []).append(entry)
        # A session's entries out of RAM whose queued settle or SSD encode
        # still holds their arrays: found by the queue, not by the bank's
        # entries (the review of 9c96dd9c: after a chain walk the bank was
        # empty, the encode stayed queued and its snapshot resident).
        queued: dict[str, list[SessionBankEntry]] = {}
        for row in self._queued_holders():
            entry = row["entry"]
            if entry.session_id and entry.session_id in kept:
                continue
            if only is not None and entry.session_id not in only:
                continue
            if entry.token_ids in protected_keys:
                continue
            queued.setdefault(group_of(entry), []).append(entry)
            groups.setdefault(group_of(entry), [])
        durable = {
            id(entry): self.entry_is_durable(entry)
            for members in groups.values()
            for entry in members
        }

        def order_key(group: str) -> tuple[bool, float]:
            members = [e for e in groups[group] if e.token_ids not in protected_keys]
            all_durable = bool(members) and all(durable[id(e)] for e in members)
            if queued.get(group):
                # Its queued writes have not run: nothing of it is on disk yet.
                all_durable = False
            last = max(
                float(e.last_access_s)
                for e in list(groups[group]) + list(queued.get(group, ()))
            )
            return (not all_durable, last)

        released_bytes = 0
        rows: list[dict[str, Any]] = []
        write_out_s = 0.0
        skipped_busy: list[str] = []
        released_ids: set[int] = set()
        released_groups: dict[str, list[SessionBankEntry]] = {}
        for group in sorted(groups, key=order_key):
            if target is not None and released_bytes >= target:
                break
            if durable_only and order_key(group)[0]:
                # Sorted with the wholly published sessions first: the rest
                # would lose state no disk holds.
                break
            members = [
                entry
                for entry in groups[group]
                if entry.token_ids not in protected_keys
                and self._entries.get(entry.token_ids) is entry
            ]
            held_by_queue = list(queued.get(group, ()))
            if not members and not held_by_queue:
                continue
            if max_session_bytes is not None and sum(
                int(entry.held_nbytes) for entry in members
            ) > int(max_session_bytes):
                continue
            session_id = (members or held_by_queue)[0].session_id
            releaser = None
            if hold_session is not None and session_id:
                releaser = hold_session(str(session_id))
                if releaser is None:
                    skipped_busy.append(str(session_id))
                    continue
            try:
                written_out = 0
                if write_out_before_release:
                    # While this release holds the session: no request of it
                    # can start and extend the entry being written.
                    for entry in list(members) + held_by_queue:
                        if not self._awaits_queued_write(entry):
                            continue
                        started = time.perf_counter()
                        if self._write_out_before_release(entry, reason=reason):
                            durable[id(entry)] = True
                            written_out += 1
                        write_out_s += time.perf_counter() - started
                row = {
                    "session_id": session_id,
                    "entries": 0,
                    "held_bytes": 0,
                    "on_ssd_entries": 0,
                    "dropped_entries": 0,
                    "leases": 0,
                    "live_cache_refs": 0,
                    "longest_prefix_tokens": 0,
                    "kept_restore_sources": sum(
                        1 for entry in groups[group] if entry.token_ids in protected_keys
                    ),
                    "queued_persistence_entries": len(held_by_queue),
                    "queued_persistence_bytes": 0,
                    "written_out_entries": written_out,
                }
                for entry in held_by_queue:
                    # Out of RAM already; cancelling its queued jobs (below,
                    # with the released entries') is what frees its arrays.
                    released_ids.add(id(entry))
                    queued_nbytes = int(
                        entry.held_nbytes or entry.oversized_nbytes or entry.nbytes
                    )
                    row["queued_persistence_bytes"] += queued_nbytes
                    released_bytes += queued_nbytes
                for entry in members:
                    if self._entries.get(entry.token_ids) is not entry:
                        continue
                    held = int(entry.held_nbytes)
                    row["entries"] += 1
                    row["held_bytes"] += held
                    row["on_ssd_entries" if durable[id(entry)] else "dropped_entries"] += 1
                    row["leases"] += int(bool(entry.live_ref_only))
                    row["live_cache_refs"] += int(entry.cache_ref is not None)
                    row["longest_prefix_tokens"] = max(
                        int(row["longest_prefix_tokens"]), int(entry.prefix_len)
                    )
                    released_ids.add(id(entry))
                    self._evict_entry(entry, reason=reason)
                    released_bytes += held
                    released_groups.setdefault(group, []).append(entry)
                rows.append(row)
            finally:
                if releaser is not None:
                    releaser()
        cancel_failure: QueuedPersistenceCancelError | None = None
        try:
            persistence_cancelled, cancelled_keys = self._cancel_queued_persistence(
                released_ids
            )
        except QueuedPersistenceCancelError as exc:
            # Finish the release (its evictions stand), then report it.
            cancel_failure = exc
            persistence_cancelled, cancelled_keys = exc.cancelled, exc.keys
        # What a queued job still holds is not given back, whatever the
        # release chose: a failed cancel, or a bank with no canceller.
        still_held = {
            id(row["entry"]): int(
                row["entry"].held_nbytes
                or row["entry"].oversized_nbytes
                or row["entry"].nbytes
            )
            for row in self._queued_holders()
            if id(row["entry"]) in released_ids
        }
        for group_entries in released_groups.values():
            for released_entry in group_entries:
                if id(released_entry) not in still_held:
                    self._release_evicted_entry_payload(released_entry)
        for group_queued in queued.values():
            for queued_entry in group_queued:
                if id(queued_entry) in released_ids and id(queued_entry) not in still_held:
                    self._release_evicted_entry_payload(queued_entry)
        if released_ids:
            self._give_pages_back()
        redispatched = 0
        if cancelled_keys and self.cold_enqueue_dispatch is not None:
            # A kept entry whose own job was coalesced away by the released
            # sibling's newer one gets its durable copy filed again.
            for group in released_groups:
                survivors = [
                    entry
                    for entry in list(self._entries.values())
                    if group_of(entry) == group
                    and cold_persistence_key(entry) in cancelled_keys
                    and not entry.live_ref_only
                    and not self.entry_is_durable(entry)
                ]
                if not survivors:
                    continue
                newest = max(survivors, key=lambda entry: float(entry.created_at_s))
                put_entry = getattr(self.cold_tier, "put_entry", None)
                if not callable(put_entry):
                    continue
                try:
                    # Idle lane only: no synchronous encode on the request
                    # path while the Mac is short of memory.
                    self._dispatch_persistence(
                        newest,
                        lambda entry=newest, put=put_entry: self._cold_enqueue_job(
                            entry, put
                        ),
                    )
                    redispatched += 1
                except Exception as exc:
                    self.eviction_log.append(
                        {
                            "reason": "release_persistence_redispatch_error",
                            "session_id": newest.session_id,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
        for row in rows:
            session_id = row["session_id"]
            if session_id and not self.has_session_entries(session_id):
                # A released session must not keep its activity pin: the
                # pin exists to protect state that is about to be extended.
                self._session_last_active.pop(str(session_id), None)
        if only is not None:
            empty_only = [
                sid for sid in only if sid not in kept and not self.has_session_entries(sid)
            ]
            if empty_only:
                self._release_unbounded_block_draft_rings_for(session_ids=empty_only)
        source = plan["source"]
        still_held_bytes = int(sum(still_held.values()))
        result = {
            "sessions": sorted(rows, key=lambda row: -int(row["held_bytes"])),
            "entries": int(sum(row["entries"] for row in rows)),
            "queued_persistence_entries": int(
                sum(row["queued_persistence_entries"] for row in rows)
            ),
            "queued_persistence_bytes": int(
                sum(row["queued_persistence_bytes"] for row in rows)
            ),
            "held_bytes": int(max(0, released_bytes - still_held_bytes)),
            "queued_persistence_still_held_bytes": still_held_bytes,
            "dropped_entries": int(sum(row["dropped_entries"] for row in rows)),
            "written_out_entries": int(sum(row["written_out_entries"] for row in rows)),
            "write_out_s": round(write_out_s, 3),
            "persistence_cancelled": int(persistence_cancelled),
            "persistence_redispatched": int(redispatched),
            "protected_restore_source_tokens": (
                None if source is None else int(source.prefix_len)
            ),
            "protected_restore_sources": len(protected_keys),
            "skipped_busy_sessions": skipped_busy,
            "kept_sessions": sorted(kept),
        }
        if cancel_failure is not None:
            result["persistence_cancel_failures"] = len(cancel_failure.failures)
            cancel_failure.receipt = result
            raise cancel_failure
        return result

    def shrink_for_admission(
        self,
        target_bytes: int,
        *,
        protect_tokens: list[int] | tuple[int, ...] | None = None,
        reason: str = "prefill_admission_chain",
        protect_keys: Any = None,
        protected_donor_keys: Any = None,
        protect_session_ids: Any = None,
        spare_unsaved: bool = False,
        save_first: Callable[[SessionBankEntry], bool] | None = None,
        patient: bool = False,
        last: Sequence[Collection[tuple[int, ...]]] = (),
    ) -> tuple[int, int]:
        """Escalating eviction for the admission shed (#447).

        Runs only when the pre-prefill projection says the request in front
        of us is likely to die on the sustained-pressure abort, after the
        superseded clear and the ``protect_active`` LRU pass both came up
        short: a deep session's sibling snapshots — forked generations of
        the same conversation whose retokenized histories diverge, so
        ``_supersede_contained_prefixes`` never collapses them — are all
        active-protected there. A 12.6 GiB bank served a 7 GiB deficit
        with zero evictions and the request 507'd.

        Phase 1 walks non-terminal entries (any session keeps its highest
        ``prefix_len`` entry — the one the protected-terminal order guards).
        Phase 2, only if the deficit stands, takes remaining entries in the
        take-anything order of real memory pressure (active sessions last).
        Both phases spare the entries the imminent prompt may restore from
        (``protect_tokens``, validated by ``restore_source_keys``: the exact
        prefix and the best block-restorable entry; an entry that shares one
        token with the prompt is not a restore source), and
        every eviction is RAM-only: the SSD cold tier still restores a walked
        entry, so the worst case is a disk read on some session's next turn,
        not this request's abort. ``protect_keys`` adds the caller's own
        restore plan (validated with the request's identity) and
        ``protect_session_ids`` spares every session that is generating or
        being released: the walk took their snapshots too.
        ``spare_unsaved`` leaves a conversation whose own SSD write is still
        queued to the caller's next step, which writes it out before letting
        it go (``release_sessions``); dropped here it would be read again.
        ``save_first`` names the conversations whose only copy this walk
        writes to the SSD before they go, for a caller that has no such step.
        ``patient`` has them written between the rounds of the answers that
        run, and they go when that is done (``_let_go``).
        ``last`` are groups of keys that go after everything else, one group
        after the other, for a caller whose other way is a refusal: the chats
        that waiting requests begin like (``last_way_out_chats``).
        Returns ``(non_terminal_evicted, terminal_evicted)``.
        """
        target = max(0, int(target_bytes))
        protected_keys = set(self.restore_source_keys(protect_tokens)) if protect_tokens else set()
        protected_keys |= {as_token_tuple(key) for key in (protect_keys or ())}
        protected_keys |= {as_token_tuple(key) for key in (protected_donor_keys or ())}
        protected_keys |= set(self.protected_donor_keys())
        kept = set(protected_keys)
        protected_keys |= {entry.token_ids for keys in last for states in self._whole_chats(keys) for entry in states}
        busy_sessions = {str(sid) for sid in (protect_session_ids or ()) if sid}

        cancel_failures: list[QueuedPersistenceCancelError] = []

        def _walk(candidates_fn, order_key_fn, *, last_way_out: bool = False) -> int:
            evicted = 0
            while self._entries and self.total_nbytes - (self.leaving_nbytes if patient else 0) > target:
                candidates = candidates_fn()
                if not candidates:
                    break
                refcounts = _pinned_boundary_refcounts(list(self._entries.values()))
                durable_by_id = {
                    id(entry): self.entry_is_durable(entry) for entry in candidates
                }
                victim = min(
                    candidates,
                    key=lambda entry: order_key_fn(
                        entry, refcounts, durable_by_id[id(entry)]
                    ),
                )
                before = len(self._entries)
                if save_first is not None and save_first(victim) and self._only_copy(victim):
                    if patient:
                        self._let_go(victim, reason=reason)
                        continue
                    self._write_out_before_release(victim, reason=reason, last_way_out=last_way_out)
                try:
                    self._evict_entry(
                        victim, reason=reason, cancel_queued_persistence=True
                    )
                except QueuedPersistenceCancelError as exc:
                    # Out of RAM, its job still queued: keep walking, report
                    # it at the end.
                    cancel_failures.append(exc)
                if len(self._entries) >= before:
                    break
                evicted += 1
            return evicted

        def _done(non_terminal: int, terminal: int) -> tuple[int, int]:
            if non_terminal or terminal:
                self._give_pages_back()
            if cancel_failures:
                cancel_failures[0].receipt = (non_terminal, terminal)
                raise cancel_failures[0]
            return non_terminal, terminal

        def _spared(entry) -> bool:
            # Busy sessions, entries with an active SSD writer (release would
            # defer until writer exit, matching reclaimable_nbytes), and rows a
            # running answer holds anyway: nothing would come back, and if that
            # answer is stopped its chat would have to be read again. For a
            # caller that waits also what goes once the SSD has it.
            return (
                bool(entry.session_id and entry.session_id in busy_sessions)
                or entry.session_id in self.read_along_parents
                or self._persistence_active_for(entry)
                or entry._chat_writes_on()
                or (patient and entry.leaves)
            )

        def _evictable(entry) -> bool:
            # Never live-ref entries during Phase 1.
            return not _spared(entry) and entry.cache_ref is None and not entry.live_ref_only

        def _evictable_under_deficit(entry) -> bool:
            if _spared(entry) or (spare_unsaved and self._awaits_queued_write(entry)):
                return False
            return _evictable(entry) or entry.live_ref_only

        def _non_terminal_candidates():
            terminal: dict[str, int] = {}
            for entry in list(self._entries.values()):
                lineage = entry.session_id or ""
                if entry.prefix_len > terminal.get(lineage, -1):
                    terminal[lineage] = entry.prefix_len
            return [
                entry
                for key, entry in list(self._entries.items())
                if key not in protected_keys
                and _evictable(entry)
                and entry.prefix_len < terminal.get(entry.session_id or "", -1)
            ]

        non_terminal = _walk(
            _non_terminal_candidates,
            lambda entry, refcounts, is_durable: (
                *_entry_pinned_priority(entry, refcounts),
                not is_durable,
                entry.last_access_s,
                -entry.held_nbytes,
                entry.created_at_s,
            ),
        )
        if self.total_nbytes <= target:
            return _done(non_terminal, 0)

        active = self._active_session_ids()
        terminal_evicted = _walk(
            lambda: [
                entry
                for key, entry in list(self._entries.items())
                if key not in protected_keys and _evictable_under_deficit(entry)
            ],
            lambda entry, refcounts, is_durable: (
                entry.session_id in active,
                *_entry_pinned_priority(entry, refcounts),
                not is_durable,
                entry.last_access_s,
                -entry.held_nbytes,
                entry.created_at_s,
            ),
        )
        for keys in last:
            for states in sorted(
                (chat for chat in self._whole_chats(keys) if not any(_spared(e) or e.token_ids in kept for e in chat)),
                key=lambda chat: (not self.entry_is_durable(chat[-1]), chat[-1].last_access_s),
            ):
                # The older states go first and are not written, the newest one is.
                left = _walk(
                    lambda: [
                        entry
                        for entry in states
                        if self._entries.get(entry.token_ids) is entry
                    ],
                    lambda entry, *_: entry.prefix_len,
                    last_way_out=True,
                )
                terminal_evicted += left
                if left == len(states):
                    self.last_way_out_chats += 1
                    self.last_way_out_unsaved += not self.entry_is_durable(states[-1])
        return _done(non_terminal, terminal_evicted)

    def _whole_chats(self, keys: Iterable[Sequence[int]]) -> list[list[SessionBankEntry]]:
        """The chats ``keys`` belong to, each as all its states that read their rows from the same buffers, the newest last.
        None of these states gives the buffers back alone."""

        asked = [
            entry
            for key in keys
            if (entry := self._entries.get(as_token_tuple(key))) is not None
        ]
        chats: dict[int, list[SessionBankEntry]] = {id(entry.rows or entry): [] for entry in asked}
        for entry in sorted(list(self._entries.values()), key=lambda entry: entry.prefix_len):
            if (chat := chats.get(id(entry.rows or entry))) is not None:
                chat.append(entry)
        return list(chats.values())

    def _evict_entry(
        self,
        entry: SessionBankEntry,
        *,
        reason: str,
        cancel_queued_persistence: bool = False,
        keep_logits: bool = False,
    ) -> None:
        """Take ``entry`` out of RAM. With ``cancel_queued_persistence`` (the
        memory-pressure paths) its own queued settle and SSD encode go too:
        a queued job holds the entry's arrays until the idle lane runs it,
        which it does not while the engine is busy, so an eviction that
        leaves the job frees nothing (the review of 9c96dd9c: after a chain
        walk the bank was empty and the snapshot still resident). Budget and
        supersede evictions keep the job so the SSD tier still gets the
        entry; ``queued_persistence`` accounts for what those jobs hold."""

        entry.eviction_reason = reason
        if entry.session_id in self.read_along_parents:
            return
        self._sync_entry_hits(entry)
        # Read before the references go: this is what the eviction gives back.
        held_nbytes = int(entry.held_nbytes)
        if self._entries.pop(entry.token_ids, None) is None:
            for key, value in list(self._entries.items()):
                if value is entry:
                    self._entries.pop(key, None)
                    break
        self._release_unbounded_block_draft_rings_for(entry=entry)
        # An evicted entry can never be restored from the bank again, but the
        # object can outlive the dict (a finished request's outcome points at
        # it). Without this an "evicted" lease kept its paged KV allocated.
        # Keep live refs intact while an active SSD writer is reading them;
        # the deferred release drops them as soon as the writer exits.
        if not self._persistence_active_for(entry):
            entry.release_live_refs()
        persistence_cancelled = 0
        cancel_error: QueuedPersistenceCancelError | None = None
        if cancel_queued_persistence:
            try:
                persistence_cancelled, _keys = self._cancel_queued_persistence(
                    {id(entry)}
                )
            except QueuedPersistenceCancelError as exc:
                # The entry is out of RAM either way; its job is not.
                persistence_cancelled = exc.cancelled
                cancel_error = exc
        elif self.cold_enqueue_hurry is not None:
            key = cold_persistence_key(entry)
            if (ref := self._persistence_pending.get(key)) is not None and ref() is entry:
                self.cold_enqueue_hurry(coalesce_key=key)  # its save holds the rows until it has run
        if cancel_error is None:
            self._release_evicted_entry_payload(entry, keep_logits=keep_logits)
        entry.shared_nbytes = 0
        self._charge_shared_once(entry.session_id)
        record = {
            "reason": reason,
            "session_id": entry.session_id,
            "prefix_len": entry.prefix_len,
            "token_hash": entry.token_hash,
            "nbytes": entry.nbytes,
            "held_nbytes": held_nbytes,
            "live_ref_only": bool(entry.live_ref_only),
            "last_access_s": entry.last_access_s,
            "persistence_cancelled": int(persistence_cancelled),
            "session_active": bool(
                entry.session_id
                and entry.session_id in self._active_session_ids()
            ),
        }
        if cancel_error is not None:
            record["persistence_cancel_error"] = str(cancel_error)
        self.eviction_log.append(record)
        if cancel_error is not None:
            raise cancel_error


def prefill_target(
    runtime: MTPLXRuntime,
    token_ids: list[int],
    *,
    return_hidden: bool = True,
) -> tuple[list[Any], Any, Any | None, float]:
    """Prefill using the same all-but-last/last-token split as generation."""
    if not token_ids:
        raise ValueError("token_ids must not be empty")
    cache = runtime.make_cache()
    elapsed = 0.0
    if len(token_ids) > 1:
        started = time.perf_counter()
        prefill = runtime.forward_ar(
            mx.array([token_ids[:-1]]),
            cache=cache,
            return_hidden=False,
        )
        mx.eval(prefill)
        elapsed += time.perf_counter() - started

    started = time.perf_counter()
    result = runtime.forward_ar(
        mx.array([[token_ids[-1]]]),
        cache=cache,
        return_hidden=return_hidden,
    )
    if return_hidden:
        logits, hidden_seq = result
        mx.eval(logits, hidden_seq)
        hidden = hidden_seq[:, -1:, :]
    else:
        logits = result
        hidden = None
        mx.eval(logits)
    elapsed += time.perf_counter() - started
    return cache, logits[:, -1, :], hidden, elapsed


def prefill_target_with_session_bank(
    runtime: MTPLXRuntime,
    token_ids: list[int],
    bank: SessionBank,
    *,
    return_hidden: bool = True,
    restore_mode: str = "clone",
) -> tuple[list[Any], Any, Any | None, float, dict[str, Any]]:
    started_total = time.perf_counter()
    restored = bank.restore(runtime, token_ids, mode=restore_mode)
    if restored is None:
        cache, logits, hidden, elapsed = prefill_target(
            runtime,
            token_ids,
            return_hidden=return_hidden,
        )
        return cache, logits, hidden, elapsed, {
            "hit": False,
            "prefix_len": 0,
            "suffix_len": len(token_ids),
        }

    suffix = list(token_ids[restored.entry.prefix_len :])
    if not suffix:
        elapsed = time.perf_counter() - started_total
        return restored.cache, restored.logits, restored.hidden, elapsed, {
            "hit": True,
            "prefix_len": restored.entry.prefix_len,
            "suffix_len": 0,
            "restored_nbytes": restored.restored_nbytes,
            "restore_included_s": elapsed,
            "restore_mode": restore_mode,
        }

    elapsed_suffix = 0.0
    if len(suffix) > 1:
        started = time.perf_counter()
        prefill = runtime.forward_ar(
            mx.array([suffix[:-1]]),
            cache=restored.cache,
            return_hidden=False,
        )
        mx.eval(prefill)
        elapsed_suffix += time.perf_counter() - started

    started = time.perf_counter()
    result = runtime.forward_ar(
        mx.array([[suffix[-1]]]),
        cache=restored.cache,
        return_hidden=return_hidden,
    )
    if return_hidden:
        logits, hidden_seq = result
        mx.eval(logits, hidden_seq)
        hidden = hidden_seq[:, -1:, :]
    else:
        logits = result
        hidden = None
        mx.eval(logits)
    elapsed_suffix += time.perf_counter() - started
    elapsed_total = time.perf_counter() - started_total
    return restored.cache, logits[:, -1, :], hidden, elapsed_total, {
        "hit": True,
        "prefix_len": restored.entry.prefix_len,
        "suffix_len": len(suffix),
        "restored_nbytes": restored.restored_nbytes,
        "suffix_forward_s": elapsed_suffix,
        "restore_and_suffix_s": elapsed_total,
        "restore_mode": restore_mode,
    }


def max_abs_diff(left: Any, right: Any) -> float | None:
    if left is None or right is None:
        return None
    diff = mx.abs(left.astype(mx.float32) - right.astype(mx.float32))
    mx.eval(diff)
    return float(np.max(np.asarray(diff)))
