"""Persistent SSD cold tier for exact SessionBank boundary snapshots."""

from __future__ import annotations

from array import array
import atexit
from bisect import bisect_right
import hashlib
from collections import Counter, OrderedDict, deque
from contextlib import closing, contextmanager, suppress
import json
import logging
import os
import queue
import shutil
import sqlite3
import stat as stat_mod
import tempfile
import threading
import time
import weakref
import zlib
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

from mtplx.cache_state import CacheSnapshot
from mtplx.checkpoint_anchors import system_prompt_checkpoint_enabled
from mtplx.token_ids import TokenTuple, token_id_bytes, token_numbers
from mtplx.token_prefix import common_prefix_len

from .blob_io import StagingBuffer, read_into_many, write_file
from .codec import (
    ColdEncodeInterrupted,
    StagedPayload,
    TreeCodec,
    _dtype_name,
    build_payload_spec,
    decode_gdn_boundaries,
    decode_payload,
    decode_payload_prefix,
    encode_payload,
    encode_staged_payload,
    payload_supports_prefix_decode,
    snapshot_supports_prefix_decode,
    stage_payload,
    tokens_per_file,
)
from .disk_budget import DISK_FLOOR_BYTES, DISK_FULL, DiskBudget, disk_budget
from .reconcile import (
    DEFAULT_COLD_TIER_DIR,
    ReconcileReport,
    connect,
    entry_blob_hashes as _entry_blob_hashes_of,
    manifest_blob_hashes as _manifest_blob_hashes_of,
    manifest_entry_dirs as _manifest_entry_dirs_of,
    prune_empty_parents as _prune_empty_parents_of,
    reconcile_store,
)


logger = logging.getLogger(__name__)


def _collect_payload_arrays(
    value: Any, arrays: list[Any], seen: set[int], mx_array_type: type
) -> None:
    if value is None:
        return
    if isinstance(value, mx_array_type):
        obj_id = id(value)
        if obj_id not in seen:
            seen.add(obj_id)
            arrays.append(value)
        return
    if isinstance(value, CacheSnapshot):
        _collect_payload_arrays(value.states, arrays, seen, mx_array_type)
        _collect_payload_arrays(value.meta_states, arrays, seen, mx_array_type)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _collect_payload_arrays(item, arrays, seen, mx_array_type)
        return
    if isinstance(value, dict):
        for item in value.values():
            _collect_payload_arrays(item, arrays, seen, mx_array_type)


def _eval_payload_trees(*trees: Any) -> None:
    """Force-evaluate every MLX array reachable from the given trees."""
    import mlx.core as mx

    arrays: list[Any] = []
    seen: set[int] = set()
    for tree in trees:
        _collect_payload_arrays(tree, arrays, seen, mx.array)
    if arrays:
        mx.eval(*arrays)

# v3 (kvcache-v2, 2026-07-03): payload carries interior recurrent boundaries
# (token_count, recurrent-only snapshot, hidden_last) plus a has_recurrent
# identity flag, and encode moved off the caller thread (deferred writer-side
# encode). v2 stores go through the existing legacy-archive migration.
COLD_TIER_FORMAT_VERSION = 3
# DEFAULT_COLD_TIER_DIR is defined once, in .reconcile (MLX-free), and
# re-exported here for the server and the package namespace.
DEFAULT_COLD_TIER_MAX_BYTES = 100 * 1024**3
DEFAULT_COLD_TIER_MIN_PREFIX_TOKENS = 512
DEFAULT_BLOCK_SIZE = 256
DISK_USAGE_CACHE_TTL_S = 30.0
# stats() manifest-aggregate snapshot TTL. /health and the dashboard poll
# stats() continuously; the aggregate is exact while _store_generation is
# unchanged, so the TTL only bounds staleness against out-of-process writers
# sharing the directory.
MANIFEST_STATS_TTL_S = 5.0
# A rescan is due only when the store changed since the last scan AND at
# least DUTY_DIVISOR x the last scan's own duration has passed, so the
# reconciliation walk can never occupy more than 1/DUTY_DIVISOR of a core
# regardless of how many blobs a long-lived bank has accumulated
# (measured 2026-08-15: 816k files, 41.7 s per walk on an M5 Max — under the
# previous 30 s TTL that walk ran back to back whenever /health was polled).
DISK_USAGE_SCAN_DUTY_DIVISOR = 20
# The walk yields to foreground traffic every this many files.
DISK_USAGE_SCAN_YIELD_EVERY_FILES = 4096
# An encode unit (one eval plus one host copy of at most 32 MiB) that takes
# this long is reported: it is the bound on how long a request waits.
ENCODE_SLOW_UNIT_S = 1.0
_COMMITTED_CACHE_POLICIES = frozenset({"committed", "last_window"})
# Foreign entries (see ServerIdentity) not used for this many days are
# removed when the store opens and by a periodic pass after writes.
# MTPLX_SSD_FOREIGN_MAX_AGE_DAYS overrides it; 0 turns the removal off.
DEFAULT_FOREIGN_MAX_AGE_DAYS = 7.0
# A long-running server repeats the foreign-entry removal at most this often,
# after a completed write; the pass at open covers restarts.
FOREIGN_EXPIRY_INTERVAL_S = 6 * 3600.0


def parse_policy_fingerprint(fingerprint: str | None) -> dict[str, str]:
    """Split a session policy fingerprint (``key=value;key=value``) into parts.

    A part without ``=`` carries no key and is skipped. The server derives
    its own components with this same function, so a value that happens to
    contain ``;`` splits identically on both sides of a comparison.
    """

    parts: dict[str, str] = {}
    for part in str(fingerprint or "").split(";"):
        key, sep, value = part.partition("=")
        if sep and key:
            parts[key] = value
    return parts


@dataclass(frozen=True)
class ServerIdentity:
    """What a stored entry must match for this server to ever restore it.

    Only facts fixed for the life of the serving process belong here: the
    loaded model, its draft head, and the policy fingerprint components that
    every request of this process carries with the same value
    (``fingerprint_components``; a ``None`` value means this server never
    emits that component). Components a request chooses (thinking, depth,
    generation mode, tool contracts, reasoning-history mode, cache scope)
    are deliberately absent: a later request may choose them again, so an
    entry that differs only there is not foreign.
    """

    model_path: str
    draft_head_identity: str | None = None
    fingerprint_components: dict[str, str | None] = field(default_factory=dict)

    def is_foreign(
        self,
        *,
        model_path: str | None,
        draft_head_identity: str | None,
        policy_fingerprint: str | None,
        parsed: dict[str, str] | None = None,
    ) -> bool:
        """True when no request this server can serve would restore the entry.

        Lookups match ``model_path`` and ``policy_fingerprint`` exactly, so
        a different model, or a server-level component that differs (or is
        present on one side only), can never match. An entry whose
        fingerprint carries none of the server-level components (empty, or a
        format this server does not know) is judged on model and draft head
        alone: without evidence it is kept on the ordinary LRU footing.
        """

        if str(model_path or "") != str(self.model_path):
            return True
        if (
            draft_head_identity is not None
            and self.draft_head_identity is not None
            and str(draft_head_identity) != str(self.draft_head_identity)
        ):
            return True
        if not policy_fingerprint or not self.fingerprint_components:
            return False
        if parsed is None:
            parsed = parse_policy_fingerprint(policy_fingerprint)
        emitted = [
            key for key, value in self.fingerprint_components.items() if value is not None
        ]
        if not any(key in parsed for key in emitted):
            return False
        return any(
            parsed.get(key) != value for key, value in self.fingerprint_components.items()
        )


_DECODE_ONLY_FP_KEYS = frozenset(
    {
        "depth",
        "adaptive",
        "proposal_cache",
        "online_hidden",
        "generation_mode",
    }
)
_MTP_STATE_FP_KEYS = frozenset(
    {
        "draft_head",
        "mtp_history_policy",
    }
)
_V3_HEADER_FP_KEYS = frozenset({"bsv", "epd", "kv_layout", "compute_mode"})


def _strip_fp_keys(fingerprint: str | None, drop_keys: frozenset[str]) -> str | None:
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


def _derive_trunk_fp(fingerprint: str | None) -> str | None:
    return _strip_fp_keys(
        fingerprint, _DECODE_ONLY_FP_KEYS | _MTP_STATE_FP_KEYS | _V3_HEADER_FP_KEYS
    )


def _decode_invariant_fp(fingerprint: str | None) -> str | None:
    return _strip_fp_keys(fingerprint, _DECODE_ONLY_FP_KEYS)


def _has_decode_only_fp_keys(fingerprint: str | None) -> bool:
    if not fingerprint or "=" not in fingerprint:
        return False
    for segment in str(fingerprint).split(";"):
        key, sep, _value = segment.partition("=")
        if sep and key.strip() in _DECODE_ONLY_FP_KEYS:
            return True
    return False


def _deferred_encode_enabled() -> bool:
    """Safe async CPU-staged background serialization (default ON).

    Unlike the retired #169 path (which passed live MLX arrays to the writer
    thread and crashed on restore streams / aliased donated KV buffers), the
    owner thread evaluates and copies finalized row-major CPU ``bytes`` into
    an immutable :class:`StagedPayload` containing zero MLX references. The
    single bounded background writer thread then performs pure-CPU axis-2
    block slicing, optional compression, SHA-256 hashing, and disk writes,
    yielding between units whenever foreground work arrives.

    Set ``MTPLX_SSD_DEFERRED_ENCODE=0`` to force synchronous owner-thread
    block slicing. Legacy live-array ``DeferredPayload`` items remain
    permanently rejected (``skipped_deferred_retired``).
    """
    raw = os.environ.get("MTPLX_SSD_DEFERRED_ENCODE")
    if raw is None or not str(raw).strip():
        return True
    return str(raw).strip().lower() not in {"0", "false", "no", "off"}


def _blob_compression_mode(value: str | None = None) -> str:
    raw = (
        str(value).strip().lower()
        if value is not None
        else str(os.environ.get("MTPLX_SSD_BLOB_COMPRESSION", "none")).strip().lower()
    )
    if raw in {"", "none", "off", "0", "false"}:
        return "none"
    if raw == "zlib":
        return "zlib"
    raise ValueError(f"unsupported SSD blob compression mode: {raw!r} (expected 'none' or 'zlib')")


@dataclass(frozen=True)
class DeferredPayload:
    cache_snapshot: CacheSnapshot
    logits: Any
    hidden: Any | None
    mtp_history_snapshot: CacheSnapshot | None
    gdn_boundaries: tuple[tuple[int, CacheSnapshot, Any], ...]
    has_recurrent: bool
    block_size: int


@dataclass(frozen=True)
class PendingWrite:
    entry_id: str
    token_ids: tuple[int, ...]
    metadata: dict[str, Any]
    payload_spec: dict[str, Any] | None
    tensors: dict[str, bytes]
    deferred: DeferredPayload | None = None
    staged: StagedPayload | None = None
    created_at_s: float = field(default_factory=time.time)
    # Estimated bytes this write pins in memory until the writer drains it
    # (staged payloads hold immutable CPU bytes; encoded ones hold block buffers).
    pinned_nbytes: int = 0
    # Incremental encode (MTPLX_SSD_INCREMENTAL_ENCODE): names referenced to
    # blobs the store already holds ({"sha256", "nbytes", ...}, no bytes here),
    # the content key of every fingerprinted name, and the memo to update.
    reused_blobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    fingerprints: dict[str, tuple] = field(default_factory=dict)
    memo_key: str | None = None


@dataclass(frozen=True)
class ColdRestoreRecord:
    entry_id: str
    token_ids: tuple[int, ...]
    cache_snapshot: CacheSnapshot
    logits: Any
    hidden: Any | None
    mtp_history_snapshot: CacheSnapshot | None
    metadata: dict[str, Any]
    nbytes: int
    restore_s: float
    gdn_boundaries: tuple[tuple[int, CacheSnapshot, Any], ...] = ()
    has_recurrent: bool = False
    # Lazy loader for boundaries skipped at exact-restore time (callable -> tuple).
    gdn_boundary_loader: Any = None
    # Prefix lengths represented by the hydrated snapshots.  A cold
    # sub-prefix restore retains the entry's full token identity, while its
    # decoded KV only covers the boundary it will actually serve.
    cache_snapshot_prefix_len: int | None = None
    mtp_history_snapshot_prefix_len: int | None = None
    # The match point a sub-prefix restore was decoded for, when the
    # lookup's token-exact point replaced its block edge (see
    # lookup_prefix_boundary); None otherwise.
    prefix_restore_tokens: int | None = None
    pinned_boundary_positions: tuple[int, ...] = ()
    rotatable_pinned_positions: tuple[int, ...] = ()
    pinned_preamble: bool = False
    boundary_aux_state: dict[int, dict[str, Any]] = field(default_factory=dict)
    hit_accounting_deferred: bool = False
    exact_point_taken: bool = False


@dataclass(frozen=True)
class ColdPrefixRestoreRecord:
    record: ColdRestoreRecord
    matched_tokens: int
    restore_kind: str


GIB = 1024**3
# Free disk the tier never writes into (the policy lives in .disk_budget).
LOW_DISK_FLOOR_BYTES = DISK_FLOOR_BYTES

# _install_entry outcomes.
_INSTALL_INSTALLED = "installed"
_INSTALL_PRESENT = "present"  # the same entry was already in the manifest
_INSTALL_FAILED = "failed"


def detect_total_ram_bytes() -> int | None:
    try:
        import subprocess

        out = subprocess.run(
            # Absolute path: app-owned daemons run with a sanitized PATH
            # that lacks /usr/sbin (see engine_session RAM detection).
            ["/usr/sbin/sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=2
        )
        value = int(out.stdout.strip())
        return value if value > 0 else None
    except Exception:
        try:
            import os as _os

            return int(_os.sysconf("SC_PAGE_SIZE")) * int(_os.sysconf("SC_PHYS_PAGES"))
        except Exception:
            return None


def default_cold_tier_max_bytes() -> int:
    """RAM-tier-scaled default SSD cap (kvcache-v2 P2.3).

    A 16 GB Mac should not default to a 100 GB session store. Bands: <=16 GB
    RAM -> 16 GB cap, <=32 -> 24 GB, <=64 -> 32 GB, else 100 GB (the legacy
    flat default for big-RAM machines that also tend to have big disks).
    """
    ram = detect_total_ram_bytes()
    if ram is None:
        return DEFAULT_COLD_TIER_MAX_BYTES
    if ram <= 16 * GIB:
        return 16 * GIB
    if ram <= 32 * GIB:
        return 24 * GIB
    if ram <= 64 * GIB:
        try:
            free = shutil.disk_usage(DEFAULT_COLD_TIER_DIR).free
            if free >= 150 * GIB:
                return DEFAULT_COLD_TIER_MAX_BYTES
        except Exception:
            pass
        return 32 * GIB
    return DEFAULT_COLD_TIER_MAX_BYTES


def _env_size_bytes(name: str, default: int) -> int:
    return parse_size_bytes(os.environ.get(name), default)


def _env_flag(name: str, *, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return float(default)
    try:
        value = float(raw.strip())
    except ValueError:
        return float(default)
    if value != value or value in (float("inf"), float("-inf")) or value < 0.0:
        return float(default)
    return value


def parse_size_bytes(value: str | int | None, default: int) -> int:
    if value is None:
        return int(default)
    if isinstance(value, int):
        return max(1, int(value))
    raw = str(value).strip()
    if not raw:
        return int(default)
    normalized = raw.upper().replace("IB", "B")
    suffixes = {
        "KB": 1024,
        "K": 1024,
        "MB": 1024**2,
        "M": 1024**2,
        "GB": 1024**3,
        "G": 1024**3,
        "TB": 1024**4,
        "T": 1024**4,
    }
    try:
        for suffix, multiplier in sorted(
            suffixes.items(), key=lambda item: len(item[0]), reverse=True
        ):
            if normalized.endswith(suffix):
                number = normalized[: -len(suffix)].strip()
                return max(1, int(float(number) * multiplier))
        return max(1, int(float(normalized)))
    except (TypeError, ValueError):
        # "auto"/garbage falls back to the caller's default (which is already
        # RAM-tiered for the cold tier) instead of failing daemon startup.
        return int(default)


def token_hash(token_ids: tuple[int, ...]) -> str:
    return hashlib.sha256(token_id_bytes(token_ids)).hexdigest()


def _token_array(token_ids: Sequence[int]) -> array | tuple[int, ...]:
    """Token ids as a compact ``array('I')``; a tuple if an id does not fit."""
    if isinstance(token_ids, array) and token_ids.typecode == "I":
        return token_ids
    try:
        if type(token_ids) is not TokenTuple:
            return array("I", token_ids)
        # A request's own ids, which carry their numbers already. ``array`` reads a
        # tuple subclass id by id: 7 ms at 160K tokens, three times a turn.
        numbers = token_numbers(token_ids)
        if len(numbers) and not 0 <= numbers.min() <= numbers.max() < 1 << 32:
            return token_ids[:]  # a chat with pictures: a plain tuple, copied in C
        return array("I", numbers.astype("uint32").tobytes())
    except OverflowError:
        return tuple(int(token) for token in token_ids)
    except TypeError:
        as_tuple = tuple(int(token) for token in token_ids)
        try:
            return array("I", as_tuple)
        except OverflowError:
            return as_tuple


_HEX_CHARS = frozenset("0123456789abcdef")


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in _HEX_CHARS for ch in value)
    )


def _starts_with(
    tokens: array | tuple[int, ...] | Sequence[int],
    prefix: array | tuple[int, ...] | Sequence[int],
) -> bool:
    plen = len(prefix)
    if len(tokens) < plen:
        return False
    if plen == 0:
        return True
    if tokens[plen - 1] != prefix[plen - 1] or tokens[0] != prefix[0]:
        return False
    if (
        isinstance(tokens, array)
        and isinstance(prefix, array)
        and tokens.typecode == prefix.typecode
    ):
        if _np is not None:
            dt = _np.dtype(prefix.typecode)
            return bool(
                _np.array_equal(
                    _np.frombuffer(tokens, dtype=dt, count=plen),
                    _np.frombuffer(prefix, dtype=dt, count=plen),
                )
            )
        itemsize = prefix.itemsize
        return (
            memoryview(tokens).cast("B")[: plen * itemsize].tobytes()
            == prefix.tobytes()
        )
    head = tokens[:plen]
    if isinstance(prefix, array):
        try:
            return array(prefix.typecode, head) == prefix
        except (OverflowError, TypeError):
            return False
    if isinstance(head, array):
        try:
            return head == array(head.typecode, prefix)
        except (OverflowError, TypeError):
            return False
    return tuple(head) == tuple(prefix)


# Metadata columns selected for candidate scans. Bulky ``token_ids_json`` and
# ``block_hashes_json`` blobs are omitted here so hot prefix probes never drag
# megabytes of JSON out of SQLite when rows are pruned or hit the token memo.
_CANDIDATE_META_COLUMNS = (
    "entry_id, token_hash, prefix_len, model_path, mtp_enabled, "
    "hidden_variant, template_hash, mtp_history_policy, draft_head_identity, "
    "policy_fingerprint, trunk_fingerprint, session_id, snapshot_epoch, "
    "mtp_snapshot_epoch, capabilities_json, block_size, entry_dir, nbytes, "
    "logical_nbytes, physical_nbytes, deduped_nbytes, created_at_s, "
    "last_access_s, hits, format_version, has_recurrent, "
    "gdn_boundary_positions_json, gdn_boundary_hidden_positions_json, "
    "payload_mtime_ns"
)


def block_aligned_prefix_len(matched_tokens: int, *, block_size: int) -> int:
    block = max(1, int(block_size))
    matched = max(0, int(matched_tokens))
    return (matched // block) * block


# Upper bound on token ids held by the parsed-row memo. Rows are held as
# 4-byte arrays, so the cap is about 128 MB; a full 100 GB store of long agent
# conversations stays below it (5.7M tokens in 79 rows measured).
_ROW_TOKENS_MEMO_MAX_TOKENS = 32_000_000

# Ranked SSD rows a prefix lookup opens before it gives up: each refusal
# costs only its payload.json read.
_PREFIX_BOUNDARY_ROWS_TRIED = 4


#: Of two recurrent states of a chat that lie so close together the SSD gets the first.
CLOSE_STATES_TOKENS = 16


def _states_to_write(entry: Any) -> tuple[tuple[int, CacheSnapshot, Any], ...]:
    """The recurrent states of a chat that go to the SSD, as (position, state, hidden). In memory there are two at the end
    of every prompt, before and behind the words that open the answer ("assistant", a line break, "<think>"): 64 MB each
    on the 35B. The first serves whoever could go on from the second, for those few tokens read again. The state at the
    chat's end and those that are pinned stay."""

    aux = getattr(entry, "boundary_aux_state", None) or {}
    stay = {len(getattr(entry, "token_ids", ()))}
    for name in ("pinned_boundary_positions", "rotatable_pinned_positions"):
        stay.update(map(int, getattr(entry, name, None) or ()))
    states: list[tuple[int, CacheSnapshot, Any]] = []
    for record in getattr(entry, "gdn_boundaries", None) or ():
        at, state, hidden = int(record[0]), record[1], record[2] if len(record) > 2 else None
        first = states[-1] if states else None
        if (
            first is not None
            and 0 < at - first[0] <= CLOSE_STATES_TOKENS
            and at not in stay
            and (hidden is None or first[2] is not None)
            and (not aux.get(at) or aux.get(first[0]))
        ):
            continue
        states.append((at, state, hidden))
    return tuple(states)


def _extract_gdn_boundary_positions_from_entry(entry: Any) -> tuple[list[int], list[int]]:
    """Extract sorted unique positive GDN boundary positions and hidden-carrying subset."""
    states = [(at, hidden) for at, _state, hidden in _states_to_write(entry) if at > 0]
    return sorted({at for at, _ in states}), sorted({at for at, hidden in states if hidden is not None})


def _extract_gdn_boundary_positions_from_payload_spec(
    payload_spec: dict[str, Any] | None,
) -> tuple[list[int], list[int]]:
    """Extract sorted unique positive GDN boundary positions and hidden-carrying subset from payload_spec."""
    if not isinstance(payload_spec, dict):
        return [], []
    all_pos: set[int] = set()
    hidden_pos: set[int] = set()
    for record in payload_spec.get("gdn_boundaries") or ():
        if not isinstance(record, dict):
            continue
        try:
            pos = int(record.get("tokens", 0))
        except (TypeError, ValueError):
            continue
        if pos <= 0:
            continue
        all_pos.add(pos)
        hidden_node = record.get("hidden_last")
        if isinstance(hidden_node, dict) and hidden_node.get("kind") not in (None, "none"):
            hidden_pos.add(pos)
    return sorted(all_pos), sorted(hidden_pos)


def _boundary_pos_at_or_below(
    positions: Sequence[int],
    prefix_len: int,
    *,
    token_ids: Sequence[int] | None = None,
) -> int | None:
    """Return the newest boundary position in ``positions`` at or below ``prefix_len``."""
    from mtplx.vision.splice import inside_image

    limit = int(prefix_len)
    best: int | None = None
    for raw_pos in positions:
        pos = int(raw_pos)
        if (
            0 < pos <= limit
            and (best is None or pos > best)
            and (token_ids is None or not inside_image(token_ids, pos))
        ):
            best = pos
    return best


def _payload_boundary_at_or_below(
    payload_spec: dict[str, Any],
    prefix_len: int,
    *,
    token_ids: Sequence[int] | None = None,
    require_hidden: bool = False,
) -> int | None:
    """Return the newest persisted recurrent boundary at or below ``prefix_len``.

    This deliberately inspects JSON metadata only.  The matching boundary's
    tensors are decoded later by ``decode_payload_prefix``; no large blob is
    read merely to choose a safe restore point.  When ``token_ids`` is given,
    any boundary strictly inside a content-keyed image span is skipped.  When
    ``require_hidden`` is True (committed MTP history), boundaries persisted
    without a ``hidden_last`` payload are skipped.
    """

    from mtplx.vision.splice import inside_image

    best: int | None = None
    for record in payload_spec.get("gdn_boundaries") or []:
        try:
            tokens = int(record.get("tokens", 0))
        except (AttributeError, TypeError, ValueError):
            continue
        if require_hidden:
            hidden_node = record.get("hidden_last")
            if not isinstance(hidden_node, dict) or hidden_node.get("kind") in (
                None,
                "none",
            ):
                continue
        if (
            0 < tokens <= int(prefix_len)
            and (best is None or tokens > best)
            and (token_ids is None or not inside_image(token_ids, tokens))
        ):
            best = tokens
    return best


def chain_block_hashes(
    token_ids: tuple[int, ...],
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    identity: dict[str, Any] | None = None,
) -> list[str]:
    parent = ""
    identity_bytes = json.dumps(
        identity or {}, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    data = memoryview(token_id_bytes(token_ids))
    hashes: list[str] = []
    for start in range(0, len(token_ids), block_size):
        end = min(len(token_ids), start + block_size)
        h = hashlib.sha256()
        h.update(identity_bytes)
        h.update(parent.encode("utf-8"))
        h.update(data[start * 8 : end * 8])
        parent = h.hexdigest()
        hashes.append(parent)
    return hashes


def _rolling_block_prefix_hashes(
    token_ids: tuple[int, ...], block_size: int
) -> dict[int, str]:
    """Rolling SHA-256 of ``token_ids[:end]`` at every block boundary in O(N)."""
    n = len(token_ids)
    if n <= 0 or block_size <= 0:
        return {}
    data = memoryview(token_id_bytes(token_ids))
    if len(data) != n * 8:
        return {}
    targets = set(range(block_size, n + 1, block_size))
    targets.add(n)
    if n > 1:
        targets.add(n - 1)
    hasher = hashlib.sha256()
    out: dict[int, str] = {}
    pos = 0
    for end in sorted(targets):
        if end > pos:
            hasher.update(data[pos * 8 : end * 8])
            pos = end
        out[end] = hasher.hexdigest()
    return out


def _is_rotating_layer_meta(meta: Any) -> bool:
    """True for sliding-window / rotating KV layer metadata ``(keep, max_size, offset, idx)``."""
    return (
        isinstance(meta, (tuple, list))
        and len(meta) == 4
        and all(isinstance(v, (str, int)) for v in meta)
    )


def _rotating_layer_indices(meta_states: Any) -> frozenset[int]:
    """Return layer indices whose metadata marks a rotating cache window."""
    if not isinstance(meta_states, (tuple, list)):
        return frozenset()
    return frozenset(
        idx
        for idx, meta in enumerate(meta_states)
        if _is_rotating_layer_meta(meta)
    )


# Resumed-blob stat cadence between foreground abort checks inside
# _ResumableSpillCodec._encode_tensor_blocks. Kept tight so a long resumed
# spill yields within milliseconds when a foreground request arrives.
_SPILL_RESUMED_BLOB_YIELD_EVERY = 16


#: Threads that hash and write the pieces of a chat that is saved beside other work. A piece is a small file: it waits
#: for the file system and for Python, hardly for the disk.
_PIECE_WRITERS = 4


class _WriteThroughTensors:
    """Module-scope TreeCodec sink: each tensor's bytes go straight to a blob
    file (or dedupe against one) and are dropped, never retained. With a
    ``pool``, up to two per thread are under way at once.

    Kept at module scope (never a function-local class) so Python's __class__
    closure cell cannot participate in a reference cycle that pins KV snapshots
    until cyclic GC runs.
    """

    def __init__(
        self,
        *,
        tier: "SessionBankColdTier",
        tensor_blobs: dict[str, dict[str, Any]],
        written_was_new: dict[str, bool],
        written_state: dict[str, int],
        claimed_digests: set[str],
        should_abort: Callable[[], bool] | None,
        pool: ThreadPoolExecutor | None,
    ) -> None:
        self._pool, self._claiming = pool, threading.Lock()
        self._under_way: deque[tuple[str, int, Future[tuple[str, bool]], Callable[[], None]]] = deque()
        self._tier: SessionBankColdTier | None = tier
        self._tensor_blobs: dict[str, dict[str, Any]] | None = tensor_blobs
        self._written_was_new: dict[str, bool] | None = written_was_new
        self._written_state: dict[str, int] | None = written_state
        self._claimed_digests: set[str] | None = claimed_digests
        self._should_abort = should_abort

    def release_transient_refs(self) -> None:
        self._under_way.clear()
        self._pool = None
        self._tier = None
        self._tensor_blobs = None
        self._written_was_new = None
        self._written_state = None
        self._claimed_digests = None
        self._should_abort = None

    def write(self, name: str, raw: bytes, written: Callable[[], None]) -> None:
        """Write ``raw`` or find it there, then call ``written`` on this thread."""

        # Abort, never wait (2026-08-29). This sink runs on the single
        # model-owner thread (spill_entry runs on the idle lane), and
        # foreground_busy counts QUEUED work: busy on the encode path means
        # raise so session_bank re-dispatches for the next idle window.
        should_abort = self._should_abort
        if should_abort is not None:
            try:
                busy = bool(should_abort())
            except Exception:
                busy = False
            if busy:
                raise ColdEncodeInterrupted()
        tier = self._tier
        assert tier is not None
        if tier._stop.is_set():
            raise ColdEncodeInterrupted()
        if self._pool is None:
            self._record(name, len(raw), self._hash_and_write(raw), written)
            return
        self.settle(leave=2 * _PIECE_WRITERS - 1)
        self._under_way.append((name, len(raw), self._pool.submit(self._hash_and_write, raw), written))

    def settle(self, *, leave: int = 0) -> None:
        """Wait for the pieces under way, oldest first, until ``leave`` are left. Raises what a write raised."""

        while len(self._under_way) > leave:
            name, nbytes, job, written = self._under_way.popleft()
            self._record(name, nbytes, job.result(), written)

    def _hash_and_write(self, raw: bytes) -> tuple[str, bool]:
        tier, claimed = self._tier, self._claimed_digests
        assert tier is not None and claimed is not None
        digest = hashlib.sha256(raw).hexdigest()
        # Claim the digest before the blob exists on disk so orphan cleanup
        # can never take it between write and manifest installation.
        with self._claiming:
            if digest not in claimed:
                claimed.add(digest)
                tier._claim_inflight(digests={digest})
        return digest, bool(tier._write_blob(digest, raw))

    def _record(self, name: str, nbytes: int, outcome: tuple[str, bool], written: Callable[[], None]) -> None:
        assert self._tensor_blobs is not None
        assert self._written_was_new is not None
        assert self._written_state is not None
        digest, was_new = outcome
        self._tensor_blobs[name] = {"sha256": digest, "nbytes": nbytes}
        self._written_was_new[name] = was_new
        self._written_state["logical"] += nbytes
        if was_new:
            self._written_state["physical"] += nbytes
        else:
            self._written_state["deduped_hits"] += 1
        written()


class _ResumableSpillCodec(TreeCodec):
    """Module-scope TreeCodec subclass that skips already-flushed blobs on
    retry and across extending turns of the same conversation.

    Deliberately holds ZERO references to cache_snapshot or mtp_history_snapshot
    (only precomputed rotating-layer indices and integer object ids for root
    tagging) and lives at module scope so no closure cycle can retain snapshots
    after either successful or interrupted spills.
    """

    def __init__(
        self,
        *,
        tier: "SessionBankColdTier",
        token_ids: tuple[int, ...],
        entry_identity_tuple: tuple[Any, ...],
        block_prefix_hashes: dict[int, str],
        cache_rotating_layers: frozenset[int],
        mtp_rotating_layers: frozenset[int],
        cache_states_id: int,
        mtp_states_id: int | None,
        prior_checkpoint: dict[str, dict[str, Any]],
        current_checkpoint: dict[str, dict[str, Any]],
        tensor_blobs: dict[str, dict[str, Any]],
        written_was_new: dict[str, bool],
        written_state: dict[str, int],
        claimed_digests: set[str],
        block_size: int = 256,
        should_abort: Callable[[], bool] | None = None,
        on_unit: Callable[[str, float, int], None] | None = None,
    ) -> None:
        super().__init__(
            block_size=block_size,
            should_abort=should_abort,
            on_unit=on_unit,
        )
        self._tier: SessionBankColdTier | None = tier
        self._token_ids: tuple[int, ...] = token_ids
        self._entry_identity_tuple = entry_identity_tuple
        self._block_prefix_hashes: dict[int, str] | None = block_prefix_hashes
        self._cache_rotating_layers = cache_rotating_layers
        self._mtp_rotating_layers = mtp_rotating_layers
        self._cache_states_id = int(cache_states_id)
        self._mtp_states_id = mtp_states_id
        self._prior_checkpoint: dict[str, dict[str, Any]] | None = prior_checkpoint
        self._current_checkpoint: dict[str, dict[str, Any]] | None = current_checkpoint
        self._tensor_blobs: dict[str, dict[str, Any]] | None = tensor_blobs
        self._written_was_new: dict[str, bool] | None = written_was_new
        self._written_state: dict[str, int] | None = written_state
        self._claimed_digests: set[str] | None = claimed_digests
        self._path: list[Any] = []
        self._top_call_index = 0

    def release_transient_refs(self) -> None:
        self._tier = None
        self._token_ids = ()
        self._block_prefix_hashes = None
        self._prior_checkpoint = None
        self._current_checkpoint = None
        self._tensor_blobs = None
        self._written_was_new = None
        self._written_state = None
        self._claimed_digests = None
        self._path.clear()
        self._seq_axis_override = None
        self.should_abort = None
        self.on_unit = None

    def _make_block_cache_key(
        self,
        structural_path: tuple[Any, ...],
        full_shape: list[int],
        dtype: str,
        chunk_shape: tuple[int, ...],
        start: int,
        end: int,
        *,
        axis: int = 2,
    ) -> tuple[Any, ...] | None:
        if len(structural_path) < 2:
            return None
        section = structural_path[0]
        if section not in ("cache_snapshot", "mtp_history_snapshot"):
            return None
        if axis == 2:
            if len(full_shape) != 4:
                return None
            full_seq_len = int(full_shape[2])
        elif axis == 1:
            if len(full_shape) not in (2, 3):
                return None
            full_seq_len = int(full_shape[1])
        else:
            return None
        n_tokens = len(self._token_ids)
        if section == "cache_snapshot":
            if full_seq_len not in (n_tokens, n_tokens - 1):
                return None
            rotating_layers = self._cache_rotating_layers
        else:
            if full_seq_len != n_tokens - 1:
                return None
            rotating_layers = self._mtp_rotating_layers
        layer_idx = structural_path[1]
        if isinstance(layer_idx, int) and layer_idx in rotating_layers:
            return None
        prefix_hashes = self._block_prefix_hashes
        prefix_sha = prefix_hashes.get(int(end)) if prefix_hashes is not None else None
        if prefix_sha is None:
            return None
        if section == "mtp_history_snapshot":
            # Row `end - 1` of the draft history consumes `(hidden[end - 1],
            # token_ids[end])`, so token_ids[end] must be part of the key.
            if int(end) >= n_tokens:
                return None
            prefix_sha = hashlib.sha256(
                f"{prefix_sha}:{int(self._token_ids[int(end)])}".encode("ascii")
            ).hexdigest()
        return (
            self._entry_identity_tuple,
            prefix_sha,
            structural_path,
            dtype,
            chunk_shape,
            int(start),
            int(end),
        )

    def _verify_resume_record(
        self,
        name: str,
        rec: dict[str, Any],
        *,
        from_block_cache: bool,
        block_cache_key: tuple[Any, ...] | None,
    ) -> dict[str, Any] | None:
        tier = self._tier
        assert tier is not None
        assert self._claimed_digests is not None
        assert self._tensor_blobs is not None
        assert self._current_checkpoint is not None
        assert self._written_state is not None
        digest = str(rec["sha256"])
        nbytes = int(rec["nbytes"])
        # Claim before statting so background orphan cleanup cannot unlink
        # this blob between the existence check and manifest installation.
        if digest not in self._claimed_digests:
            self._claimed_digests.add(digest)
            tier._claim_inflight(digests={digest})
        try:
            st = tier._blob_path(digest).stat()
        except OSError:
            if from_block_cache and block_cache_key is not None:
                tier._drop_block_spill_entry(block_cache_key)
            return None
        if int(st.st_size) != nbytes:
            if from_block_cache and block_cache_key is not None:
                tier._drop_block_spill_entry(block_cache_key)
            return None
        self._tensor_blobs[name] = {"sha256": digest, "nbytes": nbytes}
        was_new = False if from_block_cache else bool(rec.get("was_new", False))
        checkpoint_rec = {
            "dtype": str(rec["dtype"]),
            "shape": tuple(rec["shape"]),
            "start": rec.get("start"),
            "end": rec.get("end"),
            "sha256": digest,
            "nbytes": nbytes,
            "was_new": was_new,
        }
        self._current_checkpoint[name] = checkpoint_rec
        if not from_block_cache and block_cache_key is not None:
            tier._store_block_spill_entry(
                block_cache_key, {"sha256": digest, "nbytes": nbytes}
            )
        self._written_state["logical"] += nbytes
        if was_new:
            self._written_state["physical"] += nbytes
        else:
            self._written_state["deduped_hits"] += 1
        self._written_state["resumed_blobs"] += 1
        self._written_state["resumed_bytes"] += nbytes
        return checkpoint_rec

    def _try_resume_blob(
        self,
        name: str,
        dtype: str,
        shape: tuple[int, ...],
        start: int | None,
        end: int | None,
        *,
        block_cache_key: tuple[Any, ...] | None = None,
    ) -> dict[str, Any] | None:
        tier = self._tier
        assert tier is not None
        failed_digest: str | None = None
        prior = self._prior_checkpoint
        rec = prior.get(name) if prior is not None else None
        if (
            rec is not None
            and rec.get("dtype") == dtype
            and rec.get("shape") == shape
            and rec.get("start") == start
            and rec.get("end") == end
        ):
            verified = self._verify_resume_record(
                name, rec, from_block_cache=False, block_cache_key=block_cache_key
            )
            if verified is not None:
                return verified
            failed_digest = str(rec["sha256"])
        if start is not None and end is not None and block_cache_key is not None:
            cached = tier._get_block_spill_entry(block_cache_key)
            if cached is not None:
                if failed_digest is not None and str(cached["sha256"]) == failed_digest:
                    tier._drop_block_spill_entry(block_cache_key)
                    return None
                return self._verify_resume_record(
                    name,
                    {
                        "dtype": dtype,
                        "shape": shape,
                        "start": start,
                        "end": end,
                        "sha256": cached["sha256"],
                        "nbytes": cached["nbytes"],
                    },
                    from_block_cache=True,
                    block_cache_key=block_cache_key,
                )
        return None

    def _record_written_blob(
        self,
        name: str,
        dtype: str,
        shape: tuple[int, ...],
        start: int | None,
        end: int | None,
        *,
        block_cache_key: tuple[Any, ...] | None = None,
    ) -> None:
        assert self._tensor_blobs is not None
        assert self._current_checkpoint is not None
        assert self._written_was_new is not None
        blob_meta = self._tensor_blobs.get(name)
        if blob_meta is None:
            return
        digest = str(blob_meta["sha256"])
        nbytes = int(blob_meta["nbytes"])
        self._current_checkpoint[name] = {
            "dtype": dtype,
            "shape": shape,
            "start": start,
            "end": end,
            "sha256": digest,
            "nbytes": nbytes,
            "was_new": bool(self._written_was_new.get(name, True)),
        }
        if start is not None and end is not None and block_cache_key is not None:
            assert self._tier is not None
            self._tier._store_block_spill_entry(
                block_cache_key, {"sha256": digest, "nbytes": nbytes}
            )

    def encode(self, value: Any) -> Any:
        is_root = not self._path
        if is_root:
            call_idx = self._top_call_index
            self._top_call_index += 1
            if call_idx == 0 and id(value) == self._cache_states_id:
                root_tag: str | None = "cache_snapshot"
            elif (
                call_idx == 4
                and self._mtp_states_id is not None
                and id(value) == self._mtp_states_id
            ):
                root_tag = "mtp_history_snapshot"
            else:
                root_tag = None
            self._path.append(root_tag)
        try:
            if isinstance(value, tuple):
                from .codec import _is_qsa_sym_int8_state_tuple

                is_qsa_i8 = _is_qsa_sym_int8_state_tuple(value)
                prev_axis = self._seq_axis_override
                items = []
                try:
                    for idx, item in enumerate(value):
                        if is_qsa_i8:
                            self._seq_axis_override = 1 if idx < 5 else None
                        self._path.append(idx)
                        try:
                            items.append(self.encode(item))
                        finally:
                            self._path.pop()
                finally:
                    self._seq_axis_override = prev_axis
                if is_qsa_i8:
                    return {
                        "kind": "tuple",
                        "qsa_layout": "qsa_sym_int8_v1",
                        "items": items,
                    }
                return {"kind": "tuple", "items": items}
            if isinstance(value, list):
                items = []
                for idx, item in enumerate(value):
                    self._path.append(idx)
                    try:
                        items.append(self.encode(item))
                    finally:
                        self._path.pop()
                return {"kind": "list", "items": items}
            if isinstance(value, dict):
                items = []
                for key, item in value.items():
                    if not isinstance(key, (str, int, float, bool)):
                        raise TypeError(
                            f"unsupported dict key in SessionBank snapshot: {type(key)!r}"
                        )
                    self._path.append(("k", key))
                    try:
                        enc_key = self.encode(key)
                    finally:
                        self._path.pop()
                    self._path.append(("v", key))
                    try:
                        enc_val = self.encode(item)
                    finally:
                        self._path.pop()
                    items.append([enc_key, enc_val])
                return {"kind": "dict", "items": items}
            return super().encode(value)
        finally:
            if is_root:
                self._path.pop()

    def _encode_tensor(self, value: Any) -> dict[str, Any]:
        self._check_abort()
        dtype = _dtype_name(value.dtype)
        shape = [int(dim) for dim in value.shape]
        seq_axis = self._seq_axis_override
        if (cut := tokens_per_file(shape, self.block_size, seq_axis)) is not None:
            return self._encode_tensor_blocks(value, dtype=dtype, shape=shape, axis=cut[0], rows=cut[1])
        name = f"tensor_{self._next_tensor_id:08d}"
        self._next_tensor_id += 1
        shape_key = tuple(shape)
        resumed = self._try_resume_blob(name, dtype, shape_key, None, None)
        if resumed is not None:
            out_spec: dict[str, Any] = {
                "kind": "tensor",
                "name": name,
                "dtype": dtype,
                "shape": shape,
                "nbytes": int(resumed["nbytes"]),
            }
            if seq_axis is not None:
                out_spec["seq_axis"] = int(seq_axis)
            return out_spec
        raw = self._tensor_bytes(value, shape)
        self.tensors.write(name, raw, partial(self._record_written_blob, name, dtype, shape_key, None, None))
        self._check_abort()
        out_spec = {
            "kind": "tensor",
            "name": name,
            "dtype": dtype,
            "shape": shape,
            "nbytes": len(raw),
        }
        if seq_axis is not None:
            out_spec["seq_axis"] = int(seq_axis)
        return out_spec

    def _encode_tensor_blocks(
        self,
        value: Any,
        *,
        dtype: str,
        shape: list[int],
        axis: int,
        rows: int,
    ) -> dict[str, Any]:
        axis = int(axis)
        blocks: list[dict[str, Any]] = []
        total = 0
        resumed_since_check = 0
        structural_path = tuple(self._path)
        for start in range(0, shape[axis], rows):
            end = min(shape[axis], start + rows)
            chunk_shape = [*shape[:axis], end - start, *shape[axis + 1 :]]
            name = f"tensor_{self._next_tensor_id:08d}"
            self._next_tensor_id += 1
            shape_key = tuple(chunk_shape)
            block_cache_key = self._make_block_cache_key(
                structural_path,
                shape,
                dtype,
                shape_key,
                int(start),
                int(end),
                axis=axis,
            )
            resumed = self._try_resume_blob(
                name,
                dtype,
                shape_key,
                int(start),
                int(end),
                block_cache_key=block_cache_key,
            )
            if resumed is not None:
                resumed_since_check += 1
                if resumed_since_check >= _SPILL_RESUMED_BLOB_YIELD_EVERY:
                    self._check_abort()
                    resumed_since_check = 0
                nbytes = int(resumed["nbytes"])
                total += nbytes
                blocks.append(
                    {
                        "name": name,
                        "start": int(start),
                        "end": int(end),
                        "shape": chunk_shape,
                        "nbytes": nbytes,
                    }
                )
                continue
            resumed_since_check = 0
            self._check_abort()
            slices = [slice(None)] * len(shape)
            slices[axis] = slice(start, end)
            chunk = value[tuple(slices)]
            raw = self._materialize("block", chunk)
            self.tensors.write(
                name,
                raw,
                partial(
                    self._record_written_blob,
                    name,
                    dtype,
                    shape_key,
                    int(start),
                    int(end),
                    block_cache_key=block_cache_key,
                ),
            )
            self._check_abort()
            total += len(raw)
            blocks.append(
                {
                    "name": name,
                    "start": int(start),
                    "end": int(end),
                    "shape": [int(dim) for dim in chunk.shape],
                    "nbytes": len(raw),
                }
            )
        return {
            "kind": "tensor_blocks",
            "dtype": dtype,
            "shape": shape,
            "axis": axis,
            "block_size": rows,
            "blocks": blocks,
            "nbytes": total,
        }


class SessionBankColdTier:
    """Async SSD persistence for committed SessionBank snapshots.

    The foreground/model-owner thread calls :meth:`put_entry`, which evaluates
    arrays and copies them into immutable bytes before enqueueing. The writer
    thread only writes files and updates SQLite; it never sees live MLX arrays.
    """

    # Capability marker for SessionBank: lookup_prefix_boundary accepts the
    # resident_duplicates shadow kwarg. Explicit attribute so callers never
    # need per-request signature inspection; duck-typed tiers without it get
    # the pre-shadow call shape.
    SUPPORTS_RESIDENT_DUPLICATE_SHADOW = True
    SUPPORTS_MIN_USEFUL_MATCHED_TOKENS = True
    SUPPORTS_MIN_RESTORE_POINT = True
    # spill_entry takes give_up_at_s: the memory guard writes an entry out
    # before it lets it go, as foreground work with a deadline.
    SUPPORTS_SPILL_DEADLINE = True
    SUPPORTS_TRUNK_FINGERPRINT = True
    SUPPORTS_MIN_PREFIX_LEN = True
    SUPPORTS_DEFERRED_HIT_ACCOUNTING = True
    SUPPORTS_REQUIRE_MTP_HISTORY = True
    SUPPORTS_REQUIRE_SUFFIX_TOKEN = True
    SUPPORTS_EXACT_ROW_FILTERS = True
    SUPPORTS_NEAR_EXCLUDED_ENTRY_IDS = True
    SUPPORTS_REJECTED_ENTRY_IDS_OUT = True
    SUPPORTS_DECODE_STREAM = True

    def __init__(
        self,
        *,
        base_dir: str | Path = DEFAULT_COLD_TIER_DIR,
        mode: str = "off",
        max_bytes: int = DEFAULT_COLD_TIER_MAX_BYTES,
        min_prefix_tokens: int = DEFAULT_COLD_TIER_MIN_PREFIX_TOKENS,
        writer_queue_depth: int = 32,
        block_size: int = DEFAULT_BLOCK_SIZE,
        reconcile_listener: Callable[[dict[str, Any]], None] | None = None,
        server_identity: Callable[[], ServerIdentity | None] | None = None,
        blob_compression: str | None = None,
    ) -> None:
        self.base_dir = Path(base_dir).expanduser()
        self._blob_compression = _blob_compression_mode(blob_compression)
        # Returns what this server can restore (ServerIdentity), read live so
        # a released or reloaded runtime is seen; None (standalone tools,
        # tests, a runtime not loaded) classifies nothing as foreign and
        # keeps plain LRU eviction. A constructor argument for the same
        # reason as reconcile_listener: the pass at open uses it.
        self.server_identity = server_identity
        self._foreign_max_age_s = (
            _env_float("MTPLX_SSD_FOREIGN_MAX_AGE_DAYS", DEFAULT_FOREIGN_MAX_AGE_DAYS)
            * 86400.0
        )
        self._last_foreign_expiry_monotonic: float | None = None
        self._foreign_census_lock = threading.Lock()
        self._foreign_census_cache: dict[str, Any] | None = None
        # Called once with the summary of the reconciliation pass that runs
        # when the store opens (#493). The server wires its structured
        # stdout event here; it is a constructor argument because the pass
        # starts inside __init__ and a small store finishes it in
        # milliseconds, before any attribute set afterwards could be seen.
        self.reconcile_listener = reconcile_listener
        self.mode = _normalize_mode(mode)
        self.max_bytes = int(max(1, max_bytes))
        self.min_prefix_tokens = int(max(1, min_prefix_tokens))
        self.block_size = int(max(1, block_size))
        self._queue: queue.Queue[PendingWrite | None] = queue.Queue(
            maxsize=max(1, int(writer_queue_depth))
        )
        # Backlog byte cap (issue #145): every queued write pins its payload
        # (deferred ones pin LIVE KV arrays) until the writer drains it. A
        # count-bounded queue of 32 multi-GB snapshots can pin ~50 GB under
        # distinct-prefix churn — measured live 2026-07-09 (active memory
        # climbed 35 -> 66 GB while the bank ledger stayed flat). Cap the
        # pinned bytes, drop new writes beyond it.
        self._pending_bytes = 0
        self._backlog_budget_bytes = _env_size_bytes(
            "MTPLX_SSD_WRITER_BACKLOG_BYTES", 4 * 1024**3
        )
        # Hourly write budget (issue #144: 7 TB written / SSD wear): the
        # different-repos pattern writes GBs per task and never restores
        # them (measured 58 GB in 45 min with restore_hits=0). Rolling
        # one-hour byte budget; beyond it new writes are skipped.
        self._write_budget_per_hour_bytes = _env_size_bytes(
            "MTPLX_SSD_WRITE_BUDGET_PER_HOUR", 128 * 1024**3
        )
        self._written_window: deque[tuple[float, int]] = deque()
        # Foreground-yield contract (2026-08-07): the server wires this to
        # ModelWorkScheduler.foreground_busy so both halves of the SSD path
        # stand down for latency-critical traffic — the encode aborts between
        # tensor evals (it runs on the model-owner thread; a 16k entry is
        # ~2.5 GB of eval+copy) and the writer thread pauses between entry
        # writes (a 2.5 GB file write steals unified-memory bandwidth from
        # decode: measured -30% decode with 0.66-0.75 s unattributed
        # prompt-state wall, gate254-c4s receipts 2026-08-07). None (e.g.
        # standalone/test construction) keeps legacy behavior.
        self.foreground_busy: Callable[[], bool] | None = None
        # The server wires this to ModelWorkScheduler.beat_within_item: an
        # encode or a restore on the model-owner thread is seconds of CPU
        # work with no command buffer, so it beats between its units to keep
        # the model's GPU working set resident (the beat is a no-op off the
        # owner thread and between beats).
        self.owner_beat: Callable[[], Any] | None = None
        self._writer_pause_enabled = _env_flag(
            "MTPLX_SSD_WRITER_FOREGROUND_PAUSE", default=True
        )
        # 600 s, not 60: coding-agent turns run 60-620 s, so a 60 s bound
        # expired mid-decode and each blob write fired under the live turn —
        # a ~1 GB/min unified-memory drumbeat that tripped macOS pressure
        # (banner) and stole decode (gate254-c4s -30%; manifest receipts
        # 2026-08-28 21:38-22:17, 9+ GB written across live OpenCode turns).
        # The cold tier is a cache: waiting out even a 10-minute turn costs
        # only delayed durability, never correctness. Inter-turn gaps drain
        # the queue (the pause loop samples every 50 ms).
        self._writer_pause_max_s = _env_float(
            "MTPLX_SSD_WRITER_FOREGROUND_PAUSE_MAX_S", 600.0
        )
        self._encode_yield_enabled = _env_flag(
            "MTPLX_SSD_ENCODE_FOREGROUND_YIELD", default=True
        )
        # Incremental encode (opt-in, MTPLX_SSD_INCREMENTAL_ENCODE=1): each
        # agent turn re-encodes the whole session on the model-owner thread
        # (eval + host copy of every KV block) and the writer re-hashes every
        # blob, although only the new tail is new on disk. With this on,
        # put_entry fingerprints every KV block on the GPU (one reduction per
        # tensor) and references a block whose content key matches the
        # session's last completed write instead of capturing it. Off by
        # default: the fingerprint is not a content identity. Flipping the
        # signs of any two float32 elements leaves both of its sums unchanged,
        # so a changed tensor can borrow its predecessor's blob and restore
        # the wrong state (tests/test_cold_tier_incremental_encode.py).
        self._incremental_encode = _env_flag(
            "MTPLX_SSD_INCREMENTAL_ENCODE", default=False
        )
        # Chats deleted by their user: no write of one may land any more (forget).
        self._forgotten: set[str] = set()
        # session_id -> {content key: full blob descriptor} of the newest
        # completed write; written by the writer thread, read at encode.
        self._block_memos: OrderedDict[str, dict[tuple, dict[str, Any]]] = OrderedDict()
        self._block_memos_lock = threading.Lock()
        self._block_memos_max = 16
        # Bounded in-memory progress checkpoints for interrupted streaming
        # spills: maps (entry_id, created_at_s, boundary_positions, block_size)
        # to {tensor_name: {dtype, shape, start, end, sha256, nbytes, was_new}}
        # so a retry after ColdEncodeInterrupted verifies and skips already-
        # flushed content-addressed blobs instead of re-encoding from block 0.
        self._spill_checkpoints: OrderedDict[
            tuple[Any, ...], dict[str, dict[str, Any]]
        ] = OrderedDict()
        self._spill_checkpoints_lock = threading.Lock()
        self._spill_checkpoints_max = 8
        # Bounded cross-turn LRU for block-chunked attention KV blobs: maps
        # (entry_identity_tuple, block_prefix_token_sha256, structural_path,
        #  dtype, shape, start, end) -> {"sha256", "nbytes"}
        # so an extending turn (new entry_id / created_at_s / boundaries) skips
        # re-encoding shared prefix blocks already written to disk.
        self._block_spill_cache: OrderedDict[
            tuple[Any, ...], dict[str, Any]
        ] = OrderedDict()
        self._block_spill_cache_max = 131_072
        # entry_id -> (token_hash, parsed token ids) for manifest rows. A row's
        # token list is immutable, so a prefix lookup parses each one once
        # instead of on every request; bounded by total cached tokens.
        self._row_tokens_memo: dict[str, tuple[str, array | tuple[int, ...]]] = {}
        self._row_tokens_memo_tokens = 0
        self._row_tokens_memo_lock = threading.Lock()
        # (entry_id, payload_mtime_ns) -> (has_recurrent, all_boundaries, hidden_boundaries, has_mtp_history)
        # Eliminates repeated 1+ MB payload.json disk scans during partial-prefix probes.
        self._boundary_index_cache: OrderedDict[
            tuple[str, int],
            tuple[bool, tuple[int, ...], tuple[int, ...], bool],
        ] = OrderedDict()
        self._boundary_index_cache_max = 4096
        self._boundary_index_lock = threading.Lock()
        # In-memory lightweight manifest metadata cache (no token_ids_json blobs)
        # validated via a retained read-only SQLite observer connection using
        # PRAGMA data_version (never raw open()/close() on the live DB file,
        # which drops process-wide POSIX fcntl locks on macOS).
        self._manifest_observer_lock = threading.Lock()
        self._manifest_observer_conn: sqlite3.Connection | None = None
        self._manifest_observer_dev: int | None = None
        self._manifest_observer_ino: int | None = None
        self._manifest_observer_epoch = 0
        self._manifest_meta_lock = threading.Lock()
        self._manifest_meta_sig: tuple[Any, ...] | None = None
        self._manifest_meta_by_model: dict[tuple[str, int], tuple[dict[str, Any], ...]] = {}
        self._stop = threading.Event()
        self._base_lock = threading.RLock()
        self._read_along_holds: dict[object, str] = {}
        self._disk_usage_lock = threading.Lock()
        self._disk_usage_cache: dict[str, int | float] | None = None
        self._disk_usage_scan_running = False
        # Bumped by every store mutation (write commit, eviction, archive,
        # orphan cleanup). A snapshot records the generation it was taken
        # at; a snapshot whose generation still matches is exact no matter
        # how old it is, and a rescan is only ever due for a changed store.
        self._store_generation = 0
        # stats() aggregate snapshot: exact while _store_generation is
        # unchanged; TTL bounds staleness against out-of-process writers.
        self._manifest_stats_lock = threading.Lock()
        self._manifest_stats_cache: dict[str, Any] | None = None
        self._orphan_cleanup_running = False
        self._cleanup_holds_scan_slot = False
        # Writes in flight, guarded by _base_lock: the entry directory and
        # blob digests a write will reference once its manifest row lands.
        # Blobs reach disk in phase 2 (no lock) before the row does, and a
        # dedupe hit re-references a blob the manifest may not name yet, so
        # the orphan cleanup consults these before deleting anything.
        self._inflight_entry_dirs: Counter[str] = Counter()
        self._inflight_blob_hashes: Counter[str] = Counter()
        # Disk bytes that admitted writes may still add, guarded by
        # _base_lock. A write reserves before its first blob and releases
        # once its manifest row is installed or it gives up, so two writers
        # (the owner-thread spill and the writer thread) cannot both spend
        # the same free space above the floor.
        self._reserved_bytes = 0
        self._stats_lock = threading.Lock()
        self._stats: dict[str, int | float | str | bool | None] = {
            "format_version": COLD_TIER_FORMAT_VERSION,
            "mode": self.mode,
            "dir": str(self.base_dir),
            "max_bytes": self.max_bytes,
            "min_prefix_tokens": self.min_prefix_tokens,
            "block_size": self.block_size,
            "writes_enqueued": 0,
            "writes_completed": 0,
            # What really went to the drive: files that were there already cost nothing.
            "written_bytes_since_start": 0,
            "write_failures": 0,
            "write_only_skips": 0,
            "skipped_too_short": 0,
            "skipped_queue_full": 0,
            "skipped_size_cap": 0,
            # The disk above the floor had no room for this write; the copy
            # already saved was kept.
            "skipped_no_disk_room": 0,
            "skipped_serialize_error": 0,
            "deduped_blob_hits": 0,
            "entries_evicted": 0,
            # Unrestorable/corrupt entries and entries this server can never
            # restore (ServerIdentity): taken first when room is needed, and
            # foreign entries unused past foreign_max_age_days are expired.
            "corrupt_entries_evicted": 0,
            "dead_model_path_entries_evicted": 0,
            "dead_model_path_bytes_evicted": 0,
            "foreign_entries_evicted": 0,
            "foreign_bytes_evicted": 0,
            "foreign_entries_expired": 0,
            "foreign_bytes_expired": 0,
            "foreign_max_age_days": round(self._foreign_max_age_s / 86400.0, 3),
            "last_foreign_expiry": None,
            "restore_hits": 0,
            "restore_misses": 0,
            "restore_failures": 0,
            "corrupt_entries": 0,
            "orphan_cleanup_runs": 0,
            "orphan_cleanup_files_deleted": 0,
            "orphan_cleanup_dirs_deleted": 0,
            "orphan_cleanup_disk_bytes_deleted": 0,
            "orphan_cleanup_last_s": 0.0,
            "last_write_s": None,
            # The newest write that did not land: {"reason", "message",
            # "prefix_len", "at_s"}, the message in plain words.
            "last_write_skip": None,
            # Post-install evictions put off because a request arrived; the
            # next write settles the store back under its cap.
            "settle_deferred": 0,
            "last_restore_s": None,
            "last_miss_reason": None,
            "last_archive_path": None,
            "encode_yields_foreground": 0,
            # Issue #505: the owner-thread encode in units. The longest unit
            # is the longest a request can have waited behind this tier, so
            # a stall names itself here instead of in a watchdog line.
            "encode_units": 0,
            "encode_slow_units": 0,
            "encode_longest_unit_s": 0.0,
            "encode_longest_unit": None,
            "writer_foreground_pauses": 0,
            "writer_foreground_pause_s": 0.0,
            "writer_pause_expired_busy": 0,
            "incremental_encode": self._incremental_encode,
            "incremental_encodes": 0,
            "incremental_reused_blobs": 0,
            "incremental_reused_bytes": 0,
            "incremental_missing_blobs": 0,
            "deferred_encode": _deferred_encode_enabled(),
            "blob_compression": self._blob_compression,
            "writes_staged_async": 0,
            "staged_encodes_completed": 0,
            "staged_encodes_aborted": 0,
            "compressed_blobs_written": 0,
            "compression_bytes_saved": 0,
            "spill_resumed_blobs": 0,
            "spill_resumed_bytes": 0,
        }
        self._ensure_store()
        self._writer = threading.Thread(
            target=self._writer_loop,
            name="mtplx-sessionbank-ssd-writer",
            daemon=True,
        )
        self._writer.start()
        self_ref = weakref.ref(self)

        def _close_at_exit(ref: "weakref.ref[SessionBankColdTier]" = self_ref) -> None:
            inst = ref()
            if inst is not None:
                try:
                    inst.close()
                except Exception:
                    pass

        self._atexit_hook: Callable[[], None] | None = _close_at_exit
        atexit.register(_close_at_exit)
        # #493: reconcile the store against its manifest once at open, in the
        # background. The walk yields to foreground traffic, takes the store
        # lock only per directory batch, and never blocks the boot or the
        # first request; it also installs the first disk-usage snapshot, so
        # the first write does not walk the store itself. A fresh store has
        # nothing to reconcile and skips the pass.
        if self.enabled and self._store_has_content():
            self._start_orphan_cleanup(at_start=True)

    def _store_has_content(self) -> bool:
        for name in ("entries", "blobs", "evicted_entries"):
            root = self.base_dir / name
            try:
                with os.scandir(root) as it:
                    if next(it, None) is not None:
                        return True
            except OSError:
                continue
        return False

    @property
    def enabled(self) -> bool:
        return self.mode in {"on", "write-only"}

    @property
    def restorable(self) -> bool:
        return self.mode == "on"

    @property
    def store_generation(self) -> int:
        """Monotonic mutation epoch bumped only on cold entry commit, eviction, or archive."""
        return self._generation_now()

    def put_entry(
        self,
        entry: Any,
        *,
        capabilities: list[str] | tuple[str, ...] | None = None,
        raise_on_yield: bool = False,
    ) -> bool:
        """Encode an entry and enqueue it for the writer thread.

        raise_on_yield: when True (the idle-lane cold_enqueue job), a
        foreground arrival mid-encode raises ColdEncodeInterrupted so the
        caller can re-dispatch for the next quiet window. Default False keeps
        every legacy caller's contract: the interrupt is swallowed and the
        write is simply skipped for this attempt.
        """
        if self.mode == "off" or self._stop.is_set():
            return False
        token_ids = tuple(int(token) for token in getattr(entry, "token_ids"))
        if len(token_ids) < self.min_prefix_tokens:
            self._inc("skipped_too_short")
            return False
        estimated_nbytes = max(0, int(getattr(entry, "nbytes", 0) or 0))
        if not self._admit_write(estimated_nbytes):
            return False
        boundaries = _states_to_write(entry)
        pinned_positions = getattr(entry, "pinned_boundary_positions", None)
        rotatable_positions = getattr(entry, "rotatable_pinned_positions", None)
        pinned_preamble = bool(getattr(entry, "pinned_preamble", False))
        boundary_aux_state = getattr(entry, "boundary_aux_state", None)
        # Safe two-stage serialization: live MLX arrays NEVER cross onto the
        # background writer thread (#169). When async staging is enabled
        # (default, unless incremental GPU block-fingerprinting is opted in),
        # the owner thread only evaluates and copies finalized row-major CPU
        # bytes into an immutable StagedPayload (bounded <= 32 MiB units,
        # never aliasing mutable GPU buffers), deferring axis-2 block slicing,
        # optional compression, SHA-256 hashing, and disk I/O to the single
        # bounded writer thread with per-unit foreground pausing.
        should_abort = self.encode_should_abort()
        use_async_stage = _deferred_encode_enabled() and not self._incremental_encode
        memo_key: str | None = None
        reuse: dict[tuple, dict[str, Any]] | None = None
        if not use_async_stage and self._incremental_encode:
            session_id = getattr(entry, "session_id", None)
            memo_key = str(session_id) if session_id else None
            # An empty memo still fingerprints, so the next turn can reuse.
            reuse = dict(self._block_memo(memo_key))
        staged_payload: StagedPayload | None = None
        encoded: Any = None
        try:
            if use_async_stage:
                staged_payload = stage_payload(
                    cache_snapshot=getattr(entry, "cache_snapshot"),
                    logits=getattr(entry, "logits"),
                    hidden=getattr(entry, "hidden"),
                    mtp_history_snapshot=getattr(entry, "mtp_history_snapshot", None),
                    gdn_boundaries=boundaries,
                    has_recurrent=bool(getattr(entry, "has_recurrent", False)),
                    block_size=self.block_size,
                    should_abort=should_abort,
                    on_unit=self._observe_encode_unit,
                    pinned_boundary_positions=pinned_positions,
                    rotatable_pinned_positions=rotatable_positions,
                    pinned_preamble=pinned_preamble,
                    boundary_aux_state=boundary_aux_state,
                )
            else:
                encoded = encode_payload(
                    cache_snapshot=getattr(entry, "cache_snapshot"),
                    logits=getattr(entry, "logits"),
                    hidden=getattr(entry, "hidden"),
                    mtp_history_snapshot=getattr(entry, "mtp_history_snapshot", None),
                    gdn_boundaries=boundaries,
                    has_recurrent=bool(getattr(entry, "has_recurrent", False)),
                    block_size=self.block_size,
                    should_abort=should_abort,
                    on_unit=self._observe_encode_unit,
                    reuse=reuse,
                    pinned_boundary_positions=pinned_positions,
                    rotatable_pinned_positions=rotatable_positions,
                    pinned_preamble=pinned_preamble,
                    boundary_aux_state=boundary_aux_state,
                )
        except ColdEncodeInterrupted:
            self._release_pending(estimated_nbytes)
            self._inc("encode_yields_foreground")
            if raise_on_yield:
                raise
            return False
        except Exception as exc:
            self._release_pending(estimated_nbytes)
            self._inc("skipped_serialize_error")
            logger.warning("SessionBank SSD serialize skipped: %s: %s", type(exc).__name__, exc)
            return False
        if should_abort is not None:
            # Fence the encode's GPU work inside this idle item. The byte
            # capture above schedules evals whose command buffers otherwise
            # drain into whatever runs next — measured as 0.66-0.75 s of
            # unattributed prompt-state wall plus a decode dip on the
            # following request when an arrival landed on the tail
            # (gate254-y1 vs gate254-y2, 2026-08-07). Synchronizing here
            # keeps the tail in the idle window where the scheduler already
            # accounts for it, and the per-tensor abort check above bounds
            # how much work can pile up before an arrival is noticed.
            try:
                import mlx.core as _mx

                _mx.synchronize()
            except Exception:
                pass
        if staged_payload is not None:
            actual_bytes = int(staged_payload.nbytes)
            payload_nbytes = actual_bytes
        else:
            actual_bytes = int(encoded.nbytes)
            payload_nbytes = actual_bytes + int(encoded.reused_nbytes)
        extra_bytes = max(0, actual_bytes - estimated_nbytes)
        if extra_bytes > 0:
            with self._stats_lock:
                self._pending_bytes += extra_bytes
        pinned_nbytes = estimated_nbytes + extra_bytes
        metadata = self._metadata_for_entry(
            entry,
            capabilities=capabilities or (),
            payload_nbytes=payload_nbytes,
        )
        if encoded is not None and encoded.reused:
            self._inc("incremental_encodes")
            self._inc("incremental_reused_blobs", len(encoded.reused))
            self._inc("incremental_reused_bytes", encoded.reused_nbytes)
        pending = PendingWrite(
            entry_id=str(metadata["entry_id"]),
            token_ids=token_ids,
            metadata=metadata,
            payload_spec=None if staged_payload is not None else encoded.spec,
            tensors={} if staged_payload is not None else encoded.tensors,
            staged=staged_payload,
            pinned_nbytes=pinned_nbytes,
            reused_blobs={} if staged_payload is not None else encoded.reused,
            fingerprints={} if staged_payload is not None else encoded.fingerprints,
            memo_key=memo_key,
        )
        if self._stop.is_set():
            self._release_pending(pinned_nbytes)
            return False
        try:
            self._queue.put_nowait(pending)
        except queue.Full:
            self._release_pending(pending.pinned_nbytes)
            self._inc("skipped_queue_full")
            logger.warning(
                "SessionBank SSD writer queue full; skipping prefix_len=%d token_hash=%s",
                len(token_ids),
                metadata["token_hash"],
            )
            return False
        if self._stop.is_set():
            self.cancel_pending()
            return False
        self._inc("writes_enqueued")
        if staged_payload is not None:
            self._inc("writes_staged_async")
        return True

    @property
    def spill_threshold_bytes(self) -> int:
        """Entries at or above this cannot ride the staged writer queue
        (put_entry holds the fully encoded payload in RAM behind a backlog
        budget) and must use :meth:`spill_entry`'s streaming path."""
        return int(self._backlog_budget_bytes)

    def remaining_hourly_write_budget_bytes(self) -> int:
        """Bytes left in the rolling 1-hour SSD write budget."""
        now = time.time()
        with self._stats_lock:
            while self._written_window and self._written_window[0][0] < now - 3600:
                self._written_window.popleft()
            written_last_hour = sum(nbytes for _, nbytes in self._written_window)
            return max(0, int(self._write_budget_per_hour_bytes) - int(written_last_hour))

    def _admit_hourly(self, estimated_nbytes: int) -> bool:
        """The hourly-write-budget half of _admit_write, for writes that
        never stage bytes in the queue (spill_entry)."""
        now = time.time()
        with self._stats_lock:
            while self._written_window and self._written_window[0][0] < now - 3600:
                self._written_window.popleft()
            written_last_hour = sum(nbytes for _, nbytes in self._written_window)
            if (
                written_last_hour + max(0, estimated_nbytes)
                > self._write_budget_per_hour_bytes
            ):
                self._stats["skipped_write_budget"] = (
                    int(self._stats.get("skipped_write_budget", 0) or 0) + 1
                )
                return False
        return True

    def _warn_spill_size_capped(
        self, entry: Any, estimated: int, effective_cap: int
    ) -> None:
        """One console line per session when a spill is refused for size.

        skipped_size_cap was a silent in-memory counter — a session bigger
        than the effective cap lost durability with no trace, and the
        user's next restart paid a full re-prefill with nothing to explain
        it (the 2026-08-27 48G-sim finding: a 4 TB disk at 28 GiB free
        capped the lane at ~7 GiB and every 100k+ session skipped mutely,
        the exact #278 silence class in a new lane). Same dedup shape as
        warn_oversized_snapshot_skip: first refusal per session speaks,
        repeats stay counters.
        """
        session_id = getattr(entry, "session_id", None)
        with self._stats_lock:
            warned = getattr(self, "_size_cap_warned_sessions", None)
            if warned is None:
                warned = set()
                self._size_cap_warned_sessions = warned
            if session_id in warned:
                return
            warned.add(session_id)
        try:
            free_gib = shutil.disk_usage(self.base_dir).free / GIB
        except Exception:
            free_gib = -1.0
        logger.warning(
            "SessionBank SSD spill skipped for session %s: entry ~%.1f GiB "
            "exceeds the effective cap %.1f GiB (the configured cap, or what "
            "free disk above the %d GiB floor allows; free disk %.1f GiB). "
            "The session stays warm in RAM but will re-prefill after a "
            "restart. Free disk space or raise the cap to restore durability "
            "for sessions this large.",
            session_id or "<anon>",
            estimated / GIB,
            effective_cap / GIB,
            LOW_DISK_FLOOR_BYTES // GIB,
            free_gib,
        )

    def spill_entry(
        self,
        entry: Any,
        *,
        capabilities: list[str] | tuple[str, ...] | None = None,
        raise_on_yield: bool = False,
        give_up_at_s: float | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> bool:
        """Stream one entry to disk tensor-by-tensor, no RAM staging.

        put_entry encodes the WHOLE payload into queue-staged bytes behind
        a 4 GiB backlog budget — so a >4 GiB session could never persist,
        and the RAM per-session cap (8 GiB on the 48 GB tier) excluded the
        very coding-agent sessions whose re-prefill costs minutes (#305's
        514 s TTFT loop; #323's live-ref sessions never reached SSD at
        all). Here each tensor is encoded (one bounded eval — lazy COW
        snapshot views materialize per tensor/block), hashed, written or
        deduped, and dropped before the next starts: the high-water mark
        is one tensor, not the payload. Runs on the caller's thread (the
        idle lane) with the same per-tensor foreground yield as put_entry;
        the writer thread is not involved.

        The on-disk result is byte-compatible with put_entry — same
        content-addressed blobs, same payload.json shape, same manifest
        row — so lookups and restores cannot tell the paths apart.

        Replacement is a transaction, in this order: reserve the disk the
        new copy may need, write its blobs, install its manifest row, and
        only then retire older entries for the cap. The copy a restore
        would use today stays whole until its successor is installed, so a
        failed or interrupted write, a full disk or a killed process leaves
        one restorable copy (2026-09-29: evicting first left none between
        20:55 and 20:56, and a 138K request had nothing to restore).

        ``give_up_at_s`` is a ``time.monotonic()`` deadline for a caller that
        runs the spill as foreground work itself: the memory guard, writing
        an entry out before it lets it go. The foreground signal is not
        polled then (that caller is the work it reports); the spill stops at
        the deadline instead, the same way it yields: nothing restorable is
        left behind.

        ``stop`` is for a caller on a thread of its own (:mod:`.chat_save`):
        nobody waits behind it, so it goes on beside foreground work until
        ``stop()`` says so. It has no MLX array and no GPU work to wait for.
        """
        if self.mode == "off":
            return False
        token_ids = tuple(int(token) for token in getattr(entry, "token_ids"))
        if len(token_ids) < self.min_prefix_tokens:
            self._inc("skipped_too_short")
            return False
        if stop is not None:
            should_abort = stop
        elif give_up_at_s is None:
            should_abort = self.encode_should_abort()
        else:
            deadline = float(give_up_at_s)

            def should_abort() -> bool:
                return time.monotonic() >= deadline

        estimated = int(getattr(entry, "nbytes", 0) or 0)
        if estimated <= 0:
            estimated = int(getattr(entry, "held_nbytes", 0) or 0)
        if estimated <= 0:
            estimated = int(getattr(entry, "oversized_nbytes", 0) or 0)
        if not self._admit_hourly(estimated):
            return False
        metadata = self._metadata_for_entry(
            entry, capabilities=capabilities or (), payload_nbytes=estimated
        )
        entry_id = str(metadata["entry_id"])
        entry_hash_prefix = entry_id[:2]
        final_dir = self.base_dir / "entries" / entry_hash_prefix / entry_id
        entry_dir_rel = f"entries/{entry_hash_prefix}/{entry_id}"
        self._ensure_disk_usage_snapshot(inline=False)
        # This runs on the model-owner thread: it must never walk the store.
        # Orphans that price it over the cap are reclaimed in the background
        # and are not charged to this spill meanwhile.
        self._reclaim_orphans_if_over_cap(estimated, inline=False)

        # The owner thread yields back to the scheduler rather than waiting
        # behind foreground work. In particular, never pause with _base_lock
        # held: a foreground restore may need that same lock.
        def yield_to_foreground() -> None:
            if self._stop.is_set() or (should_abort is not None and should_abort()):
                raise ColdEncodeInterrupted()

        try:
            # Before anything is reserved or claimed: a spill that would
            # yield at its first tensor should not hold disk it never uses.
            yield_to_foreground()
        except ColdEncodeInterrupted:
            self._inc("encode_yields_foreground")
            if raise_on_yield:
                raise
            return False
        with self._base_lock:
            self._ensure_store()
            if final_dir.exists():
                if self._entry_in_manifest(entry_id):
                    self._touch_entry(entry_id, bump_hits=False)
                    return True
                self._archive_orphan_entry_dir(final_dir, entry_id)
            # A streamed payload's physical size is known only once it is
            # encoded, so the whole logical size is reserved: an upper
            # bound, because blobs the store already holds (the entry this
            # one replaces, kept until it is installed) are deduplicated.
            budget = self._admit_write_room(
                estimated,
                entry_nbytes=estimated,
                prefix_len=len(token_ids),
                warn_size_cap=lambda cap: self._warn_spill_size_capped(
                    entry, estimated, cap
                ),
            )
            if budget is None:
                return False
            self._claim_inflight(entry_dirs=(entry_dir_rel,))
        claimed_digests: set[str] = set()
        try:
            stored = self._spill_entry_admitted(
                entry,
                metadata=metadata,
                entry_id=entry_id,
                entry_hash_prefix=entry_hash_prefix,
                final_dir=final_dir,
                token_ids=token_ids,
                raise_on_yield=raise_on_yield,
                claimed_digests=claimed_digests,
                should_abort=should_abort,
                gpu_work=stop is None,
            )
        finally:
            self._release_inflight(entry_dirs=(entry_dir_rel,), digests=claimed_digests)
            self._release_reserved(estimated)
        if stored:
            # Only now, with the new entry installed, may anything older
            # (the entry it replaces included) be retired for the cap.
            self._settle_to_cap(keep=entry_id, on_yield=yield_to_foreground)
        return stored

    def _claim_inflight(
        self, *, entry_dirs: tuple[str, ...] = (), digests: set[str] | None = None
    ) -> None:
        """Mark an entry directory and blob digests as owned by a write in
        flight; the orphan cleanup will not delete them until released.
        Counted, not flagged: two writes may reference one blob."""
        with self._base_lock:
            for rel in entry_dirs:
                self._inflight_entry_dirs[rel] += 1
            for digest in digests or ():
                self._inflight_blob_hashes[digest] += 1

    def _release_inflight(
        self, *, entry_dirs: tuple[str, ...] = (), digests: set[str] | None = None
    ) -> None:
        with self._base_lock:
            for rel in entry_dirs:
                if self._inflight_entry_dirs[rel] <= 1:
                    del self._inflight_entry_dirs[rel]
                else:
                    self._inflight_entry_dirs[rel] -= 1
            for digest in digests or ():
                if self._inflight_blob_hashes[digest] <= 1:
                    del self._inflight_blob_hashes[digest]
                else:
                    self._inflight_blob_hashes[digest] -= 1

    def _get_spill_checkpoint(
        self, key: tuple[Any, ...]
    ) -> dict[str, dict[str, Any]]:
        with self._spill_checkpoints_lock:
            saved = self._spill_checkpoints.get(key)
            if saved is None:
                return {}
            self._spill_checkpoints.move_to_end(key)
            return dict(saved)

    def _store_spill_checkpoint(
        self, key: tuple[Any, ...], progress: dict[str, dict[str, Any]]
    ) -> None:
        if not progress:
            return
        with self._spill_checkpoints_lock:
            self._spill_checkpoints[key] = dict(progress)
            self._spill_checkpoints.move_to_end(key)
            while len(self._spill_checkpoints) > self._spill_checkpoints_max:
                self._spill_checkpoints.popitem(last=False)

    def _drop_spill_checkpoint(self, key: tuple[Any, ...]) -> None:
        with self._spill_checkpoints_lock:
            self._spill_checkpoints.pop(key, None)

    def _get_block_spill_entry(
        self, key: tuple[Any, ...]
    ) -> dict[str, Any] | None:
        with self._spill_checkpoints_lock:
            saved = self._block_spill_cache.get(key)
            if saved is None:
                return None
            self._block_spill_cache.move_to_end(key)
            return dict(saved)

    def _store_block_spill_entry(
        self, key: tuple[Any, ...], record: dict[str, Any]
    ) -> None:
        with self._spill_checkpoints_lock:
            self._block_spill_cache[key] = dict(record)
            self._block_spill_cache.move_to_end(key)
            while len(self._block_spill_cache) > self._block_spill_cache_max:
                self._block_spill_cache.popitem(last=False)

    def _drop_block_spill_entry(self, key: tuple[Any, ...]) -> None:
        with self._spill_checkpoints_lock:
            self._block_spill_cache.pop(key, None)

    def _spill_entry_admitted(
        self,
        entry: Any,
        *,
        metadata: dict[str, Any],
        entry_id: str,
        entry_hash_prefix: str,
        final_dir: Path,
        token_ids: tuple[int, ...],
        raise_on_yield: bool,
        claimed_digests: set[str],
        should_abort: Callable[[], bool] | None,
        gpu_work: bool = True,
    ) -> bool:
        tensor_blobs: dict[str, dict[str, Any]] = {}
        written_was_new: dict[str, bool] = {}
        written_state = {
            "logical": 0,
            "physical": 0,
            "deduped_hits": 0,
            "resumed_blobs": 0,
            "resumed_bytes": 0,
        }
        def _check_spill_abort() -> None:
            if self._stop.is_set():
                raise ColdEncodeInterrupted()
            if should_abort is not None:
                try:
                    busy = bool(should_abort())
                except Exception:
                    busy = False
                if busy:
                    raise ColdEncodeInterrupted()

        cache_snapshot = getattr(entry, "cache_snapshot")
        mtp_history_snapshot = getattr(entry, "mtp_history_snapshot", None)
        boundaries = _states_to_write(entry)
        checkpoint_key = (
            entry_id,
            getattr(entry, "created_at_s", None),
            tuple(int(r[0]) for r in boundaries),
            tuple(sorted(int(k) for k in (getattr(entry, "boundary_aux_state", None) or {}))),
            int(self.block_size),
        )
        policy_fp = getattr(entry, "policy_fingerprint", None)
        entry_identity_tuple = (
            str(getattr(entry, "model_path", "")),
            getattr(entry, "template_hash", None),
            policy_fp,
            getattr(entry, "trunk_fingerprint", None) or _derive_trunk_fp(policy_fp),
            getattr(entry, "bank_schema_version", None),
            getattr(entry, "execution_profile_digest", None),
            getattr(entry, "kv_layout", None),
            getattr(entry, "compute_mode", None),
            getattr(entry, "mtp_history_policy", None),
            getattr(entry, "draft_head_identity", None),
            getattr(entry, "hidden_variant", None),
            bool(getattr(entry, "mtp_enabled", False)),
            int(self.block_size),
        )
        block_prefix_hashes = _rolling_block_prefix_hashes(token_ids, int(self.block_size))
        prior_checkpoint = self._get_spill_checkpoint(checkpoint_key)
        current_checkpoint: dict[str, dict[str, Any]] = {}
        cache_rotating_layers = _rotating_layer_indices(
            getattr(cache_snapshot, "meta_states", None)
        )
        mtp_rotating_layers = _rotating_layer_indices(
            getattr(mtp_history_snapshot, "meta_states", None)
            if mtp_history_snapshot is not None
            else None
        )
        codec: _ResumableSpillCodec | None = _ResumableSpillCodec(
            tier=self,
            token_ids=token_ids,
            entry_identity_tuple=entry_identity_tuple,
            block_prefix_hashes=block_prefix_hashes,
            cache_rotating_layers=cache_rotating_layers,
            mtp_rotating_layers=mtp_rotating_layers,
            cache_states_id=id(cache_snapshot.states),
            mtp_states_id=(
                id(mtp_history_snapshot.states)
                if mtp_history_snapshot is not None
                else None
            ),
            prior_checkpoint=prior_checkpoint,
            current_checkpoint=current_checkpoint,
            tensor_blobs=tensor_blobs,
            written_was_new=written_was_new,
            written_state=written_state,
            claimed_digests=claimed_digests,
            block_size=self.block_size,
            should_abort=should_abort,
            on_unit=self._observe_encode_unit,
        )
        # On the model's thread a waiting request stops the write after the
        # piece under way: one at a time there.
        pool = None if gpu_work else ThreadPoolExecutor(_PIECE_WRITERS, "mtplx-chat-save-piece")
        write_sink: _WriteThroughTensors | None = _WriteThroughTensors(
            tier=self,
            tensor_blobs=tensor_blobs,
            written_was_new=written_was_new,
            written_state=written_state,
            claimed_digests=claimed_digests,
            should_abort=should_abort,
            pool=pool,
        )
        codec.tensors = write_sink
        try:
            _check_spill_abort()
            payload_spec = build_payload_spec(
                codec,
                cache_snapshot=cache_snapshot,
                logits=getattr(entry, "logits"),
                hidden=getattr(entry, "hidden"),
                mtp_history_snapshot=mtp_history_snapshot,
                gdn_boundaries=boundaries,
                has_recurrent=bool(getattr(entry, "has_recurrent", False)),
                pinned_boundary_positions=getattr(entry, "pinned_boundary_positions", None),
                rotatable_pinned_positions=getattr(entry, "rotatable_pinned_positions", None),
                pinned_preamble=bool(getattr(entry, "pinned_preamble", False)),
                boundary_aux_state=getattr(entry, "boundary_aux_state", None),
            )
            write_sink.settle()
        except ColdEncodeInterrupted:
            if prior_checkpoint or current_checkpoint:
                merged = dict(prior_checkpoint)
                merged.update(current_checkpoint)
                self._store_spill_checkpoint(checkpoint_key, merged)
            self._inc("encode_yields_foreground")
            if raise_on_yield:
                raise
            return False
        except OSError as exc:
            self._drop_spill_checkpoint(checkpoint_key)
            # A blob write the disk refused (ENOSPC, EIO). Nothing of this
            # entry is restorable yet; its blobs are orphans for the
            # cleanup, and the copy it was replacing is untouched.
            self._record_write_failure(entry_id, len(token_ids), exc)
            return False
        except Exception as exc:
            self._drop_spill_checkpoint(checkpoint_key)
            self._inc("skipped_serialize_error")
            logger.warning(
                "SessionBank SSD spill skipped: %s: %s", type(exc).__name__, exc
            )
            return False
        finally:
            if pool is not None:
                pool.shutdown()  # waits: nothing of this chat is written once its claims are gone
            if codec is not None:
                codec.release_transient_refs()
            if write_sink is not None:
                write_sink.release_transient_refs()
            cache_snapshot = None
            mtp_history_snapshot = None
            boundaries = ()
            codec = None
            write_sink = None
        try:
            _check_spill_abort()
            if should_abort is not None and gpu_work:
                # Same fencing rationale as put_entry: the per-tensor evals
                # above schedule GPU work whose command buffers must drain in
                # this idle window, not into the next request's decode.
                try:
                    import mlx.core as _mx

                    _mx.synchronize()
                except Exception:
                    pass
                _check_spill_abort()
            metadata["logical_nbytes"] = int(written_state["logical"])
            metadata["physical_nbytes"] = int(written_state["physical"])
            metadata["deduped_nbytes"] = max(
                0, int(written_state["logical"]) - int(written_state["physical"])
            )
            metadata["nbytes"] = max(
                int(metadata.get("nbytes", 0) or 0), int(written_state["logical"])
            )
            all_bpos, hid_bpos = _extract_gdn_boundary_positions_from_payload_spec(payload_spec)
            metadata["has_recurrent"] = bool(payload_spec.get("has_recurrent", False))
            metadata["gdn_boundary_positions"] = all_bpos
            metadata["gdn_boundary_hidden_positions"] = hid_bpos
            metadata["gdn_boundary_count"] = len(all_bpos)
            payload = {
                "format_version": COLD_TIER_FORMAT_VERSION,
                "metadata": metadata,
                "payload_spec": payload_spec,
                "tensor_names": sorted(tensor_blobs),
                "tensor_blobs": tensor_blobs,
            }
            payload_text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            _check_spill_abort()
            outcome = self._install_entry(
                entry_id=entry_id,
                entry_hash_prefix=entry_hash_prefix,
                final_dir=final_dir,
                payload_text=payload_text,
                metadata=metadata,
                prefix_len=len(token_ids),
                on_yield=_check_spill_abort,
            )
        except ColdEncodeInterrupted:
            if prior_checkpoint or current_checkpoint:
                merged = dict(prior_checkpoint)
                merged.update(current_checkpoint)
                self._store_spill_checkpoint(checkpoint_key, merged)
            self._inc("encode_yields_foreground")
            if raise_on_yield:
                raise
            return False
        self._drop_spill_checkpoint(checkpoint_key)
        if outcome == _INSTALL_FAILED:
            return False
        if outcome == _INSTALL_PRESENT:
            return True
        self._inc("writes_completed")
        self._inc("spill_writes_completed")
        if written_state["resumed_blobs"] > 0:
            self._inc("spill_resumed_blobs", int(written_state["resumed_blobs"]))
            self._inc("spill_resumed_bytes", int(written_state["resumed_bytes"]))
        with self._stats_lock:
            self._stats["last_write_s"] = time.time()
            self._written_window.append(
                (
                    time.time(),
                    int(written_state["physical"] or written_state["logical"]),
                )
            )
        logger.info(
            "SessionBank SSD spilled entry_id=%s prefix_len=%d nbytes=%d",
            entry_id,
            len(token_ids),
            int(written_state["logical"]),
        )
        return True

    def record_accepted_restore(
        self,
        entry_id: str,
        *,
        exact_point_taken: bool = False,
    ) -> None:
        """Commit SSD hit telemetry and LRU touch only after the caller accepts a restore."""
        self._inc("restore_hits")
        if exact_point_taken:
            self._inc("prefix_restores_at_exact_point")
        with self._stats_lock:
            self._stats["last_restore_s"] = time.time()
            self._stats["last_miss_reason"] = None
        if entry_id:
            self._touch_entry(str(entry_id))

    @staticmethod
    def _payload_spec_has_aux_key(
        payload_spec: dict[str, Any], pos: int, key: str
    ) -> bool:
        raw_aux = payload_spec.get("boundary_aux_state")
        if not isinstance(raw_aux, dict):
            return False
        node = raw_aux.get(str(int(pos)))
        if not isinstance(node, dict) or node.get("kind") != "dict":
            return False
        for item in node.get("items") or ():
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                continue
            k_node, v_node = item
            if (
                isinstance(k_node, dict)
                and k_node.get("kind") == "str"
                and k_node.get("value") == key
                and isinstance(v_node, dict)
                and v_node.get("kind") != "none"
            ):
                return True
        return False

    def _inspect_exact_row(
        self,
        row: sqlite3.Row,
        tokens: array | tuple[int, ...],
        *,
        min_len: int,
        hidden_variant: str | None,
        mtp_history_policy: str | None,
        require_mtp_history: bool | None,
        require_block_draft_ring: bool,
        has_runtime_block_draft_ring: bool,
        trunk_fingerprint: str | None,
        draft_head_identity: str | None,
        expected_schema_version: int | None,
        execution_profile_digest: str | None,
        kv_layout: str | None,
        compute_mode: str | None,
        eff_strict_v3: bool,
        verify_payload: bool,
        require_equal_length_logits: bool,
        count_corrupt: bool,
        conn_box: list[sqlite3.Connection | None] | None = None,
        query_hash_cache: dict[int, str] | None = None,
        query_q_bytes_box: list[bytes | None] | None = None,
    ) -> tuple[dict[str, Any] | None, str | None, bool]:
        """Validate one manifest row (and optionally ``payload.json``) with zero tensor I/O.

        Shared by ``best_exact_prefix_metadata`` (probe) and ``lookup`` (decode)
        so eligibility rules never drift between planning and execution.
        Returns ``(info_or_none, miss_reason_or_none, below_floor)``.
        """
        from mtplx.session_bank import bank_header_mismatch_reason
        from mtplx.vision.splice import inside_image

        row_plen = int(row["prefix_len"] or 0)
        if row_plen <= 0 or row_plen > len(tokens):
            return None, None, False
        # On a cold token-memo miss, fast-reject non-matching SHA-256 hashes
        # before pulling bulky token_ids_json blobs out of SQLite. Matches
        # still verify exact token equality below.
        if query_hash_cache is not None and query_q_bytes_box is not None:
            eid = str(row["entry_id"])
            row_th = str(row["token_hash"])
            with self._row_tokens_memo_lock:
                memo_hit = self._row_tokens_memo.get(eid)
            if (memo_hit is None or memo_hit[0] != row_th) and _is_sha256_hex(row_th):
                expected_hash = query_hash_cache.get(row_plen)
                if expected_hash is None:
                    q_bytes = query_q_bytes_box[0]
                    if q_bytes is None:
                        try:
                            q_bytes = token_id_bytes(tokens)
                        except OverflowError:
                            q_bytes = b""
                        query_q_bytes_box[0] = q_bytes
                    if len(q_bytes) >= row_plen * 8:
                        expected_hash = hashlib.sha256(
                            q_bytes[: row_plen * 8]
                        ).hexdigest()
                        query_hash_cache[row_plen] = expected_hash
                if expected_hash and row_th != expected_hash:
                    return None, None, False

        prefix = self._row_token_ids(row, conn_box=conn_box)
        if not prefix or not _starts_with(tokens, prefix):
            return None, None, False
        if min_len > 0 and len(prefix) < min_len:
            return None, None, True
        if int(row["format_version"]) != COLD_TIER_FORMAT_VERSION:
            return None, "ssd_format_mismatch", False
        epoch = row["mtp_snapshot_epoch"]
        if epoch is not None and int(epoch) != int(row["snapshot_epoch"]):
            return None, "ssd_mtp_epoch_mismatch", False
        if len(prefix) < len(tokens) and inside_image(tokens, len(prefix)):
            return None, "no_snapshot_coverage", False
        row_miss = _exact_row_mtp_miss_reason(
            row,
            lookup_len=len(tokens),
            prefix_len=len(prefix),
            hidden_variant=hidden_variant,
            mtp_history_policy=mtp_history_policy,
            require_mtp_history=require_mtp_history,
            trunk_fingerprint=trunk_fingerprint,
            draft_head_identity=draft_head_identity,
        )
        if row_miss is not None:
            return None, row_miss, False
        header_miss = bank_header_mismatch_reason(
            row["policy_fingerprint"],
            expected_schema_version=expected_schema_version,
            execution_profile_digest=execution_profile_digest,
            kv_layout=kv_layout,
            compute_mode=compute_mode,
            strict_v3=eff_strict_v3,
        )
        if header_miss is not None:
            return None, header_miss, False
        has_recurrent = False
        has_logits = True
        has_hidden = True
        has_mtp_history = row["mtp_snapshot_epoch"] is not None
        payload: dict[str, Any] | None = None
        if verify_payload:
            entry_dir = self.base_dir / str(row["entry_dir"])
            payload_path = entry_dir / "payload.json"
            if not payload_path.is_file():
                if count_corrupt:
                    self._inc("corrupt_entries")
                return None, "ssd_payload_missing", False
            try:
                loaded = json.loads(payload_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                if count_corrupt:
                    self._inc("corrupt_entries")
                return None, "ssd_payload_missing", False
            if not isinstance(loaded, dict):
                if count_corrupt:
                    self._inc("corrupt_entries")
                return None, "ssd_payload_missing", False
            payload = loaded
            payload_meta = (
                payload.get("metadata")
                if isinstance(payload.get("metadata"), dict)
                else None
            )
            payload_header_miss = bank_header_mismatch_reason(
                payload_meta.get("policy_fingerprint")
                if (payload_meta and "policy_fingerprint" in payload_meta)
                else row["policy_fingerprint"],
                metadata=payload_meta,
                expected_schema_version=expected_schema_version,
                execution_profile_digest=execution_profile_digest,
                kv_layout=kv_layout,
                compute_mode=compute_mode,
                strict_v3=eff_strict_v3,
            )
            if payload_header_miss is not None:
                return None, payload_header_miss, False
            payload_spec = payload.get("payload_spec")
            if not isinstance(payload_spec, dict) or not isinstance(
                payload_spec.get("cache_snapshot"), dict
            ):
                if count_corrupt:
                    self._inc("corrupt_entries")
                return None, "ssd_payload_missing", False
            has_recurrent = bool(payload_spec.get("has_recurrent", False))
            logits_spec = payload_spec.get("logits")
            has_logits = (
                isinstance(logits_spec, dict)
                and logits_spec.get("kind") != "none"
            )
            hidden_spec = payload_spec.get("hidden")
            has_hidden = (
                isinstance(hidden_spec, dict)
                and hidden_spec.get("kind") != "none"
            )
            has_mtp_history = payload_spec.get("mtp_history_snapshot") is not None
            need_mtp_hidden = require_mtp_history is not False
            need_seed_logits = need_mtp_hidden or len(tokens) <= len(prefix)
            if hidden_variant is not None and (
                (need_seed_logits and not has_logits)
                or (need_mtp_hidden and not has_hidden)
            ):
                return None, "ssd_missing_mtp_generation_state", False
            if not has_mtp_history and _row_requires_committed_mtp(
                row,
                mtp_history_policy=mtp_history_policy,
                require_mtp_history=require_mtp_history,
                trunk_fingerprint=trunk_fingerprint,
                draft_head_identity=draft_head_identity,
            ):
                return None, "ssd_missing_mtp_history", False
            if len(tokens) == len(prefix):
                if require_equal_length_logits and not has_logits:
                    return None, "no_snapshot_coverage", False
                if require_block_draft_ring and (
                    not has_logits
                    or (
                        not has_runtime_block_draft_ring
                        and not self._payload_spec_has_aux_key(
                            payload_spec, len(prefix), "block_draft_ring"
                        )
                    )
                ):
                    return None, "no_snapshot_coverage", False
        return (
            {
                "prefix_len": len(prefix),
                "has_recurrent": has_recurrent,
                "has_logits": has_logits,
                "has_hidden": has_hidden,
                "has_mtp_history": has_mtp_history,
                "payload": payload,
            },
            None,
            False,
        )

    def lookup(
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
        require_block_draft_ring: bool = False,
        has_runtime_block_draft_ring: bool = False,
        expected_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        strict_v3: bool = False,
        min_prefix_len: int = 0,
        preferred_entry_id: str | None = None,
        excluded_entry_ids: set[str] | frozenset[str] | None = None,
        excluded_exact_prefix_lens: set[int] | frozenset[int] | None = None,
        rejected_entry_ids_out: set[str] | None = None,
        defer_hit_accounting: bool = False,
        decode_stream: Any = None,
    ) -> ColdRestoreRecord | None:
        if self.mode == "off":
            self._set_last_miss("ssd_cache_off")
            return None
        if self.mode == "write-only":
            self._inc("write_only_skips")
            self._set_last_miss("ssd_cache_write_only")
            return None
        tokens = _token_array(token_ids)
        if not tokens:
            self._set_last_miss("ssd_empty_lookup")
            return None
        min_len = max(0, int(min_prefix_len))
        eff_strict_v3 = bool(
            strict_v3
            or execution_profile_digest is not None
            or kv_layout is not None
            or compute_mode is not None
        )
        started = time.perf_counter()
        first_ineligible_miss: str | None = None
        saw_below_floor = False
        saw_restore_error: str | None = None
        conn_box: list[sqlite3.Connection | None] = [None]
        query_hash_cache: dict[int, str] = {}
        query_q_bytes_box: list[bytes | None] = [None]
        try:
            rows = self._candidate_rows(
                tokens,
                model_path=model_path,
                mtp_enabled=mtp_enabled,
                hidden_variant=hidden_variant,
                template_hash=template_hash,
                mtp_history_policy=mtp_history_policy,
                draft_head_identity=draft_head_identity,
                policy_fingerprint=policy_fingerprint,
                trunk_fingerprint=trunk_fingerprint,
            )
            if excluded_entry_ids:
                excluded = {str(eid) for eid in excluded_entry_ids if eid}
                if excluded:
                    rows = [row for row in rows if str(row["entry_id"]) not in excluded]
            elif excluded_exact_prefix_lens:
                excluded_lens = {
                    int(x) for x in excluded_exact_prefix_lens if int(x) > 0
                }
                if excluded_lens:
                    rows = [
                        row
                        for row in rows
                        if int(row["prefix_len"]) not in excluded_lens
                    ]
            if preferred_entry_id:
                target_id = str(preferred_entry_id)
                for idx, row in enumerate(rows):
                    if str(row["entry_id"]) == target_id:
                        if idx > 0:
                            rows = [row] + rows[:idx] + rows[idx + 1 :]
                        break
            need_mtp_hidden = require_mtp_history is not False
            for row in rows:
                info, row_miss, below_floor = self._inspect_exact_row(
                    row,
                    tokens,
                    min_len=min_len,
                    hidden_variant=hidden_variant,
                    mtp_history_policy=mtp_history_policy,
                    require_mtp_history=require_mtp_history,
                    require_block_draft_ring=require_block_draft_ring,
                    has_runtime_block_draft_ring=has_runtime_block_draft_ring,
                    trunk_fingerprint=trunk_fingerprint,
                    draft_head_identity=draft_head_identity,
                    expected_schema_version=expected_schema_version,
                    execution_profile_digest=execution_profile_digest,
                    kv_layout=kv_layout,
                    compute_mode=compute_mode,
                    eff_strict_v3=eff_strict_v3,
                    verify_payload=True,
                    require_equal_length_logits=False,
                    count_corrupt=True,
                    conn_box=conn_box,
                    query_hash_cache=query_hash_cache,
                    query_q_bytes_box=query_q_bytes_box,
                )
                if below_floor:
                    saw_below_floor = True
                    continue
                if info is None:
                    if row_miss is not None:
                        first_ineligible_miss = first_ineligible_miss or row_miss
                    continue
                # Always defer hit accounting until post-decode eligibility
                # checks succeed so rejected rows never inflate restore_hits.
                try:
                    record = self._restore_row(
                        row,
                        tokens,
                        started_s=started,
                        defer_hit_accounting=True,
                        preloaded_payload=info.get("payload"),
                        decode_stream=decode_stream,
                    )
                except Exception as exc:
                    self._inc("restore_failures")
                    saw_restore_error = (
                        saw_restore_error or f"ssd_restore_error:{type(exc).__name__}"
                    )
                    if rejected_entry_ids_out is not None and row["entry_id"]:
                        rejected_entry_ids_out.add(str(row["entry_id"]))
                    logger.warning(
                        "SessionBank SSD restore failed for entry_id=%s: %s: %s",
                        row["entry_id"],
                        type(exc).__name__,
                        exc,
                    )
                    continue
                if record is None:
                    continue
                need_seed_logits = need_mtp_hidden or len(tokens) <= len(record.token_ids)
                if hidden_variant is not None and (
                    (need_seed_logits and getattr(record, "logits", None) is None)
                    or (need_mtp_hidden and getattr(record, "hidden", None) is None)
                ):
                    if rejected_entry_ids_out is not None and record.entry_id:
                        rejected_entry_ids_out.add(str(record.entry_id))
                    first_ineligible_miss = (
                        first_ineligible_miss or "ssd_missing_mtp_generation_state"
                    )
                    continue
                if (
                    getattr(record, "mtp_history_snapshot", None) is None
                    and _row_requires_committed_mtp(
                        row,
                        mtp_history_policy=mtp_history_policy,
                        require_mtp_history=require_mtp_history,
                        trunk_fingerprint=trunk_fingerprint,
                        draft_head_identity=draft_head_identity,
                    )
                ):
                    if rejected_entry_ids_out is not None and record.entry_id:
                        rejected_entry_ids_out.add(str(record.entry_id))
                    first_ineligible_miss = (
                        first_ineligible_miss or "ssd_missing_mtp_history"
                    )
                    continue
                if not defer_hit_accounting:
                    self.record_accepted_restore(
                        record.entry_id,
                        exact_point_taken=bool(record.exact_point_taken),
                    )
                    record = replace(record, hit_accounting_deferred=False)
                return record
        except Exception as exc:
            self._inc("restore_failures")
            self._set_last_miss(f"ssd_restore_error:{type(exc).__name__}")
            logger.warning("SessionBank SSD restore failed: %s: %s", type(exc).__name__, exc)
            return None
        finally:
            if conn_box[0] is not None:
                conn_box[0].close()
        if saw_restore_error is not None and first_ineligible_miss is None:
            self._set_last_miss(saw_restore_error)
            return None
        if saw_below_floor and first_ineligible_miss is None:
            self._inc("prefix_lookups_not_better_than_ram")
            self._set_last_miss("ssd_prefix_not_better_than_ram")
            return None
        self._inc("restore_misses")
        self._set_last_miss(first_ineligible_miss or "ssd_prefix_miss")
        return None

    def best_exact_prefix_metadata(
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
        require_block_draft_ring: bool = False,
        has_runtime_block_draft_ring: bool = False,
        min_prefix_len: int = 0,
        expected_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        strict_v3: bool = False,
        verify_payload: bool = True,
    ) -> dict[str, Any] | None:
        """Zero-tensor-I/O metadata probe for the longest usable complete SSD
        prefix of ``token_ids``.

        Inspects manifest rows and (when ``verify_payload=True``) ``payload.json``
        only, never reading tensor blobs or mutating hit/miss counters. Callers
        use this to compare usable RAM vs SSD positions BEFORE consuming a RAM
        lease or decoding multi-GB tensors.
        """
        if self.mode in {"off", "write-only"}:
            return None
        tokens = _token_array(token_ids)
        if not tokens:
            return None
        min_len = max(0, int(min_prefix_len))
        eff_strict_v3 = bool(
            strict_v3
            or execution_profile_digest is not None
            or kv_layout is not None
            or compute_mode is not None
        )
        conn_box: list[sqlite3.Connection | None] = [None]
        query_hash_cache: dict[int, str] = {}
        query_q_bytes_box: list[bytes | None] = [None]
        try:
            rows = self._candidate_rows(
                tokens,
                model_path=model_path,
                mtp_enabled=mtp_enabled,
                hidden_variant=hidden_variant,
                template_hash=template_hash,
                mtp_history_policy=mtp_history_policy,
                draft_head_identity=draft_head_identity,
                policy_fingerprint=policy_fingerprint,
                trunk_fingerprint=trunk_fingerprint,
                min_prefix_len=min_len,
            )
            for row in rows:
                info, _row_miss, _below_floor = self._inspect_exact_row(
                    row,
                    tokens,
                    min_len=min_len,
                    hidden_variant=hidden_variant,
                    mtp_history_policy=mtp_history_policy,
                    require_mtp_history=require_mtp_history,
                    require_block_draft_ring=require_block_draft_ring,
                    has_runtime_block_draft_ring=has_runtime_block_draft_ring,
                    trunk_fingerprint=trunk_fingerprint,
                    draft_head_identity=draft_head_identity,
                    expected_schema_version=expected_schema_version,
                    execution_profile_digest=execution_profile_digest,
                    kv_layout=kv_layout,
                    compute_mode=compute_mode,
                    eff_strict_v3=eff_strict_v3,
                    verify_payload=verify_payload,
                    require_equal_length_logits=True,
                    count_corrupt=False,
                    conn_box=conn_box,
                    query_hash_cache=query_hash_cache,
                    query_q_bytes_box=query_q_bytes_box,
                )
                if info is None:
                    continue
                prefix_len = int(info["prefix_len"])
                return {
                    "entry_id": str(row["entry_id"]),
                    "token_hash": str(row["token_hash"]),
                    "prefix_len": prefix_len,
                    "restore_point": prefix_len,
                    "has_recurrent": bool(info["has_recurrent"]),
                    "has_logits": bool(info["has_logits"]),
                    "has_hidden": bool(info["has_hidden"]),
                    "has_mtp_history": bool(info["has_mtp_history"]),
                    "nbytes": int(row["nbytes"] or 0),
                    "session_id": row["session_id"],
                    "source": "ssd",
                    "restore_mode": "full",
                    "exact_length": prefix_len == len(tokens),
                }
        except Exception as exc:
            logger.warning(
                "SessionBank SSD exact-prefix metadata probe failed: %s: %s",
                type(exc).__name__,
                exc,
            )
        finally:
            if conn_box[0] is not None:
                conn_box[0].close()
        return None

    def best_partial_prefix_metadata(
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
        require_block_draft_ring: bool = False,
        expected_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        strict_v3: bool = False,
        max_token_gap: int = 8,
        min_matched_tokens: int = 64,
        block_size: int = DEFAULT_BLOCK_SIZE,
        block_min_matched_tokens: int = DEFAULT_COLD_TIER_MIN_PREFIX_TOKENS,
        allow_block_prefix: bool = True,
        min_restore_point: int = 0,
    ) -> dict[str, Any] | None:
        """Zero-tensor-I/O metadata probe for the best usable partial SSD
        prefix restore point (only at real recurrent checkpoints for hybrid
        models, or safe attention boundaries for non-recurrent models).

        Complete rows are selected exclusively by ``best_exact_prefix_metadata``;
        this probe enforces the same stamped v3 header and committed-MTP
        eligibility rules and prunes against ``min_restore_point`` before
        opening any ``payload.json``.
        """
        if self.mode in {"off", "write-only"}:
            return None
        if not isinstance(token_ids, Sequence):
            token_ids = tuple(token_ids)
        query_len = len(token_ids)
        if query_len < 2:
            return None
        gap_limit = max(0, int(max_token_gap))
        min_match = max(1, int(min_matched_tokens))
        block = max(1, int(block_size))
        block_min_match = max(block, int(block_min_matched_tokens))
        effective_floor = max(0, int(min_restore_point))
        if effective_floor >= query_len:
            return None
        eff_strict_v3 = bool(
            strict_v3
            or execution_profile_digest is not None
            or kv_layout is not None
            or compute_mode is not None
        )
        tokens: array | tuple[int, ...] | None = None
        conn_box: list[sqlite3.Connection | None] = [None]
        try:
            from mtplx.session_bank import bank_header_mismatch_reason
            from mtplx.vision.splice import (
                image_key_runs,
                image_safe_restore_len,
                inside_image,
            )

            rows = self._candidate_rows_for_prefix_boundary(
                model_path=model_path,
                mtp_enabled=mtp_enabled,
                hidden_variant=hidden_variant,
                template_hash=template_hash,
                mtp_history_policy=mtp_history_policy,
                draft_head_identity=draft_head_identity,
                policy_fingerprint=policy_fingerprint,
                trunk_fingerprint=trunk_fingerprint,
                min_prefix_len=max(effective_floor + 1, 3),
            )
            best: dict[str, Any] | None = None
            best_key: tuple[int, int, int] = (-1, -1, -1)
            for row in rows:
                if int(row["format_version"]) != COLD_TIER_FORMAT_VERSION:
                    continue
                epoch = row["mtp_snapshot_epoch"]
                if epoch is not None and int(epoch) != int(row["snapshot_epoch"]):
                    continue
                row_prefix_len = int(row["prefix_len"] or 0)
                max_possible_rp = min(row_prefix_len - 1, query_len - 1)
                if max_possible_rp < effective_floor or max_possible_rp < 2:
                    continue
                if (
                    bank_header_mismatch_reason(
                        row["policy_fingerprint"],
                        expected_schema_version=expected_schema_version,
                        execution_profile_digest=execution_profile_digest,
                        kv_layout=kv_layout,
                        compute_mode=compute_mode,
                        strict_v3=eff_strict_v3,
                    )
                    is not None
                ):
                    continue
                need_committed = _row_requires_committed_mtp(
                    row,
                    mtp_history_policy=mtp_history_policy,
                    require_mtp_history=require_mtp_history,
                    trunk_fingerprint=trunk_fingerprint,
                    draft_head_identity=draft_head_identity,
                )
                if need_committed and row["mtp_snapshot_epoch"] is None:
                    continue
                # Prune recurrent entries with no indexed boundary in
                # [effective_floor, max_possible_rp] BEFORE fetching or
                # comparing full token arrays (0 payload.json opens).
                bidx = self._row_boundary_index(
                    row,
                    expected_schema_version=expected_schema_version,
                    execution_profile_digest=execution_profile_digest,
                    kv_layout=kv_layout,
                    compute_mode=compute_mode,
                    eff_strict_v3=eff_strict_v3,
                    require_hidden=need_committed,
                    allow_disk_read=False,
                )
                if bidx is not None:
                    has_rec_pre, all_b_pre, hid_b_pre, has_mtp_pre = bidx
                    if need_committed and not has_mtp_pre:
                        continue
                    if has_rec_pre:
                        cand_bounds = hid_b_pre if need_committed else all_b_pre
                        pos_idx = bisect_right(cand_bounds, max_possible_rp) - 1
                        if pos_idx < 0 or cand_bounds[pos_idx] < effective_floor:
                            continue
                if tokens is None:
                    tokens = _token_array(token_ids)
                prefix = self._row_token_ids(row, conn_box=conn_box)
                if not prefix:
                    continue
                raw_matched = common_prefix_len(tokens, prefix)
                matched = image_safe_restore_len(
                    tokens, raw_matched, reforwards_last_token=False
                )
                if matched <= 0 or matched < effective_floor:
                    continue
                cut_before_image = matched != raw_matched
                gap = len(prefix) - matched
                is_complete = (
                    not cut_before_image
                    and gap == 0
                    and _starts_with(tokens, prefix)
                    and not inside_image(tokens, len(prefix))
                )
                if is_complete:
                    # Only best_exact_prefix_metadata may select complete rows.
                    # Strictly shorter complete prefixes belong to the exact
                    # probe; for an equal-length prompt declined by the exact
                    # probe (e.g. missing final logits or missing end
                    # block-draft ring), only an interior partial restore
                    # strictly below len(tokens) is admissible.
                    if len(prefix) < len(tokens):
                        continue
                    matched = image_safe_restore_len(
                        tokens, len(tokens) - 1, reforwards_last_token=False
                    )
                    if matched < 2 or matched < effective_floor:
                        continue
                    gap = len(prefix) - matched
                safe_block = min(
                    block_aligned_prefix_len(matched, block_size=block),
                    len(prefix),
                    len(tokens),
                )
                if inside_image(tokens, safe_block):
                    for span_start, span_end in image_key_runs(tokens):
                        if span_start < safe_block < span_end:
                            if span_end <= matched:
                                safe_block = (
                                    min(matched, span_end + 1)
                                    if span_end < matched
                                    else span_end
                                )
                            else:
                                safe_block = span_start
                            break
                required_match = min(min_match, max(1, len(prefix) - gap_limit))
                near_match = (
                    not cut_before_image
                    and gap >= 0
                    and gap <= gap_limit
                    and matched >= required_match
                )
                block_match = (
                    bool(allow_block_prefix)
                    and safe_block >= block_min_match
                    and safe_block >= 2
                    and safe_block <= matched
                )
                if near_match:
                    candidate_matched = int(matched)
                    restore_kind = "near_prefix"
                    exact_point = None
                elif block_match:
                    candidate_matched = int(safe_block)
                    restore_kind = "block_prefix"
                    exact = image_safe_restore_len(
                        tokens,
                        min(int(matched), len(tokens) - 1),
                        reforwards_last_token=False,
                    )
                    exact_point = (
                        exact
                        if exact > candidate_matched
                        and system_prompt_checkpoint_enabled()
                        else None
                    )
                else:
                    continue
                upper_bound = min(
                    max(int(candidate_matched), int(exact_point or 0)),
                    len(tokens) - 1,
                )
                if upper_bound < effective_floor or upper_bound < 2:
                    continue
                if bidx is None:
                    bidx = self._row_boundary_index(
                        row,
                        expected_schema_version=expected_schema_version,
                        execution_profile_digest=execution_profile_digest,
                        kv_layout=kv_layout,
                        compute_mode=compute_mode,
                        eff_strict_v3=eff_strict_v3,
                        require_hidden=need_committed,
                        allow_disk_read=True,
                    )
                    if bidx is None:
                        continue
                has_recurrent, all_boundaries, hidden_boundaries, has_mtp_history = bidx
                if need_committed and not has_mtp_history:
                    continue
                if has_recurrent:
                    boundary = _boundary_pos_at_or_below(
                        hidden_boundaries if need_committed else all_boundaries,
                        upper_bound,
                        token_ids=tokens,
                    )
                    if boundary is None:
                        continue
                    restore_point = int(boundary)
                else:
                    restore_point = image_safe_restore_len(
                        tokens, upper_bound, reforwards_last_token=True
                    )
                    if restore_point < 2:
                        continue
                if restore_point < effective_floor:
                    continue
                rank = (restore_point, 0, len(prefix))
                if rank > best_key:
                    best_key = rank
                    effective_floor = max(effective_floor, int(restore_point) + 1)
                    best = {
                        "entry_id": str(row["entry_id"]),
                        "token_hash": str(row["token_hash"]),
                        "prefix_len": len(prefix),
                        "restore_point": int(restore_point),
                        "matched_tokens": int(matched),
                        "has_recurrent": has_recurrent,
                        "restore_kind": restore_kind,
                        "nbytes": int(row["nbytes"] or 0),
                        "session_id": row["session_id"],
                        "source": "ssd",
                        "restore_mode": "partial",
                        "exact_length": False,
                    }
            return best
        except Exception as exc:
            logger.warning(
                "SessionBank SSD partial-prefix metadata probe failed: %s: %s",
                type(exc).__name__,
                exc,
            )
        finally:
            if conn_box[0] is not None:
                conn_box[0].close()
        return None

    def exact_prefix_len(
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
        """Length of the longest stored entry that is a whole prefix of
        ``token_ids``, read from the manifest alone (no tensor is read)."""
        meta = self.best_exact_prefix_metadata(
            token_ids,
            model_path=model_path,
            mtp_enabled=mtp_enabled,
            hidden_variant=hidden_variant,
            template_hash=template_hash,
            mtp_history_policy=mtp_history_policy,
            draft_head_identity=draft_head_identity,
            policy_fingerprint=policy_fingerprint,
            trunk_fingerprint=trunk_fingerprint,
            require_mtp_history=require_mtp_history,
            verify_payload=False,
        )
        return int(meta["prefix_len"]) if meta is not None else 0

    def last_lengths(self, *, model_path: str, limit: int = 3) -> list[int]:
        """Tokens in the conversations last used with this model, the newest first, each
        once, from the manifest alone; [] when there is none or it cannot be read."""
        if self.mode in {"off", "write-only"}:
            return []
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT MAX(prefix_len) FROM entries WHERE model_path = ? AND format_version = ? "
                    "GROUP BY COALESCE(session_id, entry_id) ORDER BY MAX(last_access_s) DESC LIMIT ?",
                    (str(model_path), COLD_TIER_FORMAT_VERSION, int(limit)),
                ).fetchall()
            return [int(row[0]) for row in rows]
        except Exception as exc:
            logger.warning("SessionBank SSD length probe failed: %s: %s", type(exc).__name__, exc)
            return []

    def session_streams(
        self,
        session_id: str,
        *,
        model_path: str,
        prompt: list[int] | tuple[int, ...],
        limit: int = 4,
    ) -> list[tuple[int, ...]]:
        """This conversation's stored entries, as token ids, that share the
        longest prefix with ``prompt`` (the longer entry first on a tie), read
        from the manifest alone; [] when the conversation has none here.

        The gate that re-expresses a resent history in the ids the model wrote
        compares it with one of these when the session registry holds no
        stream for the conversation (the server restarted, or it was evicted
        idle) or holds another branch of it (a client that went back in its
        history and continued elsewhere). Without them the history the client
        sends leaves every stored entry at the first turn those ids differ from
        a re-render. Only a probe: the restore that follows applies every
        identity check of its own.
        """
        if self.mode in {"off", "write-only"} or not session_id or limit < 1:
            return []
        tokens = tuple(int(token) for token in prompt)
        if not tokens:
            return []
        try:
            with self._connect() as conn:
                rows = list(
                    conn.execute(
                        "SELECT * FROM entries WHERE session_id = ? AND model_path = ? "
                        "AND format_version = ?",
                        (str(session_id), str(model_path), COLD_TIER_FORMAT_VERSION),
                    ).fetchall()
                )
            return self._ranked_streams(rows, tokens, limit=limit)
        except Exception as exc:
            # A probe, like exact_prefix_len: the request goes on without it,
            # and the restore reports its own result.
            logger.warning(
                "SessionBank SSD session-stream probe failed: %s: %s",
                type(exc).__name__,
                exc,
            )
            return []

    def shared_streams(
        self,
        prompt: list[int] | tuple[int, ...],
        *,
        model_path: str,
        min_shared: int,
        limit: int = 4,
    ) -> list[tuple[int, ...]]:
        """Stored entries of any conversation that share at least
        ``min_shared`` tokens with ``prompt``, as token ids, the longest shared
        prefix first (the longer entry on a tie), read from the manifest
        alone; [] when none does.

        For a gate whose conversation has no stream under its own id: a client
        that sends no session id (Hermes) gets a new one after a restart or an
        idle eviction, and a client that forks a conversation names a new one.
        Only a probe: the gate serves a turn from such a stream only where it
        says exactly what the client sent, and the restore that follows
        applies every identity check of its own.
        """
        if self.mode in {"off", "write-only"} or limit < 1:
            return []
        tokens = tuple(int(token) for token in prompt)
        floor = max(1, int(min_shared))
        if len(tokens) < floor:
            return []
        try:
            with self._connect() as conn:
                rows = list(
                    conn.execute(
                        "SELECT * FROM entries WHERE model_path = ? AND format_version = ? "
                        "AND prefix_len >= ?",
                        (str(model_path), COLD_TIER_FORMAT_VERSION, floor),
                    ).fetchall()
                )
            return self._ranked_streams(rows, tokens, limit=limit, min_shared=floor)
        except Exception as exc:
            logger.warning(
                "SessionBank SSD shared-stream probe failed: %s: %s",
                type(exc).__name__,
                exc,
            )
            return []

    def _ranked_streams(
        self,
        rows: list[sqlite3.Row],
        tokens: tuple[int, ...],
        *,
        limit: int,
        min_shared: int = 0,
    ) -> list[tuple[int, ...]]:
        """The token ids of ``rows`` that share at least ``min_shared`` tokens
        with ``tokens``, the longest shared prefix first, then the longer
        entry, then the earlier row; at most ``limit``, no stream twice."""
        ranked: list[tuple[int, int, int, array | tuple[int, ...]]] = []
        for index, row in enumerate(rows):
            ids = self._row_token_ids(row)
            shared = common_prefix_len(tokens, ids)
            if shared >= min_shared:
                ranked.append((shared, len(ids), -index, ids))
        ranked.sort(key=lambda item: item[:3], reverse=True)
        streams: list[tuple[int, ...]] = []
        for _matched, _length, _order, ids in ranked:
            stream = tuple(ids)  # only the streams handed out are copied
            if stream not in streams:
                streams.append(stream)
            if len(streams) >= limit:
                break
        return streams

    def session_stream(
        self,
        session_id: str,
        *,
        model_path: str,
        prompt: list[int] | tuple[int, ...],
    ) -> tuple[int, ...]:
        """The first of ``session_streams``; () when there is none."""
        streams = self.session_streams(session_id, model_path=model_path, prompt=prompt, limit=1)
        return streams[0] if streams else ()

    def lookup_prefix_boundary(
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
        max_token_gap: int = 8,
        min_matched_tokens: int = 64,
        block_size: int = DEFAULT_BLOCK_SIZE,
        block_min_matched_tokens: int = DEFAULT_COLD_TIER_MIN_PREFIX_TOKENS,
        allow_block_prefix: bool = True,
        resident_duplicates: dict[str, dict[str, Any]] | None = None,
        min_useful_matched_tokens: int = 0,
        min_restore_point: int = 0,
        defer_hit_accounting: bool = False,
        require_mtp_history: bool | None = None,
        require_suffix_token: bool = False,
        expected_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        strict_v3: bool = False,
        excluded_entry_ids: set[str] | frozenset[str] | None = None,
        excluded_exact_prefix_lens: set[int] | frozenset[int] | None = None,
        decode_stream: Any = None,
    ) -> ColdPrefixRestoreRecord | None:
        # min_restore_point: the lowest point the caller can restore at. A
        # hybrid row restores at its newest recurrent boundary at or below
        # the match, which the row's payload.json gives before any tensor is
        # read; a row whose boundary lies below this point is refused
        # undecoded and the next one is tried (see _restore_row).
        #
        # resident_duplicates: token_hash -> {prefix_len, has_mtp_history}
        # for RAM entries the caller has ALREADY proven identity-compatible
        # with this request, snapshot-capable (never live-ref-only), and
        # recurrent-boundary-covered. The metadata scan below runs exactly
        # as before, but when the best cold row IS one of those resident
        # entries (same token hash and stored length, and the resident copy
        # matches the row's committed-MTP coverage), the lookup returns
        # no-candidate BEFORE _restore_row: fully hydrating a candidate the
        # caller's stable sort would resolve to its RAM twin anyway is pure
        # request-path waste (measured 0.66-1.17s per warm turn, probe pair
        # 2026-08-06). A cold row with NO serve-equivalent resident twin —
        # different tokens, longer prefix, missing coverage in RAM — always
        # hydrates as before, so cold-only recovery and strictly-better-cold
        # behavior are unchanged, and an ineligible RAM match can never
        # shadow a valid cold candidate.
        if self.mode == "off":
            self._set_last_miss("ssd_cache_off")
            return None
        if self.mode == "write-only":
            self._inc("write_only_skips")
            self._set_last_miss("ssd_cache_write_only")
            return None
        tokens = _token_array(token_ids)
        if not tokens:
            self._set_last_miss("ssd_empty_lookup")
            return None
        gap_limit = max(0, int(max_token_gap))
        min_match = max(1, int(min_matched_tokens))
        block = max(1, int(block_size))
        block_min_match = max(block, int(block_min_matched_tokens))
        started = time.perf_counter()
        conn_box: list[sqlite3.Connection | None] = [None]
        try:
            floor = max(0, int(min_useful_matched_tokens))
            rows = self._candidate_rows_for_prefix_boundary(
                model_path=model_path,
                mtp_enabled=mtp_enabled,
                hidden_variant=hidden_variant,
                template_hash=template_hash,
                mtp_history_policy=mtp_history_policy,
                draft_head_identity=draft_head_identity,
                policy_fingerprint=policy_fingerprint,
                trunk_fingerprint=trunk_fingerprint,
                min_prefix_len=floor,
            )

            from mtplx.session_bank import _boundary_true_restore_enabled, bank_header_mismatch_reason
            from mtplx.vision.splice import (
                image_key_runs,
                image_safe_restore_len,
                inside_image,
            )

            eff_strict_v3 = bool(
                strict_v3
                or execution_profile_digest is not None
                or kv_layout is not None
                or compute_mode is not None
            )
            first_header_miss: str | None = None
            excluded_ids = {str(eid) for eid in (excluded_entry_ids or ()) if eid}
            excluded_lens = frozenset(
                int(x) for x in (excluded_exact_prefix_lens or ()) if int(x) > 0
            )

            def rank_row(
                row: sqlite3.Row,
            ) -> (
                tuple[
                    tuple[int, int, int, int],
                    sqlite3.Row,
                    int,
                    str,
                    int,
                    int | None,
                    bool,
                    bool,
                    dict[str, Any] | None,
                ]
                | None
            ):
                nonlocal first_header_miss
                header_miss = bank_header_mismatch_reason(
                    row["policy_fingerprint"],
                    expected_schema_version=expected_schema_version,
                    execution_profile_digest=execution_profile_digest,
                    kv_layout=kv_layout,
                    compute_mode=compute_mode,
                    strict_v3=eff_strict_v3,
                )
                if header_miss is not None:
                    first_header_miss = first_header_miss or header_miss
                    return None
                need_committed = _row_requires_committed_mtp(
                    row,
                    mtp_history_policy=mtp_history_policy,
                    require_mtp_history=require_mtp_history,
                    trunk_fingerprint=trunk_fingerprint,
                    draft_head_identity=draft_head_identity,
                )
                if need_committed and row["mtp_snapshot_epoch"] is None:
                    return None
                prefix = self._row_token_ids(row, conn_box=conn_box)
                if not prefix:
                    return None
                raw_matched = common_prefix_len(tokens, prefix)
                row_id = str(row["entry_id"] or "")
                if row_id and excluded_ids:
                    row_exact_rejected = row_id in excluded_ids
                elif excluded_lens:
                    row_exact_rejected = (
                        len(prefix) in excluded_lens and raw_matched == len(prefix)
                    )
                else:
                    row_exact_rejected = False
                if row_exact_rejected:
                    # Rejected exact entry: before any tensor reads, allow it to
                    # compete ONLY at a verified interior recurrent checkpoint
                    # strictly below its end (and strictly below the prompt end),
                    # preserving distinct IDs of the same length.
                    interior_cap = image_safe_restore_len(
                        tokens,
                        min(raw_matched, len(prefix) - 1, len(tokens) - 1),
                        reforwards_last_token=False,
                    )
                    if interior_cap < 2 or interior_cap < int(min_restore_point):
                        return None
                    try:
                        entry_dir = self.base_dir / str(row["entry_dir"])
                        payload_path = entry_dir / "payload.json"
                        if not payload_path.exists():
                            return None
                        rejected_payload = json.loads(
                            payload_path.read_text(encoding="utf-8")
                        )
                    except Exception:
                        return None
                    rejected_spec = rejected_payload.get("payload_spec") or {}
                    if not bool(rejected_spec.get("has_recurrent", False)):
                        return None
                    if not payload_supports_prefix_decode(rejected_spec):
                        return None
                    interior_b = _payload_boundary_at_or_below(
                        rejected_spec,
                        interior_cap,
                        token_ids=tokens,
                        require_hidden=need_committed,
                    )
                    if (
                        interior_b is None
                        or interior_b >= len(prefix)
                        or interior_b >= len(tokens)
                        or interior_b < 2
                        or interior_b < int(min_restore_point)
                    ):
                        return None
                    interior_kind = (
                        "near_prefix"
                        if (len(prefix) - int(interior_b)) <= gap_limit
                        else "block_prefix"
                    )
                    return (
                        (int(interior_b), int(interior_b), int(interior_b), len(prefix)),
                        row,
                        int(interior_b),
                        interior_kind,
                        len(prefix),
                        None,
                        need_committed,
                        True,
                        rejected_payload,
                    )
                # Never end a match strictly inside an image span (matches RAM
                # near-prefix rules); a cut back to an image's start is no
                # tiny gap and falls through to block rules.
                matched = image_safe_restore_len(
                    tokens, raw_matched, reforwards_last_token=False
                )
                equal_len_capped = False
                if matched == len(tokens) and (
                    len(prefix) == len(tokens) or require_suffix_token
                ):
                    # Equal-length complete retries belong on the exact path
                    # (lookup()). On the near-prefix path, cap strictly below
                    # len(tokens) so a valid interior recurrent checkpoint is
                    # restored instead of promoting equality to full decode.
                    matched = image_safe_restore_len(
                        tokens, len(tokens) - 1, reforwards_last_token=False
                    )
                    if matched < 2:
                        return None
                    equal_len_capped = True
                cut_before_image = matched != (
                    len(tokens) - 1 if equal_len_capped else raw_matched
                )
                gap = len(prefix) - matched
                safe_block = min(
                    block_aligned_prefix_len(matched, block_size=block),
                    len(prefix),
                    len(tokens),
                )
                if inside_image(tokens, safe_block):
                    # Block rounding landed inside an image span that matched
                    # completely: advance to the clean post-image edge instead
                    # of re-prefilling the entire image.
                    for span_start, span_end in image_key_runs(tokens):
                        if span_start < safe_block < span_end:
                            if span_end <= matched:
                                safe_block = (
                                    min(matched, span_end + 1)
                                    if span_end < matched
                                    else span_end
                                )
                            else:
                                safe_block = span_start
                            break
                required_match = min(min_match, max(1, len(prefix) - gap_limit))
                near_match = (
                    not cut_before_image
                    and gap >= 0
                    and gap <= gap_limit
                    and matched >= required_match
                )
                block_match = (
                    bool(allow_block_prefix)
                    and safe_block >= block_min_match
                    and safe_block >= 2
                    and safe_block <= matched
                )
                exact_point: int | None = None
                if near_match:
                    candidate_matched = int(matched)
                    restore_kind = "near_prefix"
                elif block_match:
                    candidate_matched = int(safe_block)
                    restore_kind = "block_prefix"
                    # The token-exact match, as an addition to the block edge
                    # (which still ranks the row and decides eligibility):
                    # _decode_restore_row takes it only when a hybrid row
                    # holds a newer valid recurrent checkpoint (outside all
                    # image spans) at or below it than at or below the edge.
                    # One token short of the prompt's end: a hybrid restore
                    # resumes AT its checkpoint, and a checkpoint at the
                    # prompt's last token leaves no token to read.
                    exact = image_safe_restore_len(
                        tokens,
                        min(int(matched), len(tokens) - 1),
                        reforwards_last_token=False,
                    )
                    if exact > candidate_matched and system_prompt_checkpoint_enabled():
                        exact_point = exact
                else:
                    return None
                # Where the row really goes on ranks it and has to beat memory: a hybrid row at its newest checkpoint at
                # or below the match, unless all of it lies in the prompt. Ranked by the words it shares, a row was read
                # and then dropped for the checkpoint it has. The manifest knows the checkpoints: opening payload.json
                # for them cost 25 ms for every saved chat of 100,000 tokens, on every search.
                row_possible_matched = int(candidate_matched)
                index = None if matched == len(prefix) else self._row_boundary_index(
                    row,
                    expected_schema_version=expected_schema_version,
                    execution_profile_digest=execution_profile_digest,
                    kv_layout=kv_layout,
                    compute_mode=compute_mode,
                    eff_strict_v3=eff_strict_v3,
                    require_hidden=need_committed,
                )
                if index is not None and index[0]:
                    checkpoint = _boundary_pos_at_or_below(
                        index[2] if need_committed else index[1], max(row_possible_matched, int(exact_point or 0)), token_ids=tokens
                    )
                    if checkpoint is not None or _boundary_true_restore_enabled():
                        row_possible_matched = int(checkpoint or 0)
                return (
                    (row_possible_matched, candidate_matched, int(matched), len(prefix)),
                    row,
                    candidate_matched,
                    restore_kind,
                    len(prefix),
                    exact_point,
                    need_committed,
                    False,
                    None,
                )

            ranked: list[
                tuple[
                    tuple[int, int, int, int],
                    sqlite3.Row,
                    int,
                    str,
                    int,
                    int | None,
                    bool,
                    bool,
                    dict[str, Any] | None,
                ]
            ] = []
            for row in rows:
                item = rank_row(row)
                if item is not None:
                    ranked.append(item)
            if not ranked and floor > 0:
                # Rows shorter than the caller's RAM match cannot beat it
                # (candidate_matched <= prefix_len) and were left out of the
                # query. Whether one of them would have matched still
                # decides the miss reason, so look at them only on this
                # path; their token lists come from the memo.
                for row in self._candidate_rows_for_prefix_boundary(
                    model_path=model_path,
                    mtp_enabled=mtp_enabled,
                    hidden_variant=hidden_variant,
                    template_hash=template_hash,
                    mtp_history_policy=mtp_history_policy,
                    draft_head_identity=draft_head_identity,
                    policy_fingerprint=policy_fingerprint,
                    trunk_fingerprint=trunk_fingerprint,
                    max_prefix_len=floor - 1,
                ):
                    if rank_row(row) is not None:
                        self._inc("prefix_lookups_not_better_than_ram")
                        self._set_last_miss("ssd_prefix_not_better_than_ram")
                        return None
            if not ranked:
                self._inc("restore_misses")
                self._set_last_miss(first_header_miss or "ssd_prefix_miss")
                return None
            ranked.sort(key=lambda item: item[0], reverse=True)
            best_possible_matched = int(ranked[0][0][0])
            if int(min_useful_matched_tokens) > 0 and best_possible_matched < int(
                min_useful_matched_tokens
            ):
                # The caller's best RAM candidate already restores more
                # tokens than ANY cold row possibly can — the stable sort would
                # discard the hydrated result unread. Skip the multi-GB
                # request-path hydration entirely. Equal-matched rows fall
                # through to the resident-duplicate shadow (and may still
                # legitimately hydrate when no twin covers them), so
                # strictly-better-cold and cold-only recovery semantics are
                # untouched.
                self._inc("prefix_lookups_not_better_than_ram")
                self._set_last_miss("ssd_prefix_not_better_than_ram")
                return None
            # Best first; a row that cannot serve (a hybrid entry with no
            # recurrent boundary at or below its match, a format or epoch
            # mismatch) is refused by _restore_row before any tensor is read,
            # and the next one is tried: a new conversation shares its system
            # prompt with every older one, and the longest of them is often a
            # conversation without a boundary there. Likewise, a row shadowed
            # by a serve-equivalent RAM twin is skipped individually so a
            # non-shadowed SSD row with a higher achievable boundary is still
            # considered.
            saw_shadowed = False
            saw_below_ram_bar = False
            tried_unshadowed = False
            rows_tried = 0
            for (
                key,
                row,
                candidate_matched,
                restore_kind,
                prefix_len,
                exact_point,
                need_committed,
                forbid_complete_full,
                preloaded_payload,
            ) in ranked:
                if rows_tried >= _PREFIX_BOUNDARY_ROWS_TRIED:
                    break
                if int(key[0]) < int(min_useful_matched_tokens):
                    # Skip rows that cannot beat the caller's RAM match without
                    # terminating the scan early — a later row may carry a
                    # higher achievable exact checkpoint.
                    saw_below_ram_bar = True
                    continue
                if resident_duplicates and self._shadowed_by_resident_duplicate(
                    row,
                    prefix_len,
                    resident_duplicates,
                    tokens=tokens,
                    candidate_matched=int(candidate_matched),
                    exact_point=exact_point,
                ):
                    saw_shadowed = True
                    continue
                rows_tried += 1
                tried_unshadowed = True
                record = self._restore_row(
                    row,
                    tokens,
                    started_s=started,
                    require_exact_prefix=False,
                    include_gdn_boundaries=True,
                    prefix_restore_tokens=int(candidate_matched),
                    exact_restore_tokens=exact_point,
                    min_restore_point=int(min_restore_point),
                    defer_hit_accounting=bool(defer_hit_accounting),
                    require_committed_mtp=bool(need_committed),
                    require_suffix_token=bool(require_suffix_token),
                    expected_schema_version=expected_schema_version,
                    execution_profile_digest=execution_profile_digest,
                    kv_layout=kv_layout,
                    compute_mode=compute_mode,
                    strict_v3=eff_strict_v3,
                    preloaded_payload=preloaded_payload,
                    forbid_complete_full=forbid_complete_full,
                    decode_stream=decode_stream,
                )
                if record is not None:
                    return ColdPrefixRestoreRecord(
                        record=record,
                        matched_tokens=int(
                            getattr(record, "prefix_restore_tokens", None)
                            or candidate_matched
                        ),
                        restore_kind=str(restore_kind),
                    )
            if saw_shadowed:
                self._inc("prefix_lookups_shadowed_by_ram")
                if not tried_unshadowed:
                    self._set_last_miss("ssd_prefix_shadowed_by_resident_duplicate")
            elif saw_below_ram_bar and not tried_unshadowed:
                self._inc("prefix_lookups_not_better_than_ram")
                self._set_last_miss("ssd_prefix_not_better_than_ram")
            return None
        except Exception as exc:
            self._inc("restore_failures")
            self._set_last_miss(f"ssd_restore_error:{type(exc).__name__}")
            logger.warning("SessionBank SSD prefix-boundary restore failed: %s: %s", type(exc).__name__, exc)
            return None
        finally:
            if conn_box[0] is not None:
                conn_box[0].close()

    def _shadowed_by_resident_duplicate(
        self,
        row: sqlite3.Row,
        prefix_len: int,
        resident_duplicates: dict[str, dict[str, Any]],
        *,
        tokens: tuple[int, ...] | None = None,
        candidate_matched: int | None = None,
        exact_point: int | None = None,
    ) -> bool:
        """Whether a RAM entry the caller can serve holds this row's tokens
        and at least its committed-MTP and boundary coverage
        (``lookup_prefix_boundary``)."""

        dup = resident_duplicates.get(str(row["token_hash"]))
        if dup is None or int(dup.get("prefix_len") or -1) != int(prefix_len):
            return False
        try:
            row_caps = {str(c) for c in json.loads(str(row["capabilities_json"] or "[]"))}
        except Exception:
            # Unknown capabilities: assume the row is maximal so only a
            # fully-covered resident twin may shadow it.
            row_caps = {"mtp_full"}
        row_has_mtp = "mtp_full" in row_caps or row["mtp_snapshot_epoch"] is not None
        if row_has_mtp and not bool(dup.get("has_mtp_history")):
            return False
        dup_achievable = dup.get("achievable_tokens")
        if dup_achievable is not None and candidate_matched is not None:
            achievable = int(dup_achievable)
            max_possible = max(int(candidate_matched), int(exact_point or 0))
            if achievable < max_possible:
                # RAM may have shed interior boundaries that SSD still holds.
                # Inspect payload.json metadata (zero tensor reads) to see
                # whether the SSD twin actually reaches further than RAM.
                try:
                    entry_dir = self.base_dir / str(row["entry_dir"])
                    payload_path = entry_dir / "payload.json"
                    if payload_path.exists():
                        payload = json.loads(payload_path.read_text(encoding="utf-8"))
                        payload_spec = payload.get("payload_spec") or {}
                        if bool(payload_spec.get("has_recurrent", False)):
                            row_tokens = tokens or self._row_token_ids(row)
                            cold_boundary = _payload_boundary_at_or_below(
                                payload_spec,
                                int(candidate_matched),
                                token_ids=row_tokens,
                            )
                            if (
                                exact_point is not None
                                and int(exact_point) > int(candidate_matched)
                            ):
                                exact_b = _payload_boundary_at_or_below(
                                    payload_spec,
                                    int(exact_point),
                                    token_ids=row_tokens,
                                )
                                if exact_b is not None and (
                                    cold_boundary is None or exact_b > cold_boundary
                                ):
                                    cold_boundary = exact_b
                            if cold_boundary is not None and int(cold_boundary) > achievable:
                                return False
                        elif int(candidate_matched) > achievable:
                            return False
                except Exception:
                    # Metadata unreadable: fail open so a potentially better
                    # cold candidate is not silently suppressed.
                    return False
        return True

    def _manifest_stats_row(self) -> tuple[Any, ...]:
        """The stats() aggregate, opening the manifest only when it changed.

        Before 2.8.2 every stats() call — i.e. every /health and dashboard
        poll — opened a fresh sqlite connection and ran this full-table
        aggregate, which showed up as continuous manifest.sqlite access on
        idle daemons (issue #280). The row is exact while _store_generation
        matches (every store mutation bumps it via
        _invalidate_disk_usage_cache); MANIFEST_STATS_TTL_S bounds staleness
        against out-of-process writers.
        """
        now = time.monotonic()
        with self._disk_usage_lock:
            generation = self._store_generation
        with self._manifest_stats_lock:
            cached = self._manifest_stats_cache
            if (
                cached is not None
                and int(cached.get("generation", -1)) == generation
                and now - float(cached.get("at", 0.0)) < MANIFEST_STATS_TTL_S
            ):
                return cached["row"]
        with self._connect() as conn:
            fetched = conn.execute(
                "SELECT COUNT(*), "
                "COALESCE(SUM(CASE WHEN logical_nbytes > 0 "
                "THEN logical_nbytes ELSE nbytes END), 0), "
                "COALESCE(SUM(CASE WHEN physical_nbytes > 0 "
                "THEN physical_nbytes ELSE nbytes END), 0), "
                "COALESCE(SUM(deduped_nbytes), 0), "
                "COALESCE(MAX(max(nbytes, logical_nbytes)), 0), "
                "COUNT(DISTINCT session_id), "
                "COALESCE(SUM(CASE WHEN session_id IS NULL THEN 1 ELSE 0 END), 0), "
                "MIN(created_at_s), MAX(created_at_s), "
                "COALESCE(SUM(CASE WHEN hits = 0 THEN 1 ELSE 0 END), 0) FROM entries"
            ).fetchone()
        row = (
            int(fetched[0]),
            int(fetched[1]),
            int(fetched[2]),
            int(fetched[3]),
            int(fetched[4]),
            int(fetched[5]),
            int(fetched[6]),
            None if fetched[7] is None else float(fetched[7]),
            None if fetched[8] is None else float(fetched[8]),
            int(fetched[9]),
        )
        with self._manifest_stats_lock:
            self._manifest_stats_cache = {
                "generation": generation,
                "at": now,
                "row": row,
            }
        return row

    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            stats = dict(self._stats)
        with self._stats_lock:
            pending_bytes = int(self._pending_bytes)
            written_last_hour = sum(nbytes for _, nbytes in self._written_window)
        stats.update(
            {
                "enabled": self.enabled,
                "restorable": self.restorable,
                "writer_queue_depth": int(self._queue.qsize()),
                "writer_backlog_bytes": pending_bytes,
                "writer_backlog_budget_bytes": int(self._backlog_budget_bytes),
                "written_bytes_last_hour": int(written_last_hour),
                "write_budget_per_hour_bytes": int(self._write_budget_per_hour_bytes),
                "dir": str(self.base_dir),
                "manifest_path": str(self._manifest_path),
            }
        )
        try:
            row = self._manifest_stats_row()
            stats["entries"] = int(row[0])
            stats["logical_bytes"] = int(row[1])
            stats["bytes"] = int(row[2])
            stats["physical_bytes"] = int(row[2])
            stats["live_physical_bytes"] = int(row[2])
            stats["deduped_bytes"] = int(row[3])
            logical = max(1, int(row[1]))
            stats["dedupe_ratio"] = max(0.0, float(row[3]) / float(logical))
            # What the store holds, for the dashboard's cache overview: how
            # many conversations the snapshots belong to (rows written
            # without a session id are counted apart), how old the oldest
            # and newest snapshot are, and how many were never restored.
            stats["sessions"] = int(row[5])
            stats["entries_without_session"] = int(row[6])
            stats["oldest_created_at_s"] = row[7]
            stats["newest_created_at_s"] = row[8]
            stats["never_restored_entries"] = int(row[9])
            # Entries this server can never restore; null when the server
            # identity is not known (standalone use), not zero.
            census = self._foreign_census()
            stats["foreign_entries"] = None if census is None else census["foreign_entries"]
            stats["foreign_bytes"] = None if census is None else census["foreign_bytes"]
            usage = self._managed_disk_usage()
            managed_file_bytes = int(usage.get("managed_file_bytes", 0))
            managed_disk_bytes = int(usage.get("managed_disk_bytes", 0))
            database_file_bytes = int(usage.get("database_file_bytes", 0))
            database_disk_bytes = int(usage.get("database_disk_bytes", 0))
            if managed_file_bytes <= 0 and bool(usage.get("disk_usage_scan_pending")):
                managed_file_bytes = int(row[2])
                managed_disk_bytes = int(row[2])
                usage["managed_file_bytes"] = managed_file_bytes
                usage["managed_disk_bytes"] = managed_disk_bytes
            stats.update(usage)
            # Pair a cached filesystem scan with the manifest total captured
            # in that same snapshot. Mixing stale filesystem bytes with the
            # live manifest row creates phantom orphan bytes while the next
            # asynchronous scan is pending.
            manifest_bytes_at_scan = int(
                usage.get("manifest_physical_bytes_at_scan", row[2])
            )
            stats["untracked_file_bytes"] = max(
                0,
                managed_file_bytes - database_file_bytes - manifest_bytes_at_scan,
            )
            stats["untracked_disk_bytes"] = max(
                0,
                managed_disk_bytes - database_disk_bytes - manifest_bytes_at_scan,
            )
            stats["orphan_cleanup_running"] = self._orphan_cleanup_is_running()
            # The disk as the next write will see it, live on every read (a
            # statvfs; the manifest figures are the cached aggregate above):
            # whether the cache can still hold two copies of the largest
            # conversation above the free-disk floor, in plain words for the
            # app. Field names added here are new; existing ones keep their
            # meaning (low_disk_writes_disabled is the last write's verdict).
            # One int read, no lock: /health must never wait behind a writer.
            reserved = int(self._reserved_bytes)
            budget = disk_budget(
                configured_max_bytes=self.max_bytes,
                free_bytes=self._free_disk_bytes(),
                store_bytes=int(row[2]) + self._untracked_bytes_estimate(),
                largest_session_bytes=int(row[4]),
                reserved_bytes=reserved,
                floor_bytes=LOW_DISK_FLOOR_BYTES,
            )
            stats["effective_max_bytes"] = int(budget.cap_bytes)
            stats["disk_state"] = budget.state
            stats["low_disk"] = bool(budget.low)
            stats["disk_message"] = budget.message()
            stats["disk_free_bytes"] = int(budget.free_bytes)
            stats["disk_floor_bytes"] = int(budget.floor_bytes)
            stats["disk_room_bytes"] = int(budget.room_bytes)
            stats["largest_session_bytes"] = int(budget.largest_session_bytes)
            stats["reserved_write_bytes"] = reserved
            # Reclaimable garbage is the part of untracked_* a cleanup can
            # free; the rest is live blobs booked under evicted entries.
            if (
                self.enabled
                and managed_disk_bytes > self.max_bytes
                and int(usage.get("orphan_disk_bytes", 0) or 0) > 0
                and not bool(usage.get("disk_usage_scan_pending"))
                and not bool(usage.get("disk_usage_stale"))
            ):
                self._start_orphan_cleanup()
        except sqlite3.Error as exc:
            stats["entries_error"] = str(exc)
        return stats

    def flush(self, *, timeout_s: float = 30.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        # ``Queue.empty()`` becomes true as soon as the writer dequeues an
        # item, before that item has reached disk or updated the manifest.
        # Wait on Queue's task accounting instead so a successful flush means
        # every accepted write has actually finished.
        with self._queue.all_tasks_done:
            while self._queue.unfinished_tasks:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._queue.all_tasks_done.wait(timeout=remaining)
        return True

    def cancel_pending(self) -> int:
        """Drop queued writes without encoding them.

        Used by the admin cache-clear quiesce: once the RAM bank has been
        cleared, queued PendingWrite items describe state the operator just
        asked to discard, and deferred-encode payloads pin multi-GB cache
        snapshots until the writer thread gets to them (a 128k-token entry
        encodes for minutes and starves foreground decode bandwidth — the
        post-long-row slowdown measured 2026-07-05: 20 tok/s with the
        backlog live vs 75 tok/s after dropping it). An in-flight encode, if
        any, finishes on its own; everything behind it is discarded.
        """

        dropped = 0
        while True:
            try:
                pending = self._queue.get_nowait()
            except queue.Empty:
                break
            if pending is None:
                # Preserve shutdown sentinels for a live writer thread without
                # leaking unfinished_tasks (+1 on re-put without task_done).
                self._queue.task_done()
                try:
                    self._queue.put_nowait(None)
                except queue.Full:
                    pass
                break
            dropped += 1
            self._release_pending(pending.pinned_nbytes)
            self._queue.task_done()
        if dropped:
            with self._stats_lock:
                self._stats["writes_cancelled"] = (
                    int(self._stats.get("writes_cancelled") or 0) + dropped
                )
        return dropped

    def archive(self) -> dict[str, Any]:
        self.flush(timeout_s=10.0)
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        with self._base_lock:
            self._close_manifest_observer(clear_cache=True)
            source = self.base_dir
            archive_path = source.with_name(f"{source.name}-archive-{timestamp}")
            if source.exists():
                suffix = 0
                candidate = archive_path
                while candidate.exists():
                    suffix += 1
                    candidate = source.with_name(f"{source.name}-archive-{timestamp}-{suffix}")
                source.rename(candidate)
                archive_path = candidate
            self._ensure_store()
        with self._spill_checkpoints_lock:
            self._spill_checkpoints.clear()
            self._block_spill_cache.clear()
        with self._stats_lock:
            self._stats["last_archive_path"] = str(archive_path)
        logger.info("SessionBank SSD cache archived to %s", archive_path)
        return {
            "archived": True,
            "archive_path": str(archive_path),
            "active_dir": str(self.base_dir),
        }

    def forget(self, session_id: str | None = None) -> int:
        """Delete one chat from the disk, or every chat. Returns how many saved states went.

        A row holds its chat as token ids, so a deleted chat could still be read
        here (#802). A write of the chat that is on its way when this runs is
        refused when it lands; a new request of the same id saves again
        (``remember``).
        """

        which, chat = ("", ()) if session_id is None else (" WHERE session_id = ?", (str(session_id),))
        with self._base_lock:
            self._forgotten.update(chat)
            with self._connect() as conn:
                rows = conn.execute(f"SELECT entry_id, entry_dir FROM entries{which}", chat).fetchall()
        blob_hashes: set[str] = set()
        for row in rows:
            with self._base_lock:
                blob_hashes |= self._retire_entry_row(row)
        # Its user waits: no standing back for running requests, which deleting does not slow.
        self._delete_unreferenced_blobs(blob_hashes, on_yield=lambda: None)
        return len(rows)

    def remember(self, session_id: str) -> None:
        """A forgotten chat's id is in use again: its states may be saved."""

        self._forgotten.discard(str(session_id))

    def _is_forgotten(self, metadata: dict[str, Any]) -> bool:
        return metadata.get("session_id") in self._forgotten

    def close(self, *, flush: bool = False, timeout_s: float = 5.0) -> None:
        hook = getattr(self, "_atexit_hook", None)
        if hook is not None:
            self._atexit_hook = None
            try:
                atexit.unregister(hook)
            except Exception:
                pass
        if flush and not self._stop.is_set():
            self.flush(timeout_s=timeout_s)
        self._stop.set()
        self.cancel_pending()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if threading.current_thread() is not self._writer:
            self._writer.join(timeout=max(0.1, float(timeout_s)))
        if not self._writer.is_alive():
            # Drain any leftover items including unconsumed None sentinels so
            # unfinished_tasks reaches 0 and any concurrent flush() unblocks.
            while True:
                try:
                    leftover = self._queue.get_nowait()
                except queue.Empty:
                    break
                if leftover is not None:
                    self._release_pending(leftover.pinned_nbytes)
                self._queue.task_done()
        else:
            self.cancel_pending()
        with self._spill_checkpoints_lock:
            self._spill_checkpoints.clear()
            self._block_spill_cache.clear()
        self._close_manifest_observer(clear_cache=True)

    @staticmethod
    def _entry_identity(entry: Any) -> dict[str, Any]:
        return {
            "model_path": str(getattr(entry, "model_path", "")),
            "mtp_enabled": bool(getattr(entry, "mtp_enabled", False)),
            "hidden_variant": getattr(entry, "hidden_variant", None),
            "template_hash": getattr(entry, "template_hash", None),
            "mtp_history_policy": getattr(entry, "mtp_history_policy", None),
            "draft_head_identity": getattr(entry, "draft_head_identity", None),
            "policy_fingerprint": getattr(entry, "policy_fingerprint", None),
            "session_id": getattr(entry, "session_id", None),
        }

    def entry_id_for(self, entry: Any) -> str:
        """The id a bank entry is written under: its tokens, identity and
        commit epochs, so the same entry always maps to the same record."""

        token_ids = tuple(int(token) for token in getattr(entry, "token_ids"))
        digest = hashlib.sha256()
        digest.update(token_hash(token_ids).encode("utf-8"))
        digest.update(
            json.dumps(
                self._entry_identity(entry), sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        )
        digest.update(str(int(getattr(entry, "snapshot_epoch", 0) or 0)).encode("ascii"))
        digest.update(str(int(getattr(entry, "mtp_snapshot_epoch", 0) or 0)).encode("ascii"))
        return digest.hexdigest()[:32]

    def is_published(self, entry: Any) -> bool:
        """Whether a restore can find this entry on disk: its manifest row
        has landed. A write still in the writer's queue, or one that failed,
        is not published; only the manifest row makes a record restorable."""

        if self.mode == "off":
            return False
        return self._entry_in_manifest(self.entry_id_for(entry))

    def _metadata_for_entry(
        self,
        entry: Any,
        *,
        capabilities: list[str] | tuple[str, ...],
        payload_nbytes: int,
    ) -> dict[str, Any]:
        token_ids = tuple(int(token) for token in getattr(entry, "token_ids"))
        identity = self._entry_identity(entry)
        entry_id = self.entry_id_for(entry)
        block_identity = {
            key: value
            for key, value in identity.items()
            if key != "session_id"
        }
        block_hashes = chain_block_hashes(
            token_ids,
            block_size=self.block_size,
            identity=block_identity,
        )
        nbytes = int(max(int(getattr(entry, "nbytes", 0) or 0), int(payload_nbytes)))
        gdn_positions, gdn_hidden_positions = _extract_gdn_boundary_positions_from_entry(entry)
        return {
            "entry_id": entry_id,
            "format_version": COLD_TIER_FORMAT_VERSION,
            "token_hash": token_hash(token_ids),
            "prefix_len": len(token_ids),
            "token_ids": list(token_ids),
            "model_path": identity["model_path"],
            "mtp_enabled": identity["mtp_enabled"],
            "hidden_variant": identity["hidden_variant"],
            "template_hash": identity["template_hash"],
            "mtp_history_policy": identity["mtp_history_policy"],
            "draft_head_identity": identity["draft_head_identity"],
            "policy_fingerprint": identity["policy_fingerprint"],
            "trunk_fingerprint": (
                getattr(entry, "trunk_fingerprint", None)
                or _derive_trunk_fp(identity["policy_fingerprint"])
            ),
            "session_id": identity["session_id"],
            "snapshot_epoch": int(getattr(entry, "snapshot_epoch", 0) or 0),
            "mtp_snapshot_epoch": (
                int(getattr(entry, "mtp_snapshot_epoch"))
                if getattr(entry, "mtp_snapshot_epoch", None) is not None
                else None
            ),
            "capabilities": sorted({str(item) for item in capabilities}),
            "has_recurrent": bool(getattr(entry, "has_recurrent", False)),
            "gdn_boundary_count": len(gdn_positions),
            "gdn_boundary_positions": gdn_positions,
            "gdn_boundary_hidden_positions": gdn_hidden_positions,
            "nbytes": nbytes,
            "block_size": self.block_size,
            "block_hashes": block_hashes,
            "created_at_s": time.time(),
            "logical_nbytes": int(payload_nbytes),
            "physical_nbytes": int(payload_nbytes),
            "deduped_nbytes": 0,
        }

    def _pause_for_foreground(self) -> None:
        """Hold the writer while latency-critical traffic is in flight.

        A 2.5 GB entry write is CPU memcpy + page-cache churn on unified
        memory — direct bandwidth competition with decode (measured -30%
        decode with 0.66-0.75 s unattributed prompt-state wall when the write
        overlapped the next turn, gate254-c4s 2026-08-07). Durability is
        deferrable by seconds; the pause is bounded so a saturated server
        still persists eventually.
        """
        if not self._writer_pause_enabled:
            return
        check = self.foreground_busy
        if check is None:
            return
        waited = 0.0
        deadline = time.monotonic() + max(0.0, self._writer_pause_max_s)
        paused = False
        expired_busy = False
        while not self._stop.is_set():
            try:
                busy = bool(check())
            except Exception:
                break
            if not busy:
                break
            if time.monotonic() >= deadline:
                # Liveness bound hit with traffic still in flight: the write
                # proceeds under the live turn. Counted so a saturated server
                # shows exactly how often durability had to fight decode.
                expired_busy = True
                break
            paused = True
            t0 = time.monotonic()
            self._stop.wait(0.05)
            waited += time.monotonic() - t0
        if expired_busy:
            with self._stats_lock:
                self._stats["writer_pause_expired_busy"] = (
                    int(self._stats.get("writer_pause_expired_busy", 0) or 0) + 1
                )
        if paused:
            with self._stats_lock:
                self._stats["writer_foreground_pauses"] = (
                    int(self._stats.get("writer_foreground_pauses", 0) or 0) + 1
                )
                self._stats["writer_foreground_pause_s"] = float(
                    self._stats.get("writer_foreground_pause_s", 0.0) or 0.0
                ) + waited

    def _writer_loop(self) -> None:
        while not self._stop.is_set():
            pending = self._queue.get()
            if pending is None:
                self._queue.task_done()
                break
            try:
                self._pause_for_foreground()
                wrote = self._write_pending(pending)
                if wrote:
                    self._inc("writes_completed")
                    with self._stats_lock:
                        self._stats["last_write_s"] = time.time()
                        self._written_window.append(
                            (time.time(), int(pending.pinned_nbytes))
                        )
                    logger.info(
                        "SessionBank SSD wrote entry_id=%s prefix_len=%d nbytes=%d",
                        pending.entry_id,
                        int(pending.metadata["prefix_len"]),
                        int(pending.metadata["nbytes"]),
                    )
                    # A long-running server sees foreign entries age past
                    # the limit without a restart; writes are what fill the
                    # store, so the periodic pass rides on them.
                    self._maybe_expire_foreign_entries()
            except Exception as exc:
                self._inc("write_failures")
                # The message, not the exception: a log record that kept the exception would keep
                # its traceback, and through the writer's frames this write's bytes.
                logger.warning(
                    "SessionBank SSD write failed entry_id=%s: %s: %s",
                    pending.entry_id,
                    type(exc).__name__,
                    str(exc),
                )
            finally:
                self._release_pending(pending.pinned_nbytes)
                # The loop variable would keep this write, and with it every encoded tensor's
                # bytes (as large as the entry), alive while the writer waits for the next one:
                # the server's malloc heap held 1.8 GB after an Inkling 2 Mini 4K turn and 2.2 GB
                # after a 16K one, 0.14 GB with the SSD tier off (21 November, Bare Speed through
                # `mtplx serve`). Drop it before the write is counted done, so a flush means the
                # bytes are gone too.
                del pending
                self._queue.task_done()

    def _admit_write(self, estimated_nbytes: int) -> bool:
        """Backlog + hourly-budget admission for a new SSD write."""

        now = time.time()
        with self._stats_lock:
            needed = max(0, estimated_nbytes)
            if self._pending_bytes + needed > self._backlog_budget_bytes:
                if self._pending_bytes <= 0:
                    # #384: the backlog budget bounds QUEUED bytes, but a
                    # single entry larger than the whole budget was rejected
                    # on every attempt even with an empty queue — at ~84
                    # KB/token of 27B KV the 4 GiB default made the SSD tier
                    # silently off past ~50k tokens, exactly the sessions it
                    # exists to serve, with only a skipped_backlog_bytes
                    # counter as the trace. An empty queue is not backlog
                    # pressure: admit the lone entry and say so by name.
                    self._stats["admitted_oversized_alone"] = (
                        int(self._stats.get("admitted_oversized_alone", 0) or 0)
                        + 1
                    )
                    logger.warning(
                        "SessionBank SSD write of %.2f GiB exceeds the "
                        "writer backlog budget of %.2f GiB "
                        "(MTPLX_SSD_WRITER_BACKLOG_BYTES); admitting it "
                        "alone because the queue is empty",
                        needed / (1024**3),
                        self._backlog_budget_bytes / (1024**3),
                    )
                else:
                    self._stats["skipped_backlog_bytes"] = (
                        int(self._stats.get("skipped_backlog_bytes", 0) or 0)
                        + 1
                    )
                    return False
            while self._written_window and self._written_window[0][0] < now - 3600:
                self._written_window.popleft()
            written_last_hour = sum(nbytes for _, nbytes in self._written_window)
            if (
                written_last_hour + max(0, estimated_nbytes)
                > self._write_budget_per_hour_bytes
            ):
                self._stats["skipped_write_budget"] = (
                    int(self._stats.get("skipped_write_budget", 0) or 0) + 1
                )
                return False
            self._pending_bytes += max(0, estimated_nbytes)
        return True

    def _release_pending(self, nbytes: int) -> None:
        with self._stats_lock:
            self._pending_bytes = max(0, self._pending_bytes - max(0, int(nbytes)))

    def _write_pending(self, pending: PendingWrite) -> bool:
        if pending.deferred is not None:
            # Retired path (#169, 2026-07-17): live MLX arrays must NEVER
            # cross onto the writer thread (crash on restore-stream arrays,
            # donation-corruption window). Async serialization uses immutable
            # pure-CPU StagedPayload bytes (pending.staged) instead.
            self._inc("skipped_deferred_retired")
            logger.error(
                "SessionBank SSD writer received a legacy deferred MLX payload "
                "entry_id=%s; live-array writer encode is retired (#169), skipping",
                pending.entry_id,
            )
            return False
        if self._stop.is_set() or self._is_forgotten(pending.metadata):
            return False
        # Phase 0 (no lock): make sure one reconciliation snapshot exists so
        # the admission gate below can price orphan bytes without walking the
        # store itself. Cold start only: a bank that already has a snapshot
        # pays nothing here. The walk yields to foreground traffic.
        self._ensure_disk_usage_snapshot(inline=False)
        # Phase 0 (no lock): pause-aware block slicing (for CPU-staged writes),
        # optional compression, and digest planning. Running these off-lock
        # avoids blocking foreground SSD lookups, and per-unit foreground pause
        # checks keep unified-memory bandwidth free for active decode.
        entry_hash_prefix = pending.entry_id[:2]
        final_dir = self.base_dir / "entries" / entry_hash_prefix / pending.entry_id
        entry_dir_rel = f"entries/{entry_hash_prefix}/{pending.entry_id}"
        with self._base_lock:
            self._ensure_store()
            if final_dir.exists():
                if self._entry_in_manifest(pending.entry_id):
                    self._touch_entry(pending.entry_id, bump_hits=False)
                    return True
                self._archive_orphan_entry_dir(final_dir, pending.entry_id)
        if pending.staged is not None:
            try:
                encoded = encode_staged_payload(
                    pending.staged,
                    on_yield=self._pause_for_foreground,
                    should_abort=self._stop.is_set,
                    consume=True,
                )
            except ColdEncodeInterrupted:
                self._inc("staged_encodes_aborted")
                return False
            payload_spec = encoded.spec
            raw_tensors = encoded.tensors
            del encoded
        else:
            payload_spec = pending.payload_spec
            raw_tensors = pending.tensors
        if self._stop.is_set():
            return False
        tensor_blobs, missing_blob_bytes, disk_tensors = self._plan_tensor_blobs_with_encoding(
            raw_tensors, pause_for_foreground=True
        )
        if self._stop.is_set():
            return False
        # Incremental encode: referenced blobs carry their digest already.
        # They are claimed with the rest below and must exist on disk then.
        tensor_blobs.update(
            {name: dict(blob) for name, blob in pending.reused_blobs.items()}
        )
        all_bpos, hid_bpos = _extract_gdn_boundary_positions_from_payload_spec(payload_spec)
        pending.metadata["has_recurrent"] = bool(
            payload_spec.get("has_recurrent", False)
            if isinstance(payload_spec, dict)
            else pending.metadata.get("has_recurrent", False)
        )
        pending.metadata["gdn_boundary_positions"] = all_bpos
        pending.metadata["gdn_boundary_hidden_positions"] = hid_bpos
        pending.metadata["gdn_boundary_count"] = len(all_bpos)
        payload = {
            "format_version": COLD_TIER_FORMAT_VERSION,
            "metadata": pending.metadata,
            "payload_spec": payload_spec,
            "tensor_names": sorted(set(raw_tensors) | set(pending.reused_blobs)),
            "tensor_blobs": tensor_blobs,
        }
        del raw_tensors
        payload_text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        pending_bytes = int(missing_blob_bytes + len(payload_text.encode("utf-8")))
        digests = {str(blob["sha256"]) for blob in tensor_blobs.values()}
        # Claimed before the reclaim below so a blob this write dedupes
        # against (an orphan until its row lands) is kept, not rewritten.
        self._claim_inflight(entry_dirs=(entry_dir_rel,), digests=digests)
        try:
            # The claim above keeps eviction and orphan cleanup away from
            # these digests, so a blob seen here stays until the row lands.
            # One gone already (its entries were evicted) means this write
            # lacks bytes it needs: skip it and let the next turn encode in
            # full.
            if any(
                not self._blob_path(str(blob["sha256"])).exists()
                for blob in pending.reused_blobs.values()
            ):
                self._inc("incremental_missing_blobs")
                self._drop_block_memo(pending.memo_key)
                return False
            # Phase 0.5 (no lock): if the snapshot prices the store over the
            # cap and part of that is reclaimable garbage, reclaim it now, on
            # this thread. A walk here delays durability, never a request,
            # and it frees room before the gate below would evict live
            # entries for it.
            self._reclaim_orphans_if_over_cap(pending_bytes, inline=True)
            wrote = self._write_pending_admitted(
                pending,
                tensor_blobs=tensor_blobs,
                payload_text=payload_text,
                pending_bytes=pending_bytes,
                final_dir=final_dir,
                entry_hash_prefix=entry_hash_prefix,
                tensors=disk_tensors,
            )
            if wrote and pending.staged is not None:
                self._inc("staged_encodes_completed")
            if wrote and pending.fingerprints:
                self._store_block_memo(pending, tensor_blobs)
            return wrote
        finally:
            self._release_inflight(entry_dirs=(entry_dir_rel,), digests=digests)

    def _write_pending_admitted(
        self,
        pending: PendingWrite,
        *,
        tensor_blobs: dict[str, dict[str, Any]],
        payload_text: str,
        pending_bytes: int,
        final_dir: Path,
        entry_hash_prefix: str,
        tensors: dict[str, bytes] | None = None,
    ) -> bool:
        logical_bytes = sum(int(item["nbytes"]) for item in tensor_blobs.values())
        entry_nbytes = max(int(pending.metadata.get("nbytes") or 0), int(logical_bytes))
        prefix_len = int(pending.metadata["prefix_len"])
        write_tensors = pending.tensors if tensors is None else tensors
        # Phase 1 (under lock): admission and reservation — no bulk IO, no
        # hashing, and nothing evicted. pending_bytes is exact here: the
        # blobs this payload does not share with the store (the entry it
        # replaces stays, so its blobs stay deduplicated) plus payload.json.
        with self._base_lock:
            budget = self._admit_write_room(
                pending_bytes, entry_nbytes=entry_nbytes, prefix_len=prefix_len
            )
            if budget is None:
                return False
        try:
            # Phase 2 (no lock): pause-aware bulk blob writes. Blobs are
            # content-addressed, atomic (tmp+rename), idempotent, and
            # invisible to restores until the manifest row lands in phase 3
            # — a crash or a skip here leaves only orphan blobs, which the
            # existing orphan cleanup already handles. Pausing per blob
            # bounds the bandwidth-contention window to one blob write
            # (gate254-c4s: an entry-granular pause left the 2.5 GB write
            # straddling the arrival).
            for name, raw in write_tensors.items():
                self._pause_for_foreground()
                if self._stop.is_set():
                    return False
                blob = tensor_blobs[name]
                try:
                    wrote = self._write_blob(blob["sha256"], raw)
                except OSError as exc:
                    self._record_write_failure(pending.entry_id, prefix_len, exc)
                    return False
                if not wrote:
                    self._inc("deduped_blob_hits")
                elif blob.get("encoding") == "zlib":
                    self._inc("compressed_blobs_written")
                    saved = max(0, int(blob["nbytes"]) - len(raw))
                    if saved:
                        self._inc("compression_bytes_saved", saved)
            metadata = dict(pending.metadata)
            metadata["logical_nbytes"] = int(logical_bytes)
            metadata["physical_nbytes"] = int(pending_bytes)
            metadata["deduped_nbytes"] = max(0, int(logical_bytes) - int(pending_bytes))
            # Phase 3 (under lock): payload directory, then the manifest
            # row, the commit point.
            outcome = self._install_entry(
                entry_id=pending.entry_id,
                entry_hash_prefix=entry_hash_prefix,
                final_dir=final_dir,
                payload_text=payload_text,
                metadata=metadata,
                prefix_len=prefix_len,
            )
        finally:
            self._release_reserved(pending_bytes)
        if outcome == _INSTALL_FAILED:
            return False
        # Phase 4 (no lock): only with this entry installed may older ones,
        # the entry it replaces included, be retired for the cap.
        self._settle_to_cap(keep=pending.entry_id)
        return True

    def _block_memo(self, memo_key: str | None) -> dict[tuple, dict[str, Any]]:
        if memo_key is None:
            return {}
        with self._block_memos_lock:
            memo = self._block_memos.get(memo_key)
            if memo is None:
                return {}
            self._block_memos.move_to_end(memo_key)
            return memo

    def _drop_block_memo(self, memo_key: str | None) -> None:
        if memo_key is None:
            return
        with self._block_memos_lock:
            self._block_memos.pop(memo_key, None)

    def _store_block_memo(
        self,
        pending: PendingWrite,
        tensor_blobs: dict[str, dict[str, Any]],
    ) -> None:
        """Newest completed write per session becomes the reuse source: its
        content keys map to the digests the manifest row now references."""
        if pending.memo_key is None:
            return
        memo: dict[tuple, dict[str, Any]] = {}
        for name, key in pending.fingerprints.items():
            blob = tensor_blobs.get(name)
            if blob is None:
                continue
            descriptor = dict(blob)
            descriptor["sha256"] = str(descriptor["sha256"])
            descriptor["nbytes"] = int(descriptor["nbytes"])
            if "stored_nbytes" in descriptor and descriptor["stored_nbytes"] is not None:
                descriptor["stored_nbytes"] = int(descriptor["stored_nbytes"])
            memo[key] = descriptor
        with self._block_memos_lock:
            self._block_memos[pending.memo_key] = memo
            self._block_memos.move_to_end(pending.memo_key)
            while len(self._block_memos) > self._block_memos_max:
                self._block_memos.popitem(last=False)

    def _plan_tensor_blobs_with_encoding(
        self,
        tensors: dict[str, bytes],
        *,
        pause_for_foreground: bool = False,
    ) -> tuple[dict[str, dict[str, Any]], int, dict[str, bytes]]:
        if self._blob_compression == "none":
            blobs, missing_bytes = self._plan_tensor_blobs(
                tensors, pause_for_foreground=pause_for_foreground
            )
            return blobs, missing_bytes, tensors
        blobs = {}
        missing_bytes = 0
        planned_missing: set[str] = set()
        disk_tensors: dict[str, bytes] = {}
        for name, raw in tensors.items():
            if pause_for_foreground:
                self._pause_for_foreground()
            if self._stop.is_set():
                break
            disk_raw = raw
            encoding: str | None = None
            if self._blob_compression == "zlib" and len(raw) >= 64:
                compressed = zlib.compress(raw, level=1)
                if len(compressed) < len(raw):
                    disk_raw = compressed
                    encoding = "zlib"
            digest = hashlib.sha256(disk_raw).hexdigest()
            entry_meta: dict[str, Any] = {"sha256": digest, "nbytes": len(raw)}
            if encoding is not None:
                entry_meta["encoding"] = encoding
                entry_meta["stored_nbytes"] = len(disk_raw)
            blobs[name] = entry_meta
            disk_tensors[name] = disk_raw
            if digest in planned_missing:
                continue
            if not self._blob_path(digest).exists():
                planned_missing.add(digest)
                missing_bytes += len(disk_raw)
        return blobs, missing_bytes, disk_tensors

    def _plan_tensor_blobs(
        self,
        tensors: dict[str, bytes],
        *,
        pause_for_foreground: bool = False,
    ) -> tuple[dict[str, dict[str, Any]], int]:
        blobs: dict[str, dict[str, Any]] = {}
        missing_bytes = 0
        planned_missing: set[str] = set()
        for name, raw in tensors.items():
            if pause_for_foreground:
                self._pause_for_foreground()
            if self._stop.is_set():
                break
            digest = hashlib.sha256(raw).hexdigest()
            blobs[name] = {"sha256": digest, "nbytes": len(raw)}
            if digest in planned_missing:
                continue
            if not self._blob_path(digest).exists():
                planned_missing.add(digest)
                missing_bytes += len(raw)
        return blobs, missing_bytes

    def _blob_path(self, digest: str) -> Path:
        return Path(f"{self.base_dir}/blobs/{digest[:2]}/{digest}.bin")  # asked thousands of times for a long chat

    def _write_blob(self, digest: str, raw: bytes) -> bool:
        path = self._blob_path(digest)
        if path.exists():
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f".{path.name}.tmp-{time.time_ns()}")
        try:
            try:
                write_file(temp_path, raw)
            except FileNotFoundError:
                # An orphan cleanup pruned the now-empty prefix directory
                # between the mkdir above and this write; the directory is
                # ours to remake.
                path.parent.mkdir(parents=True, exist_ok=True)
                write_file(temp_path, raw)
            try:
                temp_path.rename(path)
            except FileExistsError:
                temp_path.unlink(missing_ok=True)
                return False
        except OSError:
            # A write the disk refused (ENOSPC) leaves a partial temp file
            # that would hold its bytes for the reconcile's hour-long temp
            # grace, on exactly the disk that just ran out. It is ours and
            # unreferenced: remove it, then report the failure.
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        self._inc("written_bytes_since_start", len(raw))
        return True

    @contextmanager
    def protect_read_along_parent(self, session_id: str):
        """Keep the parent's disk checkpoints across overlapping side requests."""
        hold = object()
        with self._base_lock:
            self._read_along_holds[hold] = session_id
        try:
            yield
        finally:
            with self._base_lock:
                del self._read_along_holds[hold]

    def _evict_until_room(
        self,
        required_bytes: int,
        *,
        cap_bytes: int | None = None,
        on_yield: Callable[[], None] | None = None,
        protect: frozenset[str] = frozenset(),
    ) -> bool:
        """Retire entries, then reclaim their blobs in one paced pass.

        Eviction order (each tier least-recently-used first):
        1. Unrestorable/corrupt entries (wrong format version, mismatched MTP
           epoch, missing/invalid payload.json, or missing referenced blob).
        2. Foreign entries whose recorded model_path no longer exists on disk
           (deleted experiment/model directories).
        3. Foreign entries with zero restore hits (hits == 0).
        4. Other foreign entries this server can never restore (see ServerIdentity).
        5. Healthy own entries (oldest first, so >7-day-unused stale entries
           always go before healthy recent sessions).

        Called WITHOUT _base_lock. The writer can wait out a foreground
        turn; owner-thread spills instead raise ColdEncodeInterrupted.
        Re-reading every surviving payload for every victim made a 66-entry
        eviction run for 89 seconds alongside the next two app replies.
        ``protect`` names entries that must survive this pass (the entry a
        write has just installed).
        """
        required = max(0, int(required_bytes))
        cap = int(self.max_bytes if cap_bytes is None else cap_bytes)
        yield_work = on_yield or self._pause_for_foreground
        with self._base_lock:
            current = self._current_bytes_for_cap(required)
        if current + required <= cap:
            return True
        with self._connect() as conn:
            rows = list(
                conn.execute(
                    "SELECT entry_id, entry_dir, physical_nbytes, nbytes, last_access_s, "
                    "model_path, draft_head_identity, policy_fingerprint, "
                    "format_version, snapshot_epoch, mtp_snapshot_epoch, hits "
                    "FROM entries ORDER BY last_access_s ASC"
                ).fetchall()
            )
        identity = self._current_server_identity()
        corrupt_ids = self._corrupt_entry_ids(
            rows, protect=protect, on_yield=yield_work
        )
        foreign_ids = self._foreign_entry_ids(rows, identity)
        dead_model_ids = self._dead_model_path_entry_ids(
            rows, foreign_ids=foreign_ids, identity=identity, on_yield=yield_work
        )
        if corrupt_ids or foreign_ids:
            # Stable sort: last_access_s ASC holds within each tier, so
            # >7-day-unused stale own entries naturally sort ahead of recent
            # healthy own sessions.
            def _eviction_tier(row: sqlite3.Row) -> int:
                entry_id = str(row["entry_id"])
                if entry_id in corrupt_ids:
                    return 0
                if entry_id in dead_model_ids:
                    return 1
                if entry_id in foreign_ids:
                    return 2 if int(row["hits"] or 0) <= 0 else 3
                return 4

            rows.sort(key=_eviction_tier)
        garbage: set[str] = set()
        try:
            for row in rows:
                yield_work()
                if self._stop.is_set():
                    return False
                with self._base_lock:
                    entry_id = str(row["entry_id"])
                    if entry_id in protect:
                        continue
                    # A concurrent spill may be reusing this entry. Its
                    # manifest and blobs remain protected until it commits.
                    if str(row["entry_dir"]) in self._inflight_entry_dirs:
                        continue
                    with self._connect() as conn:
                        current_row = conn.execute(
                            "SELECT session_id FROM entries WHERE entry_id = ?", (entry_id,)
                        ).fetchone()
                    if current_row is None or current_row[0] in self._read_along_holds.values():
                        continue
                    garbage.update(self._retire_entry_row(row))
                    row_bytes = int(row["physical_nbytes"] or row["nbytes"] or 0)
                    current -= row_bytes
                    self._inc("entries_evicted")
                    if entry_id in corrupt_ids:
                        self._inc("corrupt_entries_evicted")
                    elif entry_id in foreign_ids:
                        self._inc("foreign_entries_evicted")
                        self._inc("foreign_bytes_evicted", row_bytes)
                        if entry_id in dead_model_ids:
                            self._inc("dead_model_path_entries_evicted")
                            self._inc("dead_model_path_bytes_evicted", row_bytes)
                if current + required <= cap:
                    break
            self._delete_unreferenced_blobs(garbage, on_yield=yield_work)
            garbage.clear()
            with self._base_lock:
                # A spill can commit while the writer yields. Admission must
                # include that new entry, not the pre-pause byte count.
                return (
                    not self._stop.is_set()
                    and self._current_bytes_for_cap(required) + required <= cap
                )
        finally:
            if garbage:
                # An interrupted owner-thread spill is retried by its
                # scheduler. Retired blobs are also recoverable by the
                # existing foreground-aware orphan worker after a stop.
                self._start_orphan_cleanup()

    def _free_disk_bytes(self) -> int | None:
        try:
            return int(shutil.disk_usage(self.base_dir).free)
        except Exception:
            return None

    def _largest_entry_bytes(self) -> int:
        """Logical size of the largest entry the manifest holds."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(max(nbytes, logical_nbytes)), 0) FROM entries"
            ).fetchone()
        return int(row[0] or 0)

    def _disk_budget(self, *, incoming_bytes: int = 0) -> DiskBudget:
        """What the disk allows now (the policy is in .disk_budget).

        Re-read on every write (one statvfs and two manifest queries), so a
        disk that fills or empties between turns is seen at once; it guards
        strangers' Macs where a flat configured cap could fill the disk
        (kvcache-v2 P2.3). ``incoming_bytes`` is the logical size of the
        entry being written, which may be the largest conversation yet.
        Writers call it under _base_lock, so the reservation read is exact.
        """
        return disk_budget(
            configured_max_bytes=self.max_bytes,
            free_bytes=self._free_disk_bytes(),
            store_bytes=self._current_bytes_for_cap(),
            largest_session_bytes=max(
                int(incoming_bytes), self._largest_entry_bytes()
            ),
            reserved_bytes=self._reserved_bytes,
            floor_bytes=LOW_DISK_FLOOR_BYTES,
        )

    def _admit_write_room(
        self,
        need_bytes: int,
        *,
        entry_nbytes: int,
        prefix_len: int,
        warn_size_cap: Callable[[int], None] | None = None,
    ) -> DiskBudget | None:
        """Admit one write and reserve the disk it may add; None skips it.

        Called under _base_lock before the write's first blob. Nothing is
        evicted here: the entries on disk, the one this write replaces
        included, stay whole until the new entry is installed. A write that
        does not fit is skipped with its reason recorded, keeping the copy
        that exists instead of destroying it for one that may never land.
        """
        budget = self._disk_budget(incoming_bytes=entry_nbytes)
        if budget.state == DISK_FULL:
            self._inc("skipped_low_disk")
            with self._stats_lock:
                self._stats["low_disk_writes_disabled"] = True
            self._record_write_skip("low_disk", budget.message() or "", prefix_len)
            logger.warning(
                "SessionBank SSD writes disabled: free disk %.1f GiB is at or "
                "below the %d GiB floor",
                budget.free_bytes / GIB,
                LOW_DISK_FLOOR_BYTES // GIB,
            )
            return None
        with self._stats_lock:
            self._stats["low_disk_writes_disabled"] = False
            self._stats["effective_max_bytes"] = int(budget.cap_bytes)
        need = max(0, int(need_bytes))
        entry_nbytes = max(0, int(entry_nbytes))
        if entry_nbytes > budget.cap_bytes and not budget.cap_limited_by_disk:
            # The configured cap cannot hold this entry even alone.
            self._inc("skipped_size_cap")
            self._record_write_skip(
                "size_cap",
                f"Not saved to the SSD cache: this conversation needs "
                f"{entry_nbytes / GIB:.1f} GiB and the cache limit is "
                f"{budget.cap_bytes / GIB:.1f} GiB.",
                prefix_len,
            )
            if warn_size_cap is not None:
                warn_size_cap(int(budget.cap_bytes))
            else:
                logger.warning(
                    "SessionBank SSD size cap skipped prefix_len=%d nbytes=%d max=%d",
                    int(prefix_len),
                    entry_nbytes,
                    int(budget.cap_bytes),
                )
            return None
        if need > budget.room_bytes or entry_nbytes > budget.cap_bytes:
            self._inc("skipped_no_disk_room")
            self._record_write_skip(
                "no_disk_room",
                f"Not saved to the SSD cache: the disk has "
                f"{budget.room_bytes / GIB:.1f} GiB it can use above the "
                f"{budget.floor_bytes / GIB:.0f} GiB it always leaves free, "
                f"and this save needs {max(need, entry_nbytes) / GIB:.1f} GiB. "
                "The copy saved before it was kept.",
                prefix_len,
            )
            logger.warning(
                "SessionBank SSD write skipped, no disk room: prefix_len=%d "
                "need=%d nbytes=%d room=%d cap=%d free=%d",
                int(prefix_len),
                need,
                entry_nbytes,
                int(budget.room_bytes),
                int(budget.cap_bytes),
                int(budget.free_bytes),
            )
            return None
        self._reserved_bytes += need
        return budget

    def _release_reserved(self, nbytes: int) -> None:
        with self._base_lock:
            self._reserved_bytes = max(0, self._reserved_bytes - max(0, int(nbytes)))

    def _install_entry(
        self,
        *,
        entry_id: str,
        entry_hash_prefix: str,
        final_dir: Path,
        payload_text: str,
        metadata: dict[str, Any],
        prefix_len: int,
        on_yield: Callable[[], None] | None = None,
    ) -> str:
        """Install a written entry: its payload directory, then its manifest row.

        Writes ``payload.json`` into a temp directory OFF ``_base_lock`` with
        foreground yield checks before and after the write, then holds
        ``_base_lock`` only for the O(1) rename + SQLite commit.
        """
        if on_yield is not None:
            on_yield()
        temp_parent = self.base_dir / "entries" / entry_hash_prefix
        temp_dir: Path | None = None
        renamed = False
        try:
            temp_parent.mkdir(parents=True, exist_ok=True)
            temp_dir = Path(
                tempfile.mkdtemp(prefix=f".{entry_id}.tmp-", dir=temp_parent)
            )
            # The chat counts as saved from its row on: until then the drive has every file of it.
            write_file(temp_dir / "payload.json", payload_text.encode("utf-8"), flush_drive=True)
            if on_yield is not None:
                on_yield()
        except ColdEncodeInterrupted:
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
            raise
        except OSError as exc:
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
            self._record_write_failure(entry_id, prefix_len, exc)
            return _INSTALL_FAILED
        with self._base_lock:
            if self._is_forgotten(metadata):
                if temp_dir is not None:
                    shutil.rmtree(temp_dir, ignore_errors=True)
                return _INSTALL_FAILED
            if final_dir.exists():
                if self._entry_in_manifest(entry_id):
                    if temp_dir is not None:
                        shutil.rmtree(temp_dir, ignore_errors=True)
                    self._touch_entry(entry_id, bump_hits=False)
                    return _INSTALL_PRESENT
                self._archive_orphan_entry_dir(final_dir, entry_id)
            try:
                assert temp_dir is not None
                temp_dir.rename(final_dir)
                renamed = True
                metadata["entry_dir"] = str(final_dir.relative_to(self.base_dir))
                try:
                    metadata["payload_mtime_ns"] = int(
                        (final_dir / "payload.json").stat().st_mtime_ns
                    )
                except OSError:
                    metadata.pop("payload_mtime_ns", None)
                self._insert_manifest(metadata)
            except (OSError, sqlite3.Error) as exc:
                try:
                    if renamed:
                        # The directory landed without its row: set it aside
                        # so the next write of this entry starts clean.
                        self._archive_orphan_entry_dir(final_dir, entry_id)
                    elif temp_dir is not None:
                        shutil.rmtree(temp_dir, ignore_errors=True)
                except OSError as cleanup_exc:
                    # Left for the reconcile, which removes directories no
                    # manifest row names.
                    logger.warning(
                        "SessionBank SSD could not set aside the partial entry "
                        "entry_id=%s: %s: %s",
                        entry_id,
                        type(cleanup_exc).__name__,
                        cleanup_exc,
                    )
                self._record_write_failure(entry_id, prefix_len, exc)
                return _INSTALL_FAILED
            finally:
                self._invalidate_disk_usage_cache()
        return _INSTALL_INSTALLED

    def _settle_to_cap(
        self,
        *,
        keep: str,
        on_yield: Callable[[], None] | None = None,
    ) -> None:
        """Retire LRU entries until the store is back under its cap.

        Runs only after a write's manifest row is installed and never takes
        that entry. The cap is re-read, since the write changed both the
        store and the free space. A request arriving mid-pass (owner-thread
        spills) or a failing removal leaves the store over its cap until the
        next write settles it; the new entry is installed and restorable
        either way.
        """
        with self._base_lock:
            cap = self._disk_budget().cap_bytes
        try:
            self._evict_until_room(
                0, cap_bytes=cap, on_yield=on_yield, protect=frozenset({keep})
            )
        except ColdEncodeInterrupted:
            self._inc("settle_deferred")
            return
        except (OSError, sqlite3.Error) as exc:
            self._inc("settle_deferred")
            logger.warning(
                "SessionBank SSD could not retire older entries after writing "
                "entry_id=%s: %s: %s",
                keep,
                type(exc).__name__,
                exc,
            )
        # The write changed the index, so its rows are read anew: here, while nobody waits.
        # SQLite walks through every chat's token text for them (23 ms with 120 chats on
        # the disk), and the next request did it before its first token, after every save.
        with suppress(OSError, sqlite3.Error):
            self._manifest_rows_for_model(model_path="", mtp_enabled=False)

    def _current_server_identity(self) -> ServerIdentity | None:
        provider = self.server_identity
        if provider is None:
            return None
        try:
            identity = provider()
        except Exception as exc:  # noqa: BLE001 - any failure means "unknown"
            # No identity means nothing is foreign: the safe direction.
            logger.debug(
                "SessionBank SSD server identity unavailable: %s: %s",
                type(exc).__name__,
                exc,
            )
            return None
        return identity if isinstance(identity, ServerIdentity) else None

    def _corrupt_entry_ids(
        self,
        rows: list[sqlite3.Row],
        *,
        protect: frozenset[str] = frozenset(),
        on_yield: Callable[[], None] | None = None,
    ) -> set[str]:
        """Ids of rows that cannot be restored on disk (format/epoch mismatch,
        missing or unreadable payload.json, or a missing referenced blob).

        Yields between entries and every 64 uncached blob stats so owner-thread
        cap settlement never stalls foreground requests for seconds.
        """
        with self._base_lock:
            inflight = set(self._inflight_entry_dirs)
        corrupt: set[str] = set()
        blob_exists_cache: dict[str, bool] = {}
        blob_stats_since_yield = 0
        for row in rows:
            if on_yield is not None:
                on_yield()
            if self._stop.is_set():
                return corrupt
            entry_id = str(row["entry_id"])
            if entry_id in protect:
                continue
            entry_dir_rel = str(row["entry_dir"])
            if entry_dir_rel in inflight:
                continue
            try:
                if int(row["format_version"] or 0) != COLD_TIER_FORMAT_VERSION:
                    corrupt.add(entry_id)
                    continue
                mtp_epoch = row["mtp_snapshot_epoch"]
                if mtp_epoch is not None and int(mtp_epoch) != int(row["snapshot_epoch"] or 0):
                    corrupt.add(entry_id)
                    continue
            except (TypeError, ValueError):
                corrupt.add(entry_id)
                continue
            payload_path = self.base_dir / entry_dir_rel / "payload.json"
            if not payload_path.is_file():
                corrupt.add(entry_id)
                continue
            try:
                payload = json.loads(payload_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                corrupt.add(entry_id)
                continue
            if not isinstance(payload, dict):
                corrupt.add(entry_id)
                continue
            tensor_blobs = payload.get("tensor_blobs")
            if isinstance(tensor_blobs, dict):
                missing_blob = False
                for blob in tensor_blobs.values():
                    sha = blob.get("sha256") if isinstance(blob, dict) else None
                    if not sha:
                        missing_blob = True
                        break
                    sha_str = str(sha)
                    exists = blob_exists_cache.get(sha_str)
                    if exists is None:
                        blob_stats_since_yield += 1
                        if on_yield is not None and blob_stats_since_yield >= 64:
                            on_yield()
                            blob_stats_since_yield = 0
                        if self._stop.is_set():
                            return corrupt
                        exists = self._blob_path(sha_str).is_file()
                        blob_exists_cache[sha_str] = exists
                    if not exists:
                        missing_blob = True
                        break
                if missing_blob:
                    corrupt.add(entry_id)
        return corrupt

    def _foreign_entry_ids(
        self,
        rows: list[sqlite3.Row],
        identity: ServerIdentity | None = None,
    ) -> set[str]:
        """Ids of the rows this server can never restore (empty without an identity)."""
        if identity is None:
            identity = self._current_server_identity()
        if identity is None:
            return set()
        verdicts: dict[tuple[Any, Any, Any], bool] = {}
        foreign: set[str] = set()
        for row in rows:
            # A store holds few distinct identities; parse each one once.
            key = (row["model_path"], row["draft_head_identity"], row["policy_fingerprint"])
            verdict = verdicts.get(key)
            if verdict is None:
                verdict = identity.is_foreign(
                    model_path=key[0],
                    draft_head_identity=key[1],
                    policy_fingerprint=key[2],
                )
                verdicts[key] = verdict
            if verdict:
                foreign.add(str(row["entry_id"]))
        return foreign

    def _dead_model_path_entry_ids(
        self,
        rows: list[sqlite3.Row],
        *,
        foreign_ids: set[str],
        identity: ServerIdentity | None = None,
        on_yield: Callable[[], None] | None = None,
    ) -> set[str]:
        """Ids of foreign rows whose recorded filesystem model_path no longer exists.

        Stats each distinct foreign model_path at most once (never touching
        blobs). Only filesystem-anchored paths (absolute or ``~``-prefixed) are
        statted so relative logical names are not misclassified, and the active
        server's own model_path is never considered dead.
        """
        if not foreign_ids:
            return set()
        own_model = identity.model_path if identity is not None else None
        path_dead: dict[str, bool] = {}
        dead: set[str] = set()
        for row in rows:
            entry_id = str(row["entry_id"])
            if entry_id not in foreign_ids:
                continue
            raw_mp = str(row["model_path"] or "").strip()
            if not raw_mp or (own_model and raw_mp == own_model):
                continue
            is_dead = path_dead.get(raw_mp)
            if is_dead is None:
                if on_yield is not None:
                    on_yield()
                if self._stop.is_set():
                    return dead
                if raw_mp.startswith("~") or os.path.isabs(raw_mp):
                    try:
                        is_dead = not Path(raw_mp).expanduser().exists()
                    except OSError:
                        is_dead = False
                else:
                    is_dead = False
                path_dead[raw_mp] = is_dead
            if is_dead:
                dead.add(entry_id)
        return dead

    def _expire_foreign_entries(
        self,
        *,
        on_yield: Callable[[], None] | None = None,
    ) -> dict[str, Any] | None:
        """Remove foreign entries unused for the configured age; None if off.

        Goes through the eviction path (row retired under _base_lock, then
        a blob is deleted only when no manifest row or write in flight still
        names it), so a blob a foreign entry shares with a live one stays.
        Recency is re-read under the lock: a server sharing this directory
        that still uses an entry keeps it.
        """
        if not self.enabled or self._foreign_max_age_s <= 0:
            return None
        identity = self._current_server_identity()
        if identity is None:
            return None
        self._last_foreign_expiry_monotonic = time.monotonic()
        yield_work = on_yield or self._pause_for_foreground
        started = time.monotonic()
        cutoff = time.time() - self._foreign_max_age_s
        with self._connect() as conn:
            rows = list(
                conn.execute(
                    "SELECT entry_id, entry_dir, physical_nbytes, nbytes, last_access_s, "
                    "model_path, draft_head_identity, policy_fingerprint "
                    "FROM entries WHERE last_access_s < ? ORDER BY last_access_s ASC",
                    (cutoff,),
                ).fetchall()
            )
        foreign_ids = self._foreign_entry_ids(rows, identity)
        removed = 0
        removed_bytes = 0
        garbage: set[str] = set()
        try:
            for row in rows:
                entry_id = str(row["entry_id"])
                if entry_id not in foreign_ids:
                    continue
                yield_work()
                if self._stop.is_set():
                    break
                with self._base_lock:
                    if str(row["entry_dir"]) in self._inflight_entry_dirs:
                        continue
                    with self._connect() as conn:
                        current = conn.execute(
                            "SELECT last_access_s, session_id FROM entries WHERE entry_id = ?",
                            (entry_id,),
                        ).fetchone()
                    if current is None or float(current[0]) >= cutoff:
                        continue
                    if current[1] in self._read_along_holds.values():
                        continue
                    garbage.update(self._retire_entry_row(row))
                row_bytes = int(row["physical_nbytes"] or row["nbytes"] or 0)
                removed += 1
                removed_bytes += row_bytes
            self._delete_unreferenced_blobs(garbage, on_yield=yield_work)
            garbage.clear()
        finally:
            if garbage:
                # Stopped mid-pass: the reconcile reclaims what is left.
                self._start_orphan_cleanup()
        result = {
            "at_s": time.time(),
            "entries": removed,
            "bytes": removed_bytes,
            "max_age_days": round(self._foreign_max_age_s / 86400.0, 3),
            "elapsed_s": round(time.monotonic() - started, 3),
        }
        with self._stats_lock:
            self._stats["foreign_entries_expired"] = (
                int(self._stats.get("foreign_entries_expired", 0) or 0) + removed
            )
            self._stats["foreign_bytes_expired"] = (
                int(self._stats.get("foreign_bytes_expired", 0) or 0) + removed_bytes
            )
            self._stats["last_foreign_expiry"] = dict(result)
        if removed:
            logger.info(
                "SessionBank SSD removed %d entries this server cannot restore, "
                "unused for over %g days (%.2f GB booked) in %.1f s",
                removed,
                self._foreign_max_age_s / 86400.0,
                removed_bytes / 1e9,
                float(result["elapsed_s"]),
            )
        return result

    def _maybe_expire_foreign_entries(self) -> None:
        """The periodic pass: on the writer thread, at most once per interval."""
        last = self._last_foreign_expiry_monotonic
        if last is not None and time.monotonic() - last < FOREIGN_EXPIRY_INTERVAL_S:
            return
        try:
            self._expire_foreign_entries()
        except (OSError, sqlite3.Error) as exc:
            logger.warning(
                "SessionBank SSD foreign-entry removal failed: %s: %s",
                type(exc).__name__,
                exc,
            )

    def _foreign_census(self) -> dict[str, int] | None:
        """Foreign entries and their booked bytes now; None without an identity.

        Exact while the store generation and the identity are unchanged, so
        /health polls reuse it; MANIFEST_STATS_TTL_S bounds staleness
        against other processes sharing the directory.
        """
        identity = self._current_server_identity()
        if identity is None:
            return None
        now = time.monotonic()
        generation = self._generation_now()
        with self._foreign_census_lock:
            cached = self._foreign_census_cache
            if (
                cached is not None
                and cached["generation"] == generation
                and cached["identity"] == identity
                and now - float(cached["at"]) < MANIFEST_STATS_TTL_S
            ):
                return dict(cached["census"])
        with self._connect() as conn:
            groups = list(
                conn.execute(
                    "SELECT model_path, draft_head_identity, policy_fingerprint, "
                    "COUNT(*) AS entries, "
                    "COALESCE(SUM(CASE WHEN physical_nbytes > 0 "
                    "THEN physical_nbytes ELSE nbytes END), 0) AS bytes "
                    "FROM entries GROUP BY model_path, draft_head_identity, "
                    "policy_fingerprint"
                ).fetchall()
            )
        census = {"foreign_entries": 0, "foreign_bytes": 0}
        for group in groups:
            if identity.is_foreign(
                model_path=group["model_path"],
                draft_head_identity=group["draft_head_identity"],
                policy_fingerprint=group["policy_fingerprint"],
            ):
                census["foreign_entries"] += int(group["entries"])
                census["foreign_bytes"] += int(group["bytes"])
        with self._foreign_census_lock:
            self._foreign_census_cache = {
                "generation": generation,
                "identity": identity,
                "at": now,
                "census": dict(census),
            }
        return census

    def _record_write_skip(self, reason: str, message: str, prefix_len: int) -> None:
        with self._stats_lock:
            self._stats["last_write_skip"] = {
                "reason": str(reason),
                "message": str(message),
                "prefix_len": int(prefix_len),
                "at_s": time.time(),
            }

    def _record_write_failure(
        self, entry_id: str, prefix_len: int, exc: BaseException
    ) -> None:
        self._inc("write_failures")
        self._record_write_skip(
            "write_failed",
            f"Not saved to the SSD cache: the disk refused the write "
            f"({type(exc).__name__}: {exc}). The copy saved before it was kept.",
            prefix_len,
        )
        logger.warning(
            "SessionBank SSD write failed entry_id=%s: %s: %s",
            entry_id,
            type(exc).__name__,
            exc,
        )

    def _current_bytes_for_cap(self, required_bytes: int = 0) -> int:
        """Bytes the cap gate prices: the whole managed directory.

        The manifest SUM is exact for every tracked entry and costs one SQLite
        query. Everything else on disk (orphans, blobs that outlived the entry
        whose physical bytes they were booked under, crash leftovers) comes
        from the last reconciliation snapshot as a delta over the manifest
        bytes that snapshot saw; the delta survives evictions unchanged, so a
        snapshot of any age is a sound estimate here. The gate never walks the
        store (41.7 s per write on an 816k-file bank, the pathology the
        snapshot exists to avoid): reclaimable orphans are taken by
        :meth:`_reclaim_orphans_if_over_cap` before the gate runs, and the
        bytes a pass still running will free are not charged to this write.
        """
        manifest_bytes = self._current_bytes()
        untracked_bytes = self._untracked_bytes_estimate()
        if untracked_bytes > 0 and self._orphan_cleanup_is_running():
            untracked_bytes = max(0, untracked_bytes - self._reclaimable_bytes_estimate())
        return manifest_bytes + untracked_bytes

    def _untracked_bytes_estimate(self) -> int:
        """Managed bytes the manifest does not account for (orphans included)."""
        with self._disk_usage_lock:
            cached = self._disk_usage_cache
            if cached is None:
                return 0
            managed_file_bytes = int(cached.get("managed_file_bytes", 0) or 0)
            database_file_bytes = int(cached.get("database_file_bytes", 0) or 0)
            manifest_at_scan = int(cached.get("manifest_physical_bytes_at_scan", 0) or 0)
        return max(0, managed_file_bytes - database_file_bytes - manifest_at_scan)

    def _reclaimable_bytes_estimate(self) -> int:
        """Bytes the last walk classified as garbage a cleanup would delete."""
        with self._disk_usage_lock:
            cached = self._disk_usage_cache
            if cached is None:
                return 0
            return int(cached.get("orphan_file_bytes", 0) or 0)

    def _reclaim_orphans_if_over_cap(self, required_bytes: int, *, inline: bool) -> None:
        """Reclaim garbage before a write is priced against the cap (#493).

        ``inline`` runs the pass on the calling thread (the writer thread:
        the walk yields to foreground traffic and only delays durability);
        ``inline=False`` schedules it in the background (the owner thread
        must never walk). The cap here is the effective write budget, so a
        filling disk reclaims earlier than the configured cap alone would.
        """
        if not self.enabled:
            return
        reclaimable = self._reclaimable_bytes_estimate()
        if reclaimable <= 0 or self._orphan_cleanup_is_running():
            return
        budget = self._disk_budget()
        cap = 0 if budget.state == DISK_FULL else budget.cap_bytes
        current = self._current_bytes() + self._untracked_bytes_estimate()
        if current + max(0, int(required_bytes)) <= cap:
            return
        if not inline:
            self._start_orphan_cleanup()
            return
        result = self._run_orphan_cleanup()
        if result is not None:
            logger.info(
                "SessionBank SSD store over its cap: reclaimed %d orphan files "
                "(%.2f GB) in %.1f s before admitting a write",
                int(result["files_deleted"]),
                float(result["disk_bytes_deleted"]) / 1e9,
                float(result["elapsed_s"]),
            )

    def _delete_entry_row(self, row: sqlite3.Row) -> None:
        with self._base_lock:
            blob_hashes = self._retire_entry_row(row)
        self._delete_unreferenced_blobs(blob_hashes)

    def _retire_entry_row(self, row: sqlite3.Row) -> set[str]:
        """Remove the small entry record under _base_lock, retaining blobs.

        The manifest row goes first. A row must never name a directory that
        is gone (a restore would find the row and fail on the missing
        payload), while a directory no row names is garbage the reconcile
        already removes; a process killed between the two leaves only that.
        """
        entry_id = str(row["entry_id"])
        entry_dir = self.base_dir / str(row["entry_dir"])
        blob_hashes = self._entry_blob_hashes(entry_dir)
        with self._connect() as conn:
            # The row is the chat as token ids: SQLite would leave it readable
            # in the pages it frees.
            conn.execute("PRAGMA secure_delete = ON")
            conn.execute("DELETE FROM entries WHERE entry_id = ?", (entry_id,))
        self._forget_row_tokens(entry_id)
        try:
            if entry_dir.exists():
                shutil.rmtree(entry_dir)
        finally:
            self._invalidate_disk_usage_cache()
        return blob_hashes

    def _archive_entry_row(self, row: sqlite3.Row) -> None:
        entry_id = str(row["entry_id"])
        entry_dir = self.base_dir / str(row["entry_dir"])
        if entry_dir.exists():
            self._archive_orphan_entry_dir(entry_dir, entry_id)
        with self._connect() as conn:
            conn.execute("DELETE FROM entries WHERE entry_id = ?", (entry_id,))
        self._forget_row_tokens(entry_id)
        self._invalidate_disk_usage_cache()

    def _entry_in_manifest(self, entry_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM entries WHERE entry_id = ?",
                (entry_id,),
            ).fetchone()
        return row is not None

    def _archive_orphan_entry_dir(self, entry_dir: Path, entry_id: str) -> None:
        archive_parent = self.base_dir / "evicted_entries" / entry_id[:2]
        archive_parent.mkdir(parents=True, exist_ok=True)
        target = archive_parent / f"{int(time.time())}-{entry_id}"
        suffix = 0
        candidate = target
        while candidate.exists():
            suffix += 1
            candidate = archive_parent / f"{int(time.time())}-{entry_id}-{suffix}"
        entry_dir.rename(candidate)
        self._invalidate_disk_usage_cache()

    def _entry_blob_hashes(self, entry_dir: Path) -> set[str]:
        return _entry_blob_hashes_of(entry_dir)

    def _manifest_blob_hashes(self) -> set[str]:
        return _manifest_blob_hashes_of(self.base_dir)

    def _delete_unreferenced_blobs(
        self,
        candidate_hashes: set[str],
        *,
        on_yield: Callable[[], None] | None = None,
    ) -> None:
        if not candidate_hashes:
            return
        yield_work = on_yield or self._pause_for_foreground
        candidates = sorted(candidate_hashes)
        generation = -1
        still_referenced: set[str] = set()
        index = 0
        while index < len(candidates):
            yield_work()
            if self._stop.is_set():
                return
            observed = self._generation_now()
            if generation != observed:
                # Scan without the store lock, yielding between payloads.
                # Validate its generation under the lock before deleting.
                still_referenced = _manifest_blob_hashes_of(
                    self.base_dir, on_yield=yield_work
                )
                generation = observed
            with self._base_lock:
                if generation != self._generation_now():
                    continue
                for digest in candidates[index : index + 16]:
                    if digest in still_referenced or digest in self._inflight_blob_hashes:
                        continue
                    path = self._blob_path(digest)
                    try:
                        path.unlink(missing_ok=True)
                    except OSError as exc:
                        logger.warning(
                            "SessionBank SSD blob cleanup failed digest=%s: %s: %s",
                            digest[:12], type(exc).__name__, exc,
                        )
                        continue
                    self._prune_empty_parents(path.parent, stop_at=self.base_dir / "blobs")
                index += 16
        self._invalidate_disk_usage_cache()

    def _orphan_cleanup_is_running(self) -> bool:
        with self._disk_usage_lock:
            return bool(self._orphan_cleanup_running)

    def _claim_orphan_cleanup(self) -> bool:
        """Take the single cleanup slot; False when a pass already runs.

        The slot also holds the disk-usage scan slot while it can: the pass
        installs the snapshot it produces, so no measurement walk needs to
        start beside it (one already running keeps its own flag).
        """
        with self._disk_usage_lock:
            if self._orphan_cleanup_running:
                return False
            self._orphan_cleanup_running = True
            self._cleanup_holds_scan_slot = not self._disk_usage_scan_running
            self._disk_usage_scan_running = True
            return True

    def _release_orphan_cleanup(self) -> None:
        with self._disk_usage_lock:
            self._orphan_cleanup_running = False
            if self._cleanup_holds_scan_slot:
                self._disk_usage_scan_running = False
            self._cleanup_holds_scan_slot = False

    def _start_orphan_cleanup(self, *, at_start: bool = False) -> None:
        if not self._claim_orphan_cleanup():
            return
        threading.Thread(
            target=self._orphan_cleanup_worker,
            kwargs={"at_start": at_start},
            name="mtplx-sessionbank-orphan-cleanup",
            daemon=True,
        ).start()

    def _run_orphan_cleanup(self) -> dict[str, int | float] | None:
        """One reconciliation pass on the calling thread, or None if one runs."""
        if not self._claim_orphan_cleanup():
            return None
        try:
            result = self._cleanup_untracked_cache_once()
            self._record_orphan_cleanup_result(result)
            return result
        finally:
            self._release_orphan_cleanup()

    def _orphan_cleanup_worker(self, *, at_start: bool = False) -> None:
        try:
            expiry: dict[str, Any] | None = None
            if at_start:
                # Before the walk: the blobs of removed entries are then
                # reclaimed here, and the walk no longer visits them.
                try:
                    expiry = self._expire_foreign_entries()
                except (OSError, sqlite3.Error) as exc:
                    logger.warning(
                        "SessionBank SSD foreign-entry removal at start failed: %s: %s",
                        type(exc).__name__,
                        exc,
                    )
            result = self._cleanup_untracked_cache_once()
            self._record_orphan_cleanup_result(result)
            if at_start:
                self._log_startup_reconcile(result, foreign_expiry=expiry)
        except Exception as exc:  # pragma: no cover - defensive background task
            logger.warning(
                "SessionBank SSD orphan cleanup failed: %s: %s",
                type(exc).__name__,
                exc,
            )
        finally:
            self._release_orphan_cleanup()

    def _log_startup_reconcile(
        self,
        result: dict[str, int | float],
        *,
        foreign_expiry: dict[str, Any] | None = None,
    ) -> None:
        with self._disk_usage_lock:
            cached = dict(self._disk_usage_cache or {})
        summary: dict[str, Any] = {
            "dir": str(self.base_dir),
            "files_deleted": int(result["files_deleted"]),
            "dirs_deleted": int(result["dirs_deleted"]),
            "disk_bytes_deleted": int(result["disk_bytes_deleted"]),
            "elapsed_s": round(float(result["elapsed_s"]), 3),
            "entries": int(cached.get("manifest_entries_at_scan", 0) or 0),
            "disk_bytes": int(cached.get("managed_disk_bytes", 0) or 0),
            "max_bytes": int(self.max_bytes),
            "interrupted": bool(cached.get("disk_usage_stale", False)) and self._stop.is_set(),
            # Foreign entries removed before the walk (0 when the removal is
            # off or the server identity is not known).
            "foreign_entries_expired": int((foreign_expiry or {}).get("entries", 0)),
            "foreign_bytes_expired": int((foreign_expiry or {}).get("bytes", 0)),
            "foreign_max_age_days": round(self._foreign_max_age_s / 86400.0, 3),
        }
        if summary["files_deleted"] or summary["dirs_deleted"]:
            logger.info(
                "SessionBank SSD store reconciled at start: reclaimed %d orphan "
                "files (%.2f GB) in %.1f s; %d entries, %.2f GB on disk, cap %.2f GB",
                summary["files_deleted"],
                summary["disk_bytes_deleted"] / 1e9,
                summary["elapsed_s"],
                summary["entries"],
                summary["disk_bytes"] / 1e9,
                summary["max_bytes"] / 1e9,
            )
        else:
            logger.info(
                "SessionBank SSD store reconciled at start: nothing to reclaim "
                "(%d entries, %.2f GB on disk, %.1f s)",
                summary["entries"],
                summary["disk_bytes"] / 1e9,
                summary["elapsed_s"],
            )
        with self._stats_lock:
            self._stats["startup_reconcile"] = dict(summary)
        listener = self.reconcile_listener
        if listener is not None:
            try:
                listener(summary)
            except Exception as exc:  # pragma: no cover - listener is observability
                logger.warning(
                    "SessionBank SSD reconcile listener failed: %s: %s",
                    type(exc).__name__,
                    exc,
                )

    def _record_orphan_cleanup_result(self, result: dict[str, int | float]) -> None:
        with self._stats_lock:
            self._stats["orphan_cleanup_runs"] = int(
                self._stats.get("orphan_cleanup_runs", 0) or 0
            ) + 1
            self._stats["orphan_cleanup_files_deleted"] = int(
                self._stats.get("orphan_cleanup_files_deleted", 0) or 0
            ) + int(result["files_deleted"])
            self._stats["orphan_cleanup_dirs_deleted"] = int(
                self._stats.get("orphan_cleanup_dirs_deleted", 0) or 0
            ) + int(result["dirs_deleted"])
            self._stats["orphan_cleanup_disk_bytes_deleted"] = int(
                self._stats.get("orphan_cleanup_disk_bytes_deleted", 0) or 0
            ) + int(result["disk_bytes_deleted"])
            self._stats["orphan_cleanup_last_s"] = float(result["elapsed_s"])

    def _cleanup_untracked_cache_once(self) -> dict[str, int | float]:
        """One delete-mode reconciliation pass; installs the census it took.

        The walk is :func:`reconcile_store` with this tier's coordination:
        deletions per directory batch under ``_base_lock``, writes in flight
        protected, the manifest re-read whenever the store generation moved,
        foreground yields at the blob-write cadence, early stop on close().
        The pass's own deletions do not bump the store generation (nothing
        the manifest names changed), so its post-pass totals install as the
        exact snapshot unless a concurrent commit tore the walk.
        """
        usage = self._walk_and_install(
            lambda: self._usage_from_report(self._reconcile_walk(dry_run=False))
        )
        return {
            "files_deleted": int(usage.get("files_deleted", 0) or 0),
            "dirs_deleted": int(usage.get("dirs_deleted", 0) or 0),
            "disk_bytes_deleted": int(usage.get("disk_bytes_deleted", 0) or 0),
            "elapsed_s": float(usage.get("elapsed_s", 0.0) or 0.0),
        }

    def _reconcile_walk(self, *, dry_run: bool) -> ReconcileReport:
        return reconcile_store(
            self.base_dir,
            dry_run=dry_run,
            lock=None if dry_run else self._base_lock,
            protected=self._inflight_snapshot,
            manifest_generation=self._generation_now,
            on_yield=self._pause_for_foreground,
            should_stop=self._stop.is_set,
            yield_every=DISK_USAGE_SCAN_YIELD_EVERY_FILES,
        )

    def _inflight_snapshot(self) -> tuple[set[str], set[str]]:
        # Called under _base_lock by the reconciliation pass.
        return set(self._inflight_entry_dirs), set(self._inflight_blob_hashes)

    def _generation_now(self) -> int:
        with self._disk_usage_lock:
            return int(self._store_generation)

    def _manifest_entry_dirs(self) -> set[str]:
        return _manifest_entry_dirs_of(self.base_dir)

    @staticmethod
    def _prune_empty_parents(path: Path, *, stop_at: Path) -> None:
        _prune_empty_parents_of(path, stop_at=stop_at)

    def _restore_row(
        self,
        row: sqlite3.Row,
        lookup_tokens: tuple[int, ...],
        *,
        started_s: float,
        require_exact_prefix: bool = True,
        include_gdn_boundaries: bool = False,
        prefix_restore_tokens: int | None = None,
        exact_restore_tokens: int | None = None,
        min_restore_point: int = 0,
        defer_hit_accounting: bool = False,
        require_committed_mtp: bool = False,
        require_suffix_token: bool = False,
        expected_schema_version: int | None = None,
        execution_profile_digest: str | None = None,
        kv_layout: str | None = None,
        compute_mode: str | None = None,
        strict_v3: bool = False,
        preloaded_payload: dict[str, Any] | None = None,
        forbid_complete_full: bool = False,
        decode_stream: Any = None,
    ) -> ColdRestoreRecord | None:
        metadata = dict(row)
        metadata.pop("_payload_path", None)
        token_ids = self._row_token_ids(row)
        if require_exact_prefix and not _starts_with(lookup_tokens, token_ids):
            return None
        if int(metadata["format_version"]) != COLD_TIER_FORMAT_VERSION:
            self._set_last_miss("ssd_format_mismatch")
            return None
        mtp_snapshot_epoch = metadata.get("mtp_snapshot_epoch")
        if mtp_snapshot_epoch is not None and int(mtp_snapshot_epoch) != int(metadata["snapshot_epoch"]):
            self._set_last_miss("ssd_mtp_epoch_mismatch")
            return None
        entry_dir = self.base_dir / str(metadata["entry_dir"])
        if preloaded_payload is not None:
            payload = preloaded_payload
        else:
            payload_path = entry_dir / "payload.json"
            if not payload_path.exists():
                self._inc("corrupt_entries")
                self._set_last_miss("ssd_payload_missing")
                return None
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
        if (
            expected_schema_version is not None
            or execution_profile_digest is not None
            or kv_layout is not None
            or compute_mode is not None
        ):
            from mtplx.session_bank import bank_header_mismatch_reason

            payload_meta = (
                payload.get("metadata")
                if isinstance(payload.get("metadata"), dict)
                else None
            )
            header_miss = bank_header_mismatch_reason(
                payload_meta.get("policy_fingerprint")
                if (payload_meta and "policy_fingerprint" in payload_meta)
                else metadata.get("policy_fingerprint"),
                metadata=payload_meta,
                expected_schema_version=expected_schema_version,
                execution_profile_digest=execution_profile_digest,
                kv_layout=kv_layout,
                compute_mode=compute_mode,
                strict_v3=strict_v3,
            )
            if header_miss is not None:
                self._set_last_miss(header_miss)
                return None
        tensor_blobs = dict(payload.get("tensor_blobs") or {})

        def tensor_path(name: str) -> Path:
            blob = tensor_blobs.get(name)
            if blob:
                return self._blob_path(str(blob["sha256"]))
            return entry_dir / "tensors" / f"{name}.bin"

        has_compressed = any(
            isinstance(blob, dict) and blob.get("encoding") == "zlib"
            for blob in tensor_blobs.values()
        )

        def read_tensor(name: str) -> bytes:
            self._beat_owner()
            path = tensor_path(name)
            if not path.exists():
                raise FileNotFoundError(str(path))
            raw = path.read_bytes()
            blob = tensor_blobs.get(name)
            if isinstance(blob, dict) and blob.get("encoding") == "zlib":
                return zlib.decompress(raw)
            return raw

        def read_into(items: Any) -> None:
            # One tensor's blobs per call: the owner thread waits on the read
            # pool here, so it beats first, as the serial read does per blob,
            # and again while the pool reads.
            self._beat_owner()
            read_into_many(
                ((tensor_path(name), view) for name, view in items),
                waiting=self._beat_owner,
            )

        staging = StagingBuffer()
        if not has_compressed:
            # The codec reads through these when present: a tensor's blobs land
            # in one buffer from parallel reads instead of one read_bytes each.
            read_tensor.read_into = read_into  # type: ignore[attr-defined]
            read_tensor.allocate = staging.allocate  # type: ignore[attr-defined]
        try:
            return self._decode_restore_row(
                metadata,
                token_ids,
                payload,
                read_tensor,
                started_s=started_s,
                require_exact_prefix=require_exact_prefix,
                include_gdn_boundaries=include_gdn_boundaries,
                prefix_restore_tokens=prefix_restore_tokens,
                exact_restore_tokens=exact_restore_tokens,
                min_restore_point=min_restore_point,
                lookup_tokens=lookup_tokens,
                defer_hit_accounting=defer_hit_accounting,
                require_committed_mtp=require_committed_mtp,
                require_suffix_token=require_suffix_token,
                forbid_complete_full=forbid_complete_full,
                decode_stream=decode_stream,
            )
        finally:
            staging.release()

    def _decode_restore_row(
        self,
        metadata: dict[str, Any],
        token_ids: tuple[int, ...],
        payload: dict[str, Any],
        read_tensor: Callable[[str], bytes],
        *,
        started_s: float,
        require_exact_prefix: bool,
        include_gdn_boundaries: bool,
        prefix_restore_tokens: int | None,
        exact_restore_tokens: int | None = None,
        min_restore_point: int,
        lookup_tokens: tuple[int, ...] = (),
        defer_hit_accounting: bool = False,
        require_committed_mtp: bool = False,
        require_suffix_token: bool = False,
        forbid_complete_full: bool = False,
        decode_stream: Any = None,
    ) -> ColdRestoreRecord | None:
        payload_spec = payload["payload_spec"]
        if require_committed_mtp and payload_spec.get("mtp_history_snapshot") is None:
            self._set_last_miss("ssd_missing_mtp_history")
            return None
        partial_restore = (
            prefix_restore_tokens is not None
            and not require_exact_prefix
            and int(prefix_restore_tokens) > 0
        )
        exact_point_taken: int | None = None
        capped_prefix_taken: int | None = None
        complete_full_restore = False
        if partial_restore:
            from mtplx.vision.splice import image_safe_restore_len, inside_image

            requested_prefix = int(prefix_restore_tokens)
            has_recurrent = bool(payload_spec.get("has_recurrent", False))
            # A complete stored SSD prefix strictly shorter than the incoming
            # prompt (e.g. 314.9K / 229K entry extending into a longer prompt)
            # carries its own final recurrent & KV state at len(token_ids).
            # Keep equal-length retries (len(token_ids) == len(lookup_tokens))
            # off this shortcut: eligible exact retries run on the exact path,
            # while near-prefix callers need a suffix and must restore an
            # interior checkpoint strictly below len(lookup_tokens).
            max_requested = max(requested_prefix, int(exact_restore_tokens or 0))
            is_complete_prefix = (
                not forbid_complete_full
                and bool(lookup_tokens)
                and len(token_ids) > 0
                and len(token_ids) < len(lookup_tokens)
                and max_requested >= len(token_ids)
                and _starts_with(lookup_tokens, token_ids)
                and not inside_image(lookup_tokens, len(token_ids))
            )
            if is_complete_prefix:
                if len(token_ids) < int(min_restore_point):
                    self._inc("prefix_restores_below_caller_floor")
                    self._set_last_miss("ssd_prefix_boundary_below_floor")
                    return None
                if require_committed_mtp:
                    hidden_spec = payload_spec.get("hidden")
                    if not isinstance(hidden_spec, dict) or hidden_spec.get("kind") in (
                        None,
                        "none",
                    ):
                        self._set_last_miss("ssd_missing_mtp_generation_state")
                        return None
                complete_full_restore = True
                decoded = decode_payload(
                    payload_spec,
                    read_tensor,
                    include_gdn_boundaries=include_gdn_boundaries,
                    stream=decode_stream,
                )
            else:
                if (
                    bool(lookup_tokens)
                    and requested_prefix >= len(lookup_tokens)
                    and (
                        has_recurrent
                        or require_suffix_token
                        or len(token_ids) == len(lookup_tokens)
                    )
                ):
                    requested_prefix = image_safe_restore_len(
                        lookup_tokens,
                        len(lookup_tokens) - 1,
                        reforwards_last_token=not has_recurrent,
                    )
                    if requested_prefix < 2 or requested_prefix < int(min_restore_point):
                        self._inc("prefix_restores_below_caller_floor")
                        self._set_last_miss("ssd_prefix_boundary_below_floor")
                        return None
                    capped_prefix_taken = requested_prefix
                eff_exact_restore = exact_restore_tokens
                if (
                    eff_exact_restore is not None
                    and bool(lookup_tokens)
                    and int(eff_exact_restore) >= len(lookup_tokens)
                    and (
                        has_recurrent
                        or require_suffix_token
                        or len(token_ids) == len(lookup_tokens)
                    )
                ):
                    capped_exact = image_safe_restore_len(
                        lookup_tokens,
                        len(lookup_tokens) - 1,
                        reforwards_last_token=False,
                    )
                    eff_exact_restore = capped_exact if capped_exact > requested_prefix else None
                if not has_recurrent:
                    requested_prefix = image_safe_restore_len(
                        token_ids, requested_prefix, reforwards_last_token=True
                    )
                    if requested_prefix < 2 or requested_prefix < int(min_restore_point):
                        self._inc("prefix_restores_below_caller_floor")
                        self._set_last_miss("ssd_prefix_boundary_below_floor")
                        return None
                boundary_prefix = _payload_boundary_at_or_below(
                    payload_spec,
                    requested_prefix,
                    token_ids=token_ids,
                    require_hidden=require_committed_mtp,
                )
                if (
                    has_recurrent
                    and eff_exact_restore is not None
                    and int(eff_exact_restore) > requested_prefix
                ):
                    # The lookup's token-exact point, taken only when this row
                    # holds a newer valid recurrent checkpoint (outside image
                    # spans) at or below it than at or below the block edge;
                    # otherwise the edge stands and the restore is unchanged.
                    exact_boundary = _payload_boundary_at_or_below(
                        payload_spec,
                        int(eff_exact_restore),
                        token_ids=token_ids,
                        require_hidden=require_committed_mtp,
                    )
                    if exact_boundary is not None and (
                        boundary_prefix is None or exact_boundary > boundary_prefix
                    ):
                        requested_prefix = int(eff_exact_restore)
                        boundary_prefix = exact_boundary
                        exact_point_taken = requested_prefix
                if has_recurrent and boundary_prefix is None:
                    from mtplx.session_bank import _boundary_true_restore_enabled

                    if _boundary_true_restore_enabled():
                        self._inc("prefix_restores_without_boundary")
                        self._set_last_miss("ssd_prefix_no_recurrent_boundary")
                        return None
                if (
                    has_recurrent
                    and boundary_prefix is not None
                    and boundary_prefix < int(min_restore_point)
                ):
                    self._inc("prefix_restores_below_caller_floor")
                    self._set_last_miss("ssd_prefix_boundary_below_floor")
                    return None
                # Cache types whose metadata couples rolling state to their
                # tensors must use the exact decoder plus trim; so does a hybrid
                # entry without a boundary when boundary-true restores are off.
                if (
                    (has_recurrent and boundary_prefix is None)
                    or not payload_supports_prefix_decode(payload_spec)
                ):
                    if forbid_complete_full:
                        self._set_last_miss("ssd_rejected_exact_no_interior_boundary")
                        return None
                    decoded = decode_payload(
                        payload_spec,
                        read_tensor,
                        include_gdn_boundaries=include_gdn_boundaries,
                        stream=decode_stream,
                    )
                else:
                    restore_point = (
                        int(boundary_prefix)
                        if boundary_prefix is not None
                        else requested_prefix
                    )
                    # Non-boundary restores re-forward token N-1 for fresh
                    # logits; boundary restores resume directly at N.
                    cache_prefix_len = (
                        restore_point
                        if boundary_prefix is not None
                        else restore_point - 1
                    )
                    mtp_history_prefix_len = None
                    mtp_spec = payload_spec.get("mtp_history_snapshot")
                    if (
                        mtp_spec is not None
                        and str(metadata.get("mtp_history_policy") or "").lower()
                        == "committed"
                        and snapshot_supports_prefix_decode(mtp_spec)
                    ):
                        mtp_history_prefix_len = max(0, restore_point - 1)
                    decoded = decode_payload_prefix(
                        payload_spec,
                        read_tensor,
                        cache_prefix_len=max(0, cache_prefix_len),
                        mtp_history_prefix_len=mtp_history_prefix_len,
                        boundary_prefix_len=boundary_prefix,
                        stream=decode_stream,
                    )
        else:
            # Exact-prefix restores never rewind below the stored boundary, so
            # the interior snapshots are decoded lazily as before.
            decoded = decode_payload(
                payload_spec,
                read_tensor,
                include_gdn_boundaries=include_gdn_boundaries,
                stream=decode_stream,
            )
        restore_s = time.perf_counter() - started_s
        if not defer_hit_accounting:
            self.record_accepted_restore(
                str(metadata["entry_id"]),
                exact_point_taken=exact_point_taken is not None,
            )
        logger.info(
            "SessionBank SSD restored entry_id=%s prefix_len=%d restore_s=%.4f",
            metadata["entry_id"],
            len(token_ids),
            restore_s,
        )
        metadata["capabilities"] = json.loads(str(metadata.get("capabilities_json") or "[]"))
        if "block_hashes_json" in metadata:
            metadata["block_hashes"] = json.loads(str(metadata.get("block_hashes_json") or "[]"))
        else:
            payload_meta_bh = (
                (payload.get("metadata") or {}).get("block_hashes")
                if isinstance(payload.get("metadata"), dict)
                else None
            )
            if isinstance(payload_meta_bh, list):
                metadata["block_hashes"] = list(payload_meta_bh)
            else:
                with self._connect() as conn:
                    bh_row = conn.execute(
                        "SELECT block_hashes_json FROM entries WHERE entry_id = ?",
                        (str(metadata["entry_id"]),),
                    ).fetchone()
                metadata["block_hashes"] = (
                    json.loads(str(bh_row[0] or "[]")) if bh_row is not None else []
                )
        boundary_loader = (
            None
            if include_gdn_boundaries or (partial_restore and not complete_full_restore)
            else (
                lambda should_abort=None: decode_gdn_boundaries(
                    payload_spec, read_tensor, should_abort=should_abort
                )
            )
        )
        return ColdRestoreRecord(
            entry_id=str(metadata["entry_id"]),
            # The memo holds a compact array; a restored record carries the
            # tuple its callers have always received.
            token_ids=tuple(token_ids),
            cache_snapshot=decoded.cache_snapshot,
            logits=decoded.logits,
            hidden=decoded.hidden,
            mtp_history_snapshot=decoded.mtp_history_snapshot,
            metadata=metadata,
            nbytes=int(metadata["nbytes"]),
            restore_s=restore_s,
            gdn_boundaries=tuple(decoded.gdn_boundaries or ()),
            has_recurrent=bool(decoded.has_recurrent),
            gdn_boundary_loader=boundary_loader,
            cache_snapshot_prefix_len=decoded.cache_snapshot_prefix_len,
            mtp_history_snapshot_prefix_len=(
                decoded.mtp_history_snapshot_prefix_len
            ),
            prefix_restore_tokens=(
                len(token_ids)
                if complete_full_restore
                else (
                    exact_point_taken
                    if exact_point_taken is not None
                    else capped_prefix_taken
                )
            ),
            pinned_boundary_positions=tuple(
                getattr(decoded, "pinned_boundary_positions", ()) or ()
            ),
            rotatable_pinned_positions=tuple(
                getattr(decoded, "rotatable_pinned_positions", ()) or ()
            ),
            pinned_preamble=bool(getattr(decoded, "pinned_preamble", False)),
            boundary_aux_state=dict(
                getattr(decoded, "boundary_aux_state", None) or {}
            ),
            hit_accounting_deferred=bool(defer_hit_accounting),
            exact_point_taken=exact_point_taken is not None,
        )

    @staticmethod
    def _filter_rows_by_identity(
        rows: list[sqlite3.Row],
        *,
        mtp_history_policy: str | None,
        draft_head_identity: str | None,
        policy_fingerprint: str | None,
        trunk_fingerprint: str | None,
    ) -> list[sqlite3.Row]:
        if trunk_fingerprint is not None:
            matched: list[sqlite3.Row] = []
            for row in rows:
                row_trunk = (
                    row["trunk_fingerprint"]
                    if "trunk_fingerprint" in row.keys() and row["trunk_fingerprint"] is not None
                    else _derive_trunk_fp(row["policy_fingerprint"])
                )
                if row_trunk == trunk_fingerprint:
                    matched.append(row)
            if len(matched) > 1:
                # Preserve longest prefix first; prefer exact MTP/policy matches on ties.
                matched.sort(
                    key=lambda r: (
                        int(r["prefix_len"]),
                        policy_fingerprint is not None and r["policy_fingerprint"] == policy_fingerprint,
                        draft_head_identity is None or r["draft_head_identity"] == draft_head_identity,
                        mtp_history_policy is None or _policy_compatible(r["mtp_history_policy"], mtp_history_policy),
                        float(r["last_access_s"]),
                    ),
                    reverse=True,
                )
            return matched
        target_decode_inv = (
            _decode_invariant_fp(policy_fingerprint)
            if _has_decode_only_fp_keys(policy_fingerprint)
            else None
        )
        compatible: list[sqlite3.Row] = []
        for row in rows:
            if target_decode_inv is not None:
                if (
                    row["policy_fingerprint"] != policy_fingerprint
                    and _decode_invariant_fp(row["policy_fingerprint"]) != target_decode_inv
                ):
                    continue
            if mtp_history_policy is not None and not _policy_compatible(
                row["mtp_history_policy"], mtp_history_policy
            ):
                continue
            compatible.append(row)
        if target_decode_inv is not None and len(compatible) > 1:
            compatible.sort(
                key=lambda r: (
                    int(r["prefix_len"]),
                    r["policy_fingerprint"] == policy_fingerprint,
                    float(r["last_access_s"]),
                ),
                reverse=True,
            )
        return compatible

    def _close_manifest_observer_locked(self) -> None:
        conn = self._manifest_observer_conn
        self._manifest_observer_conn = None
        self._manifest_observer_dev = None
        self._manifest_observer_ino = None
        self._manifest_observer_epoch += 1
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _close_manifest_observer(self, *, clear_cache: bool = True) -> None:
        with self._manifest_observer_lock:
            self._close_manifest_observer_locked()
        if clear_cache:
            with self._manifest_meta_lock:
                self._manifest_meta_sig = None
                self._manifest_meta_by_model = {}

    def _ensure_manifest_observer_locked(
        self, st_dev: int, st_ino: int
    ) -> sqlite3.Connection | None:
        conn = self._manifest_observer_conn
        if (
            conn is not None
            and self._manifest_observer_dev == st_dev
            and self._manifest_observer_ino == st_ino
        ):
            return conn
        self._close_manifest_observer_locked()
        p = str(self._manifest_path)
        new_conn = sqlite3.connect(
            p,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        try:
            new_conn.row_factory = sqlite3.Row
            new_conn.execute("PRAGMA query_only = ON")
            st_after = os.stat(p)
        except (OSError, sqlite3.Error):
            try:
                new_conn.close()
            except Exception:
                pass
            return None
        if int(st_after.st_dev) != st_dev or int(st_after.st_ino) != st_ino:
            try:
                new_conn.close()
            except Exception:
                pass
            return None
        self._manifest_observer_conn = new_conn
        self._manifest_observer_dev = st_dev
        self._manifest_observer_ino = st_ino
        self._manifest_observer_epoch += 1
        return new_conn

    def _manifest_file_signature(self) -> tuple[Any, ...]:
        """Fast (~3 us) lock-safe coherence signature via retained SQLite PRAGMA data_version."""
        p = str(self._manifest_path)
        with self._manifest_observer_lock:
            try:
                st = os.stat(p)
            except OSError:
                if self._manifest_observer_conn is not None:
                    self._close_manifest_observer_locked()
                return (None,)
            st_dev = int(st.st_dev)
            st_ino = int(st.st_ino)
            try:
                conn = self._ensure_manifest_observer_locked(st_dev, st_ino)
                if conn is None:
                    return (None,)
                row = conn.execute("PRAGMA data_version").fetchone()
                if row is None:
                    return (None,)
                data_version = int(row[0])
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if "locked" not in msg and "busy" not in msg:
                    self._close_manifest_observer_locked()
                return (None,)
            except sqlite3.Error:
                self._close_manifest_observer_locked()
                return (None,)
            return (
                int(self._store_generation),
                int(self._manifest_observer_epoch),
                st_dev,
                st_ino,
                data_version,
            )

    def _fetch_manifest_meta_rows(self) -> list[sqlite3.Row]:
        sql = (
            f"SELECT {_CANDIDATE_META_COLUMNS} FROM entries "
            "ORDER BY prefix_len DESC, last_access_s DESC"
        )
        p = str(self._manifest_path)
        with self._manifest_observer_lock:
            try:
                st = os.stat(p)
                conn = self._ensure_manifest_observer_locked(int(st.st_dev), int(st.st_ino))
            except (OSError, sqlite3.Error):
                conn = None
            if conn is not None:
                try:
                    return conn.execute(sql).fetchall()
                except sqlite3.OperationalError as exc:
                    msg = str(exc).lower()
                    if "locked" not in msg and "busy" not in msg:
                        self._close_manifest_observer_locked()
                    raise
                except sqlite3.Error:
                    self._close_manifest_observer_locked()
                    raise
        with closing(self._connect()) as conn:
            return conn.execute(sql).fetchall()

    def _manifest_rows_for_model(
        self, *, model_path: str, mtp_enabled: bool
    ) -> tuple[dict[str, Any], ...]:
        """Return lightweight cached metadata rows for ``(model_path, mtp_enabled)``."""
        key = (str(model_path), 1 if mtp_enabled else 0)
        sig = self._manifest_file_signature()
        with self._manifest_meta_lock:
            if sig != (None,) and self._manifest_meta_sig == sig:
                return self._manifest_meta_by_model.get(key, ())
        from mtplx.session_bank import plain_name

        raw_rows = self._fetch_manifest_meta_rows()
        base_dir_str = str(self.base_dir)
        by_model: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for r in raw_rows:
            d = dict(r)
            d["policy_fingerprint"] = plain_name(d["policy_fingerprint"])
            d["_payload_path"] = os.path.join(
                base_dir_str, str(d["entry_dir"]), "payload.json"
            )
            mk = (str(d["model_path"]), int(d["mtp_enabled"]))
            by_model.setdefault(mk, []).append(d)
        frozen: dict[tuple[str, int], tuple[dict[str, Any], ...]] = {
            mk: tuple(items) for mk, items in by_model.items()
        }
        sig_after = self._manifest_file_signature()
        if sig_after != (None,) and sig_after == sig:
            with self._manifest_meta_lock:
                cur_sig = self._manifest_meta_sig
                if cur_sig is None or (
                    sig_after[0] >= cur_sig[0]
                    and sig_after[1] >= cur_sig[1]
                    and (
                        sig_after[:2] > cur_sig[:2]
                        or (cur_sig[:4] == sig_after[:4] and sig_after[4] >= cur_sig[4])
                    )
                ):
                    self._manifest_meta_sig = sig_after
                    self._manifest_meta_by_model = frozen
        return frozen.get(key, ())

    def _candidate_rows(
        self,
        tokens: array | tuple[int, ...] | Sequence[int],
        *,
        model_path: str,
        mtp_enabled: bool,
        hidden_variant: str | None,
        template_hash: str | None,
        mtp_history_policy: str | None,
        draft_head_identity: str | None,
        policy_fingerprint: str | None,
        trunk_fingerprint: str | None = None,
        min_prefix_len: int = 0,
    ) -> list[Any]:
        max_len = len(tokens)
        min_len = int(min_prefix_len)
        hv = str(hidden_variant) if hidden_variant is not None else None
        th = str(template_hash) if template_hash is not None else None
        dhi = (
            str(draft_head_identity)
            if (trunk_fingerprint is None and draft_head_identity is not None)
            else None
        )
        pfp = (
            str(policy_fingerprint)
            if (
                trunk_fingerprint is None
                and policy_fingerprint is not None
                and not _has_decode_only_fp_keys(policy_fingerprint)
            )
            else None
        )
        rows = [
            r
            for r in self._manifest_rows_for_model(
                model_path=model_path, mtp_enabled=mtp_enabled
            )
            if int(r["prefix_len"]) <= max_len
            and (min_len <= 0 or int(r["prefix_len"]) >= min_len)
            and (hv is None or r["hidden_variant"] == hv)
            and (th is None or r["template_hash"] == th)
            and (dhi is None or r["draft_head_identity"] == dhi)
            and (pfp is None or r["policy_fingerprint"] == pfp)
        ]
        return self._filter_rows_by_identity(
            rows,
            mtp_history_policy=mtp_history_policy,
            draft_head_identity=draft_head_identity,
            policy_fingerprint=policy_fingerprint,
            trunk_fingerprint=trunk_fingerprint,
        )

    def _row_token_ids(
        self,
        row: sqlite3.Row,
        *,
        conn_box: list[sqlite3.Connection | None] | None = None,
    ) -> array | tuple[int, ...]:
        """Token ids of a manifest row, parsed once per (entry_id, token_hash).

        Held as an ``array('I')`` (4 bytes per id; a tuple of ints costs about
        40). A full memo keeps its residents and hands a newcomer back
        unmemoized: prefix lookups walk the rows in the same order every
        time, so evicting the oldest row would drop each row just before its
        next use and the memo would never hit.
        """
        entry_id = str(row["entry_id"])
        token_hash = str(row["token_hash"])
        with self._row_tokens_memo_lock:
            hit = self._row_tokens_memo.get(entry_id)
            if hit is not None and hit[0] == token_hash:
                return hit[1]
        if "token_ids_json" in row.keys():
            raw_json = row["token_ids_json"]
        else:
            conn = conn_box[0] if conn_box is not None else None
            if conn is None:
                conn = self._connect()
                if conn_box is not None:
                    conn_box[0] = conn
                    fetched = conn.execute(
                        "SELECT token_ids_json FROM entries WHERE entry_id = ?",
                        (entry_id,),
                    ).fetchone()
                else:
                    try:
                        fetched = conn.execute(
                            "SELECT token_ids_json FROM entries WHERE entry_id = ?",
                            (entry_id,),
                        ).fetchone()
                    finally:
                        conn.close()
            else:
                fetched = conn.execute(
                    "SELECT token_ids_json FROM entries WHERE entry_id = ?",
                    (entry_id,),
                ).fetchone()
            if fetched is None:
                return ()
            raw_json = fetched[0]
        tokens = _token_array(json.loads(str(raw_json)))
        with self._row_tokens_memo_lock:
            old = self._row_tokens_memo.pop(entry_id, None)
            if old is not None:
                self._row_tokens_memo_tokens -= len(old[1])
            if self._row_tokens_memo_tokens + len(tokens) <= _ROW_TOKENS_MEMO_MAX_TOKENS:
                self._row_tokens_memo[entry_id] = (token_hash, tokens)
                self._row_tokens_memo_tokens += len(tokens)
        return tokens

    def _forget_row_tokens(self, entry_id: str) -> None:
        eid = str(entry_id)
        with self._row_tokens_memo_lock:
            old = self._row_tokens_memo.pop(eid, None)
            if old is not None:
                self._row_tokens_memo_tokens -= len(old[1])
        self._forget_boundary_index(eid)
        with self._manifest_meta_lock:
            self._manifest_meta_sig = None

    def _forget_boundary_index(self, entry_id: str) -> None:
        eid = str(entry_id)
        with self._boundary_index_lock:
            stale_keys = [k for k in self._boundary_index_cache if k[0] == eid]
            for k in stale_keys:
                self._boundary_index_cache.pop(k, None)

    def _store_boundary_index(
        self,
        entry_id: str,
        mtime_ns: int,
        value: tuple[bool, tuple[int, ...], tuple[int, ...], bool],
    ) -> None:
        eid = str(entry_id)
        key = (eid, int(mtime_ns))
        with self._boundary_index_lock:
            stale_keys = [k for k in self._boundary_index_cache if k[0] == eid and k != key]
            for k in stale_keys:
                self._boundary_index_cache.pop(k, None)
            self._boundary_index_cache[key] = value
            self._boundary_index_cache.move_to_end(key)
            while len(self._boundary_index_cache) > self._boundary_index_cache_max:
                self._boundary_index_cache.popitem(last=False)

    def _row_boundary_index(
        self,
        row: sqlite3.Row,
        *,
        expected_schema_version: int | None,
        execution_profile_digest: str | None,
        kv_layout: str | None,
        compute_mode: str | None,
        eff_strict_v3: bool,
        require_hidden: bool = False,
        allow_disk_read: bool = True,
    ) -> tuple[bool, tuple[int, ...], tuple[int, ...], bool] | None:
        """Return ``(has_recurrent, all_boundaries, hidden_boundaries, has_mtp_history)``
        without opening ``payload.json`` when indexed in memory or ``manifest.sqlite``.

        Legacy rows missing manifest columns (or rows whose ``payload.json`` mtime
        changed on disk) read ``payload.json`` once, cache under ``(entry_id, mtime_ns)``,
        and lazily backfill ``manifest.sqlite``.
        """
        from mtplx.session_bank import bank_header_mismatch_reason

        entry_id = str(row["entry_id"])
        payload_path_str = (
            row.get("_payload_path") if isinstance(row, dict) else None
        ) or os.path.join(
            str(self.base_dir), str(row["entry_dir"]), "payload.json"
        )
        try:
            st = os.stat(payload_path_str)
        except OSError:
            return None
        if not stat_mod.S_ISREG(st.st_mode):
            return None
        mtime_ns = int(st.st_mtime_ns)
        cache_key = (entry_id, mtime_ns)
        with self._boundary_index_lock:
            hit = self._boundary_index_cache.get(cache_key)
            if hit is not None:
                self._boundary_index_cache.move_to_end(cache_key)
                return hit

        row_keys = set(row.keys())
        pos_json = row["gdn_boundary_positions_json"] if "gdn_boundary_positions_json" in row_keys else None
        hid_json = (
            row["gdn_boundary_hidden_positions_json"]
            if "gdn_boundary_hidden_positions_json" in row_keys
            else None
        )
        has_rec_raw = row["has_recurrent"] if "has_recurrent" in row_keys else None
        stored_mtime = row["payload_mtime_ns"] if "payload_mtime_ns" in row_keys else None
        mtime_matches = stored_mtime is None or int(stored_mtime) == mtime_ns
        if (
            pos_json is not None
            and has_rec_raw is not None
            and mtime_matches
            and (not require_hidden or hid_json is not None)
        ):
            try:
                all_pos = tuple(sorted({int(x) for x in json.loads(str(pos_json)) if int(x) > 0}))
                hid_pos = (
                    tuple(sorted({int(x) for x in json.loads(str(hid_json)) if int(x) > 0}))
                    if hid_json is not None
                    else ()
                )
            except (TypeError, ValueError):
                all_pos = None  # type: ignore[assignment]
                hid_pos = ()
            if all_pos is not None:
                has_rec = bool(int(has_rec_raw))
                has_mtp = row["mtp_snapshot_epoch"] is not None
                val = (has_rec, all_pos, hid_pos, has_mtp)
                self._store_boundary_index(entry_id, mtime_ns, val)
                return val

        if not allow_disk_read:
            return None

        # Legacy or externally modified row: read payload.json once and backfill manifest.sqlite.
        try:
            payload = json.loads(Path(payload_path_str).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        payload_meta = (
            payload.get("metadata")
            if isinstance(payload.get("metadata"), dict)
            else None
        )
        if (
            bank_header_mismatch_reason(
                payload_meta.get("policy_fingerprint")
                if (payload_meta and "policy_fingerprint" in payload_meta)
                else row["policy_fingerprint"],
                metadata=payload_meta,
                expected_schema_version=expected_schema_version,
                execution_profile_digest=execution_profile_digest,
                kv_layout=kv_layout,
                compute_mode=compute_mode,
                strict_v3=eff_strict_v3,
            )
            is not None
        ):
            return None
        payload_spec = payload.get("payload_spec")
        if not isinstance(payload_spec, dict) or not isinstance(
            payload_spec.get("cache_snapshot"), dict
        ):
            return None
        has_rec = bool(payload_spec.get("has_recurrent", False))
        all_pos_list, hid_pos_list = _extract_gdn_boundary_positions_from_payload_spec(payload_spec)
        has_mtp = payload_spec.get("mtp_history_snapshot") is not None
        val = (has_rec, tuple(all_pos_list), tuple(hid_pos_list), has_mtp)
        self._store_boundary_index(entry_id, mtime_ns, val)
        try:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE entries SET has_recurrent = ?, "
                    "gdn_boundary_positions_json = ?, "
                    "gdn_boundary_hidden_positions_json = ?, "
                    "payload_mtime_ns = ? WHERE entry_id = ?",
                    (
                        1 if has_rec else 0,
                        json.dumps(all_pos_list, separators=(",", ":")),
                        json.dumps(hid_pos_list, separators=(",", ":")),
                        mtime_ns,
                        entry_id,
                    ),
                )
        except sqlite3.Error:
            pass
        return val

    def _candidate_rows_for_prefix_boundary(
        self,
        *,
        model_path: str,
        mtp_enabled: bool,
        hidden_variant: str | None,
        template_hash: str | None,
        mtp_history_policy: str | None,
        draft_head_identity: str | None,
        policy_fingerprint: str | None,
        trunk_fingerprint: str | None = None,
        min_prefix_len: int = 0,
        max_prefix_len: int | None = None,
    ) -> list[Any]:
        min_len = int(min_prefix_len)
        max_len = int(max_prefix_len) if max_prefix_len is not None else None
        hv = str(hidden_variant) if hidden_variant is not None else None
        th = str(template_hash) if template_hash is not None else None
        dhi = (
            str(draft_head_identity)
            if (trunk_fingerprint is None and draft_head_identity is not None)
            else None
        )
        pfp = (
            str(policy_fingerprint)
            if (
                trunk_fingerprint is None
                and policy_fingerprint is not None
                and not _has_decode_only_fp_keys(policy_fingerprint)
            )
            else None
        )
        rows = [
            r
            for r in self._manifest_rows_for_model(
                model_path=model_path, mtp_enabled=mtp_enabled
            )
            if (min_len <= 0 or int(r["prefix_len"]) >= min_len)
            and (max_len is None or int(r["prefix_len"]) <= max_len)
            and (hv is None or r["hidden_variant"] == hv)
            and (th is None or r["template_hash"] == th)
            and (dhi is None or r["draft_head_identity"] == dhi)
            and (pfp is None or r["policy_fingerprint"] == pfp)
        ]
        return self._filter_rows_by_identity(
            rows,
            mtp_history_policy=mtp_history_policy,
            draft_head_identity=draft_head_identity,
            policy_fingerprint=policy_fingerprint,
            trunk_fingerprint=trunk_fingerprint,
        )

    def _ensure_store(self) -> None:
        self._archive_legacy_store_if_needed()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        (self.base_dir / "entries").mkdir(parents=True, exist_ok=True)
        (self.base_dir / "blobs").mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS entries (
                    entry_id TEXT PRIMARY KEY,
                    token_hash TEXT NOT NULL,
                    prefix_len INTEGER NOT NULL,
                    token_ids_json TEXT NOT NULL,
                    model_path TEXT NOT NULL,
                    mtp_enabled INTEGER NOT NULL,
                    hidden_variant TEXT,
                    template_hash TEXT,
                    mtp_history_policy TEXT,
                    draft_head_identity TEXT,
                    policy_fingerprint TEXT,
                    session_id TEXT,
                    snapshot_epoch INTEGER NOT NULL,
                    mtp_snapshot_epoch INTEGER,
                    capabilities_json TEXT NOT NULL,
                    block_size INTEGER NOT NULL,
                    block_hashes_json TEXT NOT NULL,
                    entry_dir TEXT NOT NULL,
                    nbytes INTEGER NOT NULL,
                    logical_nbytes INTEGER NOT NULL DEFAULT 0,
                    physical_nbytes INTEGER NOT NULL DEFAULT 0,
                    deduped_nbytes INTEGER NOT NULL DEFAULT 0,
                    created_at_s REAL NOT NULL,
                    last_access_s REAL NOT NULL,
                    hits INTEGER NOT NULL DEFAULT 0,
                    format_version INTEGER NOT NULL,
                    has_recurrent INTEGER,
                    gdn_boundary_positions_json TEXT,
                    gdn_boundary_hidden_positions_json TEXT,
                    payload_mtime_ns INTEGER
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_entries_lookup "
                "ON entries(model_path, mtp_enabled, prefix_len DESC, last_access_s DESC)"
            )
            self._ensure_column(conn, "entries", "session_id", "TEXT")
            self._ensure_column(conn, "entries", "trunk_fingerprint", "TEXT")
            self._ensure_column(conn, "entries", "logical_nbytes", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "entries", "physical_nbytes", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "entries", "deduped_nbytes", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "entries", "has_recurrent", "INTEGER")
            self._ensure_column(conn, "entries", "gdn_boundary_positions_json", "TEXT")
            self._ensure_column(conn, "entries", "gdn_boundary_hidden_positions_json", "TEXT")
            self._ensure_column(conn, "entries", "payload_mtime_ns", "INTEGER")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_entries_token_hash "
                "ON entries(token_hash)"
            )
            # session_stream reads one conversation's rows. session_id sits
            # after token_ids_json in each row, so without an index the filter
            # reads through every row's token list to reach it.
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_entries_session "
                "ON entries(session_id, model_path)"
            )

    def _archive_legacy_store_if_needed(self) -> None:
        manifest = self._manifest_path
        if not manifest.exists():
            return
        try:
            with sqlite3.connect(str(manifest), timeout=5.0) as conn:
                table = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='entries'"
                ).fetchone()
                if table is None:
                    return
                row = conn.execute(
                    "SELECT COUNT(*) FROM entries WHERE format_version != ?",
                    (COLD_TIER_FORMAT_VERSION,),
                ).fetchone()
                legacy_count = int(row[0] or 0)
        except sqlite3.Error:
            legacy_count = 1
        if legacy_count <= 0:
            return
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        source = self.base_dir
        archive_path = source.with_name(f"{source.name}-legacy-v1-archive-{timestamp}")
        suffix = 0
        candidate = archive_path
        while candidate.exists():
            suffix += 1
            candidate = source.with_name(
                f"{source.name}-legacy-v1-archive-{timestamp}-{suffix}"
            )
        source.rename(candidate)
        with self._stats_lock:
            self._stats["last_archive_path"] = str(candidate)
            self._stats["last_miss_reason"] = "legacy_ssd_cache_archived"
        logger.info("Archived legacy SessionBank SSD cache to %s", candidate)

    @property
    def _manifest_path(self) -> Path:
        return self.base_dir / "manifest.sqlite"

    def _connect(self) -> sqlite3.Connection:
        return connect(self._manifest_path)

    @staticmethod
    def _ensure_column(
        conn: sqlite3.Connection,
        table: str,
        column: str,
        definition: str,
    ) -> None:
        columns = {
            str(row[1])
            for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def _current_bytes(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(CASE WHEN physical_nbytes > 0 "
                "THEN physical_nbytes ELSE nbytes END), 0) FROM entries"
            ).fetchone()
        return int(row[0] or 0)

    def _managed_disk_usage(self, *, force: bool = False) -> dict[str, int | float]:
        """Return the reconciliation snapshot; schedule a rescan only when due.

        A snapshot is exact while the store generation it recorded still
        matches. A rescan is due when the store has changed AND the adaptive
        interval has elapsed: max(DISK_USAGE_CACHE_TTL_S, DUTY_DIVISOR x the
        last walk's duration). Reads never block; ``force`` walks now.
        """
        if force:
            return self._refresh_disk_usage_now()
        now = time.time()
        with self._disk_usage_lock:
            cached = self._disk_usage_cache
            if cached is None:
                self._start_disk_usage_scan_locked()
                return self._empty_disk_usage(scan_pending=True)
            view = dict(cached)
            changed = int(cached.get("disk_usage_generation", -1)) != self._store_generation
            if changed and self._rescan_interval_elapsed_locked(cached, now):
                self._start_disk_usage_scan_locked()
            view["disk_usage_scan_pending"] = bool(self._disk_usage_scan_running)
            view["disk_usage_stale"] = bool(cached.get("disk_usage_stale")) or changed
            return view

    def _rescan_interval_elapsed_locked(self, cached: dict[str, int | float], now: float) -> bool:
        interval = max(
            DISK_USAGE_CACHE_TTL_S,
            DISK_USAGE_SCAN_DUTY_DIVISOR * float(cached.get("disk_usage_scan_s", 0.0) or 0.0),
        )
        return now - float(cached.get("disk_usage_last_scan_s", 0.0) or 0.0) >= interval

    def _ensure_disk_usage_snapshot(self, *, inline: bool = True) -> None:
        """Cold start only: take the first snapshot (synchronously on background
        writer thread, asynchronously on the model-owner thread when ``inline=False``).

        Later writes reuse the snapshot; if a background scan is already
        running the caller proceeds on manifest bytes alone rather than
        waiting for it.
        """
        with self._disk_usage_lock:
            if self._disk_usage_cache is not None or self._disk_usage_scan_running:
                return
            if not inline:
                self._start_disk_usage_scan_locked()
                return
            self._disk_usage_scan_running = True
        try:
            self._refresh_disk_usage_now()
        except Exception as exc:
            logger.warning(
                "SessionBank SSD disk usage scan failed at cold start: %s: %s",
                type(exc).__name__,
                exc,
            )
        finally:
            with self._disk_usage_lock:
                self._disk_usage_scan_running = False

    def _start_disk_usage_scan_locked(self) -> None:
        if self._disk_usage_scan_running:
            return
        self._disk_usage_scan_running = True
        threading.Thread(
            target=self._disk_usage_scan_worker,
            name="mtplx-sessionbank-disk-usage-scan",
            daemon=True,
        ).start()

    def _disk_usage_scan_worker(self) -> None:
        try:
            self._refresh_disk_usage_now()
        except Exception as exc:  # pragma: no cover - defensive background task
            logger.warning(
                "SessionBank SSD disk usage scan failed: %s: %s",
                type(exc).__name__,
                exc,
            )
        finally:
            with self._disk_usage_lock:
                self._disk_usage_scan_running = False

    def _refresh_disk_usage_now(self) -> dict[str, int | float]:
        return self._walk_and_install(self._scan_managed_disk_usage)

    # Keys a walk contributes to the installed snapshot. A delete-mode pass
    # also reports what it removed; those figures are returned to the caller
    # but never installed (stats() would otherwise show them as store state).
    _SNAPSHOT_KEYS = frozenset(
        {
            "managed_file_bytes",
            "managed_disk_bytes",
            "database_file_bytes",
            "database_disk_bytes",
            "managed_file_count",
            "managed_dir_count",
            "manifest_entries_at_scan",
            "orphan_file_bytes",
            "orphan_disk_bytes",
            "orphan_file_count",
            "disk_usage_scan_s",
            "disk_usage_last_scan_s",
            "disk_usage_scan_pending",
            "disk_usage_stale",
        }
    )

    def _walk_and_install(
        self, walk: Callable[[], dict[str, int | float]]
    ) -> dict[str, int | float]:
        # The walk runs without _base_lock so a 40 s reconciliation of a large
        # bank never stalls the writer or blocks archive/cleanup. Coherence
        # comes from the store generation instead: the walk records the
        # generation it started at, and a snapshot taken across a mutation is
        # installed as an estimate (stale=True) rather than as truth — stats
        # will not trigger orphan cleanup from it, and the next due rescan
        # replaces it. The manifest total is captured before and after; the
        # larger of the two is paired with the physical bytes so an entry
        # committed mid-walk can never masquerade as orphan bytes.
        with self._disk_usage_lock:
            generation = self._store_generation
        manifest_before = self._current_bytes()
        usage = walk()
        if self._stop.is_set() or bool(usage.get("disk_usage_interrupted")):
            # Interrupted by close(): a partial walk is not a snapshot.
            usage["disk_usage_stale"] = True
            return usage
        manifest_after = self._current_bytes()
        with self._disk_usage_lock:
            torn = self._store_generation != generation
            usage["manifest_physical_bytes_at_scan"] = max(manifest_before, manifest_after)
            usage["disk_usage_generation"] = int(generation)
            usage["disk_usage_stale"] = bool(torn)
            self._disk_usage_cache = {
                key: value
                for key, value in usage.items()
                if key in self._SNAPSHOT_KEYS
                or key in ("manifest_physical_bytes_at_scan", "disk_usage_generation")
            }
        return dict(usage)

    @staticmethod
    def _empty_disk_usage(*, scan_pending: bool) -> dict[str, int | float]:
        return {
            "managed_file_bytes": 0,
            "managed_disk_bytes": 0,
            "database_file_bytes": 0,
            "database_disk_bytes": 0,
            "manifest_physical_bytes_at_scan": 0,
            "manifest_entries_at_scan": 0,
            "managed_file_count": 0,
            "managed_dir_count": 0,
            "orphan_file_bytes": 0,
            "orphan_disk_bytes": 0,
            "orphan_file_count": 0,
            "disk_usage_scan_s": 0.0,
            "disk_usage_last_scan_s": 0.0,
            "disk_usage_generation": -1,
            "disk_usage_scan_pending": bool(scan_pending),
            "disk_usage_stale": bool(scan_pending),
        }

    def _scan_managed_disk_usage(self) -> dict[str, int | float]:
        """The measurement walk: the reconciliation in dry-run mode."""
        return self._usage_from_report(self._reconcile_walk(dry_run=True))

    @staticmethod
    def _usage_from_report(report: ReconcileReport) -> dict[str, int | float]:
        usage: dict[str, int | float] = {
            "managed_file_bytes": int(report.file_bytes),
            "managed_disk_bytes": int(report.disk_bytes),
            "database_file_bytes": int(report.database_file_bytes),
            "database_disk_bytes": int(report.database_disk_bytes),
            "managed_file_count": int(report.file_count),
            "managed_dir_count": int(report.dir_count),
            "manifest_entries_at_scan": int(report.entries),
            "orphan_file_bytes": int(report.orphan_file_bytes),
            "orphan_disk_bytes": int(report.orphan_disk_bytes),
            "orphan_file_count": int(report.orphan_file_count),
            "disk_usage_scan_s": float(report.elapsed_s),
            "disk_usage_last_scan_s": float(time.time()),
            "disk_usage_scan_pending": False,
            "disk_usage_stale": bool(report.interrupted),
            "disk_usage_interrupted": bool(report.interrupted),
        }
        if not report.dry_run:
            # A delete-mode pass leaves no reclaimable garbage behind (what it
            # kept was claimed by the manifest or a write in flight).
            usage["orphan_file_bytes"] = 0
            usage["orphan_disk_bytes"] = 0
            usage["orphan_file_count"] = 0
            usage["files_deleted"] = int(report.files_deleted)
            usage["dirs_deleted"] = int(report.dirs_deleted)
            usage["disk_bytes_deleted"] = int(report.disk_bytes_deleted)
            usage["elapsed_s"] = float(report.elapsed_s)
        return usage

    def _invalidate_disk_usage_cache(self) -> None:
        # Every store mutation lands here. The snapshot is kept (its orphan
        # delta stays a sound estimate for the cap gate); it is only marked
        # as belonging to an older generation so a rescan becomes due once
        # the adaptive interval has passed.
        with self._disk_usage_lock:
            self._store_generation += 1
            if self._disk_usage_cache is not None:
                self._disk_usage_cache["disk_usage_stale"] = True

    def _insert_manifest(self, metadata: dict[str, Any]) -> None:
        entry_id = str(metadata["entry_id"])
        self._forget_row_tokens(entry_id)
        has_rec = bool(metadata.get("has_recurrent", False))
        all_bpos = sorted({int(x) for x in (metadata.get("gdn_boundary_positions") or ()) if int(x) > 0})
        hid_bpos = sorted(
            {int(x) for x in (metadata.get("gdn_boundary_hidden_positions") or ()) if int(x) > 0}
        )
        payload_mtime_ns = (
            int(metadata["payload_mtime_ns"])
            if metadata.get("payload_mtime_ns") is not None
            else None
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO entries (
                    entry_id, token_hash, prefix_len, token_ids_json,
                    model_path, mtp_enabled, hidden_variant, template_hash,
                    mtp_history_policy, draft_head_identity, policy_fingerprint,
                    trunk_fingerprint,
                    session_id, snapshot_epoch, mtp_snapshot_epoch, capabilities_json,
                    block_size, block_hashes_json, entry_dir, nbytes,
                    logical_nbytes, physical_nbytes, deduped_nbytes,
                    created_at_s, last_access_s, hits, format_version,
                    has_recurrent, gdn_boundary_positions_json,
                    gdn_boundary_hidden_positions_json, payload_mtime_ns
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry_id,
                    metadata["token_hash"],
                    int(metadata["prefix_len"]),
                    json.dumps(metadata["token_ids"], separators=(",", ":")),
                    metadata["model_path"],
                    1 if metadata["mtp_enabled"] else 0,
                    metadata.get("hidden_variant"),
                    metadata.get("template_hash"),
                    metadata.get("mtp_history_policy"),
                    metadata.get("draft_head_identity"),
                    metadata.get("policy_fingerprint"),
                    metadata.get("trunk_fingerprint"),
                    metadata.get("session_id"),
                    int(metadata["snapshot_epoch"]),
                    metadata.get("mtp_snapshot_epoch"),
                    json.dumps(metadata["capabilities"], separators=(",", ":")),
                    int(metadata["block_size"]),
                    json.dumps(metadata["block_hashes"], separators=(",", ":")),
                    metadata["entry_dir"],
                    int(metadata["nbytes"]),
                    int(metadata.get("logical_nbytes") or metadata["nbytes"]),
                    int(metadata.get("physical_nbytes") or metadata["nbytes"]),
                    int(metadata.get("deduped_nbytes") or 0),
                    float(metadata["created_at_s"]),
                    time.time(),
                    0,
                    COLD_TIER_FORMAT_VERSION,
                    1 if has_rec else 0,
                    json.dumps(all_bpos, separators=(",", ":")),
                    json.dumps(hid_bpos, separators=(",", ":")),
                    payload_mtime_ns,
                ),
            )
        if payload_mtime_ns is not None:
            self._store_boundary_index(
                entry_id,
                payload_mtime_ns,
                (
                    has_rec,
                    tuple(all_bpos),
                    tuple(hid_bpos),
                    metadata.get("mtp_snapshot_epoch") is not None,
                ),
            )

    def _touch_entry(self, entry_id: str, *, bump_hits: bool = True) -> None:
        with self._connect() as conn:
            if bump_hits:
                conn.execute(
                    "UPDATE entries SET last_access_s = ?, hits = hits + 1 WHERE entry_id = ?",
                    (time.time(), entry_id),
                )
            else:
                conn.execute(
                    "UPDATE entries SET last_access_s = ? WHERE entry_id = ?",
                    (time.time(), entry_id),
                )

    def _inc(self, key: str, amount: int = 1) -> None:
        with self._stats_lock:
            self._stats[key] = int(self._stats.get(key, 0) or 0) + int(amount)

    def encode_should_abort(self) -> Callable[[], bool] | None:
        """The foreground signal the owner-thread persistence work polls, or
        None when the yield contract is off or unwired. One accessor so the
        encode, the streaming spill and the boundary hydration that runs
        before them cannot drift apart."""
        if self._encode_yield_enabled and self.foreground_busy is not None:
            return self.foreground_busy
        return None

    def note_encode_yield(self) -> None:
        """Count a yield taken outside the tier (boundary hydration)."""
        self._inc("encode_yields_foreground")

    def _observe_encode_unit(self, kind: str, seconds: float, nbytes: int) -> None:
        """TreeCodec.on_unit sink. A unit is one eval plus one host copy of
        at most 32 MiB; anything over ENCODE_SLOW_UNIT_S is logged with what
        it was, because that is the wait a queued request paid."""
        slow = float(seconds) >= ENCODE_SLOW_UNIT_S
        with self._stats_lock:
            self._stats["encode_units"] = int(self._stats.get("encode_units", 0) or 0) + 1
            if slow:
                self._stats["encode_slow_units"] = (
                    int(self._stats.get("encode_slow_units", 0) or 0) + 1
                )
            if float(seconds) > float(self._stats.get("encode_longest_unit_s", 0.0) or 0.0):
                self._stats["encode_longest_unit_s"] = round(float(seconds), 4)
                self._stats["encode_longest_unit"] = f"{kind}:{int(nbytes)}B"
        if slow:
            logger.warning(
                "SessionBank SSD encode unit took %.2f s (%s, %d bytes); a unit "
                "is bounded in size, so this is the machine (memory pressure, "
                "swap, disk) and not the amount of work",
                float(seconds),
                kind,
                int(nbytes),
            )
        self._beat_owner()

    def _beat_owner(self) -> None:
        """Keep the model's GPU working set resident between units of SSD
        work on the owner thread (``owner_beat``; a no-op when unwired)."""
        beat = self.owner_beat
        if beat is not None:
            beat()

    def _set_last_miss(self, reason: str) -> None:
        with self._stats_lock:
            self._stats["last_miss_reason"] = reason

    @property
    def last_miss_reason(self) -> str | None:
        """Cheap request-path accessor. ``stats()`` is observability and may
        schedule a reconciliation walk; a lookup miss must never do that."""
        with self._stats_lock:
            value = self._stats.get("last_miss_reason")
        return str(value) if value else None


def _normalize_mode(mode: str) -> str:
    normalized = str(mode or "off").strip().lower().replace("_", "-")
    if normalized not in {"off", "on", "write-only"}:
        raise ValueError("ssd session cache mode must be off, on, or write-only")
    return normalized


def _policy_compatible(entry_policy: str | None, lookup_policy: str | None) -> bool:
    if entry_policy == lookup_policy:
        return True
    if entry_policy is None or lookup_policy is None:
        return False
    return entry_policy in _COMMITTED_CACHE_POLICIES and lookup_policy in _COMMITTED_CACHE_POLICIES


def _committed_history_required(
    mtp_history_policy: str | None,
    require_mtp_history: bool | None = None,
) -> bool:
    if require_mtp_history is not None:
        return bool(require_mtp_history)
    normalized = (mtp_history_policy or "cycle").strip().lower().replace("-", "_")
    normalized = {
        "full": "committed",
        "lastwindow": "last_window",
        "window": "last_window",
    }.get(normalized, normalized)
    return normalized in _COMMITTED_CACHE_POLICIES


def _row_requires_committed_mtp(
    row: sqlite3.Row,
    *,
    mtp_history_policy: str | None,
    require_mtp_history: bool | None,
    trunk_fingerprint: str | None = None,
    draft_head_identity: str | None = None,
) -> bool:
    if not _committed_history_required(mtp_history_policy, require_mtp_history):
        return False
    if trunk_fingerprint is None or require_mtp_history is True:
        return True
    return (
        mtp_history_policy is None
        or _policy_compatible(row["mtp_history_policy"], mtp_history_policy)
    ) and (
        draft_head_identity is None
        or row["draft_head_identity"] == draft_head_identity
    )


def _exact_row_mtp_miss_reason(
    row: sqlite3.Row,
    *,
    lookup_len: int,
    prefix_len: int,
    hidden_variant: str | None,
    mtp_history_policy: str | None,
    require_mtp_history: bool | None,
    trunk_fingerprint: str | None = None,
    draft_head_identity: str | None = None,
) -> str | None:
    """Return the miss reason if a manifest row cannot serve this lookup's MTP needs."""

    need_mtp_hidden = require_mtp_history is not False
    if hidden_variant is not None and not _row_carries_generation_state(row):
        if need_mtp_hidden or lookup_len <= prefix_len:
            return "ssd_missing_mtp_generation_state"
    if (
        row["mtp_snapshot_epoch"] is None
        and _row_requires_committed_mtp(
            row,
            mtp_history_policy=mtp_history_policy,
            require_mtp_history=require_mtp_history,
            trunk_fingerprint=trunk_fingerprint,
            draft_head_identity=draft_head_identity,
        )
    ):
        return "ssd_missing_mtp_history"
    return None


def _row_carries_generation_state(row: sqlite3.Row) -> bool:
    """Whether a manifest row holds its entry's final logits and hidden.

    The bank stamps ``mtp_full`` on a row exactly when the entry it writes
    has both (``SessionBank._cold_enqueue_job``, ``run_live_ref_spill``); a
    lease returned at a boundary has no logits for its last position and is
    written without it. Unreadable capabilities count as carrying them, as
    ``_shadowed_by_resident_duplicate`` assumes a maximal row.
    """

    try:
        capabilities = {str(item) for item in json.loads(str(row["capabilities_json"] or "[]"))}
    except Exception:
        return True
    return "mtp_full" in capabilities
