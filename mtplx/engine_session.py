"""Serving-session scaffolding for long-context MTPLX chat.

This module keeps HTTP/OpenAI behavior out of the prefix cache. It is small on
purpose: the first production step is to make lifecycle, metrics, and admin
state explicit before the generation loop accepts warm prompt state directly.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import secrets
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Lock
from typing import Any, Iterator, Mapping, Sequence

from .session_bank import (
    AGENT_SESSION,
    CacheMissReason,
    DEFAULT_BLOCK_PREFIX_MIN_MATCH_TOKENS,
    DEFAULT_IDLE_TTL_S,
    DEFAULT_MAX_ENTRIES,
    DEFAULT_MAX_BYTES,
    DEFAULT_PER_SESSION_MAX_BYTES,
    DEFAULT_PREFIX_BLOCK_SIZE,
    QueuedPersistenceCancelError,
    SessionBank,
    block_aligned_prefix_len,
)
from .runtime_options import block_prefix_restore_enabled
from .token_ids import TokenTuple, as_token_tuple, token_id_bytes
from .token_prefix import common_prefix_len


logger = logging.getLogger(__name__)

_HIGH_MEMORY_SESSION_BANK_THRESHOLD_BYTES = 96 * 1024**3
_HIGH_MEMORY_PER_SESSION_MAX_BYTES = 24 * 1024**3
_MIN_AUTO_MAX_ENTRIES = 64
_HIGH_MEMORY_MAX_ENTRIES = 64
# Model-aware auto budget (v2, founder ruling 2026-07-05): the RAM cache
# defaults to half of the RAM that remains after the model weights, so a
# 128 GB Mac gets a big warm cache while a 32 GB Mac is not handed the old
# flat 24 GiB cap that could push the whole process past physical RAM.
_AUTO_BUDGET_SURPLUS_FRACTION = 0.5
_AUTO_BUDGET_FLOOR_BYTES = 1 * 1024**3
_AUTO_BUDGET_CAP_BYTES = 48 * 1024**3
_MAX_BANKLESS_ANON_SESSIONS = 16
_SESSION_STALE_SWEEP_INTERVAL_S = 30.0


def _bank_bytes_from_env(name: str, default: int) -> int:
    """Read a SessionBank byte-cap override from the environment.

    Supports plain integers (bytes) and the suffixes K, M, G, T — bare
    ("8G"), with B ("8GB"), or IEC ("8GiB"), case-insensitive; all are
    powers of 1024. Unparseable or nonpositive values fall back to the
    default WITH a warning: the silent fallback shipped before 2.5.4 made a
    typo'd "8GB" behave exactly like success while the bank ran at the
    default size (#229).
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    s = raw.strip().upper()
    if not s:
        return default
    suffixes = {"K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}
    body = s
    if body.endswith("IB") and len(body) > 2:
        body = body[:-2]
    elif body.endswith("B") and len(body) > 1 and body[-2] in suffixes:
        body = body[:-1]
    try:
        if body and body[-1] in suffixes:
            value = int(float(body[:-1]) * suffixes[body[-1]])
        else:
            value = int(body)
    except (OverflowError, ValueError, IndexError):
        logger.warning(
            "Invalid %s=%r (expected bytes or K/M/G/T size, e.g. 8G or 8GiB); "
            "falling back to default %d bytes",
            name,
            raw,
            default,
        )
        return default
    if value < 1:
        logger.warning(
            "Invalid %s=%r (must be positive); falling back to default %d bytes",
            name,
            raw,
            default,
        )
        return default
    return value


def _bank_entries_from_env(name: str, default: int) -> int:
    """Read a SessionBank entry-count override from the environment.

    Parses a plain integer (no K/M/G/T suffixes - entry count is a count, not
    a byte size). ``auto`` or empty uses the automatic default. Validates that
    explicit integer values are >= 1. On parse error or invalid value, logs a
    warning and returns the default.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() == "auto":
        return default
    try:
        value = int(cleaned)
    except ValueError:
        logger.warning(
            "Invalid %s=%r (expected integer >= 1 or 'auto'); falling back to default %d",
            name,
            raw,
            default,
        )
        return default
    if value < 1:
        logger.warning(
            "Invalid %s=%r (must be >= 1); falling back to default %d",
            name,
            raw,
            default,
        )
        return default
    return value


def _explicit_max_entries_env_set() -> bool:
    """True when MTPLX_SESSION_BANK_MAX_ENTRIES sets an explicit integer override."""
    raw = os.environ.get("MTPLX_SESSION_BANK_MAX_ENTRIES")
    if raw is None:
        return False
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() == "auto":
        return False
    try:
        return int(cleaned) >= 1
    except ValueError:
        return False


def _detect_total_ram_bytes_for_session_bank() -> int | None:
    if sys.platform != "darwin":
        return None
    try:
        # Absolute path: the app-owned daemon runs with a sanitized PATH that
        # does not include /usr/sbin, so a bare "sysctl" raises
        # FileNotFoundError and RAM-aware budgets silently fell back to the
        # legacy flat defaults (caught by v2 app QA, 2026-07-05).
        output = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "hw.memsize"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        total = int(str(output).strip())
    except Exception:
        return None
    return total if total > 0 else None


def _default_max_entries(max_lanes: int | None = None) -> int:
    lanes = max(0, int(max_lanes or 0))
    base = max(_MIN_AUTO_MAX_ENTRIES, 3 * lanes)
    total_ram = _detect_total_ram_bytes_for_session_bank()
    if (
        total_ram is not None
        and total_ram >= _HIGH_MEMORY_SESSION_BANK_THRESHOLD_BYTES
    ):
        return max(base, _HIGH_MEMORY_MAX_ENTRIES)
    return max(base, DEFAULT_MAX_ENTRIES)


def _session_bank_max_entries(max_lanes: int | None = None) -> int:
    raw = os.environ.get("MTPLX_SESSION_BANK_MAX_ENTRIES")
    default = _default_max_entries(max_lanes=max_lanes)
    if raw is None:
        return default
    return _bank_entries_from_env("MTPLX_SESSION_BANK_MAX_ENTRIES", default)


def session_bank_idle_ttl_s() -> float:
    """MTPLX_SESSION_BANK_IDLE_TTL_S: seconds a warm entry (and its session)
    may sit untouched before the idle sweep drops it. Default 3600. ``0``
    disables the sweep: entries then live until the byte budgets, real
    memory pressure or a restart take them (the SSD tier still keeps them).
    Issue #481 asked for this knob; nothing else in the daemon expires warm
    state on idle time alone.
    """
    raw = os.environ.get("MTPLX_SESSION_BANK_IDLE_TTL_S")
    if raw is None or not str(raw).strip():
        return float(DEFAULT_IDLE_TTL_S)
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        logger.warning(
            "MTPLX_SESSION_BANK_IDLE_TTL_S=%r is not a number; using %s",
            raw,
            DEFAULT_IDLE_TTL_S,
        )
        return float(DEFAULT_IDLE_TTL_S)
    if value != value:  # NaN
        return float(DEFAULT_IDLE_TTL_S)
    # SessionBank rejects <= 0 (idle_ttl_s must be > 0); infinity is "never".
    return value if value > 0 else float("inf")


def _default_per_session_max_bytes() -> int:
    total_ram = _detect_total_ram_bytes_for_session_bank()
    if (
        total_ram is not None
        and total_ram >= _HIGH_MEMORY_SESSION_BANK_THRESHOLD_BYTES
    ):
        return _HIGH_MEMORY_PER_SESSION_MAX_BYTES
    return DEFAULT_PER_SESSION_MAX_BYTES


def _is_ngram_table_filename(name: str) -> bool:
    """True for single-file or sharded/per-layer n-gram PLE sidecar safetensors."""
    from mtplx.memory_plan import NGRAM_TABLE_FILENAME

    return name == NGRAM_TABLE_FILENAME or (
        name.endswith(".safetensors")
        and (
            name.startswith("ngram-table-shard-")
            or name.startswith("ngram-table-layer-")
        )
    )


_OPTIONAL_DRAFTER_SUBDIRS = frozenset({"block_drafter", "drafter"})


def _is_optional_drafter_path(root: Path, shard: Path) -> bool:
    """True when ``shard`` lives under an optional drafter subdir (priced separately)."""
    try:
        rel_parts = shard.relative_to(root).parts[:-1]
    except ValueError:
        return False
    return any(
        part in _OPTIONAL_DRAFTER_SUBDIRS
        or part.startswith((".block_drafter.", ".drafter."))
        for part in rel_parts
    )


def _pack_bytes(model_path: Any) -> int:
    """Bytes of the shards ``model_weights_bytes`` counts, as they lie on disk."""

    root = Path(str(model_path))
    total = 0
    if not root.is_dir():
        return 0
    for shard in root.rglob("*.safetensors"):
        if _is_ngram_table_filename(shard.name) or _is_optional_drafter_path(root, shard):
            continue
        try:
            total += shard.stat().st_size
        except OSError:
            continue
    return total


def expert_placement_of(model_path: Any) -> Any:
    """``memory_plan.ExpertPlacement`` on this Mac of a pack whose experts can be streamed, else None."""

    from mtplx.memory_plan import expert_placement_for_pack

    try:
        return expert_placement_for_pack(model_path, _pack_bytes(model_path))
    except Exception:
        return None


def model_weights_bytes(model_path: Any) -> int | None:
    """Total bytes of the model's safetensors shards (weights actually wired
    into memory), following symlink wrappers. None when unknown.

    Recursive on purpose: shipped layouts nest shards below the root - the
    MTP sidecar lives at ``mtp/weights.safetensors`` (artifacts.py) and
    wrapper dirs keep shards under a subdirectory. The old top-level-only
    scan undercounted those (or returned None outright), silently skewing
    the RAM-aware session-bank budget this number feeds.

    The Flash-Next n-gram sidecar (~30 GiB, single or sharded) is excluded by
    name: it streams from SSD unless ``post_weight_load`` pins it in GPU RAM
    (which the server adds back explicitly via ``_gpu_ple_resident_bytes``).
    So are the experts a small Mac leaves on the SSD (``expert_placement_of``).
    Optional ``block_drafter/`` and ``drafter/`` subdirectories are also
    excluded here and priced separately by ``block_drafter_memory_bytes`` ONLY
    when the drafter is actually active."""
    try:
        placement = expert_placement_of(model_path)
        total = _pack_bytes(model_path) if placement is None else placement.resident_bytes
        return total if total > 0 else None
    except Exception:
        return None


def ngram_table_bytes(model_path: Any) -> int:
    """Size of the Flash-Next / Qwen4 n-gram sidecar files next to the weights
    (0 when absent). Kept separate from ``model_weights_bytes``: streamed
    tables are never a wired commitment (GPU-pinned tables are added back)."""
    try:
        root = Path(str(model_path))
        if not root.is_dir():
            return 0
        total = 0
        for entry in root.iterdir():
            if entry.is_file() and _is_ngram_table_filename(entry.name):
                try:
                    total += entry.stat().st_size
                except OSError:
                    continue
        return total
    except Exception:
        return 0


def _memory_budget_bytes_env() -> int | None:
    """MTPLX_MEMORY_BUDGET: total RAM envelope the server was asked to fit.

    Set by the server from ``--memory-budget`` (normalized to plain bytes)
    but accepted with K/M/G/T suffixes for direct env users.
    """
    raw = os.environ.get("MTPLX_MEMORY_BUDGET")
    if raw is None or not raw.strip():
        return None
    value = _bank_bytes_from_env("MTPLX_MEMORY_BUDGET", 0)
    return value if value > 0 else None


# Loud once per process when the auto budget lands on its floor: a silently
# tiny warm cache reads as "the cache broke" (same lesson as #229/#230).
_auto_floor_announced = False


def _announce_auto_budget_floor(
    total_ram: int, model_bytes: int, surplus: int
) -> None:
    global _auto_floor_announced
    if _auto_floor_announced:
        return
    _auto_floor_announced = True
    print(
        "[mtplx] session-bank auto budget floored at "
        f"{_AUTO_BUDGET_FLOOR_BYTES / 1024**3:.1f}G: "
        f"total_ram={total_ram / 1024**3:.1f}G "
        f"model_weights={model_bytes / 1024**3:.1f}G "
        f"post-model surplus={surplus / 1024**3:.1f}G. Warm-cache capacity "
        "is minimal on this machine; longer contexts will re-prefill. "
        "Override with MTPLX_SESSION_BANK_MAX_BYTES (sizes like 4G).",
        flush=True,
    )


def _auto_session_bank_max_bytes(model_bytes: int | None) -> int | None:
    """Half of the RAM surplus left after the model weights, clamped.

    Founder ruling 2026-07-05 after the in-flight memory climb to 55 GB on a
    128 GB Mac: fine there, lethal on a 32 GB M1. The RAM cache budget scales
    with what the machine actually has left once the model is resident:
    ``0.5 * (total_ram - model_weights)``, floored at 1 GiB (below that the
    bank is pure churn) and capped at 48 GiB. Returns None when either input
    is unknown so callers fall back to the legacy tiered defaults.

    ``--memory-budget`` (MTPLX_MEMORY_BUDGET) substitutes for machine RAM in
    the surplus formula when it is tighter, so a declared envelope scales the
    whole cache stack down with one knob.
    """
    if model_bytes is None or model_bytes <= 0:
        return None
    total_ram = _detect_total_ram_bytes_for_session_bank()
    budget = _memory_budget_bytes_env()
    if budget is not None:
        total_ram = budget if total_ram is None else min(total_ram, budget)
    if total_ram is None:
        return None
    surplus = total_ram - int(model_bytes)
    if surplus <= 0:
        _announce_auto_budget_floor(total_ram, int(model_bytes), surplus)
        return _AUTO_BUDGET_FLOOR_BYTES
    budget = int(surplus * _AUTO_BUDGET_SURPLUS_FRACTION)
    if budget < _AUTO_BUDGET_FLOOR_BYTES:
        _announce_auto_budget_floor(total_ram, int(model_bytes), surplus)
    return max(_AUTO_BUDGET_FLOOR_BYTES, min(_AUTO_BUDGET_CAP_BYTES, budget))


def _is_auto_bytes_setting(raw: str | None) -> bool:
    return raw is not None and raw.strip().lower() in {"auto", "default"}


def _explicit_max_bytes_env_set() -> bool:
    raw = os.environ.get("MTPLX_SESSION_BANK_MAX_BYTES")
    return bool(raw and raw.strip()) and not _is_auto_bytes_setting(raw)


def resolve_session_bank_max_bytes(
    model_bytes: int | None = None,
    *,
    memory_plan: Any | None = None,
) -> tuple[int, bool]:
    """MTPLX_SESSION_BANK_MAX_BYTES resolution with model-aware auto sizing.

    Returns ``(max_bytes, auto_active)``. Explicit byte values keep today's
    semantics (auto_active False). In auto mode a machine memory plan
    (mtplx.memory_plan) wins when available: the bank takes everything the
    engine envelope leaves after weights and transients (its dynamic
    ceiling yields to live KV at runtime, so idle-aggressive is safe).
    Without a plan the legacy half-surplus formula applies; when nothing
    can be computed the flat default applies (auto_active False) so every
    legacy behavior stays byte-identical.
    """
    raw = os.environ.get("MTPLX_SESSION_BANK_MAX_BYTES")
    if raw is not None and raw.strip() and not _is_auto_bytes_setting(raw):
        return (
            _bank_bytes_from_env(
                "MTPLX_SESSION_BANK_MAX_BYTES", DEFAULT_MAX_BYTES
            ),
            False,
        )
    if memory_plan is not None and getattr(memory_plan, "available", False):
        return int(memory_plan.bank_idle_max_bytes), True
    auto = _auto_session_bank_max_bytes(model_bytes)
    if auto is not None:
        return auto, True
    return DEFAULT_MAX_BYTES, False


def per_session_play_ceiling_bytes(memory_plan: Any | None) -> int | None:
    """The largest one-conversation snapshot the plan can restore.

    A restore materializes the snapshot next to the banked copy, so one
    session's warm state must fit twice in the play the engine budget
    leaves after the weights and the runtime transients:
    (usable - weights - RUNTIME_TRANSIENTS) / 2. PR #496 (Dizzler7) asked
    for a flat 32 GiB so a 12 GiB deep-context snapshot (Qwen3.8-27B, Q8 KV,
    >100k tokens) stops being refused on the 8 GiB tier; a flat number is
    swap death on a 64 GB seat, this is the same ask sized by the machine:
    64 GB + 27B: 13.2 GiB; 128 GB + 27B: 37 GiB (the budget rule then
    holds it at 32); 128 GB + Flash-Next: 10.5 GiB; 48 GB + 27B: 7.2 GiB.
    None without a plan (legacy tier ceilings apply).
    """
    if memory_plan is None or not getattr(memory_plan, "available", False):
        return None
    try:
        from mtplx.memory_plan import RUNTIME_TRANSIENTS_BYTES

        usable = int(getattr(memory_plan, "usable_bytes", 0) or 0)
        weights = (
            int(getattr(memory_plan, "model_weights_bytes", 0) or 0)
            + int(getattr(memory_plan, "coarse_draft_vocab_bytes", 0) or 0)
        )
        # A tight-machine plan carries its measured margin here; every
        # other plan carries the constant, so nothing else moves.
        transients = int(
            getattr(memory_plan, "runtime_transients_bytes", RUNTIME_TRANSIENTS_BYTES)
            or RUNTIME_TRANSIENTS_BYTES
        )
    except (ImportError, TypeError, ValueError):
        return None
    if usable <= 0 or weights <= 0:
        return None
    play = usable - weights - transients
    return max(_AUTO_BUDGET_FLOOR_BYTES, play // 2)


def resolve_session_bank_per_session_bytes(
    max_bytes: int,
    *,
    auto_active: bool = True,
    memory_plan: Any | None = None,
) -> int:
    """Per-session cap resolution.

    Explicit env wins (clamped to the bank budget when the budget was
    auto-computed). In auto mode the default is 2/3 of the budget so one
    conversation cannot monopolize the whole cache, held under what the
    machine can restore: the plan's play ceiling when a memory plan is
    available (``per_session_play_ceiling_bytes``), else the RAM-tier
    ceiling; in legacy mode the RAM-tiered defaults are preserved exactly.
    """
    raw = os.environ.get("MTPLX_SESSION_BANK_PER_SESSION_BYTES")
    if raw is not None and raw.strip() and not _is_auto_bytes_setting(raw):
        parsed = _bank_bytes_from_env(
            "MTPLX_SESSION_BANK_PER_SESSION_BYTES",
            _default_per_session_max_bytes(),
        )
        return min(parsed, int(max_bytes)) if auto_active else parsed
    if auto_active:
        # 2/3 of the bank budget. The auto rule on its own RAISED the
        # admission gate on small boxes relative to the v1.0.4 flat gate
        # (64 GB Mac: 15 GiB vs 8 GiB), admitting snapshots whose
        # restore-time transient copies blow past physical RAM (#150,
        # ArthoPacini); the ceiling below is that restore copy priced by
        # the plan, or the RAM tier (8 GiB below 96 GiB RAM, 24 GiB above)
        # when there is no plan. Oversized snapshots still get the live-ref
        # lease fallback, so warm reuse survives the clamp.
        auto_cap = max(_AUTO_BUDGET_FLOOR_BYTES, int(max_bytes) * 2 // 3)
        ceiling = per_session_play_ceiling_bytes(memory_plan)
        if ceiling is None:
            ceiling = _default_per_session_max_bytes()
        return min(auto_cap, ceiling)
    return _default_per_session_max_bytes()


def _session_bank_per_session_max_bytes() -> int:
    raw = os.environ.get("MTPLX_SESSION_BANK_PER_SESSION_BYTES")
    default = _default_per_session_max_bytes()
    if raw is None:
        return default
    return _bank_bytes_from_env("MTPLX_SESSION_BANK_PER_SESSION_BYTES", default)


@dataclass
class BoundarySnapshot:
    kind: str
    token_len: int
    token_hash: str
    created_at_s: float = field(default_factory=time.time)
    bank_token_hash: str | None = None
    nbytes: int = 0
    snapshot_epoch: int = 0


@dataclass
class EngineSessionCommit:
    committed: bool
    reason: str
    prefix_len: int


def token_hash_short(token_ids: list[int] | tuple[int, ...]) -> str:
    return hashlib.sha256(token_id_bytes(token_ids)).hexdigest()[:16]


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


IMPLICIT_SESSION_SOURCES = frozenset(
    {"longest_prefix", "pending_postcommit_near_prefix", "common_prefix_reuse", "vision_bank_prefix"}
)


# x-claude-code-request-class values that are the conversation itself (see
# EngineSessionManager._claude_code_side_request).
_CLAUDE_CODE_CONVERSATION_REQUEST_CLASSES = frozenset(
    {"main", "subagent", "workflow", "compaction"}
)


# The headers a client names its conversation in, the most exact one first.
SESSION_HEADERS = (
    "x-mtplx-session-id",
    # OpenCode since 2.1: the session's own id. The affinity headers below carry the parent's for a
    # subagent and the source's for a fork, so that they share a provider's prompt cache.
    "x-opencode-session-id",
    # OpenCode's V1 request path stamps both of these with its own session id on every request
    # (session/llm/request.ts). Trusting the client's stable id beats prompt-prefix inference when the
    # client rewrites history mid-loop (2026-08-01 live session: on-wire prompt shrank at r4/r8/r9 and
    # prefix identity churned).
    "x-session-affinity",
    "x-session-id",
    # Claude Code (CLI and Agent SDK) stamps every /v1/messages request with its session id; without it a
    # Claude Code agent is found by prompt inference only, which loses the session when the agent compacts
    # its history.
    "x-claude-code-session-id",
    "x-openwebui-chat-id",
    "x-openwebui-user-id",
)
# How a request was found that reads a conversation and does not continue it: it waits for the turn that is
# running and for the conversation's last commit, restores its thinking and its saved state, and then runs on a
# session of its own, so the conversation keeps its session whichever of the two comes first.
READS_ALONG_SOURCE = "opencode_side_request"


# OpenCode 2.x stamps the conversation's id on every request of a session. These kinds, passed by MTPLX's
# plugin as x-mtplx-request-kind, do not continue it. A title is sent beside each turn: on 3 Nov it took
# the conversation's session first, and the user's 18,348-token turn was refused and re-read 9,465 tokens.
# A summary ("compaction") is written in the background while the agent goes on, since 2.4 by default, and
# "generate" answers a plugin's question about the conversation: both read its history and leave it as it
# is. Only OpenCode's own word counts. An agent with a short system prompt has generated reasoning inside
# its first 4,096 committed tokens, which the resent history does not carry, so a comparison of prompts
# would move a real follow-up off its own session.
_OPENCODE_SIDE_REQUEST_KINDS = frozenset({"title", "compaction", "generate"})


def _is_opencode_request(lowered_headers: Mapping[str, Any]) -> bool:
    """Per-request evidence that OpenCode sent this request."""
    if str(lowered_headers.get("x-mtplx-client") or "").strip().lower() == "opencode":
        return True
    if any(str(key).startswith("x-opencode-") for key in lowered_headers):
        return True
    return "opencode" in str(lowered_headers.get("user-agent") or "").lower()


def _claude_code_session_id(session_id: str, lowered_headers: Mapping[str, Any]) -> str:
    """Give each Claude Code subagent its own session.

    Subagent requests carry the parent's x-claude-code-session-id plus their
    own x-claude-code-agent-id (claude-cli 2.1.287); the parent's requests
    carry no agent id. A subagent is a separate conversation, so sharing the
    parent's session would move the parent's cached frontier to the
    subagent's history.
    """
    agent_id = str(lowered_headers.get("x-claude-code-agent-id") or "").strip()
    return f"{session_id}{AGENT_SESSION}{agent_id}" if agent_id else session_id


def _opencode_session_id(session_id: str, lowered_headers: Mapping[str, Any]) -> str:
    """An OpenCode subagent's session, named with the chat it works for."""
    parent = str(
        lowered_headers.get("x-opencode-parent-session-id") or lowered_headers.get("x-parent-session-id") or ""
    ).strip()
    return f"{parent}{AGENT_SESSION}{session_id}" if parent not in ("", session_id) else session_id


def sessions_named_in(lowered_headers: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    """The conversations these headers name, each with its header."""
    for key in SESSION_HEADERS:
        session_id = str(lowered_headers.get(key) or "").strip()
        if not session_id:
            continue
        if key == "x-claude-code-session-id":
            session_id = _claude_code_session_id(session_id, lowered_headers)
        elif _is_opencode_request(lowered_headers):
            session_id = _opencode_session_id(session_id, lowered_headers)
        yield session_id, key

# common_prefix_reuse thresholds: adopt an existing session's identity when
# no exact prefix matches but a session shares at least this much committed
# prefix with the incoming prompt. Two unrelated conversations essentially
# never share 4K+ identical leading tokens (system prompt + tool contract +
# early history), while one mutated conversation (compaction flip, edit
# rewrite — the 2026-07-20 chess session rotated through SIX anon ids and
# quadrupled the RAM bank to 25.9 GB) always does.
_COMMON_PREFIX_REUSE_MIN_TOKENS = 4096
_COMMON_PREFIX_REUSE_MIN_FRACTION = 0.25
_COMMON_PREFIX_PROBE_TOKENS = 64
# Shifted-preamble recovery and large auxiliary pooling for Claude Code:
# - When a continuing main conversation shifts early preamble tokens (e.g. a
#   mid-session model/effort switch) without x-claude-code-request-class,
#   shift-invariant 16-token chunk overlap over both the opening 512-token
#   instruction head (>= 50%) and committed[:4096] (>= 75%), plus post-preamble
#   conversation-body continuity (>= 25%, min 4 of 64 sampled chunks past token
#   4096) once committed >= 8192, keeps it on the named session in-place while
#   blocking unheadered subagents that only share the tool-schema tail.
# - Large (>= 4096-token) toolless or explicit auxiliary side calls pool onto
#   one deterministic `<sid>::aux` slot instead of minting per-call anon clones.
_CLAUDE_CODE_PREAMBLE_SHIFT_CHUNK_TOKENS = 16
_CLAUDE_CODE_PREAMBLE_SHIFT_MIN_OVERLAP = 0.75
_CLAUDE_CODE_PREAMBLE_HEAD_TOKENS = 512
_CLAUDE_CODE_PREAMBLE_HEAD_MIN_OVERLAP = 0.50
_CLAUDE_CODE_PREAMBLE_BODY_PROBES = 64
_CLAUDE_CODE_PREAMBLE_BODY_MIN_FRACTION = 0.25
_CLAUDE_CODE_PREAMBLE_BODY_MIN_MATCHES = 4
_CLAUDE_CODE_AUX_POOL_MIN_TOKENS = _COMMON_PREFIX_REUSE_MIN_TOKENS
# Turn-boundary reuse (#446): a live session's committed stream carries the
# reasoning it streamed, and clients resend the history without it, so a
# resent conversation's raw common prefix always ends where one of the
# session's turns started generating. The fraction rule above shrinks that
# match below its threshold as the conversation grows (22,437 shared tokens
# passed at 89k and failed at 112k in the #446 chain), forking the identity
# and dropping the restore to a 2,048-token block. A shared prefix of at
# least the minimum that lands on a recorded turn prompt length (up to the
# probe window past it, for templates whose generation-prompt tail the
# rendered history repeats) is that conversation's own signature at any length.
_TURN_PROMPT_LENS_MAX = 256
# Below the floor a match that ends on a turn's prompt is not a signature yet:
# two conversations that open with the same system prompt and user message
# share exactly that. A match that runs this far into the tokens the session
# generated is one: the model's own answer, resent by the client. Hermes sends
# no session id and re-serializes its tool calls, so its tool-result turn left
# the generated stream 63 tokens into the answer at 4,087 shared tokens; it
# became a new session, and the turn re-read the model's 345-token answer.
_GENERATED_TURN_MATCH_MIN_TOKENS = 16


def _common_prefix_reuse_threshold(prompt_len: int) -> int:
    return max(
        _COMMON_PREFIX_REUSE_MIN_TOKENS,
        int(int(prompt_len) * _COMMON_PREFIX_REUSE_MIN_FRACTION),
    )


def _new_anon_session_id() -> str:
    return f"anon-{secrets.token_hex(8)}"


def unmatched_image_history(committed: tuple[int, ...], matched: int) -> bool:
    """A shared text preamble permits a bank read, never a write over other pixels."""
    # Surrogates sort above all vocabulary ids. Keep ordinary text resolution
    # independent of MLX and avoid a Python call for every token of a long turn.
    largest = max(committed[matched:], default=0)
    if largest < 1 << 32:
        return False
    from .vision.splice import is_image_key

    return is_image_key(largest)


def _message_role(message: Any) -> str:
    if isinstance(message, Mapping):
        return str(message.get("role", ""))
    return str(getattr(message, "role", ""))


def _message_content(message: Any) -> str:
    if isinstance(message, Mapping):
        value = message.get("content", "")
    else:
        value = getattr(message, "content", "")
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, Mapping):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(value)


def system_prompt_hash(messages: list[Any]) -> str | None:
    for message in messages:
        if _message_role(message) in {"system", "developer"}:
            return hash_text(_message_content(message))
    return None


def is_no_history_shape(messages: list[Any]) -> bool:
    roles = [_message_role(message) for message in messages if _message_role(message)]
    return roles in (["system", "user"], ["developer", "user"])


def is_background_request(
    *,
    messages: list[Any],
    max_tokens: int | None,
    headers: Mapping[str, str] | None = None,
    metadata: Mapping[str, Any] | None = None,
    main_system_hash: str | None = None,
) -> bool:
    if max_tokens is None or int(max_tokens) > 48:
        return False
    headers = headers or {}
    metadata = metadata or {}
    header_task = ""
    for key, value in headers.items():
        if key.lower() == "x-openwebui-task":
            header_task = str(value)
            break
    metadata_task = str(metadata.get("task") or metadata.get("openwebui_task") or "")
    current_system_hash = system_prompt_hash(messages)
    # A system-prompt mismatch only infers a background task for the task
    # shape itself: one system prompt plus one user turn, which is what an
    # unmarked title/tags job looks like. A short-answer turn that continues
    # a conversation (assistant history present) is foreground work from a
    # second client and must keep its session — issue #454: every
    # conversation after the first ran sessionless, re-prefilling every
    # turn, because its 30-token answers matched this heuristic.
    system_mismatch = (
        main_system_hash is not None
        and current_system_hash is not None
        and current_system_hash != main_system_hash
        and is_no_history_shape(messages)
    )
    return bool(header_task or metadata_task or system_mismatch)


_DEFAULT_POSTCOMMIT_WAIT_TIMEOUT_S = 8.0
_DEFAULT_NEAR_PREFIX_MAX_TOKEN_GAP = 8
_DEFAULT_NEAR_PREFIX_MIN_MATCH_TOKENS = 64
_DEFAULT_PREFIX_BLOCK_SIZE = DEFAULT_PREFIX_BLOCK_SIZE
_DEFAULT_BLOCK_PREFIX_MIN_MATCH_TOKENS = DEFAULT_BLOCK_PREFIX_MIN_MATCH_TOKENS


_DEFAULT_POSTCOMMIT_ARRIVAL_WAIT_S = 0.6


def _postcommit_arrival_wait_s() -> float:
    """Read MTPLX_POSTCOMMIT_ARRIVAL_WAIT_S from the environment.

    Bounded window a new same-session request grants an already-RUNNING
    canonical postcommit before aborting it (B', 2026-08-06). Defaults to
    0.6s. Values <= 0 restore the exact 2026-07-17 immediate-abort
    behavior. Bad values fall back to the default.
    """
    raw = os.environ.get("MTPLX_POSTCOMMIT_ARRIVAL_WAIT_S")
    if raw is None or not str(raw).strip():
        return _DEFAULT_POSTCOMMIT_ARRIVAL_WAIT_S
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return _DEFAULT_POSTCOMMIT_ARRIVAL_WAIT_S
    if not math.isfinite(value):
        # NaN would read as "disabled" and +inf would defeat the bounded
        # policy entirely; both are configuration mistakes, not intents.
        return _DEFAULT_POSTCOMMIT_ARRIVAL_WAIT_S
    return value if value > 0.0 else 0.0


def _marathon_postcommit_protect_tokens() -> int:
    """MTPLX_POSTCOMMIT_MARATHON_PROTECT_TOKENS: 0 (default) disables.

    A marathon turn's postcommit (50k+ tokens of think interior to render
    and commit) can never finish inside the standard 0.6s arrival window
    under continuous agent pressure — each next turn aborts it, the retry
    queue starves, and the eventual cost is a multi-10k-token warm
    re-prefill (measured: an 18,011-token, 79s TTFT wall after a 54k-think
    turn, 2026-08-22 chess gauntlet). When set (>0), a pending postcommit
    whose token_count meets the threshold is granted the marathon wait
    below instead of the standard window. Off by default: the tradeoff
    (next-turn TTFB vs the re-prefill wall) is a product decision.

    Since #432 the same threshold also guards the CROSS-session admission
    sweep (EngineSessionManager.abort_cross_session_postcommits), where the
    reported cost of ignoring it was worse: a 130-token vision request from
    a second session killed a 200k commit and bought a 316s re-prefill.
    """
    raw = os.environ.get("MTPLX_POSTCOMMIT_MARATHON_PROTECT_TOKENS")
    if raw is None or not str(raw).strip():
        return 0
    try:
        value = int(float(raw))
    except (TypeError, ValueError):
        return 0
    return max(0, value)


def _marathon_postcommit_wait_s() -> float:
    """MTPLX_POSTCOMMIT_MARATHON_WAIT_S: escalated wait cap (default 30s).

    Bounded on purpose — a wedged commit must still lose to the foreground
    eventually; 30s covers the measured marathon commit times with margin
    while staying far below the re-prefill wall it prevents.

    #432 reuses this as the cross-session grace as well, so operators tune
    one bound rather than two. The cross-session window is spent once per
    landed commit, not once per arrival or per retry record; see
    EngineSession.cross_session_postcommit_protection.
    """
    raw = os.environ.get("MTPLX_POSTCOMMIT_MARATHON_WAIT_S")
    if raw is None or not str(raw).strip():
        return 30.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 30.0
    if not math.isfinite(value) or value <= 0.0:
        return 30.0
    return value


_DEFAULT_CANCELLED_HOLDER_HANDOFF_WAIT_S = 30.0
_CANCELLED_HOLDER_HANDOFF_POLL_S = 0.02
# Longest a request waits for a memory release that holds its session's
# slot. The release evicts that one session's RAM entries (dictionary work
# and dropped references, milliseconds) and lets go; the bound only stops a
# request from waiting forever on a release that never returns.
_RELEASE_HOLD_WAIT_S = 5.0


def _cancelled_holder_handoff_wait_s() -> float:
    """MTPLX_SESSION_CANCEL_HANDOFF_WAIT_S: how long a request for an
    explicitly named session waits for a generation that has ALREADY been
    cancelled to let go of that session. Default 30 s; past it, or with
    ``0``, the request runs on a fresh session.

    Stop, then send again, is one client talking to one conversation: the
    engine notices the cancel at its next decode round or prefill chunk
    boundary, so for that long the old generation still holds the session.
    The native app used to
    sidestep the question by giving the conversation a new session id after
    every Stop, and a new id is a session with no committed stream and no
    restore (2026-09-20: a 26,294 token prompt prefilled again, 24.5 s to
    the first token). It now keeps the conversation's id, so the follow-up
    can arrive inside that window and must be handed the session, not a new
    one. The bound is one prefill chunk at long context with margin; a
    holder that has not been cancelled is never waited for.
    """
    raw = os.environ.get("MTPLX_SESSION_CANCEL_HANDOFF_WAIT_S")
    if raw is None or not str(raw).strip():
        return _DEFAULT_CANCELLED_HOLDER_HANDOFF_WAIT_S
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return _DEFAULT_CANCELLED_HOLDER_HANDOFF_WAIT_S
    if not math.isfinite(value):
        return _DEFAULT_CANCELLED_HOLDER_HANDOFF_WAIT_S
    return max(0.0, value)


_DEFAULT_POSTCOMMIT_WAIT_STALL_S = 15.0
_DEFAULT_POSTCOMMIT_WAIT_CEILING_S = 600.0


def _collapse_pad_runs(token_ids: Sequence[int], pad_id: int | None) -> tuple[int, ...]:
    """``token_ids`` with every run of ``pad_id`` reduced to one token: an
    image prompt in the text view, whether or not its images were expanded."""

    if pad_id is None:
        return tuple(int(token) for token in token_ids)
    out: list[int] = []
    previous_pad = False
    for token in token_ids:
        token = int(token)
        is_pad = token == pad_id
        if not (is_pad and previous_pad):
            out.append(token)
        previous_pad = is_pad
    return tuple(out)


def _postcommit_adoption_enabled() -> bool:
    """``MTPLX_POSTCOMMIT_ADOPTION`` (on by default; 0 restores the bounded
    arrival window for every running job).

    A same-session request whose prompt starts with the running end-of-turn
    job's target waits for the job while it keeps reaching chunk boundaries
    instead of aborting it after the arrival window: the job's remaining work
    is a subset of what the request would read itself. At a thinking-on user
    turn boundary the template drops the previous turn's thinking and the job
    is re-reading exactly the next prompt's history (17 Nov, founder's Pi task
    on the 35B: both turn boundaries aborted such a job 2.5 s in and re-read
    12,245 and 19,832 tokens, first text 4.85 s and 8.08 s).
    """

    raw = str(os.environ.get("MTPLX_POSTCOMMIT_ADOPTION", "1")).strip().lower()
    return raw not in {"0", "false", "off", "no"}


def _postcommit_wait_stall_s() -> float:
    """MTPLX_POSTCOMMIT_WAIT_STALL_S: heartbeat gap that means "wedged".

    A postcommit prefill stamps the record at every chunk boundary; a 2048
    token chunk is a few seconds even under memory pressure, so a job silent
    for this long is not making progress and the waiter aborts it. Default
    15 s. Values <= 0 disable the progress extension (the bounded wait then
    aborts at its timeout exactly as before 2026-09-03).
    """
    raw = os.environ.get("MTPLX_POSTCOMMIT_WAIT_STALL_S")
    if raw is None or not str(raw).strip():
        return _DEFAULT_POSTCOMMIT_WAIT_STALL_S
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return _DEFAULT_POSTCOMMIT_WAIT_STALL_S
    if not math.isfinite(value):
        return _DEFAULT_POSTCOMMIT_WAIT_STALL_S
    return value if value > 0.0 else 0.0


def _postcommit_wait_ceiling_s() -> float:
    """MTPLX_POSTCOMMIT_WAIT_CEILING_S: absolute cap on a progress-extended wait."""
    raw = os.environ.get("MTPLX_POSTCOMMIT_WAIT_CEILING_S")
    if raw is None or not str(raw).strip():
        return _DEFAULT_POSTCOMMIT_WAIT_CEILING_S
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return _DEFAULT_POSTCOMMIT_WAIT_CEILING_S
    if not math.isfinite(value) or value <= 0.0:
        return _DEFAULT_POSTCOMMIT_WAIT_CEILING_S
    return value


def _wait_while_progressing(future: Any, record: Any, *, timeout_s: float) -> None:
    """``future.result`` with a progress-gated extension past ``timeout_s``.

    The bounded wait exists so a same-session request can pick up the
    previous turn's committed state instead of re-prefilling it. When the
    bound expires while the job is still prefilling, aborting is the worst
    of both worlds: the partial prefill is thrown away and the request then
    redoes the same tokens from scratch (2026-09-03 founder session: 30 s
    waited, job aborted at ~75%, 38 s re-prefill on top -- 68 s of dead air
    for a state the engine held in memory 120 ms earlier). The postcommit's
    remaining work IS the request's own alternative, so a job that keeps
    reaching chunk boundaries is waited for; only a job silent for
    ``stall_s`` (or one that never started) is abandoned at the bound. The
    absolute ceiling keeps a heartbeating-but-endless job from pinning a
    request forever.

    Raises TimeoutError when the wait is abandoned (same contract as
    ``future.result(timeout=...)``), so the caller's abort path is unchanged.
    """

    stall_s = _postcommit_wait_stall_s()
    ceiling_s = max(float(timeout_s), _postcommit_wait_ceiling_s())
    deadline = time.monotonic() + float(timeout_s)
    hard_deadline = time.monotonic() + ceiling_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError("postcommit wait bound reached")
        try:
            future.result(timeout=remaining)
            return
        except TimeoutError:
            pass
        except BaseException:
            raise
        if stall_s <= 0.0:
            raise TimeoutError("postcommit wait bound reached")
        started = getattr(record, "started_at_s", None) is not None
        progressing = getattr(record, "progressing", None)
        if not started or not callable(progressing) or not progressing(stall_s=stall_s):
            raise TimeoutError("postcommit wait bound reached; job not progressing")
        if time.monotonic() >= hard_deadline:
            raise TimeoutError("postcommit wait ceiling reached")
        # Still prefilling: grant another slice, never longer than the stall
        # window, so a job that stops mid-slice is caught within stall_s.
        deadline = min(hard_deadline, time.monotonic() + stall_s)


def _postcommit_wait_timeout_s() -> float:
    """Read MTPLX_POSTCOMMIT_WAIT_TIMEOUT_S from the environment.

    Defaults to 8s. Values <= 0 disable the wait (returns 0.0). Bad values
    fall back to the default so a typo does not leave the server hanging.
    """
    raw = os.environ.get("MTPLX_POSTCOMMIT_WAIT_TIMEOUT_S")
    if raw is None:
        return _DEFAULT_POSTCOMMIT_WAIT_TIMEOUT_S
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return _DEFAULT_POSTCOMMIT_WAIT_TIMEOUT_S
    if value < 0:
        return 0.0
    return value


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return max(int(minimum), value)


def _near_prefix_max_token_gap() -> int:
    return _env_int(
        "MTPLX_SESSION_NEAR_PREFIX_MAX_TOKEN_GAP",
        _DEFAULT_NEAR_PREFIX_MAX_TOKEN_GAP,
        minimum=0,
    )


def _near_prefix_min_match_tokens() -> int:
    return _env_int(
        "MTPLX_SESSION_NEAR_PREFIX_MIN_MATCH_TOKENS",
        _DEFAULT_NEAR_PREFIX_MIN_MATCH_TOKENS,
        minimum=1,
    )


def _block_prefix_restore_enabled() -> bool:
    """The single parse of ``MTPLX_SESSION_BLOCK_PREFIX_RESTORE`` (default ON).

    Shared by :mod:`mtplx.generation`, :mod:`mtplx.session_bank` and the
    server so one spelling cannot mean ON in the decode loop and OFF in the
    cold tier.
    """

    return block_prefix_restore_enabled()


def _prefix_block_size() -> int:
    return _env_int(
        "MTPLX_SESSION_PREFIX_BLOCK_SIZE",
        _DEFAULT_PREFIX_BLOCK_SIZE,
        minimum=1,
    )


def _block_prefix_min_match_tokens() -> int:
    return _env_int(
        "MTPLX_SESSION_BLOCK_PREFIX_MIN_MATCH_TOKENS",
        _DEFAULT_BLOCK_PREFIX_MIN_MATCH_TOKENS,
        minimum=1,
    )


@dataclass
class PendingPostcommit:
    """Best-effort SessionBank maintenance currently tied to a session.

    The future remains the compatibility surface; this record adds the
    information needed to make idle maintenance cancellable and observable.
    """

    future: Any
    abort_event: Event = field(default_factory=Event)
    reason: str = "postcommit"
    token_count: int = 0
    created_at_s: float = field(default_factory=time.time)
    started_at_s: float | None = None
    finished_at_s: float | None = None
    last_outcome: dict[str, Any] | None = None
    last_abort_reason: str | None = None
    #: Monotonic stamp of the job's last chunk boundary (its abort check
    #: doubles as the heartbeat). A waiter reads it to tell a job that is
    #: still prefilling from one that is wedged.
    last_progress_mono_s: float | None = None
    progress_ticks: int = 0
    #: The prompt prefix the job builds a state for, in the text view (one pad
    #: token per image, as a request is encoded before its images expand), and
    #: the image pad token that view collapses. Set once the job has rendered
    #: the history (``note_target``).
    target_ids: tuple[int, ...] | None = None
    target_pad_id: int | None = None
    #: True while a same-session request waits for this job because its prompt
    #: starts with the job's target: the job's remaining work is that
    #: request's own, so the job does not yield to it.
    adopted: bool = False

    def note_target(self, token_ids: Sequence[int], *, image_pad_token_id: int | None = None) -> None:
        self.target_pad_id = None if image_pad_token_id is None else int(image_pad_token_id)
        self.target_ids = _collapse_pad_runs(token_ids, self.target_pad_id)

    def builds_prefix_of(self, prompt_ids: Sequence[int] | None) -> bool:
        """Whether ``prompt_ids`` starts with the state this job is building
        (compared in the text view, so a request's images may be expanded or
        not). A different image at the same place compares equal here; the
        restore that follows is keyed by image content and simply does not
        use the job's entry then."""

        target = self.target_ids
        if not target or prompt_ids is None:
            return False
        if self.target_pad_id is None:
            if len(prompt_ids) < len(target):
                return False
            return tuple(int(token) for token in prompt_ids[: len(target)]) == target
        prompt = _collapse_pad_runs(prompt_ids, self.target_pad_id)
        return len(prompt) >= len(target) and prompt[: len(target)] == target

    def mark_started(self) -> None:
        if self.started_at_s is None:
            self.started_at_s = time.time()
            self.last_progress_mono_s = time.monotonic()

    def note_progress(self) -> None:
        self.last_progress_mono_s = time.monotonic()
        self.progress_ticks += 1

    def progressing(self, *, stall_s: float) -> bool:
        """Whether the job reached a chunk boundary within ``stall_s``.

        The start stamp alone is not progress: a job that never reaches its
        first chunk boundary inside the caller's bound is abandoned there
        exactly as before, so a wedged render/tokenize phase cannot borrow
        the stall window.
        """
        stamp = self.last_progress_mono_s
        if stamp is None or self.progress_ticks <= 0:
            return False
        return (time.monotonic() - float(stamp)) <= float(stall_s)

    def mark_finished(self, outcome: dict[str, Any] | None = None) -> None:
        self.finished_at_s = time.time()
        if outcome is not None:
            self.last_outcome = outcome

    def abort(self, reason: str) -> bool:
        self.last_abort_reason = str(reason)
        self.abort_event.set()
        cancel = getattr(self.future, "cancel", None)
        if callable(cancel):
            try:
                return bool(cancel())
            except BaseException:
                return False
        return False

    def update_token_count(self, token_count: int) -> None:
        try:
            self.token_count = max(0, int(token_count))
        except (TypeError, ValueError):
            self.token_count = 0

    def to_admin_dict(self) -> dict[str, Any]:
        now = time.time()
        future = self.future
        return {
            "active": bool(future is not None and not getattr(future, "done", lambda: False)()),
            "reason": self.reason,
            "token_count": int(self.token_count),
            "age_s": max(0.0, now - float(self.created_at_s)),
            "created_at_s": self.created_at_s,
            "started_at_s": self.started_at_s,
            "finished_at_s": self.finished_at_s,
            "abort_requested": self.abort_event.is_set(),
            "last_abort_reason": self.last_abort_reason,
            "last_outcome": self.last_outcome,
        }


class EngineSession:
    def __init__(self, session_id: str, *, idle_ttl_s: float = DEFAULT_IDLE_TTL_S) -> None:
        self.session_id = str(session_id)
        self.idle_ttl_s = float(idle_ttl_s)
        self.created_at_s = time.time()
        self.last_access_s = self.created_at_s
        self.committed_token_ids: tuple[int, ...] = ()
        # The prompt of the newest turn, from the moment the turn is given this session. A client has the last
        # frame of a streamed answer before the turn commits, so its next request can come while
        # ``committed_token_ids`` is a turn behind, or still empty.
        self.turn_prompt_ids: tuple[int, ...] = ()
        self.boundaries: list[BoundarySnapshot] = []
        # Prompt lengths of the turns this session generated from; the
        # resolver's turn-boundary reuse (#446) reads them.
        self.turn_prompt_lens: list[int] = []
        # Where each of those turns' generated tokens ended (prompt length ->
        # committed length): a client's rendering of a turn can diverge from
        # what this session generated anywhere inside it (#624).
        self.turn_generated_ends: dict[int, int] = {}
        self.in_flight = False
        self.in_flight_started_s: float | None = None
        self.last_commit_s: float | None = None
        self.last_finish_reason: str | None = None
        self.last_cache_miss_reason: str | None = CacheMissReason.NEW_SESSION.value
        self.last_restore_mode: str = "cold"
        self.bytes_estimate = 0
        self.revision = 0
        self._lock = Lock()
        # Odd while a memory release holds ``_lock`` (begin_release_hold):
        # a request that finds the slot taken by a release waits for it
        # instead of reporting the session busy. ``_release_guard`` makes
        # taking or giving back the slot and publishing the sequence one
        # step: a request that tried the slot in between read an even
        # sequence with the slot taken and reported busy (the review of
        # 9c96dd9c).
        self._release_seq = 0
        self._release_guard = Lock()
        self.release_held = False
        # The cancel signal of the generation that holds ``_lock`` (or held
        # it last). Written only by the thread that has just taken the lock
        # and never cleared on release, so a waiter that failed to take the
        # lock always reads the signal of a holder that exists. See
        # ``wait_for_cancelled_holder``.
        self._holder_cancel_event: Any | None = None
        # Set while no turn runs here (``wait_for_running_turn``).
        self._no_turn_runs = Event()
        self._no_turn_runs.set()
        # Last handoff from a cancelled generation, for the admin view.
        self.last_cancel_handoff: dict[str, Any] | None = None
        # Reference to the most recent postcommit work scheduled for this
        # session. The next request in this session waits briefly on this
        # before acquiring the session lock so the SessionBank entry is
        # available when its prefix lookup runs - avoiding the cold-prefill
        # cascade documented in PR #34. Always written/read while NOT holding
        # the session lock to preserve the no-deadlock ordering. Type kept as
        # Any to avoid pulling concurrent.futures into hot import paths.
        self._pending_postcommit: PendingPostcommit | None = None
        # Per-session lock guarding `pending_postcommit` reads/writes. This is
        # SEPARATE from `_lock` (the generation slot) so that
        # `wait_for_pending_postcommit` can serialize access to the future
        # field without ever contending with the foreground/in-flight lock,
        # preserving the no-deadlock ordering callers rely on. The lock is
        # only held while reading or mutating `pending_postcommit` itself,
        # never while awaiting on the future.
        self._postcommit_lock = Lock()
        # Last wait outcome, exposed via to_admin_dict for the metrics endpoint.
        self.last_postcommit_wait: dict[str, Any] | None = None
        self.last_postcommit_outcome: dict[str, Any] | None = None
        # Monotonic deadline for cross-session marathon protection (#432).
        # Armed on the first protected admission sweep and cleared only when
        # a postcommit actually lands, so the whole abort/re-arm chain shares
        # one bounded grace instead of one per record. See
        # `cross_session_postcommit_protection`.
        self._cross_session_protect_deadline_s: float | None = None
        # The previous streamed turn's tail: its terminal frame went out at
        # the last token and its generation-final commit (then the prompt
        # prefix and the idle postcommit's scheduling) is still running on
        # the stream worker, which holds this session's generation slot
        # until it is done. The next request of this session waits for it
        # before it reads the session (begin/end/wait_for_response_tail).
        self._response_tail: Event | None = None
        self.last_response_tail: dict[str, Any] | None = None

    @property
    def pending_postcommit(self) -> Any:
        record = self._pending_postcommit
        return None if record is None else record.future

    @pending_postcommit.setter
    def pending_postcommit(self, future: Any) -> None:
        if future is None:
            self._pending_postcommit = None
        elif isinstance(future, PendingPostcommit):
            self._pending_postcommit = future
        else:
            self._pending_postcommit = PendingPostcommit(future=future)

    @property
    def prefix_len(self) -> int:
        return len(self.committed_token_ids)

    def committed_hash(self) -> str:
        """Short hash of the committed stream, read off the boundary its
        commit recorded instead of hashing the whole stream again."""
        tokens = self.committed_token_ids
        newest = self.boundaries[-1] if self.boundaries else None
        if newest is not None and newest.token_len == len(tokens):
            return newest.token_hash
        return token_hash_short(tokens)

    def touch(self) -> None:
        self.last_access_s = time.time()

    def is_stale(self, *, now_s: float | None = None) -> bool:
        now = time.time() if now_s is None else float(now_s)
        return now - self.last_access_s > self.idle_ttl_s

    def set_pending_postcommit(
        self,
        future: Any,
        *,
        abort_event: Event | None = None,
        reason: str = "postcommit",
        token_count: int = 0,
    ) -> PendingPostcommit:
        """Record a reference to in-flight postcommit work for this session.

        The next request in this session calls wait_for_pending_postcommit()
        before acquiring the session lock so the prior turn's SessionBank
        entry is visible at lookup time. Older references are dropped on each
        new commit; only the most recent matters for the next turn's lookup.

        The write is guarded by `_postcommit_lock` so it cannot race with a
        concurrent `wait_for_pending_postcommit` reading the field.
        """
        record = (
            future
            if isinstance(future, PendingPostcommit)
            else PendingPostcommit(
                future=future,
                abort_event=abort_event or Event(),
                reason=str(reason or "postcommit"),
                token_count=max(0, int(token_count or 0)),
            )
        )
        with self._postcommit_lock:
            self._pending_postcommit = record
        return record

    def has_pending_postcommit(self) -> bool:
        with self._postcommit_lock:
            return self._pending_postcommit is not None

    def pending_postcommit_token_count(self) -> int:
        """Token count of the in-flight postcommit, 0 when none or unknown."""
        with self._postcommit_lock:
            record = self._pending_postcommit
            return 0 if record is None else int(record.token_count or 0)

    def pending_postcommit_admin(self) -> dict[str, Any] | None:
        with self._postcommit_lock:
            record = self._pending_postcommit
            if record is None:
                return None
            return record.to_admin_dict()

    def cross_session_postcommit_protection(
        self,
        *,
        protect_tokens: int,
        grace_s: float,
    ) -> dict[str, Any] | None:
        """Should this session's pending postcommit survive a foreign request?

        Returns None when the caller must abort exactly as before (no
        pending record, protection disabled, commit below the threshold, or
        the grace already spent). Returns a grant dict when the commit is
        marathon-sized and still inside its grace window.

        Issue #432: `MTPLX_POSTCOMMIT_MARATHON_PROTECT_TOKENS` guarded only
        the same-session arrival path, so a 130-token vision request from
        another session killed a 200k-token commit at admission and the deep
        session then paid a 316s full re-prefill. The docstring rationale for
        the unconditional abort prices the arriving request's TTFT but not
        the destroyed checkpoint.

        THE BOUND: the deadline is armed once, on the first protected sweep,
        and is NOT refreshed by later arrivals. It is cleared only by a
        postcommit that actually lands (`finish_pending_postcommit` with a
        stored outcome). An aborted commit re-arms with a fresh record up to
        16 times, so a per-record deadline would multiply the grace by the
        retry chain; keying it to the session caps total cross-session
        protection at one `grace_s` window (default 30s, the same
        `MTPLX_POSTCOMMIT_MARATHON_WAIT_S` bound the same-session path uses)
        per landed commit. Past the deadline the foreground wins every time,
        so a wedged commit cannot starve other sessions.
        """
        if protect_tokens <= 0 or grace_s <= 0.0:
            return None
        with self._postcommit_lock:
            record = self._pending_postcommit
            if record is None:
                return None
            try:
                token_count = int(getattr(record, "token_count", 0) or 0)
            except (TypeError, ValueError):
                token_count = 0
            if token_count < protect_tokens:
                return None
            now = time.monotonic()
            deadline = self._cross_session_protect_deadline_s
            if deadline is None:
                deadline = now + float(grace_s)
                self._cross_session_protect_deadline_s = deadline
            if now >= deadline:
                return None
            remaining_s = deadline - now
        return {
            "session_id": self.session_id,
            "token_count": token_count,
            "protect_tokens": int(protect_tokens),
            "grace_s": float(grace_s),
            "grace_remaining_s": round(remaining_s, 3),
        }

    def abort_pending_postcommit(self, reason: str) -> dict[str, Any]:
        with self._postcommit_lock:
            record = self._pending_postcommit
        if record is None:
            return {"aborted": False, "reason": "no_pending"}
        cancelled = record.abort(reason)
        if cancelled:
            # Cancelled before it started: the scheduler skips the job, so it
            # never finishes its own record. Left here, the record read as
            # pending for the session's life and every later admission
            # aborted it again (#640: "count": 262 such records per request).
            self.finish_pending_postcommit(
                record,
                {"stored": False, "mode": "cancelled_before_start", "reason": str(reason)},
            )
        return {
            "aborted": True,
            "reason": str(reason),
            "future_cancelled": bool(cancelled),
        }

    def finish_pending_postcommit(
        self,
        record: PendingPostcommit,
        outcome: dict[str, Any] | None = None,
    ) -> None:
        if record is None:
            return
        record.mark_finished(outcome)
        if outcome is not None:
            self.last_postcommit_outcome = outcome
        landed = bool((outcome or {}).get("stored"))
        with self._postcommit_lock:
            if self._pending_postcommit is record:
                self._pending_postcommit = None
            if landed:
                # A landed commit re-arms the cross-session marathon grace
                # (#432). Aborted/abandoned outcomes deliberately do NOT:
                # the re-armed retry inherits the spent deadline so the
                # whole chain shares one bounded window.
                self._cross_session_protect_deadline_s = None

    def wait_for_pending_postcommit(
        self,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Bounded wait for the prior postcommit job to land.

        Returns a small telemetry dict the caller can attach to request stats:
            {"waited": bool, "elapsed_s": float, "outcome": str,
             "timeout_s": float}

        `outcome` is one of:
            - "no_pending"     : nothing was scheduled, no wait performed
            - "completed"      : the future resolved within the timeout
            - "timeout"        : the future did not resolve in time; the
                                 request should fall through to a cold
                                 prefill rather than hang
            - "error:<Type>"   : the future raised; we swallow it because the
                                 postcommit's job is best-effort caching, not
                                 correctness
            - "disabled"       : timeout_s <= 0; wait short-circuits

        CRITICAL: This must be called WITHOUT the session lock (`_lock`)
        held. The postcommit work runs on the model scheduler's owner thread;
        a foreground request that holds the session lock and then waits on
        scheduler-bound work risks priority inversion against other
        same-session commits queued behind it. Callers should invoke this
        before taking the generation slot.

        Concurrency contract (the bug fix from PR #37 review):

        Two concurrent same-session waiters MUST observe the SAME active
        future and either both report "completed" (on resolve) or both
        report "timeout" (on timeout). Neither must ever observe
        "no_pending" while a real postcommit is still in flight.

        We achieve that by capturing the current future under
        `_postcommit_lock`, releasing the lock BEFORE awaiting on the
        future (so other same-session waiters can observe the same future),
        then re-acquiring the lock after the wait and clearing
        `pending_postcommit` ONLY if it is still the same future identity
        (`is` comparison). If a newer commit superseded the future while we
        were waiting, the newer reference belongs to the next caller and we
        leave it alone.
        """
        if timeout_s is None:
            timeout_s = _postcommit_wait_timeout_s()
        timeout_s = float(timeout_s)
        # Capture the current future under the lock so a concurrent
        # `set_pending_postcommit` cannot tear our read. The lock is released
        # immediately - we MUST NOT hold it while awaiting on the future, and
        # leaving it visible on the session is the whole point: a second
        # same-session waiter must observe the same future, not "no_pending".
        with self._postcommit_lock:
            record = self._pending_postcommit
        if record is None:
            outcome = {
                "waited": False,
                "elapsed_s": 0.0,
                "outcome": "no_pending",
                "timeout_s": timeout_s,
            }
            self.last_postcommit_wait = outcome
            return outcome
        future = record.future
        if not hasattr(future, "result"):
            # Defensive: anything stashed on the session that does not look
            # like a future is treated as "nothing to wait on". We do NOT
            # clear it - the field will be overwritten on the next legitimate
            # set_pending_postcommit call.
            outcome = {
                "waited": False,
                "elapsed_s": 0.0,
                "outcome": "no_pending",
                "timeout_s": timeout_s,
            }
            self.last_postcommit_wait = outcome
            return outcome
        if timeout_s <= 0.0:
            # Disabled mode: do NOT touch `pending_postcommit`. Operators
            # toggle this dynamically via MTPLX_POSTCOMMIT_WAIT_TIMEOUT_S; if
            # they re-enable later we want the existing future still visible
            # so it is not silently dropped.
            outcome = {
                "waited": False,
                "elapsed_s": 0.0,
                "outcome": "disabled",
                "timeout_s": timeout_s,
            }
            self.last_postcommit_wait = outcome
            record.last_outcome = outcome
            return outcome
        t0 = time.monotonic()
        # We catch BaseException because any failure in the postcommit must
        # not propagate into the foreground request: the wait is a best-effort
        # cache warmup, not a correctness dependency. Timeout is the most
        # common non-success outcome and is reported distinctly so operators
        # can spot a stuck postcommit lane.
        progress_extended_s = 0.0
        try:
            _wait_while_progressing(future, record, timeout_s=timeout_s)
            outcome = {
                "waited": True,
                "elapsed_s": time.monotonic() - t0,
                "outcome": "completed",
                "timeout_s": timeout_s,
            }
            progress_extended_s = max(0.0, outcome["elapsed_s"] - timeout_s)
            if progress_extended_s > 0.0:
                outcome["progress_extended_s"] = progress_extended_s
            # "completed" only means the future resolved — abandoned jobs
            # also complete (they return normally after logging their own
            # outcome). Surface the job's result so receipts distinguish a
            # stored commit from ran-and-gave-up (2026-08-21: every
            # 3.7-10.2s "completed" wait could hide an abandoned job while
            # the committed stream froze).
            job_outcome = getattr(record, "last_outcome", None)
            if isinstance(job_outcome, dict) and "stored" in job_outcome:
                outcome["job_stored"] = bool(job_outcome.get("stored"))
                outcome["job_mode"] = job_outcome.get("mode")
                outcome["job_reason"] = job_outcome.get("reason")
        except BaseException as exc:
            exc_name = type(exc).__name__
            preempted_cancel = (
                exc_name == "CancelledError"
                and record.abort_event.is_set()
                and record.last_abort_reason == "foreground_preempted_postcommit"
            )
            label = (
                "timeout"
                if exc_name == "TimeoutError" or preempted_cancel
                else f"error:{exc_name}"
            )
            future_cancelled = False
            if label == "timeout":
                future_cancelled = record.abort("foreground_preempted_postcommit")
            outcome = {
                "waited": True,
                "elapsed_s": time.monotonic() - t0,
                "outcome": label,
                "timeout_s": timeout_s,
                "abort_requested": label == "timeout",
                "future_cancelled": bool(future_cancelled),
                "abort_reason": (
                    "foreground_preempted_postcommit" if label == "timeout" else None
                ),
            }
        # Clear the reference ONLY if it is still the same future we
        # observed. A concurrent same-session commit may have superseded it
        # while we were waiting; in that case the newer future belongs to
        # the next caller and we must not stomp it. Identity check (`is`)
        # is required: equality could collapse two distinct futures with
        # the same result.
        with self._postcommit_lock:
            if self._pending_postcommit is record:
                self._pending_postcommit = None
        self.last_postcommit_wait = outcome
        self.last_postcommit_outcome = outcome
        record.mark_finished(outcome)
        return outcome

    def begin_response_tail(self) -> Event:
        """Mark a streamed turn whose commit runs after its terminal frame."""

        tail = Event()
        with self._postcommit_lock:
            self._response_tail = tail
        return tail

    def end_response_tail(self, tail: Event, outcome: dict[str, Any] | None) -> None:
        """The tail is done (commit landed, slot released): wake the waiter."""

        with self._postcommit_lock:
            if self._response_tail is tail:
                self._response_tail = None
            self.last_response_tail = dict(outcome or {})
        tail.set()

    def wait_for_response_tail(self, timeout_s: float) -> dict[str, Any] | None:
        """Wait (bounded) for the previous turn's tail before this request
        reads the session: the same state it read when the terminal frame
        waited for the commit. None when no tail was running."""

        with self._postcommit_lock:
            tail = self._response_tail
        if tail is None:
            return None
        started = time.monotonic()
        finished = tail.wait(max(0.0, float(timeout_s)))
        return {
            "waited_s": round(time.monotonic() - started, 6),
            "finished": bool(finished),
            "tail": dict(self.last_response_tail or {}) if finished else None,
        }

    def resolve_pending_postcommit_for_request(
        self, prompt_ids: Sequence[int] | None = None, *, others_write: bool = False
    ) -> dict[str, Any]:
        """Foreground-request policy for a prior turn's pending postcommit.

        Default (POSTCOMMIT_STALL_DESIGN step 2, 2026-07-17): a live user
        request never queues behind cache maintenance. If a postcommit is
        still in flight, abort it immediately and admit the request: the
        canonical snapshot is superseded by the turn about to run anyway,
        and the bank still holds the prompt-prefix boundary plus any
        live-frontier reference for warm restore. This replaces the
        unconditional bounded wait (default 8s) that agent clients paid on
        every tool continuation: the wait usually timed out (a 20k-history
        re-encode needs longer than the bound), aborted the job anyway, and
        the user watched dead air before prefill even began.

        B' amendment (2026-08-06, arrival-wait design note): the immediate
        abort's "superseded anyway" premise is disproven by the causal
        probes — the pending snapshot is the arriving request's own
        exact-prefix restore anchor (SSD-off receipts: 8-16ms warm
        residual vs 0.66-1.17s on degraded anchors). A pending job that
        has NOT started still aborts immediately (it would run after this
        request and commit a stale revision — zero value). A RUNNING job
        is granted a bounded finish window,
        MTPLX_POSTCOMMIT_ARRIVAL_WAIT_S (default 0.6s; <= 0 restores the
        exact 2026-07-17 immediate abort), then aborts on timeout exactly
        as before. This composes with — and does not replace — the
        worker's own 2.0s foreground-pressure self-yield.

        Operators restore the old blocking behavior by setting
        MTPLX_POSTCOMMIT_WAIT_TIMEOUT_S explicitly. Not while ``others_write``:
        the job runs when the model has nothing else to do, so a request that
        waits for it would wait for every other answer.

        Adoption (17 Nov 2026): a RUNNING job whose target the request's
        ``prompt_ids`` start with is the request's own work, already under
        way, so the request waits for it while it keeps reaching chunk
        boundaries (``_wait_while_progressing``) and marks it ``adopted`` so
        the job does not yield to that same request. Only a job that stops
        making progress is aborted. ``MTPLX_POSTCOMMIT_ADOPTION=0`` turns this
        off. See ``_postcommit_adoption_enabled``.
        """
        raw = os.environ.get("MTPLX_POSTCOMMIT_WAIT_TIMEOUT_S")
        if raw is not None and raw.strip() and not others_write:
            return self.wait_for_pending_postcommit()
        with self._postcommit_lock:
            record = self._pending_postcommit
        if record is None:
            outcome = {
                "waited": False,
                "elapsed_s": 0.0,
                "outcome": "no_pending",
                "timeout_s": 0.0,
            }
            self.last_postcommit_wait = outcome
            return outcome
        future = record.future
        if hasattr(future, "done") and future.done():
            outcome = {
                "waited": False,
                "elapsed_s": 0.0,
                "outcome": "completed",
                "timeout_s": 0.0,
            }
        else:
            arrival_wait_s = _postcommit_arrival_wait_s()
            marathon_protected = False
            protect_tokens = _marathon_postcommit_protect_tokens()
            if (
                protect_tokens > 0
                and int(getattr(record, "token_count", 0) or 0) >= protect_tokens
            ):
                # Marathon protection: give a big commit the room to land
                # instead of aborting it into the starvation/re-prefill
                # cycle. See _marathon_postcommit_protect_tokens.
                arrival_wait_s = max(arrival_wait_s, _marathon_postcommit_wait_s())
                marathon_protected = True
            waited_s = 0.0
            finished_within_window = False
            adopted = (
                record.started_at_s is not None
                and hasattr(future, "result")
                and _postcommit_adoption_enabled()
                and record.builds_prefix_of(prompt_ids)
            )
            adoption_ended: str | None = None
            if adopted:
                # The job is building this request's own prefix: wait while
                # it keeps reaching chunk boundaries. The first window covers
                # a job still restoring or rendering before its first chunk.
                record.adopted = True
                wait_started = time.monotonic()
                try:
                    _wait_while_progressing(
                        future,
                        record,
                        timeout_s=max(arrival_wait_s, _postcommit_wait_stall_s()),
                    )
                    finished_within_window = True
                except TimeoutError:
                    adoption_ended = "job_stopped_progressing"
                except BaseException as exc:
                    adoption_ended = f"job_failed:{type(exc).__name__}"
                if not finished_within_window:
                    finished_within_window = bool(
                        getattr(future, "done", lambda: False)()
                        and not getattr(future, "cancelled", lambda: False)()
                    )
                    if not finished_within_window:
                        record.adopted = False
                waited_s = time.monotonic() - wait_started
            elif (
                arrival_wait_s > 0.0
                and record.started_at_s is not None
                and hasattr(future, "result")
            ):
                wait_started = time.monotonic()
                # BaseException guard mirrors wait_for_pending_postcommit:
                # the postcommit is best-effort caching, never a
                # correctness dependency of the arriving request.
                try:
                    future.result(timeout=arrival_wait_s)
                    finished_within_window = True
                except BaseException:
                    finished_within_window = bool(
                        getattr(future, "done", lambda: False)()
                        and not getattr(future, "cancelled", lambda: False)()
                    )
                waited_s = time.monotonic() - wait_started
            if finished_within_window:
                outcome = {
                    "waited": True,
                    "elapsed_s": waited_s,
                    "outcome": "completed",
                    "timeout_s": arrival_wait_s,
                    "arrival_wait_s": arrival_wait_s,
                }
                if marathon_protected:
                    outcome["marathon_protected"] = True
            else:
                future_cancelled = record.abort("foreground_preempted_postcommit")
                outcome = {
                    "waited": waited_s > 0.0,
                    "elapsed_s": waited_s,
                    "outcome": "aborted_for_foreground",
                    "timeout_s": arrival_wait_s,
                    "arrival_wait_s": arrival_wait_s,
                    "abort_requested": True,
                    "future_cancelled": bool(future_cancelled),
                    "abort_reason": "foreground_preempted_postcommit",
                }
                if marathon_protected:
                    outcome["marathon_protected"] = True
            if adopted:
                outcome["adopted"] = True
                outcome["adopted_target_tokens"] = len(record.target_ids or ())
                if adoption_ended is not None:
                    outcome["adoption_ended"] = adoption_ended
        with self._postcommit_lock:
            if self._pending_postcommit is record:
                self._pending_postcommit = None
        self.last_postcommit_wait = outcome
        self.last_postcommit_outcome = outcome
        record.mark_finished(outcome)
        return outcome

    def try_begin_generation(
        self,
        *,
        cancel_event: Any | None = None,
        timeout_s: float = 0.0,
    ) -> bool:
        """Take the session's generation slot, or report it busy.

        ``cancel_event`` is the caller's own cancel signal. The session keeps
        it while the caller holds the slot, so a later request can tell a
        generation that was told to stop (a handoff) from one that is still
        wanted (a collision).
        """
        if timeout_s > 0.0:
            acquired = self._lock.acquire(timeout=float(timeout_s))
        else:
            with self._release_guard:
                acquired = self._lock.acquire(blocking=False)
                releasing = not acquired and self._release_seq % 2 == 1
                if acquired:
                    # The slot and its flag in one step: stale eviction and
                    # the in-flight readers take this guard too.
                    self._hold_for_generation(cancel_event)
            if acquired:
                self.touch()
                return True
            if releasing:
                # A memory release holds the slot for the milliseconds it
                # takes to evict this session's RAM entries. Wait for it:
                # reporting the session busy would fork the conversation
                # because of the release.
                acquired = self._lock.acquire(timeout=_RELEASE_HOLD_WAIT_S)
        if not acquired:
            return False
        # A waiting acquire cannot hold the guard while it blocks; the flag
        # follows under it, and until then the held slot itself (``locked``)
        # is what stale eviction and the in-flight readers see.
        with self._release_guard:
            self._hold_for_generation(cancel_event)
        self.touch()
        return True

    def _hold_for_generation(self, cancel_event: Any | None) -> None:
        self._no_turn_runs.clear()
        self._holder_cancel_event = cancel_event
        self.in_flight = True
        self.in_flight_started_s = time.time()

    def slot_in_use(self) -> bool:
        """Whether a request or a memory release owns this session now: its
        flag, or its slot taken by an acquire whose flag has not landed yet.
        Callers that act on the answer hold ``_release_guard``."""

        return bool(self.in_flight or self.release_held or self._lock.locked())

    def holder_cancel_requested(self) -> bool:
        """True when the generation holding the slot has been cancelled."""
        event = self._holder_cancel_event
        return event is not None and bool(event.is_set())

    def wait_for_cancelled_holder(
        self,
        *,
        cancel_event: Any | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Take the slot from a holder that has already been cancelled.

        Returns a receipt; ``acquired`` says whether the caller now holds the
        slot. Waits only while the CURRENT holder's cancel signal is set: a
        holder that was never cancelled, or a third request that took the
        slot in between, ends the wait at once and the caller runs beside
        it. The caller's own cancel ends it too (the user pressed Stop a
        second time while waiting).
        """
        budget_s = (
            _cancelled_holder_handoff_wait_s()
            if timeout_s is None
            else max(0.0, float(timeout_s))
        )
        started = time.monotonic()
        receipt: dict[str, Any] = {
            "acquired": False,
            "waited_s": 0.0,
            "timeout_s": float(budget_s),
            "outcome": "holder_not_cancelled",
        }
        if budget_s <= 0.0:
            receipt["outcome"] = "disabled"
            return receipt
        deadline = started + budget_s
        while True:
            if not self.holder_cancel_requested():
                break
            if cancel_event is not None and cancel_event.is_set():
                receipt["outcome"] = "waiter_cancelled"
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                receipt["outcome"] = "timeout"
                break
            if self.try_begin_generation(
                cancel_event=cancel_event,
                timeout_s=min(_CANCELLED_HOLDER_HANDOFF_POLL_S, remaining),
            ):
                receipt["acquired"] = True
                receipt["outcome"] = "handed_off"
                break
        receipt["waited_s"] = round(time.monotonic() - started, 4)
        if receipt["outcome"] != "holder_not_cancelled":
            self.last_cancel_handoff = dict(receipt)
        return receipt

    def begin_release_hold(self) -> bool:
        """Take this session's slot for a memory release, without waiting.

        False when a generation holds it: the session is busy and the
        release skips it. Held, no request can restore from the session's
        entries while they are evicted; a request that arrives meanwhile
        waits in ``try_begin_generation`` and then finds the entries gone
        (an SSD restore or a prefill), never a busy refusal.
        """

        with self._release_guard:
            if not self._lock.acquire(blocking=False):
                return False
            self._release_seq += 1
            # In flight for the hold's duration: stale eviction keeps the
            # record (it dropped a held session's record, and a request
            # then created and took a second one under the same id while
            # the release still evicted the first's entries), and every
            # other reclamation step spares it.
            self.release_held = True
            self.in_flight = True
            self.in_flight_started_s = time.time()
        return True

    def end_release_hold(self) -> None:
        with self._release_guard:
            self.release_held = False
            self.in_flight = False
            self.in_flight_started_s = None
            self._release_seq += 1
            self._lock.release()

    def end_generation(self) -> None:
        self.in_flight = False
        self.in_flight_started_s = None
        self.touch()
        # Before the slot is free: the next turn's own mark comes after this one.
        self._no_turn_runs.set()
        self._lock.release()

    def wait_for_running_turn(self, cancel_event: Any | None = None) -> None:
        """Wait until the turn that runs here, if one does, has ended and left the chat in the bank again."""

        while not self._no_turn_runs.wait(0.25):
            if cancel_event is not None and cancel_event.is_set():
                return

    def commit(
        self,
        *,
        prompt_ids: list[int] | tuple[int, ...],
        generated_ids: list[int] | tuple[int, ...],
        finish_reason: str,
        boundary_kind: str = "assistant_end",
        nbytes: int = 0,
    ) -> EngineSessionCommit:
        # "tool_calls" is the OpenAI label the bridge stamps on a turn that
        # stopped naturally after complete tool calls; the KV boundary is as
        # safe as "stop". Refusing it (as before 2026-09-03) left every agent
        # tool round without a committed stream, so the committed-think and
        # committed-body canonicalization never applied to the turns that
        # need it most, and each tool result re-prefilled the whole previous
        # assistant turn. Aborted/cancelled/error finishes stay refused.
        if finish_reason not in {"stop", "length", "tool_calls"}:
            return EngineSessionCommit(False, f"unsafe_finish:{finish_reason}", self.prefix_len)
        tokens = TokenTuple(
            (*as_token_tuple(prompt_ids), *map(int, generated_ids))
        )
        self.note_turn_prompt_len(len(prompt_ids), generated_end=len(tokens))
        self.committed_token_ids = tokens
        self.last_commit_s = time.time()
        self.last_finish_reason = finish_reason
        self.bytes_estimate = int(nbytes)
        self.revision += 1
        self._record_interval_boundaries(tokens)
        self.add_boundary(boundary_kind, tokens, nbytes=nbytes)
        return EngineSessionCommit(True, "committed", self.prefix_len)

    def commit_prompt_prefix(
        self,
        *,
        prompt_ids: list[int] | tuple[int, ...],
        finish_reason: str,
        boundary_kind: str = "prompt_prefix",
    ) -> EngineSessionCommit:
        """Publish a safe foreground prompt prefix for async postcommit waiters.

        Streaming tool-call responses cannot commit the structured assistant
        history directly; that history is canonicalized by a low-priority
        retokenized postcommit. The next tool-result request still needs to
        resolve to this EngineSession so it can wait for that postcommit
        instead of cold-prefilling. Publishing the already-prefilled prompt
        prefix gives the resolver a stable session anchor without claiming the
        assistant/tool history has landed yet.
        """
        tokens = as_token_tuple(prompt_ids)
        if not tokens:
            return EngineSessionCommit(False, "empty_prompt_prefix", self.prefix_len)
        current = self.committed_token_ids
        if current:
            if len(tokens) < len(current):
                return EngineSessionCommit(
                    False,
                    "prompt_prefix_older_than_session",
                    self.prefix_len,
                )
            if tokens[: len(current)] != current:
                return EngineSessionCommit(
                    False,
                    "prompt_prefix_not_extending_session",
                    self.prefix_len,
                )
            if len(tokens) == len(current):
                return EngineSessionCommit(False, "prompt_prefix_unchanged", self.prefix_len)
        self.note_turn_prompt_len(len(tokens))
        self.committed_token_ids = tokens
        self.last_commit_s = time.time()
        self.last_finish_reason = str(finish_reason)
        self.revision += 1
        self._record_interval_boundaries(tokens)
        self.add_boundary(boundary_kind, tokens)
        return EngineSessionCommit(True, "committed_prompt_prefix", self.prefix_len)

    def commit_retokenized_prefix(
        self,
        *,
        token_ids: list[int] | tuple[int, ...],
        expected_revision: int | None = None,
        boundary_kind: str = "retokenized_history",
        nbytes: int = 0,
    ) -> EngineSessionCommit:
        """Publish canonical retokenized history after async postcommit.

        Streaming tool-call turns first publish the foreground prompt as a
        temporary same-session anchor. The idle postcommit later renders the
        canonical assistant/tool history. Publishing that canonical prefix
        prevents the next OpenCode turn from resolving by a stale prompt
        boundary that can differ by one chat-template token.
        """
        tokens = as_token_tuple(token_ids)
        if not tokens:
            return EngineSessionCommit(False, "empty_retokenized_prefix", self.prefix_len)
        if expected_revision is not None and self.revision != int(expected_revision):
            return EngineSessionCommit(False, "stale_session_revision", self.prefix_len)
        current = self.committed_token_ids
        commit_reason = "committed_retokenized_prefix"
        if current:
            if len(tokens) < len(current):
                return EngineSessionCommit(
                    False,
                    "retokenized_prefix_older_than_session",
                    self.prefix_len,
                )
            matched = common_prefix_len(current, tokens)
            block_boundary = block_aligned_prefix_len(
                matched,
                block_size=_prefix_block_size(),
            )
            block_min_match = max(_prefix_block_size(), _block_prefix_min_match_tokens())
            if (
                matched < len(current)
                and (len(current) - matched) > _near_prefix_max_token_gap()
                and (
                    not _block_prefix_restore_enabled()
                    or block_boundary < block_min_match
                )
            ):
                return EngineSessionCommit(
                    False,
                    "retokenized_prefix_not_extending_session",
                    self.prefix_len,
                )
            if (
                matched < len(current)
                and (len(current) - matched) > _near_prefix_max_token_gap()
            ):
                commit_reason = "committed_retokenized_prefix_after_block_overlap"
            if len(tokens) == len(current) and matched == len(current):
                return EngineSessionCommit(
                    False,
                    "retokenized_prefix_unchanged",
                    self.prefix_len,
                )
        self.committed_token_ids = tokens
        self.last_commit_s = time.time()
        self.last_finish_reason = "postcommit"
        self.bytes_estimate = int(nbytes)
        self.revision += 1
        self._record_interval_boundaries(tokens)
        self.add_boundary(boundary_kind, tokens, nbytes=nbytes)
        return EngineSessionCommit(True, commit_reason, self.prefix_len)

    def add_boundary(
        self,
        kind: str,
        token_ids: list[int] | tuple[int, ...],
        *,
        bank_token_hash: str | None = None,
        nbytes: int = 0,
        snapshot_epoch: int | None = None,
    ) -> BoundarySnapshot:
        return self._add_hashed_boundary(
            kind,
            len(token_ids),
            token_hash_short(token_ids),
            bank_token_hash=bank_token_hash,
            nbytes=nbytes,
            snapshot_epoch=snapshot_epoch,
        )

    def _add_hashed_boundary(
        self,
        kind: str,
        token_len: int,
        token_hash: str,
        *,
        bank_token_hash: str | None = None,
        nbytes: int = 0,
        snapshot_epoch: int | None = None,
    ) -> BoundarySnapshot:
        epoch = len(self.boundaries) if snapshot_epoch is None else int(snapshot_epoch)
        boundary = BoundarySnapshot(
            kind=str(kind),
            token_len=int(token_len),
            token_hash=str(token_hash),
            bank_token_hash=bank_token_hash,
            nbytes=int(nbytes),
            snapshot_epoch=epoch,
        )
        self.boundaries.append(boundary)
        self.touch()
        return boundary

    def note_turn_prompt_len(self, prompt_len: int, generated_end: int | None = None) -> None:
        """Record the prompt length a turn generated from (#446 identity), and
        where its generated tokens ended when the turn committed them (#624)."""
        prompt_len = int(prompt_len)
        if prompt_len <= 0:
            return
        if generated_end is not None and int(generated_end) > prompt_len:
            self.turn_generated_ends[prompt_len] = max(
                int(generated_end), self.turn_generated_ends.get(prompt_len, 0)
            )
        if prompt_len in self.turn_prompt_lens:
            return
        self.turn_prompt_lens.append(prompt_len)
        overflow = len(self.turn_prompt_lens) - _TURN_PROMPT_LENS_MAX
        if overflow > 0:
            for dropped in self.turn_prompt_lens[:overflow]:
                self.turn_generated_ends.pop(dropped, None)
            del self.turn_prompt_lens[:overflow]

    def turn_boundary_at(self, common_prefix: int) -> int | None:
        """Turn prompt length that a shared prefix ends on, or None.

        The match may run up to the probe window past the boundary: a chat
        template can repeat the generation prompt's tail (``<think>``) in the
        rendered history before the streamed reasoning diverges from it. It
        may also end anywhere inside the tokens the turn generated: the
        client resends that turn as text and the template's rendering of it
        can differ from the generated stream deep inside (96 tokens in, at a
        tool-call block, in #624). A match that ends past the generated
        tokens, inside a message the client wrote, is not this rule's.
        """
        common_prefix = int(common_prefix)
        for prompt_len in reversed(self.turn_prompt_lens):
            if prompt_len <= common_prefix <= prompt_len + _COMMON_PREFIX_PROBE_TOKENS:
                return prompt_len
            generated_end = self.turn_generated_ends.get(prompt_len, 0)
            if prompt_len <= common_prefix < generated_end:
                return prompt_len
        return None

    def generated_tokens_matched(self, common_prefix: int) -> int:
        """How many tokens a turn of this session generated ``common_prefix``
        runs into: 0 unless it ends inside one turn's generated tokens."""
        common_prefix = int(common_prefix)
        for prompt_len in reversed(self.turn_prompt_lens):
            generated_end = self.turn_generated_ends.get(prompt_len, 0)
            if prompt_len <= common_prefix < generated_end:
                return common_prefix - prompt_len
        return 0

    def nearest_boundary_at_or_before(self, token_len: int) -> BoundarySnapshot | None:
        candidates = [boundary for boundary in self.boundaries if boundary.token_len <= token_len]
        if not candidates:
            self.last_cache_miss_reason = CacheMissReason.NO_SNAPSHOT_COVERAGE.value
            return None
        return max(candidates, key=lambda boundary: boundary.token_len)

    def _record_interval_boundaries(self, token_ids: tuple[int, ...], *, every: int = 512) -> None:
        """A boundary every ``every`` tokens of the committed stream that has
        none yet, each with the hash of the prefix it ends.

        One pass: the prefix hashes extend one running hash. Hashing every
        prefix from its first token made a commit cost O(context) per 512 new
        tokens, on the worker that holds the response tail a tool round
        waits on (12 Nov, window n4a7: after a 42,626-token answer at 22K
        context the next Pi request waited 0.69 s; the 83 prefix hashes of
        that commit took 0.32 s alone).
        """
        existing = {boundary.token_len for boundary in self.boundaries}
        wanted = [
            token_len
            for token_len in range(every, len(token_ids), every)
            if token_len not in existing
        ]
        if not wanted:
            return
        data = memoryview(token_id_bytes(token_ids[: wanted[-1]]))
        running = hashlib.sha256()
        hashed = 0
        for token_len in wanted:
            running.update(data[hashed * 8 : token_len * 8])
            hashed = token_len
            self._add_hashed_boundary(
                "interval_512", token_len, running.copy().hexdigest()[:16]
            )

    def to_admin_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "prefix_len": self.prefix_len,
            "bytes": self.bytes_estimate,
            "created_at_s": self.created_at_s,
            "last_access_s": self.last_access_s,
            "last_commit_s": self.last_commit_s,
            "last_finish_reason": self.last_finish_reason,
            "revision": self.revision,
            "turn_prompt_lens": list(self.turn_prompt_lens[-8:]),
            "in_flight": self.in_flight,
            "in_flight_started_s": self.in_flight_started_s,
            "last_cache_miss_reason": self.last_cache_miss_reason,
            "last_restore_mode": self.last_restore_mode,
            "last_postcommit_wait": self.last_postcommit_wait,
            "last_postcommit_outcome": self.last_postcommit_outcome,
            "last_cancel_handoff": self.last_cancel_handoff,
            "pending_postcommit": bool(self.pending_postcommit is not None),
            "pending_postcommit_detail": self.pending_postcommit_admin(),
            "boundaries": [
                {
                    "kind": boundary.kind,
                    "token_len": boundary.token_len,
                    "token_hash": boundary.token_hash,
                    "bank_token_hash": boundary.bank_token_hash,
                    "nbytes": boundary.nbytes,
                    "snapshot_epoch": boundary.snapshot_epoch,
                    "created_at_s": boundary.created_at_s,
                }
                for boundary in self.boundaries[-32:]
            ],
        }


class EngineSessionManager:
    def __init__(
        self,
        *,
        bank: SessionBank | None = None,
        idle_ttl_s: float | None = None,
        cold_tier: Any | None = None,
        model_weights_bytes: int | None = None,
        memory_plan: Any | None = None,
        checkpoint_budget_bytes: int | None = None,
        max_lanes: int | None = None,
    ) -> None:
        if idle_ttl_s is None:
            idle_ttl_s = session_bank_idle_ttl_s()
        self._explicit_max_entries_override = (
            bank is not None or _explicit_max_entries_env_set()
        )
        # Byte caps resolve model-aware by default (v2): unset or "auto" env
        # gives the bank half of the RAM surplus left after the model weights
        # (floored 1 GiB, capped 48 GiB), so a 32 GB Mac never inherits the
        # old flat 24 GiB budget while a 128 GB Mac keeps a big warm cache.
        # Explicit byte values (MTPLX_SESSION_BANK_MAX_BYTES /
        # MTPLX_SESSION_BANK_PER_SESSION_BYTES, e.g. "16G") keep their exact
        # semantics; per-session is additionally clamped to the bank budget.
        # The entry-count cap stays overridable via
        # MTPLX_SESSION_BANK_MAX_ENTRIES (plain integer or "auto").
        if bank is None:
            resolved_max_bytes, auto_active = resolve_session_bank_max_bytes(
                model_weights_bytes,
                memory_plan=memory_plan,
            )
            bank = SessionBank(
                max_entries=_session_bank_max_entries(max_lanes=max_lanes),
                max_bytes=resolved_max_bytes,
                per_session_max_bytes=resolve_session_bank_per_session_bytes(
                    resolved_max_bytes,
                    auto_active=auto_active,
                    memory_plan=memory_plan,
                ),
                idle_ttl_s=idle_ttl_s,
                cold_tier=cold_tier,
                # A family whose checkpoints are large sets its own budget for one entry's
                # set (Inkling 2 Mini on a tight Mac); None keeps the shared default.
                checkpoint_budget_bytes=checkpoint_budget_bytes,
            )
            if (
                auto_active
                and memory_plan is not None
                and getattr(memory_plan, "available", False)
            ):
                # The "guard that turns on" (#305): while live requests hold
                # little KV the bank keeps its full idle budget; as a
                # long-context request materializes KV, the ceiling walks
                # down and evictions demote entries ahead of any swap.
                # Working set = allocator active minus weights minus the
                # bank's own bytes — the same attribution the dashboard
                # reports. mlx is imported lazily so plan-carrying tests
                # without a GPU fall back to the static budget (the bank
                # counts, not swallows, ceiling failures).
                from mtplx import rehearsal
                from mtplx.memory_plan import (
                    bank_dynamic_ceiling,
                    transient_reserve_bytes,
                )

                def _dynamic_ceiling(
                    _bank: SessionBank = bank, _plan: Any = memory_plan
                ) -> int:
                    import mlx.core as mx

                    active = int(mx.get_active_memory())
                    # What bank_dynamic_ceiling takes off for the plan already.
                    resident_target = (
                        int(_plan.model_weights_bytes)
                        + int(getattr(_plan, "coarse_draft_vocab_bytes", 0) or 0)
                        + int(getattr(_plan, "block_drafter_bytes", 0) or 0)
                    )
                    working = (
                        active
                        - resident_target
                        - int(_bank.total_nbytes)
                    )
                    # Observed spike (peak high-water over current active)
                    # replaces the static 3 GiB reserve: a deep chunked
                    # prefill measured 12.4 GiB over active, and with only
                    # the static term the bank held entries while the
                    # allocator peak kissed 0.99+ of the Metal limit —
                    # tripping the warning banner on every long coding turn
                    # (2026-08-29 receipts).
                    reserve = transient_reserve_bytes(
                        int(mx.get_peak_memory()),
                        active,
                        play_bytes=int(_plan.usable_bytes) - resident_target,
                    )
                    return bank_dynamic_ceiling(
                        _plan, max(0, working), transient_bytes=reserve
                    )

                bank.dynamic_ceiling_fn = _dynamic_ceiling
                rehearsal.spare(bank)
            # Visible on the daemon console on purpose (#229/#230): the
            # 2.4.2 notes promised this line but it shipped as logger.info,
            # which default logging swallows — users debugging "the cache
            # stopped working" had no way to see the resolved budgets.
            if (
                auto_active
                and memory_plan is not None
                and getattr(memory_plan, "available", False)
            ):
                budget_mode = (
                    "auto: machine memory plan, yields to live KV"
                )
            elif auto_active:
                budget_mode = "auto: half of post-model RAM surplus"
            elif _explicit_max_bytes_env_set():
                budget_mode = "explicit"
            else:
                # Auto sizing could not engage (model size or RAM unknown)
                # and nothing was configured: say so instead of implying the
                # user chose this budget.
                budget_mode = "legacy default; auto sizing unavailable"
            print(
                "[mtplx] session-bank budget: "
                f"{bank.max_bytes / 1024**3:.1f}G total "
                f"({budget_mode}), "
                f"{bank.per_session_max_bytes / 1024**3:.1f}G per-session cap, "
                f"{bank.max_entries} entries max, model weights "
                + (
                    f"{model_weights_bytes / 1024**3:.1f}G"
                    if model_weights_bytes
                    else "unknown"
                )
                + ". Override: MTPLX_SESSION_BANK_MAX_BYTES / "
                "MTPLX_SESSION_BANK_PER_SESSION_BYTES (sizes like 12G or 12GiB).",
                flush=True,
            )
        self.bank = bank
        self.idle_ttl_s = float(idle_ttl_s)
        self._last_stale_sweep_s = time.monotonic()
        self._sessions: dict[str, EngineSession] = {}
        self._lock = Lock()
        self.last_prefix_diagnostic: dict[str, Any] | None = None

    def align_default_max_entries(self, *, max_lanes: int | None = None) -> int:
        """Align automatic SessionBank entry ceiling to >= max(64, 3 * max_lanes).

        Respects any explicit smaller numeric MTPLX_SESSION_BANK_MAX_ENTRIES
        override or caller-supplied bank instance without widening it.
        """
        bank = getattr(self, "bank", None)
        if bank is None:
            return 0
        current = int(getattr(bank, "max_entries", 0) or 0)
        if self._explicit_max_entries_override or _explicit_max_entries_env_set():
            return current
        target = _default_max_entries(max_lanes=max_lanes)
        if target > current and hasattr(bank, "max_entries"):
            bank.max_entries = int(target)
            return int(target)
        return current

    def resolve_session_id(
        self,
        *,
        headers: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        user: str | None = None,
        chat_id: str | None = None,
        conversation_id: str | None = None,
        prompt_ids: list[int] | tuple[int, ...] | None = None,
        diagnostic_out: dict[str, Any] | None = None,
        tools_active: bool | None = None,
        stream: bool | None = None,
        max_tokens: int | None = None,
        thinking_enabled: bool | None = None,
    ) -> tuple[str, str]:
        del max_tokens, thinking_enabled
        # The caller owns its evidence even while another request resolves
        # during a postcommit wait. The last value is only for health.
        self.last_prefix_diagnostic = None
        if diagnostic_out is not None:
            diagnostic_out.clear()

        def record(diagnostic: dict[str, Any]) -> None:
            self.last_prefix_diagnostic = diagnostic
            if diagnostic_out is not None:
                diagnostic_out.update(diagnostic)

        headers = headers or {}
        metadata = metadata or {}
        lowered_headers = {
            str(key).lower(): value
            for key, value in headers.items()
        }
        for session_id, key in sessions_named_in(lowered_headers):
            if key == "x-claude-code-session-id":
                side_reason = self._claude_code_side_request(
                    session_id,
                    prompt_ids,
                    lowered_headers,
                    tools_active=tools_active,
                    stream=stream,
                )
                if side_reason is not None:
                    prompt_len = len(prompt_ids) if prompt_ids is not None else 0
                    pooled_aux = (
                        prompt_len >= _CLAUDE_CODE_AUX_POOL_MIN_TOKENS
                        and (
                            tools_active is False
                            or side_reason == "request_class_auxiliary"
                        )
                    )
                    side_diag: dict[str, Any] = {
                        "named_session_id": session_id,
                        "reason": side_reason,
                        "ephemeral": prompt_len < _CLAUDE_CODE_AUX_POOL_MIN_TOKENS,
                    }
                    if pooled_aux:
                        side_diag["pooled_auxiliary"] = True
                    if diagnostic_out is not None:
                        diagnostic_out["claude_code_side_request"] = side_diag
                    if pooled_aux:
                        return f"{session_id}::aux", "claude_code_auxiliary"
                    continue
                if prompt_ids:
                    self.get_or_create(session_id).turn_prompt_ids = tuple(prompt_ids)
            elif _is_opencode_request(lowered_headers):
                kind = str(lowered_headers.get("x-mtplx-request-kind") or "").strip().lower()
                if kind in _OPENCODE_SIDE_REQUEST_KINDS:
                    if diagnostic_out is not None:
                        diagnostic_out["opencode_side_request"] = {
                            "named_session_id": session_id,
                            "header": key,
                            "reason": f"request_kind_{kind}",
                            "ephemeral": kind != "title",
                        }
                    if kind != "title":
                        return session_id, READS_ALONG_SOURCE
                    # OpenCode stamps the same id under several of these
                    # headers (x-session-affinity, X-Session-Id and the
                    # plugin's x-mtplx-session-id): a title leaves the
                    # header lookup instead of falling to an alias.
                    break
            return session_id, f"header.{key}"
        for key in ("session_id", "mtplx_session_id", "chat_id", "conversation_id"):
            value = metadata.get(key)
            if value:
                return str(value), f"metadata.{key}"
        if user:
            return str(user), "user"
        if chat_id:
            return str(chat_id), "chat_id"
        if conversation_id:
            return str(conversation_id), "conversation_id"
        if prompt_ids:
            # Converted once here: every scan below reads the same tuple.
            prompt_ids = as_token_tuple(prompt_ids)
            best = self.longest_prefix_session(prompt_ids)
            if best is not None:
                record(self._prefix_diagnostic(
                    prompt_ids,
                    selected=best,
                    exact=True,
                ))
                return best.session_id, "longest_prefix"
            pending, matched = self.pending_near_prefix_session(prompt_ids)
            if pending is not None:
                diagnostic = self._prefix_diagnostic(
                    prompt_ids, selected=pending, matched=matched
                )
                diagnostic.update(
                    {
                        "reason": "pending_postcommit_near_prefix_match",
                        "near_prefix_gap": len(pending.committed_token_ids)
                        - int(matched),
                    }
                )
                # best_prefix_len is the last *finished* commit; under a fast
                # agent chain the postcommit stays pending turn after turn and
                # that length freezes while restores are served from the newer
                # pending snapshot. Report the pending job's own size and the
                # lag so the frozen value reads as commit lag, not a stale bank.
                pending_tokens = pending.pending_postcommit_token_count()
                if pending_tokens:
                    diagnostic["pending_postcommit_tokens"] = int(pending_tokens)
                    diagnostic["committed_lag_tokens"] = max(
                        0, int(pending_tokens) - len(pending.committed_token_ids)
                    )
                record(diagnostic)
                return pending.session_id, "pending_postcommit_near_prefix"
            best, matched = self.best_common_prefix_session(prompt_ids)
            # Harness workers share a large tool preamble. A fork before
            # even one complete prompt must not take over the parent's lease.
            if (
                best is not None
                and lowered_headers.get("x-mtplx-client") == "deepseek_harness"
                and matched < len(prompt_ids)
                and best.turn_prompt_lens
                and matched < min(best.turn_prompt_lens)
            ):
                best = None
            if best is not None:
                diagnostic = self._prefix_diagnostic(
                    prompt_ids, selected=best, matched=matched
                )
                diagnostic.update(
                    {
                        "reason": "common_prefix_reuse",
                        "reuse_rule": (
                            "fraction"
                            if int(matched) >= _common_prefix_reuse_threshold(len(prompt_ids))
                            else "turn_boundary"
                            if int(matched) >= _COMMON_PREFIX_REUSE_MIN_TOKENS
                            else "inside_generated_turn"
                        ),
                        "turn_boundary": best.turn_boundary_at(matched),
                    }
                )
                record(diagnostic)
                return best.session_id, "common_prefix_reuse"
            record(self._prefix_diagnostic(prompt_ids))
        else:
            self.last_prefix_diagnostic = None
        return _new_anon_session_id(), "new"

    def get_or_create(self, session_id: str) -> EngineSession:
        created = False
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                session = EngineSession(session_id, idle_ttl_s=self.idle_ttl_s)
                self._sessions[session_id] = session
                created = True
                remember = getattr(getattr(self.bank, "cold_tier", None), "remember", None)
                if callable(remember):
                    remember(session_id)
            session.touch()
        if created:
            self.prune_bankless_anon_sessions(keep_session_id=session_id)
        self._maybe_evict_stale()
        return session

    @staticmethod
    def _session_evictable_under_guard(session: EngineSession) -> bool:
        if session.slot_in_use():
            return False
        if session.has_pending_postcommit():
            return False
        with session._postcommit_lock:
            if session._response_tail is not None:
                return False
        return True

    def _bank_protected_session_ids(self) -> set[str] | None:
        """Session ids currently backed by RAM bank entries or in-flight SSD
        persistence. Returns None when the bank exposes no membership query so
        pruning fails closed."""
        cached_fn = getattr(self.bank, "cached_session_ids", None)
        if not callable(cached_fn):
            return None
        try:
            protected = {str(sid) for sid in (cached_fn() or ()) if sid}
        except Exception:
            return None
        persisting_fn = getattr(self.bank, "persisting_session_ids", None)
        if callable(persisting_fn):
            try:
                protected.update(str(sid) for sid in (persisting_fn() or ()) if sid)
            except Exception:
                return None
        return protected

    def _maybe_evict_stale(self) -> int:
        if not math.isfinite(self.idle_ttl_s):
            return 0
        if time.monotonic() - self._last_stale_sweep_s < _SESSION_STALE_SWEEP_INTERVAL_S:
            return 0
        return self.evict_stale()

    def prune_bankless_anon_sessions(
        self,
        *,
        keep_session_id: str | None = None,
    ) -> int:
        """Drop oldest idle ``anon-*`` session records holding no RAM bank
        entries or active persistence work (#546).

        Named sessions stay governed by ``idle_ttl_s`` (``evict_stale``), and
        SSD cold-tier entries are never cleared here, so named continuity,
        in-flight/busy slots, and later SSD restores stay intact while
        unbounded anonymous streams remain bounded in host memory.
        """
        evicted_ids: list[str] = []
        with self._lock:
            if len(self._sessions) <= _MAX_BANKLESS_ANON_SESSIONS:
                return 0
            protected = self._bank_protected_session_ids()
            if protected is None:
                return 0
            candidates = [
                (session.last_access_s, sid, session)
                for sid, session in self._sessions.items()
                if sid != keep_session_id
                and sid.startswith("anon-")
                and sid not in protected
            ]
            excess = len(candidates) - _MAX_BANKLESS_ANON_SESSIONS
            if excess <= 0:
                return 0
            candidates.sort(key=lambda item: item[0])
            has_entries_fn = getattr(self.bank, "has_session_entries", None)
            for _ts, sid, session in candidates:
                if excess <= 0:
                    break
                with session._release_guard:
                    if not self._session_evictable_under_guard(session):
                        continue
                    if callable(has_entries_fn) and has_entries_fn(sid):
                        continue
                    if self._sessions.pop(sid, None) is not None:
                        evicted_ids.append(sid)
                        excess -= 1
        forget = getattr(self.bank, "forget_session_metadata", None)
        if callable(forget):
            for sid in evicted_ids:
                try:
                    forget(sid)
                except Exception:
                    pass
        return len(evicted_ids)

    def peek(self, session_id: str) -> EngineSession | None:
        """Read-only lookup: no creation, no touch. Pre-encode consumers
        (committed-reasoning canonicalization) must not mint sessions or
        refresh TTLs for requests that may never adopt the id."""
        with self._lock:
            return self._sessions.get(session_id)

    def _sessions_snapshot(self) -> list[EngineSession]:
        with self._lock:
            return list(self._sessions.values())

    def abort_cross_session_postcommits(
        self,
        *,
        except_session_id: str | None,
        reason: str = "cross_session_foreground_preempted",
    ) -> dict[str, Any] | None:
        """Abort every OTHER session's pending idle postcommit.

        The idle postcommit's foreground grace exists so a SAME-session
        follow-up request can profit from the commit it is waiting on
        (agent tool loops: losing that commit costs a 2-4k block-salvage
        re-prefill). A request from a DIFFERENT session gains nothing from
        someone else's commit — it just pays the commit's runtime and its
        memory-bandwidth residue (2026-08-05 showdown receipts: 0.5-3.5GB
        retokenized_history jobs finishing inside the 2s grace taxed the
        next request's TTFT by the job's remaining runtime and degraded
        its decode ~30-50% at <2s cadence). Called at request admission,
        off the scheduler-owner thread. Best-effort: a job past its last
        abort check still completes; that window is a few hundred ms.

        Marathon exception (#432, reporter nomishbhardwaj): that trade
        inverts once the foreign commit is huge. A 130-token vision request
        interleaved into a 200k-token agent session killed the session's
        pending commit at admission every time, and the deep session then
        paid a 316s full re-prefill (measured: cached=0 at 207k, cached=18432
        of 114655 at 115k) to save the vision request a few seconds. When
        MTPLX_POSTCOMMIT_MARATHON_PROTECT_TOKENS is set, a commit at or above
        that size keeps a bounded grace instead of dying here; see
        EngineSession.cross_session_postcommit_protection for the bound.
        """
        aborted: list[str] = []
        protected: list[dict[str, Any]] = []
        protect_tokens = _marathon_postcommit_protect_tokens()
        grace_s = _marathon_postcommit_wait_s()
        for other in self._sessions_snapshot():
            session_id = getattr(other, "session_id", None)
            if except_session_id is not None and session_id == except_session_id:
                continue
            try:
                if not other.has_pending_postcommit():
                    continue
                if protect_tokens > 0:
                    grant = other.cross_session_postcommit_protection(
                        protect_tokens=protect_tokens,
                        grace_s=grace_s,
                    )
                    if grant is not None:
                        protected.append(grant)
                        continue
                outcome = other.abort_pending_postcommit(reason)
                if outcome.get("aborted"):
                    aborted.append(str(session_id))
            except BaseException:
                continue
        if not aborted and not protected:
            return None
        result: dict[str, Any] = {
            "count": len(aborted),
            "sessions": aborted[:8],
            "reason": reason,
        }
        if protected:
            result["marathon_protected"] = protected[:8]
            result["marathon_protected_count"] = len(protected)
        return result

    def _claude_code_side_request(
        self,
        session_id: str,
        prompt_ids: list[int] | tuple[int, ...] | None,
        lowered_headers: Mapping[str, Any],
        *,
        tools_active: bool | None = None,
        stream: bool | None = None,
    ) -> str | None:
        """Why a request named into a Claude Code conversation is not that
        conversation, or None when it is.

        Claude Code stamps its session id on its side requests too (the
        session title, the auto-mode safety classifier, the Bash command
        prefix check). Their prompts share nothing with the conversation's.
        Taking the conversation's session would replace its committed stream,
        which the next turn's reasoning re-insertion and token splice read,
        and abort its pending commit.

        Claude Code names the request class itself in
        x-claude-code-request-class when CLAUDE_CODE_GATEWAY_HINT_HEADERS=1
        (2.1.273 on; off by default for a custom endpoint): ``auxiliary`` is
        a side request, ``main``, ``subagent``, ``workflow`` and
        ``compaction`` belong to the conversation. Without the header, a
        request that does not share the conversation's first
        _COMMON_PREFIX_REUSE_MIN_TOKENS tokens (its system prompt and tool
        contract) is resolved by its own prompt, unless a streaming tool-bearing
        turn still satisfies shifted-preamble recovery (>= 50% overlap on the
        leading 512-token instruction head, >= 75% over committed[:4096], and
        post-preamble conversation-body continuity when committed >= 8192). A compacted or
        rewound conversation keeps those tokens, so it keeps its session; a
        session shorter than that has nothing to protect and is taken as
        before.

        The conversation is known by the prompt of its newest turn and by what
        it committed. The safety check of a session's first tool call comes a
        few milliseconds after that answer's last frame, before its commit: on
        26 December 2026 it found nothing committed, took the session, and
        253,739 tokens left memory as superseded. When nothing is known at all
        (the engine started between an answer and its check), a long request
        without tools that is not streamed is a side request by its shape: the
        conversation's own requests always stream or bring tools.
        """
        request_class = (
            str(lowered_headers.get("x-claude-code-request-class") or "")
            .strip()
            .lower()
        )
        if request_class == "auxiliary":
            return "request_class_auxiliary"
        if request_class in _CLAUDE_CODE_CONVERSATION_REQUEST_CLASSES:
            return None
        if not prompt_ids:
            return None
        session = self.peek(session_id)
        span = _COMMON_PREFIX_REUSE_MIN_TOKENS
        streams = () if session is None else (session.turn_prompt_ids, session.committed_token_ids)
        known = [stream for stream in streams if len(stream) >= span]
        if not known:
            shaped_like_a_check = tools_active is False and stream is False and len(prompt_ids) >= span
            return "long_without_tools_and_not_streamed" if shaped_like_a_check else None
        opening = tuple(int(token) for token in prompt_ids[:span])
        if any(stream[:span] == opening for stream in known):
            return None
        if (
            tools_active is True
            and stream is not False
            and any(self._shifted_conversation_preamble(stream, prompt_ids) for stream in known)
        ):
            return None
        return "prompt_does_not_share_the_conversation_prefix"

    @staticmethod
    def _shift_invariant_chunk_overlap(
        reference: tuple[int, ...],
        query: tuple[int, ...],
        *,
        chunk: int,
        min_overlap: float,
    ) -> bool:
        """True when non-overlapping ``chunk``-token slices of ``query`` hit at
        least ``min_overlap`` against sliding ``chunk``-token windows of
        ``reference``, advancing past each matched window so repeated
        delimiters cannot spoof overlap."""
        if len(reference) < chunk or len(query) < chunk:
            return False
        query_counts = Counter(
            query[i : i + chunk]
            for i in range(0, len(query) - chunk + 1, chunk)
        )
        total_chunks = (len(query) - chunk) // chunk + 1
        if total_chunks <= 0:
            return False
        needed = math.ceil(total_chunks * min_overlap)
        matched = 0
        i = 0
        limit = len(reference) - chunk + 1
        while i < limit:
            shingle = reference[i : i + chunk]
            remaining = query_counts.get(shingle, 0)
            if remaining > 0:
                query_counts[shingle] = remaining - 1
                matched += 1
                if matched >= needed:
                    return True
                i += chunk
            else:
                i += 1
        return False

    @classmethod
    def _shifted_conversation_preamble(
        cls,
        committed: tuple[int, ...],
        prompt_ids: list[int] | tuple[int, ...],
    ) -> bool:
        """True when ``prompt_ids`` continues ``committed`` across a small
        leading preamble shift (for example a mid-session model or effort
        switch or ``<system-reminder>`` reorganization).

        Requires all of:
        1. Leading instruction-head continuity (``[:512]``, >= 50% 16-token
           shift-invariant chunk overlap) so a subagent starting with a
           different role/system prompt fails immediately.
        2. Full preamble continuity (``[:4096]``, >= 75% 16-token
           shift-invariant chunk overlap) so sharing only the tool-schema tail
           cannot spoof a match.
        3. When ``len(committed) >= 8192`` (a real multi-turn conversation),
           post-preamble conversation-body continuity: sample up to 64
           evenly-spaced 16-token chunks from ``committed[4096:]`` and verify
           at least 25% (minimum 4 chunks) appear in ``prompt_ids[4096:]`` in
           a single O(len) sliding scan.
        """
        span = _COMMON_PREFIX_REUSE_MIN_TOKENS
        chunk = _CLAUDE_CODE_PREAMBLE_SHIFT_CHUNK_TOKENS
        if len(committed) < span or len(prompt_ids) < span:
            return False
        head_span = min(span, _CLAUDE_CODE_PREAMBLE_HEAD_TOKENS)
        if not cls._shift_invariant_chunk_overlap(
            committed[:head_span],
            as_token_tuple(prompt_ids[:head_span]),
            chunk=chunk,
            min_overlap=_CLAUDE_CODE_PREAMBLE_HEAD_MIN_OVERLAP,
        ):
            return False
        if not cls._shift_invariant_chunk_overlap(
            committed[:span],
            as_token_tuple(prompt_ids[:span]),
            chunk=chunk,
            min_overlap=_CLAUDE_CODE_PREAMBLE_SHIFT_MIN_OVERLAP,
        ):
            return False
        if len(committed) >= span + chunk * _CLAUDE_CODE_PREAMBLE_BODY_MIN_MATCHES:
            # Sample strictly from the final 512 tokens of the committed
            # conversation (the most recent user/assistant exchange), requiring
            # >= 50% overlap so even an 8K-32K shared tool schema followed by
            # 512 unrelated message tokens cannot let a subagent hijack its
            # parent's named session ID.
            tail_window = 512
            tail_start = max(span, len(committed) - tail_window)
            committed_body = committed[tail_start:]
            prompt_body = prompt_ids[span:]
            if len(prompt_body) < chunk:
                return False
            n_probes = min(
                _CLAUDE_CODE_PREAMBLE_BODY_PROBES,
                len(committed_body) // chunk,
            )
            if n_probes < _CLAUDE_CODE_PREAMBLE_BODY_MIN_MATCHES:
                return False
            body_max_start = len(committed_body) - chunk
            if n_probes == 1:
                probe_starts = (0,)
            else:
                probe_starts = tuple(
                    (k * body_max_start) // (n_probes - 1)
                    for k in range(n_probes)
                )
            probe_counts = Counter(
                committed_body[pos : pos + chunk] for pos in probe_starts
            )
            needed_body = max(
                _CLAUDE_CODE_PREAMBLE_BODY_MIN_MATCHES,
                math.ceil(n_probes * 0.50),
            )
            first_tokens = {shingle[0] for shingle in probe_counts}
            matched_body = 0
            i = 0
            body_limit = len(prompt_body) - chunk + 1
            while i < body_limit:
                if prompt_body[i] in first_tokens:
                    shingle = as_token_tuple(prompt_body[i : i + chunk])
                    remaining = probe_counts.get(shingle, 0)
                    if remaining > 0:
                        probe_counts[shingle] = remaining - 1
                        matched_body += 1
                        if matched_body >= needed_body:
                            return True
                        i += chunk
                        continue
                i += 1
            return False
        return True

    def _begin_on_fresh_anon_session(self, cancel_event: Any | None) -> EngineSession:
        while True:
            session_id = _new_anon_session_id()
            with self._lock:
                if session_id in self._sessions:
                    continue
                fresh = EngineSession(session_id, idle_ttl_s=self.idle_ttl_s)
                with fresh._release_guard:
                    fresh._lock.acquire(blocking=False)
                    fresh._hold_for_generation(cancel_event)
                self._sessions[session_id] = fresh
                fresh.touch()
            self.prune_bankless_anon_sessions(keep_session_id=session_id)
            self._maybe_evict_stale()
            return fresh

    def _try_acquire_registered(
        self,
        session: EngineSession,
        cancel_event: Any | None,
    ) -> tuple[EngineSession, bool, bool]:
        """Atomically ensure ``session.session_id`` is registered and attempt a
        non-blocking slot acquire so eviction cannot detach an in-flight owner."""
        with self._lock:
            current = self._sessions.get(session.session_id)
            if current is None:
                self._sessions[session.session_id] = session
                current = session
            current.touch()
            with current._release_guard:
                if current._lock.acquire(blocking=False):
                    current._hold_for_generation(cancel_event)
                    return current, True, False
                releasing = current._release_seq % 2 == 1
        return current, False, releasing

    def _confirm_acquired_registered(
        self,
        acquired: EngineSession,
    ) -> tuple[EngineSession, bool]:
        """After a blocking or handoff acquire, verify ``acquired`` is still
        the canonical registered record for its session id."""
        with self._lock:
            live = self._sessions.get(acquired.session_id)
            if live is None:
                self._sessions[acquired.session_id] = acquired
                acquired.touch()
                return acquired, True
            if live is acquired:
                acquired.touch()
                return acquired, True
        acquired.end_generation()
        return live, False

    @contextmanager
    def generation_slot(
        self,
        session: EngineSession,
        *,
        source: str | None = None,
        cancel_event: Any | None = None,
        handoff_out: dict[str, Any] | None = None,
    ) -> Iterator[EngineSession]:
        """Hold ``session`` for one generation. No request is refused.

        Two requests that find one session at the same moment both run, the
        second on a fresh anonymous session: parallel clients without session
        ids (#94), Claude Code's side requests, a chat asked twice. A session
        the client NAMED is waited for in one case: when the generation
        holding it has already been cancelled, the request is the same
        conversation coming back after a Stop, so it waits (bounded,
        ``_cancelled_holder_handoff_wait_s``) for the old generation to let
        go. ``cancel_event`` is this request's own cancel signal; the receipt
        of a wait lands in ``handoff_out``.
        """
        target = session
        acquired: EngineSession | None = None
        if source == READS_ALONG_SOURCE:
            # The turn that is running has taken the chat's saved state, the only copy there is, and leaves it in
            # the bank again when it ends. Started beside it, a summary would read the whole chat a second time.
            # Neither the dashboard nor the anonymous slot names the parent
            # after the fork. Keep its state through admission and decoding,
            # including any new checkpoint published while the summary waits.
            protect = getattr(self.bank, "protect_read_along_parent", None)
            with protect(session.session_id) if callable(protect) else nullcontext():
                session.wait_for_running_turn(cancel_event)
                acquired = self._begin_on_fresh_anon_session(cancel_event)
                try:
                    yield acquired
                finally:
                    acquired.end_generation()
            return
        while acquired is None:
            target, got_slot, releasing = self._try_acquire_registered(
                target, cancel_event
            )
            if got_slot:
                acquired = target
                break
            if releasing and target.try_begin_generation(cancel_event=cancel_event):
                candidate, confirmed = self._confirm_acquired_registered(target)
                if confirmed:
                    acquired = candidate
                    break
                target = candidate
                continue
            if str(source or "") not in IMPLICIT_SESSION_SOURCES:
                handoff = target.wait_for_cancelled_holder(
                    cancel_event=cancel_event
                )
                if handoff_out is not None and handoff.get("outcome") not in {
                    "holder_not_cancelled",
                    "disabled",
                }:
                    handoff_out.update(handoff)
                if handoff.get("acquired"):
                    candidate, confirmed = self._confirm_acquired_registered(target)
                    if confirmed:
                        acquired = candidate
                        break
                    target = candidate
                    continue
            acquired = self._begin_on_fresh_anon_session(cancel_event)
        try:
            yield acquired
        finally:
            acquired.end_generation()

    def longest_prefix_session(self, token_ids: list[int] | tuple[int, ...]) -> EngineSession | None:
        tokens = as_token_tuple(token_ids)
        best: EngineSession | None = None
        for session in self._sessions_snapshot():
            prefix = session.committed_token_ids
            if not prefix:
                continue
            if len(prefix) > len(tokens):
                continue
            if tokens[: len(prefix)] != prefix:
                continue
            if best is None or len(prefix) > len(best.committed_token_ids):
                best = session
        return best

    def best_common_prefix_session(
        self, token_ids: list[int] | tuple[int, ...]
    ) -> tuple["EngineSession | None", int]:
        """Deepest shared-prefix session past the reuse thresholds, or None.

        Identity continuity for mutated histories: when a mid-prefix byte
        changed (transcript compaction flip, client edit-rewrite), the exact
        longest_prefix_session misses and a fresh anon id would fork the
        session bank. Restores already handle mid-prefix divergence via
        boundary clones, so adopting the mutated conversation's existing id
        is strictly better than forking. A 64-token probe rejects unrelated
        sessions before the O(prefix) compare.
        """
        tokens = as_token_tuple(token_ids)
        if not tokens:
            return None, 0
        probe = tokens[:_COMMON_PREFIX_PROBE_TOKENS]
        best: EngineSession | None = None
        best_common = 0
        boundary_best: EngineSession | None = None
        boundary_common = 0
        for session in self._sessions_snapshot():
            prefix = session.committed_token_ids
            if not prefix:
                continue
            if prefix[: len(probe)] != probe[: len(prefix)]:
                continue
            common = common_prefix_len(prefix, tokens)
            if unmatched_image_history(prefix, common):
                continue
            if common > best_common:
                best_common = common
                best = session
            if (
                common > boundary_common
                and session.turn_boundary_at(common) is not None
                and (
                    common >= _COMMON_PREFIX_REUSE_MIN_TOKENS
                    or session.generated_tokens_matched(common)
                    >= _GENERATED_TURN_MATCH_MIN_TOKENS
                )
            ):
                boundary_common = common
                boundary_best = session
        if best is not None and best_common >= _common_prefix_reuse_threshold(len(tokens)):
            return best, best_common
        # The same conversation resent with its history re-rendered (#446):
        # the shared prefix ends where this session started generating a
        # turn, whatever fraction of the new prompt that is.
        if boundary_best is not None:
            return boundary_best, boundary_common
        return None, 0

    def pending_near_prefix_session(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        max_token_gap: int | None = None,
        min_matched_tokens: int | None = None,
    ) -> tuple[EngineSession | None, int]:
        """Return a pending-postcommit session with a near-exact prompt prefix."""
        tokens = as_token_tuple(token_ids)
        gap_limit = (
            _near_prefix_max_token_gap()
            if max_token_gap is None
            else max(0, int(max_token_gap))
        )
        min_match = (
            _near_prefix_min_match_tokens()
            if min_matched_tokens is None
            else max(1, int(min_matched_tokens))
        )
        best: EngineSession | None = None
        best_matched = 0
        block_size = _prefix_block_size()
        block_min_match = max(block_size, _block_prefix_min_match_tokens())
        for session in self._sessions_snapshot():
            if not session.has_pending_postcommit():
                continue
            prefix = session.committed_token_ids
            if not prefix:
                continue
            matched = common_prefix_len(tokens, prefix)
            gap = len(prefix) - matched
            required_match = min(min_match, max(1, len(prefix) - gap_limit))
            safe_block = min(
                block_aligned_prefix_len(matched, block_size=block_size),
                len(prefix),
                len(tokens),
            )
            near_match = gap >= 0 and gap <= gap_limit and matched >= required_match
            block_match = (
                _block_prefix_restore_enabled()
                and safe_block >= block_min_match
                and safe_block >= 2
            )
            if not near_match and not block_match:
                continue
            if unmatched_image_history(prefix, matched):
                continue
            candidate_matched = int(matched if near_match else safe_block)
            if best is None or candidate_matched > best_matched or (
                candidate_matched == best_matched and len(prefix) > len(best.committed_token_ids)
            ):
                best = session
                best_matched = candidate_matched
        return best, best_matched

    def nearest_prefix_session(
        self,
        token_ids: list[int] | tuple[int, ...],
    ) -> tuple[EngineSession | None, int]:
        tokens = as_token_tuple(token_ids)
        best: EngineSession | None = None
        best_len = 0
        for session in self._sessions_snapshot():
            prefix = session.committed_token_ids
            if not prefix:
                continue
            matched = common_prefix_len(tokens, prefix)
            if matched > best_len:
                best = session
                best_len = matched
        return best, best_len

    def _prefix_diagnostic(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        selected: EngineSession | None = None,
        matched: int | None = None,
        exact: bool = False,
    ) -> dict[str, Any]:
        tokens = as_token_tuple(token_ids)
        if selected is None:
            session, matched = self.nearest_prefix_session(tokens)
        else:
            session = selected
            if matched is None:
                matched = len(session.committed_token_ids)
        if session is None:
            return {
                "prompt_len": len(tokens),
                "exact_prefix_match": False,
                "best_session_id": None,
                "best_prefix_len": 0,
                "matched_prefix_len": 0,
                "divergence_at_token": None,
                "reason": "no_existing_session_prefix",
            }
        divergence_at = None if exact else matched
        boundary = block_aligned_prefix_len(
            matched,
            block_size=_prefix_block_size(),
        )
        return {
            "prompt_len": len(tokens),
            "exact_prefix_match": bool(exact),
            "best_session_id": session.session_id,
            "best_prefix_len": len(session.committed_token_ids),
            "matched_prefix_len": int(matched),
            "nearest_boundary_tokens": int(boundary),
            "new_prefill_tokens": max(0, len(tokens) - int(boundary)),
            "divergence_at_token": divergence_at,
            "best_token_hash": session.committed_hash(),
            "reason": "exact_prefix_match" if exact else "prefix_divergence_at_token",
        }

    def in_flight_session_ids(self) -> set[str]:
        """Sessions whose generation slot is held right now.

        Read without taking any slot: taking one here would fork a request
        that arrives during a release. The slot's own flag and lock are the
        truth.
        """

        return {
            session.session_id
            for session in self._sessions_snapshot()
            if session.in_flight or session._lock.locked()
        }

    def release_idle_sessions(
        self,
        target_bytes: int | None,
        *,
        keep_session_ids: Any = (),
        protect_tokens: list[int] | tuple[int, ...] | None = None,
        restore_identity: dict[str, Any] | None = None,
        reason: str = "idle_session_release",
        write_out_before_release: bool = False,
        durable_only: bool = False,
        max_session_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Give back the memory of conversations that are not generating.

        ``durable_only``: only conversations the cold tier holds whole leave
        RAM (``SessionBank.release_sessions``), and a conversation whose
        postcommit is still pending is skipped, not aborted: the state it is
        about to bank is on no disk. ``max_session_bytes`` skips a
        conversation holding more than that in RAM.

        The bank holds the arrays (snapshots, live caches, leases); this
        manager knows which sessions are generating. A coding agent's
        compaction arrives as a new session while the conversation it
        summarizes waits for the answer: that conversation is idle, and its
        state is exactly the memory the compaction needs (the 2026-09-26
        field report: 13 refusals in a row until a restart).
        ``keep_session_ids`` adds the caller's incoming and in-flight
        sessions to the ones generating now; the prompt's own restore
        sources are kept by the bank (``SessionBank.restore_plan``).

        Ownership: each session is evicted while this release holds its
        generation slot (``EngineSession.begin_release_hold``), taken without
        waiting; a session whose slot a request holds is skipped, whenever
        that request arrived. A session with no record is evicted with the
        registry locked, so a request creating its record waits until the
        eviction is done. A released session's pending postcommit is
        aborted (it would rebuild what was just freed). Its record stays:
        the committed tokens serve canonicalization, token-splice recovery
        and turn boundaries when the conversation comes back, and the
        admission estimate reads the bank's coverage, not the record.
        """

        kept = {str(session_id) for session_id in (keep_session_ids or ()) if session_id}
        kept |= self.in_flight_session_ids()
        postcommits_aborted: list[str] = []

        def hold(session_id: str):
            self._lock.acquire()
            session = self._sessions.get(session_id)
            if session is None:
                return self._lock.release
            self._lock.release()
            if not session.begin_release_hold():
                return None
            try:
                if durable_only and session.has_pending_postcommit():
                    session.end_release_hold()
                    return None
                if session.has_pending_postcommit():
                    outcome = session.abort_pending_postcommit(reason)
                    if outcome.get("aborted"):
                        postcommits_aborted.append(session_id)
            except BaseException:
                session.end_release_hold()
                raise
            return session.end_release_hold

        try:
            receipt = self.bank.release_sessions(
                target_bytes,
                keep_session_ids=kept,
                protect_tokens=protect_tokens,
                restore_identity=restore_identity,
                hold_session=hold,
                reason=reason,
                write_out_before_release=write_out_before_release,
                durable_only=durable_only,
                max_session_bytes=max_session_bytes,
            )
        except QueuedPersistenceCancelError as exc:
            # The release happened; a queued job it could not cancel still
            # holds its entry. The caller gets the receipt and the failure.
            if isinstance(exc.receipt, dict):
                exc.receipt["postcommits_aborted"] = len(postcommits_aborted)
                exc.receipt["kept_sessions"] = sorted(kept)
            raise
        receipt["postcommits_aborted"] = len(postcommits_aborted)
        receipt["kept_sessions"] = sorted(kept)
        return receipt

    def evict_stale(self) -> int:
        """Drop the records (and bank entries) of sessions idle past their TTL.

        Never a session whose slot is owned: each record is checked and
        dropped under its own ``_release_guard``, the guard a request's
        non-blocking acquire and a release hold take the slot and set the
        flag under, and a slot taken by a waiting acquire whose flag has not
        landed yet counts as owned (the review of 23a94abf: paused between
        taking the slot and setting ``in_flight``, the record was dropped,
        and the next request created and took a second one under the same
        id: two held slots for one session).
        """

        now = time.time()
        stale_ids: list[str] = []
        with self._lock:
            self._last_stale_sweep_s = time.monotonic()
            parents = getattr(self.bank, "read_along_parents", ())
            for session_id, session in list(self._sessions.items()):
                if session_id in parents:
                    continue
                if not session.is_stale(now_s=now):
                    continue
                with session._release_guard:
                    if not self._session_evictable_under_guard(session):
                        continue
                    self._sessions.pop(session_id, None)
                stale_ids.append(session_id)
            for session_id in stale_ids:
                self.bank.clear(session_id=session_id)
        return len(stale_ids)

    def clear_session(self, session_id: str) -> dict[str, Any]:
        """Forget one chat: its states in memory and the save still to come."""

        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is not None:
            session.abort_pending_postcommit("session_cleared")
        return {
            "session_id": session_id,
            "existed": session is not None,
            "bank_entries_cleared": self.bank.clear(session_id=session_id),
        }

    def clear_all(self) -> dict[str, Any]:
        with self._lock:
            sessions = len(self._sessions)
            self._sessions.clear()
        bank_entries = self.bank.clear()
        return {"sessions_cleared": sessions, "bank_entries_cleared": bank_entries}

    def quiesce(self, *, reason: str = "admin_cache_clear") -> dict[str, Any]:
        """Abort pending idle maintenance so a clear leaves nothing running.

        Dropping sessions/entries alone leaves two kinds of background work
        alive: per-session idle postcommits (retokenize + snapshot on the
        model thread) and the SSD cold-tier writer's deferred-encode queue,
        whose PendingWrite items pin full cache snapshots in memory until
        encoded. A benchmark-boundary or operator "clear cache" call means
        "clean slate": without this, work queued by earlier traffic keeps
        stealing GPU/memory bandwidth from the rows measured after the clear
        (observed 2026-07-05: 8k cold prefill 790 tok/s on a fresh daemon vs
        ~650 mid-sweep, and 90-107 GB active-memory peaks during
        post-128k-row batch phases from queued 128k snapshot encodes).
        """

        aborted = 0
        for session in self._sessions_snapshot():
            record = getattr(session, "_pending_postcommit", None)
            if record is None:
                continue
            future = getattr(record, "future", None)
            done = getattr(future, "done", None)
            if callable(done):
                try:
                    if done():
                        continue
                except BaseException:
                    pass
            abort = getattr(record, "abort", None)
            if callable(abort):
                try:
                    abort(reason)
                    aborted += 1
                except BaseException:
                    pass
        # Cancel (not flush) queued SSD writes: after a clear they describe
        # discarded state, and deferred-encode backlogs from long-context
        # rows pin snapshots for minutes while starving foreground decode.
        cancelled = 0
        cold_tier = getattr(self.bank, "cold_tier", None)
        for cancel in (
            getattr(self.bank, "cancel_queued_saves", None),
            getattr(cold_tier, "cancel_pending", None),
        ):
            if callable(cancel):
                try:
                    cancelled += int(cancel())
                except BaseException:
                    pass
        # Bounded wait for the (at most one) in-flight encode to finish so
        # the response reflects a genuinely idle writer.
        flushed = self.flush_cold_tier(timeout_s=10.0)
        return {
            "postcommits_aborted": aborted,
            "ssd_writes_cancelled": cancelled,
            "cold_tier_flushed": bool(flushed),
        }

    def archive_cold_tier(self) -> dict[str, Any]:
        archive = getattr(self.bank, "archive_cold_tier", None)
        if not callable(archive):
            return {"archived": False, "reason": "ssd_cache_archive_unavailable"}
        return archive()

    def flush_cold_tier(self, *, timeout_s: float = 30.0) -> bool:
        flush = getattr(self.bank, "flush_cold_tier", None)
        if not callable(flush):
            return True
        return bool(flush(timeout_s=timeout_s))

    def list_sessions(self) -> dict[str, Any]:
        self.evict_stale()
        sessions = sorted(
            (session.to_admin_dict() for session in self._sessions_snapshot()),
            key=lambda row: row["last_access_s"],
            reverse=True,
        )
        return {
            "sessions": sessions,
            "count": len(sessions),
            "session_bank": self.bank.to_dict(),
            "last_prefix_diagnostic": self.last_prefix_diagnostic,
        }
