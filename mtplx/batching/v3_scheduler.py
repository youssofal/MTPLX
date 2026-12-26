"""Unified Non-HOL Continuous Batching Scheduler (B = 1..16) for MTPLX v3.

Implements V3 continuous-batching scheduler with prefix isolation, bounded-scan admission, and device-scaled work budgets:
- **Planner-priced lane cap (B = 1..16):** Derived from
  ``memory_plan.recommended_max_lanes(ram_gb, model_profile, context_len)`` and
  ``plan_unified_admission(...)`` so constrained Macs stay at ``B = 1`` while
  high-RAM Macs scale cleanly up to ``B = 16``.
- **Exact runtime batch width (ZERO fixed padding buckets):** Executes exact
  runtime cohorts ``B = 1, 2, 3, 5, ..., 16`` with zero wasteful power-of-two
  padding buckets.
- **Row-budget microbatching (sum(W_i) <= 64) + device-throughput-scaled CB
  work caps:** Automatically partitions active verify/decode cohorts whose
  aggregate rows exceed 64 (e.g. ``B = 16 x W = 16 = 256`` rows -> 4x 64-row
  microbatches on M5 Max, or tighter CB slices on 8-core M1/M2 to stay smooth
  and clear of GPU watchdog #422). Never uses a hardcoded M5 250M constant.
- **Zero HOL blocking:** Bounded non-HOL scan across the waiting queue (per-slot
  hold epoch, never a global queue stall) and anti-starvation reservation.
- **Reading beside writers:** a prompt is read in wide chunks that pause between
  layers, so every writing request gets its round on time (``read_budget_s``).
- **Per-slot / context-local ``RoundContext``:** Carries ``prefill_len``,
  request-local ``request_width`` (so S-Mode precision NEVER depends on
  concurrent batch ``M``), ``profile_digest``, counter-based ``RngCounter``,
  and cancellation token via ``contextvars.ContextVar`` — zero mutable
  process-wide environment variables.
- **Integrated COW Prefix + ``mtplx_prefix_waiter``:** Coalesces concurrent
  requests sharing an uncached prompt prefix behind a single leader with
  deadlock-free leader-cancel promotion, zero-budget follower clean refusal,
  and immutable read-only shared prefix pages with COW private tails.
- **Self-contained server adapter (``V3ServerSchedulerAdapter``):** Clean
  call-site bridge for W2-8 wiring into ``mtplx/server/openai.py`` producing
  frozen Contract C2 (``RoundSlotInput``), C5 (``StorageAdmission``), and C6
  (``RuntimeReceipt``) records.

Pure standard library (zero MLX import at module load).
"""

from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import Future
import contextlib
import contextvars
import ctypes
import ctypes.util
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import lru_cache, partial
import inspect
import math
import re
from statistics import median
import sys
import threading
import time
import traceback
from typing import Any, Callable, Iterator, Mapping, Protocol, Sequence

from .. import progress_heartbeat
from ..engine.contracts import (
    BANK_SCHEMA_VERSION,
    ChipTier,
    ComputeMode,
    DecisionCommit,
    EnergySource,
    ExecutionProfile,
    KvLayout,
    NATIVE_API_VERSION,
    RngCounter,
    RoundSlotInput,
    RuntimeReceipt,
    StopReason,
    StorageAdmission,
    parse_compute_mode,
    parse_kv_layout,
)
from ..memory_plan import (
    BANK_CAP_BYTES,
    GIB,
    MAX_CONCURRENT_LANES,
    UnifiedAdmissionBudget,
    os_headroom_floor_bytes,
    plan_unified_admission,
    recommended_max_lanes,
)
from ..token_ids import as_token_tuple
from ..token_prefix import common_prefix_len
from .admission import (
    QWEN4_GROWTH_ROWS,
    QWEN4_SHORT_ANSWER_ROWS,
    QWEN4_SOLO_GROWTH_ROWS,
    Qwen4BatchCapacity,
    Qwen4PagedCapacity,
    qwen4_capacity_rows,
)
from .buckets import V3CohortKey
from .cow_prefix import (
    CowPrefixStore,
    CowSlotView,
    compute_token_prefix_hash,
)
from .layer_slices import LayerCosts, WEIGHTS_AS_TOKENS
from .prefix_waiter import (
    MtplxPrefixWaiter,
    PrefixWaitKey,
    PrefixWaitRefusal,
    PrefixWaitRole,
    PrefixWaitStatus,
    PrefixWaitTicket,
    ZeroBudgetRefusalError,
)
from .state import RequestPhase, RequestPriority

#: Hard linear-kernel microbatch row ceiling (M <= 64 class).
MAX_MICROBATCH_ROWS: int = 64
#: Default minimum shared prefix length eligible for leader/follower coalescing.
DEFAULT_MIN_COALESCE_PREFIX_TOKENS: int = 64
#: Default per-CB target duration (ms) for interactive watchdog safety (#422).
DEFAULT_TARGET_CB_MS: float = 8.0
#: Default short-prefill fast-track threshold (tokens).
DEFAULT_SHORT_PREFILL_FAST_TRACK_TOKENS: int = 1024
#: Longest pause a writing stream may see while someone else reads a prompt. The product limit
#: is 80 ms at the 95th percentile and never 250 ms; 5 ms are left for the host.
_WRITER_GAP_S: float = 0.075
#: The same while only agents write, or more chats at once than anybody watches. The whole job ends
#: sooner when prompts that wait are read first: a round for five costs hardly more than one for two.
#: The 70 ms up to the limit are left for a join, or a layer that takes longer than expected.
_AGENTS_GAP_S: float = 0.180
#: So many chats at work at once, writing or waiting to be read, are a program's, even if its client does
#: not say so: a benchmark with a Pi in every pane. Whoever came back waited three times as long as alone.
_A_CROWD_OF_CHATS: int = 4
#: With many writers one round alone nears that pause. Reading still gets this much GPU time per
#: second of writing, so a newcomer never waits for the others to finish.
_READ_PER_ROUND: float = 0.6
#: The same while a chat that writes has agents of its own that still have to read: as much as beside a chat with rounds
#: of 30 ms, but no longer pause than agents have among themselves. With slow rounds a third of the GPU was left for
#: them. They came back after 27 to 80 s, and the chat needs what they find.
_READ_FOR_OWN_AGENTS: float = 1.5
#: Short prompts go first, and with more agents than the Mac can serve there is always another short one: of 24, 17 had
#: no first word after 80 s. So after this many seconds every further one counts as so many tokens less to read.
_PATIENCE_S: float = 30.0
_A_SECOND_OF_WAITING: int = 200
#: A wide chunk. From this width on an M5 has the faster attention, at any depth.
_WIDE_READ_TOKENS: int = 2048
#: Beside writers, prompts share one chunk up to here. Past it they lose more by waiting for each
#: other than they save by reading the expert weights once and joining the group together.
_SHARED_READ_TOKENS: int = 1024
_MIN_READ_TOKENS: int = 256
#: Prompt tokens per second and GPU cores it was seen on, until this Mac has read its first chunk.
_READ_RATE_PRIOR: dict[ChipTier, tuple[float, float]] = {
    ChipTier.M5_NAX: (3200.0, 40.0),
    ChipTier.M3_M4: (1800.0, 32.0),
    ChipTier.M1_M2: (1000.0, 16.0),
    ChipTier.UNKNOWN: (1200.0, 16.0),
}
#: A stretch of reading beside a writer that takes longer than this, and a quarter longer than it was meant to, counts as a stall overrun.
DEFAULT_PREFILL_STALL_OVERRUN_THRESHOLD_S: float = 0.080
#: Bounded decode-round turn before a draining Qwen4 owner rechecks rejoin or yields compactly.
_QWEN4_DRAIN_TURN_ROUNDS: int = 32
_QWEN4_DRAIN_MAX_RECHECK_ROUNDS: int = 256
_QWEN4_PRESSURE_RETRY_BASE_S: float = 0.05
_QWEN4_PRESSURE_RETRY_MAX_S: float = 0.40
#: The longest that a request without room waits on an empty machine for a chat that is being put away.
_QWEN4_PUT_AWAY_MAX_S: float = 30.0


class AdmissionDenialKind(StrEnum):
    """Classification of admission denials for non-HOL retry & refusal policy."""

    HARD = "hard"
    STATIC_UNTIL_RELEASE = "static_until_release"
    TRANSIENT_SOFT = "transient_soft"


# ----------------------------------------- Device-throughput-scaled CB caps


@dataclass(frozen=True)
class DeviceWorkProfile:
    """Device-throughput-scaled command-buffer work budget.

    Scales per-CB work units, prefill chunk width, and decode microbatch row
    limits with actual GPU core count, chip tier, and memory bandwidth so
    8-core M1/M2 stay responsive and clear of macOS watchdog #422 while
    M5 Max / M5 Ultra saturate their wide fabrics without a hardcoded constant.
    """

    chip_name: str
    chip_tier: ChipTier
    gpu_cores: int
    memory_bandwidth_gbps: float
    die_count: int = 1
    target_cb_ms: float = DEFAULT_TARGET_CB_MS
    max_work_units_per_cb: int = 0
    max_prefill_chunk_tokens: int = 2048
    min_prefill_chunk_tokens: int = 128
    max_decode_rows_per_cb: int = MAX_MICROBATCH_ROWS
    min_target_threadgroups: int = 32
    budget_profile: str = ""

    def __post_init__(self) -> None:
        cores = max(1, int(self.gpu_cores))
        dies = max(1, int(self.die_count))
        cb_ms = max(1.0, float(self.target_cb_ms))
        if self.max_work_units_per_cb <= 0:
            tier_mult = {
                ChipTier.UNKNOWN: 1.0,
                ChipTier.M1_M2: 1.0,
                ChipTier.M3_M4: 1.8,
                ChipTier.M5_NAX: 3.2,
            }.get(self.chip_tier, 1.0)
            work_cap = int(round(cores * tier_mult * 1_500_000.0 * (cb_ms / 8.0)))
            object.__setattr__(self, "max_work_units_per_cb", max(4_000_000, work_cap))
        if self.min_target_threadgroups <= 0:
            object.__setattr__(self, "min_target_threadgroups", max(16, cores * 2))
        object.__setattr__(self, "die_count", dies)

    def prefill_chunk_tokens_for_context(
        self,
        context_tokens: int,
        *,
        kv_len: int = 0,
        requested_chunk_cap: int | None = None,
    ) -> int:
        """Compute a CB-safe prefill chunk size given current KV depth and chip throughput."""
        upper = self.max_prefill_chunk_tokens
        if requested_chunk_cap is not None and int(requested_chunk_cap) > 0:
            upper = min(upper, int(requested_chunk_cap))
        lower = min(self.min_prefill_chunk_tokens, upper)
        # Approximate attention + projection work units per chunk token:
        # proportional to (kv_len + 1024) scaled conservatively.
        effective_depth = max(1024, int(kv_len) + 1024)
        work_per_token = max(1, effective_depth * 2)
        budget_tokens = max(lower, int(self.max_work_units_per_cb // work_per_token))
        # Align down to multiples of 64 tokens for clean tile alignment when >= 128.
        if budget_tokens >= 128:
            budget_tokens = (budget_tokens // 64) * 64
        clamped = max(lower, min(upper, budget_tokens))
        if context_tokens > 0:
            return min(int(context_tokens), clamped)
        return clamped

    def effective_decode_row_cap(
        self,
        *,
        max_context_tokens: int = 0,
        hard_row_limit: int = MAX_MICROBATCH_ROWS,
    ) -> int:
        """Compute bounded verify/decode rows per CB, never exceeding ``hard_row_limit``."""
        if self.budget_profile:
            return _KNOWN_CHIP_PROFILES[self.budget_profile].effective_decode_row_cap(
                max_context_tokens=max_context_tokens, hard_row_limit=hard_row_limit
            )
        cap = min(max(1, int(hard_row_limit)), max(1, int(self.max_decode_rows_per_cb)))
        # At very long context (>= 32K) on low-core M1/M2 devices, tighten decode
        # CB row cap further so a single CB never stalls interactive responsiveness.
        if max_context_tokens >= 32_768 and self.chip_tier == ChipTier.M1_M2 and self.gpu_cores <= 16:
            cap = min(cap, max(8, cap // 2))
        elif max_context_tokens >= 65_536 and self.chip_tier == ChipTier.M3_M4 and self.gpu_cores <= 20:
            cap = min(cap, max(16, cap // 2))
        return max(1, cap)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chip_name": self.chip_name,
            **({"budget_profile": self.budget_profile} if self.budget_profile else {}),
            "chip_tier": self.chip_tier.wire_name,
            "gpu_cores": self.gpu_cores,
            "memory_bandwidth_gbps": self.memory_bandwidth_gbps,
            "die_count": self.die_count,
            "target_cb_ms": self.target_cb_ms,
            "max_work_units_per_cb": self.max_work_units_per_cb,
            "max_prefill_chunk_tokens": self.max_prefill_chunk_tokens,
            "min_prefill_chunk_tokens": self.min_prefill_chunk_tokens,
            "max_decode_rows_per_cb": self.max_decode_rows_per_cb,
            "min_target_threadgroups": self.min_target_threadgroups,
        }


_KNOWN_CHIP_PROFILES: dict[str, DeviceWorkProfile] = {
    "m1": DeviceWorkProfile(
        chip_name="Apple M1",
        chip_tier=ChipTier.M1_M2,
        gpu_cores=8,
        memory_bandwidth_gbps=68.25,
        die_count=1,
        max_prefill_chunk_tokens=512,
        min_prefill_chunk_tokens=128,
        max_decode_rows_per_cb=16,
        min_target_threadgroups=16,
    ),
    "m1_pro": DeviceWorkProfile(
        chip_name="Apple M1 Pro",
        chip_tier=ChipTier.M1_M2,
        gpu_cores=16,
        memory_bandwidth_gbps=200.0,
        die_count=1,
        max_prefill_chunk_tokens=1024,
        min_prefill_chunk_tokens=128,
        max_decode_rows_per_cb=24,
        min_target_threadgroups=32,
    ),
    "m1_max": DeviceWorkProfile(
        chip_name="Apple M1 Max",
        chip_tier=ChipTier.M1_M2,
        gpu_cores=32,
        memory_bandwidth_gbps=400.0,
        die_count=1,
        max_prefill_chunk_tokens=1024,
        min_prefill_chunk_tokens=128,
        max_decode_rows_per_cb=32,
        min_target_threadgroups=64,
    ),
    "m2": DeviceWorkProfile(
        chip_name="Apple M2",
        chip_tier=ChipTier.M1_M2,
        gpu_cores=10,
        memory_bandwidth_gbps=100.0,
        die_count=1,
        max_prefill_chunk_tokens=512,
        min_prefill_chunk_tokens=128,
        max_decode_rows_per_cb=16,
        min_target_threadgroups=20,
    ),
    "m2_max": DeviceWorkProfile(
        chip_name="Apple M2 Max",
        chip_tier=ChipTier.M1_M2,
        gpu_cores=38,
        memory_bandwidth_gbps=400.0,
        die_count=1,
        max_prefill_chunk_tokens=1536,
        min_prefill_chunk_tokens=128,
        max_decode_rows_per_cb=40,
        min_target_threadgroups=76,
    ),
    "m3_max": DeviceWorkProfile(
        chip_name="Apple M3 Max",
        chip_tier=ChipTier.M3_M4,
        gpu_cores=40,
        memory_bandwidth_gbps=400.0,
        die_count=1,
        max_prefill_chunk_tokens=2048,
        min_prefill_chunk_tokens=128,
        max_decode_rows_per_cb=48,
        min_target_threadgroups=80,
    ),
    "m4": DeviceWorkProfile(
        chip_name="Apple M4",
        chip_tier=ChipTier.M3_M4,
        gpu_cores=10,
        memory_bandwidth_gbps=120.0,
        die_count=1,
        max_prefill_chunk_tokens=1024,
        min_prefill_chunk_tokens=128,
        max_decode_rows_per_cb=32,
        min_target_threadgroups=24,
    ),
    "m4_pro": DeviceWorkProfile(
        chip_name="Apple M4 Pro",
        chip_tier=ChipTier.M3_M4,
        gpu_cores=20,
        memory_bandwidth_gbps=273.0,
        die_count=1,
        max_prefill_chunk_tokens=1536,
        min_prefill_chunk_tokens=128,
        max_decode_rows_per_cb=48,
        min_target_threadgroups=40,
    ),
    "m4_max": DeviceWorkProfile(
        chip_name="Apple M4 Max",
        chip_tier=ChipTier.M3_M4,
        gpu_cores=40,
        memory_bandwidth_gbps=546.0,
        die_count=1,
        max_prefill_chunk_tokens=2048,
        min_prefill_chunk_tokens=128,
        max_decode_rows_per_cb=64,
        min_target_threadgroups=80,
    ),
    "m5": DeviceWorkProfile(
        chip_name="Apple M5",
        chip_tier=ChipTier.M5_NAX,
        gpu_cores=10,
        memory_bandwidth_gbps=153.0,
        die_count=1,
        max_prefill_chunk_tokens=2048,  # the first width with the faster attention
        min_prefill_chunk_tokens=128,
        max_decode_rows_per_cb=48,
        min_target_threadgroups=32,
    ),
    "m5_max": DeviceWorkProfile(
        chip_name="Apple M5 Max",
        chip_tier=ChipTier.M5_NAX,
        gpu_cores=40,
        memory_bandwidth_gbps=614.0,
        die_count=1,
        max_prefill_chunk_tokens=4096,
        min_prefill_chunk_tokens=128,
        max_decode_rows_per_cb=64,
        min_target_threadgroups=80,
    ),
    "m5_ultra": DeviceWorkProfile(
        chip_name="Apple M5 Ultra",
        chip_tier=ChipTier.M5_NAX,
        gpu_cores=80,
        memory_bandwidth_gbps=1228.0,
        die_count=2,
        max_prefill_chunk_tokens=8192,
        min_prefill_chunk_tokens=128,
        max_decode_rows_per_cb=64,
        min_target_threadgroups=160,
    ),
}


# These chips previously used a base M1 or M2 work budget. Keep that budget,
# including the long-context row limits, until the hardware is qualified.
# The tuple gives the existing budget, GPU core options and bandwidth in GB/s.
_UNTUNED_CHIPS = {
    "m1_ultra": ("m1", (48, 64), 800.0),
    "m2_pro": ("m2", (16, 19), 200.0),
    "m2_ultra": ("m2", (60, 76), 800.0),
    "m3": ("m1", (8, 10), 100.0),
    "m3_pro": ("m1", (14, 18), 150.0),
    "m3_ultra": ("m1", (60, 80), 819.0),
}


def device_work_profile_for_chip(
    chip: str,
    *,
    target_cb_ms: float = DEFAULT_TARGET_CB_MS,
    gpu_cores: int | None = None,
) -> DeviceWorkProfile:
    """Resolve the chip identity separately from its tested work budget."""
    name = re.sub(r"[\s_-]+", " ", str(chip or "").lower())
    match = re.search(r"\bm[1-5](?: (?:max|pro|ultra))?\b", name)
    key = match[0].replace(" ", "_") if match else "m1"
    if key in _UNTUNED_CHIPS:
        budget, options, bandwidth = _UNTUNED_CHIPS[key]
        if gpu_cores is None and (cores := re.search(r"\((\d{1,2}) core(?: gpu)?\)", name)):
            gpu_cores = int(cores[1])
        base = device_work_profile_for_chip(budget, target_cb_ms=target_cb_ms)
        return replace(
            base,
            chip_name="Apple " + key.replace("_", " ").title(),
            chip_tier=ChipTier.M3_M4 if key.startswith("m3") else ChipTier.M1_M2,
            gpu_cores=gpu_cores if gpu_cores in options else options[-1],
            memory_bandwidth_gbps=bandwidth,
            die_count=2 if key.endswith("_ultra") else 1,
            budget_profile=budget,
        )
    base = _KNOWN_CHIP_PROFILES.get(key) or _KNOWN_CHIP_PROFILES[key.split("_")[0]]
    if abs(float(target_cb_ms) - base.target_cb_ms) < 1e-9:
        return base
    return replace(base, target_cb_ms=float(target_cb_ms), max_work_units_per_cb=0)


@lru_cache(maxsize=1)
def _host_gpu_cores() -> int | None:
    """Distinguish binned GPUs without loading MLX or creating a Metal device."""
    from ..hardware import _run_text

    registry = _run_text("/usr/sbin/ioreg", "-rc", "AGXAccelerator", "-d", "1", timeout=1.0)
    match = re.search(r'"gpu-core-count"\s*=\s*(\d+)', registry)
    return int(match[1]) if match else None


def _sysctl_string(name: bytes) -> str:
    if sys.platform != "darwin":
        return ""
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c"))
        size = ctypes.c_size_t(0)
        if libc.sysctlbyname(name, None, ctypes.byref(size), None, 0) != 0 or size.value == 0:
            return ""
        buf = ctypes.create_string_buffer(size.value)
        if libc.sysctlbyname(name, buf, ctypes.byref(size), None, 0) != 0:
            return ""
        return buf.value.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def detect_device_work_profile(*, target_cb_ms: float = DEFAULT_TARGET_CB_MS) -> DeviceWorkProfile:
    """Detect the host Apple Silicon chip via PATH-immune ``sysctlbyname``."""
    brand = _sysctl_string(b"machdep.cpu.brand_string")
    profile = device_work_profile_for_chip(brand, target_cb_ms=target_cb_ms)
    if profile.budget_profile and sys.platform == "darwin":
        return device_work_profile_for_chip(
            brand, target_cb_ms=target_cb_ms, gpu_cores=_host_gpu_cores()
        )
    return profile


# ----------------------------------------- Per-slot RoundContext (Zero env var)


@dataclass(frozen=True)
class RoundContext:
    """Per-slot / context-local execution descriptor eliminating global env-var hazards (H9).

    Replaces mutable process-wide ``MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS`` and
    guarantees S-Mode precision choices depend strictly on ``request_width``
    (never on concurrent batch ``M = microbatch_rows``).
    """

    slot_id: int
    generation: int
    request_id: str
    phase: str
    prefill_len: int
    prefill_done: int
    request_width: int
    batch_size: int = 1
    microbatch_index: int = 0
    microbatch_count: int = 1
    microbatch_rows: int = 1
    profile_digest: str = ""
    compute_mode: ComputeMode = ComputeMode.LOSSLESS
    bank_schema_version: int = BANK_SCHEMA_VERSION
    kv_layout: KvLayout = KvLayout.TOKEN_MAJOR
    rng: RngCounter = field(default_factory=RngCounter)
    cancel_event: threading.Event = field(default_factory=threading.Event, compare=False)
    cb_work_cap: int = 0
    slot_input: RoundSlotInput | None = None
    peer_prefill_limit: Callable[[], int] | None = field(default=None, compare=False, repr=False)
    peer_prefill_yield: Callable[[float], None] | None = field(default=None, compare=False, repr=False)
    owner_work_pending: Callable[[], bool] | None = field(default=None, compare=False, repr=False)
    read_budget_s: Callable[[], float] | None = field(default=None, compare=False, repr=False)
    read_costs: LayerCosts | None = field(default=None, compare=False, repr=False)
    writers_wait: Callable[[], bool] | None = field(default=None, compare=False, repr=False)
    solo_reserved_rows: int | Callable[[], int] = 0
    solo_agent: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "compute_mode", parse_compute_mode(self.compute_mode))
        object.__setattr__(self, "kv_layout", parse_kv_layout(self.kv_layout))

    @property
    def remaining_prefill_tokens(self) -> int:
        return max(0, int(self.prefill_len) - int(self.prefill_done))

    def smode_precision_width(self) -> int:
        """Authoritative width for S-Mode activation precision: request-local ONLY."""
        return int(self.request_width)

    def should_use_smode_int8_prefill(self, *, min_width: int = 32) -> bool:
        """True iff S-Mode prefill-only INT8 activations are legal for this slot.

        Strictly OFF in Lossless mode, strictly OFF in decode/verify, and keyed
        strictly by request-local ``request_width`` (never concurrent batch ``M``).
        """
        if self.compute_mode == ComputeMode.LOSSLESS:
            return False
        if self.phase != "prefill":
            return False
        return self.smode_precision_width() >= max(1, int(min_width))

    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()


_CURRENT_ROUND_CONTEXT: contextvars.ContextVar[RoundContext | None] = contextvars.ContextVar(
    "mtplx_v3_round_context", default=None
)
_CURRENT_BATCH_CONTEXTS: contextvars.ContextVar[tuple[RoundContext, ...]] = contextvars.ContextVar(
    "mtplx_v3_batch_round_contexts", default=()
)


@contextlib.contextmanager
def round_context_scope(ctx: RoundContext) -> Iterator[RoundContext]:
    """Bind one slot's ``RoundContext`` cleanly in thread/context-local storage."""
    tok_single = _CURRENT_ROUND_CONTEXT.set(ctx)
    tok_batch = _CURRENT_BATCH_CONTEXTS.set((ctx,))
    try:
        yield ctx
    finally:
        _CURRENT_BATCH_CONTEXTS.reset(tok_batch)
        _CURRENT_ROUND_CONTEXT.reset(tok_single)


@contextlib.contextmanager
def batch_round_context_scope(
    contexts: Sequence[RoundContext],
) -> Iterator[tuple[RoundContext, ...]]:
    """Bind a microbatch's per-slot ``RoundContext`` tuple in context-local storage."""
    frozen = tuple(contexts)
    tok_batch = _CURRENT_BATCH_CONTEXTS.set(frozen)
    tok_single = _CURRENT_ROUND_CONTEXT.set(frozen[0] if len(frozen) == 1 else None)
    try:
        yield frozen
    finally:
        _CURRENT_ROUND_CONTEXT.reset(tok_single)
        _CURRENT_BATCH_CONTEXTS.reset(tok_batch)


def current_round_context() -> RoundContext | None:
    return _CURRENT_ROUND_CONTEXT.get()


def current_batch_contexts() -> tuple[RoundContext, ...]:
    return _CURRENT_BATCH_CONTEXTS.get()


def owner_prefill_spans(
    original: list[tuple[int, int]], ids: Sequence[int], splice: Any, lookahead: Any,
) -> Iterator[tuple[int, int]]:
    """Split future prompt reads only while a peer is runnable.

    Preserve every original checkpoint, keep small images whole when ``width``
    allows, and bound oversized image-pad runs to ``width``. Queued SSD gathers
    are immutable, including the first early gather.
    """
    limit = getattr(current_round_context(), "peer_prefill_limit", None)
    if limit is None:
        yield from original
        return
    pad = getattr(splice, "image_pad_token_id", None)
    if pad is None:
        pad = getattr(splice, "image_token_id", None)
    pad_id = int(pad) if isinstance(pad, int) and not isinstance(pad, bool) else None
    width = 0
    plan = original.copy()

    def suffix(first: int) -> list[tuple[int, int]]:
        result: list[tuple[int, int]] = []
        for start, end in original:
            if end <= first:
                continue
            start = max(start, first)
            if width > 0:
                while start + width < end:
                    cut = _align_prefill_end_for_image(
                        ids, start, start + width, pad_id, max_width=width,
                    )
                    if cut <= start:
                        cut = start + width
                    result.append((start, cut))
                    start = cut
            result.append((start, end))
        return result

    for index, (start, _) in enumerate(plan):
        requested = limit()
        if requested != width:
            width = requested
            if lookahead is None:
                plan[index:] = suffix(start)
            else:
                revised = lookahead.replan_unsubmitted(index, suffix)
                if revised is not None:
                    plan[:] = revised
        yield plan[index]


def current_prefill_len(default: int = 0) -> int:
    ctx = _CURRENT_ROUND_CONTEXT.get()
    return ctx.prefill_len if ctx is not None else int(default)


def current_request_width(default: int = 1) -> int:
    ctx = _CURRENT_ROUND_CONTEXT.get()
    return ctx.request_width if ctx is not None else int(default)


# ------------------------------------------- Slot, Hooks, Config & Microbatch


class V3AdmissionRefusalError(RuntimeError):
    """Structured admission refusal (zero budget, over-capacity, or shutdown)."""

    def __init__(self, reason: str, detail: Mapping[str, Any] | None = None) -> None:
        self.reason = str(reason)
        self.detail = dict(detail or {})
        super().__init__(f"v3 scheduler admission refused ({self.reason}): {self.detail}")


@dataclass(frozen=True)
class V3PrefillStepResult:
    tokens_consumed: int
    done_prefill: bool
    first_token_emitted: bool = False
    prefix_page_payloads: Sequence[Any] | None = None
    prefix_aux_snapshot: Mapping[str, Any] | None = None
    finished: bool = False
    stop_reason: StopReason = StopReason.NONE
    compute_elapsed_s: float | None = None
    non_compute_elapsed_s: float = 0.0
    is_compile_or_io_outlier: bool = False
    ssd_prefetch_yield: bool = False
    cow_handoff_deferred: bool = False
    #: The chunk is still in flight: it paused between two layers for the writers.
    paused: bool = False
    #: This prompt's own read failed. The others in the batch have their own results.
    error: BaseException | None = None

    @property
    def advanced(self) -> bool:
        """Tokens were read or none are left. False for a prompt that was only restored, or waits."""
        return bool(self.tokens_consumed or self.done_prefill or self.finished)


@dataclass(frozen=True)
class V3DecodeStepResult:
    slot_id: int
    generated_tokens: int = 1
    accepted_draft_tokens: int = 0
    finished: bool = False
    stop_reason: StopReason = StopReason.NONE
    commit: DecisionCommit | None = None
    emitted_token_ids: tuple[int, ...] = ()
    #: This stream's own failure, in a round that went well for the others.
    error: BaseException | None = None


@dataclass(frozen=True)
class MicrobatchPlan:
    """One bounded verify/decode microbatch with exact runtime width (zero padding)."""

    cohort_key: V3CohortKey
    microbatch_index: int
    microbatch_count: int
    slots: tuple["V3Slot", ...]
    slot_inputs: tuple[RoundSlotInput, ...]
    contexts: tuple[RoundContext, ...]
    total_rows: int
    row_budget_cap: int
    cb_work_cap: int

    @property
    def batch_size(self) -> int:
        return len(self.slots)


@dataclass(frozen=True)
class PackedPrefillBatch:
    """One packed multi-request text-only prefill batch sharing 1x MoE weight reads.

    The driver takes what fits, in this order, and answers with a result for each prompt it touched.
    """

    slots: tuple["V3Slot", ...]
    contexts: tuple[RoundContext, ...]
    total_token_budget: int
    has_live_decoders: bool = False
    #: What the driver keeps between the stretches of this read, such as its paused forward.
    in_flight: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def batch_size(self) -> int:
        return len(self.slots)


@dataclass
class _ReadInFlight:
    """One planned prompt chunk, for one slot or a packed batch, until it is settled."""

    #: Who may read in it. Once its forward has begun, only the prompts in that forward.
    slots: tuple["V3Slot", ...]
    contexts: tuple[RoundContext, ...]
    batch: PackedPrefillBatch | None
    tokens: int
    matched_before: dict[int, tuple[int, int]]
    chosen_prio: int
    was_forced: bool
    paused: bool = False


def _slot_is_multimodal(slot: "V3Slot") -> bool:
    """True when ``slot`` carries image/multimodal inputs (must stay on single-slot path)."""
    if bool(getattr(slot, "has_image_history", False)):
        return True
    if _resolve_slot_image_pad_id(slot) is not None:
        return True
    meta = getattr(slot, "metadata", None)
    if isinstance(meta, Mapping):
        if meta.get("has_images") or meta.get("is_multimodal"):
            return True
        gen_kw = meta.get("generation_kwargs")
        if isinstance(gen_kw, Mapping) and gen_kw.get("vision_splice") is not None:
            return True
    return False


class V3SchedulerHooks(Protocol):
    def prefill_chunk(
        self,
        slot: "V3Slot",
        *,
        token_budget: int,
        context: RoundContext,
    ) -> V3PrefillStepResult:
        ...

    def decode_microbatch(
        self,
        microbatch: MicrobatchPlan,
        *,
        contexts: tuple[RoundContext, ...],
    ) -> list[V3DecodeStepResult]:
        ...

    def postcommit(self, slot: "V3Slot", *, context: RoundContext) -> None:
        ...


@dataclass(frozen=True)
class V3RequestSpec:
    """Input request descriptor submitted to ``V3ContinuousScheduler``."""

    request_id: str
    prompt_ids: Sequence[int]
    max_tokens: int = 128
    verify_width: int = 1
    priority: RequestPriority = RequestPriority.NORMAL
    seed: int = 0
    sampled: bool = False
    has_grammar: bool = False
    has_image_history: bool = False
    has_stop_strings: bool = False
    logprobs_enabled: bool = False
    steering_enabled: bool = False
    lookup_copy_active: bool = False
    #: One of a client's agents sent it: the session of the chat that started it, "?" where the client does not say.
    #: Somebody waits for the result, nobody watches it write.
    agent: str = ""
    media_fingerprints: tuple[str, ...] = ()
    shared_prefix_tokens: int | None = None
    cohort_key: V3CohortKey | None = None
    execution_profile_digest: str | None = None
    compute_mode: ComputeMode | str | None = None
    kv_layout: KvLayout | str | None = None
    bank_schema_version: int | None = None
    explicit_memory_bytes: int | None = None
    remaining_budget_override: int | None = None
    cancel_event: threading.Event | None = None
    on_complete: Callable[["V3Slot"], None] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class V3Slot:
    """Mutable per-slot scheduling & isolation state owned by ``V3ContinuousScheduler``."""

    request_id: str
    prompt_ids: tuple[int, ...]
    max_tokens: int
    verify_width: int
    priority: RequestPriority
    cohort_key: V3CohortKey
    execution_profile_digest: str
    compute_mode: ComputeMode
    kv_layout: KvLayout
    bank_schema_version: int
    rng: RngCounter
    cancel_event: threading.Event
    submitted_s: float
    media_fingerprints: tuple[str, ...] = ()
    shared_prefix_tokens: int = 0
    explicit_memory_bytes: int | None = None
    remaining_budget_override: int | None = None
    on_complete: Callable[["V3Slot"], None] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    # Feature flags mirrored onto Contract C2 RoundSlotInput
    sampled: bool = False
    has_grammar: bool = False
    has_image_history: bool = False
    has_stop_strings: bool = False
    logprobs_enabled: bool = False
    steering_enabled: bool = False
    lookup_copy_active: bool = False
    agent: str = ""

    # Dynamic runtime state
    slot_id: int = 0
    generation: int = 0
    phase: RequestPhase = RequestPhase.QUEUED
    prompt_tokens_done: int = 0
    tokens_generated: int = 0
    accepted_draft_tokens: int = 0
    emitted_tokens: list[int] = field(default_factory=list)
    reserved_bytes: int = 0
    reserved_tokens: int = 0
    rope_delta: int = 0
    committed_base_offset: int = 0

    # Prefix coalescing & COW state
    prefix_key: PrefixWaitKey | None = None
    prefix_ticket: PrefixWaitTicket | None = None
    is_prefix_leader: bool = False
    #: What the reader of a shared start leaves for the others when they have more in common than ``prefix_key``.
    longer_prefix_key: PrefixWaitKey | None = None
    prefix_published: bool = False
    prefix_matched_tokens: int = 0
    prefix_restored_tokens: int = 0
    cow_view: CowSlotView | None = None

    # Non-HOL / fairness counters
    held_at_release_epoch: int | None = None
    denial_kind: AdmissionDenialKind | None = None
    hol_bypass_count: int = 0
    aged_bypass_peer_id: str | None = None
    admission_waits: int = 0
    known_uncached_tokens: int | None = None
    #: What the driver could restore of this prompt when it was admitted.
    saved_prefix_tokens: int = 0
    #: The driver's: rows of the model's table on disk, fetched ahead of the reading.
    table_rows: Any = field(default=None, repr=False)
    warm_followup_hint: bool = False
    prefill_chunks_run: int = 0
    decode_rounds_run: int = 0
    slot_release_dispatched: bool = False

    # Timestamps & terminal status
    admitted_s: float | None = None
    first_token_s: float | None = None
    last_decode_s: float | None = None
    finished_s: float | None = None
    stop_reason: StopReason = StopReason.NONE
    refusal: PrefixWaitRefusal | None = None
    error: BaseException | None = None
    future: Future | None = None

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)

    @property
    def remaining_prefill_tokens(self) -> int:
        return max(0, len(self.prompt_ids) - self.prompt_tokens_done)

    @property
    def total_context_tokens(self) -> int:
        return self.prompt_tokens_done + self.tokens_generated

    @property
    def needs_growth(self) -> bool:
        return self.total_context_tokens + self.verify_width > self.reserved_tokens

    @property
    def ttft_s(self) -> float | None:
        if self.first_token_s is None:
            return None
        return max(0.0, self.first_token_s - self.submitted_s)

    @property
    def is_terminal(self) -> bool:
        return self.phase in {
            RequestPhase.FINISHED,
            RequestPhase.CANCELLED,
            RequestPhase.FAILED,
        }

    def estimated_required_bytes(
        self,
        *,
        kv_bytes_per_token: int,
        fixed_slot_bytes: int,
    ) -> int:
        if self.explicit_memory_bytes is not None:
            return max(0, int(self.explicit_memory_bytes))
        private_prompt = max(0, len(self.prompt_ids) - self.prefix_matched_tokens)
        return max(0, int(fixed_slot_bytes)) + (private_prompt + max(0, self.max_tokens)) * max(
            0, int(kv_bytes_per_token)
        )

    def build_round_slot_input(
        self,
        *,
        batch_size: int,
        page_size_tokens: int = 256,
        row_id: int = 0,
        parent_id: int = -1,
        depth: int = 0,
    ) -> RoundSlotInput:
        page_len = len(self.cow_view.page_table()) if self.cow_view is not None else 0
        capacity = max(
            self.prompt_len + self.max_tokens,
            page_len * page_size_tokens,
        )
        return RoundSlotInput(
            slot_id=self.slot_id,
            generation=self.generation,
            row_id=row_id,
            parent_id=parent_id,
            depth=depth,
            committed_base_offset=self.committed_base_offset,
            width=max(1, self.verify_width),
            kept_count=self.accepted_draft_tokens,
            capacity=capacity,
            offset=self.total_context_tokens,
            rope_delta=self.rope_delta,
            batch_size=max(1, int(batch_size)),
            page_map_len=page_len,
            page_size_tokens=page_size_tokens,
            rng=self.rng,
            max_output_tokens=self.max_tokens,
            emitted_tokens=self.tokens_generated,
            sampled=self.sampled,
            has_grammar=self.has_grammar,
            has_image_history=self.has_image_history,
            has_stop_strings=self.has_stop_strings,
            logprobs_enabled=self.logprobs_enabled,
            steering_enabled=self.steering_enabled,
            lookup_copy_active=self.lookup_copy_active,
        )

    def _executed_speculation_mode(self) -> str | None:
        rounds = int(self.decode_rounds_run or 0)
        if rounds <= 0 or not isinstance(self.metadata, Mapping):
            return None
        if "qwen4_drafted_tokens" not in self.metadata:
            return None
        drafted = int(self.metadata.get("qwen4_drafted_tokens") or 0)
        if drafted <= 0:
            return "off"
        receipt = self.metadata.get("qwen4_mtp_receipt")
        mtp_rounds = int(receipt.get("rounds") or 0) if isinstance(receipt, Mapping) else 0
        return "mtp" if mtp_rounds >= rounds else None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "request_id": self.request_id,
            "slot_id": self.slot_id,
            "generation": self.generation,
            "phase": self.phase.value,
            "priority": int(self.priority),
            "agent": bool(self.agent),
            "prompt_len": self.prompt_len,
            "prompt_tokens_done": self.prompt_tokens_done,
            "tokens_generated": self.tokens_generated,
            "verify_width": self.verify_width,
            "compute_mode": self.compute_mode.wire_name,
            "kv_layout": self.kv_layout.wire_name,
            "bank_schema_version": self.bank_schema_version,
            "reserved_bytes": self.reserved_bytes,
            "reserved_tokens": self.reserved_tokens,
            "admission_waits": self.admission_waits,
            "prefix_matched_tokens": self.prefix_matched_tokens,
            "prefix_restored_tokens": self.prefix_restored_tokens,
            "ttft_s": None if self.ttft_s is None else round(self.ttft_s, 6),
            "stop_reason": self.stop_reason.name.lower(),
            "refusal": self.refusal.to_dict() if self.refusal is not None else None,
        }
        executed_mode = self._executed_speculation_mode()
        if executed_mode is not None:
            out["executed_speculation_mode"] = executed_mode
        if self.denial_kind is not None:
            out["denial_kind"] = self.denial_kind.value
        return out


_SERIALIZED_SMODE_PROFILE_KEYS = (
    "compute_mode",
    "family_recipe_id",
    "kv_compiled_verify_min_context",
    "kv_quant_runtime_enabled",
)


def _is_serialized_smode_profile_mapping(obj: Any) -> bool:
    """True when ``obj`` is a mapping carrying serialized ``SModeProfile.to_dict()`` fields."""
    return isinstance(obj, Mapping) and any(k in obj for k in _SERIALIZED_SMODE_PROFILE_KEYS)


def _lookup_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _filter_supported_kwargs(
    fn: Callable[..., Any], kwargs: Mapping[str, Any]
) -> dict[str, Any]:
    """Forward only kwargs accepted by ``fn`` (handles parallel planner evolution cleanly)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def _resolve_metadata_image_pad_id(metadata: Mapping[str, Any] | None) -> int | None:
    if not isinstance(metadata, Mapping):
        return None
    pad = metadata.get("image_pad_token_id")
    if pad is None:
        pad = metadata.get("image_token_id")
    if pad is None:
        splice = metadata.get("vision_splice")
        if splice is None:
            gen_kw = metadata.get("generation_kwargs")
            if isinstance(gen_kw, Mapping):
                splice = gen_kw.get("vision_splice")
        if splice is not None:
            pad = getattr(splice, "image_pad_token_id", None)
            if pad is None:
                pad = getattr(splice, "image_token_id", None)
    return int(pad) if isinstance(pad, int) and not isinstance(pad, bool) else None


def _resolve_slot_image_pad_id(slot: V3Slot) -> int | None:
    return _resolve_metadata_image_pad_id(slot.metadata)


def _clamp_prefix_len_outside_image(
    prompt_ids: Sequence[int], prefix_len: int, pad_id: int | None
) -> int:
    """Keep prefix publication / restore boundaries strictly outside image-pad runs."""
    n = len(prompt_ids)
    plen = max(0, min(n, int(prefix_len)))
    if pad_id is None or plen <= 0 or plen >= n:
        return plen
    if prompt_ids[plen - 1] == pad_id and prompt_ids[plen] == pad_id:
        while plen > 0 and prompt_ids[plen - 1] == pad_id:
            plen -= 1
    return plen


def _align_prefill_end_for_image(
    prompt_ids: Sequence[int],
    start: int,
    end: int,
    pad_id: int | None,
    *,
    max_width: int | None = None,
) -> int:
    """Align chunk cuts outside small image-pad spans without EVER expanding past ``end``.

    - If ``end`` does not split a contiguous image-pad run, return ``end`` unchanged.
    - If the contiguous image-pad run fits within ``cap`` (``run_end - run_start <= cap``)
      and starts after ``start``, cut cleanly at ``run_start`` so the next chunk consumes
      the entire image whole without exceeding ``cap``.
    - If the image-pad run exceeds ``cap`` (e.g. a 768-pad image under a 256-tok or
      112-tok cap), NEVER expand past ``end``; keep internal compute slices bounded at
      ``end <= start + cap`` while ``VisionPrompt`` tracks its sequential row cursor and
      prefix publication / restore boundaries stay clamped outside image runs.
    """
    n = len(prompt_ids)
    if pad_id is None or end <= start or end >= n:
        return end
    if prompt_ids[end - 1] != pad_id or prompt_ids[end] != pad_id:
        return end
    cap = (end - start) if max_width is None else max(1, int(max_width))
    run_start = end - 1
    while run_start > start and prompt_ids[run_start - 1] == pad_id:
        run_start -= 1
    scan_limit = min(n, run_start + cap + 1)
    run_end = end + 1
    while run_end < scan_limit and prompt_ids[run_end] == pad_id:
        run_end += 1
    if (run_end - run_start) <= cap and run_start > start:
        return run_start
    return end


@dataclass(frozen=True)
class V3SchedulerConfig:
    """Configuration for ``V3ContinuousScheduler``, normally planner-derived."""

    max_lanes: int = 1
    max_rows_per_microbatch: int = MAX_MICROBATCH_ROWS
    device_profile: DeviceWorkProfile = field(default_factory=detect_device_work_profile)
    prefill_chunk_tokens: int = 2048
    prefill_stall_overrun_threshold_s: float = DEFAULT_PREFILL_STALL_OVERRUN_THRESHOLD_S
    short_prefill_fast_track_tokens: int = DEFAULT_SHORT_PREFILL_FAST_TRACK_TOKENS
    max_prefill_bypass_chunks: int = 4
    admission_scan_limit: int = 32
    max_hol_bypass_count: int = 8
    starvation_threshold_s: float = 5.0
    pressure_handoff_timeout_s: float = 1.0
    total_kv_budget_bytes: int | None = None
    kv_bytes_per_token: int = 0
    full_width_kv_bytes_per_token: int | None = None
    compressed_kv_bytes_per_token: int | None = None
    smode_kv_fence_enabled: bool = False
    smode_kv_quant_runtime_enabled: bool | None = None
    smode_kv_compiled_verify_min_context: int | None = None
    smode_kv_crossover_tokens: int | None = None
    fixed_slot_bytes: int = 0
    block_drafter_bytes: int = 0
    ple_pinned_metadata_bytes: int = 0
    memory_limit_bytes: int | None = None
    headless_max: bool = False
    page_size_tokens: int = 256
    min_coalesce_prefix_tokens: int = DEFAULT_MIN_COALESCE_PREFIX_TOKENS
    enable_prefix_coalescing: bool = True
    enable_cow_prefix: bool = True
    model_id: str = "mtplx_v3"
    execution_profile: ExecutionProfile | None = None
    profile_digest: str = "default-lossless-v3"
    compute_mode: ComputeMode = ComputeMode.LOSSLESS
    kv_layout: KvLayout = KvLayout.TOKEN_MAJOR
    bank_schema_version: int = BANK_SCHEMA_VERSION
    verify_core: str = "native_v3"
    draft_topology: str = "none"
    planner_recommended_lanes: int = 1
    storage_admission: StorageAdmission | None = None
    admission_budget: UnifiedAdmissionBudget | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_lanes", max(1, min(MAX_CONCURRENT_LANES, int(self.max_lanes))))
        object.__setattr__(
            self,
            "max_rows_per_microbatch",
            max(1, min(MAX_MICROBATCH_ROWS, int(self.max_rows_per_microbatch))),
        )
        object.__setattr__(self, "pressure_handoff_timeout_s", max(0.0, float(self.pressure_handoff_timeout_s)))
        object.__setattr__(
            self,
            "prefill_stall_overrun_threshold_s",
            max(0.0, float(self.prefill_stall_overrun_threshold_s)),
        )
        object.__setattr__(self, "block_drafter_bytes", max(0, int(self.block_drafter_bytes or 0)))
        object.__setattr__(self, "ple_pinned_metadata_bytes", max(0, int(self.ple_pinned_metadata_bytes or 0)))
        if self.memory_limit_bytes is not None:
            object.__setattr__(self, "memory_limit_bytes", max(0, int(self.memory_limit_bytes)))
        object.__setattr__(self, "headless_max", bool(self.headless_max))
        object.__setattr__(self, "compute_mode", parse_compute_mode(self.compute_mode))
        object.__setattr__(self, "kv_layout", parse_kv_layout(self.kv_layout))
        if self.execution_profile is not None:
            object.__setattr__(self, "profile_digest", self.execution_profile.profile_digest)
            object.__setattr__(self, "compute_mode", self.execution_profile.compute_mode)
            object.__setattr__(self, "kv_layout", self.execution_profile.kv_layout)
            object.__setattr__(self, "bank_schema_version", self.execution_profile.schema_version)
            object.__setattr__(self, "page_size_tokens", self.execution_profile.kv_page_size)
            object.__setattr__(self, "draft_topology", self.execution_profile.draft_topology)

    @property
    def default_cohort_key(self) -> V3CohortKey:
        return V3CohortKey(
            model_id=self.model_id,
            execution_profile_digest=self.profile_digest,
            bank_schema_version=self.bank_schema_version,
            compute_mode=self.compute_mode,
            kv_layout=self.kv_layout,
            verify_core=self.verify_core,
            draft_topology=self.draft_topology,
        )

    def kv_bytes_per_token_for_slot(
        self,
        prompt_len: int,
        max_tokens: int = 0,
        *,
        compute_mode: Any | None = None,
    ) -> int:
        """Price a slot's KV reservation using its actual context length against the S-Mode fence.

        A 128K-configured S-Mode scheduler prices ``config.context_len`` with compressed
        KV, but any slot whose ``prompt_len`` stays below the 64K compiled-verify fence
        keeps full-width KV at runtime (``_SModeRequestSession``) and MUST reserve
        full-width KV bytes per token here.
        """
        if not self.smode_kv_fence_enabled:
            return max(0, int(self.kv_bytes_per_token))
        from mtplx.backends.family_settings import smode_tiered_rot_kv_eligible

        slot_mode = self.compute_mode if compute_mode is None else parse_compute_mode(compute_mode)
        eligible = smode_tiered_rot_kv_eligible(
            prompt_len=int(prompt_len),
            max_tokens=max(0, int(max_tokens)),
            compute_mode=slot_mode,
            kv_quant_runtime_enabled=self.smode_kv_quant_runtime_enabled,
            kv_compiled_verify_min_context=self.smode_kv_compiled_verify_min_context,
            kv_crossover_tokens=self.smode_kv_crossover_tokens,
        )
        if eligible:
            rate = (
                self.compressed_kv_bytes_per_token
                if self.compressed_kv_bytes_per_token is not None
                else self.kv_bytes_per_token
            )
        else:
            rate = (
                self.full_width_kv_bytes_per_token
                if self.full_width_kv_bytes_per_token is not None
                else self.kv_bytes_per_token
            )
        return max(0, int(rate))

    @classmethod
    def from_memory_plan(
        cls,
        *,
        ram_gb: int | float,
        model_profile: Any,
        context_len: int,
        model_weights_bytes: int | None = None,
        compute_mode: Any = None,
        device_profile: DeviceWorkProfile | None = None,
        max_lanes_override: int | None = None,
        execution_profile: ExecutionProfile | None = None,
        model_id: str = "mtplx_v3",
        verify_core: str = "native_v3",
        enable_cow_prefix: bool = True,
        enable_prefix_coalescing: bool = True,
        memory_limit_bytes: int | None = None,
        explicit_limit_bytes: int | None = None,
        headless_max: bool = False,
        block_drafter_bytes: int | None = None,
        ple_pinned_metadata_bytes: int | None = None,
        **planner_kwargs: Any,
    ) -> "V3SchedulerConfig":
        """Build a planner-priced scheduler config using ``recommended_max_lanes``."""
        from mtplx.backends.family_settings import smode_tiered_rot_kv_eligible

        dev = device_profile or detect_device_work_profile()
        eff_mode = (
            execution_profile.compute_mode
            if (execution_profile is not None and compute_mode is None)
            else compute_mode
        )
        # Resolve the RAM-capped prefill chunk width BEFORE lane sizing and
        # admission budgeting so lane caps, admission peak bytes, and dispatch
        # all price the exact same chunk width (fixing M5 Max 4096-chunk
        # transient under-reservation).
        effective_prefill_chunk = (
            min(dev.max_prefill_chunk_tokens, 2048)
            if float(ram_gb) < 64.0
            else dev.max_prefill_chunk_tokens
        )
        effective_planner_kwargs = dict(planner_kwargs)
        # Normalize all explicit memory-limit aliases ONCE to N1's canonical
        # ``explicit_limit_bytes`` value and strip stale spellings from planner_kwargs.
        alias_limit_raw: Any = None
        for alias in ("explicit_limit_bytes", "memory_limit_bytes", "explicit_memory_limit_bytes"):
            val = effective_planner_kwargs.pop(alias, None)
            if alias_limit_raw is None and val is not None:
                alias_limit_raw = val
        if explicit_limit_bytes is not None:
            explicit_limit_raw: Any = explicit_limit_bytes
        elif memory_limit_bytes is not None:
            explicit_limit_raw = memory_limit_bytes
        else:
            explicit_limit_raw = alias_limit_raw
        resolved_explicit_limit_bytes = (
            max(0, int(explicit_limit_raw))
            if explicit_limit_raw is not None
            else None
        )
        effective_headless_max = bool(
            headless_max or effective_planner_kwargs.pop("headless_max", False)
        )
        if block_drafter_bytes is None and "block_drafter_bytes" in effective_planner_kwargs:
            block_drafter_bytes = effective_planner_kwargs.pop("block_drafter_bytes")
        if ple_pinned_metadata_bytes is None and "ple_pinned_metadata_bytes" in effective_planner_kwargs:
            ple_pinned_metadata_bytes = effective_planner_kwargs.pop("ple_pinned_metadata_bytes")
        if effective_planner_kwargs.get("chunk_size") is None:
            effective_planner_kwargs["chunk_size"] = effective_prefill_chunk
        else:
            effective_prefill_chunk = max(1, int(effective_planner_kwargs["chunk_size"]))

        # Share the exact same runtime tiered-KV eligibility rule as
        # _SModeRequestSession.maybe_convert_cache_to_tiered_rot_kv so
        # admission/lane sizing never prices compressed KV while the 64K
        # compiled-verify fence (or QSA family policy) keeps full-width KV.
        # Serialized SModeProfile.to_dict() mappings (recognized by
        # compute_mode / family_recipe_id / kv_compiled_verify_min_context /
        # kv_quant_runtime_enabled) carry their recipe's kv_mode; NEVER treat
        # that serialized profile field as an explicit user override that
        # bypasses the 64K fence.
        profile_cfg = (
            model_profile.config
            if (
                not isinstance(model_profile, Mapping)
                and isinstance(getattr(model_profile, "config", None), Mapping)
            )
            else None
        )
        raw_mode_source = eff_mode
        if raw_mode_source is None:
            raw_mode_source = _lookup_attr_or_key(model_profile, "compute_mode", None)
            if raw_mode_source is None and profile_cfg is not None:
                raw_mode_source = profile_cfg.get("compute_mode")
        raw_mode_for_helper = (
            raw_mode_source.get("compute_mode")
            if isinstance(raw_mode_source, Mapping)
            else raw_mode_source
        )

        explicit_kv = effective_planner_kwargs.get("kv_mode")
        if explicit_kv is None:
            if isinstance(model_profile, Mapping):
                if not _is_serialized_smode_profile_mapping(model_profile):
                    explicit_kv = model_profile.get("kv_mode")
            elif not hasattr(model_profile, "kv_quant_runtime_enabled"):
                explicit_kv = getattr(model_profile, "kv_mode", None)

        def _first_present(key: str) -> Any:
            for src in (eff_mode, model_profile, profile_cfg):
                if src is None:
                    continue
                if isinstance(src, Mapping):
                    if key in src and src[key] is not None:
                        return src[key]
                else:
                    val = getattr(src, key, None)
                    if val is not None:
                        return val
            return None

        mode_val = getattr(raw_mode_for_helper, "compute_mode", raw_mode_for_helper)
        mode_str = str(getattr(mode_val, "wire_name", mode_val) or "").strip().lower()
        is_smode_mode = mode_str not in ("", "lossless", "none", "0", "off", "false")

        smode_kv_fence_enabled = False
        smode_kv_rt_enabled: bool | None = None
        smode_kv_min_ctx: int | None = None
        smode_kv_crossover: int | None = None
        base_planner_kwargs = dict(effective_planner_kwargs)
        eligible_at_config_ctx = False

        if explicit_kv is None and is_smode_mode:
            smode_kv_fence_enabled = True
            raw_rt_flag = _first_present("kv_quant_runtime_enabled")
            if raw_rt_flag is not None:
                smode_kv_rt_enabled = bool(raw_rt_flag)
            else:
                _indexer_budget = _first_present("indexer_budget") or 0
                smode_kv_rt_enabled = False if int(_indexer_budget or 0) > 0 else None
            raw_min_ctx = _first_present("kv_compiled_verify_min_context")
            if raw_min_ctx is not None:
                smode_kv_min_ctx = int(raw_min_ctx)
            raw_crossover = _first_present("kv_crossover_tokens")
            if raw_crossover is not None:
                smode_kv_crossover = int(raw_crossover)
            eligible_at_config_ctx = smode_tiered_rot_kv_eligible(
                prompt_len=int(context_len),
                max_tokens=0,
                compute_mode=raw_mode_for_helper,
                kv_quant_runtime_enabled=smode_kv_rt_enabled,
                kv_compiled_verify_min_context=smode_kv_min_ctx,
                kv_crossover_tokens=smode_kv_crossover,
            )
            if not eligible_at_config_ctx:
                effective_planner_kwargs["kv_mode"] = "lossless"

        # Forward explicit memory limit / headless_max / fixed-commitment kwargs
        # using N1's canonical ``explicit_limit_bytes`` spelling across primary
        # lane sizing, admission, and both S-Mode secondary pricing branches.
        def _resolve_limit_param(fn: Any) -> str | None:
            try:
                params = inspect.signature(fn).parameters
            except (TypeError, ValueError):
                return None
            for limit_param in ("explicit_limit_bytes", "memory_limit_bytes", "explicit_memory_limit_bytes"):
                if limit_param in params:
                    return limit_param
            return None

        plan_params = inspect.signature(plan_unified_admission).parameters
        rec_params = inspect.signature(recommended_max_lanes).parameters
        plan_limit_param = _resolve_limit_param(plan_unified_admission)
        rec_limit_param = _resolve_limit_param(recommended_max_lanes)
        planner_accepts_explicit_limit = (
            plan_limit_param is not None and rec_limit_param is not None
        )
        planner_deducts_fixed = (
            "ple_pinned_metadata_bytes" in plan_params
            and "block_drafter_bytes" in plan_params
            and "ple_pinned_metadata_bytes" in rec_params
            and "block_drafter_bytes" in rec_params
        )

        planner_call_kwargs = dict(effective_planner_kwargs)
        planner_call_kwargs["headless_max"] = effective_headless_max
        if block_drafter_bytes is not None:
            planner_call_kwargs["block_drafter_bytes"] = max(0, int(block_drafter_bytes))
        if ple_pinned_metadata_bytes is not None:
            planner_call_kwargs["ple_pinned_metadata_bytes"] = max(0, int(ple_pinned_metadata_bytes))

        rec_call_kwargs = dict(planner_call_kwargs)
        plan_call_kwargs = dict(planner_call_kwargs)
        if resolved_explicit_limit_bytes is not None:
            if rec_limit_param is not None:
                rec_call_kwargs[rec_limit_param] = resolved_explicit_limit_bytes
            if plan_limit_param is not None:
                plan_call_kwargs[plan_limit_param] = resolved_explicit_limit_bytes

        total_ram_bytes = int(float(ram_gb) * GIB)
        recommended = recommended_max_lanes(
            ram_gb,
            model_profile,
            context_len,
            model_weights_bytes=model_weights_bytes,
            compute_mode=eff_mode,
            max_lanes_cap=MAX_CONCURRENT_LANES,
            **_filter_supported_kwargs(recommended_max_lanes, rec_call_kwargs),
        )
        effective_lanes = max(1, recommended)
        if max_lanes_override is not None and int(max_lanes_override) > 0:
            # Explicit override may ONLY lower the planner cap, never exceed physical fit.
            effective_lanes = min(effective_lanes, int(max_lanes_override))

        budget = plan_unified_admission(
            total_ram_bytes=total_ram_bytes,
            model_profile=model_profile,
            context_len=context_len,
            lanes=effective_lanes,
            model_weights_bytes=model_weights_bytes,
            compute_mode=eff_mode,
            **_filter_supported_kwargs(plan_unified_admission, plan_call_kwargs),
        )

        # Resolve fixed commitments ONCE (never double-deducting profile vs budget vs kwarg).
        resolved_bd_bytes = max(
            0,
            int(
                block_drafter_bytes
                if block_drafter_bytes is not None
                else (
                    getattr(budget, "block_drafter_bytes", 0)
                    or _lookup_attr_or_key(model_profile, "block_drafter_bytes", 0)
                    or 0
                )
            ),
        )
        resolved_ple_pin_bytes = max(
            0,
            int(
                ple_pinned_metadata_bytes
                if ple_pinned_metadata_bytes is not None
                else (
                    getattr(budget, "ple_pinned_metadata_bytes", 0)
                    or _lookup_attr_or_key(model_profile, "ple_pinned_metadata_bytes", 0)
                    or 0
                )
            ),
        )

        # Trust N1's planner decision directly whenever the planner accepts
        # ``explicit_limit_bytes`` (no duplicate local recalculation loop!).
        # Only fall back to local capping on legacy pre-N1 planners.
        effective_usable = int(budget.usable_engine_bytes)
        if resolved_explicit_limit_bytes is not None and not planner_accepts_explicit_limit:
            raw_budget = effective_planner_kwargs.get("memory_budget_bytes")
            budget_cap = (
                int(raw_budget)
                if (raw_budget is not None and int(raw_budget) > 0 and int(raw_budget) < total_ram_bytes)
                else None
            )
            planning_ram = budget_cap if budget_cap is not None else total_ram_bytes
            hard_os_floor = os_headroom_floor_bytes(
                planning_ram, headless_max=effective_headless_max or (budget_cap is None)
            )
            max_safe = max(0, planning_ram - hard_os_floor)
            if budget_cap is not None:
                ref_kwargs = dict(plan_call_kwargs)
                if ref_kwargs.get("wired_limit_bytes") is None:
                    ref_kwargs["wired_limit_bytes"] = 0
                budget_ref = plan_unified_admission(
                    total_ram_bytes=planning_ram,
                    model_profile=model_profile,
                    context_len=context_len,
                    lanes=1,
                    model_weights_bytes=model_weights_bytes,
                    compute_mode=eff_mode,
                    **_filter_supported_kwargs(plan_unified_admission, ref_kwargs),
                )
                effective_usable = min(resolved_explicit_limit_bytes, int(budget_ref.usable_engine_bytes), max_safe)
            else:
                effective_usable = min(resolved_explicit_limit_bytes, max_safe)
            # Re-evaluate lane fit against effective_usable + fixed commitments.
            fixed_once = (
                budget.resident_weights_bytes
                + budget.coarse_draft_vocab_bytes
                + resolved_bd_bytes
                + resolved_ple_pin_bytes
            )
            best_lanes = 0
            for cand_lanes in range(1, MAX_CONCURRENT_LANES + 1):
                cand_budget = plan_unified_admission(
                    total_ram_bytes=total_ram_bytes,
                    model_profile=model_profile,
                    context_len=context_len,
                    lanes=cand_lanes,
                    model_weights_bytes=model_weights_bytes,
                    compute_mode=eff_mode,
                    **_filter_supported_kwargs(plan_unified_admission, plan_call_kwargs),
                )
                cand_peak = (
                    fixed_once
                    + cand_budget.committed_kv_bytes
                    + cand_budget.committed_aux_bytes
                    + cand_budget.gdn_undo_snapshot_bytes
                    + cand_budget.cow_tail_bytes
                    + cand_budget.transient_peak_bytes
                )
                if cand_budget.resident_weights_bytes > 0 and effective_usable > 0 and cand_peak <= effective_usable:
                    best_lanes = cand_lanes
                else:
                    break
            recommended = best_lanes
            effective_lanes = max(1, recommended)
            if max_lanes_override is not None and int(max_lanes_override) > 0:
                effective_lanes = min(effective_lanes, int(max_lanes_override))
            budget = plan_unified_admission(
                total_ram_bytes=total_ram_bytes,
                model_profile=model_profile,
                context_len=context_len,
                lanes=effective_lanes,
                model_weights_bytes=model_weights_bytes,
                compute_mode=eff_mode,
                **_filter_supported_kwargs(plan_unified_admission, plan_call_kwargs),
            )
            eff_peak = (
                fixed_once
                + budget.committed_kv_bytes
                + budget.committed_aux_bytes
                + budget.gdn_undo_snapshot_bytes
                + budget.cow_tail_bytes
                + budget.transient_peak_bytes
            )
            eff_os_headroom = max(0, planning_ram - effective_usable)
            eff_admitted = (
                budget.resident_weights_bytes > 0
                and effective_usable > 0
                and eff_peak <= effective_usable
                and eff_os_headroom >= hard_os_floor
            )
            eff_surplus = max(0, effective_usable - eff_peak)
            eff_bank = min(BANK_CAP_BYTES, eff_surplus) if eff_admitted else 0
            budget = replace(
                budget,
                admitted=eff_admitted,
                usable_engine_bytes=effective_usable,
                os_headroom_bytes=eff_os_headroom,
                bank_budget_bytes=eff_bank,
                remaining_headroom_bytes=max(0, eff_surplus - eff_bank),
                block_drafter_bytes=resolved_bd_bytes,
            )
        elif not planner_deducts_fixed and (resolved_ple_pin_bytes > 0 or resolved_bd_bytes > 0):
            # Legacy pre-N1 fallback: ensure lane count never overcommits when fixed
            # commitments weren't yet deducted by recommended_max_lanes / plan_unified_admission.
            fixed_once = (
                budget.resident_weights_bytes
                + budget.coarse_draft_vocab_bytes
                + resolved_bd_bytes
                + resolved_ple_pin_bytes
            )
            eff_peak = (
                fixed_once
                + budget.committed_kv_bytes
                + budget.committed_aux_bytes
                + budget.gdn_undo_snapshot_bytes
                + budget.cow_tail_bytes
                + budget.transient_peak_bytes
            )
            if eff_peak > effective_usable and effective_lanes > 0:
                best_lanes = 0
                for cand_lanes in range(effective_lanes, 0, -1):
                    cand_budget = (
                        budget
                        if cand_lanes == effective_lanes
                        else plan_unified_admission(
                            total_ram_bytes=total_ram_bytes,
                            model_profile=model_profile,
                            context_len=context_len,
                            lanes=cand_lanes,
                            model_weights_bytes=model_weights_bytes,
                            compute_mode=eff_mode,
                            **_filter_supported_kwargs(plan_unified_admission, plan_call_kwargs),
                        )
                    )
                    cand_peak = (
                        fixed_once
                        + cand_budget.committed_kv_bytes
                        + cand_budget.committed_aux_bytes
                        + cand_budget.gdn_undo_snapshot_bytes
                        + cand_budget.cow_tail_bytes
                        + cand_budget.transient_peak_bytes
                    )
                    if cand_budget.admitted and cand_peak <= effective_usable:
                        best_lanes = cand_lanes
                        budget = cand_budget
                        break
                recommended = min(recommended, best_lanes)
                effective_lanes = max(1, best_lanes)
                if best_lanes == 0:
                    budget = replace(budget, admitted=False, bank_budget_bytes=0, remaining_headroom_bytes=0)

        storage_adm = budget.to_storage_admission()
        # Total live dynamic budget across slots = usable - static weights - coarse vocab
        # - block_drafter_bytes - ple_pinned_metadata_bytes - transient peak (each deducted ONCE).
        live_kv_budget = max(
            0,
            effective_usable
            - budget.resident_weights_bytes
            - budget.coarse_draft_vocab_bytes
            - resolved_bd_bytes
            - resolved_ple_pin_bytes
            - budget.transient_peak_bytes,
        )
        if not budget.admitted and recommended == 0:
            live_kv_budget = 0

        kv_pt = (
            budget.kv_bytes_per_token_effective
            + budget.qsa_aux_bytes_per_token
            + budget.mtp_history_bytes_per_token
        )
        full_width_kv_pt = kv_pt
        compressed_kv_pt = kv_pt
        if smode_kv_fence_enabled:
            fence_base_kwargs = dict(base_planner_kwargs)
            fence_base_kwargs["headless_max"] = effective_headless_max
            if block_drafter_bytes is not None:
                fence_base_kwargs["block_drafter_bytes"] = max(0, int(block_drafter_bytes))
            if ple_pinned_metadata_bytes is not None:
                fence_base_kwargs["ple_pinned_metadata_bytes"] = max(0, int(ple_pinned_metadata_bytes))
            if resolved_explicit_limit_bytes is not None and plan_limit_param is not None:
                fence_base_kwargs[plan_limit_param] = resolved_explicit_limit_bytes
            if eligible_at_config_ctx:
                full_budget = plan_unified_admission(
                    total_ram_bytes=total_ram_bytes,
                    model_profile=model_profile,
                    context_len=context_len,
                    lanes=effective_lanes,
                    model_weights_bytes=model_weights_bytes,
                    compute_mode=eff_mode,
                    **_filter_supported_kwargs(
                        plan_unified_admission, dict(fence_base_kwargs, kv_mode="lossless")
                    ),
                )
                full_width_kv_pt = (
                    full_budget.kv_bytes_per_token_effective
                    + full_budget.qsa_aux_bytes_per_token
                    + full_budget.mtp_history_bytes_per_token
                )
            else:
                comp_budget = plan_unified_admission(
                    total_ram_bytes=total_ram_bytes,
                    model_profile=model_profile,
                    context_len=context_len,
                    lanes=effective_lanes,
                    model_weights_bytes=model_weights_bytes,
                    compute_mode=eff_mode,
                    **_filter_supported_kwargs(plan_unified_admission, fence_base_kwargs),
                )
                compressed_kv_pt = (
                    comp_budget.kv_bytes_per_token_effective
                    + comp_budget.qsa_aux_bytes_per_token
                    + comp_budget.mtp_history_bytes_per_token
                )
        per_slot_fixed = 0
        if budget.lanes > 0:
            per_slot_fixed = (
                budget.committed_gdn_bytes
                + budget.gdn_undo_snapshot_bytes
                + budget.cow_tail_bytes
            ) // budget.lanes

        profile_digest = (
            execution_profile.profile_digest
            if execution_profile is not None
            else (budget.profile_digest or f"{model_id}-{budget.compute_mode}-{budget.kv_layout}")
        )
        effective_cow_prefix = bool(enable_cow_prefix)
        return cls(
            max_lanes=effective_lanes,
            max_rows_per_microbatch=min(MAX_MICROBATCH_ROWS, dev.max_decode_rows_per_cb),
            device_profile=dev,
            prefill_chunk_tokens=effective_prefill_chunk,
            total_kv_budget_bytes=live_kv_budget,
            kv_bytes_per_token=kv_pt,
            full_width_kv_bytes_per_token=full_width_kv_pt,
            compressed_kv_bytes_per_token=compressed_kv_pt,
            smode_kv_fence_enabled=smode_kv_fence_enabled,
            smode_kv_quant_runtime_enabled=smode_kv_rt_enabled,
            smode_kv_compiled_verify_min_context=smode_kv_min_ctx,
            smode_kv_crossover_tokens=smode_kv_crossover,
            fixed_slot_bytes=per_slot_fixed,
            block_drafter_bytes=resolved_bd_bytes,
            ple_pinned_metadata_bytes=resolved_ple_pin_bytes,
            memory_limit_bytes=resolved_explicit_limit_bytes,
            headless_max=effective_headless_max,
            page_size_tokens=budget.page_size_tokens,
            model_id=model_id,
            execution_profile=execution_profile,
            profile_digest=profile_digest,
            compute_mode=parse_compute_mode(budget.compute_mode),
            kv_layout=parse_kv_layout(budget.kv_layout),
            bank_schema_version=BANK_SCHEMA_VERSION,
            verify_core=verify_core,
            planner_recommended_lanes=recommended,
            storage_admission=storage_adm,
            admission_budget=budget,
            enable_cow_prefix=effective_cow_prefix,
            enable_prefix_coalescing=enable_prefix_coalescing,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_lanes": self.max_lanes,
            "planner_recommended_lanes": self.planner_recommended_lanes,
            "max_rows_per_microbatch": self.max_rows_per_microbatch,
            "device_profile": self.device_profile.to_dict(),
            "prefill_chunk_tokens": self.prefill_chunk_tokens,
            "prefill_stall_overrun_threshold_s": self.prefill_stall_overrun_threshold_s,
            "short_prefill_fast_track_tokens": self.short_prefill_fast_track_tokens,
            "admission_scan_limit": self.admission_scan_limit,
            "pressure_handoff_timeout_s": self.pressure_handoff_timeout_s,
            "total_kv_budget_bytes": self.total_kv_budget_bytes,
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "fixed_slot_bytes": self.fixed_slot_bytes,
            "block_drafter_bytes": self.block_drafter_bytes,
            "ple_pinned_metadata_bytes": self.ple_pinned_metadata_bytes,
            "memory_limit_bytes": self.memory_limit_bytes,
            "headless_max": self.headless_max,
            "page_size_tokens": self.page_size_tokens,
            "compute_mode": self.compute_mode.wire_name,
            "kv_layout": self.kv_layout.wire_name,
            "bank_schema_version": self.bank_schema_version,
            "profile_digest": self.profile_digest,
            "enable_prefix_coalescing": self.enable_prefix_coalescing,
            "enable_cow_prefix": self.enable_cow_prefix,
        }


# -------------------------------------------- Row-budget microbatch planner


def partition_row_microbatches(
    slots: Sequence[V3Slot],
    *,
    max_rows: int = MAX_MICROBATCH_ROWS,
    device_profile: DeviceWorkProfile | None = None,
    page_size_tokens: int = 256,
    effective_widths: Mapping[int, int] | None = None,
) -> list[MicrobatchPlan]:
    """Partition active decode/verify slots into compatible, row-bounded microbatches.

    Guarantees:
    - Exact runtime batch size ``B`` per microbatch (ZERO fixed ``{1,2,4,8,16}``
      padding buckets!).
    - Incompatible ``V3CohortKey`` groups (e.g., ``lossless`` vs ``smode_std``)
      NEVER mix in the same microbatch.
    - Every microbatch satisfies ``sum(W_i) <= effective_row_cap`` (except if a
      single slot itself specifies ``W_i > effective_row_cap``, in which case
      it runs isolated in its own singleton microbatch).
    """
    if not slots:
        return []

    hard_cap = max(1, min(MAX_MICROBATCH_ROWS, int(max_rows)))
    # Group preserving arrival/priority order without mixing incompatible cohorts.
    grouped: dict[V3CohortKey, list[V3Slot]] = {}
    for slot in slots:
        grouped.setdefault(slot.cohort_key, []).append(slot)

    raw_batches: list[tuple[V3CohortKey, list[V3Slot], int, int]] = []
    for cohort_key, members in grouped.items():
        max_ctx = max((m.total_context_tokens for m in members), default=0)
        if device_profile is not None:
            row_cap = device_profile.effective_decode_row_cap(
                max_context_tokens=max_ctx,
                hard_row_limit=hard_cap,
            )
            cb_cap = device_profile.max_work_units_per_cb
        else:
            row_cap = hard_cap
            cb_cap = 0

        # Order higher-priority slots first while maintaining stability within a tier.
        ordered = sorted(members, key=lambda s: (-int(s.priority), s.submitted_s, s.slot_id))
        current: list[V3Slot] = []
        current_rows = 0
        for slot in ordered:
            raw_w = (
                effective_widths.get(slot.slot_id, slot.verify_width)
                if effective_widths is not None
                else slot.verify_width
            )
            w = max(1, int(raw_w))
            if current and current_rows + w > row_cap:
                raw_batches.append((cohort_key, current, row_cap, cb_cap))
                current = [slot]
                current_rows = w
            else:
                current.append(slot)
                current_rows += w
        if current:
            raw_batches.append((cohort_key, current, row_cap, cb_cap))

    mb_count = len(raw_batches)
    plans: list[MicrobatchPlan] = []
    for mb_idx, (cohort_key, mb_slots, row_cap, cb_cap) in enumerate(raw_batches):
        mb_tuple = tuple(mb_slots)
        b = len(mb_tuple)
        widths = [
            max(
                1,
                int(
                    effective_widths.get(s.slot_id, s.verify_width)
                    if effective_widths is not None
                    else s.verify_width
                ),
            )
            for s in mb_tuple
        ]
        total_rows = sum(widths)
        slot_inputs: list[RoundSlotInput] = []
        contexts: list[RoundContext] = []
        for idx, (slot, eff_w) in enumerate(zip(mb_tuple, widths)):
            rsi = slot.build_round_slot_input(
                batch_size=b,
                page_size_tokens=page_size_tokens,
                row_id=idx,
            )
            slot_inputs.append(rsi)
            contexts.append(
                RoundContext(
                    slot_id=slot.slot_id,
                    generation=slot.generation,
                    request_id=slot.request_id,
                    phase="decode",
                    prefill_len=slot.prompt_len,
                    prefill_done=slot.prompt_tokens_done,
                    request_width=eff_w,
                    batch_size=b,
                    microbatch_index=mb_idx,
                    microbatch_count=mb_count,
                    microbatch_rows=total_rows,
                    profile_digest=slot.execution_profile_digest,
                    compute_mode=slot.compute_mode,
                    bank_schema_version=slot.bank_schema_version,
                    kv_layout=slot.kv_layout,
                    rng=slot.rng,
                    cancel_event=slot.cancel_event,
                    cb_work_cap=cb_cap,
                    slot_input=rsi,
                )
            )
        plans.append(
            MicrobatchPlan(
                cohort_key=cohort_key,
                microbatch_index=mb_idx,
                microbatch_count=mb_count,
                slots=mb_tuple,
                slot_inputs=tuple(slot_inputs),
                contexts=tuple(contexts),
                total_rows=total_rows,
                row_budget_cap=row_cap,
                cb_work_cap=cb_cap,
            )
        )
    return plans


# ----------------------------------------- Stats & Unified V3 Scheduler


@dataclass
class V3SchedulerStats:
    started_at_s: float = field(default_factory=time.monotonic)
    steps: int = 0
    submitted: int = 0
    admitted: int = 0
    completed: int = 0
    cancelled: int = 0
    failed: int = 0
    refused: int = 0
    zero_budget_refusals: int = 0
    pressure_admission_waits: int = 0
    pressure_admission_recoveries: int = 0
    pressure_admission_refusals: int = 0
    transient_soft_retries: int = 0
    hol_bypasses: int = 0
    prefill_preemptions: int = 0
    prefill_chunks: int = 0
    packed_prefill_batches: int = 0
    packed_prefill_slots: int = 0
    packed_prefill_tokens: int = 0
    prefill_stall_overruns: int = 0
    max_active_decode_prefill_chunk_s: float = 0.0
    decode_rounds: int = 0
    external_decode_rounds: int = 0
    external_decode_time_s: float = 0.0
    memory_stops: int = 0
    microbatches_executed: int = 0
    microbatch_splits: int = 0
    peak_active_lanes: int = 0
    peak_microbatch_rows: int = 0
    max_decode_pause_observed_s: float = 0.0
    total_tokens_generated: int = 0
    total_decode_time_s: float = 0.0
    weighted_batch_sum: int = 0
    prefix_matched_tokens: int = 0
    prefix_restored_tokens: int = 0
    prefix_recomputed_tokens: int = 0
    # Exact runtime batch-width histogram (e.g., {"1": ..., "3": ..., "5": ..., "16": ...})
    batch_histogram: Counter[int] = field(default_factory=Counter)
    # Cohort-width histogram before row-budget microbatch splitting
    cohort_histogram: Counter[int] = field(default_factory=Counter)
    ttft_samples_s: list[float] = field(default_factory=list)

    @property
    def packed_prefill_slots_total(self) -> int:
        return self.packed_prefill_slots

    @property
    def mean_batch_size(self) -> float:
        if self.microbatches_executed <= 0:
            return 0.0
        return float(self.weighted_batch_sum) / float(self.microbatches_executed)

    @property
    def aggregate_decode_tok_s(self) -> float:
        if self.total_decode_time_s <= 0.0:
            return 0.0
        return float(self.total_tokens_generated) / float(self.total_decode_time_s)

    def record_ttft(self, ttft_s: float) -> None:
        self.ttft_samples_s.append(max(0.0, float(ttft_s)))
        if len(self.ttft_samples_s) > 4096:
            del self.ttft_samples_s[:2048]

    def ttft_summary_ms(self) -> dict[str, float | None]:
        if not self.ttft_samples_s:
            return {"p50_ms": None, "p95_ms": None, "max_ms": None}
        ordered = sorted(self.ttft_samples_s)
        n = len(ordered)
        p50 = ordered[(n - 1) // 2]
        p95 = ordered[min(n - 1, int(math.ceil(0.95 * n)) - 1)]
        return {
            "p50_ms": round(p50 * 1e3, 3),
            "p95_ms": round(p95 * 1e3, 3),
            "max_ms": round(ordered[-1] * 1e3, 3),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "submitted": self.submitted,
            "admitted": self.admitted,
            "completed": self.completed,
            "cancelled": self.cancelled,
            "failed": self.failed,
            "refused": self.refused,
            "zero_budget_refusals": self.zero_budget_refusals,
            "pressure_admission_waits": self.pressure_admission_waits,
            "pressure_admission_recoveries": self.pressure_admission_recoveries,
            "pressure_admission_refusals": self.pressure_admission_refusals,
            "transient_soft_retries": self.transient_soft_retries,
            "hol_bypasses": self.hol_bypasses,
            "prefill_preemptions": self.prefill_preemptions,
            "prefill_chunks": self.prefill_chunks,
            "packed_prefill_batches": self.packed_prefill_batches,
            "packed_prefill_slots": self.packed_prefill_slots,
            "packed_prefill_slots_total": self.packed_prefill_slots,
            "packed_prefill_tokens": self.packed_prefill_tokens,
            "prefill_stall_overruns": self.prefill_stall_overruns,
            "max_active_decode_prefill_chunk_s": round(self.max_active_decode_prefill_chunk_s, 6),
            "decode_rounds": self.decode_rounds,
            "external_decode_rounds": self.external_decode_rounds,
            "external_decode_time_s": round(self.external_decode_time_s, 6),
            "memory_stops": self.memory_stops,
            "microbatches_executed": self.microbatches_executed,
            "microbatch_splits": self.microbatch_splits,
            "peak_active_lanes": self.peak_active_lanes,
            "peak_microbatch_rows": self.peak_microbatch_rows,
            "max_decode_pause_observed_s": round(self.max_decode_pause_observed_s, 6),
            "total_tokens_generated": self.total_tokens_generated,
            "total_decode_time_s": round(self.total_decode_time_s, 6),
            "mean_batch_size": round(self.mean_batch_size, 4),
            "aggregate_decode_tok_s": round(self.aggregate_decode_tok_s, 3),
            "prefix_matched_tokens": self.prefix_matched_tokens,
            "prefix_restored_tokens": self.prefix_restored_tokens,
            "prefix_recomputed_tokens": self.prefix_recomputed_tokens,
            "batch_histogram": {
                str(k): v for k, v in sorted(self.batch_histogram.items())
            },
            "cohort_histogram": {
                str(k): v for k, v in sorted(self.cohort_histogram.items())
            },
            "ttft": self.ttft_summary_ms(),
        }


# A finished request can be asked for by its id until its answer is on its way. It keeps its whole prompt, 2.6 MB at
# 60,000 tokens, and a client's agents send such a prompt with every turn: 4,096 of them were 11 GB.
_DEFAULT_MAX_FINISHED_RETAINED = 64


# A cancel drops these from the caller's thread while the owner may be in the middle of a round
# with the slot. The sampler stays: that round, and the program it may compile, still reads it.
_TRANSIENT_FINISHED_METADATA_KEYS: tuple[str, ...] = (
    "token_callback",
    "prefill_callback",
    "generation_kwargs",
    "_published_cow_checkpoint",
    "_published_cow_lease",
    "_qwen4_paged_cohort",
)
_CANCELLED_OR_FAILED_METADATA_KEYS: tuple[str, ...] = (
    "_final_state",
    "generated",
)


def _slot_cache_bypassed(metadata: Mapping[str, Any] | None) -> bool:
    """True when a request explicitly opted out of shared/session caching."""
    if not isinstance(metadata, Mapping):
        return False
    obs = metadata.get("request_observability")
    if isinstance(obs, Mapping) and bool(obs.get("request_session_bank_bypass", False)):
        return True
    gen_kw = metadata.get("generation_kwargs")
    if isinstance(gen_kw, Mapping):
        if bool(gen_kw.get("request_session_bank_bypass", False)):
            return True
        cm = gen_kw.get("cache_mode")
        if isinstance(cm, str) and cm.strip().lower() in {"off", "stateless", "bypass"}:
            return True
    return False


def _resolve_slot_policy_scope_tags(metadata: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Extract compatible execution-policy and cache-scope tags for COW keying.

    Keeps distinct sessions with compatible policies sharing public prefixes
    while strictly isolating incompatible policy fingerprints, prompt templates,
    draft heads, or explicit cache scopes.
    """
    if not isinstance(metadata, Mapping):
        return ()
    gen_kw = metadata.get("generation_kwargs")
    obs = metadata.get("request_observability")
    tags: list[str] = []
    if isinstance(gen_kw, Mapping):
        raw_fp = gen_kw.get("session_policy_fingerprint")
        if raw_fp is not None and str(raw_fp).strip():
            fp_str = str(raw_fp).strip()
            try:
                from ..session_bank import _decode_invariant_policy_fingerprint

                norm_fp = _decode_invariant_policy_fingerprint(fp_str)
                if norm_fp:
                    fp_str = str(norm_fp)
            except Exception:
                pass
            tags.append(f"policy:{fp_str}")
        tmpl = gen_kw.get("session_template_hash")
        if tmpl is not None and str(tmpl).strip():
            tags.append(f"tmpl:{str(tmpl).strip()}")
        draft_id = gen_kw.get("session_draft_head_identity")
        if draft_id is not None and str(draft_id).strip():
            tags.append(f"draft:{str(draft_id).strip()}")
        scope = gen_kw.get("session_cache_scope")
        if scope is not None and str(scope).strip():
            tags.append(f"scope:{str(scope).strip()}")
    if isinstance(obs, Mapping):
        obs_scope = obs.get("session_cache_scope")
        if obs_scope is not None and str(obs_scope).strip():
            tag = f"scope:{str(obs_scope).strip()}"
            if tag not in tags:
                tags.append(tag)
    return tuple(tags)


def _release_published_cow_ref(slot: V3Slot) -> None:
    """Drop live leader checkpoint reference and release its counted lease."""
    meta = getattr(slot, "metadata", None)
    if isinstance(meta, dict):
        meta.pop("_published_cow_checkpoint", None)
        lease = meta.pop("_published_cow_lease", None)
        if lease is not None:
            try:
                lease.release()
            except Exception:
                pass


def _detach_exception_traceback(exc: BaseException | None) -> BaseException | None:
    """Clear frame locals and detach traceback chains so retained errors never pin KV caches."""
    if exc is None:
        return None
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        cur = stack.pop()
        obj_id = id(cur)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        tb = getattr(cur, "__traceback__", None)
        if tb is not None:
            try:
                traceback.clear_frames(tb)
            except Exception:
                pass
            try:
                cur.__traceback__ = None
            except Exception:
                pass
        cause = getattr(cur, "__cause__", None)
        if isinstance(cause, BaseException):
            stack.append(cause)
        context = getattr(cur, "__context__", None)
        if isinstance(context, BaseException):
            stack.append(context)
        sub = getattr(cur, "exceptions", None)
        if isinstance(sub, tuple):
            for child in sub:
                if isinstance(child, BaseException):
                    stack.append(child)
    return exc


def _is_single_slot_cancel_exception(exc: BaseException) -> bool:
    """True when ``exc`` represents a per-slot stream cancellation or stop-sequence unwind."""
    name = type(exc).__name__.lower()
    if "cancel" in name or "stopsequence" in name:
        return True
    msg = str(exc).lower()
    return "cancel" in msg and "stream" in msg


class V3ContinuousScheduler:
    """Unified Non-HOL Continuous Batching Scheduler (B = 1..16) with COW Prefixes."""

    def __init__(
        self,
        *,
        config: V3SchedulerConfig,
        hooks: V3SchedulerHooks,
        cow_store: CowPrefixStore | None = None,
        prefix_waiter: MtplxPrefixWaiter | None = None,
        clock: Callable[[], float] = time.monotonic,
        release_slot_fn: Callable[[int], Any] | None = None,
        on_slot_released: Callable[["V3Slot"], Any] | None = None,
    ) -> None:
        self.config = config
        self.hooks = hooks
        self.clock = clock
        self._release_slot_fn = release_slot_fn
        self._on_slot_released = on_slot_released
        self.cow_store = cow_store if cow_store is not None else CowPrefixStore(clock=clock)
        self.prefix_waiter = (
            prefix_waiter
            if prefix_waiter is not None
            else MtplxPrefixWaiter(cow_store=self.cow_store, clock=clock)
        )

        self._lock = threading.RLock()
        self._next_slot_id = 1
        self._generation_counter = 1
        self._release_epoch = 0
        self._visibility_epoch = 1
        self._reserved_bytes = 0
        self._retained_extra_dense_bytes = 0
        self.qwen4_capacity: Qwen4BatchCapacity | None = None
        self._serial_peer = False
        self._serial_rows = 0
        self._deferred_peak_bytes = 0
        self._draining: V3Slot | None = None
        self._drain_resume = False
        self._drain_owner_rounds = 0
        self._drain_recheck_interval = _QWEN4_DRAIN_TURN_ROUNDS
        self._drain_check_epoch: int | None = None
        self._join_waits = -1, 0  # a newcomer that found no room beside the writers: asked at this release epoch, for so many rounds
        self._drain_turn_seq = 0
        self._drain_last_turn: dict[int, int] = {}
        self._pressure_wait_deadline_s: float | None = None
        self._put_away_until_s: float | None = None
        self._soft_pressure_retries: dict[str, tuple[float, float, float, int]] = {}
        self._step_soft_probes_used: int = 0
        self._last_prefill_slot_id: int | None = None
        self._recent_rounds_s: deque[float] = deque(maxlen=5)
        self._recent_solo_rounds_s: deque[float] = deque(maxlen=5)
        self._group_round_s = 0.0
        self._solo_round_s = 0.0
        # Writers that are owed a round since the last stretch of reading: "group", "solo".
        self._round_due: set[str] = set()
        self._read_since_round_s = 0.0
        # Chunks paused between two layers. A short prompt may overtake a long one here.
        self._reads_in_flight: list[_ReadInFlight] = []
        self._read_a_return = False  # The last to read was a chat with few words.
        self._prefill_bypass_streak = 0
        self._next_prefill_slot: V3Slot | None = None
        self._cow_deferred_slot_ids: set[int] = set()
        self._shutdown = False
        dev = config.device_profile
        rate, cores = _READ_RATE_PRIOR.get(dev.chip_tier, _READ_RATE_PRIOR[ChipTier.UNKNOWN])
        rate *= max(0.25, min(2.0, dev.gpu_cores / cores))
        #: What a layer of a prompt chunk costs. Every reader learns into it and is cut by it.
        self.read_costs = LayerCosts(1.0 / (rate * sum(self._prompt_layers())))

        # Multi-queue non-HOL state
        self._waiting: deque[V3Slot] = deque()
        self._prefix_waiting: dict[str, V3Slot] = {}
        self._active: dict[str, V3Slot] = {}
        self._prefill: list[V3Slot] = []
        self._decode_ready: list[V3Slot] = []
        self._postcommit: deque[V3Slot] = deque()
        self._pending_slot_releases: deque[V3Slot] = deque()
        self._finished: dict[str, V3Slot] = {}
        self._finished_total = 0
        self.max_finished_retained = _DEFAULT_MAX_FINISHED_RETAINED
        self.stats = V3SchedulerStats(started_at_s=clock())

    # -------------------------------------------------------- Budget & Submit

    def let_in(self) -> list[V3Slot]:
        """Everybody who has memory set aside: who writes, who reads, and who waits for a turn to read."""
        with self._lock:
            return [slot for slot in self._active.values() if not slot.is_terminal]

    def remaining_budget_bytes(self) -> int | None:
        """Remaining dynamic physical bytes available for new slot admission."""
        with self._lock:
            if self.config.total_kv_budget_bytes is None:
                return None
            return max(0, int(self.config.total_kv_budget_bytes) - int(self._reserved_bytes))

    def _resolve_slot_prefix_key(
        self,
        *,
        prompt_ids: tuple[int, ...],
        shared_prefix_tokens: int | None,
        media_fingerprints: tuple[str, ...],
        execution_profile_digest: str,
        bank_schema_version: int,
        compute_mode: ComputeMode,
        kv_layout: KvLayout,
        image_pad_token_id: int | None = None,
        has_image_history: bool = False,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[PrefixWaitKey | None, int]:
        if not self.config.enable_prefix_coalescing:
            return None, 0
        if _slot_cache_bypassed(metadata):
            return None, 0
        if shared_prefix_tokens is not None:
            plen = min(len(prompt_ids), max(0, int(shared_prefix_tokens)))
        else:
            plen = len(prompt_ids)
        plen = _clamp_prefix_len_outside_image(prompt_ids, plen, image_pad_token_id)
        if plen < self.config.min_coalesce_prefix_tokens or plen <= 0:
            return None, 0
        prefix_slice = prompt_ids[:plen]
        pixel_fps = [fp for fp in media_fingerprints if not str(fp).startswith("anchor:")]
        extra_media_fps: list[str] = []
        gen_kw = metadata.get("generation_kwargs") if isinstance(metadata, Mapping) else None
        vision_splice = gen_kw.get("vision_splice") if isinstance(gen_kw, Mapping) else None
        if vision_splice is not None:
            pad_id = getattr(vision_splice, "image_pad_token_id", None)
            if pad_id is not None and int(pad_id) in prefix_slice:
                splice_digests = getattr(vision_splice, "image_digests", None)
                if not splice_digests:
                    return None, 0
                if not pixel_fps:
                    extra_media_fps.extend(str(d) for d in splice_digests)
        elif has_image_history:
            if (image_pad_token_id is None or int(image_pad_token_id) in prefix_slice) and not pixel_fps:
                return None, 0
        policy_tags = _resolve_slot_policy_scope_tags(metadata)
        hash_fps = (
            (*media_fingerprints, *extra_media_fps, *policy_tags)
            if (extra_media_fps or policy_tags)
            else media_fingerprints
        )
        key = PrefixWaitKey(
            token_prefix_hash=compute_token_prefix_hash(
                prefix_slice,
                media_fingerprints=hash_fps,
            ),
            execution_profile_digest=execution_profile_digest,
            bank_schema_version=bank_schema_version,
            compute_mode=compute_mode,
            kv_layout=kv_layout,
            prefix_tokens=plen,
        )
        return key, plen

    def submit(
        self,
        spec: V3RequestSpec,
        *,
        future: Future | None = None,
    ) -> V3Slot:
        """Enqueue a new request spec into the unified scheduler (thread-safe)."""
        now = self.clock()
        prompt = as_token_tuple(spec.prompt_ids)
        ev = spec.cancel_event if spec.cancel_event is not None else threading.Event()
        mode = (
            parse_compute_mode(spec.compute_mode)
            if spec.compute_mode is not None
            else self.config.compute_mode
        )
        layout = (
            parse_kv_layout(spec.kv_layout)
            if spec.kv_layout is not None
            else self.config.kv_layout
        )
        schema_ver = (
            int(spec.bank_schema_version)
            if spec.bank_schema_version is not None
            else self.config.bank_schema_version
        )
        if spec.execution_profile_digest is not None:
            digest = str(spec.execution_profile_digest)
        elif mode == self.config.compute_mode and layout == self.config.kv_layout and schema_ver == self.config.bank_schema_version:
            digest = self.config.profile_digest
        else:
            digest = f"{self.config.profile_digest}:{mode.wire_name}:{layout.wire_name}:v{schema_ver}"

        cohort_key = spec.cohort_key or V3CohortKey(
            model_id=self.config.model_id,
            execution_profile_digest=digest,
            bank_schema_version=schema_ver,
            compute_mode=mode,
            kv_layout=layout,
            verify_core=self.config.verify_core,
            draft_topology=self.config.draft_topology,
        )
        prefix_key, shared_plen = self._resolve_slot_prefix_key(
            prompt_ids=prompt,
            shared_prefix_tokens=spec.shared_prefix_tokens,
            media_fingerprints=tuple(spec.media_fingerprints),
            execution_profile_digest=digest,
            bank_schema_version=schema_ver,
            compute_mode=mode,
            kv_layout=layout,
            image_pad_token_id=_resolve_metadata_image_pad_id(spec.metadata),
            has_image_history=bool(spec.has_image_history),
            metadata=spec.metadata,
        )
        slot = V3Slot(
            request_id=str(spec.request_id),
            prompt_ids=prompt,
            max_tokens=max(0, int(spec.max_tokens)),
            verify_width=max(1, int(spec.verify_width)),
            priority=spec.priority,
            cohort_key=cohort_key,
            execution_profile_digest=digest,
            compute_mode=mode,
            kv_layout=layout,
            bank_schema_version=schema_ver,
            rng=RngCounter(seed=int(spec.seed), position=len(prompt), draw=0),
            cancel_event=ev,
            submitted_s=now,
            media_fingerprints=tuple(spec.media_fingerprints),
            shared_prefix_tokens=shared_plen,
            explicit_memory_bytes=spec.explicit_memory_bytes,
            remaining_budget_override=spec.remaining_budget_override,
            on_complete=spec.on_complete,
            metadata=dict(spec.metadata),
            sampled=bool(spec.sampled),
            has_grammar=bool(spec.has_grammar),
            has_image_history=bool(spec.has_image_history),
            has_stop_strings=bool(spec.has_stop_strings),
            logprobs_enabled=bool(spec.logprobs_enabled),
            steering_enabled=bool(spec.steering_enabled),
            lookup_copy_active=bool(spec.lookup_copy_active),
            agent=str(spec.agent or ""),
            prefix_key=prefix_key,
            future=future,
        )
        deliver_immediately = False
        with self._lock:
            self.stats.submitted += 1
            if self._shutdown:
                slot.phase = RequestPhase.FAILED
                slot.stop_reason = StopReason.CANCELLED
                slot.refusal = PrefixWaitRefusal(reason="shutting_down", request_id=slot.request_id)
                slot.error = V3AdmissionRefusalError("shutting_down", slot.refusal.to_dict())
                slot.finished_s = now
                self.stats.refused += 1
                self._record_finished_locked(slot)
                deliver_immediately = True
            else:
                self._waiting.append(slot)
        if deliver_immediately:
            self._notify_terminals([slot])
        return slot

    def cancel(self, request_id: str) -> bool:
        """Cancel a queued, prefix-waiting, or active request cleanly."""
        target: V3Slot | None = None
        leader_ticket: PrefixWaitTicket | None = None
        follower_ticket: PrefixWaitTicket | None = None
        now = self.clock()

        with self._lock:
            # 1. Check waiting queue
            for idx, item in enumerate(self._waiting):
                if item.request_id == request_id:
                    target = item
                    del self._waiting[idx]
                    target.cancel_event.set()
                    if target.is_prefix_leader:
                        leader_ticket = target.prefix_ticket
                    target.phase = RequestPhase.CANCELLED
                    target.stop_reason = StopReason.CANCELLED
                    target.finished_s = now
                    self.stats.cancelled += 1
                    self._record_finished_locked(target)
                    break

            # 2. Check prefix-waiting followers
            if target is None and request_id in self._prefix_waiting:
                target = self._prefix_waiting.pop(request_id)
                target.cancel_event.set()
                follower_ticket = target.prefix_ticket
                target.phase = RequestPhase.CANCELLED
                target.stop_reason = StopReason.CANCELLED
                target.finished_s = now
                self.stats.cancelled += 1
                self._record_finished_locked(target)

            # 3. Check active slots
            if target is None and request_id in self._active:
                target = self._active[request_id]
                target.cancel_event.set()
                if (
                    target.is_prefix_leader
                    and not target.prefix_published
                    and target.prefix_ticket is not None
                ):
                    leader_ticket = target.prefix_ticket
                self._release_active_slot_locked(
                    target,
                    phase=RequestPhase.CANCELLED,
                    stop_reason=StopReason.CANCELLED,
                    now=now,
                )
            if target is not None:
                self._soft_pressure_retries.pop(target.request_id, None)
            if not self._waiting:
                self._clear_empty_pressure_deadline_locked()

        if target is None:
            return False

        # Trigger prefix waiter handoffs and notifications strictly outside self._lock!
        if follower_ticket is not None:
            self.prefix_waiter.cancel_follower(follower_ticket)
        if leader_ticket is not None:
            self.prefix_waiter.cancel_leader(leader_ticket, reason="leader_cancelled")
        self._notify_terminals([target])
        return True

    def get_slot(self, request_id: str) -> V3Slot | None:
        with self._lock:
            if request_id in self._active:
                return self._active[request_id]
            if request_id in self._prefix_waiting:
                return self._prefix_waiting[request_id]
            for s in self._waiting:
                if s.request_id == request_id:
                    return s
            return self._finished.get(request_id)

    # ---------------------------------------------------- Main Step Loop

    def step(self, *, decode_only: bool = False, after_prefill: bool = False) -> bool:
        """Advance the unified scheduler by one cooperative scheduling quantum."""
        self.stats.steps += 1
        did_work = False

        with self._lock:
            self._step_soft_probes_used = 0
        try:
            if self._drain_cancelled():
                did_work = True
            if self._drain_pending_slot_releases():
                did_work = True
            if self._wake_prefix_followers():
                did_work = True
            if self._admit_waiting(decode_only=decode_only):
                did_work = True
            self._kick_waiting_ssd_prefetches()

            # Drain postcommit first if nothing is ready to compute, or piggyback cleanly
            action = self._choose_next_action(
                after_prefill=after_prefill or (decode_only and self.qwen4_capacity is not None),
            )
            if action == "prefill" and not decode_only:
                if self._run_one_prefill_chunk():
                    did_work = True
            elif action == "decode":
                if self._run_decode_round():
                    did_work = True
            elif action == "postcommit":
                if self._run_one_postcommit():
                    did_work = True

            # Always wake any followers unblocked by a leader chunk right away
            if self._wake_prefix_followers():
                did_work = True
            if self._postcommit and not self._deferred_peak_bytes:
                if self._run_one_postcommit():
                    did_work = True
            if self._drain_pending_slot_releases():
                did_work = True

            return did_work
        finally:
            with self._lock:
                self._step_soft_probes_used = 0

    def run_until_idle(self, *, max_steps: int = 100_000) -> int:
        steps = 0
        for _ in range(max_steps):
            steps += 1
            moved = self.step()
            if not moved:
                if not self.has_pending_work():
                    return steps
                wait_fn = getattr(self.hooks, "wait_ssd_prefetch", None)
                if callable(wait_fn) and self._has_ssd_pending_prefill():
                    delay = self.next_pressure_retry_delay_s()
                    wait_s = 0.05 if delay is None else max(0.005, min(0.1, float(delay)))
                    wait_fn(wait_s)
                    continue
                # No slot could move despite pending work -> prevent infinite loop.
                raise RuntimeError("V3ContinuousScheduler stalled with pending work")
        raise RuntimeError(f"V3ContinuousScheduler did not become idle in {max_steps} steps")

    def _slot_is_ssd_pending_locked(self, slot: V3Slot, now_mono: float) -> bool:
        meta = slot.metadata
        if not isinstance(meta, Mapping) or not meta.get("_ssd_prefetch_pending"):
            return False
        if meta.get("_ssd_prefetch_waiting_queue"):
            has_cap = getattr(self.hooks, "has_ssd_prefetch_capacity", None)
            if callable(has_cap) and bool(has_cap()):
                return False
        deadline = meta.get("_ssd_prefetch_deadline_s")
        if deadline is not None:
            try:
                if now_mono >= float(deadline):
                    return False
            except (TypeError, ValueError):
                pass
        return True

    def _has_ssd_pending_prefill(self) -> bool:
        now_mono = time.monotonic()
        with self._lock:
            return any(
                not s.is_terminal
                and not s.cancel_event.is_set()
                and self._slot_is_ssd_pending_locked(s, now_mono)
                for s in self._prefill
            )

    def next_pressure_retry_delay_s(self) -> float | None:
        """Return seconds until the next pressure retry or parked SSD prefetch deadline, or None."""
        now_mono = time.monotonic()
        with self._lock:
            if self._shutdown:
                return None
            delays: list[float] = []
            if (
                not self._active
                and not self._serial_peer
                and not self._pending_slot_releases
                and self._waiting
                and self._pressure_wait_deadline_s is not None
            ):
                if any(slot.cancel_event.is_set() for slot in self._waiting):
                    return 0.0
                retries = []
                for s in self._waiting:
                    if s.request_id in self._soft_pressure_retries:
                        due_at = self._soft_retry_due_at_locked(s)
                        retries.append(
                            due_at
                            if due_at is not None
                            else self._soft_pressure_retries[s.request_id][2]
                        )
                delays.append(
                    max(
                        0.0,
                        float(min((*retries, self._pressure_wait_deadline_s)))
                        - float(self.clock()),
                    )
                )
            for s in self._prefill:
                if s.is_terminal or s.cancel_event.is_set():
                    continue
                meta = s.metadata
                if isinstance(meta, Mapping) and meta.get("_ssd_prefetch_pending"):
                    deadline = meta.get("_ssd_prefetch_deadline_s")
                    if deadline is not None:
                        try:
                            delays.append(max(0.0, float(deadline) - now_mono))
                        except (TypeError, ValueError):
                            pass
            return min(delays) if delays else None

    def has_pending_work(self) -> bool:
        with self._lock:
            return bool(
                self._active
                or self._waiting
                or self._prefix_waiting
                or self._prefill
                or self._decode_ready
                or self._postcommit
                or self._pending_slot_releases
            )

    def signal_shutdown_cancel(self) -> None:
        """Mark all active/waiting slots cancelled so owner-thread work exits promptly."""
        with self._lock:
            self._shutdown = True
            for s in self._waiting:
                s.cancel_event.set()
            for s in self._prefix_waiting.values():
                s.cancel_event.set()
            for s in self._active.values():
                s.cancel_event.set()

    def shutdown(self, *, drain_releases: bool = True) -> None:
        terminals: list[V3Slot] = []
        now = self.clock()
        with self._lock:
            self._shutdown = True
            for s in list(self._waiting):
                s.cancel_event.set()
                s.phase = RequestPhase.CANCELLED
                s.stop_reason = StopReason.CANCELLED
                s.finished_s = now
                self.stats.cancelled += 1
                self._record_finished_locked(s)
                terminals.append(s)
            self._waiting.clear()
            for s in list(self._prefix_waiting.values()):
                s.cancel_event.set()
                s.phase = RequestPhase.CANCELLED
                s.stop_reason = StopReason.CANCELLED
                s.finished_s = now
                self.stats.cancelled += 1
                self._record_finished_locked(s)
                terminals.append(s)
            self._prefix_waiting.clear()
            for s in list(self._active.values()):
                s.cancel_event.set()
                self._release_active_slot_locked(
                    s,
                    phase=RequestPhase.CANCELLED,
                    stop_reason=StopReason.CANCELLED,
                    now=now,
                )
                terminals.append(s)
            self._prefill.clear()
            self._decode_ready.clear()
            self._postcommit.clear()
            self._round_due.clear()
            self._reads_in_flight.clear()
            self._prefill_bypass_streak = 0
            self._next_prefill_slot = None
            self._cow_deferred_slot_ids.clear()
            self._retained_extra_dense_bytes = 0
            self._set_drain_owner_locked(None)
            self._clear_pressure_wait_locked()
            self._step_soft_probes_used = 0
        self.prefix_waiter.shutdown()
        if drain_releases:
            self._drain_pending_slot_releases()
        self._notify_terminals(terminals)

    # ---------------------------------------------- Internal Lifecycle Phases

    def _drain_cancelled(self) -> bool:
        terminals: list[V3Slot] = []
        leader_cancels: list[PrefixWaitTicket] = []
        follower_cancels: list[PrefixWaitTicket] = []
        pruned_stale = False
        now = self.clock()

        with self._lock:
            if self._waiting:
                kept: deque[V3Slot] = deque()
                for s in self._waiting:
                    if s.cancel_event.is_set():
                        if s.is_prefix_leader and s.prefix_ticket is not None:
                            leader_cancels.append(s.prefix_ticket)
                        s.phase = RequestPhase.CANCELLED
                        s.stop_reason = StopReason.CANCELLED
                        s.finished_s = now
                        self.stats.cancelled += 1
                        self._record_finished_locked(s)
                        self._soft_pressure_retries.pop(s.request_id, None)
                        terminals.append(s)
                    else:
                        kept.append(s)
                self._waiting = kept
                if not self._waiting:
                    self._clear_empty_pressure_deadline_locked()

            for req_id, s in list(self._prefix_waiting.items()):
                if s.cancel_event.is_set():
                    del self._prefix_waiting[req_id]
                    if s.prefix_ticket is not None:
                        follower_cancels.append(s.prefix_ticket)
                    s.phase = RequestPhase.CANCELLED
                    s.stop_reason = StopReason.CANCELLED
                    s.finished_s = now
                    self.stats.cancelled += 1
                    self._record_finished_locked(s)
                    terminals.append(s)

            for s in list(self._active.values()):
                if s.cancel_event.is_set() and not s.is_terminal:
                    if (
                        s.is_prefix_leader
                        and not s.prefix_published
                        and s.prefix_ticket is not None
                    ):
                        leader_cancels.append(s.prefix_ticket)
                    self._release_active_slot_locked(
                        s,
                        phase=RequestPhase.CANCELLED,
                        stop_reason=StopReason.CANCELLED,
                        now=now,
                    )
                    terminals.append(s)

            # Defensively prune any stale terminal/cancelled slots from phase queues
            # (e.g., if a slot became terminal during an external callback).
            if self._prefill:
                new_prefill = [s for s in self._prefill if not s.is_terminal and not s.cancel_event.is_set()]
                if len(new_prefill) != len(self._prefill):
                    pruned_stale = True
                    self._prefill = new_prefill
            if self._decode_ready:
                new_decode = [s for s in self._decode_ready if not s.is_terminal and not s.cancel_event.is_set()]
                if len(new_decode) != len(self._decode_ready):
                    pruned_stale = True
                    self._decode_ready = new_decode
            if self._postcommit:
                new_post = deque(s for s in self._postcommit if not s.is_terminal)
                if len(new_post) != len(self._postcommit):
                    pruned_stale = True
                    self._postcommit = new_post

        for ft in follower_cancels:
            self.prefix_waiter.cancel_follower(ft)
        for lt in leader_cancels:
            self.prefix_waiter.cancel_leader(lt, reason="leader_cancelled")
        if terminals:
            self._notify_terminals(terminals)
        return bool(terminals) or pruned_stale

    def _driver_manages_cow_cursor(self) -> bool:
        """True when the execution driver owns COW prefix validation & cursor advancement.

        On QSA/Qwen4 paged-COW drivers, the scheduler attaches the pinned COW
        lease without advancing ``prompt_tokens_done`` ahead of driver-validated
        KV/GDN/MTP restoration, preventing skipped unmaterialized prompt/suffix
        tokens and forbidding synthetic placeholder page publication.
        """
        return (
            self.qwen4_capacity is not None
            or getattr(self.hooks, "qwen4_driver", None) is not None
            or isinstance(self.hooks, Qwen4ConcurrentBatchCoordinator)
        )

    def _wake_prefix_followers(self) -> bool:
        """Promote or re-enqueue any prefix followers whose leader finished or cancelled."""
        woke = False
        terminals: list[V3Slot] = []
        now = self.clock()

        with self._lock:
            items = list(self._prefix_waiting.items())

        for req_id, slot in items:
            ticket = slot.prefix_ticket
            if ticket is None:
                continue
            outcome = ticket.poll_outcome()
            if outcome is None:
                continue
            woke = True
            with self._lock:
                if req_id not in self._prefix_waiting:
                    outcome.release_lease()
                    continue
                del self._prefix_waiting[req_id]

                if outcome.status in (PrefixWaitStatus.COMPLETED, PrefixWaitStatus.CACHE_HIT):
                    if self.config.enable_cow_prefix:
                        if self._driver_manages_cow_cursor():
                            # Driver validates checkpoint integrity, token keys, GDN/MTP
                            # state, and advances prompt_tokens_done inside prefill_chunk
                            # so unmaterialized suffix/prompt tokens are NEVER skipped.
                            slot.metadata["_cow_pending_prefix_tokens"] = int(
                                outcome.matched_prefix_tokens
                            )
                            slot.metadata["_cow_coalesced_pending_tokens"] = int(
                                outcome.matched_prefix_tokens
                            )
                            if outcome.lease is not None:
                                slot.cow_view = CowSlotView(
                                    slot_id=slot.slot_id,
                                    generation=slot.generation,
                                    execution_profile_digest=slot.execution_profile_digest,
                                    bank_schema_version=slot.bank_schema_version,
                                    compute_mode=slot.compute_mode,
                                    kv_layout=slot.kv_layout,
                                    page_size_tokens=self.config.page_size_tokens,
                                    lease=outcome.lease,
                                    page_id_allocator=self.cow_store.allocate_private_page_id,
                                )
                            else:
                                slot.metadata["_coalesced_prefix_tokens"] = int(
                                    outcome.matched_prefix_tokens
                                )
                        else:
                            slot.prefix_matched_tokens = outcome.matched_prefix_tokens
                            slot.prefix_restored_tokens = outcome.matched_prefix_tokens
                            slot.prompt_tokens_done = min(slot.prompt_len, outcome.matched_prefix_tokens)
                            slot.committed_base_offset = slot.prompt_tokens_done
                            self.stats.prefix_matched_tokens += outcome.matched_prefix_tokens
                            self.stats.prefix_restored_tokens += outcome.matched_prefix_tokens
                            if outcome.lease is not None:
                                slot.cow_view = CowSlotView(
                                    slot_id=slot.slot_id,
                                    generation=slot.generation,
                                    execution_profile_digest=slot.execution_profile_digest,
                                    bank_schema_version=slot.bank_schema_version,
                                    compute_mode=slot.compute_mode,
                                    kv_layout=slot.kv_layout,
                                    page_size_tokens=self.config.page_size_tokens,
                                    lease=outcome.lease,
                                    page_id_allocator=self.cow_store.allocate_private_page_id,
                                )
                    else:
                        # Non-COW coalescing (e.g. Qwen4 SessionBank-backed restore):
                        # release the synthetic COW lease and keep prompt_tokens_done=0
                        # so the driver restores real KV/GDN/MTP state from SessionBank
                        # (or safely prefills from 0 if the bank entry was evicted).
                        outcome.release_lease()
                        slot.metadata["_coalesced_prefix_tokens"] = int(
                            outcome.matched_prefix_tokens
                        )
                        slot.prefix_key = None
                    slot.prefix_ticket = None
                    slot.held_at_release_epoch = None
                    # Re-insert at front so followers that already waited finish suffix fast!
                    self._waiting.appendleft(slot)

                elif outcome.status == PrefixWaitStatus.PROMOTED_TO_LEADER:
                    slot.is_prefix_leader = True
                    slot.prefix_ticket = outcome.promoted_ticket
                    slot.held_at_release_epoch = None
                    self._waiting.appendleft(slot)

                elif outcome.status == PrefixWaitStatus.REFUSED:
                    slot.phase = RequestPhase.FAILED
                    slot.stop_reason = StopReason.ERROR
                    slot.refusal = outcome.refusal
                    slot.error = ZeroBudgetRefusalError(
                        outcome.refusal
                        or PrefixWaitRefusal(reason="zero_admission_budget", request_id=slot.request_id)
                    )
                    slot.finished_s = now
                    self.stats.refused += 1
                    if outcome.refusal and outcome.refusal.reason == "zero_admission_budget":
                        self.stats.zero_budget_refusals += 1
                    self._record_finished_locked(slot)
                    terminals.append(slot)

                elif outcome.status == PrefixWaitStatus.CANCELLED:
                    slot.phase = RequestPhase.CANCELLED
                    slot.stop_reason = StopReason.CANCELLED
                    slot.finished_s = now
                    self.stats.cancelled += 1
                    self._record_finished_locked(slot)
                    terminals.append(slot)

                elif outcome.status == PrefixWaitStatus.FAILED:
                    slot.phase = RequestPhase.FAILED
                    slot.stop_reason = StopReason.ERROR
                    slot.error = outcome.error or RuntimeError("prefix leader failed")
                    slot.finished_s = now
                    self.stats.failed += 1
                    self._record_finished_locked(slot)
                    terminals.append(slot)

                else:
                    # MISSED_BOUNDARY or TIMEOUT: cleanly fall back to independent prefill.
                    slot.prefix_ticket = None
                    slot.prefix_key = None
                    slot.held_at_release_epoch = None
                    self._waiting.appendleft(slot)

        if terminals:
            self._notify_terminals(terminals)
        return woke

    def _retained_extra_dense_cow_bytes_locked(
        self, slots: Sequence[V3Slot] | None = None
    ) -> int:
        capacity = self.qwen4_capacity
        if not isinstance(capacity, Qwen4PagedCapacity):
            return 0
        if slots is not None and (
            not slots or not capacity._uses_paged_layout(list(slots))[0]
        ):
            return 0
        fn = getattr(self.hooks, "retained_extra_dense_cow_rows", None)
        if callable(fn):
            try:
                return max(0, int(fn() or 0)) * int(capacity.bytes_per_row)
            except Exception:
                return 0
        return 0

    def _sync_retained_extra_dense_cow_locked(self) -> None:
        if self.qwen4_capacity is None:
            return
        cur_extra = self._retained_extra_dense_cow_bytes_locked(
            list(self._active.values())
        )
        if cur_extra != self._retained_extra_dense_bytes:
            self._refresh_qwen4_reservation_locked()

    def _qwen4_peak_locked(self, slots: list[V3Slot]) -> int:
        return self.qwen4_capacity.peak(
            slots, serial=self._serial_peer, serial_rows=self._serial_rows, draining=self._draining,
        ) + self._retained_extra_dense_cow_bytes_locked(slots)

    def _qwen4_transition_peak_locked(
        self,
        before_slots: list[V3Slot],
        after_slots: list[V3Slot],
        *,
        serial: bool = False,
        serial_rows: int = 0,
        draining: Any = None,
    ) -> int:
        return self.qwen4_capacity.transition_peak(
            before_slots, after_slots, serial=serial, serial_rows=serial_rows, draining=draining,
        ) + max(self._retained_extra_dense_cow_bytes_locked(slots) for slots in (before_slots, after_slots))

    def _qwen4_detach_peak_locked(
        self, slots: list[V3Slot], merged: list[V3Slot]
    ) -> int:
        return self.qwen4_capacity.detach_peak(slots, merged) + self._retained_extra_dense_cow_bytes_locked(merged)

    def _qwen4_growth_fits(self, slots: list[V3Slot], peak: int, slot: V3Slot, *, apart: bool = False, **how: Any) -> bool:
        """``apart``: the group splits up, so none of its pools grows. ``how``, for the driver's ``growth_fits``:
        ``last_way_out``, the other way is to refuse ``slot`` or to cut an answer; ``later_bytes`` have to be there later."""
        capacity = self.qwen4_capacity
        if peak > capacity.budget_bytes:
            return False
        if capacity.growth_guard is None:
            return True
        fits = capacity.growth_guard
        if any(how.values()) and callable(ask := getattr(self.hooks, "growth_fits", None)):
            fits = partial(ask, **how)
        if self._serial_peer:
            # The allocator sees only the resident part of the solo prompt.
            unread = getattr(self.hooks, "suspended_solo_unread", 0)
            pending = min(self._serial_rows or capacity.context_rows, unread + QWEN4_SOLO_GROWTH_ROWS)
            base_serial = (
                capacity.peak(slots, draining=self._draining)
                + self._retained_extra_dense_cow_bytes_locked(slots)
            )
            peak = base_serial + pending * capacity.bytes_per_row
        if not apart and capacity.saved_room(slots):
            # A join is dearest at its start, with the newcomer's own rows, or at its end, with the larger pool.
            start = max(0, peak - self._qwen4_peak_locked(slots))
            return fits(peak, slot, saved_room=lambda: max(0, capacity.saved_room(slots) - start))
        return fits(peak, slot)

    def _refresh_qwen4_reservation_locked(self) -> None:
        active = list(self._active.values())
        prev_extra = self._retained_extra_dense_bytes
        cur_extra = self._retained_extra_dense_cow_bytes_locked(active)
        peak = self._qwen4_peak_locked(active)
        # A serial request can take the owner between V3 rounds, even during
        # a drain. Park until it returns if the next replacement cannot fit.
        budget = self.qwen4_capacity.budget_bytes
        self._retained_extra_dense_bytes = cur_extra
        if cur_extra < prev_extra:
            self._release_epoch += 1
        self._deferred_peak_bytes = peak if self._serial_peer and peak > budget else 0
        self._reserved_bytes = budget if self._deferred_peak_bytes else peak

    def _sync_qwen4_paged_cohort_locked(
        self, *, admitted_slot: V3Slot | None = None
    ) -> None:
        """Keep per-slot paged cohort flags aligned with Qwen4PagedCapacity layout."""
        capacity = self.qwen4_capacity
        if not isinstance(capacity, Qwen4PagedCapacity):
            return
        active = list(self._active.values())
        if len(active) <= 1:
            for s in active:
                if isinstance(s.metadata, dict):
                    s.metadata.pop("_qwen4_paged_cohort", None)
            return
        uses_paged, _ = capacity._uses_paged_layout(active)
        if not uses_paged:
            for s in active:
                if isinstance(s.metadata, dict):
                    s.metadata.pop("_qwen4_paged_cohort", None)
            return
        already_established = any(
            s is not admitted_slot
            and isinstance(s.metadata, dict)
            and bool(s.metadata.get("_qwen4_paged_cohort"))
            for s in active
        )
        # Only propagate _qwen4_paged_cohort when the driver has already physically
        # committed a PagedBatchedQSACache (via sync_qwen4_driver_layout). Never
        # pre-mark an unmerged rectangular cohort paged during prefill validation,
        # because cancelling the newcomer before merge would leave the live
        # rectangle underpriced as paged.
        if already_established:
            for s in active:
                if isinstance(s.metadata, dict):
                    s.metadata["_qwen4_paged_cohort"] = True

    def sync_qwen4_driver_layout(self, slot_ids: Sequence[int], *, is_paged: bool) -> None:
        """Mirror committed driver QSA cache layout onto active slots under scheduler lock."""
        with self._lock:
            capacity = self.qwen4_capacity
            if not isinstance(capacity, Qwen4PagedCapacity):
                return
            active = list(self._active.values())
            if len(active) <= 1:
                for s in active:
                    if isinstance(s.metadata, dict):
                        s.metadata.pop("_qwen4_paged_cohort", None)
                self._refresh_qwen4_reservation_locked()
                return
            id_set = {int(i) for i in slot_ids}
            was_paged = any(
                isinstance(s.metadata, dict) and bool(s.metadata.get("_qwen4_paged_cohort"))
                for s in active
            )
            if is_paged and len(id_set) >= 2:
                for s in active:
                    if isinstance(s.metadata, dict):
                        s.metadata["_qwen4_paged_cohort"] = True
                if not was_paged:
                    self._release_epoch += 1
            elif not is_paged and len(id_set) >= 2:
                for s in active:
                    if isinstance(s.metadata, dict):
                        s.metadata.pop("_qwen4_paged_cohort", None)
            self._refresh_qwen4_reservation_locked()

    def confirm_qwen4_cow_validated(self, slot: V3Slot) -> None:
        """Commit paged cohort state once a slot's COW checkpoint passes validation."""
        with self._lock:
            if isinstance(slot.metadata, dict):
                slot.metadata.pop("_cow_pending_prefix_tokens", None)
            self._sync_qwen4_paged_cohort_locked()
            if self.qwen4_capacity is not None:
                self._refresh_qwen4_reservation_locked()

    def recheck_qwen4_slot_capacity(self, slot: V3Slot) -> bool:
        """Re-price and re-guard active Qwen4 capacity after a slot changes COW/bank layout."""
        with self._lock:
            capacity = self.qwen4_capacity
            if capacity is None:
                return True
            slots = list(self._active.values())
            if slot not in slots:
                slots.append(slot)
            prev_rows = int(slot.reserved_tokens or 0)
            prev_paged_flags = [
                (s, s.metadata.get("_qwen4_paged_cohort") if isinstance(s.metadata, dict) else None)
                for s in slots
            ]
            if isinstance(capacity, Qwen4PagedCapacity):
                others = [s for s in slots if s is not slot]
                others_paged = len(others) >= 2 and any(
                    isinstance(s.metadata, dict) and bool(s.metadata.get("_qwen4_paged_cohort"))
                    for s in others
                )
                if not others_paged:
                    if isinstance(slot.metadata, dict):
                        slot.metadata.pop("_qwen4_paged_cohort", None)
                    if len(others) <= 1:
                        for s in others:
                            if isinstance(s.metadata, dict):
                                s.metadata.pop("_qwen4_paged_cohort", None)
            needed_rows = capacity.reserve_rows(
                int(slot.prompt_len) + int(slot.verify_width) + 1
            )
            slot.reserved_tokens = max(prev_rows, needed_rows)
            peak = self._qwen4_peak_locked(slots)
            if not self._qwen4_growth_fits(slots, peak, slot):
                slot.reserved_tokens = prev_rows
                for s, flag in prev_paged_flags:
                    if isinstance(s.metadata, dict):
                        if flag is None:
                            s.metadata.pop("_qwen4_paged_cohort", None)
                        else:
                            s.metadata["_qwen4_paged_cohort"] = flag
                return False
            self._sync_qwen4_paged_cohort_locked()
            self._refresh_qwen4_reservation_locked()
            slot.reserved_bytes = capacity.slot_reserved_bytes(slot)
            return True

    def _is_hard_pressure_refusal_locked(self) -> bool:
        state = getattr(self.hooks, "state", None)
        abort_ev = getattr(state, "pressure_abort_event", None)
        if abort_ev is not None and abort_ev.is_set():
            return True
        health = getattr(getattr(state, "dashboard", None), "memory_guard_health", None)
        degraded = health.get("degraded") if isinstance(health, Mapping) else None
        return isinstance(degraded, Mapping) and "qwen4_batch_growth" in degraded

    def _clear_empty_pressure_deadline_locked(self) -> None:
        """Clear only the empty-machine refusal window deadline without wiping soft retries."""
        self._pressure_wait_deadline_s = self._put_away_until_s = None

    def _clear_pressure_wait_locked(self, *, clear_busy: bool = True) -> None:
        self._clear_empty_pressure_deadline_locked()
        if clear_busy:
            self._soft_pressure_retries.clear()

    def _chat_on_its_way_locked(self, now: float) -> bool:
        """An answer has just ended and its chat is not in the store yet, where it can make room: nobody is refused before
        that. The wait starts anew, for ``_QWEN4_PUT_AWAY_MAX_S`` in all."""
        ask = getattr(self.hooks, "a_chat_is_put_away", None)
        if self._put_away_until_s is None:
            self._put_away_until_s = now + _QWEN4_PUT_AWAY_MAX_S
        if now >= self._put_away_until_s or not (callable(ask) and ask()):
            return False
        self._pressure_wait_deadline_s = now + self.config.pressure_handoff_timeout_s
        return True

    def _record_soft_pressure_retry_locked(
        self,
        slot: V3Slot,
        *,
        empty_machine: bool,
        epoch_changed: bool = False,
        count_admission_wait: bool = True,
        last_asked: bool = True,
    ) -> bool:
        """Record one unified TRANSIENT_SOFT retry across idle, busy, release, and growth.

        Without ``last_asked`` the wait ended while the question was answered, and the last way out is still to be tried."""
        now = self.clock()
        if empty_machine:
            timeout_s = self.config.pressure_handoff_timeout_s
            if timeout_s <= 0.0 or self._is_hard_pressure_refusal_locked():
                return False
            if self._pressure_wait_deadline_s is None:
                self._pressure_wait_deadline_s = now + timeout_s
            if last_asked and now >= self._pressure_wait_deadline_s:
                return False
        prev = self._soft_pressure_retries.get(slot.request_id)
        started_s = now if prev is None else prev[0]
        attempts = (0 if prev is None else prev[3]) + 1
        backoff_exp = 0 if epoch_changed else min(attempts - 1, 4)
        delay_s = min(_QWEN4_PRESSURE_RETRY_MAX_S, _QWEN4_PRESSURE_RETRY_BASE_S * (2 ** backoff_exp))
        next_try_s = now + delay_s
        if empty_machine and self._pressure_wait_deadline_s is not None:
            next_try_s = min(self._pressure_wait_deadline_s, next_try_s)
        self._soft_pressure_retries[slot.request_id] = (started_s, now, next_try_s, attempts)
        if count_admission_wait:
            self.stats.pressure_admission_waits += 1
            slot.admission_waits += 1
        slot.held_at_release_epoch = self._release_epoch
        slot.denial_kind = AdmissionDenialKind.TRANSIENT_SOFT
        return True

    def _soft_retry_due_at_locked(
        self,
        slot: V3Slot,
        *,
        allow_release_clamp: bool = True,
    ) -> float | None:
        """Return effective due timestamp for a TRANSIENT_SOFT slot, or None."""
        if slot.denial_kind != AdmissionDenialKind.TRANSIENT_SOFT:
            return None
        rec = self._soft_pressure_retries.get(slot.request_id)
        if rec is None or self._is_hard_pressure_refusal_locked():
            return None
        next_try = rec[2]
        if allow_release_clamp and slot.held_at_release_epoch != self._release_epoch:
            next_try = min(next_try, rec[1] + _QWEN4_PRESSURE_RETRY_BASE_S)
        return next_try

    def _is_soft_retry_due_locked(
        self,
        slot: V3Slot,
        now: float,
        *,
        allow_release_clamp: bool = True,
    ) -> bool:
        """True when a TRANSIENT_SOFT slot's backoff has elapsed (clamped to base on release)."""
        due_at = self._soft_retry_due_at_locked(slot, allow_release_clamp=allow_release_clamp)
        return due_at is not None and now >= due_at

    def _select_due_soft_probe_slot_locked(
        self,
        *,
        scan_limit: int,
        check_now: float,
        starving_slot: V3Slot | None,
        busy_machine: bool,
        deadline_expired: bool,
        reserve_probe_for_decode: bool,
    ) -> V3Slot | None:
        """Pick at most one oldest-due eligible TRANSIENT_SOFT waiter within scan_limit.

        Prevents front-of-queue waiters from monopolizing the 1-probe-per-boundary
        allowance while preserving active aged-bypass bounds and decode-growth sharing.
        On empty-machine timeout expiration, probes the smallest-footprint waiter once
        so remaining expired waiters can settle cleanly without a synchronous guard burst.
        The next turn of a chat in memory comes before those: a helper that begins like that
        chat waits for it, and does not push it out.
        """
        if self._step_soft_probes_used >= 1:
            return None
        if busy_machine and reserve_probe_for_decode:
            return None
        if self._is_hard_pressure_refusal_locked():
            return None
        bypass_active = (
            starving_slot is not None
            and starving_slot.aged_bypass_peer_id is not None
            and starving_slot.aged_bypass_peer_id in self._active
        )
        best_slot: V3Slot | None = None
        best_key: tuple[Any, ...] | None = None
        goes_on = getattr(self.hooks, "its_chat_is_in_memory", None)
        for idx, candidate in enumerate(self._waiting):
            if idx >= scan_limit:
                break
            if candidate.cancel_event.is_set():
                continue
            if candidate.denial_kind != AdmissionDenialKind.TRANSIENT_SOFT:
                continue
            rec = self._soft_pressure_retries.get(candidate.request_id)
            if rec is None:
                continue
            if (
                bypass_active
                and starving_slot is not None
                and candidate is not starving_slot
                and candidate.priority <= starving_slot.priority
            ):
                continue
            if busy_machine:
                due_at = self._soft_retry_due_at_locked(candidate)
                if due_at is None or check_now < due_at:
                    continue
                key: tuple[Any, ...] = (due_at, rec[1], -int(candidate.priority), idx)
            elif not deadline_expired:
                epoch_changed = candidate.held_at_release_epoch != self._release_epoch
                backoff_active = (
                    not epoch_changed
                    and check_now < rec[2]
                    and (self.clock is time.monotonic or check_now > rec[1])
                )
                if backoff_active:
                    continue
                due_at = rec[1] if epoch_changed else rec[2]
                key = (due_at, rec[1], -int(candidate.priority), idx)
            else:
                due_at = self._soft_retry_due_at_locked(candidate)
                rows = qwen4_capacity_rows(candidate.prompt_len + candidate.verify_width + 1)
                key = (
                    not (callable(goes_on) and goes_on(candidate)),
                    rows,
                    rec[2] if due_at is None else due_at,
                    rec[1],
                    -int(candidate.priority),
                    idx,
                )
            if best_key is None or key < best_key:
                best_key = key
                best_slot = candidate
        return best_slot

    def _refuse_waiting_slot_locked(
        self,
        slot: V3Slot,
        *,
        ceiling: int | None,
        rem_budget: int | None,
        alone_bytes: int,
        impossible: bool,
        pressure: bool,
        terminals: list[V3Slot],
    ) -> None:
        """Finalize one refused waiting slot with structured admission receipt."""
        now = self.clock()
        wait_rec = self._soft_pressure_retries.pop(slot.request_id, None)
        slot.denial_kind = AdmissionDenialKind.HARD
        zero_ceiling = ceiling is not None and ceiling <= 0
        reason = "zero_admission_budget" if zero_ceiling else "exceeds_total_budget"
        if pressure and not impossible:
            reason = "live_memory_pressure"
        slot.phase = RequestPhase.FAILED
        slot.stop_reason = StopReason.ERROR
        slot.refusal = PrefixWaitRefusal(
            reason=reason,
            request_id=slot.request_id,
            remaining_budget_bytes=rem_budget,
            required_bytes=alone_bytes,
        )
        detail = slot.refusal.to_dict()
        detail["denial_kind"] = AdmissionDenialKind.HARD.value
        if pressure and not impossible:
            self.stats.pressure_admission_refusals += 1
            if live := slot.metadata.get("live_room"):
                detail["live_room"] = live
            if wait_rec is not None:
                detail["pressure_wait_attempts"] = wait_rec[3]
                detail["pressure_wait_s"] = round(max(0.0, now - wait_rec[0]), 6)
        slot.error = V3AdmissionRefusalError(reason, detail)
        slot.finished_s = now
        self.stats.refused += 1
        if zero_ceiling:
            self.stats.zero_budget_refusals += 1
        self._record_finished_locked(slot)
        terminals.append(slot)

    def _settle_expired_empty_pressure_waiters_locked(self, terminals: list[V3Slot]) -> None:
        """Settle remaining expired empty-machine TRANSIENT_SOFT waiters without extra guard probes."""
        capacity = self.qwen4_capacity
        now = self.clock()
        remaining: deque[V3Slot] = deque()
        for slot in self._waiting:
            if slot.cancel_event.is_set():
                self._soft_pressure_retries.pop(slot.request_id, None)
                slot.phase = RequestPhase.CANCELLED
                slot.stop_reason = StopReason.CANCELLED
                slot.finished_s = now
                self.stats.cancelled += 1
                self._record_finished_locked(slot)
                terminals.append(slot)
                continue
            if (
                slot.denial_kind != AdmissionDenialKind.TRANSIENT_SOFT
                or slot.request_id not in self._soft_pressure_retries
            ):
                remaining.append(slot)
                continue
            ceiling = self.config.total_kv_budget_bytes
            if slot.remaining_budget_override is not None:
                limit = int(slot.remaining_budget_override)
                ceiling = limit if ceiling is None else min(limit, ceiling)
            slot_kv_bpt = self.config.kv_bytes_per_token_for_slot(
                slot.prompt_len, slot.max_tokens, compute_mode=slot.compute_mode,
            )
            live_growth = (
                capacity is not None and capacity.growth_guard is not None
                and slot.prompt_len + slot.max_tokens <= capacity.context_rows
                and slot.remaining_budget_override is None and slot.explicit_memory_bytes is None
            )
            alone_bytes = slot.estimated_required_bytes(
                kv_bytes_per_token=slot_kv_bpt,
                fixed_slot_bytes=self.config.fixed_slot_bytes,
            )
            if capacity is not None:
                slot.reserved_tokens = capacity.reserve_rows(slot.prompt_len + slot.verify_width + 1)
                alone_bytes = max(0 if live_growth else alone_bytes, capacity.peak([slot]))
                slot.reserved_tokens = 0
            rem_budget = self.remaining_budget_bytes()
            if ceiling is not None:
                rem_budget = ceiling if rem_budget is None else min(ceiling, rem_budget)
            impossible = ceiling is not None and (alone_bytes > ceiling or ceiling <= 0)
            self._refuse_waiting_slot_locked(
                slot,
                ceiling=ceiling,
                rem_budget=rem_budget,
                alone_bytes=alone_bytes,
                impossible=impossible,
                pressure=not impossible,
                terminals=terminals,
            )
        self._waiting = remaining
        if not any(
            s.denial_kind == AdmissionDenialKind.TRANSIENT_SOFT
            and s.request_id in self._soft_pressure_retries
            for s in self._waiting
        ):
            self._clear_empty_pressure_deadline_locked()

    def _is_decode_slot_runnable_locked(
        self,
        slot: V3Slot,
        now: float,
        *,
        allow_soft_probe: bool = True,
    ) -> bool:
        if slot.is_terminal or slot.cancel_event.is_set():
            return False
        if not self._serial_peer:
            return True
        if slot.held_at_release_epoch is None:
            return True
        if slot.denial_kind == AdmissionDenialKind.TRANSIENT_SOFT:
            return (
                allow_soft_probe
                and self._step_soft_probes_used < 1
                and self._is_soft_retry_due_locked(slot, now)
            )
        return slot.held_at_release_epoch != self._release_epoch

    def _has_due_soft_decode_growth_locked(self, now: float) -> bool:
        """True when an active soft-blocked decode row under a solo owner is due to reprobe."""
        if (
            not self._serial_peer
            or self._deferred_peak_bytes
            or self._has_pending_slot_releases_locked()
            or self._step_soft_probes_used >= 1
        ):
            return False
        if self._draining is not None:
            return (
                self._draining.phase == RequestPhase.DECODE_READY
                and not self._draining.is_terminal
                and not self._draining.cancel_event.is_set()
                and self._draining.held_at_release_epoch is not None
                and self._is_soft_retry_due_locked(self._draining, now)
            )
        return any(
            not s.is_terminal
            and not s.cancel_event.is_set()
            and s.held_at_release_epoch is not None
            and self._is_soft_retry_due_locked(s, now)
            for s in self._decode_ready
        )

    @staticmethod
    def _slot_session_id(slot: V3Slot | None) -> str | None:
        if slot is None or not isinstance(slot.metadata, Mapping):
            return None
        sid = slot.metadata.get("session_id")
        if not sid:
            gen_kw = slot.metadata.get("generation_kwargs")
            if isinstance(gen_kw, Mapping):
                sid = gen_kw.get("session_id")
        return str(sid) if sid else None

    def other_waiting_only_session_ids(
        self, exclude_session_id: str | None = None
    ) -> frozenset[str]:
        """Return session IDs queued ONLY in waiting/prefix-waiting queues.

        Strictly excludes ``exclude_session_id``, active, draining, postcommit,
        pending-release, and suspended solo sessions so live growth eviction can
        reclaim idle bank space from queued-only peers without touching live or
        candidate sessions.
        """
        with self._lock:
            waiting_sids: set[str] = set()
            for slot in self._waiting:
                if not slot.is_terminal and not slot.cancel_event.is_set():
                    sid = self._slot_session_id(slot)
                    if sid:
                        waiting_sids.add(sid)
            for slot in self._prefix_waiting.values():
                if not slot.is_terminal and not slot.cancel_event.is_set():
                    sid = self._slot_session_id(slot)
                    if sid:
                        waiting_sids.add(sid)
            if not waiting_sids:
                return frozenset()

            excluded: set[str] = set()
            if exclude_session_id:
                excluded.add(str(exclude_session_id))
            for group in (
                self._active.values(),
                self._prefill,
                self._decode_ready,
                self._postcommit,
                self._pending_slot_releases,
            ):
                for slot in group:
                    sid = self._slot_session_id(slot)
                    if sid:
                        excluded.add(sid)
            if self._draining is not None:
                sid = self._slot_session_id(self._draining)
                if sid:
                    excluded.add(sid)

            solo_sid = getattr(self.hooks, "suspended_solo_session_id", None)
            if callable(solo_sid):
                solo_sid = solo_sid()
            if solo_sid:
                excluded.add(str(solo_sid))
            solo_sids = getattr(self.hooks, "suspended_solo_session_ids", None)
            if callable(solo_sids):
                solo_sids = solo_sids()
            if solo_sids:
                for sid in solo_sids:
                    if sid:
                        excluded.add(str(sid))

            return frozenset(waiting_sids - excluded)

    def _admit_waiting(self, *, decode_only: bool = False) -> bool:
        """Non-HOL bounded-scan admission across the waiting queue."""
        admitted_any = False
        terminals: list[V3Slot] = []
        now = self.clock()

        with self._lock:
            capacity = self.qwen4_capacity
            serial = bool(getattr(self.hooks, "suspended_solo", False))
            rows = int(getattr(self.hooks, "suspended_solo_rows", 0) or 0) if serial else 0
            if self._serial_peer != serial or (capacity is not None and self._serial_rows != rows):
                self._serial_peer = serial
                self._serial_rows = rows if capacity is not None else 0
                self._release_epoch += 1
                # Preserve per-request soft-retry records across serial transitions;
                # only clear the separate empty-machine refusal deadline.
                self._clear_empty_pressure_deadline_locked()
                if capacity is not None:
                    self._refresh_qwen4_reservation_locked()
            self._sync_retained_extra_dense_cow_locked()
            if self._draining is not None or self._deferred_peak_bytes or self._has_pending_slot_releases_locked():
                return False
            # If the machine just became empty while soft-retried waiters remain,
            # arm a fresh empty-machine refusal deadline so owner-pump timers stay live.
            if (
                not self._active
                and not self._serial_peer
                and self._pressure_wait_deadline_s is None
                and any(
                    s.denial_kind == AdmissionDenialKind.TRANSIENT_SOFT
                    and s.request_id in self._soft_pressure_retries
                    for s in self._waiting
                )
            ):
                timeout_s = self.config.pressure_handoff_timeout_s
                self._pressure_wait_deadline_s = (
                    now + timeout_s if timeout_s > 0.0 else now
                )
            # Share the 1-due-probe-per-boundary allowance with active soft-blocked
            # decode growth when decode will run in this step.
            reserve_probe_for_decode = (
                self._has_due_soft_decode_growth_locked(now)
                and (decode_only or not self._prefill or "group" in self._round_due)
            )
            reselects = 0
            # Where the last chats in memory can make way, a refusal changes what may leave: the next one is asked for by itself.
            one_by_one = callable(getattr(self.hooks, "growth_fits", None))
            while len(self._active) < self.config.max_lanes and self._waiting:
                scanned = 0
                admitted_this_pass = False
                reselect_soft_probe = False
                scan_limit = min(len(self._waiting), max(1, int(self.config.admission_scan_limit)))

                # Check if an older held job has reached its anti-starvation threshold.
                starving_slot: V3Slot | None = None
                for candidate in self._waiting:
                    if candidate.held_at_release_epoch is not None and (
                        candidate.hol_bypass_count >= self.config.max_hol_bypass_count
                        or (now - candidate.submitted_s) >= self.config.starvation_threshold_s
                    ):
                        starving_slot = candidate
                        break

                pass_now = self.clock()
                busy_machine = bool(self._active or self._serial_peer)
                deadline_expired = (
                    not busy_machine
                    and self._pressure_wait_deadline_s is not None
                    and pass_now >= self._pressure_wait_deadline_s
                    and not self._chat_on_its_way_locked(pass_now)
                )
                selected_soft_probe_slot = self._select_due_soft_probe_slot_locked(
                    scan_limit=scan_limit,
                    check_now=pass_now,
                    starving_slot=starving_slot,
                    busy_machine=busy_machine,
                    deadline_expired=deadline_expired,
                    reserve_probe_for_decode=reserve_probe_for_decode,
                )

                skipped_earlier_held = False
                idx = 0
                while idx < len(self._waiting) and scanned < scan_limit:
                    slot = self._waiting[idx]
                    scanned += 1

                    if slot.cancel_event.is_set():
                        del self._waiting[idx]
                        self._soft_pressure_retries.pop(slot.request_id, None)
                        if slot is starving_slot:
                            starving_slot = None
                        slot.phase = RequestPhase.CANCELLED
                        slot.stop_reason = StopReason.CANCELLED
                        slot.finished_s = now
                        self.stats.cancelled += 1
                        self._record_finished_locked(slot)
                        terminals.append(slot)
                        continue

                    if self._single_chat_reads_it_locked(slot):
                        idx += 1
                        continue

                    was_same_epoch = slot.held_at_release_epoch == self._release_epoch
                    pending_transient_reprobe = False
                    busy_machine = bool(self._active or self._serial_peer)
                    soft_rec = (
                        self._soft_pressure_retries.get(slot.request_id)
                        if slot.denial_kind == AdmissionDenialKind.TRANSIENT_SOFT
                        else None
                    )
                    if soft_rec is not None:
                        if slot is not selected_soft_probe_slot or self._step_soft_probes_used >= 1:
                            # Backed off, not oldest-due, or 1-probe-per-boundary allowance spent;
                            # scan past (NO HOL stall, preserves ordinary admission priority!).
                            skipped_earlier_held = True
                            idx += 1
                            continue
                        pending_transient_reprobe = True
                    elif was_same_epoch:
                        # Static capacity failure waits for a real release-epoch change.
                        skipped_earlier_held = True
                        idx += 1
                        continue

                    # Respect anti-starvation for a long-held large request while keeping a
                    # bounded useful bypass (at most 1 active aged-bypass peer at a time)
                    # when the oldest aged head waiter remains unfundable.
                    if (
                        starving_slot is not None
                        and slot is not starving_slot
                        and slot.priority <= starving_slot.priority
                    ):
                        bypass_active = (
                            starving_slot.aged_bypass_peer_id is not None
                            and starving_slot.aged_bypass_peer_id in self._active
                        )
                        if bypass_active:
                            idx += 1
                            continue

                    # Step 1: Prefix-waiter coalescing & cache probe BEFORE allocating a lane.
                    # Use allow_create_leader=False here so an unadmitted/held waiting slot
                    # NEVER holds a leader lock while sitting in _waiting.
                    # A parked follower owns no lane or private KV. The prefix
                    # waiter checks only whether it could fit alone. The live
                    # reservation check below runs again after every wakeup.
                    ceiling = self.config.total_kv_budget_bytes
                    if slot.remaining_budget_override is not None:
                        limit = int(slot.remaining_budget_override)
                        ceiling = limit if ceiling is None else min(limit, ceiling)
                    slot_kv_bpt = self.config.kv_bytes_per_token_for_slot(
                        slot.prompt_len, slot.max_tokens, compute_mode=slot.compute_mode,
                    )
                    # The HTTP answer ceiling is often the whole served window.
                    # A live guard funds the prompt and the next write, then
                    # rechecks before growth. Keep explicit byte limits strict.
                    live_growth = (
                        capacity is not None and capacity.growth_guard is not None
                        and slot.prompt_len + slot.max_tokens <= capacity.context_rows
                        and slot.remaining_budget_override is None and slot.explicit_memory_bytes is None
                    )

                    tentative_lease_attached = False
                    needs_start = self._needs_shared_start_locked(slot)
                    if needs_start:
                        shared = slot.shared_prefix_tokens if self.config.enable_cow_prefix else 0
                        tail = slot.verify_width + 1 if live_growth else slot.max_tokens
                        private_bytes = (
                            slot.explicit_memory_bytes
                            if slot.explicit_memory_bytes is not None
                            else (slot.prompt_len - shared + tail) * slot_kv_bpt
                            + max(0, self.config.fixed_slot_bytes)
                        )

                        ticket = self.prefix_waiter.acquire(
                            slot.prefix_key,
                            request_id=slot.request_id,
                            slot_id=self._next_slot_id,
                            generation=self._generation_counter,
                            remaining_budget_bytes=ceiling,
                            required_private_bytes=private_bytes,
                            cancel_event=slot.cancel_event,
                            allow_create_leader=False,
                        )
                        if ticket is not None and ticket.role == PrefixWaitRole.REFUSED:
                            del self._waiting[idx]
                            self._soft_pressure_retries.pop(slot.request_id, None)
                            slot.phase = RequestPhase.FAILED
                            slot.stop_reason = StopReason.ERROR
                            slot.refusal = ticket.refusal
                            slot.error = ZeroBudgetRefusalError(
                                ticket.refusal
                                or PrefixWaitRefusal(
                                    reason="zero_admission_budget",
                                    request_id=slot.request_id,
                                )
                            )
                            slot.finished_s = now
                            self.stats.refused += 1
                            if ticket.refusal and ticket.refusal.reason == "zero_admission_budget":
                                self.stats.zero_budget_refusals += 1
                            self._record_finished_locked(slot)
                            terminals.append(slot)
                            if (
                                slot is selected_soft_probe_slot
                                and self._step_soft_probes_used == 0
                                and reselects < scan_limit
                            ):
                                reselect_soft_probe = True
                                break
                            continue

                        if ticket is not None and ticket.role == PrefixWaitRole.FOLLOWER:
                            # Follower parks WITHOUT holding a lane or KV reservation!
                            del self._waiting[idx]
                            self._soft_pressure_retries.pop(slot.request_id, None)
                            slot.prefix_ticket = ticket
                            self._prefix_waiting[slot.request_id] = slot
                            self._share_more_locked(slot)
                            admitted_this_pass = True
                            admitted_any = True
                            if slot is selected_soft_probe_slot:
                                break
                            continue

                        if ticket is not None and ticket.role == PrefixWaitRole.CACHE_HIT:
                            matched = (
                                ticket.lease.checkpoint.prefix_tokens
                                if ticket.lease is not None
                                else slot.shared_prefix_tokens
                            )
                            if self.config.enable_cow_prefix:
                                if self._driver_manages_cow_cursor():
                                    slot.metadata["_cow_pending_prefix_tokens"] = int(matched)
                                else:
                                    slot.prefix_matched_tokens = matched
                                    slot.prefix_restored_tokens = matched
                                    slot.prompt_tokens_done = min(slot.prompt_len, matched)
                                    slot.committed_base_offset = slot.prompt_tokens_done
                                if ticket.lease is not None:
                                    slot.cow_view = CowSlotView(
                                        slot_id=self._next_slot_id,
                                        generation=self._generation_counter,
                                        execution_profile_digest=slot.execution_profile_digest,
                                        bank_schema_version=slot.bank_schema_version,
                                        compute_mode=slot.compute_mode,
                                        kv_layout=slot.kv_layout,
                                        page_size_tokens=self.config.page_size_tokens,
                                        lease=ticket.lease,
                                        page_id_allocator=self.cow_store.allocate_private_page_id,
                                    )
                                    tentative_lease_attached = True
                            else:
                                if ticket.lease is not None:
                                    ticket.lease.release()
                                slot.metadata["_coalesced_prefix_tokens"] = int(matched)
                                slot.prefix_key = None

                    # Step 2: Physical memory admission check.
                    req_bytes = slot.estimated_required_bytes(
                        kv_bytes_per_token=slot_kv_bpt,
                        fixed_slot_bytes=self.config.fixed_slot_bytes,
                    )
                    alone_bytes = req_bytes
                    # Nobody is at work and the second is over: it goes in now or is refused.
                    last_way_out = not busy_machine and (deadline_expired or self.config.pressure_handoff_timeout_s <= 0.0)
                    if capacity is not None:
                        # Little room is left for whom the last chats made way. A short answer has to fit, or it is cut.
                        answer = min(slot.max_tokens, QWEN4_SHORT_ANSWER_ROWS) if last_way_out else 1
                        slot.reserved_tokens = capacity.reserve_rows(slot.prompt_len + slot.verify_width + max(1, answer))
                        alone_bytes = max(0 if live_growth else alone_bytes, capacity.peak([slot]))
                        active_before = list(self._active.values())
                        slots = [*active_before, slot]
                        peak = self._qwen4_peak_locked(slots)
                        guard_peak = (
                            self._qwen4_transition_peak_locked(
                                active_before,
                                slots,
                                serial=self._serial_peer,
                                serial_rows=self._serial_rows,
                                draining=self._draining,
                            )
                            if active_before
                            else peak
                        )
                        req_bytes = guard_peak - self._reserved_bytes
                    rem_budget = self.remaining_budget_bytes()
                    if ceiling is not None:
                        rem_budget = ceiling if rem_budget is None else min(ceiling, rem_budget)
                    impossible = ceiling is not None and (alone_bytes > ceiling or ceiling <= 0)
                    over_budget = (
                        (rem_budget is not None and req_bytes > rem_budget)
                        or (capacity is not None and guard_peak > capacity.budget_bytes)
                    )
                    asked = True
                    # A live check may evict idle tool prefixes. Only try it
                    # when the request can pass every static limit.
                    if capacity is not None and not impossible and not over_budget:
                        if not busy_machine and deadline_expired and self._step_soft_probes_used >= 1:
                            pressure = True
                            asked = not one_by_one
                        else:
                            if pending_transient_reprobe:
                                self._step_soft_probes_used += 1
                                self.stats.transient_soft_retries += 1
                            elif not busy_machine and deadline_expired:
                                self._step_soft_probes_used += 1
                            # Beside answers under way a newcomer waits until the longest of them could still be written to its
                            # end, and the others go on for a while. Four helpers that all came in were cut after 1,000 to 3,000 words.
                            rest = sorted((s.max_tokens - s.tokens_generated for s in slots), reverse=True) if active_before else [0]
                            later = min(rest[0], QWEN4_SOLO_GROWTH_ROWS) + sum(min(n, QWEN4_GROWTH_ROWS) for n in rest[1:])
                            pressure = not self._qwen4_growth_fits(
                                slots, guard_peak, slot, last_way_out=last_way_out, later_bytes=later * capacity.bytes_per_row,
                            )
                    else:
                        pressure = False
                    if impossible or over_budget or pressure:
                        slot.reserved_tokens = 0
                        if tentative_lease_attached:
                            if slot.cow_view is not None:
                                slot.cow_view.close()
                                slot.cow_view = None
                            slot.metadata.pop("_cow_pending_prefix_tokens", None)
                            slot.prefix_matched_tokens = 0
                            slot.prefix_restored_tokens = 0
                            slot.prompt_tokens_done = 0
                            slot.committed_base_offset = 0
                        if pressure and not impossible and not self._active and not self._serial_peer:
                            if not asked or self._record_soft_pressure_retry_locked(
                                slot,
                                empty_machine=True,
                                epoch_changed=not was_same_epoch and slot.held_at_release_epoch is not None,
                                last_asked=last_way_out or not one_by_one,
                            ):
                                skipped_earlier_held = True
                                idx += 1
                                continue
                        if impossible or (not self._active and not self._serial_peer):
                            # HARD denial: cannot fit alone on an empty machine -> structured refusal!
                            del self._waiting[idx]
                            if slot is starving_slot:
                                starving_slot = None
                            self._refuse_waiting_slot_locked(
                                slot,
                                ceiling=ceiling,
                                rem_budget=rem_budget,
                                alone_bytes=alone_bytes,
                                impossible=impossible,
                                pressure=pressure,
                                terminals=terminals,
                            )
                            if (
                                slot is selected_soft_probe_slot
                                and self._step_soft_probes_used == 0
                                and reselects < scan_limit
                            ):
                                reselect_soft_probe = True
                                break
                            continue

                        # Busy machine (active peers or suspended solo): distinguish
                        # TRANSIENT_SOFT (reprobed with bounded exponential backoff even
                        # before a peer releases) from STATIC_UNTIL_RELEASE (held until
                        # _release_epoch advances).
                        if pressure and not over_budget and not self._is_hard_pressure_refusal_locked():
                            self._record_soft_pressure_retry_locked(
                                slot,
                                empty_machine=False,
                                epoch_changed=not was_same_epoch and slot.held_at_release_epoch is not None,
                            )
                        else:
                            self._soft_pressure_retries.pop(slot.request_id, None)
                            slot.denial_kind = AdmissionDenialKind.STATIC_UNTIL_RELEASE
                            slot.held_at_release_epoch = self._release_epoch
                            slot.admission_waits += 1
                            if (
                                slot is selected_soft_probe_slot
                                and self._step_soft_probes_used == 0
                                and reselects < scan_limit
                            ):
                                reselect_soft_probe = True
                                break
                        skipped_earlier_held = True
                        idx += 1
                        continue

                    if tentative_lease_attached:
                        self.stats.prefix_matched_tokens += slot.prefix_matched_tokens
                        self.stats.prefix_restored_tokens += slot.prefix_restored_tokens

                    # Step 3: Now that physical memory is confirmed, register as prefix LEADER
                    # if this slot carries an uncached coalescing prefix.
                    if (
                        needs_start
                        and slot.prefix_key is not None
                        and slot.cow_view is None
                        and slot.prefix_matched_tokens == 0
                    ):
                        leader_ticket = self.prefix_waiter.acquire(
                            slot.prefix_key,
                            request_id=slot.request_id,
                            slot_id=self._next_slot_id,
                            generation=self._generation_counter,
                            remaining_budget_bytes=rem_budget,
                            required_private_bytes=0,
                            cancel_event=slot.cancel_event,
                            allow_create_leader=True,
                        )
                        if leader_ticket is not None and leader_ticket.role == PrefixWaitRole.LEADER:
                            slot.is_prefix_leader = True
                            slot.prefix_ticket = leader_ticket
                        elif leader_ticket is not None and leader_ticket.role == PrefixWaitRole.FOLLOWER:
                            del self._waiting[idx]
                            slot.prefix_ticket = leader_ticket
                            self._prefix_waiting[slot.request_id] = slot
                            self._share_more_locked(slot)
                            admitted_this_pass = True
                            admitted_any = True
                            continue
                        elif leader_ticket is not None and leader_ticket.role == PrefixWaitRole.CACHE_HIT:
                            matched = (
                                leader_ticket.lease.checkpoint.prefix_tokens
                                if leader_ticket.lease is not None
                                else slot.shared_prefix_tokens
                            )
                            if self.config.enable_cow_prefix:
                                if self._driver_manages_cow_cursor():
                                    slot.metadata["_cow_pending_prefix_tokens"] = int(matched)
                                else:
                                    slot.prefix_matched_tokens = matched
                                    slot.prefix_restored_tokens = matched
                                    slot.prompt_tokens_done = min(slot.prompt_len, matched)
                                    slot.committed_base_offset = slot.prompt_tokens_done
                                    self.stats.prefix_matched_tokens += matched
                                    self.stats.prefix_restored_tokens += matched
                                if leader_ticket.lease is not None:
                                    slot.cow_view = CowSlotView(
                                        slot_id=self._next_slot_id,
                                        generation=self._generation_counter,
                                        execution_profile_digest=slot.execution_profile_digest,
                                        bank_schema_version=slot.bank_schema_version,
                                        compute_mode=slot.compute_mode,
                                        kv_layout=slot.kv_layout,
                                        page_size_tokens=self.config.page_size_tokens,
                                        lease=leader_ticket.lease,
                                        page_id_allocator=self.cow_store.allocate_private_page_id,
                                    )
                            else:
                                if leader_ticket.lease is not None:
                                    leader_ticket.lease.release()
                                slot.metadata["_coalesced_prefix_tokens"] = int(matched)
                                slot.prefix_key = None

                    # Step 4: Admit slot!
                    del self._waiting[idx]
                    if skipped_earlier_held:
                        self.stats.hol_bypasses += 1
                        for held in self._waiting:
                            if held.held_at_release_epoch is not None:
                                held.hol_bypass_count += 1
                    if (
                        starving_slot is not None
                        and slot is not starving_slot
                        and slot.priority <= starving_slot.priority
                    ):
                        starving_slot.aged_bypass_peer_id = slot.request_id

                    slot.slot_id = self._next_slot_id
                    self._next_slot_id += 1
                    slot.generation = self._generation_counter
                    self._generation_counter += 1
                    slot.reserved_bytes = req_bytes
                    self._reserved_bytes += req_bytes
                    if capacity is not None:
                        slot.reserved_bytes = capacity.slot_reserved_bytes(slot)
                    slot.admitted_s = now
                    slot.held_at_release_epoch = None
                    slot.denial_kind = None
                    slot.aged_bypass_peer_id = None
                    recovered_rec = self._soft_pressure_retries.pop(slot.request_id, None)
                    # Machine is now busy (or staying busy): clear ONLY the empty-machine
                    # refusal deadline while preserving every other waiter's soft-retry state!
                    self._clear_empty_pressure_deadline_locked()
                    if recovered_rec is not None:
                        self.stats.pressure_admission_recoveries += 1
                        slot.metadata["v3_pressure_waits"] = recovered_rec[3]
                        slot.metadata["v3_pressure_wait_s"] = round(max(0.0, float(self.clock()) - recovered_rec[0]), 6)
                    if (
                        slot.cow_view is None
                        and self.config.enable_cow_prefix
                        and not _slot_cache_bypassed(slot.metadata)
                    ):
                        slot.cow_view = CowSlotView(
                            slot_id=slot.slot_id,
                            generation=slot.generation,
                            execution_profile_digest=slot.execution_profile_digest,
                            bank_schema_version=slot.bank_schema_version,
                            compute_mode=slot.compute_mode,
                            kv_layout=slot.kv_layout,
                            page_size_tokens=self.config.page_size_tokens,
                            page_id_allocator=self.cow_store.allocate_private_page_id,
                        )
                    elif slot.cow_view is not None:
                        slot.cow_view.slot_id = slot.slot_id
                        slot.cow_view.generation = slot.generation

                    self._active[slot.request_id] = slot
                    if capacity is not None:
                        self._sync_qwen4_paged_cohort_locked(admitted_slot=slot)
                        self._refresh_qwen4_reservation_locked()
                    self.stats.admitted += 1
                    self.stats.peak_active_lanes = max(
                        self.stats.peak_active_lanes,
                        len(self._active),
                    )
                    if slot.remaining_prefill_tokens == 0:
                        slot.phase = RequestPhase.DECODE_READY
                        slot.last_decode_s = now
                        self._decode_ready.append(slot)
                    else:
                        slot.phase = RequestPhase.PREFILLING
                        self._resolve_prefill_hints_locked(slot)
                        self._prefill.append(slot)
                        will_read_from = getattr(self.hooks, "will_read_from", None)
                        if callable(will_read_from):
                            unread = slot.known_uncached_tokens
                            will_read_from(slot, 0 if unread is None else slot.prompt_len - unread)
                    admitted_this_pass = True
                    admitted_any = True
                    break

                if reselect_soft_probe:
                    reselects += 1
                    continue
                if not admitted_this_pass:
                    break
            if (
                not self._active
                and not self._serial_peer
                and self._waiting
                and (
                    self._is_hard_pressure_refusal_locked()
                    or (
                        self._pressure_wait_deadline_s is not None
                        and self.clock() >= self._pressure_wait_deadline_s
                        and self._step_soft_probes_used >= 1
                        and not one_by_one
                    )
                )
            ):
                self._settle_expired_empty_pressure_waiters_locked(terminals)
            if not self._waiting:
                self._clear_empty_pressure_deadline_locked()

        # A promoted leader may be cancelled between the initial sweep and
        # admission, or refused when its full (uncached) cost becomes known.
        # The handoff can wake another writer and must run outside our lock.
        for slot in terminals:
            if slot.is_prefix_leader and slot.prefix_ticket is not None:
                self.prefix_waiter.cancel_leader(
                    slot.prefix_ticket, reason=slot.refusal.reason if slot.refusal else "leader_cancelled",
                )
        if terminals:
            self._notify_terminals(terminals)
        return admitted_any or bool(terminals)

    # ------------------------------------------------ Reading beside writers

    def _prompt_layers(self) -> Sequence[float]:
        """The layers a prompt chunk can pause after, each by its kind. One when the driver cannot pause."""
        return getattr(self.hooks, "prompt_layers", None) or (1.0,)

    def _pause_and_round_locked(self) -> tuple[float, float]:
        """How long reading may hold up the writers, and how long their round takes. Zeros when nobody writes."""
        writers = self._writers_locked()
        if not writers:
            return 0.0, 0.0
        round_s = sum(self._group_round_s if who == "group" else self._solo_round_s for who in writers)
        chats = self._chats_that_write_locked()
        at_work = chats | {str(s.metadata.get("session_id")) for s in self._prefill if not s.agent}
        watched = chats and len(at_work) < _A_CROWD_OF_CHATS
        gap, share = _WRITER_GAP_S if watched else _AGENTS_GAP_S, _READ_PER_ROUND * round_s
        if any(len(self._recent_rounds_s if who == "group" else self._recent_solo_rounds_s) < 3 for who in writers):
            share = min(gap, share)  # The first rounds record their steps, and there is no median yet.
        pause = max(gap - round_s, share)
        now = self.clock()
        waiting = len(self._prefill)
        writing = sum(self._is_decode_slot_runnable_locked(s, now) for s in self._decode_ready) + ("solo" in writers)
        if chats and chats <= {s.agent for s in self._prefill}:
            pause = max(pause, min(_AGENTS_GAP_S - round_s, _READ_FOR_OWN_AGENTS * round_s))
        elif waiting > writing > 2:  # More wait than write, and nobody watches all of them: everyone has the same claim.
            pause = max(pause, min(_AGENTS_GAP_S - round_s, round_s * waiting / writing))
        return pause, round_s

    def _chats_that_write_locked(self) -> set[str]:
        """The sessions of the writers that somebody watches: chats, not agents of one."""
        now = self.clock()
        chats = {
            str(s.metadata.get("session_id")) for s in self._decode_ready
            if not s.agent and self._is_decode_slot_runnable_locked(s, now)
        }
        if self._has_external_decode_locked() and not getattr(self.hooks, "suspended_solo_agent", False):
            chats.add(str(getattr(self.hooks, "suspended_solo_session_id", None)))
        return chats

    def read_budget_s(self, unread: int = 0) -> float:
        """Seconds of reading left before somebody else has a turn. 0: nobody waits for one.

        Writers get a round after every pause. When nobody writes, a solo prompt with ``unread``
        tokens to go still pauses for a shorter one in the group, which then reads first.
        """
        with self._lock:
            pause, _ = self._pause_and_round_locked()
            if pause > 0.0:
                return max(0.001, pause - self._read_since_round_s)
            if unread and not self._deferred_peak_bytes:
                if any(self._eff_rem_locked(slot) < unread for slot in self._readable_locked()):
                    return _WRITER_GAP_S
            return 0.0

    def writers_wait(self) -> bool:
        """Whether somebody writes, so that a reader's next pause is a round for them."""
        with self._lock:
            return self._has_any_active_decoder_locked()

    def _note_read_rate_locked(self, tokens: int, seconds: float) -> None:
        """A chunk was read without a pause. A narrow tail says little about the next one."""
        if tokens >= _MIN_READ_TOKENS and seconds > 0.0:
            self.read_costs.learn(tokens, self._prompt_layers(), seconds)

    def _read_width_locked(self, *, unread: int, kv_len: int = 0, writers: bool) -> int:
        """Most tokens the next chunk may hold when ``unread`` are left.

        Beside writers the chunk pauses between layers, so only one layer of it has to fit the
        pause, and the width that reads fastest stays affordable at any depth.
        """
        full = self.config.prefill_chunk_tokens
        profile = self.config.device_profile
        wide = min(full, _WIDE_READ_TOKENS) if profile.chip_tier == ChipTier.M5_NAX else 0
        if not writers:
            rows = max(wide, profile.prefill_chunk_tokens_for_context(0, kv_len=kv_len, requested_chunk_cap=full))
        else:
            layers = self._prompt_layers()
            pause_s, round_s = self._pause_and_round_locked()
            rows = self.read_costs.width(
                layers,
                unread=unread,
                pause_s=pause_s,
                round_s=round_s,
                narrowest=max(wide if len(layers) > 1 else 0, min(_MIN_READ_TOKENS, full)),
                widest=full,
            )
        if rows < unread < rows + wide and unread >= 2 * wide:
            rows = unread - wide  # The last chunk is wide as well. A narrow one takes the slow attention.
        return rows

    def _plan_read_tokens_locked(self, slot: V3Slot, *, writers: bool) -> int:
        """Tokens of ``slot``'s next chunk, cut at the shared-prefix boundary and outside images."""
        budget = min(
            slot.remaining_prefill_tokens,
            self._read_width_locked(
                unread=self._eff_rem_locked(slot), kv_len=slot.prompt_tokens_done, writers=writers
            ),
        )
        if budget <= 0:
            return 0
        # End exactly on a leader's shared prefix, so its followers wake at once.
        if slot.is_prefix_leader and not slot.prefix_published:
            to_boundary = slot.shared_prefix_tokens - slot.prompt_tokens_done
            if to_boundary > 0:
                budget = min(budget, to_boundary)
        img_pad_id = _resolve_slot_image_pad_id(slot)
        if img_pad_id is not None:
            end = _align_prefill_end_for_image(
                slot.prompt_ids,
                slot.prompt_tokens_done,
                slot.prompt_tokens_done + budget,
                img_pad_id,
                max_width=budget,
            )
            budget = max(1, end - slot.prompt_tokens_done)
        return budget

    def record_external_decode(self, elapsed_s: float) -> None:
        """The solo turn had its round."""
        with self._lock:
            dt = float(elapsed_s)
            if not math.isfinite(dt) or dt <= 0.0:
                return
            self._recent_solo_rounds_s.append(dt)
            self._solo_round_s = median(self._recent_solo_rounds_s)
            self._take_round_locked("solo")
            self._cow_deferred_slot_ids.clear()
            self.stats.external_decode_rounds += 1
            self.stats.external_decode_time_s += dt

    def record_external_prefill(
        self,
        elapsed_s: float,
        *,
        tokens: int = 0,
        compute_elapsed_s: float | None = None,
        non_compute_elapsed_s: float = 0.0,
        is_compile_or_io_outlier: bool = False,
    ) -> None:
        """A solo prompt read a chunk: learn its speed."""
        with self._lock:
            if is_compile_or_io_outlier or not math.isfinite(float(elapsed_s)):
                return
            seconds = (
                float(compute_elapsed_s)
                if compute_elapsed_s is not None
                else float(elapsed_s) - float(non_compute_elapsed_s)
            )
            self._note_read_rate_locked(max(0, int(tokens)), seconds)

    def peer_prefill_limit(self, unread: int = 1 << 20) -> int:
        """Widest chunk a solo prompt with ``unread`` tokens to go may read beside the group's writers. 0: any width."""
        with self._lock:
            if self._deferred_peak_bytes or not self._has_runnable_decode_locked():
                return 0
            return self._read_width_locked(unread=unread, writers=True)

    def prompts_unread(self, but: V3Slot) -> tuple[Sequence[int], ...]:
        """The prompts nobody has begun to read, except ``but``'s."""
        with self._lock:
            slots = (*self._waiting, *self._prefix_waiting.values(), *self._prefill)
            return tuple(s.prompt_ids for s in slots if s is not but and not s.prefill_chunks_run and not s.has_image_history)

    def has_waiting_read(self) -> bool:
        """Whether a prompt in the group could read now."""
        with self._lock:
            return bool(self._prefill)

    def _read_of_locked(self, slot: V3Slot) -> _ReadInFlight | None:
        """The paused chunk ``slot`` is part of."""
        return next((read for read in self._reads_in_flight if any(s is slot for s in read.slots)), None)

    def _has_runnable_decode_locked(self) -> bool:
        now = self.clock()
        return any(
            self._is_decode_slot_runnable_locked(s, now)
            for s in self._decode_ready
        )

    def _has_external_decode_locked(self) -> bool:
        """Whether a solo turn that is writing waits for this step to return."""
        explicit = getattr(self.hooks, "external_decoder_active", None)
        if explicit is not None:
            return bool(explicit)
        if not bool(getattr(self.hooks, "suspended_solo", False)):
            return False
        return int(getattr(self.hooks, "suspended_solo_unread", 0) or 0) <= 0

    def _has_any_active_decoder_locked(self) -> bool:
        return self._has_runnable_decode_locked() or self._has_external_decode_locked()

    def _writers_locked(self) -> set[str]:
        writers = {"group"} if self._has_runnable_decode_locked() else set()
        return writers | {"solo"} if self._has_external_decode_locked() else writers

    def _take_round_locked(self, who: str) -> None:
        self._round_due.discard(who)
        if not self._round_due:
            self._read_since_round_s = 0.0

    def _note_read_run_locked(self, slots: Sequence[V3Slot], dt: float, *, paused: bool, ended: bool) -> None:
        """A stretch of reading is over: the writers are owed a round if it filled the pause.

        A paused chunk did, because its next layer no longer fitted. A finished one did when it used
        half of it, and the end of a prompt when it used a quarter or had been paused on its way: its
        agent joins the writers, and no round takes longer. Otherwise the next chunk starts in the same
        pause.
        """
        if not self._has_any_active_decoder_locked():
            if ended and dt >= 0.25 * _AGENTS_GAP_S:
                self._round_due = {"group"}  # its agent is the only one who writes
            return
        left = self.read_budget_s() - dt
        self._read_since_round_s += dt
        if paused or left < (3 if ended else 1) * self._read_since_round_s:
            self._round_due = self._writers_locked()
        self.stats.max_active_decode_prefill_chunk_s = max(self.stats.max_active_decode_prefill_chunk_s, dt)
        threshold = float(self.config.prefill_stall_overrun_threshold_s)
        if threshold > 0.0 and dt > max(threshold, 1.25 * self._pause_and_round_locked()[0]):
            self.stats.prefill_stall_overruns += 1
            for slot in slots:
                slot.metadata["v3_prefill_stall_overruns"] = (
                    int(slot.metadata.get("v3_prefill_stall_overruns", 0) or 0) + 1
                )
                slot.metadata["v3_max_prefill_stall_s"] = round(
                    max(float(slot.metadata.get("v3_max_prefill_stall_s", 0.0) or 0.0), dt), 6
                )

    def _needs_shared_start_locked(self, slot: V3Slot) -> bool:
        """Whether ``slot`` waits for the reader of the start it shares with others, or becomes that reader.

        A prompt with that start saved does neither: it has nothing to gain, and it would wait
        for all the other one has left to read.
        """
        if (
            not self.config.enable_prefix_coalescing
            or slot.prefix_key is None
            or slot.is_prefix_leader
            or slot.cow_view is not None
            or slot.prefix_matched_tokens
        ):
            return False
        ask = getattr(self.hooks, "saved_prefix_tokens", None)
        slot.saved_prefix_tokens = int(ask(slot)) if callable(ask) else 0
        return slot.saved_prefix_tokens < slot.shared_prefix_tokens

    def _single_chat_reads_it_locked(self, slot: V3Slot) -> bool:
        """Whether ``slot`` waits for the chat that reads its prompt alone right now, to go on from what that one leaves.

        An agent or a second window that starts seconds after the first has rules and tools in common with it, and found
        nothing saved yet. So both read the same tokens, in turns, and both took twice as long. In turns ``slot`` would sit
        through the common part twice; so it waits while the other one has less than that left. A picture's marks can stand
        for another picture, so prompts with pictures do not wait.
        """
        prompt, unread = getattr(self.hooks, "suspended_solo_reads", None) or (None, 0)
        if prompt is None or slot.has_image_history:
            return False
        same = common_prefix_len(prompt, slot.prompt_ids)
        if same < _MIN_READ_TOKENS or 2 * same <= unread:
            return False
        ask = getattr(self.hooks, "saved_prefix_tokens", None)
        common = same - (int(ask(slot)) if callable(ask) else 0)
        return common >= _MIN_READ_TOKENS and 2 * common > unread

    def _share_more_locked(self, follower: V3Slot) -> None:
        """Let the reader of a shared start go on to where ``follower``'s prompt stops being the same.

        Requests meet at the end of the system prompt, and agents that start together have more in
        common. The driver compares what the reader leaves with every prompt before it uses it, so
        somebody with less in common just goes on from the system prompt.
        """
        leader = next(
            (s for s in self._prefill if s.is_prefix_leader and not s.prefix_published and s.prefix_key == follower.prefix_key),
            None,
        )
        if leader is None or not self._driver_manages_cow_cursor():
            return
        same = min(
            common_prefix_len(leader.prompt_ids, follower.prompt_ids), leader.prompt_len - 1, follower.prompt_len - 1
        )
        read = self._read_of_locked(leader)
        key, same = self._resolve_slot_prefix_key(
            prompt_ids=leader.prompt_ids,
            shared_prefix_tokens=same,
            media_fingerprints=leader.media_fingerprints,
            execution_profile_digest=leader.execution_profile_digest,
            bank_schema_version=leader.bank_schema_version,
            compute_mode=leader.compute_mode,
            kv_layout=leader.kv_layout,
            image_pad_token_id=_resolve_slot_image_pad_id(leader),
            has_image_history=leader.has_image_history,
            metadata=leader.metadata,
        )
        if (
            # One more stop costs the reader all the expert weights once more.
            same >= follower.shared_prefix_tokens + WEIGHTS_AS_TOKENS
            and same > leader.prompt_tokens_done + (read.tokens if read is not None else 0)
            and (leader.longer_prefix_key is None or same < leader.shared_prefix_tokens)
        ):
            leader.longer_prefix_key, leader.shared_prefix_tokens = key, same

    def _resolve_prefill_hints_locked(self, slot: V3Slot) -> None:
        """What ``slot`` has yet to read, and whether it is a quick follow-up. At its admission, or once the same prompt is saved."""
        # Its own saved chat, or the shared start that another reader has just left for it.
        matched = max(
            int(slot.prompt_tokens_done),
            slot.saved_prefix_tokens,
            int(slot.metadata.get("_coalesced_prefix_tokens") or 0),
            int(slot.metadata.get("_cow_pending_prefix_tokens") or 0),
        )
        matched = min(slot.prompt_len, matched)
        obs = slot.metadata.get("request_observability")
        obs_map = obs if isinstance(obs, Mapping) else None
        bank_bypass = bool(obs_map.get("request_session_bank_bypass")) if obs_map is not None else False
        diag = obs_map.get("request_session_prefix_diagnostic") if (obs_map is not None and not bank_bypass) else None
        diag_map = diag if isinstance(diag, Mapping) else None
        if diag_map is not None and diag_map.get("exact_prefix_match") is True:
            dm = diag_map.get("matched_prefix_len")
            if isinstance(dm, int) and not isinstance(dm, bool) and matched < dm <= slot.prompt_len:
                matched = dm
        slot.known_uncached_tokens = max(0, slot.prompt_len - matched) if matched > 0 else None

        warm = False
        if self.qwen4_capacity is not None and slot.priority == RequestPriority.NORMAL and not bank_bypass:
            short_limit = self.config.short_prefill_fast_track_tokens
            known_long = slot.known_uncached_tokens is not None and slot.known_uncached_tokens > short_limit
            if not known_long and diag_map is not None and diag_map.get("exact_prefix_match") is False:
                dm = diag_map.get("matched_prefix_len")
                matched_est = dm if isinstance(dm, int) and not isinstance(dm, bool) and dm > 0 else 0
                known_long = (slot.prompt_len - matched_est) > short_limit
            if not known_long:
                if slot.metadata.get("tool_append"):
                    warm = True
                elif obs_map is not None and obs_map.get("live_frontier_result_turn"):
                    roles = obs_map.get("request_message_roles")
                    warm = bool(
                        isinstance(roles, Sequence)
                        and not isinstance(roles, (str, bytes))
                        and roles
                        and roles[-1] in ("tool", "user")
                    )
        slot.warm_followup_hint = warm

    def _same_prompt_is_saved_locked(self, read: V3Slot) -> None:
        """All of ``read``'s prompt is in memory now. Who waits with the same one has nothing left to read, and is next."""
        ask = getattr(self.hooks, "saved_prefix_tokens", None)
        for slot in self._prefill if callable(ask) else ():
            if not slot.prefill_chunks_run and common_prefix_len(slot.prompt_ids, read.prompt_ids) == read.prompt_len:
                slot.saved_prefix_tokens = int(ask(slot))
                self._resolve_prefill_hints_locked(slot)

    def _eff_rem_locked(self, slot: V3Slot) -> int:
        """Tokens ``slot`` has yet to read. A chunk under way counts as half read, so only a much shorter prompt goes in between."""
        if slot.tokens_generated:
            return 0  # Its first word is out, only its save is left.
        left = slot.remaining_prefill_tokens
        if not slot.prefill_chunks_run and slot.known_uncached_tokens is not None:
            left = slot.known_uncached_tokens
        read = self._read_of_locked(slot)
        return left if read is None else left - min(left, read.tokens) // 2

    def _eff_prio_locked(self, slot: V3Slot) -> int:
        return (
            int(RequestPriority.FOREGROUND)
            if (not slot.prefill_chunks_run and slot.warm_followup_hint)
            else int(slot.priority)
        )

    def _pick_prefill_candidate_locked(self, candidates: Sequence[V3Slot]) -> V3Slot:
        """The prompt that reads next: the shortest one, and among equals the first that came.

        The one being read has the least left of its equals, so prompts that start together are
        read one after the other. In turns all of them would start as late as the last one.
        A long wait makes a prompt shorter, so no stream of short ones goes past it for ever. A chat
        that comes back with a few words still goes before every agent, and in turns with other chats.
        """
        if self._draining is not None and self._draining in candidates:
            return self._draining
        if self._prefill_bypass_streak >= max(1, int(self.config.max_prefill_bypass_chunks)):
            prios = [self._eff_prio_locked(s) for s in candidates]
            top_prio = max(prios)
            mixed = any(p < top_prio for p in prios)
            return min(
                candidates,
                key=lambda s: ((self._eff_prio_locked(s) == top_prio) if mixed else False, s.submitted_s, s.slot_id),
            )
        chunk = min(self.config.prefill_chunk_tokens, _WIDE_READ_TOKENS)
        now = self.clock()

        def _left(slot: V3Slot) -> int:
            if slot.warm_followup_hint and not slot.prefill_chunks_run and slot.known_uncached_tokens is None:
                return 0  # Its chat is saved somewhere. The first step finds it and says how long it is.
            return self._eff_rem_locked(slot)

        short = self.config.short_prefill_fast_track_tokens
        chat_returns = any(not s.agent and _left(s) <= short for s in candidates)

        def _score(slot: V3Slot) -> tuple[bool, int, bool, tuple[int, int], int, float, int]:
            ssd_pending = bool(
                isinstance(slot.metadata, Mapping) and slot.metadata.get("_ssd_prefetch_pending")
            )
            prio = -int(slot.priority)
            waiters = (
                self.prefix_waiter.follower_count(slot.prefix_key)
                if (slot.is_prefix_leader and not slot.prefix_published and slot.prefix_key is not None)
                else 0
            )
            eff_rem = _left(slot)
            if waiters:  # What it reads for others counts for each of them.
                eff_rem = min(eff_rem, max(0, slot.shared_prefix_tokens - slot.prompt_tokens_done) // (1 + waiters))
            eff_rem -= int(_A_SECOND_OF_WAITING * max(0.0, now - slot.submitted_s - _PATIENCE_S))
            if self.qwen4_capacity is not None:
                # Prompts that differ by a few tokens cost the same. They keep their arrival order.
                rem_key = (
                    (1, eff_rem // _MIN_READ_TOKENS)
                    if eff_rem <= chunk
                    else ((eff_rem + chunk - 1) // chunk, 0)
                )
            else:
                rem_key = (eff_rem, 0)
            behind = chat_returns and (bool(slot.agent) or (_left(slot) > short and not self._read_a_return))
            return (ssd_pending, prio, behind, rem_key, 0 if waiters > 0 else 1, slot.submitted_s, slot.slot_id)

        chosen = min(candidates, key=_score)
        self._read_a_return = not chosen.agent and _left(chosen) <= short
        return chosen

    def _count_bypass_locked(self, chosen: V3Slot, *, chosen_prio: int, was_forced: bool) -> None:
        """Count the chunks in a row that went past an older or less urgent prompt. Its turn comes after a few."""
        chosen_order = (chosen.submitted_s, chosen.slot_id)
        bypassed_other = any(
            (other.submitted_s, other.slot_id) < chosen_order or chosen_prio > self._eff_prio_locked(other)
            for other in self._prefill
            if other is not chosen and not other.is_terminal and not other.cancel_event.is_set()
        )
        self._prefill_bypass_streak = 0 if (was_forced or not bypassed_other) else self._prefill_bypass_streak + 1

    def _slot_dense_cow_handoff_fits_locked(self, slot: V3Slot) -> bool:
        if int(slot.slot_id) in self._cow_deferred_slot_ids:
            return False
        fn = getattr(self.hooks, "dense_cow_handoff_fits", None)
        if callable(fn):
            try:
                return bool(fn(slot))
            except Exception:
                return True
        return True

    def _choose_next_action(self, *, after_prefill: bool = False) -> str:
        """Choose between a stretch of reading, a decode round and a postcommit.

        While somebody writes, reading and writing alternate: one run of layers, then one round
        for the group and one for a solo turn beside it. ``read_budget_s`` prices the run.
        """
        with self._lock:
            self._next_prefill_slot = None
            if self._deferred_peak_bytes:
                return "idle"
            if self._draining is not None:
                if self._draining.phase == RequestPhase.POSTCOMMIT:
                    return "postcommit"
                if self._has_pending_slot_releases_locked():
                    return "idle"
                if self._draining.phase == RequestPhase.PREFILLING:
                    if self._draining.held_at_release_epoch == self._release_epoch:
                        return "idle"
                    self._next_prefill_slot = self._draining
                    return "prefill"
                if not self._is_decode_slot_runnable_locked(self._draining, self.clock()):
                    return "idle"
                return "decode"
            self._prefill = [s for s in self._prefill if not s.is_terminal]
            self._decode_ready = [s for s in self._decode_ready if not s.is_terminal]
            self._postcommit = deque(s for s in self._postcommit if not s.is_terminal)
            has_group = self._has_runnable_decode_locked()
            has_solo = self._has_external_decode_locked()
            for who in self._round_due - self._writers_locked():
                # A writer that left cannot take the round it was owed.
                self._take_round_locked(who)
            if not has_group and not has_solo:
                self._read_since_round_s = 0.0
            readable = self._readable_locked()
            if not readable:
                self._prefill_bypass_streak = 0
                if not has_group:
                    if any(s.cancel_event.is_set() for s in self._prefill):
                        return "prefill"
                    if any(s.cancel_event.is_set() for s in self._decode_ready):
                        return "decode"
                    return "postcommit" if self._postcommit else "idle"
                return "decode"
            if has_group and (after_prefill or "group" in self._round_due):
                return "decode"
            if "solo" in self._round_due:
                # Only the solo turn itself can take its round: hand control back to it.
                return "postcommit" if self._postcommit else "idle"
            self._next_prefill_slot = self._pick_prefill_candidate_locked(readable)
            return "prefill"

    def _readable_locked(self) -> list[V3Slot]:
        """Prompts that can read now: not cancelled, not waiting for a disk restore, and affordable."""
        live = [s for s in self._prefill if not s.cancel_event.is_set()]
        now_mono = time.monotonic()
        ready = [s for s in live if not self._slot_is_ssd_pending_locked(s, now_mono)]
        if ready or callable(getattr(self.hooks, "wait_ssd_prefetch", None)):
            live = ready
        return [
            s for s in live if self._read_of_locked(s) is not None or self._slot_dense_cow_handoff_fits_locked(s)
        ]

    def _kick_waiting_ssd_prefetches(self) -> None:
        """Non-blocking background SSD restore prefetch for waiting prefill slots."""
        prefetch_fn = getattr(self.hooks, "maybe_prefetch_ssd", None)
        if not callable(prefetch_fn):
            return
        with self._lock:
            if not self._prefill or self._draining is not None:
                return
            has_live_decode = self._has_any_active_decoder_locked()
            queued_waiters = [
                s
                for s in self._prefill
                if not s.is_terminal
                and not s.cancel_event.is_set()
                and s.prompt_tokens_done == 0
                and isinstance(s.metadata, Mapping)
                and s.metadata.get("_ssd_prefetch_waiting_queue")
            ]
            if not has_live_decode and len(self._prefill) < 2 and not queued_waiters:
                return
            has_cap = getattr(self.hooks, "has_ssd_prefetch_capacity", None)
            if callable(has_cap) and not bool(has_cap()):
                return
            has_neg_probe = getattr(self.hooks, "slot_has_cached_ssd_negative_probe", None)
            fresh_candidates = [
                s
                for s in self._prefill
                if not s.is_terminal
                and not s.cancel_event.is_set()
                and s.prompt_tokens_done == 0
                and s.prefill_chunks_run == 0
                and not _slot_is_multimodal(s)
                and s not in queued_waiters
                and not (isinstance(s.metadata, Mapping) and s.metadata.get("_ssd_prefetch_checked"))
                and not (callable(has_neg_probe) and bool(has_neg_probe(s)))
            ]
            candidates = (queued_waiters + fresh_candidates)[:4]
        for cand in candidates:
            if callable(has_cap) and not bool(has_cap()):
                break
            try:
                prefetch_fn(cand)
            except Exception:
                pass

    def _is_packable_locked(self, slot: V3Slot) -> bool:
        if slot.is_terminal or slot.cancel_event.is_set() or _slot_is_multimodal(slot):
            return False
        if self._read_of_locked(slot) is not None:
            return False
        if self._slot_is_ssd_pending_locked(slot, time.monotonic()):
            return False  # Looking it up again would only use up the pause the others read in.
        if not self._slot_dense_cow_handoff_fits_locked(slot):
            return False
        # A leader that others wait for reads alone up to the shared boundary and publishes there.
        # One without followers or an unreached boundary packs like anyone else.
        if slot.is_prefix_leader and not slot.prefix_published:
            if slot.prefix_key is not None and int(self.prefix_waiter.follower_count(slot.prefix_key)) > 0:
                return False
            if (
                self.config.enable_cow_prefix
                and 0 < slot.shared_prefix_tokens < slot.prompt_len
                and slot.prompt_tokens_done < slot.shared_prefix_tokens
            ):
                return False
        return True

    def _plan_packed_prefill_batch_locked(self, primary_slot: V3Slot, *, writers: bool) -> PackedPrefillBatch | None:
        """Let short reads share one forward, so they pay for the expert weights once and join together.

        The chosen prompt goes first, then the shortest that fit as a whole. A part of a prompt would
        hold up the others and bring its own agent no word.
        """
        if self._draining is not None or not callable(getattr(self.hooks, "prefill_packed_batch", None)):
            return None
        supports_packed = getattr(self.hooks, "supports_packed_prefill", None)
        if supports_packed is not None and not bool(
            supports_packed() if callable(supports_packed) else supports_packed
        ):
            return None
        most = _SHARED_READ_TOKENS if writers else _WIDE_READ_TOKENS
        left = most - self._eff_rem_locked(primary_slot)
        if left <= 0 or not self._is_packable_locked(primary_slot):
            return None
        width = min(most, self._read_width_locked(unread=most, kv_len=primary_slot.prompt_tokens_done, writers=writers))
        left -= most - width
        chosen = [primary_slot]
        peers = [s for s in self._prefill if s is not primary_slot and self._is_packable_locked(s)]
        for peer in sorted(
            peers, key=lambda s: (-self._eff_prio_locked(s), self._eff_rem_locked(s), s.submitted_s, s.slot_id)
        ):
            left -= self._eff_rem_locked(peer)
            if left < 0 or len(chosen) >= (16 if writers else 32):
                break
            chosen.append(peer)
        if len(chosen) < 2:
            return None
        return PackedPrefillBatch(
            slots=tuple(chosen),
            contexts=tuple(
                self._read_context_locked(s, min(max(1, s.remaining_prefill_tokens), width), len(chosen), width)
                for s in chosen
            ),
            total_token_budget=width,
            has_live_decoders=writers,
        )

    def _read_context_locked(self, slot: V3Slot, tokens: int, batch_size: int, rows: int) -> RoundContext:
        return RoundContext(
            slot_id=slot.slot_id,
            generation=slot.generation,
            request_id=slot.request_id,
            phase="prefill",
            prefill_len=slot.prompt_len,
            prefill_done=slot.prompt_tokens_done,
            request_width=tokens,
            batch_size=batch_size,
            microbatch_index=0,
            microbatch_count=1,
            microbatch_rows=rows,
            profile_digest=slot.execution_profile_digest,
            compute_mode=slot.compute_mode,
            bank_schema_version=slot.bank_schema_version,
            kv_layout=slot.kv_layout,
            rng=slot.rng,
            cancel_event=slot.cancel_event,
            cb_work_cap=self.config.device_profile.max_work_units_per_cb,
            slot_input=slot.build_round_slot_input(
                batch_size=batch_size,
                page_size_tokens=self.config.page_size_tokens,
            ),
            read_budget_s=self.read_budget_s,
            read_costs=self.read_costs,
            writers_wait=self.writers_wait,
        )

    def _next_read_locked(self) -> _ReadInFlight | None:
        """Pick who reads next: go on with its paused chunk, or plan a new one."""
        pre, self._next_prefill_slot = self._next_prefill_slot, None
        if pre is not None and pre in self._prefill and self._draining in (None, pre):
            slot = pre
        else:
            self._prefill = [s for s in self._prefill if not s.is_terminal]
            live = [s for s in self._prefill if not s.cancel_event.is_set()]
            if not live:
                return None
            affordable = [s for s in live if self._slot_dense_cow_handoff_fits_locked(s)]
            slot = self._pick_prefill_candidate_locked(affordable or live)
        if slot.is_terminal or slot.cancel_event.is_set():
            return None
        paused = self._read_of_locked(slot)
        if paused is not None:
            self._reads_in_flight.remove(paused)
            return paused
        if self._last_prefill_slot_id not in (None, slot.slot_id) and any(
            s.slot_id == self._last_prefill_slot_id for s in self._prefill
        ):
            self.stats.prefill_preemptions += 1
        self._last_prefill_slot_id = slot.slot_id
        writers = self._has_any_active_decoder_locked()
        batch = self._plan_packed_prefill_batch_locked(slot, writers=writers)
        tokens = batch.total_token_budget if batch else max(1, self._plan_read_tokens_locked(slot, writers=writers))
        slots = batch.slots if batch else (slot,)
        return _ReadInFlight(
            slots=slots,
            batch=batch,
            tokens=tokens,
            contexts=batch.contexts if batch else (self._read_context_locked(slot, tokens, 1, tokens),),
            matched_before={s.slot_id: (int(s.prefix_restored_tokens), int(s.prefix_matched_tokens)) for s in slots},
            chosen_prio=self._eff_prio_locked(slot),
            was_forced=(
                self._draining is None
                and self._prefill_bypass_streak >= max(1, int(self.config.max_prefill_bypass_chunks))
            ),
        )

    def _run_one_prefill_chunk(self) -> bool:
        """Run one stretch of reading: a whole chunk, or a few layers of one beside writers."""
        with self._lock:
            read = self._next_read_locked()
            if read is None:
                # Nothing to read, or a cancellation raced the sweep: the next step settles it.
                return any(s.cancel_event.is_set() for s in self._prefill)
        started = self.clock()
        try:
            if read.batch is not None:
                with batch_round_context_scope(read.contexts):
                    results = self.hooks.prefill_packed_batch(read.batch)
            else:
                slot, context = read.slots[0], read.contexts[0]
                with round_context_scope(context):
                    res = self.hooks.prefill_chunk(slot, token_budget=read.tokens, context=context)
                results = {int(slot.slot_id): res}
        except BaseException as exc:
            failed = V3PrefillStepResult(tokens_consumed=0, done_prefill=False, error=exc)
            results = {int(slot.slot_id): failed for slot in read.slots}
        ended = self.clock()
        dt = max(0.0, ended - started)
        if not all(res.ssd_prefetch_yield or res.cow_handoff_deferred for res in results.values()):
            done = any(res.done_prefill and res.tokens_consumed for res in results.values())
            with self._lock:
                self._note_read_run_locked(
                    [s for s in read.slots if int(s.slot_id) in results],
                    dt,
                    paused=any(res.paused for res in results.values()) or (done and read.paused),
                    ended=done,
                )
        self._settle_read(read, results, started, ended)
        return True

    def _forget_terminal_slot_locked(self, slot: V3Slot) -> None:
        """A slot that ended while the driver was still working on it. Never put it back."""
        self._remove_from_phase_queues_locked(slot)
        if int(slot.slot_id) >= 0 and slot not in self._pending_slot_releases:
            self._pending_slot_releases.append(slot)

    def _settle_read(
        self, read: _ReadInFlight, results: Mapping[int, V3PrefillStepResult], started: float, ended: float
    ) -> None:
        """Book what one stretch did for each prompt it touched.

        A prompt without a result was not reached: it stays queued and is planned again. One that
        is still in the forward keeps the read alive.
        """
        cancelled_leaders: list[PrefixWaitTicket] = []
        failed_leaders: list[tuple[PrefixWaitTicket, BaseException]] = []
        published: list[tuple[V3Slot, PrefixWaitTicket, Sequence[Any], Mapping[str, Any] | None, int]] = []
        terminals: list[V3Slot] = []
        settled_work = advanced = False
        with self._lock:
            total = computed = 0
            waited_s = 0.0
            outlier = False
            chosen, reading = read.slots[0], []
            for slot in read.slots:
                res = results.get(int(slot.slot_id))
                if res is None:
                    continue
                if res.paused:
                    reading.append(slot)
                    continue
                error = _detach_exception_traceback(res.error)
                consumed = max(0, int(res.tokens_consumed))
                if res.cow_handoff_deferred:
                    self._cow_deferred_slot_ids.add(int(slot.slot_id))
                outlier = outlier or res.is_compile_or_io_outlier
                waited_s += max(0.0, float(res.non_compute_elapsed_s or 0.0))
                restored_before, matched_before = read.matched_before[slot.slot_id]
                restored = max(0, int(slot.prefix_restored_tokens) - restored_before)
                self.stats.prefix_restored_tokens += restored
                self.stats.prefix_matched_tokens += max(0, int(slot.prefix_matched_tokens) - matched_before)
                if consumed or restored or res.done_prefill or res.first_token_emitted or res.finished:
                    settled_work = True
                slot.prompt_tokens_done = min(slot.prompt_len, slot.prompt_tokens_done + consumed)
                if res.advanced:
                    advanced = True
                    slot.prefill_chunks_run += 1
                    self.stats.prefill_chunks += 1
                if consumed:
                    total += consumed
                    computed += 1
                    self.stats.prefix_recomputed_tokens += consumed
                    if slot.cow_view is not None:
                        slot.cow_view.append_tail_tokens(consumed)
                if res.first_token_emitted and slot.first_token_s is None:
                    slot.first_token_s = ended
                    self.stats.record_ttft(slot.ttft_s or 0.0)

                if slot.is_terminal:
                    self._forget_terminal_slot_locked(slot)
                    continue
                leads = slot.is_prefix_leader and not slot.prefix_published and slot.prefix_ticket is not None
                if slot.cancel_event.is_set() or res.stop_reason == StopReason.CANCELLED:
                    slot.cancel_event.set()
                    if leads:
                        cancelled_leaders.append(slot.prefix_ticket)
                    self._release_active_slot_locked(
                        slot,
                        phase=RequestPhase.CANCELLED,
                        stop_reason=StopReason.CANCELLED,
                        now=ended,
                    )
                    terminals.append(slot)
                    continue
                if error is not None:
                    slot.error = error
                    if leads:
                        failed_leaders.append((slot.prefix_ticket, error))
                    self._release_active_slot_locked(
                        slot, phase=RequestPhase.FAILED, stop_reason=StopReason.ERROR, now=ended
                    )
                    terminals.append(slot)
                    continue
                if res.advanced and leads and slot.prompt_tokens_done >= slot.shared_prefix_tokens:
                    slot.prefix_published = True
                    epoch = self._visibility_epoch
                    self._visibility_epoch += 1
                    published.append(
                        (slot, slot.prefix_ticket, self._prefix_payloads(slot, res), res.prefix_aux_snapshot, epoch)
                    )
                if res.finished:
                    slot.stop_reason = res.stop_reason
                    self._remove_from_phase_queues_locked(slot)
                    slot.phase = RequestPhase.POSTCOMMIT
                    self._postcommit.append(slot)
                elif res.done_prefill or slot.remaining_prefill_tokens == 0:
                    self._remove_from_phase_queues_locked(slot)
                    slot.phase = RequestPhase.DECODE_READY
                    slot.last_decode_s = ended
                    self._decode_ready.append(slot)
                    self._same_prompt_is_saved_locked(slot)

            if computed >= 2:
                self.stats.packed_prefill_batches += 1
                self.stats.packed_prefill_slots += computed
                self.stats.packed_prefill_tokens += total
            if total and not outlier and not read.paused:
                self._note_read_rate_locked(total, ended - started - waited_s)
            if settled_work or terminals:
                self._cow_deferred_slot_ids.clear()
            if self._draining is None and advanced:
                self._count_bypass_locked(chosen, chosen_prio=read.chosen_prio, was_forced=read.was_forced)
            read.slots = tuple(reading)
            if reading:
                read.paused = True
                self._reads_in_flight.append(read)
            if len(reading) < len(results):
                self._sync_retained_extra_dense_cow_locked()

        if settled_work:
            progress_heartbeat.tick()
        for ticket in cancelled_leaders:
            self.prefix_waiter.cancel_leader(ticket, reason="leader_cancelled")
        for ticket, error in failed_leaders:
            self.prefix_waiter.fail_leader(ticket, error, promote_next=True)
        for slot, ticket, payloads, aux, epoch in published:
            checkpoint = self.prefix_waiter.complete_leader(
                ticket,
                page_payloads=payloads,
                page_size_tokens=self.config.page_size_tokens,
                aux_snapshot=aux,
                visibility_epoch=epoch,
                defer_coalesce_credit=self._driver_manages_cow_cursor(),
                read_key=slot.longer_prefix_key,
            )
            if checkpoint is None:
                continue
            with self._lock:
                if (
                    not slot.is_terminal
                    and slot.request_id in self._active
                    and slot.phase != RequestPhase.POSTCOMMIT
                ):
                    slot.metadata["_published_cow_lease"] = self.cow_store.acquire_lease_for_checkpoint(
                        checkpoint, slot_id=slot.slot_id, generation=slot.generation
                    )
                    slot.metadata["_published_cow_checkpoint"] = checkpoint
        if terminals:
            self._notify_terminals(terminals)

    def _prefix_payloads(self, slot: V3Slot, res: V3PrefillStepResult) -> Sequence[Any]:
        """Pages a leader publishes for its shared prefix."""
        if res.prefix_page_payloads is not None:
            return res.prefix_page_payloads
        if self._driver_manages_cow_cursor():
            # Never fabricate placeholder pages on a real driver: empty payloads wake the
            # followers without polluting the store.
            return ()
        page_size = self.config.page_size_tokens
        n_pages = (max(0, slot.shared_prefix_tokens) + page_size - 1) // page_size
        view = slot.cow_view
        return [
            view.read_page(i) if view is not None and i < view.total_page_count else bytes(page_size)
            for i in range(n_pages)
        ]

    def _set_drain_owner_locked(
        self, owner: V3Slot | None, *, resume: bool = False, checked_epoch: int | None = None
    ) -> None:
        if owner is None:
            self._drain_turn_seq = 0
            self._drain_last_turn.clear()
        elif self._draining is not None and self._draining is not owner and not self._draining.is_terminal:
            self._drain_turn_seq += 1
            self._drain_last_turn[self._draining.slot_id] = self._drain_turn_seq
        self._draining = owner
        self._drain_resume = resume if owner is not None else False
        self._drain_owner_rounds = 0
        self._drain_recheck_interval = _QWEN4_DRAIN_TURN_ROUNDS
        self._drain_check_epoch = checked_epoch if owner is not None else None

    def _has_pending_slot_releases_locked(self) -> bool:
        return any(not s.slot_release_dispatched for s in self._pending_slot_releases)

    def _qwen4_merged_slots_locked(self, slots: list[V3Slot]) -> list[V3Slot]:
        ids = getattr(self.hooks, "merged_slot_ids", None)
        if ids is not None:
            return [s for s in slots if s.slot_id in ids]
        if self._draining is not None:
            return [self._draining] if (not self._drain_resume and self._draining.phase == RequestPhase.DECODE_READY and self._draining in slots) else []
        return [s for s in slots if s.phase == RequestPhase.DECODE_READY]

    def _try_rejoin_or_rotate_drain_locked(self, ready: list[V3Slot]) -> list[V3Slot] | None:
        """Between committed drain rounds, rejoin when safe or yield a bounded compact turn."""
        epoch_changed = self._drain_check_epoch != self._release_epoch
        turn_due = self._drain_owner_rounds >= self._drain_recheck_interval
        if not epoch_changed and not turn_due:
            return None
        capacity, owner = self.qwen4_capacity, self._draining
        assert capacity is not None and owner is not None
        slots = list(self._active.values())
        merged = self._qwen4_merged_slots_locked(slots)
        detach = self._qwen4_detach_peak_locked(slots, merged)
        failed_live_peak: int | None = None
        hard_refusal = False

        # 1. Rejoin shared batching when all active slots fit together.
        if len(slots) == 1 and not self._drain_resume and not owner.needs_growth and merged == slots:
            if (solo_peak := capacity.peak(slots)) <= capacity.budget_bytes:
                self._set_drain_owner_locked(None)
                self._reserved_bytes = solo_peak
                self._retained_extra_dense_bytes = 0
                self._release_epoch += 1
                return ready
        rejoin_growing = [s for s in ready if s.needs_growth]
        prev_rows = [s.reserved_tokens for s in rejoin_growing]
        for s in rejoin_growing:
            s.reserved_tokens = max(s.reserved_tokens, capacity.reserve_rows(s.total_context_tokens + s.verify_width))
        rejoin_extra = self._retained_extra_dense_cow_bytes_locked(slots)
        rejoin_peak = capacity.peak(slots) + rejoin_extra
        need_rejoin = max(detach, rejoin_peak)
        if self._qwen4_growth_fits(slots, need_rejoin, rejoin_growing[0] if rejoin_growing else ready[0]):
            self._set_drain_owner_locked(None)
            self._reserved_bytes = rejoin_peak
            self._retained_extra_dense_bytes = rejoin_extra
            for s in rejoin_growing:
                s.reserved_bytes = capacity.slot_reserved_bytes(s)
            self._release_epoch += 1
            return ready
        for s, old in zip(rejoin_growing, prev_rows):
            s.reserved_tokens = old
        if capacity.growth_guard is not None and need_rejoin <= capacity.budget_bytes:
            failed_live_peak, hard_refusal = need_rejoin, self._is_hard_pressure_refusal_locked()
        if not turn_due:
            self._drain_check_epoch, self._drain_recheck_interval = self._release_epoch, _QWEN4_DRAIN_TURN_ROUNDS
            return None

        # 2. Sustained pressure after a full turn: rotate compactly among ready decoders only.
        if not hard_refusal and len(ready) > 1:
            peers = sorted(
                (s for s in ready if s is not owner),
                key=lambda s: (self._drain_last_turn.get(s.slot_id, 0), s.submitted_s if s.last_decode_s is None else s.last_decode_s, s.slot_id),
            )
            for cand in peers:
                old_rows = cand.reserved_tokens
                target = (
                    cand.prompt_len + cand.max_tokens + cand.verify_width if capacity.growth_guard is None
                    else (cand.total_context_tokens + cand.verify_width if cand.needs_growth else 0)
                )
                if target:
                    cand.reserved_tokens = max(old_rows, capacity.reserve_rows(target))
                need_peak = max(
                    detach,
                    capacity.peak(slots, draining=cand)
                    + self._retained_extra_dense_cow_bytes_locked(slots),
                )
                if need_peak > capacity.budget_bytes or (failed_live_peak is not None and need_peak >= failed_live_peak):
                    cand.reserved_tokens = old_rows
                    continue
                if self._qwen4_growth_fits(slots, need_peak, cand, apart=True):
                    self._set_drain_owner_locked(cand, checked_epoch=self._release_epoch)
                    cand.reserved_bytes = capacity.slot_reserved_bytes(cand)
                    cand.metadata["v3_capacity_drain"] = True
                    self._refresh_qwen4_reservation_locked()
                    return [cand]
                cand.reserved_tokens = old_rows
                if capacity.growth_guard is not None:
                    failed_live_peak = need_peak if failed_live_peak is None else min(failed_live_peak, need_peak)
                    if self._is_hard_pressure_refusal_locked():
                        break

        # 3. Neither fits: keep current safe owner and back off rechecks.
        self._drain_owner_rounds, self._drain_check_epoch = 0, self._release_epoch
        self._drain_recheck_interval = min(_QWEN4_DRAIN_MAX_RECHECK_ROUNDS, max(_QWEN4_DRAIN_TURN_ROUNDS, self._drain_recheck_interval * 2))
        return None

    def _qwen4_pre_merge_join_peak_locked(
        self, cohort: list[V3Slot]
    ) -> tuple[list[V3Slot], bool, int]:
        """Price a pre-merge decode membership change before allocating rectangular/paged KV."""
        capacity = self.qwen4_capacity
        if not isinstance(capacity, Qwen4PagedCapacity) or len(cohort) < 2:
            return [], False, 0
        active = list(self._active.values())
        if any(
            isinstance(s.metadata, dict) and bool(s.metadata.get("_qwen4_paged_cohort"))
            for s in active
        ):
            return [], True, 0
        merged_ids = getattr(self.hooks, "merged_slot_ids", None)
        if merged_ids is not None:
            merged_set = {int(i) for i in merged_ids}
            joining = [s for s in cohort if int(s.slot_id) not in merged_set]
        else:
            joining = [s for s in cohort if s.decode_rounds_run == 0]
        if not joining:
            return [], False, 0
        if not capacity._uses_paged_layout(cohort)[0]:
            # At most one of them can share a round: nobody merges.
            cohort_ids = {id(s) for s in cohort}
            join_peak = Qwen4BatchCapacity.peak(
                capacity, cohort, serial=self._serial_peer, serial_rows=self._serial_rows,
            ) + sum(capacity.slot_reserved_bytes(s) for s in active if id(s) not in cohort_ids)
            return joining, False, join_peak
        merged = self._qwen4_merged_slots_locked(active)
        join_peak = (
            self._qwen4_transition_peak_locked(
                merged,
                active,
                serial=self._serial_peer,
                serial_rows=self._serial_rows,
                draining=None,
            )
            if merged
            else self._qwen4_peak_locked(active)
        )
        return joining, True, join_peak

    def _try_grow_locked(
        self,
        growing: list[V3Slot],
        *,
        owner: V3Slot | None = None,
        detach: int = 0,
        join_cohort: list[V3Slot] | None = None,
        last_way_out: bool = False,
    ) -> bool:
        capacity = self.qwen4_capacity
        assert capacity is not None
        slots = list(self._active.values())
        previous = [s.reserved_tokens for s in growing]
        for s in growing:
            s.reserved_tokens = max(s.reserved_tokens, capacity.reserve_rows(s.total_context_tokens + s.verify_width))
        cur_extra = self._retained_extra_dense_cow_bytes_locked(slots)
        peak = (
            (capacity.peak(slots, draining=owner) + cur_extra)
            if owner is not None
            else self._qwen4_peak_locked(slots)
        )
        if owner is None and join_cohort is not None:
            _, _, join_peak = self._qwen4_pre_merge_join_peak_locked(join_cohort)
            peak = max(peak, join_peak)
        if self._qwen4_growth_fits(
            slots, max(detach, peak), owner or growing[0], apart=owner is not None, last_way_out=last_way_out
        ):
            self._reserved_bytes = peak
            self._retained_extra_dense_bytes = cur_extra
            for s in growing:
                s.reserved_bytes = capacity.slot_reserved_bytes(s)
            return True
        for s, old in zip(growing, previous):
            s.reserved_tokens = old
        return False

    def _has_pages_locked(self, streams: list[V3Slot], *, last_way_out: bool = False) -> bool:
        """Whether the pools they write in, or are about to join, have the next rows of ``streams`` already. Then they go on,
        however little memory is left: the price of a group also has room for what others still read, and for a layer that
        moves."""
        capacity, ask = self.qwen4_capacity, getattr(self.hooks, "has_pages", None)
        if capacity is None or not callable(ask):
            return False
        active = list(self._active.values())
        growing = [(s, s.reserved_tokens) for s in streams if s.needs_growth]
        for s, rows in growing:
            s.reserved_tokens = max(rows, capacity.reserve_rows(s.total_context_tokens + s.verify_width))
        peak = self._qwen4_peak_locked(active)
        if peak <= capacity.budget_bytes and ask(active, streams, last_way_out=last_way_out):
            self._reserved_bytes = max(self._reserved_bytes, peak)
            for s, _ in growing:
                s.reserved_bytes = capacity.slot_reserved_bytes(s)
            return True
        for s, rows in growing:
            s.reserved_tokens = rows
        return False

    def _who_has_pages_locked(self, cohort: list[V3Slot], writing: list[V3Slot], **how: Any) -> list[V3Slot]:
        """Those of ``cohort`` who can go on without new memory: all, or the ones already ``writing`` while newcomers wait."""
        if self._drain_resume:
            return []  # it leaves its own rows for a pool
        if self._has_pages_locked(cohort, **how):
            return cohort
        if len(writing) < len(cohort) and writing and self._has_pages_locked(writing, **how):
            self._join_waits = self._release_epoch, _QWEN4_DRAIN_TURN_ROUNDS
            return writing
        return []

    def _stop_for_memory_locked(self, slot: V3Slot) -> None:
        slot.metadata["memory_stop"] = {
            "reason": "qwen4_cache_growth_refused",
            "error_code": "insufficient_memory",
            "http_status": 507,
            "explicit_error": True,
            "requested_tokens": slot.max_tokens,
            "completion_tokens": slot.tokens_generated,
            "tokens_emitted": slot.tokens_generated,
            "pre_headers": slot.tokens_generated == 0,
        }
        self._remove_from_phase_queues_locked(slot)
        slot.stop_reason = StopReason.MEMORY_STOP
        slot.phase = RequestPhase.POSTCOMMIT
        self._postcommit.append(slot)
        self._set_drain_owner_locked(slot, resume=False, checked_epoch=self._release_epoch)

    def _qwen4_growth_peak_for_locked(self, growing: Sequence[V3Slot]) -> int:
        capacity = self.qwen4_capacity
        assert capacity is not None
        slots = list(self._active.values())
        previous = [s.reserved_tokens for s in growing]
        try:
            for s in growing:
                if s.needs_growth:
                    s.reserved_tokens = max(
                        s.reserved_tokens,
                        capacity.reserve_rows(s.total_context_tokens + s.verify_width),
                    )
            return self._qwen4_peak_locked(slots)
        finally:
            for s, old in zip(growing, previous):
                s.reserved_tokens = old

    def _park_serial_decode_slots_locked(self, parked: Sequence[V3Slot]) -> None:
        capacity = self.qwen4_capacity
        assert capacity is not None
        can_soft_retry = (
            capacity.growth_guard is not None
            and not self._is_hard_pressure_refusal_locked()
        )
        for s in parked:
            epoch_changed = (
                s.held_at_release_epoch is not None
                and s.held_at_release_epoch != self._release_epoch
            )
            if can_soft_retry and self._qwen4_growth_peak_for_locked([s]) <= capacity.budget_bytes:
                self._record_soft_pressure_retry_locked(
                    s,
                    empty_machine=False,
                    epoch_changed=epoch_changed,
                    count_admission_wait=False,
                )
            else:
                self._soft_pressure_retries.pop(s.request_id, None)
                s.denial_kind = AdmissionDenialKind.STATIC_UNTIL_RELEASE
                s.held_at_release_epoch = self._release_epoch
            s.metadata["v3_capacity_waits"] = s.metadata.get("v3_capacity_waits", 0) + 1

    def _reserve_decode_locked(self, ready: list[V3Slot]) -> list[V3Slot]:
        """Extend before verification writes. Peers pause only between committed rounds."""
        candidates = ready
        capacity = self.qwen4_capacity
        assert capacity is not None
        if self._draining is not None and self._has_pending_slot_releases_locked():
            return []
        if not self._serial_peer:
            for s in ready:
                if s.held_at_release_epoch is not None or s.request_id in self._soft_pressure_retries:
                    s.held_at_release_epoch = None
                    s.denial_kind = None
                    self._soft_pressure_retries.pop(s.request_id, None)
        else:
            now = self.clock()
            unheld_ready: list[V3Slot] = []
            soft_due_ready: list[V3Slot] = []
            for s in ready:
                if s.held_at_release_epoch is None:
                    unheld_ready.append(s)
                elif s.denial_kind == AdmissionDenialKind.TRANSIENT_SOFT:
                    if self._is_soft_retry_due_locked(s, now):
                        soft_due_ready.append(s)
                elif s.held_at_release_epoch != self._release_epoch:
                    s.held_at_release_epoch = None
                    s.denial_kind = None
                    unheld_ready.append(s)
            if (
                soft_due_ready
                and self._step_soft_probes_used < 1
                and (self._draining is None or self._draining in soft_due_ready)
            ):
                probe_slot = (
                    self._draining
                    if (self._draining is not None and self._draining in soft_due_ready)
                    else min(
                        soft_due_ready,
                        key=lambda s: (self._soft_pressure_retries[s.request_id][2], s.submitted_s, s.slot_id),
                    )
                )
                self._step_soft_probes_used += 1
                self.stats.transient_soft_retries += 1
                needs_drain_resume = probe_slot is self._draining and self._drain_resume
                if probe_slot.needs_growth or needs_drain_resume:
                    recovered = self._try_grow_locked([probe_slot])
                else:
                    slots = list(self._active.values())
                    recovered = self._qwen4_growth_fits(
                        slots, self._qwen4_peak_locked(slots), probe_slot
                    )
                if recovered:
                    if needs_drain_resume:
                        self._drain_resume = False
                    probe_slot.held_at_release_epoch = None
                    probe_slot.denial_kind = None
                    self._soft_pressure_retries.pop(probe_slot.request_id, None)
                    self.stats.pressure_admission_recoveries += 1
                    unheld_set = {id(s) for s in unheld_ready}
                    unheld_set.add(id(probe_slot))
                    unheld_ready = [s for s in ready if id(s) in unheld_set]
                else:
                    self._park_serial_decode_slots_locked([probe_slot])
            ready = unheld_ready
            if not ready:
                return []
        if self._draining is not None:
            if self._has_pending_slot_releases_locked():
                return []
            if not self._serial_peer and not self._postcommit and self._draining in ready:
                resolved = self._try_rejoin_or_rotate_drain_locked(ready)
                if resolved is not None:
                    return resolved
            ready = [s for s in ready if s is self._draining]
            # Promoting a private row also builds a width-one batch.
            growing = ready if self._drain_resume or self._draining.needs_growth else []
        else:
            growing = [s for s in ready if s.needs_growth]
        cohort = ready[: self.config.max_lanes]
        joining: list[V3Slot] = []
        cohort_uses_paged = False
        join_peak = 0
        if self._draining is None and len(cohort) >= 2:
            joining, cohort_uses_paged, join_peak = self._qwen4_pre_merge_join_peak_locked(cohort)
        newcomers = {id(s) for s in joining}
        writing = [s for s in cohort if id(s) not in newcomers]
        if not growing:
            if not joining or (
                join_peak <= self._reserved_bytes and join_peak <= capacity.budget_bytes
            ):
                return ready
            if self._join_waits[0] == self._release_epoch and self._join_waits[1] > 0 and writing:
                self._join_waits = self._release_epoch, self._join_waits[1] - 1
                return writing
            active = list(self._active.values())
            if self._qwen4_growth_fits(active, join_peak, joining[0]):
                self._reserved_bytes = max(self._reserved_bytes, join_peak)
                if cohort_uses_paged:
                    self._retained_extra_dense_bytes = (
                        self._retained_extra_dense_cow_bytes_locked(active)
                    )
                return ready
            if self._has_pages_locked(cohort):
                return ready
            # No room for the join yet: the streams that already write go on without it.
            cohort_ids = {id(s) for s in cohort}
            has_live_prefill = any(
                id(s) not in cohort_ids
                and s.remaining_prefill_tokens > 0
                and not s.cancel_event.is_set()
                for s in active
            )
            if writing and has_live_prefill:
                if len(writing) == 1:
                    return writing
                writing_ids = {id(s) for s in writing}
                writing_peak = capacity.peak(
                    writing, serial=self._serial_peer, serial_rows=self._serial_rows
                ) + sum(capacity.slot_reserved_bytes(s) for s in active if id(s) not in writing_ids)
                if writing_peak <= capacity.budget_bytes:
                    return writing
            growing = joining
        elif self._try_grow_locked(growing, join_cohort=cohort if joining else None):
            self._drain_resume = False
            return ready
        elif goes_on := self._who_has_pages_locked(cohort, writing):
            return goes_on
        if self._serial_peer:
            # Only these rows need new storage. Keep serving their peers
            # if shrinking the batch and parking those rows still fits.
            if len(growing) < len(ready) and capacity.growth_guard is not None:
                slots = list(self._active.values())
                if not self._qwen4_growth_fits(slots, self._qwen4_peak_locked(slots), growing[0]):
                    growing = ready
            self._park_serial_decode_slots_locked(growing)
            return [s for s in ready if s.held_at_release_epoch != self._release_epoch]
        if self._postcommit:
            # A finished peer already has a release queued at the end of step().
            return []
        capacity = self.qwen4_capacity
        if capacity.growth_guard is not None:
            # A parked peer may finish when even the compact owner can't
            # grow. A prefill can take over only *after* a decoder has
            # detached the old rectangle. Prefer already funded rows.
            slots = list(self._active.values())
            merged = self._qwen4_merged_slots_locked(slots)
            if self._draining is not None:
                candidates = candidates + [s for s in self._prefill if not s.cancel_event.is_set()]
            owner = min(candidates, key=lambda s: (s.needs_growth, s.reserved_tokens))
            retry = self._draining is not owner and len(self._active) > 1
            detach = self._qwen4_detach_peak_locked(slots, merged)
            if not retry or not self._try_grow_locked(
                [owner] if owner.needs_growth else [], owner=owner, detach=detach,
            ):
                if joining and writing and not any(s.needs_growth for s in writing):
                    # They have their rows, and the newcomer waits with its own. It is asked for again when somebody has left or
                    # after some rounds: every question empties the allocator's cache.
                    self._join_waits = self._release_epoch, _QWEN4_DRAIN_TURN_ROUNDS
                    return writing
                if self._try_grow_locked(growing, join_cohort=cohort if joining else None, last_way_out=True):
                    self._drain_resume = False
                    return ready
                if goes_on := self._who_has_pages_locked(cohort, writing, last_way_out=True):
                    return goes_on
                # Whoever has written nothing yet goes first. Then recover the most space; on ties stop growing rows before funded peers.
                victims = [s for s in (merged if len(merged) > 1 else self._decode_ready) if not s.is_terminal and not s.cancel_event.is_set()]
                for victim in sorted(
                    victims,
                    key=lambda s: (
                        id(s) in newcomers, s.reserved_tokens, s.needs_growth, s.total_context_tokens + s.verify_width, s is not owner,
                    ),
                    reverse=True,
                ):
                    self._stop_for_memory_locked(victim)
                    if len(merged) <= 1:
                        break
                    detach -= victim.reserved_bytes
                    if self._qwen4_growth_fits(slots, detach, victim, apart=True):
                        break
                return []
            self._set_drain_owner_locked(owner, resume=False, checked_epoch=self._release_epoch)
        else:
            owner = max(ready, key=lambda s: s.reserved_tokens)
            owner.reserved_tokens = capacity.reserve_rows(owner.prompt_len + owner.max_tokens + owner.verify_width)
            self._set_drain_owner_locked(owner, resume=False, checked_epoch=self._release_epoch)
        owner.reserved_bytes = capacity.slot_reserved_bytes(owner)
        owner.metadata["v3_capacity_drain"] = True
        self._refresh_qwen4_reservation_locked()
        return [owner] if owner.phase == RequestPhase.DECODE_READY else []

    def _run_decode_round(self) -> bool:
        with self._lock:
            self._decode_ready = [s for s in self._decode_ready if not s.is_terminal]
            ready = [s for s in self._decode_ready if not s.cancel_event.is_set() and not s.is_terminal]
            if not ready:
                return bool(self._decode_ready)  # drain raced cancellations outside this lock
            if self.qwen4_capacity is not None:
                ready = self._reserve_decode_locked(ready)
                if not ready:
                    return self._draining is not None
            # Cap total cohort to planner max_lanes; resolve eligible AR width (W=1)
            # BEFORE microbatch partitioning so B=24..64 run in one contiguous batch.
            cohort = ready[: self.config.max_lanes]
            resolve_fn = getattr(self.hooks, "resolve_decode_widths", None)
            effective_widths = resolve_fn(cohort) if callable(resolve_fn) else None
            microbatches = partition_row_microbatches(
                cohort,
                max_rows=self.config.max_rows_per_microbatch,
                device_profile=self.config.device_profile,
                page_size_tokens=self.config.page_size_tokens,
                effective_widths=effective_widths,
            )
            self.stats.cohort_histogram[len(cohort)] += 1
            if len(microbatches) > 1:
                self.stats.microbatch_splits += 1

        now_start = self.clock()
        with self._lock:
            for s in cohort:
                if s.last_decode_s is not None:
                    pause = max(0.0, now_start - s.last_decode_s)
                    if pause > self.stats.max_decode_pause_observed_s:
                        self.stats.max_decode_pause_observed_s = pause

        round_elapsed_s = 0.0
        terminals: list[V3Slot] = []

        for mb in microbatches:
            mb_start = self.clock()
            with self._lock:
                for s in mb.slots:
                    if not s.is_terminal:
                        s.phase = RequestPhase.DECODING
            try:
                with batch_round_context_scope(mb.contexts):
                    results = self.hooks.decode_microbatch(mb, contexts=mb.contexts)
            except BaseException as exc:
                mb_end = self.clock()
                _detach_exception_traceback(exc)
                with self._lock:
                    cancelled_in_mb = [
                        s for s in mb.slots if not s.is_terminal and s.cancel_event.is_set()
                    ]
                    uncancelled_in_mb = [
                        s for s in mb.slots if not s.is_terminal and not s.cancel_event.is_set()
                    ]
                    if (
                        cancelled_in_mb
                        and uncancelled_in_mb
                        and _is_single_slot_cancel_exception(exc)
                    ):
                        # Single-slot cancellation must never cascade to uncancelled peers.
                        for s in cancelled_in_mb:
                            self._release_active_slot_locked(
                                s,
                                phase=RequestPhase.CANCELLED,
                                stop_reason=StopReason.CANCELLED,
                                now=mb_end,
                            )
                            terminals.append(s)
                        for s in uncancelled_in_mb:
                            s.phase = RequestPhase.DECODE_READY
                    else:
                        # A round that stopped before anybody's rows were touched ends only whom it names.
                        ends = getattr(exc, "slot_ids", None)
                        for s in mb.slots:
                            if s.is_terminal:
                                self._remove_from_phase_queues_locked(s)
                                if (
                                    int(s.slot_id) >= 0
                                    and s not in self._pending_slot_releases
                                ):
                                    self._pending_slot_releases.append(s)
                                continue
                            if s.cancel_event.is_set():
                                self._release_active_slot_locked(
                                    s,
                                    phase=RequestPhase.CANCELLED,
                                    stop_reason=StopReason.CANCELLED,
                                    now=mb_end,
                                )
                            elif ends is not None and s.slot_id not in ends:
                                s.phase = RequestPhase.DECODE_READY
                                continue
                            else:
                                s.error = exc
                                self._release_active_slot_locked(
                                    s,
                                    phase=RequestPhase.FAILED,
                                    stop_reason=StopReason.ERROR,
                                    now=mb_end,
                                )
                            terminals.append(s)
                continue

            mb_end = self.clock()
            round_elapsed_s += max(1e-6, mb_end - mb_start)
            by_slot = {r.slot_id: r for r in results}
            mb_settled_work = False

            with self._lock:
                self.stats.microbatches_executed += 1
                self.stats.weighted_batch_sum += mb.batch_size
                self.stats.batch_histogram[mb.batch_size] += 1
                self.stats.peak_microbatch_rows = max(
                    self.stats.peak_microbatch_rows,
                    mb.total_rows,
                )
                for idx, s in enumerate(mb.slots):
                    if s.is_terminal:
                        self._remove_from_phase_queues_locked(s)
                        if (
                            int(s.slot_id) >= 0
                            and s not in self._pending_slot_releases
                        ):
                            self._pending_slot_releases.append(s)
                        continue
                    res = by_slot.get(s.slot_id)
                    if res is None and idx < len(results):
                        res = results[idx]
                    if res is None:
                        res = V3DecodeStepResult(slot_id=s.slot_id, generated_tokens=0)
                    gen = max(0, int(res.generated_tokens))
                    if gen > 0 or res.finished:
                        mb_settled_work = True
                    s.tokens_generated += gen
                    self.stats.total_tokens_generated += gen
                    s.accepted_draft_tokens += max(0, int(res.accepted_draft_tokens))
                    if res.emitted_token_ids:
                        s.emitted_tokens.extend(res.emitted_token_ids)
                    s.decode_rounds_run += 1
                    s.last_decode_s = mb_end
                    s.rng = RngCounter(
                        seed=s.rng.seed,
                        position=s.prompt_len + s.tokens_generated,
                        draw=s.rng.draw + max(1, gen),
                    )
                    if s.cow_view is not None and gen > 0:
                        s.cow_view.append_tail_tokens(gen)
                    if gen > 0 and s.first_token_s is None:
                        s.first_token_s = mb_end
                        self.stats.record_ttft(s.ttft_s or 0.0)
                    reached_max = s.max_tokens > 0 and s.tokens_generated >= s.max_tokens
                    if (
                        res.finished
                        or reached_max
                        or s.cancel_event.is_set()
                        or res.stop_reason == StopReason.CANCELLED
                    ):
                        self._remove_from_phase_queues_locked(s)
                        if s.cancel_event.is_set() or res.stop_reason == StopReason.CANCELLED:
                            s.cancel_event.set()
                            self._release_active_slot_locked(
                                s,
                                phase=RequestPhase.CANCELLED,
                                stop_reason=StopReason.CANCELLED,
                                now=mb_end,
                            )
                            terminals.append(s)
                        elif res.error is not None:
                            s.error = _detach_exception_traceback(res.error)
                            self._release_active_slot_locked(
                                s, phase=RequestPhase.FAILED, stop_reason=StopReason.ERROR, now=mb_end
                            )
                            terminals.append(s)
                        else:
                            s.stop_reason = (
                                res.stop_reason
                                if res.stop_reason != StopReason.NONE
                                else StopReason.MAX_TOKENS
                            )
                            s.phase = RequestPhase.POSTCOMMIT
                            self._postcommit.append(s)
                    else:
                        s.phase = RequestPhase.DECODE_READY

            if mb_settled_work:
                progress_heartbeat.tick()

        with self._lock:
            self.stats.decode_rounds += 1
            self.stats.total_decode_time_s += round_elapsed_s
            # One slow round, after a join or for a step that is recorded, says nothing about the next.
            self._recent_rounds_s.append(round_elapsed_s)
            self._group_round_s = median(self._recent_rounds_s)
            self._take_round_locked("group")
            self._cow_deferred_slot_ids.clear()
            if self._draining is not None and self._draining in cohort:
                self._drain_owner_rounds += 1
            self._sync_retained_extra_dense_cow_locked()

        if terminals:
            self._notify_terminals(terminals)
        return True

    def _run_one_postcommit(self) -> bool:
        with self._lock:
            if not self._postcommit:
                return False
            slot = self._postcommit.popleft()
            if slot.is_terminal:
                return True
            ctx = RoundContext(
                slot_id=slot.slot_id,
                generation=slot.generation,
                request_id=slot.request_id,
                phase="postcommit",
                prefill_len=slot.prompt_len,
                prefill_done=slot.prompt_tokens_done,
                request_width=1,
                batch_size=1,
                profile_digest=slot.execution_profile_digest,
                compute_mode=slot.compute_mode,
                bank_schema_version=slot.bank_schema_version,
                kv_layout=slot.kv_layout,
                rng=slot.rng,
                cancel_event=slot.cancel_event,
                cb_work_cap=self.config.device_profile.max_work_units_per_cb,
            )

        err: BaseException | None = None
        try:
            with round_context_scope(ctx):
                self.hooks.postcommit(slot, context=ctx)
        except BaseException as exc:
            err = _detach_exception_traceback(exc)

        now = self.clock()
        notify_slot = False
        settled_postcommit = False
        with self._lock:
            if slot.is_terminal:
                self._remove_from_phase_queues_locked(slot)
            elif err is not None:
                slot.error = err
                self._release_active_slot_locked(
                    slot,
                    phase=RequestPhase.FAILED,
                    stop_reason=StopReason.ERROR,
                    now=now,
                )
                notify_slot = True
            else:
                settled_postcommit = True
                final_stop = (
                    slot.stop_reason
                    if slot.stop_reason != StopReason.NONE
                    else StopReason.EOS
                )
                if final_stop == StopReason.MEMORY_STOP:
                    self.stats.memory_stops += 1
                self._release_active_slot_locked(
                    slot,
                    phase=RequestPhase.FINISHED,
                    stop_reason=final_stop,
                    now=now,
                )
                notify_slot = True

        if settled_postcommit:
            progress_heartbeat.tick()

        if notify_slot:
            self._notify_terminals([slot])
        return True

    def _remove_from_phase_queues_locked(self, slot: V3Slot) -> None:
        self._prefill = [s for s in self._prefill if s is not slot]
        self._decode_ready = [s for s in self._decode_ready if s is not slot]
        self._postcommit = deque(s for s in self._postcommit if s is not slot)

    def _release_active_slot_locked(
        self,
        slot: V3Slot,
        *,
        phase: RequestPhase,
        stop_reason: StopReason,
        now: float,
    ) -> None:
        self._active.pop(slot.request_id, None)
        self._soft_pressure_retries.pop(slot.request_id, None)
        self._remove_from_phase_queues_locked(slot)
        self._drain_last_turn.pop(slot.slot_id, None)
        if self._next_prefill_slot is slot:
            self._next_prefill_slot = None
        self._cow_deferred_slot_ids.clear()
        if isinstance(slot.metadata, dict):
            slot.metadata.pop("_qwen4_paged_cohort", None)
        if len(self._active) <= 1:
            for survivor in self._active.values():
                if isinstance(survivor.metadata, dict):
                    survivor.metadata.pop("_qwen4_paged_cohort", None)
        drain_rechecked = False
        if self._draining is slot:
            self._set_drain_owner_locked(None)
            # A smaller peer may have finished while the original large
            # decoder was parked. Rejoin only if its rectangle still fits.
            peers = list(self._active.values())
            guarded = self.qwen4_capacity.growth_guard is not None
            if peers and (
                # Cancellation can run off-owner. Only the owner reads
                # the live allocator, after the driver's pending releases.
                (guarded and phase != RequestPhase.FINISHED)
                or not self._qwen4_growth_fits(peers, self._qwen4_peak_locked(peers), peers[0])
            ):
                owner = min(
                    peers,
                    key=lambda s: (
                        not self._slot_dense_cow_handoff_fits_locked(s),
                        s.needs_growth,
                        s.reserved_tokens,
                    ),
                )
                owner.metadata["v3_capacity_drain"] = True
                self._set_drain_owner_locked(owner, resume=guarded, checked_epoch=None)
                drain_rechecked = not (guarded and phase != RequestPhase.FINISHED)
        if self.qwen4_capacity is not None:
            self._refresh_qwen4_reservation_locked()
            if (
                self._draining is None
                and self._active
                and self._reserved_bytes > self.qwen4_capacity.budget_bytes
            ):
                peers = list(self._active.values())
                guarded = self.qwen4_capacity.growth_guard is not None
                owner = min(
                    peers,
                    key=lambda s: (
                        not self._slot_dense_cow_handoff_fits_locked(s),
                        s.needs_growth,
                        s.reserved_tokens,
                    ),
                )
                owner.metadata["v3_capacity_drain"] = True
                self._set_drain_owner_locked(owner, resume=guarded, checked_epoch=None)
                self._refresh_qwen4_reservation_locked()
        else:
            self._reserved_bytes = max(0, self._reserved_bytes - slot.reserved_bytes)
            self._retained_extra_dense_bytes = 0
        slot.reserved_bytes = 0
        if slot.cow_view is not None:
            slot.cow_view.close()
            slot.cow_view = None
        _release_published_cow_ref(slot)
        slot.phase = phase
        slot.stop_reason = stop_reason
        slot.finished_s = now
        self._release_epoch += 1
        if drain_rechecked and self._draining is not None:
            self._drain_check_epoch = self._release_epoch
        if phase == RequestPhase.CANCELLED:
            self.stats.cancelled += 1
        elif phase == RequestPhase.FAILED:
            self.stats.failed += 1
        else:
            self.stats.completed += 1
        if (
            phase in (RequestPhase.CANCELLED, RequestPhase.FAILED)
            and int(slot.slot_id) >= 0
            and not slot.slot_release_dispatched
        ):
            self._pending_slot_releases.append(slot)
        self._record_finished_locked(slot)

    def _drain_pending_slot_releases(self) -> bool:
        """Release driver/coordinator KV state for cancelled/failed slots on the owner thread."""
        with self._lock:
            if not self._pending_slot_releases:
                return False
            # Dropping a paused chunk closes its forward, so it happens here and not where a
            # client's thread cancels the last prompt in it.
            self._reads_in_flight = [r for r in self._reads_in_flight if not all(s.is_terminal for s in r.slots)]
            pending: list[V3Slot] = []
            for slot in self._pending_slot_releases:
                if not slot.slot_release_dispatched:
                    slot.slot_release_dispatched = True
                    pending.append(slot)
            self._pending_slot_releases.clear()
        if not pending:
            return False
        def _cb_key(cb: Any) -> tuple[Any, ...]:
            func = getattr(cb, "__func__", None)
            self_obj = getattr(cb, "__self__", None)
            if func is not None and self_obj is not None:
                return ("bound", id(self_obj), id(func))
            return ("obj", id(cb))

        for slot in pending:
            called_keys: set[tuple[Any, ...]] = set()
            if callable(self._on_slot_released):
                called_keys.add(_cb_key(self._on_slot_released))
                try:
                    self._on_slot_released(slot)
                except Exception:
                    pass
            elif callable(self._release_slot_fn):
                called_keys.add(_cb_key(self._release_slot_fn))
                try:
                    self._release_slot_fn(int(slot.slot_id))
                except Exception:
                    pass
            hook_on_rel = getattr(self.hooks, "on_slot_released", None)
            hook_rel = getattr(self.hooks, "release_slot", None)
            if callable(hook_on_rel):
                if _cb_key(hook_on_rel) not in called_keys:
                    called_keys.add(_cb_key(hook_on_rel))
                    try:
                        hook_on_rel(slot)
                    except Exception:
                        pass
            elif callable(hook_rel):
                if _cb_key(hook_rel) not in called_keys:
                    called_keys.add(_cb_key(hook_rel))
                    try:
                        hook_rel(int(slot.slot_id))
                    except Exception:
                        pass
        with self._lock:
            self._sync_retained_extra_dense_cow_locked()
        return True

    def _record_finished_locked(self, slot: V3Slot) -> None:
        # A woken follower can be cancelled before it receives a lane.
        if slot.cow_view is not None:
            slot.cow_view.close()
            slot.cow_view = None
        _release_published_cow_ref(slot)
        if slot.error is not None:
            _detach_exception_traceback(slot.error)
        if isinstance(slot.metadata, dict):
            for key in _TRANSIENT_FINISHED_METADATA_KEYS:
                slot.metadata.pop(key, None)
            if slot.phase in (RequestPhase.CANCELLED, RequestPhase.FAILED):
                for key in _CANCELLED_OR_FAILED_METADATA_KEYS:
                    slot.metadata.pop(key, None)
        if slot.request_id in self._finished:
            return
        self._finished_total += 1
        self._finished[slot.request_id] = slot
        while len(self._finished) > self.max_finished_retained:
            oldest = next(iter(self._finished))
            del self._finished[oldest]

    def _notify_terminals(self, slots: Sequence[V3Slot]) -> None:
        """Deliver terminal futures & callbacks strictly outside scheduler locks."""
        for slot in slots:
            if slot.error is not None:
                _detach_exception_traceback(slot.error)
            fut = slot.future
            slot.future = None
            if fut is not None and not fut.done():
                if slot.error is not None:
                    fut.set_exception(slot.error)
                elif slot.phase == RequestPhase.CANCELLED:
                    fut.set_exception(RuntimeError(f"request {slot.request_id} cancelled"))
                else:
                    fut.set_result(slot)
            on_complete = slot.on_complete
            slot.on_complete = None
            if on_complete is not None:
                on_complete(slot)

    # ------------------------------------------------- Telemetry & Receipts

    def build_runtime_receipt(
        self,
        *,
        engine_active: bool = True,
        engine_version: str = "0.7.0",
        native_rounds: int | None = None,
        prefill_native_steps: int | None = None,
        prefill_total_steps: int = 0,
        draft_native_rounds: int = 0,
        draft_total_rounds: int = 0,
        verify_native_rounds: int | None = None,
        verify_total_rounds: int | None = None,
        decline_counters: Mapping[str, int] | None = None,
        actual_peak_bytes: int = 0,
        energy_source: EnergySource = EnergySource.UNAVAILABLE,
        energy_joules: float | None = None,
    ) -> RuntimeReceipt:
        """Populate Contract C6 ``RuntimeReceipt`` for /health, CLI, and App HUD."""
        with self._lock:
            total_rounds = self.stats.decode_rounds
            # Never fabricate native_rounds == total_rounds when site counters were not observed.
            observed_native = 0 if native_rounds is None else max(0, int(native_rounds))
            admitted_bytes = (
                self.config.storage_admission.total_projected_peak_bytes
                if self.config.storage_admission is not None
                else int(self.config.total_kv_budget_bytes or 0)
            )
            receipt_kwargs: dict[str, Any] = {
                "engine_active": engine_active,
                "engine_version": engine_version,
                "engine_api_version": NATIVE_API_VERSION,
                "compute_mode": self.config.compute_mode,
                "chip_tier": self.config.device_profile.chip_tier,
                "profile_digest": self.config.profile_digest,
                "total_rounds": total_rounds,
                "native_rounds": observed_native,
                "decline_counters": dict(decline_counters or {}),
                "admitted_bytes": admitted_bytes,
                "actual_peak_bytes": max(0, int(actual_peak_bytes)),
                "prefix_matched_tokens": self.stats.prefix_matched_tokens,
                "prefix_restored_tokens": self.stats.prefix_restored_tokens,
                "prefix_recomputed_tokens": self.stats.prefix_recomputed_tokens,
                "energy_source": energy_source,
                "energy_joules": energy_joules,
            }
            optional_stage = {
                "prefill_native_steps": (
                    None
                    if prefill_native_steps is None
                    else max(0, int(prefill_native_steps))
                ),
                "prefill_total_steps": max(0, int(prefill_total_steps)),
                "draft_native_rounds": max(0, int(draft_native_rounds)),
                "draft_total_rounds": max(0, int(draft_total_rounds)),
                "verify_native_rounds": (
                    observed_native
                    if verify_native_rounds is None
                    else max(0, int(verify_native_rounds))
                ),
                "verify_total_rounds": (
                    total_rounds
                    if verify_total_rounds is None
                    else max(0, int(verify_total_rounds))
                ),
            }
            known_fields = getattr(RuntimeReceipt, "__dataclass_fields__", {})
            for field_name, field_val in optional_stage.items():
                if field_name in known_fields:
                    receipt_kwargs[field_name] = field_val
            return RuntimeReceipt(**receipt_kwargs)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "config": self.config.to_dict(),
                "stats": self.stats.to_dict(),
                "waiting": len(self._waiting),
                "prefix_waiting": len(self._prefix_waiting),
                "active": len(self._active),
                "prefill": len(self._prefill),
                "decode_ready": len(self._decode_ready),
                "postcommit": len(self._postcommit),
                "finished": self._finished_total,
                "finished_retained": len(self._finished),
                "reserved_bytes": self._reserved_bytes,
                "qwen4_capacity_bytes_per_row": (
                    self.qwen4_capacity.bytes_per_row if self.qwen4_capacity is not None else None
                ),
                "qwen4_draining_slot": self._draining.slot_id if self._draining is not None else None,
                "qwen4_solo_reserved_rows": self._serial_rows if self._active or self._waiting else 0,
                "qwen4_deferred_peak_bytes": self._deferred_peak_bytes,
                "remaining_budget_bytes": self.remaining_budget_bytes(),
                "release_epoch": self._release_epoch,
                "prefix_waiter": self.prefix_waiter.stats(),
                "cow_prefix_store": self.cow_store.stats(),
                "active_slots": [s.to_dict() for s in self._active.values()],
            }


# ------------------------------------ W2-8 Self-Contained Server Call-Site API


class V3ServerSchedulerAdapter:
    """Clean, self-contained call-site adapter for W2-8 integration into ``openai.py``.

    Encapsulates planner-priced lane sizing, COW prefix store, prefix-waiter
    coalescing, non-HOL continuous batching, C2/C5/C6 contract generation, and
    thread-safe ``Future`` submission so ``openai.py`` needs only thin glue.
    """

    def __init__(
        self,
        *,
        config: V3SchedulerConfig,
        hooks: V3SchedulerHooks,
        model_scheduler: Any | None = None,
        cow_max_bytes: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        release_slot_fn: Callable[[int], Any] | None = None,
        on_slot_released: Callable[[V3Slot], Any] | None = None,
    ) -> None:
        self.config = config
        self.model_scheduler = model_scheduler
        self.cow_store = CowPrefixStore(max_bytes=cow_max_bytes, clock=clock)
        self.prefix_waiter = MtplxPrefixWaiter(cow_store=self.cow_store, clock=clock)
        self.scheduler = V3ContinuousScheduler(
            config=config,
            hooks=hooks,
            cow_store=self.cow_store,
            prefix_waiter=self.prefix_waiter,
            clock=clock,
            release_slot_fn=release_slot_fn,
            on_slot_released=on_slot_released,
        )
        self._pump_lock = threading.Lock()
        self._pump_scheduled = False
        self._pump_wakeup_pending = False
        self._pressure_deadline_timer: threading.Timer | None = None
        self._pressure_deadline_token = 0
        self._owner_thread_id: int | None = None
        self._pending_owner_shutdown_future: Any = None

    @classmethod
    def from_memory_plan(
        cls,
        *,
        ram_gb: int | float,
        model_profile: Any,
        context_len: int,
        hooks: V3SchedulerHooks,
        model_weights_bytes: int | None = None,
        compute_mode: Any = None,
        device_profile: DeviceWorkProfile | None = None,
        max_lanes_override: int | None = None,
        execution_profile: ExecutionProfile | None = None,
        model_scheduler: Any | None = None,
        model_id: str = "mtplx_v3",
        verify_core: str = "native_v3",
        enable_cow_prefix: bool = True,
        enable_prefix_coalescing: bool = True,
        memory_limit_bytes: int | None = None,
        explicit_limit_bytes: int | None = None,
        headless_max: bool = False,
        block_drafter_bytes: int | None = None,
        ple_pinned_metadata_bytes: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        release_slot_fn: Callable[[int], Any] | None = None,
        on_slot_released: Callable[[V3Slot], Any] | None = None,
        **planner_kwargs: Any,
    ) -> "V3ServerSchedulerAdapter":
        cfg = V3SchedulerConfig.from_memory_plan(
            ram_gb=ram_gb,
            model_profile=model_profile,
            context_len=context_len,
            model_weights_bytes=model_weights_bytes,
            compute_mode=compute_mode,
            device_profile=device_profile,
            max_lanes_override=max_lanes_override,
            execution_profile=execution_profile,
            model_id=model_id,
            verify_core=verify_core,
            enable_cow_prefix=enable_cow_prefix,
            enable_prefix_coalescing=enable_prefix_coalescing,
            memory_limit_bytes=memory_limit_bytes,
            explicit_limit_bytes=explicit_limit_bytes,
            headless_max=headless_max,
            block_drafter_bytes=block_drafter_bytes,
            ple_pinned_metadata_bytes=ple_pinned_metadata_bytes,
            **planner_kwargs,
        )
        return cls(
            config=cfg,
            hooks=hooks,
            model_scheduler=model_scheduler,
            # The copy of a beginning goes with the last agent that started from it: the saved chats have the same rows.
            # With the chats' own limit here, each kind of agent left 0.2 to 0.5 GB on the 35B until memory was critical.
            cow_max_bytes=0,
            clock=clock,
            release_slot_fn=release_slot_fn,
            on_slot_released=on_slot_released,
        )

    @property
    def max_lanes(self) -> int:
        return self.config.max_lanes

    @property
    def storage_admission(self) -> StorageAdmission | None:
        return self.config.storage_admission

    @property
    def device_profile(self) -> DeviceWorkProfile:
        return self.config.device_profile

    def submit_request(self, spec: V3RequestSpec) -> Future:
        """Submit a request from any server thread; resolves with terminal ``V3Slot``."""
        fut: Future = Future()
        slot = self.scheduler.submit(spec, future=fut)
        if not slot.is_terminal:
            self._maybe_schedule_owner_pump()
        return fut

    def cancel_request(self, request_id: str) -> bool:
        cancelled = self.scheduler.cancel(request_id)
        if cancelled:
            with self._pump_lock:
                if not self.scheduler.has_pending_work():
                    self._set_pressure_timer_locked(None)
                    return True
            self._maybe_schedule_owner_pump()
        return cancelled

    def _set_pressure_timer_locked(self, delay_s: float | None) -> None:
        self._pressure_deadline_token += 1
        timer = self._pressure_deadline_timer
        if timer is not None:
            self._pressure_deadline_timer = None
            timer.cancel()
        if delay_s is None or self.model_scheduler is None or self.scheduler._shutdown:
            return
        if self.scheduler.clock is not time.monotonic:
            return
        token = self._pressure_deadline_token

        def _fire() -> None:
            with self._pump_lock:
                if token != self._pressure_deadline_token:
                    return
                self._pressure_deadline_timer = None
                wake = not self.scheduler._shutdown and self.scheduler.has_pending_work()
            if wake:
                try:
                    self._maybe_schedule_owner_pump()
                except Exception:
                    pass

        timer = threading.Timer(max(0.005, float(delay_s)), _fire)
        timer.daemon = True
        self._pressure_deadline_timer = timer
        timer.start()

    def notify_work_available(self) -> None:
        """Wake the owner pump after external budget release or prefix completion."""
        if self.scheduler.has_pending_work():
            self._maybe_schedule_owner_pump()

    def owner_work_pending(self) -> bool:
        """Lock-free hint for token delivery. The owner rechecks at the boundary."""
        s = self.scheduler
        return bool(
            s._active or s._waiting or s._prefix_waiting or s._postcommit or s._pending_slot_releases
            or (self.model_scheduler is not None and self.model_scheduler.has_higher_priority_pending())
        )

    def pump_step(self, *, decode_only: bool = False, after_prefill: bool = False) -> bool:
        return self.scheduler.step(decode_only=decode_only, after_prefill=after_prefill)

    def record_external_decode(self, elapsed_s: float) -> None:
        self.scheduler.record_external_decode(elapsed_s)

    def record_external_prefill(
        self,
        elapsed_s: float,
        *,
        tokens: int = 0,
        compute_elapsed_s: float | None = None,
        non_compute_elapsed_s: float = 0.0,
        is_compile_or_io_outlier: bool = False,
    ) -> None:
        self.scheduler.record_external_prefill(
            elapsed_s,
            tokens=tokens,
            compute_elapsed_s=compute_elapsed_s,
            non_compute_elapsed_s=non_compute_elapsed_s,
            is_compile_or_io_outlier=is_compile_or_io_outlier,
        )

    def other_waiting_only_session_ids(
        self, exclude_session_id: str | None = None
    ) -> frozenset[str]:
        return self.scheduler.other_waiting_only_session_ids(exclude_session_id)

    def peer_prefill_limit(self, unread: int = 1 << 20) -> int:
        return self.scheduler.peer_prefill_limit(unread)

    def has_waiting_read(self) -> bool:
        return self.scheduler.has_waiting_read()

    def run_until_idle(self, *, max_steps: int = 100_000) -> int:
        return self.scheduler.run_until_idle(max_steps=max_steps)

    def _maybe_schedule_owner_pump(self) -> None:
        if self.model_scheduler is None:
            return
        submit_fg = getattr(self.model_scheduler, "submit_foreground", None)
        if not callable(submit_fg):
            return
        with self._pump_lock:
            self._set_pressure_timer_locked(None)
            self._pump_wakeup_pending = True
            if self._pump_scheduled:
                return
            self._pump_scheduled = True
            self._pump_wakeup_pending = False
        try:
            submit_fg(self._owner_pump, batch_key="v3.scheduler")
        except BaseException:
            with self._pump_lock:
                self._pump_scheduled = False
                self._pump_wakeup_pending = False
            raise

    def _owner_pump(self) -> None:
        self._owner_thread_id = threading.get_ident()
        last_step_progressed = False
        step_failed = False
        try:
            while True:
                with self._pump_lock:
                    self._pump_wakeup_pending = False
                if not self.scheduler.step():
                    last_step_progressed = False
                    with self._pump_lock:
                        if self._pump_wakeup_pending and self.scheduler.has_pending_work():
                            continue
                    break
                last_step_progressed = True
                pending = getattr(self.model_scheduler, "foreground_pending", None)
                if callable(pending) and int(pending()) > 0:
                    break
        except BaseException:
            step_failed = True
            raise
        finally:
            reschedule = False
            with self._pump_lock:
                if (
                    not step_failed
                    and (last_step_progressed or self._pump_wakeup_pending)
                    and self.scheduler.has_pending_work()
                ):
                    self._pump_wakeup_pending = False
                    reschedule = True
                else:
                    self._pump_wakeup_pending = False
                    self._pump_scheduled = False
                    if not step_failed and (delay := self.scheduler.next_pressure_retry_delay_s()) is not None:
                        self._set_pressure_timer_locked(delay)
            if reschedule:
                submit_fg = getattr(self.model_scheduler, "submit_foreground", None)
                if callable(submit_fg):
                    try:
                        submit_fg(self._owner_pump, batch_key="v3.scheduler")
                    except BaseException:
                        with self._pump_lock:
                            self._pump_scheduled = False
                            self._pump_wakeup_pending = False
                        raise
                else:
                    with self._pump_lock:
                        self._pump_scheduled = False
                        self._pump_wakeup_pending = False

    def build_runtime_receipt(self, **kwargs: Any) -> RuntimeReceipt:
        return self.scheduler.build_runtime_receipt(**kwargs)

    def health_snapshot(self) -> dict[str, Any]:
        snap = self.scheduler.snapshot()
        snap["storage_admission"] = (
            self.config.storage_admission.to_dict()
            if self.config.storage_admission is not None
            else None
        )
        return snap

    def _run_shutdown_on_owner(self) -> None:
        self._owner_thread_id = threading.get_ident()
        with self._pump_lock:
            self._set_pressure_timer_locked(None)
        self.scheduler.shutdown(drain_releases=True)

    def shutdown(self, *, timeout_s: float = 5.0) -> None:
        """Shutdown V3 scheduler, draining GPU/KV releases on the dedicated owner thread."""
        with self._pump_lock:
            self._set_pressure_timer_locked(None)
        ms = self.model_scheduler
        if ms is not None:
            submit_fg = getattr(ms, "submit_foreground", None)
            is_owner_fn = getattr(ms, "is_owner_thread", None)
            on_owner = (
                bool(is_owner_fn())
                if callable(is_owner_fn)
                else (self._owner_thread_id == threading.get_ident())
            )
            ms_shutdown = bool(getattr(ms, "_shutdown", False))
            ms_thread = getattr(ms, "_thread", None)
            ms_alive = ms_thread is None or bool(ms_thread.is_alive())
            if callable(submit_fg) and not on_owner and not ms_shutdown and ms_alive:
                self.scheduler.signal_shutdown_cancel()
                fut = None
                try:
                    fut = submit_fg(
                        self._run_shutdown_on_owner,
                        batch_key="v3.scheduler.shutdown",
                    )
                except Exception:
                    fut = None
                if fut is not None:
                    self._pending_owner_shutdown_future = fut
                    if hasattr(fut, "result"):
                        try:
                            fut.result(timeout=max(0.1, float(timeout_s)))
                            self._pending_owner_shutdown_future = None
                            return
                        except TimeoutError:
                            # Never race GPU/KV releases from a non-owner thread
                            # while an in-flight prefill/decode step is still
                            # executing on the live owner thread. Leave the
                            # queued shutdown task on the owner to drain cleanly.
                            still_alive = ms_thread is None or bool(ms_thread.is_alive())
                            if still_alive and not bool(getattr(ms, "_shutdown", False)):
                                return
                        except Exception:
                            pass
                    else:
                        return
        else:
            inline_worker = getattr(self, "_inline_pump_worker", None)
            if inline_worker is not None:
                q_work, worker_thread = inline_worker
                if (
                    worker_thread is not None
                    and worker_thread.is_alive()
                    and threading.current_thread() is not worker_thread
                ):
                    self.scheduler.signal_shutdown_cancel()
                    done_ev = threading.Event()
                    box: dict[str, Any] = {}
                    queued = False
                    try:
                        q_work.put((self._run_shutdown_on_owner, done_ev, box))
                        queued = True
                    except Exception:
                        queued = False
                    if queued:
                        if done_ev.wait(timeout=max(0.1, float(timeout_s))):
                            return
                        if worker_thread.is_alive():
                            return
        self.scheduler.shutdown(drain_releases=True)


# ------------------------------ Hybrid GDN + QSA + PLE Concurrent Coordinator


@dataclass
class Qwen4SlotExecutionState:
    """Isolated per-slot runtime state for concurrent Qwen4 / Flash-Next batching.

    Each active concurrent request owns its own ``kv_len``, ``pos_start``,
    hybrid GDN recurrent state, QSA key/value/pooled cache, and PLE n-gram /
    short-conv state so ``B = 2, 4, 8, 16`` users share one 3B active weight
    read per decode/verify step without any cross-slot state contamination.
    """

    slot_id: int
    request_id: str
    prompt_len: int
    verify_width: int = 1
    kv_len: int = 0
    pos_start: int = 0
    prompt_tokens_done: int = 0
    prefill_done: bool = False
    gdn_state: Any = None
    qsa_cache: Any = None
    ple_conv_state: Any = None
    ple_ngram_hist: Any = None
    emitted_tokens: list[int] = field(default_factory=list)
    rollback_count: int = 0
    decode_steps: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def snapshot_offsets(self) -> tuple[int, int]:
        return (self.kv_len, self.pos_start)

    def rollback_to(self, *, kv_len: int, pos_start: int) -> None:
        self.kv_len = max(0, int(kv_len))
        self.pos_start = max(0, int(pos_start))
        self.rollback_count += 1


class Qwen4ConcurrentBatchCoordinator:
    """``V3SchedulerHooks`` coordinator bridging ``V3ServerSchedulerAdapter`` to batched hybrid decode.

    Executes chunked prefill per slot and exact-width ``B = 1..16`` shared-weight
    decode/verify microbatches across concurrent slots with ragged ``kv_len`` and
    ``pos_start``, isolated per-slot GDN/QSA/PLE state, and per-slot speculative
    rollback isolation.

    Pure stdlib: callers inject model/runtime callables (``prefill_fn``,
    ``batched_decode_fn``, optional ``alloc_slot_state_fn`` / ``free_slot_state_fn`` /
    ``rollback_slot_fn``) so both production MLX runtimes and unit tests bind
    cleanly without importing MLX at module load.
    """

    def __init__(
        self,
        *,
        prefill_fn: Callable[[Qwen4SlotExecutionState, V3Slot, int, RoundContext], V3PrefillStepResult],
        batched_decode_fn: Callable[
            [tuple[Qwen4SlotExecutionState, ...], MicrobatchPlan, tuple[RoundContext, ...]],
            list[V3DecodeStepResult],
        ],
        prefill_packed_fn: Callable[
            [tuple[tuple[Qwen4SlotExecutionState, V3Slot, RoundContext], ...], PackedPrefillBatch],
            dict[int, V3PrefillStepResult],
        ]
        | None = None,
        alloc_slot_state_fn: Callable[[V3Slot], Qwen4SlotExecutionState] | None = None,
        free_slot_state_fn: Callable[[Qwen4SlotExecutionState], None] | None = None,
        rollback_slot_fn: Callable[[Qwen4SlotExecutionState, int], None] | None = None,
    ) -> None:
        self._prefill_fn = prefill_fn
        self._batched_decode_fn = batched_decode_fn
        self._prefill_packed_fn = prefill_packed_fn
        self._alloc_slot_state_fn = alloc_slot_state_fn
        self._free_slot_state_fn = free_slot_state_fn
        self._rollback_slot_fn = rollback_slot_fn
        self._lock = threading.RLock()
        self._slot_states: dict[int, Qwen4SlotExecutionState] = {}
        self.prefill_calls: int = 0
        self.packed_prefill_calls: int = 0
        self.shared_weight_steps: int = 0
        self.total_user_tokens: int = 0
        self.effective_weight_reads_saved: int = 0
        self.batch_size_histogram: Counter[int] = Counter()
        self.postcommits: int = 0
        self.rollbacks_applied: int = 0

    def _get_or_alloc_state(self, slot: V3Slot) -> Qwen4SlotExecutionState:
        with self._lock:
            state = self._slot_states.get(slot.slot_id)
            if state is not None:
                return state
            if self._alloc_slot_state_fn is not None:
                state = self._alloc_slot_state_fn(slot)
            else:
                state = Qwen4SlotExecutionState(
                    slot_id=slot.slot_id,
                    request_id=slot.request_id,
                    prompt_len=slot.prompt_len,
                    verify_width=max(1, int(slot.verify_width)),
                    kv_len=slot.prompt_tokens_done,
                    pos_start=slot.prompt_tokens_done,
                    prompt_tokens_done=slot.prompt_tokens_done,
                )
            self._slot_states[slot.slot_id] = state
            return state

    def get_slot_state(self, slot_id: int) -> Qwen4SlotExecutionState | None:
        with self._lock:
            return self._slot_states.get(int(slot_id))

    def active_slot_ids(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(sorted(self._slot_states.keys()))

    @property
    def merged_slot_ids(self) -> tuple[int, ...] | None:
        owner = getattr(self._batched_decode_fn, "__self__", None)
        ids = getattr(owner, "_active_slot_ids", None)
        return tuple(ids) if ids is not None else None

    def resolve_decode_widths(self, cohort: Sequence[V3Slot]) -> dict[int, int] | None:
        owner = getattr(self._batched_decode_fn, "__self__", None)
        resolve_fn = getattr(owner, "resolve_decode_widths", None)
        if callable(resolve_fn):
            return resolve_fn(cohort)
        return None

    def prefill_chunk(
        self,
        slot: V3Slot,
        *,
        token_budget: int,
        context: RoundContext,
    ) -> V3PrefillStepResult:
        state = self._get_or_alloc_state(slot)
        # Sync COW restored prefix offsets if prefix waiter advanced prompt_tokens_done.
        if slot.prompt_tokens_done > state.prompt_tokens_done:
            state.prompt_tokens_done = slot.prompt_tokens_done
            state.kv_len = max(state.kv_len, slot.prompt_tokens_done)
            state.pos_start = max(state.pos_start, slot.prompt_tokens_done)

        res = self._prefill_fn(state, slot, int(token_budget), context)
        if res.paused:
            return res
        consumed = max(0, int(res.tokens_consumed))
        with self._lock:
            self.prefill_calls += 1
            state.prompt_tokens_done = min(state.prompt_len, state.prompt_tokens_done + consumed)
            state.kv_len += consumed
            state.pos_start = state.kv_len
            if res.done_prefill or state.prompt_tokens_done >= state.prompt_len:
                state.prefill_done = True
        return res

    @property
    def supports_packed_prefill(self) -> bool:
        return self._prefill_packed_fn is not None

    def maybe_prefetch_ssd(self, slot: V3Slot) -> bool:
        owner = getattr(self._prefill_fn, "__self__", None)
        fn = getattr(owner, "maybe_prefetch_ssd", None)
        if callable(fn):
            return bool(fn(slot))
        return False

    def wait_ssd_prefetch(self, timeout_s: float = 0.05) -> bool:
        owner = getattr(self._prefill_fn, "__self__", None)
        fn = getattr(owner, "wait_ssd_prefetch", None)
        if callable(fn):
            return bool(fn(timeout_s))
        return False

    def has_ssd_prefetch_capacity(self) -> bool:
        owner = getattr(self._prefill_fn, "__self__", None)
        fn = getattr(owner, "has_ssd_prefetch_capacity", None)
        if callable(fn):
            return bool(fn())
        return True

    def slot_has_cached_ssd_negative_probe(self, slot: V3Slot) -> bool:
        owner = getattr(self._prefill_fn, "__self__", None)
        fn = getattr(owner, "slot_has_cached_ssd_negative_probe", None)
        if callable(fn):
            return bool(fn(slot))
        return False

    def dense_cow_handoff_fits(self, slot: V3Slot) -> bool:
        owner = getattr(self._prefill_fn, "__self__", None)
        fn = getattr(owner, "dense_cow_handoff_fits", None)
        if callable(fn):
            return bool(fn(slot))
        return True

    def retained_extra_dense_cow_rows(self) -> int:
        owner = getattr(self._prefill_fn, "__self__", None)
        fn = getattr(owner, "retained_extra_dense_cow_rows", None)
        if callable(fn):
            return max(0, int(fn() or 0))
        return 0

    def prefill_packed_batch(
        self,
        batch: PackedPrefillBatch,
    ) -> dict[int, V3PrefillStepResult]:
        """What this stretch did for each prompt it touched."""
        if self._prefill_packed_fn is None:
            s0 = batch.slots[0]
            c0 = batch.contexts[0]
            return {
                int(s0.slot_id): self.prefill_chunk(
                    s0, token_budget=batch.total_token_budget, context=c0
                )
            }
        entries = batch.in_flight.get("entries")
        if entries is None:
            # Once per read. A prompt that is cancelled while the read is paused has given its
            # state back, and must not get a new one that nobody would release.
            entries = batch.in_flight["entries"] = []
            for slot, ctx in zip(batch.slots, batch.contexts):
                st = self._get_or_alloc_state(slot)
                if slot.prompt_tokens_done > st.prompt_tokens_done:
                    st.prompt_tokens_done = slot.prompt_tokens_done
                    st.kv_len = max(st.kv_len, slot.prompt_tokens_done)
                    st.pos_start = max(st.pos_start, slot.prompt_tokens_done)
                entries.append((st, slot, ctx))

        results = self._prefill_packed_fn(tuple(entries), batch)
        n_computed = 0
        with self._lock:
            if any(res.advanced for res in results.values()):
                self.prefill_calls += 1
                self.packed_prefill_calls += 1
            for st, slot, _ctx in entries:
                res = results.get(int(slot.slot_id))
                if res is None or res.paused:
                    continue
                if slot.prompt_tokens_done > st.prompt_tokens_done:
                    st.prompt_tokens_done = slot.prompt_tokens_done
                    st.kv_len = max(st.kv_len, slot.prompt_tokens_done)
                    st.pos_start = max(st.pos_start, slot.prompt_tokens_done)
                consumed = max(0, int(res.tokens_consumed))
                if consumed > 0:
                    n_computed += 1
                st.prompt_tokens_done = min(st.prompt_len, st.prompt_tokens_done + consumed)
                st.kv_len += consumed
                st.pos_start = st.kv_len
                if res.done_prefill or st.prompt_tokens_done >= st.prompt_len:
                    st.prefill_done = True
            if n_computed > 1:
                self.effective_weight_reads_saved += n_computed - 1
        return results

    def decode_microbatch(
        self,
        microbatch: MicrobatchPlan,
        *,
        contexts: tuple[RoundContext, ...],
    ) -> list[V3DecodeStepResult]:
        states = tuple(self._get_or_alloc_state(s) for s in microbatch.slots)
        pre_offsets = {st.slot_id: st.snapshot_offsets() for st in states}

        results = self._batched_decode_fn(states, microbatch, contexts)
        by_slot = {r.slot_id: r for r in results}
        batch_b = len(states)

        with self._lock:
            self.shared_weight_steps += 1
            self.batch_size_histogram[batch_b] += 1
            if batch_b > 1:
                # 1 shared weight read serves all B users instead of B serial reads.
                self.effective_weight_reads_saved += batch_b - 1
            for idx, st in enumerate(states):
                res = by_slot.get(st.slot_id)
                if res is None and idx < len(results):
                    res = results[idx]
                if res is None:
                    continue
                gen = max(0, int(res.generated_tokens))
                st.decode_steps += 1
                self.total_user_tokens += gen
                if res.emitted_token_ids:
                    st.emitted_tokens.extend(res.emitted_token_ids)
                if res.commit is not None and res.commit.undo_required:
                    prev_kv, _ = pre_offsets[st.slot_id]
                    target_kv = (
                        int(res.commit.committed_offset_after)
                        if int(res.commit.committed_offset_after) > 0
                        else (prev_kv + gen)
                    )
                    rejected = max(1, st.verify_width - len(res.commit.path_row_indices))
                    st.rollback_to(kv_len=target_kv, pos_start=target_kv)
                    self.rollbacks_applied += 1
                    if self._rollback_slot_fn is not None:
                        self._rollback_slot_fn(st, rejected)
                else:
                    if res.commit is not None and int(res.commit.committed_offset_after) > 0:
                        target_kv = int(res.commit.committed_offset_after)
                    else:
                        target_kv = pre_offsets[st.slot_id][0] + gen
                    st.kv_len = target_kv
                    st.pos_start = target_kv
        return results

    def postcommit(self, slot: V3Slot, *, context: RoundContext) -> None:
        self.release_slot(slot.slot_id)
        with self._lock:
            self.postcommits += 1

    def release_slot(self, slot_id: int) -> bool:
        sid = int(slot_id)
        with self._lock:
            state = self._slot_states.pop(sid, None)
        if state is None:
            owner = getattr(self._prefill_fn, "__self__", None)
            owner_rel = getattr(owner, "release_slot", None)
            if callable(owner_rel):
                return bool(owner_rel(sid))
            return False
        try:
            if self._free_slot_state_fn is not None:
                self._free_slot_state_fn(state)
        finally:
            state.gdn_state = None
            state.qsa_cache = None
            state.ple_conv_state = None
            state.ple_ngram_hist = None
            state.extra.clear()
        return True

    def stats(self) -> dict[str, Any]:
        with self._lock:
            mean_b = (
                sum(b * c for b, c in self.batch_size_histogram.items())
                / float(self.shared_weight_steps)
                if self.shared_weight_steps > 0
                else 0.0
            )
            return {
                "active_slots": len(self._slot_states),
                "prefill_calls": self.prefill_calls,
                "shared_weight_steps": self.shared_weight_steps,
                "total_user_tokens": self.total_user_tokens,
                "effective_weight_reads_saved": self.effective_weight_reads_saved,
                "mean_batch_size": round(mean_b, 4),
                "batch_size_histogram": {
                    str(k): v for k, v in sorted(self.batch_size_histogram.items())
                },
                "rollbacks_applied": self.rollbacks_applied,
                "postcommits": self.postcommits,
            }


__all__ = [
    "AdmissionDenialKind",
    "DEFAULT_MIN_COALESCE_PREFIX_TOKENS",
    "DEFAULT_PREFILL_STALL_OVERRUN_THRESHOLD_S",
    "DEFAULT_SHORT_PREFILL_FAST_TRACK_TOKENS",
    "DEFAULT_TARGET_CB_MS",
    "DeviceWorkProfile",
    "MAX_MICROBATCH_ROWS",
    "MicrobatchPlan",
    "Qwen4ConcurrentBatchCoordinator",
    "Qwen4SlotExecutionState",
    "RoundContext",
    "V3AdmissionRefusalError",
    "V3ContinuousScheduler",
    "V3DecodeStepResult",
    "V3PrefillStepResult",
    "V3RequestSpec",
    "V3SchedulerConfig",
    "V3SchedulerHooks",
    "V3SchedulerStats",
    "V3ServerSchedulerAdapter",
    "V3Slot",
    "batch_round_context_scope",
    "current_batch_contexts",
    "current_prefill_len",
    "current_request_width",
    "current_round_context",
    "detect_device_work_profile",
    "device_work_profile_for_chip",
    "partition_row_microbatches",
    "round_context_scope",
]
