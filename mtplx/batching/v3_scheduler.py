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
  hold epoch, never a global queue stall), anti-starvation reservation, chunked
  prefill preemption with Shortest-Remaining-Prefill (SRPT) + Deficit
  Round-Robin (DRR) fairness, and bounded decode-pause interleaving.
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
from functools import lru_cache
import inspect
import math
import re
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
from .admission import (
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
#: Default maximum decode pause before decoding preempts prefill chunks.
DEFAULT_MAX_DECODE_PAUSE_S: float = 0.12
#: Default short-prefill fast-track threshold (tokens).
DEFAULT_SHORT_PREFILL_FAST_TRACK_TOKENS: int = 1024
#: Default per-chunk token cap while active decoders are waiting (prevents 250-750 ms hitches).
DEFAULT_ACTIVE_DECODE_PREFILL_CHUNK_TOKENS: int = 512
#: Default target stall budget per prefill chunk while any decoder is active (<= 35-50 ms).
DEFAULT_ACTIVE_DECODE_TARGET_STALL_S: float = 0.040
#: Minimum adaptive prefill chunk floor while decoders are active (below 64 so slow prompts stay <= 50 ms).
DEFAULT_ACTIVE_DECODE_MIN_PREFILL_CHUNK_TOKENS: int = 16
#: Sparse MoE active-decode prefill floor: below 128 tokens a routed MoE forward still
#: reads most expert weights (~50 ms fixed floor), slashing prefill throughput ~10-17x
#: without lowering stall below the hardware floor.
DEFAULT_MOE_ACTIVE_DECODE_MIN_PREFILL_CHUNK_TOKENS: int = 128
#: Sparse MoE active-decode chunk cap (bounds single-chunk + GDN checkpoint well below 250 ms).
DEFAULT_MOE_ACTIVE_DECODE_PREFILL_CHUNK_TOKENS: int = 320
#: Sparse MoE active-decode target stall (s) clearing the ~50-60 ms expert weight floor.
DEFAULT_MOE_ACTIVE_DECODE_TARGET_STALL_S: float = 0.145
#: Smooth-stream decode pacing when a lone long cold MoE prefill chunk exceeds the 80 ms gap
#: budget (23 rounds => <4.5% prefill gaps even with fencepost & round-time jitter, keeping p95 <= 80 ms).
_SMOOTH_STREAM_DECODE_ROUNDS: int = 23
_SMOOTH_STREAM_GAP_THRESHOLD_S: float = 0.080
_SMOOTH_STREAM_MAX_DECODE_ROUND_S: float = 0.045
#: Upper smooth-debt cap (s) so 20-45 ms solo decoders still keep p95 <= 80 ms while
#: a stalled external owner wakes within <= 1.0 s.
_SMOOTH_STREAM_MAX_DEBT_S: float = 0.90
#: Proportional multi-prefiller GPU time-share cap (preserves steady decode progress).
_MAX_PROPORTIONAL_PREFILL_TIME_SHARE: float = 0.80
#: Combined stall budget (prefill + restore margin + wide decode round) on sparse
#: MoE when decode rounds are wide, leaving >=20 ms hardware headroom below 250 ms.
_WIDE_DECODE_COMBINED_STALL_BUDGET_S: float = 0.225
#: Burst packed-prefill step ceiling (s) for wide concurrent waves (B > 24 with
#: >= 4 waiting prefillers): pays ONE shared ~50 ms MoE weight-read floor across
#: 1,024-2,048 packed tokens (~180-320 ms) instead of 8-16 serial B=1 chunks.
_BURST_PACKED_STEP_BUDGET_S: float = 0.320
_BURST_PACKED_MIN_WAITING: int = 4
_BURST_PACKED_WIDE_CONCURRENCY: int = 24
_WIDE_DECODE_MIN_DECODERS: int = 8
_WIDE_DECODE_MIN_ROUND_S: float = 0.055
_WIDE_DECODE_DEFAULT_RESTORE_MARGIN_S: float = 0.050
_WIDE_DECODE_MAX_RESTORE_MARGIN_S: float = 0.120
_WIDE_DECODE_DEFAULT_MOE_FIXED_FLOOR_S: float = 0.050
#: Combined pause ceiling (active decode round + partial warm restore + first
#: suffix chunk) above which a partial warm restore yields once before suffix compute.
_WARM_RESTORE_YIELD_BUDGET_S: float = 0.230
#: Skip restore-yield when the restore itself took <= 10 ms (e.g. pointer/COW attach).
_WARM_RESTORE_MIN_YIELD_ELAPSED_S: float = 0.010
#: Threshold above which an active-decode prefill chunk is reported as a stall overrun.
DEFAULT_PREFILL_STALL_OVERRUN_THRESHOLD_S: float = 0.050
#: Bounded multiplier above max_decode_pause_s for proportional slow-chunk debt repayment.
DEFAULT_MAX_DECODE_DEBT_MULT: float = 4.0
#: Bounded decode-round turn before a draining Qwen4 owner rechecks rejoin or yields compactly.
_QWEN4_DRAIN_TURN_ROUNDS: int = 32
_QWEN4_DRAIN_MAX_RECHECK_ROUNDS: int = 256
_QWEN4_PRESSURE_RETRY_BASE_S: float = 0.05
_QWEN4_PRESSURE_RETRY_MAX_S: float = 0.40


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
        max_prefill_chunk_tokens=1536,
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
    should_yield_after_restore: Callable[[float, int, int], bool] | None = field(
        default=None, compare=False, repr=False
    )
    solo_reserved_rows: int | Callable[[], int] = 0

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

    limit_self = getattr(limit, "__self__", None)
    depth_aware_limit = isinstance(limit_self, (V3ContinuousScheduler, V3ServerSchedulerAdapter))
    for index, (start, _) in enumerate(plan):
        requested = limit(kv_len=start) if depth_aware_limit else limit()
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
    yield_to_decode: bool = False
    ssd_prefetch_yield: bool = False
    cow_handoff_deferred: bool = False


@dataclass(frozen=True)
class V3DecodeStepResult:
    slot_id: int
    generated_tokens: int = 1
    accepted_draft_tokens: int = 0
    finished: bool = False
    stop_reason: StopReason = StopReason.NONE
    commit: DecisionCommit | None = None
    emitted_token_ids: tuple[int, ...] = ()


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
    """One packed multi-request text-only prefill batch sharing 1x MoE weight reads."""

    slots: tuple["V3Slot", ...]
    contexts: tuple[RoundContext, ...]
    total_token_budget: int
    has_live_decoders: bool = False
    adaptive_cap: int = 0
    step_budget_s: float = 0.0
    est_restore_s: float = 0.0
    min_chunk_tokens: int = 1
    per_slot_token_cap: int = 0
    estimate_compute_s: Callable[[int, int], float] | None = None
    max_tokens_for_budget: Callable[[float, int], int] | None = None

    @property
    def batch_size(self) -> int:
        return len(self.slots)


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
    prefill_deficit_tokens: int = 0
    known_uncached_tokens: int | None = None
    warm_followup_hint: bool = False
    warm_restore_yielded: bool = False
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


def _is_sparse_moe_profile(model_profile: Any) -> bool:
    """Return True when ``model_profile`` describes a sparse routed MoE model."""
    seen: list[Any] = []
    queue: list[Any] = [model_profile]
    while queue:
        obj = queue.pop()
        if obj is None or any(obj is s for s in seen):
            continue
        seen.append(obj)
        for key in ("num_experts", "num_local_experts", "n_routed_experts"):
            val = _lookup_attr_or_key(obj, key, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                return True
        for nested_key in ("config", "text_config"):
            nested = _lookup_attr_or_key(obj, nested_key, None)
            if nested is not None:
                queue.append(nested)
    return False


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
    active_decode_prefill_chunk_tokens: int = DEFAULT_ACTIVE_DECODE_PREFILL_CHUNK_TOKENS
    active_decode_target_stall_s: float = DEFAULT_ACTIVE_DECODE_TARGET_STALL_S
    active_decode_min_prefill_chunk_tokens: int = DEFAULT_ACTIVE_DECODE_MIN_PREFILL_CHUNK_TOKENS
    prefill_stall_overrun_threshold_s: float = DEFAULT_PREFILL_STALL_OVERRUN_THRESHOLD_S
    short_prefill_fast_track_tokens: int = DEFAULT_SHORT_PREFILL_FAST_TRACK_TOKENS
    prefill_drr_quantum_tokens: int = 2048
    max_prefill_bypass_chunks: int = 4
    max_decode_pause_s: float = DEFAULT_MAX_DECODE_PAUSE_S
    max_decode_debt_s: float | None = None
    external_prefill_deadline_s: float | None = None
    prefill_time_share: float = 0.5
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
        object.__setattr__(self, "active_decode_target_stall_s", max(0.0, float(self.active_decode_target_stall_s)))
        object.__setattr__(
            self,
            "active_decode_min_prefill_chunk_tokens",
            max(1, int(self.active_decode_min_prefill_chunk_tokens)),
        )
        object.__setattr__(
            self,
            "prefill_stall_overrun_threshold_s",
            max(0.0, float(self.prefill_stall_overrun_threshold_s)),
        )
        pause_s = max(0.0, float(self.max_decode_pause_s))
        object.__setattr__(self, "max_decode_pause_s", pause_s)
        debt_cap = (
            max(pause_s, DEFAULT_MAX_DECODE_DEBT_MULT * pause_s)
            if self.max_decode_debt_s is None
            else max(0.0, float(self.max_decode_debt_s))
        )
        object.__setattr__(self, "max_decode_debt_s", debt_cap)
        ext_deadline = (
            max(pause_s, debt_cap)
            if self.external_prefill_deadline_s is None
            else max(0.0, float(self.external_prefill_deadline_s))
        )
        object.__setattr__(self, "external_prefill_deadline_s", ext_deadline)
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
        is_sparse_moe = _is_sparse_moe_profile(model_profile)
        raw_active_chunk = effective_planner_kwargs.pop("active_decode_prefill_chunk_tokens", None)
        raw_active_min = effective_planner_kwargs.pop("active_decode_min_prefill_chunk_tokens", None)
        raw_active_target = effective_planner_kwargs.pop("active_decode_target_stall_s", None)
        raw_overrun = effective_planner_kwargs.pop("prefill_stall_overrun_threshold_s", None)
        active_chunk_cap = (
            int(raw_active_chunk)
            if raw_active_chunk is not None
            else (
                min(effective_prefill_chunk, DEFAULT_MOE_ACTIVE_DECODE_PREFILL_CHUNK_TOKENS)
                if is_sparse_moe
                else DEFAULT_ACTIVE_DECODE_PREFILL_CHUNK_TOKENS
            )
        )
        active_min_chunk = (
            int(raw_active_min)
            if raw_active_min is not None
            else (
                min(effective_prefill_chunk, DEFAULT_MOE_ACTIVE_DECODE_MIN_PREFILL_CHUNK_TOKENS)
                if is_sparse_moe
                else DEFAULT_ACTIVE_DECODE_MIN_PREFILL_CHUNK_TOKENS
            )
        )
        active_target_stall = (
            float(raw_active_target)
            if raw_active_target is not None
            else (
                DEFAULT_MOE_ACTIVE_DECODE_TARGET_STALL_S
                if is_sparse_moe
                else DEFAULT_ACTIVE_DECODE_TARGET_STALL_S
            )
        )
        stall_overrun_threshold = (
            float(raw_overrun)
            if raw_overrun is not None
            else (
                max(DEFAULT_PREFILL_STALL_OVERRUN_THRESHOLD_S, active_target_stall * 1.25)
                if is_sparse_moe
                else DEFAULT_PREFILL_STALL_OVERRUN_THRESHOLD_S
            )
        )
        return cls(
            max_lanes=effective_lanes,
            max_rows_per_microbatch=min(MAX_MICROBATCH_ROWS, dev.max_decode_rows_per_cb),
            device_profile=dev,
            prefill_chunk_tokens=effective_prefill_chunk,
            active_decode_prefill_chunk_tokens=active_chunk_cap,
            active_decode_target_stall_s=active_target_stall,
            active_decode_min_prefill_chunk_tokens=active_min_chunk,
            prefill_stall_overrun_threshold_s=stall_overrun_threshold,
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
            "active_decode_prefill_chunk_tokens": self.active_decode_prefill_chunk_tokens,
            "active_decode_target_stall_s": self.active_decode_target_stall_s,
            "active_decode_min_prefill_chunk_tokens": self.active_decode_min_prefill_chunk_tokens,
            "prefill_stall_overrun_threshold_s": self.prefill_stall_overrun_threshold_s,
            "short_prefill_fast_track_tokens": self.short_prefill_fast_track_tokens,
            "prefill_drr_quantum_tokens": self.prefill_drr_quantum_tokens,
            "max_decode_pause_s": self.max_decode_pause_s,
            "max_decode_debt_s": self.max_decode_debt_s,
            "external_prefill_deadline_s": self.external_prefill_deadline_s,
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


_DEFAULT_MAX_FINISHED_RETAINED = 4096


_TRANSIENT_FINISHED_METADATA_KEYS: tuple[str, ...] = (
    "token_callback",
    "prefill_callback",
    "sampler",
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
        self._drain_turn_seq = 0
        self._drain_last_turn: dict[int, int] = {}
        self._pressure_wait_deadline_s: float | None = None
        self._soft_pressure_retries: dict[str, tuple[float, float, float, int]] = {}
        self._step_soft_probes_used: int = 0
        self._last_prefill_slot_id: int | None = None
        self._last_decode_time_s = 0.0
        self._decode_due_s = 0.0
        self._smooth_cold_due_s = 0.0
        self._smooth_cold_target_s = 0.0
        self._smooth_cold_slot_id: int | None = None
        self._prefill_since_decode = False
        self._v3_decode_due_after_prefill = False
        self._decode_yield_requested = False
        self._prefill_bypass_streak = 0
        self._last_prefill_s = 0.0
        self._ewma_prefill_s_per_tok: float | None = None
        self._ewma_prefill_fixed_s: float = 0.0
        self._ewma_first_chunk_non_compute_s: float | None = None
        self._ewma_prefill_samples: int = 0
        self._ewma_affine_samples: int = 0
        self._last_ewma_chunk: tuple[int, float, str | None] | None = None
        self._ewma_outlier_streak: int = 0
        self._external_debt_started_s: float | None = None
        self._last_external_decode_s: float = 0.0
        self._ewma_external_decode_round_s: float | None = None
        self._fast_track_time_since_decode_s: float = 0.0
        self._fast_track_debt_streak: int = 0
        self._next_prefill_slot: V3Slot | None = None
        self._cow_deferred_slot_ids: set[int] = set()
        self._shutdown = False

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
        prompt = tuple(int(t) for t in spec.prompt_ids)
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
            self._decode_due_s = 0.0
            self._smooth_cold_due_s = 0.0
            self._smooth_cold_target_s = 0.0
            self._smooth_cold_slot_id = None
            self._prefill_since_decode = False
            self._v3_decode_due_after_prefill = False
            self._decode_yield_requested = False
            self._prefill_bypass_streak = 0
            self._last_prefill_s = 0.0
            self._external_debt_started_s = None
            self._fast_track_time_since_decode_s = 0.0
            self._fast_track_debt_streak = 0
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

    def _active_paged_pool_cap_locked(self) -> int:
        fn = getattr(self.hooks, "active_paged_pool_cap", None)
        if callable(fn):
            try:
                return max(0, int(fn() or 0))
            except Exception:
                return 0
        return 0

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
        capacity = self.qwen4_capacity
        base = capacity.peak(
            slots, serial=self._serial_peer, serial_rows=self._serial_rows, draining=self._draining,
        )
        if isinstance(capacity, Qwen4PagedCapacity) and slots:
            is_paged, _ = capacity._uses_paged_layout(slots)
            if is_paged:
                actual_cap = self._active_paged_pool_cap_locked()
                if actual_cap > 0:
                    _, shared_pages, private_pages = capacity._dedup_rows(slots)
                    est_cap = capacity._paged_pool_cap(
                        slots, shared_pages=shared_pages, private_pages=private_pages
                    )
                    if actual_cap > est_cap:
                        pg = max(4, int(capacity.page_size_tokens))
                        base += (actual_cap - est_cap) * pg * capacity.bytes_per_row
                base += self._retained_extra_dense_cow_bytes_locked()
        return base

    def _qwen4_transition_peak_locked(
        self,
        before_slots: list[V3Slot],
        after_slots: list[V3Slot],
        *,
        serial: bool = False,
        serial_rows: int = 0,
        draining: Any = None,
    ) -> int:
        capacity = self.qwen4_capacity
        base = capacity.transition_peak(
            before_slots,
            after_slots,
            serial=serial,
            serial_rows=serial_rows,
            draining=draining,
        )
        if (
            isinstance(capacity, Qwen4PagedCapacity)
            and before_slots
            and after_slots
            and draining is None
        ):
            actual_cap = self._active_paged_pool_cap_locked()
            if actual_cap > 0:
                was_paged, _ = capacity._uses_paged_layout(before_slots)
                will_be_paged, after_shared = capacity._uses_paged_layout(after_slots)
                if was_paged:
                    pg = max(4, int(capacity.page_size_tokens))
                    _, old_shared, old_priv = capacity._dedup_rows(before_slots)
                    est_old_cap = capacity._paged_pool_cap(
                        before_slots, shared_pages=old_shared, private_pages=old_priv
                    )
                    real_old_cap = max(est_old_cap, actual_cap)
                    before_lanes = capacity._effective_batch_lanes(before_slots)
                    after_lanes = capacity._effective_batch_lanes(after_slots)
                    fixed_lanes = max(before_lanes, after_lanes)
                    before_ids = {id(s) for s in before_slots}
                    new_slots = [s for s in after_slots if id(s) not in before_ids]
                    serial_extra_rows = (
                        (2 * capacity.context_rows)
                        if (serial and not serial_rows)
                        else (serial_rows if serial else 0)
                    )
                    # Retained free pages inside the active paged pool cannot fund a
                    # newcomer's separate private prefill cache before merge.
                    prefill_peak = (
                        ((real_old_cap + old_shared) * pg + serial_extra_rows)
                        * capacity.bytes_per_row
                        + sum(capacity.slot_reserved_bytes(s) for s in new_slots)
                        + (before_lanes + int(serial)) * capacity.fixed_bytes
                    )
                    if will_be_paged:
                        _, new_shared, new_priv = capacity._dedup_rows(after_slots)
                        new_cap = capacity._paged_pool_cap(
                            after_slots, shared_pages=new_shared, private_pages=new_priv
                        )
                        new_handoff = max(
                            (len(capacity._slot_pages(s)[0] & after_shared) for s in after_slots),
                            default=0,
                        )
                        if new_cap > real_old_cap:
                            merge_rows = (
                                (real_old_cap + new_cap + max(old_shared, new_shared) + new_handoff)
                                * pg
                                + serial_extra_rows
                            )
                            merge_peak = (
                                merge_rows * capacity.bytes_per_row
                                + (fixed_lanes + int(serial)) * capacity.fixed_bytes
                            )
                        else:
                            merge_peak = prefill_peak
                    else:
                        old_rows = (real_old_cap + old_shared) * pg
                        new_rows = after_lanes * max(
                            (int(getattr(s, "reserved_tokens", 0) or 0) for s in after_slots),
                            default=0,
                        )
                        merge_peak = (
                            (old_rows + new_rows + serial_extra_rows) * capacity.bytes_per_row
                            + (fixed_lanes + int(serial)) * capacity.fixed_bytes
                        )
                    base = max(base, prefill_peak, merge_peak)
        if isinstance(capacity, Qwen4PagedCapacity):
            extra_dense = self._retained_extra_dense_cow_bytes_locked()
            if extra_dense > 0 and (
                (before_slots and capacity._uses_paged_layout(before_slots)[0])
                or (after_slots and capacity._uses_paged_layout(after_slots)[0])
            ):
                base += extra_dense
        return base

    def _qwen4_detach_peak_locked(
        self, slots: list[V3Slot], merged: list[V3Slot]
    ) -> int:
        capacity = self.qwen4_capacity
        base = capacity.detach_peak(slots, merged)
        if isinstance(capacity, Qwen4PagedCapacity) and merged:
            is_paged, _ = capacity._uses_paged_layout(merged)
            merged_is_paged = any(
                isinstance(getattr(s, "metadata", None), dict)
                and bool(s.metadata.get("_qwen4_paged_cohort"))
                for s in merged
            )
            if is_paged and merged_is_paged:
                actual_cap = self._active_paged_pool_cap_locked()
                if actual_cap > 0:
                    est_cap = capacity._paged_pool_cap(merged)
                    if actual_cap > est_cap:
                        pg = max(4, int(capacity.page_size_tokens))
                        base += (actual_cap - est_cap) * pg * capacity.bytes_per_row
                base += self._retained_extra_dense_cow_bytes_locked()
        return base

    def _qwen4_growth_fits(self, slots: list[V3Slot], peak: int, slot: V3Slot) -> bool:
        capacity = self.qwen4_capacity
        if peak > capacity.budget_bytes:
            return False
        if capacity.growth_guard is None:
            return True
        if self._serial_peer:
            # The allocator sees only the resident part of the solo prompt.
            unread = getattr(self.hooks, "suspended_solo_unread", 0)
            pending = min(self._serial_rows or capacity.context_rows, unread + QWEN4_SOLO_GROWTH_ROWS)
            base_serial = (
                capacity.peak(slots, draining=self._draining)
                + self._retained_extra_dense_cow_bytes_locked(slots)
            )
            peak = base_serial + pending * capacity.bytes_per_row
        return capacity.growth_guard(peak, slot)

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

    def can_convert_qwen4_to_contiguous(
        self, slot_ids: Sequence[int], *, from_paged: bool = True
    ) -> bool:
        """Guard paged->contiguous or shared-COW->contiguous layout conversion before allocating rectangular KV."""
        with self._lock:
            capacity = self.qwen4_capacity
            if not isinstance(capacity, Qwen4PagedCapacity):
                return True
            id_set = {int(i) for i in slot_ids}
            active = list(self._active.values())
            target = [s for s in active if int(s.slot_id) in id_set]
            if len(id_set) >= 2 and (
                len(target) != len(id_set) or self._draining is not None
            ):
                return False
            if len(target) < 2:
                return True
            other_active = [s for s in active if int(s.slot_id) not in id_set]
            target_rect_peak = (
                Qwen4BatchCapacity.peak(
                    capacity,
                    target,
                    serial=self._serial_peer,
                    serial_rows=self._serial_rows,
                    draining=self._draining,
                )
                + sum(capacity.slot_reserved_bytes(s) for s in other_active)
            )
            if from_paged:
                pg = max(4, int(capacity.page_size_tokens))
                _, old_shared, old_priv = capacity._dedup_rows(active)
                old_pool_cap = max(
                    capacity._paged_pool_cap(
                        active, shared_pages=old_shared, private_pages=old_priv
                    ),
                    self._active_paged_pool_cap_locked(),
                )
                old_pool_rows = (old_pool_cap + old_shared) * pg
                target_lanes = capacity._effective_batch_lanes(target)
                rect_rows = target_lanes * max(
                    (int(getattr(s, "reserved_tokens", 0) or 0) for s in target),
                    default=0,
                )
                overlap_rows = old_pool_rows + rect_rows
                if self._serial_peer and not self._serial_rows:
                    overlap_rows += 2 * capacity.context_rows
                elif self._serial_peer:
                    overlap_rows += self._serial_rows
                fixed_lanes = max(capacity._effective_batch_lanes(active), target_lanes)
                overlap_peak = (
                    overlap_rows * capacity.bytes_per_row
                    + (fixed_lanes + int(self._serial_peer)) * capacity.fixed_bytes
                    + self._retained_extra_dense_cow_bytes_locked()
                )
                all_rect_peak = Qwen4BatchCapacity.peak(
                    capacity,
                    active,
                    serial=self._serial_peer,
                    serial_rows=self._serial_rows,
                    draining=self._draining,
                )
                need_peak = max(overlap_peak, target_rect_peak, all_rect_peak)
            else:
                need_peak = target_rect_peak
            if need_peak > capacity.budget_bytes:
                return False
            if capacity.growth_guard is None:
                return True
            guard_peak = need_peak
            if self._serial_peer:
                unread = getattr(self.hooks, "suspended_solo_unread", 0)
                pending = min(
                    self._serial_rows or capacity.context_rows,
                    unread + QWEN4_SOLO_GROWTH_ROWS,
                )
                base_peak = (
                    Qwen4BatchCapacity.peak(capacity, target, draining=self._draining)
                    + sum(capacity.slot_reserved_bytes(s) for s in other_active)
                )
                if from_paged:
                    base_peak = max(
                        base_peak,
                        Qwen4BatchCapacity.peak(capacity, active, draining=self._draining),
                    )
                guard_peak = max(
                    guard_peak,
                    base_peak + pending * capacity.bytes_per_row,
                )
            return bool(capacity.growth_guard(guard_peak, target[0]))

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
        self._pressure_wait_deadline_s = None

    def _clear_pressure_wait_locked(self, *, clear_busy: bool = True) -> None:
        self._pressure_wait_deadline_s = None
        if clear_busy:
            self._soft_pressure_retries.clear()

    def _record_soft_pressure_retry_locked(
        self,
        slot: V3Slot,
        *,
        empty_machine: bool,
        epoch_changed: bool = False,
        count_admission_wait: bool = True,
    ) -> bool:
        """Record one unified TRANSIENT_SOFT retry across idle, busy, release, and growth."""
        now = self.clock()
        if empty_machine:
            timeout_s = self.config.pressure_handoff_timeout_s
            if timeout_s <= 0.0 or self._is_hard_pressure_refusal_locked():
                return False
            if self._pressure_wait_deadline_s is None:
                self._pressure_wait_deadline_s = now + timeout_s
            if now >= self._pressure_wait_deadline_s:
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
                and (decode_only or not self._prefill or self._decode_due_s > 1e-6)
            )
            reselects = 0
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
                    if (
                        self.config.enable_prefix_coalescing
                        and slot.prefix_key is not None
                        and not slot.is_prefix_leader
                        and slot.cow_view is None
                        and slot.prefix_matched_tokens == 0
                    ):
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
                    if capacity is not None:
                        slot.reserved_tokens = capacity.reserve_rows(slot.prompt_len + slot.verify_width + 1)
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
                    # A live check may evict idle tool prefixes. Only try it
                    # when the request can pass every static limit.
                    if capacity is not None and not impossible and not over_budget:
                        if not busy_machine and deadline_expired and self._step_soft_probes_used >= 1:
                            pressure = True
                        else:
                            if pending_transient_reprobe:
                                self._step_soft_probes_used += 1
                                self.stats.transient_soft_retries += 1
                            elif not busy_machine and deadline_expired:
                                self._step_soft_probes_used += 1
                            pressure = not self._qwen4_growth_fits(slots, guard_peak, slot)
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
                            if self._record_soft_pressure_retry_locked(
                                slot,
                                empty_machine=True,
                                epoch_changed=not was_same_epoch and slot.held_at_release_epoch is not None,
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
                        self.config.enable_prefix_coalescing
                        and slot.prefix_key is not None
                        and not slot.is_prefix_leader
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

    @property
    def decode_due_s(self) -> float:
        with self._lock:
            return float(self._decode_due_s)

    def _initial_prefill_s_per_tok_locked(self, *, kv_len: int = 0) -> float:
        """Conservative chunk-0 token-rate prior before EWMA samples arrive."""
        dev = self.config.device_profile
        tier_tok_per_s = {
            ChipTier.M5_NAX: 3200.0,
            ChipTier.M3_M4: 1800.0,
            ChipTier.M1_M2: 1000.0,
            ChipTier.UNKNOWN: 1200.0,
        }.get(dev.chip_tier, 1200.0)
        ref_cores = {
            ChipTier.M5_NAX: 40.0,
            ChipTier.M3_M4: 32.0,
            ChipTier.M1_M2: 16.0,
            ChipTier.UNKNOWN: 16.0,
        }.get(dev.chip_tier, 16.0)
        core_scale = max(0.25, min(2.0, float(dev.gpu_cores) / ref_cores))
        depth_scale = 1.0 + max(0.0, float(kv_len)) / 32_768.0
        eff_tok_per_s = max(100.0, (tier_tok_per_s * core_scale) / depth_scale)
        return 1.0 / eff_tok_per_s

    def _active_decode_rate_s_per_tok_locked(self, *, kv_len: int = 0) -> float:
        if self._ewma_prefill_s_per_tok is not None and self._ewma_prefill_s_per_tok > 1e-9:
            return self._ewma_prefill_s_per_tok
        return self._initial_prefill_s_per_tok_locked(kv_len=kv_len)

    def _active_decode_chunk_for_model_locked(
        self,
        rate: float,
        fixed_s: float,
        upper: int,
        *,
        target_override_s: float | None = None,
    ) -> int:
        target_s = (
            float(self.config.active_decode_target_stall_s)
            if target_override_s is None
            else float(target_override_s)
        )
        floor = min(upper, max(1, int(self.config.active_decode_min_prefill_chunk_tokens)))
        if target_s <= 0.0:
            return upper if target_override_s is None else floor
        fixed_s = max(0.0, float(fixed_s))
        target_marginal = max(0.0, target_s - fixed_s)
        if target_override_s is not None:
            # Wide-decode combined-stall tightening honors the reduced stall budget
            # directly while active_decode_min_prefill_chunk_tokens protects the knee.
            marginal_budget_s = target_marginal
        else:
            pause_bound = float(self.config.max_decode_pause_s)
            headroom_s = max(0.0, pause_bound - fixed_s) if pause_bound > 0.0 else target_s
            # Keep chunk sizing smooth across fixed_s == target_s and protect the
            # efficiency knee (marginal compute >= 0.75 * fixed_s within pause_bound)
            # so fixed-floor MoE models never collapse into tiny-chunk spirals.
            knee_marginal = min(headroom_s, 0.75 * fixed_s) if fixed_s > 0.0 else 0.0
            marginal_budget_s = max(target_marginal, knee_marginal)
            if fixed_s >= target_s:
                marginal_budget_s = max(
                    marginal_budget_s, min(target_s, max(0.010, headroom_s))
                )

        raw_toks = int(math.floor(marginal_budget_s / rate))
        if raw_toks >= 128:
            sized = (raw_toks // 64) * 64
        elif raw_toks >= 32:
            sized = (raw_toks // 16) * 16
        else:
            sized = raw_toks
        return max(floor, min(upper, sized))

    def _active_decode_prefill_chunk_tokens_locked(
        self,
        remaining: int,
        *,
        kv_len: int = 0,
        is_first_chunk: bool = False,
    ) -> int:
        """Adaptive stall-budgeted prefill chunk size while any decoder is active.

        Uses the affine latency model ``T(n) = t_0 + s * n`` (with ``t_0 = 0``
        initially) identically across estimated sizing, executed sizing (including
        chunk 0 when EWMA is empty), and reverse ``peer_prefill_limit`` hints.
        Leaves uncontended widths completely untouched and preserves a credible
        positive token rate (never reopening full width on invalid fits).
        """
        cb_chunk = self.config.device_profile.prefill_chunk_tokens_for_context(
            remaining,
            kv_len=kv_len,
            requested_chunk_cap=self.config.prefill_chunk_tokens,
        )
        upper = cb_chunk
        if int(self.config.active_decode_prefill_chunk_tokens) > 0:
            upper = min(upper, int(self.config.active_decode_prefill_chunk_tokens))
        if remaining > 0:
            upper = min(upper, int(remaining))
        upper = max(1, upper)

        target_s = float(self.config.active_decode_target_stall_s)
        if target_s <= 0.0:
            return upper

        rate = self._active_decode_rate_s_per_tok_locked(kv_len=kv_len)
        fixed_s = max(0.0, float(self._ewma_prefill_fixed_s))
        if rate <= 1e-9:
            rate = self._initial_prefill_s_per_tok_locked(kv_len=kv_len)
        target_override_s: float | None = None
        model_fixed_s = fixed_s
        if target_s > _SMOOTH_STREAM_GAP_THRESHOLD_S:
            has_ext = self._has_external_decode_locked()
            n_v3 = 0
            if self._decode_ready:
                now = self.clock()
                n_v3 = sum(
                    1
                    for s in self._decode_ready
                    if self._is_decode_slot_runnable_locked(s, now)
                )
            v3_rd = float(self._last_decode_time_s) if n_v3 > 0 else 0.0
            if n_v3 >= _WIDE_DECODE_MIN_DECODERS and v3_rd <= 0.0:
                v3_rd = _WIDE_DECODE_MIN_ROUND_S
            ext_rd = float(self._ewma_external_decode_round_s or 0.0) if has_ext else 0.0
            dec_rd = (v3_rd + 2.0 * ext_rd) if (n_v3 > 0 and has_ext) else max(v3_rd, ext_rd)
            if n_v3 >= _WIDE_DECODE_MIN_DECODERS or dec_rd > _WIDE_DECODE_MIN_ROUND_S:
                restore_margin_s = 0.0
                if is_first_chunk:
                    obs_nc = float(self._ewma_first_chunk_non_compute_s or 0.0)
                    restore_margin_s = min(
                        _WIDE_DECODE_MAX_RESTORE_MARGIN_S,
                        max(_WIDE_DECODE_DEFAULT_RESTORE_MARGIN_S, obs_nc),
                    )
                wide_target_s = max(
                    0.0,
                    _WIDE_DECODE_COMBINED_STALL_BUDGET_S - dec_rd - restore_margin_s,
                )
                if wide_target_s < target_s:
                    target_override_s = wide_target_s
                    if self._ewma_affine_samples == 0:
                        model_fixed_s = max(fixed_s, _WIDE_DECODE_DEFAULT_MOE_FIXED_FLOOR_S)
        return self._active_decode_chunk_for_model_locked(
            rate,
            model_fixed_s,
            upper,
            target_override_s=target_override_s,
        )

    def should_yield_after_partial_restore(
        self,
        restore_elapsed_s: float,
        suffix_chunk_tokens: int,
        *,
        kv_len: int = 0,
        slot: V3Slot | None = None,
    ) -> bool:
        """True iff a partial warm restore should yield once to active decoders before suffix compute.

        Protects active decoding cohorts from combined restore + min-chunk pauses exceeding
        the stall budget, while never yielding on solo, cold, exact-hit, or tiny restores.
        """
        restore_s = float(restore_elapsed_s)
        toks = int(suffix_chunk_tokens)
        if not math.isfinite(restore_s) or restore_s <= _WARM_RESTORE_MIN_YIELD_ELAPSED_S or toks <= 0:
            return False
        with self._lock:
            if self._draining is not None:
                return False
            if slot is not None and slot.warm_restore_yielded:
                return False
            has_ext = self._has_external_decode_locked()
            n_v3 = 0
            if self._decode_ready:
                now = self.clock()
                n_v3 = sum(
                    1
                    for s in self._decode_ready
                    if self._is_decode_slot_runnable_locked(s, now)
                )
            if n_v3 == 0 and not has_ext:
                return False
            v3_rd = float(self._last_decode_time_s) if n_v3 > 0 else 0.0
            if n_v3 >= _WIDE_DECODE_MIN_DECODERS and v3_rd <= 0.0:
                v3_rd = _WIDE_DECODE_MIN_ROUND_S
            ext_rd = float(self._ewma_external_decode_round_s or 0.0) if has_ext else 0.0
            dec_rd = (v3_rd + 2.0 * ext_rd) if (n_v3 > 0 and has_ext) else max(v3_rd, ext_rd)
            rate = self._active_decode_rate_s_per_tok_locked(kv_len=max(0, int(kv_len)))
            if rate <= 1e-9:
                rate = self._initial_prefill_s_per_tok_locked(kv_len=max(0, int(kv_len)))
            fixed_s = max(0.0, float(self._ewma_prefill_fixed_s))
            if (
                self._ewma_affine_samples == 0
                and float(self.config.active_decode_target_stall_s) > _SMOOTH_STREAM_GAP_THRESHOLD_S
            ):
                fixed_s = max(fixed_s, _WIDE_DECODE_DEFAULT_MOE_FIXED_FLOOR_S)
            est_chunk_s = fixed_s + float(toks) * rate
            return (dec_rd + restore_s + est_chunk_s) > (_WARM_RESTORE_YIELD_BUDGET_S + 1e-6)

    def _plan_prefill_chunk_tokens_locked(
        self,
        slot: V3Slot,
        *,
        has_live_decoders: bool,
    ) -> tuple[int, int]:
        """Single bounded prefill chunk planner shared by estimation and execution.

        Returns ``(token_budget, adaptive_cap)`` where ``adaptive_cap`` is the
        uncapped active-decode chunk width (or ``0`` when uncontended), so short
        prompt tails clipped by remaining length never look like full adaptive
        chunks, and image-pad alignment never expands past the physical cap.
        """
        remaining = slot.remaining_prefill_tokens
        if remaining <= 0:
            return 0, 0
        if has_live_decoders:
            adaptive_cap = self._active_decode_prefill_chunk_tokens_locked(
                0,
                kv_len=slot.prompt_tokens_done,
                is_first_chunk=(slot.prefill_chunks_run == 0 and not slot.warm_restore_yielded),
            )
            cb_chunk = min(remaining, adaptive_cap)
        else:
            adaptive_cap = 0
            cb_chunk = self.config.device_profile.prefill_chunk_tokens_for_context(
                remaining,
                kv_len=slot.prompt_tokens_done,
                requested_chunk_cap=self.config.prefill_chunk_tokens,
            )
        token_budget = min(remaining, max(1, cb_chunk))
        # If this slot is a prefix leader and hasn't reached the shared prefix
        # boundary yet, align the chunk cleanly onto shared_prefix_tokens so
        # coalesced followers wake up immediately!
        if (
            slot.is_prefix_leader
            and not slot.prefix_published
            and slot.shared_prefix_tokens > slot.prompt_tokens_done
        ):
            to_boundary = slot.shared_prefix_tokens - slot.prompt_tokens_done
            token_budget = min(token_budget, to_boundary)
        # Align small image-pad spans cleanly without EVER expanding past token_budget.
        img_pad_id = _resolve_slot_image_pad_id(slot)
        if img_pad_id is not None and token_budget > 0:
            aligned_end = _align_prefill_end_for_image(
                slot.prompt_ids,
                slot.prompt_tokens_done,
                min(slot.prompt_len, slot.prompt_tokens_done + token_budget),
                img_pad_id,
                max_width=token_budget,
            )
            token_budget = max(1, aligned_end - slot.prompt_tokens_done)
        return token_budget, adaptive_cap

    def _update_prefill_ewma_locked(
        self,
        *,
        consumed: int,
        chunk_cap: int,
        wall_dt: float,
        compute_elapsed_s: float | None = None,
        non_compute_elapsed_s: float = 0.0,
        is_compile_or_io_outlier: bool = False,
        unseparated_ssd_restore: bool = False,
        is_clipped_tail: bool = False,
        done_prefill: bool = False,
        request_id: str | None = None,
    ) -> None:
        """Update affine token-rate EWMA strictly from compute time, excluding SSD & compile spikes."""
        if is_compile_or_io_outlier or consumed <= 0:
            return
        if compute_elapsed_s is None and unseparated_ssd_restore and non_compute_elapsed_s <= 0.0:
            return
        # Update for >= 64 tokens OR a full uncapped adaptive chunk (>= 16 tokens),
        # never letting short tails clipped by remaining length poison the rate model.
        if consumed < 64 and not (consumed >= 16 and chunk_cap > 0 and consumed >= chunk_cap):
            return
        compute_dt = (
            max(0.0, float(compute_elapsed_s))
            if compute_elapsed_s is not None
            else max(0.0, float(wall_dt) - max(0.0, float(non_compute_elapsed_s)))
        )
        if compute_dt <= 0.0:
            return

        self._ewma_outlier_streak = 0
        clipped_tail = bool(is_clipped_tail or (chunk_cap > 0 and consumed < chunk_cap))
        cur_rate = self._ewma_prefill_s_per_tok
        cur_fixed = max(0.0, float(self._ewma_prefill_fixed_s))

        # Exclude contended clipped tails (consumed < adaptive chunk_cap) irrespective
        # of length once EWMA is seeded so request-tail callbacks cannot skew sizing.
        if chunk_cap > 0 and consumed < chunk_cap and cur_rate is not None and cur_rate > 1e-9:
            return

        # Two-point affine slope fitting requires full, non-clipped interior chunks
        # from the same request (or unattributed direct/external chunks), never mixing
        # clipped tails or unrelated request completion callbacks.
        prev = self._last_ewma_chunk
        affine_eligible = not clipped_tail and not done_prefill
        if affine_eligible and prev is not None and abs(consumed - prev[0]) >= 32:
            prev_n, prev_dt = prev[0], prev[1]
            prev_rid = prev[2] if len(prev) >= 3 else None
            same_source = request_id is None or prev_rid is None or request_id == prev_rid
            wide_interior_span = (
                abs(consumed - prev_n) >= 64
                and max(consumed, prev_n) >= 2 * min(consumed, prev_n)
            )
            if same_source or wide_interior_span:
                dn = float(consumed - prev_n)
                ddt = float(compute_dt - prev_dt)
                raw_slope = ddt / dn
                # Bound against the chip's physical token-rate ceiling (0.25x initial
                # s/tok prior, e.g. ~12.8K tok/s on M5 Max) so real MoE fixed weight
                # floors (>50% of small-chunk time) learn fixed_s cleanly while noisy
                # ~0.03 ms/tok spikes still get rejected.
                min_physical_slope = 0.25 * self._initial_prefill_s_per_tok_locked()
                credible_slope = raw_slope > 1e-9 and raw_slope >= min_physical_slope
                threshold = float(self.config.prefill_stall_overrun_threshold_s)
                expected_dt = (
                    cur_fixed + float(consumed) * cur_rate
                    if (cur_rate is not None and cur_rate > 1e-9)
                    else None
                )
                overran = bool(
                    (expected_dt is not None and compute_dt > expected_dt + 1e-6)
                    or (threshold > 0.0 and max(float(wall_dt), compute_dt) > threshold)
                )
                if credible_slope:
                    raw_fixed = max(0.0, compute_dt - raw_slope * float(consumed))
                    if self._ewma_affine_samples == 0:
                        cand_rate = raw_slope
                        cand_fixed = raw_fixed
                    else:
                        base_rate = (
                            cur_rate if (cur_rate is not None and cur_rate > 1e-9) else raw_slope
                        )
                        cand_rate = 0.7 * base_rate + 0.3 * raw_slope
                        cand_fixed = 0.7 * cur_fixed + 0.3 * raw_fixed
                    widens_after_overrun = False
                    if overran and cur_rate is not None and cur_rate > 1e-9:
                        upper = max(
                            1,
                            int(self.config.active_decode_prefill_chunk_tokens)
                            if int(self.config.active_decode_prefill_chunk_tokens) > 0
                            else int(self.config.prefill_chunk_tokens),
                        )
                        cur_w = self._active_decode_chunk_for_model_locked(cur_rate, cur_fixed, upper)
                        cand_w = self._active_decode_chunk_for_model_locked(cand_rate, cand_fixed, upper)
                        widens_after_overrun = cand_w > cur_w
                    if not widens_after_overrun:
                        self._ewma_prefill_s_per_tok = cand_rate
                        self._ewma_prefill_fixed_s = cand_fixed
                        self._ewma_affine_samples += 1
                        self._last_ewma_chunk = (consumed, compute_dt, request_id)
                        self._ewma_prefill_samples += 1
                        return
                # Rejected 2-point fit (negative, implausibly tiny, or would widen after
                # an overrun): keep the last credible positive rate while still applying
                # genuine slowdown overruns immediately.
                if cur_rate is not None and cur_rate > 1e-9:
                    if expected_dt is not None and compute_dt > expected_dt and (
                        threshold <= 0.0 or max(float(wall_dt), compute_dt) > threshold
                    ):
                        fixed_s = min(cur_fixed, compute_dt)
                        eff_rate = max(0.0, compute_dt - fixed_s) / float(consumed)
                        if eff_rate > cur_rate:
                            self._ewma_prefill_fixed_s = fixed_s
                            self._ewma_prefill_s_per_tok = 0.7 * cur_rate + 0.3 * eff_rate
                self._ewma_prefill_samples += 1
                return

        # Fixed-floor plateau guard: if shrinking a full interior chunk of the same
        # request produced zero latency reduction (flat wall time, not a worsening
        # slowdown), hold the current rate instead of spiraling down to min-chunk.
        if (
            affine_eligible
            and prev is not None
            and cur_rate is not None
            and cur_rate > 1e-9
        ):
            prev_n, prev_dt = prev[0], prev[1]
            prev_rid = prev[2] if len(prev) >= 3 else None
            if (
                (request_id is None or prev_rid is None or request_id == prev_rid)
                and consumed < prev_n
                and prev_dt > 0.0
                and (prev_dt - 1e-6) <= compute_dt <= (prev_dt * 1.05)
            ):
                self._ewma_prefill_samples += 1
                return

        fixed_s = min(cur_fixed, compute_dt)
        rate = max(0.0, compute_dt - fixed_s) / float(consumed)
        if rate > 1e-9:
            self._ewma_prefill_fixed_s = fixed_s
            self._ewma_prefill_s_per_tok = (
                rate
                if (cur_rate is None or cur_rate <= 1e-9)
                else 0.7 * cur_rate + 0.3 * rate
            )
            if affine_eligible:
                self._last_ewma_chunk = (consumed, compute_dt, request_id)
        self._ewma_prefill_samples += 1

    def record_external_decode(self, elapsed_s: float) -> float:
        """Credit strictly settled solo decode elapsed time ONCE to repay decode debt.

        Callers must pass ONLY actual settled solo decode duration (separate from
        external prefill time and excluding time spent running V3 peers).
        Returns the remaining ``_decode_due_s`` after repayment.
        """
        with self._lock:
            dt = float(elapsed_s)
            if not math.isfinite(dt) or dt <= 0.0:
                return float(self._decode_due_s)
            self._decode_due_s = max(0.0, self._decode_due_s - dt)
            self._smooth_cold_due_s = max(0.0, self._smooth_cold_due_s - dt)
            if self._smooth_cold_due_s <= 1e-6:
                self._smooth_cold_due_s = 0.0
                self._smooth_cold_target_s = 0.0
                self._smooth_cold_slot_id = None
            self._prefill_since_decode = False
            self._decode_yield_requested = False
            self._cow_deferred_slot_ids.clear()
            self._last_prefill_s = 0.0
            self._fast_track_time_since_decode_s = 0.0
            self._fast_track_debt_streak = 0
            self._last_external_decode_s = self.clock()
            clamped_rd = max(0.004, min(0.250, dt))
            if self._ewma_external_decode_round_s is None:
                self._ewma_external_decode_round_s = clamped_rd
            else:
                self._ewma_external_decode_round_s = (
                    0.7 * self._ewma_external_decode_round_s + 0.3 * clamped_rd
                )
            self.stats.external_decode_rounds += 1
            self.stats.external_decode_time_s += dt
            if self._decode_due_s <= 1e-6:
                self._decode_due_s = 0.0
            if self._decode_due_s <= 1e-6 and self._smooth_cold_due_s <= 1e-6:
                self._external_debt_started_s = None
            return float(self._decode_due_s)

    def record_external_prefill(
        self,
        elapsed_s: float,
        *,
        tokens: int = 0,
        compute_elapsed_s: float | None = None,
        non_compute_elapsed_s: float = 0.0,
        is_compile_or_io_outlier: bool = False,
    ) -> None:
        """Record external serial prefill timing into EWMA and count peer wall overruns.

        Strictly keeps external prefill separate from decode debt repayment.
        """
        with self._lock:
            dt = max(0.0, float(elapsed_s)) if math.isfinite(float(elapsed_s)) else 0.0
            toks = max(0, int(tokens))
            has_active_peer = bool(self._prefill) or self._has_runnable_decode_locked()
            if dt > 0.0 and has_active_peer:
                if dt > self.stats.max_active_decode_prefill_chunk_s:
                    self.stats.max_active_decode_prefill_chunk_s = dt
                threshold = float(self.config.prefill_stall_overrun_threshold_s)
                if threshold > 0.0 and dt > threshold:
                    self.stats.prefill_stall_overruns += 1
            if toks > 0 and dt > 0.0:
                adaptive_cap = (
                    self._active_decode_prefill_chunk_tokens_locked(0)
                    if has_active_peer
                    else 0
                )
                self._update_prefill_ewma_locked(
                    consumed=toks,
                    chunk_cap=adaptive_cap,
                    wall_dt=dt,
                    compute_elapsed_s=compute_elapsed_s,
                    non_compute_elapsed_s=non_compute_elapsed_s,
                    is_compile_or_io_outlier=is_compile_or_io_outlier,
                )

    def peer_prefill_limit(self, *, kv_len: int = 0) -> int:
        """Owner-thread hint at a serial prefill boundary. Queued-only work cannot run."""
        with self._lock:
            if self._deferred_peak_bytes:
                return 0
            now = self.clock()
            has_runnable_peer = bool(self._prefill) or any(
                self._is_decode_slot_runnable_locked(s, now)
                for s in self._decode_ready
            )
            if not has_runnable_peer:
                return 0
            return self._active_decode_prefill_chunk_tokens_locked(0, kv_len=max(0, int(kv_len)))

    def _decode_budget_s(self, elapsed_s: float) -> float:
        # share = prefill / (prefill + decode). Bounded to one pause window for
        # serial prefill turn limits (decode_steps_for_prefill).
        share = self.config.prefill_time_share
        limit = self.config.max_decode_pause_s
        return limit if share <= 0 else min(limit, max(0.0, elapsed_s * (1 - share) / share))

    def _prefill_debt_s(self, elapsed_s: float, *, share: float | None = None) -> float:
        # Proportional decode payback for active decoders, uncapped past
        # max_decode_pause_s up to the bounded anti-starvation ceiling max_decode_debt_s.
        eff_share = float(self.config.prefill_time_share if share is None else share)
        cap = float(self.config.max_decode_debt_s)
        if eff_share <= 0.0:
            return cap
        return min(cap, max(0.0, float(elapsed_s) * (1.0 - eff_share) / eff_share))

    def _active_prefill_and_decode_counts_locked(
        self,
        *,
        now: float,
        slot: V3Slot | None = None,
    ) -> tuple[int, int]:
        n_prefill = sum(
            1 for s in self._prefill if not s.is_terminal and not s.cancel_event.is_set()
        )
        if (
            slot is not None
            and slot.is_prefix_leader
            and not slot.prefix_published
            and slot.prefix_key is not None
        ):
            n_prefill += max(0, int(self.prefix_waiter.follower_count(slot.prefix_key)))
        n_v3_decode = sum(
            1 for s in self._decode_ready if self._is_decode_slot_runnable_locked(s, now)
        )
        n_decode = n_v3_decode + (1 if self._has_external_decode_locked() else 0)
        return max(1, n_prefill), n_decode

    def _active_decode_round_s_locked(self, *, now: float) -> float:
        has_v3 = any(
            self._is_decode_slot_runnable_locked(s, now) for s in self._decode_ready
        )
        if not has_v3 and self._has_external_decode_locked():
            return float(self._ewma_external_decode_round_s or 0.0)
        return float(self._last_decode_time_s)

    def decode_steps_for_prefill(self, elapsed_s: float) -> int:
        """Estimate a bounded number of owner turns after a serial prompt read."""
        with self._lock:
            if not self._decode_ready or self._last_decode_time_s <= 0.0:
                return 1
            steps = self._decode_budget_s(elapsed_s) / self._last_decode_time_s
            return min(8, max(1, math.ceil(steps)))

    def _has_runnable_decode_locked(self) -> bool:
        now = self.clock()
        return any(
            self._is_decode_slot_runnable_locked(s, now)
            for s in self._decode_ready
        )

    def _has_external_decode_locked(self) -> bool:
        explicit = getattr(self.hooks, "external_decoder_active", None)
        if explicit is not None:
            return bool(explicit)
        if not bool(getattr(self.hooks, "suspended_solo", False)):
            return False
        return int(getattr(self.hooks, "suspended_solo_unread", 0) or 0) <= 0

    def _has_any_active_decoder_locked(self) -> bool:
        return self._has_runnable_decode_locked() or self._has_external_decode_locked()

    def _charge_prefill_debt_locked(
        self,
        dt: float,
        *,
        now: float,
        slot: V3Slot | None = None,
        used_fast_track: bool = False,
        record_overrun: bool = False,
        done_prefill: bool = False,
    ) -> None:
        self._prefill_since_decode = True
        if self._has_runnable_decode_locked() or done_prefill:
            self._v3_decode_due_after_prefill = True
        self._last_prefill_s = dt
        self._fast_track_time_since_decode_s += dt
        if used_fast_track and self._decode_due_s > 1e-6:
            self._fast_track_debt_streak += 1
        debt_cap = float(self.config.max_decode_debt_s)
        n_prefill, n_decode = self._active_prefill_and_decode_counts_locked(now=now, slot=slot)
        base_share = float(self.config.prefill_time_share)
        if base_share > 0.0 and n_prefill > 1 and n_prefill > n_decode:
            eff_share = min(
                _MAX_PROPORTIONAL_PREFILL_TIME_SHARE,
                max(base_share, float(n_prefill) / float(n_prefill + max(1, n_decode))),
            )
        else:
            eff_share = base_share
        debt_add = self._prefill_debt_s(dt, share=eff_share)
        self._decode_due_s = min(debt_cap, self._decode_due_s + debt_add)
        # When a lone long cold sparse-MoE prompt's hardware-floor chunk exceeds the 80 ms
        # single-round smoothness budget against a single fast-streaming decoder,
        # space its next cold chunk by >=23 decode rounds so inter-token p95 stays
        # <= 80 ms WITHOUT delaying dense models (whose target stall <= 80 ms),
        # blocking short/warm fast-track follow-ups, or hurting multi-prefiller waves.
        smooth_charged = False
        if (
            not done_prefill
            and debt_cap > 0.0
            and n_prefill == 1
            and n_decode == 1
            and float(self.config.active_decode_target_stall_s) > _SMOOTH_STREAM_GAP_THRESHOLD_S
            and slot is not None
            and (int(slot.prompt_len) - int(slot.prefix_restored_tokens))
            > int(self.config.short_prefill_fast_track_tokens)
        ):
            dec_rd = self._active_decode_round_s_locked(now=now)
            if (
                0.0 < dec_rd <= _SMOOTH_STREAM_MAX_DECODE_ROUND_S
                and (float(dt) + dec_rd) > _SMOOTH_STREAM_GAP_THRESHOLD_S + 1e-6
            ):
                smooth_cap = max(debt_cap, _SMOOTH_STREAM_MAX_DEBT_S)
                smooth_debt = min(smooth_cap, float(_SMOOTH_STREAM_DECODE_ROUNDS) * dec_rd)
                self._smooth_cold_due_s = max(self._smooth_cold_due_s, smooth_debt)
                self._smooth_cold_target_s = self._smooth_cold_due_s
                self._smooth_cold_slot_id = slot.slot_id
                smooth_charged = True
        if not smooth_charged:
            self._smooth_cold_due_s = 0.0
            self._smooth_cold_target_s = 0.0
            self._smooth_cold_slot_id = None
        if self._decode_due_s > 1e-6 or self._smooth_cold_due_s > 1e-6:
            # Anchor finite next-read deadline to most recent prefill progress so we
            # never stack a second chunk immediately and always wake after deadline_s of stall.
            self._external_debt_started_s = now
        if record_overrun:
            if dt > self.stats.max_active_decode_prefill_chunk_s:
                self.stats.max_active_decode_prefill_chunk_s = dt
            threshold = float(self.config.prefill_stall_overrun_threshold_s)
            if threshold > 0.0 and dt > threshold:
                self.stats.prefill_stall_overruns += 1
                if slot is not None and isinstance(slot.metadata, dict):
                    slot.metadata["v3_prefill_stall_overruns"] = (
                        int(slot.metadata.get("v3_prefill_stall_overruns", 0) or 0) + 1
                    )
                    prev_max = float(slot.metadata.get("v3_max_prefill_stall_s", 0.0) or 0.0)
                    if dt > prev_max:
                        slot.metadata["v3_max_prefill_stall_s"] = round(dt, 6)

    def _resolve_prefill_hints_locked(self, slot: V3Slot) -> None:
        """Resolve once-at-admission uncached-tail and warm-followup hints from existing metadata."""
        matched = int(slot.prompt_tokens_done)
        coalesced = slot.metadata.get("_coalesced_prefix_tokens")
        if isinstance(coalesced, int) and not isinstance(coalesced, bool) and coalesced > matched:
            matched = min(slot.prompt_len, coalesced)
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

    def _eff_rem_locked(self, slot: V3Slot) -> int:
        if not slot.prefill_chunks_run and not slot.warm_restore_yielded and slot.known_uncached_tokens is not None:
            return slot.known_uncached_tokens
        return slot.remaining_prefill_tokens

    def _eff_prio_locked(self, slot: V3Slot) -> int:
        return (
            int(RequestPriority.FOREGROUND)
            if (not slot.prefill_chunks_run and not slot.warm_restore_yielded and slot.warm_followup_hint)
            else int(slot.priority)
        )

    def _estimate_prefill_chunk_s_locked(self, slot: V3Slot) -> float:
        eff_rem = self._eff_rem_locked(slot)
        if eff_rem <= 0:
            return 0.0
        planned_toks, _adaptive_cap = self._plan_prefill_chunk_tokens_locked(
            slot, has_live_decoders=True
        )
        toks = (
            min(planned_toks, eff_rem)
            if (not slot.prefill_chunks_run and not slot.warm_restore_yielded and slot.known_uncached_tokens is not None)
            else planned_toks
        )
        rate = self._active_decode_rate_s_per_tok_locked(kv_len=slot.prompt_tokens_done)
        rate_est = max(0.0, float(self._ewma_prefill_fixed_s)) + toks * rate
        return max(self._last_prefill_s, rate_est)

    def _is_fast_track_prefill_locked(self, slot: V3Slot) -> bool:
        """True when a cheap follow-up / short prompt may bypass small decode debt.

        Gated cleanly against outstanding decode debt so FOREGROUND bursts or
        warm_followup_hint turns never freeze active reasoning indefinitely.
        """
        eff_rem = self._eff_rem_locked(slot)
        short_limit = self.config.short_prefill_fast_track_tokens
        is_exact_zero_compute = eff_rem <= 0
        is_warm_first = not slot.prefill_chunks_run and not slot.warm_restore_yielded and slot.warm_followup_hint
        is_fg = slot.priority >= RequestPriority.FOREGROUND

        if not is_exact_zero_compute:
            # Multi-chunk FOREGROUND prompts obey debt after their initial chunk.
            if is_fg and slot.prefill_chunks_run > 0 and eff_rem > short_limit:
                return False
            if not is_fg and not is_warm_first:
                if eff_rem > short_limit:
                    return False
                if slot.prompt_tokens_done - slot.prefix_restored_tokens > short_limit:
                    # A long prompt's tail may only fast-track when its total remaining
                    # compute fits inside the active-decode stall budget (never letting
                    # a slow cold reader steal debt on its last 512..1024 tokens).
                    rate = self._active_decode_rate_s_per_tok_locked(kv_len=slot.prompt_tokens_done)
                    rem_work_s = max(0.0, float(self._ewma_prefill_fixed_s)) + eff_rem * rate
                    target_s = float(self.config.active_decode_target_stall_s)
                    stall_bound = target_s if target_s > 0.0 else float(self.config.max_decode_pause_s)
                    if rem_work_s > stall_bound + 1e-6:
                        return False

        # Debt gating: never let fast-track bypass heavy accumulated debt or stack
        # unbounded compute chunks onto active reasoning without decode progress.
        if self._decode_due_s > 1e-6:
            pause_bound = float(self.config.max_decode_pause_s)
            if pause_bound > 0.0 and self._decode_due_s >= pause_bound - 1e-6:
                return False
            if not is_exact_zero_compute:
                max_ft_streak = max(1, int(self.config.max_prefill_bypass_chunks))
                if self._fast_track_debt_streak >= max_ft_streak:
                    return False
                if self._prefill_since_decode:
                    est_s = self._estimate_prefill_chunk_s_locked(slot)
                    target_s = float(self.config.active_decode_target_stall_s)
                    stack_cap = target_s if target_s > 0.0 else pause_bound
                    if self._fast_track_time_since_decode_s + est_s > stack_cap + 1e-6:
                        return False
        return True

    def _eligible_prefill_candidates_locked(self, live_prefill: Sequence[V3Slot], *, has_live_decode: bool) -> Sequence[V3Slot]:
        if not live_prefill or self._draining is not None:
            return live_prefill
        smooth_hold = (
            len(live_prefill) == 1
            and self._smooth_cold_due_s > 1e-6
            and (
                self._smooth_cold_slot_id is None
                or live_prefill[0].slot_id == self._smooth_cold_slot_id
            )
        )
        if has_live_decode and (self._decode_due_s > 1e-6 or smooth_hold):
            override_due = self._prefill_bypass_streak >= max(1, int(self.config.max_prefill_bypass_chunks))
            if override_due and any(not self._is_fast_track_prefill_locked(s) for s in live_prefill):
                return ()
            return [s for s in live_prefill if self._is_fast_track_prefill_locked(s)]
        return live_prefill

    def _pick_prefill_candidate_locked(self, candidates: Sequence[V3Slot], *, has_live_decode: bool) -> V3Slot:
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
        chunk = (
            self._active_decode_prefill_chunk_tokens_locked(0)
            if has_live_decode
            else int(self.config.active_decode_prefill_chunk_tokens)
        )
        drr_threshold = 4 * max(1, int(self.config.prefill_drr_quantum_tokens))

        def _score(slot: V3Slot) -> tuple[bool, int, bool, int, tuple[int, int], float, int]:
            ssd_pending = bool(
                isinstance(slot.metadata, Mapping) and slot.metadata.get("_ssd_prefetch_pending")
            )
            prio = -self._eff_prio_locked(slot)
            drr_overdue = (not has_live_decode) and slot.prefill_deficit_tokens >= drr_threshold
            waiters = (
                self.prefix_waiter.follower_count(slot.prefix_key)
                if (slot.is_prefix_leader and not slot.prefix_published and slot.prefix_key is not None)
                else 0
            )
            eff_rem = self._eff_rem_locked(slot)
            if self.qwen4_capacity is not None and chunk > 0:
                rem_key = (1, eff_rem) if eff_rem <= chunk else ((eff_rem + chunk - 1) // chunk, 0)
            else:
                rem_key = (eff_rem, 0)
            return (ssd_pending, prio, not drr_overdue, 0 if waiters > 0 else 1, rem_key, slot.submitted_s, slot.slot_id)

        return min(candidates, key=_score)

    def _update_prefill_fairness_locked(
        self, chosen: V3Slot, *, chosen_prio: int, was_forced: bool, consumed: int, had_live_decoders: bool,
    ) -> None:
        """Bound consecutive priority/SRPT bypasses to one forced turn and preserve idle full-width DRR."""
        quantum = max(1, int(self.config.prefill_drr_quantum_tokens))
        chosen.prefill_deficit_tokens = 0 if had_live_decoders else max(0, chosen.prefill_deficit_tokens - quantum)
        chosen_order = (chosen.submitted_s, chosen.slot_id)
        bypassed_other = False
        for other in self._prefill:
            if other is chosen or other.is_terminal or other.cancel_event.is_set():
                continue
            other_prio = self._eff_prio_locked(other)
            if (other.submitted_s, other.slot_id) < chosen_order or chosen_prio > other_prio:
                bypassed_other = True
            elif not had_live_decoders and consumed > 0 and chosen_prio == other_prio:
                other.prefill_deficit_tokens += quantum if consumed >= 64 else consumed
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
        """Choose between prefill chunk, decode microbatch, or postcommit (non-HOL)."""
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
            live_prefill_all = [s for s in self._prefill if not s.cancel_event.is_set()]
            now_mono = time.monotonic()
            ready_prefill = [
                s
                for s in live_prefill_all
                if not self._slot_is_ssd_pending_locked(s, now_mono)
            ]
            has_parked_ssd = len(ready_prefill) < len(live_prefill_all)
            can_park_ssd = has_parked_ssd and callable(
                getattr(self.hooks, "wait_ssd_prefetch", None)
            )
            live_prefill = (
                ready_prefill
                if (ready_prefill or can_park_ssd)
                else live_prefill_all
            )
            affordable_prefill = [
                s for s in live_prefill if self._slot_dense_cow_handoff_fits_locked(s)
            ]
            has_cow_blocked_prefill = len(affordable_prefill) < len(live_prefill)
            if has_cow_blocked_prefill:
                live_prefill = affordable_prefill
            now_check = self.clock()
            live_decode = [
                s for s in self._decode_ready
                if self._is_decode_slot_runnable_locked(s, now_check)
            ]
            has_prefill = bool(live_prefill)
            has_v3_decode = bool(live_decode)
            has_external_decode = self._has_external_decode_locked()
            has_any_decode = has_v3_decode or has_external_decode
            has_post = bool(self._postcommit)
            if not has_prefill:
                self._prefill_bypass_streak = 0
            if len(live_prefill) != 1 or (
                self._smooth_cold_slot_id is not None
                and live_prefill[0].slot_id != self._smooth_cold_slot_id
            ):
                self._smooth_cold_due_s = 0.0
                self._smooth_cold_target_s = 0.0
                self._smooth_cold_slot_id = None
            if not has_v3_decode:
                self._v3_decode_due_after_prefill = False
            if not has_any_decode:
                self._decode_due_s = 0.0
                self._smooth_cold_due_s = 0.0
                self._smooth_cold_target_s = 0.0
                self._smooth_cold_slot_id = None
                self._prefill_since_decode = False
                self._v3_decode_due_after_prefill = False
                self._decode_yield_requested = False
                self._last_prefill_s = 0.0
                self._external_debt_started_s = None
                self._fast_track_time_since_decode_s = 0.0
                self._fast_track_debt_streak = 0
            elif not has_prefill and not has_cow_blocked_prefill and not has_external_decode:
                # V3-only decode with no waiting prefills clears stale debt.
                self._decode_due_s = 0.0
                self._smooth_cold_due_s = 0.0
                self._smooth_cold_target_s = 0.0
                self._smooth_cold_slot_id = None
                self._prefill_since_decode = False
                self._v3_decode_due_after_prefill = False
                self._decode_yield_requested = False
                self._last_prefill_s = 0.0
                self._fast_track_time_since_decode_s = 0.0
                self._fast_track_debt_streak = 0
            if not has_prefill and not has_v3_decode:
                if any(s.cancel_event.is_set() for s in self._prefill):
                    return "prefill"
                if any(s.cancel_event.is_set() for s in self._decode_ready):
                    return "decode"
                return "postcommit" if has_post else "idle"
            if has_prefill and not has_any_decode:
                self._next_prefill_slot = self._pick_prefill_candidate_locked(live_prefill, has_live_decode=False)
                return "prefill"
            if has_prefill and not has_v3_decode and has_external_decode:
                # Only external solo can repay decode debt: return cleanly ("idle")
                # when debt is outstanding, while keeping a finite next-read
                # deadline for waiting prompts and a bounded fast path for cheap
                # follow-ups.
                now = self.clock()
                candidates = (
                    ()
                    if self._decode_yield_requested
                    else self._eligible_prefill_candidates_locked(live_prefill, has_live_decode=True)
                )
                if not candidates:
                    deadline_s = float(self.config.external_prefill_deadline_s)
                    if (
                        self._decode_due_s > 1e-6 or self._smooth_cold_due_s > 1e-6 or self._decode_yield_requested
                    ) and self._external_debt_started_s is None:
                        self._external_debt_started_s = now
                        self._smooth_cold_target_s = self._smooth_cold_due_s
                    if deadline_s > 0.0 and self._smooth_cold_due_s > 1e-6:
                        smooth_target = max(self._smooth_cold_target_s, self._smooth_cold_due_s)
                        deadline_s = max(deadline_s, min(1.0, smooth_target + 0.05))
                    deadline_due = (
                        deadline_s > 0.0
                        and self._external_debt_started_s is not None
                        and (now - self._external_debt_started_s) >= deadline_s
                    )
                    if deadline_due:
                        self._external_debt_started_s = now
                        self._decode_yield_requested = False
                        self._next_prefill_slot = self._pick_prefill_candidate_locked(
                            live_prefill, has_live_decode=True
                        )
                        return "prefill"
                    return "postcommit" if has_post else "idle"
                next_slot = self._pick_prefill_candidate_locked(candidates, has_live_decode=True)
                if self._prefill_since_decode and self._eff_rem_locked(next_slot) > 0:
                    est_s = self._estimate_prefill_chunk_s_locked(next_slot)
                    target_s = float(self.config.active_decode_target_stall_s)
                    stack_cap = target_s if target_s > 0.0 else float(self.config.max_decode_pause_s)
                    if self._fast_track_time_since_decode_s + est_s > stack_cap + 1e-6:
                        return "postcommit" if has_post else "idle"
                self._next_prefill_slot = next_slot
                return "prefill"
            # A serial prompt just spent its read time, a partial warm restore
            # yielded cleanly, or external solo repayment cleared _prefill_since_decode
            # while runnable V3 peers still have not taken their own decode turn.
            if (
                after_prefill
                or not has_prefill
                or self._decode_yield_requested
                or (self._v3_decode_due_after_prefill and not self._prefill_since_decode)
            ):
                return "decode"

            candidates = self._eligible_prefill_candidates_locked(live_prefill, has_live_decode=True)
            if not candidates:
                return "decode"
            next_slot = self._pick_prefill_candidate_locked(candidates, has_live_decode=True)
            # Only guard against stacking a second read after a prefill already ran since the
            # last completed decode, so positive monotonic ticks and over-budget chunks never
            # starve the first waiting read once decode debt clears.
            if self._prefill_since_decode:
                now = self.clock()
                oldest_decode = min(
                    (s.last_decode_s if s.last_decode_s is not None else s.submitted_s)
                    for s in live_decode
                )
                decode_wait_s = max(0.0, now - oldest_decode)
                est_s = self._estimate_prefill_chunk_s_locked(next_slot)
                if (
                    decode_wait_s >= self.config.max_decode_pause_s
                    or decode_wait_s + est_s > self.config.max_decode_pause_s + 1e-6
                ):
                    return "decode"
                if self._eff_rem_locked(next_slot) > 0:
                    target_s = float(self.config.active_decode_target_stall_s)
                    if (
                        target_s > 0.0
                        and self._fast_track_time_since_decode_s + est_s > target_s + 1e-6
                    ):
                        return "decode"
            self._next_prefill_slot = next_slot
            return "prefill"

    def _select_prefill_slot_locked(self) -> V3Slot | None:
        """SRPT + Priority + Prefix-Leader boost + bounded anti-starvation selector."""
        self._prefill = [s for s in self._prefill if not s.is_terminal]
        if not self._prefill:
            return None
        live_prefill = [s for s in self._prefill if not s.cancel_event.is_set()]
        if not live_prefill:
            return self._prefill[0]
        affordable = [
            s for s in live_prefill if self._slot_dense_cow_handoff_fits_locked(s)
        ]
        if affordable:
            live_prefill = affordable
        has_live_decode = self._has_any_active_decoder_locked()
        candidates = self._eligible_prefill_candidates_locked(live_prefill, has_live_decode=has_live_decode)
        return self._pick_prefill_candidate_locked(candidates or live_prefill, has_live_decode=has_live_decode)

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

    def _plan_packed_prefill_batch_locked(
        self,
        primary_slot: V3Slot,
        *,
        has_live_decoders: bool,
    ) -> PackedPrefillBatch | None:
        """Pack >= 2 eligible text-only prefill slots into one shared-MoE batch."""
        if self._draining is not None:
            return None
        packed_hook = getattr(self.hooks, "prefill_packed_batch", None)
        if not callable(packed_hook):
            return None
        supports_packed = getattr(self.hooks, "supports_packed_prefill", None)
        if supports_packed is not None and not bool(
            supports_packed() if callable(supports_packed) else supports_packed
        ):
            return None

        def _is_packable(slot: V3Slot) -> bool:
            if slot.is_terminal or slot.cancel_event.is_set():
                return False
            if _slot_is_multimodal(slot):
                return False
            if not self._slot_dense_cow_handoff_fits_locked(slot):
                return False
            # Only keep an unpublished prefix leader on the single-slot path when
            # followers are actively waiting on it OR when COW prefix publication
            # needs to build/publish its shared prefix checkpoint first. Unique
            # Turn-1/Turn-2 requests (0 followers, no unreached COW boundary) are
            # registered as 0-follower leaders by prefix coalescing and MUST pack
            # freely (their prefix_ticket is completed/cancelled in
            # _run_packed_prefill_batch).
            if slot.is_prefix_leader and not slot.prefix_published:
                waiters = (
                    self.prefix_waiter.follower_count(slot.prefix_key)
                    if slot.prefix_key is not None
                    else 0
                )
                if waiters > 0:
                    return False
                if (
                    self.config.enable_cow_prefix
                    and 0 < slot.shared_prefix_tokens < slot.prompt_len
                    and slot.prompt_tokens_done < slot.shared_prefix_tokens
                ):
                    return False
            return True

        if not _is_packable(primary_slot):
            return None

        live_prefill = [s for s in self._prefill if _is_packable(s)]
        if len(live_prefill) < 2:
            return None
        has_ext = self._has_external_decode_locked() if has_live_decoders else False
        n_v3 = 0
        if has_live_decoders and self._decode_ready:
            now = self.clock()
            n_v3 = sum(
                1
                for s in self._decode_ready
                if self._is_decode_slot_runnable_locked(s, now)
            )
        total_concurrency = n_v3 + len(live_prefill)
        wide_burst = bool(
            has_live_decoders
            and not has_ext
            and total_concurrency > _BURST_PACKED_WIDE_CONCURRENCY
        )
        multi_agent_burst = bool(
            wide_burst
            or (
                has_live_decoders
                and not has_ext
                and len(live_prefill) >= _BURST_PACKED_MIN_WAITING
            )
        )
        eligible = (
            list(self._eligible_prefill_candidates_locked(live_prefill, has_live_decode=has_live_decoders))
            if (has_live_decoders and not multi_agent_burst)
            else live_prefill
        )
        pack_pool = [s for s in eligible if _is_packable(s)]
        if primary_slot not in pack_pool:
            pack_pool.insert(0, primary_slot)
        if len(pack_pool) < 2:
            return None

        def _slot_ready_for_compute(s: V3Slot) -> bool:
            return bool(s.prompt_tokens_done > 0 or s.warm_restore_yielded)

        def _slot_ssd_pending(s: V3Slot) -> bool:
            return bool(isinstance(s.metadata, Mapping) and s.metadata.get("_ssd_prefetch_pending"))

        # Order: already-restored peers ahead of unrestored peers (and SSD-pending last)
        # so multi-slot compute packs at 0 ms restore overhead instead of stalling behind
        # an unrestored slot's warm-restore yield.
        primary_prio = self._eff_prio_locked(primary_slot)
        peers = [s for s in pack_pool if s is not primary_slot]
        peers.sort(
            key=lambda s: (
                _slot_ssd_pending(s),
                not _slot_ready_for_compute(s),
                -self._eff_prio_locked(s),
                self._eff_rem_locked(s),
                s.submitted_s,
                s.slot_id,
            )
        )
        ordered_candidates = [primary_slot, *peers]
        if not _slot_ready_for_compute(primary_slot) and not _slot_ssd_pending(primary_slot):
            ready_same_or_higher = [
                s
                for s in peers
                if _slot_ready_for_compute(s)
                and not _slot_ssd_pending(s)
                and self._eff_prio_locked(s) >= primary_prio
            ]
            if len(ready_same_or_higher) >= 1:
                promoted_ids = {int(s.slot_id) for s in ready_same_or_higher}
                ordered_candidates = [
                    *ready_same_or_higher,
                    primary_slot,
                    *(s for s in peers if int(s.slot_id) not in promoted_ids),
                ]
        max_slots = 16 if has_live_decoders else 32
        chosen_slots = tuple(ordered_candidates[:max_slots])
        if len(chosen_slots) < 2:
            return None

        max_kv = max(int(s.prompt_tokens_done) for s in chosen_slots)
        dev_cap = self.config.device_profile.prefill_chunk_tokens_for_context(
            0,
            kv_len=max_kv,
            requested_chunk_cap=self.config.prefill_chunk_tokens,
        )
        upper_packed = min(2048, max(128, int(dev_cap)))
        step_budget_s = 0.0
        est_restore_s = 0.0
        min_chunk_tokens = 1
        estimate_compute_fn: Callable[[int, int], float] | None = None
        max_tokens_fn: Callable[[float, int], int] | None = None
        if not has_live_decoders:
            total_budget = upper_packed
            adaptive_cap = 0
        else:
            # Share ONE fixed MoE weight-read floor across K packed slots while
            # matching the pacing regime to concurrency:
            # - Low concurrency (<= 3 waiting) or external solo decoder: strict
            #   low-stutter pacing (p95 <= 80 ms, 0 freezes >= 250 ms).
            # - Moderate burst (>= 4 waiting, total <= 24): full < 225 ms combined
            #   budget (lifts off single-slot target_s while staying < 250 ms).
            # - Wide wave (>= 4 waiting, total > 24, e.g. B=32/48/64): 320 ms
            #   packed step budget so 4..16 slots pack 1,024-2,048 tokens with 1x
            #   MoE read instead of collapsing into serial B=1 chunks.
            v3_rd = float(self._last_decode_time_s) if n_v3 > 0 else 0.0
            if n_v3 >= _WIDE_DECODE_MIN_DECODERS and v3_rd <= 0.0:
                v3_rd = _WIDE_DECODE_MIN_ROUND_S
            ext_rd = float(self._ewma_external_decode_round_s or 0.0) if has_ext else 0.0
            dec_rd = (v3_rd + 2.0 * ext_rd) if (n_v3 > 0 and has_ext) else max(v3_rd, ext_rd)
            target_s = float(self.config.active_decode_target_stall_s)
            wide_budget_s = max(0.0, _WIDE_DECODE_COMBINED_STALL_BUDGET_S - dec_rd)
            waiting_pack_count = len(pack_pool)
            if wide_burst:
                step_budget_s = max(wide_budget_s, _BURST_PACKED_STEP_BUDGET_S)
            elif has_ext or waiting_pack_count < _BURST_PACKED_MIN_WAITING:
                if target_s > 0.0:
                    step_budget_s = min(target_s, wide_budget_s)
                else:
                    step_budget_s = wide_budget_s
            else:
                step_budget_s = wide_budget_s
            fixed_s = max(0.0, float(self._ewma_prefill_fixed_s))
            if (
                self._ewma_affine_samples == 0
                and target_s > _SMOOTH_STREAM_GAP_THRESHOLD_S
            ):
                fixed_s = max(fixed_s, _WIDE_DECODE_DEFAULT_MOE_FIXED_FLOOR_S)
            ewma_rate = (
                float(self._ewma_prefill_s_per_tok)
                if (
                    self._ewma_prefill_s_per_tok is not None
                    and self._ewma_prefill_s_per_tok > 1e-9
                )
                else 0.0
            )
            init_rate_fn = self._initial_prefill_s_per_tok_locked

            def _rate_for_kv(kv_l: int) -> float:
                if ewma_rate > 1e-9:
                    return ewma_rate
                return max(1e-9, float(init_rate_fn(kv_len=max(0, int(kv_l)))))

            def _estimate_compute_s(toks: int, kv_l: int) -> float:
                t_n = max(0, int(toks))
                if t_n <= 0:
                    return 0.0
                return fixed_s + float(t_n) * _rate_for_kv(kv_l)

            def _max_tokens_for_budget(avail_s: float, kv_l: int) -> int:
                marg = float(avail_s) - fixed_s
                if marg <= 0.0:
                    return 0
                raw = int(math.floor(marg / _rate_for_kv(kv_l)))
                if raw >= 128:
                    aligned = (raw // 64) * 64
                elif raw >= 32:
                    aligned = (raw // 16) * 16
                else:
                    aligned = raw
                return max(0, min(upper_packed, aligned))

            min_chunk_tokens = min(
                upper_packed,
                max(1, int(self.config.active_decode_min_prefill_chunk_tokens)),
            )
            fitted_budget = _max_tokens_for_budget(step_budget_s, max_kv)
            total_budget = max(min_chunk_tokens, min(upper_packed, fitted_budget))
            adaptive_cap = total_budget
            est_restore_s = (
                min(
                    _WIDE_DECODE_MAX_RESTORE_MARGIN_S,
                    max(0.0, float(self._ewma_first_chunk_non_compute_s)),
                )
                if self._ewma_first_chunk_non_compute_s is not None
                else 0.0
            )
            estimate_compute_fn = _estimate_compute_s
            max_tokens_fn = _max_tokens_for_budget

        # Fair per-slot slice cap prevents slot 0 from swallowing total_budget and
        # collapsing the batch to a serial B=1 fallback while still allowing short
        # suffixes to finish cleanly inside the packed batch.
        per_slot_cap = 0
        if len(chosen_slots) >= 2 and total_budget >= 64:
            target_k = min(len(chosen_slots), 4 if total_budget >= 512 else 2)
            cap_budget = int(total_budget)
            if (
                has_live_decoders
                and step_budget_s > 0.0
                and est_restore_s > 0.005
                and callable(max_tokens_fn)
            ):
                # Price the actual compute window left after unrestored slots among
                # the first k candidates restore, so slow warm restores still pack
                # K >= 4 live slots instead of letting 2-3 slots exhaust the step.
                for cand_k in range(target_k, 1, -1):
                    need_restores = sum(
                        1 for s in chosen_slots[:cand_k] if not _slot_ready_for_compute(s)
                    )
                    if need_restores <= 0:
                        target_k = cand_k
                        break
                    avail_compute_s = step_budget_s - float(need_restores) * est_restore_s
                    if avail_compute_s <= 0.0:
                        continue
                    post_restore_toks = min(
                        int(total_budget),
                        int(max_tokens_fn(avail_compute_s, max_kv)),
                    )
                    if post_restore_toks >= cand_k * 32:
                        target_k = cand_k
                        cap_budget = post_restore_toks
                        break
            per_slot_cap = max(32, int(cap_budget) // max(2, int(target_k)))

        batch_n = len(chosen_slots)
        contexts: list[RoundContext] = []
        for s in chosen_slots:
            rsi = s.build_round_slot_input(
                batch_size=batch_n,
                page_size_tokens=self.config.page_size_tokens,
            )
            contexts.append(
                RoundContext(
                    slot_id=s.slot_id,
                    generation=s.generation,
                    request_id=s.request_id,
                    phase="prefill",
                    prefill_len=s.prompt_len,
                    prefill_done=s.prompt_tokens_done,
                    request_width=min(max(1, s.remaining_prefill_tokens), total_budget),
                    batch_size=batch_n,
                    microbatch_index=0,
                    microbatch_count=1,
                    microbatch_rows=total_budget,
                    profile_digest=s.execution_profile_digest,
                    compute_mode=s.compute_mode,
                    bank_schema_version=s.bank_schema_version,
                    kv_layout=s.kv_layout,
                    rng=s.rng,
                    cancel_event=s.cancel_event,
                    cb_work_cap=self.config.device_profile.max_work_units_per_cb,
                    slot_input=rsi,
                    should_yield_after_restore=lambda restore_s, suffix_toks, kv_l, _slot=s: (
                        self.should_yield_after_partial_restore(
                            restore_s, suffix_toks, kv_len=kv_l, slot=_slot
                        )
                    ),
                )
            )
        return PackedPrefillBatch(
            slots=chosen_slots,
            contexts=tuple(contexts),
            total_token_budget=int(total_budget),
            has_live_decoders=bool(has_live_decoders),
            adaptive_cap=int(adaptive_cap),
            step_budget_s=float(step_budget_s),
            est_restore_s=float(est_restore_s),
            min_chunk_tokens=int(min_chunk_tokens),
            per_slot_token_cap=int(per_slot_cap),
            estimate_compute_s=estimate_compute_fn,
            max_tokens_for_budget=max_tokens_fn,
        )

    def _run_packed_prefill_batch(
        self,
        batch: PackedPrefillBatch,
        *,
        had_debt_before: bool,
        has_live_decoders: bool,
        chosen_prio: int,
        was_forced: bool,
    ) -> bool:
        """Execute one packed multi-request prefill batch and settle all touched slots."""
        before_state = {
            int(s.slot_id): (
                int(s.prefix_restored_tokens),
                int(s.prefix_matched_tokens),
                bool(s.prefill_chunks_run == 0 and not s.warm_restore_yielded),
            )
            for s in batch.slots
        }
        started = self.clock()
        try:
            with batch_round_context_scope(batch.contexts):
                results_map = self.hooks.prefill_packed_batch(batch)
        except BaseException as exc:
            _detach_exception_traceback(exc)
            fail_now = self.clock()
            terminals_err: list[V3Slot] = []
            cancel_leader_tickets_err: list[PrefixWaitTicket] = []
            fail_leader_tickets_err: list[PrefixWaitTicket] = []
            with self._lock:
                if self._has_any_active_decoder_locked():
                    dt_err = max(0.0, fail_now - started)
                    self._charge_prefill_debt_locked(
                        dt_err,
                        now=fail_now,
                        slot=batch.slots[0],
                        used_fast_track=had_debt_before,
                        record_overrun=True,
                    )
                for s in batch.slots:
                    if s.is_terminal:
                        self._remove_from_phase_queues_locked(s)
                        if int(s.slot_id) >= 0 and s not in self._pending_slot_releases:
                            self._pending_slot_releases.append(s)
                    elif s.cancel_event.is_set():
                        if (
                            s.is_prefix_leader
                            and not s.prefix_published
                            and s.prefix_ticket is not None
                        ):
                            cancel_leader_tickets_err.append(s.prefix_ticket)
                        self._release_active_slot_locked(
                            s,
                            phase=RequestPhase.CANCELLED,
                            stop_reason=StopReason.CANCELLED,
                            now=fail_now,
                        )
                        terminals_err.append(s)
                    else:
                        if (
                            s.is_prefix_leader
                            and not s.prefix_published
                            and s.prefix_ticket is not None
                        ):
                            fail_leader_tickets_err.append(s.prefix_ticket)
                        s.error = exc
                        self._release_active_slot_locked(
                            s,
                            phase=RequestPhase.FAILED,
                            stop_reason=StopReason.ERROR,
                            now=fail_now,
                        )
                        terminals_err.append(s)
            for ticket in cancel_leader_tickets_err:
                self.prefix_waiter.cancel_leader(ticket, reason="leader_cancelled")
            for ticket in fail_leader_tickets_err:
                self.prefix_waiter.fail_leader(ticket, exc, promote_next=True)
            if terminals_err:
                self._notify_terminals(terminals_err)
            return True

        ended = self.clock()
        terminals: list[V3Slot] = []
        cancel_leader_tickets: list[PrefixWaitTicket] = []
        publish_leader_calls: list[
            tuple[V3Slot, PrefixWaitTicket, Sequence[Any], Mapping[str, Any] | None, int]
        ] = []
        settled_work = False
        with self._lock:
            dt = max(0.0, ended - started)
            total_consumed = 0
            computed_slots = 0
            any_done = False
            any_yield = False
            had_any_result = False
            any_ssd_pending_only = True
            total_non_compute = 0.0
            compute_vals: list[float] = []
            any_outlier = False

            for s in batch.slots:
                res = results_map.get(int(s.slot_id)) if isinstance(results_map, Mapping) else None
                if res is None:
                    continue
                had_any_result = True
                before_restored, before_matched, _was_first = before_state[int(s.slot_id)]
                consumed = max(0, int(res.tokens_consumed))
                is_cow_deferred_yield = bool(
                    getattr(res, "cow_handoff_deferred", False)
                    and consumed == 0
                    and not res.done_prefill
                    and not res.finished
                )
                is_ssd_pending_yield = bool(
                    not is_cow_deferred_yield
                    and res.yield_to_decode
                    and consumed == 0
                    and not res.done_prefill
                    and not res.finished
                    and (
                        bool(getattr(res, "ssd_prefetch_yield", False))
                        or (
                            isinstance(s.metadata, Mapping)
                            and s.metadata.get("_ssd_prefetch_pending")
                        )
                    )
                )
                is_zero_work_defer = is_ssd_pending_yield or is_cow_deferred_yield
                is_restore_yield = bool(
                    res.yield_to_decode
                    and consumed == 0
                    and not res.done_prefill
                    and not res.finished
                    and not is_zero_work_defer
                )
                if is_cow_deferred_yield:
                    self._cow_deferred_slot_ids.add(int(s.slot_id))
                if not is_zero_work_defer:
                    any_ssd_pending_only = False
                if res.yield_to_decode:
                    any_yield = True
                if res.is_compile_or_io_outlier:
                    any_outlier = True
                if not is_zero_work_defer and _was_first and not res.is_compile_or_io_outlier:
                    nc_dt = float(res.non_compute_elapsed_s or 0.0)
                    if math.isfinite(nc_dt) and nc_dt >= 0.0:
                        clamped_nc = min(_WIDE_DECODE_MAX_RESTORE_MARGIN_S, nc_dt)
                        if self._ewma_first_chunk_non_compute_s is None:
                            self._ewma_first_chunk_non_compute_s = clamped_nc
                        else:
                            self._ewma_first_chunk_non_compute_s = (
                                0.7 * self._ewma_first_chunk_non_compute_s + 0.3 * clamped_nc
                            )
                if not is_zero_work_defer and res.compute_elapsed_s is not None:
                    compute_vals.append(max(0.0, float(res.compute_elapsed_s)))
                total_non_compute += max(0.0, float(res.non_compute_elapsed_s or 0.0))

                restored_delta = max(0, int(s.prefix_restored_tokens) - before_restored)
                matched_delta = max(0, int(s.prefix_matched_tokens) - before_matched)
                if restored_delta > 0:
                    self.stats.prefix_restored_tokens += restored_delta
                if matched_delta > 0:
                    self.stats.prefix_matched_tokens += matched_delta
                if consumed > 0 or restored_delta > 0 or res.done_prefill or res.first_token_emitted or res.finished:
                    settled_work = True
                s.prompt_tokens_done = min(s.prompt_len, s.prompt_tokens_done + consumed)
                if is_restore_yield:
                    s.warm_restore_yielded = True
                elif not is_zero_work_defer and (consumed > 0 or res.done_prefill or res.finished):
                    s.prefill_chunks_run += 1
                    self.stats.prefill_chunks += 1
                if consumed > 0:
                    total_consumed += consumed
                    computed_slots += 1
                    self.stats.prefix_recomputed_tokens += consumed
                    if s.cow_view is not None:
                        s.cow_view.append_tail_tokens(consumed)
                if res.first_token_emitted and s.first_token_s is None:
                    s.first_token_s = ended
                    self.stats.record_ttft(s.ttft_s or 0.0)
                if res.done_prefill or res.finished or s.remaining_prefill_tokens == 0:
                    any_done = True

                if s.is_terminal:
                    self._remove_from_phase_queues_locked(s)
                    if int(s.slot_id) >= 0 and s not in self._pending_slot_releases:
                        self._pending_slot_releases.append(s)
                elif s.cancel_event.is_set() or res.stop_reason == StopReason.CANCELLED:
                    s.cancel_event.set()
                    if (
                        s.is_prefix_leader
                        and not s.prefix_published
                        and s.prefix_ticket is not None
                    ):
                        cancel_leader_tickets.append(s.prefix_ticket)
                    self._release_active_slot_locked(
                        s,
                        phase=RequestPhase.CANCELLED,
                        stop_reason=StopReason.CANCELLED,
                        now=ended,
                    )
                    terminals.append(s)
                else:
                    if (
                        not is_restore_yield
                        and not is_zero_work_defer
                        and s.is_prefix_leader
                        and not s.prefix_published
                        and s.prefix_ticket is not None
                        and s.prompt_tokens_done >= s.shared_prefix_tokens
                    ):
                        s.prefix_published = True
                        page_size = self.config.page_size_tokens
                        n_pages = (
                            (s.shared_prefix_tokens + page_size - 1) // page_size
                            if s.shared_prefix_tokens > 0
                            else 0
                        )
                        if res.prefix_page_payloads is not None:
                            payloads: Sequence[Any] = res.prefix_page_payloads
                        elif self._driver_manages_cow_cursor():
                            payloads = ()
                        elif s.cow_view is not None:
                            payloads = [
                                s.cow_view.read_page(i)
                                if i < s.cow_view.total_page_count
                                else bytes(page_size)
                                for i in range(n_pages)
                            ]
                        else:
                            payloads = [bytes(page_size) for _ in range(n_pages)]
                        vis_epoch = self._visibility_epoch
                        self._visibility_epoch += 1
                        publish_leader_calls.append(
                            (
                                s,
                                s.prefix_ticket,
                                payloads,
                                res.prefix_aux_snapshot,
                                vis_epoch,
                            )
                        )
                    if res.finished:
                        s.stop_reason = res.stop_reason
                        self._remove_from_phase_queues_locked(s)
                        s.phase = RequestPhase.POSTCOMMIT
                        self._postcommit.append(s)
                    elif res.done_prefill or s.remaining_prefill_tokens == 0:
                        self._remove_from_phase_queues_locked(s)
                        s.phase = RequestPhase.DECODE_READY
                        s.last_decode_s = ended
                        self._decode_ready.append(s)

            if computed_slots >= 2:
                self.stats.packed_prefill_batches += 1
                self.stats.packed_prefill_slots += computed_slots
                self.stats.packed_prefill_tokens += total_consumed

            only_ssd_pending = bool(had_any_result and any_ssd_pending_only)
            if self._has_any_active_decoder_locked():
                if not only_ssd_pending:
                    self._charge_prefill_debt_locked(
                        dt,
                        now=ended,
                        slot=batch.slots[0],
                        used_fast_track=had_debt_before,
                        record_overrun=True,
                        done_prefill=any_done,
                    )
                hit_budget = bool(
                    not only_ssd_pending
                    and (
                        not had_any_result
                        or (
                            batch.step_budget_s > 0.0
                            and (
                                total_consumed > 0
                                or dt >= batch.step_budget_s * 0.5
                                or (
                                    isinstance(results_map, Mapping)
                                    and len(results_map) < len(batch.slots)
                                )
                            )
                        )
                    )
                )
                if any_yield or hit_budget:
                    self._decode_yield_requested = True

            if settled_work or terminals:
                self._cow_deferred_slot_ids.clear()
            self._sync_retained_extra_dense_cow_locked()

            if total_consumed > 0:
                compute_dt_est = max(compute_vals) if compute_vals else None
                self._update_prefill_ewma_locked(
                    consumed=total_consumed,
                    chunk_cap=batch.adaptive_cap if has_live_decoders else 0,
                    wall_dt=dt,
                    compute_elapsed_s=compute_dt_est,
                    non_compute_elapsed_s=total_non_compute,
                    is_compile_or_io_outlier=any_outlier,
                    is_clipped_tail=bool(total_consumed < batch.total_token_budget),
                    done_prefill=any_done,
                    request_id=batch.slots[0].request_id,
                )
                if self._draining is None:
                    self._update_prefill_fairness_locked(
                        batch.slots[0],
                        chosen_prio=chosen_prio,
                        was_forced=was_forced,
                        consumed=total_consumed,
                        had_live_decoders=has_live_decoders,
                    )

        if settled_work:
            progress_heartbeat.tick()
        for ticket in cancel_leader_tickets:
            self.prefix_waiter.cancel_leader(ticket, reason="leader_cancelled")
        for s_pub, leader_ticket, payloads, aux_snap, vis_epoch in publish_leader_calls:
            published_ckpt = self.prefix_waiter.complete_leader(
                leader_ticket,
                page_payloads=payloads,
                page_size_tokens=self.config.page_size_tokens,
                aux_snapshot=aux_snap,
                visibility_epoch=vis_epoch,
                defer_coalesce_credit=self._driver_manages_cow_cursor(),
            )
            if published_ckpt is not None:
                with self._lock:
                    if (
                        not s_pub.is_terminal
                        and s_pub.request_id in self._active
                        and s_pub.phase != RequestPhase.POSTCOMMIT
                    ):
                        leader_lease = self.cow_store.acquire_lease_for_checkpoint(
                            published_ckpt,
                            slot_id=s_pub.slot_id,
                            generation=s_pub.generation,
                        )
                        s_pub.metadata["_published_cow_lease"] = leader_lease
                        s_pub.metadata["_published_cow_checkpoint"] = published_ckpt
        if terminals:
            self._notify_terminals(terminals)
        return True

    def _run_one_prefill_chunk(self) -> bool:
        with self._lock:
            pre = self._next_prefill_slot
            self._next_prefill_slot = None
            if pre is not None and not pre.is_terminal and pre in self._prefill and (self._draining is None or pre is self._draining):
                slot = pre
            else:
                slot = self._select_prefill_slot_locked()
            if slot is None:
                return False
            if slot.cancel_event.is_set():
                # A cancellation raced the initial sweep. Run that sweep on
                # the next step, outside this lock, before any more writes.
                return True
            if self._last_prefill_slot_id is not None and slot.slot_id != self._last_prefill_slot_id:
                if any(s.slot_id == self._last_prefill_slot_id for s in self._prefill):
                    self.stats.prefill_preemptions += 1
            self._last_prefill_slot_id = slot.slot_id
            chosen_prio = self._eff_prio_locked(slot)
            was_forced = self._draining is None and self._prefill_bypass_streak >= max(1, int(self.config.max_prefill_bypass_chunks))
            had_debt_before = self._decode_due_s > 1e-6
            has_live_decoders = self._has_external_decode_locked() or any(
                not s.is_terminal and not s.cancel_event.is_set()
                for s in self._decode_ready
            )
            packed_batch = self._plan_packed_prefill_batch_locked(
                slot,
                has_live_decoders=has_live_decoders,
            )
            if packed_batch is None:
                remaining = slot.remaining_prefill_tokens
                kv_start = slot.prompt_tokens_done
                token_budget, adaptive_cap = self._plan_prefill_chunk_tokens_locked(
                    slot,
                    has_live_decoders=has_live_decoders,
                )
                full_uncontended_cap = (
                    0
                    if has_live_decoders
                    else self.config.device_profile.prefill_chunk_tokens_for_context(
                        0,
                        kv_len=kv_start,
                        requested_chunk_cap=self.config.prefill_chunk_tokens,
                    )
                )
                if remaining > 0 and token_budget <= 0:
                    token_budget = 1

                rsi = slot.build_round_slot_input(
                    batch_size=1,
                    page_size_tokens=self.config.page_size_tokens,
                )
                was_first_entry = slot.prefill_chunks_run == 0 and not slot.warm_restore_yielded
                ctx = RoundContext(
                    slot_id=slot.slot_id,
                    generation=slot.generation,
                    request_id=slot.request_id,
                    phase="prefill",
                    prefill_len=slot.prompt_len,
                    prefill_done=slot.prompt_tokens_done,
                    request_width=token_budget,
                    batch_size=1,
                    microbatch_index=0,
                    microbatch_count=1,
                    microbatch_rows=token_budget,
                    profile_digest=slot.execution_profile_digest,
                    compute_mode=slot.compute_mode,
                    bank_schema_version=slot.bank_schema_version,
                    kv_layout=slot.kv_layout,
                    rng=slot.rng,
                    cancel_event=slot.cancel_event,
                    cb_work_cap=self.config.device_profile.max_work_units_per_cb,
                    slot_input=rsi,
                    should_yield_after_restore=lambda restore_s, suffix_toks, kv_l, _slot=slot: (
                        self.should_yield_after_partial_restore(
                            restore_s, suffix_toks, kv_len=kv_l, slot=_slot
                        )
                    ),
                )
        if packed_batch is not None:
            return self._run_packed_prefill_batch(
                packed_batch,
                had_debt_before=had_debt_before,
                has_live_decoders=has_live_decoders,
                chosen_prio=chosen_prio,
                was_forced=was_forced,
            )

        before_restored = int(slot.prefix_restored_tokens)
        before_matched = int(slot.prefix_matched_tokens)
        started = self.clock()
        try:
            with round_context_scope(ctx):
                res = self.hooks.prefill_chunk(slot, token_budget=token_budget, context=ctx)
        except BaseException as exc:
            _detach_exception_traceback(exc)
            fail_now = self.clock()
            leader_ticket = None
            cancel_leader_ticket = None
            notify_slot = False
            with self._lock:
                if self._has_any_active_decoder_locked():
                    dt = max(0.0, fail_now - started)
                    self._charge_prefill_debt_locked(
                        dt,
                        now=fail_now,
                        slot=slot,
                        used_fast_track=had_debt_before,
                        record_overrun=True,
                    )
                if slot.is_terminal:
                    self._remove_from_phase_queues_locked(slot)
                    if (
                        int(slot.slot_id) >= 0
                        and slot not in self._pending_slot_releases
                    ):
                        self._pending_slot_releases.append(slot)
                elif slot.cancel_event.is_set():
                    if (
                        slot.is_prefix_leader
                        and not slot.prefix_published
                        and slot.prefix_ticket is not None
                    ):
                        cancel_leader_ticket = slot.prefix_ticket
                    self._release_active_slot_locked(
                        slot,
                        phase=RequestPhase.CANCELLED,
                        stop_reason=StopReason.CANCELLED,
                        now=self.clock(),
                    )
                    notify_slot = True
                else:
                    if (
                        slot.is_prefix_leader
                        and not slot.prefix_published
                        and slot.prefix_ticket is not None
                    ):
                        leader_ticket = slot.prefix_ticket
                    slot.error = exc
                    self._release_active_slot_locked(
                        slot,
                        phase=RequestPhase.FAILED,
                        stop_reason=StopReason.ERROR,
                        now=self.clock(),
                    )
                    notify_slot = True
            if cancel_leader_ticket is not None:
                self.prefix_waiter.cancel_leader(
                    cancel_leader_ticket, reason="leader_cancelled"
                )
            elif leader_ticket is not None:
                self.prefix_waiter.fail_leader(leader_ticket, exc, promote_next=True)
            if notify_slot:
                self._notify_terminals([slot])
            return True

        ended = self.clock()

        publish_leader_args: tuple[PrefixWaitTicket, Sequence[Any], Mapping[str, Any] | None, int] | None = None
        cancel_leader_ticket: PrefixWaitTicket | None = None
        terminals: list[V3Slot] = []
        settled_work = False

        with self._lock:
            dt = max(0.0, ended - started)
            consumed = max(0, int(res.tokens_consumed))
            is_cow_deferred_yield = bool(
                getattr(res, "cow_handoff_deferred", False)
                and consumed == 0
                and not res.done_prefill
                and not res.finished
            )
            is_ssd_pending_yield = bool(
                not is_cow_deferred_yield
                and res.yield_to_decode
                and consumed == 0
                and not res.done_prefill
                and not res.finished
                and (
                    bool(getattr(res, "ssd_prefetch_yield", False))
                    or (
                        isinstance(slot.metadata, Mapping)
                        and slot.metadata.get("_ssd_prefetch_pending")
                    )
                )
            )
            is_zero_work_defer = is_ssd_pending_yield or is_cow_deferred_yield
            is_restore_yield = bool(
                res.yield_to_decode
                and consumed == 0
                and not res.done_prefill
                and not res.finished
                and not is_zero_work_defer
            )
            if is_cow_deferred_yield:
                self._cow_deferred_slot_ids.add(int(slot.slot_id))
            if self._has_any_active_decoder_locked():
                if not is_zero_work_defer:
                    self._charge_prefill_debt_locked(
                        dt,
                        now=ended,
                        slot=slot,
                        used_fast_track=had_debt_before,
                        record_overrun=True,
                        done_prefill=bool(
                            res.done_prefill
                            or res.finished
                            or (slot.prompt_tokens_done + consumed >= slot.prompt_len)
                        ),
                    )
                if is_restore_yield or is_ssd_pending_yield:
                    self._decode_yield_requested = True
                elif is_cow_deferred_yield and not any(
                    not s.is_terminal
                    and not s.cancel_event.is_set()
                    and self._slot_dense_cow_handoff_fits_locked(s)
                    for s in self._prefill
                ):
                    self._decode_yield_requested = True
            restored_delta = max(0, int(slot.prefix_restored_tokens) - before_restored)
            matched_delta = max(0, int(slot.prefix_matched_tokens) - before_matched)
            if restored_delta > 0:
                self.stats.prefix_restored_tokens += restored_delta
            if matched_delta > 0:
                self.stats.prefix_matched_tokens += matched_delta
            settled_work = bool(
                consumed > 0 or restored_delta > 0 or res.done_prefill or res.first_token_emitted or res.finished
            )
            slot.prompt_tokens_done = min(slot.prompt_len, slot.prompt_tokens_done + consumed)
            if is_restore_yield:
                slot.warm_restore_yielded = True
            elif not is_zero_work_defer:
                slot.prefill_chunks_run += 1
                self.stats.prefill_chunks += 1
            self.stats.prefix_recomputed_tokens += consumed
            if slot.cow_view is not None and consumed > 0:
                slot.cow_view.append_tail_tokens(consumed)

            if res.first_token_emitted and slot.first_token_s is None:
                slot.first_token_s = ended
                self.stats.record_ttft(slot.ttft_s or 0.0)

            # Never resurrect or requeue a slot that was cancelled / finalized while
            # its prefill chunk (or tok0 callback) was executing.
            if slot.is_terminal:
                self._remove_from_phase_queues_locked(slot)
                if (
                    int(slot.slot_id) >= 0
                    and slot not in self._pending_slot_releases
                ):
                    self._pending_slot_releases.append(slot)
            elif slot.cancel_event.is_set() or res.stop_reason == StopReason.CANCELLED:
                slot.cancel_event.set()
                if (
                    slot.is_prefix_leader
                    and not slot.prefix_published
                    and slot.prefix_ticket is not None
                ):
                    cancel_leader_ticket = slot.prefix_ticket
                self._release_active_slot_locked(
                    slot,
                    phase=RequestPhase.CANCELLED,
                    stop_reason=StopReason.CANCELLED,
                    now=ended,
                )
                terminals.append(slot)
            else:
                if settled_work:
                    self._cow_deferred_slot_ids.clear()
                if is_cow_deferred_yield:
                    pass
                else:
                    if was_first_entry and not res.is_compile_or_io_outlier:
                        nc_dt = float(res.non_compute_elapsed_s)
                        if math.isfinite(nc_dt) and nc_dt >= 0.0:
                            clamped_nc = min(_WIDE_DECODE_MAX_RESTORE_MARGIN_S, nc_dt)
                            if self._ewma_first_chunk_non_compute_s is None:
                                self._ewma_first_chunk_non_compute_s = clamped_nc
                            else:
                                self._ewma_first_chunk_non_compute_s = (
                                    0.7 * self._ewma_first_chunk_non_compute_s + 0.3 * clamped_nc
                                )
                    unseparated_ssd = (
                        was_first_entry
                        and isinstance(slot.metadata, Mapping)
                        and slot.metadata.get("session_cache_source") == "ssd"
                    )
                    planned_full_cap = adaptive_cap if has_live_decoders else full_uncontended_cap
                    self._update_prefill_ewma_locked(
                        consumed=consumed,
                        chunk_cap=adaptive_cap if has_live_decoders else 0,
                        wall_dt=dt,
                        compute_elapsed_s=res.compute_elapsed_s,
                        non_compute_elapsed_s=res.non_compute_elapsed_s,
                        is_compile_or_io_outlier=res.is_compile_or_io_outlier,
                        unseparated_ssd_restore=unseparated_ssd,
                        is_clipped_tail=bool(planned_full_cap > 0 and consumed < planned_full_cap),
                        done_prefill=bool(res.done_prefill),
                        request_id=slot.request_id,
                    )
                    if self._draining is None:
                        self._update_prefill_fairness_locked(
                            slot, chosen_prio=chosen_prio, was_forced=was_forced,
                            consumed=consumed, had_live_decoders=has_live_decoders,
                        )
                    # Publish immutable shared checkpoint as soon as leader reaches boundary!
                    if (
                        not is_restore_yield
                        and not is_ssd_pending_yield
                        and slot.is_prefix_leader
                        and not slot.prefix_published
                        and slot.prefix_ticket is not None
                        and slot.prompt_tokens_done >= slot.shared_prefix_tokens
                    ):
                        slot.prefix_published = True
                        page_size = self.config.page_size_tokens
                        n_pages = (
                            (slot.shared_prefix_tokens + page_size - 1) // page_size
                            if slot.shared_prefix_tokens > 0
                            else 0
                        )
                        if res.prefix_page_payloads is not None:
                            payloads: Sequence[Any] = res.prefix_page_payloads
                        elif self._driver_manages_cow_cursor():
                            # Never fabricate placeholder bytes(page_size) pages on real
                            # QSA/Qwen4 drivers: empty payloads wake followers safely
                            # without polluting cow_store.
                            payloads = ()
                        elif slot.cow_view is not None:
                            payloads = [
                                slot.cow_view.read_page(i)
                                if i < slot.cow_view.total_page_count
                                else bytes(page_size)
                                for i in range(n_pages)
                            ]
                        else:
                            payloads = [bytes(page_size) for _ in range(n_pages)]
                        vis_epoch = self._visibility_epoch
                        self._visibility_epoch += 1
                        publish_leader_args = (
                            slot.prefix_ticket,
                            payloads,
                            res.prefix_aux_snapshot,
                            vis_epoch,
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
            self._sync_retained_extra_dense_cow_locked()

        if settled_work:
            progress_heartbeat.tick()

        # Complete/cancel prefix leader strictly OUTSIDE self._lock.
        if cancel_leader_ticket is not None:
            self.prefix_waiter.cancel_leader(
                cancel_leader_ticket, reason="leader_cancelled"
            )
        if publish_leader_args is not None:
            leader_ticket, payloads, aux_snap, vis_epoch = publish_leader_args
            published_ckpt = self.prefix_waiter.complete_leader(
                leader_ticket,
                page_payloads=payloads,
                page_size_tokens=self.config.page_size_tokens,
                aux_snapshot=aux_snap,
                visibility_epoch=vis_epoch,
                defer_coalesce_credit=self._driver_manages_cow_cursor(),
            )
            if published_ckpt is not None:
                with self._lock:
                    if (
                        not slot.is_terminal
                        and slot.request_id in self._active
                        and slot.phase != RequestPhase.POSTCOMMIT
                    ):
                        leader_lease = self.cow_store.acquire_lease_for_checkpoint(
                            published_ckpt,
                            slot_id=slot.slot_id,
                            generation=slot.generation,
                        )
                        slot.metadata["_published_cow_lease"] = leader_lease
                        slot.metadata["_published_cow_checkpoint"] = published_ckpt

        if terminals:
            self._notify_terminals(terminals)
        return True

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
                if self._qwen4_growth_fits(slots, need_peak, cand):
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
        merging_cohort, _, isolated_cohort = capacity._partition_ar_sampler_slots(cohort)
        cohort_uses_paged, _ = capacity._uses_paged_layout(cohort)
        if not cohort_uses_paged:
            cohort_id_set = {id(s) for s in cohort}
            other_active = [s for s in active if id(s) not in cohort_id_set]
            if isolated_cohort and len(merging_cohort) >= 2:
                join_peak = (
                    Qwen4BatchCapacity.peak(
                        capacity,
                        merging_cohort,
                        serial=self._serial_peer,
                        serial_rows=self._serial_rows,
                        draining=None,
                    )
                    + sum(
                        capacity.slot_reserved_bytes(s)
                        for s in (*isolated_cohort, *other_active)
                    )
                )
            else:
                join_peak = (
                    Qwen4BatchCapacity.peak(
                        capacity,
                        cohort,
                        serial=self._serial_peer,
                        serial_rows=self._serial_rows,
                        draining=None,
                    )
                    + sum(capacity.slot_reserved_bytes(s) for s in other_active)
                )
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
        if self._qwen4_growth_fits(slots, max(detach, peak), owner or growing[0]):
            self._reserved_bytes = peak
            self._retained_extra_dense_bytes = cur_extra
            for s in growing:
                s.reserved_bytes = capacity.slot_reserved_bytes(s)
            return True
        for s, old in zip(growing, previous):
            s.reserved_tokens = old
        return False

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
        if not growing:
            if not joining or (
                join_peak <= self._reserved_bytes and join_peak <= capacity.budget_bytes
            ):
                return ready
            active = list(self._active.values())
            if self._qwen4_growth_fits(active, join_peak, joining[0]):
                self._reserved_bytes = max(self._reserved_bytes, join_peak)
                if cohort_uses_paged:
                    self._retained_extra_dense_bytes = (
                        self._retained_extra_dense_cow_bytes_locked(active)
                    )
                return ready
            if not cohort_uses_paged:
                joining_ids = {id(s) for s in joining}
                existing_ready = [s for s in cohort if id(s) not in joining_ids]
                cohort_ids = {id(s) for s in cohort}
                has_live_prefill = any(
                    id(s) not in cohort_ids
                    and s.remaining_prefill_tokens > 0
                    and not s.cancel_event.is_set()
                    for s in active
                )
                if existing_ready and has_live_prefill:
                    if len(existing_ready) == 1:
                        return existing_ready
                    existing_ids = {id(s) for s in existing_ready}
                    other_for_existing = [s for s in active if id(s) not in existing_ids]
                    existing_peak = (
                        Qwen4BatchCapacity.peak(
                            capacity,
                            existing_ready,
                            serial=self._serial_peer,
                            serial_rows=self._serial_rows,
                            draining=None,
                        )
                        + sum(capacity.slot_reserved_bytes(s) for s in other_for_existing)
                    )
                    if existing_peak <= capacity.budget_bytes:
                        return existing_ready
            growing = joining
        elif self._try_grow_locked(growing, join_cohort=cohort if joining else None):
            self._drain_resume = False
            return ready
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
                # Recover the most space first; on ties stop growing rows before funded peers.
                victims = [s for s in (merged if len(merged) > 1 else self._decode_ready) if not s.is_terminal and not s.cancel_event.is_set()]
                for victim in sorted(
                    victims,
                    key=lambda s: (s.reserved_tokens, s.needs_growth, s.total_context_tokens + s.verify_width, s is not owner),
                    reverse=True,
                ):
                    self._stop_for_memory_locked(victim)
                    if len(merged) <= 1:
                        break
                    detach -= victim.reserved_bytes
                    if self._qwen4_growth_fits(slots, detach, victim):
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
            self._last_decode_time_s = round_elapsed_s
            self._decode_due_s = max(0.0, self._decode_due_s - round_elapsed_s)
            self._smooth_cold_due_s = max(0.0, self._smooth_cold_due_s - round_elapsed_s)
            if self._smooth_cold_due_s <= 1e-6:
                self._smooth_cold_due_s = 0.0
                self._smooth_cold_target_s = 0.0
                self._smooth_cold_slot_id = None
            if self._decode_due_s <= 1e-6:
                self._decode_due_s = 0.0
            if self._decode_due_s <= 1e-6 and self._smooth_cold_due_s <= 1e-6:
                self._external_debt_started_s = None
            self._prefill_since_decode = False
            self._v3_decode_due_after_prefill = False
            self._decode_yield_requested = False
            self._cow_deferred_slot_ids.clear()
            self._last_prefill_s = 0.0
            self._fast_track_time_since_decode_s = 0.0
            self._fast_track_debt_streak = 0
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
        cow_max = (
            cfg.admission_budget.bank_budget_bytes
            if cfg.admission_budget is not None and cfg.admission_budget.bank_budget_bytes > 0
            else None
        )
        return cls(
            config=cfg,
            hooks=hooks,
            model_scheduler=model_scheduler,
            cow_max_bytes=cow_max,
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

    def record_external_decode(self, elapsed_s: float) -> float:
        return self.scheduler.record_external_decode(elapsed_s)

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

    def peer_prefill_limit(self, *, kv_len: int = 0) -> int:
        return self.scheduler.peer_prefill_limit(kv_len=kv_len)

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

    def active_paged_pool_cap(self) -> int:
        owner = getattr(self._prefill_fn, "__self__", None)
        fn = getattr(owner, "active_paged_pool_cap", None)
        if callable(fn):
            return max(0, int(fn() or 0))
        return 0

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
        if self._prefill_packed_fn is None:
            s0 = batch.slots[0]
            c0 = batch.contexts[0]
            return {
                int(s0.slot_id): self.prefill_chunk(
                    s0, token_budget=batch.total_token_budget, context=c0
                )
            }
        entries: list[tuple[Qwen4SlotExecutionState, V3Slot, RoundContext]] = []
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
            self.prefill_calls += 1
            self.packed_prefill_calls += 1
            for st, slot, _ctx in entries:
                res = results.get(int(slot.slot_id))
                if res is None:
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
    "DEFAULT_ACTIVE_DECODE_MIN_PREFILL_CHUNK_TOKENS",
    "DEFAULT_ACTIVE_DECODE_PREFILL_CHUNK_TOKENS",
    "DEFAULT_ACTIVE_DECODE_TARGET_STALL_S",
    "DEFAULT_MAX_DECODE_DEBT_MULT",
    "DEFAULT_MAX_DECODE_PAUSE_S",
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
