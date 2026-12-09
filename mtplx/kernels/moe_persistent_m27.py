"""Runtime-gated macOS 27 persistent single-dispatch MoE helper and AGX3 load hints.

Clean-room architecture providing two shared capabilities:

1. **AGX3 / M3+ streaming weight-load hints (``MTPLX_MOE_STREAM_HINT``):**
   Emits ``__builtin_nontemporal_load`` (LLVM AIR ``!nontemporal`` metadata) on
   contiguous cold expert-weight vector reads (``uint4`` / ``uint2`` / ``uint``
   covering 128-512 B per simdgroup, exact multiples of the 64 B cache line) on
   Apple9+ (M3/M4/M5/M6) GPUs while keeping activations, scales, and biases on
   normal cached loads. Guarded by compiler version (``__METAL_VERSION__ >= 310``)
   and ``__has_builtin(__builtin_nontemporal_load)`` so shaders compile cleanly
   across Metal 3.1, 3.2, 4.0, and 4.1. Set ``MTPLX_MOE_STREAM_HINT=0`` as a
   kill switch for A/B verification.

2. **Single-dispatch persistent MoE megakernel (``MTPLX_MOE_PERSISTENT_M27``):**
   Collapses router GEMV, shared-expert gate+up+SwiGLU, exact softmax + top-K +
   CSR unique-expert grouping, coalesced single-pass routed gate+up+SwiGLU,
   per-simdgroup barrier-free down projection, exact stride-8 combine, inline
   shared down, and optional hyper-connection residual write into **1 Metal
   dispatch per MoE layer** (``3-4 -> 1`` dispatch/layer: ``-80`` to ``-120``
   dispatches/round on 40-layer 35B-A3B, ``-96`` to ``-144`` on 48-layer
   Flash-Next).

   - **Safety default:** ships behind ``MTPLX_MOE_PERSISTENT_M27=0`` (OFF by
     default) until live GPU exactness + watchdog validation passes.
   - **Runtime gate:** checks ``MTLComputePipelineDescriptor`` concrete-instance
     selectors ``setForwardProgressUsage:`` (``2`` =
     ``MTLForwardProgressUsageSIMDGroupParallel``) and
     ``setOptimizeForPersistentKernel:`` at runtime -- zero macOS 27 deployment
     target bump. Falls back cleanly to split ``moe_grouped_verify`` on macOS
     14-26 and M1/M2 (Apple7/Apple8) GPUs.
   - **Deadlock freedom:** cross-threadgroup spin waits are enabled ONLY when
     ``forward_progress_simdgroup_parallel_available()`` returns ``True``
     (or when explicitly testing occupancy-bounded Apple9/Apple10 execution via
     ``MTPLX_MOE_PERSISTENT_M27_EMULATED=1`` with ``workers`` clamped to the
     device's resident persistent threadgroup budget).
   - **M1 threadgroup ceiling:** strictly ``128`` threads/TG (``4`` simdgroups),
     well under Apple7's ``704``-thread ceiling.
   - **Zero false sharing & zero memset dispatch:** ``BatchSync`` isolates each
     atomic counter onto its own 64-byte cache line; the final arriving TG
     self-resets queue and per-group completion counters before exit.
"""

from __future__ import annotations

import ctypes
import logging
import os
import platform
import re
from functools import lru_cache
from typing import Any, NamedTuple, Optional

import mlx.core as mx
import numpy as np

from mtplx import nax_detect
from mtplx.kernels.qwen4_stream_dtype import (
    SUPPORTED_STREAM_DTYPES,
    check_stream_dtype,
    kernel_suffix,
    specialize,
)
from mtplx.runtime_options import env_bool

#: Opt-in toggle for the macOS 27 single-dispatch persistent MoE kernel (default OFF).
PERSISTENT_ENV = "MTPLX_MOE_PERSISTENT_M27"
#: Explicit opt-in for occupancy-bounded persistent execution on Apple9/Apple10 (M3-M5).
PERSISTENT_EMULATED_ENV = "MTPLX_MOE_PERSISTENT_M27_EMULATED"
#: Kill switch for AGX3 / M3+ non-polluting streaming weight load hints (default ON on M3+).
STREAM_HINT_ENV = "MTPLX_MOE_STREAM_HINT"
#: Toggle for single-pass gate+up sharing pre-scaled (xv, xsum) (default ON on non-NAX M1-M4).
SINGLE_PASS_GU_ENV = "MTPLX_MOE_SINGLE_PASS_GU"

#: Metal 4 / macOS 27 ``MTLForwardProgressUsageSIMDGroupParallel`` enum value.
MTL_FORWARD_PROGRESS_USAGE_SIMDGROUP_PARALLEL = 2
#: Fixed threadgroup width: 4 simdgroups x 32 lanes (well below M1's 704-thread ceiling).
PERSISTENT_THREADS = 128
PERSISTENT_SIMDGROUPS = 4
#: Cache-line isolation stride in bytes for ``BatchSync`` and per-group counters.
CACHE_LINE_BYTES = 64
CACHE_LINE_U32 = CACHE_LINE_BYTES // 4

MIN_ROWS = 1
MAX_ROWS = 8
MIN_TOP_K = 1
MAX_TOP_K = 16
MAX_EXPERTS = 512
SUPPORTED_BITS = (4, 8)
SUPPORTED_GROUPS = (32, 64)

#: Kernel name prefix recognized by ``native/engine/kernels.mm`` to attach macOS 27
#: ``setForwardProgressUsage:2`` and ``setOptimizeForPersistentKernel:YES``.
KERNEL_NAME_PREFIX = "mtplx_moe_persistent_m27_"

#: Cache-line-isolated atomic counters inside ``BatchSync`` (64 B each = 512 B total).
BATCH_SYNC_COUNTERS: tuple[str, ...] = (
    "router_done",
    "route_tail_done",
    "shared_gu_done",
    "gate_up_queue",
    "gate_up_done",
    "down_queue",
    "down_done",
    "output_done",
)

_LOG = logging.getLogger(__name__)
_DECLINE_COUNTERS: dict[str, int] = {}
_WARNED_DECLINES: set[str] = set()
_ARCH_RE = re.compile(r"(\d{2})([pgsd])$")
_VER_RE = re.compile(r"^\s*(\d+)\.(\d+)(?:\.\d+)?(?:\D.*)?$")


def decline_counters() -> dict[str, int]:
    """Return explicit persistent MoE gate decline counters."""

    return dict(_DECLINE_COUNTERS)


def reset_decline_counters() -> None:
    """Reset persistent MoE gate decline counters and warning dedup set."""

    _DECLINE_COUNTERS.clear()
    _WARNED_DECLINES.clear()


def _record_decline(reason: str, detail: str) -> None:
    _DECLINE_COUNTERS[reason] = _DECLINE_COUNTERS.get(reason, 0) + 1
    if reason not in _WARNED_DECLINES:
        _WARNED_DECLINES.add(reason)
        _LOG.warning(
            "[mtplx] moe_persistent_m27 declined (%s): %s; falling back to split moe_grouped_verify",
            reason,
            detail,
        )


# ---------------------------------------------------------------------------
# Architecture & macOS version helpers (pure CPU, safe with zero GPU loads)
# ---------------------------------------------------------------------------


def _parse_macos_version(macos_version: str | None) -> tuple[int, int] | None:
    if not isinstance(macos_version, str):
        return None
    m = _VER_RE.match(macos_version)
    if m is None:
        return None
    return (int(m.group(1)), int(m.group(2)))


def _parse_gpu_gen(architecture: str | None) -> tuple[int, str] | None:
    if not isinstance(architecture, str):
        return None
    m = _ARCH_RE.search(architecture.strip().lower())
    if m is None:
        return None
    return (int(m.group(1)), m.group(2))


def agx3_or_newer_for_architecture(architecture: str | None) -> bool:
    """True for Apple9+ / AGX3+ (M3=g15, M4=g16, M5=g17, M6=g18; A17+=g16p)."""

    parsed = _parse_gpu_gen(architecture)
    if parsed is None:
        return False
    gen, suffix = parsed
    return gen >= (16 if suffix == "p" else 15)


def apple11_or_newer_for_architecture(architecture: str | None) -> bool:
    """True for Apple11+ (M6=g18; phone class g19p) with hardware SIMD-group forward progress."""

    parsed = _parse_gpu_gen(architecture)
    if parsed is None:
        return False
    gen, suffix = parsed
    return gen >= (19 if suffix == "p" else 18)


def agx3_or_newer() -> bool:
    """True when the running Mac GPU is Apple9+ (M3 or newer)."""

    return agx3_or_newer_for_architecture(nax_detect.gpu_architecture())


def stream_weight_hint_enabled() -> bool:
    """Return whether non-polluting streaming weight loads are enabled.

    - ``MTPLX_MOE_STREAM_HINT=0`` disables hints (kill switch for Stage 3A A/B).
    - ``MTPLX_MOE_STREAM_HINT=1`` forces hints on.
    - Unset defaults to ``True`` on NAX GPUs (M5+) and ``False`` on M1-M4
      until an M3/M4 measurement receipt exists.
    """

    raw = os.environ.get(STREAM_HINT_ENV)
    if raw is not None and raw.strip() != "":
        return env_bool(STREAM_HINT_ENV, default=False)
    return nax_detect.nax_available()


def single_pass_gu_enabled() -> bool:
    """Return whether single-pass ``gate+up`` sharing ``(xv, xsum)`` is enabled.

    - ``MTPLX_MOE_SINGLE_PASS_GU=0|1`` overrides explicitly for A/B ablation.
    - Unset defaults to ``True`` on all Apple Silicon Macs (M1-M5+): verified
      bit-exact (``max_abs=0``) and faster with lower ``J/tok`` in live Stage 3A.
    """

    raw = os.environ.get(SINGLE_PASS_GU_ENV)
    if raw is not None and raw.strip() != "":
        return env_bool(SINGLE_PASS_GU_ENV, default=False)
    return True


def stream_load_metal_header(enabled: bool | None = None) -> str:
    """Return a clean-room ``mtplx_stream_load<T>`` Metal inline helper snippet.

    Compiles with zero errors on Metal 3.1, 3.2, 4.0, and 4.1. When ``enabled``
    is ``True``, emits ``__builtin_nontemporal_load`` (guarded by
    ``__METAL_VERSION__ >= 310`` and ``__has_builtin``), producing LLVM AIR
    ``!nontemporal`` metadata on contiguous cold weight loads while leaving
    activations, scales, and biases untouched.
    """

    use_hint = stream_weight_hint_enabled() if enabled is None else bool(enabled)
    if not use_hint:
        return """
    template <typename T>
    inline T mtplx_stream_load(const device T* ptr) {
        return *ptr;
    }
"""
    return """
    #if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310) && defined(__has_builtin)
    #if __has_builtin(__builtin_nontemporal_load)
    #define MTPLX_STREAM_LOAD_ACTIVE 1
    #endif
    #endif
    template <typename T>
    inline T mtplx_stream_load(const device T* ptr) {
    #if defined(MTPLX_STREAM_LOAD_ACTIVE)
        return __builtin_nontemporal_load(ptr);
    #else
        return *ptr;
    #endif
    }
"""


# ---------------------------------------------------------------------------
# macOS 27 runtime descriptor & GPU core-count probes (zero model load)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def persistent_descriptor_selectors_available() -> bool:
    """Probe macOS 27 ``MTLComputePipelineDescriptor`` selectors at runtime.

    Instantiates a descriptor object (``MTLComputePipelineDescriptor`` is a
    class cluster) and tests ``respondsToSelector:`` for BOTH
    ``setForwardProgressUsage:`` and ``setOptimizeForPersistentKernel:``.
    Never creates an ``MTLDevice`` or allocates GPU memory.
    """

    if platform.system() != "Darwin":
        return False
    try:
        objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
        ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Metal.framework/Metal")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        msg_id = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        msg_bool_sel = ctypes.CFUNCTYPE(
            ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(("objc_msgSend", objc))
        cls = objc.objc_getClass(b"MTLComputePipelineDescriptor")
        if not cls:
            return False
        alloc_obj = msg_id(cls, objc.sel_registerName(b"alloc"))
        desc = msg_id(alloc_obj, objc.sel_registerName(b"init")) if alloc_obj else None
        if not desc:
            return False
        try:
            sel_resp = objc.sel_registerName(b"respondsToSelector:")
            has_fp = bool(
                msg_bool_sel(desc, sel_resp, objc.sel_registerName(b"setForwardProgressUsage:"))
            )
            has_opt = bool(
                msg_bool_sel(
                    desc, sel_resp, objc.sel_registerName(b"setOptimizeForPersistentKernel:")
                )
            )
            return has_fp and has_opt
        finally:
            msg_id(desc, objc.sel_registerName(b"release"))
    except (OSError, AttributeError, ValueError, TypeError):
        return False


def forward_progress_simdgroup_parallel_available(
    *,
    macos_version: str | None = None,
    architecture: str | None = None,
    has_descriptor_selectors: bool | None = None,
    device_supports_flag: bool | None = None,
) -> bool:
    """True ONLY when macOS 27+ SIMD-group parallel forward progress is guaranteed.

    Returns ``False`` on:
    - macOS 14-26 (or unknown macOS version)
    - Missing ``setForwardProgressUsage:`` / ``setOptimizeForPersistentKernel:`` selectors
    - M1/M2 (Apple7/Apple8) and unknown GPU architectures
    - Apple9/Apple10 (M3/M4/M5) unless the runtime device explicitly advertises
      ``supportsSIMDGroupParallelForwardProgress == True``
    - Forced non-NAX family rehearsal (``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1``)
    """

    if macos_version is None and nax_detect.gpu_family_fallback_forced():
        return False
    ver_str = platform.mac_ver()[0] if macos_version is None else macos_version
    ver = _parse_macos_version(ver_str)
    if ver is None or ver < (27, 0):
        return False
    selectors_ok = (
        persistent_descriptor_selectors_available()
        if has_descriptor_selectors is None
        else bool(has_descriptor_selectors)
    )
    if not selectors_ok:
        return False
    arch = nax_detect.gpu_architecture() if architecture is None else architecture
    if not agx3_or_newer_for_architecture(arch):
        return False
    if device_supports_flag is not None:
        return bool(device_supports_flag)
    return apple11_or_newer_for_architecture(arch)


def occupancy_persistent_available(
    *,
    macos_version: str | None = None,
    architecture: str | None = None,
    has_descriptor_selectors: bool | None = None,
) -> bool:
    """True on macOS 27+ Apple9+ (M3/M4/M5/M6) where occupancy-bounded mode can run.

    Used strictly when ``MTPLX_MOE_PERSISTENT_M27_EMULATED=1`` is set for
    Stage 3A A/B validation on Apple10 (M5 Max) with ``workers`` clamped to the
    device's resident threadgroup budget.
    """

    if macos_version is None and nax_detect.gpu_family_fallback_forced():
        return False
    ver_str = platform.mac_ver()[0] if macos_version is None else macos_version
    ver = _parse_macos_version(ver_str)
    if ver is None or ver < (27, 0):
        return False
    selectors_ok = (
        persistent_descriptor_selectors_available()
        if has_descriptor_selectors is None
        else bool(has_descriptor_selectors)
    )
    if not selectors_ok:
        return False
    arch = nax_detect.gpu_architecture() if architecture is None else architecture
    return agx3_or_newer_for_architecture(arch)


@lru_cache(maxsize=1)
def gpu_core_count() -> int:
    """Return physical GPU core count via IOKit (zero Metal device creation)."""

    if platform.system() == "Darwin":
        try:
            cf = ctypes.cdll.LoadLibrary(
                "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
            )
            iokit = ctypes.cdll.LoadLibrary(
                "/System/Library/Frameworks/IOKit.framework/IOKit"
            )
            iokit.IOServiceMatching.restype = ctypes.c_void_p
            iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
            iokit.IOServiceGetMatchingServices.restype = ctypes.c_int32
            iokit.IOServiceGetMatchingServices.argtypes = [
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            iokit.IOIteratorNext.restype = ctypes.c_uint32
            iokit.IOIteratorNext.argtypes = [ctypes.c_uint32]
            iokit.IOObjectRelease.restype = ctypes.c_int32
            iokit.IOObjectRelease.argtypes = [ctypes.c_uint32]
            iokit.IORegistryEntryCreateCFProperty.restype = ctypes.c_void_p
            iokit.IORegistryEntryCreateCFProperty.argtypes = [
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            cf.CFStringCreateWithCString.restype = ctypes.c_void_p
            cf.CFStringCreateWithCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_uint32,
            ]
            cf.CFGetTypeID.restype = ctypes.c_ulong
            cf.CFGetTypeID.argtypes = [ctypes.c_void_p]
            cf.CFNumberGetTypeID.restype = ctypes.c_ulong
            cf.CFNumberGetTypeID.argtypes = []
            cf.CFNumberGetValue.restype = ctypes.c_bool
            cf.CFNumberGetValue.argtypes = [
                ctypes.c_void_p,
                ctypes.c_long,
                ctypes.c_void_p,
            ]
            cf.CFRelease.argtypes = [ctypes.c_void_p]

            matching = iokit.IOServiceMatching(b"IOAccelerator")
            if matching:
                iterator = ctypes.c_uint32(0)
                if iokit.IOServiceGetMatchingServices(0, matching, ctypes.byref(iterator)) == 0:
                    key = cf.CFStringCreateWithCString(None, b"gpu-core-count", 0x08000100)
                    num_type = cf.CFNumberGetTypeID()
                    cores = 0
                    try:
                        while True:
                            svc = iokit.IOIteratorNext(iterator)
                            if not svc:
                                break
                            try:
                                prop = iokit.IORegistryEntryCreateCFProperty(svc, key, None, 0)
                                if prop:
                                    try:
                                        if cf.CFGetTypeID(prop) == num_type:
                                            val = ctypes.c_int32(0)
                                            # kCFNumberSInt32Type == 3
                                            if cf.CFNumberGetValue(prop, 3, ctypes.byref(val)) and val.value > 0:
                                                cores = int(val.value)
                                    finally:
                                        cf.CFRelease(prop)
                            finally:
                                iokit.IOObjectRelease(svc)
                            if cores > 0:
                                break
                    finally:
                        if key:
                            cf.CFRelease(key)
                        iokit.IOObjectRelease(iterator)
                    if cores > 0:
                        return cores
        except (OSError, AttributeError, ValueError, TypeError):
            pass

    parsed = _parse_gpu_gen(nax_detect.gpu_architecture())
    if parsed is not None:
        _, suffix = parsed
        if suffix == "d":
            return 80
        if suffix == "s":
            return 40
        if suffix == "p":
            return 6
    return 10


class _MTLSize(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_size_t),
        ("height", ctypes.c_size_t),
        ("depth", ctypes.c_size_t),
    ]


def query_recommended_persistent_threadgroups(
    pso: Any,
    threads_per_threadgroup: int = PERSISTENT_THREADS,
) -> Optional[int]:
    """Query ``recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:`` on a PSO.

    Returns a positive ``int`` when the concrete ``MTLComputePipelineState``
    exposes the selector and returns a non-zero resident budget, else ``None``.
    Never creates an ``MTLDevice`` or allocates GPU memory.
    """

    if platform.system() != "Darwin" or pso is None:
        return None
    tpg = int(threads_per_threadgroup)
    if tpg <= 0:
        return None
    ptr = pso.value if isinstance(pso, ctypes.c_void_p) else (int(pso) if isinstance(pso, int) else None)
    if not ptr:
        return None
    try:
        objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        msg_bool_sel = ctypes.CFUNCTYPE(
            ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(("objc_msgSend", objc))
        sel_rec = objc.sel_registerName(
            b"recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:"
        )
        sel_resp = objc.sel_registerName(b"respondsToSelector:")
        if not bool(msg_bool_sel(ptr, sel_resp, sel_rec)):
            return None
        msg_rec = ctypes.CFUNCTYPE(
            ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, _MTLSize
        )(("objc_msgSend", objc))
        rec = int(msg_rec(ptr, sel_rec, _MTLSize(tpg, 1, 1)))
        return rec if rec > 0 else None
    except (OSError, AttributeError, ValueError, TypeError):
        return None


def pipeline_forward_progress_verified() -> bool:
    """Return True only when MLX's pipeline is proven to accept forward-progress flags.

    Descriptor selector discovery alone does not guarantee that the active
    ``MTLComputePipelineState`` retained ``setForwardProgressUsage:`` (a failed
    descriptor creation falls back to an unflagged pipeline). Default fail-closed.
    """

    return False


def persistent_worker_count(
    cores: int | None = None,
    *,
    recommended_tgs: int | None = None,
    emulated: bool = False,
) -> int:
    """Return persistent threadgroup count clamped to resident pipeline budget.

    Hardware forward-progress mode targets ``4 * gpu_core_count`` clamped to
    ``recommended_tgs`` when supplied. Emulated micro-spike mode applies a
    conservative ``workers <= gpu_core_count`` cap (also clamped to
    ``recommended_tgs`` when supplied).
    """

    c = max(1, gpu_core_count() if cores is None else int(cores))
    workers = c if emulated else max(4, 4 * c)
    if recommended_tgs is not None:
        rec = int(recommended_tgs)
        if rec <= 0:
            raise ValueError(f"recommended_tgs must be positive, got {rec}")
        workers = min(workers, rec)
    return max(1, workers)


def persistent_moe_enabled() -> bool:
    """True only when ``MTPLX_MOE_PERSISTENT_M27=1`` is explicitly set (default OFF)."""

    return env_bool(PERSISTENT_ENV, default=False)


def persistent_moe_emulated_enabled() -> bool:
    """True only when ``MTPLX_MOE_PERSISTENT_M27_EMULATED=1`` is explicitly set (default OFF)."""

    return env_bool(PERSISTENT_EMULATED_ENV, default=False)


def persistent_moe_supported(
    hidden: int,
    intermediate: int,
    num_experts: int,
    top_k: int,
    *,
    rows: int = 1,
    routed_bits: int = 4,
    routed_group: int = 64,
    routed_down_bits: Optional[int] = None,
    routed_down_group: Optional[int] = None,
    shared_bits: int = 4,
    shared_group: int = 64,
    shared_inter: Optional[int] = None,
    router_bits: int = 8,
    router_group: int = 64,
    shared_gate_bits: Optional[int] = None,
    shared_gate_group: Optional[int] = None,
    has_shared: bool = True,
    hc_count: int = 4,
    dtype: Any = mx.bfloat16,
) -> bool:
    """Pure geometry and packing gate covering Qwen4-35B-A3B and Qwen3.8-Flash-Next."""

    h, ni, e, k, m = int(hidden), int(intermediate), int(num_experts), int(top_k), int(rows)
    rb, rg = int(routed_bits), int(routed_group)
    rdb = rb if routed_down_bits is None else int(routed_down_bits)
    rdg = rg if routed_down_group is None else int(routed_down_group)
    rtb, rtg = int(router_bits), int(router_group)
    hc = int(hc_count)
    if dtype not in SUPPORTED_STREAM_DTYPES:
        return False
    if not (MIN_ROWS <= m <= MAX_ROWS):
        return False
    if not (MIN_TOP_K <= k <= MAX_TOP_K):
        return False
    if e <= 0 or e > MAX_EXPERTS or e % 32 != 0 or k > e or m * k > 128:
        return False
    if h <= 0 or h % 64 != 0:
        return False
    if ni <= 0 or ni % 8 != 0:
        return False
    if rb not in SUPPORTED_BITS or rg not in SUPPORTED_GROUPS:
        return False
    if rdb not in SUPPORTED_BITS or rdg not in SUPPORTED_GROUPS:
        return False
    if rtb not in SUPPORTED_BITS or rtg not in SUPPORTED_GROUPS:
        return False
    if h % rg != 0 or h % rtg != 0 or ni % rdg != 0:
        return False
    if hc < 1:
        return False
    if has_shared:
        si = ni if shared_inter is None else int(shared_inter)
        sb, sg = int(shared_bits), int(shared_group)
        sgb = sb if shared_gate_bits is None else int(shared_gate_bits)
        sgg = sg if shared_gate_group is None else int(shared_gate_group)
        if si <= 0 or si % 8 != 0:
            return False
        if sb not in SUPPORTED_BITS or sg not in SUPPORTED_GROUPS:
            return False
        if sgb not in SUPPORTED_BITS or sgg not in SUPPORTED_GROUPS:
            return False
        if h % sg != 0 or h % sgg != 0 or si % sg != 0:
            return False
    return True


def persistent_moe_available(
    hidden: int,
    intermediate: int,
    num_experts: int,
    top_k: int,
    *,
    rows: int = 1,
    routed_bits: int = 4,
    routed_group: int = 64,
    routed_down_bits: Optional[int] = None,
    routed_down_group: Optional[int] = None,
    shared_bits: int = 4,
    shared_group: int = 64,
    shared_inter: Optional[int] = None,
    router_bits: int = 8,
    router_group: int = 64,
    shared_gate_bits: Optional[int] = None,
    shared_gate_group: Optional[int] = None,
    has_shared: bool = True,
    hc_count: int = 4,
    dtype: Any = mx.bfloat16,
    macos_version: str | None = None,
    architecture: str | None = None,
    has_descriptor_selectors: bool | None = None,
    device_supports_flag: bool | None = None,
    recommended_tgs: int | None = None,
    pipeline_forward_progress: bool | None = None,
    workers: int | None = None,
    cores: int | None = None,
    manual_spike: bool = False,
) -> bool:
    """Full runtime gate: toggle + verified pipeline forward progress + residency + geometry.

    Refuses to serve unless either:
    1. Hardware SIMD-group forward progress is available, the concrete Metal
       pipeline actually accepted forward progress (``pipeline_forward_progress=True``),
       a positive ``recommended_tgs`` residency limit was queried, and any
       explicit ``workers`` satisfies ``1 <= workers <= recommended_tgs``; or
    2. Explicit ``MTPLX_MOE_PERSISTENT_M27_EMULATED=1`` is set together with
       ``manual_spike=True`` for bounded manual micro-spikes, with any explicit
       ``workers`` strictly capped to ``min(gpu_cores, recommended_tgs)``.
    """

    if not persistent_moe_enabled():
        return False
    hw_fp = forward_progress_simdgroup_parallel_available(
        macos_version=macos_version,
        architecture=architecture,
        has_descriptor_selectors=has_descriptor_selectors,
        device_supports_flag=device_supports_flag,
    )
    fp_verified = (
        pipeline_forward_progress_verified()
        if pipeline_forward_progress is None
        else bool(pipeline_forward_progress)
    )
    rec = None if recommended_tgs is None else int(recommended_tgs)
    rec_ok = rec is not None and rec > 0

    if hw_fp and fp_verified and rec_ok:
        assert rec is not None
        if workers is not None and not (1 <= int(workers) <= rec):
            _record_decline(
                "workers_exceed_residency",
                f"requested workers={int(workers)} exceeds recommended_tgs={rec}",
            )
            return False
    elif persistent_moe_emulated_enabled() and occupancy_persistent_available(
        macos_version=macos_version,
        architecture=architecture,
        has_descriptor_selectors=has_descriptor_selectors,
    ):
        if not manual_spike:
            _record_decline(
                "emulated_requires_manual_spike",
                "MTPLX_MOE_PERSISTENT_M27_EMULATED=1 is restricted to bounded manual micro-spikes",
            )
            return False
        if rec is not None and rec <= 0:
            _record_decline(
                "recommended_residency_invalid",
                f"recommended_tgs must be positive, got {rec}",
            )
            return False
        core_cap = max(1, gpu_core_count() if cores is None else int(cores))
        cap_limit = min(core_cap, rec) if rec is not None else core_cap
        if workers is not None and not (1 <= int(workers) <= cap_limit):
            _record_decline(
                "emulated_workers_exceed_cap",
                f"requested workers={int(workers)} exceeds conservative cap={cap_limit}",
            )
            return False
    else:
        if hw_fp and not fp_verified:
            _record_decline(
                "pipeline_forward_progress_unverified",
                "concrete Metal pipeline forward-progress acceptance is not verified",
            )
        elif hw_fp and not rec_ok:
            _record_decline(
                "recommended_residency_missing",
                "positive pipeline recommendedPersistentThreadgroupsPerGrid limit is required",
            )
        else:
            _record_decline(
                "platform_unsupported",
                "SIMD-group parallel forward progress is unavailable on this OS/GPU",
            )
        return False

    return persistent_moe_supported(
        hidden,
        intermediate,
        num_experts,
        top_k,
        rows=rows,
        routed_bits=routed_bits,
        routed_group=routed_group,
        routed_down_bits=routed_down_bits,
        routed_down_group=routed_down_group,
        shared_bits=shared_bits,
        shared_group=shared_group,
        shared_inter=shared_inter,
        router_bits=router_bits,
        router_group=router_group,
        shared_gate_bits=shared_gate_bits,
        shared_gate_group=shared_gate_group,
        has_shared=has_shared,
        hc_count=hc_count,
        dtype=dtype,
    )


# ---------------------------------------------------------------------------
# Cache-line-isolated sync buffer & packed scratch workspace layout
# ---------------------------------------------------------------------------


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


class PersistentSyncLayout(NamedTuple):
    """Exact byte and uint32 offsets for the persistent sync & scratch buffers."""

    # Sync buffer (zero-initialized once, self-reset by last arriving TG):
    counter_byte_offsets: dict[str, int]
    hidden_ready_byte_offset: int
    hidden_ready_stride_bytes: int
    max_groups: int
    sync_total_bytes: int
    sync_total_u32: int

    # Packed workspace buffer (byte offsets, all 16-byte aligned):
    logits_off: int
    shared_logits_off: int
    shared_factor_off: int
    route_scores_off: int
    routed_h_off: int
    shared_h_off: int
    expert_ids_off: int
    unique_experts_off: int
    pair_offsets_off: int
    pair_indices_off: int
    pair_to_group_off: int
    num_unique_off: int
    workspace_total_bytes: int
    workspace_total_u32: int


def persistent_sync_layout(
    rows: int,
    top_k: int,
    num_experts: int,
    inter: int,
    shared_inter: int = 0,
    *,
    has_shared: bool = True,
) -> PersistentSyncLayout:
    """Compute 64 B cache-line-isolated sync layout and 16 B-aligned workspace layout."""

    m, k, e, ni = int(rows), int(top_k), int(num_experts), int(inter)
    si = int(shared_inter) if has_shared else 0
    pairs = m * k

    counter_offsets = {
        name: idx * CACHE_LINE_BYTES for idx, name in enumerate(BATCH_SYNC_COUNTERS)
    }
    hidden_ready_off = len(BATCH_SYNC_COUNTERS) * CACHE_LINE_BYTES
    sync_bytes = hidden_ready_off + pairs * CACHE_LINE_BYTES

    cur = 0

    def alloc(nbytes: int) -> int:
        nonlocal cur
        off = _align_up(cur, 16)
        cur = off + max(16, nbytes)
        return off

    logits_off = alloc(m * e * 2)
    shared_logits_off = alloc(m * 2)
    shared_factor_off = alloc(m * 2)
    route_scores_off = alloc(pairs * 2)
    routed_h_off = alloc(pairs * ni * 2)
    shared_h_off = alloc(m * si * 2) if has_shared else alloc(16)
    expert_ids_off = alloc(pairs * 4)
    unique_experts_off = alloc(pairs * 4)
    pair_offsets_off = alloc((pairs + 1) * 4)
    pair_indices_off = alloc(pairs * 4)
    pair_to_group_off = alloc(pairs * 4)
    num_unique_off = alloc(16)
    ws_bytes = _align_up(cur, 64)

    return PersistentSyncLayout(
        counter_byte_offsets=counter_offsets,
        hidden_ready_byte_offset=hidden_ready_off,
        hidden_ready_stride_bytes=CACHE_LINE_BYTES,
        max_groups=pairs,
        sync_total_bytes=sync_bytes,
        sync_total_u32=sync_bytes // 4,
        logits_off=logits_off,
        shared_logits_off=shared_logits_off,
        shared_factor_off=shared_factor_off,
        route_scores_off=route_scores_off,
        routed_h_off=routed_h_off,
        shared_h_off=shared_h_off,
        expert_ids_off=expert_ids_off,
        unique_experts_off=unique_experts_off,
        pair_offsets_off=pair_offsets_off,
        pair_indices_off=pair_indices_off,
        pair_to_group_off=pair_to_group_off,
        num_unique_off=num_unique_off,
        workspace_total_bytes=ws_bytes,
        workspace_total_u32=ws_bytes // 4,
    )


def _alloc_sync_buffer(sync_u32: int) -> mx.array:
    """Allocate a fresh zeroed sync buffer per dispatch (zero cross-dispatch races)."""

    n = int(sync_u32)
    if n <= 0:
        raise ValueError(f"sync_u32 must be positive, got {n}")
    return mx.array(np.zeros((n,), dtype=np.uint32))


def _get_sync_buffer(sync_u32: int) -> mx.array:
    """Return a fresh zeroed sync buffer (never shared across concurrent dispatches)."""

    return _alloc_sync_buffer(sync_u32)


# ---------------------------------------------------------------------------
# Clean-room Metal code generation (Metal 3.2, 4.0, and 4.1 compatible)
# ---------------------------------------------------------------------------


def _uses_fast_qmv(in_dim: int, out_dim: int, bits: int) -> bool:
    fast_block = 512 if int(bits) == 4 else 256
    return int(in_dim) % fast_block == 0 and int(out_dim) % 8 == 0


def _qdot_quad_helper(bits: int, fast: bool, prefix: str) -> str:
    """Bit-exact FP32-accumulated affine QMV quad helper sharing (xv, xsum)."""

    p = prefix
    if bits == 4 and fast:
        return f"""
    inline void {p}qdot_quad(
        const device bfloat* x,
        uint2 wa, float sca, float bia, thread float& ra,
        uint2 wb, float scb, float bib, thread float& rb,
        uint2 wc, float scc, float bic, thread float& rc,
        uint2 wd, float scd, float bid, thread float& rd
    ) {{
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        const uint aw[2] = {{wa.x, wa.y}};
        const uint bw[2] = {{wb.x, wb.y}};
        const uint cw[2] = {{wc.x, wc.y}};
        const uint dw[2] = {{wd.x, wd.y}};
        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {{
            const int base = s * 4;
            const bfloat v0 = x[base], v1 = x[base + 1], v2 = x[base + 2], v3 = x[base + 3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const uint sh = (s & 1) ? 16u : 0u;
            const ushort qa = ushort((aw[s >> 1] >> sh) & 0xffffu);
            const ushort qb = ushort((bw[s >> 1] >> sh) & 0xffffu);
            const ushort qc = ushort((cw[s >> 1] >> sh) & 0xffffu);
            const ushort qd = ushort((dw[s >> 1] >> sh) & 0xffffu);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}
"""
    if bits == 4 and not fast:
        return f"""
    inline void {p}qdot_quad(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {{
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        #pragma clang loop unroll(full)
        for (int s = 0; s < 2; ++s) {{
            const int base = s * 4;
            const bfloat v0 = x[base], v1 = x[base + 1], v2 = x[base + 2], v3 = x[base + 3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const uint sh = s ? 16u : 0u;
            const ushort qa = ushort((wa >> sh) & 0xffffu);
            const ushort qb = ushort((wb >> sh) & 0xffffu);
            const ushort qc = ushort((wc >> sh) & 0xffffu);
            const ushort qd = ushort((wd >> sh) & 0xffffu);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}
    inline void {p}qdot_quad_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {{
        if (count >= 8) {{
            {p}qdot_quad(x, wa, sca, bia, ra, wb, scb, bib, rb, wc, scc, bic, rc, wd, scd, bid, rd);
            return;
        }}
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        if (count >= 4) {{
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa & 0xffffu), qb = ushort(wb & 0xffffu);
            const ushort qc = ushort(wc & 0xffffu), qd = ushort(wd & 0xffffu);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}
"""
    if bits == 8 and fast:
        return f"""
    inline void {p}qdot_quad(
        const device bfloat* x,
        uint2 wa, float sca, float bia, thread float& ra,
        uint2 wb, float scb, float bib, thread float& rb,
        uint2 wc, float scc, float bic, thread float& rc,
        uint2 wd, float scd, float bid, thread float& rd
    ) {{
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        const float x4 = x[4], x5 = x[5], x6 = x[6], x7 = x[7];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        sum += x[4]; sum += x[5]; sum += x[6]; sum += x[7];
        aa += x0 * uchar(wa.x & 0xffu); aa += x1 * uchar((wa.x >> 8) & 0xffu);
        aa += x2 * uchar((wa.x >> 16) & 0xffu); aa += x3 * uchar((wa.x >> 24) & 0xffu);
        aa += x4 * uchar(wa.y & 0xffu); aa += x5 * uchar((wa.y >> 8) & 0xffu);
        aa += x6 * uchar((wa.y >> 16) & 0xffu); aa += x7 * uchar((wa.y >> 24) & 0xffu);
        ab += x0 * uchar(wb.x & 0xffu); ab += x1 * uchar((wb.x >> 8) & 0xffu);
        ab += x2 * uchar((wb.x >> 16) & 0xffu); ab += x3 * uchar((wb.x >> 24) & 0xffu);
        ab += x4 * uchar(wb.y & 0xffu); ab += x5 * uchar((wb.y >> 8) & 0xffu);
        ab += x6 * uchar((wb.y >> 16) & 0xffu); ab += x7 * uchar((wb.y >> 24) & 0xffu);
        ac += x0 * uchar(wc.x & 0xffu); ac += x1 * uchar((wc.x >> 8) & 0xffu);
        ac += x2 * uchar((wc.x >> 16) & 0xffu); ac += x3 * uchar((wc.x >> 24) & 0xffu);
        ac += x4 * uchar(wc.y & 0xffu); ac += x5 * uchar((wc.y >> 8) & 0xffu);
        ac += x6 * uchar((wc.y >> 16) & 0xffu); ac += x7 * uchar((wc.y >> 24) & 0xffu);
        ad += x0 * uchar(wd.x & 0xffu); ad += x1 * uchar((wd.x >> 8) & 0xffu);
        ad += x2 * uchar((wd.x >> 16) & 0xffu); ad += x3 * uchar((wd.x >> 24) & 0xffu);
        ad += x4 * uchar(wd.y & 0xffu); ad += x5 * uchar((wd.y >> 8) & 0xffu);
        ad += x6 * uchar((wd.y >> 16) & 0xffu); ad += x7 * uchar((wd.y >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}
"""
    return f"""
    inline void {p}qdot_quad(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {{
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        aa += x0 * uchar(wa & 0xffu); aa += x1 * uchar((wa >> 8) & 0xffu);
        aa += x2 * uchar((wa >> 16) & 0xffu); aa += x3 * uchar((wa >> 24) & 0xffu);
        ab += x0 * uchar(wb & 0xffu); ab += x1 * uchar((wb >> 8) & 0xffu);
        ab += x2 * uchar((wb >> 16) & 0xffu); ab += x3 * uchar((wb >> 24) & 0xffu);
        ac += x0 * uchar(wc & 0xffu); ac += x1 * uchar((wc >> 8) & 0xffu);
        ac += x2 * uchar((wc >> 16) & 0xffu); ac += x3 * uchar((wc >> 24) & 0xffu);
        ad += x0 * uchar(wd & 0xffu); ad += x1 * uchar((wd >> 8) & 0xffu);
        ad += x2 * uchar((wd >> 16) & 0xffu); ad += x3 * uchar((wd >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}
    inline void {p}qdot_quad_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {{
        if (count >= 4) {{
            {p}qdot_quad(x, wa, sca, bia, ra, wb, scb, bib, rb, wc, scc, bic, rc, wd, scd, bid, rd);
            return;
        }}
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        for (int i = 0; i < count; ++i) {{
            const float xv = x[i];
            sum += x[i];
            aa += xv * uchar((wa >> (8 * i)) & 0xffu);
            ab += xv * uchar((wb >> (8 * i)) & 0xffu);
            ac += xv * uchar((wc >> (8 * i)) & 0xffu);
            ad += xv * uchar((wd >> (8 * i)) & 0xffu);
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}
"""


def _qdot_one_helper(bits: int, prefix: str) -> str:
    """Bit-exact 1-row guarded affine QMV helper for M=1 shared_expert_gate."""

    p = prefix
    if bits == 4:
        return f"""
    inline void {p}qdot_one_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra
    ) {{
        float sum = 0.0f, aa = 0.0f;
        if (count >= 4) {{
            const ushort a0 = ushort(wa & 0xffffu);
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a0 & 0x000fu) + x1 * (a0 & 0x00f0u) + x2 * (a0 & 0x0f00u) + x3 * (a0 & 0xf000u));
        }}
        if (count >= 8) {{
            const ushort a1 = ushort(wa >> 16);
            const bfloat v0 = x[4], v1 = x[5], v2 = x[6], v3 = x[7];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a1 & 0x000fu) + x1 * (a1 & 0x00f0u) + x2 * (a1 & 0x0f00u) + x3 * (a1 & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
    }}
"""
    return f"""
    inline void {p}qdot_one_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra
    ) {{
        float sum = 0.0f, aa = 0.0f;
        for (int i = 0; i < count; ++i) {{
            const float xv = x[i];
            sum += x[i];
            aa += xv * uchar((wa >> (8 * i)) & 0xffu);
        }}
        ra += sca * aa + sum * bia;
    }}
"""


def _qmv_wide_load_and_dot(bits: int, wrow: str, k0: str, sc: str, bi: str, xc: str, dst: str) -> tuple[str, str]:
    if bits == 8:
        load = f"const uint2 _ww = *(const device uint2*)({wrow} + ({k0}));"
        dot = (
            f"{{ float _a = 0.0f;"
            f" _a += float(({xc})[0]) * float(({sc}) * float(uchar(_ww.x & 0xffu)) + ({bi}));"
            f" _a += float(({xc})[1]) * float(({sc}) * float(uchar((_ww.x >> 8) & 0xffu)) + ({bi}));"
            f" _a += float(({xc})[2]) * float(({sc}) * float(uchar((_ww.x >> 16) & 0xffu)) + ({bi}));"
            f" _a += float(({xc})[3]) * float(({sc}) * float(uchar((_ww.x >> 24) & 0xffu)) + ({bi}));"
            f" _a += float(({xc})[4]) * float(({sc}) * float(uchar(_ww.y & 0xffu)) + ({bi}));"
            f" _a += float(({xc})[5]) * float(({sc}) * float(uchar((_ww.y >> 8) & 0xffu)) + ({bi}));"
            f" _a += float(({xc})[6]) * float(({sc}) * float(uchar((_ww.y >> 16) & 0xffu)) + ({bi}));"
            f" _a += float(({xc})[7]) * float(({sc}) * float(uchar((_ww.y >> 24) & 0xffu)) + ({bi}));"
            f" ({dst}) += _a; }}"
        )
        return load, dot
    load = f"const uint _ww = *(const device uint*)({wrow} + (({k0}) >> 1));"
    dot = (
        f"{{ float _a = 0.0f;"
        f" _a += float(({xc})[0]) * float(({sc}) * float(_ww & 0xfu) + ({bi}));"
        f" _a += float(({xc})[1]) * float(({sc}) * float((_ww >> 4) & 0xfu) + ({bi}));"
        f" _a += float(({xc})[2]) * float(({sc}) * float((_ww >> 8) & 0xfu) + ({bi}));"
        f" _a += float(({xc})[3]) * float(({sc}) * float((_ww >> 12) & 0xfu) + ({bi}));"
        f" _a += float(({xc})[4]) * float(({sc}) * float((_ww >> 16) & 0xfu) + ({bi}));"
        f" _a += float(({xc})[5]) * float(({sc}) * float((_ww >> 20) & 0xfu) + ({bi}));"
        f" _a += float(({xc})[6]) * float(({sc}) * float((_ww >> 24) & 0xfu) + ({bi}));"
        f" _a += float(({xc})[7]) * float(({sc}) * float((_ww >> 28) & 0xfu) + ({bi}));"
        f" ({dst}) += _a; }}"
    )
    return load, dot


def build_persistent_moe_header(
    *,
    rows: int,
    hidden: int,
    inter: int,
    num_experts: int,
    top_k: int,
    workers: int,
    routed_bits: int = 4,
    routed_group: int = 64,
    routed_down_bits: Optional[int] = None,
    routed_down_group: Optional[int] = None,
    router_bits: int = 8,
    router_group: int = 64,
    has_shared: bool = True,
    shared_inter: int = 512,
    shared_bits: int = 4,
    shared_group: int = 64,
    shared_gate_bits: int = 4,
    shared_gate_group: int = 64,
    stream_hint: bool | None = None,
) -> str:
    """Build the clean-room persistent MoE Metal header (Metal 3.2 / 4.0 / 4.1)."""

    m, h, ni, e, tk = int(rows), int(hidden), int(inter), int(num_experts), int(top_k)
    rb, rg = int(routed_bits), int(routed_group)
    rdb = rb if routed_down_bits is None else int(routed_down_bits)
    _ = rg if routed_down_group is None else int(routed_down_group)
    rtb, rtg = int(router_bits), int(router_group)
    si = int(shared_inter) if has_shared else 0
    sb, sg = int(shared_bits), int(shared_group)
    sgb = int(shared_gate_bits)

    rgu_fast = _uses_fast_qmv(h, 2 * ni, rb)
    rdn_fast = _uses_fast_qmv(ni, h, rdb)
    rt_fast = _uses_fast_qmv(h, e, rtb)

    helpers = [
        _qdot_quad_helper(rb, rgu_fast, "rgu_"),
        _qdot_quad_helper(rdb, rdn_fast, "rdn_"),
    ]
    if m == 1:
        helpers.append(_qdot_quad_helper(rtb, rt_fast, "rt_"))
        if has_shared:
            sgu_fast = _uses_fast_qmv(h, 2 * si, sb)
            sdn_fast = _uses_fast_qmv(si, h, sb)
            helpers.append(_qdot_quad_helper(sb, sgu_fast, "sgu_"))
            helpers.append(_qdot_quad_helper(sb, sdn_fast, "sdn_"))
            helpers.append(_qdot_one_helper(sgb, "sgate_"))

    return f"""
    #include <metal_atomic>
    #include <metal_compute>
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;

    {stream_load_metal_header(stream_hint)}

    struct alignas(64) CacheLineAtomic {{
        atomic_uint value;
        uint pad[15];
    }};

    struct BatchSync {{
        CacheLineAtomic router_done;
        CacheLineAtomic route_tail_done;
        CacheLineAtomic shared_gu_done;
        CacheLineAtomic gate_up_queue;
        CacheLineAtomic gate_up_done;
        CacheLineAtomic down_queue;
        CacheLineAtomic down_done;
        CacheLineAtomic output_done;
    }};

    static_assert(sizeof(CacheLineAtomic) == 64, "CacheLineAtomic must span 64 B");
    static_assert(sizeof(BatchSync) == {len(BATCH_SYNC_COUNTERS) * CACHE_LINE_BYTES}, "BatchSync layout mismatch");

    inline void mtplx_spin_yield() {{
    #if defined(__HAVE_YIELD_SIMDGROUP__)
        yield_simdgroup(1u);
    #endif
    }}

    inline void mtplx_fence_release() {{
    #if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
        atomic_thread_fence(mem_flags::mem_device, memory_order_release, thread_scope_device);
    #elif defined(__HAVE_ATOMIC_FENCE__)
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    #endif
    }}

    inline void mtplx_fence_acquire() {{
    #if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
        atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
    #elif defined(__HAVE_ATOMIC_FENCE__)
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    #endif
    }}

    inline uint mtplx_atomic_add(device atomic_uint* ptr, uint delta) {{
    #if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
        return atomic_fetch_add_explicit(ptr, delta, memory_order_acq_rel, mem_flags::mem_device);
    #else
        return atomic_fetch_add_explicit(ptr, delta, memory_order_relaxed);
    #endif
    }}

    inline uint mtplx_atomic_load(device atomic_uint* ptr) {{
    #if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
        return atomic_load_explicit(ptr, memory_order_acquire, mem_flags::mem_device);
    #else
        return atomic_load_explicit(ptr, memory_order_relaxed);
    #endif
    }}

    inline void mtplx_atomic_store(device atomic_uint* ptr, uint val) {{
    #if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
        atomic_store_explicit(ptr, val, memory_order_release, mem_flags::mem_device);
    #else
        atomic_store_explicit(ptr, val, memory_order_relaxed);
    #endif
    }}

    // One-shot self-resetting grid barrier across all resident worker TGs.
    // Each phase uses its own dedicated 64 B cache-line counter so counter
    // transitions 0 -> 1 -> ... -> workers -> 0 strictly once per dispatch.
    inline void mtplx_grid_barrier(device atomic_uint* counter, uint workers, uint tid) {{
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (tid == 0u) {{
            mtplx_fence_release();
            const uint prev = mtplx_atomic_add(counter, 1u);
            if (prev + 1u == workers) {{
                mtplx_atomic_store(counter, 0u);
            }} else {{
                while (mtplx_atomic_load(counter) != 0u) {{
                    mtplx_spin_yield();
                }}
            }}
            mtplx_fence_acquire();
        }}
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }}

    // Simdgroup-level producer-consumer wait for one expert group's gate+up tiles.
    // All 32 lanes acquire once per unseen group (tracked via a 128-bit bitmask
    // in the caller) so zero stale L1 lines remain and subsequent tiles skip both
    // the atomic poll and the device fence.
    inline void mtplx_simd_wait_group(
        device CacheLineAtomic* hidden_ready,
        uint grp,
        uint target,
        uint lane,
        thread ulong& seen_lo,
        thread ulong& seen_hi
    ) {{
        const bool is_hi = grp >= 64u;
        const ulong bit = 1ul << (grp & 63u);
        const bool already = is_hi ? ((seen_hi & bit) != 0ul) : ((seen_lo & bit) != 0ul);
        if (already) {{
            return;
        }}
        if (lane == 0u) {{
            while (mtplx_atomic_load(&hidden_ready[grp].value) < target) {{
                mtplx_spin_yield();
            }}
        }}
        simdgroup_barrier(mem_flags::mem_device);
        mtplx_fence_acquire();
        if (is_hi) {{
            seen_hi |= bit;
        }} else {{
            seen_lo |= bit;
        }}
    }}

    // Order-preserving map from non-NaN 16-bit float to uint16 for stable top-K.
    inline uint mtplx_route_sort_key(bfloat v, uint idx) {{
        const ushort u = as_type<ushort>(v);
        const ushort k = (u & 0x8000u) ? ushort(~u) : ushort(u | 0x8000u);
        return (uint(k) << 16) | idx;
    }}

    inline bfloat mtplx_decode_sort_key(uint key) {{
        const ushort k = ushort(key >> 16);
        const ushort u = (k & 0x8000u) ? ushort(k & 0x7fffu) : ushort(~k);
        return as_type<bfloat>(u);
    }}

    constant constexpr uint P_ROWS = {m}u;
    constant constexpr uint P_HIDDEN = {h}u;
    constant constexpr uint P_INTER = {ni}u;
    constant constexpr uint P_FUSED_OUT = {2 * ni}u;
    constant constexpr uint P_EXPERTS = {e}u;
    constant constexpr uint P_TOP_K = {tk}u;
    constant constexpr uint P_PAIRS = {m * tk}u;
    constant constexpr uint P_WORKERS = {int(workers)}u;

    {"".join(helpers)}
"""


def build_persistent_moe_source(
    *,
    rows: int,
    hidden: int,
    inter: int,
    num_experts: int,
    top_k: int,
    workers: int,
    norm_topk: bool = True,
    routed_bits: int = 4,
    routed_group: int = 64,
    routed_down_bits: Optional[int] = None,
    routed_down_group: Optional[int] = None,
    router_bits: int = 8,
    router_group: int = 64,
    has_shared: bool = True,
    shared_inter: int = 512,
    shared_bits: int = 4,
    shared_group: int = 64,
    shared_gate_bits: int = 4,
    shared_gate_group: int = 64,
    hc_count: int = 4,
    has_residual: bool = True,
    standalone_sync_mutable: bool = False,
) -> str:
    """Build the clean-room 1-dispatch persistent MoE Metal kernel body."""

    m, h, ni, e, tk = int(rows), int(hidden), int(inter), int(num_experts), int(top_k)
    w_cnt = int(workers)
    rb, rg = int(routed_bits), int(routed_group)
    rdb = rb if routed_down_bits is None else int(routed_down_bits)
    rdg = rg if routed_down_group is None else int(routed_down_group)
    rtb, rtg = int(router_bits), int(router_group)
    si = int(shared_inter) if has_shared else 0
    sb, sg = int(shared_bits), int(shared_group)
    sgb, sgg = int(shared_gate_bits), int(shared_gate_group)
    hc = int(hc_count)

    layout = persistent_sync_layout(m, tk, e, ni, si, has_shared=has_shared)

    # Phase 1 tile partitioning: overlap router GEMV with early tail-TG shared gate+up.
    ntot = e + (1 if has_shared else 0)
    rows_per_rt_tg = 16
    rt_tiles = (ntot + rows_per_rt_tg - 1) // rows_per_rt_tg
    sgu_tiles = (si // 8) if has_shared else 0
    if has_shared and w_cnt > 1:
        if w_cnt > rt_tiles:
            rt_workers = rt_tiles
            early_shared = min(sgu_tiles, w_cnt - rt_workers)
        else:
            early_shared = min(sgu_tiles, w_cnt // 3)
            rt_workers = max(1, w_cnt - early_shared)
    else:
        rt_workers = max(1, w_cnt)
        early_shared = 0

    # --- Phase 1A: Router + folded shared_expert_gate GEMV ---
    if m == 1:
        rt_fast = _uses_fast_qmv(h, e, rtb)
        rt_vpt = (16 if rt_fast else 8) if rtb == 4 else (8 if rt_fast else 4)
        rt_blk = rt_vpt * 32
        rt_wb = h * rtb // 8
        rt_gp = h // rtg
        rt_bpt = rt_vpt * rtb // 8
        rt_sdiv = rtg // rt_vpt
        rt_wt = "uint2" if rt_fast else "uint"
        if rt_fast:
            rt_loop = f"""
                for (uint k = 0u; k < P_HIDDEN; k += {rt_blk}u) {{
                    const {rt_wt} wa = mtplx_stream_load((const device {rt_wt}*)rw_p);
                    const {rt_wt} wb = mtplx_stream_load((const device {rt_wt}*)(rw_p + {rt_wb}u));
                    const {rt_wt} wc = mtplx_stream_load((const device {rt_wt}*)(rw_p + 2u * {rt_wb}u));
                    const {rt_wt} wd = mtplx_stream_load((const device {rt_wt}*)(rw_p + 3u * {rt_wb}u));
                    rt_qdot_quad(rx_p + k, wa, float(*rs_p), float(*rb_p), ra, wb, float(rs_p[{rt_gp}u]), float(rb_p[{rt_gp}u]), rbb, wc, float(rs_p[2u * {rt_gp}u]), float(rb_p[2u * {rt_gp}u]), rc, wd, float(rs_p[3u * {rt_gp}u]), float(rb_p[3u * {rt_gp}u]), rd);
                    rw_p += {rt_blk * rtb // 8}u;
                    rs_p += {rt_blk // rtg}u;
                    rb_p += {rt_blk // rtg}u;
                }}"""
        else:
            rt_loop = f"""
                int k = 0;
                for (; k < {h - rt_blk}; k += {rt_blk}) {{
                    const {rt_wt} wa = mtplx_stream_load((const device {rt_wt}*)rw_p);
                    const {rt_wt} wb = mtplx_stream_load((const device {rt_wt}*)(rw_p + {rt_wb}u));
                    const {rt_wt} wc = mtplx_stream_load((const device {rt_wt}*)(rw_p + 2u * {rt_wb}u));
                    const {rt_wt} wd = mtplx_stream_load((const device {rt_wt}*)(rw_p + 3u * {rt_wb}u));
                    rt_qdot_quad(rx_p + k, wa, float(*rs_p), float(*rb_p), ra, wb, float(rs_p[{rt_gp}u]), float(rb_p[{rt_gp}u]), rbb, wc, float(rs_p[2u * {rt_gp}u]), float(rb_p[2u * {rt_gp}u]), rc, wd, float(rs_p[3u * {rt_gp}u]), float(rb_p[3u * {rt_gp}u]), rd);
                    rw_p += {rt_blk * rtb // 8}u;
                    rs_p += {rt_blk // rtg}u;
                    rb_p += {rt_blk // rtg}u;
                }}
                const int rem = clamp({h} - k - int(lane * {rt_vpt}u), 0, {rt_vpt});
                if (rem > 0) {{
                    const {rt_wt} wa = mtplx_stream_load((const device {rt_wt}*)rw_p);
                    const {rt_wt} wb = mtplx_stream_load((const device {rt_wt}*)(rw_p + {rt_wb}u));
                    const {rt_wt} wc = mtplx_stream_load((const device {rt_wt}*)(rw_p + 2u * {rt_wb}u));
                    const {rt_wt} wd = mtplx_stream_load((const device {rt_wt}*)(rw_p + 3u * {rt_wb}u));
                    rt_qdot_quad_safe(rx_p + k, rem, wa, float(*rs_p), float(*rb_p), ra, wb, float(rs_p[{rt_gp}u]), float(rb_p[{rt_gp}u]), rbb, wc, float(rs_p[2u * {rt_gp}u]), float(rb_p[2u * {rt_gp}u]), rc, wd, float(rs_p[3u * {rt_gp}u]), float(rb_p[3u * {rt_gp}u]), rd);
                }}"""
        sg_vpt = 8 if sgb == 4 else 4
        sg_blk = sg_vpt * 32
        sg_bpt = sg_vpt * sgb // 8
        sg_sdiv = sgg // sg_vpt
        shared_gate_m1 = f"""
            if (sg == 0u && out0 == P_EXPERTS) {{
                const device bfloat* gx = value + lane * {sg_vpt}u;
                const device uchar* gw = (const device uchar*)sgate_w + lane * {sg_bpt}u;
                const device bfloat* gs = sgate_s + lane / {sg_sdiv}u;
                const device bfloat* gb = sgate_b + lane / {sg_sdiv}u;
                float gr = 0.0f;
                for (int gk = 0; gk < {h}; gk += {sg_blk}) {{
                    const int grem = clamp({h} - gk - int(lane * {sg_vpt}u), 0, {sg_vpt});
                    if (grem > 0) {{
                        const uint gword = *(const device uint*)gw;
                        sgate_qdot_one_safe(gx + gk, grem, gword, float(*gs), float(*gb), gr);
                    }}
                    gw += {sg_blk * sgb // 8}u;
                    gs += {sg_blk // sgg}u;
                    gb += {sg_blk // sgg}u;
                }}
                gr = simd_sum(gr);
                if (lane == 0u) shared_logits[0] = bfloat(gr);
            }}""" if has_shared else ""
        router_phase = f"""
        for (uint t = worker; t < {rt_tiles}u; t += {rt_workers}u) {{
            const uint out0 = t * 16u + sg * 4u;
            if (out0 < P_EXPERTS) {{
                const device bfloat* rx_p = value + lane * {rt_vpt}u;
                const device uchar* rw_p = (const device uchar*)router_w + (size_t)out0 * {rt_wb}u + lane * {rt_bpt}u;
                const device bfloat* rs_p = router_s + (size_t)out0 * {rt_gp}u + lane / {rt_sdiv}u;
                const device bfloat* rb_p = router_b + (size_t)out0 * {rt_gp}u + lane / {rt_sdiv}u;
                float ra = 0.0f, rbb = 0.0f, rc = 0.0f, rd = 0.0f;
                {rt_loop}
                ra = simd_sum(ra); rbb = simd_sum(rbb); rc = simd_sum(rc); rd = simd_sum(rd);
                if (lane == 0u) {{
                    logits[out0]      = bfloat(ra);
                    logits[out0 + 1u] = bfloat(rbb);
                    logits[out0 + 2u] = bfloat(rc);
                    logits[out0 + 3u] = bfloat(rd);
                }}
            }}
            {shared_gate_m1}
        }}"""
    else:
        rt_ng = h // rtg
        rt_sub = rtg // 8
        rt_ws = h * rtb // 8
        rt_ld, rt_dot = _qmv_wide_load_and_dot(rtb, "wrow", "k0", "sc", "bi", "xc", "res[j]")
        sg_ng = h // sgg
        sg_sub = sgg // 8
        sg_ld, sg_dot = _qmv_wide_load_and_dot(sgb, "(const device uchar*)sgate_w", "k0", "sc", "bi", "xc", "res[j]")
        sg_branch = f"""
            }} else if (out_row == P_EXPERTS) {{
                float res[P_ROWS];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < P_ROWS; ++j) res[j] = 0.0f;
                for (uint g = k_lane; g < {sg_ng}u; g += 8u) {{
                    const float sc = float(sgate_s[g]);
                    const float bi = float(sgate_b[g]);
                    #pragma clang loop unroll(full)
                    for (uint sub = 0u; sub < {sg_sub}u; ++sub) {{
                        const uint k0 = g * {sgg}u + sub * 8u;
                        {sg_ld}
                        #pragma clang loop unroll(full)
                        for (uint j = 0u; j < P_ROWS; ++j) {{
                            const device bfloat* xc = value + (size_t)j * P_HIDDEN + k0;
                            {sg_dot}
                        }}
                    }}
                }}
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < P_ROWS; ++j) {{
                    res[j] += simd_shuffle_down(res[j], 4);
                    res[j] += simd_shuffle_down(res[j], 2);
                    res[j] += simd_shuffle_down(res[j], 1);
                    if (k_lane == 0u) shared_logits[j] = bfloat(res[j]);
                }}""" if has_shared else ""
        router_phase = f"""
        const uint sg_row = lane / 8u;
        const uint k_lane = lane % 8u;
        for (uint t = worker; t < {rt_tiles}u; t += {rt_workers}u) {{
            const uint out_row = t * 16u + sg * 4u + sg_row;
            if (out_row < P_EXPERTS) {{
                const device uchar* wrow = (const device uchar*)router_w + (size_t)out_row * {rt_ws}u;
                const device bfloat* srow = router_s + (size_t)out_row * {rt_ng}u;
                const device bfloat* brow = router_b + (size_t)out_row * {rt_ng}u;
                float res[P_ROWS];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < P_ROWS; ++j) res[j] = 0.0f;
                for (uint g = k_lane; g < {rt_ng}u; g += 8u) {{
                    const float sc = float(srow[g]);
                    const float bi = float(brow[g]);
                    #pragma clang loop unroll(full)
                    for (uint sub = 0u; sub < {rt_sub}u; ++sub) {{
                        const uint k0 = g * {rtg}u + sub * 8u;
                        {rt_ld}
                        #pragma clang loop unroll(full)
                        for (uint j = 0u; j < P_ROWS; ++j) {{
                            const device bfloat* xc = value + (size_t)j * P_HIDDEN + k0;
                            {rt_dot}
                        }}
                    }}
                }}
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < P_ROWS; ++j) {{
                    res[j] += simd_shuffle_down(res[j], 4);
                    res[j] += simd_shuffle_down(res[j], 2);
                    res[j] += simd_shuffle_down(res[j], 1);
                    if (k_lane == 0u) logits[(size_t)j * P_EXPERTS + out_row] = bfloat(res[j]);
                }}
            {sg_branch}
            }}
        }}"""

    # --- Shared expert gate+up+SwiGLU tile helper macro (run in Phase 1 tail + Phase 2!) ---
    if has_shared:
        if m == 1:
            sgu_fast = _uses_fast_qmv(h, 2 * si, sb)
            sv = (16 if sgu_fast else 8) if sb == 4 else (8 if sgu_fast else 4)
            sblk = sv * 32
            swb = h * sb // 8
            sgp = h // sg
            sbpt = sv * sb // 8
            ssdiv = sg // sv
            swt = "uint2" if sgu_fast else "uint"
            if sgu_fast:
                sloop = f"""
                    for (uint k = 0u; k < P_HIDDEN; k += {sblk}u) {{
                        const {swt} wg0 = mtplx_stream_load((const device {swt}*)gw_p);
                        const {swt} wg1 = mtplx_stream_load((const device {swt}*)(gw_p + {swb}u));
                        const {swt} wu0 = mtplx_stream_load((const device {swt}*)uw_p);
                        const {swt} wu1 = mtplx_stream_load((const device {swt}*)(uw_p + {swb}u));
                        sgu_qdot_quad(sx_p + k, wg0, float(*gs_p), float(*gb_p), g0, wg1, float(gs_p[{sgp}u]), float(gb_p[{sgp}u]), g1, wu0, float(*us_p), float(*ub_p), u0, wu1, float(us_p[{sgp}u]), float(ub_p[{sgp}u]), u1);
                        gw_p += {sblk * sb // 8}u; uw_p += {sblk * sb // 8}u;
                        gs_p += {sblk // sg}u; gb_p += {sblk // sg}u;
                        us_p += {sblk // sg}u; ub_p += {sblk // sg}u;
                    }}"""
            else:
                sloop = f"""
                    int k = 0;
                    for (; k < {h - sblk}; k += {sblk}) {{
                        const {swt} wg0 = mtplx_stream_load((const device {swt}*)gw_p);
                        const {swt} wg1 = mtplx_stream_load((const device {swt}*)(gw_p + {swb}u));
                        const {swt} wu0 = mtplx_stream_load((const device {swt}*)uw_p);
                        const {swt} wu1 = mtplx_stream_load((const device {swt}*)(uw_p + {swb}u));
                        sgu_qdot_quad(sx_p + k, wg0, float(*gs_p), float(*gb_p), g0, wg1, float(gs_p[{sgp}u]), float(gb_p[{sgp}u]), g1, wu0, float(*us_p), float(*ub_p), u0, wu1, float(us_p[{sgp}u]), float(ub_p[{sgp}u]), u1);
                        gw_p += {sblk * sb // 8}u; uw_p += {sblk * sb // 8}u;
                        gs_p += {sblk // sg}u; gb_p += {sblk // sg}u;
                        us_p += {sblk // sg}u; ub_p += {sblk // sg}u;
                    }}
                    const int srem = clamp({h} - k - int(lane * {sv}u), 0, {sv});
                    if (srem > 0) {{
                        const {swt} wg0 = mtplx_stream_load((const device {swt}*)gw_p);
                        const {swt} wg1 = mtplx_stream_load((const device {swt}*)(gw_p + {swb}u));
                        const {swt} wu0 = mtplx_stream_load((const device {swt}*)uw_p);
                        const {swt} wu1 = mtplx_stream_load((const device {swt}*)(uw_p + {swb}u));
                        sgu_qdot_quad_safe(sx_p + k, srem, wg0, float(*gs_p), float(*gb_p), g0, wg1, float(gs_p[{sgp}u]), float(gb_p[{sgp}u]), g1, wu0, float(*us_p), float(*ub_p), u0, wu1, float(us_p[{sgp}u]), float(ub_p[{sgp}u]), u1);
                    }}"""
            shared_tile_body = f"""
                const uint scol0 = st * 8u + sg * 2u;
                const device bfloat* sx_p = value + lane * {sv}u;
                const device uchar* gw_p = (const device uchar*)sgu_w + (size_t)scol0 * {swb}u + lane * {sbpt}u;
                const device uchar* uw_p = (const device uchar*)sgu_w + (size_t)({si}u + scol0) * {swb}u + lane * {sbpt}u;
                const device bfloat* gs_p = sgu_s + (size_t)scol0 * {sgp}u + lane / {ssdiv}u;
                const device bfloat* gb_p = sgu_b + (size_t)scol0 * {sgp}u + lane / {ssdiv}u;
                const device bfloat* us_p = sgu_s + (size_t)({si}u + scol0) * {sgp}u + lane / {ssdiv}u;
                const device bfloat* ub_p = sgu_b + (size_t)({si}u + scol0) * {sgp}u + lane / {ssdiv}u;
                float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
                {sloop}
                g0 = simd_sum(g0); g1 = simd_sum(g1); u0 = simd_sum(u0); u1 = simd_sum(u1);
                if (lane == 0u) {{
                    shared_h[scol0]      = bfloat(float(silu_table[as_type<ushort>(bfloat(g0))]) * float(bfloat(u0)));
                    shared_h[scol0 + 1u] = bfloat(float(silu_table[as_type<ushort>(bfloat(g1))]) * float(bfloat(u1)));
                }}"""
        else:
            s_ng = h // sg
            s_sub = sg // 8
            s_ws = h * sb // 8
            sg_ld_w, sg_dot_w = _qmv_wide_load_and_dot(sb, "sw_row", "k0", "s_sc", "s_bi", "sxc", "sres[j]")
            shared_tile_body = f"""
                const bool s_is_up = sg >= 2u;
                const uint s_half = sg & 1u;
                const uint s_row_sg = lane / 8u;
                const uint s_kl = lane % 8u;
                const uint pair_col = st * 8u + s_half * 4u + s_row_sg;
                const uint srow = (s_is_up ? {si}u : 0u) + pair_col;
                const device uchar* sw_row = (const device uchar*)sgu_w + (size_t)srow * {s_ws}u;
                const device bfloat* ss_row = sgu_s + (size_t)srow * {s_ng}u;
                const device bfloat* sb_row = sgu_b + (size_t)srow * {s_ng}u;
                float sres[P_ROWS];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < P_ROWS; ++j) sres[j] = 0.0f;
                for (uint g = s_kl; g < {s_ng}u; g += 8u) {{
                    const float s_sc = float(ss_row[g]);
                    const float s_bi = float(sb_row[g]);
                    #pragma clang loop unroll(full)
                    for (uint sub = 0u; sub < {s_sub}u; ++sub) {{
                        const uint k0 = g * {sg}u + sub * 8u;
                        {sg_ld_w}
                        #pragma clang loop unroll(full)
                        for (uint j = 0u; j < P_ROWS; ++j) {{
                            const device bfloat* sxc = value + (size_t)j * P_HIDDEN + k0;
                            {sg_dot_w}
                        }}
                    }}
                }}
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < P_ROWS; ++j) {{
                    sres[j] += simd_shuffle_down(sres[j], 4);
                    sres[j] += simd_shuffle_down(sres[j], 2);
                    sres[j] += simd_shuffle_down(sres[j], 1);
                }}
                if (s_is_up && s_kl == 0u) {{
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < P_ROWS; ++j) sh_up_tg[s_half][s_row_sg][j] = bfloat(sres[j]);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (!s_is_up && s_kl == 0u) {{
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < P_ROWS; ++j) {{
                        const bfloat gv = bfloat(sres[j]);
                        shared_h[(size_t)j * {si}u + pair_col] = bfloat(
                            float(silu_table[as_type<ushort>(gv)]) * float(sh_up_tg[s_half][s_row_sg][j])
                        );
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);"""
        shared_p1 = f"""
        else if (worker < {rt_workers + early_shared}u) {{
            const uint st = worker - {rt_workers}u;
            if (st < {sgu_tiles}u) {{
                {shared_tile_body}
            }}
        }}""" if early_shared > 0 else ""
        if w_cnt > 1 and early_shared < sgu_tiles:
            shared_p2 = f"""
        else {{
            for (uint st = {early_shared}u + (worker - 1u); st < {sgu_tiles}u; st += {w_cnt - 1}u) {{
                {shared_tile_body}
            }}
        }}"""
        elif w_cnt == 1 and sgu_tiles > 0:
            shared_p2 = f"""
        for (uint st = 0u; st < {sgu_tiles}u; ++st) {{
            {shared_tile_body}
        }}"""
        else:
            shared_p2 = ""
        sh_up_decl = f"threadgroup bfloat sh_up_tg[2][4][{m}];" if m >= 2 else ""
    else:
        shared_p1 = ""
        shared_p2 = ""
        sh_up_decl = ""

    # --- Phase 2: Exact softmax + stable top-K + renorm + shared gate + CSR (worker 0) ---
    row_threads = e // 4
    row_warps = max(1, (row_threads + 31) // 32)
    renorm_code = """
                    bfloat total = bfloat(0.0f);
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < P_TOP_K; ++j) total = kept[j] + total;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < P_TOP_K; ++j) {
                        expert_ids[r * P_TOP_K + j] = winners[j];
                        route_scores[r * P_TOP_K + j] = kept[j] / total;
                    }""" if norm_topk else """
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < P_TOP_K; ++j) {
                        expert_ids[r * P_TOP_K + j] = winners[j];
                        route_scores[r * P_TOP_K + j] = kept[j];
                    }"""
    sf_write = (
        "shared_factor[r] = gate_table[as_type<ushort>(shared_logits[r])];"
        if has_shared
        else ""
    )

    # --- Phase 3: Static-then-atomic single-pass routed gate+up+SwiGLU ---
    rgu_fast = _uses_fast_qmv(h, 2 * ni, rb)
    gu_vpt = (16 if rgu_fast else 8) if rb == 4 else (8 if rgu_fast else 4)
    gu_blk = gu_vpt * 32
    gu_wb = h * rb // 8
    gu_gp = h // rg
    gu_bpt = gu_vpt * rb // 8
    gu_sdiv = rg // gu_vpt
    gu_wt = "uint2" if rgu_fast else "uint"
    gu_col_tiles = ni // 8
    chunk = min(m, 4)

    p_loads = "\n                ".join(
        f"const uint p{c} = {('pair_indices[base]' if c == 0 else f'(cnt > {c}u) ? pair_indices[base + {c}u] : p0')};"
        for c in range(chunk)
    )
    x_ptrs = "\n                ".join(
        f"const device bfloat* x{c} = value + (size_t)(p{c} / P_TOP_K) * P_HIDDEN + lane * {gu_vpt}u;"
        for c in range(chunk)
    )
    acc_decls = "\n                ".join(
        f"float g{c}a = 0.0f, g{c}b = 0.0f, u{c}a = 0.0f, u{c}b = 0.0f;"
        for c in range(chunk)
    )
    gu_calls = "\n                    ".join(
        f"{'' if c == 0 else f'if (cnt > {c}u) '}rgu_qdot_quad(x{c} + k, wg0, sg0, bg0, g{c}a, wg1, sg1, bg1, g{c}b, wu0, su0, bu0, u{c}a, wu1, su1, bu1, u{c}b);"
        for c in range(chunk)
    )
    gu_safe_calls = "\n                    ".join(
        f"{'' if c == 0 else f'if (cnt > {c}u) '}rgu_qdot_quad_safe(x{c} + k, rem, wg0, sg0, bg0, g{c}a, wg1, sg1, bg1, g{c}b, wu0, su0, bu0, u{c}a, wu1, su1, bu1, u{c}b);"
        for c in range(chunk)
    )
    gu_stores = "\n                ".join(
        f"{'' if c == 0 else f'if (cnt > {c}u) '}{{ "
        f"const float sga = simd_sum(g{c}a), sgb_v = simd_sum(g{c}b), sua = simd_sum(u{c}a), sub_v = simd_sum(u{c}b); "
        f"if (lane == 0u) {{ "
        f"const size_t dst = (size_t)p{c} * P_INTER + col0; "
        f"routed_h[dst]      = bfloat(float(silu_table[as_type<ushort>(bfloat(sga))]) * float(bfloat(sua))); "
        f"routed_h[dst + 1u] = bfloat(float(silu_table[as_type<ushort>(bfloat(sgb_v))]) * float(bfloat(sub_v))); "
        f"}} }}"
        for c in range(chunk)
    )
    if rgu_fast:
        gu_loop = f"""
                for (uint k = 0u; k < P_HIDDEN; k += {gu_blk}u) {{
                    const {gu_wt} wg0 = mtplx_stream_load((const device {gu_wt}*)gw_p);
                    const {gu_wt} wg1 = mtplx_stream_load((const device {gu_wt}*)(gw_p + {gu_wb}u));
                    const {gu_wt} wu0 = mtplx_stream_load((const device {gu_wt}*)uw_p);
                    const {gu_wt} wu1 = mtplx_stream_load((const device {gu_wt}*)(uw_p + {gu_wb}u));
                    const float sg0 = float(*gs_p), bg0 = float(*gb_p);
                    const float sg1 = float(gs_p[{gu_gp}u]), bg1 = float(gb_p[{gu_gp}u]);
                    const float su0 = float(*us_p), bu0 = float(*ub_p);
                    const float su1 = float(us_p[{gu_gp}u]), bu1 = float(ub_p[{gu_gp}u]);
                    {gu_calls}
                    gw_p += {gu_blk * rb // 8}u; uw_p += {gu_blk * rb // 8}u;
                    gs_p += {gu_blk // rg}u; gb_p += {gu_blk // rg}u;
                    us_p += {gu_blk // rg}u; ub_p += {gu_blk // rg}u;
                }}"""
    else:
        gu_loop = f"""
                int k = 0;
                for (; k < {h - gu_blk}; k += {gu_blk}) {{
                    const {gu_wt} wg0 = mtplx_stream_load((const device {gu_wt}*)gw_p);
                    const {gu_wt} wg1 = mtplx_stream_load((const device {gu_wt}*)(gw_p + {gu_wb}u));
                    const {gu_wt} wu0 = mtplx_stream_load((const device {gu_wt}*)uw_p);
                    const {gu_wt} wu1 = mtplx_stream_load((const device {gu_wt}*)(uw_p + {gu_wb}u));
                    const float sg0 = float(*gs_p), bg0 = float(*gb_p);
                    const float sg1 = float(gs_p[{gu_gp}u]), bg1 = float(gb_p[{gu_gp}u]);
                    const float su0 = float(*us_p), bu0 = float(*ub_p);
                    const float su1 = float(us_p[{gu_gp}u]), bu1 = float(ub_p[{gu_gp}u]);
                    {gu_calls}
                    gw_p += {gu_blk * rb // 8}u; uw_p += {gu_blk * rb // 8}u;
                    gs_p += {gu_blk // rg}u; gb_p += {gu_blk // rg}u;
                    us_p += {gu_blk // rg}u; ub_p += {gu_blk // rg}u;
                }}
                const int rem = clamp({h} - k - int(lane * {gu_vpt}u), 0, {gu_vpt});
                if (rem > 0) {{
                    const {gu_wt} wg0 = mtplx_stream_load((const device {gu_wt}*)gw_p);
                    const {gu_wt} wg1 = mtplx_stream_load((const device {gu_wt}*)(gw_p + {gu_wb}u));
                    const {gu_wt} wu0 = mtplx_stream_load((const device {gu_wt}*)uw_p);
                    const {gu_wt} wu1 = mtplx_stream_load((const device {gu_wt}*)(uw_p + {gu_wb}u));
                    const float sg0 = float(*gs_p), bg0 = float(*gb_p);
                    const float sg1 = float(gs_p[{gu_gp}u]), bg1 = float(gb_p[{gu_gp}u]);
                    const float su0 = float(*us_p), bu0 = float(*ub_p);
                    const float su1 = float(us_p[{gu_gp}u]), bu1 = float(ub_p[{gu_gp}u]);
                    {gu_safe_calls}
                }}"""

    # --- Phase 4: Barrier-free per-simdgroup down + inline shared down + residual ---
    rdn_fast = _uses_fast_qmv(ni, h, rdb)
    dn_vpt = (16 if rdn_fast else 8) if rdb == 4 else (8 if rdn_fast else 4)
    dn_blk = dn_vpt * 32
    dn_wb = ni * rdb // 8
    dn_gp = ni // rdg
    dn_bpt = dn_vpt * rdb // 8
    dn_sdiv = rdg // dn_vpt
    dn_wt = "uint2" if rdn_fast else "uint"
    dn_col_tiles = h // 4

    if rdn_fast:
        dn_loop = f"""
                for (uint k = 0u; k < P_INTER; k += {dn_blk}u) {{
                    const {dn_wt} wa = mtplx_stream_load((const device {dn_wt}*)dw_p);
                    const {dn_wt} wb = mtplx_stream_load((const device {dn_wt}*)(dw_p + {dn_wb}u));
                    const {dn_wt} wc = mtplx_stream_load((const device {dn_wt}*)(dw_p + 2u * {dn_wb}u));
                    const {dn_wt} wd = mtplx_stream_load((const device {dn_wt}*)(dw_p + 3u * {dn_wb}u));
                    rdn_qdot_quad(dx_p + k, wa, float(*ds_p), float(*db_p), da, wb, float(ds_p[{dn_gp}u]), float(db_p[{dn_gp}u]), db, wc, float(ds_p[2u * {dn_gp}u]), float(db_p[2u * {dn_gp}u]), dc, wd, float(ds_p[3u * {dn_gp}u]), float(db_p[3u * {dn_gp}u]), dd);
                    dw_p += {dn_blk * rdb // 8}u;
                    ds_p += {dn_blk // rdg}u;
                    db_p += {dn_blk // rdg}u;
                }}"""
    else:
        dn_loop = f"""
                int k = 0;
                for (; k < {ni - dn_blk}; k += {dn_blk}) {{
                    const {dn_wt} wa = mtplx_stream_load((const device {dn_wt}*)dw_p);
                    const {dn_wt} wb = mtplx_stream_load((const device {dn_wt}*)(dw_p + {dn_wb}u));
                    const {dn_wt} wc = mtplx_stream_load((const device {dn_wt}*)(dw_p + 2u * {dn_wb}u));
                    const {dn_wt} wd = mtplx_stream_load((const device {dn_wt}*)(dw_p + 3u * {dn_wb}u));
                    rdn_qdot_quad(dx_p + k, wa, float(*ds_p), float(*db_p), da, wb, float(ds_p[{dn_gp}u]), float(db_p[{dn_gp}u]), db, wc, float(ds_p[2u * {dn_gp}u]), float(db_p[2u * {dn_gp}u]), dc, wd, float(ds_p[3u * {dn_gp}u]), float(db_p[3u * {dn_gp}u]), dd);
                    dw_p += {dn_blk * rdb // 8}u;
                    ds_p += {dn_blk // rdg}u;
                    db_p += {dn_blk // rdg}u;
                }}
                const int drem = clamp({ni} - k - int(lane * {dn_vpt}u), 0, {dn_vpt});
                if (drem > 0) {{
                    const {dn_wt} wa = mtplx_stream_load((const device {dn_wt}*)dw_p);
                    const {dn_wt} wb = mtplx_stream_load((const device {dn_wt}*)(dw_p + {dn_wb}u));
                    const {dn_wt} wc = mtplx_stream_load((const device {dn_wt}*)(dw_p + 2u * {dn_wb}u));
                    const {dn_wt} wd = mtplx_stream_load((const device {dn_wt}*)(dw_p + 3u * {dn_wb}u));
                    rdn_qdot_quad_safe(dx_p + k, drem, wa, float(*ds_p), float(*db_p), da, wb, float(ds_p[{dn_gp}u]), float(db_p[{dn_gp}u]), db, wc, float(ds_p[2u * {dn_gp}u]), float(db_p[2u * {dn_gp}u]), dc, wd, float(ds_p[3u * {dn_gp}u]), float(db_p[3u * {dn_gp}u]), dd);
                }}"""

    if has_shared:
        if m == 1:
            sdn_fast = _uses_fast_qmv(si, h, sb)
            sdv = (16 if sdn_fast else 8) if sb == 4 else (8 if sdn_fast else 4)
            sdblk = sdv * 32
            sdwb = si * sb // 8
            sdgp = si // sg
            sdbpt = sdv * sb // 8
            sdsdiv = sg // sdv
            sdwt = "uint2" if sdn_fast else "uint"
            if sdn_fast:
                sd_loop = f"""
                for (uint k = 0u; k < {si}u; k += {sdblk}u) {{
                    const {sdwt} wa = mtplx_stream_load((const device {sdwt}*)sdw_p);
                    const {sdwt} wb = mtplx_stream_load((const device {sdwt}*)(sdw_p + {sdwb}u));
                    const {sdwt} wc = mtplx_stream_load((const device {sdwt}*)(sdw_p + 2u * {sdwb}u));
                    const {sdwt} wd = mtplx_stream_load((const device {sdwt}*)(sdw_p + 3u * {sdwb}u));
                    sdn_qdot_quad(sdx_p + k, wa, float(*sds_p), float(*sdb_p), sa, wb, float(sds_p[{sdgp}u]), float(sdb_p[{sdgp}u]), sbb, wc, float(sds_p[2u * {sdgp}u]), float(sdb_p[2u * {sdgp}u]), sc, wd, float(sds_p[3u * {sdgp}u]), float(sdb_p[3u * {sdgp}u]), sd);
                    sdw_p += {sdblk * sb // 8}u;
                    sds_p += {sdblk // sg}u;
                    sdb_p += {sdblk // sg}u;
                }}"""
            else:
                sd_loop = f"""
                int k = 0;
                for (; k < {si - sdblk}; k += {sdblk}) {{
                    const {sdwt} wa = mtplx_stream_load((const device {sdwt}*)sdw_p);
                    const {sdwt} wb = mtplx_stream_load((const device {sdwt}*)(sdw_p + {sdwb}u));
                    const {sdwt} wc = mtplx_stream_load((const device {sdwt}*)(sdw_p + 2u * {sdwb}u));
                    const {sdwt} wd = mtplx_stream_load((const device {sdwt}*)(sdw_p + 3u * {sdwb}u));
                    sdn_qdot_quad(sdx_p + k, wa, float(*sds_p), float(*sdb_p), sa, wb, float(sds_p[{sdgp}u]), float(sdb_p[{sdgp}u]), sbb, wc, float(sds_p[2u * {sdgp}u]), float(sdb_p[2u * {sdgp}u]), sc, wd, float(sds_p[3u * {sdgp}u]), float(sdb_p[3u * {sdgp}u]), sd);
                    sdw_p += {sdblk * sb // 8}u;
                    sds_p += {sdblk // sg}u;
                    sdb_p += {sdblk // sg}u;
                }}
                const int sdrem = clamp({si} - k - int(lane * {sdv}u), 0, {sdv});
                if (sdrem > 0) {{
                    const {sdwt} wa = mtplx_stream_load((const device {sdwt}*)sdw_p);
                    const {sdwt} wb = mtplx_stream_load((const device {sdwt}*)(sdw_p + {sdwb}u));
                    const {sdwt} wc = mtplx_stream_load((const device {sdwt}*)(sdw_p + 2u * {sdwb}u));
                    const {sdwt} wd = mtplx_stream_load((const device {sdwt}*)(sdw_p + 3u * {sdwb}u));
                    sdn_qdot_quad_safe(sdx_p + k, sdrem, wa, float(*sds_p), float(*sdb_p), sa, wb, float(sds_p[{sdgp}u]), float(sdb_p[{sdgp}u]), sbb, wc, float(sds_p[2u * {sdgp}u]), float(sdb_p[2u * {sdgp}u]), sc, wd, float(sds_p[3u * {sdgp}u]), float(sdb_p[3u * {sdgp}u]), sd);
                }}"""
            sh_down_code = f"""
            const device bfloat* sdx_p = shared_h + lane * {sdv}u;
            const device uchar* sdw_p = (const device uchar*)sdn_w + (size_t)col0 * {sdwb}u + lane * {sdbpt}u;
            const device bfloat* sds_p = sdn_s + (size_t)col0 * {sdgp}u + lane / {sdsdiv}u;
            const device bfloat* sdb_p = sdn_b + (size_t)col0 * {sdgp}u + lane / {sdsdiv}u;
            float sa = 0.0f, sbb = 0.0f, sc = 0.0f, sd = 0.0f;
            {sd_loop}
            bfloat sh_out[4];
            sh_out[0] = bfloat(simd_sum(sa));
            sh_out[1] = bfloat(simd_sum(sbb));
            sh_out[2] = bfloat(simd_sum(sc));
            sh_out[3] = bfloat(simd_sum(sd));"""
        else:
            dng = si // sg
            dsub = sg // 8
            dws = si * sb // 8
            sd_ld, sd_dot = _qmv_wide_load_and_dot(sb, "sd_wrow", "k0", "sd_sc", "sd_bi", "sd_xc", "sd_res")
            sh_down_code = f"""
            const uint sd_out_idx = lane / 8u;
            const uint sd_kl = lane % 8u;
            const uint sd_col = col0 + sd_out_idx;
            const device uchar* sd_wrow = (const device uchar*)sdn_w + (size_t)sd_col * {dws}u;
            const device bfloat* sd_srow = sdn_s + (size_t)sd_col * {dng}u;
            const device bfloat* sd_brow = sdn_b + (size_t)sd_col * {dng}u;
            const device bfloat* sd_x = shared_h + (size_t)row * {si}u;
            float sd_res = 0.0f;
            for (uint g = sd_kl; g < {dng}u; g += 8u) {{
                const float sd_sc = float(sd_srow[g]);
                const float sd_bi = float(sd_brow[g]);
                #pragma clang loop unroll(full)
                for (uint sub = 0u; sub < {dsub}u; ++sub) {{
                    const uint k0 = g * {sg}u + sub * 8u;
                    const device bfloat* sd_xc = sd_x + k0;
                    {sd_ld}
                    {sd_dot}
                }}
            }}
            sd_res += simd_shuffle_down(sd_res, 4);
            sd_res += simd_shuffle_down(sd_res, 2);
            sd_res += simd_shuffle_down(sd_res, 1);
            bfloat sh_out[4];
            sh_out[0] = bfloat(simd_shuffle(sd_res, 0u));
            sh_out[1] = bfloat(simd_shuffle(sd_res, 8u));
            sh_out[2] = bfloat(simd_shuffle(sd_res, 16u));
            sh_out[3] = bfloat(simd_shuffle(sd_res, 24u));"""
        combine_expr = """
                    const bfloat gated_shared = bfloat(float(shared_factor[row]) * float(sh_out[out]));
                    const bfloat block_out = bfloat(float(routed_value) + float(gated_shared));"""
    else:
        sh_down_code = ""
        combine_expr = """
                    const bfloat block_out = routed_value;"""

    if has_residual:
        out_store = f"""
                    #pragma clang loop unroll(full)
                    for (uint stream = 0u; stream < {hc}u; ++stream) {{
                        const size_t h_idx = ((size_t)row * {hc}u + stream) * P_HIDDEN + (col0 + out);
                        const bfloat prod = bfloat(float(block_out) * float(inject[row * {hc}u + stream]));
                        output[h_idx] = bfloat(float(hyper[h_idx]) + float(prod));
                    }}"""
    else:
        out_store = """
                    output[(size_t)row * P_HIDDEN + (col0 + out)] = block_out;"""

    sync_ptr_expr = (
        "reinterpret_cast<device uchar*>(sync_buf)"
        if standalone_sync_mutable
        else "reinterpret_cast<device uchar*>(const_cast<device uint*>(sync_buf))"
    )

    shared_ws_decls = (
        f"""device bfloat* shared_logits = reinterpret_cast<device bfloat*>(ws_raw + {layout.shared_logits_off}u);
    device bfloat* shared_factor = reinterpret_cast<device bfloat*>(ws_raw + {layout.shared_factor_off}u);
    device bfloat* shared_h = reinterpret_cast<device bfloat*>(ws_raw + {layout.shared_h_off}u);"""
        if has_shared
        else ""
    )

    return f"""
    const uint worker = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    device uchar* sync_raw = {sync_ptr_expr};
    device BatchSync* sync = reinterpret_cast<device BatchSync*>(sync_raw);
    device CacheLineAtomic* hidden_ready = reinterpret_cast<device CacheLineAtomic*>(
        sync_raw + {layout.hidden_ready_byte_offset}u
    );

    device uchar* ws_raw = reinterpret_cast<device uchar*>(workspace);
    device bfloat* logits = reinterpret_cast<device bfloat*>(ws_raw + {layout.logits_off}u);
    {shared_ws_decls}
    device bfloat* route_scores = reinterpret_cast<device bfloat*>(ws_raw + {layout.route_scores_off}u);
    device bfloat* routed_h = reinterpret_cast<device bfloat*>(ws_raw + {layout.routed_h_off}u);
    device uint* expert_ids = reinterpret_cast<device uint*>(ws_raw + {layout.expert_ids_off}u);
    device uint* unique_experts = reinterpret_cast<device uint*>(ws_raw + {layout.unique_experts_off}u);
    device uint* pair_offsets = reinterpret_cast<device uint*>(ws_raw + {layout.pair_offsets_off}u);
    device uint* pair_indices = reinterpret_cast<device uint*>(ws_raw + {layout.pair_indices_off}u);
    device uint* pair_to_group = reinterpret_cast<device uint*>(ws_raw + {layout.pair_to_group_off}u);
    device uint* num_unique_ptr = reinterpret_cast<device uint*>(ws_raw + {layout.num_unique_off}u);

    {sh_up_decl}
    threadgroup uint tg_shared_scalar;

    // ------------------------------------------------------------------
    // Phase 1: Router GEMV overlapped with early shared gate+up+SwiGLU
    // ------------------------------------------------------------------
    if (worker < {rt_workers}u) {{
        {router_phase}
    }}
    {shared_p1}
    mtplx_grid_barrier(&sync->router_done.value, P_WORKERS, tid);

    // ------------------------------------------------------------------
    // Phase 2: Worker 0 softmax + stable top-K + CSR, overlapped with
    //          remaining shared expert gate+up+SwiGLU tiles
    // ------------------------------------------------------------------
    {{
        threadgroup float local_max[32];
        threadgroup float local_norm[32];
        threadgroup uint row_partial[{row_warps}];
        threadgroup uint winners[P_TOP_K];
        threadgroup bfloat kept[P_TOP_K];
        threadgroup short exp_to_grp[P_EXPERTS];
        threadgroup uint grp_cnt[P_PAIRS];
        threadgroup uint grp_cursor[P_PAIRS];

        if (worker == 0u) {{
            const bool rt_active = tid < {row_threads}u;
            for (uint r = 0u; r < P_ROWS; ++r) {{
                float ld[4] = {{-INFINITY, -INFINITY, -INFINITY, -INFINITY}};
                if (rt_active) {{
                    const device bfloat* in = logits + (size_t)r * P_EXPERTS + tid * 4u;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 4; ++i) ld[i] = float(in[i]);
                }}
                if (sg == 0u) {{
                    local_max[lane] = -metal::numeric_limits<float>::infinity();
                    local_norm[lane] = 0.0f;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg < {row_warps}u) {{
                    float mv = rt_active ? -metal::numeric_limits<float>::max() : -INFINITY;
                    if (rt_active) {{
                        #pragma clang loop unroll(full)
                        for (int i = 0; i < 4; ++i) mv = (mv < ld[i]) ? ld[i] : mv;
                    }}
                    mv = simd_max(mv);
                    if (lane == 0u) local_max[sg] = mv;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {{
                    const float mv = simd_max(local_max[lane]);
                    if (lane == 0u) local_max[0] = mv;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg < {row_warps}u) {{
                    const float mv = local_max[0];
                    float norm = 0.0f;
                    if (rt_active) {{
                        #pragma clang loop unroll(full)
                        for (int i = 0; i < 4; ++i) {{
                            const float ev = fast::exp(ld[i] - mv);
                            ld[i] = ev;
                            norm += ev;
                        }}
                    }}
                    norm = simd_sum(norm);
                    if (lane == 0u) local_norm[sg] = norm;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {{
                    const float norm = simd_sum(local_norm[lane]);
                    if (lane == 0u) local_norm[0] = norm;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint candidates[4] = {{0u, 0u, 0u, 0u}};
                if (rt_active) {{
                    const float inv_norm = 1.0f / local_norm[0];
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {{
                        const bfloat g = bfloat(ld[i] * inv_norm);
                        candidates[i] = mtplx_route_sort_key(g, tid * 4u + i);
                    }}
                }}
                for (uint s = 0u; s < P_TOP_K; ++s) {{
                    if (sg < {row_warps}u) {{
                        uint best = max(max(candidates[0], candidates[1]), max(candidates[2], candidates[3]));
                        best = simd_max(best);
                        if (lane == 0u) row_partial[sg] = best;
                    }}
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint winner = row_partial[0];
                    for (uint w = 1u; w < {row_warps}u; ++w) winner = max(winner, row_partial[w]);
                    if (tid == 0u) {{
                        const uint slot = P_TOP_K - 1u - s;
                        winners[slot] = winner & 0xffffu;
                        kept[slot] = mtplx_decode_sort_key(winner);
                    }}
                    if (rt_active) {{
                        #pragma clang loop unroll(full)
                        for (int i = 0; i < 4; ++i) {{
                            if (candidates[i] == winner) candidates[i] = 0u;
                        }}
                    }}
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }}
                if (tid == 0u) {{
                    {renorm_code}
                    {sf_write}
                }}
            }}

            for (uint ei = tid; ei < P_EXPERTS; ei += {PERSISTENT_THREADS}u) {{
                exp_to_grp[ei] = short(-1);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {{
                uint u = 0u;
                for (uint p = 0u; p < P_PAIRS; ++p) {{
                    const uint eid = expert_ids[p];
                    short g = exp_to_grp[eid];
                    if (g < 0) {{
                        g = short(u);
                        exp_to_grp[eid] = g;
                        unique_experts[u] = eid;
                        grp_cnt[u] = 0u;
                        ++u;
                    }}
                    grp_cnt[uint(g)] += 1u;
                    pair_to_group[p] = uint(g);
                }}
                uint acc = 0u;
                for (uint g = 0u; g < u; ++g) {{
                    pair_offsets[g] = acc;
                    grp_cursor[g] = acc;
                    acc += grp_cnt[g];
                }}
                pair_offsets[u] = P_PAIRS;
                num_unique_ptr[0] = u;
                for (uint p = 0u; p < P_PAIRS; ++p) {{
                    const uint g = pair_to_group[p];
                    pair_indices[grp_cursor[g]++] = p;
                }}
            }}
        }}
        {shared_p2}
    }}
    mtplx_grid_barrier(&sync->route_tail_done.value, P_WORKERS, tid);

    // ------------------------------------------------------------------
    // Phase 3: Static-then-atomic single-pass unique-expert gate+up+SwiGLU
    //          (shares xv/xsum across gate0, gate1, up0, up1; zero up_tg!)
    // ------------------------------------------------------------------
    const uint num_unique = num_unique_ptr[0];
    const uint total_gu_tiles = num_unique * {gu_col_tiles}u;
    const uint gu_step = (total_gu_tiles >= 32u * P_WORKERS) ? 4u : 1u;
    uint gu_begin = worker * gu_step;
    while (gu_begin < total_gu_tiles) {{
        const uint gu_end = min(gu_begin + gu_step, total_gu_tiles);
        for (uint tile = gu_begin; tile < gu_end; ++tile) {{
            const uint group_idx = tile / {gu_col_tiles}u;
            const uint col_tile = tile - group_idx * {gu_col_tiles}u;
            const uint start = pair_offsets[group_idx];
            const uint end = pair_offsets[group_idx + 1u];
            const uint col0 = col_tile * 8u + sg * 2u;
            const uint expert = unique_experts[group_idx];

            const size_t exp_w = (size_t)expert * P_FUSED_OUT * {gu_wb}u;
            const size_t exp_m = (size_t)expert * P_FUSED_OUT * {gu_gp}u;
            const device uchar* gw_row0 = (const device uchar*)routed_gu_w + exp_w + (size_t)col0 * {gu_wb}u + lane * {gu_bpt}u;
            const device uchar* uw_row0 = (const device uchar*)routed_gu_w + exp_w + (size_t)(P_INTER + col0) * {gu_wb}u + lane * {gu_bpt}u;
            const device bfloat* gs_row0 = routed_gu_s + exp_m + (size_t)col0 * {gu_gp}u + lane / {gu_sdiv}u;
            const device bfloat* gb_row0 = routed_gu_b + exp_m + (size_t)col0 * {gu_gp}u + lane / {gu_sdiv}u;
            const device bfloat* us_row0 = routed_gu_s + exp_m + (size_t)(P_INTER + col0) * {gu_gp}u + lane / {gu_sdiv}u;
            const device bfloat* ub_row0 = routed_gu_b + exp_m + (size_t)(P_INTER + col0) * {gu_gp}u + lane / {gu_sdiv}u;

            for (uint base = start; base < end; base += {chunk}u) {{
                const uint cnt = min({chunk}u, end - base);
                (void)cnt;
                {p_loads}
                {x_ptrs}
                const device uchar* gw_p = gw_row0;
                const device uchar* uw_p = uw_row0;
                const device bfloat* gs_p = gs_row0;
                const device bfloat* gb_p = gb_row0;
                const device bfloat* us_p = us_row0;
                const device bfloat* ub_p = ub_row0;
                {acc_decls}
                {gu_loop}
                {gu_stores}
            }}
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (tid == 0u) {{
                mtplx_fence_release();
                mtplx_atomic_add(&hidden_ready[group_idx].value, 1u);
            }}
        }}
        if (tid == 0u) {{
            const uint base_dyn = P_WORKERS * gu_step;
            tg_shared_scalar = (base_dyn < total_gu_tiles)
                ? (base_dyn + mtplx_atomic_add(&sync->gate_up_queue.value, gu_step))
                : total_gu_tiles;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gu_begin = tg_shared_scalar;
    }}

    // ------------------------------------------------------------------
    // Phase 4: Barrier-free per-simdgroup static-then-atomic down + combine
    //          (fine-grained per-group hidden_ready wait; zero output atomics)
    // ------------------------------------------------------------------
    const uint total_dn_tiles = P_ROWS * {dn_col_tiles}u;
    const uint total_sgs = P_WORKERS * {PERSISTENT_SIMDGROUPS}u;
    const uint dn_step = (total_dn_tiles >= 8u * total_sgs) ? 4u : 1u;
    const uint shift_w = (worker + P_WORKERS - (total_gu_tiles % P_WORKERS)) % P_WORKERS;
    uint dn_begin = (shift_w * {PERSISTENT_SIMDGROUPS}u + sg) * dn_step;
    ulong seen_grp_lo = 0ul;
    ulong seen_grp_hi = 0ul;

    while (dn_begin < total_dn_tiles) {{
        const uint dn_end = min(dn_begin + dn_step, total_dn_tiles);
        for (uint dt = dn_begin; dt < dn_end; ++dt) {{
            const uint row = dt / {dn_col_tiles}u;
            const uint col0 = (dt - row * {dn_col_tiles}u) * 4u;

            bfloat dots[P_TOP_K][4];
            for (uint slot = 0u; slot < P_TOP_K; ++slot) {{
                const uint pair = row * P_TOP_K + slot;
                const uint grp = pair_to_group[pair];
                mtplx_simd_wait_group(hidden_ready, grp, {gu_col_tiles}u, lane, seen_grp_lo, seen_grp_hi);

                const uint expert = expert_ids[pair];
                const device bfloat* dx_p = routed_h + (size_t)pair * P_INTER + lane * {dn_vpt}u;
                const size_t row_base = (size_t)expert * P_HIDDEN + col0;
                const device uchar* dw_p = (const device uchar*)routed_dn_w + row_base * {dn_wb}u + lane * {dn_bpt}u;
                const device bfloat* ds_p = routed_dn_s + row_base * {dn_gp}u + lane / {dn_sdiv}u;
                const device bfloat* db_p = routed_dn_b + row_base * {dn_gp}u + lane / {dn_sdiv}u;
                float da = 0.0f, db = 0.0f, dc = 0.0f, dd = 0.0f;
                {dn_loop}
                da = simd_sum(da); db = simd_sum(db); dc = simd_sum(dc); dd = simd_sum(dd);
                if (lane == 0u) {{
                    dots[slot][0] = bfloat(da);
                    dots[slot][1] = bfloat(db);
                    dots[slot][2] = bfloat(dc);
                    dots[slot][3] = bfloat(dd);
                }}
            }}

            {sh_down_code}

            if (lane == 0u) {{
                #pragma clang loop unroll(full)
                for (uint out = 0u; out < 4u; ++out) {{
                    bfloat routed_value = bfloat(0.0f);
                    for (uint first = 0u; first < min(P_TOP_K, 8u); ++first) {{
                        bfloat part = bfloat(0.0f);
                        for (uint slot = first; slot < P_TOP_K; slot += 8u) {{
                            const bfloat prod = bfloat(
                                float(dots[slot][out]) * float(route_scores[row * P_TOP_K + slot])
                            );
                            part = bfloat(float(prod) + float(part));
                        }}
                        routed_value = (first == 0u) ? part : bfloat(float(part) + float(routed_value));
                    }}
                    {combine_expr}
                    {out_store}
                }}
            }}
        }}
        uint next_dn = total_dn_tiles;
        if (lane == 0u) {{
            const uint base_dyn = total_sgs * dn_step;
            if (base_dyn < total_dn_tiles) {{
                next_dn = base_dyn + mtplx_atomic_add(&sync->down_queue.value, dn_step);
            }}
        }}
        dn_begin = simd_broadcast_first(next_dn);
    }}

    // ------------------------------------------------------------------
    // Self-resetting epilogue (zero tail-spin, zero separate memset!)
    // ------------------------------------------------------------------
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {{
        mtplx_fence_release();
        const uint prev = mtplx_atomic_add(&sync->down_done.value, 1u);
        tg_shared_scalar = (prev + 1u == P_WORKERS) ? 1u : 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_shared_scalar != 0u) {{
        mtplx_fence_acquire();
        for (uint g = tid; g < num_unique; g += {PERSISTENT_THREADS}u) {{
            mtplx_atomic_store(&hidden_ready[g].value, 0u);
        }}
        if (tid == 0u) {{
            mtplx_atomic_store(&sync->gate_up_queue.value, 0u);
            mtplx_atomic_store(&sync->down_queue.value, 0u);
            mtplx_atomic_store(&sync->down_done.value, 0u);
        }}
        mtplx_fence_release();
    }}
"""


def _kernel_buffer_names(*, has_shared: bool, has_residual: bool) -> tuple[list[str], list[str]]:
    inputs = [
        "value",
        "router_w",
        "router_s",
        "router_b",
        "routed_gu_w",
        "routed_gu_s",
        "routed_gu_b",
        "routed_dn_w",
        "routed_dn_s",
        "routed_dn_b",
        "silu_table",
        "sync_buf",
    ]
    if has_shared:
        inputs.extend(
            [
                "sgate_w",
                "sgate_s",
                "sgate_b",
                "sgu_w",
                "sgu_s",
                "sgu_b",
                "sdn_w",
                "sdn_s",
                "sdn_b",
                "gate_table",
            ]
        )
    if has_residual:
        inputs.extend(["hyper", "inject"])
    return inputs, ["output", "workspace"]


def persistent_moe_standalone_metal(
    *,
    rows: int = 4,
    hidden: int = 2048,
    inter: int = 512,
    num_experts: int = 256,
    top_k: int = 8,
    workers: int = 160,
    norm_topk: bool = True,
    routed_bits: int = 4,
    routed_group: int = 64,
    routed_down_bits: Optional[int] = None,
    routed_down_group: Optional[int] = None,
    router_bits: int = 8,
    router_group: int = 64,
    has_shared: bool = True,
    shared_inter: int = 512,
    shared_bits: int = 4,
    shared_group: int = 64,
    shared_gate_bits: int = 4,
    shared_gate_group: int = 64,
    hc_count: int = 4,
    has_residual: bool = True,
    dtype: Any = mx.bfloat16,
    stream_hint: bool | None = True,
    standalone_sync_mutable: bool = False,
) -> str:
    """Return a complete compilable ``.metal`` translation unit for offline verification."""

    dtype = check_stream_dtype(dtype, "moe_persistent_m27")
    hdr = build_persistent_moe_header(
        rows=rows,
        hidden=hidden,
        inter=inter,
        num_experts=num_experts,
        top_k=top_k,
        workers=workers,
        routed_bits=routed_bits,
        routed_group=routed_group,
        routed_down_bits=routed_down_bits,
        routed_down_group=routed_down_group,
        router_bits=router_bits,
        router_group=router_group,
        has_shared=has_shared,
        shared_inter=shared_inter,
        shared_bits=shared_bits,
        shared_group=shared_group,
        shared_gate_bits=shared_gate_bits,
        shared_gate_group=shared_gate_group,
        stream_hint=stream_hint,
    )
    body = build_persistent_moe_source(
        rows=rows,
        hidden=hidden,
        inter=inter,
        num_experts=num_experts,
        top_k=top_k,
        workers=workers,
        norm_topk=norm_topk,
        routed_bits=routed_bits,
        routed_group=routed_group,
        routed_down_bits=routed_down_bits,
        routed_down_group=routed_down_group,
        router_bits=router_bits,
        router_group=router_group,
        has_shared=has_shared,
        shared_inter=shared_inter,
        shared_bits=shared_bits,
        shared_group=shared_group,
        shared_gate_bits=shared_gate_bits,
        shared_gate_group=shared_gate_group,
        hc_count=hc_count,
        has_residual=has_residual,
        standalone_sync_mutable=standalone_sync_mutable,
    )
    u32_names = {"router_w", "routed_gu_w", "routed_dn_w", "sgate_w", "sgu_w", "sdn_w", "sync_buf"}
    in_names, out_names = _kernel_buffer_names(has_shared=has_shared, has_residual=has_residual)
    params: list[str] = []
    slot = 0
    for name in in_names:
        if name == "sync_buf" and standalone_sync_mutable:
            params.append(f"    device uint* {name} [[buffer({slot})]]")
        elif name in u32_names:
            params.append(f"    const device uint* {name} [[buffer({slot})]]")
        else:
            params.append(f"    const device bfloat* {name} [[buffer({slot})]]")
        slot += 1
    params.append(f"    device bfloat* {out_names[0]} [[buffer({slot})]]")
    params.append(f"    device uint* {out_names[1]} [[buffer({slot + 1})]]")
    params.extend(
        [
            "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
            "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
            "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
            "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
        ]
    )
    sig = ",\n".join(params)
    full = (
        f"{hdr}\n"
        f"[[kernel, max_total_threads_per_threadgroup({PERSISTENT_THREADS})]]\n"
        f"void {KERNEL_NAME_PREFIX}m{int(rows)}_h{int(hidden)}_i{int(inter)}_e{int(num_experts)}(\n"
        f"{sig}\n"
        f") {{\n"
        f"{body}\n"
        f"}}\n"
    )
    return specialize(full, dtype)


@lru_cache(maxsize=64)
def _persistent_moe_kernel(
    rows: int,
    hidden: int,
    inter: int,
    num_experts: int,
    top_k: int,
    workers: int,
    norm_topk: bool,
    routed_bits: int,
    routed_group: int,
    router_bits: int,
    router_group: int,
    has_shared: bool,
    shared_inter: int,
    shared_bits: int,
    shared_group: int,
    shared_gate_bits: int,
    shared_gate_group: int,
    hc_count: int,
    has_residual: bool,
    stream_hint: bool,
    dtype: Any,
    routed_down_bits: Optional[int] = None,
    routed_down_group: Optional[int] = None,
):
    dtype = check_stream_dtype(dtype, "moe_persistent_m27")
    rb, rg = int(routed_bits), int(routed_group)
    rdb = rb if routed_down_bits is None else int(routed_down_bits)
    rdg = rg if routed_down_group is None else int(routed_down_group)
    hdr = build_persistent_moe_header(
        rows=rows,
        hidden=hidden,
        inter=inter,
        num_experts=num_experts,
        top_k=top_k,
        workers=workers,
        routed_bits=rb,
        routed_group=rg,
        routed_down_bits=rdb,
        routed_down_group=rdg,
        router_bits=router_bits,
        router_group=router_group,
        has_shared=has_shared,
        shared_inter=shared_inter,
        shared_bits=shared_bits,
        shared_group=shared_group,
        shared_gate_bits=shared_gate_bits,
        shared_gate_group=shared_gate_group,
        stream_hint=stream_hint,
    )
    body = build_persistent_moe_source(
        rows=rows,
        hidden=hidden,
        inter=inter,
        num_experts=num_experts,
        top_k=top_k,
        workers=workers,
        norm_topk=norm_topk,
        routed_bits=rb,
        routed_group=rg,
        routed_down_bits=rdb,
        routed_down_group=rdg,
        router_bits=router_bits,
        router_group=router_group,
        has_shared=has_shared,
        shared_inter=shared_inter,
        shared_bits=shared_bits,
        shared_group=shared_group,
        shared_gate_bits=shared_gate_bits,
        shared_gate_group=shared_gate_group,
        hc_count=hc_count,
        has_residual=has_residual,
        standalone_sync_mutable=False,
    )
    in_names, out_names = _kernel_buffer_names(has_shared=has_shared, has_residual=has_residual)
    sh_tag = (
        f"_si{shared_inter}_sb{shared_bits}g{shared_group}_sg{shared_gate_bits}g{shared_gate_group}"
        if has_shared
        else "_nosh"
    )
    res_tag = f"_res{hc_count}" if has_residual else "_blk"
    st_tag = "" if stream_hint else "_nostream"
    rdn_tag = "" if (rdb, rdg) == (rb, rg) else f"_rd{rdb}g{rdg}"
    name = (
        f"{KERNEL_NAME_PREFIX}m{rows}_h{hidden}_i{inter}_e{num_experts}_k{top_k}"
        f"_n{int(norm_topk)}_rb{rb}g{rg}{rdn_tag}_rt{router_bits}g{router_group}"
        f"{sh_tag}{res_tag}_w{workers}{st_tag}{kernel_suffix(dtype)}"
    )
    return mx.fast.metal_kernel(
        name=name,
        input_names=in_names,
        output_names=out_names,
        header=specialize(hdr, dtype),
        source=specialize(body, dtype),
        ensure_row_contiguous=True,
    )


def forward_tensors(
    flat_x: mx.array,
    router_pack: tuple[mx.array, mx.array, mx.array],
    routed_gu_pack: tuple[mx.array, mx.array, mx.array],
    routed_dn_pack: tuple[mx.array, mx.array, mx.array],
    silu_tbl: mx.array,
    *,
    num_experts: int,
    top_k: int,
    inter: int,
    norm_topk: bool = True,
    routed_bits: int = 4,
    routed_group: int = 64,
    routed_down_bits: Optional[int] = None,
    routed_down_group: Optional[int] = None,
    router_bits: int = 8,
    router_group: int = 64,
    sgate_pack: Optional[tuple[mx.array, mx.array, mx.array]] = None,
    sgu_pack: Optional[tuple[mx.array, mx.array, mx.array]] = None,
    sdn_pack: Optional[tuple[mx.array, mx.array, mx.array]] = None,
    gate_tbl: Optional[mx.array] = None,
    shared_inter: int = 0,
    shared_bits: int = 4,
    shared_group: int = 64,
    shared_gate_bits: int = 4,
    shared_gate_group: int = 64,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
    workers: Optional[int] = None,
    recommended_tgs: Optional[int] = None,
    pipeline_forward_progress: bool = False,
    manual_spike: bool = False,
    stream_hint: Optional[bool] = None,
) -> mx.array:
    """Execute the single-dispatch persistent MoE kernel on unpacked tensor tuples.

    Refuses to launch unless either:
    - ``pipeline_forward_progress=True`` with a positive queried ``recommended_tgs``
      and ``1 <= workers <= recommended_tgs``; or
    - ``MTPLX_MOE_PERSISTENT_M27_EMULATED=1`` and ``manual_spike=True`` with
      ``1 <= workers <= min(gpu_core_count(), recommended_tgs)``.
    """

    rows, hidden = int(flat_x.shape[0]), int(flat_x.shape[1])
    dtype = check_stream_dtype(flat_x.dtype, "moe_persistent_m27")
    has_shared = (
        sgate_pack is not None
        and sgu_pack is not None
        and sdn_pack is not None
        and gate_tbl is not None
    )
    si = int(shared_inter) if has_shared else 0
    has_residual = hyper is not None and inject is not None
    hc = int(inject.shape[-1]) if has_residual else 1

    rec = None if recommended_tgs is None else int(recommended_tgs)
    if rec is not None and rec <= 0:
        raise RuntimeError(f"recommended_tgs must be positive, got {rec}")
    if pipeline_forward_progress and rec is not None:
        w_cnt = (
            persistent_worker_count(recommended_tgs=rec)
            if workers is None
            else int(workers)
        )
        if not (1 <= w_cnt <= rec):
            raise RuntimeError(
                f"persistent MoE workers={w_cnt} exceeds pipeline residency limit "
                f"recommended_tgs={rec}; refusing launch to avoid GPU deadlock"
            )
    elif persistent_moe_emulated_enabled() and manual_spike:
        core_cap = max(1, gpu_core_count())
        cap_limit = min(core_cap, rec) if rec is not None else core_cap
        w_cnt = (
            persistent_worker_count(cores=core_cap, recommended_tgs=rec, emulated=True)
            if workers is None
            else int(workers)
        )
        if not (1 <= w_cnt <= cap_limit):
            raise RuntimeError(
                f"emulated persistent MoE workers={w_cnt} exceeds conservative cap={cap_limit} "
                f"(gpu_cores={core_cap}, recommended_tgs={rec}); refusing launch to avoid GPU deadlock"
            )
    else:
        raise RuntimeError(
            "refusing to launch persistent MoE kernel without verified pipeline forward progress "
            "and positive recommended_tgs (or MTPLX_MOE_PERSISTENT_M27_EMULATED=1 with "
            "manual_spike=True); fall back to split moe_grouped_verify"
        )

    use_stream = stream_weight_hint_enabled() if stream_hint is None else bool(stream_hint)
    layout = persistent_sync_layout(rows, top_k, num_experts, inter, si, has_shared=has_shared)
    sync_buf = _alloc_sync_buffer(layout.sync_total_u32)

    rb_i, rg_i = int(routed_bits), int(routed_group)
    rdb_i = rb_i if routed_down_bits is None else int(routed_down_bits)
    rdg_i = rg_i if routed_down_group is None else int(routed_down_group)
    kernel = _persistent_moe_kernel(
        rows,
        hidden,
        int(inter),
        int(num_experts),
        int(top_k),
        w_cnt,
        bool(norm_topk),
        rb_i,
        rg_i,
        int(router_bits),
        int(router_group),
        has_shared,
        si,
        int(shared_bits),
        int(shared_group),
        int(shared_gate_bits),
        int(shared_gate_group),
        hc,
        has_residual,
        use_stream,
        dtype,
        None if rdb_i == rb_i else rdb_i,
        None if rdg_i == rg_i else rdg_i,
    )
    inputs: list[mx.array] = [
        flat_x,
        *router_pack,
        *routed_gu_pack,
        *routed_dn_pack,
        silu_tbl,
        sync_buf,
    ]
    if has_shared:
        assert sgate_pack is not None and sgu_pack is not None and sdn_pack is not None and gate_tbl is not None
        inputs.extend([*sgate_pack, *sgu_pack, *sdn_pack, gate_tbl])
    if has_residual:
        assert hyper is not None and inject is not None
        inputs.extend([hyper, inject])
        out_shape = (rows, hc * hidden)
    else:
        out_shape = (rows, hidden)

    output, _workspace = kernel(
        inputs=inputs,
        grid=(w_cnt * PERSISTENT_THREADS, 1, 1),
        threadgroup=(PERSISTENT_THREADS, 1, 1),
        output_shapes=[out_shape, (layout.workspace_total_u32,)],
        output_dtypes=[dtype, mx.uint32],
    )
    return output.reshape(*hyper.shape) if has_residual else output


__all__ = [
    "BATCH_SYNC_COUNTERS",
    "CACHE_LINE_BYTES",
    "KERNEL_NAME_PREFIX",
    "MTL_FORWARD_PROGRESS_USAGE_SIMDGROUP_PARALLEL",
    "PERSISTENT_EMULATED_ENV",
    "PERSISTENT_ENV",
    "PERSISTENT_SIMDGROUPS",
    "PERSISTENT_THREADS",
    "SINGLE_PASS_GU_ENV",
    "STREAM_HINT_ENV",
    "PersistentSyncLayout",
    "agx3_or_newer",
    "agx3_or_newer_for_architecture",
    "apple11_or_newer_for_architecture",
    "build_persistent_moe_header",
    "build_persistent_moe_source",
    "decline_counters",
    "forward_progress_simdgroup_parallel_available",
    "forward_tensors",
    "gpu_core_count",
    "occupancy_persistent_available",
    "persistent_descriptor_selectors_available",
    "persistent_moe_available",
    "persistent_moe_emulated_enabled",
    "persistent_moe_enabled",
    "persistent_moe_standalone_metal",
    "persistent_moe_supported",
    "persistent_sync_layout",
    "persistent_worker_count",
    "pipeline_forward_progress_verified",
    "query_recommended_persistent_threadgroups",
    "reset_decline_counters",
    "single_pass_gu_enabled",
    "stream_load_metal_header",
    "stream_weight_hint_enabled",
]
