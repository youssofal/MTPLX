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
    """Return whether AGX3 non-polluting streaming weight loads are enabled.

    - ``MTPLX_MOE_STREAM_HINT=0`` disables hints (kill switch for Stage 3A A/B).
    - ``MTPLX_MOE_STREAM_HINT=1`` forces hints on.
    - Unset defaults to ``True`` on M3+ (Apple9+) and ``False`` on M1/M2.
    """

    raw = os.environ.get(STREAM_HINT_ENV)
    if raw is not None and raw.strip() != "":
        return env_bool(STREAM_HINT_ENV, default=False)
    return agx3_or_newer()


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


# ---------------------------------------------------------------------------
# Wait-free continuation-scheduled persistent LUT4 NAX MoE (OPT-C1-MOE-1D)
# ---------------------------------------------------------------------------

#: Control switch for wait-free persistent LUT4 NAX MoE (active S-Mode only on Apple10+ >=65c; explicit 1 overrides <=64c).
PERSISTENT_LUT4_ENV = "MTPLX_MOE_PERSISTENT_LUT4"
#: Debug/test override forcing the macOS 26 / Metal 4.0 atomic+fence sync variant on macOS 27+.
PERSISTENT_LUT4_FORCE_M26_SYNC_ENV = "MTPLX_MOE_PERSISTENT_LUT4_FORCE_M26_SYNC"
#: Kernel name prefix for wait-free persistent LUT4 NAX MoE.
PERSISTENT_LUT4_KERNEL_PREFIX = "mtplx_moe_persistent_lut4_"

#: Minimum GPU core count for default-on persistent LUT4 MoE (Law 2c: wins on 80c dual-die, regresses on 40c).
PERSISTENT_LUT4_MIN_GPU_CORES = 65
PERSISTENT_LUT4_MIN_ROWS = 2
PERSISTENT_LUT4_MAX_ROWS = 16
PERSISTENT_LUT4_MIN_TOP_K = 1
PERSISTENT_LUT4_MAX_TOP_K = 16
PERSISTENT_LUT4_MAX_PAIRS = 256
PERSISTENT_LUT4_MAX_EXPERTS = 512
PERSISTENT_LUT4_THREADS = 128       # 4 simdgroups x 32 lanes (<= 704 Apple7/M1 cap)
PERSISTENT_LUT4_SIMDGROUPS = 4
PERSISTENT_LUT4_RT_BN = 16          # router rows per tile
PERSISTENT_LUT4_GU_BN = 32          # routed/shared gate+up cols per tile (2x16 gate + 2x16 up)
PERSISTENT_LUT4_DN_BN = 64          # routed/shared down cols per tile (4x16 independent SGs)
PERSISTENT_LUT4_PAIR_LUT_BYTES = 256 * 4  # 256 x half2 = 1,024 B pair LUT
PERSISTENT_LUT4_SCHED_BYTES = 16    # uint32_t tg_sched[4]
PERSISTENT_LUT4_UNION_M4_BYTES = 4 * (2 * 16 * 32 * 2)  # 8,192 B (union w/ CsrScratch & park)
PERSISTENT_LUT4_CSR_BYTES = 5008    # sizeof(CsrScratch): exact Metal static_assert
PERSISTENT_LUT4_MAX_TG_BYTES = 18 * 1024  # 18,432 B occupancy cap (<= 32,768 B Apple limit)
PERSISTENT_LUT4_DEFAULT_MAX_IDLE_SPINS = 4096
PERSISTENT_LUT4_ALIGN_BYTES = 128   # 128 B cache-line section isolation
PERSISTENT_LUT4_SUPPORTED_MODES = ("lut4_lm", "affine")
PERSISTENT_LUT4_SYNC_HEADER_SLOTS = 12  # 12 x 64 B cache-line isolated atomic slots
PERSISTENT_LUT4_MASK_WORDS = 8      # 8 x 32 = 256 expert ready bits (one 64 B slot each)
_LUT4_FALSY = frozenset({"0", "off", "false", "no", "disabled"})
_LUT4_TRUTHY = frozenset({"1", "on", "true", "yes", "enabled"})
_LUT4_EXACTNESS_CLASS = "C"

_LUT4_DECLINE_COUNTERS: dict[str, int] = {}
_LUT4_WARNED_DECLINES: set[str] = set()


def lut4_decline_counters() -> dict[str, int]:
    """Return explicit wait-free persistent LUT4 MoE gate decline counters."""

    return dict(_LUT4_DECLINE_COUNTERS)


def reset_lut4_decline_counters() -> None:
    """Reset wait-free persistent LUT4 MoE gate decline counters."""

    _LUT4_DECLINE_COUNTERS.clear()
    _LUT4_WARNED_DECLINES.clear()


def _record_lut4_decline(reason: str, detail: str) -> None:
    _LUT4_DECLINE_COUNTERS[reason] = _LUT4_DECLINE_COUNTERS.get(reason, 0) + 1
    if reason not in _LUT4_WARNED_DECLINES:
        _LUT4_WARNED_DECLINES.add(reason)
        _LOG.warning(
            "[mtplx] moe_persistent_lut4 declined (%s): %s; falling back to staged/grouped MoE",
            reason,
            detail,
        )


def _lut4_metal_type(dtype: Any) -> str:
    if dtype == mx.bfloat16:
        return "bfloat"
    if dtype == mx.float16:
        return "half"
    raise ValueError(f"moe_persistent_lut4: unsupported dtype {dtype!r}")


def _lut4_dtype_tag(dtype: Any) -> str:
    if dtype == mx.bfloat16:
        return "bf16"
    if dtype == mx.float16:
        return "fp16"
    raise ValueError(f"moe_persistent_lut4: unsupported dtype {dtype!r}")


def persistent_lut4_tg_memory_bytes(*, metal4: bool = True, has_lut4: bool = True) -> int:
    """Return exact static threadgroup SRAM footprint in bytes (matches Metal static_assert)."""

    union_bytes = PERSISTENT_LUT4_UNION_M4_BYTES if metal4 else PERSISTENT_LUT4_CSR_BYTES
    lut_bytes = PERSISTENT_LUT4_PAIR_LUT_BYTES if has_lut4 else 0
    return union_bytes + lut_bytes + PERSISTENT_LUT4_SCHED_BYTES


def persistent_lut4_worker_count(cores: int | None = None) -> int:
    """Return wait-free worker threadgroup count (4 * GPU cores, clamped to [4, 256]).

    Because the continuation scheduler never busy-spins indefinitely on any
    unstarted threadgroup, any worker count >= 1 is deadlock-free regardless
    of physical residency.
    """

    c = max(1, gpu_core_count() if cores is None else int(cores))
    return max(4, min(256, 4 * c))


def _lut4_smode_active() -> bool:
    try:
        from mtplx.kernels.nax_verify_qmm import smode_nax_verify_active

        if smode_nax_verify_active():
            return True
    except Exception:
        pass
    return False


def persistent_lut4_force_m26_sync() -> bool:
    """True when ``MTPLX_MOE_PERSISTENT_LUT4_FORCE_M26_SYNC`` forces the Metal 4.0 sync variant."""

    raw = os.environ.get(PERSISTENT_LUT4_FORCE_M26_SYNC_ENV, "").strip().lower()
    return raw in _LUT4_TRUTHY


def persistent_lut4_enabled(
    *,
    smode: bool = False,
    nax_ok: bool | None = None,
    metal_ok: bool | None = None,
    gpu_cores: int | None = None,
) -> bool:
    """True when Class C persistent LUT4 NAX MoE may run (active S-Mode only).

    Default-on strictly on ``gpu_core_count() >= 65`` (dual-die Ultra class),
    where 40L ``lut4_lm`` cuts verify time cleanly; default-off on ``<= 64``
    cores where single-die register pressure regresses vs staged NAX (Law 2c).
    Explicit ``MTPLX_MOE_PERSISTENT_LUT4=1`` enables testing on ``<= 64`` cores;
    ``MTPLX_MOE_PERSISTENT_LUT4=0`` disables everywhere. Lossless stays strictly
    on the exact 3/4-launch fused path.
    """

    raw = os.environ.get(PERSISTENT_LUT4_ENV, "").strip().lower()
    if raw in _LUT4_FALSY:
        return False
    if nax_ok is None:
        if nax_detect.gpu_family_fallback_forced():
            return False
        if not nax_detect.nax_available():
            return False
    elif not bool(nax_ok):
        return False
    if metal_ok is None:
        if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
            return False
    elif not bool(metal_ok):
        return False
    if raw not in _LUT4_TRUTHY:
        cores = gpu_core_count() if gpu_cores is None else int(gpu_cores)
        if cores < PERSISTENT_LUT4_MIN_GPU_CORES:
            return False
    return bool(smode or _lut4_smode_active())


def _valid_lut4_or_affine(mode: str, bits: int, group_size: int) -> bool:
    m = str(mode)
    b = int(bits)
    g = int(group_size)
    if m == "lut4_lm":
        return b == 4 and g in SUPPORTED_GROUPS
    if m == "affine":
        return b in SUPPORTED_BITS and g in SUPPORTED_GROUPS
    return False


def _persistent_lut4_unsupported_reason(
    hidden: int,
    intermediate: int,
    num_experts: int,
    top_k: int,
    *,
    rows: int = 8,
    routed_mode: str = "lut4_lm",
    routed_bits: int = 4,
    routed_group: int = 32,
    down_mode: Optional[str] = None,
    down_bits: Optional[int] = None,
    down_group: Optional[int] = None,
    routed_h32: bool = True,
    routed_down_h32: Optional[bool] = None,
    shared_bits: int = 8,
    shared_group: int = 64,
    shared_inter: Optional[int] = None,
    router_bits: int = 8,
    router_group: int = 64,
    shared_gate_bits: Optional[int] = None,
    shared_gate_group: Optional[int] = None,
    has_shared: bool = True,
    hc_count: int = 4,
    dtype: Any = mx.bfloat16,
    gu_scale_dtype: Optional[Any] = None,
    dn_scale_dtype: Optional[Any] = None,
) -> Optional[tuple[str, str]]:
    """Return ``(reason_key, detail)`` if unsupported, else ``None``."""

    h = int(hidden)
    ni = int(intermediate)
    e = int(num_experts)
    k = int(top_k)
    m = int(rows)
    rm = str(routed_mode)
    rb = int(routed_bits)
    rg = int(routed_group)
    dm = rm if down_mode is None else str(down_mode)
    db = rb if down_bits is None else int(down_bits)
    dg = rg if down_group is None else int(down_group)
    rtb = int(router_bits)
    rtg = int(router_group)
    hc = int(hc_count)
    dh32 = bool(routed_h32 if routed_down_h32 is None else routed_down_h32)

    if dtype not in SUPPORTED_STREAM_DTYPES:
        return ("unsupported_dtype", f"dtype={dtype!r}")
    g_sd = dtype if gu_scale_dtype is None else gu_scale_dtype
    d_sd = dtype if dn_scale_dtype is None else dn_scale_dtype
    if g_sd not in SUPPORTED_STREAM_DTYPES or d_sd not in SUPPORTED_STREAM_DTYPES:
        return ("unsupported_scale_dtype", f"gu_scale={g_sd!r} dn_scale={d_sd!r}")
    if rm not in PERSISTENT_LUT4_SUPPORTED_MODES or dm not in PERSISTENT_LUT4_SUPPORTED_MODES:
        return ("unsupported_mode", f"routed_mode={rm} down_mode={dm}")
    if rm != "lut4_lm" and dm != "lut4_lm":
        return ("no_lut4_branch", f"routed_mode={rm} down_mode={dm}")
    if not _valid_lut4_or_affine(rm, rb, rg):
        return ("unsupported_routed_packing", f"gu={rm}:{rb}g{rg}")
    if not _valid_lut4_or_affine(dm, db, dg):
        return ("unsupported_down_packing", f"dn={dm}:{db}g{dg}")
    if routed_h32 and rm != "lut4_lm":
        return ("unsupported_routed_h32", f"routed_mode={rm}")
    if dh32 and dm != "lut4_lm":
        return ("unsupported_down_h32", f"down_mode={dm}")
    # Reject mixed BF16 8b gate_up + 4b down (unscaled SwiGLU half-staging safety).
    if dtype == mx.bfloat16 and rb == 8 and db == 4:
        return ("bf16_mixed_8b_gu_4b_dn", f"dtype=bf16 gu={rm}:{rb}g{rg} dn={dm}:{db}g{dg}")
    if not (PERSISTENT_LUT4_MIN_ROWS <= m <= PERSISTENT_LUT4_MAX_ROWS):
        return (
            "rows_out_of_range",
            f"M={m} outside [{PERSISTENT_LUT4_MIN_ROWS}, {PERSISTENT_LUT4_MAX_ROWS}]",
        )
    if not (PERSISTENT_LUT4_MIN_TOP_K <= k <= PERSISTENT_LUT4_MAX_TOP_K):
        return ("topk_out_of_range", f"K={k}")
    if m * k > PERSISTENT_LUT4_MAX_PAIRS:
        return ("pairs_exceed_limit", f"M*K={m * k} > {PERSISTENT_LUT4_MAX_PAIRS}")
    if e <= 0 or e > PERSISTENT_LUT4_MAX_EXPERTS or (e % 32) != 0 or k > e:
        return ("unsupported_num_experts", f"E={e} K={k}")
    if h <= 0 or (h % PERSISTENT_LUT4_DN_BN) != 0:
        return ("unsupported_hidden", f"H={h}")
    if ni <= 0 or (ni % PERSISTENT_LUT4_DN_BN) != 0:
        return ("unsupported_inter", f"I={ni}")
    if rtb not in SUPPORTED_BITS or rtg not in SUPPORTED_GROUPS:
        return ("unsupported_router_packing", f"router={rtb}b g{rtg}")
    if (h % rg) != 0 or (h % rtg) != 0 or (ni % dg) != 0:
        return ("unaligned_group_size", f"H={h} I={ni} rg={rg} rtg={rtg} dg={dg}")
    if hc < 1:
        return ("unsupported_hc_count", f"hc={hc}")
    if has_shared:
        si = ni if shared_inter is None else int(shared_inter)
        sb = int(shared_bits)
        sg = int(shared_group)
        sgb = sb if shared_gate_bits is None else int(shared_gate_bits)
        sgg = sg if shared_gate_group is None else int(shared_gate_group)
        if si <= 0 or (si % PERSISTENT_LUT4_DN_BN) != 0:
            return ("unsupported_shared_inter", f"shared_inter={si}")
        if sb not in SUPPORTED_BITS or sg not in SUPPORTED_GROUPS:
            return ("unsupported_shared_packing", f"shared={sb}b g{sg}")
        if sgb not in SUPPORTED_BITS or sgg not in SUPPORTED_GROUPS:
            return ("unsupported_shared_gate_packing", f"shared_gate={sgb}b g{sgg}")
        if (h % sg) != 0 or (h % sgg) != 0 or (si % sg) != 0:
            return ("unaligned_shared_group_size", f"H={h} si={si} sg={sg} sgg={sgg}")
    return None


def persistent_lut4_decline_reason(
    hidden: int,
    intermediate: int,
    num_experts: int,
    top_k: int,
    *,
    rows: int = 8,
    routed_mode: str = "lut4_lm",
    routed_bits: int = 4,
    routed_group: int = 32,
    down_mode: Optional[str] = None,
    down_bits: Optional[int] = None,
    down_group: Optional[int] = None,
    routed_h32: bool = True,
    routed_down_h32: Optional[bool] = None,
    shared_bits: int = 8,
    shared_group: int = 64,
    shared_inter: Optional[int] = None,
    router_bits: int = 8,
    router_group: int = 64,
    shared_gate_bits: Optional[int] = None,
    shared_gate_group: Optional[int] = None,
    has_shared: bool = True,
    hc_count: int = 4,
    dtype: Any = mx.bfloat16,
    gu_scale_dtype: Optional[Any] = None,
    dn_scale_dtype: Optional[Any] = None,
) -> Optional[str]:
    """Return canonical decline reason key when geometry/packing is unsupported, else ``None``."""

    why = _persistent_lut4_unsupported_reason(
        hidden,
        intermediate,
        num_experts,
        top_k,
        rows=rows,
        routed_mode=routed_mode,
        routed_bits=routed_bits,
        routed_group=routed_group,
        down_mode=down_mode,
        down_bits=down_bits,
        down_group=down_group,
        routed_h32=routed_h32,
        routed_down_h32=routed_down_h32,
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
        gu_scale_dtype=gu_scale_dtype,
        dn_scale_dtype=dn_scale_dtype,
    )
    return None if why is None else why[0]


def persistent_lut4_supported(
    hidden: int,
    intermediate: int,
    num_experts: int,
    top_k: int,
    *,
    rows: int = 8,
    routed_mode: str = "lut4_lm",
    routed_bits: int = 4,
    routed_group: int = 32,
    down_mode: Optional[str] = None,
    down_bits: Optional[int] = None,
    down_group: Optional[int] = None,
    routed_h32: bool = True,
    routed_down_h32: Optional[bool] = None,
    shared_bits: int = 8,
    shared_group: int = 64,
    shared_inter: Optional[int] = None,
    router_bits: int = 8,
    router_group: int = 64,
    shared_gate_bits: Optional[int] = None,
    shared_gate_group: Optional[int] = None,
    has_shared: bool = True,
    hc_count: int = 4,
    dtype: Any = mx.bfloat16,
    gu_scale_dtype: Optional[Any] = None,
    dn_scale_dtype: Optional[Any] = None,
    record_decline: bool = False,
) -> bool:
    """Pure CPU geometry, dtype, and packing gate for wait-free persistent LUT4 MoE."""

    why = _persistent_lut4_unsupported_reason(
        hidden,
        intermediate,
        num_experts,
        top_k,
        rows=rows,
        routed_mode=routed_mode,
        routed_bits=routed_bits,
        routed_group=routed_group,
        down_mode=down_mode,
        down_bits=down_bits,
        down_group=down_group,
        routed_h32=routed_h32,
        routed_down_h32=routed_down_h32,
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
        gu_scale_dtype=gu_scale_dtype,
        dn_scale_dtype=dn_scale_dtype,
    )
    if why is not None:
        if record_decline:
            _record_lut4_decline(why[0], why[1])
        return False
    return True


def persistent_lut4_available(
    hidden: int,
    intermediate: int,
    num_experts: int,
    top_k: int,
    *,
    rows: int = 8,
    routed_mode: str = "lut4_lm",
    routed_bits: int = 4,
    routed_group: int = 32,
    down_mode: Optional[str] = None,
    down_bits: Optional[int] = None,
    down_group: Optional[int] = None,
    routed_h32: bool = True,
    routed_down_h32: Optional[bool] = None,
    shared_bits: int = 8,
    shared_group: int = 64,
    shared_inter: Optional[int] = None,
    router_bits: int = 8,
    router_group: int = 64,
    shared_gate_bits: Optional[int] = None,
    shared_gate_group: Optional[int] = None,
    has_shared: bool = True,
    hc_count: int = 4,
    dtype: Any = mx.bfloat16,
    gu_scale_dtype: Optional[Any] = None,
    dn_scale_dtype: Optional[Any] = None,
    smode: bool = False,
    nax_ok: bool | None = None,
    metal_ok: bool | None = None,
    gpu_cores: int | None = None,
    record_decline: bool = False,
) -> bool:
    """Combined runtime enable (active S-Mode only) + geometry gate for persistent LUT4 MoE."""

    if not persistent_lut4_enabled(
        smode=smode, nax_ok=nax_ok, metal_ok=metal_ok, gpu_cores=gpu_cores
    ):
        return False
    return persistent_lut4_supported(
        hidden,
        intermediate,
        num_experts,
        top_k,
        rows=rows,
        routed_mode=routed_mode,
        routed_bits=routed_bits,
        routed_group=routed_group,
        down_mode=down_mode,
        down_bits=down_bits,
        down_group=down_group,
        routed_h32=routed_h32,
        routed_down_h32=routed_down_h32,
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
        gu_scale_dtype=gu_scale_dtype,
        dn_scale_dtype=dn_scale_dtype,
        record_decline=record_decline,
    )


class PersistentLut4Layout(NamedTuple):
    """128 B-aligned byte offsets inside the single packed ``uint32`` output buffer.

    Packing ``[output | sync | scratch]`` into one real Metal ``device uint*``
    output initialized with ``init_value=0.0`` eliminates ``const_cast`` input
    writes (preserving strict AIR ``!"air.read"`` on every input and
    ``!"air.read_write"`` on ``packed_out``) while keeping ``output`` at byte
    offset 0 for a zero-copy ``mx.view(packed_out[:out_u32], dtype)`` return.
    """

    out_off: int
    out_bytes: int
    out_u32: int
    sync_off: int
    gu_done_off: int
    dn_cursor_off: int
    col_done_off: int
    logits_off: int
    shared_logits_off: int
    shared_factor_off: int
    route_scores_off: int
    expert_ids_off: int
    unique_experts_off: int
    pair_offsets_off: int
    pair_indices_off: int
    x_rot_off: int
    shared_h_off: int
    shared_y_off: int
    h_grouped_off: int
    slot_buf_off: int
    total_bytes: int
    total_u32: int


def persistent_lut4_layout(
    rows: int,
    hidden: int,
    inter: int,
    num_experts: int,
    top_k: int,
    *,
    shared_inter: int = 0,
    has_shared: bool = True,
    has_residual: bool = True,
    hc_count: int = 4,
    need_xrot: bool = True,
) -> PersistentLut4Layout:
    """Compute 128-byte-isolated byte offsets for ``packed_out``."""

    m = int(rows)
    h = int(hidden)
    ni = int(inter)
    e = int(num_experts)
    tk = int(top_k)
    si = int(shared_inter) if has_shared else 0
    hc = int(hc_count) if has_residual else 1
    pairs = m * tk
    dn_tiles = h // PERSISTENT_LUT4_DN_BN

    cur = 0

    def alloc(nbytes: int) -> int:
        nonlocal cur
        off = _align_up(cur, PERSISTENT_LUT4_ALIGN_BYTES)
        cur = off + max(PERSISTENT_LUT4_ALIGN_BYTES, int(nbytes))
        return off

    out_bytes = m * hc * h * 2
    if (out_bytes % 4) != 0:
        raise ValueError(f"moe_persistent_lut4: out_bytes must be uint32-aligned, got {out_bytes}")
    out_off = alloc(out_bytes)
    sync_header_bytes = (PERSISTENT_LUT4_SYNC_HEADER_SLOTS + PERSISTENT_LUT4_MASK_WORDS) * CACHE_LINE_BYTES
    sync_off = alloc(sync_header_bytes)
    # Per-expert / per-col-tile atomics: 4 B contiguous arrays (each section 128 B isolated).
    gu_done_off = alloc(pairs * 4)
    dn_cursor_off = alloc(pairs * 4)
    col_done_off = alloc(dn_tiles * 4)
    logits_off = alloc(m * e * 2)
    shared_logits_off = alloc(m * 2) if has_shared else alloc(16)
    shared_factor_off = alloc(m * 2) if has_shared else alloc(16)
    route_scores_off = alloc(pairs * 2)
    expert_ids_off = alloc(pairs * 4)
    unique_experts_off = alloc(pairs * 4)
    pair_offsets_off = alloc((pairs + 1) * 4)
    pair_indices_off = alloc(pairs * 4)
    x_rot_off = alloc(m * h * 2) if need_xrot else alloc(16)
    shared_h_off = alloc(m * si * 2) if has_shared else alloc(16)
    shared_y_off = alloc(m * h * 2) if has_shared else alloc(16)
    h_grouped_off = alloc(pairs * ni * 2)
    # Column-tile-major disjoint FP32 accumulator [dn_tiles, pairs, 64] for L2-local combine.
    slot_buf_off = alloc(dn_tiles * pairs * PERSISTENT_LUT4_DN_BN * 4)
    total_bytes = _align_up(cur, PERSISTENT_LUT4_ALIGN_BYTES)
    return PersistentLut4Layout(
        out_off=out_off,
        out_bytes=out_bytes,
        out_u32=out_bytes // 4,
        sync_off=sync_off,
        gu_done_off=gu_done_off,
        dn_cursor_off=dn_cursor_off,
        col_done_off=col_done_off,
        logits_off=logits_off,
        shared_logits_off=shared_logits_off,
        shared_factor_off=shared_factor_off,
        route_scores_off=route_scores_off,
        expert_ids_off=expert_ids_off,
        unique_experts_off=unique_experts_off,
        pair_offsets_off=pair_offsets_off,
        pair_indices_off=pair_indices_off,
        x_rot_off=x_rot_off,
        shared_h_off=shared_h_off,
        shared_y_off=shared_y_off,
        h_grouped_off=h_grouped_off,
        slot_buf_off=slot_buf_off,
        total_bytes=total_bytes,
        total_u32=total_bytes // 4,
    )


def _plut_col_lpc(k_dim: int) -> tuple[int, int, int, int, int, int, str, bool]:
    """Choose lanes-per-column for 16 cols/SG zero-spill coalesced SIMD column-dot."""

    if (k_dim % 256) == 0:
        return (8, 3, 7, 256, 4, 4, "mtplx_p_reduce8_xor", True)
    return (4, 2, 3, 128, 8, 2, "mtplx_p_reduce4_xor", (k_dim % 128) == 0)


def _plut_col_hoisted_body(
    *,
    mode: str,
    bits: int,
    p_cnt: int,
    c_par: int,
    k_mult_step: bool,
    k_sym: str,
    packed_k_sym: str,
    num_grp_sym: str,
    w_name: str,
    s_name: str,
    b_name: str,
    exp_w_expr: str,
    exp_s_expr: str,
    col_base_expr: str,
    two_rows: bool,
) -> str:
    """Emit hoisted weight/scale loads + float4 FMA dot updates (512 B burst/SG)."""

    is_lut4 = mode == "lut4_lm"
    if bits == 4:
        w_addr = f"{w_name} + {exp_w_expr} + col_w * uint64_t({packed_k_sym}) + uint64_t(k >> 3u)"
        if k_mult_step:
            wptr_line = ""
            load_expr = f"mtplx_stream_load(reinterpret_cast<const device uint4*>({w_addr}))"
        else:
            wptr_line = f"const device uint4* wptr = reinterpret_cast<const device uint4*>({w_addr});\n      "
            load_expr = f"((k0 + 128u <= {k_sym}) ? mtplx_stream_load(wptr) : *wptr)"
        if is_lut4:
            dot_body = (
                "const float2 dw = mtplx_p_dot_lm4_32_2r(wps[p], x0, x1, pair_lut);\n"
                "      acc0[p] = fma(scs[p], dw.x, acc0[p]);\n"
                "      acc1[p] = fma(scs[p], dw.y, acc1[p]);"
                if two_rows
                else "acc[p] = fma(scs[p], mtplx_p_dot_lm4_32_1r(wps[p], x0, pair_lut), acc[p]);"
            )
            return f"""    uint4 wps[{p_cnt}];
    float scs[{p_cnt}];
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      const uint64_t col_w = {col_base_expr} + uint64_t(p * {c_par}u + lane_col);
      {wptr_line}wps[p] = {load_expr};
      scs[p] = float({s_name}[{exp_s_expr} + col_w * uint64_t({num_grp_sym}) + uint64_t(grp)]);
    }}
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      {dot_body}
    }}"""
        dot_body = (
            "const float2 dw = mtplx_p_dot_aff4_32_2r(wps[p], x0, x1);\n"
            "      acc0[p] = fma(scs[p], dw.x, fma(bis[p], xs0, acc0[p]));\n"
            "      acc1[p] = fma(scs[p], dw.y, fma(bis[p], xs1, acc1[p]));"
            if two_rows
            else "acc[p] = fma(scs[p], mtplx_p_dot_aff4_32_1r(wps[p], x0), fma(bis[p], xs0, acc[p]));"
        )
        return f"""    uint4 wps[{p_cnt}];
    float scs[{p_cnt}];
    float bis[{p_cnt}];
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      const uint64_t col_w = {col_base_expr} + uint64_t(p * {c_par}u + lane_col);
      {wptr_line}wps[p] = {load_expr};
      const uint64_t soff = {exp_s_expr} + col_w * uint64_t({num_grp_sym}) + uint64_t(grp);
      scs[p] = float({s_name}[soff]);
      bis[p] = float({b_name}[soff]);
    }}
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {p_cnt}u; ++p) {{
      {dot_body}
    }}"""

    # 8-bit affine: hoist 2 columns at a time (4 x uint4 = 512 B burst, zero spill).
    dot_body_8 = (
        "const float2 dw = mtplx_p_dot_aff8_32_2r(wp0[q], wp1[q], x0, x1);\n"
        "        acc0[pb + q] = fma(scs[q], dw.x, fma(bis[q], xs0, acc0[pb + q]));\n"
        "        acc1[pb + q] = fma(scs[q], dw.y, fma(bis[q], xs1, acc1[pb + q]));"
        if two_rows
        else "acc[pb + q] = fma(scs[q], mtplx_p_dot_aff8_32_1r(wp0[q], wp1[q], x0), fma(bis[q], xs0, acc[pb + q]));"
    )
    ld0 = (
        "mtplx_stream_load(wptr)"
        if k_mult_step
        else f"((k0 + 128u <= {k_sym}) ? mtplx_stream_load(wptr) : *wptr)"
    )
    ld1 = (
        "mtplx_stream_load(wptr + 1u)"
        if k_mult_step
        else f"((k0 + 128u <= {k_sym}) ? mtplx_stream_load(wptr + 1u) : *(wptr + 1u))"
    )
    return f"""    #pragma clang loop unroll(full)
    for (uint32_t pb = 0u; pb < {p_cnt}u; pb += 2u) {{
      uint4 wp0[2];
      uint4 wp1[2];
      float scs[2];
      float bis[2];
      #pragma clang loop unroll(full)
      for (uint32_t q = 0u; q < 2u; ++q) {{
        const uint64_t col_w = {col_base_expr} + uint64_t((pb + q) * {c_par}u + lane_col);
        const device uint4* wptr = reinterpret_cast<const device uint4*>(
            {w_name} + {exp_w_expr} + col_w * uint64_t({packed_k_sym}) + uint64_t(k >> 2u));
        wp0[q] = {ld0};
        wp1[q] = {ld1};
        const uint64_t soff = {exp_s_expr} + col_w * uint64_t({num_grp_sym}) + uint64_t(grp);
        scs[q] = float({s_name}[soff]);
        bis[q] = float({b_name}[soff]);
      }}
      #pragma clang loop unroll(full)
      for (uint32_t q = 0u; q < 2u; ++q) {{
        {dot_body_8}
      }}
    }}"""


def _plut_nax_snippets(
    mode: str,
    bits: int,
    group_size: int,
    stage_bf16: bool,
    sc_t: str,
    stage_expr: str,
    *,
    biases_name: str,
    num_grp_sym: str,
    exp_s_expr: str,
    s_init_expr: str = "0u",
) -> tuple[str, str, str, str, str]:
    """Return ``(b_ptr, decl, fetch_init, fetch_next, unpack)`` for c16_u4 2-step NAX staging."""

    is_lut4 = mode == "lut4_lm"
    grp_init = f"(({s_init_expr}) >> 1u)" if group_size == 64 else f"(({s_init_expr}) + ls_w)"
    grp_next = "(s_next >> 1u)" if group_size == 64 else "(s_next + ls_w)"
    off_init_4 = f"(({s_init_expr}) + ls_w) * 4u"
    off_init_8 = f"(({s_init_expr}) + ls_w) * 8u"

    if is_lut4:
        return (
            "",
            "uint4 w_cur; half sc_cur;",
            f"w_cur = mtplx_stream_load(reinterpret_cast<const device uint4*>(w_row + {off_init_4}));\n"
            f"    sc_cur = half(float(s_row[{grp_init}]));",
            f"w_cur = mtplx_stream_load(reinterpret_cast<const device uint4*>(w_row + (s_next + ls_w) * 4u));\n"
            f"        sc_cur = half(float(s_row[{grp_next}]));",
            f"mtplx_p_unpack_lm4_32_half(w_cur, sc_cur, {stage_expr}, pair_lut);",
        )
    sc_nax_t = "float" if stage_bf16 else "half"
    cast_open = "float(" if stage_bf16 else "half(float("
    cast_close = ")" if stage_bf16 else "))"
    b_ptr = f"const device {sc_t}* b_row = {biases_name} + {exp_s_expr} + col_l * uint64_t({num_grp_sym});"
    if bits == 4:
        unpack_fn = "mtplx_p_unpack_aff4_32_bfloat" if stage_bf16 else "mtplx_p_unpack_aff4_32_half"
        return (
            b_ptr,
            f"uint4 w_cur; {sc_nax_t} sc_cur; {sc_nax_t} bi_cur;",
            f"w_cur = mtplx_stream_load(reinterpret_cast<const device uint4*>(w_row + {off_init_4}));\n"
            f"    {{ const uint32_t gi = {grp_init}; sc_cur = {cast_open}s_row[gi]{cast_close}; bi_cur = {cast_open}b_row[gi]{cast_close}; }}",
            f"w_cur = mtplx_stream_load(reinterpret_cast<const device uint4*>(w_row + (s_next + ls_w) * 4u));\n"
            f"        {{ const uint32_t gn = {grp_next}; sc_cur = {cast_open}s_row[gn]{cast_close}; bi_cur = {cast_open}b_row[gn]{cast_close}; }}",
            f"{unpack_fn}(w_cur, sc_cur, bi_cur, {stage_expr});",
        )
    unpack_fn = "mtplx_p_unpack_aff8_32_bfloat" if stage_bf16 else "mtplx_p_unpack_aff8_32_half"
    return (
        b_ptr,
        f"uint4 w_cur0; uint4 w_cur1; {sc_nax_t} sc_cur; {sc_nax_t} bi_cur;",
        f"const device uint4* wf0 = reinterpret_cast<const device uint4*>(w_row + {off_init_8});\n"
        f"    w_cur0 = mtplx_stream_load(wf0);\n"
        f"    w_cur1 = mtplx_stream_load(wf0 + 1u);\n"
        f"    {{ const uint32_t gi = {grp_init}; sc_cur = {cast_open}s_row[gi]{cast_close}; bi_cur = {cast_open}b_row[gi]{cast_close}; }}",
        f"const device uint4* wfn = reinterpret_cast<const device uint4*>(w_row + (s_next + ls_w) * 8u);\n"
        f"        w_cur0 = mtplx_stream_load(wfn);\n"
        f"        w_cur1 = mtplx_stream_load(wfn + 1u);\n"
        f"        {{ const uint32_t gn = {grp_next}; sc_cur = {cast_open}s_row[gn]{cast_close}; bi_cur = {cast_open}b_row[gn]{cast_close}; }}",
        f"{unpack_fn}(w_cur0, w_cur1, sc_cur, bi_cur, {stage_expr});",
    )


def _plut_buffer_names(
    *,
    routed_mode: str,
    down_mode: str,
    has_gu_signs: bool,
    has_dn_signs: bool,
    has_shared: bool,
    has_residual: bool,
) -> tuple[list[str], list[str]]:
    inputs: list[str] = ["flat_x", "router_w", "router_s", "router_b", "routed_gu_w", "routed_gu_s"]
    if routed_mode != "lut4_lm":
        inputs.append("routed_gu_b")
    inputs.extend(["routed_dn_w", "routed_dn_s"])
    if down_mode != "lut4_lm":
        inputs.append("routed_dn_b")
    if has_gu_signs:
        inputs.append("gu_signs")
    if has_dn_signs:
        inputs.append("dn_signs")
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
            ]
        )
    if has_residual:
        inputs.extend(["hyper", "inject"])
    return inputs, ["packed_out"]


def _build_persistent_lut4_parts(
    *,
    rows: int,
    hidden: int,
    inter: int,
    num_experts: int,
    top_k: int,
    dtype: Any,
    routed_mode: str = "lut4_lm",
    routed_bits: int = 4,
    routed_group: int = 32,
    down_mode: Optional[str] = None,
    down_bits: Optional[int] = None,
    down_group: Optional[int] = None,
    routed_h32: bool = True,
    routed_down_h32: Optional[bool] = None,
    has_gu_signs: bool = False,
    has_dn_signs: bool = False,
    gu_scale_dtype: Optional[Any] = None,
    dn_scale_dtype: Optional[Any] = None,
    norm_topk: bool = True,
    router_bits: int = 8,
    router_group: int = 64,
    has_shared: bool = True,
    shared_inter: int = 512,
    shared_bits: int = 8,
    shared_group: int = 64,
    shared_gate_bits: Optional[int] = None,
    shared_gate_group: Optional[int] = None,
    hc_count: int = 4,
    has_residual: bool = True,
    column_max_rows: int = 2,
    max_idle_spins: int = PERSISTENT_LUT4_DEFAULT_MAX_IDLE_SPINS,
    stream_hint: bool = True,
    force_m26_sync: bool = False,
) -> tuple[str, str, PersistentLut4Layout]:
    """Generate clean-room wait-free persistent LUT4 NAX Metal ``(header, source, layout)``."""

    m = int(rows)
    h = int(hidden)
    ni = int(inter)
    e = int(num_experts)
    tk = int(top_k)
    pairs = m * tk
    rm = str(routed_mode)
    rb = int(routed_bits)
    rg = int(routed_group)
    dm = rm if down_mode is None else str(down_mode)
    db = rb if down_bits is None else int(down_bits)
    dg = rg if down_group is None else int(down_group)
    use_gu_h32 = bool(routed_h32 and rm == "lut4_lm")
    use_dn_h32 = bool((routed_h32 if routed_down_h32 is None else routed_down_h32) and dm == "lut4_lm")
    use_gu_signs = bool(use_gu_h32 and has_gu_signs)
    use_dn_signs = bool(use_dn_h32 and has_dn_signs)
    rtb = int(router_bits)
    rtg = int(router_group)
    si = int(shared_inter) if has_shared else 0
    sb = int(shared_bits)
    sg_sz = int(shared_group)
    sgb = sb if shared_gate_bits is None else int(shared_gate_bits)
    sgg = sg_sz if shared_gate_group is None else int(shared_gate_group)
    hc = int(hc_count) if has_residual else 1
    cm = max(0, int(column_max_rows))
    spins = max(0, int(max_idle_spins))

    dtype = check_stream_dtype(dtype, "moe_persistent_lut4")
    g_sd = dtype if gu_scale_dtype is None else check_stream_dtype(gu_scale_dtype, "moe_persistent_lut4 gu_scale")
    d_sd = dtype if dn_scale_dtype is None else check_stream_dtype(dn_scale_dtype, "moe_persistent_lut4 dn_scale")
    stream_t = _lut4_metal_type(dtype)
    is_bf16 = dtype == mx.bfloat16
    rgu_sc_t = _lut4_metal_type(g_sd)
    rdn_sc_t = _lut4_metal_type(d_sd)

    rgu_is_lut4 = rm == "lut4_lm"
    rdn_is_lut4 = dm == "lut4_lm"
    has_any_lut4 = rgu_is_lut4 or rdn_is_lut4
    rgu_stage_bf16 = bool(is_bf16 and not rgu_is_lut4 and rb == 8)
    rgu_stage_t = "bfloat" if rgu_stage_bf16 else "half"
    rgu_w_mem = "w_bf" if rgu_stage_bf16 else "w"
    need_xrot = bool(use_gu_h32 or (is_bf16 and not rgu_stage_bf16))
    rgu_x_t = rgu_stage_t if need_xrot else stream_t

    rdn_stage_bf16 = bool(is_bf16 and not rdn_is_lut4 and db == 8)
    rdn_stage_t = "bfloat" if rdn_stage_bf16 else "half"
    rdn_w_mem = "w_bf" if rdn_stage_bf16 else "w"
    h_t = rdn_stage_t
    clamp_h_out = bool(is_bf16 and h_t == "half")
    clamp_x_out = bool(is_bf16 and rgu_x_t == "half")

    sh_w_mem = "w_bf" if is_bf16 else "w"

    tile_r = 8 if m <= 8 else 16
    slice_r = str(tile_r) if m == tile_r else "dynamic_extent"

    rt_tiles = e // PERSISTENT_LUT4_RT_BN
    xr_tiles = m if need_xrot else 0
    sgu_tiles = (si // PERSISTENT_LUT4_GU_BN) if has_shared else 0
    rt_xr_total = rt_tiles + xr_tiles
    stage0_total = rt_xr_total + sgu_tiles
    gu_col_tiles = ni // PERSISTENT_LUT4_GU_BN
    dn_col_tiles = h // PERSISTENT_LUT4_DN_BN
    dn_step = 2 if dn_col_tiles >= 4 else 1
    mask_words = (pairs + 31) // 32
    row_threads = e // 4
    row_warps = max(1, (row_threads + 31) // 32)

    layout = persistent_lut4_layout(
        m,
        h,
        ni,
        e,
        tk,
        shared_inter=si,
        has_shared=has_shared,
        has_residual=has_residual,
        hc_count=hc,
        need_xrot=need_xrot,
    )

    # Which unpack / dot helpers are used in this specialization (keeps -Werror clean).
    need_aff4 = (
        rtb == 4
        or (has_shared and (sb == 4 or sgb == 4))
        or (not rgu_is_lut4 and rb == 4)
        or (not rdn_is_lut4 and db == 4)
    )
    need_aff8 = (
        rtb == 8
        or (has_shared and (sb == 8 or sgb == 8))
        or (not rgu_is_lut4 and rb == 8)
        or (not rdn_is_lut4 and db == 8)
    )
    need_fwht = use_gu_h32 or use_dn_h32
    need_clamp_half = clamp_h_out or clamp_x_out
    need_load_half = (
        (not is_bf16)
        or (rgu_x_t == "half")
        or (h_t == "half")
    )
    need_load_bf = is_bf16

    lut_hdr = """
constant half kPlutLm4Lut16[16] = {
    0.12841796875h,  0.387939453125h,  0.65673828125h,  0.9423828125h,
    1.255859375h,    1.6181640625h,    2.068359375h,    2.732421875h,
   -0.12841796875h, -0.387939453125h, -0.65673828125h, -0.9423828125h,
   -1.255859375h,   -1.6181640625h,   -2.068359375h,   -2.732421875h
};

inline void mtplx_p_init_lm4_pair_lut(threadgroup half2* pair_lut, uint tid) {
  const uint b0 = tid;
  const uint b1 = tid + 128u;
  pair_lut[b0] = half2(kPlutLm4Lut16[b0 & 15u], kPlutLm4Lut16[b0 >> 4u]);
  pair_lut[b1] = half2(kPlutLm4Lut16[b1 & 15u], kPlutLm4Lut16[b1 >> 4u]);
}

#if MTPLX_HAS_METAL4_MPP
inline void mtplx_p_unpack_lm4_32_half(
    uint4 p,
    half sc,
    threadgroup half* dst,
    const threadgroup half2* pair_lut) {
  threadgroup uint4* d8 = reinterpret_cast<threadgroup uint4*>(dst);
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  const half4 sc4 = half4(sc);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uchar4 b = as_type<uchar4>(ws[wi]);
    const half4 v0 = sc4 * half4(pair_lut[b.x], pair_lut[b.y]);
    const half4 v1 = sc4 * half4(pair_lut[b.z], pair_lut[b.w]);
    d8[wi] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
  }
}
#endif

template <typename XT>
inline float mtplx_p_dot_lm4_32_1r(
    uint4 p,
    const thread vec<XT, 4>* x0,
    const threadgroup half2* pair_lut) {
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  float4 d0 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uchar4 b = as_type<uchar4>(ws[wi]);
    d0 = fma(float4(half4(pair_lut[b.x], pair_lut[b.y])), float4(x0[wi * 2u + 0u]), d0);
    d0 = fma(float4(half4(pair_lut[b.z], pair_lut[b.w])), float4(x0[wi * 2u + 1u]), d0);
  }
  return (d0.x + d0.y) + (d0.z + d0.w);
}

template <typename XT>
inline float2 mtplx_p_dot_lm4_32_2r(
    uint4 p,
    const thread vec<XT, 4>* x0,
    const thread vec<XT, 4>* x1,
    const threadgroup half2* pair_lut) {
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  float4 d0 = float4(0.0f);
  float4 d1 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uchar4 b = as_type<uchar4>(ws[wi]);
    const float4 w0 = float4(half4(pair_lut[b.x], pair_lut[b.y]));
    d0 = fma(w0, float4(x0[wi * 2u + 0u]), d0);
    d1 = fma(w0, float4(x1[wi * 2u + 0u]), d1);
    const float4 w1 = float4(half4(pair_lut[b.z], pair_lut[b.w]));
    d0 = fma(w1, float4(x0[wi * 2u + 1u]), d0);
    d1 = fma(w1, float4(x1[wi * 2u + 1u]), d1);
  }
  return float2((d0.x + d0.y) + (d0.z + d0.w), (d1.x + d1.y) + (d1.z + d1.w));
}
""" if has_any_lut4 else ""

    aff4_hdr = """
#if MTPLX_HAS_METAL4_MPP
inline void mtplx_p_unpack_aff4_32_half(uint4 p, half sc, half bi, threadgroup half* dst) {
  threadgroup uint4* d8 = reinterpret_cast<threadgroup uint4*>(dst);
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  const half4 sc4 = half4(sc);
  const half4 bi4 = half4(bi);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uint32_t w = ws[wi];
    const half4 v0 = fma(half4(
        half((w >> 0u) & 15u), half((w >> 4u) & 15u),
        half((w >> 8u) & 15u), half((w >> 12u) & 15u)), sc4, bi4);
    const half4 v1 = fma(half4(
        half((w >> 16u) & 15u), half((w >> 20u) & 15u),
        half((w >> 24u) & 15u), half((w >> 28u) & 15u)), sc4, bi4);
    d8[wi] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
  }
}

inline void mtplx_p_unpack_aff4_32_bfloat(uint4 p, float sc, float bi, threadgroup bfloat* dst) {
  threadgroup uint4* d8 = reinterpret_cast<threadgroup uint4*>(dst);
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  const float4 sc4 = float4(sc);
  const float4 bi4 = float4(bi);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uint32_t w = ws[wi];
    const vec<bfloat, 4> v0 = vec<bfloat, 4>(fma(float4(
        float((w >> 0u) & 15u), float((w >> 4u) & 15u),
        float((w >> 8u) & 15u), float((w >> 12u) & 15u)), sc4, bi4));
    const vec<bfloat, 4> v1 = vec<bfloat, 4>(fma(float4(
        float((w >> 16u) & 15u), float((w >> 20u) & 15u),
        float((w >> 24u) & 15u), float((w >> 28u) & 15u)), sc4, bi4));
    d8[wi] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
  }
}
#endif

template <typename XT>
inline float mtplx_p_dot_aff4_32_1r(uint4 p, const thread vec<XT, 4>* x0) {
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  float4 d0 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uint32_t w = ws[wi];
    const float4 w0 = float4(
        float((w >> 0u) & 15u), float((w >> 4u) & 15u),
        float((w >> 8u) & 15u), float((w >> 12u) & 15u));
    d0 = fma(w0, float4(x0[wi * 2u + 0u]), d0);
    const float4 w1 = float4(
        float((w >> 16u) & 15u), float((w >> 20u) & 15u),
        float((w >> 24u) & 15u), float((w >> 28u) & 15u));
    d0 = fma(w1, float4(x0[wi * 2u + 1u]), d0);
  }
  return (d0.x + d0.y) + (d0.z + d0.w);
}

template <typename XT>
inline float2 mtplx_p_dot_aff4_32_2r(
    uint4 p,
    const thread vec<XT, 4>* x0,
    const thread vec<XT, 4>* x1) {
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  float4 d0 = float4(0.0f);
  float4 d1 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uint32_t w = ws[wi];
    const float4 w0 = float4(
        float((w >> 0u) & 15u), float((w >> 4u) & 15u),
        float((w >> 8u) & 15u), float((w >> 12u) & 15u));
    d0 = fma(w0, float4(x0[wi * 2u + 0u]), d0);
    d1 = fma(w0, float4(x1[wi * 2u + 0u]), d1);
    const float4 w1 = float4(
        float((w >> 16u) & 15u), float((w >> 20u) & 15u),
        float((w >> 24u) & 15u), float((w >> 28u) & 15u));
    d0 = fma(w1, float4(x0[wi * 2u + 1u]), d0);
    d1 = fma(w1, float4(x1[wi * 2u + 1u]), d1);
  }
  return float2((d0.x + d0.y) + (d0.z + d0.w), (d1.x + d1.y) + (d1.z + d1.w));
}
""" if need_aff4 else ""

    aff8_hdr = """
#if MTPLX_HAS_METAL4_MPP
inline void mtplx_p_unpack_aff8_32_half(uint4 p0, uint4 p1, half sc, half bi, threadgroup half* dst) {
  threadgroup uint4* d8 = reinterpret_cast<threadgroup uint4*>(dst);
  const half4 sc4 = half4(sc);
  const half4 bi4 = half4(bi);
  d8[0] = uint4(as_type<uint2>(fma(half4(as_type<uchar4>(p0.x)), sc4, bi4)),
                as_type<uint2>(fma(half4(as_type<uchar4>(p0.y)), sc4, bi4)));
  d8[1] = uint4(as_type<uint2>(fma(half4(as_type<uchar4>(p0.z)), sc4, bi4)),
                as_type<uint2>(fma(half4(as_type<uchar4>(p0.w)), sc4, bi4)));
  d8[2] = uint4(as_type<uint2>(fma(half4(as_type<uchar4>(p1.x)), sc4, bi4)),
                as_type<uint2>(fma(half4(as_type<uchar4>(p1.y)), sc4, bi4)));
  d8[3] = uint4(as_type<uint2>(fma(half4(as_type<uchar4>(p1.z)), sc4, bi4)),
                as_type<uint2>(fma(half4(as_type<uchar4>(p1.w)), sc4, bi4)));
}

inline void mtplx_p_unpack_aff8_32_bfloat(
    uint4 p0, uint4 p1, float sc, float bi, threadgroup bfloat* dst) {
  threadgroup uint4* d8 = reinterpret_cast<threadgroup uint4*>(dst);
  const float4 sc4 = float4(sc);
  const float4 bi4 = float4(bi);
  d8[0] = uint4(as_type<uint2>(vec<bfloat, 4>(fma(float4(as_type<uchar4>(p0.x)), sc4, bi4))),
                as_type<uint2>(vec<bfloat, 4>(fma(float4(as_type<uchar4>(p0.y)), sc4, bi4))));
  d8[1] = uint4(as_type<uint2>(vec<bfloat, 4>(fma(float4(as_type<uchar4>(p0.z)), sc4, bi4))),
                as_type<uint2>(vec<bfloat, 4>(fma(float4(as_type<uchar4>(p0.w)), sc4, bi4))));
  d8[2] = uint4(as_type<uint2>(vec<bfloat, 4>(fma(float4(as_type<uchar4>(p1.x)), sc4, bi4))),
                as_type<uint2>(vec<bfloat, 4>(fma(float4(as_type<uchar4>(p1.y)), sc4, bi4))));
  d8[3] = uint4(as_type<uint2>(vec<bfloat, 4>(fma(float4(as_type<uchar4>(p1.z)), sc4, bi4))),
                as_type<uint2>(vec<bfloat, 4>(fma(float4(as_type<uchar4>(p1.w)), sc4, bi4))));
}
#endif

template <typename XT>
inline float mtplx_p_dot_aff8_32_1r(uint4 p0, uint4 p1, const thread vec<XT, 4>* x0) {
  const uint32_t ws[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  float4 d0 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 8u; ++wi) {
    d0 = fma(float4(as_type<uchar4>(ws[wi])), float4(x0[wi]), d0);
  }
  return (d0.x + d0.y) + (d0.z + d0.w);
}

template <typename XT>
inline float2 mtplx_p_dot_aff8_32_2r(
    uint4 p0,
    uint4 p1,
    const thread vec<XT, 4>* x0,
    const thread vec<XT, 4>* x1) {
  const uint32_t ws[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  float4 d0 = float4(0.0f);
  float4 d1 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 8u; ++wi) {
    const float4 q = float4(as_type<uchar4>(ws[wi]));
    d0 = fma(q, float4(x0[wi]), d0);
    d1 = fma(q, float4(x1[wi]), d1);
  }
  return float2((d0.x + d0.y) + (d0.z + d0.w), (d1.x + d1.y) + (d1.z + d1.w));
}
""" if need_aff8 else ""

    fwht_hdr = """
constant constexpr float kPlutInvSqrt32 = 0.17677669529663687f;

inline float mtplx_p_fwht32_lane(float v, uint lane) {
  #pragma clang loop unroll(full)
  for (uint step = 0u; step < 5u; ++step) {
    const uint mask = 1u << step;
    const float peer = simd_shuffle_xor(v, ushort(mask));
    v = ((lane & mask) != 0u) ? (peer - v) : (v + peer);
  }
  return v * kPlutInvSqrt32;
}
""" if need_fwht else ""

    clamp_hdr = """
inline half mtplx_p_f32_to_half_clamped(float v) {
  const bool fin = (as_type<uint32_t>(v) & 0x7FFFFFFFu) < 0x7F800000u;
  return half(fin ? clamp(v, -65504.0f, 65504.0f) : v);
}
""" if need_clamp_half else ""

    x32_half_hdr = """
inline void mtplx_p_load_x32(const device half* ptr, thread half4* dst) {
  const device uint4* p8 = reinterpret_cast<const device uint4*>(ptr);
  #pragma clang loop unroll(full)
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint4 v = p8[i];
    dst[i * 2u + 0u] = as_type<half4>(v.xy);
    dst[i * 2u + 1u] = as_type<half4>(v.zw);
  }
}
#if MTPLX_HAS_COHERENT_DEV
inline void mtplx_p_load_x32_coh(const device coherent(device) half* ptr, thread half4* dst) {
  const device coherent(device) uint4* p8 = reinterpret_cast<const device coherent(device) uint4*>(ptr);
  #pragma clang loop unroll(full)
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint4 v = p8[i];
    dst[i * 2u + 0u] = as_type<half4>(v.xy);
    dst[i * 2u + 1u] = as_type<half4>(v.zw);
  }
}
#else
inline void mtplx_p_load_x32_coh(const device half* ptr, thread half4* dst) {
  mtplx_p_load_x32(ptr, dst);
}
#endif
""" if need_load_half else ""

    x32_bf_hdr = """
inline void mtplx_p_load_x32(const device bfloat* ptr, thread vec<bfloat, 4>* dst) {
  const device uint4* p8 = reinterpret_cast<const device uint4*>(ptr);
  #pragma clang loop unroll(full)
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint4 v = p8[i];
    dst[i * 2u + 0u] = as_type<vec<bfloat, 4>>(v.xy);
    dst[i * 2u + 1u] = as_type<vec<bfloat, 4>>(v.zw);
  }
}
#if MTPLX_HAS_COHERENT_DEV
inline void mtplx_p_load_x32_coh(const device coherent(device) bfloat* ptr, thread vec<bfloat, 4>* dst) {
  const device coherent(device) uint4* p8 = reinterpret_cast<const device coherent(device) uint4*>(ptr);
  #pragma clang loop unroll(full)
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint4 v = p8[i];
    dst[i * 2u + 0u] = as_type<vec<bfloat, 4>>(v.xy);
    dst[i * 2u + 1u] = as_type<vec<bfloat, 4>>(v.zw);
  }
}
#else
inline void mtplx_p_load_x32_coh(const device bfloat* ptr, thread vec<bfloat, 4>* dst) {
  mtplx_p_load_x32(ptr, dst);
}
#endif
""" if need_load_bf else ""

    # Col-dot helper configs
    _, h_lpc_sh, h_lpc_mk, h_kstep, h_cpar, h_pcnt, h_red, h_kmult = _plut_col_lpc(h)
    _, i_lpc_sh, i_lpc_mk, i_kstep, i_cpar, i_pcnt, i_red, i_kmult = _plut_col_lpc(ni)
    h_acc0 = ", ".join(["0.0f"] * h_pcnt)
    i_acc0 = ", ".join(["0.0f"] * i_pcnt)
    h_guard_o = "" if h_kmult else "if (k < P_HIDDEN) {"
    h_guard_c = "" if h_kmult else "}"
    i_guard_o = "" if i_kmult else "if (k < P_INTER) {"
    i_guard_c = "" if i_kmult else "}"

    # Router helper (16 rows/tile; NAX 4-SG K-split for M >= 3, hoisted col-dot for M <= 2 / M3.2)
    rt_g_sh = 5 if rtg == 32 else 6
    rt_packed_k = (h * rtb) // 32
    rt_num_grp = h // rtg
    rt_b_ptr, rt_w_decl, rt_w_init, rt_w_next, rt_w_unpack = _plut_nax_snippets(
        "affine",
        rtb,
        rtg,
        is_bf16,
        stream_t,
        f"&tg.{sh_w_mem}[sg][ls_w][lr_w * 32u]",
        biases_name="router_b",
        num_grp_sym="RT_NUM_GRP",
        exp_s_expr="0ull",
        s_init_expr="sg * 2u",
    )
    rt_col_2r = _plut_col_hoisted_body(
        mode="affine",
        bits=rtb,
        p_cnt=h_pcnt,
        c_par=h_cpar,
        k_mult_step=h_kmult,
        k_sym="P_HIDDEN",
        packed_k_sym="RT_PACKED_K",
        num_grp_sym="RT_NUM_GRP",
        w_name="router_w",
        s_name="router_s",
        b_name="router_b",
        exp_w_expr="0ull",
        exp_s_expr="0ull",
        col_base_expr="uint64_t(row_base)",
        two_rows=True,
    )
    rt_col_1r = _plut_col_hoisted_body(
        mode="affine",
        bits=rtb,
        p_cnt=h_pcnt,
        c_par=h_cpar,
        k_mult_step=h_kmult,
        k_sym="P_HIDDEN",
        packed_k_sym="RT_PACKED_K",
        num_grp_sym="RT_NUM_GRP",
        w_name="router_w",
        s_name="router_s",
        b_name="router_b",
        exp_w_expr="0ull",
        exp_s_expr="0ull",
        col_base_expr="uint64_t(row_base)",
        two_rows=False,
    )
    if has_shared:
        sg_g_sh = 5 if sgg == 32 else 6
        if sgb == 4:
            sg_dot_block = """
          const uint4 wp = *reinterpret_cast<const device uint4*>(sgate_w + uint64_t(k >> 3u));
          const float dw = mtplx_p_dot_aff4_32_1r(wp, xv);"""
        else:
            sg_dot_block = """
          const device uint4* wptr = reinterpret_cast<const device uint4*>(sgate_w + uint64_t(k >> 2u));
          const float dw = mtplx_p_dot_aff8_32_1r(wptr[0], wptr[1], xv);"""
        sgate_helper = f"""
template <typename ScPtr, typename BiPtr>
inline void mtplx_p_sgate_sg0(
    const device {stream_t}* flat_x,
    const device uint32_t* sgate_w,
    ScPtr sgate_s,
    BiPtr sgate_b,
    device MTPLX_COH {stream_t}* shared_logits,
    uint lane) {{
  for (uint32_t r = 0u; r < P_ROWS; ++r) {{
    float acc = 0.0f;
    const device {stream_t}* xr = flat_x + uint64_t(r) * uint64_t(P_HIDDEN);
    for (uint32_t k0 = 0u; k0 < P_HIDDEN; k0 += 1024u) {{
      const uint32_t k = k0 + lane * 32u;
      if (k < P_HIDDEN) {{
        vec<{stream_t}, 4> xv[8];
        mtplx_p_load_x32(xr + k, xv);
        const float xs = mtplx_p_sum_x32(xv);
        const uint32_t grp = k >> {sg_g_sh}u;
        const float sc = float(sgate_s[grp]);
        const float bi = float(sgate_b[grp]);
        {sg_dot_block}
        acc = fma(sc, dw, fma(bi, xs, acc));
      }}
    }}
    acc = simd_sum(acc);
    if (lane == 0u) {{
      shared_logits[r] = {stream_t}(acc);
    }}
  }}
}}
"""
    else:
        sgate_helper = ""

    rt_scalar_fn = f"""
inline void mtplx_p_router_scalar(
    const device {stream_t}* flat_x,
    const device uint32_t* router_w,
    const device {stream_t}* router_s,
    const device {stream_t}* router_b,
    device MTPLX_COH {stream_t}* logits,
    uint32_t row_base,
    uint sg,
    uint lane) {{
  const uint32_t lane_col = lane >> {h_lpc_sh}u;
  const uint32_t lane_sub = lane & {h_lpc_mk}u;
  const uint32_t sub_k = lane_sub * 32u;
  for (uint32_t rb = sg * 2u; rb < P_ROWS; rb += 8u) {{
    if (rb + 1u < P_ROWS) {{
      float acc0[{h_pcnt}] = {{{h_acc0}}};
      float acc1[{h_pcnt}] = {{{h_acc0}}};
      const device {stream_t}* xr0 = flat_x + uint64_t(rb) * uint64_t(P_HIDDEN);
      const device {stream_t}* xr1 = flat_x + uint64_t(rb + 1u) * uint64_t(P_HIDDEN);
      for (uint32_t k0 = 0u; k0 < P_HIDDEN; k0 += {h_kstep}u) {{
        const uint32_t k = k0 + sub_k;
        {h_guard_o}
        const uint32_t grp = k >> {rt_g_sh}u;
        vec<{stream_t}, 4> x0[8];
        vec<{stream_t}, 4> x1[8];
        mtplx_p_load_x32(xr0 + k, x0);
        mtplx_p_load_x32(xr1 + k, x1);
        const float xs0 = mtplx_p_sum_x32(x0);
        const float xs1 = mtplx_p_sum_x32(x1);
{rt_col_2r}
        {h_guard_c}
      }}
      #pragma clang loop unroll(full)
      for (uint32_t p = 0u; p < {h_pcnt}u; ++p) {{
        acc0[p] = {h_red}(acc0[p]);
        acc1[p] = {h_red}(acc1[p]);
      }}
      if (lane_sub == 0u) {{
        #pragma clang loop unroll(full)
        for (uint32_t p = 0u; p < {h_pcnt}u; ++p) {{
          const uint32_t oc = row_base + p * {h_cpar}u + lane_col;
          logits[uint64_t(rb) * uint64_t(P_EXPERTS) + oc] = {stream_t}(acc0[p]);
          logits[uint64_t(rb + 1u) * uint64_t(P_EXPERTS) + oc] = {stream_t}(acc1[p]);
        }}
      }}
    }} else {{
      float acc[{h_pcnt}] = {{{h_acc0}}};
      const device {stream_t}* xr0 = flat_x + uint64_t(rb) * uint64_t(P_HIDDEN);
      for (uint32_t k0 = 0u; k0 < P_HIDDEN; k0 += {h_kstep}u) {{
        const uint32_t k = k0 + sub_k;
        {h_guard_o}
        const uint32_t grp = k >> {rt_g_sh}u;
        vec<{stream_t}, 4> x0[8];
        mtplx_p_load_x32(xr0 + k, x0);
        const float xs0 = mtplx_p_sum_x32(x0);
{rt_col_1r}
        {h_guard_c}
      }}
      #pragma clang loop unroll(full)
      for (uint32_t p = 0u; p < {h_pcnt}u; ++p) {{
        acc[p] = {h_red}(acc[p]);
      }}
      if (lane_sub == 0u) {{
        #pragma clang loop unroll(full)
        for (uint32_t p = 0u; p < {h_pcnt}u; ++p) {{
          const uint32_t oc = row_base + p * {h_cpar}u + lane_col;
          logits[uint64_t(rb) * uint64_t(P_EXPERTS) + oc] = {stream_t}(acc[p]);
        }}
      }}
    }}
  }}
}}
"""
    if m >= 3:
        rt_nax_fn = f"""
#if MTPLX_HAS_METAL4_MPP
inline void mtplx_p_router_tile(
    const device {stream_t}* flat_x,
    const device uint32_t* router_w,
    const device {stream_t}* router_s,
    const device {stream_t}* router_b,
    device MTPLX_COH {stream_t}* logits,
    threadgroup TgPersistentLut4& tg,
    uint32_t row_base,
    uint tid,
    uint sg,
    uint lane) {{
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      int(P_TILE_R), 16, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;
  auto tA = tensor<device {stream_t}, dextents<int, 2>, tensor_inline>(
      const_cast<device {stream_t}*>(flat_x),
      dextents<int, 2>{{int(P_HIDDEN), int(P_ROWS)}},
      array<int, 2>{{1, int(P_HIDDEN)}});
  tensor<threadgroup {stream_t}, extents<int, 32, 16>, tensor_inline> tB0(
      &tg.{sh_w_mem}[sg][0][0], extents<int, 32, 16>());
  tensor<threadgroup {stream_t}, extents<int, 32, 16>, tensor_inline> tB1(
      &tg.{sh_w_mem}[sg][1][0], extents<int, 32, 16>());
  auto a_init = tA.slice<32, {slice_r}>(0, 0);
  auto acc = mm.template get_destination_cooperative_tensor<decltype(a_init), decltype(tB0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      acc[i] = 0.0f;
    }}
  }}
  const uint32_t lr_w = lane >> 1u;
  const uint32_t ls_w = lane & 1u;
  const uint64_t col_l = uint64_t(row_base + lr_w);
  const device uint32_t* w_row = router_w + col_l * uint64_t(RT_PACKED_K);
  const device {stream_t}* s_row = router_s + col_l * uint64_t(RT_NUM_GRP);
  {rt_b_ptr}
  {rt_w_decl}
  if (sg * 2u < H_K_STEPS) {{
    {rt_w_init}
    for (uint32_t s = sg * 2u; s < H_K_STEPS; s += 8u) {{
      {rt_w_unpack}
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint32_t s_next = s + 8u;
      if (s_next < H_K_STEPS) {{
        {rt_w_next}
      }}
      auto a_s0 = tA.slice<32, {slice_r}>(int(s * 32u), 0);
      auto a_s1 = tA.slice<32, {slice_r}>(int((s + 1u) * 32u), 0);
      mm.run(a_s0, tB0, acc);
      mm.run(a_s1, tB1, acc);
      if (s_next < H_K_STEPS) {{
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }}
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      const auto coord = acc.get_multidimensional_index(i);
      const uint32_t lr = uint32_t(coord[1]);
      if (lr < P_ROWS) {{
        tg.rt_park[sg][lr * 16u + uint32_t(coord[0])] = acc[i];
      }}
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint32_t idx = tid; idx < P_ROWS * 16u; idx += {PERSISTENT_LUT4_THREADS}u) {{
    const uint32_t r = idx >> 4u;
    const uint32_t lc = idx & 15u;
    const float sum = (tg.rt_park[0][idx] + tg.rt_park[1][idx])
                    + (tg.rt_park[2][idx] + tg.rt_park[3][idx]);
    logits[uint64_t(r) * uint64_t(P_EXPERTS) + uint64_t(row_base + lc)] = {stream_t}(sum);
  }}
}}
#else
{rt_scalar_fn}
#endif
"""
    else:
        rt_nax_fn = rt_scalar_fn

    # Shared expert gate+up (32 cols/tile) and down (64 cols/tile)
    if has_shared:
        _, si_lpc_sh, si_lpc_mk, si_kstep, si_cpar, si_pcnt, si_red, si_kmult = _plut_col_lpc(si)
        si_acc0 = ", ".join(["0.0f"] * si_pcnt)
        si_guard_o = "" if si_kmult else "if (k < P_SHARED_INTER) {"
        si_guard_c = "" if si_kmult else "}"
        sh_g_sh = 5 if sg_sz == 32 else 6
        sgu_packed_k = (h * sb) // 32
        sgu_num_grp = h // sg_sz
        sdn_packed_k = (si * sb) // 32
        sdn_num_grp = si // sg_sz
        sgu_b_ptr, sgu_w_decl, sgu_w_init, sgu_w_next, sgu_w_unpack = _plut_nax_snippets(
            "affine",
            sb,
            sg_sz,
            is_bf16,
            stream_t,
            f"&tg.{sh_w_mem}[sg][ls_w][lr_w * 32u]",
            biases_name="sgu_b",
            num_grp_sym="SGU_NUM_GRP",
            exp_s_expr="0ull",
        )
        sdn_b_ptr, sdn_w_decl, sdn_w_init, sdn_w_next, sdn_w_unpack = _plut_nax_snippets(
            "affine",
            sb,
            sg_sz,
            is_bf16,
            stream_t,
            f"&tg.{sh_w_mem}[sg][ls_w][lr_w * 32u]",
            biases_name="sdn_b",
            num_grp_sym="SDN_NUM_GRP",
            exp_s_expr="0ull",
        )
        sgu_col_2r = _plut_col_hoisted_body(
            mode="affine",
            bits=sb,
            p_cnt=h_pcnt,
            c_par=h_cpar,
            k_mult_step=h_kmult,
            k_sym="P_HIDDEN",
            packed_k_sym="SGU_PACKED_K",
            num_grp_sym="SGU_NUM_GRP",
            w_name="sgu_w",
            s_name="sgu_s",
            b_name="sgu_b",
            exp_w_expr="0ull",
            exp_s_expr="0ull",
            col_base_expr="branch_col_base",
            two_rows=True,
        )
        sgu_col_1r = _plut_col_hoisted_body(
            mode="affine",
            bits=sb,
            p_cnt=h_pcnt,
            c_par=h_cpar,
            k_mult_step=h_kmult,
            k_sym="P_HIDDEN",
            packed_k_sym="SGU_PACKED_K",
            num_grp_sym="SGU_NUM_GRP",
            w_name="sgu_w",
            s_name="sgu_s",
            b_name="sgu_b",
            exp_w_expr="0ull",
            exp_s_expr="0ull",
            col_base_expr="branch_col_base",
            two_rows=False,
        )
        sdn_col_2r = _plut_col_hoisted_body(
            mode="affine",
            bits=sb,
            p_cnt=si_pcnt,
            c_par=si_cpar,
            k_mult_step=si_kmult,
            k_sym="P_SHARED_INTER",
            packed_k_sym="SDN_PACKED_K",
            num_grp_sym="SDN_NUM_GRP",
            w_name="sdn_w",
            s_name="sdn_s",
            b_name="sdn_b",
            exp_w_expr="0ull",
            exp_s_expr="0ull",
            col_base_expr="uint64_t(sg_col_base)",
            two_rows=True,
        )
        sdn_col_1r = _plut_col_hoisted_body(
            mode="affine",
            bits=sb,
            p_cnt=si_pcnt,
            c_par=si_cpar,
            k_mult_step=si_kmult,
            k_sym="P_SHARED_INTER",
            packed_k_sym="SDN_PACKED_K",
            num_grp_sym="SDN_NUM_GRP",
            w_name="sdn_w",
            s_name="sdn_s",
            b_name="sdn_b",
            exp_w_expr="0ull",
            exp_s_expr="0ull",
            col_base_expr="uint64_t(sg_col_base)",
            two_rows=False,
        )
        sgu_scalar_fn = f"""
inline void mtplx_p_sgu_scalar(
    const device {stream_t}* flat_x,
    const device uint32_t* sgu_w,
    const device {stream_t}* sgu_s,
    const device {stream_t}* sgu_b,
    device MTPLX_COH {stream_t}* shared_h,
    threadgroup float* park_base,
    uint32_t n_base,
    uint sg,
    uint lane) {{
  const uint32_t is_up = sg & 1u;
  const uint32_t sub_off = (sg >> 1u) * 16u;
  const uint64_t branch_col_base = (is_up == 0u ? 0ull : uint64_t(P_SHARED_INTER)) + uint64_t(n_base + sub_off);
  const uint32_t lane_col = lane >> {h_lpc_sh}u;
  const uint32_t lane_sub = lane & {h_lpc_mk}u;
  const uint32_t sub_k = lane_sub * 32u;
  threadgroup float* my_park = park_base + is_up * 64u;
  for (uint32_t rb = 0u; rb < P_ROWS; rb += 2u) {{
    if (rb + 1u < P_ROWS) {{
      float acc0[{h_pcnt}] = {{{h_acc0}}};
      float acc1[{h_pcnt}] = {{{h_acc0}}};
      const device {stream_t}* xr0 = flat_x + uint64_t(rb) * uint64_t(P_HIDDEN);
      const device {stream_t}* xr1 = flat_x + uint64_t(rb + 1u) * uint64_t(P_HIDDEN);
      for (uint32_t k0 = 0u; k0 < P_HIDDEN; k0 += {h_kstep}u) {{
        const uint32_t k = k0 + sub_k;
        {h_guard_o}
        const uint32_t grp = k >> {sh_g_sh}u;
        vec<{stream_t}, 4> x0[8];
        vec<{stream_t}, 4> x1[8];
        mtplx_p_load_x32(xr0 + k, x0);
        mtplx_p_load_x32(xr1 + k, x1);
        const float xs0 = mtplx_p_sum_x32(x0);
        const float xs1 = mtplx_p_sum_x32(x1);
{sgu_col_2r}
        {h_guard_c}
      }}
      #pragma clang loop unroll(full)
      for (uint32_t p = 0u; p < {h_pcnt}u; ++p) {{
        acc0[p] = {h_red}(acc0[p]);
        acc1[p] = {h_red}(acc1[p]);
      }}
      if (lane_sub == 0u) {{
        #pragma clang loop unroll(full)
        for (uint32_t p = 0u; p < {h_pcnt}u; ++p) {{
          const uint32_t lc = sub_off + p * {h_cpar}u + lane_col;
          my_park[lc] = acc0[p];
          my_park[32u + lc] = acc1[p];
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg < 2u) {{
        const float gv = park_base[sg * 32u + lane];
        const float uv = park_base[64u + sg * 32u + lane];
        shared_h[uint64_t(rb + sg) * uint64_t(P_SHARED_INTER) + uint64_t(n_base + lane)] =
            {stream_t}(mtplx_p_silu_f32(gv) * uv);
      }}
    }} else {{
      float acc[{h_pcnt}] = {{{h_acc0}}};
      const device {stream_t}* xr0 = flat_x + uint64_t(rb) * uint64_t(P_HIDDEN);
      for (uint32_t k0 = 0u; k0 < P_HIDDEN; k0 += {h_kstep}u) {{
        const uint32_t k = k0 + sub_k;
        {h_guard_o}
        const uint32_t grp = k >> {sh_g_sh}u;
        vec<{stream_t}, 4> x0[8];
        mtplx_p_load_x32(xr0 + k, x0);
        const float xs0 = mtplx_p_sum_x32(x0);
{sgu_col_1r}
        {h_guard_c}
      }}
      #pragma clang loop unroll(full)
      for (uint32_t p = 0u; p < {h_pcnt}u; ++p) {{
        acc[p] = {h_red}(acc[p]);
      }}
      if (lane_sub == 0u) {{
        #pragma clang loop unroll(full)
        for (uint32_t p = 0u; p < {h_pcnt}u; ++p) {{
          my_park[sub_off + p * {h_cpar}u + lane_col] = acc[p];
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {{
        const float gv = park_base[lane];
        const float uv = park_base[64u + lane];
        shared_h[uint64_t(rb) * uint64_t(P_SHARED_INTER) + uint64_t(n_base + lane)] =
            {stream_t}(mtplx_p_silu_f32(gv) * uv);
      }}
    }}
    if (rb + 2u < P_ROWS) {{
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}
}}
"""
        sdn_scalar_fn = f"""
inline void mtplx_p_sdn_scalar(
    const device MTPLX_COH {stream_t}* shared_h,
    const device uint32_t* sdn_w,
    const device {stream_t}* sdn_s,
    const device {stream_t}* sdn_b,
    device MTPLX_COH {stream_t}* shared_y,
    uint32_t col_base,
    uint sg,
    uint lane) {{
  const uint32_t sg_col_base = col_base + sg * 16u;
  const uint32_t lane_col = lane >> {si_lpc_sh}u;
  const uint32_t lane_sub = lane & {si_lpc_mk}u;
  const uint32_t sub_k = lane_sub * 32u;
  for (uint32_t rb = 0u; rb < P_ROWS; rb += 2u) {{
    if (rb + 1u < P_ROWS) {{
      float acc0[{si_pcnt}] = {{{si_acc0}}};
      float acc1[{si_pcnt}] = {{{si_acc0}}};
      const device MTPLX_COH {stream_t}* hr0 = shared_h + uint64_t(rb) * uint64_t(P_SHARED_INTER);
      const device MTPLX_COH {stream_t}* hr1 = shared_h + uint64_t(rb + 1u) * uint64_t(P_SHARED_INTER);
      for (uint32_t k0 = 0u; k0 < P_SHARED_INTER; k0 += {si_kstep}u) {{
        const uint32_t k = k0 + sub_k;
        {si_guard_o}
        const uint32_t grp = k >> {sh_g_sh}u;
        vec<{stream_t}, 4> x0[8];
        vec<{stream_t}, 4> x1[8];
        mtplx_p_load_x32_coh(hr0 + k, x0);
        mtplx_p_load_x32_coh(hr1 + k, x1);
        const float xs0 = mtplx_p_sum_x32(x0);
        const float xs1 = mtplx_p_sum_x32(x1);
{sdn_col_2r}
        {si_guard_c}
      }}
      #pragma clang loop unroll(full)
      for (uint32_t p = 0u; p < {si_pcnt}u; ++p) {{
        acc0[p] = {si_red}(acc0[p]);
        acc1[p] = {si_red}(acc1[p]);
      }}
      if (lane_sub == 0u) {{
        #pragma clang loop unroll(full)
        for (uint32_t p = 0u; p < {si_pcnt}u; ++p) {{
          const uint32_t oc = sg_col_base + p * {si_cpar}u + lane_col;
          shared_y[uint64_t(rb) * uint64_t(P_HIDDEN) + oc] = {stream_t}(acc0[p]);
          shared_y[uint64_t(rb + 1u) * uint64_t(P_HIDDEN) + oc] = {stream_t}(acc1[p]);
        }}
      }}
    }} else {{
      float acc[{si_pcnt}] = {{{si_acc0}}};
      const device MTPLX_COH {stream_t}* hr0 = shared_h + uint64_t(rb) * uint64_t(P_SHARED_INTER);
      for (uint32_t k0 = 0u; k0 < P_SHARED_INTER; k0 += {si_kstep}u) {{
        const uint32_t k = k0 + sub_k;
        {si_guard_o}
        const uint32_t grp = k >> {sh_g_sh}u;
        vec<{stream_t}, 4> x0[8];
        mtplx_p_load_x32_coh(hr0 + k, x0);
        const float xs0 = mtplx_p_sum_x32(x0);
{sdn_col_1r}
        {si_guard_c}
      }}
      #pragma clang loop unroll(full)
      for (uint32_t p = 0u; p < {si_pcnt}u; ++p) {{
        acc[p] = {si_red}(acc[p]);
      }}
      if (lane_sub == 0u) {{
        #pragma clang loop unroll(full)
        for (uint32_t p = 0u; p < {si_pcnt}u; ++p) {{
          const uint32_t oc = sg_col_base + p * {si_cpar}u + lane_col;
          shared_y[uint64_t(rb) * uint64_t(P_HIDDEN) + oc] = {stream_t}(acc[p]);
        }}
      }}
    }}
  }}
}}
"""
        if m >= 3:
            shared_helpers = f"""
#if MTPLX_HAS_METAL4_MPP
inline void mtplx_p_sgu_tile(
    const device {stream_t}* flat_x,
    const device uint32_t* sgu_w,
    const device {stream_t}* sgu_s,
    const device {stream_t}* sgu_b,
    device MTPLX_COH {stream_t}* shared_h,
    threadgroup TgPersistentLut4& tg,
    uint32_t n_base,
    uint sg,
    uint lane) {{
  const uint32_t is_up = sg & 1u;
  const uint32_t sub_off = (sg >> 1u) * 16u;
  const uint64_t branch_col_base = (is_up == 0u ? 0ull : uint64_t(P_SHARED_INTER)) + uint64_t(n_base + sub_off);
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      int(P_TILE_R), 16, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;
  auto tA = tensor<device {stream_t}, dextents<int, 2>, tensor_inline>(
      const_cast<device {stream_t}*>(flat_x),
      dextents<int, 2>{{int(P_HIDDEN), int(P_ROWS)}},
      array<int, 2>{{1, int(P_HIDDEN)}});
  tensor<threadgroup {stream_t}, extents<int, 32, 16>, tensor_inline> tB0(
      &tg.{sh_w_mem}[sg][0][0], extents<int, 32, 16>());
  tensor<threadgroup {stream_t}, extents<int, 32, 16>, tensor_inline> tB1(
      &tg.{sh_w_mem}[sg][1][0], extents<int, 32, 16>());
  auto a_init = tA.slice<32, {slice_r}>(0, 0);
  auto acc = mm.template get_destination_cooperative_tensor<decltype(a_init), decltype(tB0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      acc[i] = 0.0f;
    }}
  }}
  const uint32_t lr_w = lane >> 1u;
  const uint32_t ls_w = lane & 1u;
  const uint64_t col_l = branch_col_base + uint64_t(lr_w);
  const device uint32_t* w_row = sgu_w + col_l * uint64_t(SGU_PACKED_K);
  const device {stream_t}* s_row = sgu_s + col_l * uint64_t(SGU_NUM_GRP);
  {sgu_b_ptr}
  {sgu_w_decl}
  {sgu_w_init}
  for (uint32_t s = 0u; s < H_K_STEPS; s += 2u) {{
    {sgu_w_unpack}
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint32_t s_next = s + 2u;
    if (s_next < H_K_STEPS) {{
      {sgu_w_next}
    }}
    auto a_s0 = tA.slice<32, {slice_r}>(int(s * 32u), 0);
    auto a_s1 = tA.slice<32, {slice_r}>(int((s + 1u) * 32u), 0);
    mm.run(a_s0, tB0, acc);
    mm.run(a_s1, tB1, acc);
    if (s_next < H_K_STEPS) {{
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      const auto coord = acc.get_multidimensional_index(i);
      const uint32_t lr = uint32_t(coord[1]);
      if (lr < P_ROWS) {{
        tg.park[is_up][lr * 32u + sub_off + uint32_t(coord[0])] = acc[i];
      }}
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint32_t r = sg; r < P_ROWS; r += 4u) {{
    const float gv = tg.park[0][r * 32u + lane];
    const float uv = tg.park[1][r * 32u + lane];
    shared_h[uint64_t(r) * uint64_t(P_SHARED_INTER) + uint64_t(n_base + lane)] =
        {stream_t}(mtplx_p_silu_f32(gv) * uv);
  }}
}}

inline void mtplx_p_sdn_tile(
    device {stream_t}* shared_h_raw,
    const device uint32_t* sdn_w,
    const device {stream_t}* sdn_s,
    const device {stream_t}* sdn_b,
    device MTPLX_COH {stream_t}* shared_y,
    threadgroup TgPersistentLut4& tg,
    uint32_t col_base,
    uint sg,
    uint lane) {{
  const uint32_t sg_col_base = col_base + sg * 16u;
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      int(P_TILE_R), 16, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;
  auto tA = tensor<device {stream_t}, dextents<int, 2>, tensor_inline>(
      shared_h_raw,
      dextents<int, 2>{{int(P_SHARED_INTER), int(P_ROWS)}},
      array<int, 2>{{1, int(P_SHARED_INTER)}});
  tensor<threadgroup {stream_t}, extents<int, 32, 16>, tensor_inline> tB0(
      &tg.{sh_w_mem}[sg][0][0], extents<int, 32, 16>());
  tensor<threadgroup {stream_t}, extents<int, 32, 16>, tensor_inline> tB1(
      &tg.{sh_w_mem}[sg][1][0], extents<int, 32, 16>());
  auto a_init = tA.slice<32, {slice_r}>(0, 0);
  auto acc = mm.template get_destination_cooperative_tensor<decltype(a_init), decltype(tB0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      acc[i] = 0.0f;
    }}
  }}
  const uint32_t lr_w = lane >> 1u;
  const uint32_t ls_w = lane & 1u;
  const uint64_t col_l = uint64_t(sg_col_base + lr_w);
  const device uint32_t* w_row = sdn_w + col_l * uint64_t(SDN_PACKED_K);
  const device {stream_t}* s_row = sdn_s + col_l * uint64_t(SDN_NUM_GRP);
  {sdn_b_ptr}
  {sdn_w_decl}
  {sdn_w_init}
  for (uint32_t s = 0u; s < SI_K_STEPS; s += 2u) {{
    {sdn_w_unpack}
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint32_t s_next = s + 2u;
    if (s_next < SI_K_STEPS) {{
      {sdn_w_next}
    }}
    auto a_s0 = tA.slice<32, {slice_r}>(int(s * 32u), 0);
    auto a_s1 = tA.slice<32, {slice_r}>(int((s + 1u) * 32u), 0);
    mm.run(a_s0, tB0, acc);
    mm.run(a_s1, tB1, acc);
    if (s_next < SI_K_STEPS) {{
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      const auto coord = acc.get_multidimensional_index(i);
      const uint32_t lr = uint32_t(coord[1]);
      if (lr < P_ROWS) {{
        shared_y[uint64_t(lr) * uint64_t(P_HIDDEN) + uint64_t(sg_col_base + uint32_t(coord[0]))] =
            {stream_t}(acc[i]);
      }}
    }}
  }}
}}
#else
{sgu_scalar_fn}
{sdn_scalar_fn}
#endif
"""
        else:
            shared_helpers = sgu_scalar_fn + sdn_scalar_fn
    else:
        sgu_packed_k = 0
        sgu_num_grp = 0
        sdn_packed_k = 0
        sdn_num_grp = 0
        shared_helpers = ""

    # Routed GateUp helpers (32 cols/tile: pair LUT + hoisted uint4 col_dot + NAX c16_u4)
    rgu_g_sh = 5 if rg == 32 else 6
    rgu_packed_k = (h * rb) // 32
    rgu_num_grp = h // rg
    rgu_bias_decl = "" if rgu_is_lut4 else f", const device {rgu_sc_t}* routed_gu_b"
    rgu_bias_call = "" if rgu_is_lut4 else ", routed_gu_b"
    rgu_lut_decl = ", const threadgroup half2* pair_lut" if rgu_is_lut4 else ""
    rgu_lut_call = ", lm4_pair_lut" if rgu_is_lut4 else ""
    rgu_x_ptr_t = f"const device MTPLX_COH {rgu_x_t}*" if need_xrot else f"const device {rgu_x_t}*"
    rgu_x_load_fn = "mtplx_p_load_x32_coh" if need_xrot else "mtplx_p_load_x32"
    rgu_xsum_1r = "" if rgu_is_lut4 else "const float xs0 = mtplx_p_sum_x32(x0);"
    rgu_xsum_2r = (
        ""
        if rgu_is_lut4
        else "const float xs0 = mtplx_p_sum_x32(x0);\n      const float xs1 = mtplx_p_sum_x32(x1);"
    )
    rgu_col_1r = _plut_col_hoisted_body(
        mode=rm,
        bits=rb,
        p_cnt=h_pcnt,
        c_par=h_cpar,
        k_mult_step=h_kmult,
        k_sym="P_HIDDEN",
        packed_k_sym="RGU_PACKED_K",
        num_grp_sym="RGU_NUM_GRP",
        w_name="routed_gu_w",
        s_name="routed_gu_s",
        b_name="routed_gu_b",
        exp_w_expr="exp_w_off",
        exp_s_expr="exp_s_off",
        col_base_expr="branch_col_base",
        two_rows=False,
    )
    rgu_col_2r = _plut_col_hoisted_body(
        mode=rm,
        bits=rb,
        p_cnt=h_pcnt,
        c_par=h_cpar,
        k_mult_step=h_kmult,
        k_sym="P_HIDDEN",
        packed_k_sym="RGU_PACKED_K",
        num_grp_sym="RGU_NUM_GRP",
        w_name="routed_gu_w",
        s_name="routed_gu_s",
        b_name="routed_gu_b",
        exp_w_expr="exp_w_off",
        exp_s_expr="exp_s_off",
        col_base_expr="branch_col_base",
        two_rows=True,
    )
    rgu_b_ptr, rgu_w_decl, rgu_w_init, rgu_w_next, rgu_w_unpack = _plut_nax_snippets(
        rm,
        rb,
        rg,
        rgu_stage_bf16,
        rgu_sc_t,
        f"&tg.{rgu_w_mem}[sg][ls_w][lr_w * 32u]",
        biases_name="routed_gu_b",
        num_grp_sym="RGU_NUM_GRP",
        exp_s_expr="exp_s_off",
    )
    h_cast_expr = "mtplx_p_f32_to_half_clamped(hv)" if clamp_h_out else f"{h_t}(hv)"
    dn_sign_load = "const float sign_v = float(dn_signs[n_base + lane]);" if use_dn_signs else ""
    dn_h32_apply = (
        "hv = mtplx_p_fwht32_lane(hv" + (" * sign_v" if use_dn_signs else "") + ", lane);"
        if use_dn_h32
        else ""
    )

    # Routed Down helpers (64 cols/tile, 4 independent SGs x 16 cols -> disjoint slot_buf)
    rdn_g_sh = 5 if dg == 32 else 6
    rdn_packed_k = (ni * db) // 32
    rdn_num_grp = ni // dg
    rdn_bias_decl = "" if rdn_is_lut4 else f", const device {rdn_sc_t}* routed_dn_b"
    rdn_bias_call = "" if rdn_is_lut4 else ", routed_dn_b"
    rdn_lut_decl = ", const threadgroup half2* pair_lut" if rdn_is_lut4 else ""
    rdn_lut_call = ", lm4_pair_lut" if rdn_is_lut4 else ""
    rdn_xsum_1r = "" if rdn_is_lut4 else "const float xs0 = mtplx_p_sum_x32(x0);"
    rdn_xsum_2r = (
        ""
        if rdn_is_lut4
        else "const float xs0 = mtplx_p_sum_x32(x0);\n      const float xs1 = mtplx_p_sum_x32(x1);"
    )
    rdn_col_1r = _plut_col_hoisted_body(
        mode=dm,
        bits=db,
        p_cnt=i_pcnt,
        c_par=i_cpar,
        k_mult_step=i_kmult,
        k_sym="P_INTER",
        packed_k_sym="RDN_PACKED_K",
        num_grp_sym="RDN_NUM_GRP",
        w_name="routed_dn_w",
        s_name="routed_dn_s",
        b_name="routed_dn_b",
        exp_w_expr="exp_w_off",
        exp_s_expr="exp_s_off",
        col_base_expr="uint64_t(sg_col_base)",
        two_rows=False,
    )
    rdn_col_2r = _plut_col_hoisted_body(
        mode=dm,
        bits=db,
        p_cnt=i_pcnt,
        c_par=i_cpar,
        k_mult_step=i_kmult,
        k_sym="P_INTER",
        packed_k_sym="RDN_PACKED_K",
        num_grp_sym="RDN_NUM_GRP",
        w_name="routed_dn_w",
        s_name="routed_dn_s",
        b_name="routed_dn_b",
        exp_w_expr="exp_w_off",
        exp_s_expr="exp_s_off",
        col_base_expr="uint64_t(sg_col_base)",
        two_rows=True,
    )
    rdn_b_ptr, rdn_w_decl, rdn_w_init, rdn_w_next, rdn_w_unpack = _plut_nax_snippets(
        dm,
        db,
        dg,
        rdn_stage_bf16,
        rdn_sc_t,
        f"&tg.{rdn_w_mem}[sg][ls_w][lr_w * 32u]",
        biases_name="routed_dn_b",
        num_grp_sym="RDN_NUM_GRP",
        exp_s_expr="exp_s_off",
    )

    # Combine deterministic fixed-order reduction
    if tk == 8:
        cmb_sum_code = """const uint64_t bp = uint64_t(r) * uint64_t(P_TOP_K);
    const float s0 = (tile_slot[(bp + 0u) * 64u + lc] + tile_slot[(bp + 1u) * 64u + lc])
                   + (tile_slot[(bp + 2u) * 64u + lc] + tile_slot[(bp + 3u) * 64u + lc]);
    const float s1 = (tile_slot[(bp + 4u) * 64u + lc] + tile_slot[(bp + 5u) * 64u + lc])
                   + (tile_slot[(bp + 6u) * 64u + lc] + tile_slot[(bp + 7u) * 64u + lc]);
    float sum = s0 + s1;"""
    else:
        cmb_sum_code = """const uint64_t bp = uint64_t(r) * uint64_t(P_TOP_K);
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint32_t ks = 0u; ks < P_TOP_K; ++ks) {
      sum += tile_slot[(bp + ks) * 64u + lc];
    }"""

    cmb_sh_param = (
        f", const device MTPLX_COH {stream_t}* shared_y, const device MTPLX_COH {stream_t}* shared_factor"
        if has_shared
        else ""
    )
    cmb_sh_call = ", shared_y, shared_factor" if has_shared else ""
    cmb_sh_add = (
        "sum += float(shared_factor[r]) * float(shared_y[uint64_t(r) * uint64_t(P_HIDDEN) + col]);"
        if has_shared
        else ""
    )
    cmb_res_param = (
        f", const device {stream_t}* hyper, const device {stream_t}* inject"
        if has_residual
        else ""
    )
    cmb_res_call = ", hyper, inject" if has_residual else ""
    if has_residual:
        cmb_store = f"""
    #pragma clang loop unroll(full)
    for (uint32_t stream = 0u; stream < {hc}u; ++stream) {{
      const uint64_t h_idx = (uint64_t(r) * {hc}u + uint64_t(stream)) * uint64_t(P_HIDDEN) + col;
      const float prod = float(block_out) * float(inject[r * {hc}u + stream]);
      output[h_idx] = {stream_t}(float(hyper[h_idx]) + prod);
    }}"""
    else:
        cmb_store = """
    output[uint64_t(r) * uint64_t(P_HIDDEN) + col] = block_out;"""

    renorm_code = """
        float total = 0.0f;
        #pragma clang loop unroll(full)
        for (uint32_t j = 0u; j < P_TOP_K; ++j) {
          total += tg.csr.kept[j];
        }
        const float inv_t = (total > 0.0f) ? (1.0f / total) : (1.0f / float(P_TOP_K));
        #pragma clang loop unroll(full)
        for (uint32_t j = 0u; j < P_TOP_K; ++j) {
          expert_ids[r * P_TOP_K + j] = tg.csr.winners[j];
          route_scores[r * P_TOP_K + j] = (total > 0.0f) ? STREAM_T(tg.csr.kept[j] * inv_t) : STREAM_T(inv_t);
        }""" if norm_topk else """
        #pragma clang loop unroll(full)
        for (uint32_t j = 0u; j < P_TOP_K; ++j) {
          expert_ids[r * P_TOP_K + j] = tg.csr.winners[j];
          route_scores[r * P_TOP_K + j] = STREAM_T(tg.csr.kept[j]);
        }"""

    csr_sh_param = (
        f", const device MTPLX_COH {stream_t}* shared_logits, device MTPLX_COH {stream_t}* shared_factor"
        if has_shared
        else ""
    )
    csr_sh_call = ", shared_logits, shared_factor" if has_shared else ""
    csr_sf_write = (
        f"""const float sgl = float(shared_logits[r]);
        shared_factor[r] = {stream_t}((sgl < -88.0f) ? 0.0f : (1.0f / (1.0f + metal::precise::exp(-sgl))));"""
        if has_shared
        else ""
    )

    lut_static_bytes = PERSISTENT_LUT4_PAIR_LUT_BYTES if has_any_lut4 else 0
    sum_x32_hdr = """
template <typename XT>
inline float mtplx_p_sum_x32(const thread vec<XT, 4>* xv) {
  float4 s = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t i = 0u; i < 8u; ++i) {
    s += float4(xv[i]);
  }
  return (s.x + s.y) + (s.z + s.w);
}
""" if (need_aff4 or need_aff8) else ""

    header = f"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>
#include <metal_compute>

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#define MTPLX_HAS_METAL4_MPP 1
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#else
#define MTPLX_HAS_METAL4_MPP 0
#endif

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 320)
#define MTPLX_HAS_COHERENT_DEV 1
#define MTPLX_COH coherent(device)
#else
#define MTPLX_HAS_COHERENT_DEV 0
#define MTPLX_COH
#endif

#if !{int(bool(force_m26_sync))} && defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
#define MTPLX_PLUT_PARTIAL_ORDER 1
#else
#define MTPLX_PLUT_PARTIAL_ORDER 0
#endif

#if !{int(bool(force_m26_sync))} && defined(__HAVE_YIELD_SIMDGROUP__)
#define MTPLX_PLUT_USE_YIELD 1
#else
#define MTPLX_PLUT_USE_YIELD 0
#endif

using namespace metal;
using STREAM_T = {stream_t};

{stream_load_metal_header(stream_hint)}

constant constexpr uint32_t P_ROWS = {m}u;
constant constexpr uint32_t P_HIDDEN = {h}u;
constant constexpr uint32_t P_INTER = {ni}u;
{"constant constexpr uint32_t P_SHARED_INTER = " + str(si) + "u;" if has_shared else ""}
constant constexpr uint32_t P_EXPERTS = {e}u;
constant constexpr uint32_t P_TOP_K = {tk}u;
constant constexpr uint32_t P_PAIRS = {pairs}u;
#if MTPLX_HAS_METAL4_MPP
constant constexpr uint32_t P_TILE_R = {tile_r}u;
constant constexpr uint32_t H_K_STEPS = {h // 32}u;
constant constexpr uint32_t I_K_STEPS = {ni // 32}u;
{"constant constexpr uint32_t SI_K_STEPS = " + str(si // 32) + "u;" if (has_shared and m >= 3) else ""}
constant constexpr uint32_t COLUMN_MAX_ROWS = {cm}u;
#else
{"constant constexpr uint32_t H_K_STEPS = " + str(h // 32) + "u;" if need_xrot else ""}
#endif
constant constexpr uint32_t RT_PACKED_K = {rt_packed_k}u;
constant constexpr uint32_t RT_NUM_GRP = {rt_num_grp}u;
{"constant constexpr uint32_t SGU_PACKED_K = " + str(sgu_packed_k) + "u;" if has_shared else ""}
{"constant constexpr uint32_t SGU_NUM_GRP = " + str(sgu_num_grp) + "u;" if has_shared else ""}
{"constant constexpr uint32_t SDN_PACKED_K = " + str(sdn_packed_k) + "u;" if has_shared else ""}
{"constant constexpr uint32_t SDN_NUM_GRP = " + str(sdn_num_grp) + "u;" if has_shared else ""}
constant constexpr uint32_t RGU_PACKED_K = {rgu_packed_k}u;
constant constexpr uint32_t RGU_NUM_GRP = {rgu_num_grp}u;
constant constexpr uint32_t RDN_PACKED_K = {rdn_packed_k}u;
constant constexpr uint32_t RDN_NUM_GRP = {rdn_num_grp}u;
constant constexpr uint32_t RT_TILES = {rt_tiles}u;
{"constant constexpr uint32_t SGU_COL_TILES = " + str(sgu_tiles) + "u;" if has_shared else ""}
constant constexpr uint32_t RT_XR_TOTAL = {rt_xr_total}u;
constant constexpr uint32_t STAGE0_TOTAL = {stage0_total}u;
constant constexpr uint32_t GU_COL_TILES = {gu_col_tiles}u;
constant constexpr uint32_t DN_COL_TILES = {dn_col_tiles}u;
constant constexpr uint32_t DN_STEP = {dn_step}u;
constant constexpr uint32_t MASK_WORDS = {mask_words}u;
constant constexpr uint32_t MAX_IDLE_SPINS = {spins}u;

constant constexpr uint32_t TASK_EXIT = 0u;
constant constexpr uint32_t TASK_ROUTER = 1u;
constant constexpr uint32_t TASK_XROT = 2u;
constant constexpr uint32_t TASK_SGU = 3u;
constant constexpr uint32_t TASK_RGU = 4u;
constant constexpr uint32_t TASK_SDN = 5u;
constant constexpr uint32_t TASK_RDN = 6u;

struct alignas(64) PlutAtomicLine {{
  atomic_uint value;
  uint32_t pad[15];
}};

struct PlutSync {{
  PlutAtomicLine stage0_queue;
  PlutAtomicLine rt_xr_done;
  PlutAtomicLine sgu_done;
  PlutAtomicLine gu_ready;
  PlutAtomicLine sdn_ready;
  PlutAtomicLine gu_queue;
  PlutAtomicLine sdn_queue;
  PlutAtomicLine num_unique;
  PlutAtomicLine valid_nu;
  PlutAtomicLine total_gu_tiles;
  PlutAtomicLine cmb_done;
  PlutAtomicLine all_done;
  PlutAtomicLine dn_ready_mask[{PERSISTENT_LUT4_MASK_WORDS}];
}};
static_assert(sizeof(PlutAtomicLine) == 64u, "PlutAtomicLine must span 64 B");
static_assert(
    sizeof(PlutSync) == {(PERSISTENT_LUT4_SYNC_HEADER_SLOTS + PERSISTENT_LUT4_MASK_WORDS) * CACHE_LINE_BYTES}u,
    "PlutSync size mismatch");

struct alignas(16) PlutCsrScratch {{
  float local_max[32];
  float local_norm[32];
  uint32_t row_partial[4];
  uint32_t winners[16];
  float kept[16];
  short exp_to_grp[{PERSISTENT_LUT4_MAX_EXPERTS}];
  uint32_t raw_cnt[{PERSISTENT_LUT4_MAX_PAIRS}];
  uint32_t raw_eid[{PERSISTENT_LUT4_MAX_PAIRS}];
  uint32_t grp_cursor[{PERSISTENT_LUT4_MAX_PAIRS}];
  uint8_t sort_map[{PERSISTENT_LUT4_MAX_PAIRS}];
  uint8_t sort_inv[{PERSISTENT_LUT4_MAX_PAIRS}];
}};
static_assert(sizeof(PlutCsrScratch) == {PERSISTENT_LUT4_CSR_BYTES}u, "PlutCsrScratch byte drift");

#if MTPLX_HAS_METAL4_MPP
union alignas(16) TgPersistentLut4 {{
  half w[4][2][16 * 32];
  bfloat w_bf[4][2][16 * 32];
  float park[2][16 * 32];
  float rt_park[4][16 * 16];
  PlutCsrScratch csr;
}};
static_assert(sizeof(TgPersistentLut4) == {PERSISTENT_LUT4_UNION_M4_BYTES}u, "TgPersistentLut4 size drift");
static_assert(
    sizeof(TgPersistentLut4) + {lut_static_bytes + PERSISTENT_LUT4_SCHED_BYTES}u <= {PERSISTENT_LUT4_MAX_TG_BYTES}u,
    "TgPersistentLut4 exceeds 18 KiB cap");
#else
union alignas(16) TgPersistentLut4 {{
  float park[2][2 * 32];
  PlutCsrScratch csr;
}};
static_assert(sizeof(TgPersistentLut4) == {PERSISTENT_LUT4_CSR_BYTES}u, "TgPersistentLut4 M3.2 size drift");
static_assert(
    sizeof(TgPersistentLut4) + {lut_static_bytes + PERSISTENT_LUT4_SCHED_BYTES}u <= {PERSISTENT_LUT4_MAX_TG_BYTES}u,
    "TgPersistentLut4 M3.2 exceeds 18 KiB cap");
#endif

// Must be called uniformly across all 32 lanes of a simdgroup.
inline void mtplx_p_spin_yield() {{
#if MTPLX_PLUT_USE_YIELD
  if (__metal_supports_family(1011)) {{
    yield_simdgroup(1u);
  }}
#endif
}}

inline void mtplx_p_fence_rel() {{
#if MTPLX_PLUT_PARTIAL_ORDER
  atomic_thread_fence(mem_flags::mem_device, memory_order_release, thread_scope_device);
#elif defined(__HAVE_ATOMIC_FENCE__)
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif
}}

inline void mtplx_p_fence_acq() {{
#if MTPLX_PLUT_PARTIAL_ORDER
  atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
#elif defined(__HAVE_ATOMIC_FENCE__)
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif
}}

inline uint32_t mtplx_p_atomic_load_acq(device atomic_uint* ptr) {{
#if MTPLX_PLUT_PARTIAL_ORDER
  return atomic_load_explicit(ptr, memory_order_acquire, mem_flags::mem_device);
#else
  // fetch_add(0) routes through the L2 coherence point on Apple Silicon Metal 3.2/4.0.
  const uint32_t v = atomic_fetch_add_explicit(ptr, 0u, memory_order_relaxed);
  mtplx_p_fence_acq();
  return v;
#endif
}}

inline void mtplx_p_atomic_store_rel(device atomic_uint* ptr, uint32_t val) {{
#if MTPLX_PLUT_PARTIAL_ORDER
  atomic_store_explicit(ptr, val, memory_order_release, mem_flags::mem_device);
#else
  mtplx_p_fence_rel();
  atomic_store_explicit(ptr, val, memory_order_relaxed);
#endif
}}

inline uint32_t mtplx_p_atomic_add_acq_rel(device atomic_uint* ptr, uint32_t delta) {{
#if MTPLX_PLUT_PARTIAL_ORDER
  return atomic_fetch_add_explicit(ptr, delta, memory_order_acq_rel, mem_flags::mem_device);
#else
  mtplx_p_fence_rel();
  const uint32_t prev = atomic_fetch_add_explicit(ptr, delta, memory_order_relaxed);
  mtplx_p_fence_acq();
  return prev;
#endif
}}

inline void mtplx_p_atomic_or_rel(device atomic_uint* ptr, uint32_t mask) {{
#if MTPLX_PLUT_PARTIAL_ORDER
  atomic_fetch_or_explicit(ptr, mask, memory_order_release, mem_flags::mem_device);
#else
  mtplx_p_fence_rel();
  atomic_fetch_or_explicit(ptr, mask, memory_order_relaxed);
#endif
}}

inline float mtplx_p_silu_f32(float g) {{
  return (g < -88.0f) ? 0.0f : (g / (1.0f + metal::precise::exp(-g)));
}}

inline float mtplx_p_reduce4_xor(float v) {{
  v += simd_shuffle_xor(v, ushort(1u));
  v += simd_shuffle_xor(v, ushort(2u));
  return v;
}}

inline float mtplx_p_reduce8_xor(float v) {{
  v += simd_shuffle_xor(v, ushort(1u));
  v += simd_shuffle_xor(v, ushort(2u));
  v += simd_shuffle_xor(v, ushort(4u));
  return v;
}}

inline uint32_t mtplx_p_sort_key({stream_t} v, uint32_t idx) {{
  const ushort u = as_type<ushort>(v);
  const ushort k = (u & 0x8000u) ? ushort(~u) : ushort(u | 0x8000u);
  return (uint32_t(k) << 16u) | idx;
}}

inline {stream_t} mtplx_p_decode_sort_key(uint32_t key) {{
  const ushort k = ushort(key >> 16u);
  const ushort u = (k & 0x8000u) ? ushort(k & 0x7fffu) : ushort(~k);
  return as_type<{stream_t}>(u);
}}

{fwht_hdr}
{clamp_hdr}
{x32_half_hdr}
{x32_bf_hdr}
{sum_x32_hdr}
{lut_hdr}
{aff4_hdr}
{aff8_hdr}
{sgate_helper}
{rt_nax_fn}
{shared_helpers}

// Stage 1a inline continuation: exact softmax + stable top-K + descending-cnt CSR.
inline void mtplx_p_csr_build(
    const device MTPLX_COH {stream_t}* logits{csr_sh_param},
    device MTPLX_COH {stream_t}* route_scores,
    device MTPLX_COH uint32_t* expert_ids,
    device MTPLX_COH uint32_t* unique_experts,
    device MTPLX_COH uint32_t* pair_offsets,
    device MTPLX_COH uint32_t* pair_indices,
    device PlutSync* sync,
    threadgroup TgPersistentLut4& tg,
    uint tid,
    uint sg,
    uint lane) {{
  const bool rt_active = tid < {row_threads}u;
  for (uint32_t r = 0u; r < P_ROWS; ++r) {{
    float ld[4] = {{-INFINITY, -INFINITY, -INFINITY, -INFINITY}};
    if (rt_active) {{
      const device MTPLX_COH {stream_t}* in = logits + uint64_t(r) * uint64_t(P_EXPERTS) + tid * 4u;
      #pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {{
        ld[i] = float(in[i]);
      }}
    }}
    if (sg == 0u) {{
      tg.csr.local_max[lane] = -INFINITY;
      tg.csr.local_norm[lane] = 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < {row_warps}u) {{
      float mv = rt_active ? -metal::numeric_limits<float>::max() : -INFINITY;
      if (rt_active) {{
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {{
          mv = (mv < ld[i]) ? ld[i] : mv;
        }}
      }}
      mv = simd_max(mv);
      if (lane == 0u) {{
        tg.csr.local_max[sg] = mv;
      }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {{
      const float mv = simd_max(tg.csr.local_max[lane]);
      if (lane == 0u) {{
        tg.csr.local_max[0] = mv;
      }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < {row_warps}u) {{
      const float mv = tg.csr.local_max[0];
      float norm = 0.0f;
      if (rt_active) {{
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {{
          const float ev = metal::precise::exp(ld[i] - mv);
          ld[i] = ev;
          norm += ev;
        }}
      }}
      norm = simd_sum(norm);
      if (lane == 0u) {{
        tg.csr.local_norm[sg] = norm;
      }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {{
      const float norm = simd_sum(tg.csr.local_norm[lane]);
      if (lane == 0u) {{
        tg.csr.local_norm[0] = norm;
      }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t candidates[4] = {{0u, 0u, 0u, 0u}};
    if (rt_active) {{
      const float inv_norm = 1.0f / tg.csr.local_norm[0];
      #pragma clang loop unroll(full)
      for (uint32_t i = 0u; i < 4u; ++i) {{
        const {stream_t} g = {stream_t}(ld[i] * inv_norm);
        candidates[i] = mtplx_p_sort_key(g, tid * 4u + i);
      }}
    }}
    for (uint32_t s = 0u; s < P_TOP_K; ++s) {{
      if (sg < {row_warps}u) {{
        uint32_t best = max(max(candidates[0], candidates[1]), max(candidates[2], candidates[3]));
        best = simd_max(best);
        if (lane == 0u) {{
          tg.csr.row_partial[sg] = best;
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint32_t winner = tg.csr.row_partial[0];
      for (uint32_t w = 1u; w < {row_warps}u; ++w) {{
        winner = max(winner, tg.csr.row_partial[w]);
      }}
      if (tid == 0u) {{
        const uint32_t slot = P_TOP_K - 1u - s;
        tg.csr.winners[slot] = winner & 0xffffu;
        tg.csr.kept[slot] = float(mtplx_p_decode_sort_key(winner));
      }}
      if (rt_active) {{
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {{
          if (candidates[i] == winner) {{
            candidates[i] = 0u;
          }}
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (tid == 0u) {{
      {renorm_code}
      {csr_sf_write}
    }}
  }}

  for (uint32_t ei = tid; ei < P_EXPERTS; ei += {PERSISTENT_LUT4_THREADS}u) {{
    tg.csr.exp_to_grp[ei] = short(-1);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {{
    uint32_t u = 0u;
    for (uint32_t p = 0u; p < P_PAIRS; ++p) {{
      const uint32_t eid = expert_ids[p];
      short g = tg.csr.exp_to_grp[eid];
      if (g < 0) {{
        g = short(u);
        tg.csr.exp_to_grp[eid] = g;
        tg.csr.raw_eid[u] = eid;
        tg.csr.raw_cnt[u] = 0u;
        ++u;
      }}
      tg.csr.raw_cnt[uint32_t(g)] += 1u;
    }}
    // Deterministic 5-bucket descending-cnt LPT ordering ([>=9, 5..8, 3..4, 2, 1]).
    uint32_t bcnt[5] = {{0u, 0u, 0u, 0u, 0u}};
    for (uint32_t g = 0u; g < u; ++g) {{
      const uint32_t c = tg.csr.raw_cnt[g];
      const uint32_t bk = (c >= 9u) ? 0u : ((c >= 5u) ? 1u : ((c >= 3u) ? 2u : ((c == 2u) ? 3u : 4u)));
      bcnt[bk] += 1u;
    }}
    uint32_t boff[5];
    uint32_t run = 0u;
    #pragma clang loop unroll(full)
    for (uint32_t b = 0u; b < 5u; ++b) {{
      boff[b] = run;
      run += bcnt[b];
    }}
    for (uint32_t g = 0u; g < u; ++g) {{
      const uint32_t c = tg.csr.raw_cnt[g];
      const uint32_t bk = (c >= 9u) ? 0u : ((c >= 5u) ? 1u : ((c >= 3u) ? 2u : ((c == 2u) ? 3u : 4u)));
      const uint32_t sg_idx = boff[bk]++;
      tg.csr.sort_map[g] = uint8_t(sg_idx);
      tg.csr.sort_inv[sg_idx] = uint8_t(g);
    }}
    uint32_t acc = 0u;
    for (uint32_t sg_idx = 0u; sg_idx < u; ++sg_idx) {{
      const uint32_t rg_idx = uint32_t(tg.csr.sort_inv[sg_idx]);
      unique_experts[sg_idx] = tg.csr.raw_eid[rg_idx];
      pair_offsets[sg_idx] = acc;
      tg.csr.grp_cursor[sg_idx] = acc;
      acc += tg.csr.raw_cnt[rg_idx];
    }}
    pair_offsets[u] = P_PAIRS;
    for (uint32_t p = 0u; p < P_PAIRS; ++p) {{
      const uint32_t rg_idx = uint32_t(tg.csr.exp_to_grp[expert_ids[p]]);
      const uint32_t sg_idx = uint32_t(tg.csr.sort_map[rg_idx]);
      pair_indices[tg.csr.grp_cursor[sg_idx]++] = p;
    }}
    atomic_store_explicit(&sync->num_unique.value, u, memory_order_relaxed);
    atomic_store_explicit(&sync->valid_nu.value, u, memory_order_relaxed);
    atomic_store_explicit(&sync->total_gu_tiles.value, u * GU_COL_TILES, memory_order_relaxed);
  }}
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (tid == 0u) {{
    mtplx_p_atomic_store_rel(&sync->gu_ready.value, 1u);
  }}
}}

// Routed GateUp 1-row / 2-row hoisted SIMD column-dot helpers (16 cols/SG).
inline void mtplx_p_rgu_col_1r(
    {rgu_x_ptr_t} x_in,
    const device uint32_t* routed_gu_w,
    const device {rgu_sc_t}* routed_gu_s{rgu_bias_decl},
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint64_t branch_col_base,
    uint32_t sub_off,
    uint32_t row0,
    uint lane,
    threadgroup float* my_park{rgu_lut_decl}) {{
  const uint32_t lane_col = lane >> {h_lpc_sh}u;
  const uint32_t lane_sub = lane & {h_lpc_mk}u;
  const uint32_t sub_k = lane_sub * 32u;
  float acc[{h_pcnt}] = {{{h_acc0}}};
  {rgu_x_ptr_t} xr0 = x_in + uint64_t(row0) * uint64_t(P_HIDDEN);
  for (uint32_t k0 = 0u; k0 < P_HIDDEN; k0 += {h_kstep}u) {{
    const uint32_t k = k0 + sub_k;
    {h_guard_o}
    const uint32_t grp = k >> {rgu_g_sh}u;
    vec<{rgu_x_t}, 4> x0[8];
    {rgu_x_load_fn}(xr0 + k, x0);
    {rgu_xsum_1r}
{rgu_col_1r}
    {h_guard_c}
  }}
  #pragma clang loop unroll(full)
  for (uint32_t p = 0u; p < {h_pcnt}u; ++p) {{
    acc[p] = {h_red}(acc[p]);
  }}
  if (lane_sub == 0u) {{
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {h_pcnt}u; ++p) {{
      my_park[sub_off + p * {h_cpar}u + lane_col] = acc[p];
    }}
  }}
}}

inline void mtplx_p_rgu_col_2r(
    {rgu_x_ptr_t} x_in,
    const device uint32_t* routed_gu_w,
    const device {rgu_sc_t}* routed_gu_s{rgu_bias_decl},
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint64_t branch_col_base,
    uint32_t sub_off,
    uint32_t row0,
    uint32_t row1,
    uint lane,
    threadgroup float* my_park{rgu_lut_decl}) {{
  const uint32_t lane_col = lane >> {h_lpc_sh}u;
  const uint32_t lane_sub = lane & {h_lpc_mk}u;
  const uint32_t sub_k = lane_sub * 32u;
  float acc0[{h_pcnt}] = {{{h_acc0}}};
  float acc1[{h_pcnt}] = {{{h_acc0}}};
  {rgu_x_ptr_t} xr0 = x_in + uint64_t(row0) * uint64_t(P_HIDDEN);
  {rgu_x_ptr_t} xr1 = x_in + uint64_t(row1) * uint64_t(P_HIDDEN);
  for (uint32_t k0 = 0u; k0 < P_HIDDEN; k0 += {h_kstep}u) {{
    const uint32_t k = k0 + sub_k;
    {h_guard_o}
    const uint32_t grp = k >> {rgu_g_sh}u;
    vec<{rgu_x_t}, 4> x0[8];
    vec<{rgu_x_t}, 4> x1[8];
    {rgu_x_load_fn}(xr0 + k, x0);
    {rgu_x_load_fn}(xr1 + k, x1);
    {rgu_xsum_2r}
{rgu_col_2r}
    {h_guard_c}
  }}
  #pragma clang loop unroll(full)
  for (uint32_t p = 0u; p < {h_pcnt}u; ++p) {{
    acc0[p] = {h_red}(acc0[p]);
    acc1[p] = {h_red}(acc1[p]);
  }}
  if (lane_sub == 0u) {{
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {h_pcnt}u; ++p) {{
      const uint32_t lc = sub_off + p * {h_cpar}u + lane_col;
      my_park[lc] = acc0[p];
      my_park[32u + lc] = acc1[p];
    }}
  }}
}}

#if MTPLX_HAS_METAL4_MPP
template <uint32_t R, size_t SLICE_R>
inline void mtplx_p_rgu_nax(
    device {rgu_x_t}* x_base,
    uint32_t eff_rows,
    const device uint32_t* routed_gu_w,
    const device {rgu_sc_t}* routed_gu_s{rgu_bias_decl},
    threadgroup TgPersistentLut4& tg,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint64_t branch_col_base,
    uint32_t is_up,
    uint32_t sub_off,
    uint sg,
    uint lane{rgu_lut_decl}) {{
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      int(R), 16, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;
  auto tA = tensor<device {rgu_x_t}, dextents<int, 2>, tensor_inline>(
      x_base,
      dextents<int, 2>{{int(P_HIDDEN), int(eff_rows)}},
      array<int, 2>{{1, int(P_HIDDEN)}});
  tensor<threadgroup {rgu_stage_t}, extents<int, 32, 16>, tensor_inline> tB0(
      &tg.{rgu_w_mem}[sg][0][0], extents<int, 32, 16>());
  tensor<threadgroup {rgu_stage_t}, extents<int, 32, 16>, tensor_inline> tB1(
      &tg.{rgu_w_mem}[sg][1][0], extents<int, 32, 16>());
  auto a_init = tA.slice<32, SLICE_R>(0, 0);
  auto acc = mm.template get_destination_cooperative_tensor<decltype(a_init), decltype(tB0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      acc[i] = 0.0f;
    }}
  }}
  const uint32_t lr_w = lane >> 1u;
  const uint32_t ls_w = lane & 1u;
  const uint64_t col_l = branch_col_base + uint64_t(lr_w);
  const device uint32_t* w_row = routed_gu_w + exp_w_off + col_l * uint64_t(RGU_PACKED_K);
  const device {rgu_sc_t}* s_row = routed_gu_s + exp_s_off + col_l * uint64_t(RGU_NUM_GRP);
  {rgu_b_ptr}
  {rgu_w_decl}
  {rgu_w_init}
  for (uint32_t s = 0u; s < H_K_STEPS; s += 2u) {{
    {rgu_w_unpack}
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint32_t s_next = s + 2u;
    if (s_next < H_K_STEPS) {{
      {rgu_w_next}
    }}
    auto a_s0 = tA.slice<32, SLICE_R>(int(s * 32u), 0);
    auto a_s1 = tA.slice<32, SLICE_R>(int((s + 1u) * 32u), 0);
    mm.run(a_s0, tB0, acc);
    mm.run(a_s1, tB1, acc);
    if (s_next < H_K_STEPS) {{
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      const auto coord = acc.get_multidimensional_index(i);
      const uint32_t lr = uint32_t(coord[1]);
      if (lr < eff_rows) {{
        tg.park[is_up][lr * 32u + sub_off + uint32_t(coord[0])] = acc[i];
      }}
    }}
  }}
}}
#endif

// Routed Down 1-row / 2-row hoisted SIMD column-dot helpers -> disjoint slot_buf[dn_ct, p, 64].
inline void mtplx_p_rdn_col_1r(
    const device MTPLX_COH {h_t}* h_grouped,
    const device uint32_t* routed_dn_w,
    const device {rdn_sc_t}* routed_dn_s{rdn_bias_decl},
    const device MTPLX_COH {stream_t}* route_scores,
    device MTPLX_COH float* tile_slot,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint32_t sg_col_base,
    uint32_t sg_local_off,
    uint32_t pos0,
    uint32_t p_idx0,
    uint lane{rdn_lut_decl}) {{
  const uint32_t lane_col = lane >> {i_lpc_sh}u;
  const uint32_t lane_sub = lane & {i_lpc_mk}u;
  const uint32_t sub_k = lane_sub * 32u;
  float acc[{i_pcnt}] = {{{i_acc0}}};
  const device MTPLX_COH {h_t}* hr0 = h_grouped + uint64_t(pos0) * uint64_t(P_INTER);
  for (uint32_t k0 = 0u; k0 < P_INTER; k0 += {i_kstep}u) {{
    const uint32_t k = k0 + sub_k;
    {i_guard_o}
    const uint32_t grp = k >> {rdn_g_sh}u;
    vec<{h_t}, 4> x0[8];
    mtplx_p_load_x32_coh(hr0 + k, x0);
    {rdn_xsum_1r}
{rdn_col_1r}
    {i_guard_c}
  }}
  #pragma clang loop unroll(full)
  for (uint32_t p = 0u; p < {i_pcnt}u; ++p) {{
    acc[p] = {i_red}(acc[p]);
  }}
  if (lane_sub == 0u) {{
    const float w_sc0 = float(route_scores[p_idx0]);
    const uint64_t dst0 = uint64_t(p_idx0) * 64u + uint64_t(sg_local_off);
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {i_pcnt}u; ++p) {{
      tile_slot[dst0 + uint64_t(p * {i_cpar}u + lane_col)] = w_sc0 * acc[p];
    }}
  }}
}}

inline void mtplx_p_rdn_col_2r(
    const device MTPLX_COH {h_t}* h_grouped,
    const device uint32_t* routed_dn_w,
    const device {rdn_sc_t}* routed_dn_s{rdn_bias_decl},
    const device MTPLX_COH {stream_t}* route_scores,
    device MTPLX_COH float* tile_slot,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint32_t sg_col_base,
    uint32_t sg_local_off,
    uint32_t pos0,
    uint32_t pos1,
    uint32_t p_idx0,
    uint32_t p_idx1,
    uint lane{rdn_lut_decl}) {{
  const uint32_t lane_col = lane >> {i_lpc_sh}u;
  const uint32_t lane_sub = lane & {i_lpc_mk}u;
  const uint32_t sub_k = lane_sub * 32u;
  float acc0[{i_pcnt}] = {{{i_acc0}}};
  float acc1[{i_pcnt}] = {{{i_acc0}}};
  const device MTPLX_COH {h_t}* hr0 = h_grouped + uint64_t(pos0) * uint64_t(P_INTER);
  const device MTPLX_COH {h_t}* hr1 = h_grouped + uint64_t(pos1) * uint64_t(P_INTER);
  for (uint32_t k0 = 0u; k0 < P_INTER; k0 += {i_kstep}u) {{
    const uint32_t k = k0 + sub_k;
    {i_guard_o}
    const uint32_t grp = k >> {rdn_g_sh}u;
    vec<{h_t}, 4> x0[8];
    vec<{h_t}, 4> x1[8];
    mtplx_p_load_x32_coh(hr0 + k, x0);
    mtplx_p_load_x32_coh(hr1 + k, x1);
    {rdn_xsum_2r}
{rdn_col_2r}
    {i_guard_c}
  }}
  #pragma clang loop unroll(full)
  for (uint32_t p = 0u; p < {i_pcnt}u; ++p) {{
    acc0[p] = {i_red}(acc0[p]);
    acc1[p] = {i_red}(acc1[p]);
  }}
  if (lane_sub == 0u) {{
    const float w_sc0 = float(route_scores[p_idx0]);
    const float w_sc1 = float(route_scores[p_idx1]);
    const uint64_t dst0 = uint64_t(p_idx0) * 64u + uint64_t(sg_local_off);
    const uint64_t dst1 = uint64_t(p_idx1) * 64u + uint64_t(sg_local_off);
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {i_pcnt}u; ++p) {{
      const uint64_t lc = uint64_t(p * {i_cpar}u + lane_col);
      tile_slot[dst0 + lc] = w_sc0 * acc0[p];
      tile_slot[dst1 + lc] = w_sc1 * acc1[p];
    }}
  }}
}}

#if MTPLX_HAS_METAL4_MPP
template <uint32_t R>
inline void mtplx_p_rdn_nax(
    device {h_t}* h_grouped_raw,
    const device uint32_t* routed_dn_w,
    const device {rdn_sc_t}* routed_dn_s{rdn_bias_decl},
    const device MTPLX_COH uint32_t* pair_indices,
    const device MTPLX_COH {stream_t}* route_scores,
    device MTPLX_COH float* tile_slot,
    threadgroup TgPersistentLut4& tg,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint32_t sg_col_base,
    uint32_t sg_local_off,
    uint32_t beg_pos,
    uint32_t rcnt,
    uint sg,
    uint lane{rdn_lut_decl}) {{
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      int(R), 16, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;
  auto tA = tensor<device {h_t}, dextents<int, 2>, tensor_inline>(
      h_grouped_raw + uint64_t(beg_pos) * uint64_t(P_INTER),
      dextents<int, 2>{{int(P_INTER), int(rcnt)}},
      array<int, 2>{{1, int(P_INTER)}});
  tensor<threadgroup {rdn_stage_t}, extents<int, 32, 16>, tensor_inline> tB0(
      &tg.{rdn_w_mem}[sg][0][0], extents<int, 32, 16>());
  tensor<threadgroup {rdn_stage_t}, extents<int, 32, 16>, tensor_inline> tB1(
      &tg.{rdn_w_mem}[sg][1][0], extents<int, 32, 16>());
  auto a_init = tA.slice<32, dynamic_extent>(0, 0);
  auto acc = mm.template get_destination_cooperative_tensor<decltype(a_init), decltype(tB0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      acc[i] = 0.0f;
    }}
  }}
  const uint32_t lr_w = lane >> 1u;
  const uint32_t ls_w = lane & 1u;
  const uint64_t col_l = uint64_t(sg_col_base + lr_w);
  const device uint32_t* w_row = routed_dn_w + exp_w_off + col_l * uint64_t(RDN_PACKED_K);
  const device {rdn_sc_t}* s_row = routed_dn_s + exp_s_off + col_l * uint64_t(RDN_NUM_GRP);
  {rdn_b_ptr}
  {rdn_w_decl}
  {rdn_w_init}
  for (uint32_t s = 0u; s < I_K_STEPS; s += 2u) {{
    {rdn_w_unpack}
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint32_t s_next = s + 2u;
    if (s_next < I_K_STEPS) {{
      {rdn_w_next}
    }}
    auto a_s0 = tA.slice<32, dynamic_extent>(int(s * 32u), 0);
    auto a_s1 = tA.slice<32, dynamic_extent>(int((s + 1u) * 32u), 0);
    mm.run(a_s0, tB0, acc);
    mm.run(a_s1, tB1, acc);
    if (s_next < I_K_STEPS) {{
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup uint32_t* p_buf = reinterpret_cast<threadgroup uint32_t*>(&tg.{rdn_w_mem}[sg][0][0]);
  threadgroup float* s_buf = reinterpret_cast<threadgroup float*>(p_buf + 16u);
  if (lane < rcnt) {{
    const uint32_t p = pair_indices[beg_pos + lane];
    p_buf[lane] = p;
    s_buf[lane] = float(route_scores[p]);
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      const auto coord = acc.get_multidimensional_index(i);
      const uint32_t lc = uint32_t(coord[0]);
      const uint32_t lr = uint32_t(coord[1]);
      if (lr < rcnt) {{
        tile_slot[uint64_t(p_buf[lr]) * 64u + uint64_t(sg_local_off + lc)] = s_buf[lr] * acc[i];
      }}
    }}
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);
}}
#endif

// Stage 4 inline continuation: deterministic fixed-order FP32 combine + shared + HC residual.
inline void mtplx_p_combine_tile(
    const device MTPLX_COH float* tile_slot{cmb_sh_param}{cmb_res_param},
    device {stream_t}* output,
    device PlutSync* sync,
    uint32_t dn_ct,
    uint tid) {{
  const uint64_t col_base = uint64_t(dn_ct) * 64u;
  for (uint32_t idx = tid; idx < P_ROWS * 64u; idx += {PERSISTENT_LUT4_THREADS}u) {{
    const uint32_t r = idx >> 6u;
    const uint64_t lc = uint64_t(idx & 63u);
    const uint64_t col = col_base + lc;
    {cmb_sum_code}
    {cmb_sh_add}
    const {stream_t} block_out = {stream_t}(sum);
    {cmb_store}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {{
    const uint32_t cd = atomic_fetch_add_explicit(&sync->cmb_done.value, 1u, memory_order_relaxed) + 1u;
    if (cd == DN_COL_TILES) {{
      mtplx_p_atomic_store_rel(&sync->all_done.value, 1u);
    }}
  }}
}}

// Wait-free single-pass task claim (lane 0 only). Returns TASK_EXIT if nothing is currently ready.
inline uint32_t mtplx_p_try_claim(
    device PlutSync* sync,
    device atomic_uint* dn_cursor,
    thread uint32_t& out_a,
    thread uint32_t& out_b) {{
  // 1. Stage 0: router (critical path), x_rot, then shared gate+up.
  if (mtplx_p_atomic_load_acq(&sync->stage0_queue.value) < STAGE0_TOTAL) {{
    const uint32_t idx = atomic_fetch_add_explicit(&sync->stage0_queue.value, 1u, memory_order_relaxed);
    if (idx < STAGE0_TOTAL) {{
      if (idx < RT_TILES) {{
        out_a = idx;
        out_b = 0u;
        return TASK_ROUTER;
      }}
      if (idx < RT_XR_TOTAL) {{
        out_a = idx - RT_TILES;
        out_b = 0u;
        return TASK_XROT;
      }}
      out_a = idx - RT_XR_TOTAL;
      out_b = 0u;
      return TASK_SGU;
    }}
  }}
  // 2. Stage 2: routed GateUp (highest priority once CSR is ready; unlocks Down experts fast).
  if (mtplx_p_atomic_load_acq(&sync->gu_ready.value) != 0u) {{
    const uint32_t tot_gu = atomic_load_explicit(&sync->total_gu_tiles.value, memory_order_relaxed);
    if (atomic_load_explicit(&sync->gu_queue.value, memory_order_relaxed) < tot_gu) {{
      const uint32_t tile = atomic_fetch_add_explicit(&sync->gu_queue.value, 1u, memory_order_relaxed);
      if (tile < tot_gu) {{
        out_a = tile / GU_COL_TILES;
        out_b = tile - out_a * GU_COL_TILES;
        return TASK_RGU;
      }}
    }}
  }}
  // 3. Stage 1b: shared expert Down (overlaps with CSR wait and early GateUp/Down).
  if ({'true' if has_shared else 'false'} && mtplx_p_atomic_load_acq(&sync->sdn_ready.value) != 0u) {{
    if (atomic_load_explicit(&sync->sdn_queue.value, memory_order_relaxed) < DN_COL_TILES) {{
      const uint32_t ct = atomic_fetch_add_explicit(&sync->sdn_queue.value, 1u, memory_order_relaxed);
      if (ct < DN_COL_TILES) {{
        out_a = ct;
        out_b = 0u;
        return TASK_SDN;
      }}
    }}
  }}
  // 4. Stage 3: ready routed Down experts (LPT descending-cnt order via monotonic 0->1->0 bitmask).
  #pragma clang loop unroll(full)
  for (uint32_t mw = 0u; mw < MASK_WORDS; ++mw) {{
    uint32_t bits = mtplx_p_atomic_load_acq(&sync->dn_ready_mask[mw].value);
    while (bits != 0u) {{
      const uint32_t b = ctz(bits);
      const uint32_t g = (mw << 5u) + b;
      bits &= (bits - 1u);
      const uint32_t ct0 = atomic_fetch_add_explicit(&dn_cursor[g], DN_STEP, memory_order_relaxed);
      if (ct0 < DN_COL_TILES) {{
        if (ct0 + DN_STEP >= DN_COL_TILES) {{
          atomic_fetch_and_explicit(&sync->dn_ready_mask[mw].value, ~(1u << b), memory_order_relaxed);
        }}
        out_a = g;
        out_b = ct0;
        return TASK_RDN;
      }}
      atomic_fetch_and_explicit(&sync->dn_ready_mask[mw].value, ~(1u << b), memory_order_relaxed);
    }}
  }}
  return TASK_EXIT;
}}
"""

    # Build kernel source body
    lut_decl = "threadgroup half2 lm4_pair_lut[256];" if has_any_lut4 else ""
    lut_init = (
        "mtplx_p_init_lm4_pair_lut(lm4_pair_lut, tid);"
        if has_any_lut4
        else ""
    )
    shared_decls = (
        f"""device MTPLX_COH {stream_t}* shared_logits = reinterpret_cast<device MTPLX_COH {stream_t}*>(base_raw + {layout.shared_logits_off}u);
  device MTPLX_COH {stream_t}* shared_factor = reinterpret_cast<device MTPLX_COH {stream_t}*>(base_raw + {layout.shared_factor_off}u);
  device MTPLX_COH {stream_t}* shared_h = reinterpret_cast<device MTPLX_COH {stream_t}*>(base_raw + {layout.shared_h_off}u);
  // mpp::tensor_ops::matmul2d static_asserts plain (non-coherent) element types;
  // cross-TG visibility relies on producer coherent(device) stores + release atomics
  // and each reader thread's device-scope mtplx_p_fence_acq() after claim.
  device {stream_t}* shared_h_raw = reinterpret_cast<device {stream_t}*>(base_raw + {layout.shared_h_off}u);
  (void)shared_h_raw;
  device MTPLX_COH {stream_t}* shared_y = reinterpret_cast<device MTPLX_COH {stream_t}*>(base_raw + {layout.shared_y_off}u);"""
        if has_shared
        else ""
    )
    if need_xrot:
        xrot_decls = f"""device MTPLX_COH {rgu_x_t}* x_rot = reinterpret_cast<device MTPLX_COH {rgu_x_t}*>(base_raw + {layout.x_rot_off}u);
  // Plain pointer required by mpp::tensor_ops::matmul2d (ordered by coherent stores + mtplx_p_fence_acq).
  device {rgu_x_t}* x_rot_raw = reinterpret_cast<device {rgu_x_t}*>(base_raw + {layout.x_rot_off}u);
  (void)x_rot_raw;"""
        x_in_col = "x_rot"
        x_in_nax = "x_rot_raw"
        gu_sign_mul = "v *= float(gu_signs[col]);" if use_gu_signs else ""
        gu_fwht_apply = "v = mtplx_p_fwht32_lane(v, lane);" if use_gu_h32 else ""
        x_cast_expr = "mtplx_p_f32_to_half_clamped(v)" if clamp_x_out else f"{rgu_x_t}(v)"
        xrot_branch = f"""else if (kind == TASK_XROT) {{
      const uint32_t r = arg_a;
      for (uint32_t blk = sg; blk < H_K_STEPS; blk += 4u) {{
        const uint32_t col = blk * 32u + lane;
        float v = float(flat_x[uint64_t(r) * uint64_t(P_HIDDEN) + uint64_t(col)]);
        {gu_sign_mul}
        {gu_fwht_apply}
        x_rot[uint64_t(r) * uint64_t(P_HIDDEN) + uint64_t(col)] = {x_cast_expr};
      }}
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      if (tid == 0u) {{
        const uint32_t done = mtplx_p_atomic_add_acq_rel(&sync->rt_xr_done.value, 1u) + 1u;
        tg_sched[3] = (done == RT_XR_TOTAL) ? 1u : 0u;
      }}
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      if (tg_sched[3] != 0u) {{
        mtplx_p_csr_build(
            logits{csr_sh_call}, route_scores, expert_ids,
            unique_experts, pair_offsets, pair_indices, sync, tg, tid, sg, lane);
      }}
    }}"""
    else:
        xrot_decls = ""
        x_in_col = "flat_x"
        x_in_nax = f"const_cast<device {rgu_x_t}*>(flat_x)"
        xrot_branch = ""

    sgate_call = (
        "if (arg_a == 0u && sg == 0u) { mtplx_p_sgate_sg0(flat_x, sgate_w, sgate_s, sgate_b, shared_logits, lane); }"
        if has_shared
        else ""
    )
    if m >= 3:
        router_call = """#if MTPLX_HAS_METAL4_MPP
      mtplx_p_router_tile(flat_x, router_w, router_s, router_b, logits, tg, arg_a * 16u, tid, sg, lane);
#else
      mtplx_p_router_scalar(flat_x, router_w, router_s, router_b, logits, arg_a * 16u, sg, lane);
#endif"""
        sgu_call = """#if MTPLX_HAS_METAL4_MPP
      mtplx_p_sgu_tile(flat_x, sgu_w, sgu_s, sgu_b, shared_h, tg, arg_a * 32u, sg, lane);
#else
      mtplx_p_sgu_scalar(flat_x, sgu_w, sgu_s, sgu_b, shared_h, &tg.park[0][0], arg_a * 32u, sg, lane);
#endif"""
        sdn_call = """#if MTPLX_HAS_METAL4_MPP
      mtplx_p_sdn_tile(shared_h_raw, sdn_w, sdn_s, sdn_b, shared_y, tg, arg_a * 64u, sg, lane);
#else
      mtplx_p_sdn_scalar(shared_h, sdn_w, sdn_s, sdn_b, shared_y, arg_a * 64u, sg, lane);
#endif"""
    else:
        router_call = "mtplx_p_router_scalar(flat_x, router_w, router_s, router_b, logits, arg_a * 16u, sg, lane);"
        sgu_call = "mtplx_p_sgu_scalar(flat_x, sgu_w, sgu_s, sgu_b, shared_h, &tg.park[0][0], arg_a * 32u, sg, lane);"
        sdn_call = "mtplx_p_sdn_scalar(shared_h, sdn_w, sdn_s, sdn_b, shared_y, arg_a * 64u, sg, lane);"

    if has_shared:
        shared_branches = f"""else if (kind == TASK_SGU) {{
      {sgu_call}
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      if (tid == 0u) {{
        const uint32_t done = mtplx_p_atomic_add_acq_rel(&sync->sgu_done.value, 1u) + 1u;
        if (done == SGU_COL_TILES) {{
          mtplx_p_atomic_store_rel(&sync->sdn_ready.value, 1u);
        }}
      }}
    }} else if (kind == TASK_SDN) {{
      {sdn_call}
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      if (tid == 0u) {{
        const uint32_t done = mtplx_p_atomic_add_acq_rel(&col_done[arg_a], 1u) + 1u;
        // valid_nu >= 1 for all M >= 2, K >= 1; done >= 2 guarantees CSR already published valid_nu.
        const bool is_last = (done >= 2u)
            && (mtplx_p_atomic_load_acq(&sync->gu_ready.value) != 0u)
            && (done == mtplx_p_atomic_load_acq(&sync->valid_nu.value) + 1u);
        tg_sched[3] = is_last ? 1u : 0u;
      }}
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      if (tg_sched[3] != 0u) {{
        mtplx_p_combine_tile(
            slot_buf + uint64_t(arg_a) * uint64_t(P_PAIRS) * 64u{cmb_sh_call}{cmb_res_call},
            output, sync, arg_a, tid);
      }}
    }}"""
        rdn_target_expr = "mtplx_p_atomic_load_acq(&sync->valid_nu.value) + 1u"
    else:
        shared_branches = ""
        rdn_target_expr = "mtplx_p_atomic_load_acq(&sync->valid_nu.value)"

    rgu_col_loop = f"""
        {dn_sign_load}
        for (uint32_t rb = 0u; rb < cnt; rb += 2u) {{
          if (rb + 1u < cnt) {{
            const uint32_t row0 = pair_indices[beg + rb] / P_TOP_K;
            const uint32_t row1 = pair_indices[beg + rb + 1u] / P_TOP_K;
            mtplx_p_rgu_col_2r(
                {x_in_col}, routed_gu_w, routed_gu_s{rgu_bias_call},
                exp_w_off, exp_s_off, branch_col_base, sub_off, row0, row1, lane, &tg.park[is_up][0]{rgu_lut_call});
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < 2u) {{
              float hv = mtplx_p_silu_f32(tg.park[0][sg * 32u + lane]) * tg.park[1][sg * 32u + lane];
              {dn_h32_apply}
              h_grouped[uint64_t(beg + rb + sg) * uint64_t(P_INTER) + uint64_t(n_base + lane)] = {h_cast_expr};
            }}
          }} else {{
            const uint32_t row0 = pair_indices[beg + rb] / P_TOP_K;
            mtplx_p_rgu_col_1r(
                {x_in_col}, routed_gu_w, routed_gu_s{rgu_bias_call},
                exp_w_off, exp_s_off, branch_col_base, sub_off, row0, lane, &tg.park[is_up][0]{rgu_lut_call});
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {{
              float hv = mtplx_p_silu_f32(tg.park[0][lane]) * tg.park[1][lane];
              {dn_h32_apply}
              h_grouped[uint64_t(beg + rb) * uint64_t(P_INTER) + uint64_t(n_base + lane)] = {h_cast_expr};
            }}
          }}
          if (rb + 2u < cnt) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }}
        }}"""

    if m > 8:
        rgu_nax_block = f"""
        uint32_t r_lo = P_ROWS;
        uint32_t r_hi = 0u;
        for (uint32_t lr = lane; lr < cnt; lr += 32u) {{
          const uint32_t rr = pair_indices[beg + lr] / P_TOP_K;
          r_lo = min(r_lo, rr);
          r_hi = max(r_hi, rr);
        }}
        const uint32_t r_min = simd_min(r_lo);
        const uint32_t r_span = simd_max(r_hi) - r_min + 1u;
        uint32_t r_base = 0u;
        if (r_span <= 8u) {{
          r_base = r_min;
          mtplx_p_rgu_nax<8u, dynamic_extent>(
              {x_in_nax} + uint64_t(r_min) * uint64_t(P_HIDDEN), r_span,
              routed_gu_w, routed_gu_s{rgu_bias_call}, tg,
              exp_w_off, exp_s_off, branch_col_base, is_up, sub_off, sg, lane{rgu_lut_call});
        }} else {{
          mtplx_p_rgu_nax<P_TILE_R, {slice_r}>(
              {x_in_nax}, P_ROWS,
              routed_gu_w, routed_gu_s{rgu_bias_call}, tg,
              exp_w_off, exp_s_off, branch_col_base, is_up, sub_off, sg, lane{rgu_lut_call});
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {dn_sign_load}
        for (uint32_t lr = sg; lr < cnt; lr += 4u) {{
          const uint32_t r = (pair_indices[beg + lr] / P_TOP_K) - r_base;
          float hv = mtplx_p_silu_f32(tg.park[0][r * 32u + lane]) * tg.park[1][r * 32u + lane];
          {dn_h32_apply}
          h_grouped[uint64_t(beg + lr) * uint64_t(P_INTER) + uint64_t(n_base + lane)] = {h_cast_expr};
        }}"""
    else:
        rgu_nax_block = f"""
        mtplx_p_rgu_nax<P_TILE_R, {slice_r}>(
            {x_in_nax}, P_ROWS,
            routed_gu_w, routed_gu_s{rgu_bias_call}, tg,
            exp_w_off, exp_s_off, branch_col_base, is_up, sub_off, sg, lane{rgu_lut_call});
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {dn_sign_load}
        for (uint32_t lr = sg; lr < cnt; lr += 4u) {{
          const uint32_t r = pair_indices[beg + lr] / P_TOP_K;
          float hv = mtplx_p_silu_f32(tg.park[0][r * 32u + lane]) * tg.park[1][r * 32u + lane];
          {dn_h32_apply}
          h_grouped[uint64_t(beg + lr) * uint64_t(P_INTER) + uint64_t(n_base + lane)] = {h_cast_expr};
        }}"""

    rdn_col_dispatch = f"""
          if (cnt == 1u) {{
            mtplx_p_rdn_col_1r(
                h_grouped, routed_dn_w, routed_dn_s{rdn_bias_call}, route_scores, tile_slot,
                exp_w_off, exp_s_off, sg_col_base, sg * 16u, beg, pair_indices[beg], lane{rdn_lut_call});
          }} else {{
            for (uint32_t rb = 0u; rb < cnt; rb += 2u) {{
              if (rb + 1u < cnt) {{
                mtplx_p_rdn_col_2r(
                    h_grouped, routed_dn_w, routed_dn_s{rdn_bias_call}, route_scores, tile_slot,
                    exp_w_off, exp_s_off, sg_col_base, sg * 16u,
                    beg + rb, beg + rb + 1u,
                    pair_indices[beg + rb], pair_indices[beg + rb + 1u], lane{rdn_lut_call});
              }} else {{
                mtplx_p_rdn_col_1r(
                    h_grouped, routed_dn_w, routed_dn_s{rdn_bias_call}, route_scores, tile_slot,
                    exp_w_off, exp_s_off, sg_col_base, sg * 16u,
                    beg + rb, pair_indices[beg + rb], lane{rdn_lut_call});
              }}
            }}
          }}"""

    source = f"""
  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

  device uchar* base_raw = reinterpret_cast<device uchar*>(packed_out);
  device {stream_t}* output = reinterpret_cast<device {stream_t}*>(base_raw + {layout.out_off}u);
  device PlutSync* sync = reinterpret_cast<device PlutSync*>(base_raw + {layout.sync_off}u);
  device atomic_uint* gu_done = reinterpret_cast<device atomic_uint*>(base_raw + {layout.gu_done_off}u);
  device atomic_uint* dn_cursor = reinterpret_cast<device atomic_uint*>(base_raw + {layout.dn_cursor_off}u);
  device atomic_uint* col_done = reinterpret_cast<device atomic_uint*>(base_raw + {layout.col_done_off}u);
  device MTPLX_COH {stream_t}* logits = reinterpret_cast<device MTPLX_COH {stream_t}*>(base_raw + {layout.logits_off}u);
  {shared_decls}
  device MTPLX_COH {stream_t}* route_scores = reinterpret_cast<device MTPLX_COH {stream_t}*>(base_raw + {layout.route_scores_off}u);
  device MTPLX_COH uint32_t* expert_ids = reinterpret_cast<device MTPLX_COH uint32_t*>(base_raw + {layout.expert_ids_off}u);
  device MTPLX_COH uint32_t* unique_experts = reinterpret_cast<device MTPLX_COH uint32_t*>(base_raw + {layout.unique_experts_off}u);
  device MTPLX_COH uint32_t* pair_offsets = reinterpret_cast<device MTPLX_COH uint32_t*>(base_raw + {layout.pair_offsets_off}u);
  device MTPLX_COH uint32_t* pair_indices = reinterpret_cast<device MTPLX_COH uint32_t*>(base_raw + {layout.pair_indices_off}u);
  {xrot_decls}
  device MTPLX_COH {h_t}* h_grouped = reinterpret_cast<device MTPLX_COH {h_t}*>(base_raw + {layout.h_grouped_off}u);
  // Plain pointer required by mpp::tensor_ops::matmul2d (ordered by coherent stores + mtplx_p_fence_acq).
  device {h_t}* h_grouped_raw = reinterpret_cast<device {h_t}*>(base_raw + {layout.h_grouped_off}u);
  (void)h_grouped_raw;
  device MTPLX_COH float* slot_buf = reinterpret_cast<device MTPLX_COH float*>(base_raw + {layout.slot_buf_off}u);

  threadgroup TgPersistentLut4 tg;
  {lut_decl}
  threadgroup uint32_t tg_sched[4];
  {lut_init}

  // Strictly finite wait-free continuation loop (zero unbounded cross-TG waits).
  for (;;) {{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {{
      uint32_t ck = TASK_EXIT;
      uint32_t ca = 0u;
      uint32_t cb = 0u;
      for (uint32_t sp = 0u; sp <= MAX_IDLE_SPINS; ++sp) {{
        uint32_t done_flag = 0u;
        if (lane == 0u) {{
          ck = mtplx_p_try_claim(sync, dn_cursor, ca, cb);
          if (ck == TASK_EXIT) {{
            done_flag = mtplx_p_atomic_load_acq(&sync->all_done.value);
          }}
        }}
        const uint32_t got_kind = simd_broadcast_first(ck);
        if (got_kind != TASK_EXIT) {{
          break;
        }}
        if (simd_broadcast_first(done_flag) != 0u) {{
          break;
        }}
        if (sp < MAX_IDLE_SPINS) {{
          mtplx_p_spin_yield();
        }}
      }}
      if (lane == 0u) {{
        tg_sched[0] = ck;
        tg_sched[1] = ca;
        tg_sched[2] = cb;
      }}
    }}
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    mtplx_p_fence_acq();
    const uint32_t kind = tg_sched[0];
    const uint32_t arg_a = tg_sched[1];
    const uint32_t arg_b = tg_sched[2];
    if (kind == TASK_EXIT) {{
      break;
    }}

    if (kind == TASK_ROUTER) {{
      {router_call}
      {sgate_call}
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      if (tid == 0u) {{
        const uint32_t done = mtplx_p_atomic_add_acq_rel(&sync->rt_xr_done.value, 1u) + 1u;
        tg_sched[3] = (done == RT_XR_TOTAL) ? 1u : 0u;
      }}
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      if (tg_sched[3] != 0u) {{
        mtplx_p_csr_build(
            logits{csr_sh_call}, route_scores, expert_ids,
            unique_experts, pair_offsets, pair_indices, sync, tg, tid, sg, lane);
      }}
    }} {xrot_branch} {shared_branches} else if (kind == TASK_RGU) {{
      const uint32_t group_idx = arg_a;
      const uint32_t n_base = arg_b * 32u;
      const uint32_t beg = pair_offsets[group_idx];
      const uint32_t end = pair_offsets[group_idx + 1u];
      const uint32_t cnt = end - beg;
      if (cnt > 0u) {{
        const uint32_t is_up = sg & 1u;
        const uint32_t sub_off = (sg >> 1u) * 16u;
        const uint64_t expert_id = uint64_t(unique_experts[group_idx]);
        const uint64_t exp_w_off = expert_id * uint64_t(2u * P_INTER) * uint64_t(RGU_PACKED_K);
        const uint64_t exp_s_off = expert_id * uint64_t(2u * P_INTER) * uint64_t(RGU_NUM_GRP);
        const uint64_t branch_col_base = (is_up == 0u ? 0ull : uint64_t(P_INTER)) + uint64_t(n_base + sub_off);
#if MTPLX_HAS_METAL4_MPP
        if (cnt <= COLUMN_MAX_ROWS) {{
          {rgu_col_loop}
        }} else {{
          {rgu_nax_block}
        }}
#else
        {rgu_col_loop}
#endif
      }}
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      if (tid == 0u) {{
        const uint32_t done = mtplx_p_atomic_add_acq_rel(&gu_done[group_idx], 1u) + 1u;
        if (done == GU_COL_TILES) {{
          mtplx_p_atomic_or_rel(&sync->dn_ready_mask[group_idx >> 5u].value, 1u << (group_idx & 31u));
        }}
      }}
    }} else if (kind == TASK_RDN) {{
      const uint32_t group_idx = arg_a;
      const uint32_t ct_end = min(arg_b + DN_STEP, DN_COL_TILES);
      const uint32_t beg = pair_offsets[group_idx];
      const uint32_t end = pair_offsets[group_idx + 1u];
      const uint32_t cnt = end - beg;
      const uint64_t expert_id = uint64_t(unique_experts[group_idx]);
      const uint64_t exp_w_off = expert_id * uint64_t(P_HIDDEN) * uint64_t(RDN_PACKED_K);
      const uint64_t exp_s_off = expert_id * uint64_t(P_HIDDEN) * uint64_t(RDN_NUM_GRP);
      const uint32_t target_col_done = {rdn_target_expr};
      for (uint32_t dn_ct = arg_b; dn_ct < ct_end; ++dn_ct) {{
        device MTPLX_COH float* tile_slot = slot_buf + uint64_t(dn_ct) * uint64_t(P_PAIRS) * 64u;
        if (cnt > 0u) {{
          const uint32_t sg_col_base = dn_ct * 64u + sg * 16u;
#if MTPLX_HAS_METAL4_MPP
          if (cnt <= COLUMN_MAX_ROWS) {{
            {rdn_col_dispatch}
          }} else if (cnt <= 8u) {{
            mtplx_p_rdn_nax<8u>(
                h_grouped_raw, routed_dn_w, routed_dn_s{rdn_bias_call}, pair_indices, route_scores,
                tile_slot, tg, exp_w_off, exp_s_off, sg_col_base, sg * 16u, beg, cnt, sg, lane{rdn_lut_call});
          }} else {{
            for (uint32_t r_off = 0u; r_off < cnt; r_off += 16u) {{
              const uint32_t rcnt = min(16u, cnt - r_off);
              mtplx_p_rdn_nax<16u>(
                  h_grouped_raw, routed_dn_w, routed_dn_s{rdn_bias_call}, pair_indices, route_scores,
                  tile_slot, tg, exp_w_off, exp_s_off, sg_col_base, sg * 16u, beg + r_off, rcnt, sg, lane{rdn_lut_call});
            }}
          }}
#else
          {rdn_col_dispatch}
#endif
        }}
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (tid == 0u) {{
          const uint32_t done = mtplx_p_atomic_add_acq_rel(&col_done[dn_ct], 1u) + 1u;
          tg_sched[3] = (done == target_col_done) ? 1u : 0u;
        }}
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (tg_sched[3] != 0u) {{
          mtplx_p_combine_tile(tile_slot{cmb_sh_call}{cmb_res_call}, output, sync, dn_ct, tid);
        }}
      }}
    }}
  }}
"""
    return header, source, layout


def persistent_lut4_standalone_metal(
    *,
    rows: int = 8,
    hidden: int = 2048,
    inter: int = 512,
    num_experts: int = 256,
    top_k: int = 8,
    dtype: Any = mx.bfloat16,
    routed_mode: str = "lut4_lm",
    routed_bits: int = 4,
    routed_group: int = 32,
    down_mode: Optional[str] = None,
    down_bits: Optional[int] = None,
    down_group: Optional[int] = None,
    routed_h32: bool = True,
    routed_down_h32: Optional[bool] = None,
    has_gu_signs: bool = True,
    has_dn_signs: bool = True,
    gu_scale_dtype: Optional[Any] = None,
    dn_scale_dtype: Optional[Any] = None,
    norm_topk: bool = True,
    router_bits: int = 8,
    router_group: int = 64,
    has_shared: bool = True,
    shared_inter: int = 512,
    shared_bits: int = 8,
    shared_group: int = 64,
    shared_gate_bits: Optional[int] = None,
    shared_gate_group: Optional[int] = None,
    hc_count: int = 4,
    has_residual: bool = True,
    column_max_rows: int = 2,
    max_idle_spins: int = PERSISTENT_LUT4_DEFAULT_MAX_IDLE_SPINS,
    stream_hint: bool = True,
    force_m26_sync: bool = False,
) -> str:
    """Emit a complete compilable ``.metal`` unit for offline compiler / AIR checks."""

    dtype = check_stream_dtype(dtype, "moe_persistent_lut4")
    rm = str(routed_mode)
    dm = rm if down_mode is None else str(down_mode)
    use_gu_signs = bool(routed_h32 and rm == "lut4_lm" and has_gu_signs)
    use_dn_signs = bool((routed_h32 if routed_down_h32 is None else routed_down_h32) and dm == "lut4_lm" and has_dn_signs)
    g_sd = dtype if gu_scale_dtype is None else check_stream_dtype(gu_scale_dtype, "moe_persistent_lut4 gu_scale")
    d_sd = dtype if dn_scale_dtype is None else check_stream_dtype(dn_scale_dtype, "moe_persistent_lut4 dn_scale")
    stream_t = _lut4_metal_type(dtype)
    rgu_sc_t = _lut4_metal_type(g_sd)
    rdn_sc_t = _lut4_metal_type(d_sd)

    hdr, body, _ = _build_persistent_lut4_parts(
        rows=rows,
        hidden=hidden,
        inter=inter,
        num_experts=num_experts,
        top_k=top_k,
        dtype=dtype,
        routed_mode=rm,
        routed_bits=routed_bits,
        routed_group=routed_group,
        down_mode=dm,
        down_bits=down_bits,
        down_group=down_group,
        routed_h32=routed_h32,
        routed_down_h32=routed_down_h32,
        has_gu_signs=use_gu_signs,
        has_dn_signs=use_dn_signs,
        gu_scale_dtype=g_sd,
        dn_scale_dtype=d_sd,
        norm_topk=norm_topk,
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
        column_max_rows=column_max_rows,
        max_idle_spins=max_idle_spins,
        stream_hint=stream_hint,
        force_m26_sync=force_m26_sync,
    )
    in_names, out_names = _plut_buffer_names(
        routed_mode=rm,
        down_mode=dm,
        has_gu_signs=use_gu_signs,
        has_dn_signs=use_dn_signs,
        has_shared=has_shared,
        has_residual=has_residual,
    )
    u32_names = {"router_w", "routed_gu_w", "routed_dn_w", "sgate_w", "sgu_w", "sdn_w"}
    i8_names = {"gu_signs", "dn_signs"}
    params: list[str] = []
    for slot, name in enumerate(in_names):
        if name in u32_names:
            c_t = "uint32_t"
        elif name in i8_names:
            c_t = "int8_t"
        elif name in ("routed_gu_s", "routed_gu_b"):
            c_t = rgu_sc_t
        elif name in ("routed_dn_s", "routed_dn_b"):
            c_t = rdn_sc_t
        else:
            c_t = stream_t
        params.append(f"    const device {c_t}* {name} [[buffer({slot})]]")
    params.append(f"    device uint32_t* {out_names[0]} [[buffer({len(in_names)})]]")
    params.extend(
        [
            "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
            "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
            "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
        ]
    )
    sig = ",\n".join(params)
    return (
        f"{hdr}\n"
        f"[[kernel, max_total_threads_per_threadgroup({PERSISTENT_LUT4_THREADS})]]\n"
        f"void {PERSISTENT_LUT4_KERNEL_PREFIX}check(\n"
        f"{sig}\n"
        f") {{\n"
        f"{body}\n"
        f"}}\n"
    )


@lru_cache(maxsize=64)
def _persistent_lut4_kernel(
    rows: int,
    hidden: int,
    inter: int,
    num_experts: int,
    top_k: int,
    dtype: Any,
    routed_mode: str,
    routed_bits: int,
    routed_group: int,
    down_mode: str,
    down_bits: int,
    down_group: int,
    routed_h32: bool,
    routed_down_h32: bool,
    has_gu_signs: bool,
    has_dn_signs: bool,
    gu_scale_dtype: Any,
    dn_scale_dtype: Any,
    norm_topk: bool,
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
    column_max_rows: int,
    max_idle_spins: int,
    stream_hint: bool,
    force_m26_sync: bool = False,
) -> tuple[Any, PersistentLut4Layout]:
    hdr, body, layout = _build_persistent_lut4_parts(
        rows=rows,
        hidden=hidden,
        inter=inter,
        num_experts=num_experts,
        top_k=top_k,
        dtype=dtype,
        routed_mode=routed_mode,
        routed_bits=routed_bits,
        routed_group=routed_group,
        down_mode=down_mode,
        down_bits=down_bits,
        down_group=down_group,
        routed_h32=routed_h32,
        routed_down_h32=routed_down_h32,
        has_gu_signs=has_gu_signs,
        has_dn_signs=has_dn_signs,
        gu_scale_dtype=gu_scale_dtype,
        dn_scale_dtype=dn_scale_dtype,
        norm_topk=norm_topk,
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
        column_max_rows=column_max_rows,
        max_idle_spins=max_idle_spins,
        stream_hint=stream_hint,
        force_m26_sync=force_m26_sync,
    )
    in_names, out_names = _plut_buffer_names(
        routed_mode=routed_mode,
        down_mode=down_mode,
        has_gu_signs=has_gu_signs,
        has_dn_signs=has_dn_signs,
        has_shared=has_shared,
        has_residual=has_residual,
    )
    rm_t = "lm4" if routed_mode == "lut4_lm" else f"af{routed_bits}"
    dm_t = "lm4" if down_mode == "lut4_lm" else f"af{down_bits}"
    h32_t = f"_h{int(routed_h32)}{int(has_gu_signs)}{int(routed_down_h32)}{int(has_dn_signs)}"
    sc_t = f"_sc{_lut4_dtype_tag(gu_scale_dtype)}_{_lut4_dtype_tag(dn_scale_dtype)}"
    sh_t = (
        f"_si{shared_inter}_sb{shared_bits}g{shared_group}_sg{shared_gate_bits}g{shared_gate_group}"
        if has_shared
        else "_nosh"
    )
    res_t = f"_res{hc_count}" if has_residual else "_blk"
    sp_t = "" if max_idle_spins == PERSISTENT_LUT4_DEFAULT_MAX_IDLE_SPINS else f"_sp{max_idle_spins}"
    st_t = "" if stream_hint else "_nost"
    m26_t = "_m26sync" if force_m26_sync else ""
    name = (
        f"{PERSISTENT_LUT4_KERNEL_PREFIX}m{rows}_h{hidden}_i{inter}_e{num_experts}_k{top_k}"
        f"_n{int(norm_topk)}_{rm_t}g{routed_group}_{dm_t}g{down_group}{h32_t}{sc_t}"
        f"_rt{router_bits}g{router_group}{sh_t}{res_t}_cm{column_max_rows}{sp_t}{st_t}{m26_t}"
        f"{kernel_suffix(dtype)}"
    )
    kern = mx.fast.metal_kernel(
        name=name,
        input_names=in_names,
        output_names=out_names,
        header=hdr,
        source=body,
        ensure_row_contiguous=True,
    )
    return kern, layout


def forward_lut4_tensors(
    flat_x: mx.array,
    router_pack: tuple[mx.array, mx.array, mx.array],
    routed_gu_pack: tuple[mx.array, mx.array, Optional[mx.array]],
    routed_dn_pack: tuple[mx.array, mx.array, Optional[mx.array]],
    *,
    num_experts: int,
    top_k: int,
    inter: int,
    norm_topk: bool = True,
    routed_mode: str = "lut4_lm",
    routed_bits: int = 4,
    routed_group: int = 32,
    down_mode: Optional[str] = None,
    down_bits: Optional[int] = None,
    down_group: Optional[int] = None,
    routed_h32: bool = True,
    routed_down_h32: Optional[bool] = None,
    gu_signs: Optional[mx.array] = None,
    dn_signs: Optional[mx.array] = None,
    router_bits: int = 8,
    router_group: int = 64,
    sgate_pack: Optional[tuple[mx.array, mx.array, mx.array]] = None,
    sgu_pack: Optional[tuple[mx.array, mx.array, mx.array]] = None,
    sdn_pack: Optional[tuple[mx.array, mx.array, mx.array]] = None,
    shared_inter: int = 0,
    shared_bits: int = 8,
    shared_group: int = 64,
    shared_gate_bits: Optional[int] = None,
    shared_gate_group: Optional[int] = None,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
    workers: Optional[int] = None,
    column_max_rows: int = 2,
    max_idle_spins: int = PERSISTENT_LUT4_DEFAULT_MAX_IDLE_SPINS,
    stream_hint: Optional[bool] = None,
    force_m26_sync: Optional[bool] = None,
) -> mx.array:
    """Execute wait-free continuation-scheduled persistent LUT4 NAX MoE (Class C).

    Uses one zero-initialized packed ``uint32`` output buffer (``init_value=0.0``)
    so every input stays strictly ``!"air.read"`` and zero ``const_cast`` writes
    occur. Returns a zero-copy ``mx.view`` slice over byte offset 0.
    """

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError(
            "moe_persistent_lut4.forward_lut4_tensors requires the Metal GPU device"
        )
    rows, hidden = int(flat_x.shape[0]), int(flat_x.shape[1])
    dtype = check_stream_dtype(flat_x.dtype, "moe_persistent_lut4")
    rm = str(routed_mode)
    rb = int(routed_bits)
    rg = int(routed_group)
    dm = rm if down_mode is None else str(down_mode)
    db = rb if down_bits is None else int(down_bits)
    dg = rg if down_group is None else int(down_group)
    use_gu_h32 = bool(routed_h32 and rm == "lut4_lm")
    use_dn_h32 = bool((routed_h32 if routed_down_h32 is None else routed_down_h32) and dm == "lut4_lm")
    use_gu_signs = bool(use_gu_h32 and gu_signs is not None)
    use_dn_signs = bool(use_dn_h32 and dn_signs is not None)
    has_shared = sgate_pack is not None and sgu_pack is not None and sdn_pack is not None
    si = int(shared_inter) if has_shared else 0
    sb = int(shared_bits)
    sg_sz = int(shared_group)
    sgb = sb if shared_gate_bits is None else int(shared_gate_bits)
    sgg = sg_sz if shared_gate_group is None else int(shared_gate_group)
    has_residual = hyper is not None and inject is not None
    hc = int(inject.shape[-1]) if has_residual else 1
    g_sd = check_stream_dtype(routed_gu_pack[1].dtype, "moe_persistent_lut4 gu_scale")
    d_sd = check_stream_dtype(routed_dn_pack[1].dtype, "moe_persistent_lut4 dn_scale")

    if rm == "lut4_lm" and routed_gu_pack[2] is not None:
        raise ValueError("moe_persistent_lut4: lut4_lm gate_up requires biases=None")
    if rm != "lut4_lm" and routed_gu_pack[2] is None:
        raise ValueError("moe_persistent_lut4: affine gate_up requires non-None biases")
    if dm == "lut4_lm" and routed_dn_pack[2] is not None:
        raise ValueError("moe_persistent_lut4: lut4_lm down requires biases=None")
    if dm != "lut4_lm" and routed_dn_pack[2] is None:
        raise ValueError("moe_persistent_lut4: affine down requires non-None biases")
    if use_gu_signs:
        assert gu_signs is not None
        if gu_signs.ndim != 1 or int(gu_signs.shape[0]) != hidden or gu_signs.dtype != mx.int8:
            raise ValueError(f"moe_persistent_lut4: invalid gu_signs {tuple(gu_signs.shape)} {gu_signs.dtype}")
    if use_dn_signs:
        assert dn_signs is not None
        if dn_signs.ndim != 1 or int(dn_signs.shape[0]) != int(inter) or dn_signs.dtype != mx.int8:
            raise ValueError(f"moe_persistent_lut4: invalid dn_signs {tuple(dn_signs.shape)} {dn_signs.dtype}")

    if not persistent_lut4_supported(
        hidden,
        int(inter),
        int(num_experts),
        int(top_k),
        rows=rows,
        routed_mode=rm,
        routed_bits=rb,
        routed_group=rg,
        down_mode=dm,
        down_bits=db,
        down_group=dg,
        routed_h32=use_gu_h32,
        routed_down_h32=use_dn_h32,
        shared_bits=sb,
        shared_group=sg_sz,
        shared_inter=si if has_shared else None,
        router_bits=int(router_bits),
        router_group=int(router_group),
        shared_gate_bits=sgb,
        shared_gate_group=sgg,
        has_shared=has_shared,
        hc_count=hc,
        dtype=dtype,
        gu_scale_dtype=g_sd,
        dn_scale_dtype=d_sd,
    ):
        raise ValueError(
            f"moe_persistent_lut4: unsupported geometry/packing M={rows} H={hidden} "
            f"I={inter} E={num_experts} K={top_k} gu={rm}:{rb}g{rg} dn={dm}:{db}g{dg}"
        )

    w_cnt = persistent_lut4_worker_count() if workers is None else int(workers)
    if w_cnt < 1:
        raise ValueError(f"moe_persistent_lut4: workers must be >= 1, got {w_cnt}")
    use_stream = stream_weight_hint_enabled() if stream_hint is None else bool(stream_hint)
    use_m26_sync = persistent_lut4_force_m26_sync() if force_m26_sync is None else bool(force_m26_sync)

    kern, layout = _persistent_lut4_kernel(
        rows,
        hidden,
        int(inter),
        int(num_experts),
        int(top_k),
        dtype,
        rm,
        rb,
        rg,
        dm,
        db,
        dg,
        use_gu_h32,
        use_dn_h32,
        use_gu_signs,
        use_dn_signs,
        g_sd,
        d_sd,
        bool(norm_topk),
        int(router_bits),
        int(router_group),
        has_shared,
        si,
        sb,
        sg_sz,
        sgb,
        sgg,
        hc,
        has_residual,
        int(column_max_rows),
        int(max_idle_spins),
        use_stream,
        use_m26_sync,
    )
    inputs: list[mx.array] = [flat_x, *router_pack, routed_gu_pack[0], routed_gu_pack[1]]
    if rm != "lut4_lm":
        assert routed_gu_pack[2] is not None
        inputs.append(routed_gu_pack[2])
    inputs.extend([routed_dn_pack[0], routed_dn_pack[1]])
    if dm != "lut4_lm":
        assert routed_dn_pack[2] is not None
        inputs.append(routed_dn_pack[2])
    if use_gu_signs:
        assert gu_signs is not None
        inputs.append(gu_signs)
    if use_dn_signs:
        assert dn_signs is not None
        inputs.append(dn_signs)
    if has_shared:
        assert sgate_pack is not None and sgu_pack is not None and sdn_pack is not None
        inputs.extend([*sgate_pack, *sgu_pack, *sdn_pack])
    if has_residual:
        assert hyper is not None and inject is not None
        inputs.extend([hyper, inject])

    (packed_out,) = kern(
        inputs=inputs,
        grid=(w_cnt * PERSISTENT_LUT4_THREADS, 1, 1),
        threadgroup=(PERSISTENT_LUT4_THREADS, 1, 1),
        output_shapes=[(layout.total_u32,)],
        output_dtypes=[mx.uint32],
        init_value=0.0,
    )
    out_view = mx.view(packed_out[: layout.out_u32], dtype)
    if has_residual:
        assert hyper is not None
        return out_view.reshape(*hyper.shape)
    return out_view.reshape(rows, hidden)


__all__ = [
    "BATCH_SYNC_COUNTERS",
    "CACHE_LINE_BYTES",
    "KERNEL_NAME_PREFIX",
    "MTL_FORWARD_PROGRESS_USAGE_SIMDGROUP_PARALLEL",
    "PERSISTENT_EMULATED_ENV",
    "PERSISTENT_ENV",
    "PERSISTENT_LUT4_ALIGN_BYTES",
    "PERSISTENT_LUT4_CSR_BYTES",
    "PERSISTENT_LUT4_DEFAULT_MAX_IDLE_SPINS",
    "PERSISTENT_LUT4_DN_BN",
    "PERSISTENT_LUT4_ENV",
    "PERSISTENT_LUT4_FORCE_M26_SYNC_ENV",
    "PERSISTENT_LUT4_GU_BN",
    "PERSISTENT_LUT4_KERNEL_PREFIX",
    "PERSISTENT_LUT4_MASK_WORDS",
    "PERSISTENT_LUT4_MAX_EXPERTS",
    "PERSISTENT_LUT4_MAX_PAIRS",
    "PERSISTENT_LUT4_MAX_ROWS",
    "PERSISTENT_LUT4_MAX_TG_BYTES",
    "PERSISTENT_LUT4_MAX_TOP_K",
    "PERSISTENT_LUT4_MIN_GPU_CORES",
    "PERSISTENT_LUT4_MIN_ROWS",
    "PERSISTENT_LUT4_MIN_TOP_K",
    "PERSISTENT_LUT4_PAIR_LUT_BYTES",
    "PERSISTENT_LUT4_RT_BN",
    "PERSISTENT_LUT4_SCHED_BYTES",
    "PERSISTENT_LUT4_SIMDGROUPS",
    "PERSISTENT_LUT4_SUPPORTED_MODES",
    "PERSISTENT_LUT4_SYNC_HEADER_SLOTS",
    "PERSISTENT_LUT4_THREADS",
    "PERSISTENT_LUT4_UNION_M4_BYTES",
    "PERSISTENT_SIMDGROUPS",
    "PERSISTENT_THREADS",
    "SINGLE_PASS_GU_ENV",
    "STREAM_HINT_ENV",
    "PersistentLut4Layout",
    "PersistentSyncLayout",
    "agx3_or_newer",
    "agx3_or_newer_for_architecture",
    "apple11_or_newer_for_architecture",
    "build_persistent_moe_header",
    "build_persistent_moe_source",
    "decline_counters",
    "forward_lut4_tensors",
    "forward_progress_simdgroup_parallel_available",
    "forward_tensors",
    "gpu_core_count",
    "lut4_decline_counters",
    "occupancy_persistent_available",
    "persistent_descriptor_selectors_available",
    "persistent_lut4_available",
    "persistent_lut4_decline_reason",
    "persistent_lut4_enabled",
    "persistent_lut4_force_m26_sync",
    "persistent_lut4_layout",
    "persistent_lut4_standalone_metal",
    "persistent_lut4_supported",
    "persistent_lut4_tg_memory_bytes",
    "persistent_lut4_worker_count",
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
    "reset_lut4_decline_counters",
    "single_pass_gu_enabled",
    "stream_load_metal_header",
    "stream_weight_hint_enabled",
]
