"""The one tensor-unit (NAX) detector.

Two detectors used to answer "does this Mac have Metal 4 tensor units":
``nax_verify`` matched the GPU architecture string against the exact prefix
``applegpu_g17`` and honored the rehearsal switch; ``qsa_indexer_select``
parsed the generation number (17 or newer, 18 for the phone class) and
ignored the switch. A generation-18 GPU would have received the Flash-Next
prefill lanes and lost every 27B verify lane, and an M5 could not rehearse
the Flash-Next prefill path an M1 to M4 runs.

Two questions, two functions:

* ``nax_hardware_available()`` is the hardware truth (GPU generation and
  the macOS floor), memoized for the life of the process. Code that mirrors
  what MLX itself does on this machine (the TF32 numerics of its float32
  GEMM) must read this one: MLX does not know about our rehearsal switch.
* ``nax_available()`` is the route gate every lane reads: the hardware
  truth unless ``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`` asks this Mac to take
  the code path an M1 to M4 takes. The switch is read per call.

The parser mirrors MLX 0.31.2 and 0.32.2 ``is_nax_available``: macOS 26.2 or
newer; the last two digits of the architecture are the generation and the
final letter the device class; phone class ``p`` needs generation 18, every
other class 17. Unknown formats fail closed.
"""

from __future__ import annotations

import os
import platform
import re
from functools import lru_cache

import mlx.core as mx

FORCE_FALLBACK_ENV = "MTPLX_FORCE_GPU_FAMILY_FALLBACK"
_TRUTHY = {"1", "true", "on", "yes"}


def nax_available_for_platform(
    macos_version: str | None, architecture: str | None
) -> bool:
    """Pure parser: is this (macOS version, GPU architecture) a NAX machine?"""

    if not isinstance(macos_version, str) or not isinstance(architecture, str):
        return False
    version_match = re.match(r"^\s*(\d+)\.(\d+)(?:\.\d+)?(?:\D.*)?$", macos_version)
    if version_match is None:
        return False
    version = (int(version_match.group(1)), int(version_match.group(2)))
    if version < (26, 2):
        return False

    arch_match = re.search(r"(\d{2})([pgsd])$", architecture.lower())
    if arch_match is None:
        return False
    generation = int(arch_match.group(1))
    suffix = arch_match.group(2)
    return generation >= (18 if suffix == "p" else 17)


def gpu_architecture() -> str | None:
    """The Metal GPU's architecture string, for example ``applegpu_g17s``."""

    info = None
    device_info = getattr(mx, "device_info", None)
    if callable(device_info):
        try:
            # Capability is about the Metal GPU even if a CPU parity test has
            # temporarily changed MLX's default device.
            info = device_info(mx.gpu)
        except TypeError:
            try:
                info = device_info()
            except (AttributeError, RuntimeError, TypeError, ValueError):
                info = None
        except (AttributeError, RuntimeError, ValueError):
            info = None
    if not isinstance(info, dict):
        # Compatibility fallback for an MLX release without mx.device_info.
        metal_device_info = getattr(getattr(mx, "metal", None), "device_info", None)
        if callable(metal_device_info):
            try:
                info = metal_device_info()
            except (AttributeError, RuntimeError, TypeError, ValueError):
                info = None
    architecture = info.get("architecture") if isinstance(info, dict) else None
    return architecture if isinstance(architecture, str) else None


@lru_cache(maxsize=1)
def nax_hardware_available() -> bool:
    """GPU generation + macOS floor. Immutable for the process: memoized."""

    try:
        macos_version = platform.mac_ver()[0]
    except (OSError, RuntimeError, TypeError, ValueError):
        return False
    return nax_available_for_platform(macos_version, gpu_architecture())


def gpu_family_fallback_forced() -> bool:
    """The rehearsal switch: pretend this GPU has no tensor units.

    Read per call. Memoizing it froze the value at the first probe, so
    setting the switch after import (profiles, tests) silently did nothing.
    """

    return str(os.environ.get(FORCE_FALLBACK_ENV, "")).strip().lower() in _TRUTHY


def dual_die_gpu() -> bool:
    """Metal reports the dual-die GPU class independently of tensor-unit support."""
    return re.search(r"\d{2}d$", (gpu_architecture() or "").lower()) is not None


def nax_available() -> bool:
    """The route gate: tensor units present AND not rehearsing their absence."""

    if gpu_family_fallback_forced():
        return False
    return nax_hardware_available()


nax_available.cache_clear = nax_hardware_available.cache_clear  # type: ignore[attr-defined]


LOSSLESS_DFLASH2_MIN_RAM_BYTES = 36 * 1024**3
LOSSLESS_DFLASH2_MIN_RAM_BY_FAMILY: dict[str, int] = {
    "qwen4_moe": 36 * 1024**3,
    "qwen4_moe_text": 36 * 1024**3,
    "inkling2_loop": 32 * 1024**3,
    "inkling2": 32 * 1024**3,
    "inkling": 32 * 1024**3,
    "nemochonk": 48 * 1024**3,
    "nemochonk_text": 48 * 1024**3,
    "nemochonk_mtp": 48 * 1024**3,
    "mistral_large5": 48 * 1024**3,
}
LOSSLESS_DFLASH2_FAMILIES = frozenset(LOSSLESS_DFLASH2_MIN_RAM_BY_FAMILY)


def lossless_default_dflash2_min_ram_bytes(family: str | None = None) -> int:
    """Minimum effective RAM required for Lossless default-ON DFlash2.

    Per-family floors:
    - ``qwen4_moe`` / ``qwen4_moe_text``: 36 GiB (Bare 22.9 GB + 0.85 GB
      drafter fits cleanly in 36 GB with SSD n-gram).
    - ``inkling2_loop`` / ``inkling2`` / ``inkling``: 32 GiB (Bare 14.9 GB +
      1.0 GB drafter fits cleanly in 32 GB, while 24 GB stays on bundled DSpark).
    - Fallback when ``family`` is ``None`` or unrecognized: 36 GiB.
    """
    if family is None:
        return LOSSLESS_DFLASH2_MIN_RAM_BYTES
    norm = str(family).strip().lower().replace("-", "_")
    return LOSSLESS_DFLASH2_MIN_RAM_BY_FAMILY.get(norm, LOSSLESS_DFLASH2_MIN_RAM_BYTES)


def auto_prefers_embedded_mtp(family: str | None) -> bool:
    """Nano uses its own drafts on tensor-unit Macs in both Lossless and S-Mode."""
    return (
        family in {"nemochonk", "nemochonk_text", "nemochonk_mtp", "mistral_large5"}
        and nax_available()
    )


def lossless_default_dflash2_eligible(
    family: str | None = None,
    *,
    total_ram_bytes: int | None = None,
    memory_budget_bytes: int | None = None,
) -> bool:
    """True when ``--speculation auto`` in Lossless should default to DFlash2.

    Eligible on all Apple Silicon Macs (M1-M5+) meeting the per-family
    effective RAM floor (host RAM clamped by ``MTPLX_MEMORY_BUDGET``):
    - ``qwen4_moe`` / ``qwen4_moe_text``: >= 36 GiB (static M=4 on M1-M4,
      Adaptive (4, 8) on M5+),
    - ``inkling2_loop`` / ``inkling2`` / ``inkling``: >= 32 GiB (adaptive tree
      budget capped at hw_cap=8 on M1-M4 and 16 on M5+),
    - Nano: >= 48 GiB on M1-M4. Tensor-unit Macs default to embedded MTP.
    - fallback when ``family`` is ``None``: >= 36 GiB.
    """
    if family is not None:
        norm = str(family).strip().lower().replace("-", "_")
        if norm not in LOSSLESS_DFLASH2_FAMILIES:
            return False
        # Keep the sidecar available for explicit block drafting.
        if auto_prefers_embedded_mtp(norm):
            return False
    min_ram = lossless_default_dflash2_min_ram_bytes(family)
    from mtplx.memory_plan import effective_planning_ram_bytes

    eff_ram = effective_planning_ram_bytes(
        total_ram_bytes=total_ram_bytes,
        memory_budget_bytes=memory_budget_bytes,
    )
    return eff_ram is not None and eff_ram >= min_ram
