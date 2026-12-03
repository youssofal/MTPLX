"""Persistent versioned kernel verdict table, off-load-path parity verifier,
and steady-state serving pipeline guard for MTPLX v3.

Why this exists (P1-13 / H15):
- First-boot startup overhead previously grew by ~+13 s because synchronous
  exactness probes and live timing races ran inline on the interactive model
  load path.
- Runtime variant selection must NEVER run live timing races on boot: variant
  selection is resolved in O(1) from a versioned verdict table keyed by the
  strict 5-tuple environment/ABI key plus kernel/profile identity:
  ``(gpu_family, os_build, mlx_version, kernel_source_hash, native_api_version)``
  along with ``(kernel_id, profile_sig)``.
- Bit-parity checks remain mandatory for safety, but stay cached on disk and
  execute off the interactive model load path via ``DeferredParityVerifier``.
- Steady-state serving must create ZERO new GPU compute pipelines
  (``pipelines_created_while_serving == 0``), and model-owned pipeline/program
  pins are bounded and retired cleanly across ``A -> B -> A`` reloads.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import platform
import re
import tempfile
import threading
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

from .contracts import ChipTier, NATIVE_API_VERSION

logger = logging.getLogger(__name__)

VERDICT_TABLE_SCHEMA_VERSION = 1
VERDICT_TABLE_ENV_VAR = "MTPLX_VERDICT_TABLE"
VERDICT_TABLE_PATH_ENV_VAR = "MTPLX_VERDICT_TABLE_PATH"
DEFAULT_VERDICT_TABLE_PATH = (
    Path.home() / ".mtplx" / "cache" / "kernel_verdicts.json"
)
MAX_VERDICT_ENTRIES = 1024
DEFAULT_MAX_PIPELINE_BUDGET = 256

_FALSY = frozenset({"0", "false", "off", "no", "disable", "disabled"})
_TRUTHY = frozenset({"1", "true", "on", "yes", "enable", "enabled"})

_KEY_FIELDS = (
    "gpu_family",
    "os_build",
    "mlx_version",
    "kernel_source_hash",
    "native_api_version",
    "kernel_id",
    "profile_sig",
)

# Valid exactness classes (P1-13 / Astra P2-1)
EXACTNESS_CLASS_A = "class_a_bitwise"
EXACTNESS_CLASS_B = "class_b_ulp_bounded"
EXACTNESS_CLASS_C = "class_c_lossy"
_VALID_EXACTNESS_CLASSES = frozenset(
    {EXACTNESS_CLASS_A, EXACTNESS_CLASS_B, EXACTNESS_CLASS_C}
)


def verdict_table_enabled(env: Mapping[str, str] | None = None) -> bool:
    """True unless disabled by ``MTPLX_VERDICT_TABLE=0`` or
    ``MTPLX_KERNEL_SELFCHECK_CACHE=0``.
    """
    source = os.environ if env is None else env
    for key in (VERDICT_TABLE_ENV_VAR, "MTPLX_KERNEL_SELFCHECK_CACHE"):
        raw = source.get(key)
        if raw is None:
            continue
        token = str(raw).strip().lower()
        if token in _FALSY:
            return False
    return True


def default_verdict_table_path(env: Mapping[str, str] | None = None) -> Path:
    """Resolve the on-disk verdict table path."""
    source = os.environ if env is None else env
    override = str(source.get(VERDICT_TABLE_PATH_ENV_VAR) or "").strip()
    if override:
        return Path(override).expanduser()
    return DEFAULT_VERDICT_TABLE_PATH


def _sysctl_string(name: bytes) -> str:
    """PATH-immune macOS sysctl string query via libc."""
    try:
        libc = ctypes.CDLL(None)
        buf = ctypes.create_string_buffer(128)
        size = ctypes.c_size_t(ctypes.sizeof(buf))
        rc = libc.sysctlbyname(name, buf, ctypes.byref(size), None, 0)
        if rc == 0:
            return buf.value.decode("utf-8", errors="replace").strip()
    except Exception:
        pass
    return ""


def detect_os_build() -> str:
    """Return ``<macos_version>/<kern.osversion>`` (e.g. ``27.0.1/26A434``).

    Captures the exact macOS build number so Metal compiler/driver updates in
    point releases or seed builds automatically invalidate cached verdicts.
    """
    try:
        mac_ver = (platform.mac_ver()[0] or "").strip()
    except Exception:
        mac_ver = ""
    build = _sysctl_string(b"kern.osversion")
    if not build:
        try:
            build = (platform.release() or "").strip()
        except Exception:
            build = ""
    if mac_ver and build:
        return f"{mac_ver}/{build}"
    if build:
        return build
    if mac_ver:
        return mac_ver
    return platform.platform() or "unknown"


def detect_native_api_version() -> int:
    """Return the active native engine ABI/API version integer."""
    try:
        return int(NATIVE_API_VERSION)
    except Exception:
        return 2


def detect_mlx_version() -> str:
    """Best-effort installed MLX version string without touching GPU devices."""
    try:
        from importlib import metadata

        ver = metadata.version("mlx")
        if ver:
            return str(ver)
    except Exception:
        pass
    try:
        import mlx.core as mx

        ver = getattr(mx, "__version__", None)
        if ver:
            return str(ver)
    except Exception:
        pass
    return "unknown"


def detect_gpu_family() -> str:
    """Return the Apple GPU family identifier (e.g. ``applegpu_g17s``)."""
    try:
        from ..nax_detect import gpu_architecture

        arch = gpu_architecture()
        if arch:
            return str(arch)
    except Exception:
        pass
    try:
        machine = platform.machine() or ""
        processor = platform.processor() or ""
        combined = "/".join(p for p in (machine, processor) if p)
        if combined:
            return combined
    except Exception:
        pass
    return "unknown"


def chip_tier_from_gpu_family(
    gpu_family: str | None,
    *,
    force_non_nax: bool = False,
) -> ChipTier:
    """Map an Apple GPU family string (e.g. ``applegpu_g17s``) to ``ChipTier``."""
    raw = str(gpu_family or "").strip().lower()
    match = re.search(r"g(\d{2})([pgsd])?", raw)
    if match is None:
        match = re.search(r"(\d{2})([pgsd])$", raw)
    if match is None:
        return ChipTier.M1_M2
    gen = int(match.group(1))
    suffix = match.group(2) or ""
    nax_floor = 18 if suffix == "p" else 17
    if gen >= nax_floor and not force_non_nax:
        return ChipTier.M5_NAX
    if gen >= 15:
        return ChipTier.M3_M4
    return ChipTier.M1_M2


@dataclass(frozen=True)
class VerdictKey:
    """Strict lookup key for a persisted kernel verdict.

    Every one of the five environment/ABI coordinates
    ``(gpu_family, os_build, mlx_version, kernel_source_hash, native_api_version)``
    plus ``(kernel_id, profile_sig)`` participates in invalidation.
    """

    gpu_family: str
    os_build: str
    mlx_version: str
    kernel_source_hash: str
    native_api_version: int
    kernel_id: str
    profile_sig: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "gpu_family", str(self.gpu_family))
        object.__setattr__(self, "os_build", str(self.os_build))
        object.__setattr__(self, "mlx_version", str(self.mlx_version))
        object.__setattr__(self, "kernel_source_hash", str(self.kernel_source_hash))
        object.__setattr__(self, "native_api_version", int(self.native_api_version))
        object.__setattr__(self, "kernel_id", str(self.kernel_id))
        object.__setattr__(self, "profile_sig", str(self.profile_sig))

    def env_tuple(self) -> tuple[str, str, str, str, int]:
        """The core 5-tuple environment/ABI invalidation key."""
        return (
            self.gpu_family,
            self.os_build,
            self.mlx_version,
            self.kernel_source_hash,
            self.native_api_version,
        )

    def as_tuple(self) -> tuple[str, str, str, str, int, str, str]:
        return (
            self.gpu_family,
            self.os_build,
            self.mlx_version,
            self.kernel_source_hash,
            self.native_api_version,
            self.kernel_id,
            self.profile_sig,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu_family": self.gpu_family,
            "os_build": self.os_build,
            "mlx_version": self.mlx_version,
            "kernel_source_hash": self.kernel_source_hash,
            "native_api_version": self.native_api_version,
            "kernel_id": self.kernel_id,
            "profile_sig": self.profile_sig,
        }

    def cache_key(self) -> str:
        encoded = json.dumps(
            list(self.as_tuple()),
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class KernelVerdict:
    """Validated kernel variant verdict.

    ``timing_race_eliminated`` is always ``True`` in v3: variant selection comes
    from the shipped pre-qualified table or persisted verdict table, never from
    boot-time live timing races.
    """

    status: str
    chosen_variant: str
    exactness_class: str = EXACTNESS_CLASS_B
    dmax: float = 0.0
    tolerance: float = 0.0
    timing_race_eliminated: bool = True
    recorded_at: float = 0.0
    source: str = "verdict_table"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": str(self.status),
            "chosen_variant": str(self.chosen_variant),
            "exactness_class": str(self.exactness_class),
            "dmax": float(self.dmax),
            "tolerance": float(self.tolerance),
            "timing_race_eliminated": bool(self.timing_race_eliminated),
            "recorded_at": float(self.recorded_at),
            "source": str(self.source),
        }


def make_verdict_key(
    *,
    kernel_id: str,
    kernel_source_hash: str,
    profile_sig: str = "",
    gpu_family: str | None = None,
    os_build: str | None = None,
    mlx_version: str | None = None,
    native_api_version: int | None = None,
) -> VerdictKey:
    """Build a ``VerdictKey`` using live host detection for omitted fields."""
    return VerdictKey(
        gpu_family=detect_gpu_family() if gpu_family is None else str(gpu_family),
        os_build=detect_os_build() if os_build is None else str(os_build),
        mlx_version=detect_mlx_version() if mlx_version is None else str(mlx_version),
        kernel_source_hash=str(kernel_source_hash),
        native_api_version=(
            detect_native_api_version()
            if native_api_version is None
            else int(native_api_version)
        ),
        kernel_id=str(kernel_id),
        profile_sig=str(profile_sig),
    )


# Shipped pre-qualified variants by (ChipTier, kernel_id) -> (variant, exactness_class).
# Eliminates all 119 boot-time timing races by providing deterministic O(1)
# chip-qualified selection on first boot before deferred parity verification runs.
SHIPPED_PREQUALIFIED_VARIANTS: dict[tuple[ChipTier, str], tuple[str, str]] = {
    # --- M5 NAX (Apple10 / G17+) ---
    (ChipTier.M5_NAX, "qmm_m4"): ("vk_k_split_m4_g17", EXACTNESS_CLASS_B),
    (ChipTier.M5_NAX, "qmm_m4_wide"): ("vk_msg_wide_m4_g17", EXACTNESS_CLASS_B),
    (ChipTier.M5_NAX, "qmm_m6"): ("vk_k_split_m6_g17", EXACTNESS_CLASS_B),
    (ChipTier.M5_NAX, "qmm_m6_wide"): ("vk_msg_wide_m6_g17", EXACTNESS_CLASS_B),
    (ChipTier.M5_NAX, "qmm_m16_nax"): ("nax_tile_m16_g17", EXACTNESS_CLASS_B),
    (ChipTier.M5_NAX, "gqa_packed_sdpa"): ("gqa_packed_tail_simd", EXACTNESS_CLASS_B),
    (ChipTier.M5_NAX, "nax_flash_sdpa"): ("nax_flash_d256_g17", EXACTNESS_CLASS_B),
    (ChipTier.M5_NAX, "nax_flash_dsplit_sdpa"): ("nax_flash_dsplit_g17", EXACTNESS_CLASS_B),
    (ChipTier.M5_NAX, "nax_tile_sdpa"): ("nax_tile_directv_g17", EXACTNESS_CLASS_B),
    (ChipTier.M5_NAX, "fused_add_rmsnorm"): ("fused_add_rmsnorm_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M5_NAX, "fused_gdn_norm_gate"): ("fused_gdn_norm_gate_simd", EXACTNESS_CLASS_B),
    (ChipTier.M5_NAX, "gdn_postconv_inline_g"): ("gdn_postconv_tgy4", EXACTNESS_CLASS_B),
    (ChipTier.M5_NAX, "gdn_postconv_headquarter"): ("gdn_postconv_headquarter", EXACTNESS_CLASS_B),
    (ChipTier.M5_NAX, "qwen_row_owned_router"): ("qwen_row_owned_router_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M5_NAX, "qwen_combine_tail_m1_m2"): ("qwen_combine_tail_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M5_NAX, "prism_fused_rotation"): ("hadamard_rotate_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M5_NAX, "bonsai_ternary_qmv"): ("ternary_qmv_simd", EXACTNESS_CLASS_B),
    (ChipTier.M5_NAX, "qwen4_hc_prefill_read"): ("hc_prefill_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M5_NAX, "qwen4_gdn_gated_norm"): ("gdn_gated_norm_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M5_NAX, "qwen4_gdn_prefill_prework"): ("gdn_prefill_prework_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M5_NAX, "qwen4_moe_prefill_combine"): ("qwen4_moe_combine_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M5_NAX, "v3_moe_panel"): ("panel_v2_nax_g17", EXACTNESS_CLASS_B),
    (ChipTier.M5_NAX, "v3_qsa_indexer"): ("qsa_indexer_nax_g17", EXACTNESS_CLASS_B),
    (ChipTier.M5_NAX, "v3_dense_sdpa_dim_major"): ("sdpa_dim_major_nax_g17", EXACTNESS_CLASS_B),
    (ChipTier.M5_NAX, "v3_gdn_tree_verify"): ("gdn_tree_verify_zero_copy", EXACTNESS_CLASS_B),
    # --- M3 / M4 (Apple9 / G15-G16) ---
    (ChipTier.M3_M4, "qmm_m4"): ("vk_k_split_m4_simd", EXACTNESS_CLASS_B),
    (ChipTier.M3_M4, "qmm_m4_wide"): ("vk_msg_wide_m4_simd", EXACTNESS_CLASS_B),
    (ChipTier.M3_M4, "qmm_m6"): ("vk_k_split_m6_simd", EXACTNESS_CLASS_B),
    (ChipTier.M3_M4, "qmm_m6_wide"): ("vk_msg_wide_m6_simd", EXACTNESS_CLASS_B),
    (ChipTier.M3_M4, "qmm_m16_nax"): ("stock_reference", EXACTNESS_CLASS_B),
    (ChipTier.M3_M4, "gqa_packed_sdpa"): ("gqa_packed_tail_simd", EXACTNESS_CLASS_B),
    (ChipTier.M3_M4, "nax_flash_sdpa"): ("gqa_packed_tail_simd", EXACTNESS_CLASS_B),
    (ChipTier.M3_M4, "nax_flash_dsplit_sdpa"): ("gqa_packed_tail_simd", EXACTNESS_CLASS_B),
    (ChipTier.M3_M4, "nax_tile_sdpa"): ("gqa_packed_tail_simd", EXACTNESS_CLASS_B),
    (ChipTier.M3_M4, "fused_add_rmsnorm"): ("fused_add_rmsnorm_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M3_M4, "fused_gdn_norm_gate"): ("fused_gdn_norm_gate_simd", EXACTNESS_CLASS_B),
    (ChipTier.M3_M4, "gdn_postconv_inline_g"): ("gdn_postconv_tgy4", EXACTNESS_CLASS_B),
    (ChipTier.M3_M4, "gdn_postconv_headquarter"): ("gdn_postconv_headquarter", EXACTNESS_CLASS_B),
    (ChipTier.M3_M4, "qwen_row_owned_router"): ("qwen_row_owned_router_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M3_M4, "qwen_combine_tail_m1_m2"): ("qwen_combine_tail_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M3_M4, "prism_fused_rotation"): ("hadamard_rotate_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M3_M4, "bonsai_ternary_qmv"): ("ternary_qmv_simd", EXACTNESS_CLASS_B),
    (ChipTier.M3_M4, "qwen4_hc_prefill_read"): ("hc_prefill_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M3_M4, "qwen4_gdn_gated_norm"): ("gdn_gated_norm_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M3_M4, "qwen4_gdn_prefill_prework"): ("gdn_prefill_prework_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M3_M4, "qwen4_moe_prefill_combine"): ("qwen4_moe_combine_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M3_M4, "v3_moe_panel"): ("panel_v2_simd_m3_m4", EXACTNESS_CLASS_B),
    (ChipTier.M3_M4, "v3_qsa_indexer"): ("qsa_indexer_simd_m3_m4", EXACTNESS_CLASS_B),
    (ChipTier.M3_M4, "v3_dense_sdpa_dim_major"): ("sdpa_dim_major_simd_m3_m4", EXACTNESS_CLASS_B),
    (ChipTier.M3_M4, "v3_gdn_tree_verify"): ("gdn_tree_verify_zero_copy", EXACTNESS_CLASS_B),
    # --- M1 / M2 (Apple7-8 / G13-G14) ---
    (ChipTier.M1_M2, "qmm_m4"): ("vk_k_split_m4_fp16_safe", EXACTNESS_CLASS_B),
    (ChipTier.M1_M2, "qmm_m4_wide"): ("vk_msg_wide_m4_fp16_safe", EXACTNESS_CLASS_B),
    (ChipTier.M1_M2, "qmm_m6"): ("vk_k_split_m6_fp16_safe", EXACTNESS_CLASS_B),
    (ChipTier.M1_M2, "qmm_m6_wide"): ("vk_msg_wide_m6_fp16_safe", EXACTNESS_CLASS_B),
    (ChipTier.M1_M2, "qmm_m16_nax"): ("stock_reference", EXACTNESS_CLASS_B),
    (ChipTier.M1_M2, "gqa_packed_sdpa"): ("gqa_packed_tail_fp16_safe", EXACTNESS_CLASS_B),
    (ChipTier.M1_M2, "nax_flash_sdpa"): ("gqa_packed_tail_fp16_safe", EXACTNESS_CLASS_B),
    (ChipTier.M1_M2, "nax_flash_dsplit_sdpa"): ("gqa_packed_tail_fp16_safe", EXACTNESS_CLASS_B),
    (ChipTier.M1_M2, "nax_tile_sdpa"): ("gqa_packed_tail_fp16_safe", EXACTNESS_CLASS_B),
    (ChipTier.M1_M2, "fused_add_rmsnorm"): ("fused_add_rmsnorm_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M1_M2, "fused_gdn_norm_gate"): ("fused_gdn_norm_gate_simd", EXACTNESS_CLASS_B),
    (ChipTier.M1_M2, "gdn_postconv_inline_g"): ("gdn_postconv_tgy4", EXACTNESS_CLASS_B),
    (ChipTier.M1_M2, "gdn_postconv_headquarter"): ("gdn_postconv_headquarter", EXACTNESS_CLASS_B),
    (ChipTier.M1_M2, "qwen_row_owned_router"): ("qwen_row_owned_router_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M1_M2, "qwen_combine_tail_m1_m2"): ("qwen_combine_tail_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M1_M2, "prism_fused_rotation"): ("hadamard_rotate_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M1_M2, "bonsai_ternary_qmv"): ("ternary_qmv_simd", EXACTNESS_CLASS_B),
    (ChipTier.M1_M2, "qwen4_hc_prefill_read"): ("hc_prefill_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M1_M2, "qwen4_gdn_gated_norm"): ("gdn_gated_norm_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M1_M2, "qwen4_gdn_prefill_prework"): ("gdn_prefill_prework_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M1_M2, "qwen4_moe_prefill_combine"): ("qwen4_moe_combine_bitwise", EXACTNESS_CLASS_A),
    (ChipTier.M1_M2, "v3_moe_panel"): ("panel_v2_fp16_m1_m2", EXACTNESS_CLASS_B),
    (ChipTier.M1_M2, "v3_qsa_indexer"): ("qsa_indexer_fp16_m1_m2", EXACTNESS_CLASS_B),
    (ChipTier.M1_M2, "v3_dense_sdpa_dim_major"): ("sdpa_dim_major_fp16_m1_m2", EXACTNESS_CLASS_B),
    (ChipTier.M1_M2, "v3_gdn_tree_verify"): ("gdn_tree_verify_zero_copy", EXACTNESS_CLASS_B),
}


def prequalified_variant_for(
    kernel_id: str,
    *,
    chip_tier: ChipTier | None = None,
    gpu_family: str | None = None,
) -> tuple[str, str]:
    """Return ``(chosen_variant, exactness_class)`` with zero timing races."""
    tier = (
        chip_tier
        if chip_tier is not None
        else chip_tier_from_gpu_family(gpu_family)
    )
    pair = SHIPPED_PREQUALIFIED_VARIANTS.get((tier, str(kernel_id)))
    if pair is not None:
        return pair
    return (f"default_{tier.name.lower()}", EXACTNESS_CLASS_B)


def _valid_passing_dmax(dmax: Any, max_dmax: float | None = None) -> float | None:
    if isinstance(dmax, bool):
        return None
    try:
        value = float(dmax)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0.0:
        return None
    if max_dmax is not None:
        if isinstance(max_dmax, bool):
            return None
        try:
            tol = float(max_dmax)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(tol) or value > tol:
            return None
    return value


def _key_matches(raw: Any, expected: VerdictKey) -> bool:
    if not isinstance(raw, Mapping):
        return False
    expected_map = expected.to_dict()
    for field_name in _KEY_FIELDS:
        if raw.get(field_name) != expected_map[field_name]:
            return False
    return True


class KernelVerdictTable:
    """Atomic, corruption-tolerant persistent kernel verdict table.

    Replaces boot-time timing races with deterministic persisted/pre-qualified
    verdicts keyed by ``(gpu_family, os_build, mlx_version, kernel_source_hash,
    native_api_version, kernel_id, profile_sig)``.
    """

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        max_entries: int = MAX_VERDICT_ENTRIES,
    ) -> None:
        self.path = (
            Path(path).expanduser()
            if path is not None
            else default_verdict_table_path()
        )
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.RLock()
        self._timing_races_run = 0

    @property
    def timing_races_run(self) -> int:
        """Architectural invariant: v3 verdict resolution runs ZERO timing races."""
        return self._timing_races_run

    def _read_entries_unlocked(self) -> dict[str, dict[str, Any]]:
        try:
            raw_text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        except OSError as exc:
            logger.debug(
                "[mtplx] verdict table read skipped (%s): %s", self.path, exc
            )
            return {}
        try:
            payload = json.loads(raw_text)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            logger.warning(
                "[mtplx] verdict table corrupt (%s); ignoring and rebuilding: %s",
                self.path,
                exc,
            )
            return {}
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != VERDICT_TABLE_SCHEMA_VERSION
        ):
            return {}
        entries = payload.get("entries")
        if not isinstance(entries, dict):
            return {}
        clean: dict[str, dict[str, Any]] = {}
        for cache_key, entry in entries.items():
            if not isinstance(cache_key, str) or not isinstance(entry, dict):
                continue
            if entry.get("status") != "ok":
                continue
            dmax_val = _valid_passing_dmax(entry.get("dmax"))
            chosen_variant = entry.get("chosen_variant")
            key_dict = entry.get("key")
            if (
                dmax_val is None
                or not isinstance(chosen_variant, str)
                or not chosen_variant.strip()
                or not isinstance(key_dict, dict)
            ):
                continue
            if (
                not isinstance(key_dict.get("gpu_family"), str)
                or not isinstance(key_dict.get("os_build"), str)
                or not isinstance(key_dict.get("mlx_version"), str)
                or not isinstance(key_dict.get("kernel_source_hash"), str)
                or isinstance(key_dict.get("native_api_version"), bool)
                or not isinstance(key_dict.get("native_api_version"), int)
                or not isinstance(key_dict.get("kernel_id"), str)
                or not isinstance(key_dict.get("profile_sig"), str)
            ):
                continue
            clean[cache_key] = entry
        return clean

    def _write_entries_atomic_unlocked(
        self, entries: dict[str, dict[str, Any]]
    ) -> bool:
        if len(entries) > self.max_entries:
            ordered = sorted(
                entries.items(),
                key=lambda kv: float(kv[1].get("recorded_at", 0.0)),
                reverse=True,
            )
            entries = dict(ordered[: self.max_entries])

        payload = {
            "schema_version": VERDICT_TABLE_SCHEMA_VERSION,
            "entries": entries,
        }
        serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        tmp_path: str | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.path.parent),
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = handle.name
                handle.write(serialized)
                handle.flush()
                try:
                    os.fsync(handle.fileno())
                except OSError:
                    pass
            os.replace(tmp_path, self.path)
            tmp_path = None
            return True
        except OSError as exc:
            logger.debug(
                "[mtplx] verdict table write skipped (%s): %s", self.path, exc
            )
            return False
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def load_snapshot(self) -> dict[str, dict[str, Any]]:
        """Load the current valid verdict table once for batch lookups."""
        with self._lock:
            return self._read_entries_unlocked()

    def entry_count(self) -> int:
        with self._lock:
            return len(self._read_entries_unlocked())

    def lookup(
        self,
        key: VerdictKey,
        *,
        max_dmax: float | None = None,
        entries: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> KernelVerdict | None:
        """Return a persisted passing ``KernelVerdict`` matching ``key`` or ``None``."""
        if entries is None:
            with self._lock:
                table = self._read_entries_unlocked()
        else:
            table = entries
        entry = table.get(key.cache_key())
        if not isinstance(entry, Mapping):
            return None
        if entry.get("status") != "ok":
            return None
        if not _key_matches(entry.get("key"), key):
            return None
        dmax_val = _valid_passing_dmax(entry.get("dmax"), max_dmax=max_dmax)
        if dmax_val is None:
            return None
        chosen_variant = str(entry.get("chosen_variant") or "").strip()
        if not chosen_variant:
            return None
        exactness_class = str(entry.get("exactness_class") or EXACTNESS_CLASS_B)
        if exactness_class not in _VALID_EXACTNESS_CLASSES:
            exactness_class = EXACTNESS_CLASS_B
        try:
            tol_val = float(entry.get("tolerance", max_dmax if max_dmax is not None else dmax_val))
        except (TypeError, ValueError):
            tol_val = float(max_dmax if max_dmax is not None else dmax_val)
        try:
            recorded_at = float(entry.get("recorded_at", 0.0))
        except (TypeError, ValueError):
            recorded_at = 0.0
        return KernelVerdict(
            status="ok",
            chosen_variant=chosen_variant,
            exactness_class=exactness_class,
            dmax=dmax_val,
            tolerance=tol_val,
            timing_race_eliminated=True,
            recorded_at=recorded_at,
            source="verdict_table",
        )

    def resolve_for_load(
        self,
        key: VerdictKey,
        *,
        chip_tier: ChipTier | None = None,
        max_dmax: float | None = None,
        entries: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> tuple[KernelVerdict, bool]:
        """O(1) variant selection for interactive model load.

        Returns ``(verdict, needs_deferred_parity_check)``:
        - On disk verdict hit: ``(cached_verdict, False)``.
        - On miss: ``(prequalified_verdict, True)`` — deterministic shipped
          variant selected with ZERO boot-time timing races; caller queues the
          bit-parity probe onto ``DeferredParityVerifier`` off the load path.
        """
        hit = self.lookup(key, max_dmax=max_dmax, entries=entries)
        if hit is not None:
            return hit, False
        variant, exactness_class = prequalified_variant_for(
            key.kernel_id,
            chip_tier=chip_tier,
            gpu_family=key.gpu_family,
        )
        tol = float(max_dmax) if max_dmax is not None else 0.0
        return (
            KernelVerdict(
                status="ok",
                chosen_variant=variant,
                exactness_class=exactness_class,
                dmax=0.0,
                tolerance=tol,
                timing_race_eliminated=True,
                recorded_at=0.0,
                source="prequalified",
            ),
            True,
        )

    def store_pass(
        self,
        key: VerdictKey,
        *,
        chosen_variant: str,
        dmax: float,
        tolerance: float | None = None,
        exactness_class: str = EXACTNESS_CLASS_B,
        status: str = "ok",
    ) -> bool:
        """Persist a single passing verdict; refuses any failing verdict."""
        return self.store_passes(
            [(key, chosen_variant, dmax, tolerance, exactness_class, status)]
        )

    def store_passes(
        self,
        items: Sequence[
            tuple[VerdictKey, str, float, float | None, str, str]
        ],
    ) -> bool:
        """Atomically persist passing verdicts; silently skips non-passing items."""
        valid_updates: dict[str, dict[str, Any]] = {}
        now = time.time()
        for key, chosen_variant, dmax, tolerance, exactness_class, status in items:
            if status != "ok":
                continue
            variant = str(chosen_variant or "").strip()
            if not variant:
                continue
            dmax_val = _valid_passing_dmax(dmax, max_dmax=tolerance)
            if dmax_val is None:
                continue
            ex_cls = (
                exactness_class
                if exactness_class in _VALID_EXACTNESS_CLASSES
                else EXACTNESS_CLASS_B
            )
            tol_val = (
                float(tolerance)
                if tolerance is not None and math.isfinite(float(tolerance))
                else dmax_val
            )
            valid_updates[key.cache_key()] = {
                "key": key.to_dict(),
                "status": "ok",
                "chosen_variant": variant,
                "exactness_class": ex_cls,
                "dmax": dmax_val,
                "tolerance": tol_val,
                "timing_race_eliminated": True,
                "recorded_at": now,
            }
        if not valid_updates:
            return False
        with self._lock:
            entries = self._read_entries_unlocked()
            entries.update(valid_updates)
            return self._write_entries_atomic_unlocked(entries)


@dataclass
class DeferredCheckOutcome:
    """Result record for one off-load-path parity check."""

    key: VerdictKey
    passed: bool
    dmax: float
    tolerance: float
    chosen_variant: str
    error: str | None = None


class DeferredParityVerifier:
    """Runs cold bit-parity checks off the interactive model load path.

    Passing verdicts are persisted atomically to ``KernelVerdictTable`` so
    subsequent boots get immediate O(1) hits. Failing verdicts are NEVER
    persisted and trigger ``on_fail`` so the lane falls back cleanly.
    """

    def __init__(
        self,
        table: KernelVerdictTable,
        *,
        max_workers: int = 1,
        thread_name_prefix: str = "mtplx-parity",
    ) -> None:
        self.table = table
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix=thread_name_prefix,
        )
        self._in_flight: dict[str, Future[DeferredCheckOutcome]] = {}
        self._outcomes: dict[str, DeferredCheckOutcome] = {}
        self._completed = 0
        self._failed = 0

    def submit(
        self,
        key: VerdictKey,
        probe: Callable[[], float],
        *,
        tolerance: float,
        chosen_variant: str,
        exactness_class: str = EXACTNESS_CLASS_B,
        on_pass: Callable[[VerdictKey, float], None] | None = None,
        on_fail: Callable[[VerdictKey, float, Exception | None], None] | None = None,
    ) -> bool:
        """Schedule ``probe`` asynchronously. Returns ``False`` if already in flight."""
        cache_k = key.cache_key()
        with self._lock:
            existing = self._in_flight.get(cache_k)
            if existing is not None and not existing.done():
                return False

            def _run() -> DeferredCheckOutcome:
                err: Exception | None = None
                try:
                    value = float(probe())
                except Exception as exc:  # noqa: BLE001
                    err = exc
                    value = float("inf")

                valid = _valid_passing_dmax(value, max_dmax=tolerance)
                if err is None and valid is not None:
                    self.table.store_pass(
                        key,
                        chosen_variant=chosen_variant,
                        dmax=valid,
                        tolerance=tolerance,
                        exactness_class=exactness_class,
                        status="ok",
                    )
                    outcome = DeferredCheckOutcome(
                        key=key,
                        passed=True,
                        dmax=valid,
                        tolerance=float(tolerance),
                        chosen_variant=chosen_variant,
                        error=None,
                    )
                    with self._lock:
                        self._outcomes[cache_k] = outcome
                        self._completed += 1
                        self._in_flight.pop(cache_k, None)
                    if on_pass is not None:
                        try:
                            on_pass(key, valid)
                        except Exception:  # noqa: BLE001
                            logger.debug("deferred on_pass callback raised", exc_info=True)
                    return outcome

                outcome = DeferredCheckOutcome(
                    key=key,
                    passed=False,
                    dmax=value if math.isfinite(value) else float("inf"),
                    tolerance=float(tolerance),
                    chosen_variant=chosen_variant,
                    error=str(err) if err is not None else "tolerance_exceeded",
                )
                with self._lock:
                    self._outcomes[cache_k] = outcome
                    self._completed += 1
                    self._failed += 1
                    self._in_flight.pop(cache_k, None)
                if on_fail is not None:
                    try:
                        on_fail(key, outcome.dmax, err)
                    except Exception:  # noqa: BLE001
                        logger.debug("deferred on_fail callback raised", exc_info=True)
                return outcome

            self._in_flight[cache_k] = self._executor.submit(_run)
            return True

    def wait_all(self, timeout_s: float = 5.0) -> bool:
        """Wait for all currently queued deferred parity checks to finish."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            with self._lock:
                pending = list(self._in_flight.values())
            if not pending:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            for fut in pending:
                slice_t = max(0.001, deadline - time.monotonic())
                try:
                    fut.result(timeout=slice_t)
                except TimeoutError:
                    return False
                except Exception:
                    pass

    def pending_count(self) -> int:
        with self._lock:
            return sum(1 for fut in self._in_flight.values() if not fut.done())

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "pending": sum(1 for fut in self._in_flight.values() if not fut.done()),
                "completed": int(self._completed),
                "failed": int(self._failed),
            }

    def outcomes(self) -> dict[str, DeferredCheckOutcome]:
        with self._lock:
            return dict(self._outcomes)

    def shutdown(self, *, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)


@dataclass
class _ServingPipelineState:
    serving_active: bool = False
    pipelines_created_total: int = 0
    pipelines_created_while_serving: int = 0
    last_serving_pipeline_name: str = ""
    serving_pipeline_events: list[str] = field(default_factory=list)
    max_pipeline_budget: int = DEFAULT_MAX_PIPELINE_BUDGET
    model_pipeline_pins: dict[str, int] = field(default_factory=dict)
    retired_models_count: int = 0


class ServingPipelineGuard:
    """Tracks pipeline creation and bounded model PSO pins across reloads.

    Enforces the v3 serving invariant: ``pipelines_created_while_serving == 0``.
    Also tracks model-owned pipeline pins so ``A -> B -> A`` model reloads
    retire previous model pins and stay within ``max_pipeline_budget``.
    """

    def __init__(
        self,
        *,
        max_pipeline_budget: int = DEFAULT_MAX_PIPELINE_BUDGET,
        max_event_log: int = 32,
    ) -> None:
        self._lock = threading.RLock()
        self._max_event_log = max(1, int(max_event_log))
        self._state = _ServingPipelineState(
            max_pipeline_budget=max(1, int(max_pipeline_budget))
        )

    def begin_serving(self) -> None:
        with self._lock:
            self._state.serving_active = True

    def end_serving(self) -> None:
        with self._lock:
            self._state.serving_active = False

    @contextmanager
    def serving_phase(self) -> Iterator[None]:
        self.begin_serving()
        try:
            yield
        finally:
            self.end_serving()

    def is_serving(self) -> bool:
        with self._lock:
            return bool(self._state.serving_active)

    def record_pipeline_created(
        self,
        name: str = "",
        *,
        model_id: str | None = None,
        count: int = 1,
    ) -> int:
        """Record one or more newly created compute pipelines.

        Returns the current ``pipelines_created_while_serving`` counter.
        """
        delta = max(0, int(count))
        with self._lock:
            self._state.pipelines_created_total += delta
            if model_id is not None and delta > 0:
                key = str(model_id)
                self._state.model_pipeline_pins[key] = (
                    self._state.model_pipeline_pins.get(key, 0) + delta
                )
            if self._state.serving_active and delta > 0:
                self._state.pipelines_created_while_serving += delta
                label = str(name or "unnamed_pipeline")
                self._state.last_serving_pipeline_name = label
                if len(self._state.serving_pipeline_events) < self._max_event_log:
                    self._state.serving_pipeline_events.append(label)
            return int(self._state.pipelines_created_while_serving)

    def register_model_pipelines(self, model_id: str, count: int) -> int:
        """Record model-owned pipeline/program pins during model load/warm."""
        key = str(model_id)
        pins = max(0, int(count))
        with self._lock:
            self._state.model_pipeline_pins[key] = pins
            return sum(self._state.model_pipeline_pins.values())

    def retire_model_pipelines(self, model_id: str) -> int:
        """Retire all model-owned pipeline/program pins on unload or reload."""
        key = str(model_id)
        with self._lock:
            removed = self._state.model_pipeline_pins.pop(key, 0)
            if removed > 0:
                self._state.retired_models_count += 1
            return int(removed)

    def active_pinned_pipelines(self) -> int:
        with self._lock:
            return int(sum(self._state.model_pipeline_pins.values()))

    def within_pipeline_budget(self) -> bool:
        with self._lock:
            return (
                sum(self._state.model_pipeline_pins.values())
                <= self._state.max_pipeline_budget
            )

    def pipelines_created_while_serving(self) -> int:
        with self._lock:
            return int(self._state.pipelines_created_while_serving)

    def assert_zero_pipelines_created_while_serving(self) -> None:
        with self._lock:
            created = int(self._state.pipelines_created_while_serving)
            if created != 0:
                events = ", ".join(self._state.serving_pipeline_events[:8])
                raise RuntimeError(
                    "Serving pipeline invariant violated: "
                    f"pipelines_created_while_serving={created} "
                    f"(expected 0; last={self._state.last_serving_pipeline_name!r}, "
                    f"events=[{events}])"
                )

    def snapshot(self) -> dict[str, Any]:
        """JSON-primitive-only telemetry snapshot for /health and C6 receipt."""
        with self._lock:
            pinned = int(sum(self._state.model_pipeline_pins.values()))
            return {
                "serving_active": bool(self._state.serving_active),
                "pipelines_created_total": int(self._state.pipelines_created_total),
                "pipelines_created_while_serving": int(
                    self._state.pipelines_created_while_serving
                ),
                "last_serving_pipeline_name": str(
                    self._state.last_serving_pipeline_name
                ),
                "active_pinned_pipelines": pinned,
                "active_models_pinned": len(self._state.model_pipeline_pins),
                "retired_models_count": int(self._state.retired_models_count),
                "max_pipeline_budget": int(self._state.max_pipeline_budget),
                "within_pipeline_budget": bool(
                    pinned <= self._state.max_pipeline_budget
                ),
            }

    def reset(self) -> None:
        with self._lock:
            budget = self._state.max_pipeline_budget
            self._state = _ServingPipelineState(max_pipeline_budget=budget)


_GLOBAL_PIPELINE_GUARD = ServingPipelineGuard()


def get_serving_pipeline_guard() -> ServingPipelineGuard:
    return _GLOBAL_PIPELINE_GUARD


def begin_serving() -> None:
    _GLOBAL_PIPELINE_GUARD.begin_serving()


def end_serving() -> None:
    _GLOBAL_PIPELINE_GUARD.end_serving()


@contextmanager
def serving_phase() -> Iterator[None]:
    with _GLOBAL_PIPELINE_GUARD.serving_phase():
        yield


def record_pipeline_created(
    name: str = "",
    *,
    model_id: str | None = None,
    count: int = 1,
) -> int:
    return _GLOBAL_PIPELINE_GUARD.record_pipeline_created(
        name, model_id=model_id, count=count
    )


def pipelines_created_while_serving() -> int:
    return _GLOBAL_PIPELINE_GUARD.pipelines_created_while_serving()


def assert_zero_pipelines_created_while_serving() -> None:
    _GLOBAL_PIPELINE_GUARD.assert_zero_pipelines_created_while_serving()


def serving_pipeline_snapshot() -> dict[str, Any]:
    return _GLOBAL_PIPELINE_GUARD.snapshot()


def reset_serving_pipeline_counters() -> None:
    _GLOBAL_PIPELINE_GUARD.reset()


__all__ = [
    "DEFAULT_MAX_PIPELINE_BUDGET",
    "DEFAULT_VERDICT_TABLE_PATH",
    "DeferredCheckOutcome",
    "DeferredParityVerifier",
    "EXACTNESS_CLASS_A",
    "EXACTNESS_CLASS_B",
    "EXACTNESS_CLASS_C",
    "KernelVerdict",
    "KernelVerdictTable",
    "MAX_VERDICT_ENTRIES",
    "SHIPPED_PREQUALIFIED_VARIANTS",
    "ServingPipelineGuard",
    "VERDICT_TABLE_ENV_VAR",
    "VERDICT_TABLE_PATH_ENV_VAR",
    "VERDICT_TABLE_SCHEMA_VERSION",
    "VerdictKey",
    "assert_zero_pipelines_created_while_serving",
    "begin_serving",
    "chip_tier_from_gpu_family",
    "default_verdict_table_path",
    "detect_gpu_family",
    "detect_mlx_version",
    "detect_native_api_version",
    "detect_os_build",
    "end_serving",
    "get_serving_pipeline_guard",
    "make_verdict_key",
    "pipelines_created_while_serving",
    "prequalified_variant_for",
    "record_pipeline_created",
    "reset_serving_pipeline_counters",
    "serving_phase",
    "serving_pipeline_snapshot",
    "verdict_table_enabled",
]
