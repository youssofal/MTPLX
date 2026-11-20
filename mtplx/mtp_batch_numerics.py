"""Construction-time numerics profiles for the fixed Qwen 35B MTP batch lane."""

from __future__ import annotations

from enum import Enum
import os
from pathlib import Path


class MTPBatchNumerics(str, Enum):
    """Closed public names for construction-installed MTP concurrency routes."""

    THROUGHPUT = "throughput"
    BALANCED = "balanced"
    B1_EXACT = "b1-exact"


MTP_BATCH_NUMERICS_CHOICES = tuple(item.value for item in MTPBatchNumerics)


def normalize_mtp_batch_numerics(
    value: object | None,
) -> MTPBatchNumerics:
    """Normalize one startup value without importing MLX."""

    if isinstance(value, MTPBatchNumerics):
        return value
    raw = str(value or MTPBatchNumerics.THROUGHPUT.value).strip().lower()
    try:
        return MTPBatchNumerics(raw)
    except ValueError as exc:
        choices = ", ".join(MTP_BATCH_NUMERICS_CHOICES)
        raise ValueError(
            f"unknown mtp_batch numerics profile {raw!r}; expected one of: {choices}"
        ) from exc


def native_exact_requested(value: object | None) -> bool:
    """Whether this exact cohort should use the recorded request-local graph."""
    if normalize_mtp_batch_numerics(value) is not MTPBatchNumerics.B1_EXACT:
        return False
    from .kernels import launch_cuts
    name = "cohort_verify"
    if name in launch_cuts.DEFAULT_ON and name not in launch_cuts.CUTS:
        from .kernels.expert_block import cohort
        name = cohort.CUT
    return launch_cuts.requested(name)


def apply_cohort_serve_defaults(args, model_path, *, generation_mode: str) -> None:
    """Keep explicit scheduling choices. A checked routed model can admit concurrent native requests."""
    if not native_exact_requested(MTPBatchNumerics.B1_EXACT):
        return
    from .launch_lane import native_cohort_scheduling
    preset_flags = (os.getenv("MTPLX_APP_PRESET_FLAGS", "").split(",") if os.getenv("MTPLX_APP_PARENT_PID") else ())
    settings = native_cohort_scheduling(args, generation_mode, preset_flags=preset_flags)
    if not settings:
        return
    from .artifacts import load_config
    from .engine import runtime
    from .kernels.first_use import moe_geometry

    if not (Path(model_path) / "config.json").is_file():
        return
    geometry = moe_geometry(load_config(model_path))
    if geometry is None or not geometry.recurrent_layers or not geometry.attention_layers or not runtime.enabled():
        return
    for name, value in settings.items():
        setattr(args, name, value)
