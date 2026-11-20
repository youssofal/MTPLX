"""Construction-time numerics profiles for the fixed Qwen 35B MTP batch lane."""

from __future__ import annotations

from enum import Enum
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
    if getattr(args, "scheduler_mode", "serial") != "serial" or not native_exact_requested(MTPBatchNumerics.B1_EXACT):
        return
    flags = getattr(args, "_cli_flags", ()) or ()
    config = getattr(args, "mtplx_config", {}) or {}
    def pinned(name):
        return name.replace("_", "-") in flags or config.get(name) is not None

    if pinned("scheduler_mode") or pinned("mtp_batch_numerics"):
        return
    if pinned("batching_preset") and args.batching_preset in ("solo", "latency"):
        return
    if (generation_mode != "mtp" or not 1 <= int(getattr(args, "depth", 0) or 0) <= 3
            or str(getattr(args, "verify_strategy", "capture_commit")) != "capture_commit"
            or str(getattr(args, "verify_core", "stock")).replace("-", "_") not in ("stock", "linear_gdn_from_conv_tape")
            or str(getattr(args, "adaptive_policy", "none")) not in ("none", "None")):
        return
    from .artifacts import load_config
    from .engine import runtime
    from .kernels.first_use import moe_geometry

    if not (Path(model_path) / "config.json").is_file():
        return
    geometry = moe_geometry(load_config(model_path))
    if geometry is None or not geometry.recurrent_layers or not geometry.attention_layers or not runtime.enabled():
        return
    args.scheduler_mode = "mtp_batch"
    args.mtp_batch_numerics = MTPBatchNumerics.B1_EXACT.value
    if not pinned("batching_preset"):
        args.batching_preset = "agent"
    if not pinned("batch_wait_ms"):
        args.batch_wait_ms = 0
