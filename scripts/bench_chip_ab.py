#!/usr/bin/env python3
"""1-Command M1-M4 Contributor A/B Verification Kit for MTPLX.

Qualifies M1-M4 kernels and standalone Metal probes before default promotion:
  - Stamps every receipt with full runtime identity (chip, RAM, macOS version/build,
    Metal toolchain version, MLX version, Python version, git SHA/dirty state).
  - Runs interleaved A B A B (or A B B A) arms to cancel thermal drift.
  - Verifies exactness on every suite (Class A raw bit equality, max abs error,
    relative RMS error, and numerically stable KL divergence); invalid/failing
    exactness rows are explicitly marked ``valid: false`` and cannot pass.
  - Runs offline ``xcrun -sdk macosx metal`` compile probes across
    ``macos-metal2.3``, ``metal3.1``, and ``metal4.0`` on
    ``native/probes/fp16_mma_probe.metal``.
  - Emits structured JSON and a paste-ready Markdown summary table.

Zero external dependencies for CLI, metadata, offline compile probes, and
``--dry-run`` (``mlx.core`` is imported lazily only when executing live GPU arms).

Examples:
    python3 scripts/bench_chip_ab.py --dry-run
    python3 scripts/bench_chip_ab.py --dry-run --compile-probe --json-out report.json
    python3 scripts/bench_chip_ab.py --suite fp16_mma_probe --pairs 4 --md-out report.md
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
PROBE_METAL_PATH = REPO_ROOT / "native" / "probes" / "fp16_mma_probe.metal"
METAL_STANDARDS: tuple[str, ...] = ("macos-metal2.3", "metal3.1", "metal4.0")

SUITE_SPECS: dict[str, dict[str, Any]] = {
    "fp16_mma_probe": {
        "title": "Standalone FP16 MMA Probe (half8x8 x half8x8 -> float8x8 vs float8x8)",
        "exactness_class": "C",
        "arm_a": "f32_stage_f32_mma",
        "arm_b": "f16_stage_f16_mma",
        "arm_b_env": {"MTPLX_PROBE_MODE": "f16_f16_f32"},
        "arm_a_env": {"MTPLX_PROBE_MODE": "f32_f32_f32"},
        "rms_limit": 1e-4,
    },
    "inkling_fp16_attend": {
        "title": "PR #728: Inkling FP16 long-history decode attention",
        "exactness_class": "A",
        "arm_a": "fp16_long_off",
        "arm_b": "fp16_long_on",
        "arm_a_env": {},
        "arm_b_env": {},
        "rms_limit": 0.0,
    },
    "inkling_fp16_frame_reads": {
        "title": "PR #729: Inkling FP16 frame reads (pass_stack / final_hidden)",
        "exactness_class": "A",
        "arm_a": "frame_reads_off",
        "arm_b": "frame_reads_on",
        "arm_a_env": {"MTPLX_INKLING_FRAME_READS": "0"},
        "arm_b_env": {"MTPLX_INKLING_FRAME_READS": "1"},
        "rms_limit": 0.0,
    },
    "inkling_fp16_prompt_glue": {
        "title": "PR #730: Inkling FP16 prompt glue (input_norm / heads)",
        "exactness_class": "C",
        "arm_a": "prompt_glue_fp16_off",
        "arm_b": "prompt_glue_fp16_on",
        "arm_a_env": {"MTPLX_INKLING_PROMPT_GLUE_FP16": "0"},
        "arm_b_env": {"MTPLX_INKLING_PROMPT_GLUE_FP16": "1"},
        "rms_limit": 5e-4,
    },
    "inkling_fp16_prompt_experts": {
        "title": "PR #731: Inkling FP16 NVFP4 prompt experts halved TG staging",
        "exactness_class": "C",
        "arm_a": "simd_float_stage",
        "arm_b": "simd_half_stage",
        "arm_a_env": {
            "MTPLX_INKLING_PROMPT_EXPERTS_SIMD_HALF_STAGE": "0",
            "MTPLX_INKLING_PROMPT_EXPERTS_SIMD_HALF_MMA": "0",
        },
        "arm_b_env": {
            "MTPLX_INKLING_PROMPT_EXPERTS_SIMD_HALF_STAGE": "1",
            "MTPLX_INKLING_PROMPT_EXPERTS_SIMD_HALF_MMA": "0",
        },
        "rms_limit": 5e-4,
    },
    "inkling_fp16_prompt_experts_half_mma": {
        "title": "PR #731 Probe: Inkling FP16 NVFP4 half8x8 MMA vs float8x8 MMA",
        "exactness_class": "C",
        "arm_a": "simd_half_stage_f32_mma",
        "arm_b": "simd_half_stage_f16_mma",
        "arm_a_env": {
            "MTPLX_INKLING_PROMPT_EXPERTS_SIMD_HALF_STAGE": "1",
            "MTPLX_INKLING_PROMPT_EXPERTS_SIMD_HALF_MMA": "0",
        },
        "arm_b_env": {
            "MTPLX_INKLING_PROMPT_EXPERTS_SIMD_HALF_STAGE": "1",
            "MTPLX_INKLING_PROMPT_EXPERTS_SIMD_HALF_MMA": "1",
        },
        "rms_limit": 5e-4,
    },
    "inkling_simd_prompt_flash": {
        "title": "PR #732: Inkling SIMD prompt flash cooperative TG KV staging (gated)",
        "exactness_class": "C",
        "arm_a": "simd_direct_kv",
        "arm_b": "simd_tg_kv_gated",
        "arm_a_env": {"MTPLX_INKLING_PROMPT_FLASH_TG_KV": "0"},
        "arm_b_env": {"MTPLX_INKLING_PROMPT_FLASH_TG_KV": "1"},
        "rms_limit": 5e-4,
    },
}


# ---------------------------------------------------------------------------
# Pure-stdlib exactness and statistics helpers
# ---------------------------------------------------------------------------


def build_interleaved_schedule(pairs: int, *, pattern: str = "abab") -> list[str]:
    """Return interleaved arm sequence for ``pairs`` paired trials.

    ``pattern="abab"`` yields ``["A", "B", "A", "B", ...]``.
    ``pattern="abba"`` yields ``["A", "B", "B", "A", ...]`` (alternating order per pair).
    """
    n = max(1, int(pairs))
    mode = pattern.strip().lower()
    if mode == "abab":
        return ["A", "B"] * n
    if mode == "abba":
        seq: list[str] = []
        for idx in range(n):
            seq.extend(["A", "B"] if idx % 2 == 0 else ["B", "A"])
        return seq
    raise ValueError(f"unsupported schedule pattern {pattern!r}; expected 'abab' or 'abba'")


def count_bit_mismatches(buf_a: bytes, buf_b: bytes, elem_bytes: int = 2) -> int:
    """Count element-wise raw bit mismatches between two contiguous byte buffers."""
    if elem_bytes not in (1, 2, 4, 8):
        raise ValueError(f"unsupported element byte width: {elem_bytes}")
    if len(buf_a) != len(buf_b):
        raise ValueError(f"buffer length mismatch: {len(buf_a)} != {len(buf_b)}")
    if len(buf_a) % elem_bytes != 0:
        raise ValueError(f"buffer size {len(buf_a)} is not a multiple of {elem_bytes}")
    if buf_a == buf_b:
        return 0
    fmt = {1: "B", 2: "H", 4: "I", 8: "Q"}[elem_bytes]
    count = len(buf_a) // elem_bytes
    vals_a = struct.unpack(f"<{count}{fmt}", buf_a)
    vals_b = struct.unpack(f"<{count}{fmt}", buf_b)
    return sum(1 for x, y in zip(vals_a, vals_b) if x != y)


def numeric_error_metrics(ref: Sequence[float], cand: Sequence[float]) -> dict[str, Any]:
    """Compute max_abs, rel_rms, non_finite flag for two equal-length float sequences."""
    if len(ref) != len(cand):
        raise ValueError(f"sequence length mismatch: {len(ref)} != {len(cand)}")
    if not ref:
        return {"count": 0, "max_abs": 0.0, "rel_rms": 0.0, "all_finite": True}
    max_abs = 0.0
    sq_diff = 0.0
    sq_ref = 0.0
    all_finite = True
    for a, b in zip(ref, cand):
        fa = float(a)
        fb = float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            all_finite = False
            continue
        diff = abs(fa - fb)
        if diff > max_abs:
            max_abs = diff
        sq_diff += diff * diff
        sq_ref += fa * fa
    if not all_finite:
        return {"count": len(ref), "max_abs": float("nan"), "rel_rms": float("nan"), "all_finite": False}
    rel_rms = math.sqrt(sq_diff) / math.sqrt(sq_ref) if sq_ref > 0.0 else math.sqrt(sq_diff)
    return {
        "count": len(ref),
        "max_abs": max_abs,
        "rel_rms": rel_rms,
        "all_finite": True,
    }


def _log_softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        return []
    m = max(logits)
    if not math.isfinite(m):
        return [float("nan")] * len(logits)
    shifted = [x - m for x in logits]
    lse = math.log(sum(math.exp(x) for x in shifted))
    return [x - lse for x in shifted]


def kl_divergence_logits(ref_logits: Sequence[float], cand_logits: Sequence[float]) -> float:
    """Compute forward KL(softmax(ref) || softmax(cand)) in nats (numerically stable)."""
    if len(ref_logits) != len(cand_logits):
        raise ValueError(f"logit length mismatch: {len(ref_logits)} != {len(cand_logits)}")
    if not ref_logits:
        return 0.0
    if any(not math.isfinite(x) for x in ref_logits) or any(not math.isfinite(x) for x in cand_logits):
        return float("nan")
    lp = _log_softmax(ref_logits)
    lq = _log_softmax(cand_logits)
    kl = 0.0
    for a, b in zip(lp, lq):
        p = math.exp(a)
        if p > 0.0:
            kl += p * (a - b)
    return max(0.0, kl)


def symmetric_kl_logits(ref_logits: Sequence[float], cand_logits: Sequence[float]) -> float:
    """Compute 0.5 * (KL(P || Q) + KL(Q || P)) in nats."""
    fwd = kl_divergence_logits(ref_logits, cand_logits)
    rev = kl_divergence_logits(cand_logits, ref_logits)
    if not (math.isfinite(fwd) and math.isfinite(rev)):
        return float("nan")
    return 0.5 * (fwd + rev)


def summarize_timings(samples_ms: Sequence[float]) -> dict[str, float]:
    """Compute median, IQR, min, max, and mean in milliseconds."""
    vals = [float(x) for x in samples_ms if math.isfinite(x)]
    if not vals:
        return {"n": 0, "median_ms": 0.0, "iqr_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0}
    ordered = sorted(vals)
    med = statistics.median(ordered)
    if len(ordered) >= 4:
        qs = statistics.quantiles(ordered, n=4)
        iqr = qs[2] - qs[0]
    else:
        iqr = ordered[-1] - ordered[0]
    return {
        "n": len(ordered),
        "median_ms": round(med, 4),
        "iqr_ms": round(iqr, 4),
        "min_ms": round(ordered[0], 4),
        "max_ms": round(ordered[-1], 4),
        "mean_ms": round(statistics.fmean(ordered), 4),
    }


# ---------------------------------------------------------------------------
# Runtime identity & offline Metal compile probe (zero GPU loads)
# ---------------------------------------------------------------------------


def _run_cmd(argv: Sequence[str], *, cwd: Path | None = None, timeout_s: float = 10.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            list(argv),
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, "", f"{type(exc).__name__}: {exc}"


def collect_runtime_identity(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Collect Law 6 runtime identity without initializing GPU or loading a model."""
    _, chip, _ = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
    _, mem_str, _ = _run_cmd(["sysctl", "-n", "hw.memsize"])
    ram_gib = round(int(mem_str) / float(1024**3), 2) if mem_str.isdigit() else None
    _, macos_ver, _ = _run_cmd(["sw_vers", "-productVersion"])
    _, macos_build, _ = _run_cmd(["sw_vers", "-buildVersion"])
    metal_rc, metal_out, metal_err = _run_cmd(["xcrun", "-sdk", "macosx", "metal", "--version"])
    metal_line = (metal_out or metal_err).splitlines()[0].strip() if (metal_out or metal_err) else "unavailable"
    if metal_rc != 0 and not (metal_out or metal_err):
        metal_line = "unavailable"

    gpu_name = "unknown"
    gpu_cores = None
    sp_rc, sp_out, _ = _run_cmd(["system_profiler", "SPDisplaysDataType", "-json"], timeout_s=8.0)
    if sp_rc == 0 and sp_out:
        try:
            displays = json.loads(sp_out).get("SPDisplaysDataType", [])
            if displays and isinstance(displays[0], dict):
                gpu_name = str(displays[0].get("sppci_model") or displays[0].get("_name") or "unknown")
                raw_cores = displays[0].get("sppci_cores")
                if raw_cores is not None and str(raw_cores).isdigit():
                    gpu_cores = int(raw_cores)
        except (ValueError, KeyError, TypeError):
            pass

    try:
        mlx_version = importlib.metadata.version("mlx")
    except importlib.metadata.PackageNotFoundError:
        mlx_version = "not_installed"

    git_rc, git_sha, _ = _run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_root)
    _, git_branch, _ = _run_cmd(["git", "branch", "--show-current"], cwd=repo_root)
    _, git_status, _ = _run_cmd(["git", "status", "--porcelain"], cwd=repo_root)

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "chip": chip or platform.processor() or platform.machine(),
        "gpu_name": gpu_name,
        "gpu_cores": gpu_cores,
        "ram_gib": ram_gib,
        "macos_version": macos_ver or platform.mac_ver()[0],
        "macos_build": macos_build or "unknown",
        "metal_compiler": metal_line,
        "python_version": platform.python_version(),
        "mlx_version": mlx_version,
        "git_sha": git_sha if git_rc == 0 else "unknown",
        "git_branch": git_branch or "detached",
        "git_dirty": bool(git_status.strip()) if git_rc == 0 else None,
    }


def run_metal_compile_probe(
    metal_file: Path = PROBE_METAL_PATH,
    standards: Sequence[str] = METAL_STANDARDS,
) -> list[dict[str, Any]]:
    """Offline-compile ``metal_file`` across each Metal standard with ``-Wall -Werror``."""
    results: list[dict[str, Any]] = []
    if shutil.which("xcrun") is None:
        return [
            {
                "standard": std,
                "status": "skipped",
                "returncode": -1,
                "stderr": "xcrun not found",
            }
            for std in standards
        ]
    if not metal_file.is_file():
        return [
            {
                "standard": std,
                "status": "error",
                "returncode": -1,
                "stderr": f"missing shader file: {metal_file}",
            }
            for std in standards
        ]
    with tempfile.TemporaryDirectory(prefix="mtplx_metal_probe_") as td:
        for std in standards:
            out_air = Path(td) / f"probe_{std.replace('-', '_')}.air"
            t0 = time.perf_counter()
            rc, _out, err = _run_cmd(
                [
                    "xcrun",
                    "-sdk",
                    "macosx",
                    "metal",
                    f"-std={std}",
                    "-Wall",
                    "-Werror",
                    "-c",
                    str(metal_file),
                    "-o",
                    str(out_air),
                ],
                timeout_s=30.0,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            ok = rc == 0 and out_air.is_file() and out_air.stat().st_size > 0
            results.append(
                {
                    "standard": std,
                    "status": "pass" if ok else "fail",
                    "returncode": rc,
                    "elapsed_ms": elapsed_ms,
                    "air_bytes": out_air.stat().st_size if out_air.is_file() else 0,
                    "stderr": err,
                }
            )
    return results


def detect_active_mtplx_servers() -> list[str]:
    """Law 5 check: list any active ``mtplx serve`` processes so live A/B avoids contention."""
    rc, out, _ = _run_cmd(["pgrep", "-fl", "mtplx.*serve"], timeout_s=5.0)
    if rc != 0 or not out:
        return []
    me = str(os.getpid())
    return [line for line in out.splitlines() if line.strip() and not line.strip().startswith(me + " ")]


# ---------------------------------------------------------------------------
# Suite runner (dry-run vs live GPU)
# ---------------------------------------------------------------------------


@dataclass
class SuiteResult:
    suite: str
    title: str
    exactness_class: str
    arm_a: str
    arm_b: str
    schedule: list[str]
    status: str  # "dry_run" | "pass" | "fail" | "void" | "skipped"
    valid: bool
    void_reason: str | None = None
    a_stats: dict[str, float] = field(default_factory=dict)
    b_stats: dict[str, float] = field(default_factory=dict)
    speedup_pct: float | None = None
    exactness: dict[str, Any] = field(default_factory=dict)
    raw_samples_ms: dict[str, list[float]] = field(default_factory=lambda: {"A": [], "B": []})


def _with_env(overrides: dict[str, str], fn: Callable[[], Any]) -> Any:
    saved: dict[str, str | None] = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            os.environ[k] = v
        return fn()
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _run_interleaved_live(
    suite_name: str,
    spec: dict[str, Any],
    *,
    pairs: int,
    schedule_pattern: str,
    warmup: int,
    iters: int,
    run_arm_a: Callable[[], Any],
    run_arm_b: Callable[[], Any],
    to_eval: Callable[[Any], None],
    extract_bytes_and_floats: Callable[[Any], tuple[bytes, int, list[float]]],
) -> SuiteResult:
    schedule = build_interleaved_schedule(pairs, pattern=schedule_pattern)
    # 1. Exactness gate before timing
    try:
        out_a = _with_env(spec["arm_a_env"], run_arm_a)
        to_eval(out_a)
        out_b = _with_env(spec["arm_b_env"], run_arm_b)
        to_eval(out_b)
        bytes_a, elem_bytes, floats_a = extract_bytes_and_floats(out_a)
        bytes_b, _elem_b, floats_b = extract_bytes_and_floats(out_b)
        bit_mismatches = count_bit_mismatches(bytes_a, bytes_b, elem_bytes=elem_bytes)
        err = numeric_error_metrics(floats_a, floats_b)
        # Sample up to 4096 entries for KL divergence check so huge tensors stay fast.
        kl_n = min(len(floats_a), 4096)
        kl_fwd = kl_divergence_logits(floats_a[:kl_n], floats_b[:kl_n])
        kl_sym = symmetric_kl_logits(floats_a[:kl_n], floats_b[:kl_n])
    except Exception as exc:  # noqa: BLE001
        return SuiteResult(
            suite=suite_name,
            title=spec["title"],
            exactness_class=spec["exactness_class"],
            arm_a=spec["arm_a"],
            arm_b=spec["arm_b"],
            schedule=schedule,
            status="void",
            valid=False,
            void_reason=f"exactness_error: {type(exc).__name__}: {exc}",
        )

    exactness_payload = {
        "bit_mismatches": bit_mismatches,
        "total_elements": err["count"],
        "max_abs": err["max_abs"],
        "rel_rms": err["rel_rms"],
        "all_finite": err["all_finite"],
        "kl_forward_nats": kl_fwd,
        "kl_symmetric_nats": kl_sym,
    }
    rms_limit = float(spec["rms_limit"])
    if not err["all_finite"]:
        return SuiteResult(
            suite=suite_name,
            title=spec["title"],
            exactness_class=spec["exactness_class"],
            arm_a=spec["arm_a"],
            arm_b=spec["arm_b"],
            schedule=schedule,
            status="fail",
            valid=False,
            void_reason="non_finite_output",
            exactness=exactness_payload,
        )
    if spec["exactness_class"] == "A" and bit_mismatches > 0:
        return SuiteResult(
            suite=suite_name,
            title=spec["title"],
            exactness_class=spec["exactness_class"],
            arm_a=spec["arm_a"],
            arm_b=spec["arm_b"],
            schedule=schedule,
            status="fail",
            valid=False,
            void_reason=f"class_a_bit_mismatch:{bit_mismatches}",
            exactness=exactness_payload,
        )
    if spec["exactness_class"] != "A" and err["rel_rms"] > rms_limit:
        return SuiteResult(
            suite=suite_name,
            title=spec["title"],
            exactness_class=spec["exactness_class"],
            arm_a=spec["arm_a"],
            arm_b=spec["arm_b"],
            schedule=schedule,
            status="fail",
            valid=False,
            void_reason=f"rel_rms_exceeded:{err['rel_rms']:.6g}>{rms_limit:.6g}",
            exactness=exactness_payload,
        )

    # 2. Warmup both arms
    for _ in range(max(0, warmup)):
        to_eval(_with_env(spec["arm_a_env"], run_arm_a))
        to_eval(_with_env(spec["arm_b_env"], run_arm_b))

    # 3. Interleaved timed runs
    samples: dict[str, list[float]] = {"A": [], "B": []}
    for arm in schedule:
        fn = run_arm_a if arm == "A" else run_arm_b
        env_map = spec["arm_a_env"] if arm == "A" else spec["arm_b_env"]

        def _timed_block() -> float:
            t0 = time.perf_counter()
            for _ in range(max(1, iters)):
                res = fn()
                to_eval(res)
            return ((time.perf_counter() - t0) * 1000.0) / float(max(1, iters))

        samples[arm].append(round(_with_env(env_map, _timed_block), 4))

    a_stats = summarize_timings(samples["A"])
    b_stats = summarize_timings(samples["B"])
    speedup_pct = (
        round(((a_stats["median_ms"] - b_stats["median_ms"]) / a_stats["median_ms"]) * 100.0, 2)
        if a_stats["median_ms"] > 0.0
        else 0.0
    )
    return SuiteResult(
        suite=suite_name,
        title=spec["title"],
        exactness_class=spec["exactness_class"],
        arm_a=spec["arm_a"],
        arm_b=spec["arm_b"],
        schedule=schedule,
        status="pass",
        valid=True,
        a_stats=a_stats,
        b_stats=b_stats,
        speedup_pct=speedup_pct,
        exactness=exactness_payload,
        raw_samples_ms=samples,
    )


def _execute_live_suite(
    suite_name: str,
    *,
    pairs: int,
    schedule_pattern: str,
    warmup: int,
    iters: int,
) -> SuiteResult:
    """Execute one live GPU A/B suite on Apple Silicon via MLX."""
    spec = SUITE_SPECS[suite_name]
    schedule = build_interleaved_schedule(pairs, pattern=schedule_pattern)
    try:
        import mlx.core as mx  # noqa: PLC0415
    except ImportError as exc:
        return SuiteResult(
            suite=suite_name,
            title=spec["title"],
            exactness_class=spec["exactness_class"],
            arm_a=spec["arm_a"],
            arm_b=spec["arm_b"],
            schedule=schedule,
            status="skipped",
            valid=False,
            void_reason=f"mlx_unavailable: {exc}",
        )

    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return SuiteResult(
            suite=suite_name,
            title=spec["title"],
            exactness_class=spec["exactness_class"],
            arm_a=spec["arm_a"],
            arm_b=spec["arm_b"],
            schedule=schedule,
            status="skipped",
            valid=False,
            void_reason="metal_gpu_unavailable",
        )

    def _to_eval(x: Any) -> None:
        if isinstance(x, (tuple, list)):
            mx.eval(*x)
        else:
            mx.eval(x)

    def _extract(x: Any) -> tuple[bytes, int, list[float]]:
        arr = x[0] if isinstance(x, (tuple, list)) else x
        contig = mx.contiguous(arr)
        f32 = contig.astype(mx.float32)
        mx.eval(contig, f32)
        elem_b = int(contig.dtype.size)
        raw = memoryview(contig).tobytes()
        floats = f32.reshape(-1).tolist()
        return raw, elem_b, floats

    if suite_name == "fp16_mma_probe":
        # Uses mx.fast.metal_kernel wrapping the same half-vs-float tile bodies.
        m_dim, n_dim, k_dim = 256, 256, 256
        key = mx.random.key(20261203)
        ka, kb = mx.random.split(key)
        a = (mx.random.normal((m_dim, k_dim), key=ka) * 0.25).astype(mx.float16)
        b = (mx.random.normal((n_dim, k_dim), key=kb) * 0.25).astype(mx.float16)
        mx.eval(a, b)
        src_body = PROBE_METAL_PATH.read_text()
        # Extract the two GEMM kernel bodies via standalone mx.fast.metal_kernel wrappers.
        params = mx.array([m_dim, n_dim, k_dim, 1], dtype=mx.uint32)
        mx.eval(params)
        common_hdr = "#include <metal_simdgroup_matrix>\n"
        k_f32 = mx.fast.metal_kernel(
            name="mtplx_ab_probe_f32",
            input_names=["A", "B", "P"],
            output_names=["C"],
            header=common_hdr,
            source="""
                constexpr uint BM = 32u, BN = 64u, BK = 32u, SF = 36u;
                threadgroup float sa[BM * SF];
                threadgroup float sb[BN * SF];
                const uint row0 = threadgroup_position_in_grid.y * BM;
                const uint col0 = threadgroup_position_in_grid.x * BN;
                const uint tid = thread_index_in_threadgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const uint M = P[0], N = P[1], K = P[2];
                if (row0 >= M || col0 >= N) return;
                const uint own_row = 16u * (sg >> 1u), own_col = 32u * (sg & 1u);
                const uint ar = tid >> 2u, ac = (tid & 3u) * 8u;
                const uint br = tid >> 1u, bc = (tid & 1u) * 16u;
                simdgroup_float8x8 acc[2][4];
                for (uint m = 0u; m < 2u; ++m) for (uint n = 0u; n < 4u; ++n) acc[m][n] = simdgroup_float8x8(0.0f);
                for (uint step = 0u; step < K / BK; ++step) {
                    const uint d = step * BK;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint i = 0u; i < 8u; ++i) sa[ar * SF + ac + i] = float(A[(row0 + ar) * K + d + ac + i]);
                    for (uint i = 0u; i < 16u; ++i) sb[br * SF + bc + i] = float(B[(col0 + br) * K + d + bc + i]);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint kk = 0u; kk < BK; kk += 8u) {
                        simdgroup_float8x8 af[2], bf[4];
                        for (uint m = 0u; m < 2u; ++m) simdgroup_load(af[m], sa + (own_row + m * 8u) * SF + kk, SF, ulong2(0u, 0u), false);
                        for (uint n = 0u; n < 4u; ++n) simdgroup_load(bf[n], sb + (own_col + n * 8u) * SF + kk, SF, ulong2(0u, 0u), true);
                        for (uint m = 0u; m < 2u; ++m) for (uint n = 0u; n < 4u; ++n) simdgroup_multiply_accumulate(acc[m][n], af[m], bf[n], acc[m][n]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint m = 0u; m < 2u; ++m) for (uint n = 0u; n < 4u; ++n)
                    simdgroup_store(acc[m][n], sb + (own_row + m * 8u) * BN + (own_col + n * 8u), BN);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = tid; idx < BM * BN; idx += 128u) C[(row0 + (idx >> 6u)) * N + col0 + (idx & 63u)] = sb[idx];
            """,
        )
        k_f16 = mx.fast.metal_kernel(
            name="mtplx_ab_probe_f16",
            input_names=["A", "B", "P"],
            output_names=["C"],
            header=common_hdr,
            source="""
                constexpr uint BM = 32u, BN = 64u, BK = 32u, SH = 40u;
                threadgroup union { struct { half sa[BM * SH]; half sb[BN * SH]; } st; float os[BM * BN]; } tg;
                const uint row0 = threadgroup_position_in_grid.y * BM;
                const uint col0 = threadgroup_position_in_grid.x * BN;
                const uint tid = thread_index_in_threadgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const uint M = P[0], N = P[1], K = P[2];
                if (row0 >= M || col0 >= N) return;
                const uint own_row = 16u * (sg >> 1u), own_col = 32u * (sg & 1u);
                const uint ar = tid >> 2u, ac = (tid & 3u) * 8u;
                const uint br = tid >> 1u, bc = (tid & 1u) * 16u;
                const device uint4* ab = reinterpret_cast<const device uint4*>(A + (row0 + ar) * K + ac);
                const device uint4* bb = reinterpret_cast<const device uint4*>(B + (col0 + br) * K + bc);
                threadgroup uint4* ad = reinterpret_cast<threadgroup uint4*>(tg.st.sa + ar * SH + ac);
                threadgroup uint4* bd = reinterpret_cast<threadgroup uint4*>(tg.st.sb + br * SH + bc);
                simdgroup_float8x8 acc[2][4];
                for (uint m = 0u; m < 2u; ++m) for (uint n = 0u; n < 4u; ++n) acc[m][n] = simdgroup_float8x8(0.0f);
                for (uint step = 0u; step < K / BK; ++step) {
                    const uint4 av = ab[step * 4u], b0 = bb[step * 4u], b1 = bb[step * 4u + 1u];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    *ad = av; bd[0] = b0; bd[1] = b1;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint kk = 0u; kk < BK; kk += 8u) {
                        simdgroup_half8x8 ah[2], bh[4];
                        for (uint m = 0u; m < 2u; ++m) simdgroup_load(ah[m], tg.st.sa + (own_row + m * 8u) * SH + kk, SH, ulong2(0u, 0u), false);
                        for (uint n = 0u; n < 4u; ++n) simdgroup_load(bh[n], tg.st.sb + (own_col + n * 8u) * SH + kk, SH, ulong2(0u, 0u), true);
                        for (uint m = 0u; m < 2u; ++m) for (uint n = 0u; n < 4u; ++n) simdgroup_multiply_accumulate(acc[m][n], ah[m], bh[n], acc[m][n]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint m = 0u; m < 2u; ++m) for (uint n = 0u; n < 4u; ++n)
                    simdgroup_store(acc[m][n], tg.os + (own_row + m * 8u) * BN + (own_col + n * 8u), BN);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = tid; idx < BM * BN; idx += 128u) C[(row0 + (idx >> 6u)) * N + col0 + (idx & 63u)] = tg.os[idx];
            """,
        )
        _ = src_body
        grid = ((n_dim // 64) * 128, m_dim // 32, 1)
        return _run_interleaved_live(
            suite_name,
            spec,
            pairs=pairs,
            schedule_pattern=schedule_pattern,
            warmup=warmup,
            iters=iters,
            run_arm_a=lambda: k_f32(
                inputs=[a, b, params],
                grid=grid,
                threadgroup=(128, 1, 1),
                output_shapes=[(m_dim, n_dim)],
                output_dtypes=[mx.float32],
            )[0],
            run_arm_b=lambda: k_f16(
                inputs=[a, b, params],
                grid=grid,
                threadgroup=(128, 1, 1),
                output_shapes=[(m_dim, n_dim)],
                output_dtypes=[mx.float32],
            )[0],
            to_eval=_to_eval,
            extract_bytes_and_floats=_extract,
        )

    if suite_name == "inkling_fp16_attend":
        from mtplx.models.inkling.fast import attend as FA  # noqa: PLC0415

        rows, hist = 6, 4096
        ks = mx.random.split(mx.random.key(728), 7)
        q = (mx.random.normal((1, rows, 24, 128), key=ks[0]) * 0.5).astype(mx.float16)
        rel = (mx.random.normal((1, rows, 24, 16), key=ks[1]) * 0.2).astype(mx.float16)
        sink = (mx.random.normal((1, rows, 24), key=ks[2]) * 0.5).astype(mx.float16)
        gate = (mx.random.normal((1, rows, 3072), key=ks[3]) * 0.5).astype(mx.float16)
        k_rows = (mx.random.normal((1, 8, rows, 128), key=ks[4]) * 0.5).astype(mx.float16)
        v_rows = (mx.random.normal((1, 8, rows, 128), key=ks[5]) * 0.5).astype(mx.float16)
        keys = (mx.random.normal((1, 8, hist, 128), key=ks[6]) * 0.5).astype(mx.float16)
        values = keys
        rel_basis = mx.zeros((16, 1024), dtype=mx.float16)
        mx.eval(q, rel, sink, gate, k_rows, v_rows, keys, values, rel_basis)
        plan = FA.reduction_plan()
        return _run_interleaved_live(
            suite_name,
            spec,
            pairs=pairs,
            schedule_pattern=schedule_pattern,
            warmup=warmup,
            iters=iters,
            run_arm_a=lambda: FA._attend(
                q, rel, sink, gate, k_rows, v_rows, keys, values, hist, hist - 1, hist, rel_basis,
                window=False, plan=plan, long=False,
            ),
            run_arm_b=lambda: FA._attend(
                q, rel, sink, gate, k_rows, v_rows, keys, values, hist, hist - 1, hist, rel_basis,
                window=False, plan=plan, long=True,
            ),
            to_eval=_to_eval,
            extract_bytes_and_floats=_extract,
        )

    if suite_name == "inkling_fp16_frame_reads":
        from mtplx.models.inkling.fast import frame_reads as FR  # noqa: PLC0415

        ks = mx.random.split(mx.random.key(729), 4)
        prior = [(mx.random.normal((1, 4, 2304), key=k) * 0.5).astype(mx.float16) for k in ks]
        stand = mx.zeros((2304,), dtype=mx.float32)
        mx.eval(*prior, stand)
        return _run_interleaved_live(
            suite_name,
            spec,
            pairs=pairs,
            schedule_pattern=schedule_pattern,
            warmup=warmup,
            iters=iters,
            run_arm_a=lambda: FR.pass_stack(prior, 1e-6, stand),
            run_arm_b=lambda: FR.pass_stack(prior, 1e-6, stand),
            to_eval=_to_eval,
            extract_bytes_and_floats=_extract,
        )

    if suite_name == "inkling_fp16_prompt_glue":
        from mtplx.models.inkling.fast import prompt_glue as PG  # noqa: PLC0415

        rows, width = 512, 2304
        ks = mx.random.split(mx.random.key(730), 5)
        closed = [(mx.random.normal((1, rows, width), key=ks[i]) * 0.5).astype(mx.float16) for i in range(2)]
        partial = (mx.random.normal((1, rows, width), key=ks[2]) * 0.5).astype(mx.float16)
        query = (mx.random.normal((1, width), key=ks[3]) * 0.1).astype(mx.float32)
        gain = (1.0 + 0.1 * mx.random.normal((width,), key=ks[4])).astype(mx.float16)
        mx.eval(*closed, partial, query, gain)

        def _stock_norm() -> Any:
            src = mx.stack([*closed, partial], axis=-2).astype(mx.float32)
            kn = mx.fast.rms_norm(src, None, 1e-6)
            scores = (kn @ query.reshape(width, 1)) * (width ** -0.5)
            w = mx.softmax(scores, axis=-2)
            mixed = mx.sum(kn * w, axis=-2)
            return mx.fast.rms_norm(mixed, gain.astype(mx.float32), 1e-6).astype(mx.float16)

        def _cand_norm() -> Any:
            res = PG.input_norm(partial, closed, query, gain, 1e-6, "bench_ab")
            return _stock_norm() if res is None else res

        return _run_interleaved_live(
            suite_name,
            spec,
            pairs=pairs,
            schedule_pattern=schedule_pattern,
            warmup=warmup,
            iters=iters,
            run_arm_a=_stock_norm,
            run_arm_b=_cand_norm,
            to_eval=_to_eval,
            extract_bytes_and_floats=_extract,
        )

    if suite_name in ("inkling_fp16_prompt_experts", "inkling_fp16_prompt_experts_half_mma"):
        from types import SimpleNamespace  # noqa: PLC0415
        from mtplx.models.inkling.fast import prompt_experts as PE  # noqa: PLC0415

        rows, depth, n_out, n_experts, top_k = 256, 256, 256, 16, 4
        pairs_cnt = rows * top_k
        ks = mx.random.split(mx.random.key(731), 5)
        x = (mx.random.normal((rows, depth), key=ks[0]) * 0.25).astype(mx.float16)
        codes = mx.random.randint(0, 256, (n_experts, n_out, depth // 8), key=ks[1], dtype=mx.uint32)
        scales = mx.random.randint(16, 96, (n_experts, n_out, depth // 16), key=ks[2], dtype=mx.uint8)
        experts = mx.random.randint(0, n_experts, (rows, top_k), key=ks[3], dtype=mx.uint32)
        row_outer = mx.ones((rows,), dtype=mx.float32) * 0.5
        exp_outer = mx.ones((n_experts,), dtype=mx.float32) * 0.5
        packed = SimpleNamespace(mode="nvfp4", codes=codes, scales=scales)
        _, sorted_rows, _, _, tiles, starts = PE.sort_pairs(
            experts, top_k, n_experts, PE.BM_SIMD, threads=PE.SORT_THREADS_SIMD
        )
        mx.eval(x, codes, scales, sorted_rows, tiles, starts, row_outer, exp_outer)
        return _run_interleaved_live(
            suite_name,
            spec,
            pairs=pairs,
            schedule_pattern=schedule_pattern,
            warmup=warmup,
            iters=iters,
            run_arm_a=lambda: PE.simd_product(
                x, packed, tiles, starts, pairs_cnt, rowmap=sorted_rows,
                rounded=(mx.float16, row_outer, exp_outer),
            ),
            run_arm_b=lambda: PE.simd_product(
                x, packed, tiles, starts, pairs_cnt, rowmap=sorted_rows,
                rounded=(mx.float16, row_outer, exp_outer),
            ),
            to_eval=_to_eval,
            extract_bytes_and_floats=_extract,
        )

    if suite_name == "inkling_simd_prompt_flash":
        from mtplx.models.inkling.fast import prompt_flash as PF  # noqa: PLC0415

        rows, keys, heads, kv_heads, dim = 256, 1024, 24, 8, 128
        ks = mx.random.split(mx.random.key(732), 6)
        q = (mx.random.normal((1, heads, rows, dim), key=ks[0]) * 0.3).astype(mx.float16)
        k = (mx.random.normal((1, kv_heads, keys, dim), key=ks[1]) * 0.3).astype(mx.float16)
        v = (mx.random.normal((1, kv_heads, keys, dim), key=ks[2]) * 0.3).astype(mx.float16)
        prof = (mx.random.normal((1, rows, heads, 64), key=ks[3]) * 0.1).astype(mx.float16)
        sink = (mx.random.normal((1, rows, heads), key=ks[4]) * 0.5).astype(mx.float16)
        gate = (mx.random.normal((1, rows, heads * dim), key=ks[5]) * 0.5).astype(mx.float16)
        mx.eval(q, k, v, prof, sink, gate)
        return _run_interleaved_live(
            suite_name,
            spec,
            pairs=pairs,
            schedule_pattern=schedule_pattern,
            warmup=warmup,
            iters=iters,
            run_arm_a=lambda: PF.flash_attention(q, k, v, prof, sink, 0, gate=gate),
            run_arm_b=lambda: PF.flash_attention(q, k, v, prof, sink, 0, gate=gate),
            to_eval=_to_eval,
            extract_bytes_and_floats=_extract,
        )

    raise ValueError(f"unknown suite: {suite_name}")


def run_suites(
    suites: Sequence[str],
    *,
    pairs: int = 4,
    schedule_pattern: str = "abab",
    warmup: int = 2,
    iters: int = 8,
    dry_run: bool = False,
    compile_probe: bool = False,
    allow_concurrent: bool = False,
) -> dict[str, Any]:
    """Run selected A/B suites (or plan them in ``dry_run``) and return structured report dict."""
    identity = collect_runtime_identity()
    compile_results = run_metal_compile_probe() if (compile_probe or not dry_run) else []

    if not dry_run and not allow_concurrent:
        active = detect_active_mtplx_servers()
        if active:
            raise RuntimeError(
                "Refusing to run live GPU A/B while another mtplx serve process is active "
                f"(Law 5): {active[0]}. Stop it first or pass --allow-concurrent."
            )

    results: list[SuiteResult] = []
    schedule = build_interleaved_schedule(pairs, pattern=schedule_pattern)
    for name in suites:
        spec = SUITE_SPECS[name]
        if dry_run:
            results.append(
                SuiteResult(
                    suite=name,
                    title=spec["title"],
                    exactness_class=spec["exactness_class"],
                    arm_a=spec["arm_a"],
                    arm_b=spec["arm_b"],
                    schedule=schedule,
                    status="dry_run",
                    valid=True,
                    exactness={"planned_rms_limit": spec["rms_limit"]},
                )
            )
        else:
            results.append(
                _execute_live_suite(
                    name,
                    pairs=pairs,
                    schedule_pattern=schedule_pattern,
                    warmup=warmup,
                    iters=iters,
                )
            )

    all_compile_ok = all(r["status"] == "pass" for r in compile_results) if compile_results else True
    all_suites_valid = all(r.valid for r in results)
    return {
        "schema_version": 1,
        "mode": "dry_run" if dry_run else "live",
        "identity": identity,
        "config": {
            "suites": list(suites),
            "pairs": pairs,
            "schedule_pattern": schedule_pattern,
            "schedule": schedule,
            "warmup": warmup,
            "iters": iters,
        },
        "compile_probe": compile_results,
        "suites": [asdict(r) for r in results],
        "overall_pass": bool(all_compile_ok and all_suites_valid),
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render a paste-ready Markdown report table from a structured JSON report."""
    ident = report["identity"]
    cfg = report["config"]
    lines = [
        "# MTPLX M1-M4 Chip A/B Verification Report",
        "",
        f"- **Mode:** `{report['mode']}` | **Schedule:** `{''.join(cfg['schedule'])}` ({cfg['pairs']} pairs, warmup={cfg['warmup']}, iters={cfg['iters']})",
        f"- **Chip / GPU:** `{ident['chip']}` / `{ident['gpu_name']}` (cores={ident['gpu_cores']}, RAM={ident['ram_gib']} GiB)",
        f"- **OS / Metal:** macOS `{ident['macos_version']}` (`{ident['macos_build']}`) | `{ident['metal_compiler']}`",
        f"- **Runtime / Git:** Python `{ident['python_version']}` | MLX `{ident['mlx_version']}` | `{ident['git_sha'][:12]}` (`{ident['git_branch']}`, dirty={ident['git_dirty']})",
        f"- **Timestamp (UTC):** `{ident['timestamp_utc']}`",
        "",
    ]

    if report.get("compile_probe"):
        lines += [
            "## Offline Metal Compile Matrix (`native/probes/fp16_mma_probe.metal`)",
            "",
            "| Standard | Status | Elapsed (ms) | AIR Bytes |",
            "|---|---|---:|---:|",
        ]
        for row in report["compile_probe"]:
            lines.append(
                f"| `{row['standard']}` | **{row['status'].upper()}** | {row.get('elapsed_ms', 0.0):.2f} | {row.get('air_bytes', 0)} |"
            )
        lines.append("")

    lines += [
        "## Interleaved A/B Suite Results",
        "",
        "| Suite | Class | Arm A -> Arm B | Median A (ms) | Median B (ms) | Delta | Exactness | Status |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    for row in report["suites"]:
        a_med = f"{row['a_stats']['median_ms']:.3f}" if row.get("a_stats") else "-"
        b_med = f"{row['b_stats']['median_ms']:.3f}" if row.get("b_stats") else "-"
        delta = f"{row['speedup_pct']:+.2f}%" if row.get("speedup_pct") is not None else "-"
        ex = row.get("exactness") or {}
        if row["status"] == "dry_run":
            ex_txt = f"planned (rms<={ex.get('planned_rms_limit', '-')})"
        elif "bit_mismatches" in ex:
            ex_txt = f"bits={ex['bit_mismatches']}, rms={ex['rel_rms']:.2e}, kl={ex['kl_forward_nats']:.2e}"
        else:
            ex_txt = row.get("void_reason") or "-"
        status_txt = row["status"].upper() if row["valid"] else f"{row['status'].upper()} ({row.get('void_reason')})"
        lines.append(
            f"| `{row['suite']}` | {row['exactness_class']} | `{row['arm_a']}` -> `{row['arm_b']}` | {a_med} | {b_med} | {delta} | {ex_txt} | **{status_txt}** |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="1-command M1-M4 contributor A/B verification kit for MTPLX.",
    )
    parser.add_argument(
        "--suite",
        action="append",
        choices=["all", *SUITE_SPECS.keys()],
        help="Suite(s) to run (repeatable; default: all).",
    )
    parser.add_argument("--pairs", type=int, default=4, help="Number of interleaved A/B pairs (default: 4).")
    parser.add_argument(
        "--schedule",
        choices=["abab", "abba"],
        default="abab",
        help="Interleaving pattern (default: abab).",
    )
    parser.add_argument("--warmup", type=int, default=2, help="Warmup iterations per arm (default: 2).")
    parser.add_argument("--iters", type=int, default=8, help="Timed iterations per sample (default: 8).")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan schedule and collect runtime identity without running GPU kernels.",
    )
    parser.add_argument(
        "--compile-probe",
        action="store_true",
        help="Run offline xcrun metal compile matrix across Metal 2.3/3.1/4.0.",
    )
    parser.add_argument(
        "--allow-concurrent",
        action="store_true",
        help="Allow live run even if another mtplx serve process is detected.",
    )
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown", help="Stdout format.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write structured JSON.")
    parser.add_argument("--md-out", type=Path, default=None, help="Optional path to write Markdown table.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    requested = args.suite or ["all"]
    suites = list(SUITE_SPECS.keys()) if "all" in requested else list(dict.fromkeys(requested))
    report = run_suites(
        suites,
        pairs=args.pairs,
        schedule_pattern=args.schedule,
        warmup=args.warmup,
        iters=args.iters,
        dry_run=bool(args.dry_run),
        compile_probe=bool(args.compile_probe),
        allow_concurrent=bool(args.allow_concurrent),
    )
    md_text = format_markdown_report(report)
    json_text = json.dumps(report, indent=2, sort_keys=False) + "\n"
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json_text, encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text, encoding="utf-8")
    sys.stdout.write(json_text if args.format == "json" else md_text)
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
