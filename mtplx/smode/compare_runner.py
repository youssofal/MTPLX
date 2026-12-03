# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""MTPLX v3 Opt-In S-Mode: Sequential Law-5-Safe ``--compare-s-mode`` Harness.

Executes a Lossless arm and an S-Mode arm **strictly sequentially** (never two
simultaneous model or GPU workloads — Law 5), verifies zero S-Mode leaks during
the Lossless arm (P1-15), clears GPU cache between arms, and emits a Law-6
traceable paired speed + memory + KL divergence receipt with exact immutable
profile digests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np

from mtplx.engine.contracts import ComputeMode, parse_compute_mode
from mtplx.smode.profile import (
    SModeProfile,
    build_smode_profile,
    kl_divergence_from_logits,
    reset_smode_telemetry,
    smode_bytes_allocated,
    smode_pipelines_built,
)

GPU_LOCK_PATH: Path = Path.home() / ".mtplx" / "locks" / "gpu-model.lock"


class ConcurrentArmError(RuntimeError):
    """Raised if a second compare arm attempts to run concurrently (Law 5 violation)."""


class _SequentialArmGuard:
    """Process-local mutex proving at most one compare arm executes at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_arm: str | None = None
        self._max_concurrent: int = 0
        self._current_concurrent: int = 0

    def enter(self, arm_name: str) -> None:
        with self._lock:
            if self._active_arm is not None:
                raise ConcurrentArmError(
                    f"Law 5 violation: cannot start arm {arm_name!r} while "
                    f"arm {self._active_arm!r} is still active!"
                )
            self._active_arm = arm_name
            self._current_concurrent += 1
            if self._current_concurrent > self._max_concurrent:
                self._max_concurrent = self._current_concurrent

    def exit(self, arm_name: str) -> None:
        with self._lock:
            if self._active_arm == arm_name:
                self._active_arm = None
            self._current_concurrent = max(0, self._current_concurrent - 1)

    @property
    def max_concurrent(self) -> int:
        with self._lock:
            return self._max_concurrent

    def reset_peak(self) -> None:
        with self._lock:
            self._max_concurrent = self._current_concurrent


_ARM_GUARD = _SequentialArmGuard()


@dataclass(frozen=True)
class ArmMeasurement:
    """Measured telemetry for one arm (either Lossless or S-Mode)."""

    arm_name: str
    compute_mode: str
    profile_digest: str
    tok_per_s: float
    ttft_ms: float
    step_us: float
    peak_memory_bytes: int
    kv_or_state_bytes: int
    effective_gb_s: float
    smode_pipelines_built: int
    smode_bytes_allocated: int
    elapsed_s: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_name": self.arm_name,
            "compute_mode": self.compute_mode,
            "profile_digest": self.profile_digest,
            "tok_per_s": round(self.tok_per_s, 4),
            "ttft_ms": round(self.ttft_ms, 4),
            "step_us": round(self.step_us, 3),
            "peak_memory_bytes": int(self.peak_memory_bytes),
            "kv_or_state_bytes": int(self.kv_or_state_bytes),
            "effective_gb_s": round(self.effective_gb_s, 3),
            "smode_pipelines_built": int(self.smode_pipelines_built),
            "smode_bytes_allocated": int(self.smode_bytes_allocated),
            "elapsed_s": round(self.elapsed_s, 4),
            "extra": dict(self.extra),
        }


@dataclass(frozen=True)
class CompareSModeReceipt:
    """Law-6 paired Lossless-vs-S-Mode receipt with digests, speed, memory, and KL."""

    workload_name: str
    model_type: str
    model_family: str
    context_tokens: int
    lossless_arm: ArmMeasurement
    smode_arm: ArmMeasurement
    tok_s_speedup: float
    ttft_speedup: float
    step_speedup: float
    memory_reduction_ratio: float
    peak_memory_reduction_ratio: float
    kl_divergence_mean: float
    kl_divergence_max: float
    cosine_similarity: float
    max_abs_diff: float
    topk_overlap: float | None
    zero_leak_verified: bool
    sequential_verified: bool
    provisional: bool
    provisional_reason: str
    runtime_identity: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload_name": self.workload_name,
            "model_type": self.model_type,
            "model_family": self.model_family,
            "context_tokens": int(self.context_tokens),
            "lossless_profile_digest": self.lossless_arm.profile_digest,
            "smode_profile_digest": self.smode_arm.profile_digest,
            "lossless_arm": self.lossless_arm.to_dict(),
            "smode_arm": self.smode_arm.to_dict(),
            "tok_s_speedup": round(self.tok_s_speedup, 4),
            "ttft_speedup": round(self.ttft_speedup, 4),
            "step_speedup": round(self.step_speedup, 4),
            "memory_reduction_ratio": round(self.memory_reduction_ratio, 4),
            "peak_memory_reduction_ratio": round(self.peak_memory_reduction_ratio, 4),
            "kl_divergence_mean": self.kl_divergence_mean,
            "kl_divergence_max": self.kl_divergence_max,
            "cosine_similarity": self.cosine_similarity,
            "max_abs_diff": self.max_abs_diff,
            "topk_overlap": self.topk_overlap,
            "zero_leak_verified": bool(self.zero_leak_verified),
            "sequential_verified": bool(self.sequential_verified),
            "provisional": bool(self.provisional),
            "provisional_reason": self.provisional_reason,
            "runtime_identity": dict(self.runtime_identity),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


@dataclass
class ArmOutcome:
    """Return payload from an individual sequential arm callback."""

    tok_per_s: float
    ttft_ms: float
    step_us: float
    peak_memory_bytes: int
    kv_or_state_bytes: int
    effective_gb_s: float
    outputs: np.ndarray | None = None
    logits: np.ndarray | None = None
    topk_indices: np.ndarray | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _runtime_identity() -> dict[str, Any]:
    ident: dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "pid": os.getpid(),
    }
    try:
        import mlx.core as mx

        ident["mlx_version"] = getattr(mx, "__version__", "unknown")
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        if isinstance(info, dict):
            ident["device_name"] = info.get("device_name", "unknown")
            ident["architecture"] = info.get("architecture", "unknown")
            ident["memory_size"] = info.get("memory_size", 0)
    except Exception:
        ident["mlx_version"] = "unavailable"
    return ident


def _release_gpu_between_arms() -> None:
    gc.collect()
    try:
        import mlx.core as mx

        mx.synchronize()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        pass
    gc.collect()


def _compare_outputs_and_logits(
    ref_out: np.ndarray | None,
    cand_out: np.ndarray | None,
    ref_logits: np.ndarray | None,
    cand_logits: np.ndarray | None,
    ref_topk: np.ndarray | None,
    cand_topk: np.ndarray | None,
) -> tuple[float, float, float, float, float | None]:
    kl_mean = 0.0
    kl_max = 0.0
    if ref_logits is not None and cand_logits is not None:
        rl = np.asarray(ref_logits, dtype=np.float64)
        cl = np.asarray(cand_logits, dtype=np.float64)
        if rl.ndim == 1:
            rl = rl[None, :]
            cl = cl[None, :]
        else:
            rl = rl.reshape(-1, rl.shape[-1])
            cl = cl.reshape(-1, cl.shape[-1])
        kls = [kl_divergence_from_logits(rl[i], cl[i]) for i in range(rl.shape[0])]
        kl_mean = float(np.mean(kls)) if kls else 0.0
        kl_max = float(np.max(kls)) if kls else 0.0

    cos_sim = 1.0
    max_abs = 0.0
    if ref_out is not None and cand_out is not None:
        ro = np.asarray(ref_out, dtype=np.float64).reshape(-1)
        co = np.asarray(cand_out, dtype=np.float64).reshape(-1)
        max_abs = float(np.max(np.abs(ro - co))) if ro.size else 0.0
        denom = float(np.linalg.norm(ro) * np.linalg.norm(co))
        cos_sim = float(np.dot(ro, co) / denom) if denom > 0.0 else 1.0

    topk_overlap: float | None = None
    if ref_topk is not None and cand_topk is not None:
        rt = np.asarray(ref_topk)
        ct = np.asarray(cand_topk)
        if rt.ndim == 1:
            rt = rt[None, :]
            ct = ct[None, :]
        overlaps: list[float] = []
        for i in range(rt.shape[0]):
            s_ref = set(rt[i].tolist())
            s_cand = set(ct[i].tolist())
            overlaps.append(len(s_ref & s_cand) / max(1, len(s_ref)))
        topk_overlap = float(np.mean(overlaps)) if overlaps else 1.0

    return kl_mean, kl_max, cos_sim, max_abs, topk_overlap


def run_sequential_compare(
    *,
    workload_name: str,
    context_tokens: int,
    lossless_profile: SModeProfile,
    smode_profile: SModeProfile,
    run_lossless_arm: Callable[[SModeProfile], ArmOutcome],
    run_smode_arm: Callable[[SModeProfile], ArmOutcome],
    provisional: bool = True,
    provisional_reason: str = "laptop_utilization_no_max_fan_calibration",
    acquire_machine_gpu_lock: bool = False,
) -> CompareSModeReceipt:
    """Run Lossless arm then S-Mode arm strictly sequentially and return a Law-6 receipt.

    Set ``acquire_machine_gpu_lock=True`` only when invoking standalone outside
    ``run_with_gpu_lock.py`` (otherwise the parent wrapper already holds the flock).
    """
    if not lossless_profile.is_lossless:
        raise ValueError("lossless_profile must have ComputeMode.LOSSLESS")
    if not smode_profile.is_smode:
        raise ValueError("smode_profile must have SMODE_STANDARD or SMODE_EXTREME")

    def _execute_pair() -> CompareSModeReceipt:
        _ARM_GUARD.reset_peak()

        # ---------------- Arm 1: Lossless (strictly isolated, zero S-Mode leaks) ----------------
        _release_gpu_between_arms()
        reset_smode_telemetry()
        _ARM_GUARD.enter("lossless")
        t0 = time.perf_counter()
        try:
            lossless_res = run_lossless_arm(lossless_profile)
            lossless_elapsed = time.perf_counter() - t0
            lossless_pipes = smode_pipelines_built()
            lossless_bytes = smode_bytes_allocated()
        finally:
            _ARM_GUARD.exit("lossless")

        lossless_arm = ArmMeasurement(
            arm_name="lossless",
            compute_mode=lossless_profile.compute_mode.wire_name,
            profile_digest=lossless_profile.profile_digest,
            tok_per_s=float(lossless_res.tok_per_s),
            ttft_ms=float(lossless_res.ttft_ms),
            step_us=float(lossless_res.step_us),
            peak_memory_bytes=int(lossless_res.peak_memory_bytes),
            kv_or_state_bytes=int(lossless_res.kv_or_state_bytes),
            effective_gb_s=float(lossless_res.effective_gb_s),
            smode_pipelines_built=lossless_pipes,
            smode_bytes_allocated=lossless_bytes,
            elapsed_s=lossless_elapsed,
            extra=dict(lossless_res.extra),
        )

        # Preserve only small numpy outputs/logits needed for KL comparison; drop GPU state!
        ref_out = lossless_res.outputs
        ref_logits = lossless_res.logits
        ref_topk = lossless_res.topk_indices
        del lossless_res
        _release_gpu_between_arms()

        # ---------------- Arm 2: S-Mode (runs ONLY after Arm 1 is completely released) ----------
        reset_smode_telemetry()
        _ARM_GUARD.enter("smode")
        t1 = time.perf_counter()
        try:
            smode_res = run_smode_arm(smode_profile)
            smode_elapsed = time.perf_counter() - t1
            smode_pipes = smode_pipelines_built()
            smode_bytes = smode_bytes_allocated()
        finally:
            _ARM_GUARD.exit("smode")

        smode_arm = ArmMeasurement(
            arm_name=smode_profile.compute_mode.wire_name,
            compute_mode=smode_profile.compute_mode.wire_name,
            profile_digest=smode_profile.profile_digest,
            tok_per_s=float(smode_res.tok_per_s),
            ttft_ms=float(smode_res.ttft_ms),
            step_us=float(smode_res.step_us),
            peak_memory_bytes=int(smode_res.peak_memory_bytes),
            kv_or_state_bytes=int(smode_res.kv_or_state_bytes),
            effective_gb_s=float(smode_res.effective_gb_s),
            smode_pipelines_built=smode_pipes,
            smode_bytes_allocated=smode_bytes,
            elapsed_s=smode_elapsed,
            extra=dict(smode_res.extra),
        )

        cand_out = smode_res.outputs
        cand_logits = smode_res.logits
        cand_topk = smode_res.topk_indices
        del smode_res
        _release_gpu_between_arms()

        kl_mean, kl_max, cos_sim, max_abs, topk_ov = _compare_outputs_and_logits(
            ref_out, cand_out, ref_logits, cand_logits, ref_topk, cand_topk
        )

        tok_speedup = (
            smode_arm.tok_per_s / lossless_arm.tok_per_s
            if lossless_arm.tok_per_s > 0.0
            else 0.0
        )
        ttft_speedup = (
            lossless_arm.ttft_ms / smode_arm.ttft_ms
            if smode_arm.ttft_ms > 0.0
            else 0.0
        )
        step_speedup = (
            lossless_arm.step_us / smode_arm.step_us
            if smode_arm.step_us > 0.0
            else 0.0
        )
        mem_ratio = (
            float(lossless_arm.kv_or_state_bytes) / float(max(1, smode_arm.kv_or_state_bytes))
            if lossless_arm.kv_or_state_bytes > 0
            else 1.0
        )
        peak_ratio = (
            float(lossless_arm.peak_memory_bytes) / float(max(1, smode_arm.peak_memory_bytes))
            if lossless_arm.peak_memory_bytes > 0
            else 1.0
        )

        return CompareSModeReceipt(
            workload_name=workload_name,
            model_type=smode_profile.model_type,
            model_family=smode_profile.model_family,
            context_tokens=int(context_tokens),
            lossless_arm=lossless_arm,
            smode_arm=smode_arm,
            tok_s_speedup=tok_speedup,
            ttft_speedup=ttft_speedup,
            step_speedup=step_speedup,
            memory_reduction_ratio=mem_ratio,
            peak_memory_reduction_ratio=peak_ratio,
            kl_divergence_mean=kl_mean,
            kl_divergence_max=kl_max,
            cosine_similarity=cos_sim,
            max_abs_diff=max_abs,
            topk_overlap=topk_ov,
            zero_leak_verified=(
                lossless_arm.smode_pipelines_built == 0
                and lossless_arm.smode_bytes_allocated == 0
            ),
            sequential_verified=(_ARM_GUARD.max_concurrent == 1),
            provisional=bool(provisional),
            provisional_reason=str(provisional_reason) if provisional else "",
            runtime_identity=_runtime_identity(),
        )

    if not acquire_machine_gpu_lock:
        return _execute_pair()

    GPU_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GPU_LOCK_PATH, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0)
            fh.truncate()
            fh.write(f"pid={os.getpid()} compare_s_mode={workload_name}\n")
            fh.flush()
            return _execute_pair()
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


# ------------------------------------ built-in synthetic GPU paired benchmarks


def run_paired_kv_compare(
    *,
    kv_len: int = 32768,
    num_q_heads: int = 16,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    tail_tokens: int = 256,
    smode_mode: ComputeMode | str = ComputeMode.SMODE_STANDARD,
    model_type: str = "qwen3_5_moe",
    warmup_iters: int = 3,
    timed_iters: int = 10,
    num_splits: int | None = None,
    seed: int = 2026,
    provisional: bool = True,
) -> CompareSModeReceipt:
    """Sequential paired GPU microbenchmark: BF16 SDPA vs S-Mode Tiered Rotated KV."""
    import mlx.core as mx
    from mtplx.smode.kv_tiered_rot import (
        quantize_kv_pages_rot_int8_gpu,
        quantize_kv_pages_rot_k5v4_gpu,
        smode_kv_rot_int8_attention,
        smode_kv_rot_k5v4_attention,
    )

    mode = parse_compute_mode(smode_mode)
    lossless_prof = build_smode_profile(ComputeMode.LOSSLESS, model_type=model_type)
    smode_prof = build_smode_profile(
        mode,
        model_type=model_type,
        kv_tail_tokens=tail_tokens,
        kv_crossover_tokens=min(2048, max(256, kv_len // 2)),
    )

    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(head_dim)
    quant_len = max(0, kv_len - tail_tokens)
    actual_tail = kv_len - quant_len

    # Fixed small random projection for downstream logit KL measurement (d -> vocab=256).
    proj = (rng.standard_normal((head_dim, 256)) / math.sqrt(head_dim)).astype(np.float32)

    # Generate deterministic synthetic tensors (keep moderate CPU memory; create per-arm on GPU).
    q_np = (rng.standard_normal((num_q_heads, 1, head_dim)) * 0.4).astype(np.float16)
    k_np = (rng.standard_normal((num_kv_heads, kv_len, head_dim)) * 0.4).astype(np.float16)
    v_np = (rng.standard_normal((num_kv_heads, kv_len, head_dim)) * 0.4).astype(np.float16)

    def _lossless_arm(_prof: SModeProfile) -> ArmOutcome:
        q_mx = mx.array(q_np, dtype=mx.bfloat16)[None, :, :, :]  # [1, Hq, 1, D]
        k_mx = mx.array(k_np, dtype=mx.bfloat16)[None, :, :, :]  # [1, Hkv, T, D]
        v_mx = mx.array(v_np, dtype=mx.bfloat16)[None, :, :, :]  # [1, Hkv, T, D]
        mx.eval(q_mx, k_mx, v_mx)

        t_ttft0 = time.perf_counter()
        out = mx.fast.scaled_dot_product_attention(q_mx, k_mx, v_mx, scale=scale)
        mx.eval(out)
        ttft_ms = (time.perf_counter() - t_ttft0) * 1e3

        for _ in range(warmup_iters):
            out = mx.fast.scaled_dot_product_attention(q_mx, k_mx, v_mx, scale=scale)
            mx.eval(out)

        mx.synchronize()
        t0 = time.perf_counter()
        for _ in range(timed_iters):
            out = mx.fast.scaled_dot_product_attention(q_mx, k_mx, v_mx, scale=scale)
            mx.async_eval(out)
        mx.synchronize()
        dt = time.perf_counter() - t0
        step_us = (dt / max(1, timed_iters)) * 1e6

        kv_bytes = num_kv_heads * kv_len * head_dim * 4  # K+V bf16 (2B + 2B)
        gb_s = (kv_bytes / 1e9) / max(1e-9, step_us * 1e-6)
        peak_bytes = (
            int(mx.get_peak_memory())
            if hasattr(mx, "get_peak_memory")
            else kv_bytes
        )
        out_np = np.asarray(out[0].astype(mx.float32), dtype=np.float32)  # [Hq, 1, D]
        logits_np = out_np[:, 0, :] @ proj  # [Hq, 256]
        return ArmOutcome(
            tok_per_s=1e6 / max(1e-3, step_us),
            ttft_ms=ttft_ms,
            step_us=step_us,
            peak_memory_bytes=max(peak_bytes, kv_bytes),
            kv_or_state_bytes=kv_bytes,
            effective_gb_s=gb_s,
            outputs=out_np,
            logits=logits_np,
            extra={"backend": "mlx_bf16_sdpa"},
        )

    def _smode_arm(prof: SModeProfile) -> ArmOutcome:
        q_mx = mx.array(q_np, dtype=mx.bfloat16)  # [Hq, 1, D]
        k_full = mx.array(k_np, dtype=mx.bfloat16)
        v_full = mx.array(v_np, dtype=mx.bfloat16)
        k_pref, v_pref = k_full[:, :quant_len, :], v_full[:, :quant_len, :]
        k_tail, v_tail = k_full[:, quant_len:, :], v_full[:, quant_len:, :]

        t_ttft0 = time.perf_counter()
        if prof.kv_mode == "rot_int8":
            k_i8, k_sc, v_u8, v_sc = quantize_kv_pages_rot_int8_gpu(k_pref, v_pref, prof)
            mx.eval(k_i8, k_sc, v_u8, v_sc, k_tail, v_tail, q_mx)
            # Release uncompressed prefix before measuring steady-state decode!
            del k_full, v_full, k_pref, v_pref
            out = smode_kv_rot_int8_attention(
                q_mx,
                k_i8,
                k_sc,
                v_u8,
                v_sc,
                prof,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                quant_len=quant_len,
                k_tail=k_tail,
                v_tail=v_tail,
                softmax_scale=scale,
                causal=True,
                num_splits=num_splits,
            )
            mx.eval(out)
            ttft_ms = (time.perf_counter() - t_ttft0) * 1e3

            for _ in range(warmup_iters):
                out = smode_kv_rot_int8_attention(
                    q_mx,
                    k_i8,
                    k_sc,
                    v_u8,
                    v_sc,
                    prof,
                    num_q_heads=num_q_heads,
                    num_kv_heads=num_kv_heads,
                    quant_len=quant_len,
                    k_tail=k_tail,
                    v_tail=v_tail,
                    softmax_scale=scale,
                    causal=True,
                    num_splits=num_splits,
                )
                mx.eval(out)

            mx.synchronize()
            t0 = time.perf_counter()
            for _ in range(timed_iters):
                out = smode_kv_rot_int8_attention(
                    q_mx,
                    k_i8,
                    k_sc,
                    v_u8,
                    v_sc,
                    prof,
                    num_q_heads=num_q_heads,
                    num_kv_heads=num_kv_heads,
                    quant_len=quant_len,
                    k_tail=k_tail,
                    v_tail=v_tail,
                    softmax_scale=scale,
                    causal=True,
                    num_splits=num_splits,
                )
                mx.async_eval(out)
            mx.synchronize()
            dt = time.perf_counter() - t0
            kv_bytes = (
                num_kv_heads * quant_len * (head_dim * 2 + 8)
                + num_kv_heads * actual_tail * head_dim * 4
            )
        else:
            kp, ks, kz, vp, vs, vz = quantize_kv_pages_rot_k5v4_gpu(
                k_pref, v_pref, prof, group_size=prof.kv_group_size
            )
            mx.eval(kp, ks, kz, vp, vs, vz, k_tail, v_tail, q_mx)
            del k_full, v_full, k_pref, v_pref
            out = smode_kv_rot_k5v4_attention(
                q_mx,
                kp,
                ks,
                kz,
                vp,
                vs,
                vz,
                prof,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                quant_len=quant_len,
                k_tail=k_tail,
                v_tail=v_tail,
                group_size=prof.kv_group_size,
                softmax_scale=scale,
                causal=True,
                num_splits=num_splits,
            )
            mx.eval(out)
            ttft_ms = (time.perf_counter() - t_ttft0) * 1e3

            for _ in range(warmup_iters):
                out = smode_kv_rot_k5v4_attention(
                    q_mx,
                    kp,
                    ks,
                    kz,
                    vp,
                    vs,
                    vz,
                    prof,
                    num_q_heads=num_q_heads,
                    num_kv_heads=num_kv_heads,
                    quant_len=quant_len,
                    k_tail=k_tail,
                    v_tail=v_tail,
                    group_size=prof.kv_group_size,
                    softmax_scale=scale,
                    causal=True,
                    num_splits=num_splits,
                )
                mx.eval(out)

            mx.synchronize()
            t0 = time.perf_counter()
            for _ in range(timed_iters):
                out = smode_kv_rot_k5v4_attention(
                    q_mx,
                    kp,
                    ks,
                    kz,
                    vp,
                    vs,
                    vz,
                    prof,
                    num_q_heads=num_q_heads,
                    num_kv_heads=num_kv_heads,
                    quant_len=quant_len,
                    k_tail=k_tail,
                    v_tail=v_tail,
                    group_size=prof.kv_group_size,
                    softmax_scale=scale,
                    causal=True,
                    num_splits=num_splits,
                )
                mx.async_eval(out)
            mx.synchronize()
            dt = time.perf_counter() - t0
            k_words = (head_dim * 5) // 32
            v_words = (head_dim * 4) // 32
            ng = head_dim // prof.kv_group_size
            kv_bytes = (
                num_kv_heads * quant_len * (k_words * 4 + v_words * 4 + ng * 8)
                + num_kv_heads * actual_tail * head_dim * 4
            )

        step_us = (dt / max(1, timed_iters)) * 1e6
        gb_s = (kv_bytes / 1e9) / max(1e-9, step_us * 1e-6)
        peak_bytes = (
            int(mx.get_peak_memory())
            if hasattr(mx, "get_peak_memory")
            else kv_bytes
        )
        out_np = np.asarray(out, dtype=np.float32)  # [Hq, 1, D]
        logits_np = out_np[:, 0, :] @ proj
        return ArmOutcome(
            tok_per_s=1e6 / max(1e-3, step_us),
            ttft_ms=ttft_ms,
            step_us=step_us,
            peak_memory_bytes=max(peak_bytes, kv_bytes),
            kv_or_state_bytes=kv_bytes,
            effective_gb_s=gb_s,
            outputs=out_np,
            logits=logits_np,
            extra={"backend": f"mtplx_smode_kv_{prof.kv_mode}", "quant_len": quant_len, "tail_len": actual_tail},
        )

    return run_sequential_compare(
        workload_name=f"kv_{smode_prof.kv_mode}_{kv_len // 1024}k_H{num_q_heads}x{num_kv_heads}_D{head_dim}",
        context_tokens=kv_len,
        lossless_profile=lossless_prof,
        smode_profile=smode_prof,
        run_lossless_arm=_lossless_arm,
        run_smode_arm=_smode_arm,
        provisional=provisional,
    )


def run_paired_qsa_compare(
    *,
    num_pooled_blocks: int = 32768,
    num_heads: int = 4,
    head_dim: int = 128,
    q_rows: int = 1,
    topk: int = 512,
    model_type: str = "qwen4_exp",
    warmup_iters: int = 3,
    timed_iters: int = 10,
    seed: int = 2027,
    provisional: bool = True,
) -> CompareSModeReceipt:
    """Sequential paired GPU microbenchmark: FP32 QSA indexer vs INT8 Rotated QSA mirror."""
    import mlx.core as mx
    from mtplx.smode.qsa_index_rot8 import QsaRot8Mirror, qsa_fp32_reference_scores

    lossless_prof = build_smode_profile(
        ComputeMode.LOSSLESS, model_type=model_type, has_qsa=True, indexer_n_heads=num_heads
    )
    smode_prof = build_smode_profile(
        ComputeMode.SMODE_STANDARD, model_type=model_type, has_qsa=True, indexer_n_heads=num_heads
    )

    rng = np.random.default_rng(seed)
    q_np = (rng.standard_normal((q_rows, num_heads, head_dim)) * 0.5).astype(np.float32)
    k_np = (rng.standard_normal((num_pooled_blocks, head_dim)) * 0.5).astype(np.float32)
    k_eff = min(int(topk), num_pooled_blocks)

    def _lossless_arm(_prof: SModeProfile) -> ArmOutcome:
        q_mx = mx.array(q_np)
        k_mx = mx.array(k_np)
        mx.eval(q_mx, k_mx)

        t_ttft0 = time.perf_counter()
        scores = qsa_fp32_reference_scores(q_mx, k_mx, apply_tie_break=True)
        mx.eval(scores)
        ttft_ms = (time.perf_counter() - t_ttft0) * 1e3

        for _ in range(warmup_iters):
            scores = qsa_fp32_reference_scores(q_mx, k_mx, apply_tie_break=True)
            mx.eval(scores)

        mx.synchronize()
        t0 = time.perf_counter()
        for _ in range(timed_iters):
            scores = qsa_fp32_reference_scores(q_mx, k_mx, apply_tie_break=True)
            mx.async_eval(scores)
        mx.synchronize()
        dt = time.perf_counter() - t0
        step_us = (dt / max(1, timed_iters)) * 1e6

        mirror_bytes = num_pooled_blocks * head_dim * 4
        gb_s = (mirror_bytes / 1e9) / max(1e-9, step_us * 1e-6)
        peak_bytes = (
            int(mx.get_peak_memory())
            if hasattr(mx, "get_peak_memory")
            else mirror_bytes
        )
        sc_np = np.asarray(scores, dtype=np.float32)
        top_idx = np.stack(
            [np.argpartition(-sc_np[r], k_eff - 1)[:k_eff] for r in range(q_rows)],
            axis=0,
        )
        return ArmOutcome(
            tok_per_s=1e6 / max(1e-3, step_us),
            ttft_ms=ttft_ms,
            step_us=step_us,
            peak_memory_bytes=max(peak_bytes, mirror_bytes),
            kv_or_state_bytes=mirror_bytes,
            effective_gb_s=gb_s,
            outputs=sc_np,
            logits=sc_np,
            topk_indices=top_idx,
            extra={"backend": "mlx_fp32_qsa_index"},
        )

    def _smode_arm(prof: SModeProfile) -> ArmOutcome:
        q_mx = mx.array(q_np)
        k_mx = mx.array(k_np)
        mx.eval(q_mx, k_mx)

        t_ttft0 = time.perf_counter()
        mirror = QsaRot8Mirror(prof, head_dim=head_dim)
        mirror.append(k_mx)
        mx.eval(mirror.k_rot_i8, mirror.k_scales_f16)
        del k_mx
        scores = mirror.score(q_mx, apply_tie_break=True)
        mx.eval(scores)
        ttft_ms = (time.perf_counter() - t_ttft0) * 1e3

        for _ in range(warmup_iters):
            scores = mirror.score(q_mx, apply_tie_break=True)
            mx.eval(scores)

        mx.synchronize()
        t0 = time.perf_counter()
        for _ in range(timed_iters):
            scores = mirror.score(q_mx, apply_tie_break=True)
            mx.async_eval(scores)
        mx.synchronize()
        dt = time.perf_counter() - t0
        step_us = (dt / max(1, timed_iters)) * 1e6

        mirror_bytes = mirror.memory_bytes
        gb_s = (mirror_bytes / 1e9) / max(1e-9, step_us * 1e-6)
        peak_bytes = (
            int(mx.get_peak_memory())
            if hasattr(mx, "get_peak_memory")
            else mirror_bytes
        )
        sc_np = np.asarray(scores, dtype=np.float32)
        top_idx = np.stack(
            [np.argpartition(-sc_np[r], k_eff - 1)[:k_eff] for r in range(q_rows)],
            axis=0,
        )
        return ArmOutcome(
            tok_per_s=1e6 / max(1e-3, step_us),
            ttft_ms=ttft_ms,
            step_us=step_us,
            peak_memory_bytes=max(peak_bytes, mirror_bytes),
            kv_or_state_bytes=mirror_bytes,
            effective_gb_s=gb_s,
            outputs=sc_np,
            logits=sc_np,
            topk_indices=top_idx,
            extra={"backend": "mtplx_smode_qsa_rot8"},
        )

    return run_sequential_compare(
        workload_name=f"qsa_rot8_{num_pooled_blocks // 1024}k_H{num_heads}xD{head_dim}",
        context_tokens=num_pooled_blocks,
        lossless_profile=lossless_prof,
        smode_profile=smode_prof,
        run_lossless_arm=_lossless_arm,
        run_smode_arm=_smode_arm,
        provisional=provisional,
    )


def format_compare_receipt_markdown(receipts: list[CompareSModeReceipt]) -> str:
    """Format one or more paired receipts as a Law-6 Markdown comparison table."""
    lines = [
        "| Workload | Status | Lossless (us) | S-Mode (us) | Speedup | Lossless MB | S-Mode MB | Mem Ratio | S-Mode GB/s | KL (nats) | Top-K Overlap | Zero-Leak |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in receipts:
        status = "PROVISIONAL" if r.provisional else "MEASURED"
        lo_mb = r.lossless_arm.kv_or_state_bytes / (1024.0 * 1024.0)
        sm_mb = r.smode_arm.kv_or_state_bytes / (1024.0 * 1024.0)
        ov_str = f"{r.topk_overlap * 100.0:.2f}%" if r.topk_overlap is not None else "n/a"
        zl_str = "PASS" if (r.zero_leak_verified and r.sequential_verified) else "FAIL"
        lines.append(
            f"| {r.workload_name} | {status} | {r.lossless_arm.step_us:.1f} | "
            f"{r.smode_arm.step_us:.1f} | {r.step_speedup:.2f}x | "
            f"{lo_mb:.2f} | {sm_mb:.2f} | {r.memory_reduction_ratio:.2f}x | "
            f"{r.smode_arm.effective_gb_s:.1f} | {r.kl_divergence_mean:.2e} | "
            f"{ov_str} | {zl_str} |"
        )
    return "\n".join(lines)


__all__ = [
    "ArmMeasurement",
    "ArmOutcome",
    "CompareSModeReceipt",
    "ConcurrentArmError",
    "GPU_LOCK_PATH",
    "format_compare_receipt_markdown",
    "run_paired_kv_compare",
    "run_paired_qsa_compare",
    "run_sequential_compare",
]
