"""Load-time exactness self-validation for the turbo kernel lanes.

Why this exists (2026-07-07, turbo-everywhere promotion): turbo became the
default profile for every dense catalog model, which means the MTPLX Metal
kernels now run on Apple GPU families nobody has physically measured (M1, M2,
M3, M3 Ultra). Every turbo lane is plain-SIMD and dtype-templated, so it
*should* be portable — but "should" is not a product guarantee. This module
turns it into one: at model load, each lane that can engage is run once on
tiny synthetic tensors in the model's actual dtype/quant format and compared
against the stock MLX reference. A lane that mismatches is disabled for the
process (serving falls back to the proven stock path for that lane only) and
the verdict is surfaced in ``/health`` as ``kernel_selfcheck``.

The check is a corruption tripwire, not a ULP certifier: thresholds sit ~10x
above the accumulation-order ULP band of each lane and ~10x below the
magnitude a broken kernel produces (wrong indexing, bad intrinsic, garbage
memory). Hot-shape ULP exactness is gated separately by the CI kernel matrix
and the release exactness gates.

The two Ternary Bonsai (Prism) kernels, the fused Hadamard rotation and the
ternary GEMV, are plain SIMD as well and run on every GPU generation. They
are probed whenever a Prism model loads with their switches on, whatever the
profile: the rotation must return the MLX chain's exact bits, the GEMV must
agree with stock ``mx.quantized_matmul`` within float16 rounding.

The four Flash-Next (qwen4_exp) prefill kernels, the hyper-connection read,
the GDN gated norm, the GDN prefill prework and the MoE prefill combine, are
plain SIMD too and on by default on every Mac. They are probed whenever a
Flash-Next model loads with their switches on, whatever the profile, at the
family's geometry and production thread counts: each must return the stock
MLX chain's exact bits.

Env:
- ``MTPLX_KERNEL_SELFCHECK=0`` disables the probe (default: runs whenever a
  turbo kernel env is active, and for every Prism and Flash-Next model).
- ``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`` (handled in ``nax_verify``) forces the
  G17-gated m16 NAX lane off so newer machines can rehearse the exact
  M1-M4 code path.
"""

from __future__ import annotations

import functools
import logging
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

logger = logging.getLogger(__name__)

_STATUS_OK = "ok"
_STATUS_FALLBACK = "fallback"
_STATUS_SKIPPED = "skipped"

_SELFCHECK_LOCK = threading.RLock()

# lane -> status ("ok" | "fallback" | "skipped"); empty until a run happens.
_LANE_STATUS: dict[str, str] = {}
_DISABLED_LANES: set[str] = set()
_LAST_REPORT: dict[str, Any] = {}
_DEFERRED_PENDING_LANES: set[str] = set()
_DEFERRED_VERIFIER: Any = None

# Max |kernel - stock| tolerated per lane family at the fixture scales below
# (x ~ N(0, 0.5), w ~ N(0, 0.02), K = 1024). The qmm lanes' fp32-accumulate /
# lane-strided reduction differs from stock by low single-digit bf16 ULPs
# (~0.006 at these magnitudes); corruption lands at O(1) or NaN.
_QMM_TOLERANCE = 0.1
_SDPA_TOLERANCE = 0.02
_NORM_TOLERANCE = 0.02
# Ternary GEMV vs stock on its fixture (outputs ~N(0, 0.2), all under 1):
# both sum in float32 and round once to float16, so they differ by a float16
# step or two (<= 1e-3); a wrong decode or index is off by the output scale.
_TERNARY_TOLERANCE = 0.02
# Flash-Next prefill probes: the narrowest width the call sites admit (32 rows)
# at the family's geometry (top-10 experts of hidden 2560), so every kernel
# runs with the thread counts production dispatches.
_FLASH_NEXT_ROWS = 32
_FLASH_NEXT_TOP_K = 10
_FLASH_NEXT_HIDDEN = 2560
# Bump when a probe's dtype/geometry contract changes so stale passing entries
# from an older probe (e.g. a BF16 probe cached under a float16 key) cannot
# bypass re-validation.
_SELFCHECK_CACHE_VERSION = 3

_K = 1024  # satisfies every lane's K divisibility contract (%256 for m16)
_N = 1024  # satisfies N%32 (m16/msg) and N%4 (ksplit)


def _env_on(name: str, *, default: bool = False) -> bool:
    raw = str(os.environ.get(name, "")).strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "on", "yes"}


def selfcheck_enabled(*, prism_ternary: bool = False, flash_next: bool = False, packed_verify: bool | None = None) -> bool:
    """Selfcheck runs by default whenever a turbo kernel lane is active.

    ``prism_ternary``: the model is a Prism (Ternary Bonsai) load, whose two
    kernels run under every profile, so it is checked under every profile.
    ``flash_next``: the model is a Flash-Next (qwen4_exp) load, likewise for
    its four prefill kernels.
    """
    raw = str(os.environ.get("MTPLX_KERNEL_SELFCHECK", "")).strip().lower()
    if raw in {"0", "false", "off", "no"}:
        return False
    if raw in {"1", "true", "on", "yes"}:
        return True
    return (
        prism_ternary
        or flash_next
        or _env_on("MTPLX_NAX_VERIFY")
        or (_env_on("MTPLX_GQA_PACKED_SDPA") if packed_verify is None else packed_verify)
        or _env_on("MTPLX_QWEN_ROW_OWNED_ROUTER")
        or _env_on("MTPLX_QWEN_COMBINE_TAIL")
        or _env_on("MTPLX_FUSE_GDN_POST_CONV")
        or _env_on("MTPLX_A3B_WHOLE_MOE_FUSION")
    )


def selfcheck_mode() -> str:
    """Return ``"deferred"`` when bit-parity probes run off the load path, else ``"sync"``."""
    raw = str(os.environ.get("MTPLX_KERNEL_SELFCHECK_MODE", "")).strip().lower()
    if raw in {"deferred", "async", "background", "post_ready"}:
        return "deferred"
    return "sync"


def _resolve_verdict_table_path() -> Path:
    from .engine.selfcheck_cache import CACHE_PATH_ENV_VAR
    from .engine.verdict_table import (
        VERDICT_TABLE_PATH_ENV_VAR,
        default_verdict_table_path,
    )

    explicit = str(os.environ.get(VERDICT_TABLE_PATH_ENV_VAR) or "").strip()
    if explicit:
        return Path(explicit).expanduser()
    # Keep test/user isolation when MTPLX_KERNEL_SELFCHECK_CACHE_PATH is redirected.
    legacy_override = str(os.environ.get(CACHE_PATH_ENV_VAR) or "").strip()
    if legacy_override:
        return Path(legacy_override).expanduser().with_name("kernel_verdicts.json")
    return default_verdict_table_path()


def _disable_lane_from_deferred(lane: str, dmax_val: float, err: Exception | None) -> None:
    with _SELFCHECK_LOCK:
        _DEFERRED_PENDING_LANES.discard(lane)
        _LANE_STATUS[lane] = _STATUS_FALLBACK
        _DISABLED_LANES.add(lane)
        if _LAST_REPORT:
            lanes_map = _LAST_REPORT.get("lanes")
            if isinstance(lanes_map, dict):
                lanes_map[lane] = _STATUS_FALLBACK
            dmax_map = _LAST_REPORT.get("dmax")
            if isinstance(dmax_map, dict):
                dmax_map[lane] = float(dmax_val)
    logger.warning(
        "[mtplx] deferred kernel parity check failed for %s (dmax=%s, err=%s) — "
        "disabling lane and falling back to stock",
        lane,
        dmax_val,
        err,
    )


def _complete_lane_from_deferred(lane: str, dmax_val: float) -> None:
    with _SELFCHECK_LOCK:
        _DEFERRED_PENDING_LANES.discard(lane)
        if lane not in _DISABLED_LANES:
            _LANE_STATUS[lane] = _STATUS_OK
            if _LAST_REPORT:
                dmax_map = _LAST_REPORT.get("dmax")
                if isinstance(dmax_map, dict):
                    dmax_map[lane] = float(dmax_val)


def drain_deferred_selfchecks(timeout_s: float = 5.0) -> bool:
    """Wait for any off-load-path parity checks to complete."""
    with _SELFCHECK_LOCK:
        verifier = _DEFERRED_VERIFIER
    if verifier is None:
        return True
    return bool(verifier.wait_all(timeout_s=timeout_s))


def lane_disabled(lane: str) -> bool:
    with _SELFCHECK_LOCK:
        return lane in _DISABLED_LANES


def report_for_health() -> dict[str, Any]:
    """JSON-primitive-only payload for the ``/health`` endpoint."""
    with _SELFCHECK_LOCK:
        payload: dict[str, Any] = {
            "ran": bool(_LAST_REPORT),
        }
        if _LAST_REPORT:
            from .engine.verdict_table import pipelines_created_while_serving

            payload["elapsed_ms"] = float(_LAST_REPORT.get("elapsed_ms", 0.0))
            payload["dtype"] = str(_LAST_REPORT.get("dtype", ""))
            payload["bits"] = int(_LAST_REPORT.get("bits", 0) or 0)
            cache_hits = _LAST_REPORT.get("cache_hits")
            if isinstance(cache_hits, list):
                payload["cache_hits"] = len(cache_hits)
            verdict_hits = _LAST_REPORT.get("verdict_table_hits")
            if isinstance(verdict_hits, list):
                payload["verdict_table_hits"] = len(verdict_hits)
            payload["timing_races_run"] = int(
                _LAST_REPORT.get("timing_races_run", 0) or 0
            )
            payload["deferred_pending"] = len(_DEFERRED_PENDING_LANES)
            payload["pipelines_created_while_serving"] = int(
                pipelines_created_while_serving()
            )
        for lane, status in sorted(_LANE_STATUS.items()):
            payload[lane] = status
        return payload


def _reset_for_tests() -> None:
    global _DEFERRED_VERIFIER
    with _SELFCHECK_LOCK:
        verifier = _DEFERRED_VERIFIER
        _DEFERRED_VERIFIER = None
    if verifier is not None:
        try:
            verifier.shutdown(wait=True)
        except Exception:
            pass
    with _SELFCHECK_LOCK:
        _LANE_STATUS.clear()
        _DISABLED_LANES.clear()
        _LAST_REPORT.clear()
        _DEFERRED_PENDING_LANES.clear()


def _quantized_fixture(mx, K: int, N: int, bits: int, group_size: int, dtype):
    mx.random.seed(7)
    w = (mx.random.normal((N, K), dtype=mx.float32) * 0.02).astype(dtype)
    w_q, scales, biases = mx.quantize(w, group_size=group_size, bits=bits)
    mx.eval(w_q, scales, biases)
    return w_q, scales, biases


def _qmm_reference(mx, x, w_q, scales, biases, *, bits: int, group_size: int):
    return mx.quantized_matmul(
        x,
        w_q,
        scales=scales,
        biases=biases,
        transpose=True,
        group_size=group_size,
        bits=bits,
    )


def _max_abs_diff(mx, candidate, reference) -> float:
    diff = mx.abs(candidate.astype(mx.float32) - reference.astype(mx.float32))
    value = float(diff.max())
    if value != value:  # NaN
        return float("inf")
    return value


def _check_qmm_lane(mx, fn, m: int, bits: int, group_size: int, dtype) -> float:
    w_q, scales, biases = _quantized_fixture(mx, _K, _N, bits, group_size, dtype)
    x = (mx.random.normal((m, _K), dtype=mx.float32) * 0.5).astype(dtype)
    y = fn(x, w_q, scales, biases)
    ref = _qmm_reference(mx, x, w_q, scales, biases, bits=bits, group_size=group_size)
    if tuple(y.shape) != tuple(ref.shape):
        return float("inf")
    return _max_abs_diff(mx, y, ref)


def _check_qwen_row_owned_router(mx, dtype) -> float:
    """Require bitwise stock routing for every installed M1-M16 row count."""

    if dtype not in (mx.bfloat16, mx.float16):
        return float("inf")
    from .qwen_row_owned_router import qwen_row_owned_route

    fixture = mx.arange(16 * 256, dtype=mx.float32).reshape(16, 256)
    logits = (
        mx.sin(fixture * 0.017) * 0.5
        + mx.cos(fixture * 0.031) * 0.125
    ).astype(dtype)
    probabilities = mx.softmax(logits, axis=-1, precise=True)
    for rows in range(1, 17):
        current = probabilities[:rows]
        stock_ids = mx.argpartition(current, kth=-8, axis=-1)[..., -8:]
        stock_scores = mx.take_along_axis(current, stock_ids, axis=-1)
        stock_scores = stock_scores / stock_scores.sum(axis=-1, keepdims=True)
        candidate_ids, candidate_scores = qwen_row_owned_route(current)
        mx.eval(stock_ids, stock_scores, candidate_ids, candidate_scores)
        if not bool(mx.array_equal(candidate_ids, stock_ids).item()):
            return float("inf")
        if not bool(mx.array_equal(candidate_scores, stock_scores).item()):
            return float("inf")
    return 0.0


def _check_qwen_combine_tail_m1_m2(mx, dtype) -> float:
    """Require bitwise stock arithmetic for every installed combine shape."""

    if dtype not in (mx.bfloat16, mx.float16):
        return float("inf")
    from .qwen_row_owned_router import (
        qwen_combine_tail_m1,
        qwen_combine_tail_m16,
        qwen_combine_tail_m2,
        qwen_combine_tail_m8,
    )

    for rows, entrypoint in (
        (1, qwen_combine_tail_m1),
        (2, qwen_combine_tail_m2),
        (8, qwen_combine_tail_m8),
        (16, qwen_combine_tail_m16),
    ):
        routed_fixture = mx.arange(
            rows * 8 * 2048, dtype=mx.float32
        ).reshape(1, rows, 8, 2048)
        routed = (
            mx.sin(routed_fixture * 0.013) * 0.5
            + mx.cos(routed_fixture * 0.007) * 0.125
        ).astype(dtype)
        score_fixture = mx.arange(rows * 8, dtype=mx.float32).reshape(
            1, rows, 8
        )
        scores = mx.softmax(
            mx.sin(score_fixture * 0.11)
            + mx.cos(score_fixture * 0.07) * 0.25,
            axis=-1,
        ).astype(dtype)
        stock = (routed * scores[..., None]).sum(axis=-2)
        candidate = (
            entrypoint(routed, scores)
            if dtype == mx.bfloat16
            else entrypoint(routed, scores, stream_dtype=dtype)
        )
        mx.eval(stock, candidate)
        if tuple(candidate.shape) != (1, rows, 2048):
            return float("inf")
        if not bool(mx.array_equal(candidate, stock).item()):
            return float("inf")
    return 0.0


def _check_gqa_packed(mx, dtype, kernel=None, *, d=128, q_len=4, heads=None) -> float:
    from .kernels.sdpa_gqa_packed import sdpa_gqa_packed_tail

    hq, hk = heads or ((24, 4) if d == 256 else (8, 2))
    capacity, offset = 512, 200
    scale = d**-0.5
    seeds = mx.random.split(mx.random.key(11), 3)
    queries = (mx.random.normal((1, hq, q_len, d), key=seeds[0]) * 0.5).astype(dtype)
    keys = (mx.random.normal((1, hk, capacity, d), key=seeds[1]) * 0.5).astype(dtype)
    values = (mx.random.normal((1, hk, capacity, d), key=seeds[2]) * 0.5).astype(dtype)
    out = (kernel or sdpa_gqa_packed_tail)(
        queries=queries,
        keys=keys,
        values=values,
        offset=offset,
        scale=scale,
    )
    if out is None:
        return float("inf")
    # Tail-causal reference: query row j attends to rows n <= offset - q_len + j.
    rows = mx.arange(q_len).reshape(q_len, 1)
    cols = mx.arange(offset).reshape(1, offset)
    mask = cols <= (offset - q_len + rows)
    ref = mx.fast.scaled_dot_product_attention(
        queries,
        keys[:, :, :offset, :],
        values[:, :, :offset, :],
        scale=scale,
        mask=mask,
    )
    return _max_abs_diff(mx, out, ref)


def _check_fused_add_rmsnorm(mx, dtype) -> float:
    from .gdn_capture import _fused_post_norm_tg_override
    from .kernels.fused_norm import fused_add_rmsnorm

    # Probe the production configuration (same threadgroup resolution as the
    # gdn_capture call site) at real model widths. The pre-#319 probe used
    # axis=512 with a hardcoded threadgroup_size=512 — the one width where a
    # forced 512-lane loop matches the reference partition, so it validated a
    # configuration production never hit and stayed green while axes 3072/5120
    # flipped fp16 ULPs from 64 rows up. This lane claims bitwise identity, so
    # its tolerance at the _record call site is 0.0 — never widen it back.
    mx.random.seed(13)
    tg = _fused_post_norm_tg_override()
    worst = 0.0
    for axis in (512, 3072, 5120):
        weight = (mx.random.normal((axis,), dtype=mx.float32) * 0.1 + 1.0).astype(dtype)
        for rows in (1, 4, 128):
            x = (mx.random.normal((rows, axis), dtype=mx.float32) * 0.5).astype(dtype)
            residual = (mx.random.normal((rows, axis), dtype=mx.float32) * 0.5).astype(dtype)
            eps = 1e-6
            h, normed = fused_add_rmsnorm(x, residual, weight, eps, threadgroup_size=tg)
            ref_h = x + residual
            ref_normed = mx.fast.rms_norm(ref_h, weight, eps).astype(dtype)
            worst = max(
                worst,
                _max_abs_diff(mx, h, ref_h),
                _max_abs_diff(mx, normed, ref_normed),
            )
    return worst


def _check_fused_gdn_norm_gate(mx, dtype) -> float:
    from .kernels.fused_norm import fused_gdn_norm_gate

    mx.random.seed(17)
    rows, axis = 4, 128
    x = (mx.random.normal((rows, axis), dtype=mx.float32) * 0.5).astype(dtype)
    gate = (mx.random.normal((rows, axis), dtype=mx.float32) * 0.5).astype(dtype)
    weight = (mx.random.normal((axis,), dtype=mx.float32) * 0.1 + 1.0).astype(dtype)
    eps = 1e-6
    y = fused_gdn_norm_gate(x, gate, weight, eps)
    normed = mx.fast.rms_norm(x, weight, eps)
    gate_f = gate.astype(mx.float32)
    ref = (gate_f * mx.sigmoid(gate_f) * normed.astype(mx.float32)).astype(dtype)
    return _max_abs_diff(mx, y, ref)


def _check_gdn_postconv_inline_g(mx, dtype) -> float:
    """Compare the exact A3B M1/M2 stock captures with their fixed routes."""
    if dtype not in (mx.bfloat16, mx.float16):
        return float("inf")

    from .gdn_capture import (
        _a3b_compiled_target_gdn_postconv_m1_tgy4,
        _a3b_compiled_target_gdn_postconv_m2_tgy4,
        _stock_gated_delta_capture,
    )

    conv_values = mx.arange(2 * 8192, dtype=mx.float32).reshape(1, 2, 8192)
    conv_out = (mx.sin(conv_values * 0.013) * 0.5).astype(dtype)
    gate_values = mx.arange(64, dtype=mx.float32).reshape(1, 2, 32)
    a = (mx.sin(gate_values * 0.11) * 0.5).astype(dtype)
    b = (mx.cos(gate_values * 0.07) * 0.5).astype(dtype)
    state_values = mx.arange(32 * 128 * 128, dtype=mx.float32).reshape(
        1, 32, 128, 128
    )
    state = mx.sin(state_values * 0.001) * 0.1
    gdn = SimpleNamespace(
        A_log=mx.linspace(0.0, 2.0, 32).astype(dtype),
        dt_bias=mx.linspace(-5.0, -3.0, 32).astype(dtype),
        conv_dim=8192,
        key_dim=2048,
        num_k_heads=16,
        num_v_heads=32,
        head_k_dim=128,
        head_v_dim=128,
        training=False,
    )
    inv_scale = 128**-0.5
    routes = (
        (1, _a3b_compiled_target_gdn_postconv_m1_tgy4),
        (2, _a3b_compiled_target_gdn_postconv_m2_tgy4),
    )
    route_kwargs: dict[str, Any] = {
        "A_log": gdn.A_log,
        "dt_bias": gdn.dt_bias,
    }
    if dtype != mx.bfloat16:
        route_kwargs["input_dtype"] = dtype
    differences = []
    for logical_m, route in routes:
        route_conv = conv_out[:, :logical_m]
        route_a = a[:, :logical_m]
        route_b = b[:, :logical_m]
        q, k, v = [
            tensor.reshape(1, logical_m, heads, 128)
            for tensor, heads in zip(
                mx.split(route_conv, [2048, 4096], axis=-1),
                [16, 16, 32],
            )
        ]
        q = (inv_scale**2) * mx.fast.rms_norm(q, None, 1e-6)
        k = inv_scale * mx.fast.rms_norm(k, None, 1e-6)
        ref_out, ref_states = _stock_gated_delta_capture(
            q,
            k,
            v,
            route_a,
            route_b,
            state,
            None,
            gdn,
        )
        out, states = route(
            route_conv,
            route_a,
            route_b,
            state,
            **route_kwargs,
        )
        mx.eval(ref_out, ref_states, out, states)
        if tuple(out.shape) != tuple(ref_out.shape) or tuple(states.shape) != tuple(
            ref_states.shape
        ):
            return float("inf")
        differences.extend(
            (
                _max_abs_diff(mx, out, ref_out),
                _max_abs_diff(mx, states, ref_states),
            )
        )
    return max(differences)


def _check_gdn_postconv_headquarter(mx, dtype) -> float:
    """Compare the exact A3B M1/M2 stock captures with the C1 headquarter routes."""
    if dtype not in (mx.bfloat16, mx.float16):
        return float("inf")

    from .gdn_capture import (
        _a3b_compiled_target_gdn_postconv_m1_headquarter,
        _a3b_compiled_target_gdn_postconv_m2_headquarter,
        _stock_gated_delta_capture,
    )

    conv_values = mx.arange(2 * 8192, dtype=mx.float32).reshape(1, 2, 8192)
    conv_out = (mx.sin(conv_values * 0.013) * 0.5).astype(dtype)
    gate_values = mx.arange(64, dtype=mx.float32).reshape(1, 2, 32)
    a = (mx.sin(gate_values * 0.11) * 0.5).astype(dtype)
    b = (mx.cos(gate_values * 0.07) * 0.5).astype(dtype)
    state_values = mx.arange(32 * 128 * 128, dtype=mx.float32).reshape(
        1, 32, 128, 128
    )
    state = mx.sin(state_values * 0.001) * 0.1
    gdn = SimpleNamespace(
        A_log=mx.linspace(0.0, 2.0, 32).astype(dtype),
        dt_bias=mx.linspace(-5.0, -3.0, 32).astype(dtype),
        conv_dim=8192,
        key_dim=2048,
        num_k_heads=16,
        num_v_heads=32,
        head_k_dim=128,
        head_v_dim=128,
        training=False,
    )
    inv_scale = 128**-0.5
    routes = (
        (1, _a3b_compiled_target_gdn_postconv_m1_headquarter),
        (2, _a3b_compiled_target_gdn_postconv_m2_headquarter),
    )
    route_kwargs: dict[str, Any] = {
        "A_log": gdn.A_log,
        "dt_bias": gdn.dt_bias,
    }
    if dtype != mx.bfloat16:
        route_kwargs["input_dtype"] = dtype
    differences = []
    for logical_m, route in routes:
        route_conv = conv_out[:, :logical_m]
        route_a = a[:, :logical_m]
        route_b = b[:, :logical_m]
        q, k, v = [
            tensor.reshape(1, logical_m, heads, 128)
            for tensor, heads in zip(
                mx.split(route_conv, [2048, 4096], axis=-1),
                [16, 16, 32],
            )
        ]
        q = (inv_scale**2) * mx.fast.rms_norm(q, None, 1e-6)
        k = inv_scale * mx.fast.rms_norm(k, None, 1e-6)
        ref_out, ref_states = _stock_gated_delta_capture(
            q,
            k,
            v,
            route_a,
            route_b,
            state,
            None,
            gdn,
        )
        out, states = route(
            route_conv,
            route_a,
            route_b,
            state,
            **route_kwargs,
        )
        mx.eval(ref_out, ref_states, out, states)
        if tuple(out.shape) != tuple(ref_out.shape) or tuple(states.shape) != tuple(
            ref_states.shape
        ):
            return float("inf")
        differences.extend(
            (
                _max_abs_diff(mx, out, ref_out),
                _max_abs_diff(mx, states, ref_states),
            )
        )
    return max(differences)


def _check_prism_fused_rotation(mx) -> float:
    """Bitwise: the fused rotation must return the MLX chain's exact bits.

    Forward and inverse, three rows of two blocks, with the heavy tails and
    tiny values a residual stream carries. Any differing bit fails the lane,
    and so does a build failure (it raises from the eval).
    """
    from .kernels import hadamard_rotate as hr
    from .models.prism_hadamard_qwen35 import mlx_chain_rotate

    mx.random.seed(19)
    shape = (3, 2 * hr.BLOCK)
    x = mx.random.normal(shape) * 2.0
    x = x + (mx.random.uniform(shape=shape) < 0.01) * mx.random.normal(shape) * 300.0
    x = (x + (mx.random.uniform(shape=shape) < 0.05) * 1e-4).astype(mx.float16)
    signs = mx.where(
        mx.random.uniform(shape=(shape[-1],)) < 0.5, -1.0, 1.0
    ).astype(mx.float32)
    worst = 0.0
    for inverse in (False, True):
        got = hr._launch(x, signs, inverse)
        want = mlx_chain_rotate(x, signs, hr.BLOCK, inverse=inverse)
        mx.eval(got, want)
        if tuple(got.shape) != tuple(want.shape) or got.dtype != want.dtype:
            return float("inf")
        if not bool(mx.array_equal(got.view(mx.uint16), want.view(mx.uint16)).item()):
            # Differing bits at zero distance (signed zeros) still fail.
            worst = max(worst, _max_abs_diff(mx, got, want) or float("inf"))
    return worst


def _ternary_fixture(mx, n: int, k: int):
    """A ternary 2-bit/g128 matrix in Prism's layout (biases == -scales)."""
    mx.random.seed(23)
    codes = mx.random.randint(0, 3, (n, k)).astype(mx.uint32)
    shifts = (mx.arange(16, dtype=mx.uint32) * 2)[None, None, :]
    words = (codes.reshape(n, k // 16, 16) << shifts).sum(axis=-1).astype(mx.uint32)
    scales = (0.004 + 0.02 * mx.random.uniform(shape=(n, k // 128))).astype(mx.float16)
    return words, scales, -scales


def _check_bonsai_ternary_qmv(mx) -> float:
    """The ternary GEMV against stock mx.quantized_matmul on a ternary matrix.

    Rows 1 to 4 (decode and verify) in both production geometries (the
    projections' eight simdgroups and the vocabulary head's four), with
    K = 1024 so every lane loops twice. Returns the worst difference relative
    to the output scale; a build failure or a threadgroup MLX refuses on this
    GPU raises from the eval.
    """
    from .kernels import ternary_qmv as tq

    n, k = 2048, 1024
    w, scales, biases = _ternary_fixture(mx, n, k)
    worst = 0.0
    for rows in range(1, tq.MAX_ROWS + 1):
        x = (mx.random.normal((rows, k)) * 0.5).astype(mx.float16)
        ref = mx.quantized_matmul(
            x,
            w,
            scales=scales,
            biases=biases,
            transpose=True,
            group_size=tq.GROUP_SIZE,
            bits=tq.BITS,
        )
        for r, sg in (
            (tq.ROWS_PER_SIMDGROUP, tq.SIMDGROUPS),
            (tq.ROWS_PER_SIMDGROUP, tq.HEAD_SIMDGROUPS),
        ):
            got = tq._launch(x, w, scales, rows, r, sg)
            if tuple(got.shape) != tuple(ref.shape):
                return float("inf")
            scale = max(1.0, float(mx.abs(ref.astype(mx.float32)).max()))
            worst = max(worst, _max_abs_diff(mx, got, ref) / scale)
    return worst


def _bitwise_worst(mx, got, want) -> float:
    """0.0 when the bf16 ``got`` carries ``want``'s exact bits, else how far apart.

    A shape or dtype mismatch is infinite, and so is a bit difference at zero
    distance (a signed zero or a NaN).
    """
    mx.eval(got, want)
    if tuple(got.shape) != tuple(want.shape) or got.dtype != want.dtype:
        return float("inf")
    if bool(mx.array_equal(got.view(mx.uint16), want.view(mx.uint16)).item()):
        return 0.0
    return _max_abs_diff(mx, got, want) or float("inf")


def _check_qwen4_hc_prefill_read(mx, dtype=None) -> float:
    """Bitwise: the hyper-connection read's grouped norm and sigmoid mix.

    Both kernels at the family geometry (4 streams of 2560, 32 rows) against
    ``mx.fast.rms_norm`` times the weight and the mean of ``sigmoid(up)``
    times the norm, probed in the model's actual compute dtype (``bfloat16``
    or ``float16``). The projections between them are stock layers either way.
    A build failure or a thread count this GPU refuses raises from the eval.
    """
    from .kernels import hc_prefill as hc

    probe_dtype = mx.bfloat16 if dtype is None else dtype
    if probe_dtype not in (mx.bfloat16, mx.float16):
        return float("inf")
    mx.random.seed(29)
    rows, streams, hidden = _FLASH_NEXT_ROWS, hc._HC, hc._HIDDEN
    grouped = (1, rows, streams, hidden)
    x = (mx.random.normal((1, rows, streams * hidden)) * 3.0).astype(probe_dtype)
    weight = (1.0 + 0.1 * mx.random.normal((streams * hidden,))).astype(probe_dtype)
    up = (mx.random.normal(x.shape) * 12.0).astype(probe_dtype)
    want_norm = mx.fast.rms_norm(x.reshape(grouped), None, 1e-6).reshape(x.shape) * weight
    want_mix = mx.mean(mx.sigmoid(up).reshape(grouped) * want_norm.reshape(grouped), axis=-2)
    return max(
        _bitwise_worst(mx, hc._normalize(x, weight, 1e-6), want_norm),
        _bitwise_worst(mx, hc._mix(up, want_norm), want_mix),
    )


def _check_qwen4_gdn_gated_norm(mx, dtype=None) -> float:
    """Bitwise: the GDN norm's sigmoid output gate, for stream-dtype and float32 norms.

    A prefill chunk's ``[1, 32, 48, 128]`` heads in 256-thread groups, the
    gate sliced from a wider projection as in the model, against
    ``(sigmoid(gate.astype(f32)) * x.astype(f32)).astype(dtype)``, probed in
    the model's actual compute dtype (``bfloat16`` or ``float16``).
    """
    from .kernels import gdn_gated_norm as gn

    probe_dtype = mx.bfloat16 if dtype is None else dtype
    if probe_dtype not in (mx.bfloat16, mx.float16):
        return float("inf")
    mx.random.seed(31)
    rows = _FLASH_NEXT_ROWS
    heads = (1, rows, 48, 128)
    out = (mx.random.normal(heads) * 2.0).astype(probe_dtype)
    projection = (mx.random.normal((1, rows, 16480)) * 3.0).astype(probe_dtype)
    gate = projection[..., 10240:16384].reshape(heads)
    worst = 0.0
    for weight_dtype in (probe_dtype, mx.float32):
        weight = (1.0 + 0.1 * mx.random.normal((128,))).astype(weight_dtype)
        x = mx.fast.rms_norm(out, weight, 1e-6)
        want = (mx.sigmoid(gate.astype(mx.float32)) * x.astype(mx.float32)).astype(
            probe_dtype
        )
        worst = max(worst, _bitwise_worst(mx, gn.sigmoid_gate(x, gate), want))
    return worst


def _check_qwen4_gdn_prefill_prework(mx, dtype=None) -> float:
    """Bitwise: conv + silu + q/k l2norm against the model's staged chain.

    32 rows of the family's q|k|v stream (10240 channels, a strided view of
    the wider projection as the model passes it) after a live conv state, one
    32-thread simdgroup per row and head as in production, probed in the
    model's actual compute dtype (``bfloat16`` or ``float16``); q, k and v
    must all carry the chain's exact bits.
    """
    import mlx.nn as nn

    from .kernels import gdn_prefill_prework as pw

    probe_dtype = mx.bfloat16 if dtype is None else dtype
    if probe_dtype not in (mx.bfloat16, mx.float16):
        return float("inf")
    mx.random.seed(37)
    rows, dim, key, head, taps = (
        _FLASH_NEXT_ROWS,
        pw._CONV_DIM,
        pw._KEY_DIM,
        pw._HEAD,
        pw._KERNEL,
    )
    qkv = mx.random.normal((1, rows, 16480)).astype(probe_dtype)[..., :dim]
    conv_state = mx.random.normal((1, taps - 1, dim)).astype(probe_dtype)
    conv_w = (mx.random.normal((dim, taps, 1)) * 0.5).astype(probe_dtype)
    inv_scale = head**-0.5
    got = pw.gdn_prefill_prework(qkv, conv_state, conv_w, inv_scale)

    conv_out = nn.silu(
        mx.conv1d(mx.concatenate([conv_state, qkv], axis=1), conv_w, groups=dim)
    )
    q, k, v = (
        t.reshape(1, rows, -1, head) for t in mx.split(conv_out, [key, 2 * key], -1)
    )

    def l2norm(t):
        tf = t.astype(mx.float32)
        return (tf * mx.rsqrt((tf * tf).sum(-1, keepdims=True) + 1e-6)).astype(t.dtype)

    want = (inv_scale * l2norm(q), l2norm(k), v)
    return max(_bitwise_worst(mx, g, w) for g, w in zip(got, want))


def _check_qwen4_moe_prefill_combine(mx, dtype=None) -> float:
    """Bitwise: the MoE combine against the stock unsort, weight, sum, + shared tail.

    32 rows of Flash-Next's top-10 of 2560 in the kernel's production
    256-thread groups, the expert outputs in a shuffled order as the sorted
    gather leaves them, probed in the model's actual compute dtype
    (``bfloat16`` or ``float16``).
    """
    from .kernels import qwen4_moe_prefill_combine as mc

    probe_dtype = mx.bfloat16 if dtype is None else dtype
    if probe_dtype not in (mx.bfloat16, mx.float16):
        return float("inf")
    mx.random.seed(41)
    rows, top_k, hidden = _FLASH_NEXT_ROWS, _FLASH_NEXT_TOP_K, _FLASH_NEXT_HIDDEN
    y_sorted = mx.random.normal((rows * top_k, hidden)).astype(probe_dtype)
    inv_order = mx.argsort(mx.random.uniform(shape=(rows * top_k,))).astype(mx.uint32)
    gates = mx.softmax(
        (mx.random.normal((rows, top_k)) * 3.0).astype(probe_dtype), axis=-1, precise=True
    )
    scores = gates / gates.sum(axis=-1, keepdims=True)
    shared = mx.random.normal((rows, hidden)).astype(probe_dtype)
    return _bitwise_worst(
        mx,
        mc._launch(y_sorted, inv_order, scores, shared),
        mc.moe_prefill_combine_reference(y_sorted, inv_order, scores, shared),
    )


def run_kernel_selfcheck(
    dtype,
    bits: int,
    group_size: int,
    *,
    prism_ternary: bool = False,
    flash_next: bool = False,
    matmul_layout: str = "affine",
    moe_dtypes: Any = None,
    attention_geometry=None,
    attention_budget=None,
    attention_dtype=None,
    packed_verify: bool | None = None,
    proofs=None,
    deferred: bool | None = None,
    verdict_table: Any = None,
) -> dict[str, Any]:
    """Probe every turbo lane that can engage for this model configuration.

    ``prism_ternary`` adds the two Ternary Bonsai kernel lanes (a Prism load),
    ``flash_next`` the four Flash-Next prefill kernel lanes (a qwen4_exp load).
    ``matmul_layout`` is the quantized weights' layout: the fast matmul lanes
    read affine weights (scales and biases) only, so for any other layout
    (mxfp8, mxfp4, nvfp4) they stay off without a probe, under one log line
    that names the layout (#677: four "raised" lines read like a kernel bug).
    ``deferred`` (or ``MTPLX_KERNEL_SELFCHECK_MODE=deferred``) resolves
    variants in O(1) from the persistent versioned ``KernelVerdictTable`` /
    shipped pre-qualified table with zero boot-time timing races, and moves
    cold bit-parity probes off the interactive model load path onto
    ``DeferredParityVerifier``.

    Returns ``{"lanes": {lane: status}, "dmax": {lane: float}, ...}`` and
    updates the process-wide disable registry: lanes reported ``fallback``
    stop engaging (their call sites route the stock path) until the process
    restarts. Idempotent — each run rebuilds the registry from scratch.
    """
    global _DEFERRED_VERIFIER
    import mlx.core as mx

    from . import nax_verify

    bits = int(bits)
    group_size = int(group_size)
    started = time.perf_counter()
    dtype_tag = {mx.bfloat16: "bfloat16", mx.float16: "float16"}.get(dtype, str(dtype))

    from .engine.selfcheck_cache import (
        KernelSelfCheckCache,
        callable_is_cacheable,
        compute_kernel_source_sha256,
        detect_gpu_arch_or_chip,
        detect_macos_version,
        detect_mlx_version,
        detect_mtplx_version,
        make_fingerprint,
        selfcheck_cache_enabled,
    )
    from .engine.verdict_table import (
        DeferredParityVerifier,
        EXACTNESS_CLASS_A,
        EXACTNESS_CLASS_B,
        KernelVerdictTable,
        VerdictKey,
        chip_tier_from_gpu_family,
        detect_native_api_version,
        detect_os_build,
        pipelines_created_while_serving,
        prequalified_variant_for,
        verdict_table_enabled,
    )

    use_deferred = (
        bool(deferred) if deferred is not None else (selfcheck_mode() == "deferred")
    )
    cache_on = selfcheck_cache_enabled()
    disk_cache = KernelSelfCheckCache() if cache_on else None
    cached_entries = disk_cache.load_snapshot() if disk_cache is not None else {}

    vtable_on = verdict_table is not None or verdict_table_enabled()
    active_vtable = (
        verdict_table
        if verdict_table is not None
        else (
            KernelVerdictTable(_resolve_verdict_table_path())
            if vtable_on
            else None
        )
    )
    vtable_entries = (
        active_vtable.load_snapshot() if active_vtable is not None else {}
    )

    need_env_meta = cache_on or vtable_on or use_deferred
    mtplx_ver = detect_mtplx_version() if need_env_meta else ""
    mlx_ver = detect_mlx_version() if need_env_meta else ""
    macos_ver = detect_macos_version() if need_env_meta else ""
    os_build = detect_os_build() if need_env_meta else ""
    gpu_arch = detect_gpu_arch_or_chip() if need_env_meta else ""
    native_api_ver = detect_native_api_version() if need_env_meta else 2
    chip_tier = chip_tier_from_gpu_family(
        gpu_arch,
        force_non_nax=not nax_verify.nax_available(),
    )

    pending_cache_passes: list[tuple[Any, float, float, str]] = []
    pending_verdict_passes: list[tuple[VerdictKey, str, float, float, str, str]] = []
    pending_deferred_jobs: list[
        tuple[str, VerdictKey, Any, float, str, str, Any]
    ] = []
    cache_hits: list[str] = []
    verdict_table_hits: list[str] = []
    deferred_lanes: list[str] = []
    chosen_variants: dict[str, str] = {}

    lanes: dict[str, str] = {}
    dmax: dict[str, float] = {}

    def _lane_dtype_sig(
        tolerance: float, env_keys: tuple[str, ...] = (), extra_sig: str = ""
    ) -> str:
        parts = [
            f"v={_SELFCHECK_CACHE_VERSION}",
            f"dtype={dtype_tag}",
            f"bits={bits}",
            f"gs={group_size}",
            f"layout={matmul_layout}",
            f"tol={tolerance!r}",
        ]
        if extra_sig:
            parts.append(extra_sig)
        for key in env_keys:
            parts.append(f"{key}={os.environ.get(key, '')}")
        return ";".join(parts)

    def _record(
        lane: str,
        tolerance: float,
        probe,
        *,
        modules: tuple[str, ...] = (),
        callables: tuple[Any, ...] = (),
        env_keys: tuple[str, ...] = (),
        extra_sig: str = "",
    ) -> None:
        fingerprint = None
        vkey: VerdictKey | None = None
        dtype_sig = _lane_dtype_sig(tolerance, env_keys, extra_sig)
        default_variant, default_exactness = prequalified_variant_for(
            lane, chip_tier=chip_tier
        )
        if tolerance == 0.0:
            default_exactness = EXACTNESS_CLASS_A
        else:
            default_exactness = default_exactness or EXACTNESS_CLASS_B
        chosen_variants[lane] = default_variant

        is_cacheable = bool(
            modules
            and callables
            and all(callable_is_cacheable(fn) for fn in callables)
        )
        can_use_vtable = active_vtable is not None and (
            is_cacheable or verdict_table is not None
        )

        src_sha: str | None = None
        if (cache_on and is_cacheable) or can_use_vtable or use_deferred:
            try:
                src_sha = compute_kernel_source_sha256(
                    module_names=modules,
                    callables=callables,
                    extra_texts=(lane,) if not modules else (),
                )
            except Exception:
                src_sha = None

        if src_sha is not None and (can_use_vtable or use_deferred):
            vkey = VerdictKey(
                gpu_family=gpu_arch,
                os_build=os_build,
                mlx_version=mlx_ver,
                kernel_source_hash=src_sha,
                native_api_version=native_api_ver,
                kernel_id=lane,
                profile_sig=dtype_sig,
            )

        if src_sha is not None and cache_on and disk_cache is not None and is_cacheable:
            try:
                fingerprint = make_fingerprint(
                    check_id=lane,
                    dtype_sig=dtype_sig,
                    kernel_source_sha256=src_sha,
                    mtplx_version=mtplx_ver,
                    mlx_version=mlx_ver,
                    macos_version=macos_ver,
                    gpu_arch_or_chip=gpu_arch,
                )
            except Exception:
                fingerprint = None

        # 1) Fast-path O(1) lookup in the versioned v3 KernelVerdictTable.
        if vkey is not None and active_vtable is not None and can_use_vtable:
            try:
                vhit = active_vtable.lookup(
                    vkey,
                    max_dmax=tolerance,
                    entries=vtable_entries,
                )
            except Exception:
                vhit = None
            if vhit is not None:
                lanes[lane] = _STATUS_OK
                dmax[lane] = vhit.dmax
                chosen_variants[lane] = vhit.chosen_variant
                verdict_table_hits.append(lane)
                cache_hits.append(lane)
                return

        # 2) Fallback O(1) lookup in the legacy KernelSelfCheckCache (and backfill v3 table).
        if fingerprint is not None and disk_cache is not None:
            try:
                hit = disk_cache.lookup(
                    fingerprint,
                    max_dmax=tolerance,
                    entries=cached_entries,
                )
            except Exception:
                hit = None
            if hit is not None:
                lanes[lane] = _STATUS_OK
                dmax[lane] = hit.dmax
                cache_hits.append(lane)
                if vkey is not None and can_use_vtable:
                    pending_verdict_passes.append(
                        (
                            vkey,
                            default_variant,
                            hit.dmax,
                            tolerance,
                            default_exactness,
                            _STATUS_OK,
                        )
                    )
                return

        # 3) Deferred off-load-path parity mode: resolve pre-qualified variant now
        #    with zero boot-time timing races and validate parity off the load path.
        if use_deferred and vkey is not None:
            lanes[lane] = _STATUS_OK
            dmax[lane] = 0.0
            deferred_lanes.append(lane)
            pending_deferred_jobs.append(
                (
                    lane,
                    vkey,
                    probe,
                    tolerance,
                    default_variant,
                    default_exactness,
                    fingerprint,
                )
            )
            return

        try:
            value = float(probe())
        except Exception as exc:  # any kernel-side failure means fallback
            logger.warning(
                "[mtplx] kernel selfcheck: %s raised (%s) — falling back to stock",
                lane,
                exc,
            )
            lanes[lane] = _STATUS_FALLBACK
            dmax[lane] = float("inf")
            return
        dmax[lane] = value
        if value <= tolerance:
            lanes[lane] = _STATUS_OK
            if fingerprint is not None:
                pending_cache_passes.append((fingerprint, value, tolerance, _STATUS_OK))
            if vkey is not None and can_use_vtable:
                pending_verdict_passes.append(
                    (
                        vkey,
                        default_variant,
                        value,
                        tolerance,
                        default_exactness,
                        _STATUS_OK,
                    )
                )
        else:
            logger.warning(
                "[mtplx] kernel selfcheck: %s mismatched (dmax=%.4g) — "
                "falling back to stock",
                lane,
                value,
            )
            lanes[lane] = _STATUS_FALLBACK

    nax_on = _env_on("MTPLX_NAX_VERIFY")
    qmm_lanes = ("qmm_m4", "qmm_m4_wide", "qmm_m6", "qmm_m6_wide", "qmm_m16_nax")
    if nax_on and matmul_layout != "affine":
        logger.warning(
            "[mtplx] kernel selfcheck: the fast matmul kernels do not support "
            "this pack's %s weight layout; matmuls use the stock kernels",
            matmul_layout,
        )
        for lane in qmm_lanes:
            lanes[lane] = _STATUS_FALLBACK
    elif nax_on and bits == 4:
        # 4-bit routes (nax_verify.patched): m4 -> env-selected impl (turbo
        # ships vk_k split-K), m5..6 -> legacy m6 ksplit, m7..16 -> NAX tile.
        _record(
            "qmm_m4",
            _QMM_TOLERANCE,
            lambda: _check_qmm_lane(
                mx,
                lambda x, w, s, b: nax_verify.nax_qmm_m4(x, w, s, b, group_size=group_size),
                4,
                4,
                group_size,
                dtype,
            ),
            modules=(
                "mtplx.kernel_selfcheck",
                "mtplx.nax_verify",
                "mtplx.verify_kernels",
                "mtplx.verify_qmv",
            ),
            callables=(_check_qmm_lane, nax_verify.nax_qmm_m4),
            env_keys=("MTPLX_NAX_M4_IMPL", "MTPLX_VK_M4_NSG", "MTPLX_M5_PADDED_LANE"),
        )
        _record(
            "qmm_m6",
            _QMM_TOLERANCE,
            lambda: _check_qmm_lane(
                mx,
                lambda x, w, s, b: nax_verify.nax_qmm_m6(x, w, s, b, group_size=group_size),
                6,
                4,
                group_size,
                dtype,
            ),
            modules=(
                "mtplx.kernel_selfcheck",
                "mtplx.nax_verify",
                "mtplx.verify_kernels",
                "mtplx.verify_qmv",
            ),
            callables=(_check_qmm_lane, nax_verify.nax_qmm_m6),
            env_keys=("MTPLX_VK_M6_NSG",),
        )
        lanes["qmm_m4_wide"] = _STATUS_SKIPPED  # single m4 impl covers all N at 4-bit
        lanes["qmm_m6_wide"] = _STATUS_SKIPPED
        if nax_verify.m5_rows_lane_enabled():
            # Opt-in exact 5-row lane (MTPLX_M5_ROWS_LANE=1); only probed, and
            # only reported, when the switch is on. A mismatch routes M=5 back
            # to stock. The pipelined m16 tile (MTPLX_NAX_M16_PIPELINED=1) is
            # covered by the qmm_m16_nax probe below, which runs whichever
            # kernel the switch selects.
            _record(
                "qmm_m5",
                _QMM_TOLERANCE,
                lambda: _check_qmm_lane(
                    mx,
                    lambda x, w, s, b: nax_verify.nax_qmm_m5(x, w, s, b, group_size=group_size),
                    5,
                    4,
                    group_size,
                    dtype,
                ),
            )
        if nax_verify.nax_available():
            _record(
                "qmm_m16_nax",
                _QMM_TOLERANCE,
                lambda: _check_qmm_lane(
                    mx,
                    lambda x, w, s, b: nax_verify.nax_qmm_m16(x, w, s, b, group_size=group_size),
                    16,
                    4,
                    group_size,
                    dtype,
                ),
                modules=("mtplx.kernel_selfcheck", "mtplx.nax_verify", "mtplx.nax_detect"),
                callables=(_check_qmm_lane, nax_verify.nax_qmm_m16),
                env_keys=("MTPLX_FORCE_GPU_FAMILY_FALLBACK",),
            )
            if nax_verify.m32_tile_enabled():
                _record(
                    "qmm_m32_nax",
                    _QMM_TOLERANCE,
                    lambda: _check_qmm_lane(
                        mx,
                        lambda x, w, s, b: nax_verify.nax_qmm_m32(x, w, s, b, group_size=group_size),
                        24,
                        4,
                        group_size,
                        dtype,
                    ),
                )
        else:
            lanes["qmm_m16_nax"] = _STATUS_SKIPPED
    elif nax_on and bits == 8:
        # 8-bit routes (nax_verify.patched): vk split-K for layer shapes,
        # vk msg wide tile for huge-N (lm_head-class) shapes.
        from .verify_kernels import (
            vk_qmm_m4,
            vk_qmm_m4_ksplit,
            vk_qmm_m6,
            vk_qmm_m6_ksplit,
        )

        _record(
            "qmm_m4",
            _QMM_TOLERANCE,
            lambda: _check_qmm_lane(
                mx,
                lambda x, w, s, b: vk_qmm_m4_ksplit(x, w, s, b, bits=8, group_size=group_size),
                4,
                8,
                group_size,
                dtype,
            ),
            modules=("mtplx.kernel_selfcheck", "mtplx.verify_kernels"),
            callables=(_check_qmm_lane, vk_qmm_m4_ksplit),
            env_keys=("MTPLX_VK_M4_NSG",),
        )
        _record(
            "qmm_m4_wide",
            _QMM_TOLERANCE,
            lambda: _check_qmm_lane(
                mx,
                lambda x, w, s, b: vk_qmm_m4(x, w, s, b, bits=8, group_size=group_size),
                4,
                8,
                group_size,
                dtype,
            ),
            modules=("mtplx.kernel_selfcheck", "mtplx.verify_kernels"),
            callables=(_check_qmm_lane, vk_qmm_m4),
            env_keys=("MTPLX_VK_M4_NSG",),
        )
        _record(
            "qmm_m6",
            _QMM_TOLERANCE,
            lambda: _check_qmm_lane(
                mx,
                lambda x, w, s, b: vk_qmm_m6_ksplit(x, w, s, b, bits=8, group_size=group_size),
                6,
                8,
                group_size,
                dtype,
            ),
            modules=("mtplx.kernel_selfcheck", "mtplx.verify_kernels"),
            callables=(_check_qmm_lane, vk_qmm_m6_ksplit),
            env_keys=("MTPLX_VK_M6_NSG",),
        )
        _record(
            "qmm_m6_wide",
            _QMM_TOLERANCE,
            lambda: _check_qmm_lane(
                mx,
                lambda x, w, s, b: vk_qmm_m6(x, w, s, b, bits=8, group_size=group_size),
                6,
                8,
                group_size,
                dtype,
            ),
            modules=("mtplx.kernel_selfcheck", "mtplx.verify_kernels"),
            callables=(_check_qmm_lane, vk_qmm_m6),
            env_keys=("MTPLX_VK_M6_NSG",),
        )
        lanes["qmm_m16_nax"] = _STATUS_SKIPPED  # 4-bit-only tile
    elif nax_on and bits == 6:
        # 6-bit routes (9B tier, 2026-07-07): split-K hexpack kernels only.
        from .verify_kernels import vk_qmm_m4_ksplit, vk_qmm_m6_ksplit

        _record(
            "qmm_m4",
            _QMM_TOLERANCE,
            lambda: _check_qmm_lane(
                mx,
                lambda x, w, s, b: vk_qmm_m4_ksplit(x, w, s, b, bits=6, group_size=group_size),
                4,
                6,
                group_size,
                dtype,
            ),
            modules=("mtplx.kernel_selfcheck", "mtplx.verify_kernels"),
            callables=(_check_qmm_lane, vk_qmm_m4_ksplit),
            env_keys=("MTPLX_VK_M4_NSG",),
        )
        _record(
            "qmm_m6",
            _QMM_TOLERANCE,
            lambda: _check_qmm_lane(
                mx,
                lambda x, w, s, b: vk_qmm_m6_ksplit(x, w, s, b, bits=6, group_size=group_size),
                6,
                6,
                group_size,
                dtype,
            ),
            modules=("mtplx.kernel_selfcheck", "mtplx.verify_kernels"),
            callables=(_check_qmm_lane, vk_qmm_m6_ksplit),
            env_keys=("MTPLX_VK_M6_NSG",),
        )
        lanes["qmm_m4_wide"] = _STATUS_SKIPPED  # split-K only at 6-bit
        lanes["qmm_m6_wide"] = _STATUS_SKIPPED
        lanes["qmm_m16_nax"] = _STATUS_SKIPPED  # 4-bit-only tile
    else:
        for lane in qmm_lanes:
            lanes[lane] = _STATUS_SKIPPED

    # lm_head_topk kernels exist but are not routed on the serve path.
    lanes["lm_head_topk"] = _STATUS_SKIPPED

    if _env_on("MTPLX_QWEN_ROW_OWNED_ROUTER"):
        from . import qwen_row_owned_router as _qror

        _record(
            "qwen_row_owned_router",
            0.002,
            lambda: _check_qwen_row_owned_router(mx, dtype),
            modules=("mtplx.kernel_selfcheck", "mtplx.qwen_row_owned_router"),
            callables=(_check_qwen_row_owned_router, _qror.qwen_row_owned_route),
        )
    else:
        lanes["qwen_row_owned_router"] = _STATUS_SKIPPED

    if _env_on("MTPLX_QWEN_COMBINE_TAIL"):
        from . import qwen_row_owned_router as _qror

        _record(
            "qwen_combine_tail_m1_m2",
            0.0,
            lambda: _check_qwen_combine_tail_m1_m2(mx, dtype),
            modules=("mtplx.kernel_selfcheck", "mtplx.qwen_row_owned_router"),
            callables=(
                _check_qwen_combine_tail_m1_m2,
                _qror.qwen_combine_tail_m1,
                _qror.qwen_combine_tail_m2,
                _qror.qwen_combine_tail_m8,
                _qror.qwen_combine_tail_m16,
            ),
        )
    else:
        lanes["qwen_combine_tail_m1_m2"] = _STATUS_SKIPPED

    def record_attention(
        lane,
        kernel=None,
        *,
        rows=4,
        d=128,
        modules=(),
        callables=(),
        env_keys=(),
    ):
        if attention_geometry is None:
            _record(
                lane,
                _SDPA_TOLERANCE,
                lambda: _check_gqa_packed(mx, dtype, kernel, d=d, q_len=rows),
                modules=modules,
                callables=callables,
                env_keys=env_keys,
            )
            return
        from .kernels import launch_cuts
        from .kernels.sdpa_gqa_packed import PROOF_CAPACITIES, prove_attention, verify_kernel
        from .nax_detect import nax_available

        fallback = kernel or verify_kernel(rows, False, portable=not nax_available())
        results, why = prove_attention(
            proofs,
            lane,
            fallback,
            attention_geometry,
            attention_dtype or dtype,
            rows,
            PROOF_CAPACITIES[-1] if attention_budget is None else attention_budget,
        )
        launch_cuts.model_verdict("packed_verify_attention", f"{lane}: {why}" if why else None)
        lanes[lane] = _STATUS_FALLBACK if why else _STATUS_OK
        dmax[lane] = float("inf") if why else max(row["packed_max_abs"] for row in results)

    packed_on = _env_on("MTPLX_GQA_PACKED_SDPA") if packed_verify is None else packed_verify
    if packed_on:
        from .kernels import sdpa_gqa_packed as _sgp

        record_attention(
            "gqa_packed_sdpa",
            modules=(
                "mtplx.kernel_selfcheck",
                "mtplx.kernels.sdpa_gqa_packed",
                "mtplx.kernels.sdpa_2pass_paged",
            ),
            callables=(_check_gqa_packed, _sgp.sdpa_gqa_packed_tail),
            env_keys=("MTPLX_GQA_PACKED_SDPA_BLOCKS",),
        )
    else:
        lanes["gqa_packed_sdpa"] = _STATUS_SKIPPED

    # NAX attention has its own kernels: validating the scalar packed lane
    # cannot certify these. Probe both physical geometries before serving,
    # and retain the established packed route on non-G17 GPUs / older macOS.
    from .kernels.sdpa_nax_flash import sdpa_nax_flash
    from .kernels.sdpa_nax_flash_dsplit import (
        sdpa_nax_flash_dsplit,
        sdpa_nax_flash_dsplit_wide,
    )
    from .kernels.sdpa_nax_tile import sdpa_nax_tile

    for lane, env, kernel, rows, lane_mods, lane_envs in (
        (
            "nax_flash_sdpa",
            "MTPLX_NAX_FLASH_ROUTE",
            sdpa_nax_flash,
            8,
            (
                "mtplx.kernel_selfcheck",
                "mtplx.kernels.sdpa_nax_flash",
                "mtplx.kernels.sdpa_2pass_paged",
                "mtplx.nax_detect",
            ),
            (
                "MTPLX_NAX_FLASH",
                "MTPLX_NAX_FLASH_KS",
                "MTPLX_NAX_FLASH_QTG",
                "MTPLX_NAX_FLASH_BLOCKS",
                "MTPLX_FORCE_GPU_FAMILY_FALLBACK",
            ),
        ),
        (
            "nax_flash_dsplit_sdpa",
            "MTPLX_NAX_FLASH_ROUTE",
            sdpa_nax_flash_dsplit,
            4,
            (
                "mtplx.kernel_selfcheck",
                "mtplx.kernels.sdpa_nax_flash_dsplit",
                "mtplx.kernels.sdpa_nax_flash",
                "mtplx.kernels.sdpa_2pass_paged",
                "mtplx.nax_detect",
            ),
            (
                "MTPLX_NAX_FLASH_DSPLIT",
                "MTPLX_NAX_FLASH_DSPLIT_BLOCKS",
                "MTPLX_FORCE_GPU_FAMILY_FALLBACK",
            ),
        ),
        (
            "nax_flash_dsplit4_sdpa",
            "MTPLX_NAX_FLASH_DSPLIT4",
            functools.partial(sdpa_nax_flash_dsplit, ndh=4),
            4,
            (
                "mtplx.kernel_selfcheck",
                "mtplx.kernels.sdpa_nax_flash_dsplit",
                "mtplx.kernels.sdpa_nax_flash",
                "mtplx.kernels.sdpa_2pass_paged",
                "mtplx.nax_detect",
            ),
            (
                "MTPLX_NAX_FLASH_DSPLIT",
                "MTPLX_NAX_FLASH_DSPLIT4",
                "MTPLX_NAX_FLASH_DSPLIT_BLOCKS",
                "MTPLX_FORCE_GPU_FAMILY_FALLBACK",
            ),
        ),
        # 13 rows = 78 query rows per KV head: three row groups, the last one partial.
        (
            "nax_flash_dsplit_wide_sdpa",
            "MTPLX_NAX_FLASH_WIDE",
            sdpa_nax_flash_dsplit_wide,
            13,
            (
                "mtplx.kernel_selfcheck",
                "mtplx.kernels.sdpa_nax_flash_dsplit",
                "mtplx.kernels.sdpa_nax_flash",
                "mtplx.kernels.sdpa_2pass_paged",
                "mtplx.nax_detect",
            ),
            (
                "MTPLX_NAX_FLASH_WIDE",
                "MTPLX_NAX_FLASH_DSPLIT",
                "MTPLX_NAX_FLASH_DSPLIT_BLOCKS",
                "MTPLX_FORCE_GPU_FAMILY_FALLBACK",
            ),
        ),
        (
            "nax_tile_sdpa",
            "MTPLX_NAX_TILE_ROUTE",
            sdpa_nax_tile,
            8,
            (
                "mtplx.kernel_selfcheck",
                "mtplx.kernels.sdpa_nax_tile",
                "mtplx.kernels.sdpa_gqa_packed",
                "mtplx.kernels.sdpa_2pass_paged",
                "mtplx.nax_detect",
            ),
            (
                "MTPLX_NAX_TILE",
                "MTPLX_NAX_TILE_BLOCKS",
                "MTPLX_NAX_TILE_DIRECTV",
                "MTPLX_FORCE_GPU_FAMILY_FALLBACK",
            ),
        ),
    ):
        enabled = _env_on(env) or (
            packed_verify is True
            and env == "MTPLX_NAX_FLASH_ROUTE"
            and env not in os.environ
        )
        if packed_on and enabled and nax_verify.nax_available():
            record_attention(
                lane,
                kernel,
                rows=rows,
                d=256,
                modules=lane_mods,
                callables=(_check_gqa_packed, kernel),
                env_keys=lane_envs,
            )
        else:
            lanes[lane] = _STATUS_SKIPPED

    if _env_on("MTPLX_FUSE_POST_NORM_RESIDUAL"):
        from . import gdn_capture as _gdn_cap
        from .kernels import fused_norm as _fn

        # Bitwise gate: this lane's contract is exact identity with the
        # unfused reference (#319). _NORM_TOLERANCE stays loose only for
        # fused_gdn_norm_gate, whose fp32 gate/SiLU is legitimately not
        # bitwise.
        _record(
            "fused_add_rmsnorm",
            0.0,
            lambda: _check_fused_add_rmsnorm(mx, dtype),
            modules=(
                "mtplx.kernel_selfcheck",
                "mtplx.kernels.fused_norm",
                "mtplx.gdn_capture",
            ),
            callables=(
                _check_fused_add_rmsnorm,
                _fn.fused_add_rmsnorm,
                _gdn_cap._fused_post_norm_tg_override,
            ),
            env_keys=("MTPLX_FUSE_POST_NORM_RESIDUAL_TG",),
        )
    else:
        lanes["fused_add_rmsnorm"] = _STATUS_SKIPPED

    if _env_on("MTPLX_FUSE_GDN_NORM_GATE"):
        from .kernels import fused_norm as _fn

        _record(
            "fused_gdn_norm_gate",
            _NORM_TOLERANCE,
            lambda: _check_fused_gdn_norm_gate(mx, dtype),
            modules=("mtplx.kernel_selfcheck", "mtplx.kernels.fused_norm"),
            callables=(_check_fused_gdn_norm_gate, _fn.fused_gdn_norm_gate),
        )
    else:
        lanes["fused_gdn_norm_gate"] = _STATUS_SKIPPED

    if _env_on("MTPLX_FUSE_GDN_POST_CONV"):
        from . import gdn_capture as _gdn_cap

        if _gdn_cap._a3b_gdn_postconv_headquarter_requested():
            lanes["gdn_postconv_inline_g"] = _STATUS_SKIPPED
            _record(
                "gdn_postconv_headquarter",
                0.03125,
                lambda: _check_gdn_postconv_headquarter(mx, dtype),
                modules=(
                    "mtplx.kernel_selfcheck",
                    "mtplx.gdn_capture",
                    "mtplx.kernels.gdn_tape_headquarter",
                ),
                callables=(
                    _check_gdn_postconv_headquarter,
                    _gdn_cap._a3b_compiled_target_gdn_postconv_m1_headquarter,
                    _gdn_cap._a3b_compiled_target_gdn_postconv_m2_headquarter,
                    _gdn_cap._stock_gated_delta_capture,
                ),
            )
        else:
            _record(
                "gdn_postconv_inline_g",
                0.03125,
                lambda: _check_gdn_postconv_inline_g(mx, dtype),
                modules=("mtplx.kernel_selfcheck", "mtplx.gdn_capture"),
                callables=(
                    _check_gdn_postconv_inline_g,
                    _gdn_cap._a3b_compiled_target_gdn_postconv_m1_tgy4,
                    _gdn_cap._a3b_compiled_target_gdn_postconv_m2_tgy4,
                    _gdn_cap._stock_gated_delta_capture,
                ),
            )
            lanes["gdn_postconv_headquarter"] = _STATUS_SKIPPED
    else:
        lanes["gdn_postconv_inline_g"] = _STATUS_SKIPPED
        lanes["gdn_postconv_headquarter"] = _STATUS_SKIPPED

    # Ternary Bonsai (Prism) kernels. No tensor units, so no GPU-family gate:
    # this probe is what stands between an untested GPU generation and a
    # wrong answer or a failed request. switched_on(), not enabled(): a lane
    # a previous run turned off must be probed again, not skipped.
    from .kernels import hadamard_rotate, ternary_qmv

    for lane, switched_on, tolerance, probe, lane_mods, lane_fns, lane_envs in (
        (
            hadamard_rotate.LANE,
            hadamard_rotate.switched_on(),
            0.0,
            lambda: _check_prism_fused_rotation(mx),
            (
                "mtplx.kernel_selfcheck",
                "mtplx.kernels.hadamard_rotate",
                "mtplx.models.prism_hadamard_qwen35",
            ),
            (_check_prism_fused_rotation, hadamard_rotate._launch),
            (),
        ),
        (
            ternary_qmv.LANE,
            ternary_qmv.switched_on(),
            _TERNARY_TOLERANCE,
            lambda: _check_bonsai_ternary_qmv(mx),
            ("mtplx.kernel_selfcheck", "mtplx.kernels.ternary_qmv"),
            (_check_bonsai_ternary_qmv, ternary_qmv._launch),
            ("MTPLX_TERNARY_QMV_GEOMETRY",),
        ),
    ):
        if prism_ternary and switched_on:
            _record(
                lane,
                tolerance,
                probe,
                modules=lane_mods,
                callables=lane_fns,
                env_keys=lane_envs,
            )
        else:
            lanes[lane] = _STATUS_SKIPPED

    # Flash-Next (qwen4_exp) prefill kernels, on by default on every Mac with
    # no GPU-family gate either. A GPU or macOS that refuses to build or
    # dispatch one, or rounds it differently, gets the stock chain for the
    # process instead of a failed or changed long prompt. Bitwise, and
    # switched_on() for the same reason as above.
    from .kernels import (
        gdn_gated_norm,
        gdn_prefill_prework,
        hc_prefill,
        qwen4_moe_prefill_combine,
    )

    dispatchable_moe_dtypes = (mx.bfloat16, mx.float16)
    if moe_dtypes:
        raw_moe_dtypes: list[Any] = []
        for dt in moe_dtypes:
            if dt is not None and dt not in raw_moe_dtypes:
                raw_moe_dtypes.append(dt)
        filtered_moe = [dt for dt in raw_moe_dtypes if dt in dispatchable_moe_dtypes]
        qwen4_moe_dtypes = (
            tuple(filtered_moe)
            if filtered_moe
            else (tuple(raw_moe_dtypes) if raw_moe_dtypes else (dtype,))
        )
    else:
        qwen4_moe_dtypes = (dtype,)
    moe_extra_sig = ""
    if qwen4_moe_dtypes != (dtype,):
        moe_tags = ",".join(
            {mx.bfloat16: "bfloat16", mx.float16: "float16"}.get(dt, str(dt))
            for dt in qwen4_moe_dtypes
        )
        moe_extra_sig = f"moe_dtypes={moe_tags}"

    def _probe_qwen4_moe_all_dtypes() -> float:
        worst = 0.0
        for moe_dt in qwen4_moe_dtypes:
            worst = max(worst, float(_check_qwen4_moe_prefill_combine(mx, dtype=moe_dt)))
        return worst

    for lane, switched_on, probe, lane_mods, lane_fns, lane_extra_sig in (
        (
            hc_prefill.LANE,
            hc_prefill.switched_on(),
            lambda: _check_qwen4_hc_prefill_read(mx, dtype=dtype),
            ("mtplx.kernel_selfcheck", "mtplx.kernels.hc_prefill"),
            (_check_qwen4_hc_prefill_read, hc_prefill._normalize, hc_prefill._mix),
            "",
        ),
        (
            gdn_gated_norm.LANE,
            gdn_gated_norm.switched_on(),
            lambda: _check_qwen4_gdn_gated_norm(mx, dtype=dtype),
            ("mtplx.kernel_selfcheck", "mtplx.kernels.gdn_gated_norm"),
            (_check_qwen4_gdn_gated_norm, gdn_gated_norm.sigmoid_gate),
            "",
        ),
        (
            gdn_prefill_prework.LANE,
            gdn_prefill_prework.switched_on(),
            lambda: _check_qwen4_gdn_prefill_prework(mx, dtype=dtype),
            ("mtplx.kernel_selfcheck", "mtplx.kernels.gdn_prefill_prework"),
            (_check_qwen4_gdn_prefill_prework, gdn_prefill_prework.gdn_prefill_prework),
            "",
        ),
        (
            qwen4_moe_prefill_combine.LANE,
            qwen4_moe_prefill_combine.switched_on(),
            _probe_qwen4_moe_all_dtypes,
            ("mtplx.kernel_selfcheck", "mtplx.kernels.qwen4_moe_prefill_combine"),
            (
                _check_qwen4_moe_prefill_combine,
                qwen4_moe_prefill_combine._launch,
                qwen4_moe_prefill_combine.moe_prefill_combine_reference,
            ),
            moe_extra_sig,
        ),
    ):
        if flash_next and switched_on:
            _record(
                lane,
                0.0,
                probe,
                modules=lane_mods,
                callables=lane_fns,
                extra_sig=lane_extra_sig,
            )
        else:
            lanes[lane] = _STATUS_SKIPPED

    if disk_cache is not None and pending_cache_passes:
        disk_cache.store_passes(pending_cache_passes)
    if active_vtable is not None and pending_verdict_passes:
        active_vtable.store_passes(pending_verdict_passes)

    elapsed_ms = (time.perf_counter() - started) * 1000.0

    report = {
        "lanes": dict(lanes),
        "dmax": {lane: float(value) for lane, value in dmax.items()},
        "dtype": dtype_tag,
        "bits": bits,
        "group_size": group_size,
        "elapsed_ms": elapsed_ms,
        "cache_hits": sorted(cache_hits),
        "verdict_table_hits": sorted(verdict_table_hits),
        "deferred_lanes": sorted(deferred_lanes),
        "chosen_variants": dict(chosen_variants),
        "timing_races_run": 0,
        "pipelines_created_while_serving": int(pipelines_created_while_serving()),
    }
    with _SELFCHECK_LOCK:
        _LANE_STATUS.clear()
        _LANE_STATUS.update(lanes)
        _DISABLED_LANES.clear()
        _DISABLED_LANES.update(
            lane for lane, status in lanes.items() if status == _STATUS_FALLBACK
        )
        _DEFERRED_PENDING_LANES.clear()
        _DEFERRED_PENDING_LANES.update(deferred_lanes)
        _LAST_REPORT.clear()
        _LAST_REPORT.update(report)

    if pending_deferred_jobs:
        target_table = (
            active_vtable
            if active_vtable is not None
            else KernelVerdictTable(_resolve_verdict_table_path())
        )
        with _SELFCHECK_LOCK:
            if _DEFERRED_VERIFIER is None or _DEFERRED_VERIFIER.table is not target_table:
                if _DEFERRED_VERIFIER is not None:
                    try:
                        _DEFERRED_VERIFIER.shutdown(wait=False)
                    except Exception:
                        pass
                _DEFERRED_VERIFIER = DeferredParityVerifier(target_table)
            verifier = _DEFERRED_VERIFIER

        for (
            lane_name,
            job_key,
            job_probe,
            job_tol,
            job_variant,
            job_exactness,
            job_fp,
        ) in pending_deferred_jobs:
            def _make_on_pass(
                _lane: str = lane_name,
                _fp: Any = job_fp,
                _tol: float = job_tol,
            ):
                def _cb(_key: VerdictKey, dmax_val: float) -> None:
                    if disk_cache is not None and _fp is not None:
                        disk_cache.store_pass(
                            _fp, dmax=dmax_val, tolerance=_tol, status=_STATUS_OK
                        )
                    _complete_lane_from_deferred(_lane, dmax_val)

                return _cb

            def _make_on_fail(_lane: str = lane_name):
                def _cb(_key: VerdictKey, dmax_val: float, err: Exception | None) -> None:
                    _disable_lane_from_deferred(_lane, dmax_val, err)

                return _cb

            verifier.submit(
                job_key,
                job_probe,
                tolerance=job_tol,
                chosen_variant=job_variant,
                exactness_class=job_exactness,
                on_pass=_make_on_pass(),
                on_fail=_make_on_fail(),
            )

    return report


_TRUNK_PROJECTION_PATHS: tuple[tuple[str, ...], ...] = (
    ("self_attn", "q_proj"),
    ("mlp", "gate_proj"),
    ("mlp", "switch_mlp", "down_proj"),
    ("mlp", "switch_mlp", "gate_proj"),
    ("mlp", "switch_mlp"),
    ("mlp", "shared_expert", "gate_proj"),
    ("mlp", "shared_expert", "down_proj"),
    ("mlp", "shared_expert"),
    ("linear_attn", "in_proj_qkvz"),
    ("linear_attn", "in_proj_qkv"),
)

_MOE_PROJECTION_PATHS: tuple[tuple[str, ...], ...] = (
    ("mlp", "switch_mlp", "down_proj"),
    ("mlp", "switch_mlp", "gate_proj"),
    ("mlp", "switch_mlp"),
    ("mlp", "shared_expert", "down_proj"),
    ("mlp", "shared_expert", "gate_proj"),
    ("mlp", "shared_expert"),
    ("mlp", "gate_proj"),
)


def _walk_attr_path(root: Any, attr_path: tuple[str, ...]) -> Any | None:
    node = root
    for name in attr_path:
        node = getattr(node, name, None)
        if node is None:
            return None
    return node


def _node_floating_dtype(node: Any, mx) -> Any | None:
    for field in ("scales", "gu_scales", "gate_up_scales", "weight", "gu_weight"):
        arr = _node_array(node, field)
        dt = getattr(arr, "dtype", None)
        if dt is not None and mx.issubdtype(dt, mx.floating):
            return dt
    return None


def _first_quantized_trunk_projection(model: Any) -> Any | None:
    text_model = getattr(model, "language_model", model)
    inner = getattr(text_model, "model", text_model)
    for layer in getattr(inner, "layers", []) or []:
        for attr_path in _TRUNK_PROJECTION_PATHS:
            node = _walk_attr_path(layer, attr_path)
            if node is not None and getattr(node, "bits", None) is not None:
                return node
    return None


def _node_array(node: Any, name: str) -> Any:
    try:
        return node[name]
    except Exception:
        return getattr(node, name, None)


def _model_moe_compute_dtypes(model: Any) -> tuple[Any, ...]:
    """Collect all distinct floating compute dtypes across every MoE layer in ``model``."""
    import mlx.core as mx

    text_model = getattr(model, "language_model", model)
    inner = getattr(text_model, "model", text_model)
    layers = getattr(inner, "layers", []) or []
    found: list[Any] = []
    for layer in layers:
        for attr_path in _MOE_PROJECTION_PATHS:
            node = _walk_attr_path(layer, attr_path)
            if node is None:
                continue
            dt = _node_floating_dtype(node, mx)
            if dt is not None and dt not in found:
                found.append(dt)
    return tuple(found)


def _model_compute_dtype(model: Any, *, prefer_moe: bool = False):
    """Best-effort floating compute dtype of ``model`` (None when no weights are inspectable)."""
    import mlx.core as mx

    text_model = getattr(model, "language_model", model)
    inner = getattr(text_model, "model", text_model)
    layers = getattr(inner, "layers", []) or []
    paths = (
        (*_MOE_PROJECTION_PATHS, *_TRUNK_PROJECTION_PATHS)
        if prefer_moe
        else _TRUNK_PROJECTION_PATHS
    )
    for layer in layers:
        for attr_path in paths:
            node = _walk_attr_path(layer, attr_path)
            if node is None:
                continue
            dt = _node_floating_dtype(node, mx)
            if dt is not None:
                return dt
    for root in (inner, text_model, model):
        embed = getattr(root, "embed_tokens", None)
        if embed is not None:
            dt = _node_floating_dtype(embed, mx)
            if dt is not None:
                return dt
    return None
def _model_quant_signature(model: Any):
    """(dtype, bits, group_size) of the first quantized trunk projection.

    ``dtype`` is the compute dtype the probe fixtures are built in: an affine
    layer's scales carry it (including quantized MoE experts when attention
    projections remain dense). A layout whose scales are not floating point
    (mxfp8 keeps E8M0 exponents as uint8) falls back to the model's dense
    floating compute dtype (or ``bfloat16`` if unknown); a uint8 fixture made
    every probe fail before reaching a kernel (#677).
    """
    import mlx.core as mx

    node = _first_quantized_trunk_projection(model)
    if node is None:
        return None
    group_size = int(getattr(node, "group_size", 64) or 64)
    dtype = _node_floating_dtype(node, mx)
    if dtype is None:
        dtype = _model_compute_dtype(model) or mx.bfloat16
    return dtype, int(node.bits), group_size


def _model_matmul_layout(model: Any) -> str:
    """The quantized trunk's weight layout: the layer's own quantization mode
    (MLX's "affine", "mxfp8", "mxfp4", "nvfp4"); a layer that declares none
    (an older MLX, a custom layer) is taken as affine, as before."""
    node = _first_quantized_trunk_projection(model)
    mode = str(getattr(node, "mode", "") or "").strip().lower() if node is not None else ""
    return mode or "affine"


def _prism_ternary_model(model: Any) -> bool:
    """A Prism (Ternary Bonsai) load whose loader finished its checks."""
    if not isinstance(getattr(model, "_prism_post_load_report", None), dict):
        return False
    try:
        from .models.prism_hadamard_qwen35 import Model as _PrismModel
    except Exception:  # noqa: BLE001 - never block a load; not a Prism load
        return False
    # isinstance, not the exact class: MTP injection swaps in a subclass.
    return isinstance(model, _PrismModel)


def _flash_next_model(model: Any) -> bool:
    """A Flash-Next (qwen4_exp) load, whose four prefill kernels are on by default."""
    # Never import the model module here: if a load had not imported it, this
    # model cannot be one of its instances.
    module = sys.modules.get(f"{__package__}.models.qwen4_exp")
    model_class = getattr(module, "Model", None)
    # isinstance, not the exact class: MTP injection swaps in a subclass.
    return isinstance(model_class, type) and isinstance(model, model_class)


def maybe_run_model_selfcheck(
    model: Any,
    *,
    geometry=None,
    proofs=None,
    attention_budget=None,
    deferred: bool | None = None,
) -> dict[str, Any] | None:
    """Run the selfcheck for a freshly loaded model if turbo lanes are active.

    Called once from ``runtime.load()`` before the runtime is returned; any
    failure inside the probe itself must never break model loading.
    """
    model_shapes = None
    try:
        # The warm-up builds a copy round's pipelines for this model's widths.
        from .kernels.copy_round_warmup import note_served_model

        model_shapes = note_served_model(model)
    except Exception as exc:  # noqa: BLE001 - a load never fails over a warm-up's bookkeeping
        logger.warning("[mtplx] copy round warm-up could not read the model: %s", exc)
    prism_ternary = _prism_ternary_model(model)
    flash_next = _flash_next_model(model)
    packed_verify = attention_budget is not None if geometry is not None else None
    if not selfcheck_enabled(prism_ternary=prism_ternary, flash_next=flash_next, packed_verify=packed_verify):
        return None
    try:
        import mlx.core as mx

        signature = _model_quant_signature(model)
        if signature is None:
            # Unquantized trunk: the qmm lanes never engage; still validate
            # the dtype-generic attention/norm/MoE lanes with the model dtype.
            dtype = _model_compute_dtype(model, prefer_moe=flash_next) or mx.bfloat16
            bits = 0
            group_size = 64
        else:
            dtype, bits, group_size = signature

        moe_dtypes_to_check: tuple[Any, ...] | None = None
        if flash_next:
            # For Flash-Next mixed-layout / mixed-dtype checkpoints (e.g. dense
            # attention or layer 0 BF16 + layer 1 FP16 MoE experts), inspect
            # ALL MoE layers and qualify EVERY dispatchable compute dtype present.
            all_moe = _model_moe_compute_dtypes(model)
            dispatchable_moe = tuple(
                dt for dt in all_moe if dt in (mx.bfloat16, mx.float16)
            )
            selected_moe = dispatchable_moe or all_moe
            if len(selected_moe) == 1:
                dtype = selected_moe[0]
            elif len(selected_moe) > 1:
                moe_dtypes_to_check = selected_moe
            else:
                moe_dtype = _model_compute_dtype(model, prefer_moe=True)
                if moe_dtype is not None:
                    dtype = moe_dtype

        run_kwargs: dict[str, Any] = {
            "prism_ternary": prism_ternary,
            "flash_next": flash_next,
            "matmul_layout": _model_matmul_layout(model),
        }
        if moe_dtypes_to_check is not None:
            run_kwargs["moe_dtypes"] = moe_dtypes_to_check
        if geometry is not None:
            run_kwargs.update(
                attention_geometry=(geometry.heads, geometry.kv_heads, geometry.head_dim),
                proofs=proofs,
                attention_budget=attention_budget,
                attention_dtype=getattr(model_shapes, "dtype", dtype),
                packed_verify=packed_verify,
            )
        if deferred is not None:
            run_kwargs["deferred"] = bool(deferred)
        elif selfcheck_mode() == "deferred":
            run_kwargs["deferred"] = True
        report = run_kernel_selfcheck(
            dtype,
            bits,
            group_size,
            **run_kwargs,
        )
        fallbacks = sorted(
            lane for lane, status in report["lanes"].items() if status == _STATUS_FALLBACK
        )
        logger.info(
            "[mtplx] kernel selfcheck: %d lanes ok, %d fallback, %d skipped "
            "(%.0f ms, dtype=%s bits=%s)",
            sum(1 for s in report["lanes"].values() if s == _STATUS_OK),
            len(fallbacks),
            sum(1 for s in report["lanes"].values() if s == _STATUS_SKIPPED),
            report["elapsed_ms"],
            report["dtype"],
            report["bits"],
        )
        return report
    except Exception as exc:  # noqa: BLE001 - probe must never block serving
        logger.warning("[mtplx] kernel selfcheck failed to run: %s", exc)
        return None
