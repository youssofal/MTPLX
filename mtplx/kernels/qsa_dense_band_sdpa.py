"""Flash-Next dense-band attention without the separate ``where`` pass.

Below the block-sparse crossover a wide QSA prefill forward attends through a
boolean mask (the top-512 blocks, the visible tail and the causal edge).  At
head dim 256 MLX has no fused kernel for that call, so
``mx.fast.scaled_dot_product_attention`` runs its fallback:

    scores = (bf16(scale) * q) @ k^T              # [B, Hkv, rep, S, T] bf16
    scores = where(mask, scores, finfo(bf16).min)  # a full pass over the plane
    probs  = softmax(scores, precise=True)
    out    = probs @ v

At 4,096 rows and 16K of history the score plane is 3.2 GB, so the ``where``
reads and writes 6.4 GB per layer.  Here the mask rides in the score matmul
instead: ``addmm`` adds a ``[S, T]`` bf16 plane of 0 (visible) and
``finfo(bf16).min`` (masked) in the GEMM epilogue.  A visible score is
``bf16(acc + 0) == bf16(acc)``; a masked one is ``bf16(acc + min) == min``,
the value ``where`` writes (attention scores are far below the rounding step
at ``min``).  The softmax and the second matmul are the fallback's own, and
MLX still donates the score buffer to the softmax, so the output is
bit-identical to the stock call at the same peak memory plus the ``[S, T]``
plane (tests/test_qsa_dense_band_sdpa.py).
"""

from __future__ import annotations

import os
from typing import Optional

import mlx.core as mx

#: The fallback's masked value per 16-bit dtype: ``finfo(bfloat16).min`` and
#: ``finfo(float16).min`` (a fully masked row attends uniformly without NaN).
_MASKED = -3.3895313892515355e38
_MASKED_F16 = -65504.0
_SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)

#: Small-q_len verify SDPA ``q_len * gqa`` head-chunk thresholds.
#: - ``BASE`` (32): conservative floor for M1/M2 (``Apple7``/``Apple8``,
#:   <= 704-thread ceiling & smaller register file), CPU tests, and long
#:   un-indexed dense contexts (> ``WIDE_KV_MAX_LEN``) where a full
#:   ``[n_q_heads, q_len, T]`` score plane could exceed the Metal memory limit.
#: - ``M3_M6`` (128): eliminates Flash-Next ``GQA=12`` multi-chunk triple tax at
#:   ``M=4`` (48 <= 128, -36 launches/rd) and ``M=9`` (108 <= 128, -84/rd),
#:   keeps ``M=16, GQA=8`` (128 <= 128) in 1 single dispatch up to 16,384 KV
#:   (``[16, 16, 16384]`` bf16 is 8 MiB), and cuts ``M=13`` (12 -> 4 chunks)
#:   and ``q_len=25/32`` (24 -> 6 chunks).
#: - ``SHORT_KV`` (384): for bounded dense banks (``kv_len <= 4096``, where even
#:   ``[24, 32, 4096]`` bf16 is <= 6 MiB), keeps ``q_len <= 32`` at ``GQA=12`` in
#:   a single dispatch (-276 launches vs 24 chunks).
VECTOR_SDPA_QLEN_HEADS_LIMIT_BASE = 32
VECTOR_SDPA_QLEN_HEADS_LIMIT_M3_M6 = 128
VECTOR_SDPA_QLEN_HEADS_LIMIT_SHORT_KV = 384
VECTOR_SDPA_MAX_QLEN = 32
VECTOR_SDPA_SHORT_KV_MAX_LEN = 4096
VECTOR_SDPA_WIDE_KV_MAX_LEN = 16384
VECTOR_SDPA_LIMIT_ENV = "MTPLX_QWEN4_VERIFY_SDPA_QLEN_HEADS_LIMIT"


def _detect_sdpa_chip_tier() -> Optional[str]:
    """Return ``'M1_M2'``, ``'M3_M4'``, ``'M5_NAX'``, or None (CPU / unknown)."""
    if (os.environ.get("MTPLX_FORCE_GPU_FAMILY_FALLBACK") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return "M1_M2"
    if not mx.metal.is_available():
        return None
    try:
        if mx.default_device() != mx.gpu:
            return None
        info = mx.device_info()
    except Exception:
        return None
    if not isinstance(info, dict):
        return None
    from mtplx.backends.fences import classify_apple_chip_tier

    spec = classify_apple_chip_tier(
        gpu_arch=info.get("architecture"),
        device_name=info.get("device_name"),
    )
    return spec.chip_tier if spec is not None else None


def vector_sdpa_qlen_heads_limit(
    *,
    kv_len: Optional[int] = None,
    chip_tier: Optional[str] = None,
    env_override: Optional[str] = None,
) -> int:
    """Resolve the effective ``q_len * gqa`` head-chunk limit for verify SDPA.

    Preserves the conservative 32 bound on M1/M2 (<= 704-thread ceiling), CPU,
    and very long dense KV contexts (``kv_len > 16384``) to prevent OOM score
    planes, while raising the limit cleanly on M3-M6 GPUs for bounded dense
    verify and short-prompt banks (zero numerical loss, Class A exact).
    """
    raw = os.environ.get(VECTOR_SDPA_LIMIT_ENV) if env_override is None else env_override
    if raw is not None and str(raw).strip():
        try:
            parsed = int(str(raw).strip())
            if parsed > 0:
                return max(VECTOR_SDPA_QLEN_HEADS_LIMIT_BASE, parsed)
        except ValueError:
            pass
    tier = _detect_sdpa_chip_tier() if chip_tier is None else str(chip_tier)
    if tier not in ("M3_M4", "M5_NAX"):
        return VECTOR_SDPA_QLEN_HEADS_LIMIT_BASE
    if kv_len is not None:
        kv = int(kv_len)
        if kv > VECTOR_SDPA_WIDE_KV_MAX_LEN:
            return VECTOR_SDPA_QLEN_HEADS_LIMIT_BASE
        if kv <= VECTOR_SDPA_SHORT_KV_MAX_LEN:
            return VECTOR_SDPA_QLEN_HEADS_LIMIT_SHORT_KV
    return VECTOR_SDPA_QLEN_HEADS_LIMIT_M3_M6


def dense_band_eligible(q: mx.array, k: mx.array, mask) -> bool:
    """The calls whose stock SDPA is MLX's unfused fallback, and nothing else.

    Head dim 256 (no fused MLX kernel), more than 8 query rows (the vector
    kernel's band), bf16 or fp16, GQA with equal q/v head dims, and a boolean
    ``[1, 1, S, T]`` mask.  Metadata only.
    """

    if not isinstance(mask, mx.array) or mask.dtype != mx.bool_:
        return False
    if (
        q.ndim != 4
        or k.ndim != 4
        or q.dtype not in _SUPPORTED_DTYPES
        or k.dtype != q.dtype
    ):
        return False
    B, Hq, S, D = (int(d) for d in q.shape)
    Hkv, T = int(k.shape[1]), int(k.shape[2])
    if D != 256 or int(k.shape[3]) != D or S <= 8 or B != 1:
        return False
    if Hkv <= 0 or Hq % Hkv != 0:
        return False
    if tuple(int(d) for d in mask.shape) != (1, 1, S, T):
        return False
    if not mx.metal.is_available():
        return False
    try:
        return mx.default_device() == mx.gpu
    except Exception:
        return False


def dense_band_sdpa(q, k, v, *, scale: float, mask: mx.array) -> mx.array:
    """MLX's SDPA fallback with the boolean mask applied inside the score GEMM.

    Callers check :func:`dense_band_eligible` first.
    """

    B, Hq, S, D = q.shape
    Hkv, T = k.shape[1], k.shape[2]
    rep = Hq // Hkv
    q = mx.array(scale, dtype=q.dtype) * q
    if rep > 1:
        q = q.reshape(B, Hkv, rep, S, D)
        k = mx.expand_dims(k, 2)
        v = mx.expand_dims(v, 2)
    if q.dtype == mx.float16:
        # In FP16, finfo(float16).min is -65504 with ULP=32, so additive
        # addmm (-65504 + negative_score) overflows to -inf and produces NaN on
        # fully masked rows. Apply an exact post-dot select so masked entries
        # always receive exact -65504.0 (matching stock MLX bit-for-bit).
        scores = mx.matmul(q, mx.swapaxes(k, -1, -2))
        scores = mx.where(
            mask.reshape(S, T),
            scores,
            mx.array(_MASKED_F16, dtype=mx.float16),
        )
    else:
        additive = mx.where(
            mask.reshape(S, T),
            mx.array(0.0, dtype=q.dtype),
            mx.array(_MASKED, dtype=q.dtype),
        )
        scores = mx.addmm(additive, q, mx.swapaxes(k, -1, -2))
    probs = mx.softmax(scores, axis=-1, precise=True)
    out = mx.matmul(probs, v)
    if rep > 1:
        out = out.reshape(B, Hq, S, -1)
    return out
