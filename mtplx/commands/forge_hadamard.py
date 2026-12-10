"""Forge Hadamard rotation (`lut4_lm` + H32_in) encoder for ``qwen4_exp`` packs.

Implements calibration-free Seam 4B encoding for routed MoE experts:

* Block-32 orthonormal Sylvester Walsh-Hadamard pre-rotation ``Q = H_32 D_s``
  (``sign_mode = "pre"``) using deterministic ``int8`` ``{-1, +1}`` signs.
* Scale-only symmetric unit-Gaussian 4-bit Lloyd-Max codebook (``LM4_MAG_EXACT``)
  with 7-start ALS scale optimization and strictly non-negative FP16/BF16 scales
  (``-0.0`` stripped, zero ``biases`` tensor).
* Distinct Seam 4B weight key ``lut4_weight`` (packed little-endian ``uint32``,
  8 nibbles/word: bit 3 = sign ``1`` negative / ``0`` positive, bits 0..2 =
  magnitude index ``0..7``).
* Bounded-memory chunking across experts (``expert_chunk=32``) so 256-512 expert
  checkpoints quantize cleanly without exceeding unified memory.

Runs on GPU via Metal ``simd_shuffle_xor`` FWHT during real builds and falls
back automatically to vectorized MLX CPU ops when ``mx.default_device() == mx.cpu``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

LM4_MAG_EXACT: tuple[float, ...] = (
    0.12841796875,
    0.387939453125,
    0.65673828125,
    0.9423828125,
    1.255859375,
    1.6181640625,
    2.068359375,
    2.732421875,
)
LM4_MAG_F32: tuple[float, ...] = tuple(float(np.float16(v).astype(np.float32)) for v in LM4_MAG_EXACT)
LM4_MIDS_F32: tuple[float, ...] = tuple(
    float(0.5 * (LM4_MAG_F32[i] + LM4_MAG_F32[i + 1])) for i in range(len(LM4_MAG_F32) - 1)
)

HADAMARD_BLOCK_SIZE = 32
LUT4_MODE = "lut4_lm"
LUT4_SIGN_MODE = "pre"
LUT4_WEIGHT_KEY = "lut4_weight"
LUT4_SIGNS_KEY = "hadamard_in_signs"
LUT4_SUPPORTED_GROUPS: tuple[int, ...] = (32, 64)
FP16_MAX_FINITE = 65504.0

DEFAULT_LM4_RMS_STARTS: tuple[float, ...] = (0.75, 0.85, 0.95, 1.05, 1.18)
DEFAULT_LM4_MAX_STARTS: tuple[float, ...] = (0.88, 1.0)
DEFAULT_ALS_ITERS = 4


def make_lut4_signs(dim: int, seed: int | str = 0) -> Any:
    """Return a deterministic 1D ``int8`` ``{-1, +1}`` sign vector of length ``dim``."""
    import mlx.core as mx

    from mtplx.quant_hadamard import make_incoherence_signs

    return make_incoherence_signs(int(dim), seed=seed, dtype=mx.int8)


def _validate_signs(signs: Any, expected_dim: int) -> Any:
    import mlx.core as mx

    arr = signs if isinstance(signs, mx.array) else mx.array(signs)
    if arr.dtype != mx.int8:
        raise ValueError(f"hadamard_in_signs must have dtype int8, got {arr.dtype}")
    if tuple(int(d) for d in arr.shape) != (int(expected_dim),):
        raise ValueError(
            f"hadamard_in_signs shape {tuple(arr.shape)} != ({int(expected_dim)},)"
        )
    with mx.stream(mx.cpu):
        raw = np.asarray(arr, dtype=np.int8)
    if not bool(np.all((raw == -1) | (raw == 1))):
        raise ValueError("hadamard_in_signs must contain strictly {-1, +1}")
    return arr


def _assign_lm4_mag(a: Any, s: Any) -> Any:
    """Branchless 3-step binary search returning magnitude index 0..7 (uint8)."""
    import mlx.core as mx

    m0, m1, m2, m3, m4, m5, m6 = LM4_MIDS_F32
    hi4 = a >= (s * m3)
    mid2 = mx.where(hi4, m5, m1)
    hi2 = a >= (s * mid2)
    mid1 = mx.where(hi4, mx.where(hi2, m6, m4), mx.where(hi2, m2, m0))
    hi1 = a >= (s * mid1)
    return (
        (hi4.astype(mx.uint8) * mx.array(4, dtype=mx.uint8))
        + (hi2.astype(mx.uint8) * mx.array(2, dtype=mx.uint8))
        + hi1.astype(mx.uint8)
    )


def _fit_lm4_groups(
    w_rot: Any,
    group_size: int,
    *,
    als_iters: int = DEFAULT_ALS_ITERS,
    scale_dtype: Any = None,
    rms_starts: tuple[float, ...] = DEFAULT_LM4_RMS_STARTS,
    max_starts: tuple[float, ...] = DEFAULT_LM4_MAX_STARTS,
) -> tuple[Any, Any]:
    """Multi-start ALS + closed-form scale refit for ``lut4_lm``."""
    import mlx.core as mx

    s_dtype = mx.float16 if scale_dtype is None else scale_dtype
    if s_dtype not in (mx.float16, mx.bfloat16):
        raise ValueError(f"lut4_lm scale_dtype must be float16 or bfloat16, got {s_dtype}")
    gs = int(group_size)
    w = w_rot.astype(mx.float32)
    orig_shape = w.shape
    k = int(orig_shape[-1])
    ng = k // gs
    wg = w.reshape(-1, gs)
    n_groups = int(wg.shape[0])
    if n_groups == 0:
        return (
            mx.zeros(orig_shape, dtype=mx.uint8),
            mx.zeros((*orig_shape[:-1], ng), dtype=s_dtype),
        )

    mag_mx = mx.array(LM4_MAG_F32, dtype=mx.float32)
    a = mx.abs(wg)
    sign_bit = (wg < 0.0).astype(mx.uint8) * mx.array(8, dtype=mx.uint8)

    s_rms = mx.sqrt(mx.mean(wg * wg, axis=-1))
    s_max = mx.max(a, axis=-1) / float(LM4_MAG_F32[-1])
    starts = [s_rms * float(m) for m in rms_starts] + [s_max * float(m) for m in max_starts]
    if not starts:
        starts = [s_max]

    best_err = mx.full((n_groups,), float("inf"), dtype=mx.float32)
    best_s = mx.zeros((n_groups,), dtype=s_dtype)
    best_k = mx.zeros((n_groups, gs), dtype=mx.uint8)
    zero_grp = mx.max(a, axis=-1) == 0.0

    for s0 in starts:
        s = mx.clip(s0, 0.0, FP16_MAX_FINITE)
        for _ in range(int(als_iters)):
            k_idx = _assign_lm4_mag(a, s[:, None])
            c = mx.take(mag_mx, k_idx.astype(mx.int32), axis=0)
            num = mx.sum(a * c, axis=-1)
            den = mx.sum(c * c, axis=-1)
            s = mx.where(den > 0.0, num / mx.maximum(den, 1e-30), 0.0)
            s = mx.where(mx.isfinite(s), s, 0.0)
            s = mx.clip(s, 0.0, FP16_MAX_FINITE)
        s_cast = s.astype(s_dtype)
        s_cast = mx.where(s_cast == 0, mx.zeros_like(s_cast), s_cast)
        s_q = s_cast.astype(mx.float32)
        k_idx = _assign_lm4_mag(a, s_q[:, None])
        c = mx.take(mag_mx, k_idx.astype(mx.int32), axis=0)
        diff = a - s_q[:, None] * c
        err = mx.sum(diff * diff, axis=-1)
        better = err < best_err
        best_err = mx.where(better, err, best_err)
        best_s = mx.where(better, s_cast, best_s)
        best_k = mx.where(better[:, None], k_idx, best_k)

    best_s = mx.where(zero_grp, mx.zeros_like(best_s), best_s)
    best_k = mx.where(zero_grp[:, None], mx.zeros_like(best_k), best_k)
    sign_bit = mx.where(zero_grp[:, None], mx.zeros_like(sign_bit), sign_bit)

    codes = (best_k + sign_bit).reshape(orig_shape)
    scales = best_s.reshape(*orig_shape[:-1], ng)
    return codes, scales


def hadamard_quantize_lut4_lm(
    w: Any,
    group_size: int = 32,
    *,
    seed: int | str = 0,
    signs: Any | None = None,
    als_iters: int = DEFAULT_ALS_ITERS,
    scale_dtype: Any = None,
    expert_chunk: int = 32,
) -> dict[str, Any]:
    """Encode a 2D or 3D MLX weight tensor with Seam 4B ``H32_in + lut4_lm``.

    Returns a dict carrying strictly the three Seam 4B keys:
      - ``lut4_weight``: ``uint32`` ``[..., K // 8]``
      - ``scales``: ``float16`` (or ``bfloat16``) ``[..., K // group_size]`` (>= 0)
      - ``hadamard_in_signs``: ``int8`` ``[K]`` in ``{-1, +1}``
    Never emits ``weight`` or ``biases``.
    """
    import mlx.core as mx

    from mtplx.quant_hadamard import fwht_block, pack_affine_codes

    gs = int(group_size)
    if gs not in LUT4_SUPPORTED_GROUPS:
        raise ValueError(f"lut4_lm supports group_size in {LUT4_SUPPORTED_GROUPS}, got {gs}")
    if w.ndim not in (2, 3):
        raise ValueError(f"lut4_lm expects 2D or 3D weight tensor, got shape {tuple(w.shape)}")
    k = int(w.shape[-1])
    if k <= 0 or k % HADAMARD_BLOCK_SIZE != 0 or k % gs != 0:
        raise ValueError(
            f"lut4_lm weight input dim {k} must be positive and divisible by 32 and group_size={gs}"
        )
    s_dtype = mx.float16 if scale_dtype is None else scale_dtype
    if s_dtype not in (mx.float16, mx.bfloat16):
        raise ValueError(f"lut4_lm scale_dtype must be float16 or bfloat16, got {s_dtype}")

    s_vec = make_lut4_signs(k, seed=seed) if signs is None else _validate_signs(signs, k)
    chunk = max(1, int(expert_chunk))

    if w.ndim == 3 and int(w.shape[0]) > chunk:
        n_exp = int(w.shape[0])
        parts_w: list[Any] = []
        parts_s: list[Any] = []
        for start in range(0, n_exp, chunk):
            end = min(n_exp, start + chunk)
            w_rot = fwht_block(
                w[start:end].astype(mx.float32),
                block_size=HADAMARD_BLOCK_SIZE,
                signs=s_vec,
                sign_mode=LUT4_SIGN_MODE,
            )
            codes, scales = _fit_lm4_groups(
                w_rot, gs, als_iters=als_iters, scale_dtype=s_dtype
            )
            pw = pack_affine_codes(codes, 4)
            mx.eval(pw, scales)
            parts_w.append(pw)
            parts_s.append(scales)
            del w_rot, codes
            mx.clear_cache()
        out_w = mx.concatenate(parts_w, axis=0)
        out_s = mx.concatenate(parts_s, axis=0)
        mx.eval(out_w, out_s, s_vec)
        return {
            LUT4_WEIGHT_KEY: out_w,
            "scales": out_s,
            LUT4_SIGNS_KEY: s_vec,
        }

    w_rot = fwht_block(
        w.astype(mx.float32),
        block_size=HADAMARD_BLOCK_SIZE,
        signs=s_vec,
        sign_mode=LUT4_SIGN_MODE,
    )
    codes, scales = _fit_lm4_groups(w_rot, gs, als_iters=als_iters, scale_dtype=s_dtype)
    pw = pack_affine_codes(codes, 4)
    mx.eval(pw, scales, s_vec)
    return {
        LUT4_WEIGHT_KEY: pw,
        "scales": scales,
        LUT4_SIGNS_KEY: s_vec,
    }


def lut4_module_config_entry(
    group_size: int = 32, *, scale_dtype: str = "float16"
) -> dict[str, Any]:
    """Per-module ``config.json['quantization'][path]`` entry for ``lut4_lm``."""
    return {
        "bits": 4,
        "group_size": int(group_size),
        "mode": LUT4_MODE,
        "hadamard_block": HADAMARD_BLOCK_SIZE,
        "sign_mode": LUT4_SIGN_MODE,
        "weight_key": LUT4_WEIGHT_KEY,
        "scale_dtype": str(scale_dtype),
    }


def lut4_hadamard_config(*, scale_dtype: str = "float16") -> dict[str, Any]:
    """Top-level ``config.json['hadamard']`` metadata for Seam 4B ``lut4_lm`` packs."""
    return {
        "enabled": True,
        "block_size": HADAMARD_BLOCK_SIZE,
        "sign_mode": LUT4_SIGN_MODE,
        "signless": False,
        "signs_dtype": "int8",
        "signs_suffix": LUT4_SIGNS_KEY,
        "shared_gate_up_signs": True,
        "mode": LUT4_MODE,
        "weight_key": LUT4_WEIGHT_KEY,
        "scale_dtype": str(scale_dtype),
    }
