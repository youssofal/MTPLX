"""Clean-room block-diagonal Walsh-Hadamard transform and rotated affine quantization.

Implements normalized Sylvester-ordered Walsh-Hadamard blocks for sizes 32, 64,
and 128 with deterministic +/-1 incoherence signs:

- Fast Metal path via ``mx.fast.metal_kernel`` using ``simd_shuffle_xor``
  butterfly steps and register-only upper stages (zero threadgroup memory,
  threadgroup size strictly <= 256 so M1's 704-thread limit is always met).
- Vectorized MLX fallback in float32 for CPU streams or non-Metal devices.
- Importance-weighted alternating least squares (ALS/WLS) affine quantization
  that canonicalizes negative ``mx.quantize`` group scales into equivalent
  strictly non-negative scales (flipping codes ``q' = qmax - q`` instead of
  zeroing negative-scale groups).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mtplx import moe_sorted_gather
from mtplx.kernels.hc_prefill import device_threadgroup_cap

SUPPORTED_BLOCK_SIZES: tuple[int, ...] = (32, 64, 128)
SUPPORTED_SIGN_MODES: tuple[str, ...] = ("sandwich", "pre", "post")
SUPPORTED_QUANT_BITS: tuple[int, ...] = (2, 3, 4, 5, 6, 8)
DEFAULT_SHRINKS: tuple[float, ...] = (1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64)
HADAMARD_SIGNS_SUFFIX = "hadamard_in_signs"
M1_THREADGROUP_LIMIT = 704
_MAX_FWHT_THREADGROUP = 256

_SIGNS_DTYPE_MAP: dict[str, mx.Dtype] = {
    "int8": mx.int8,
    "i8": mx.int8,
    "bfloat16": mx.bfloat16,
    "bf16": mx.bfloat16,
    "float16": mx.float16,
    "fp16": mx.float16,
    "f16": mx.float16,
    "float32": mx.float32,
    "fp32": mx.float32,
    "f32": mx.float32,
}


class HadamardQuantResult(tuple):
    """4-tuple ``(weight, scales, biases, signs)`` with reconstruction metadata."""

    def __new__(
        cls,
        weight: mx.array,
        scales: mx.array,
        biases: mx.array,
        signs: mx.array,
        *,
        out_signs: mx.array | None = None,
        block_size: int = 32,
        out_block_size: int | None = None,
        sign_mode: str = "sandwich",
        bits: int = 4,
        group_size: int = 64,
        stats: dict[str, float] | None = None,
    ) -> "HadamardQuantResult":
        obj = super().__new__(cls, (weight, scales, biases, signs))
        obj.out_signs = out_signs
        obj.block_size = int(block_size)
        obj.out_block_size = int(out_block_size) if out_block_size is not None else None
        obj.sign_mode = str(sign_mode)
        obj.bits = int(bits)
        obj.group_size = int(group_size)
        obj.stats = dict(stats or {})
        return obj

    @property
    def weight(self) -> mx.array:
        return self[0]

    @property
    def scales(self) -> mx.array:
        return self[1]

    @property
    def biases(self) -> mx.array:
        return self[2]

    @property
    def signs(self) -> mx.array:
        return self[3]


def _validate_block_size(block_size: int) -> int:
    b = int(block_size)
    if b not in SUPPORTED_BLOCK_SIZES:
        raise ValueError(
            f"Unsupported Hadamard block_size={block_size!r}; expected one of {SUPPORTED_BLOCK_SIZES}"
        )
    return b


def _validate_sign_mode(sign_mode: str) -> str:
    if sign_mode not in SUPPORTED_SIGN_MODES:
        raise ValueError(
            f"Unsupported sign_mode={sign_mode!r}; expected one of {SUPPORTED_SIGN_MODES}"
        )
    return sign_mode


def inverse_sign_mode(sign_mode: str) -> str:
    """Return the exact inverse sign mode for ``fwht_block``."""
    mode = _validate_sign_mode(sign_mode)
    if mode == "sandwich":
        return "sandwich"
    return "post" if mode == "pre" else "pre"


def make_incoherence_signs(
    dim: int,
    seed: int | str = 0,
    *,
    dtype: mx.Dtype = mx.int8,
) -> mx.array:
    """Return a deterministic ``+/-1`` vector of length ``dim``.

    Uses BLAKE2b + PCG64 so both integer seeds and string tensor keys produce
    reproducible sign vectors across Python processes and hosts.
    """
    n = int(dim)
    if n <= 0:
        raise ValueError(f"dim must be positive, got {dim!r}")
    if dtype not in (mx.int8, mx.float32, mx.float16, mx.bfloat16):
        raise ValueError(f"Unsupported signs dtype={dtype!r}")
    digest = hashlib.blake2b(
        f"mtplx-fwht-signs:v1:{seed}".encode("utf-8"),
        digest_size=16,
    ).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest, "little")))
    bits = rng.integers(0, 2, size=n, dtype=np.int8)
    signs_np = np.where(bits == 0, np.int8(-1), np.int8(1))
    arr = mx.array(signs_np, dtype=mx.int8)
    return arr if dtype == mx.int8 else arr.astype(dtype)


def fwht_threadgroup_size(total_blocks: int) -> int:
    """Choose an M1-safe threadgroup width (multiple of 32, <= 256, <= 704)."""
    hw_cap = min(M1_THREADGROUP_LIMIT, _MAX_FWHT_THREADGROUP, int(device_threadgroup_cap()))
    max_tg = max(32, (hw_cap // 32) * 32)
    needed = max(1, int(total_blocks)) * 32
    return min(max_tg, needed)


def _simd_fwht32_snippet(var: str) -> str:
    lines = []
    for stride in (1, 2, 4, 8, 16):
        p = f"p_{var}_{stride}"
        lines.append(
            f"float {p} = simd_shuffle_xor({var}, {stride}); "
            f"{var} = ((lane & {stride}u) == 0u) ? ({var} + {p}) : ({p} - {var});"
        )
    return "\n        ".join(lines)


@lru_cache(maxsize=1)
def _fwht32_pair_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_fwht32_pair",
        input_names=["a", "sa", "b", "sb"],
        output_names=["ya", "yb"],
        source=f"""
            const uint col = thread_position_in_grid.x;
            const size_t i = size_t(thread_position_in_grid.y) * WIDTH + col;
            const bool second = thread_position_in_grid.z != 0;
            const uint lane = thread_index_in_simdgroup;
            const float sign = float((second ? sb : sa)[col]);
            float v = float((second ? b : a)[i]) * sign;
            {_simd_fwht32_snippet("v")}
            (second ? yb : ya)[i] = T(v * 0.17677669529663687f * sign);
        """,
    )


def fwht32_pair(a: mx.array, sa: mx.array, b: mx.array, sb: mx.array) -> tuple[mx.array, mx.array]:
    """Two independent signed H32 transforms in one grid, with no stack or split copies."""
    width = a.shape[-1] if a.shape else 0
    if (
        a.shape != b.shape or a.dtype != b.dtype or not a.size or not width or width % 32
        or sa.shape != (width,) or sb.shape != (width,) or sa.dtype != sb.dtype
        or not _can_use_metal_fwht(a, sa)
    ):
        raise ValueError("Expected matching Metal H32 panels and one sign per column")
    ya, yb = _fwht32_pair_kernel()(
        inputs=[a, sa, b, sb], template=[("T", a.dtype), ("WIDTH", width)],
        grid=(width, a.size // width, 2), threadgroup=(min(256, width), 1, 1),
        output_shapes=[a.shape, b.shape], output_dtypes=[a.dtype, b.dtype],
    )
    return ya, yb


@lru_cache(maxsize=None)
def _fwht_metal_kernel(
    block_size: int,
    has_signs: bool,
    apply_pre: bool,
    apply_post: bool,
):
    """Compile a zero-TG-memory ``simd_shuffle_xor`` Walsh-Hadamard Metal kernel."""
    inv_sqrt = repr(float(1.0 / math.sqrt(block_size))) + "f"
    elems_per_lane = block_size // 32  # 1, 2, or 4
    header = "using namespace metal;\n"

    load_lines: list[str] = []
    butterfly_lines: list[str] = []
    store_lines: list[str] = []

    if has_signs:
        load_lines.append("uint col_base = (block_id % blocks_per_row) * " + f"{block_size}u + lane;")

    for i in range(elems_per_lane):
        off = i * 32
        load_lines.append(f"float v{i} = float(x[base + {off}ul]);")
        if has_signs:
            load_lines.append(f"float s{i} = float(signs[col_base + {off}u]);")
            if apply_pre:
                load_lines.append(f"v{i} *= s{i};")
        butterfly_lines.append(_simd_fwht32_snippet(f"v{i}"))

    if block_size == 64:
        butterfly_lines.append(
            "float a0 = v0 + v1; float b0 = v0 - v1; v0 = a0; v1 = b0;"
        )
    elif block_size == 128:
        butterfly_lines.append(
            "float a0 = v0 + v1; float b0 = v0 - v1; "
            "float a1 = v2 + v3; float b1 = v2 - v3; "
            "v0 = a0 + a1; v1 = b0 + b1; v2 = a0 - a1; v3 = b0 - b1;"
        )

    for i in range(elems_per_lane):
        off = i * 32
        expr = f"v{i} * {inv_sqrt}"
        if has_signs and apply_post:
            expr = f"({expr}) * s{i}"
        store_lines.append(f"out[base + {off}ul] = T({expr});")

    source = f"""
        const uint dim = uint(x_shape[x_ndim - 1]);
        const uint blocks_per_row = dim / {block_size}u;
        size_t total_elems = 1ul;
        for (int _d = 0; _d < x_ndim; ++_d) {{
            total_elems *= size_t(x_shape[_d]);
        }}
        const uint total_blocks = uint(total_elems / size_t({block_size}));
        const uint block_id = thread_position_in_grid.x >> 5;
        if (block_id >= total_blocks) {{
            return;
        }}
        const uint lane = thread_index_in_simdgroup;
        const size_t base = size_t(block_id) * size_t({block_size}) + size_t(lane);
        {chr(10).join("        " + line for line in load_lines)}
        {chr(10).join("        " + line for line in butterfly_lines)}
        {chr(10).join("        " + line for line in store_lines)}
    """

    input_names = ["x", "signs"] if has_signs else ["x"]
    name = (
        f"mtplx_fwht_b{block_size}_s{int(has_signs)}"
        f"_pre{int(apply_pre)}_post{int(apply_post)}"
    )
    return mx.fast.metal_kernel(
        name=name,
        input_names=input_names,
        output_names=["out"],
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )


def fwht_block_mlx(
    x: mx.array,
    block_size: int = 32,
    signs: mx.array | None = None,
    *,
    sign_mode: str = "sandwich",
) -> mx.array:
    """Vectorized float32 MLX reference/fallback block Walsh-Hadamard transform."""
    b_size = _validate_block_size(block_size)
    mode = _validate_sign_mode(sign_mode)
    if x.ndim < 1:
        raise ValueError(f"Expected x.ndim >= 1, got shape {x.shape}")
    dim = int(x.shape[-1])
    if dim % b_size != 0:
        raise ValueError(f"Last dim {dim} is not divisible by block_size={b_size}")
    if x.size == 0:
        return x

    y = x.astype(mx.float32)
    s_f32: mx.array | None = None
    if signs is not None:
        if signs.ndim != 1 or int(signs.shape[0]) != dim:
            raise ValueError(f"Expected signs shape ({dim},), got {tuple(signs.shape)}")
        s_f32 = signs.astype(mx.float32)
        if mode in ("sandwich", "pre"):
            y = y * s_f32

    lead = x.shape[:-1]
    n_blocks = dim // b_size
    y = y.reshape(*lead, n_blocks, b_size)
    stride = 1
    while stride < b_size:
        y = y.reshape(*lead, n_blocks, b_size // (2 * stride), 2, stride)
        left = y[..., 0, :]
        right = y[..., 1, :]
        y = mx.stack([left + right, left - right], axis=-2).reshape(*lead, n_blocks, b_size)
        stride *= 2

    y = y.reshape(x.shape) * (1.0 / math.sqrt(b_size))
    if s_f32 is not None and mode in ("sandwich", "post"):
        y = y * s_f32
    return y.astype(x.dtype)


def _can_use_metal_fwht(x: mx.array, signs: mx.array | None) -> bool:
    if not mx.metal.is_available():
        return False
    if mx.default_device().type != mx.DeviceType.gpu:
        return False
    if x.dtype not in (mx.float32, mx.float16, mx.bfloat16):
        return False
    if signs is not None and signs.dtype not in (mx.int8, mx.float32, mx.float16, mx.bfloat16):
        return False
    return True


def fwht_block(
    x: mx.array,
    block_size: int = 32,
    signs: mx.array | None = None,
    *,
    sign_mode: str = "sandwich",
    use_metal: bool = True,
) -> mx.array:
    """Apply normalized block-diagonal Walsh-Hadamard transform on axis ``-1``.

    With default ``sign_mode="sandwich"``, computes ``D_s H_B D_s x`` which is
    symmetric, orthogonal (``||Q x||_2 == ||x||_2``), and an exact involution
    (``fwht_block(fwht_block(x, B, s), B, s) == x``).
    Use ``sign_mode="pre"`` (``H_B D_s x``) paired with ``sign_mode="post"``
    (``D_s H_B x``) when a one-sided sign convention is needed.
    """
    b_size = _validate_block_size(block_size)
    mode = _validate_sign_mode(sign_mode)
    if x.ndim < 1:
        raise ValueError(f"Expected x.ndim >= 1, got shape {x.shape}")
    dim = int(x.shape[-1])
    if dim % b_size != 0:
        raise ValueError(f"Last dim {dim} is not divisible by block_size={b_size}")
    if signs is not None and (signs.ndim != 1 or int(signs.shape[0]) != dim):
        raise ValueError(f"Expected signs shape ({dim},), got {tuple(signs.shape)}")
    if x.size == 0:
        return x

    if not (use_metal and _can_use_metal_fwht(x, signs)):
        return fwht_block_mlx(x, b_size, signs, sign_mode=mode)

    orig_shape = x.shape
    num_rows = int(x.size) // dim
    blocks_per_row = dim // b_size
    total_blocks = num_rows * blocks_per_row
    # Guard uint32 block index range (32-bit block_id supports > 137B elements at B=32).
    if total_blocks >= (1 << 31) // 32:
        return fwht_block_mlx(x, b_size, signs, sign_mode=mode)

    has_signs = signs is not None
    apply_pre = has_signs and mode in ("sandwich", "pre")
    apply_post = has_signs and mode in ("sandwich", "post")
    kernel = _fwht_metal_kernel(b_size, has_signs, apply_pre, apply_post)

    tg = fwht_threadgroup_size(total_blocks)
    raw_threads = total_blocks * 32
    grid_x = ((raw_threads + tg - 1) // tg) * tg

    inputs: list[Any] = [x, signs] if has_signs else [x]
    template: list[tuple[str, Any]] = [("T", x.dtype)]
    if has_signs:
        template.append(("S", signs.dtype))

    (out,) = kernel(
        inputs=inputs,
        template=template,
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[orig_shape],
        output_dtypes=[x.dtype],
    )
    return out


def rotate_diagonal_imatrix(imatrix: mx.array, block_size: int) -> mx.array:
    """Return ``diag(Q diag(h) Q^T)`` for normalized block Hadamard ``Q``.

    Every entry inside a ``block_size x block_size`` normalized Hadamard block
    has squared magnitude ``1 / block_size``, so the exact rotated diagonal
    sensitivity is the block-wise mean of ``imatrix`` along axis ``-1``.
    """
    b_size = _validate_block_size(block_size)
    dim = int(imatrix.shape[-1])
    if dim % b_size != 0:
        raise ValueError(f"imatrix last dim {dim} is not divisible by block_size={b_size}")
    h = imatrix.astype(mx.float32)
    lead = h.shape[:-1]
    n_blocks = dim // b_size
    block_mean = mx.mean(h.reshape(*lead, n_blocks, b_size), axis=-1, keepdims=True)
    return mx.broadcast_to(block_mean, (*lead, n_blocks, b_size)).reshape(h.shape)


def pack_affine_codes(codes: mx.array, bits: int) -> mx.array:
    """Pack unsigned integer affine codes in ``[0, 2**bits - 1]`` into ``uint32``."""
    b = int(bits)
    if b not in SUPPORTED_QUANT_BITS:
        raise ValueError(f"Unsupported bits={bits!r}; expected one of {SUPPORTED_QUANT_BITS}")
    k = int(codes.shape[-1])
    if (k * b) % 32 != 0:
        raise ValueError(f"Last dim {k} x {b} bits is not divisible by 32")
    lead = codes.shape[:-1]
    mask = mx.array((1 << b) - 1, dtype=mx.uint32)
    u = codes.astype(mx.uint32) & mask
    if b in (2, 4, 8):
        vpw = 32 // b
        shifts = mx.arange(0, 32, b, dtype=mx.uint32)
        return mx.sum(u.reshape(*lead, k // vpw, vpw) << shifts, axis=-1).astype(mx.uint32)
    blocks = u.reshape(*lead, k // 32, 32)
    word_list = [mx.zeros((*lead, k // 32), dtype=mx.uint32) for _ in range(b)]
    for j in range(32):
        bit_pos = j * b
        w_idx = bit_pos >> 5
        bit_off = bit_pos & 31
        val = blocks[..., j]
        word_list[w_idx] = word_list[w_idx] | (val << mx.array(bit_off, dtype=mx.uint32))
        if bit_off + b > 32:
            word_list[w_idx + 1] = word_list[w_idx + 1] | (
                val >> mx.array(32 - bit_off, dtype=mx.uint32)
            )
    return mx.stack(word_list, axis=-1).reshape(*lead, (k * b) // 32)


def _strip_negative_zero(x: mx.array) -> mx.array:
    return mx.where(x == 0, mx.zeros_like(x), x)


def affine_wls_quantize(
    w: mx.array,
    bits: int,
    group_size: int = 64,
    *,
    imatrix: mx.array | None = None,
    als_iters: int = 3,
    scale_dtype: mx.Dtype | None = None,
    expert_chunk: int = 32,
    shrinks: tuple[float, ...] = DEFAULT_SHRINKS,
) -> tuple[mx.array, mx.array, mx.array]:
    """Importance-weighted ALS affine quantizer with strictly non-negative scales.

    ``mx.quantize(..., mode="affine")`` frequently emits negative group scales.
    Rather than guarding ``scale > 0`` (which zeroes codes on negative-scale
    groups), every negative-scale group ``(s < 0, b, q)`` is canonicalized via
    ``s' = -s > 0``, ``q' = qmax - q``, ``b' = b + s * qmax`` before shrink
    search and ALS refit. Inside ALS, any negative covariance ``v_qx < 0``
    flips ``q -> qmax - q`` so full magnitude is preserved and ``scales >= 0``
    holds strictly for every group.
    """
    b = int(bits)
    g_size = int(group_size)
    if b not in SUPPORTED_QUANT_BITS:
        raise ValueError(f"Unsupported bits={bits!r}; expected one of {SUPPORTED_QUANT_BITS}")
    if w.ndim < 2:
        raise ValueError(f"Expected w.ndim >= 2, got shape {w.shape}")
    if int(w.shape[-1]) % g_size != 0:
        raise ValueError(f"Last dim {w.shape[-1]} is not divisible by group_size={g_size}")

    if w.ndim == 3 and int(w.shape[0]) > expert_chunk:
        parts_q, parts_s, parts_b = [], [], []
        n_exp = int(w.shape[0])
        for start in range(0, n_exp, expert_chunk):
            end = min(start + expert_chunk, n_exp)
            im_slice = (
                imatrix[start:end]
                if (imatrix is not None and imatrix.ndim == 3 and int(imatrix.shape[0]) == n_exp)
                else imatrix
            )
            pq, ps, pb = affine_wls_quantize(
                w[start:end],
                bits=b,
                group_size=g_size,
                imatrix=im_slice,
                als_iters=als_iters,
                scale_dtype=scale_dtype,
                expert_chunk=expert_chunk,
                shrinks=shrinks,
            )
            mx.eval(pq, ps, pb)
            parts_q.append(pq)
            parts_s.append(ps)
            parts_b.append(pb)
            mx.clear_cache()
        return (
            mx.concatenate(parts_q, axis=0),
            mx.concatenate(parts_s, axis=0),
            mx.concatenate(parts_b, axis=0),
        )

    s_dtype = scale_dtype
    if s_dtype is None:
        s_dtype = w.dtype if w.dtype in (mx.bfloat16, mx.float16, mx.float32) else mx.bfloat16

    orig_shape = w.shape
    s_shape = (*orig_shape[:-1], int(orig_shape[-1]) // g_size)
    qmax = float((1 << b) - 1)

    w_src = w.astype(s_dtype)
    g = w.astype(mx.float32).reshape(-1, g_size)

    if imatrix is None:
        cw = None
        w_mul: Any = 1.0
        w_sum: Any = float(g_size)
        x_bar = mx.mean(g, axis=-1, keepdims=True)
    else:
        cw = mx.broadcast_to(imatrix.astype(mx.float32), orig_shape).reshape(-1, g_size)
        cw = mx.maximum(cw, 1e-12)
        w_mul = cw
        w_sum = mx.sum(cw, axis=-1, keepdims=True)
        x_bar = mx.sum(cw * g, axis=-1, keepdims=True) / w_sum

    # Seed from mx.quantize while safely canonicalizing any negative group scales.
    _, sp, bp = mx.quantize(w_src, group_size=g_size, bits=b, mode="affine")
    sp_f = sp.astype(mx.float32).reshape(-1, 1)
    bp_f = bp.astype(mx.float32).reshape(-1, 1)
    sp_nz = mx.abs(sp_f) > 0
    safe_sp = mx.where(sp_nz, sp_f, 1.0)
    q_plain = mx.where(sp_nz, mx.clip(mx.round((g - bp_f) / safe_sp), 0.0, qmax), 0.0)

    is_neg = sp_f < 0
    s_best = _strip_negative_zero(mx.where(is_neg, -sp_f, sp_f).astype(s_dtype))
    b_best = mx.where(is_neg, bp_f + sp_f * qmax, bp_f).astype(s_dtype)
    q_best = mx.where(is_neg, qmax - q_plain, q_plain)

    s_best_f = s_best.astype(mx.float32)
    b_best_f = b_best.astype(mx.float32)
    s_best_nz = s_best_f > 0
    safe_sb = mx.where(s_best_nz, s_best_f, 1.0)
    q_best = mx.where(s_best_nz, mx.clip(mx.round((g - b_best_f) / safe_sb), 0.0, qmax), 0.0)
    err_best = mx.sum(w_mul * mx.square(q_best * s_best_f + b_best_f - g), axis=-1, keepdims=True)

    # Multi-start symmetric range shrink (inherently non-negative scales).
    lo0 = mx.min(g, axis=-1, keepdims=True)
    hi0 = mx.max(g, axis=-1, keepdims=True)
    mid = 0.5 * (lo0 + hi0)
    half = 0.5 * (hi0 - lo0)
    for shrink in shrinks:
        sc_dt = _strip_negative_zero(((2.0 * float(shrink) * half) / qmax).astype(s_dtype))
        bi_dt = (mid - float(shrink) * half).astype(s_dtype)
        sc_f = sc_dt.astype(mx.float32)
        bi_f = bi_dt.astype(mx.float32)
        sc_nz = sc_f > 0
        safe_s = mx.where(sc_nz, sc_f, 1.0)
        qc = mx.where(sc_nz, mx.clip(mx.round((g - bi_f) / safe_s), 0.0, qmax), 0.0)
        ec = mx.sum(w_mul * mx.square(qc * sc_f + bi_f - g), axis=-1, keepdims=True)
        take_c = ec < err_best
        q_best = mx.where(take_c, qc, q_best)
        s_best = mx.where(take_c, sc_dt, s_best)
        b_best = mx.where(take_c, bi_dt, b_best)
        err_best = mx.where(take_c, ec, err_best)

    # Closed-form weighted least-squares alternating refinement.
    q_cur = q_best
    dx = g - x_bar
    for _ in range(max(0, int(als_iters))):
        if cw is None:
            q_bar = mx.mean(q_cur, axis=-1, keepdims=True)
            dq = q_cur - q_bar
            v_qq = mx.sum(dq * dq, axis=-1, keepdims=True)
            v_qx = mx.sum(dq * dx, axis=-1, keepdims=True)
        else:
            q_bar = mx.sum(cw * q_cur, axis=-1, keepdims=True) / w_sum
            dq = q_cur - q_bar
            v_qq = mx.sum(cw * dq * dq, axis=-1, keepdims=True)
            v_qx = mx.sum(cw * dq * dx, axis=-1, keepdims=True)

        # Preserve full slope magnitude if correlation flips negative.
        flip = v_qx < 0
        q_bar_pos = mx.where(flip, qmax - q_bar, q_bar)
        v_qx_pos = mx.where(flip, -v_qx, v_qx)

        valid_v = v_qq > 1e-12
        safe_v = mx.where(valid_v, v_qq, 1.0)
        sc_raw = mx.where(valid_v, mx.maximum(v_qx_pos / safe_v, 0.0), 0.0)
        sc_dt = _strip_negative_zero(sc_raw.astype(s_dtype))
        sc_f = sc_dt.astype(mx.float32)
        bi_dt = (x_bar - sc_f * q_bar_pos).astype(s_dtype)
        bi_f = bi_dt.astype(mx.float32)
        sc_nz = sc_f > 0
        safe_s = mx.where(sc_nz, sc_f, 1.0)
        q_cur = mx.where(sc_nz, mx.clip(mx.round((g - bi_f) / safe_s), 0.0, qmax), 0.0)
        ec = mx.sum(w_mul * mx.square(q_cur * sc_f + bi_f - g), axis=-1, keepdims=True)
        take = ec < err_best
        q_best = mx.where(take, q_cur, q_best)
        s_best = mx.where(take, sc_dt, s_best)
        b_best = mx.where(take, bi_dt, b_best)
        err_best = mx.where(take, ec, err_best)

    s_out = _strip_negative_zero(mx.maximum(s_best, 0.0).reshape(s_shape))
    b_out = b_best.reshape(s_shape)
    packed = pack_affine_codes(q_best.reshape(orig_shape), b)
    return packed, s_out, b_out


def hadamard_dequantize_affine(
    q_w: mx.array,
    scales: mx.array,
    biases: mx.array,
    signs: mx.array | None = None,
    *,
    bits: int,
    group_size: int = 64,
    block_size: int = 32,
    out_signs: mx.array | None = None,
    out_block_size: int | None = None,
    sign_mode: str = "sandwich",
    dtype: mx.Dtype | None = None,
    use_metal: bool = True,
) -> mx.array:
    """Exact inverse of ``hadamard_quantize_affine`` (dequantize + un-rotate)."""
    inv_mode = inverse_sign_mode(sign_mode)
    w_rot = mx.dequantize(
        q_w,
        scales,
        biases,
        group_size=int(group_size),
        bits=int(bits),
        mode="affine",
    )
    out_dt = dtype if dtype is not None else scales.dtype
    w_f32 = w_rot.astype(mx.float32)
    if out_block_size is not None and int(out_block_size) > 0:
        w_t = mx.swapaxes(w_f32, -1, -2)
        w_t = fwht_block(
            w_t,
            int(out_block_size),
            out_signs,
            sign_mode=inv_mode,
            use_metal=use_metal,
        )
        w_f32 = mx.swapaxes(w_t, -1, -2)
    if block_size and int(block_size) > 0:
        w_f32 = fwht_block(
            w_f32,
            int(block_size),
            signs,
            sign_mode=inv_mode,
            use_metal=use_metal,
        )
    return w_f32.astype(out_dt)


def hadamard_quantize_affine(
    w: mx.array,
    bits: int,
    group_size: int = 64,
    block_size: int = 32,
    seed: int | str = 0,
    imatrix: mx.array | None = None,
    als_iters: int = 3,
    *,
    signs: mx.array | None = None,
    rotate_output: bool = False,
    out_block_size: int | None = None,
    out_seed: int | str | None = None,
    out_signs: mx.array | None = None,
    scale_dtype: mx.Dtype | None = None,
    sign_mode: str = "sandwich",
    signs_dtype: mx.Dtype = mx.int8,
    expert_chunk: int = 32,
    compute_stats: bool = True,
    use_metal: bool = True,
) -> HadamardQuantResult:
    """Rotate ``w`` with block FWHT and fit non-negative affine WLS/ALS parameters.

    Returns a ``HadamardQuantResult`` 4-tuple ``(q_w, scales, biases, signs)``
    with ``.stats`` containing ``mse``, ``rmse``, ``rel_error``, ``cos``, and
    ``neg_scales`` (always ``0``) when ``compute_stats=True``.
    """
    b_size = _validate_block_size(block_size)
    mode = _validate_sign_mode(sign_mode)
    if w.ndim < 2:
        raise ValueError(f"Expected w.ndim >= 2, got shape {w.shape}")
    in_dim = int(w.shape[-1])
    out_dim = int(w.shape[-2])
    if in_dim % b_size != 0:
        raise ValueError(f"Input dim {in_dim} is not divisible by block_size={b_size}")

    in_signs = (
        signs
        if signs is not None
        else make_incoherence_signs(in_dim, seed=seed, dtype=signs_dtype)
    )
    if in_signs.ndim != 1 or int(in_signs.shape[0]) != in_dim:
        raise ValueError(f"Expected signs shape ({in_dim},), got {tuple(in_signs.shape)}")

    # Rotate in float32 before quantization to avoid pre-quantization bf16 rounding loss.
    w_rot = fwht_block(
        w.astype(mx.float32),
        b_size,
        in_signs,
        sign_mode=mode,
        use_metal=use_metal,
    )

    eff_out_block: int | None = None
    eff_out_signs: mx.array | None = None
    if rotate_output:
        eff_out_block = _validate_block_size(b_size if out_block_size is None else out_block_size)
        if out_dim % eff_out_block != 0:
            raise ValueError(
                f"Output dim {out_dim} is not divisible by out_block_size={eff_out_block}"
            )
        eff_out_seed = f"{seed}:out" if out_seed is None else out_seed
        eff_out_signs = (
            out_signs
            if out_signs is not None
            else make_incoherence_signs(out_dim, seed=eff_out_seed, dtype=signs_dtype)
        )
        w_t = mx.swapaxes(w_rot, -1, -2)
        w_t = fwht_block(
            w_t,
            eff_out_block,
            eff_out_signs,
            sign_mode=mode,
            use_metal=use_metal,
        )
        w_rot = mx.swapaxes(w_t, -1, -2)

    rot_imatrix = rotate_diagonal_imatrix(imatrix, b_size) if imatrix is not None else None
    s_dtype = scale_dtype
    if s_dtype is None:
        s_dtype = w.dtype if w.dtype in (mx.bfloat16, mx.float16, mx.float32) else mx.bfloat16

    q_w, scales, biases = affine_wls_quantize(
        w_rot,
        bits=bits,
        group_size=group_size,
        imatrix=rot_imatrix,
        als_iters=als_iters,
        scale_dtype=s_dtype,
        expert_chunk=expert_chunk,
    )

    stats: dict[str, float] = {}
    if compute_stats:
        w_rec = mx.dequantize(
            q_w,
            scales,
            biases,
            group_size=int(group_size),
            bits=int(bits),
            mode="affine",
        ).astype(mx.float32)
        # By orthogonality of Q, ||W_rot - W_rec||_F == ||W - Q^{-1} W_rec||_F.
        diff = w_rec - w_rot
        mse = mx.mean(diff * diff)
        ref_sq = mx.mean(w_rot * w_rot)
        dot = mx.sum(w_rot * w_rec)
        norm_ref = mx.sqrt(mx.sum(w_rot * w_rot))
        norm_rec = mx.sqrt(mx.sum(w_rec * w_rec))
        neg_cnt = mx.sum(scales < 0)
        mx.eval(mse, ref_sq, dot, norm_ref, norm_rec, neg_cnt)
        mse_f = float(mse)
        ref_sq_f = float(ref_sq)
        denom_cos = float(norm_ref) * float(norm_rec)
        stats = {
            "mse": mse_f,
            "rmse": math.sqrt(max(0.0, mse_f)),
            "rel_error": math.sqrt(mse_f / ref_sq_f) if ref_sq_f > 0.0 else 0.0,
            "cos": (float(dot) / denom_cos) if denom_cos > 0.0 else 1.0,
            "neg_scales": float(int(neg_cnt)),
        }
        if int(neg_cnt) != 0:
            raise RuntimeError(
                f"hadamard_quantize_affine emitted {int(neg_cnt)} negative scales"
            )

    return HadamardQuantResult(
        q_w,
        scales,
        biases,
        in_signs,
        out_signs=eff_out_signs,
        block_size=b_size,
        out_block_size=eff_out_block,
        sign_mode=mode,
        bits=int(bits),
        group_size=int(group_size),
        stats=stats,
    )


# ---------------------------------------------------------------------------
# Runtime wrappers & checkpoint installer for Forge v5 Hadamard-rotated packs
# ---------------------------------------------------------------------------


def _resolve_signs_dtype(dtype: str | mx.Dtype) -> mx.Dtype:
    if isinstance(dtype, mx.Dtype):
        if dtype not in (mx.int8, mx.bfloat16, mx.float16, mx.float32):
            raise ValueError(f"Unsupported signs_dtype={dtype!r}")
        return dtype
    key = str(dtype).strip().lower()
    if key not in _SIGNS_DTYPE_MAP:
        raise ValueError(f"Unsupported signs_dtype={dtype!r}")
    return _SIGNS_DTYPE_MAP[key]


def _resolve_quantized_in_dims(
    weight: mx.array,
    scales: mx.array,
    *,
    bits: int,
    group_size: int,
    expected_ndim: int,
    cls_name: str,
) -> int:
    if weight.ndim != expected_ndim or scales.ndim != expected_ndim:
        raise ValueError(
            f"{cls_name} requires {expected_ndim}D weight/scales, "
            f"got weight={tuple(weight.shape)} scales={tuple(scales.shape)}"
        )
    if weight.shape[:-1] != scales.shape[:-1]:
        raise ValueError(
            f"{cls_name} leading shape mismatch: "
            f"weight={tuple(weight.shape)} vs scales={tuple(scales.shape)}"
        )
    if bits not in SUPPORTED_QUANT_BITS:
        raise ValueError(
            f"{cls_name} unsupported bits={bits!r}; expected one of {SUPPORTED_QUANT_BITS}"
        )
    if group_size <= 0:
        raise ValueError(f"{cls_name} group_size must be positive, got {group_size!r}")
    in_dims = int(scales.shape[-1]) * int(group_size)
    if int(weight.shape[-1]) * 32 != in_dims * int(bits):
        raise ValueError(
            f"{cls_name} packed weight width {weight.shape[-1]} inconsistent with "
            f"in_dims={in_dims} (scales={tuple(scales.shape)}, group_size={group_size}, bits={bits})"
        )
    return in_dims


def _resolve_or_alloc_signs(
    module: Any,
    in_dims: int,
    block_size: int,
    signs: mx.array | None,
    signs_dtype: str | mx.Dtype,
) -> mx.array:
    if in_dims % block_size != 0:
        raise ValueError(
            f"Input dim {in_dims} is not divisible by Hadamard block_size={block_size}"
        )
    resolved = signs
    if resolved is None:
        existing = (
            module.get(HADAMARD_SIGNS_SUFFIX)
            if isinstance(module, Mapping)
            else getattr(module, HADAMARD_SIGNS_SUFFIX, None)
        )
        if isinstance(existing, mx.array):
            resolved = existing
    if resolved is None:
        return mx.ones((in_dims,), dtype=_resolve_signs_dtype(signs_dtype))
    if not isinstance(resolved, mx.array):
        raise TypeError(
            f"Expected mx.array for {HADAMARD_SIGNS_SUFFIX}, got {type(resolved).__name__}"
        )
    if resolved.ndim != 1 or int(resolved.shape[0]) != in_dims:
        raise ValueError(
            f"Expected {HADAMARD_SIGNS_SUFFIX} shape ({in_dims},), got {tuple(resolved.shape)}"
        )
    return resolved


def _init_rotated_quantized_attrs(
    dst: nn.Module,
    module: nn.Module,
    *,
    expected_ndim: int,
    block_size: int,
    signs: mx.array | None,
    sign_mode: str,
    signs_dtype: str | mx.Dtype,
    use_metal: bool,
) -> None:
    cls_name = type(dst).__name__
    weight = module.get("weight") if isinstance(module, Mapping) else getattr(module, "weight", None)
    scales = module.get("scales") if isinstance(module, Mapping) else getattr(module, "scales", None)
    if not isinstance(weight, mx.array) or not isinstance(scales, mx.array):
        raise TypeError(
            f"{cls_name} requires a quantized module with mx.array weight and scales, "
            f"got {type(module).__name__}"
        )
    if not hasattr(module, "group_size") or not hasattr(module, "bits"):
        raise TypeError(
            f"{cls_name} requires group_size and bits attributes on {type(module).__name__}"
        )
    group_size = int(module.group_size)
    bits = int(module.bits)
    mode = str(getattr(module, "mode", "affine"))
    in_dims = _resolve_quantized_in_dims(
        weight,
        scales,
        bits=bits,
        group_size=group_size,
        expected_ndim=expected_ndim,
        cls_name=cls_name,
    )
    biases = module.get("biases") if isinstance(module, Mapping) else getattr(module, "biases", None)
    if mode == "affine" and not isinstance(biases, mx.array):
        raise ValueError(f"{cls_name} with mode='affine' requires an mx.array biases tensor")
    if biases is not None:
        if not isinstance(biases, mx.array):
            raise TypeError(f"{cls_name} expected mx.array biases, got {type(biases).__name__}")
        if biases.shape != scales.shape:
            raise ValueError(
                f"{cls_name} biases shape {tuple(biases.shape)} != scales shape {tuple(scales.shape)}"
            )
    b_size = _validate_block_size(block_size)
    s_mode = _validate_sign_mode(sign_mode)
    in_signs = _resolve_or_alloc_signs(module, in_dims, b_size, signs, signs_dtype)

    dst.weight = weight
    dst.scales = scales
    dst.biases = biases
    bias = module.get("bias") if isinstance(module, Mapping) else getattr(module, "bias", None)
    if bias is not None:
        if not isinstance(bias, mx.array):
            raise TypeError(f"{cls_name} expected mx.array bias, got {type(bias).__name__}")
        if tuple(bias.shape) != tuple(weight.shape[:-1]):
            raise ValueError(
                f"{cls_name} bias shape {tuple(bias.shape)} != expected {tuple(weight.shape[:-1])}"
            )
        dst.bias = bias
    dst.hadamard_in_signs = in_signs
    dst.group_size = group_size
    dst.bits = bits
    dst.mode = mode
    dst.block_size = b_size
    dst.sign_mode = s_mode
    dst.use_metal = bool(use_metal)
    dst.freeze()


class HadamardRotatedQuantizedLinear(nn.Module):
    """Input-rotated quantized linear layer matching ``forge_split_h32`` packs.

    Stores ``weight``, ``scales``, ``biases``, optional ``bias``, and
    ``hadamard_in_signs`` directly as top-level parameters so checkpoint keys
    (``<path>.{weight,scales,biases,hadamard_in_signs}``) load with
    ``strict=True`` and zero renaming.

    Intentionally does NOT subclass ``nn.QuantizedLinear`` and omits
    ``to_quantized`` so ``nn.quantize`` passes and ``isinstance(...,
    nn.QuantizedLinear)`` unrotated fast paths (such as prefill DQ-GEMM and
    ``DenseMLP`` verify GEMV) cannot silently bypass input rotation.

    Mathematical note: for every supported ``sign_mode`` (``"sandwich"``,
    ``"pre"``, ``"post"``), the operator ``Q`` applied by ``fwht_block`` is
    orthogonal (``Q^T Q = I``). Rotating ``x`` with the SAME ``sign_mode`` used
    by ``hadamard_quantize_affine`` preserves inner products:
    ``<Q x, Q w> = x^T Q^T Q w = <x, w>``.

    Caller note for ``qwen4_exp._linear``: the opt-in S-Mode 4-bit NAX verify
    branch duck-types ``hasattr(module, "weight")`` without checking
    ``isinstance(module, nn.QuantizedLinear)``; guard it with
    ``not hasattr(module, "hadamard_in_signs")`` when serving rotated packs.
    """

    def __init__(
        self,
        module: nn.Module,
        block_size: int = 32,
        signs: mx.array | None = None,
        *,
        sign_mode: str = "sandwich",
        signs_dtype: str | mx.Dtype = mx.int8,
        use_metal: bool = True,
    ) -> None:
        super().__init__()
        _init_rotated_quantized_attrs(
            self,
            module,
            expected_ndim=2,
            block_size=block_size,
            signs=signs,
            sign_mode=sign_mode,
            signs_dtype=signs_dtype,
            use_metal=use_metal,
        )

    @property
    def input_dims(self) -> int:
        return int(self["scales"].shape[1]) * self.group_size

    @property
    def output_dims(self) -> int:
        return int(self["weight"].shape[0])

    def __call__(self, x: mx.array) -> mx.array:
        x_rot = fwht_block(
            x,
            self.block_size,
            self["hadamard_in_signs"],
            sign_mode=self.sign_mode,
            use_metal=self.use_metal,
        )
        out = mx.quantized_matmul(
            x_rot,
            self["weight"],
            scales=self["scales"],
            biases=self.get("biases"),
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        if "bias" in self:
            out = out + self["bias"]
        return out

    def _extra_repr(self) -> str:
        return (
            f"input_dims={self.input_dims}, output_dims={self.output_dims}, "
            f"bias={'bias' in self}, group_size={self.group_size}, "
            f"bits={self.bits}, mode={self.mode}, "
            f"block_size={self.block_size}, sign_mode={self.sign_mode}"
        )


class HadamardRotatedSwitchQuantizedLinear(nn.Module):
    """Input-rotated quantized MoE switch linear matching ``QuantizedSwitchLinear``.

    Matches ``mlx_lm.models.switch_layers.QuantizedSwitchLinear.__call__``
    (``(x, indices, sorted_indices=False)``), applying ``fwht_block`` along
    axis ``-1`` of ``x`` before ``mx.gather_qmm`` (and optional expert bias).
    Stores ``weight`` (``[E, out, in_packed]``), ``scales``, ``biases``,
    optional ``bias`` (``[E, out]``), and ``hadamard_in_signs`` (``[in]``)
    directly as top-level parameters so ``load_weights(..., strict=True)``
    matches ``forge_split_h32`` safetensors keys with zero renaming and no
    stale inner-module buffer retention.

    Intentionally does NOT subclass ``QuantizedSwitchLinear`` and omits
    ``to_quantized``.

    IMPORTANT integration warning for ``mtplx/models/qwen4_exp.py``:
    When ``has_active_hadamard_modules(config)`` is ``True``, callers MUST
    disable unrotated fused shortcuts that read ``.weight/.scales/.biases``
    directly and bypass ``switch_mlp.__call__``:
    1. ``SparseMoeBlock._v3_affine_panel_projections`` (DEFAULT ON via
       ``MTPLX_V3_MOE_PANEL=1``) duck-types ``switch_mlp.{gate,up,down_proj}``
       attributes without checking ``isinstance`` or ``hadamard_in_signs``.
       Guard it on ``not hasattr(proj, "hadamard_in_signs")`` (or set
       ``MTPLX_V3_MOE_PANEL=0``).
    2. Sanitize-time row concatenation (``_fuse_gate_up_sanitize``,
       ``_fuse_gdn_in_proj_sanitize``, ``_fuse_qsa_qkv_sanitize``) merges
       projections that carry distinct per-module ``hadamard_in_signs`` seeds
       and drops per-projection keys. Skip them when ``hadamard.modules`` is
       non-empty (which also disables ``_FusedGateUpSwitchGLU``-gated
       ``moe_glu_decode``, ``moe_glu_verify``, and prefill combine shortcuts).
    3. Stage-3/grouped MoE patches (``_mtplx_moe_grouped_verify``,
       ``moe_rows``, ``moe_shared``, ``expert_block``) read ``down_proj``
       weights directly; skip installing them on rotated MoE blocks.
    """

    def __init__(
        self,
        module: nn.Module,
        block_size: int = 32,
        signs: mx.array | None = None,
        *,
        sign_mode: str = "sandwich",
        signs_dtype: str | mx.Dtype = mx.int8,
        use_metal: bool = True,
    ) -> None:
        super().__init__()
        _init_rotated_quantized_attrs(
            self,
            module,
            expected_ndim=3,
            block_size=block_size,
            signs=signs,
            sign_mode=sign_mode,
            signs_dtype=signs_dtype,
            use_metal=use_metal,
        )

    @property
    def input_dims(self) -> int:
        return int(self["scales"].shape[2]) * self.group_size

    @property
    def output_dims(self) -> int:
        return int(self["weight"].shape[1])

    @property
    def num_experts(self) -> int:
        return int(self["weight"].shape[0])

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        sorted_indices: bool = False,
    ) -> mx.array:
        x_rot = fwht_block(
            x,
            self.block_size,
            self["hadamard_in_signs"],
            sign_mode=self.sign_mode,
            use_metal=self.use_metal,
        )
        out = moe_sorted_gather.gather_qmm(
            x_rot,
            self["weight"],
            self["scales"],
            self.get("biases"),
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            sorted_indices=sorted_indices,
        )
        if "bias" in self:
            out = out + mx.expand_dims(self["bias"][indices], -2)
        return out

    def _extra_repr(self) -> str:
        return (
            f"input_dims={self.input_dims}, output_dims={self.output_dims}, "
            f"num_experts={self.num_experts}, bias={'bias' in self}, "
            f"group_size={self.group_size}, bits={self.bits}, mode={self.mode}, "
            f"block_size={self.block_size}, sign_mode={self.sign_mode}"
        )


def _is_split_vocab_module(module: Any) -> bool:
    if type(module).__name__ in ("SplitPrecisionEmbedding", "SplitPrecisionLMHead"):
        return True
    try:
        from mtplx.kernels.split_lm_head import (
            SplitPrecisionEmbedding,
            SplitPrecisionLMHead,
        )
    except Exception:
        return False
    return isinstance(module, (SplitPrecisionEmbedding, SplitPrecisionLMHead))


def _is_quantized_switch_linear(module: Any) -> bool:
    try:
        from mlx_lm.models.switch_layers import QuantizedSwitchLinear
    except Exception:
        QuantizedSwitchLinear = None  # type: ignore[assignment]
    if QuantizedSwitchLinear is not None and isinstance(module, QuantizedSwitchLinear):
        return True
    if isinstance(module, nn.Module) and not isinstance(
        module,
        (
            nn.QuantizedLinear,
            HadamardRotatedQuantizedLinear,
            HadamardRotatedSwitchQuantizedLinear,
        ),
    ):
        w = module.get("weight")
        s = module.get("scales")
        if (
            isinstance(w, mx.array)
            and isinstance(s, mx.array)
            and w.ndim == 3
            and s.ndim == 3
            and hasattr(module, "group_size")
            and hasattr(module, "bits")
        ):
            return True
    return False


def _lookup_module_slot(root: Any, dotted_path: str) -> tuple[Any, str | int, Any] | None:
    if not dotted_path:
        return None
    parts = dotted_path.split(".")
    parent: Any = root
    for seg in parts[:-1]:
        if seg.isdigit():
            idx = int(seg)
            if isinstance(parent, (list, tuple)) and 0 <= idx < len(parent):
                parent = parent[idx]
            elif isinstance(parent, Mapping) and seg in parent:
                parent = parent[seg]
            else:
                return None
        elif isinstance(parent, Mapping) and seg in parent:
            parent = parent[seg]
        elif hasattr(parent, seg):
            parent = getattr(parent, seg)
        else:
            return None
    leaf = parts[-1]
    if leaf.isdigit():
        idx = int(leaf)
        if isinstance(parent, list) and 0 <= idx < len(parent):
            return parent, idx, parent[idx]
        if isinstance(parent, Mapping) and leaf in parent:
            return parent, leaf, parent[leaf]
        return None
    if isinstance(parent, Mapping) and leaf in parent:
        return parent, leaf, parent[leaf]
    if hasattr(parent, leaf):
        return parent, leaf, getattr(parent, leaf)
    return None


def _resolve_module_slot(root: nn.Module, raw_path: str) -> tuple[Any, str | int, Any] | None:
    slot = _lookup_module_slot(root, raw_path)
    if slot is not None:
        return slot
    prefix = "language_model."
    if raw_path.startswith(prefix):
        return _lookup_module_slot(root, raw_path[len(prefix) :])
    if hasattr(root, "language_model"):
        return _lookup_module_slot(root, f"{prefix}{raw_path}")
    return None


def _set_module_slot(parent: Any, leaf_key: str | int, value: nn.Module) -> None:
    if isinstance(leaf_key, int):
        parent[leaf_key] = value
    elif isinstance(parent, nn.Module):
        setattr(parent, leaf_key, value)
    elif isinstance(parent, dict):
        parent[leaf_key] = value
    else:
        setattr(parent, leaf_key, value)


def _extract_hadamard_cfg(config: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if not isinstance(config, Mapping):
        return None
    top = config.get("hadamard")
    if isinstance(top, Mapping):
        return top
    text_cfg = config.get("text_config")
    if isinstance(text_cfg, Mapping) and isinstance(text_cfg.get("hadamard"), Mapping):
        return text_cfg["hadamard"]
    if "modules" in config and "model_type" not in config:
        return config
    return None


def has_active_hadamard_modules(config: Mapping[str, Any] | None) -> bool:
    """Return ``True`` when ``config`` enables at least one rotated module.

    Accepts either a full ``config.json`` mapping (checking top-level
    ``hadamard`` and ``text_config.hadamard``) or a bare ``hadamard`` sub-dict.
    Returns ``False`` when absent, disabled, or when only ``split_vocab`` tables
    are rotated (empty ``modules``), giving zero overhead on unrotated packs.
    """
    hadamard_cfg = _extract_hadamard_cfg(config)
    if not hadamard_cfg or hadamard_cfg.get("enabled") is False:
        return False
    modules_cfg = hadamard_cfg.get("modules")
    if not isinstance(modules_cfg, Mapping) or not modules_cfg:
        return False
    return any(
        isinstance(entry, Mapping) and int(entry.get("block_size", 0) or 0) > 0
        for entry in modules_cfg.values()
    )


def install_hadamard_wrappers(
    model: nn.Module,
    hadamard_cfg: Mapping[str, Any] | None,
    *,
    strict: bool = True,
    use_metal: bool = True,
) -> dict[str, int]:
    """Wrap rotated quantized linear and switch-linear modules in place.

    Expects ``model`` to already be quantized (e.g. via ``nn.quantize``).
    Consumes the exact ``config.json["hadamard"]`` schema emitted by
    ``mtplx.commands.forge_split_h32``:

    - ``enabled`` (bool; ``False`` is a no-op)
    - ``sign_mode`` (default ``"sandwich"``; overridable per module)
    - ``signs_dtype`` (default ``"int8"``; overridable per module)
    - ``signs_suffix`` (must be ``"hadamard_in_signs"``)
    - ``modules`` (``{dotted_path: {"axis": "in", "block_size": 32, ...}}``)

    Handles optional ``language_model.`` prefixes in either direction so both
    ``Model`` and bare ``TextModel`` instances resolve cleanly. Skips
    ``SplitPrecisionEmbedding`` and ``SplitPrecisionLMHead`` (which already own
    their ``hot_signs`` / ``cold_signs``). Idempotent if re-called with the
    same ``(block_size, sign_mode)``; raises ``ValueError`` on mismatch.

    Returns ``{"installed": n, "linear": n_lin, "switch": n_sw,
    "skipped_split_vocab": n_sv}``.
    """
    counts = {"installed": 0, "linear": 0, "switch": 0, "skipped_split_vocab": 0}
    if not hadamard_cfg:
        return counts
    if not isinstance(hadamard_cfg, Mapping):
        raise TypeError(
            f"Expected hadamard_cfg mapping or None, got {type(hadamard_cfg).__name__}"
        )
    if hadamard_cfg.get("enabled") is False:
        return counts
    modules_cfg = hadamard_cfg.get("modules")
    if not modules_cfg:
        return counts
    if not isinstance(modules_cfg, Mapping):
        raise TypeError(
            f"Expected hadamard_cfg['modules'] mapping, got {type(modules_cfg).__name__}"
        )

    signs_suffix = str(hadamard_cfg.get("signs_suffix", HADAMARD_SIGNS_SUFFIX))
    if signs_suffix != HADAMARD_SIGNS_SUFFIX:
        raise ValueError(
            f"Unsupported hadamard signs_suffix={signs_suffix!r}; "
            f"expected {HADAMARD_SIGNS_SUFFIX!r}"
        )
    default_sign_mode = _validate_sign_mode(str(hadamard_cfg.get("sign_mode", "sandwich")))
    default_signs_dtype = _resolve_signs_dtype(hadamard_cfg.get("signs_dtype", "int8"))

    for raw_path, entry in modules_cfg.items():
        if not isinstance(entry, Mapping):
            raise TypeError(
                f"Expected mapping for hadamard module {raw_path!r}, got {type(entry).__name__}"
            )
        slot = _resolve_module_slot(model, str(raw_path))
        if slot is None:
            if strict:
                raise KeyError(f"Hadamard rotated module {raw_path!r} not found in model")
            continue
        parent, leaf_key, target = slot
        if _is_split_vocab_module(target):
            counts["skipped_split_vocab"] += 1
            continue

        axis = str(entry.get("axis", "in"))
        if axis != "in":
            raise ValueError(
                f"Unsupported Hadamard rotation axis={axis!r} for {raw_path!r}; "
                "only 'in' is supported"
            )
        raw_block = entry.get("block_size")
        if raw_block is None:
            raise ValueError(f"Missing block_size in hadamard metadata for {raw_path!r}")
        block_size = int(raw_block)
        if block_size == 0:
            continue
        block_size = _validate_block_size(block_size)
        mod_sign_mode = _validate_sign_mode(str(entry.get("sign_mode", default_sign_mode)))
        mod_signs_dtype = _resolve_signs_dtype(entry.get("signs_dtype", default_signs_dtype))

        if isinstance(
            target,
            (HadamardRotatedQuantizedLinear, HadamardRotatedSwitchQuantizedLinear),
        ):
            if target.block_size != block_size or target.sign_mode != mod_sign_mode:
                raise ValueError(
                    f"Hadamard module {raw_path!r} already wrapped with "
                    f"block_size={target.block_size}, sign_mode={target.sign_mode!r}; "
                    f"got block_size={block_size}, sign_mode={mod_sign_mode!r}"
                )
            continue

        if isinstance(target, nn.QuantizedLinear):
            wrapper: nn.Module = HadamardRotatedQuantizedLinear(
                target,
                block_size=block_size,
                sign_mode=mod_sign_mode,
                signs_dtype=mod_signs_dtype,
                use_metal=use_metal,
            )
            _set_module_slot(parent, leaf_key, wrapper)
            counts["linear"] += 1
            counts["installed"] += 1
        elif _is_quantized_switch_linear(target):
            wrapper = HadamardRotatedSwitchQuantizedLinear(
                target,
                block_size=block_size,
                sign_mode=mod_sign_mode,
                signs_dtype=mod_signs_dtype,
                use_metal=use_metal,
            )
            _set_module_slot(parent, leaf_key, wrapper)
            counts["switch"] += 1
            counts["installed"] += 1
        elif strict:
            raise TypeError(
                f"Hadamard module {raw_path!r} has unsupported type {type(target).__name__}; "
                "quantize the model before install_hadamard_wrappers() and disable "
                "sanitize-time unrotated projection fusion"
            )

    return counts


def load_hadamard_pack_compat(
    model: nn.Module,
    weights: Mapping[str, mx.array] | Sequence[tuple[str, mx.array]],
    config: Mapping[str, Any] | None,
    *,
    strict: bool = True,
    use_metal: bool = True,
) -> dict[str, int]:
    """Install Hadamard wrappers (when declared in ``config``) and load weights.

    Helper for eval harnesses and model loaders that already ran ``nn.quantize``
    on ``model``. Zero overhead on unrotated packs (returns all-zero counts and
    calls ``model.load_weights(..., strict=strict)`` directly).

    Minimal ``Model.load_weights`` wiring (works with stock ``mlx_lm.load_model``)::

        def load_weights(self, file_or_weights, strict: bool = True):
            if has_active_hadamard_modules(self.args.hadamard):
                install_hadamard_wrappers(self, self.args.hadamard, strict=strict)
            return super().load_weights(file_or_weights, strict=strict)
    """
    hadamard_cfg = _extract_hadamard_cfg(config)
    summary = install_hadamard_wrappers(
        model,
        hadamard_cfg,
        strict=strict,
        use_metal=use_metal,
    )
    items = list(weights.items()) if isinstance(weights, Mapping) else list(weights)
    model.load_weights(items, strict=strict)
    return summary


__all__ = [
    "DEFAULT_SHRINKS",
    "HADAMARD_SIGNS_SUFFIX",
    "HadamardQuantResult",
    "HadamardRotatedQuantizedLinear",
    "HadamardRotatedSwitchQuantizedLinear",
    "M1_THREADGROUP_LIMIT",
    "SUPPORTED_BLOCK_SIZES",
    "SUPPORTED_QUANT_BITS",
    "SUPPORTED_SIGN_MODES",
    "affine_wls_quantize",
    "fwht32_pair",
    "fwht_block",
    "fwht_block_mlx",
    "fwht_threadgroup_size",
    "hadamard_dequantize_affine",
    "hadamard_quantize_affine",
    "has_active_hadamard_modules",
    "install_hadamard_wrappers",
    "inverse_sign_mode",
    "load_hadamard_pack_compat",
    "make_incoherence_signs",
    "pack_affine_codes",
    "rotate_diagonal_imatrix",
]
