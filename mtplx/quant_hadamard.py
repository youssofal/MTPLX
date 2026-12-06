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
from functools import lru_cache
from typing import Any

import mlx.core as mx
import numpy as np

from mtplx.kernels.hc_prefill import device_threadgroup_cap

SUPPORTED_BLOCK_SIZES: tuple[int, ...] = (32, 64, 128)
SUPPORTED_SIGN_MODES: tuple[str, ...] = ("sandwich", "pre", "post")
SUPPORTED_QUANT_BITS: tuple[int, ...] = (2, 3, 4, 5, 6, 8)
DEFAULT_SHRINKS: tuple[float, ...] = (1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64)
M1_THREADGROUP_LIMIT = 704
_MAX_FWHT_THREADGROUP = 256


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
        uint block_id = thread_position_in_grid.x >> 5;
        uint total_blocks = meta[0];
        if (block_id >= total_blocks) {{
            return;
        }}
        uint blocks_per_row = meta[1];
        uint lane = thread_index_in_simdgroup;
        size_t base = size_t(block_id) * size_t({block_size}) + size_t(lane);
        {chr(10).join("        " + line for line in load_lines)}
        {chr(10).join("        " + line for line in butterfly_lines)}
        {chr(10).join("        " + line for line in store_lines)}
    """

    input_names = ["x", "signs", "meta"] if has_signs else ["x", "meta"]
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
    meta = mx.array([total_blocks, blocks_per_row], dtype=mx.uint32)

    flat_x = x.reshape(num_rows, dim)
    inputs: list[Any] = [flat_x, signs, meta] if has_signs else [flat_x, meta]
    template: list[tuple[str, Any]] = [("T", x.dtype)]
    if has_signs:
        template.append(("S", signs.dtype))

    (out,) = kernel(
        inputs=inputs,
        template=template,
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[flat_x.shape],
        output_dtypes=[x.dtype],
    )
    return out.reshape(orig_shape)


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


__all__ = [
    "DEFAULT_SHRINKS",
    "HadamardQuantResult",
    "M1_THREADGROUP_LIMIT",
    "SUPPORTED_BLOCK_SIZES",
    "SUPPORTED_QUANT_BITS",
    "SUPPORTED_SIGN_MODES",
    "affine_wls_quantize",
    "fwht_block",
    "fwht_block_mlx",
    "fwht_threadgroup_size",
    "hadamard_dequantize_affine",
    "hadamard_quantize_affine",
    "inverse_sign_mode",
    "make_incoherence_signs",
    "pack_affine_codes",
    "rotate_diagonal_imatrix",
]
