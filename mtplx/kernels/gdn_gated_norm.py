"""The sigmoid output gate of Flash-Next's GDN norm as one elementwise kernel.

``SigmoidRMSNormGated`` finishes every GDN layer with

    g = sigmoid(gate.astype(float32))
    y = (g * x.astype(float32)).astype(bfloat16)     # x = rms_norm(out)

which at prefill width is five passes over ``[rows, 48, 128]`` tensors, three
of them float32.  This kernel does the gate in one pass.  ``gate`` is bf16, so
its float32 sigmoid takes only 65,536 distinct values: they come from a table
the installed MLX computed with its own ``mx.sigmoid`` (so JIT and metallib
transcendentals can never disagree), and the product and the bf16 round are
the stock ones.  The result is bit-identical to the stock expression
(tests/test_gdn_gated_norm.py).

Every GPU generation: the kernel is plain SIMD (a table read, one float
multiply, 256-thread groups) with no tensor units, so it runs on M1 to M5, but
only an M5 has measured it.  The load-time self-check
(``mtplx.kernel_selfcheck``, lane ``qwen4_gdn_gated_norm``) compares its bits
with the stock expression on this GPU and turns it off for the process on any
difference or a build or launch failure.
"""

from __future__ import annotations

import os
import struct
from functools import lru_cache

import mlx.core as mx

from ..kernel_selfcheck import lane_disabled

ENV = "MTPLX_QWEN4_GDN_GATED_NORM"
LANE = "qwen4_gdn_gated_norm"

_GATE_DTYPES = (mx.bfloat16, mx.float16)

_SOURCE = """
    const uint i = thread_position_in_grid.x;
    const float g = sigmoid_table[as_type<ushort>(gate[i])];
    out[i] = OutT(g * float(x[i]));
"""

_RMS_NORM_GATED_SOURCE = """
    const uint lane = thread_position_in_threadgroup.x;
    const uint vec_idx = thread_position_in_grid.y;
    const uint n_vecs = uint(x_shape[0]);
    if (vec_idx >= n_vecs) {
        return;
    }
    const size_t base = size_t(vec_idx) * size_t(HEAD_DIM);
    const float eps = as_type<float>(uint(EPS_BITS));

    if constexpr (HEAD_DIM == 128) {
        float fx[4];
        float ss = 0.0f;
        const uint j0 = lane * 4u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float v = float(x[base + j0 + k]);
            fx[k] = v;
            ss += v * v;
        }
        const float inv_rms = metal::precise::rsqrt(simd_sum(ss) / float(HEAD_DIM) + eps);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint j = j0 + k;
            const float g = gate_table[as_type<ushort>(gate[base + j])];
            const float normed = float(NormT(fx[k] * inv_rms) * NormT(weight[j]));
            out[base + j] = OutT(g * normed);
        }
    } else {
        // Match stock MLX single-row rms_norm reduction order for general Dv
        // (e.g. Dv=64, 96, 192, 256, 512): virtual lanes of 4 consecutive
        // elements summed in order, simd_sum per 32 virtual lanes (128 elems),
        // then simd_sum over the virtual-simdgroup partial sums, followed by
        // IEEE division by HEAD_DIM and precise rsqrt.
        constexpr uint n_chunks = (uint(HEAD_DIM) + 3u) / 4u;
        constexpr uint n_sg = (n_chunks + 31u) / 32u;
        float sg_acc = 0.0f;
        for (uint sg = 0u; sg < n_sg; ++sg) {
            const uint j0 = (sg * 32u + lane) * 4u;
            float local_ss = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const uint j = j0 + k;
                if (j < uint(HEAD_DIM)) {
                    const float v = float(x[base + j]);
                    local_ss += v * v;
                }
            }
            const float sg_sum = simd_sum(local_ss);
            if (n_sg <= 32u) {
                if (lane == sg) {
                    sg_acc = sg_sum;
                }
            } else {
                sg_acc += (lane == 0u ? sg_sum : 0.0f);
            }
        }
        const float total_ss = simd_sum(sg_acc);
        const float inv_rms = metal::precise::rsqrt(total_ss / float(HEAD_DIM) + eps);
        for (uint sg = 0u; sg < n_sg; ++sg) {
            const uint j0 = (sg * 32u + lane) * 4u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const uint j = j0 + k;
                if (j < uint(HEAD_DIM)) {
                    const float v = float(x[base + j]);
                    const float g = gate_table[as_type<ushort>(gate[base + j])];
                    const float normed = float(NormT(v * inv_rms) * NormT(weight[j]));
                    out[base + j] = OutT(g * normed);
                }
            }
        }
    }
"""


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


@lru_cache(maxsize=2)
def _sigmoid_table_for(dtype: mx.Dtype) -> mx.array:
    if dtype not in _GATE_DTYPES:
        raise ValueError(f"sigmoid_table supports bf16 and fp16, got {dtype}")
    bits = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16)
    table = mx.sigmoid(bits.view(dtype).astype(mx.float32))
    mx.eval(table)
    return table


def sigmoid_table(dtype: mx.Dtype | None = None) -> mx.array:
    """``sigmoid(float32(b))`` for every 16-bit bit pattern ``b`` (bf16 or fp16), by the installed MLX."""
    from mtplx.kernels import gdn_conv_norm

    resolved = gdn_conv_norm.default_gdn_probe_dtype() if dtype is None else dtype
    return _sigmoid_table_for(resolved)


sigmoid_table.cache_clear = _sigmoid_table_for.cache_clear  # type: ignore[attr-defined]
sigmoid_table.cache_info = _sigmoid_table_for.cache_info  # type: ignore[attr-defined]


@lru_cache(maxsize=2)
def _silu_table_for(dtype: mx.Dtype) -> mx.array:
    if dtype not in _GATE_DTYPES:
        raise ValueError(f"silu_table supports bf16 and fp16, got {dtype}")
    import mlx.nn as nn

    bits = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16)
    table = nn.silu(bits.view(dtype).astype(mx.float32))
    mx.eval(table)
    return table


def silu_table(dtype: mx.Dtype | None = None) -> mx.array:
    """``silu(float32(b))`` for every 16-bit bit pattern ``b`` (bf16 or fp16), by the installed MLX."""
    from mtplx.kernels import gdn_conv_norm

    resolved = gdn_conv_norm.default_gdn_probe_dtype() if dtype is None else dtype
    return _silu_table_for(resolved)


silu_table.cache_clear = _silu_table_for.cache_clear  # type: ignore[attr-defined]
silu_table.cache_info = _silu_table_for.cache_info  # type: ignore[attr-defined]


@lru_cache(maxsize=4)
def _kernel():
    return mx.fast.metal_kernel(
        name="mtplx_gdn_sigmoid_gate",
        input_names=["x", "gate", "sigmoid_table"],
        output_names=["out"],
        source=_SOURCE,
    )


@lru_cache(maxsize=4)
def _rms_norm_gated_raw_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_gdn_rms_norm_gated",
        input_names=["x", "weight", "gate", "gate_table"],
        output_names=["out"],
        header="#include <metal_stdlib>\n#include <metal_simdgroup>\nusing namespace metal;\n",
        source=_RMS_NORM_GATED_SOURCE,
        ensure_row_contiguous=True,
    )


def _rms_norm_gated_kernel():
    return _rms_norm_gated_raw_kernel()


_RMS_NORM_GATED_VERIFIED: dict[tuple[mx.Dtype, int], bool] = {}


def reset_selfcheck_for_tests() -> None:
    """Clear cached per-(dtype, head_dim) bitwise self-check verdicts."""
    _RMS_NORM_GATED_VERIFIED.clear()


def _probe_rms_norm_gated_bitwise(
    dtype: mx.Dtype,
    head_dim: int,
    *,
    kernel=None,
) -> bool:
    """Run a tiny synthetic bitwise check of ``rms_norm_gated`` against stock MLX."""
    if dtype not in _GATE_DTYPES or head_dim <= 0:
        return False
    if not mx.metal.is_available():
        return False
    try:
        if mx.default_device() != mx.gpu:
            return False
    except Exception:
        return False

    import mlx.nn as nn

    kern = _rms_norm_gated_raw_kernel() if kernel is None else kernel
    try:
        rows, heads = 32, 2
        keys = mx.random.split(mx.random.key(3100 + int(head_dim)), 4)
        x = (mx.random.normal((1, rows, heads, head_dim), key=keys[0]) * 1.5).astype(dtype)
        # Non-contiguous sliced gate view matching production GDN projection layout.
        wide_gate = (
            mx.random.normal((1, rows, heads * head_dim + 32), key=keys[1]) * 2.5
        ).astype(dtype)
        gate = wide_gate[..., 16 : 16 + heads * head_dim].reshape(1, rows, heads, head_dim)
        eps = 1e-6
        n_vecs = rows * heads
        for w_dtype, w_key in ((dtype, keys[2]), (mx.float32, keys[3])):
            weight = (1.0 + 0.1 * mx.random.normal((head_dim,), key=w_key)).astype(w_dtype)
            rn = mx.fast.rms_norm(x, weight, eps)
            norm_dtype = mx.float32 if (x.dtype == mx.float32 or weight.dtype == mx.float32) else dtype
            for activation, table in (("sigmoid", sigmoid_table(dtype)), ("silu", silu_table(dtype))):
                g = (
                    mx.sigmoid(gate.astype(mx.float32))
                    if activation == "sigmoid"
                    else nn.silu(gate.astype(mx.float32))
                )
                want = (g * rn.astype(mx.float32)).astype(dtype)
                (got,) = kern(
                    inputs=[x.reshape((n_vecs, head_dim)), weight, gate.reshape((n_vecs, head_dim)), table],
                    template=[
                        ("T", x.dtype),
                        ("WT", weight.dtype),
                        ("NormT", norm_dtype),
                        ("OutT", dtype),
                        ("HEAD_DIM", int(head_dim)),
                        ("EPS_BITS", _f32_bits(eps)),
                    ],
                    grid=(32, n_vecs, 1),
                    threadgroup=(32, 2, 1),
                    output_shapes=[x.shape],
                    output_dtypes=[dtype],
                )
                same = mx.array_equal(mx.view(got, mx.uint16), mx.view(want, mx.uint16))
                mx.eval(same)
                if not bool(same.item()):
                    return False
        return True
    except Exception:
        return False


def selfcheck_rms_norm_gated(
    *,
    dtypes: tuple[mx.Dtype, ...] = _GATE_DTYPES,
    head_dims: tuple[int, ...] = (64, 128, 256),
    force: bool = False,
    kernel=None,
) -> dict[tuple[mx.Dtype, int], bool]:
    """Load-time bitwise self-check for ``rms_norm_gated`` across dtypes and head dims."""
    results: dict[tuple[mx.Dtype, int], bool] = {}
    for dt in dtypes:
        for dv in head_dims:
            key = (dt, int(dv))
            if force or key not in _RMS_NORM_GATED_VERIFIED or kernel is not None:
                ok = _probe_rms_norm_gated_bitwise(dt, int(dv), kernel=kernel)
                _RMS_NORM_GATED_VERIFIED[key] = ok
            results[key] = bool(_RMS_NORM_GATED_VERIFIED[key])
    return results


def _ensure_rms_norm_gated_verified(dtype: mx.Dtype, head_dim: int) -> bool:
    key = (dtype, int(head_dim))
    verdict = _RMS_NORM_GATED_VERIFIED.get(key)
    if verdict is not None:
        return verdict
    from ..compile_state import in_compiled_step_body

    if in_compiled_step_body():
        return False
    ok = _probe_rms_norm_gated_bitwise(dtype, int(head_dim))
    _RMS_NORM_GATED_VERIFIED[key] = ok
    return ok


def switched_on() -> bool:
    """The user's switch alone (default on)."""

    raw = (os.environ.get(ENV) or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def enabled() -> bool:
    """Switched on, and not turned off by the load-time self-check on this GPU."""

    return switched_on() and not lane_disabled(LANE)


def gated_eligible(x: mx.array, gate: mx.array) -> bool:
    if gate.dtype not in _GATE_DTYPES or x.dtype not in (gate.dtype, mx.float32):
        return False
    if tuple(x.shape) != tuple(gate.shape) or x.size == 0:
        return False
    if not mx.metal.is_available():
        return False
    try:
        return mx.default_device() == mx.gpu
    except Exception:
        return False


def sigmoid_gate(x: mx.array, gate: mx.array) -> mx.array:
    """``(sigmoid(gate.astype(f32)) * x.astype(f32)).astype(gate.dtype)`` in one pass."""

    out_dtype = gate.dtype
    (out,) = _kernel()(
        inputs=[x, gate, sigmoid_table(out_dtype)],
        template=[("T", x.dtype), ("OutT", out_dtype)],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[out_dtype],
    )
    return out


def silu_gate(x: mx.array, gate: mx.array) -> mx.array:
    """``(silu(gate.astype(f32)) * x.astype(f32)).astype(gate.dtype)`` in one pass."""

    out_dtype = gate.dtype
    (out,) = _kernel()(
        inputs=[x, gate, silu_table(out_dtype)],
        template=[("T", x.dtype), ("OutT", out_dtype)],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[out_dtype],
    )
    return out


def rms_norm_gated_eligible(x: mx.array, weight: mx.array, gate: mx.array) -> bool:
    """True when ``rms_norm_gated`` can fuse RMSNorm + sigmoid/silu gate in one pass."""

    if gate.dtype not in _GATE_DTYPES:
        return False
    if x.dtype not in (gate.dtype, mx.float32):
        return False
    if weight.dtype not in (gate.dtype, mx.float32):
        return False
    if x.ndim < 2 or tuple(x.shape) != tuple(gate.shape) or x.size == 0:
        return False
    head_dim = int(x.shape[-1])
    if head_dim <= 0 or weight.ndim != 1 or int(weight.shape[0]) != head_dim:
        return False
    if not mx.metal.is_available():
        return False
    try:
        if mx.default_device() != mx.gpu:
            return False
    except Exception:
        return False
    return _ensure_rms_norm_gated_verified(gate.dtype, head_dim)


def rms_norm_gated(
    x: mx.array,
    weight: mx.array,
    gate: mx.array,
    *,
    eps: float = 1e-6,
    activation: str = "sigmoid",
) -> mx.array:
    """Single-pass fused ``RMSNorm(x, weight, eps) * act(gate)`` (BF16 & FP16, M1-M5).

    One 32-lane simdgroup processes each ``(row, head)`` vector over ``Dv``
    (vectorized register fast path for ``Dv == 128``), using ``threadgroup=(32, 2, 1)``
    (2 rows/TG, 64 threads <= 512) at prefill widths (``rows >= 32``) and
    ``threadgroup=(32, 1, 1)`` otherwise.
    """

    out_dtype = gate.dtype
    if out_dtype not in _GATE_DTYPES:
        raise ValueError(f"rms_norm_gated supports bf16 and fp16 gates, got {out_dtype}")
    act = str(activation or "sigmoid").strip().lower()
    if act == "sigmoid":
        table = sigmoid_table(out_dtype)
    elif act in ("silu", "swish"):
        table = silu_table(out_dtype)
    else:
        raise ValueError(f"unsupported activation {activation!r}; expected 'sigmoid' or 'silu'")

    head_dim = int(x.shape[-1])
    n_vecs = int(x.size) // head_dim
    if x.ndim >= 3:
        rows = 1
        for dim in x.shape[:-2]:
            rows *= int(dim)
    else:
        rows = int(x.shape[0])
    tg_y = 2 if (rows >= 32 and n_vecs >= 2) else 1
    grid_y = ((n_vecs + tg_y - 1) // tg_y) * tg_y
    norm_dtype = mx.float32 if (x.dtype == mx.float32 or weight.dtype == mx.float32) else out_dtype

    (out,) = _rms_norm_gated_kernel()(
        inputs=[x.reshape((n_vecs, head_dim)), weight, gate.reshape((n_vecs, head_dim)), table],
        template=[
            ("T", x.dtype),
            ("WT", weight.dtype),
            ("NormT", norm_dtype),
            ("OutT", out_dtype),
            ("HEAD_DIM", head_dim),
            ("EPS_BITS", _f32_bits(eps)),
        ],
        grid=(32, grid_y, 1),
        threadgroup=(32, tg_y, 1),
        output_shapes=[x.shape],
        output_dtypes=[out_dtype],
    )
    return out
