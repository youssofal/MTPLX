# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""3-launch M5 NAX Hyper-Connection prefill read+mix (``MTPLX_HC_PREFILL_NAX``).

Collapses multi-stream Hyper-Connection (HC) prefill read+mix from 6+ launches
and huge ``[L, HC * H]`` ``up`` DRAM intermediates into **3 pure-Metal M5 NAX
dispatches** (with safe non-NAX fallback for M1-M4 GPUs and CPU):

1. **Launch 1 (``norm_inject``):** 128-thread (4-simdgroup) single-pass kernel
   that reads the ``HC`` residual streams once into registers (optionally
   folding a pending residual write ``x + block_out * pending_inject``),
   normalizes all streams into ``normed``, and computes per-stream
   ``block_inject_weight`` dot partials ``inj_partials [L, HC, HC]`` in the
   same pass (supporting both dense BF16/FP16 and affine Q8/Q4 inject weights).
2. **Launch 2 (``down_silu``):** Hardware M5 NAX GEMM
   (``mpp::tensor_ops::matmul2d`` with ``execution_simdgroups<4>`` on
   ``64x64`` / ``128x64`` / ``32x64`` tiles for dense weights, and the walk of
   ``prompt_mixer`` for affine Q8/Q4 weights) computing the low-rank ``down`` projection with fused ``/ HC`` scaling + exact ``SiLU``
   epilogue directly in registers into ``small [L, r]``.
3. **Launch 3 (``up_tail``):** Hardware M5 NAX GEMM
   (``mpp::tensor_ops::matmul2d`` with ``execution_simdgroups<4>`` holding
   ``64 x 32`` hidden columns across all ``HC`` streams in registers, plus
   ``prompt_mixer`` for Q8/Q4 weights) fusing
   ``sigmoid`` + stream-mix weighted mean + ``inj_partials`` reduction directly
   in the epilogue — **NEVER materializing ``[L, HC * H]`` ``up`` output to
   DRAM!**

Parameterized cleanly over:
- ``(H=2048, r=256, HC=4)`` (Qwen4-35B-A3B)
- ``(H=2560, r=320, HC=4)`` (Qwen3.8-Flash-Next)
- ``(H=5120, r=640, HC=4)`` (Qwen4 Dense)
with BF16 & FP16 weights, optional Q8/Q4 affine HC weights, ``L = 1..16384``,
with or without ``block_inject_weight``, and with or without a pending
residual write.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from threading import Lock
from typing import Any, NamedTuple

import mlx.core as mx
import mlx.nn as nn

from mtplx import nax_detect
from mtplx.kernels import prompt_mixer
from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

__all__ = [
    "ENV_SWITCH",
    "QuantWeight",
    "available",
    "enabled",
    "hc_prefill_nax",
    "hc_prefill_nax_read",
    "hc_prefill_reference",
    "stats",
    "supported",
]

ENV_SWITCH = "MTPLX_HC_PREFILL_NAX"
_OFF_VALUES = frozenset({"0", "off", "false", "no"})
_SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)
_SUPPORTED_HC = (2, 4)
_SUPPORTED_BITS = (4, 8)
_SUPPORTED_GROUPS = (32, 64, 128)
_MAX_ROWS = 16384

_LOCK = Lock()
_STATS: dict[str, int] = {
    "nax_calls": 0,
    "fallback_calls": 0,
    "dense_calls": 0,
    "quant_calls": 0,
    "pending_folded": 0,
}


def stats() -> dict[str, int]:
    """Return process-lifetime dispatch statistics for ``hc_prefill_nax``."""
    with _LOCK:
        return dict(_STATS)


def _bump(key: str) -> None:
    with _LOCK:
        _STATS[key] += 1


def enabled() -> bool:
    """Whether the 3-launch NAX HC prefill path is enabled (default ON)."""
    raw = (os.environ.get(ENV_SWITCH) or "1").strip().lower()
    return raw not in _OFF_VALUES


def available() -> bool:
    """True when Metal GPU + M5+ tensor units are available and enabled."""
    if not enabled():
        return False
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    return bool(nax_detect.nax_available())


@dataclass(frozen=True)
class QuantWeight:
    """Affine quantized linear weight bundle matching ``nn.QuantizedLinear``."""

    weight: mx.array
    scales: mx.array
    biases: mx.array
    bits: int
    group_size: int


def _extract_weight(
    proj_or_weight: Any,
    quant: QuantWeight | None = None,
) -> tuple[mx.array, mx.array | None, mx.array | None, int, int]:
    """Return ``(weight, scales, biases, bits, group_size)`` (``bits=0`` for dense)."""
    if quant is not None:
        return quant.weight, quant.scales, quant.biases, int(quant.bits), int(quant.group_size)
    if isinstance(proj_or_weight, QuantWeight):
        return (
            proj_or_weight.weight,
            proj_or_weight.scales,
            proj_or_weight.biases,
            int(proj_or_weight.bits),
            int(proj_or_weight.group_size),
        )
    if hasattr(proj_or_weight, "scales") and hasattr(proj_or_weight, "weight"):
        biases = getattr(proj_or_weight, "biases", None)
        bits = int(getattr(proj_or_weight, "bits", 0))
        gs = int(getattr(proj_or_weight, "group_size", 0))
        return proj_or_weight.weight, proj_or_weight.scales, biases, bits, gs
    if hasattr(proj_or_weight, "weight"):
        return proj_or_weight.weight, None, None, 0, 64
    return proj_or_weight, None, None, 0, 64


def _weight_shape_ok(
    w: mx.array,
    scales: mx.array | None,
    biases: mx.array | None,
    bits: int,
    gs: int,
    out_dim: int,
    in_dim: int,
    act_dtype: mx.Dtype,
) -> bool:
    if not isinstance(w, mx.array) or w.ndim != 2:
        return False
    if bits == 0:
        return (
            w.dtype == act_dtype
            and int(w.shape[0]) == out_dim
            and int(w.shape[1]) == in_dim
        )
    if bits not in _SUPPORTED_BITS or gs not in _SUPPORTED_GROUPS:
        return False
    if in_dim % gs != 0 or (in_dim * bits) % 32 != 0:
        return False
    if w.dtype != mx.uint32:
        return False
    if not isinstance(scales, mx.array) or not isinstance(biases, mx.array):
        return False
    if scales.dtype != act_dtype or biases.dtype != act_dtype:
        return False
    packed_cols = (in_dim * bits) // 32
    groups = in_dim // gs
    return (
        tuple(int(d) for d in w.shape) == (out_dim, packed_cols)
        and tuple(int(d) for d in scales.shape) == (out_dim, groups)
        and tuple(int(d) for d in biases.shape) == (out_dim, groups)
    )


def _select_dense_down_tile(rows: int, rank: int) -> tuple[int, int]:
    """Choose ``(BM, BN)`` for hardware ``execution_simdgroups<4>`` dense Launch 2."""
    bn = 64 if rank % 64 == 0 else 32
    if rows <= 512:
        return 32, bn
    if rows <= 2048:
        return 64, bn
    return 128, bn


# ---------------------------------------------------------------------------
# Pure-Metal Helpers and Kernels (3 Dispatches)
# ---------------------------------------------------------------------------

_MPP_DENSE_HEADER = _METAL["_MPP_DENSE_HEADER"]

_NORM_INJECT_HEADER = """
#include <metal_stdlib>
using namespace metal;
#define HC_L1_UNROLL _Pragma("clang loop unroll(full)")
"""

# Launch 1: 128-thread (4-simdgroup) single-pass grouped RMSNorm + optional
# pending residual write + inject dot partials.
_NORM_INJECT_SOURCE = _METAL["_NORM_INJECT_SOURCE"]

# Launch 2A (Dense BF16/FP16): Hardware execution_simdgroups<4> matmul2d(BM, BN, dynamic)
# with fused /HC scaling + exact SiLU directly in cooperative tensor registers.
_DOWN_SILU_DENSE_SOURCE = _METAL["_DOWN_SILU_DENSE_SOURCE"]

# Launch 3A (Dense BF16/FP16): Hardware execution_simdgroups<4> matmul2d(64, 32, dynamic)
# streaming all HC streams through cooperative tensor registers, fusing sigmoid + stream-mix
# weighted mean + inject reduce directly in the epilogue (NEVER writing [L, HC*H] up to DRAM).
_UP_TAIL_DENSE_SOURCE = _METAL["_UP_TAIL_DENSE_SOURCE"]

@lru_cache(maxsize=2)
def _norm_inject_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_hc_prefill_nax_norm_inject",
        input_names=[
            "x",
            "norm_w",
            "eps_buf",
            "pending_block_out",
            "pending_inject",
            "inj_w",
            "inj_scales",
            "inj_biases",
        ],
        output_names=["normed_out", "inj_partials", "stream_out"],
        header=_NORM_INJECT_HEADER,
        source=_NORM_INJECT_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=2)
def _down_silu_dense_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_hc_prefill_nax_down_silu_dense",
        input_names=["normed", "down_w"],
        output_names=["small_out"],
        header=_MPP_DENSE_HEADER,
        source=_DOWN_SILU_DENSE_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=2)
def _up_tail_dense_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_hc_prefill_nax_up_tail_dense",
        input_names=["small", "up_w", "normed", "inj_partials"],
        output_names=["mixed_out", "inject_out"],
        header=_MPP_DENSE_HEADER,
        source=_UP_TAIL_DENSE_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _dummy_array(dtype: mx.Dtype) -> mx.array:
    # > 4 bytes ensures MLX binds the buffer in device (not constant) address space.
    return mx.zeros((8,), dtype=dtype)


# ---------------------------------------------------------------------------
# Reference / Non-NAX Fallback (M1-M4 & CPU Safe)
# ---------------------------------------------------------------------------


def _apply_linear(
    x: mx.array,
    w: mx.array,
    scales: mx.array | None,
    biases: mx.array | None,
    bits: int,
    gs: int,
) -> mx.array:
    if bits == 0:
        return x @ w.T
    return mx.quantized_matmul(
        x,
        w,
        scales=scales,
        biases=biases,
        transpose=True,
        group_size=gs,
        bits=bits,
    )


def hc_prefill_reference(
    hyper_input: mx.array,
    norm_weight: mx.array,
    down_weight: Any,
    up_weight: Any,
    inject_weight: Any = None,
    *,
    hc_count: int = 4,
    hidden_size: int | None = None,
    eps: float = 1e-6,
    pending: tuple[mx.array, mx.array] | None = None,
    down_quant: QuantWeight | None = None,
    up_quant: QuantWeight | None = None,
    inject_quant: QuantWeight | None = None,
) -> mx.array | tuple[mx.array, mx.array, mx.array]:
    """Pure-MLX reference and M1-M4 fallback for Hyper-Connection prefill read+mix."""
    hc = int(hc_count)
    width = int(hyper_input.shape[-1])
    hidden = int(hidden_size) if hidden_size is not None else (width // hc)
    if width != hc * hidden:
        raise ValueError(f"hyper_input last dim {width} != hc_count({hc}) * hidden_size({hidden})")
    lead = tuple(int(d) for d in hyper_input.shape[:-1])

    stream = hyper_input
    if pending is not None:
        block_out, pending_inj = pending
        delta = (
            block_out[..., None, :] * pending_inj[..., :, None]
        ).reshape(hyper_input.shape)
        stream = hyper_input + delta

    grouped = stream.reshape(*lead, hc, hidden)
    normed = (
        mx.fast.rms_norm(grouped, None, float(eps)).reshape(stream.shape)
        * norm_weight
    )

    dw, ds, db, d_bits, d_gs = _extract_weight(down_weight, down_quant)
    uw, us, ub, u_bits, u_gs = _extract_weight(up_weight, up_quant)

    small = nn.silu(_apply_linear(normed, dw, ds, db, d_bits, d_gs) / hc)
    up = mx.sigmoid(_apply_linear(small, uw, us, ub, u_bits, u_gs))
    mixed = mx.mean(
        up.reshape(*lead, hc, hidden) * normed.reshape(*lead, hc, hidden),
        axis=-2,
    )

    if inject_weight is None and inject_quant is None:
        return mixed
    iw, isc, ibi, i_bits, i_gs = _extract_weight(inject_weight, inject_quant)
    logits = _apply_linear(normed, iw, isc, ibi, i_bits, i_gs)
    inject_out = 2.0 * mx.sigmoid(logits / hc)
    return mixed, stream, inject_out


# ---------------------------------------------------------------------------
# Admission & 3-Launch M5 NAX Entry Points
# ---------------------------------------------------------------------------


def supported(
    hyper_input: mx.array,
    norm_weight: mx.array,
    down_weight: Any,
    up_weight: Any,
    inject_weight: Any = None,
    *,
    hc_count: int = 4,
    hidden_size: int | None = None,
    pending: tuple[mx.array, mx.array] | None = None,
    down_quant: QuantWeight | None = None,
    up_quant: QuantWeight | None = None,
    inject_quant: QuantWeight | None = None,
    check_device: bool = True,
) -> bool:
    """Return True when the 3-launch NAX path can serve these operands."""
    if check_device and not available():
        return False
    if not isinstance(hyper_input, mx.array) or not isinstance(norm_weight, mx.array):
        return False
    if hyper_input.ndim < 2:
        return False
    dtype = hyper_input.dtype
    if dtype not in _SUPPORTED_DTYPES or norm_weight.dtype != dtype:
        return False

    hc = int(hc_count)
    if hc not in _SUPPORTED_HC:
        return False
    width = int(hyper_input.shape[-1])
    hidden = int(hidden_size) if hidden_size is not None else (width // hc)
    if hidden <= 0 or width != hc * hidden or hidden % 32 != 0:
        return False
    if tuple(int(d) for d in norm_weight.shape) != (width,):
        return False

    rows = int(hyper_input.size // width)
    if rows <= 0 or rows > _MAX_ROWS:
        return False

    dw, ds, db, d_bits, d_gs = _extract_weight(down_weight, down_quant)
    uw, us, ub, u_bits, u_gs = _extract_weight(up_weight, up_quant)
    if not isinstance(dw, mx.array) or dw.ndim != 2:
        return False
    rank = int(dw.shape[0])
    if rank <= 0 or rank % 32 != 0:
        return False
    if not _weight_shape_ok(dw, ds, db, d_bits, d_gs, rank, width, dtype):
        return False
    if not _weight_shape_ok(uw, us, ub, u_bits, u_gs, width, rank, dtype):
        return False
    if d_bits != 0 and hidden % d_gs != 0:
        return False

    has_inject = inject_weight is not None or inject_quant is not None
    if has_inject:
        iw, isc, ibi, i_bits, i_gs = _extract_weight(inject_weight, inject_quant)
        if not _weight_shape_ok(iw, isc, ibi, i_bits, i_gs, hc, width, dtype):
            return False
        if i_bits != 0 and hidden % i_gs != 0:
            return False

    if pending is not None:
        block_out, pending_inj = pending
        lead = tuple(int(d) for d in hyper_input.shape[:-1])
        if (
            not isinstance(block_out, mx.array)
            or not isinstance(pending_inj, mx.array)
            or block_out.dtype != dtype
            or pending_inj.dtype != dtype
            or tuple(int(d) for d in block_out.shape) != lead + (hidden,)
            or tuple(int(d) for d in pending_inj.shape) != lead + (hc,)
        ):
            return False

    return True


class _Read(NamedTuple):
    """What the three launches of one mixer take besides its rows, worked out once for its weights."""

    hc: int
    hidden: int
    norm_w: mx.array
    eps: mx.array
    down: tuple  # weight, scales, biases, bits, group size
    up: tuple
    inject: tuple | None

    @classmethod
    def of(cls, norm_weight, down, up, inject, down_quant=None, up_quant=None, inject_quant=None, *, hc: int, eps: float) -> "_Read":
        has_inject = inject is not None or inject_quant is not None
        return cls(
            hc,
            int(norm_weight.shape[0]) // hc,
            norm_weight,
            mx.array([float(eps)], dtype=mx.float32),
            _extract_weight(down, down_quant),
            _extract_weight(up, up_quant),
            _extract_weight(inject, inject_quant) if has_inject else None,
        )

    def takes(self, hyper_input: mx.array, pending: tuple[mx.array, mx.array] | None) -> bool:
        """The rows of this call fit; the weights were asked before."""

        dtype, lead, width = self.norm_w.dtype, tuple(hyper_input.shape[:-1]), self.hc * self.hidden
        if hyper_input.dtype != dtype or not lead or hyper_input.shape[-1] != width or not 0 < hyper_input.size // width <= _MAX_ROWS:
            return False
        if pending is None:
            return True
        block_out, inject = pending
        return (
            block_out.dtype == dtype and inject.dtype == dtype
            and tuple(block_out.shape) == (*lead, self.hidden) and tuple(inject.shape) == (*lead, self.hc)
        )


def _launch(read: _Read, hyper_input: mx.array, pending: tuple[mx.array, mx.array] | None):
    hc, hidden, norm_weight, eps_arr, (dw, ds, db, d_bits, d_gs), (uw, us, ub, u_bits, u_gs), inject = read
    width, lead, dtype = hc * hidden, hyper_input.shape[:-1], hyper_input.dtype
    rows, rank = hyper_input.size // width, int(dw.shape[0])
    dummy_t = _dummy_array(dtype)
    has_inject, has_pending = inject is not None, pending is not None
    iw, isc, ibi, i_bits, i_gs = inject if has_inject else (dummy_t, None, None, 0, 64)

    x_2d = hyper_input.reshape(rows, width)
    p_blk = pending[0].reshape(rows, hidden) if has_pending else dummy_t
    p_inj = pending[1].reshape(rows, hc) if has_pending else dummy_t

    # --- Launch 1: norm_inject ------------------------------------------------
    normed, inj_partials, stream_out = _norm_inject_kernel()(
        inputs=[
            x_2d,
            norm_weight,
            eps_arr,
            p_blk,
            p_inj,
            iw,
            isc if isc is not None else dummy_t,
            ibi if ibi is not None else dummy_t,
        ],
        template=[
            ("T", dtype),
            ("HC", hc),
            ("H", hidden),
            ("HAS_PENDING", has_pending),
            ("HAS_INJECT", has_inject),
            ("INJ_BITS", i_bits),
            ("INJ_GS", i_gs),
        ],
        grid=(rows * hc * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[
            (rows, width),
            (rows, hc, hc) if has_inject else (1,),
            (rows, width) if has_pending else (1,),
        ],
        output_dtypes=[dtype, mx.float32, dtype],
    )
    active_x = stream_out if has_pending else x_2d

    # --- Launch 2: down_silu --------------------------------------------------
    if d_bits == 0:
        down_bm, down_bn = _select_dense_down_tile(rows, rank)
        (small,) = _down_silu_dense_kernel()(
            inputs=[normed, dw],
            template=[
                ("T", dtype),
                ("HC", hc),
                ("H", hidden),
                ("R", rank),
                ("BM", down_bm),
                ("BN", down_bn),
            ],
            grid=(
                ((rank + down_bn - 1) // down_bn) * 128,
                (rows + down_bm - 1) // down_bm,
                1,
            ),
            threadgroup=(128, 1, 1),
            output_shapes=[(rows, rank)],
            output_dtypes=[dtype],
        )
    else:
        small = prompt_mixer.down(normed, dw, ds, db, hc=hc, hidden=hidden, bits=d_bits, group_size=d_gs)

    # --- Launch 3: up_tail (NEVER materializes [L, HC*H] up to DRAM!) ---------
    if u_bits == 0:
        mixed_2d, inject_2d = _up_tail_dense_kernel()(
            inputs=[small, uw, normed, inj_partials],
            template=[
                ("T", dtype),
                ("HC", hc),
                ("H", hidden),
                ("R", rank),
                ("HAS_INJECT", has_inject),
            ],
            grid=(
                ((hidden + 31) // 32) * 128,
                (rows + 63) // 64,
                1,
            ),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (rows, hidden),
                (rows, hc) if has_inject else (1,),
            ],
            output_dtypes=[dtype, dtype],
        )
    else:
        mixed_2d, inject_2d = prompt_mixer.up(small, uw, us, ub, normed, inj_partials, hc=hc, hidden=hidden, bits=u_bits, group_size=u_gs, inject=has_inject)

    _bump("nax_calls")
    if d_bits != 0 or u_bits != 0 or i_bits != 0:
        _bump("quant_calls")
    else:
        _bump("dense_calls")
    if has_pending:
        _bump("pending_folded")

    mixed = mixed_2d.reshape(*lead, hidden)
    if not has_inject:
        return mixed
    stream = active_x.reshape(hyper_input.shape)
    inject_out = inject_2d.reshape(*lead, hc)
    return mixed, stream, inject_out


def hc_prefill_nax(
    hyper_input: mx.array,
    norm_weight: mx.array,
    down_weight: Any,
    up_weight: Any,
    inject_weight: Any = None,
    *,
    hc_count: int = 4,
    hidden_size: int | None = None,
    eps: float = 1e-6,
    pending: tuple[mx.array, mx.array] | None = None,
    down_quant: QuantWeight | None = None,
    up_quant: QuantWeight | None = None,
    inject_quant: QuantWeight | None = None,
    allow_fallback: bool = True,
) -> mx.array | tuple[mx.array, mx.array, mx.array]:
    """3-launch M5 NAX Hyper-Connection prefill read+mix with M1-M4 fallback.

    Returns ``(mixed, stream, inject)`` when ``inject_weight`` (or
    ``inject_quant``) is supplied, or ``mixed`` alone for a final mixer without
    a combine projection.
    """
    if not supported(
        hyper_input,
        norm_weight,
        down_weight,
        up_weight,
        inject_weight,
        hc_count=hc_count,
        hidden_size=hidden_size,
        pending=pending,
        down_quant=down_quant,
        up_quant=up_quant,
        inject_quant=inject_quant,
        check_device=True,
    ):
        if not allow_fallback:
            raise ValueError("hc_prefill_nax cannot serve the given operands or device")
        _bump("fallback_calls")
        return hc_prefill_reference(
            hyper_input,
            norm_weight,
            down_weight,
            up_weight,
            inject_weight,
            hc_count=hc_count,
            hidden_size=hidden_size,
            eps=eps,
            pending=pending,
            down_quant=down_quant,
            up_quant=up_quant,
            inject_quant=inject_quant,
        )

    read = _Read.of(norm_weight, down_weight, up_weight, inject_weight, down_quant, up_quant, inject_quant, hc=int(hc_count), eps=eps)
    return _launch(read, hyper_input, pending)


def _read_of(owner: Any) -> _Read | None:
    """The record of this mixer, or None where the three launches cannot serve its weights. Kept beside the module for as long as it holds
    the same arrays."""

    norm, down, up, inject = (owner.get(name) for name in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"))
    if norm is None or down is None or up is None:
        return None
    arrays = [part.get(name) for part in (norm, down, up, inject) if part is not None for name in ("weight", "scales", "biases", "bias")]
    kept = owner.__dict__.get("_prompt_read")
    if kept is not None and len(kept[0]) == len(arrays) and all(a is b for a, b in zip(kept[0], arrays)):
        return kept[1]
    hc, hidden = int(getattr(owner, "hc_count", 0)), int(getattr(owner, "hidden_size", 0))
    read = None
    if (
        all(part is None or getattr(part, "bias", None) is None for part in (down, up, inject))
        and getattr(norm, "group_size", hidden) == hidden
        and supported(mx.zeros((1, hc * hidden), dtype=norm.weight.dtype), norm.weight, down, up, inject, hc_count=hc, hidden_size=hidden, check_device=False)
    ):
        read = _Read.of(norm.weight, down, up, inject, hc=hc, eps=float(norm.eps))
    owner.__dict__["_prompt_read"] = (arrays, read)
    return read


def hc_prefill_nax_read(
    owner: Any,
    hyper_input: mx.array,
    pending: tuple[mx.array, mx.array] | None = None,
    *,
    allow_fallback: bool = False,
) -> mx.array | tuple[mx.array, mx.array, mx.array] | None:
    """The model's prompt read of one mixer (``GatedResidual``), or None where another read serves."""
    here = available()
    if not (here or (allow_fallback and enabled())):
        return None
    read = _read_of(owner)
    if read is None or not read.takes(hyper_input, pending):
        return None
    if here:
        return _launch(read, hyper_input, pending)
    _bump("fallback_calls")
    return hc_prefill_reference(
        hyper_input, read.norm_w, owner.input_mix_weight_down, owner.input_mix_weight_up, owner.get("block_inject_weight"),
        hc_count=read.hc, hidden_size=read.hidden, eps=float(owner.hc_norm.eps), pending=pending,
    )
