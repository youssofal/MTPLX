"""Row-stable quantized matmul and precise attention gate for greedy MTP verify.

Issue #700: In MLX 0.32.2 on Apple Silicon, ``mx.quantized_matmul`` dispatches
different Metal kernels by row count ``M``:

- ``M == 1`` (AR decode): ``qmv`` / ``qmv_fast``, splitting blocks of
  ``32 * VPT`` columns across the 32 lanes of a simdgroup and reducing via
  ``simd_sum``.
- ``2 <= M <= 24`` (MTP verify width ``D + 1``): ``affine_qmv_wide``, which
  changes the K-accumulation order and drifts ~0.01-0.06 in bfloat16 per
  projection relative to ``M == 1`` (while agreeing across ``M = 2, 3, 4``,
  producing deterministic ``D1 == D2 != AR`` divergence even at ``temp=0``).

In addition, MLX JIT-compiles ``mx.sigmoid`` inside ``@mx.compile`` graphs
using fast Metal ``exp``, whereas eager standalone ``mx.sigmoid`` (the AR
decode path) uses precompiled ``-fno-fast-math`` ``metal::precise::exp``,
producing 1-ULP differences on bfloat16/float32 attention gates.

This module provides:
1. A single-launch Metal kernel for 4-bit and 8-bit affine quantized matmuls
   that reproduces MLX 0.32.2's 1-row ``qmv`` / ``qmv_fast`` lane arithmetic
   across all ``M >= 2`` panel rows in one GPU dispatch (with exact row-by-row
   ``M == 1`` fallback for any uncovered shape, bit-width, or quantization
   mode, and first-use bit-exactness verification outside compile traces).
2. A ContextVar-gated hook on ``mx.quantized_matmul`` that is active ONLY while
   ``row_stable_verify_required()`` is True (greedy ``temperature <= 0`` MTP
   verify/repair forwards, outside prefill), leaving sampled decode and AR
   decode untouched.
3. ``precise_attention_gate(output, gate)``, a fused Metal kernel reproducing
   the exact precompiled ``output * mx.sigmoid(gate)`` bits in both eager and
   ``mx.compile`` graphs for bfloat16 and float32.
"""

from __future__ import annotations

import os
from functools import lru_cache
import threading
from typing import Any

import mlx.core as mx

from .attention_context import current_attention_phase, row_stable_verify_required
from .compile_state import compile_trace_active, in_compiled_step_body

_HOOK_LOCK = threading.Lock()
_HOOK_INSTALLED = False
_ORIG_QUANTIZED_MATMUL: Any = None

_SUPPORTED_BITS = (4, 8)
_SUPPORTED_GROUPS = (32, 64, 128)
_SUPPORTED_SCALE_DTYPES = (mx.bfloat16, mx.float16, mx.float32)

_SMALL_ROWS = 16384
_THREADS_SMALL = 128
_THREADS_LARGE = 256
_RCH_SMALL = 8
_RCH_LARGE = 4
_NR_SMALL = 2
_NR_LARGE = 4

# Cached bit-exactness verdicts (True = Metal kernel proven bit-identical to
# 1-row mx.quantized_matmul; False = refused, use exact row-by-row fallback).
_SHAPE_PROOFS: dict[tuple[Any, ...], bool] = {}
_CLASS_PROOFS: dict[tuple[Any, ...], bool] = {}
_STATS_LOCK = threading.Lock()
_STATS: dict[str, int] = {
    "kernel_calls": 0,
    "row_fallback_calls": 0,
    "proofs_passed": 0,
    "proofs_failed": 0,
    "precise_gate_calls": 0,
}


def _bump_stat(key: str) -> None:
    with _STATS_LOCK:
        _STATS[key] = _STATS.get(key, 0) + 1


def row_stable_verify_stats() -> dict[str, int]:
    """Snapshot diagnostic counters for row-stable verify execution."""
    with _STATS_LOCK:
        return dict(_STATS)


def reset_row_stable_verify_stats() -> None:
    with _STATS_LOCK:
        for key in list(_STATS):
            _STATS[key] = 0


_AFFINE_LANE_HEADER = """
namespace mtplx_row_stable_qmv {

constant float kInvPlace[4] = {1.0f, 0.0625f, 0.00390625f, 0.000244140625f};

template <typename P>
inline auto meet_half(P v, thread float* out) {
    out[0] = static_cast<float>(v[0]);
    out[1] = static_cast<float>(v[1]) * kInvPlace[1];
    out[2] = static_cast<float>(v[2]) * kInvPlace[2];
    out[3] = static_cast<float>(v[3]) * kInvPlace[3];
    return v[0] + v[1] + v[2] + v[3];
}

template <int SPAN, int BITS, typename P>
inline float take(P v, thread float* out) {
    float total = 0.0f;
    if (BITS == 4) {
        for (int h = 0; h < SPAN; h += 4) total = total + meet_half(v + h, out + h);
    } else {
        for (int j = 0; j < SPAN; ++j) {
            out[j] = static_cast<float>(v[j]);
            total = total + v[j];
        }
    }
    return total;
}

template <int SPAN, int BITS, typename P>
inline void scaled(P v, thread float* out) {
    (void)take<SPAN, BITS>(v, out);
}

template <int SPAN, int BITS, typename P>
inline float total(P v) {
    float unused[SPAN];
    return take<SPAN, BITS>(v, unused);
}

template <int J>
inline float in_place(uint quad) {
    return static_cast<float>(int(quad & (0xFu << (4 * J))));
}

template <int SPAN, int BITS>
inline void unpack(const device uint32_t* words, thread float* out) {
    if (BITS == 4) {
        for (int h = 0; h < SPAN / 4; ++h) {
            const uint quad = (words[h >> 1] >> (16 * (h & 1))) & 0xFFFFu;
            out[4 * h] = in_place<0>(quad);
            out[4 * h + 1] = in_place<1>(quad);
            out[4 * h + 2] = in_place<2>(quad);
            out[4 * h + 3] = in_place<3>(quad);
        }
    } else {
        for (int j = 0; j < SPAN; ++j) {
            out[j] = static_cast<float>(uchar(words[j >> 2] >> (8 * (j & 3))));
        }
    }
}

template <int SPAN, int BITS>
inline float term(
    const thread float* in,
    const thread float* code,
    float scale,
    float bias,
    float tot
) {
    float dot = 0.0f;
    if (BITS == 4) {
        for (int h = 0; h < SPAN; h += 4) {
            dot = dot + (
                in[h] * code[h]
                + in[h + 1] * code[h + 1]
                + in[h + 2] * code[h + 2]
                + in[h + 3] * code[h + 3]
            );
        }
    } else {
        for (int j = 0; j < SPAN; ++j) {
            dot = dot + in[j] * code[j];
        }
    }
    return scale * dot + tot * bias;
}

}  // namespace mtplx_row_stable_qmv
"""

_ROW_STABLE_QMV_SOURCE = """
    constexpr uint NSG = THREADS / 32;
    constexpr int BLOCK = VPT * 32;
    constexpr int NB = K / BLOCK;
    constexpr int WPR = K * BITS / 32;
    constexpr int GPR = K / G;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = threadgroup_position_in_grid.x * (NSG * NR) + sg * NR;

    threadgroup float lsum[SUMS ? W * NB * 32 : 1];
    if (SUMS) {
        for (uint idx = thread_index_in_threadgroup; idx < uint(W) * NB * 32; idx += THREADS) {
            const uint r = idx / (NB * 32);
            const uint b = (idx / 32) % NB;
            const uint l = idx % 32;
            const device T* xv = x + size_t(r) * K + b * BLOCK + l * VPT;
            lsum[idx] = mtplx_row_stable_qmv::total<VPT, BITS>(xv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row0 >= uint(N)) return;

    for (uint rc = 0; rc < uint(W); rc += RCH) {
        float acc[NR][RCH];
        for (uint ro = 0; ro < NR; ++ro) {
            for (uint r = 0; r < RCH; ++r) {
                acc[ro][r] = 0.0f;
            }
        }
        for (int b = 0; b < NB; ++b) {
            const int col = b * BLOCK + int(lane) * VPT;
            float wf[NR][VPT], sc[NR], bi[NR];
            for (uint ro = 0; ro < NR; ++ro) {
                const size_t row = min(row0 + ro, uint(N - 1));
                sc[ro] = static_cast<float>(scales[row * GPR + col / G]);
                bi[ro] = static_cast<float>(biases[row * GPR + col / G]);
                mtplx_row_stable_qmv::unpack<VPT, BITS>(
                    codes + row * WPR + col * BITS / 32, wf[ro]
                );
            }
            for (uint r = 0; r < RCH; ++r) {
                if (rc + r >= uint(W)) break;
                const device T* xs = x + size_t(rc + r) * K + col;
                float xt[VPT];
                float tot;
                if (SUMS) {
                    mtplx_row_stable_qmv::scaled<VPT, BITS>(xs, xt);
                    tot = lsum[((rc + r) * NB + b) * 32 + lane];
                } else {
                    tot = mtplx_row_stable_qmv::take<VPT, BITS>(xs, xt);
                }
                for (uint ro = 0; ro < NR; ++ro) {
                    acc[ro][r] += mtplx_row_stable_qmv::term<VPT, BITS>(
                        xt, wf[ro], sc[ro], bi[ro], tot
                    );
                }
            }
        }
        for (uint ro = 0; ro < NR; ++ro) {
            for (uint r = 0; r < RCH; ++r) {
                acc[ro][r] = simd_sum(acc[ro][r]);
            }
        }
        if (lane == 0) {
            for (uint r = 0; r < RCH && rc + r < uint(W); ++r) {
                for (uint ro = 0; ro < NR; ++ro) {
                    if (row0 + ro < uint(N)) {
                        out[size_t(rc + r) * N + row0 + ro] = static_cast<T>(acc[ro][r]);
                    }
                }
            }
        }
    }
"""

_PRECISE_GATE_BF16_SOURCE = """
    uint idx = thread_position_in_grid.x;
    T x = gate_in[idx];
    T e = static_cast<T>(metal::precise::exp(static_cast<float>(metal::abs(x))));
    T yv = static_cast<T>(metal::precise::divide(1.0f, static_cast<float>(T(1) + e)));
    T s = (x < T(0)) ? yv : (T(1) - yv);
    y[idx] = out_in[idx] * s;
"""

_PRECISE_GATE_F32_SOURCE = """
    uint idx = thread_position_in_grid.x;
    float x = static_cast<float>(gate_in[idx]);
    float yv = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(metal::abs(x)));
    T s = static_cast<T>((x < 0.0f) ? yv : (1.0f - yv));
    y[idx] = out_in[idx] * s;
"""


@lru_cache(maxsize=1)
def _row_stable_qmv_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_row_stable_affine_qmv",
        input_names=["x", "codes", "scales", "biases"],
        output_names=["out"],
        source=_ROW_STABLE_QMV_SOURCE,
        header=_AFFINE_LANE_HEADER,
    )


@lru_cache(maxsize=2)
def _precise_gate_kernel(is_bf16: bool):
    return mx.fast.metal_kernel(
        name="mtplx_precise_attn_gate_bf16" if is_bf16 else "mtplx_precise_attn_gate_f32",
        input_names=["out_in", "gate_in"],
        output_names=["y"],
        source=_PRECISE_GATE_BF16_SOURCE if is_bf16 else _PRECISE_GATE_F32_SOURCE,
    )


def precise_attention_gate(output: mx.array, gate: mx.array) -> mx.array:
    """Compute ``output * mx.sigmoid(gate)`` with exact standalone-sigmoid bits.

    Matches MLX's precompiled ``-fno-fast-math`` sigmoid in both eager mode and
    inside ``mx.compile`` graphs for bfloat16 and float32. Float16 already
    agrees bit-for-bit across MLX's standalone and fused lowerings.
    """
    if (
        gate.dtype not in (mx.bfloat16, mx.float32)
        or output.dtype != gate.dtype
        or output.shape != gate.shape
        or output.size == 0
        or not mx.metal.is_available()
    ):
        return output * mx.sigmoid(gate)

    _bump_stat("precise_gate_calls")
    numel = int(output.size)
    tg = min(256, numel)
    is_bf16 = gate.dtype == mx.bfloat16
    return _precise_gate_kernel(is_bf16)(
        inputs=[output, gate],
        template=[("T", gate.dtype)],
        grid=(numel, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[output.shape],
        output_dtypes=[output.dtype],
    )[0]


def row_stable_lane_vpt(bits: int, n: int, k: int) -> int:
    """Return MLX 0.32.2's 1-row ``VPT`` (values per lane per block), or 0 if unsupported."""
    if bits not in _SUPPORTED_BITS or k <= 128:
        # MLX dispatches qmv_quad (4-lane quad_sum) for K in {64, 128}; route
        # those tiny widths through exact M=1 row fallback instead of simd_sum.
        return 0
    pack = 32 // bits
    fast = (n % 8 == 0) and (k % (pack * 64) == 0)
    vpt = pack * 2 if fast else pack
    if k % (vpt * 32) != 0:
        return 0
    return vpt


def _bit_exact(a: mx.array, b: mx.array) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    view_dtype = {2: mx.uint16, 4: mx.uint32}.get(a.dtype.size)
    if view_dtype is None:
        return bool(mx.array_equal(a, b).item())
    return bool(mx.array_equal(a.view(view_dtype), b.view(view_dtype)).item())


def _launch_row_stable_qmv(
    x2: mx.array,
    codes: mx.array,
    scales: mx.array,
    biases: mx.array,
    rows: int,
    n: int,
    k: int,
    bits: int,
    group_size: int,
    vpt: int,
) -> mx.array:
    nb = k // (vpt * 32)
    small = n <= _SMALL_ROWS
    threads = _THREADS_SMALL if small else _THREADS_LARGE
    rch = min(rows, _RCH_SMALL if small else _RCH_LARGE)
    nr = _NR_SMALL if small else _NR_LARGE
    sums = bool(small and rows * nb * 32 * 4 <= 24 * 1024)
    rows_per_group = (threads // 32) * nr
    return _row_stable_qmv_kernel()(
        inputs=[x2, codes, scales, biases],
        template=[
            ("T", x2.dtype),
            ("S", scales.dtype),
            ("W", rows),
            ("K", k),
            ("N", n),
            ("BITS", bits),
            ("G", group_size),
            ("VPT", vpt),
            ("RCH", rch),
            ("THREADS", threads),
            ("SUMS", sums),
            ("NR", nr),
        ],
        grid=((-(-n // rows_per_group)) * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, n)],
        output_dtypes=[x2.dtype],
    )[0]


def _row_by_row_fallback(
    orig_fn: Any,
    x: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    *,
    transpose: bool,
    group_size: int | None,
    bits: int | None,
    mode: str,
    stream: Any = None,
) -> mx.array:
    _bump_stat("row_fallback_calls")
    lead = x.shape[:-1]
    k = int(x.shape[-1])
    rows = 1
    for dim in lead:
        rows *= int(dim)
    x2 = x.reshape(rows, k)
    call_kwargs: dict[str, Any] = {
        "transpose": transpose,
        "group_size": group_size,
        "bits": bits,
        "mode": mode,
    }
    if stream is not None:
        call_kwargs["stream"] = stream
    row_outs = [
        orig_fn(x2[r : r + 1], w, scales, biases, **call_kwargs)
        for r in range(rows)
    ]
    out_n = int(row_outs[0].shape[-1])
    return mx.concatenate(row_outs, axis=0).reshape(*lead, out_n)


def _extract_qmm_args(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[mx.array, mx.array | None, bool, int | None, int | None, str, Any]:
    # Signature:
    # quantized_matmul(x, w, /, scales, biases=None, transpose=True,
    #                  group_size=None, bits=None, mode='affine', *, stream=None)
    scales = args[0] if len(args) > 0 else kwargs["scales"]
    biases = args[1] if len(args) > 1 else kwargs.get("biases")
    transpose = args[2] if len(args) > 2 else kwargs.get("transpose", True)
    group_size = args[3] if len(args) > 3 else kwargs.get("group_size")
    bits = args[4] if len(args) > 4 else kwargs.get("bits")
    mode = args[5] if len(args) > 5 else kwargs.get("mode", "affine")
    stream = kwargs.get("stream")
    return scales, biases, bool(transpose), group_size, bits, str(mode), stream


def row_stable_quantized_matmul(
    x: mx.array,
    w: mx.array,
    *args: Any,
    orig_fn: Any = None,
    **kwargs: Any,
) -> mx.array:
    """Compute ``mx.quantized_matmul`` so every row matches 1-row AR bit-for-bit."""
    raw_orig = orig_fn or _ORIG_QUANTIZED_MATMUL or mx.quantized_matmul
    if x.ndim < 2:
        return raw_orig(x, w, *args, **kwargs)
    lead = x.shape[:-1]
    rows = 1
    for dim in lead:
        rows *= int(dim)
    if rows <= 1:
        return raw_orig(x, w, *args, **kwargs)

    scales, biases, transpose, group_size, bits, mode, stream = _extract_qmm_args(
        args, kwargs
    )

    eff_mode = mode.lower()
    eff_bits = int(bits) if bits is not None else (4 if eff_mode == "affine" else 0)
    eff_group = (
        int(group_size)
        if group_size is not None
        else (64 if eff_mode == "affine" else 0)
    )
    k = int(x.shape[-1])

    can_use_kernel = (
        stream is None
        and transpose
        and eff_mode == "affine"
        and biases is not None
        and eff_bits in _SUPPORTED_BITS
        and eff_group in _SUPPORTED_GROUPS
        and w.ndim == 2
        and w.dtype == mx.uint32
        and scales.dtype in _SUPPORTED_SCALE_DTYPES
        and biases.dtype == scales.dtype
        and x.dtype in (scales.dtype, mx.float32)
        and mx.metal.is_available()
    )
    if can_use_kernel:
        n = int(w.shape[0])
        words = int(w.shape[1])
        expected_k = words * 32 // eff_bits
        vpt = row_stable_lane_vpt(eff_bits, n, k) if expected_k == k else 0
        if vpt == 0 or (k % eff_group != 0):
            can_use_kernel = False
    else:
        n = 0
        vpt = 0

    if not can_use_kernel:
        return _row_by_row_fallback(
            raw_orig,
            x,
            w,
            scales,
            biases,
            transpose=transpose,
            group_size=group_size,
            bits=bits,
            mode=mode,
            stream=stream,
        )

    shape_key = (n, k, eff_bits, eff_group, rows, x.dtype, scales.dtype, vpt)
    class_key = (eff_bits, eff_group, x.dtype, scales.dtype, vpt)
    verdict = _SHAPE_PROOFS.get(shape_key)
    if verdict is False or (verdict is None and _CLASS_PROOFS.get(class_key) is False):
        return _row_by_row_fallback(
            raw_orig,
            x,
            w,
            scales,
            biases,
            transpose=transpose,
            group_size=group_size,
            bits=bits,
            mode=mode,
            stream=stream,
        )

    x2 = x.reshape(rows, k)
    use_qproduct = (
        os.environ.get("MTPLX_ROW_STABLE_QPRODUCT", "1").strip().lower() not in ("0", "false", "no", "off")
        and 2 <= rows <= 16
        and eff_bits in (4, 8)
        and scales.dtype in (mx.bfloat16, mx.float16)
        and x2.dtype in (scales.dtype, mx.float32)
    )
    if use_qproduct:
        from .kernels.qwen4_qproduct import qproduct_matmul

        out = qproduct_matmul(
            x2,
            w,
            scales,
            biases,
            bits=eff_bits,
            group_size=eff_group,
            mode="affine",
            fenced=False,
        )
    else:
        out = _launch_row_stable_qmv(
            x2, w, scales, biases, rows, n, k, eff_bits, eff_group, vpt
        )

    if verdict is None and not (in_compiled_step_body() or compile_trace_active()):
        picks = list(range(rows)) if rows <= 8 else sorted({0, rows // 2, rows - 1})
        refs = [
            raw_orig(
                x2[r : r + 1],
                w,
                scales,
                biases,
                transpose=True,
                group_size=eff_group,
                bits=eff_bits,
                mode="affine",
            )
            for r in picks
        ]
        try:
            mx.eval(out, refs)
        except ValueError as exc:
            if "compile or vmap" in str(exc):
                # Inside an outer mx.compile transform that did not enter
                # compile_trace_scope(); defer proof until an eager call.
                _bump_stat("kernel_calls")
                return out.reshape(*lead, n)
            raise
        verdict = all(_bit_exact(out[r : r + 1], ref) for r, ref in zip(picks, refs))
        _SHAPE_PROOFS[shape_key] = verdict
        if verdict:
            _CLASS_PROOFS.setdefault(class_key, True)
            _bump_stat("proofs_passed")
        else:
            _CLASS_PROOFS[class_key] = False
            _bump_stat("proofs_failed")
            return _row_by_row_fallback(
                raw_orig,
                x,
                w,
                scales,
                biases,
                transpose=transpose,
                group_size=group_size,
                bits=bits,
                mode=mode,
                stream=stream,
            )

    _bump_stat("kernel_calls")
    return out.reshape(*lead, n)


def _hooked_quantized_matmul(x: mx.array, w: mx.array, *args: Any, **kwargs: Any) -> mx.array:
    orig = _ORIG_QUANTIZED_MATMUL
    if not row_stable_verify_required():
        return orig(x, w, *args, **kwargs)
    if current_attention_phase() == "prefill":
        return orig(x, w, *args, **kwargs)
    return row_stable_quantized_matmul(x, w, *args, orig_fn=orig, **kwargs)


def install_row_stable_qmm_hook() -> bool:
    """Install the process-wide ContextVar-gated ``mx.quantized_matmul`` hook.

    Idempotent. Returns True if newly installed, False if already installed.
    """
    global _HOOK_INSTALLED, _ORIG_QUANTIZED_MATMUL
    with _HOOK_LOCK:
        if _HOOK_INSTALLED:
            return False
        _ORIG_QUANTIZED_MATMUL = mx.quantized_matmul
        mx.quantized_matmul = _hooked_quantized_matmul
        _HOOK_INSTALLED = True
        return True


def ensure_row_stable_qmm_hook() -> None:
    """Fast-path idempotent check ensuring the hook is installed."""
    if not _HOOK_INSTALLED:
        install_row_stable_qmm_hook()


def uninstall_row_stable_qmm_hook() -> bool:
    """Restore stock ``mx.quantized_matmul`` (intended for tests/teardown)."""
    global _HOOK_INSTALLED, _ORIG_QUANTIZED_MATMUL
    with _HOOK_LOCK:
        if not _HOOK_INSTALLED:
            return False
        if _ORIG_QUANTIZED_MATMUL is not None:
            mx.quantized_matmul = _ORIG_QUANTIZED_MATMUL
        _ORIG_QUANTIZED_MATMUL = None
        _HOOK_INSTALLED = False
        return True
