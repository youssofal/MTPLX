"""Skinny tensor-unit (NAX) affine quantized matmul for M in 9..48 rows.

Stock MLX ``quantized_matmul`` on Apple Silicon tensor-unit GPUs switches from
its QMV kernels (``M <= 8``) to a 64-row tile (``BM = 64``, ``WM = 2``,
``SM = 32``).  In the ``M = 9..48`` band -- 16-row tree verify rounds, 16-row
wide copy verify rounds, and 4x concurrent batched decode/verify rounds
(``M = 16..32``) -- that 64-row tile leaves 50-75% of its simdgroups or 16-row
tensor fragments computing zeros.

This module provides a clean-room Metal NAX quantized matmul tailored to
``9 <= M <= 48``:

* Tight row tiles sized to ``M`` with ``SM = 16`` (``TM = 1``) and ``SN = 32``
  (``TN = 2``), matching the native ``16 x 32 x 16`` tensor-unit MMA:
  - ``M in 9..16``:  ``BM = 16`` (``WM = 1, WN = 2``, 64 threads, 1 weight pass)
  - ``M in 17..32``: ``BM = 32`` (``WM = 2, WN = 2``, 128 threads, 1 weight pass)
  - ``M in 33..48``: ``BM = 48`` (``WM = 3, WN = 2``, 192 threads, 1 weight pass)
* Every active simdgroup works on live rows, and every ``M in 9..48`` reads the
  quantized weight matrix once.
* Supports affine quantization ``bits in (4, 6, 8)``, ``group_size in (32, 64,
  128)``, ``bfloat16`` and ``float16``, ``N % 64 == 0``, ``K % group_size == 0``.
* Loads MLX's installed NAX tile templates at first use through
  ``mtplx.kernels.library_headers`` (zero MLX source lives in this tree).
* Default ON on tensor-unit (M5+) GPUs; ``MTPLX_SKINNY_NAX_QMM=0`` restores
  ``mx.quantized_matmul``.  Any unsupported shape, dtype, CPU device, M1-M4 GPU,
  missing header, or runtime compile failure falls back cleanly to
  ``mx.quantized_matmul``.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import mlx.core as mx

from mtplx import nax_detect
from mtplx.kernels import library_headers

__all__ = [
    "BN",
    "DensePrefillPair",
    "ENV",
    "ENV_MIN_ROWS",
    "MAX_ROWS",
    "MIN_ROWS",
    "MIN_ROWS_SMODE",
    "SUPPORTED_BITS",
    "SUPPORTED_DTYPES",
    "SUPPORTED_GROUPS",
    "applies",
    "available",
    "enabled",
    "narrow_tile_preferred",
    "render_offline_metal_source",
    "resolved_min_rows",
    "select_tile_k",
    "select_tile_m",
    "skinny_nax_qmm",
    "stats",
]

ENV = "MTPLX_SKINNY_NAX_QMM"
ENV_MIN_ROWS = "MTPLX_SKINNY_NAX_QMM_MIN_ROWS"
MIN_ROWS = 9
MIN_ROWS_SMODE = 2
MAX_ROWS = 48
BN = 64
SUPPORTED_BITS = (4, 6, 8)
SUPPORTED_GROUPS = (32, 64, 128)
SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)

_LOCK = Lock()
_STATS: dict[str, int] = {
    "calls": 0,
    "fallbacks": 0,
    "header_failures": 0,
    "launch_errors": 0,
}
_BROKEN_REASON: str | None = None

# Clean-room skinny NAX affine quantized matmul kernel body.
# Template parameters:
#   T         : activation / scale / bias / output scalar type (bfloat16_t or half)
#   BITS      : affine quantization bit width (4, 6, 8 or checked paired 5-bit)
#   GS        : quantization group size along K (32, 64, or 128)
#   BM        : threadgroup M tile (16, 32, or 48; multiple of 16)
#   BK        : K tile per threadgroup barrier (64 when K % 64 == 0, else 32)
#   ALIGNED_M : compile-time flag true when M is a multiple of BM
_TILE_BODY = r"""
    constexpr short SM = 16;
    constexpr short SN = 32;
    constexpr short SK = 32;
    constexpr int WM = BM / int(SM);
    constexpr int WN = BN / int(SN);
    constexpr int THREADS = WM * WN * 32;
    constexpr short TM = SM / 16;
    constexpr short TN = SN / 16;
    constexpr short TK = SK / 16;
    constexpr int BK_PAD = BK + 16 / int(sizeof(T));
    constexpr int CHUNK_ELEMS = 8;
    constexpr int CHUNKS_PER_ROW = BK / CHUNK_ELEMS;
    constexpr int TOTAL_CHUNKS = BN * CHUNKS_PER_ROW;

    static_assert(BM == 16 || BM == 32 || BM == 48, "BM must be 16, 32, or 48");
    static_assert(BK == 32 || BK == 64, "BK must be 32 or 64");
    static_assert(BITS == 4 || BITS == 5 || BITS == 6 || BITS == 8, "unsupported affine width");
    static_assert(GS == 32 || GS == 64 || GS == 128, "GS must be 32, 64, or 128");
    static_assert(TN == 2 && TM == 1 && TK == 2, "Expected 16x32x32 NAX simdgroup tile");

    const int M = int(x_shape[0]);
    const int K = int(x_shape[1]);
    const int N = int(w_shape[0]);

    const int y_col = int(threadgroup_position_in_grid.x) * BN;
    const int y_row = int(threadgroup_position_in_grid.y) * BM;
    if (y_col >= N || y_row >= M) {
        return;
    }

    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const ushort lane = ushort(thread_index_in_simdgroup);
    const int lid = int(sg) * 32 + int(lane);
    const short tm = SM * short(sg / WN);
    const short tn = SN * short(sg % WN);
    const short sgp_sm = ALIGNED_M
        ? SM
        : short(clamp(M - (y_row + int(tm)), 0, int(SM)));

    const size_t K_groups = size_t(K / GS);
    const size_t K_bytes = (size_t(K) * size_t(BITS)) / 8u;

    const device uint8_t* w_base =
        reinterpret_cast<const device uint8_t*>(w) + size_t(y_col) * K_bytes;
    const device T* s_base = scales + size_t(y_col) * K_groups;
    const device T* b_base = biases + size_t(y_col) * K_groups;
    const device T* x_sg = (ALIGNED_M || sgp_sm > 0)
        ? (x + size_t(y_row + int(tm)) * size_t(K))
        : x;

    threadgroup T w_tile[BN * BK_PAD];

    NAXTile<float, TM, TN> acc;
    acc.clear();

    for (int k = 0; k < K; k += BK) {
        if constexpr (THREADS == 32) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int cid = lid; cid < TOTAL_CHUNKS; cid += THREADS) {
            const int r = cid / CHUNKS_PER_ROW;
            const int c_chunk = cid % CHUNKS_PER_ROW;
            const int c = c_chunk * CHUNK_ELEMS;
            const size_t g_idx = size_t(r) * K_groups + size_t((k + c) / GS);
            const float sc = float(s_base[g_idx]);
            const float bi = float(b_base[g_idx]);
            threadgroup T* dst = w_tile + r * BK_PAD + c;
            const size_t col_byte = (size_t(k + c) * size_t(BITS)) / 8u;
            const device uint8_t* src = w_base + size_t(r) * K_bytes + col_byte;

            if constexpr (BITS == 4) {
                const uint32_t word = *reinterpret_cast<const device uint32_t*>(src);
                dst[0] = static_cast<T>(sc * float(word & 0xFu) + bi);
                dst[1] = static_cast<T>(sc * float((word >> 4) & 0xFu) + bi);
                dst[2] = static_cast<T>(sc * float((word >> 8) & 0xFu) + bi);
                dst[3] = static_cast<T>(sc * float((word >> 12) & 0xFu) + bi);
                dst[4] = static_cast<T>(sc * float((word >> 16) & 0xFu) + bi);
                dst[5] = static_cast<T>(sc * float((word >> 20) & 0xFu) + bi);
                dst[6] = static_cast<T>(sc * float((word >> 24) & 0xFu) + bi);
                dst[7] = static_cast<T>(sc * float((word >> 28) & 0xFu) + bi);
            } else if constexpr (BITS == 5) {
                // Eight codes in five bytes. The second window ends exactly
                // at the last byte, including the last chunk in the matrix.
                const uint lo = as_type<uint>(*reinterpret_cast<const device packed_uchar4*>(src));
                const uint hi = (lo >> 16) | (uint(src[4]) << 16);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    dst[i] = T(sc * float((lo >> (5 * i)) & 31u) + bi);
                    dst[i + 4] = T(sc * float((hi >> (4 + 5 * i)) & 31u) + bi);
                }
            } else if constexpr (BITS == 6 && BN == 32) {
                // Six consecutive bytes contain two independent 24-bit groups.
                const packed_ushort3 v = *reinterpret_cast<const device packed_ushort3*>(src);
                const uint2 codes = uint2(uint(v[0]) | (uint(v[1]) << 16),
                                          (uint(v[1]) >> 8) | (uint(v[2]) << 8));
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    const float2 pair = fma(float2(sc), float2((codes >> (6 * i)) & 63u), float2(bi));
                    dst[i] = T(pair.x);
                    dst[i + 4] = T(pair.y);
                }
            } else if constexpr (BITS == 6) {
                const uint8_t b0 = src[0];
                const uint8_t b1 = src[1];
                const uint8_t b2 = src[2];
                const uint8_t b3 = src[3];
                const uint8_t b4 = src[4];
                const uint8_t b5 = src[5];
                dst[0] = static_cast<T>(sc * float(b0 & 0x3Fu) + bi);
                dst[1] = static_cast<T>(
                    sc * float(((b0 >> 6) & 0x03u) | ((b1 & 0x0Fu) << 2)) + bi);
                dst[2] = static_cast<T>(
                    sc * float(((b1 >> 4) & 0x0Fu) | ((b2 & 0x03u) << 4)) + bi);
                dst[3] = static_cast<T>(sc * float((b2 >> 2) & 0x3Fu) + bi);
                dst[4] = static_cast<T>(sc * float(b3 & 0x3Fu) + bi);
                dst[5] = static_cast<T>(
                    sc * float(((b3 >> 6) & 0x03u) | ((b4 & 0x0Fu) << 2)) + bi);
                dst[6] = static_cast<T>(
                    sc * float(((b4 >> 4) & 0x0Fu) | ((b5 & 0x03u) << 4)) + bi);
                dst[7] = static_cast<T>(sc * float((b5 >> 2) & 0x3Fu) + bi);
            } else if constexpr (BITS == 8) {
                // Q8 codes arrive as 4-byte-aligned uint32_t views; avoid 8-byte-aligned uint2 loads.
                const device uint32_t* src32 = reinterpret_cast<const device uint32_t*>(src);
                const uint32_t w0 = src32[0];
                const uint32_t w1 = src32[1];
                dst[0] = static_cast<T>(sc * float(w0 & 0xFFu) + bi);
                dst[1] = static_cast<T>(sc * float((w0 >> 8) & 0xFFu) + bi);
                dst[2] = static_cast<T>(sc * float((w0 >> 16) & 0xFFu) + bi);
                dst[3] = static_cast<T>(sc * float((w0 >> 24) & 0xFFu) + bi);
                dst[4] = static_cast<T>(sc * float(w1 & 0xFFu) + bi);
                dst[5] = static_cast<T>(sc * float((w1 >> 8) & 0xFFu) + bi);
                dst[6] = static_cast<T>(sc * float((w1 >> 16) & 0xFFu) + bi);
                dst[7] = static_cast<T>(sc * float((w1 >> 24) & 0xFFu) + bi);
            }
        }

        if constexpr (THREADS == 32) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (ALIGNED_M || sgp_sm > 0) {
            STEEL_PRAGMA_NO_UNROLL
            for (short kk = 0; kk < BK; kk += SK) {
                NAXTile<T, TM, TK> a_tile;
                NAXTile<T, TN, TK> b_tile;
                volatile int keep_order;

                if constexpr (ALIGNED_M) {
                    a_tile.load(x_sg + k + kk, K);
                } else if (sgp_sm == SM) {
                    a_tile.load(x_sg + k + kk, K);
                } else {
                    a_tile.load_safe(x_sg + k + kk, K, short2(SK, sgp_sm));
                }

                b_tile.template load<T, BK_PAD, 1>(w_tile + tn * BK_PAD + kk);

                tile_matmad_nax(
                    acc,
                    a_tile,
                    metal::bool_constant<false>{},
                    b_tile,
                    metal::bool_constant<true>{});

                (void)keep_order;
            }
        }
    }

    if constexpr (ALIGNED_M) {
        device T* y_sg = y + size_t(y_row + int(tm)) * size_t(N) + size_t(y_col + int(tn));
        acc.store(y_sg, N);
    } else if (sgp_sm > 0) {
        device T* y_sg = y + size_t(y_row + int(tm)) * size_t(N) + size_t(y_col + int(tn));
        if (sgp_sm == SM) {
            acc.store(y_sg, N);
        } else {
            acc.store_safe(y_sg, N, short2(SN, sgp_sm));
        }
    }
"""


_SOURCE = "constexpr int BN = 64;\n" + _TILE_BODY


def stats() -> dict[str, int]:
    """Counters for calls, fallbacks, header refusals, and runtime launch errors."""
    with _LOCK:
        return dict(_STATS)


def _bump(key: str) -> None:
    with _LOCK:
        _STATS[key] += 1


def enabled() -> bool:
    """User switch alone (default ON; ``MTPLX_SKINNY_NAX_QMM=0`` disables)."""
    raw = (os.environ.get(ENV) or "").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def resolved_min_rows(*, smode: bool | None = None) -> int:
    """Effective minimum row count (``9`` lossless default; ``2`` inside S-Mode).

    Explicit ``MTPLX_SKINNY_NAX_QMM_MIN_ROWS`` always wins (clamped to
    ``[2, MAX_ROWS]``) for clean A/B sweeps. Default lossless keeps ``9`` so
    ``M <= 8`` retains exact stock QMV behavior unless S-Mode verify is active.
    """
    raw = (os.environ.get(ENV_MIN_ROWS) or "").strip()
    if raw:
        try:
            return max(MIN_ROWS_SMODE, min(MAX_ROWS, int(raw)))
        except ValueError:
            pass
    if smode is None:
        try:
            from mtplx.kernels.nax_verify_qmm import smode_nax_verify_active

            smode = smode_nax_verify_active()
        except Exception:
            smode = False
    return MIN_ROWS_SMODE if smode else MIN_ROWS


def narrow_tile_preferred(rows: int) -> bool:
    """True when ``2 <= rows <= 8`` on a GPU supporting half-height 8x16x16 NAX tiles."""
    if not (MIN_ROWS_SMODE <= int(rows) <= 8):
        return False
    try:
        from mtplx.kernels.nax_verify_qmm import nax_narrow_tile_available

        return nax_narrow_tile_available()
    except Exception:
        return False


def select_tile_m(rows: int) -> int:
    """Tight NAX row tile for ``rows`` in ``2..48`` (16, 32, or 48)."""
    if rows <= 16:
        return 16
    if rows <= 32:
        return 32
    return 48


def select_tile_k(k: int) -> int:
    """K block per threadgroup barrier (64 when K % 64 == 0, else 32)."""
    return 64 if k % 64 == 0 else 32


@lru_cache(maxsize=1)
def _nax_header() -> str | None:
    """Installed MLX NAX tile header via ``library_headers``, or None."""
    body, why = library_headers.text("tensor_tiles")
    if body is None:
        _bump("header_failures")
        print(
            f"[skinny-nax-qmm] MLX tensor-unit headers unavailable ({why}); "
            "falling back to mx.quantized_matmul",
            file=sys.stderr,
            flush=True,
        )
        return None
    return body + "using namespace mlx::steel;\n"


@lru_cache(maxsize=2)
def _kernel(paired=False):
    header = _nax_header()
    if header is None:
        return None
    if paired:
        # Grid plane 0 owns the gate, plane 1 the up projection. Each
        # retains its own weights, contiguous output and full K reduction.
        return mx.fast.metal_kernel(
            name="mtplx_nax_prefill_gate_up",
            input_names=["x", "w", "scales", "biases", "up_w", "up_s", "up_b"],
            output_names=["y", "up"],
            source="""
                constexpr int BN = 32;
                if (threadgroup_position_in_grid.z != 0) {
                    w = up_w; scales = up_s; biases = up_b; y = up;
                }
            """ + _TILE_BODY,
            header=header,
            ensure_row_contiguous=True,
        )
    return mx.fast.metal_kernel(
        name="mtplx_skinny_nax_qmm",
        input_names=["x", "w", "scales", "biases"],
        output_names=["y"],
        source=_SOURCE,
        header=header,
        ensure_row_contiguous=True,
    )


def _on_metal_gpu() -> bool:
    if not mx.metal.is_available():
        return False
    try:
        return mx.default_device() == mx.gpu
    except Exception:
        return False


def available() -> bool:
    """Whether this process can dispatch the skinny NAX kernel (env, device, headers)."""
    if not enabled() or _BROKEN_REASON is not None:
        return False
    if not _on_metal_gpu() or not nax_detect.nax_available():
        return False
    return _nax_header() is not None


def _is_array_like(obj: Any) -> bool:
    return (
        obj is not None
        and hasattr(obj, "shape")
        and hasattr(obj, "dtype")
        and hasattr(obj, "ndim")
    )


def applies(
    x: Any,
    codes: Any,
    scales: Any,
    biases: Any,
    *,
    bits: int,
    group_size: int,
    mode: str = "affine",
    min_rows: int | None = None,
) -> bool:
    """Metadata-only eligibility check (zero evals, zero host syncs)."""
    if mode != "affine":
        return False
    if int(bits) not in SUPPORTED_BITS or int(group_size) not in SUPPORTED_GROUPS:
        return False
    if not (
        _is_array_like(x)
        and _is_array_like(codes)
        and _is_array_like(scales)
        and _is_array_like(biases)
    ):
        return False
    if x.ndim < 2 or x.dtype not in SUPPORTED_DTYPES:
        return False
    if codes.ndim != 2 or codes.dtype != mx.uint32:
        return False
    if scales.ndim != 2 or scales.dtype != x.dtype:
        return False
    if biases.ndim != 2 or biases.dtype != x.dtype:
        return False
    k = int(x.shape[-1])
    if k <= 0:
        return False
    rows = 1
    for dim in x.shape[:-1]:
        rows *= int(dim)
    eff_min = resolved_min_rows() if min_rows is None else max(1, int(min_rows))
    if not (eff_min <= rows <= MAX_ROWS):
        return False
    n = int(codes.shape[0])
    gs = int(group_size)
    b = int(bits)
    if n <= 0 or n % BN != 0:
        return False
    if k % gs != 0 or k % 32 != 0 or (k * b) % 32 != 0:
        return False
    if int(codes.shape[1]) != (k * b) // 32:
        return False
    expected_groups = (n, k // gs)
    if tuple(int(d) for d in scales.shape) != expected_groups:
        return False
    if tuple(int(d) for d in biases.shape) != expected_groups:
        return False
    return available()


def _launch_spec(rows: int, n: int, k: int, dtype: mx.Dtype, bits: int, group_size: int, *, paired=False):
    bm = select_tile_m(rows)
    bn, bk = (32, 32) if paired else (BN, select_tile_k(k))
    wm = bm // 16
    wn = bn // 32
    threads = wm * wn * 32
    aligned_m = rows % bm == 0
    grid = ((n // bn) * threads, (rows + bm - 1) // bm, 1)
    threadgroup = (threads, 1, 1)
    template = [
        ("T", dtype),
        ("BITS", int(bits)),
        ("GS", int(group_size)),
        ("BM", bm),
        ("BK", bk),
        ("ALIGNED_M", aligned_m),
    ]
    return grid, threadgroup, template


def _gate_up(x, gate, up):
    rows, k = x.shape[-2:]
    n = gate.weight.shape[0]
    grid, tg, template = _launch_spec(rows, n, k, x.dtype, gate.bits, gate.group_size, paired=True)
    return _kernel(paired=True)(
        inputs=[x.reshape(rows, k), gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases],
        template=template, grid=(*grid[:2], 2), threadgroup=tg,
        output_shapes=[(1, rows, n)] * 2, output_dtypes=[x.dtype] * 2,
    )


class DensePrefillPair:
    """Per-model admission at the actual prefill width. No host checks in a recorded program."""

    def __init__(self, proofs):
        self.proofs = proofs
        self.plans = {}

    def __call__(self, x, gate, up):
        from mtplx.attention_context import current_attention_phase
        from mtplx.compile_state import in_compiled_step_body

        if current_attention_phase() != "prefill" or in_compiled_step_body() or not available():
            return None
        key = (x.shape[1], x.shape[2], gate.weight.shape[0], gate.bits, gate.group_size, str(x.dtype))
        if key not in self.plans:
            from mtplx.engine import runtime as native

            if not native.available() or native.engine().recording():
                return None
            plan, why = self._admit(x, gate, up, key)
            if not plan:
                self._decline(key, why)
            else:
                self.plans[key] = True
        if not self.plans[key]:
            return None
        try:
            pair = _gate_up(x, gate, up)
        except (RuntimeError, ValueError, TypeError) as exc:
            self._decline(key, str(exc))
            return None
        _bump("calls")
        return pair

    def _decline(self, key, reason):
        from mtplx.backends import fences

        self.plans[key] = False
        _bump("fallbacks")
        fences.count_decline("nax_prefill_gate_up", reason)
        print(f"[nax-prefill-gate-up] {key}: {reason}. Keeping stock projections.", file=sys.stderr, flush=True)

    def _admit(self, x, gate, up, key):
        from .expert_block import products
        from .expert_block.geometry import pack
        from .first_use import Mismatch, gpu_minima

        def stock(a):
            return gate(a), up(a)

        def candidate(a):
            return _gate_up(a, gate, up)

        def prove():
            for sample in (x, mx.random.normal(x.shape, key=mx.random.key(53)).astype(x.dtype)):
                want, got = stock(sample), candidate(sample)
                if not all(products.same(a, b) for a, b in zip(want, got, strict=True)):
                    return None, Mismatch("prefill gate/up bits differ")
            return True, None

        def race(_):
            return gpu_minima(stock, candidate, [x], pinned=(*pack(gate), *pack(up)))

        return self.proofs.decide("nax_prefill_gate_up", key, prove, race=race, idle=False)


def skinny_nax_qmm(
    x: mx.array,
    codes: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    *,
    bits: int,
    group_size: int,
    mode: str = "affine",
    min_rows: int | None = None,
) -> mx.array | None:
    """Compute ``x @ dequantize(codes, scales, biases).T`` for ``M`` in ``[min_rows, 48]``.

    Default ``min_rows`` is ``9`` in lossless mode and ``2`` inside S-Mode
    verify (or when overridden via ``MTPLX_SKINNY_NAX_QMM_MIN_ROWS``). Unaligned
    ``M`` (including odd ``M = 3, 5, 7``) routes through ``load_safe`` /
    ``store_safe`` with zero out-of-bounds memory accesses.

    Returns the projected array of shape ``(*x.shape[:-1], N)`` in ``x.dtype``,
    or ``None`` when the caller should fall back to ``mx.quantized_matmul``.
    """
    global _BROKEN_REASON

    if not applies(
        x,
        codes,
        scales,
        biases,
        bits=bits,
        group_size=group_size,
        mode=mode,
        min_rows=min_rows,
    ):
        _bump("fallbacks")
        return None

    kernel = _kernel()
    if kernel is None:
        _bump("fallbacks")
        return None

    lead = tuple(int(d) for d in x.shape[:-1])
    k = int(x.shape[-1])
    rows = 1
    for dim in lead:
        rows *= dim
    n = int(codes.shape[0])
    flat_x = x.reshape(rows, k)
    grid, threadgroup, template = _launch_spec(
        rows, n, k, x.dtype, int(bits), int(group_size)
    )
    try:
        (y,) = kernel(
            inputs=[flat_x, codes, scales, biases],
            template=template,
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(rows, n)],
            output_dtypes=[x.dtype],
        )
    except (RuntimeError, ValueError, TypeError) as exc:
        with _LOCK:
            first = _BROKEN_REASON is None
            _BROKEN_REASON = f"{type(exc).__name__}: {exc}"[:400]
            _STATS["launch_errors"] += 1
            _STATS["fallbacks"] += 1
        if first:
            print(
                "[skinny-nax-qmm] kernel launch failed; falling back to "
                f"mx.quantized_matmul for this process ({_BROKEN_REASON})",
                file=sys.stderr,
                flush=True,
            )
        return None

    _bump("calls")
    return y.reshape(*lead, n)


def render_offline_metal_source(
    *,
    dtype_name: str,
    bits: int,
    group_size: int,
    bm: int,
    bk: int = 64,
    aligned_m: bool = True,
) -> str:
    """Build a standalone Metal translation unit for offline ``xcrun metal`` checks.

    Reads MLX's installed headers dynamically (never duplicating them in the
    repo) and instantiates the kernel template with the exact signature MLX
    generates for ``mx.fast.metal_kernel``.
    """
    if dtype_name not in ("bfloat16_t", "half"):
        raise ValueError(f"unsupported dtype_name {dtype_name!r}")
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"unsupported bits {bits!r}")
    if group_size not in SUPPORTED_GROUPS:
        raise ValueError(f"unsupported group_size {group_size!r}")
    if bm not in (16, 32, 48):
        raise ValueError(f"unsupported bm {bm!r}")
    if bk not in (32, 64):
        raise ValueError(f"unsupported bk {bk!r}")

    header = _nax_header()
    if header is None:
        raise RuntimeError("installed MLX tensor_tiles headers unavailable")
    include_root = Path(mx.__file__).resolve().parent / "include"
    prelude = include_root / "mlx/backend/metal/kernels/utils.h"
    if not prelude.is_file():
        raise RuntimeError(f"MLX prelude header missing: {prelude}")

    aligned_lit = "true" if aligned_m else "false"
    return (
        "#include <metal_stdlib>\n"
        '#include "mlx/backend/metal/kernels/utils.h"\n'
        f"{header}\n"
        "template <typename T, int BITS, int GS, int BM, int BK, bool ALIGNED_M>\n"
        "[[kernel]] void mtplx_skinny_nax_qmm(\n"
        "    const device T* x [[buffer(0)]],\n"
        "    const device uint32_t* w [[buffer(1)]],\n"
        "    const device T* scales [[buffer(2)]],\n"
        "    const device T* biases [[buffer(3)]],\n"
        "    device T* y [[buffer(4)]],\n"
        "    const constant int* x_shape [[buffer(5)]],\n"
        "    const constant int* w_shape [[buffer(6)]],\n"
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n"
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {\n"
        f"{_SOURCE}\n"
        "}\n\n"
        f"template [[host_name(\"mtplx_skinny_nax_qmm_{dtype_name}_b{bits}_g{group_size}_bm{bm}_bk{bk}_a{int(aligned_m)}\")]]\n"
        f"[[kernel]] void mtplx_skinny_nax_qmm<{dtype_name}, {bits}, {group_size}, {bm}, {bk}, {aligned_lit}>(\n"
        f"    const device {dtype_name}* x [[buffer(0)]],\n"
        "    const device uint32_t* w [[buffer(1)]],\n"
        f"    const device {dtype_name}* scales [[buffer(2)]],\n"
        f"    const device {dtype_name}* biases [[buffer(3)]],\n"
        f"    device {dtype_name}* y [[buffer(4)]],\n"
        "    const constant int* x_shape [[buffer(5)]],\n"
        "    const constant int* w_shape [[buffer(6)]],\n"
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n"
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]);\n"
    )
