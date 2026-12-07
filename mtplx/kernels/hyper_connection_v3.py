"""Wide fused hyper-connection read, v3: two dispatches, 8-bit weights.

The eager hyper read is ~10 small ops over bf16/fp16 weights per read. v3
keeps the module weights in their native float dtype for prefill and bakes
a kernel-private 8-bit affine pack at prepare time:

  R1: grouped-rms norm scales + the K = hc_count * hidden_size GEMV for
      down (lowrank rows) with the hc_count inject rows FOLDED IN as rows
      lowrank..lowrank+hc_count-1 (same shape, one stream); silu on the
      down half, 2*sigmoid(x/hc_count) on the inject half.
  R2: the K=lowrank up-GEMV per (hc, d) with sigmoid, then the mix*normed
      hc-mean — one simdgroup per output d owns all hc_count rows.

Parameterized by (hc_count, hidden_size, lowrank, tg_size) so both
Flash-Next (4, 2560, 320) and Qwen4-35B-A3B (4, 2048, 256) work in both
bfloat16 and float16, with automatic threadgroup selection (1024 on GPUs
that support it, falling back to 256 on M1/M2/M3 GPUs whose register-heavy
pipelines cap below 1024). Quantization contract: mx.quantize affine,
group_size 64, bits 8 — q u32-packed 4 values/word little-endian,
w = scale*q + bias.
"""

from __future__ import annotations

import re
from functools import lru_cache

import mlx.core as mx

from mtplx.nax_detect import gpu_architecture

_QGS = 64
_DEFAULT_HC_COUNT = 4
_DEFAULT_HIDDEN_SIZE = 2560
_DEFAULT_LOWRANK = 320
_TG_FAST = 1024
_TG_SAFE = 256
_ARCH_GEN_RE = re.compile(r"(\d{2})([pgsd])$")


def _preferred_tg_candidates(architecture: str | None) -> tuple[int, ...]:
    """Ordered threadgroup sizes to probe for this GPU architecture.

    M4/M5 (g16+, non-phone) prefer 1024 threads and fall back to 256 if a
    pipeline caps lower. M1/M2/M3 (g13-g15), phone class, or unknown GPUs
    use 256 (8 simdgroups, <= 384): immune to M1/M2 register-heavy TG caps
    and 1.3-1.5x faster on M1 Ultra due to 3.7x higher threadgroup occupancy.
    """
    if isinstance(architecture, str):
        match = _ARCH_GEN_RE.search(architecture.lower())
        if match is not None:
            gen = int(match.group(1))
            suffix = match.group(2)
            if gen >= 16 and suffix != "p":
                return (_TG_FAST, _TG_SAFE)
    return (_TG_SAFE,)

_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""


def supports_geometry(hc_count: int, hidden_size: int, lowrank: int) -> bool:
    """Return True if (hc_count, hidden_size, lowrank) fits the v3 kernel contract."""
    if hc_count < 1 or hidden_size < 1 or lowrank < _QGS:
        return False
    if lowrank % _QGS != 0:
        return False
    return (hc_count * hidden_size) % _QGS == 0


def _validate_tg_size(tg_size: int) -> None:
    if tg_size < 32 or tg_size > 1024 or tg_size % 32 != 0:
        raise ValueError(
            f"tg_size must be a multiple of 32 in [32, 1024], got {tg_size}"
        )


def _source_r1(hc_count: int, hidden_size: int, lowrank: int, tg_size: int) -> str:
    # One simdgroup per output row n of the folded [lowrank + hc_count, K]
    # 8-bit matrix. The threadgroup first cooperatively computes the hc_count
    # grouped-rms scales (shared across its NSG simdgroups), then each
    # simdgroup dots its row against normed(x) = x * w_norm * rms[g].
    # The x^2 loop strides on the ABSOLUTE row index i (not the index inside
    # a group), as the original single-shape kernel did. So the thread that
    # owns each element, and the simdgroup order of the partial sums, does
    # not change with the shape parameters. At (4, 2560, 320, TG 1024) the
    # loop is the original source with only the constants substituted.
    part_init = ", ".join(["0.0f"] * hc_count)
    return f"""
    constexpr int HC = {hc_count};
    constexpr int GROUP = {hidden_size};
    constexpr int K = HC * GROUP;
    constexpr int QGS = {_QGS};
    constexpr int NGROUPS = K / QGS;
    constexpr int N_DOWN = {lowrank};
    constexpr int N_TOTAL = N_DOWN + HC;
    constexpr int TG = {tg_size};
    constexpr int NSG = TG / 32;
    constexpr float INV_HC = 1.0f / (float)HC;
    constexpr bool GROUP_ALIGNED = (GROUP % QGS) == 0;

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint n = threadgroup_position_in_grid.x * NSG + sg;
    const uint row_idx = threadgroup_position_in_grid.y;
    const size_t x_off = (size_t)row_idx * K;

    threadgroup float tg_sums[HC];
    threadgroup float tg_partial[NSG];

    // Cooperative x^2 group sums (all TG threads).
    float part[HC] = {{{part_init}}};
    for (int i = tid; i < K; i += TG) {{
        const float xv = (float)x[x_off + i];
        part[i / GROUP] += xv * xv;
    }}
    for (int g = 0; g < HC; ++g) {{
        float v = simd_sum(part[g]);
        if (lane == 0) tg_partial[sg] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {{
            float acc = ((int)lane < NSG) ? tg_partial[lane] : 0.0f;
            acc = simd_sum(acc);
            if (lane == 0) tg_sums[g] = acc;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    float rms[HC];
    for (int g = 0; g < HC; ++g) {{
        rms[g] = metal::rsqrt(tg_sums[g] / (float)GROUP + 1e-6f);
    }}
    if (threadgroup_position_in_grid.x == 0) {{
        const size_t rms_off = (size_t)row_idx * HC;
        for (int g = (int)tid; g < HC; g += TG) {{
            rms_out[rms_off + g] = rms[g];
        }}
    }}
    if (n >= (uint)N_TOTAL) return;

    const device uint32_t* wrow = qw + (size_t)n * (K / 4);
    const size_t sb_off = (size_t)n * NGROUPS;
    float acc = 0.0f;
    for (int g = (int)lane; g < NGROUPS; g += 32) {{
        const float s = (float)qs[sb_off + g];
        const float b = (float)qb[sb_off + g];
        const device uint32_t* wg = wrow + g * (QGS / 4);
        const int base = g * QGS;
        const float r_group = GROUP_ALIGNED ? rms[base / GROUP] : 1.0f;
        float qacc = 0.0f;
        float nsum = 0.0f;
        for (int wi = 0; wi < QGS / 4; ++wi) {{
            const uint32_t word = wg[wi];
            const int i0 = base + wi * 4;
            for (int by = 0; by < 4; ++by) {{
                const int i = i0 + by;
                const float r = GROUP_ALIGNED ? r_group : rms[i / GROUP];
                const float nx = (float)x[x_off + i] * (float)wn[i] * r;
                qacc += (float)((word >> (8 * by)) & 0xFF) * nx;
                nsum += nx;
            }}
        }}
        acc += s * qacc + b * nsum;
    }}
    acc = simd_sum(acc);
    if (lane == 0) {{
        const float v = acc * INV_HC;
        if (n < (uint)N_DOWN) {{
            mix_out[(size_t)row_idx * N_DOWN + n] = (T)(v / (1.0f + metal::exp(-v)));
        }} else {{
            inject_out[(size_t)row_idx * HC + (n - N_DOWN)] =
                (T)(2.0f / (1.0f + metal::exp(-v)));
        }}
    }}
"""


def _source_r2(hc_count: int, hidden_size: int, lowrank: int, tg_size: int) -> str:
    # One simdgroup per output dim d: hc_count K=lowrank up-rows
    # (d, GROUP+d, ...), sigmoid each, hc-mean of sigmoid * normed.
    return f"""
    constexpr int HC = {hc_count};
    constexpr int GROUP = {hidden_size};
    constexpr int K = HC * GROUP;
    constexpr int KUP = {lowrank};
    constexpr int QGS = {_QGS};
    constexpr int NG = KUP / QGS;
    constexpr int TG = {tg_size};
    constexpr int NSG = TG / 32;
    constexpr float INV_HC = 1.0f / (float)HC;

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint d = threadgroup_position_in_grid.x * NSG + sg;
    if (d >= (uint)GROUP) return;

    const uint row_idx = threadgroup_position_in_grid.y;
    const size_t x_off = (size_t)row_idx * K;
    const size_t mix_off = (size_t)row_idx * KUP;
    const size_t rms_off = (size_t)row_idx * HC;
    const size_t y_off = (size_t)row_idx * GROUP;

    float acc_mix = 0.0f;
    for (int h = 0; h < HC; ++h) {{
        const uint row = (uint)h * GROUP + d;
        const device uint32_t* wrow = qw + (size_t)row * (KUP / 4);
        const size_t sb_off = (size_t)row * NG;
        float dot = 0.0f;
        for (int g = 0; g < NG; ++g) {{
            const float s = (float)qs[sb_off + g];
            const float b = (float)qb[sb_off + g];
            const device uint32_t* wg = wrow + g * (QGS / 4);
            const int base = g * QGS;
            float qacc = 0.0f;
            float msum = 0.0f;
            for (int wi = (int)lane; wi < QGS / 4; wi += 32) {{
                const uint32_t word = wg[wi];
                const int i0 = base + wi * 4;
                for (int by = 0; by < 4; ++by) {{
                    const float mv = (float)mixv[mix_off + i0 + by];
                    qacc += (float)((word >> (8 * by)) & 0xFF) * mv;
                    msum += mv;
                }}
            }}
            dot += s * qacc + b * msum;
        }}
        dot = simd_sum(dot);
        const float m = 1.0f / (1.0f + metal::exp(-dot));   // sigmoid
        const int i = h * GROUP + (int)d;
        const float normed = (float)x[x_off + i] * (float)wn[i] * rms_in[rms_off + h];
        acc_mix += m * normed;
    }}
    if (lane == 0) {{
        y[y_off + d] = (T)(acc_mix * INV_HC);
    }}
"""


@lru_cache(maxsize=32)
def _kernel_r1(
    hc_count: int = _DEFAULT_HC_COUNT,
    hidden_size: int = _DEFAULT_HIDDEN_SIZE,
    lowrank: int = _DEFAULT_LOWRANK,
    tg_size: int = 256,
):
    if not supports_geometry(hc_count, hidden_size, lowrank):
        raise ValueError(
            f"unsupported hyper_v3 geometry: hc={hc_count}, hidden={hidden_size}, lowrank={lowrank}"
        )
    _validate_tg_size(tg_size)
    return mx.fast.metal_kernel(
        name=f"mtplx_hyper_v3_r1_hc{hc_count}_d{hidden_size}_r{lowrank}_tg{tg_size}",
        input_names=["x", "wn", "qw", "qs", "qb"],
        output_names=["mix_out", "inject_out", "rms_out"],
        header=_HEADER,
        source=_source_r1(hc_count, hidden_size, lowrank, tg_size),
    )


@lru_cache(maxsize=32)
def _kernel_r2(
    hc_count: int = _DEFAULT_HC_COUNT,
    hidden_size: int = _DEFAULT_HIDDEN_SIZE,
    lowrank: int = _DEFAULT_LOWRANK,
    tg_size: int = 256,
):
    if not supports_geometry(hc_count, hidden_size, lowrank):
        raise ValueError(
            f"unsupported hyper_v3 geometry: hc={hc_count}, hidden={hidden_size}, lowrank={lowrank}"
        )
    _validate_tg_size(tg_size)
    return mx.fast.metal_kernel(
        name=f"mtplx_hyper_v3_r2_hc{hc_count}_d{hidden_size}_r{lowrank}_tg{tg_size}",
        input_names=["x", "wn", "mixv", "rms_in", "qw", "qs", "qb"],
        output_names=["y"],
        header=_HEADER,
        source=_source_r2(hc_count, hidden_size, lowrank, tg_size),
    )


def prepare_v3_pack(module):
    """Quantize this GatedResidual's read weights into the kernel pack.

    Returns (w1_q, w1_s, w1_b, w2_q, w2_s, w2_b) with the inject rows folded
    under the down rows in W1. Native module weights stay untouched (prefill
    and non-v3 paths keep the eager chain).
    """
    down = module.input_mix_weight_down.weight  # [lowrank, K]
    up = module.input_mix_weight_up.weight  # [K, lowrank]
    inject = module.block_inject_weight.weight  # [hc_count, K]
    hc_count = int(inject.shape[0])
    lowrank = int(down.shape[0])
    k = int(down.shape[1])
    if hc_count < 1 or k % hc_count != 0:
        raise ValueError(
            f"invalid GatedResidual weights for v3 pack: down={down.shape}, inject={inject.shape}"
        )
    hidden_size = k // hc_count
    if not supports_geometry(hc_count, hidden_size, lowrank):
        raise ValueError(
            f"unsupported hyper_v3 geometry: hc={hc_count}, hidden={hidden_size}, lowrank={lowrank}"
        )
    w1 = mx.concatenate([down, inject], axis=0)  # [lowrank + hc_count, K]
    w1_q, w1_s, w1_b = mx.quantize(w1, group_size=_QGS, bits=8)
    w2_q, w2_s, w2_b = mx.quantize(up, group_size=_QGS, bits=8)
    pack = tuple(mx.contiguous(t) for t in (w1_q, w1_s, w1_b, w2_q, w2_s, w2_b))
    mx.eval(*pack)
    return pack


def _infer_geometry(
    x_row,
    wn,
    pack,
    hc_count: int | None = None,
    hidden_size: int | None = None,
    lowrank: int | None = None,
) -> tuple[int, int, int]:
    w1_q, w1_s, w1_b, w2_q, w2_s, w2_b = pack
    k = int(w2_q.shape[0])
    inferred_lowrank = int(w2_q.shape[1]) * 4
    inferred_hc = int(w1_q.shape[0]) - inferred_lowrank
    if inferred_hc < 1 or k % inferred_hc != 0:
        raise ValueError(
            f"cannot infer hyper_v3 geometry from pack shapes w1_q={w1_q.shape}, w2_q={w2_q.shape}"
        )
    inferred_hidden = k // inferred_hc

    hc = inferred_hc if hc_count is None else int(hc_count)
    hidden = inferred_hidden if hidden_size is None else int(hidden_size)
    rank = inferred_lowrank if lowrank is None else int(lowrank)

    if (hc, hidden, rank) != (inferred_hc, inferred_hidden, inferred_lowrank):
        raise ValueError(
            f"explicit geometry {(hc, hidden, rank)} disagrees with pack geometry "
            f"{(inferred_hc, inferred_hidden, inferred_lowrank)}"
        )
    if not supports_geometry(hc, hidden, rank):
        raise ValueError(
            f"unsupported hyper_v3 geometry: hc={hc}, hidden={hidden}, lowrank={rank}"
        )
    if x_row.ndim < 1 or int(x_row.shape[-1]) != k:
        raise ValueError(f"expected x_row last dim {k}, got shape {x_row.shape}")
    if wn.ndim != 1 or int(wn.shape[0]) != k:
        raise ValueError(f"expected wn shape ({k},), got {wn.shape}")
    if tuple(w1_q.shape) != (rank + hc, k // 4):
        raise ValueError(f"unexpected w1_q shape {w1_q.shape}")
    if tuple(w1_s.shape) != (rank + hc, k // _QGS) or w1_b.shape != w1_s.shape:
        raise ValueError(
            f"unexpected w1 scales/biases shapes {w1_s.shape}, {w1_b.shape}"
        )
    if tuple(w2_s.shape) != (k, rank // _QGS) or w2_b.shape != w2_s.shape:
        raise ValueError(
            f"unexpected w2 scales/biases shapes {w2_s.shape}, {w2_b.shape}"
        )
    return hc, hidden, rank


def _dispatch_v3(
    x_row,
    wn,
    pack,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    tg_size: int,
):
    w1_q, w1_s, w1_b, w2_q, w2_s, w2_b = pack
    lead = x_row.shape[:-1]
    rows = 1
    for dim in lead:
        rows *= int(dim)
    if rows == 0:
        return (
            mx.zeros((*lead, hidden_size), dtype=x_row.dtype),
            mx.zeros((*lead, hc_count), dtype=x_row.dtype),
        )

    is_1d = x_row.ndim == 1
    x_in = x_row if is_1d else x_row.reshape(-1)
    nsg = tg_size // 32
    n_total = lowrank + hc_count
    n_tgs = (n_total + nsg - 1) // nsg
    d_tgs = (hidden_size + nsg - 1) // nsg

    mix_shape = (lowrank,) if is_1d else (rows * lowrank,)
    hc_shape = (hc_count,) if is_1d else (rows * hc_count,)
    out_shape = (hidden_size,) if is_1d else (rows * hidden_size,)

    r1 = _kernel_r1(hc_count, hidden_size, lowrank, tg_size)
    mix, inject, rms = r1(
        inputs=[x_in, wn, w1_q, w1_s, w1_b],
        template=[("T", x_row.dtype)],
        grid=(n_tgs * tg_size, rows, 1),
        threadgroup=(tg_size, 1, 1),
        output_shapes=[mix_shape, hc_shape, hc_shape],
        output_dtypes=[x_row.dtype, x_row.dtype, mx.float32],
    )
    r2 = _kernel_r2(hc_count, hidden_size, lowrank, tg_size)
    (mixed,) = r2(
        inputs=[x_in, wn, mix, rms, w2_q, w2_s, w2_b],
        template=[("T", x_row.dtype)],
        grid=(d_tgs * tg_size, rows, 1),
        threadgroup=(tg_size, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[x_row.dtype],
    )
    if not is_1d:
        mixed = mixed.reshape(*lead, hidden_size)
        inject = inject.reshape(*lead, hc_count)
    return mixed, inject


@lru_cache(maxsize=32)
def _select_tg_size_cached(
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    dtype: mx.Dtype,
    wn_dtype: mx.Dtype,
    scale_dtype: mx.Dtype,
) -> int | None:
    if not supports_geometry(hc_count, hidden_size, lowrank):
        return None
    if mx.default_device().type != mx.DeviceType.gpu:
        return None
    k = hc_count * hidden_size
    n_total = lowrank + hc_count
    x = mx.zeros((k,), dtype=dtype)
    wn = mx.ones((k,), dtype=wn_dtype)
    pack = (
        mx.zeros((n_total, k // 4), dtype=mx.uint32),
        mx.zeros((n_total, k // _QGS), dtype=scale_dtype),
        mx.zeros((n_total, k // _QGS), dtype=scale_dtype),
        mx.zeros((k, lowrank // 4), dtype=mx.uint32),
        mx.zeros((k, lowrank // _QGS), dtype=scale_dtype),
        mx.zeros((k, lowrank // _QGS), dtype=scale_dtype),
    )
    last_exc: Exception | None = None
    for tg in _preferred_tg_candidates(gpu_architecture()):
        try:
            mx.eval(*_dispatch_v3(x, wn, pack, hc_count, hidden_size, lowrank, tg))
            return tg
        except ValueError as exc:
            last_exc = exc
        except RuntimeError as exc:
            last_exc = exc
            break
    print(
        "[mtplx] fused hyper read v3 disabled: this GPU cannot dispatch "
        f"its pipelines for ({hc_count}, {hidden_size}, {lowrank}, {dtype}); "
        f"using the eager chain ({last_exc})",
        flush=True,
    )
    return None


def select_tg_size(
    hc_count: int = _DEFAULT_HC_COUNT,
    hidden_size: int = _DEFAULT_HIDDEN_SIZE,
    lowrank: int = _DEFAULT_LOWRANK,
    dtype: mx.Dtype = mx.bfloat16,
    *,
    wn_dtype: mx.Dtype | None = None,
    scale_dtype: mx.Dtype | None = None,
) -> int | None:
    """Probe and return the selected threadgroup size (1024 on M4/M5 when
    supported, 256 on M1/M2/M3 or fallback), or None if unsupported."""
    return _select_tg_size_cached(
        int(hc_count),
        int(hidden_size),
        int(lowrank),
        dtype,
        dtype if wn_dtype is None else wn_dtype,
        dtype if scale_dtype is None else scale_dtype,
    )


select_tg_size.cache_clear = _select_tg_size_cached.cache_clear  # type: ignore[attr-defined]


def fused_hyper_read_v3(
    x_row,
    wn,
    pack,
    *,
    hc_count: int | None = None,
    hidden_size: int | None = None,
    lowrank: int | None = None,
    tg_size: int | None = None,
):
    """Fused 8-bit hyper read for one row [K] or multi-row [..., K].

    Infers (hc_count, hidden_size, lowrank) from ``pack`` when not passed
    explicitly, and automatically selects a device-supported threadgroup
    size (1024 when allowed, else 256). Returns (mixed [..., hidden_size],
    inject [..., hc_count]). eps is 1e-6, baked into the kernel.
    """
    hc, hidden, rank = _infer_geometry(
        x_row,
        wn,
        pack,
        hc_count=hc_count,
        hidden_size=hidden_size,
        lowrank=lowrank,
    )
    if tg_size is None:
        tg_size = select_tg_size(
            hc,
            hidden,
            rank,
            x_row.dtype,
            wn_dtype=wn.dtype,
            scale_dtype=pack[1].dtype,
        )
        if tg_size is None:
            raise RuntimeError(
                "fused_hyper_read_v3 is unsupported on this device for "
                f"({hc}, {hidden}, {rank}, {x_row.dtype})"
            )
    else:
        _validate_tg_size(tg_size)
    return _dispatch_v3(x_row, wn, pack, hc, hidden, rank, tg_size)


def device_supports_hyper_v3(
    hc_count: int = _DEFAULT_HC_COUNT,
    hidden_size: int = _DEFAULT_HIDDEN_SIZE,
    lowrank: int = _DEFAULT_LOWRANK,
    dtype: mx.Dtype = mx.bfloat16,
) -> bool:
    """Device-capability probe (issue #400): dispatch both real kernels once
    on dummy inputs to find a supported threadgroup size (1024 on M4/M5,
    falling back to 256 on M1/M2/M3) and cache the verdict."""
    return select_tg_size(hc_count, hidden_size, lowrank, dtype) is not None

