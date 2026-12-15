"""R10: the R09 hyper read at verify widths.

Opt-in only with MTPLX_R10_VERIFY=1. Default off on all chips, because it is
not bit-exact with the stock fp16 verify chain.

The stock verify read on GPU generation 13 is the fp16 chain (about eleven
kernels, 8.4 MB of fp16 weights per site, 127 us per site at 4 rows). R10 runs
the four R09 kernels (partial sums with the pending write, norm, down GEMV,
up GEMV) on ``rows`` rows with the v3 8-bit pack (4.5 MB per site).

Per row the arithmetic and the sum order are those of the width-1 R09 read
(= v3, the AR read). So a row is intended to be bit-equal to the AR read of
that row. It is NOT the arithmetic of the stock fp16 verify chain.

``loop`` selects where the rows go: True = one simdgroup computes all rows of
one output (weights read once), False = one simdgroup per (row, output).

The RMS reduction uses the reduction order of hyper_connection_v3: per row
and stream, 32 virtual simdgroups sum at stride 1024 (NORM_PASSES = 1024 / TG
passes of a TG = 256 threadgroup), and one full 32-lane simd_sum adds the 32
partials.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

_QGS = 64
CALLS: dict = {}
_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""


def _src_part(hc: int, hidden: int, write: bool) -> str:
    if write:
        load = """
        const T p = bo[r * GROUP + (i - g * GROUP)] * inj[r * HC + g];
        const T xh = h[off + i] + p;
        xw[off + i] = xh;
        const float xv = (float)xh;"""
    else:
        load = """
        const float xv = (float)x[off + i];"""
    return f"""
    constexpr int HC = {hc};
    constexpr int GROUP = {hidden};
    constexpr int K = HC * GROUP;
    constexpr int TG = 256;
    constexpr int NSG = TG / 32;
    constexpr int NORM_PASSES = 1024 / TG;
    const uint lane = thread_position_in_threadgroup.x;
    const uint sga = threadgroup_position_in_grid.x;
    const uint r = sga / (HC * NSG);
    const uint sgi = sga % (HC * NSG);
    const uint g = sgi / NSG;
    const uint sg = sgi % NSG;
    const int off = (int)r * K;
    const int tid = (int)(sg * 32 + lane);
    // Pass `pass` is v3 virtual simdgroup sg + pass * NSG (stride 1024, v3 order).
    for (int pass = 0; pass < NORM_PASSES; ++pass) {{
        float part = 0.0f;
        for (int d = tid + pass * TG; d < GROUP; d += 1024) {{
            const int i = (int)g * GROUP + d;{load}
            part += xv * xv;
        }}
        const float v = simd_sum(part);
        if (lane == 0) ps[(r * HC + g) * 32 + sg + pass * NSG] = v;
    }}
"""


def _src_norm2(hc: int, hidden: int) -> str:
    return f"""
    constexpr int HC = {hc};
    constexpr int GROUP = {hidden};
    constexpr int K = HC * GROUP;
    const uint lane = thread_position_in_threadgroup.x;
    const uint idx = threadgroup_position_in_grid.x * 32 + lane;
    const uint r = idx / K;
    const uint i = idx % K;
    const uint g = i / GROUP;
    const float acc = simd_sum(ps[(r * HC + g) * 32 + lane]);
    const float rr = metal::rsqrt(acc / (float)GROUP + 1e-6f);
    nx[idx] = (float)x[idx] * (float)wn[i] * rr;
"""


def _src_down(hc: int, hidden: int, lowrank: int, tg: int, nrow: int) -> str:
    return f"""
    constexpr int HC = {hc};
    constexpr int GROUP = {hidden};
    constexpr int K = HC * GROUP;
    constexpr int QGS = {_QGS};
    constexpr int NGROUPS = K / QGS;
    constexpr int N_DOWN = {lowrank};
    constexpr int N_TOTAL = N_DOWN + HC;
    constexpr int TG = {tg};
    constexpr int NSG = TG / 32;
    constexpr int NR = {nrow};
    constexpr float INV_HC = 1.0f / (float)HC;

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint n = threadgroup_position_in_grid.x * NSG + sg;
    const uint r0 = threadgroup_position_in_grid.y;
    if (n >= (uint)N_TOTAL) return;

    const device uint32_t* wrow = qw + (size_t)n * (K / 4);
    const size_t sb_off = (size_t)n * NGROUPS;
    float acc[NR];
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;
    for (int g = (int)lane; g < NGROUPS; g += 32) {{
        const float s = (float)qs[sb_off + g];
        const float b = (float)qb[sb_off + g];
        const device uint32_t* wg = wrow + g * (QGS / 4);
        const int base = g * QGS;
        float qacc[NR];
        float nsum[NR];
        for (int r = 0; r < NR; ++r) {{ qacc[r] = 0.0f; nsum[r] = 0.0f; }}
        for (int wi = 0; wi < QGS / 4; ++wi) {{
            const uint32_t word = wg[wi];
            const int i0 = base + wi * 4;
            for (int by = 0; by < 4; ++by) {{
                const float w = (float)((word >> (8 * by)) & 0xFF);
                for (int r = 0; r < NR; ++r) {{
                    const float v = nx[(r0 + r) * K + i0 + by];
                    qacc[r] += w * v;
                    nsum[r] += v;
                }}
            }}
        }}
        for (int r = 0; r < NR; ++r) acc[r] += s * qacc[r] + b * nsum[r];
    }}
    for (int r = 0; r < NR; ++r) {{
        const float a = simd_sum(acc[r]);
        if (lane == 0) {{
            const float v = a * INV_HC;
            if (n < (uint)N_DOWN) {{
                mix_out[(r0 + r) * N_DOWN + n] = (T)(v / (1.0f + metal::exp(-v)));
            }} else {{
                inject_out[(r0 + r) * HC + (n - N_DOWN)] = (T)(2.0f / (1.0f + metal::exp(-v)));
            }}
        }}
    }}
"""


def _src_up(hc: int, hidden: int, lowrank: int, tg: int, nrow: int) -> str:
    return f"""
    constexpr int HC = {hc};
    constexpr int GROUP = {hidden};
    constexpr int K = HC * GROUP;
    constexpr int KUP = {lowrank};
    constexpr int QGS = {_QGS};
    constexpr int NG = KUP / QGS;
    constexpr int TG = {tg};
    constexpr int NSG = TG / 32;
    constexpr int NR = {nrow};
    constexpr float INV_HC = 1.0f / (float)HC;

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint d = threadgroup_position_in_grid.x * NSG + sg;
    const uint r0 = threadgroup_position_in_grid.y;
    if (d >= (uint)GROUP) return;

    float acc_mix[NR];
    for (int r = 0; r < NR; ++r) acc_mix[r] = 0.0f;
    for (int h = 0; h < HC; ++h) {{
        const uint row = (uint)h * GROUP + d;
        const device uint32_t* wrow = qw + (size_t)row * (KUP / 4);
        const size_t sb_off = (size_t)row * NG;
        float dot[NR];
        for (int r = 0; r < NR; ++r) dot[r] = 0.0f;
        for (int g = 0; g < NG; ++g) {{
            const float s = (float)qs[sb_off + g];
            const float b = (float)qb[sb_off + g];
            const device uint32_t* wg = wrow + g * (QGS / 4);
            const int base = g * QGS;
            float qacc[NR];
            float msum[NR];
            for (int r = 0; r < NR; ++r) {{ qacc[r] = 0.0f; msum[r] = 0.0f; }}
            for (int wi = (int)lane; wi < QGS / 4; wi += 32) {{
                const uint32_t word = wg[wi];
                const int i0 = base + wi * 4;
                for (int by = 0; by < 4; ++by) {{
                    const float w = (float)((word >> (8 * by)) & 0xFF);
                    for (int r = 0; r < NR; ++r) {{
                        const float mv = (float)mixv[(r0 + r) * KUP + i0 + by];
                        qacc[r] += w * mv;
                        msum[r] += mv;
                    }}
                }}
            }}
            for (int r = 0; r < NR; ++r) dot[r] += s * qacc[r] + b * msum[r];
        }}
        for (int r = 0; r < NR; ++r) {{
            const float dv = simd_sum(dot[r]);
            const float m = 1.0f / (1.0f + metal::exp(-dv));
            acc_mix[r] += m * nx[(r0 + r) * K + h * GROUP + (int)d];
        }}
    }}
    if (lane == 0) {{
        for (int r = 0; r < NR; ++r) y[(r0 + r) * GROUP + d] = (T)(acc_mix[r] * INV_HC);
    }}
"""


@lru_cache(maxsize=16)
def _k_part(hc: int, hidden: int, write: bool):
    return mx.fast.metal_kernel(
        name=f"mtplx_r10_part_hc{hc}_d{hidden}_w{int(write)}",
        input_names=["h", "bo", "inj"] if write else ["x"],
        output_names=["xw", "ps"] if write else ["ps"],
        header=_HEADER,
        source=_src_part(hc, hidden, write),
    )


@lru_cache(maxsize=16)
def _k_norm2(hc: int, hidden: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_r10_norm2_hc{hc}_d{hidden}",
        input_names=["x", "wn", "ps"],
        output_names=["nx"],
        header=_HEADER,
        source=_src_norm2(hc, hidden),
    )


@lru_cache(maxsize=32)
def _k_down(hc: int, hidden: int, lowrank: int, tg: int, nrow: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_r10_down_hc{hc}_d{hidden}_r{lowrank}_tg{tg}_n{nrow}",
        input_names=["nx", "qw", "qs", "qb"],
        output_names=["mix_out", "inject_out"],
        header=_HEADER,
        source=_src_down(hc, hidden, lowrank, tg, nrow),
    )


@lru_cache(maxsize=32)
def _k_up(hc: int, hidden: int, lowrank: int, tg: int, nrow: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_r10_up_hc{hc}_d{hidden}_r{lowrank}_tg{tg}_n{nrow}",
        input_names=["nx", "mixv", "qw", "qs", "qb"],
        output_names=["y"],
        header=_HEADER,
        source=_src_up(hc, hidden, lowrank, tg, nrow),
    )


def r10_part(x, rows: int, hc: int, hidden: int, pending=None):
    """x [rows, K]. Returns (written [rows, K], partial sums float32 [rows * hc * 32]).

    The partials are the 32 v3 partials per row and stream.
    """
    k = hc * hidden
    grid = (rows * hc * 256, 1, 1)
    if pending is None:
        (ps,) = _k_part(hc, hidden, False)(
            inputs=[x], template=[("T", x.dtype)], grid=grid, threadgroup=(32, 1, 1),
            output_shapes=[(rows * hc * 32,)], output_dtypes=[mx.float32],
        )
        return x, ps
    bo, inj = pending
    xw, ps = _k_part(hc, hidden, True)(
        inputs=[x, bo, inj], template=[("T", x.dtype)], grid=grid, threadgroup=(32, 1, 1),
        output_shapes=[(rows, k), (rows * hc * 32,)], output_dtypes=[x.dtype, mx.float32],
    )
    return xw, ps


def r10_norm2(xw, wn, ps, rows: int, hc: int, hidden: int):
    (nx,) = _k_norm2(hc, hidden)(
        inputs=[xw, wn, ps], template=[("T", xw.dtype)], grid=(rows * hc * hidden, 1, 1),
        threadgroup=(32, 1, 1), output_shapes=[(rows, hc * hidden)], output_dtypes=[mx.float32],
    )
    return nx


def _capped_tg(tg: int) -> int:
    from mtplx.kernels.hc_prefill import device_high_register_threadgroup_cap

    cap = int(device_high_register_threadgroup_cap())
    return max(32, (min(int(tg), cap) // 32) * 32)


def r10_down(nx, pack, rows: int, hc: int, hidden: int, lowrank: int, dtype, tg: int = 64,
             loop: bool = True):
    tg = _capped_tg(tg)
    nsg = tg // 32
    n_tgs = (lowrank + hc + nsg - 1) // nsg
    return _k_down(hc, hidden, lowrank, tg, rows if loop else 1)(
        inputs=[nx, pack[0], pack[1], pack[2]], template=[("T", dtype)],
        grid=(n_tgs * tg, 1 if loop else rows, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(rows, lowrank), (rows, hc)], output_dtypes=[dtype, dtype],
    )


def r10_up(nx, mix, pack, rows: int, hc: int, hidden: int, lowrank: int, dtype, tg: int = 256,
           loop: bool = True):
    tg = _capped_tg(tg)
    nsg = tg // 32
    d_tgs = (hidden + nsg - 1) // nsg
    (y,) = _k_up(hc, hidden, lowrank, tg, rows if loop else 1)(
        inputs=[nx, mix, pack[3], pack[4], pack[5]], template=[("T", dtype)],
        grid=(d_tgs * tg, 1 if loop else rows, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(rows, hidden)], output_dtypes=[dtype],
    )
    return y


def r10_read_rows(x, wn, pack, hc: int, hidden: int, lowrank: int, pending=None,
                  tg_down: int = 64, tg_up: int = 256, loop_down: bool = True,
                  loop_up: bool = True):
    """x [rows, K], pending = (block_out [rows, hidden], inject [rows, hc]) or None.

    Returns (mixed [rows, hidden], inject [rows, hc], written [rows, K]).
    """
    if hidden % 256:
        raise ValueError("r10 needs hidden % 256 == 0")
    rows = int(x.shape[0])
    xw, ps = r10_part(x, rows, hc, hidden, pending)
    nx = r10_norm2(xw, wn, ps, rows, hc, hidden)
    mix, inject = r10_down(nx, pack, rows, hc, hidden, lowrank, x.dtype, tg_down, loop_down)
    mixed = r10_up(nx, mix, pack, rows, hc, hidden, lowrank, x.dtype, tg_up, loop_up)
    return mixed, inject, xw


# ---- vec: the rows as one float4 -------------------------------------------------------------
# normed and the silu mix are stored row-interleaved ([K, 4] and [lowrank, 4]). A weight byte is
# decoded once and multiplies a float4 (one component per row). Each component runs the scalar
# op sequence of the width-1 kernel. Rows above ``rows`` are zero.


def _src_norm2_vec(hc: int, hidden: int, nrow: int) -> str:
    return f"""
    constexpr int HC = {hc};
    constexpr int GROUP = {hidden};
    constexpr int K = HC * GROUP;
    constexpr int NR = {nrow};
    const uint lane = thread_position_in_threadgroup.x;
    const uint idx = threadgroup_position_in_grid.x * 32 + lane;
    const uint r = idx / K;
    const uint i = idx % K;
    const uint g = i / GROUP;
    if (r >= (uint)NR) {{
        nx[i * 4 + r] = 0.0f;
        return;
    }}
    const float acc = simd_sum(ps[(r * HC + g) * 32 + lane]);
    const float rr = metal::rsqrt(acc / (float)GROUP + 1e-6f);
    nx[i * 4 + r] = (float)x[idx] * (float)wn[i] * rr;
"""


def _src_down_vec(hc: int, hidden: int, lowrank: int, tg: int, nrow: int) -> str:
    return f"""
    constexpr int HC = {hc};
    constexpr int GROUP = {hidden};
    constexpr int K = HC * GROUP;
    constexpr int QGS = {_QGS};
    constexpr int NGROUPS = K / QGS;
    constexpr int N_DOWN = {lowrank};
    constexpr int N_TOTAL = N_DOWN + HC;
    constexpr int TG = {tg};
    constexpr int NSG = TG / 32;
    constexpr int NR = {nrow};
    constexpr float INV_HC = 1.0f / (float)HC;

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint n = threadgroup_position_in_grid.x * NSG + sg;
    if (n >= (uint)N_TOTAL) return;

    const device uint32_t* wrow = qw + (size_t)n * (K / 4);
    const size_t sb_off = (size_t)n * NGROUPS;
    float4 acc = float4(0.0f);
    for (int g = (int)lane; g < NGROUPS; g += 32) {{
        const float s = (float)qs[sb_off + g];
        const float b = (float)qb[sb_off + g];
        const device uint32_t* wg = wrow + g * (QGS / 4);
        const int base = g * QGS;
        float4 qacc = float4(0.0f);
        float4 nsum = float4(0.0f);
        for (int wi = 0; wi < QGS / 4; ++wi) {{
            const uint32_t word = wg[wi];
            const int i0 = base + wi * 4;
            for (int by = 0; by < 4; ++by) {{
                const int j = (i0 + by) * 4;
                const float4 v = float4(nx[j], nx[j + 1], nx[j + 2], nx[j + 3]);
                qacc += (float)((word >> (8 * by)) & 0xFF) * v;
                nsum += v;
            }}
        }}
        acc += s * qacc + b * nsum;
    }}
    float4 a;
    a.x = simd_sum(acc.x);
    a.y = simd_sum(acc.y);
    a.z = simd_sum(acc.z);
    a.w = simd_sum(acc.w);
    if (lane == 0) {{
        const float4 v = a * INV_HC;
        if (n < (uint)N_DOWN) {{
            for (int r = 0; r < 4; ++r) {{
                mix_out[n * 4 + r] = (T)(v[r] / (1.0f + metal::exp(-v[r])));
            }}
        }} else {{
            for (int r = 0; r < NR; ++r) {{
                inject_out[r * HC + (n - N_DOWN)] = (T)(2.0f / (1.0f + metal::exp(-v[r])));
            }}
        }}
    }}
"""


def _src_up_vec(hc: int, hidden: int, lowrank: int, tg: int, nrow: int) -> str:
    return f"""
    constexpr int HC = {hc};
    constexpr int GROUP = {hidden};
    constexpr int KUP = {lowrank};
    constexpr int QGS = {_QGS};
    constexpr int NG = KUP / QGS;
    constexpr int TG = {tg};
    constexpr int NSG = TG / 32;
    constexpr int NR = {nrow};
    constexpr float INV_HC = 1.0f / (float)HC;

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint d = threadgroup_position_in_grid.x * NSG + sg;
    if (d >= (uint)GROUP) return;

    float4 acc_mix = float4(0.0f);
    for (int h = 0; h < HC; ++h) {{
        const uint row = (uint)h * GROUP + d;
        const device uint32_t* wrow = qw + (size_t)row * (KUP / 4);
        const size_t sb_off = (size_t)row * NG;
        float4 dot = float4(0.0f);
        for (int g = 0; g < NG; ++g) {{
            const float s = (float)qs[sb_off + g];
            const float b = (float)qb[sb_off + g];
            const device uint32_t* wg = wrow + g * (QGS / 4);
            const int base = g * QGS;
            float4 qacc = float4(0.0f);
            float4 msum = float4(0.0f);
            for (int wi = (int)lane; wi < QGS / 4; wi += 32) {{
                const uint32_t word = wg[wi];
                const int i0 = base + wi * 4;
                for (int by = 0; by < 4; ++by) {{
                    const int j = (i0 + by) * 4;
                    const float4 mv = float4((float)mixv[j], (float)mixv[j + 1],
                                             (float)mixv[j + 2], (float)mixv[j + 3]);
                    qacc += (float)((word >> (8 * by)) & 0xFF) * mv;
                    msum += mv;
                }}
            }}
            dot += s * qacc + b * msum;
        }}
        float4 dv;
        dv.x = simd_sum(dot.x);
        dv.y = simd_sum(dot.y);
        dv.z = simd_sum(dot.z);
        dv.w = simd_sum(dot.w);
        const int j = (h * GROUP + (int)d) * 4;
        const float4 nv = float4(nx[j], nx[j + 1], nx[j + 2], nx[j + 3]);
        for (int r = 0; r < 4; ++r) {{
            const float m = 1.0f / (1.0f + metal::exp(-dv[r]));
            acc_mix[r] += m * nv[r];
        }}
    }}
    if (lane == 0) {{
        for (int r = 0; r < NR; ++r) y[r * GROUP + d] = (T)(acc_mix[r] * INV_HC);
    }}
"""


@lru_cache(maxsize=16)
def _k_norm2_vec(hc: int, hidden: int, nrow: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_r10_norm2v_hc{hc}_d{hidden}_n{nrow}",
        input_names=["x", "wn", "ps"], output_names=["nx"],
        header=_HEADER, source=_src_norm2_vec(hc, hidden, nrow),
    )


@lru_cache(maxsize=32)
def _k_down_vec(hc: int, hidden: int, lowrank: int, tg: int, nrow: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_r10_downv_hc{hc}_d{hidden}_r{lowrank}_tg{tg}_n{nrow}",
        input_names=["nx", "qw", "qs", "qb"], output_names=["mix_out", "inject_out"],
        header=_HEADER, source=_src_down_vec(hc, hidden, lowrank, tg, nrow),
    )


@lru_cache(maxsize=32)
def _k_up_vec(hc: int, hidden: int, lowrank: int, tg: int, nrow: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_r10_upv_hc{hc}_d{hidden}_r{lowrank}_tg{tg}_n{nrow}",
        input_names=["nx", "mixv", "qw", "qs", "qb"], output_names=["y"],
        header=_HEADER, source=_src_up_vec(hc, hidden, lowrank, tg, nrow),
    )


def r10_norm2_vec(xw, wn, ps, rows: int, hc: int, hidden: int):
    (nx,) = _k_norm2_vec(hc, hidden, rows)(
        inputs=[xw, wn, ps], template=[("T", xw.dtype)], grid=(4 * hc * hidden, 1, 1),
        threadgroup=(32, 1, 1), output_shapes=[(hc * hidden, 4)], output_dtypes=[mx.float32],
    )
    return nx


def r10_down_vec(nx, pack, rows: int, hc: int, hidden: int, lowrank: int, dtype, tg: int = 64):
    tg = _capped_tg(tg)
    nsg = tg // 32
    n_tgs = (lowrank + hc + nsg - 1) // nsg
    return _k_down_vec(hc, hidden, lowrank, tg, rows)(
        inputs=[nx, pack[0], pack[1], pack[2]], template=[("T", dtype)],
        grid=(n_tgs * tg, 1, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(lowrank, 4), (rows, hc)], output_dtypes=[dtype, dtype],
    )


def r10_up_vec(nx, mix, pack, rows: int, hc: int, hidden: int, lowrank: int, dtype, tg: int = 256):
    tg = _capped_tg(tg)
    nsg = tg // 32
    d_tgs = (hidden + nsg - 1) // nsg
    (y,) = _k_up_vec(hc, hidden, lowrank, tg, rows)(
        inputs=[nx, mix, pack[3], pack[4], pack[5]], template=[("T", dtype)],
        grid=(d_tgs * tg, 1, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(rows, hidden)], output_dtypes=[dtype],
    )
    return y


def r10_read_vec(x, wn, pack, hc: int, hidden: int, lowrank: int, pending=None,
                 tg_down: int = 64, tg_up: int = 256):
    """x [rows, K] with 2 <= rows <= 4. Returns (mixed [rows, hidden], inject [rows, hc], written)."""
    if hidden % 256:
        raise ValueError("r10 needs hidden % 256 == 0")
    rows = int(x.shape[0])
    if not 1 <= rows <= 4:
        raise ValueError("r10 vec serves 1 to 4 rows")
    xw, ps = r10_part(x, rows, hc, hidden, pending)
    nx = r10_norm2_vec(xw, wn, ps, rows, hc, hidden)
    mix, inject = r10_down_vec(nx, pack, rows, hc, hidden, lowrank, x.dtype, tg_down)
    mixed = r10_up_vec(nx, mix, pack, rows, hc, hidden, lowrank, x.dtype, tg_up)
    return mixed, inject, xw


def r10_read(x, wn, pack, hc: int, hidden: int, lowrank: int, pending=None):
    """Entry for the model. MTPLX_R10_MODE: mix (default: down grid + up loop), vec, grid, loop."""
    import os

    CALLS[int(x.shape[0])] = CALLS.get(int(x.shape[0]), 0) + 1  # trace-time count, by rows
    mode = (os.environ.get("MTPLX_R10_MODE") or "mix").strip().lower()
    if mode == "vec":
        return r10_read_vec(x, wn, pack, hc, hidden, lowrank, pending)
    modes = {"mix": (False, True), "grid": (False, False), "loop": (True, True)}
    if mode not in modes:
        raise ValueError(f"unsupported MTPLX_R10_MODE={mode!r}, expected one of {sorted([*modes, 'vec'])}")
    ld, lu = modes[mode]
    return r10_read_rows(x, wn, pack, hc, hidden, lowrank, pending, loop_down=ld, loop_up=lu)
