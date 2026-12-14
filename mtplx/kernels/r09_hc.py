"""R09: width-1 hyper read as three lean kernels.

Default: on for Apple M1/M2 when MTPLX_R09_HC is unset, off on M3 and newer.
MTPLX_R09_HC=0 disables it.

The v3 read (hyper_connection_v3) is two dispatches. Its R1 computes the
grouped-rms scales again in each of its 33 threadgroups (8 threadgroup
barriers each) and computes x * w_norm * rms again for each of the 260 rows.
R09 moves that work to one small kernel:

  N: one threadgroup. Optional residual write (hyper + block_out * inject,
     half arithmetic, same as the eager write), the grouped-rms scales (same
     code as v3 R1), and normed = x * w_norm * rms as float32 [K].
  D: the folded down + inject GEMV of v3 R1 on ``normed`` (no barrier).
  U: the up GEMV of v3 R2 on ``normed``.

Same 8-bit pack, same lane ownership and the same sum order as v3. So the
float32 values and the outputs are intended to be bit-equal to v3.

The model uses the v2 path (``r09_read2``). Its RMS reduction uses the
reduction order of hyper_connection_v3: per stream, 32 virtual simdgroups sum
at stride 1024 (NORM_PASSES = 1024 / TG passes of a TG = 256 threadgroup), and
one full 32-lane simd_sum adds the 32 partials. The v1 path (``r09_norm`` and
``r09_read``) is not used by the model and keeps a stride-256 order.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

_QGS = 64
_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""


def _src_norm(hc: int, hidden: int, tg: int, write: bool) -> str:
    part_init = ", ".join(["0.0f"] * hc)
    if write:
        load = """
        const T p = bo[i % GROUP] * inj[i / GROUP];
        const T xh = h[i] + p;
        xw[i] = xh;
        const float xv = (float)xh;"""
    else:
        load = """
        const float xv = (float)x[i];"""
    return f"""
    constexpr int HC = {hc};
    constexpr int GROUP = {hidden};
    constexpr int K = HC * GROUP;
    constexpr int TG = {tg};
    constexpr int NSG = TG / 32;
    constexpr int PER = (K + TG - 1) / TG;

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;

    threadgroup float tg_sums[HC];
    threadgroup float tg_partial[NSG];

    float xl[PER];
    float part[HC] = {{{part_init}}};
    int c = 0;
    for (int i = tid; i < K; i += TG) {{{load}
        xl[c++] = xv;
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
    c = 0;
    for (int i = tid; i < K; i += TG) {{
        nx[i] = xl[c++] * (float)wn[i] * rms[i / GROUP];
    }}
"""


def _src_down(hc: int, hidden: int, lowrank: int, tg: int) -> str:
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
    constexpr float INV_HC = 1.0f / (float)HC;

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint n = threadgroup_position_in_grid.x * NSG + sg;
    if (n >= (uint)N_TOTAL) return;

    const device uint32_t* wrow = qw + (size_t)n * (K / 4);
    const size_t sb_off = (size_t)n * NGROUPS;
    float acc = 0.0f;
    for (int g = (int)lane; g < NGROUPS; g += 32) {{
        const float s = (float)qs[sb_off + g];
        const float b = (float)qb[sb_off + g];
        const device uint32_t* wg = wrow + g * (QGS / 4);
        const int base = g * QGS;
        float qacc = 0.0f;
        float nsum = 0.0f;
        for (int wi = 0; wi < QGS / 4; ++wi) {{
            const uint32_t word = wg[wi];
            const int i0 = base + wi * 4;
            for (int by = 0; by < 4; ++by) {{
                const float v = nx[i0 + by];
                qacc += (float)((word >> (8 * by)) & 0xFF) * v;
                nsum += v;
            }}
        }}
        acc += s * qacc + b * nsum;
    }}
    acc = simd_sum(acc);
    if (lane == 0) {{
        const float v = acc * INV_HC;
        if (n < (uint)N_DOWN) {{
            mix_out[n] = (T)(v / (1.0f + metal::exp(-v)));
        }} else {{
            inject_out[n - N_DOWN] = (T)(2.0f / (1.0f + metal::exp(-v)));
        }}
    }}
"""


def _src_up(hc: int, hidden: int, lowrank: int, tg: int) -> str:
    return f"""
    constexpr int HC = {hc};
    constexpr int GROUP = {hidden};
    constexpr int KUP = {lowrank};
    constexpr int QGS = {_QGS};
    constexpr int NG = KUP / QGS;
    constexpr int TG = {tg};
    constexpr int NSG = TG / 32;
    constexpr float INV_HC = 1.0f / (float)HC;

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint d = threadgroup_position_in_grid.x * NSG + sg;
    if (d >= (uint)GROUP) return;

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
                    const float mv = (float)mixv[i0 + by];
                    qacc += (float)((word >> (8 * by)) & 0xFF) * mv;
                    msum += mv;
                }}
            }}
            dot += s * qacc + b * msum;
        }}
        dot = simd_sum(dot);
        const float m = 1.0f / (1.0f + metal::exp(-dot));
        acc_mix += m * nx[h * GROUP + (int)d];
    }}
    if (lane == 0) {{
        y[d] = (T)(acc_mix * INV_HC);
    }}
"""


@lru_cache(maxsize=16)
def _k_norm(hc: int, hidden: int, tg: int, write: bool):
    return mx.fast.metal_kernel(
        name=f"mtplx_r09_norm_hc{hc}_d{hidden}_tg{tg}_w{int(write)}",
        input_names=["h", "bo", "inj", "wn"] if write else ["x", "wn"],
        output_names=["xw", "nx"] if write else ["nx"],
        header=_HEADER,
        source=_src_norm(hc, hidden, tg, write),
    )


@lru_cache(maxsize=16)
def _k_down(hc: int, hidden: int, lowrank: int, tg: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_r09_down_hc{hc}_d{hidden}_r{lowrank}_tg{tg}",
        input_names=["nx", "qw", "qs", "qb"],
        output_names=["mix_out", "inject_out"],
        header=_HEADER,
        source=_src_down(hc, hidden, lowrank, tg),
    )


@lru_cache(maxsize=16)
def _k_up(hc: int, hidden: int, lowrank: int, tg: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_r09_up_hc{hc}_d{hidden}_r{lowrank}_tg{tg}",
        input_names=["nx", "mixv", "qw", "qs", "qb"],
        output_names=["y"],
        header=_HEADER,
        source=_src_up(hc, hidden, lowrank, tg),
    )


def _capped_tg(tg: int) -> int:
    from mtplx.kernels.hc_prefill import device_high_register_threadgroup_cap

    cap = int(device_high_register_threadgroup_cap())
    return max(32, (min(int(tg), cap) // 32) * 32)


def r09_norm(x, wn, hc: int, hidden: int, pending=None, tg: int = 256):
    """x flat [K]. Returns (written [K] (= x when pending is None), normed float32 [K])."""
    tg = _capped_tg(tg)
    k = hc * hidden
    if pending is None:
        (nx,) = _k_norm(hc, hidden, tg, False)(
            inputs=[x, wn], template=[("T", x.dtype)], grid=(tg, 1, 1),
            threadgroup=(tg, 1, 1), output_shapes=[(k,)], output_dtypes=[mx.float32],
        )
        return x, nx
    bo, inj = pending
    xw, nx = _k_norm(hc, hidden, tg, True)(
        inputs=[x, bo, inj, wn], template=[("T", x.dtype)], grid=(tg, 1, 1),
        threadgroup=(tg, 1, 1), output_shapes=[(k,), (k,)],
        output_dtypes=[x.dtype, mx.float32],
    )
    return xw, nx


def r09_down(nx, pack, hc: int, hidden: int, lowrank: int, dtype, tg: int = 256):
    tg = _capped_tg(tg)
    nsg = tg // 32
    n_tgs = (lowrank + hc + nsg - 1) // nsg
    return _k_down(hc, hidden, lowrank, tg)(
        inputs=[nx, pack[0], pack[1], pack[2]], template=[("T", dtype)],
        grid=(n_tgs * tg, 1, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(lowrank,), (hc,)], output_dtypes=[dtype, dtype],
    )


def r09_up(nx, mix, pack, hc: int, hidden: int, lowrank: int, dtype, tg: int = 256):
    tg = _capped_tg(tg)
    nsg = tg // 32
    d_tgs = (hidden + nsg - 1) // nsg
    (y,) = _k_up(hc, hidden, lowrank, tg)(
        inputs=[nx, mix, pack[3], pack[4], pack[5]], template=[("T", dtype)],
        grid=(d_tgs * tg, 1, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(hidden,)], output_dtypes=[dtype],
    )
    return y


def r09_read(x, wn, pack, hc: int, hidden: int, lowrank: int, pending=None, tg: int = 256):
    """Width-1 read. x flat [K], pending = (block_out [hidden], inject [hc]) or None.

    Returns (mixed [hidden], inject [hc], written [K]).
    """
    xw, nx = r09_norm(x, wn, hc, hidden, pending, tg)
    mix, inject = r09_down(nx, pack, hc, hidden, lowrank, x.dtype, tg)
    mixed = r09_up(nx, mix, pack, hc, hidden, lowrank, x.dtype, tg)
    return mixed, inject, xw


# ---- v2: the norm stage with no threadgroup barrier -------------------------------------------
# v1 r09_norm (one threadgroup, 8 barriers) costs about 35 us of GPU latency. v2 splits it:
#   S : per stream, 8 threadgroups of one simdgroup. Each runs NORM_PASSES passes of v3 R1 (a
#       virtual TG = 256 threadgroup) and writes 4 of the 32 v3 partial sums, with the same lanes
#       and the same order as v3. With ``pending`` it also does the residual write.
#   N2: K threads in simdgroups. Each simdgroup does the last 32-lane simd_sum of v3 and writes
#       normed.


def _src_part(hc: int, hidden: int, write: bool) -> str:
    # One simdgroup per (stream g, simdgroup sg of a TG = 256 v3 threadgroup). Pass `pass` is v3
    # virtual simdgroup sg + pass * NSG: it sums d = tid + pass * TG at stride 1024 in the v3
    # order and writes partial ps[g * 32 + sg + pass * NSG]. No stack array, no barrier.
    if write:
        load = """
        const T p = bo[i - g * GROUP] * inj[g];
        const T xh = h[i] + p;
        xw[i] = xh;
        const float xv = (float)xh;"""
    else:
        load = """
        const float xv = (float)x[i];"""
    return f"""
    constexpr int HC = {hc};
    constexpr int GROUP = {hidden};
    constexpr int TG = 256;
    constexpr int NSG = TG / 32;
    constexpr int NORM_PASSES = 1024 / TG;
    const uint lane = thread_position_in_threadgroup.x;
    const uint sgi = threadgroup_position_in_grid.x;
    const uint g = sgi / NSG;
    const uint sg = sgi % NSG;
    const int tid = (int)(sg * 32 + lane);
    for (int pass = 0; pass < NORM_PASSES; ++pass) {{
        float part = 0.0f;
        for (int d = tid + pass * TG; d < GROUP; d += 1024) {{
            const int i = (int)g * GROUP + d;{load}
            part += xv * xv;
        }}
        const float v = simd_sum(part);
        if (lane == 0) ps[g * 32 + sg + pass * NSG] = v;
    }}
"""


def _src_norm2(hc: int, hidden: int) -> str:
    return f"""
    constexpr int HC = {hc};
    constexpr int GROUP = {hidden};
    const uint lane = thread_position_in_threadgroup.x;
    const uint i = threadgroup_position_in_grid.x * 32 + lane;
    const uint g = i / GROUP;
    const float acc = simd_sum(ps[g * 32 + lane]);
    const float r = metal::rsqrt(acc / (float)GROUP + 1e-6f);
    nx[i] = (float)x[i] * (float)wn[i] * r;
"""


@lru_cache(maxsize=16)
def _k_part(hc: int, hidden: int, write: bool):
    return mx.fast.metal_kernel(
        name=f"mtplx_r09_part_hc{hc}_d{hidden}_w{int(write)}",
        input_names=["h", "bo", "inj"] if write else ["x"],
        output_names=["xw", "ps"] if write else ["ps"],
        header=_HEADER,
        source=_src_part(hc, hidden, write),
    )


@lru_cache(maxsize=16)
def _k_norm2(hc: int, hidden: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_r09_norm2_hc{hc}_d{hidden}",
        input_names=["x", "wn", "ps"],
        output_names=["nx"],
        header=_HEADER,
        source=_src_norm2(hc, hidden),
    )


def r09_part(x, hc: int, hidden: int, pending=None):
    """Returns (written [K], partial sums float32 [hc * 32], the 32 v3 partials per stream)."""
    k = hc * hidden
    if pending is None:
        (ps,) = _k_part(hc, hidden, False)(
            inputs=[x], template=[("T", x.dtype)], grid=(hc * 256, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(hc * 32,)], output_dtypes=[mx.float32],
        )
        return x, ps
    bo, inj = pending
    xw, ps = _k_part(hc, hidden, True)(
        inputs=[x, bo, inj], template=[("T", x.dtype)], grid=(hc * 256, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(k,), (hc * 32,)], output_dtypes=[x.dtype, mx.float32],
    )
    return xw, ps


def r09_norm2(xw, wn, ps, hc: int, hidden: int):
    (nx,) = _k_norm2(hc, hidden)(
        inputs=[xw, wn, ps], template=[("T", xw.dtype)], grid=(hc * hidden, 1, 1),
        threadgroup=(32, 1, 1), output_shapes=[(hc * hidden,)], output_dtypes=[mx.float32],
    )
    return nx


def r09_read2(x, wn, pack, hc: int, hidden: int, lowrank: int, pending=None,
              tg_down: int = 64, tg_up: int = 256):
    """Width-1 read, v2. Returns (mixed [hidden], inject [hc], written [K])."""
    if hidden % 256:
        raise ValueError("r09 v2 needs hidden % 256 == 0")
    xw, ps = r09_part(x, hc, hidden, pending)
    nx = r09_norm2(xw, wn, ps, hc, hidden)
    mix, inject = r09_down(nx, pack, hc, hidden, lowrank, x.dtype, tg_down)
    mixed = r09_up(nx, mix, pack, hc, hidden, lowrank, x.dtype, tg_up)
    return mixed, inject, xw
