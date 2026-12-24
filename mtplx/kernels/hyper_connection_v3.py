"""Wide fused hyper-connection read, v3: two dispatches, 8-bit weights.

The eager hyper read is ~10 small ops over 13.2MB of bf16 weights per read
(96 reads/step = 1.27 GB/token — the single biggest bf16 stream left in the
qwen4_exp decode step). The v1 single-threadgroup kernel lost to the eager
library GEMVs (single-TG bandwidth ceiling, receipt 2026-08-27 01:00), and
routing the shipped pack's hc Linears through stock QuantizedLinear
regressed AR 51->32 (DRAM-cold packed-qmv shape pathology, receipt
2026-08-27 ~04:55). v3 keeps the module weights bf16 for prefill and bakes
a kernel-private 8-bit affine pack at prepare time:

  R1: grouped-rms norm scales + the K=HC*D GEMV for down(R rows) with
      the HC inject rows FOLDED IN as rows R..R+HC-1 (same shape, one
      stream); silu on the down half, 2*sigmoid(x/HC) on the inject half.
  R2: the K=R up-GEMV per (hc, d) with sigmoid, then the mix*normed
      hc-mean — one simdgroup per output d owns all HC stream rows.

Halves the read bytes (~2x smaller than bf16) and collapses ~10 dependent
ops to 2. Mixers measured KLD-clean at 8-bit (0.0003, 2026-08-26 KLD
attribution). Quantization contract: mx.quantize affine, group_size 64,
bits 8 — q u32-packed 4 values/word little-endian, w = scale*q + bias.
"""

from functools import lru_cache

import mlx.core as mx

from .hc_prefill import device_threadgroup_cap

_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

# One simdgroup per output row n of the folded [R + HC, HC * D] 8-bit matrix.
# The threadgroup first cooperatively computes the HC grouped-rms scales
# (shared over its 32 simdgroups), then each simdgroup dots its row against
# normed(x) = x * w_norm * rms[g].
_SRC_R1 = """
    constexpr int K = HC * GROUP;
    constexpr int NGROUPS = K / QGS;
    constexpr int N_TOTAL = N_DOWN + HC;
    constexpr int NUM_SG = TG / 32;
    constexpr int NORM_PASSES = 1024 / TG;
    constexpr float INV_HC = 1.0f / float(HC);

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint n = threadgroup_position_in_grid.x * (uint)NUM_SG + sg;

    threadgroup float tg_sums[HC];
    threadgroup float tg_partial[32];

    // Cooperative x^2 group sums over arbitrary (HC, GROUP).
    // Virtual-32-simdgroup loop preserves exact TG=1024 reduction order when TG=512.
    for (int g = 0; g < HC; ++g) {
        for (int p = 0; p < NORM_PASSES; ++p) {
            float part = 0.0f;
            for (int d = (int)tid + p * TG; d < GROUP; d += 1024) {
                const float xv = (float)x[g * GROUP + d];
                part += xv * xv;
            }
            float v = simd_sum(part);
            if (lane == 0) tg_partial[(int)sg + p * NUM_SG] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float acc = simd_sum(tg_partial[lane]);
            if (lane == 0) tg_sums[g] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rms[HC];
    for (int g = 0; g < HC; ++g) {
        rms[g] = metal::rsqrt(tg_sums[g] / (float)GROUP + 1e-6f);
    }
    if (threadgroup_position_in_grid.x == 0 && tid < (uint)HC) {
        rms_out[tid] = rms[tid];
    }
    if (n >= (uint)N_TOTAL) return;

    const device uint32_t* wrow = qw + (size_t)n * (K / 4);
    const device T* srow = qs + (size_t)n * NGROUPS;
    const device T* brow = qb + (size_t)n * NGROUPS;
    float acc = 0.0f;
    for (int g = (int)lane; g < NGROUPS; g += 32) {
        const float s = (float)srow[g];
        const float b = (float)brow[g];
        const device uint32_t* wg = wrow + g * (QGS / 4);
        const int base = g * QGS;
        float qacc = 0.0f;
        float nsum = 0.0f;
        for (int wi = 0; wi < QGS / 4; ++wi) {
            const uint32_t word = wg[wi];
            const int i0 = base + wi * 4;
            for (int by = 0; by < 4; ++by) {
                const int i = i0 + by;
                const float nx = (float)x[i] * (float)wn[i] * rms[i / GROUP];
                qacc += (float)((word >> (8 * by)) & 0xFF) * nx;
                nsum += nx;
            }
        }
        acc += s * qacc + b * nsum;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        if (n < (uint)N_DOWN) {
            const float v = acc * INV_HC;                  // / hc_count
            mix_out[n] = (T)(v / (1.0f + metal::exp(-v))); // silu
        } else {
            const float v = acc * INV_HC;
            inject_out[n - N_DOWN] = (T)(2.0f / (1.0f + metal::exp(-v)));
        }
    }
"""

# One simdgroup per output dim d: HC up-rows (d, GROUP+d, ...),
# sigmoid each, hc-mean of sigmoid * normed.
_SRC_R2 = """
    constexpr int NG = KUP / QGS;
    constexpr int NUM_SG = TG / 32;
    constexpr float INV_HC = 1.0f / float(HC);

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint d = threadgroup_position_in_grid.x * (uint)NUM_SG + sg;
    if (d >= (uint)GROUP) return;

    float acc_mix = 0.0f;
    for (int h = 0; h < HC; ++h) {
        const uint row = (uint)h * GROUP + d;
        const device uint32_t* wrow = qw + (size_t)row * (KUP / 4);
        const device T* srow = qs + (size_t)row * NG;
        const device T* brow = qb + (size_t)row * NG;
        float dot = 0.0f;
        for (int g = 0; g < NG; ++g) {
            const float s = (float)srow[g];
            const float b = (float)brow[g];
            const device uint32_t* wg = wrow + g * (QGS / 4);
            const int base = g * QGS;
            float qacc = 0.0f;
            float msum = 0.0f;
            for (int wi = (int)lane; wi < QGS / 4; wi += 32) {
                const uint32_t word = wg[wi];
                const int i0 = base + wi * 4;
                for (int by = 0; by < 4; ++by) {
                    const float mv = (float)mixv[i0 + by];
                    qacc += (float)((word >> (8 * by)) & 0xFF) * mv;
                    msum += mv;
                }
            }
            dot += s * qacc + b * msum;
        }
        dot = simd_sum(dot);
        const float m = 1.0f / (1.0f + metal::exp(-dot));   // sigmoid
        const int i = h * GROUP + (int)d;
        const float normed = (float)x[i] * (float)wn[i] * rms_in[h];
        acc_mix += m * normed;
    }
    if (lane == 0) {
        y[d] = (T)(acc_mix * INV_HC);
    }
"""


def hyper_v3_supported(
    hc: int,
    hidden: int,
    lowrank: int,
    *,
    group_size: int = 64,
) -> bool:
    """Hardware capability gate for the 8-bit wide hyper-connection v3 read."""

    hc_i = int(hc)
    d_i = int(hidden)
    r_i = int(lowrank)
    gs_i = int(group_size)
    if hc_i < 2 or hc_i > 32 or d_i <= 0 or r_i <= 0:
        return False
    if gs_i <= 0 or gs_i % 4 != 0:
        return False
    return (hc_i * d_i) % gs_i == 0 and r_i % gs_i == 0


@lru_cache(maxsize=1)
def _kernel_r1():
    return mx.fast.metal_kernel(
        name="mtplx_hyper_v3_r1",
        input_names=["x", "wn", "qw", "qs", "qb"],
        output_names=["mix_out", "inject_out", "rms_out"],
        header=_HEADER,
        source=_SRC_R1,
    )


@lru_cache(maxsize=1)
def _kernel_r2():
    return mx.fast.metal_kernel(
        name="mtplx_hyper_v3_r2",
        input_names=["x", "wn", "mixv", "rms_in", "qw", "qs", "qb"],
        output_names=["y"],
        header=_HEADER,
        source=_SRC_R2,
    )


def _resolve_v3_geometry(x_row, pack, hc, hidden, lowrank, qgs: int = 64) -> tuple[int, int, int]:
    w1_q, _w1_s, _w1_b, w2_q, _w2_s, _w2_b = pack
    lowrank_i = int(lowrank) if lowrank is not None else int(w2_q.shape[1]) * 4
    hc_i = int(hc) if hc is not None else int(w1_q.shape[0]) - lowrank_i
    total_width = int(x_row.shape[0])
    if hc_i <= 0:
        raise ValueError(f"hyper_v3 invalid hc={hc_i}")
    if hidden is not None:
        hidden_i = int(hidden)
    else:
        if total_width % hc_i != 0:
            raise ValueError(f"hyper_v3 width {total_width} is not divisible by hc={hc_i}")
        hidden_i = total_width // hc_i
    if (
        total_width != hc_i * hidden_i
        or int(w1_q.shape[0]) != lowrank_i + hc_i
        or int(w1_q.shape[1]) * 4 != total_width
        or int(w2_q.shape[0]) != total_width
        or int(w2_q.shape[1]) * 4 != lowrank_i
        or not hyper_v3_supported(hc_i, hidden_i, lowrank_i, group_size=qgs)
    ):
        raise ValueError(
            f"hyper_v3 unsupported geometry: hc={hc_i}, hidden={hidden_i}, "
            f"lowrank={lowrank_i}, width={total_width}"
        )
    return hc_i, hidden_i, lowrank_i


def prepare_v3_pack(module):
    """Quantize this GatedResidual's read weights into the kernel pack.

    Returns (w1_q, w1_s, w1_b, w2_q, w2_s, w2_b) with the inject rows folded
    under the down rows in W1. bf16 module weights stay untouched (prefill
    and the >8-row path keep the eager chain).
    """
    down = module.input_mix_weight_down.weight  # [R, HC*D]
    up = module.input_mix_weight_up.weight  # [HC*D, R]
    inject = module.block_inject_weight.weight  # [HC, HC*D]
    hc = int(inject.shape[0])
    lowrank = int(down.shape[0])
    width = int(down.shape[1])
    if hc <= 0 or width % hc != 0:
        raise ValueError(
            f"hyper_v3 pack invalid width={width} for hc={hc}"
        )
    hidden = width // hc
    if (
        tuple(int(d) for d in up.shape) != (width, lowrank)
        or tuple(int(d) for d in inject.shape) != (hc, width)
        or not hyper_v3_supported(hc, hidden, lowrank, group_size=64)
    ):
        raise ValueError(
            f"hyper_v3 pack unsupported for hc={hc}, hidden={hidden}, lowrank={lowrank}"
        )
    w1 = mx.concatenate([down, inject], axis=0)  # [R+HC, HC*D]
    w1_q, w1_s, w1_b = mx.quantize(w1, group_size=64, bits=8)
    w2_q, w2_s, w2_b = mx.quantize(up, group_size=64, bits=8)
    pack = tuple(mx.contiguous(t) for t in (w1_q, w1_s, w1_b, w2_q, w2_s, w2_b))
    mx.eval(*pack)
    return pack


def fused_hyper_read_v3(x_row, wn, pack, *, hc=None, hidden=None, lowrank=None):
    """One hyper read for a single row. x_row [HC*D], wn [HC*D] bf16.

    Returns (mixed [D], inject [HC]). eps is the family's 1e-6,
    baked into the kernel."""
    w1_q, w1_s, w1_b, w2_q, w2_s, w2_b = pack
    qgs = 64
    hc_i, hidden_i, lowrank_i = _resolve_v3_geometry(x_row, pack, hc, hidden, lowrank, qgs=qgs)
    tg = 1024 if device_threadgroup_cap() >= 1024 else 256
    num_sg = tg // 32
    r1 = _kernel_r1()
    n_total = lowrank_i + hc_i
    n_tgs = (n_total + num_sg - 1) // num_sg
    mix, inject, rms = r1(
        inputs=[x_row, wn, w1_q, w1_s, w1_b],
        template=[
            ("T", x_row.dtype),
            ("HC", hc_i),
            ("GROUP", hidden_i),
            ("N_DOWN", lowrank_i),
            ("QGS", qgs),
            ("TG", tg),
        ],
        grid=(n_tgs * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(lowrank_i,), (hc_i,), (hc_i,)],
        output_dtypes=[x_row.dtype, x_row.dtype, mx.float32],
    )
    r2 = _kernel_r2()
    d_tgs = (hidden_i + num_sg - 1) // num_sg
    (mixed,) = r2(
        inputs=[x_row, wn, mix, rms, w2_q, w2_s, w2_b],
        template=[
            ("T", x_row.dtype),
            ("HC", hc_i),
            ("GROUP", hidden_i),
            ("KUP", lowrank_i),
            ("QGS", qgs),
            ("TG", tg),
        ],
        grid=(d_tgs * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(hidden_i,)],
        output_dtypes=[x_row.dtype],
    )
    return mixed, inject


# Launch cut ``hc_v3_pending`` (class A): the previous block's residual write
# inside R1.  At one row the MLP read is three launches today: the write
# ``hyper + block_out * inject`` (a fused multiply-add, or a multiply and an
# add), then R1 and R2 on the written stream.  Here R1 makes the written
# stream itself: each threadgroup writes it into a copy only that threadgroup
# reads (a launch's threadgroups cannot wait for one another), with the
# write's own two rounded element-type operations, and sums and projects that
# copy with R1's unchanged statements.  Threadgroup 0's copy is the stream R2
# and the next block read.
_PENDING_EDITS = (
    (
        "    // Cooperative x^2 group sums over arbitrary (HC, GROUP).\n"
        "    // Virtual-32-simdgroup loop preserves exact TG=1024 reduction order when TG=512.\n"
        "    for (int g = 0; g < HC; ++g) {\n"
        "        for (int p = 0; p < NORM_PASSES; ++p) {\n"
        "            float part = 0.0f;\n"
        "            for (int d = (int)tid + p * TG; d < GROUP; d += 1024) {\n"
        "                const float xv = (float)x[g * GROUP + d];\n",
        "    device T* xw = written_all + (size_t)threadgroup_position_in_grid.x * K;\n"
        "    // Cooperative x^2 group sums over arbitrary (HC, GROUP) with fused residual write.\n"
        "    for (int g = 0; g < HC; ++g) {\n"
        "        const T inj = inject_in[g];\n"
        "        for (int p = 0; p < NORM_PASSES; ++p) {\n"
        "            float part = 0.0f;\n"
        "            for (int d = (int)tid + p * TG; d < GROUP; d += 1024) {\n"
        "                const int idx = g * GROUP + d;\n"
        "                const T product = block_out[d] * inj;\n"
        "                const T value = x[idx] + product;\n"
        "                xw[idx] = value;\n"
        "                const float xv = (float)value;\n",
    ),
    (
        "    if (n >= (uint)N_TOTAL) return;\n",
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    if (n >= (uint)N_TOTAL) return;\n",
    ),
    (
        "const float nx = (float)x[i] * (float)wn[i] * rms[i / GROUP];",
        "const float nx = (float)xw[i] * (float)wn[i] * rms[i / GROUP];",
    ),
)

PENDING_CUT = "hc_v3_pending"
_PROBE_GEOMETRIES: tuple[tuple[int, int, int], ...] = (
    (4, 2048, 256),  # Qwen4-35B-A3B
    (4, 2560, 320),  # Flash-Next
)


def _pending_source() -> str:
    source = _SRC_R1
    for old, new in _PENDING_EDITS:
        if source.count(old) != 1:
            raise RuntimeError("the one-row read's first kernel no longer has a line the pending form rewrites")
        source = source.replace(old, new)
    return source


@lru_cache(maxsize=1)
def _kernel_r1_pending():
    return mx.fast.metal_kernel(
        name="mtplx_hyper_v3_r1_pending",
        input_names=["x", "wn", "qw", "qs", "qb", "block_out", "inject_in"],
        output_names=["mix_out", "inject_out", "rms_out", "written_all"],
        header=_HEADER,
        source=_pending_source(),
    )


def fused_hyper_read_v3_pending(
    x_row, wn, pack, block_out, inject_in, *, hc=None, hidden=None, lowrank=None
):
    """One read of ``x_row + block_out * inject_in`` (the stream as it is after the pending write).

    ``x_row [HC*D]``, ``block_out [D]``, ``inject_in [HC]``, all in the
    stream's element type.  Returns ``(mixed [D], inject [HC], written
    [HC*D])``: two launches where the write and the read were three.
    """

    w1_q, w1_s, w1_b, w2_q, w2_s, w2_b = pack
    dtype = x_row.dtype
    qgs = 64
    hc_i, hidden_i, lowrank_i = _resolve_v3_geometry(x_row, pack, hc, hidden, lowrank, qgs=qgs)
    tg = 1024 if device_threadgroup_cap() >= 1024 else 256
    num_sg = tg // 32
    total_width = hc_i * hidden_i
    n_tgs = (lowrank_i + hc_i + num_sg - 1) // num_sg
    mix, inject, rms, written_all = _kernel_r1_pending()(
        inputs=[x_row, wn, w1_q, w1_s, w1_b, block_out, inject_in],
        template=[
            ("T", dtype),
            ("HC", hc_i),
            ("GROUP", hidden_i),
            ("N_DOWN", lowrank_i),
            ("QGS", qgs),
            ("TG", tg),
        ],
        grid=(n_tgs * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(lowrank_i,), (hc_i,), (hc_i,), (n_tgs, total_width)],
        output_dtypes=[dtype, dtype, mx.float32, dtype],
    )
    # Threadgroup 0's copy, as a view (an integer index would be a gather launch).
    written = written_all[:1].reshape(total_width)
    d_tgs = (hidden_i + num_sg - 1) // num_sg
    (mixed,) = _kernel_r2()(
        inputs=[written, wn, mix, rms, w2_q, w2_s, w2_b],
        template=[
            ("T", dtype),
            ("HC", hc_i),
            ("GROUP", hidden_i),
            ("KUP", lowrank_i),
            ("QGS", qgs),
            ("TG", tg),
        ],
        grid=(d_tgs * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(hidden_i,)],
        output_dtypes=[dtype],
    )
    return mixed, inject, written


def _pending_probe(
    hc: int | None = None,
    hidden: int | None = None,
    lowrank: int | None = None,
):
    """None when the pending form equals the write followed by the read, bit for bit, here."""

    from mtplx.attention_context import attention_phase
    from mtplx.kernels import gdn_conv_norm, launch_cuts
    from mtplx.models.qwen4_exp import _hyper_residual_write

    if hc is None and hidden is None and lowrank is None:
        geometries = _PROBE_GEOMETRIES
    else:
        hc_i = 4 if hc is None else int(hc)
        hidden_i = 2048 if hidden is None else int(hidden)
        lowrank_i = (hidden_i // 8) if lowrank is None else int(lowrank)
        geometries = ((hc_i, hidden_i, lowrank_i),)

    for hc_i, hidden_i, lowrank_i in geometries:
        if not hyper_v3_supported(hc_i, hidden_i, lowrank_i, group_size=64):
            return f"unsupported geometry ({hc_i}, {hidden_i}, {lowrank_i})"
        if not device_supports_hyper_v3(hc=hc_i, hidden=hidden_i, lowrank=lowrank_i):
            return f"the one-row read itself is off on this GPU for ({hc_i}, {hidden_i}, {lowrank_i})"
        width = hc_i * hidden_i
        n_total = lowrank_i + hc_i
        for dtype in gdn_conv_norm.gdn_probe_dtypes():
            for seed in (1, 2, 3):
                keys = mx.random.split(mx.random.key(4400 + seed), 6)
                x = (mx.random.normal((1, 1, width), key=keys[0]) * (3.0 if seed != 3 else 40.0)).astype(dtype)
                block = (mx.random.normal((1, 1, hidden_i), key=keys[1]) * 2.0).astype(dtype)
                gates = mx.random.uniform(0.0, 2.0, (1, 1, hc_i), key=keys[2]).astype(dtype)
                wn = (1.0 + 0.2 * mx.random.normal((width,), key=keys[3])).astype(dtype)
                w1 = (mx.random.normal((n_total, width), key=keys[4]) * 0.05).astype(dtype)
                w2 = (mx.random.normal((width, lowrank_i), key=keys[5]) * 0.05).astype(dtype)
                pack = tuple(
                    mx.contiguous(t)
                    for t in (*mx.quantize(w1, group_size=64, bits=8), *mx.quantize(w2, group_size=64, bits=8))
                )
                mx.eval(x, block, gates, wn, *pack)

                def stock(x_in, block_in, gates_in):
                    written = _hyper_residual_write(x_in, block_in, gates_in)
                    mixed, inject = fused_hyper_read_v3(
                        written.reshape(-1),
                        wn,
                        pack,
                        hc=hc_i,
                        hidden=hidden_i,
                        lowrank=lowrank_i,
                    )
                    return mixed, inject, written.reshape(-1)

                def pending(x_in, block_in, gates_in):
                    return fused_hyper_read_v3_pending(
                        x_in.reshape(-1),
                        wn,
                        pack,
                        block_in.reshape(-1),
                        gates_in.reshape(-1),
                        hc=hc_i,
                        hidden=hidden_i,
                        lowrank=lowrank_i,
                    )

                def compiled(fn):
                    def body(*args):
                        with launch_cuts.traced_body():
                            return fn(*args)

                    return mx.compile(body)

                for context in ("compiled", "eager"):
                    if context == "compiled":
                        want = compiled(stock)(x, block, gates)
                        got = compiled(pending)(x, block, gates)
                    else:
                        with attention_phase("ar_decode"):
                            want = stock(x, block, gates)
                            got = pending(x, block, gates)
                    mx.eval(*want, *got)
                    for name, a, b in zip(("mixed", "inject", "written stream"), want, got):
                        if not launch_cuts.bits_equal(a, b):
                            return (
                                f"{name} differs from the write followed by the read "
                                f"(hc={hc_i}, hidden={hidden_i}, lowrank={lowrank_i}, {dtype}, {context})"
                            )
    return None


def _register_cuts() -> None:
    from mtplx.kernels import launch_cuts

    launch_cuts.register(
        PENDING_CUT,
        "A",
        "one-row hyper-connection read: the pending residual write inside its first kernel (one launch fewer per layer per one-row forward)",
        _pending_probe,
    )


_register_cuts()


@lru_cache(maxsize=16)
def device_supports_hyper_v3(hc: int = 4, hidden: int = 2560, lowrank: int = 320) -> bool:
    """Device-capability probe (issue #400): on G14-family GPUs register
    pressure caps these 1024-thread pipelines below 1024 and the dispatch
    raises at encode time — serve could not boot with the family env set
    armed. Dispatch both real kernels once on dummy inputs of the requested
    ``(hc, hidden, lowrank)`` geometry (the limit is per-pipeline, so nothing
    cheaper proves it) and cache the verdict; unsupported devices keep the
    eager hyper read."""
    hc_i, hidden_i, lowrank_i = int(hc), int(hidden), int(lowrank)
    if not hyper_v3_supported(hc_i, hidden_i, lowrank_i, group_size=64):
        return False
    width = hc_i * hidden_i
    n_total = lowrank_i + hc_i
    try:
        x = mx.zeros((width,), dtype=mx.bfloat16)
        wn = mx.ones((width,), dtype=mx.bfloat16)
        w1_q, w1_s, w1_b = mx.quantize(
            mx.zeros((n_total, width), dtype=mx.bfloat16), group_size=64, bits=8
        )
        w2_q, w2_s, w2_b = mx.quantize(
            mx.zeros((width, lowrank_i), dtype=mx.bfloat16), group_size=64, bits=8
        )
        pack = (w1_q, w1_s, w1_b, w2_q, w2_s, w2_b)
        mx.eval(*fused_hyper_read_v3(x, wn, pack, hc=hc_i, hidden=hidden_i, lowrank=lowrank_i))
        return True
    except Exception as exc:
        print(
            "[mtplx] fused hyper read v3 disabled: this GPU cannot dispatch "
            f"its {device_threadgroup_cap()}-thread pipelines for ({hc_i}, {hidden_i}, {lowrank_i}); "
            f"using the eager chain ({exc})",
            flush=True,
        )
        return False
