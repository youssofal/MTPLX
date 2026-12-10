"""The two MTP input normalizations in the order the draft projection consumes."""

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

from . import launch_cuts, paired_norm
from .first_use import Mismatch
from .hc_prefill import device_threadgroup_cap

CUT = "draft_input_norms"
MAX_WIDTH = 8192


@lru_cache(maxsize=1)
def _wide_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_draft_input_norms",
        input_names=["first", "second", "first_weight", "second_weight", "eps"],
        output_names=["joined"],
        source=r"""
            const uint lane = thread_position_in_threadgroup.x;
            const uint simd = simdgroup_index_in_threadgroup;
            const uint row = threadgroup_position_in_grid.y;
            const uint group = threadgroup_position_in_grid.z;
            const bool is_first = group == 0;
            const device T *src = (is_first ? first : second) + row * D;
            const device T *weight = is_first ? first_weight : second_weight;
            device T *dst = joined + (row * 2 + group) * D;
            threadgroup float partials[GROUPS];
            T x[STRIPS][4];
            float acc = 0.0f;
            for (uint strip = 0; strip < STRIPS; ++strip) {
                const uint base = (strip * THREADS + lane) * 4;
                if (base >= D) break;
                for (uint i = 0; i < 4; ++i) {
                    const T val = src[base + i];
                    x[strip][i] = val;
                    const float v = float(val);
                    acc += v * v;
                }
            }
            acc = simd_sum(acc);
            if (thread_index_in_simdgroup == 0) partials[simd] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0) {
                const float sum = simd_sum(lane < GROUPS ? partials[lane] : 0.0f);
                if (lane == 0) partials[0] = metal::precise::rsqrt(sum / float(D) + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint strip = 0; strip < STRIPS; ++strip) {
                const uint base = (strip * THREADS + lane) * 4;
                if (base >= D) break;
                for (uint i = 0; i < 4; ++i) {
                    dst[base + i] = weight[base + i] * T(float(x[strip][i]) * partials[0]);
                }
            }
        """,
    )


def _wide_threads_and_strips(width: int) -> tuple[int, int]:
    """Select threadgroup size strictly within the device cap (704 on M1, 1024 on M2+)."""
    tg_cap = max(32, (min(1024, int(device_threadgroup_cap())) // 32) * 32)
    threads = min(tg_cap, width // 4)
    threads = max(32, (threads // 32) * 32)
    strips = (width + 4 * threads - 1) // (4 * threads)
    return threads, strips


def stock(mtp, embedding, hidden, order):
    e = mtp.pre_fc_norm_embedding(embedding)
    h = mtp.pre_fc_norm_hidden(hidden)
    return mx.concatenate([e, h] if order == "embedding_hidden" else [h, e], axis=-1)


def joined(mtp, embedding, hidden, order):
    first, second = mtp.pre_fc_norm_embedding, mtp.pre_fc_norm_hidden
    if order != "embedding_hidden":
        embedding, hidden, first, second = hidden, embedding, second, first
    width = int(first.weight.size)
    tg_cap = int(device_threadgroup_cap())
    if width <= 4096 and (width // 4) <= tg_cap:
        return paired_norm.join("mtplx_draft_input_norms", embedding, hidden, first.weight, second.weight,
                                first.eps, 1, 1, first_stride=width, head_major=False)
    if width % 128 or not 128 <= width <= MAX_WIDTH:
        raise ValueError(f"draft input norms require 128 to {MAX_WIDTH} features in complete SIMD groups")
    rows = int(embedding.shape[1])
    threads, strips = _wide_threads_and_strips(width)
    (out,) = _wide_kernel()(
        inputs=[embedding, hidden, first.weight, second.weight, float(first.eps)],
        template=[
            ("T", embedding.dtype),
            ("D", width),
            ("THREADS", threads),
            ("STRIPS", strips),
            ("GROUPS", threads // 32),
        ],
        grid=(threads, rows, 2),
        threadgroup=(threads, 1, 1),
        output_shapes=[(1, rows, 2 * width)],
        output_dtypes=[embedding.dtype],
    )
    return out


def install(mtp, proofs):
    if mtp is None or not launch_cuts.serves(CUT):
        return
    e, h = mtp.pre_fc_norm_embedding, mtp.pre_fc_norm_hidden
    if (type(e) is not nn.RMSNorm or type(h) is not nn.RMSNorm or e.eps != h.eps
            or e.weight.shape != h.weight.shape or e.weight.ndim != 1 or e.weight.dtype != h.weight.dtype
            or e.weight.dtype not in (mx.bfloat16, mx.float16)
            or e.weight.size % 128 or not 128 <= e.weight.size <= MAX_WIDTH):
        launch_cuts.declined(CUT, "draft norm type, width or epsilon")
        return
    width, dtype = e.weight.size, e.weight.dtype
    allowed = set()
    for rows in launch_cuts.DECODE_WIDTHS:
        keys = mx.random.split(mx.random.key(9850 + rows), 2)
        inputs = [mx.random.normal((1, rows, width), key=k).astype(dtype) for k in keys]

        def stock(x, y):
            return mx.concatenate([e(x), h(y)], axis=-1)

        def prove():
            x, y = inputs
            for order in ("embedding_hidden", "hidden_embedding"):
                def original(a, b):
                    return stock(a, b) if order == "embedding_hidden" else mx.concatenate([h(b), e(a)], axis=-1)
                def combined(a, b):
                    return joined(mtp, a, b, order)
                for before, after in ((original, combined), (mx.compile(original), mx.compile(combined))):
                    for a, b in ((x, y), (x * 32, y * 3)):
                        if not launch_cuts.bits_equal(before(a, b), after(a, b)):
                            return None, Mismatch(f"draft normalization differs for {order}")
            return True, None

        plan, why = proofs.decide(CUT, [width, str(dtype), e.eps, rows], prove)
        if plan:
            allowed.add(rows)
        else:
            launch_cuts.declined(CUT, f"install, {rows} rows: {why}")
    mtp._mtplx_draft_norm_widths = frozenset(allowed)


def output(mtp, embedding, hidden, order, *, streams=1):
    widths = getattr(mtp, "_mtplx_draft_norm_widths", None)
    if widths is None or not launch_cuts.requested(CUT):
        return None
    if hidden.ndim != 3 or streams < 1 or hidden.shape[0] != streams or hidden.shape[1] not in launch_cuts.DECODE_WIDTHS:
        launch_cuts.declined(CUT, "draft stream count or row width outside the checked layout")
        return None
    if (hidden.shape != embedding.shape or hidden.dtype != embedding.dtype
            or hidden.shape[-1] != mtp.pre_fc_norm_hidden.weight.size
            or hidden.dtype != mtp.pre_fc_norm_hidden.weight.dtype or hidden.shape[1] not in widths):
        launch_cuts.declined(CUT, "draft inputs outside the proven shape or element type")
        return None
    launch_cuts.engaged(CUT)
    if streams > 1:
        _, rows, width = hidden.shape
        packed = (1, streams * rows, width)
        return joined(mtp, embedding.reshape(packed), hidden.reshape(packed), order).reshape(streams, rows, 2 * width)
    return joined(mtp, embedding, hidden, order)


launch_cuts.register(CUT, "A", "RMS-normalize and concatenate the draft embedding and hidden rows in one launch",
                     lambda: None if mx.metal.is_available() else "no Metal device",
                     bind_hybrid=lambda h: install(getattr(h.text, "mtp", None), h.proofs),
                     replay_markers=("mtplx_draft_input_norms_",))
