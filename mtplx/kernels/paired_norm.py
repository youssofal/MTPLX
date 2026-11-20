"""RMS-normalize two independent sets of heads and place both in the consumer's layout."""

from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=None)
def _kernel(name):
    return mx.fast.metal_kernel(
        name=name,
        input_names=["q_gate", "k", "q_weight", "k_weight", "eps"],
        output_names=["joined"],
        source=r"""
            const uint lane = thread_position_in_threadgroup.x;
            const uint simd = simdgroup_index_in_threadgroup;
            const uint row = threadgroup_position_in_grid.y;
            const uint group = threadgroup_position_in_grid.z;
            const bool query = group < HQ;
            const device T *src = query ? q_gate + (row * HQ + group) * FIRST_STRIDE
                                        : k + (row * HK + group - HQ) * D;
            const device T *weight = query ? q_weight : k_weight;
            const uint output_head = HEAD_MAJOR ? group * ROWS + row : row * (HQ + HK) + group;
            device T *dst = joined + output_head * D;
            threadgroup float partials[32];
            const uint base = lane * 4;
            T x[4];
            float acc = 0;
            for (uint i = 0; i < 4; ++i) {
                x[i] = src[base + i];
                const float value = float(x[i]);
                acc += value * value;
            }
            acc = simd_sum(acc);
            if (thread_index_in_simdgroup == 0) partials[simd] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0) {
                const float sum = simd_sum(lane < D / 128 ? partials[lane] : 0.0f);
                if (lane == 0) partials[0] = metal::precise::rsqrt(sum / float(D) + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < 4; ++i) {
                dst[base + i] = weight[base + i] * T(float(x[i]) * partials[0]);
            }
        """,
    )


def join(name, first, second, first_weight, second_weight, eps, hq, hk, *, first_stride, head_major):
    rows, width = first.shape[1], first_weight.size
    output = (1, hq + hk, rows, width) if head_major else (1, rows, (hq + hk) * width)
    (joined,) = _kernel(name)(
        inputs=[first, second, first_weight, second_weight, float(eps)],
        template=[("T", first.dtype), ("D", width), ("HQ", hq), ("HK", hk), ("ROWS", rows),
                  ("FIRST_STRIDE", first_stride), ("HEAD_MAJOR", int(head_major))],
        grid=(width // 4, rows, hq + hk), threadgroup=(width // 4, 1, 1),
        output_shapes=[output], output_dtypes=[first.dtype],
    )
    return joined
