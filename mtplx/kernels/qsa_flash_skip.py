"""Block-sparse flash attention for QSA decode rows (MTPLX_QSA_FLASH).

The indexer's selected blocks + visible tail define the visible set; this
kernel computes softmax attention over EXACTLY that set by iterating the
selected blocks inside the kernel — skipped blocks are never staged, and
nothing is gathered into temporaries (the falsified MTPLX_QSA_GATHER lane
paid two materialized copies per layer per token; the dense bool-mask lane
stages the full context). Standard block-sparse flash-attention structure
(online softmax with a two-level simdgroup merge), fitted to the family
geometry: head_dim 256, GQA, indexer block size 4.

One dispatch per (token, layer): grid = Hq threadgroups x 256 threads
(8 simdgroups). Each simdgroup strides the selected-block list and then
the tail keys; per key the 32 lanes hold 8 dims each of q/k/v, scores are
simd_sum reductions, and the output accumulates per-lane in fp32. The KV
backing arrays are read IN PLACE at their allocation stride (cap), so the
non-contiguous :T slice never forces a copy.
"""

from functools import lru_cache

import mlx.core as mx

_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

_SRC = """
    constexpr int ELEMS_PER_LANE = HD / 32;

    const uint hq = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;

    const int t_total = params[0];            // valid kv length T
    const int tail_start = params[1];         // first tail token
    const int nsel = params[2];               // selected block count
    const int cap = params[3];                // kv allocation stride (dim2)

    threadgroup float q_s[HD];
    for (uint d = tid; d < (uint)HD; d += 256u) {
        q_s[d] = (float)q[hq * HD + d] * scale[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hkv = hq / GQA;
    device const T* kh = k + (size_t)hkv * (size_t)cap * HD;
    device const T* vh = v + (size_t)hkv * (size_t)cap * HD;

    float m = -3.0e38f;
    float l = 0.0f;
    float o[ELEMS_PER_LANE];
    for (int d = 0; d < ELEMS_PER_LANE; ++d) o[d] = 0.0f;
    const uint dbase = lane * ELEMS_PER_LANE;

    // selected complete blocks, striped across the 8 simdgroups
    for (int bi = (int)sg; bi < nsel; bi += 8) {
        const int t0 = blocks[bi] * BLK;
        for (int j = 0; j < BLK; ++j) {
            const size_t t = (size_t)(t0 + j);
            float part = 0.0f;
            device const T* kr = kh + t * HD + dbase;
            for (int d = 0; d < ELEMS_PER_LANE; ++d) part += q_s[dbase + d] * (float)kr[d];
            const float s = simd_sum(part);
            const float mn = metal::max(m, s);
            const float c = metal::exp(m - mn);
            const float p = metal::exp(s - mn);
            l = l * c + p;
            device const T* vr = vh + t * HD + dbase;
            for (int d = 0; d < ELEMS_PER_LANE; ++d) o[d] = o[d] * c + p * (float)vr[d];
            m = mn;
        }
    }
    // visible tail keys, same striping
    for (int t = tail_start + (int)sg; t < t_total; t += 8) {
        float part = 0.0f;
        device const T* kr = kh + (size_t)t * HD + dbase;
        for (int d = 0; d < ELEMS_PER_LANE; ++d) part += q_s[dbase + d] * (float)kr[d];
        const float s = simd_sum(part);
        const float mn = metal::max(m, s);
        const float c = metal::exp(m - mn);
        const float p = metal::exp(s - mn);
        l = l * c + p;
        device const T* vr = vh + (size_t)t * HD + dbase;
        for (int d = 0; d < ELEMS_PER_LANE; ++d) o[d] = o[d] * c + p * (float)vr[d];
        m = mn;
    }

    // two-level merge across the 8 simdgroups
    threadgroup float m_tg[8];
    threadgroup float l_tg[8];
    threadgroup float o_tg[8 * HD];
    if (lane == 0) { m_tg[sg] = m; l_tg[sg] = l; }
    for (int d = 0; d < ELEMS_PER_LANE; ++d) o_tg[sg * HD + dbase + d] = o[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 256 threads stride output dims (1 pass for HD <= 256, 2 for 512)
    float M = m_tg[0];
    for (int s2 = 1; s2 < 8; ++s2) M = metal::max(M, m_tg[s2]);
    for (uint d = tid; d < (uint)HD; d += 256u) {
        float L = 0.0f;
        float acc = 0.0f;
        for (int s2 = 0; s2 < 8; ++s2) {
            const float w = metal::exp(m_tg[s2] - M);
            L += l_tg[s2] * w;
            acc += o_tg[s2 * HD + d] * w;
        }
        out[hq * HD + d] = (T)(acc / L);
    }
"""


def qsa_flash_skip_supported(
    q_row,
    k_backing,
    v_backing,
    *,
    compress_ratio: int = 4,
) -> bool:
    """Hardware capability check: HD multiple of 32 and TG memory <= 32 KiB."""

    if q_row.ndim != 2 or k_backing.ndim != 4 or v_backing.ndim != 4:
        return False
    hq, hd = int(q_row.shape[0]), int(q_row.shape[1])
    hkv = int(k_backing.shape[1])
    if hq <= 0 or hkv <= 0 or hq % hkv != 0:
        return False
    if int(k_backing.shape[3]) != hd or int(v_backing.shape[3]) != hd:
        return False
    if int(compress_ratio) <= 0:
        return False
    # TG memory: q_s[HD] + o_tg[8*HD] + m_tg[8] + l_tg[8] = (9*HD + 16)*4 bytes <= 32768
    return hd > 0 and hd % 32 == 0 and (9 * hd + 16) * 4 <= 32768


@lru_cache(maxsize=4)
def _kernel():
    return mx.fast.metal_kernel(
        name="mtplx_qsa_flash_skip",
        input_names=["q", "k", "v", "blocks", "params", "scale"],
        output_names=["out"],
        header=_HEADER,
        source=_SRC,
    )


def qsa_flash_skip(
    q_row,
    k_backing,
    v_backing,
    blocks,
    t_total,
    tail_start,
    scale,
    *,
    compress_ratio: int = 4,
):
    """q_row [Hq, HD] (post-norm, post-rope); k/v_backing the FULL cache
    arrays [1, Hkv, cap, HD] (read in place — no slicing copies); blocks
    [nsel] int32 sorted selected block ids; t_total the valid kv length;
    tail_start the first tail token (host int). Returns out [Hq, HD]."""
    hq = int(q_row.shape[0])
    hd = int(q_row.shape[1])
    hkv = int(k_backing.shape[1])
    cap = int(k_backing.shape[2])
    blk = int(compress_ratio)
    if not qsa_flash_skip_supported(q_row, k_backing, v_backing, compress_ratio=blk):
        raise ValueError(
            f"unsupported qsa_flash_skip geometry: q={tuple(q_row.shape)}, "
            f"k={tuple(k_backing.shape)}, compress_ratio={blk}"
        )
    params = mx.array([int(t_total), int(tail_start), int(blocks.shape[0]), cap], dtype=mx.int32)
    k = _kernel()
    (out,) = k(
        inputs=[
            q_row.reshape(-1),
            k_backing.reshape(-1),
            v_backing.reshape(-1),
            blocks,
            params,
            mx.array([float(scale)], dtype=mx.float32),
        ],
        template=[("T", q_row.dtype), ("GQA", hq // hkv), ("HD", hd), ("BLK", blk)],
        grid=(hq * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(hq, hd)],
        output_dtypes=[q_row.dtype],
    )
    return out
