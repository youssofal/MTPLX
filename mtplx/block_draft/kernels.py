"""Clean-room Metal kernels for block-drafter proposal execution.

Three fused kernels eliminate the ring-copy, boolean-mask, decomposed-SDPA,
and Python-loop convolution overhead inside ``FastBlockDrafterRuntime.propose``:

1. ``ring_gqa_attention``: single-launch GQA FlashAttention reading valid
   logical positions directly out of a circular ``StaticContextRing`` plus the
   current block's keys/values, honoring per-layer sliding windows and causal
   or bidirectional block masks with zero ring copies and zero mask buffers.
2. ``qkv_split_norm_rope``: single-launch split of a fused QKV projection into
   ``(q, k, v)`` with per-head RMSNorm on Q and K plus NeoX rotary embedding
   at runtime tensor position ``pos``.
3. ``gated_conv_causal``: single-launch causal dynamic-kernel convolution over
   a block's rows, optionally fusing the residual addition on the post-sublayer
   side.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from typing import Any

import mlx.core as mx

from mtplx import nax_detect
from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

_SUPPORTED_DTYPES = (mx.bfloat16, mx.float16, mx.float32)

_METAL_HEADER = r"""
#include <metal_stdlib>
using namespace metal;
"""

_RING_GQA_SRC = _METAL["_RING_GQA_SRC"]

_QKV_SPLIT_NORM_ROPE_SRC = _METAL["_QKV_SPLIT_NORM_ROPE_SRC"]

_GATED_CONV_BODY = _METAL["_GATED_CONV_BODY"]

_GATED_CONV_TAIL_PLAIN = r"""
    out[r * uint(WIDTH) + w] = T(acc);
"""

_GATED_CONV_TAIL_RES = r"""
    const T conv_out = T(acc);
    out[r * uint(WIDTH) + w] = T(float(residual[r * uint(WIDTH) + w]) + float(conv_out));
"""

_GATED_CONV_TAIL_PLAIN_F32 = r"""
    out[r * uint(WIDTH) + w] = acc;
"""

_GATED_CONV_TAIL_RES_F32 = r"""
    out[r * uint(WIDTH) + w] = float(residual[r * uint(WIDTH) + w]) + acc;
"""

_KV_SPLIT_NORM_ROPE_SRC = _METAL["_KV_SPLIT_NORM_ROPE_SRC"]

_GREEDY_CHAIN_WALK_SRC = _METAL["_GREEDY_CHAIN_WALK_SRC"]


_SAMPLED_CHAIN_WALK_SRC = _METAL["_SAMPLED_CHAIN_WALK_SRC"]


@lru_cache(maxsize=64)
def _ring_gqa_kernel(scale_lit: str):
    src = _RING_GQA_SRC.replace("SCALE_LIT", scale_lit)
    return mx.fast.metal_kernel(
        name="mtplx_block_draft_ring_gqa",
        input_names=["q", "ring_k", "ring_v", "block_k", "block_v", "ring_start", "ring_end", "pos"],
        output_names=["out"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=64)
def _qkv_split_norm_rope_kernel(rms_eps_lit: str, rope_base_lit: str):
    src = _QKV_SPLIT_NORM_ROPE_SRC.replace("RMS_EPS_LIT", rms_eps_lit).replace(
        "ROPE_BASE_LIT", rope_base_lit
    )
    return mx.fast.metal_kernel(
        name="mtplx_block_draft_qkv_norm_rope",
        input_names=["qkv", "q_norm_w", "k_norm_w", "pos"],
        output_names=["q_out", "k_out", "v_out"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=8)
def _gated_conv_kernel(with_residual: bool, f32_out: bool = False):
    inputs = ["x", "base", "kernels", "residual"] if with_residual else ["x", "base", "kernels"]
    if f32_out:
        tail = _GATED_CONV_TAIL_RES_F32 if with_residual else _GATED_CONV_TAIL_PLAIN_F32
        name = (
            "mtplx_block_draft_gated_conv_res_f32"
            if with_residual
            else "mtplx_block_draft_gated_conv_f32"
        )
    else:
        tail = _GATED_CONV_TAIL_RES if with_residual else _GATED_CONV_TAIL_PLAIN
        name = "mtplx_block_draft_gated_conv_res" if with_residual else "mtplx_block_draft_gated_conv"
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["out"],
        header=_METAL_HEADER,
        source=_GATED_CONV_BODY + tail,
    )


@lru_cache(maxsize=64)
def _kv_split_norm_rope_kernel(rms_eps_lit: str, rope_base_lit: str):
    src = _KV_SPLIT_NORM_ROPE_SRC.replace("RMS_EPS_LIT", rms_eps_lit).replace(
        "ROPE_BASE_LIT", rope_base_lit
    )
    return mx.fast.metal_kernel(
        name="mtplx_block_draft_kv_norm_rope",
        input_names=["kv", "k_norm_w", "pos"],
        output_names=["k_out", "v_out"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=1)
def _greedy_chain_walk_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_block_draft_greedy_chain_walk",
        input_names=["anchor_id", "candidate_ids", "table"],
        output_names=["block_ids"],
        header=_METAL_HEADER,
        source=_GREEDY_CHAIN_WALK_SRC,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _sampled_chain_walk_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_block_draft_sampled_chain_walk",
        input_names=["anchor_id", "candidate_ids", "table", "uniforms", "sampler_params"],
        output_names=["block_ids", "q_probs", "sure"],
        header=_METAL_HEADER,
        source=_SAMPLED_CHAIN_WALK_SRC,
        ensure_row_contiguous=True,
    )


_RING_GQA_SHARED4_SRC = _METAL["_RING_GQA_SHARED4_SRC"]


@lru_cache(maxsize=16)
def _ring_gqa_shared4_kernel(scale_lit: str):
    return mx.fast.metal_kernel(
        name="mtplx_block_draft_ring_gqa_s4",
        input_names=[
            "q",
            "ring_k",
            "ring_v",
            "block_k",
            "block_v",
            "ring_start",
            "ring_end",
            "pos",
        ],
        output_names=["out"],
        header=_METAL_HEADER,
        source=_RING_GQA_SHARED4_SRC.replace("SCALE_LIT", scale_lit),
        ensure_row_contiguous=True,
    )


ENV_RING_GQA_SPLIT = "MTPLX_BLOCK_DRAFT_RING_GQA_SPLIT"
_RING_GQA_OFF_VALUES = frozenset({"0", "off", "false", "no", "disabled"})
RING_GQA_HEAD_DIM = 128
RING_GQA_BN = 32
RING_GQA_SG_M = 8
RING_GQA_MAX_SPLITS = 32
RING_GQA_DEFAULT_TARGET_TGS = 80
RING_GQA_MAX_TG_BYTES = 28 * 1024
RING_GQA_M1_MAX_THREADS = 704
RING_GQA_LAZY_RESCALE_LOG2_DELTA = 8.0
_RING_GQA_LOG2E = 1.4426950408889634
_RING_GQA_NEG_FLT_MAX_LIT = "-3.402823466e+38f"
_RING_GQA_EMPTY_M_LIT = "-1.0e38f"


@dataclass(frozen=True)
class RingGqaKernelSpec:
    """Exact Metal kernel ABI and source for offline compilation gates."""

    name: str
    header: str
    template_params: tuple[tuple[str, str], ...]
    template_args: tuple[str, ...]
    input_params: tuple[tuple[str, str], ...]
    output_params: tuple[tuple[str, str], ...]
    source: str
    threads: int
    tg_bytes: int
    use_mpp: bool


def ring_gqa_split_enabled() -> bool:
    """Return True on NAX (Metal 4) GPUs unless ``MTPLX_BLOCK_DRAFT_RING_GQA_SPLIT`` overrides.

    Measured on M5 Max: ``split_mpp`` is 1.25x-1.58x faster cold-DRAM (and 1.02x-1.13x warm L2)
    than ``shared4``, whereas portable ``split_simd`` trails ``shared4`` (0.68x-0.93x).
    M1-M4 therefore stay on ``shared4`` unless ``MTPLX_BLOCK_DRAFT_RING_GQA_SPLIT=1`` is set.
    """
    raw = (os.environ.get(ENV_RING_GQA_SPLIT) or "").strip().lower()
    if raw:
        return raw not in _RING_GQA_OFF_VALUES
    from mtplx import nax_detect

    return bool(nax_detect.nax_available())


def select_ring_gqa_bm(fused_m: int) -> int:
    """Select fused query tile height ``BM`` (``32`` for ``<=32``, else ``64``)."""
    fm = int(fused_m)
    if fm < 1:
        raise ValueError(f"fused_m must be >= 1, got {fm}")
    return 32 if fm <= 32 else 64


def ring_gqa_split_threads(bm: int) -> int:
    """Threadgroup size for ``BM`` (``128`` for ``BM=32``, ``256`` for ``BM=64``)."""
    b = int(bm)
    if b not in (32, 64):
        raise ValueError(f"bm must be 32 or 64, got {b}")
    return (b // RING_GQA_SG_M) * 32


def ring_gqa_split_tg_bytes(bm: int, *, use_mpp: bool) -> int:
    """Exact ``sizeof(RingGqaTgMem)`` in bytes for ``(bm, use_mpp)``."""
    b = int(bm)
    if b not in (32, 64):
        raise ValueError(f"bm must be 32 or 64, got {b}")
    kv_bytes = 2 * RING_GQA_BN * RING_GQA_HEAD_DIM * 2  # k_stage + v_stage = 16,384 B
    if not use_mpp:
        return kv_bytes
    sp_bytes = b * RING_GQA_BN * 4  # per-SG union(float[8*32], T[8*32])
    meta_bytes = b * 4 * 4  # row_alpha, row_m, row_l, row_nan
    total = kv_bytes + sp_bytes + meta_bytes
    assert total % 16 == 0
    return total


def ring_gqa_combine_tg_bytes() -> int:
    """Exact ``sizeof(RingGqaCombineTg)`` in bytes (144 B, 16-byte aligned)."""
    return RING_GQA_MAX_SPLITS * 4 + 16


def choose_ring_gqa_splits(
    ring_cap: int,
    window: int | None,
    block_size: int,
    num_kv_heads: int,
    row_tiles: int,
    *,
    target_tgs: int = RING_GQA_DEFAULT_TARGET_TGS,
    num_splits: int | None = None,
) -> int:
    """Choose static Split-KV partition count in ``1..32`` without host reads."""
    if num_splits is not None:
        ns = int(num_splits)
        if not (1 <= ns <= RING_GQA_MAX_SPLITS):
            raise ValueError(f"num_splits must be in [1, {RING_GQA_MAX_SPLITS}], got {ns}")
        return ns
    cap = int(ring_cap)
    bsz = int(block_size)
    hkv = int(num_kv_heads)
    rt = int(row_tiles)
    if cap < 1:
        raise ValueError(f"ring_cap must be >= 1, got {cap}")
    if bsz < 1:
        raise ValueError(f"block_size must be >= 1, got {bsz}")
    if hkv < 1 or rt < 1:
        raise ValueError(f"num_kv_heads and row_tiles must be >= 1, got {hkv}, {rt}")
    win = 0 if window is None else int(window)
    max_ring = min(cap, win) if win > 0 else cap
    max_keys = max(0, max_ring) + bsz
    max_tiles = (max_keys + RING_GQA_BN - 1) // RING_GQA_BN
    if max_tiles <= 2:
        return 1
    base_tgs = hkv * rt
    tgt = max(1, int(target_tgs))
    if base_tgs >= tgt:
        return 1
    max_by_len = max(1, max_tiles // 2)
    desired = (tgt + base_tgs - 1) // base_tgs
    return max(1, min(RING_GQA_MAX_SPLITS, max_by_len, desired))


def ring_gqa_dispatch_geometry(
    *,
    block_size: int,
    num_heads: int,
    num_kv_heads: int,
    ring_cap: int,
    head_dim: int = RING_GQA_HEAD_DIM,
    window: int | None = None,
    use_mpp: bool = True,
    target_tgs: int = RING_GQA_DEFAULT_TARGET_TGS,
    num_splits: int | None = None,
) -> dict[str, Any]:
    """Pure-arithmetic dispatch and threadgroup SRAM audit (zero GPU work)."""
    bsz = int(block_size)
    hq = int(num_heads)
    hkv = int(num_kv_heads)
    cap = int(ring_cap)
    hd = int(head_dim)
    if hd != RING_GQA_HEAD_DIM:
        raise ValueError(f"Split-KV ring_gqa requires head_dim={RING_GQA_HEAD_DIM}, got {hd}")
    if hkv < 1 or hq < hkv or (hq % hkv) != 0:
        raise ValueError(f"num_heads ({hq}) must be a positive multiple of num_kv_heads ({hkv})")
    if bsz < 1 or cap < 1:
        raise ValueError(f"block_size ({bsz}) and ring_cap ({cap}) must be >= 1")
    gqa = hq // hkv
    fused_m = bsz * gqa
    bm = select_ring_gqa_bm(fused_m)
    row_tiles = (fused_m + bm - 1) // bm
    threads = ring_gqa_split_threads(bm)
    ns = choose_ring_gqa_splits(
        cap,
        window,
        bsz,
        hkv,
        row_tiles,
        target_tgs=target_tgs,
        num_splits=num_splits,
    )
    tg_bytes_mpp = ring_gqa_split_tg_bytes(bm, use_mpp=True)
    tg_bytes_simd = ring_gqa_split_tg_bytes(bm, use_mpp=False)
    comb_bytes = ring_gqa_combine_tg_bytes()
    uses_combine = ns > 1
    return {
        "block_size": bsz,
        "num_heads": hq,
        "num_kv_heads": hkv,
        "gqa_ratio": gqa,
        "head_dim": hd,
        "ring_cap": cap,
        "window": 0 if window is None else int(window),
        "fused_m": fused_m,
        "bm": bm,
        "bn": RING_GQA_BN,
        "sg_m": RING_GQA_SG_M,
        "row_tiles": row_tiles,
        "n_splits": ns,
        "pass1_threads": threads,
        "pass1_tgs": (row_tiles, hkv, ns),
        "pass1_total_tgs": row_tiles * hkv * ns,
        "pass1_tg_bytes": tg_bytes_mpp if use_mpp else tg_bytes_simd,
        "pass1_tg_bytes_mpp": tg_bytes_mpp,
        "pass1_tg_bytes_simd": tg_bytes_simd,
        "uses_combine": uses_combine,
        "combine_threads": RING_GQA_HEAD_DIM,
        "combine_total_tgs": (fused_m * hkv) if uses_combine else 0,
        "combine_tg_bytes": comb_bytes,
        "part_o_bytes_f32": (hkv * fused_m * ns * hd * 4) if uses_combine else 0,
        "part_ml_bytes_f32": (hkv * fused_m * ns * 2 * 4) if uses_combine else 0,
        "dispatches": 2 if uses_combine else 1,
        "barriers_per_kv_tile": 2,
    }


def _ring_gqa_split_header(use_mpp: bool) -> str:
    flag = 1 if use_mpp else 0
    return f"""
#include <metal_stdlib>
#include <metal_simdgroup>
#define MTPLX_RING_GQA_USE_MPP {flag}
#if MTPLX_RING_GQA_USE_MPP && defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#define MTPLX_RING_GQA_HAS_MPP 1
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#else
#define MTPLX_RING_GQA_HAS_MPP 0
#endif
using namespace metal;

inline bool mtplx_rgqa_is_nan_f32(float x) {{
    const uint32_t bits = as_type<uint32_t>(x);
    return (bits & 0x7FFFFFFFu) > 0x7F800000u;
}}

inline bool mtplx_rgqa_is_finite_f32(float x) {{
    const uint32_t bits = as_type<uint32_t>(x);
    return (bits & 0x7F800000u) != 0x7F800000u;
}}

inline float mtplx_rgqa_quiet_nan_f32() {{
    return as_type<float>(0x7FC00000u);
}}

template <int RING_CAP_V>
inline uint32_t mtplx_rgqa_slot_mod(int k_pos) {{
    int s = k_pos % RING_CAP_V;
    if (s < 0) s += RING_CAP_V;
    return uint32_t(s);
}}

template <int RING_CAP_V>
inline uint32_t mtplx_rgqa_slot_add(uint32_t slot0, uint32_t tok) {{
    if (RING_CAP_V >= 32) {{
        const uint32_t s = slot0 + tok;
        return (s >= uint32_t(RING_CAP_V)) ? (s - uint32_t(RING_CAP_V)) : s;
    }} else {{
        return (slot0 + tok) % uint32_t(RING_CAP_V);
    }}
}}

template <typename T, int NUM_KV_HEADS_V, int RING_CAP_V, uint32_t TOK_STRIDE, uint32_t PASSES>
inline void mtplx_rgqa_load_tile(
    thread uint4 (&regs)[PASSES],
    const device T* ring_head,
    const device T* block_buf,
    uint32_t kv_head,
    int tile_win_start,
    uint32_t n_ring,
    uint32_t total_keys,
    uint32_t t0,
    uint32_t ld_tok0,
    uint32_t ld_col8
) {{
    if (t0 + 32u <= n_ring) {{
        const uint32_t slot0 = mtplx_rgqa_slot_mod<RING_CAP_V>(tile_win_start + int(t0));
        #pragma clang loop unroll(full)
        for (uint32_t p = 0u; p < PASSES; ++p) {{
            const uint32_t tok = ld_tok0 + p * TOK_STRIDE;
            const uint32_t sl = mtplx_rgqa_slot_add<RING_CAP_V>(slot0, tok);
            regs[p] = *reinterpret_cast<const device uint4*>(
                ring_head + size_t(sl) * 128u + size_t(ld_col8)
            );
        }}
    }} else {{
        #pragma clang loop unroll(full)
        for (uint32_t p = 0u; p < PASSES; ++p) {{
            const uint32_t tok = ld_tok0 + p * TOK_STRIDE;
            const uint32_t c = t0 + tok;
            if (c < n_ring) {{
                const uint32_t sl = mtplx_rgqa_slot_mod<RING_CAP_V>(tile_win_start + int(c));
                regs[p] = *reinterpret_cast<const device uint4*>(
                    ring_head + size_t(sl) * 128u + size_t(ld_col8)
                );
            }} else if (c < total_keys) {{
                const uint32_t b = c - n_ring;
                const size_t boff =
                    (size_t(b) * size_t(NUM_KV_HEADS_V) + size_t(kv_head)) * 128u + size_t(ld_col8);
                regs[p] = *reinterpret_cast<const device uint4*>(block_buf + boff);
            }} else {{
                regs[p] = uint4(0u);
            }}
        }}
    }}
}}

template <typename T, uint32_t TOK_STRIDE, uint32_t PASSES>
inline void mtplx_rgqa_store_tile(
    threadgroup T* stage,
    const thread uint4 (&regs)[PASSES],
    uint32_t ld_tok0,
    uint32_t ld_col8
) {{
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < PASSES; ++p) {{
        const uint32_t tok = ld_tok0 + p * TOK_STRIDE;
        *reinterpret_cast<threadgroup uint4*>(stage + tok * 128u + ld_col8) = regs[p];
    }}
}}
"""


_RING_GQA_COMBINE_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

inline bool mtplx_rgqa_comb_is_nan_f32(float x) {
    const uint32_t bits = as_type<uint32_t>(x);
    return (bits & 0x7FFFFFFFu) > 0x7F800000u;
}

inline float mtplx_rgqa_comb_quiet_nan_f32() {
    return as_type<float>(0x7FC00000u);
}
"""


def _build_ring_gqa_split_source(scale_log2_lit: str, *, bm: int, split_out: bool) -> str:
    """Build single-source Split-KV FlashAttention kernel (Metal 4.0 MPP + Metal 3.1 SIMD)."""
    b = int(bm)
    nsg = b // RING_GQA_SG_M
    threads = nsg * 32
    tok_stride = threads // 16  # 16 threads per 256 B KV token (uint4 = 16 B = 8 elems)
    load_passes = RING_GQA_BN // tok_stride  # 4 for BM=32, 2 for BM=64
    q_passes = b // tok_stride  # 4 for both BM=32 and BM=64
    tg_bytes_mpp = ring_gqa_split_tg_bytes(b, use_mpp=True)
    tg_bytes_simd = ring_gqa_split_tg_bytes(b, use_mpp=False)

    if split_out:
        empty_epilogue = f"""
        if (tid < m_valid) {{
            const uint32_t gr = m_tile + tid;
            const size_t ml_off =
                (size_t(kv_head) * size_t(FUSED_M) + size_t(gr)) * size_t(NSPLIT) + size_t(split_idx);
            part_m[ml_off] = {_RING_GQA_EMPTY_M_LIT};
            part_l[ml_off] = 0.0f;
        }}
        return;"""

        mpp_epilogue = f"""
        if (sm_sub == 0u && my_r_live) {{
            const size_t ml_off =
                (size_t(kv_head) * size_t(FUSED_M) + size_t(my_gr)) * size_t(NSPLIT) + size_t(split_idx);
            if (my_nan != 0u) {{
                part_m[ml_off] = mtplx_rgqa_quiet_nan_f32();
                part_l[ml_off] = mtplx_rgqa_quiet_nan_f32();
            }} else if (my_l > 0.0f) {{
                part_m[ml_off] = my_m;
                part_l[ml_off] = my_l;
            }} else {{
                part_m[ml_off] = {_RING_GQA_EMPTY_M_LIT};
                part_l[ml_off] = 0.0f;
            }}
        }}
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {{
            if (ct_o0.is_valid_element(i)) {{
                const auto coord = ct_o0.get_multidimensional_index(i);
                const uint32_t r = sg_m_base + uint32_t(coord[1]);
                if (r < m_valid && tg.row_nan[r] == 0u && tg.row_l[r] > 0.0f) {{
                    const uint32_t col = uint32_t(coord[0]);
                    const uint32_t gr = m_tile + r;
                    const size_t p_row_off =
                        ((size_t(kv_head) * size_t(FUSED_M) + size_t(gr)) * size_t(NSPLIT) + size_t(split_idx)) * 128u;
                    part_o[p_row_off + col] = ct_o0[i];
                    part_o[p_row_off + 32u + col] = ct_o1[i];
                    part_o[p_row_off + 64u + col] = ct_o2[i];
                    part_o[p_row_off + 96u + col] = ct_o3[i];
                }}
            }}
        }}"""

        simd_epilogue = f"""
        #pragma clang loop unroll(full)
        for (uint32_t g = 0u; g < {RING_GQA_SG_M}u; ++g) {{
            if (!r_live[g]) continue;
            const uint32_t gr = m_tile + sg_m_base + g;
            const size_t ml_off =
                (size_t(kv_head) * size_t(FUSED_M) + size_t(gr)) * size_t(NSPLIT) + size_t(split_idx);
            if (lane == 0u) {{
                if (nan_v[g] != 0u) {{
                    part_m[ml_off] = mtplx_rgqa_quiet_nan_f32();
                    part_l[ml_off] = mtplx_rgqa_quiet_nan_f32();
                }} else if (lv[g] > 0.0f) {{
                    part_m[ml_off] = mv[g];
                    part_l[ml_off] = lv[g];
                }} else {{
                    part_m[ml_off] = {_RING_GQA_EMPTY_M_LIT};
                    part_l[ml_off] = 0.0f;
                }}
            }}
            if (nan_v[g] == 0u && lv[g] > 0.0f) {{
                *reinterpret_cast<device float4*>(part_o + ml_off * 128u + size_t(d0)) = acc[g];
            }}
        }}"""
    else:
        empty_epilogue = f"""
        for (uint32_t idx = tid; idx < m_valid * 128u; idx += {threads}u) {{
            const uint32_t r = idx >> 7u;
            const uint32_t col = idx & 127u;
            const uint32_t gr = m_tile + r;
            const uint32_t qr = gr / uint32_t(GQA_RATIO);
            const uint32_t gh = gr - qr * uint32_t(GQA_RATIO);
            const uint32_t qh = kv_head * uint32_t(GQA_RATIO) + gh;
            out[(size_t(qr) * size_t(NUM_HEADS) + size_t(qh)) * 128u + size_t(col)] = T(0.0f);
        }}
        return;"""

        mpp_epilogue = _METAL["_build_ring_gqa_split_source.mpp_epilogue"]

        simd_epilogue = f"""
        #pragma clang loop unroll(full)
        for (uint32_t g = 0u; g < {RING_GQA_SG_M}u; ++g) {{
            if (!r_live[g]) continue;
            const uint32_t gr = m_tile + sg_m_base + g;
            const uint32_t qr = gr / uint32_t(GQA_RATIO);
            const uint32_t gh = gr - qr * uint32_t(GQA_RATIO);
            const uint32_t qh = kv_head * uint32_t(GQA_RATIO) + gh;
            const size_t ob = (size_t(qr) * size_t(NUM_HEADS) + size_t(qh)) * 128u + size_t(d0);
            const float inv_l = (lv[g] > 0.0f) ? (1.0f / lv[g]) : 0.0f;
            const float4 ov = (nan_v[g] != 0u)
                ? float4(mtplx_rgqa_quiet_nan_f32())
                : ((lv[g] > 0.0f) ? (acc[g] * inv_l) : float4(0.0f));
            *reinterpret_cast<device uint2*>(out + ob) = as_type<uint2>(vec<T, 4>(ov));
        }}"""

    return f"""
    // Grid: (ROW_TILES * {threads}, NUM_KV_HEADS, NSPLIT), TG: ({threads}, 1, 1).
    // Fused (q_row, gqa_head) Split-KV FlashAttention over circular ring + block KV.
    constexpr uint32_t FUSED_M = uint32_t(BLOCK_SIZE) * uint32_t(GQA_RATIO);
    const uint32_t m_tile = threadgroup_position_in_grid.x * {b}u;
    const uint32_t kv_head = threadgroup_position_in_grid.y;
    const uint32_t split_idx = threadgroup_position_in_grid.z;
    if (m_tile >= FUSED_M || kv_head >= uint32_t(NUM_KV_HEADS) || split_idx >= uint32_t(NSPLIT)) {{
        return;
    }}

    const uint32_t tid = thread_position_in_threadgroup.x;
    const uint32_t sg = simdgroup_index_in_threadgroup;
    const uint32_t lane = thread_index_in_simdgroup;
    const uint32_t m_valid = min({b}u, FUSED_M - m_tile);

    const int r_start = ring_start[0];
    const int r_end = ring_end[0];
    int p_val = 0;
    if (WINDOW > 0) {{
        p_val = pos[0];
    }} else {{
        (void)pos;
    }}

    const uint32_t tile_q_min = m_tile / uint32_t(GQA_RATIO);
    int tile_win_start = r_start;
    if (WINDOW > 0) {{
        const int w_min = (p_val + int(tile_q_min)) - int(WINDOW) + 1;
        if (w_min > tile_win_start) tile_win_start = w_min;
    }}
    const uint32_t n_ring = (r_end > tile_win_start) ? uint32_t(r_end - tile_win_start) : 0u;
    const uint32_t total_keys = n_ring + uint32_t(BLOCK_KV_ROWS);
    const uint32_t total_tiles = (total_keys + 31u) >> 5u;

    const uint32_t tile_lo = (split_idx * total_tiles) / uint32_t(NSPLIT);
    const uint32_t tile_hi = ((split_idx + 1u) * total_tiles) / uint32_t(NSPLIT);
    if (tile_lo >= tile_hi) {{
        {empty_epilogue}
    }}

    const size_t ring_head_off = size_t(kv_head) * size_t(RING_CAP) * 128u;
    const device T* ring_k_head = ring_k + ring_head_off;
    const device T* ring_v_head = ring_v + ring_head_off;
    const float scale_log2e = float({scale_log2_lit});

    const uint32_t ld_tok0 = tid >> 4u;
    const uint32_t ld_col8 = (tid & 15u) << 3u;
    const uint32_t sg_m_base = sg * {RING_GQA_SG_M}u;
    const bool sg_active = (sg_m_base < m_valid);

#if MTPLX_RING_GQA_HAS_MPP
    struct alignas(16) RingGqaKvPair {{
        T k_stage[{RING_GQA_BN * RING_GQA_HEAD_DIM}];
        T v_stage[{RING_GQA_BN * RING_GQA_HEAD_DIM}];
    }};
    union alignas(16) RingGqaSgScoreProb {{
        float scores[{RING_GQA_SG_M * RING_GQA_BN}];
        T probs[{RING_GQA_SG_M * RING_GQA_BN}];
    }};
    struct alignas(16) RingGqaTgMem {{
        union {{
            RingGqaKvPair kv;
            T q_stage[{b * RING_GQA_HEAD_DIM}];
        }} buf;
        RingGqaSgScoreProb sp[{nsg}];
        float row_alpha[{b}];
        float row_m[{b}];
        float row_l[{b}];
        uint32_t row_nan[{b}];
    }};
    static_assert(sizeof(RingGqaTgMem) == {tg_bytes_mpp}u, "RingGqaTgMem MPP byte budget drift");
    static_assert(sizeof(RingGqaTgMem) <= {RING_GQA_MAX_TG_BYTES}u, "RingGqaTgMem exceeded 28 KiB ceiling");
    threadgroup RingGqaTgMem tg;

    // Stage fused Q tile [BM, 128] once into buf.q_stage (reused by kv after prologue).
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < {q_passes}u; ++p) {{
        const uint32_t r_loc = ld_tok0 + p * {tok_stride}u;
        uint4 qv = uint4(0u);
        if (r_loc < m_valid) {{
            const uint32_t gr = m_tile + r_loc;
            const uint32_t qr = gr / uint32_t(GQA_RATIO);
            const uint32_t gh = gr - qr * uint32_t(GQA_RATIO);
            const uint32_t qh = kv_head * uint32_t(GQA_RATIO) + gh;
            const size_t qoff = (size_t(qr) * size_t(NUM_HEADS) + size_t(qh)) * 128u + size_t(ld_col8);
            qv = *reinterpret_cast<const device uint4*>(q + qoff);
        }}
        *reinterpret_cast<threadgroup uint4*>(&tg.buf.q_stage[r_loc * 128u + ld_col8]) = qv;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        {RING_GQA_SG_M}, {RING_GQA_BN}, 32,
        false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<qk_desc, execution_simdgroup> mm_qk;
    auto tQ = tensor<threadgroup T, extents<int, 128, {RING_GQA_SG_M}>, tensor_inline>(
        &tg.buf.q_stage[sg_m_base * 128u],
        extents<int, 128, {RING_GQA_SG_M}>()
    );
    auto qc0 = mm_qk.template get_left_input_cooperative_tensor<T, T, float>();
    auto qc1 = mm_qk.template get_left_input_cooperative_tensor<T, T, float>();
    auto qc2 = mm_qk.template get_left_input_cooperative_tensor<T, T, float>();
    auto qc3 = mm_qk.template get_left_input_cooperative_tensor<T, T, float>();
    if (sg_active) {{
        auto sq0 = tQ.template slice<32, {RING_GQA_SG_M}>(0, 0);
        auto sq1 = tQ.template slice<32, {RING_GQA_SG_M}>(32, 0);
        auto sq2 = tQ.template slice<32, {RING_GQA_SG_M}>(64, 0);
        auto sq3 = tQ.template slice<32, {RING_GQA_SG_M}>(96, 0);
        qc0.load(sq0);
        qc1.load(sq1);
        qc2.load(sq2);
        qc3.load(sq3);
    }}

    // Overlap first K tile DRAM fetch with Q fragment load.
    uint4 k0_reg[{load_passes}];
    mtplx_rgqa_load_tile<T, NUM_KV_HEADS, RING_CAP, {tok_stride}u, {load_passes}u>(
        k0_reg, ring_k_head, block_k, kv_head, tile_win_start, n_ring, total_keys,
        tile_lo << 5u, ld_tok0, ld_col8
    );

    // Wait for all SGs to finish reading q_stage before overwriting with k_stage.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mtplx_rgqa_store_tile<T, {tok_stride}u, {load_passes}u>(tg.buf.kv.k_stage, k0_reg, ld_tok0, ld_col8);

    auto tK = tensor<threadgroup T, extents<int, 128, {RING_GQA_BN}>, tensor_inline>(
        &tg.buf.kv.k_stage[0],
        extents<int, 128, {RING_GQA_BN}>()
    );
    auto sK0 = tK.template slice<32, {RING_GQA_BN}>(0, 0);
    auto sK1 = tK.template slice<32, {RING_GQA_BN}>(32, 0);
    auto sK2 = tK.template slice<32, {RING_GQA_BN}>(64, 0);
    auto sK3 = tK.template slice<32, {RING_GQA_BN}>(96, 0);
    auto ct_qk = mm_qk.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(qc0)>, decltype(sK0), float>();

    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        {RING_GQA_SG_M}, 32, {RING_GQA_BN},
        false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<pv_desc, execution_simdgroup> mm_pv;
    auto tP = tensor<threadgroup T, extents<int, {RING_GQA_BN}, {RING_GQA_SG_M}>, tensor_inline>(
        &tg.sp[sg].probs[0],
        extents<int, {RING_GQA_BN}, {RING_GQA_SG_M}>()
    );
    auto pc = mm_pv.template get_left_input_cooperative_tensor<T, T, float>();
    auto tV = tensor<threadgroup T, extents<int, 128, {RING_GQA_BN}>, tensor_inline>(
        &tg.buf.kv.v_stage[0],
        extents<int, 128, {RING_GQA_BN}>()
    );
    auto sV0 = tV.template slice<32, {RING_GQA_BN}>(0, 0);
    auto sV1 = tV.template slice<32, {RING_GQA_BN}>(32, 0);
    auto sV2 = tV.template slice<32, {RING_GQA_BN}>(64, 0);
    auto sV3 = tV.template slice<32, {RING_GQA_BN}>(96, 0);
    auto ct_o0 = mm_pv.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(pc)>, decltype(sV0), float>();
    auto ct_o1 = mm_pv.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(pc)>, decltype(sV0), float>();
    auto ct_o2 = mm_pv.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(pc)>, decltype(sV0), float>();
    auto ct_o3 = mm_pv.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(pc)>, decltype(sV0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {{
        if (ct_o0.is_valid_element(i)) {{
            ct_o0[i] = 0.0f;
            ct_o1[i] = 0.0f;
            ct_o2[i] = 0.0f;
            ct_o3[i] = 0.0f;
        }}
    }}

    // Per-lane softmax mapping inside each 32-lane SG: 8 rows x 4 lanes (8 keys/lane).
    const uint32_t sm_r_loc = lane >> 2u;
    const uint32_t sm_sub = lane & 3u;
    const uint32_t sm_t_base = sm_sub << 3u;
    const uint32_t my_r = sg_m_base + sm_r_loc;
    const bool my_r_live = (my_r < m_valid);
    const uint32_t my_gr = m_tile + my_r;
    const uint32_t my_q_row = my_r_live ? (my_gr / uint32_t(GQA_RATIO)) : 0u;

    uint32_t my_win_off = 0u;
    uint32_t tile_win_max_off = 0u;
    if (WINDOW > 0) {{
        if (n_ring > 0u) {{
            const int my_w = (p_val + int(my_q_row)) - int(WINDOW) + 1;
            const int my_ws = (my_w > r_start) ? my_w : r_start;
            const int my_wc = (my_ws > r_end) ? r_end : my_ws;
            my_win_off = (my_wc > tile_win_start) ? uint32_t(my_wc - tile_win_start) : 0u;

            const uint32_t tile_q_max = (m_tile + m_valid - 1u) / uint32_t(GQA_RATIO);
            const int max_w = (p_val + int(tile_q_max)) - int(WINDOW) + 1;
            const int max_ws = (max_w > r_start) ? max_w : r_start;
            const int max_wc = (max_ws > r_end) ? r_end : max_ws;
            tile_win_max_off = (max_wc > tile_win_start) ? uint32_t(max_wc - tile_win_start) : 0u;
        }}
    }}
    const uint32_t my_c_hi = n_ring + ((CAUSAL != 0) ? (my_q_row + 1u) : uint32_t(BLOCK_KV_ROWS));

    float my_m = {_RING_GQA_NEG_FLT_MAX_LIT};
    float my_l = 0.0f;
    uint32_t my_nan = 0u;

    for (uint32_t ti = tile_lo; ti < tile_hi; ++ti) {{
        const uint32_t t0 = ti << 5u;

        // Barrier 1 of 2: publish K[ti] and wait for PV[ti-1] reads of v_stage.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Software-pipeline V[ti] DRAM load while computing QK[ti].
        uint4 v_reg[{load_passes}];
        mtplx_rgqa_load_tile<T, NUM_KV_HEADS, RING_CAP, {tok_stride}u, {load_passes}u>(
            v_reg, ring_v_head, block_v, kv_head, tile_win_start, n_ring, total_keys,
            t0, ld_tok0, ld_col8
        );

        bool do_pv = false;
        bool any_rescale = false;
        if (sg_active) {{
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < ct_qk.get_capacity(); ++i) {{
                if (ct_qk.is_valid_element(i)) {{
                    ct_qk[i] = 0.0f;
                }}
            }}
            mm_qk.run(qc0, sK0, ct_qk);
            mm_qk.run(qc1, sK1, ct_qk);
            mm_qk.run(qc2, sK2, ct_qk);
            mm_qk.run(qc3, sK3, ct_qk);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < ct_qk.get_capacity(); ++i) {{
                if (ct_qk.is_valid_element(i)) {{
                    const auto coord = ct_qk.get_multidimensional_index(i);
                    tg.sp[sg].scores[uint32_t(coord[1]) * 32u + uint32_t(coord[0])] =
                        ct_qk[i] * scale_log2e;
                }}
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const bool is_interior = (t0 >= tile_win_max_off) && (t0 + 32u <= n_ring);
            float sv[8];
            bool vis[8];
            float tmax = {_RING_GQA_NEG_FLT_MAX_LIT};
            uint32_t tile_vis = 0u;
            uint32_t tile_nan = my_nan;
            #pragma clang loop unroll(full)
            for (uint32_t e = 0u; e < 8u; ++e) {{
                const uint32_t t = sm_t_base + e;
                const uint32_t c = t0 + t;
                const bool v_ok = my_r_live && (is_interior || ((c >= my_win_off) && (c < my_c_hi)));
                vis[e] = v_ok;
                const float s_val = tg.sp[sg].scores[sm_r_loc * 32u + t];
                sv[e] = s_val;
                if (v_ok) {{
                    tile_vis = 1u;
                    if (mtplx_rgqa_is_nan_f32(s_val)) {{
                        tile_nan = 1u;
                    }} else {{
                        tmax = max(tmax, s_val);
                    }}
                }}
            }}

            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));
            tile_vis |= simd_shuffle_xor(tile_vis, ushort(1));
            tile_vis |= simd_shuffle_xor(tile_vis, ushort(2));
            tile_nan |= simd_shuffle_xor(tile_nan, ushort(1));
            tile_nan |= simd_shuffle_xor(tile_nan, ushort(2));
            if (tile_vis != 0u && tile_nan == 0u && !mtplx_rgqa_is_finite_f32(tmax)) {{
                tile_nan = 1u;
            }}

            float alpha = 1.0f;
            T p_q[8];
            if (tile_nan != 0u) {{
                my_nan = 1u;
                #pragma clang loop unroll(full)
                for (uint32_t e = 0u; e < 8u; ++e) p_q[e] = T(0.0f);
            }} else if (tile_vis != 0u) {{
                if (my_l == 0.0f) {{
                    my_m = tmax;
                }} else {{
                    const float delta = tmax - my_m;
                    if (delta > {RING_GQA_LAZY_RESCALE_LOG2_DELTA}f) {{
                        const float m_diff = my_m - tmax;
                        alpha = (m_diff > -126.0f) ? metal::exp2(m_diff) : 0.0f;
                        my_m = tmax;
                    }}
                }}
                float tsum = 0.0f;
                #pragma clang loop unroll(full)
                for (uint32_t e = 0u; e < 8u; ++e) {{
                    const float diff = sv[e] - my_m;
                    const float p_raw = (vis[e] && (diff > -126.0f)) ? metal::exp2(diff) : 0.0f;
                    const T pq = T(p_raw);
                    p_q[e] = pq;
                    tsum += float(pq);
                }}
                tsum += simd_shuffle_xor(tsum, ushort(1));
                tsum += simd_shuffle_xor(tsum, ushort(2));
                my_l = fma(alpha, my_l, tsum);
            }} else {{
                #pragma clang loop unroll(full)
                for (uint32_t e = 0u; e < 8u; ++e) p_q[e] = T(0.0f);
            }}

            // Wait for all lanes in this SG to finish reading scores before overwriting with probs.
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint32_t e = 0u; e < 8u; ++e) {{
                tg.sp[sg].probs[sm_r_loc * 32u + sm_t_base + e] = p_q[e];
            }}
            if (sm_sub == 0u) {{
                tg.row_alpha[my_r] = alpha;
            }}
            do_pv = (simd_or((tile_vis != 0u && tile_nan == 0u) ? 1u : 0u) != 0u);
            any_rescale = (simd_or((alpha != 1.0f) ? 1u : 0u) != 0u);
        }}

        mtplx_rgqa_store_tile<T, {tok_stride}u, {load_passes}u>(tg.buf.kv.v_stage, v_reg, ld_tok0, ld_col8);

        // Barrier 2 of 2: publish V[ti], probs[ti], row_alpha[ti] and wait for QK[ti] reads of k_stage.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool has_next = (ti + 1u) < tile_hi;
        uint4 kn_reg[{load_passes}];
        if (has_next) {{
            mtplx_rgqa_load_tile<T, NUM_KV_HEADS, RING_CAP, {tok_stride}u, {load_passes}u>(
                kn_reg, ring_k_head, block_k, kv_head, tile_win_start, n_ring, total_keys,
                t0 + 32u, ld_tok0, ld_col8
            );
        }}

        if (sg_active && do_pv) {{
            if (any_rescale) {{
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {{
                    if (ct_o0.is_valid_element(i)) {{
                        const auto coord = ct_o0.get_multidimensional_index(i);
                        const float a = tg.row_alpha[sg_m_base + uint32_t(coord[1])];
                        ct_o0[i] *= a;
                        ct_o1[i] *= a;
                        ct_o2[i] *= a;
                        ct_o3[i] *= a;
                    }}
                }}
            }}
            pc.load(tP);
            mm_pv.run(pc, sV0, ct_o0);
            mm_pv.run(pc, sV1, ct_o1);
            mm_pv.run(pc, sV2, ct_o2);
            mm_pv.run(pc, sV3, ct_o3);
        }}

        if (has_next) {{
            mtplx_rgqa_store_tile<T, {tok_stride}u, {load_passes}u>(tg.buf.kv.k_stage, kn_reg, ld_tok0, ld_col8);
        }}
    }}

    if (sg_active) {{
        if (sm_sub == 0u) {{
            tg.row_m[my_r] = my_m;
            tg.row_l[my_r] = my_l;
            tg.row_nan[my_r] = my_nan;
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {mpp_epilogue}
    }}
#else
    struct alignas(16) RingGqaTgMem {{
        T k_stage[{RING_GQA_BN * RING_GQA_HEAD_DIM}];
        T v_stage[{RING_GQA_BN * RING_GQA_HEAD_DIM}];
    }};
    static_assert(sizeof(RingGqaTgMem) == {tg_bytes_simd}u, "RingGqaTgMem SIMD byte budget drift");
    static_assert(sizeof(RingGqaTgMem) <= {RING_GQA_MAX_TG_BYTES}u, "RingGqaTgMem exceeded 28 KiB ceiling");
    threadgroup RingGqaTgMem tg;

    const uint32_t d0 = lane << 2u;
    float4 qv[{RING_GQA_SG_M}];
    float4 acc[{RING_GQA_SG_M}];
    float mv[{RING_GQA_SG_M}];
    float lv[{RING_GQA_SG_M}];
    uint32_t nan_v[{RING_GQA_SG_M}];
    bool r_live[{RING_GQA_SG_M}];
    uint32_t win_off[{RING_GQA_SG_M}];
    uint32_t c_hi[{RING_GQA_SG_M}];

    #pragma clang loop unroll(full)
    for (uint32_t g = 0u; g < {RING_GQA_SG_M}u; ++g) {{
        const uint32_t r_loc = sg_m_base + g;
        const bool live = (r_loc < m_valid);
        r_live[g] = live;
        acc[g] = float4(0.0f);
        mv[g] = {_RING_GQA_NEG_FLT_MAX_LIT};
        lv[g] = 0.0f;
        nan_v[g] = 0u;
        win_off[g] = 0u;
        c_hi[g] = 0u;
        if (live) {{
            const uint32_t gr = m_tile + r_loc;
            const uint32_t qr = gr / uint32_t(GQA_RATIO);
            const uint32_t gh = gr - qr * uint32_t(GQA_RATIO);
            const uint32_t qh = kv_head * uint32_t(GQA_RATIO) + gh;
            const size_t qoff = (size_t(qr) * size_t(NUM_HEADS) + size_t(qh)) * 128u + size_t(d0);
            qv[g] = float4(as_type<vec<T, 4>>(*reinterpret_cast<const device uint2*>(q + qoff))) * scale_log2e;
            if (WINDOW > 0) {{
                if (n_ring > 0u) {{
                    const int w_r = (p_val + int(qr)) - int(WINDOW) + 1;
                    const int ws = (w_r > r_start) ? w_r : r_start;
                    const int wc = (ws > r_end) ? r_end : ws;
                    win_off[g] = (wc > tile_win_start) ? uint32_t(wc - tile_win_start) : 0u;
                }}
            }}
            c_hi[g] = n_ring + ((CAUSAL != 0) ? (qr + 1u) : uint32_t(BLOCK_KV_ROWS));
        }} else {{
            qv[g] = float4(0.0f);
        }}
    }}

    uint4 k0_reg[{load_passes}];
    mtplx_rgqa_load_tile<T, NUM_KV_HEADS, RING_CAP, {tok_stride}u, {load_passes}u>(
        k0_reg, ring_k_head, block_k, kv_head, tile_win_start, n_ring, total_keys,
        tile_lo << 5u, ld_tok0, ld_col8
    );
    mtplx_rgqa_store_tile<T, {tok_stride}u, {load_passes}u>(tg.k_stage, k0_reg, ld_tok0, ld_col8);

    for (uint32_t ti = tile_lo; ti < tile_hi; ++ti) {{
        const uint32_t t0 = ti << 5u;

        // Barrier 1 of 2: publish K[ti] and wait for PV[ti-1] reads of v_stage.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint4 v_reg[{load_passes}];
        mtplx_rgqa_load_tile<T, NUM_KV_HEADS, RING_CAP, {tok_stride}u, {load_passes}u>(
            v_reg, ring_v_head, block_v, kv_head, tile_win_start, n_ring, total_keys,
            t0, ld_tok0, ld_col8
        );

        float p_lane[{RING_GQA_SG_M}];
        bool do_pv = false;
        if (sg_active) {{
            float sc_lane[{RING_GQA_SG_M}];
            #pragma clang loop unroll(full)
            for (uint32_t g = 0u; g < {RING_GQA_SG_M}u; ++g) {{
                sc_lane[g] = 0.0f;
                p_lane[g] = 0.0f;
            }}
            for (uint32_t t = 0u; t < 32u; ++t) {{
                const float4 kf = float4(
                    as_type<vec<T, 4>>(*reinterpret_cast<const threadgroup uint2*>(&tg.k_stage[t * 128u + d0]))
                );
                #pragma clang loop unroll(full)
                for (uint32_t g = 0u; g < {RING_GQA_SG_M}u; ++g) {{
                    const float4 prod = qv[g] * kf;
                    const float sc = simd_sum((prod.x + prod.y) + (prod.z + prod.w));
                    if (lane == t) sc_lane[g] = sc;
                }}
            }}

            const uint32_t c_lane = t0 + lane;
            uint32_t any_vis_mask = 0u;
            #pragma clang loop unroll(full)
            for (uint32_t g = 0u; g < {RING_GQA_SG_M}u; ++g) {{
                const bool v_ok = r_live[g] && (c_lane >= win_off[g]) && (c_lane < c_hi[g]);
                const float s_val = sc_lane[g];
                const uint32_t t_nan = nan_v[g] | simd_or((v_ok && mtplx_rgqa_is_nan_f32(s_val)) ? 1u : 0u);
                const uint32_t t_vis = simd_or(v_ok ? 1u : 0u);
                if (t_nan != 0u) {{
                    nan_v[g] = 1u;
                }} else if (t_vis != 0u) {{
                    const float tmax = simd_max(v_ok ? s_val : {_RING_GQA_NEG_FLT_MAX_LIT});
                    if (!mtplx_rgqa_is_finite_f32(tmax)) {{
                        nan_v[g] = 1u;
                    }} else {{
                        float alpha = 1.0f;
                        if (lv[g] == 0.0f) {{
                            mv[g] = tmax;
                        }} else {{
                            const float delta = tmax - mv[g];
                            if (delta > {RING_GQA_LAZY_RESCALE_LOG2_DELTA}f) {{
                                const float md = mv[g] - tmax;
                                alpha = (md > -126.0f) ? metal::exp2(md) : 0.0f;
                                mv[g] = tmax;
                                acc[g] *= alpha;
                            }}
                        }}
                        const float diff = s_val - mv[g];
                        const float pw = (v_ok && (diff > -126.0f)) ? metal::exp2(diff) : 0.0f;
                        p_lane[g] = pw;
                        const float tsum = simd_sum(pw);
                        lv[g] = fma(alpha, lv[g], tsum);
                        any_vis_mask = 1u;
                    }}
                }}
            }}
            do_pv = (any_vis_mask != 0u);
        }}

        mtplx_rgqa_store_tile<T, {tok_stride}u, {load_passes}u>(tg.v_stage, v_reg, ld_tok0, ld_col8);

        // Barrier 2 of 2: publish V[ti] and wait for QK[ti] reads of k_stage.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool has_next = (ti + 1u) < tile_hi;
        uint4 kn_reg[{load_passes}];
        if (has_next) {{
            mtplx_rgqa_load_tile<T, NUM_KV_HEADS, RING_CAP, {tok_stride}u, {load_passes}u>(
                kn_reg, ring_k_head, block_k, kv_head, tile_win_start, n_ring, total_keys,
                t0 + 32u, ld_tok0, ld_col8
            );
        }}

        if (sg_active && do_pv) {{
            for (uint32_t t = 0u; t < 32u; ++t) {{
                const float4 vf = float4(
                    as_type<vec<T, 4>>(*reinterpret_cast<const threadgroup uint2*>(&tg.v_stage[t * 128u + d0]))
                );
                #pragma clang loop unroll(full)
                for (uint32_t g = 0u; g < {RING_GQA_SG_M}u; ++g) {{
                    const float pw = simd_shuffle(p_lane[g], ushort(t));
                    acc[g] = fma(pw, vf, acc[g]);
                }}
            }}
        }}

        if (has_next) {{
            mtplx_rgqa_store_tile<T, {tok_stride}u, {load_passes}u>(tg.k_stage, kn_reg, ld_tok0, ld_col8);
        }}
    }}

    if (sg_active) {{
        {simd_epilogue}
    }}
#endif
"""


_RING_GQA_COMBINE_SRC = f"""
    // Grid: (FUSED_M * 128, NUM_KV_HEADS, 1), TG: (128, 1, 1) = 4 SGs (1 thread per head dim).
    constexpr uint32_t FUSED_M = uint32_t(BLOCK_SIZE) * uint32_t(GQA_RATIO);
    static_assert(NSPLIT >= 1 && NSPLIT <= {RING_GQA_MAX_SPLITS}, "NSPLIT out of bounds");

    const uint32_t r = threadgroup_position_in_grid.x;
    const uint32_t kv_head = threadgroup_position_in_grid.y;
    const uint32_t d = thread_position_in_threadgroup.x;
    if (r >= FUSED_M || kv_head >= uint32_t(NUM_KV_HEADS) || d >= 128u) {{
        return;
    }}

    const uint32_t sg = simdgroup_index_in_threadgroup;
    const uint32_t lane = thread_index_in_simdgroup;
    const size_t ml_base = (size_t(kv_head) * size_t(FUSED_M) + size_t(r)) * size_t(NSPLIT);

    struct alignas(16) RingGqaCombineTg {{
        float w[{RING_GQA_MAX_SPLITS}];
        float inv_l;
        uint32_t flags;
        uint32_t pad[2];
    }};
    static_assert(sizeof(RingGqaCombineTg) == {ring_gqa_combine_tg_bytes()}u, "RingGqaCombineTg drift");
    threadgroup RingGqaCombineTg tg;

    if (sg == 0u) {{
        const bool active = (lane < uint32_t(NSPLIT));
        const float ms = active ? part_m[ml_base + size_t(lane)] : {_RING_GQA_NEG_FLT_MAX_LIT};
        const float ls = active ? part_l[ml_base + size_t(lane)] : 0.0f;
        const uint32_t snan =
            (active && (mtplx_rgqa_comb_is_nan_f32(ms) || mtplx_rgqa_comb_is_nan_f32(ls))) ? 1u : 0u;
        const bool has_data = active && (snan == 0u) && (ls > 0.0f);

        const float gmax = simd_max(has_data ? ms : {_RING_GQA_NEG_FLT_MAX_LIT});
        const uint32_t any_nan = simd_or(snan);
        const uint32_t any_data = simd_or(has_data ? 1u : 0u);

        float ws = 0.0f;
        float wl = 0.0f;
        if (has_data && any_nan == 0u) {{
            const float diff = ms - gmax;
            ws = (diff > -126.0f) ? metal::exp2(diff) : 0.0f;
            wl = ws * ls;
        }}
        if (active) {{
            tg.w[lane] = ws;
        }}
        const float total_l = simd_sum(wl);
        if (lane == 0u) {{
            if (any_nan != 0u || mtplx_rgqa_comb_is_nan_f32(total_l)) {{
                tg.inv_l = 0.0f;
                tg.flags = 2u;
            }} else if (any_data != 0u && total_l > 0.0f) {{
                tg.inv_l = 1.0f / total_l;
                tg.flags = 1u;
            }} else {{
                tg.inv_l = 0.0f;
                tg.flags = 0u;
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_val = 0.0f;
    const uint32_t flags = tg.flags;
    if (flags == 2u) {{
        out_val = mtplx_rgqa_comb_quiet_nan_f32();
    }} else if (flags == 1u) {{
        float acc = 0.0f;
        const size_t po_base = ml_base * 128u + size_t(d);
        for (uint32_t s = 0u; s < uint32_t(NSPLIT); ++s) {{
            const float w = tg.w[s];
            if (w != 0.0f) {{
                acc = fma(w, part_o[po_base + size_t(s) * 128u], acc);
            }}
        }}
        out_val = acc * tg.inv_l;
    }}

    const uint32_t qr = r / uint32_t(GQA_RATIO);
    const uint32_t gh = r - qr * uint32_t(GQA_RATIO);
    const uint32_t qh = kv_head * uint32_t(GQA_RATIO) + gh;
    out[(size_t(qr) * size_t(NUM_HEADS) + size_t(qh)) * 128u + size_t(d)] = T(out_val);
"""


@lru_cache(maxsize=32)
def _ring_gqa_split_kernel(scale_log2_lit: str, bm: int, split_out: bool, use_mpp: bool):
    tag = "mpp" if use_mpp else "simd"
    mode = "sk" if split_out else "dr"
    outputs = ["part_o", "part_m", "part_l"] if split_out else ["out"]
    return mx.fast.metal_kernel(
        name=f"mtplx_block_draft_ring_gqa_{mode}_bm{bm}_{tag}",
        input_names=[
            "q",
            "ring_k",
            "ring_v",
            "block_k",
            "block_v",
            "ring_start",
            "ring_end",
            "pos",
        ],
        output_names=outputs,
        header=_ring_gqa_split_header(use_mpp),
        source=_build_ring_gqa_split_source(scale_log2_lit, bm=bm, split_out=split_out),
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=2)
def _ring_gqa_combine_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_block_draft_ring_gqa_combine",
        input_names=["part_o", "part_m", "part_l"],
        output_names=["out"],
        header=_RING_GQA_COMBINE_HEADER,
        source=_RING_GQA_COMBINE_SRC,
        ensure_row_contiguous=True,
    )


def ring_gqa_offline_kernel_specs(
    *,
    dtypes: tuple[mx.Dtype, ...] = (mx.bfloat16, mx.float16),
    block_sizes: tuple[int, ...] = (1, 4, 8, 12, 16),
    causals: tuple[int, ...] = (0, 1),
    windows: tuple[int, ...] = (2048,),
    num_heads: int = 16,
    num_kv_heads: int = 2,
    ring_cap: int = 2056,
    use_mpp: bool = True,
    include_direct: bool = True,
    include_combine: bool = True,
) -> list[RingGqaKernelSpec]:
    """Return exact Metal template kernel specs for offline compilation gates."""
    gqa = int(num_heads) // int(num_kv_heads)
    scale_log2_lit = f"{(RING_GQA_HEAD_DIM**-0.5) * _RING_GQA_LOG2E:.9e}f"
    specs: list[RingGqaKernelSpec] = []
    seen_comb: set[tuple[str, int, int]] = set()
    seen_direct: set[tuple[str, int, int, int, int]] = set()

    for dt in dtypes:
        if dt == mx.bfloat16:
            mtype, dtag = "bfloat", "bf16"
        elif dt == mx.float16:
            mtype, dtag = "half", "fp16"
        else:
            raise ValueError(f"Unsupported offline spec dtype: {dt}")
        for m in block_sizes:
            fused_m = int(m) * gqa
            bm = select_ring_gqa_bm(fused_m)
            rt = (fused_m + bm - 1) // bm
            threads = ring_gqa_split_threads(bm)
            for win in windows:
                ns = choose_ring_gqa_splits(ring_cap, win if win > 0 else None, m, num_kv_heads, rt)
                split_out = ns > 1
                mode = "sk" if split_out else "dr"
                outs = (
                    (("part_o", "float"), ("part_m", "float"), ("part_l", "float"))
                    if split_out
                    else (("out", "T"),)
                )
                for ca in causals:
                    tag = "mpp" if use_mpp else "simd"
                    specs.append(
                        RingGqaKernelSpec(
                            name=f"mtplx_rgqa_{mode}_{dtag}_m{m}_bm{bm}_w{win}_c{ca}_{tag}",
                            header=_ring_gqa_split_header(use_mpp),
                            template_params=(
                                ("typename", "T"),
                                ("int", "NUM_HEADS"),
                                ("int", "NUM_KV_HEADS"),
                                ("int", "GQA_RATIO"),
                                ("int", "BLOCK_SIZE"),
                                ("int", "BLOCK_KV_ROWS"),
                                ("int", "RING_CAP"),
                                ("int", "WINDOW"),
                                ("int", "CAUSAL"),
                                ("int", "NSPLIT"),
                            ),
                            template_args=(
                                mtype,
                                str(num_heads),
                                str(num_kv_heads),
                                str(gqa),
                                str(m),
                                str(m),
                                str(ring_cap),
                                str(win),
                                str(ca),
                                str(ns),
                            ),
                            input_params=(
                                ("q", "T"),
                                ("ring_k", "T"),
                                ("ring_v", "T"),
                                ("block_k", "T"),
                                ("block_v", "T"),
                                ("ring_start", "int"),
                                ("ring_end", "int"),
                                ("pos", "int"),
                            ),
                            output_params=outs,
                            source=_build_ring_gqa_split_source(
                                scale_log2_lit, bm=bm, split_out=split_out
                            ),
                            threads=threads,
                            tg_bytes=ring_gqa_split_tg_bytes(bm, use_mpp=use_mpp),
                            use_mpp=use_mpp,
                        )
                    )
                    if include_direct and split_out:
                        dkey = (dtag, bm, win, ca, 16)
                        if dkey not in seen_direct:
                            seen_direct.add(dkey)
                            specs.append(
                                RingGqaKernelSpec(
                                    name=f"mtplx_rgqa_dr_{dtag}_m{m}_bm{bm}_w{win}_c{ca}_{tag}",
                                    header=_ring_gqa_split_header(use_mpp),
                                    template_params=(
                                        ("typename", "T"),
                                        ("int", "NUM_HEADS"),
                                        ("int", "NUM_KV_HEADS"),
                                        ("int", "GQA_RATIO"),
                                        ("int", "BLOCK_SIZE"),
                                        ("int", "BLOCK_KV_ROWS"),
                                        ("int", "RING_CAP"),
                                        ("int", "WINDOW"),
                                        ("int", "CAUSAL"),
                                        ("int", "NSPLIT"),
                                    ),
                                    template_args=(
                                        mtype,
                                        str(num_heads),
                                        str(num_kv_heads),
                                        str(gqa),
                                        str(m),
                                        str(m),
                                        "16",  # also exercises RING_CAP < 32 wrap path
                                        str(win),
                                        str(ca),
                                        "1",
                                    ),
                                    input_params=(
                                        ("q", "T"),
                                        ("ring_k", "T"),
                                        ("ring_v", "T"),
                                        ("block_k", "T"),
                                        ("block_v", "T"),
                                        ("ring_start", "int"),
                                        ("ring_end", "int"),
                                        ("pos", "int"),
                                    ),
                                    output_params=(("out", "T"),),
                                    source=_build_ring_gqa_split_source(
                                        scale_log2_lit, bm=bm, split_out=False
                                    ),
                                    threads=threads,
                                    tg_bytes=ring_gqa_split_tg_bytes(bm, use_mpp=use_mpp),
                                    use_mpp=use_mpp,
                                )
                            )
                if include_combine and split_out:
                    ckey = (dtag, int(m), ns)
                    if ckey not in seen_comb:
                        seen_comb.add(ckey)
                        specs.append(
                            RingGqaKernelSpec(
                                name=f"mtplx_rgqa_comb_{dtag}_m{m}_s{ns}",
                                header=_RING_GQA_COMBINE_HEADER,
                                template_params=(
                                    ("typename", "T"),
                                    ("int", "NUM_HEADS"),
                                    ("int", "NUM_KV_HEADS"),
                                    ("int", "GQA_RATIO"),
                                    ("int", "BLOCK_SIZE"),
                                    ("int", "NSPLIT"),
                                ),
                                template_args=(
                                    mtype,
                                    str(num_heads),
                                    str(num_kv_heads),
                                    str(gqa),
                                    str(m),
                                    str(ns),
                                ),
                                input_params=(
                                    ("part_o", "float"),
                                    ("part_m", "float"),
                                    ("part_l", "float"),
                                ),
                                output_params=(("out", "T"),),
                                source=_RING_GQA_COMBINE_SRC,
                                threads=RING_GQA_HEAD_DIM,
                                tg_bytes=ring_gqa_combine_tg_bytes(),
                                use_mpp=False,
                            )
                        )
    return specs


def _ring_gqa_split_dispatch(
    q: mx.array,
    ring_k: mx.array,
    ring_v: mx.array,
    block_k: mx.array,
    block_v: mx.array,
    ring_start: mx.array,
    ring_end: mx.array,
    pos: mx.array,
    *,
    num_heads: int,
    num_kv_heads: int,
    gqa_ratio: int,
    block_size: int,
    ring_cap: int,
    window: int,
    causal: bool,
    eff_scale: float,
    dtype: mx.Dtype,
) -> mx.array:
    rs_in = ring_start if ring_start.dtype == mx.int32 else ring_start.astype(mx.int32)
    re_in = ring_end if ring_end.dtype == mx.int32 else ring_end.astype(mx.int32)
    pos_in = pos if pos.dtype == mx.int32 else pos.astype(mx.int32)
    if rs_in.ndim == 0:
        rs_in = rs_in.reshape((1,))
    if re_in.ndim == 0:
        re_in = re_in.reshape((1,))
    if pos_in.ndim == 0:
        pos_in = pos_in.reshape((1,))

    fused_m = block_size * gqa_ratio
    bm = select_ring_gqa_bm(fused_m)
    row_tiles = (fused_m + bm - 1) // bm
    threads = ring_gqa_split_threads(bm)
    n_splits = choose_ring_gqa_splits(
        ring_cap,
        window if window > 0 else None,
        int(block_k.shape[1]),
        num_kv_heads,
        row_tiles,
    )
    use_mpp = bool(nax_detect.nax_available())
    scale_log2_lit = f"{eff_scale * _RING_GQA_LOG2E:.9e}f"
    template = [
        ("T", dtype),
        ("NUM_HEADS", num_heads),
        ("NUM_KV_HEADS", num_kv_heads),
        ("GQA_RATIO", gqa_ratio),
        ("BLOCK_SIZE", block_size),
        ("BLOCK_KV_ROWS", int(block_k.shape[1])),
        ("RING_CAP", ring_cap),
        ("WINDOW", window),
        ("CAUSAL", 1 if causal else 0),
        ("NSPLIT", n_splits),
    ]
    inputs = [q, ring_k, ring_v, block_k, block_v, rs_in, re_in, pos_in]
    out_shape = (1, block_size, num_heads * RING_GQA_HEAD_DIM)

    if n_splits == 1:
        return _ring_gqa_split_kernel(scale_log2_lit, bm, False, use_mpp)(
            inputs=inputs,
            template=template,
            grid=(row_tiles * threads, num_kv_heads, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[dtype],
        )[0]

    part_o, part_m, part_l = _ring_gqa_split_kernel(scale_log2_lit, bm, True, use_mpp)(
        inputs=inputs,
        template=template,
        grid=(row_tiles * threads, num_kv_heads, n_splits),
        threadgroup=(threads, 1, 1),
        output_shapes=[
            (num_kv_heads, fused_m, n_splits, RING_GQA_HEAD_DIM),
            (num_kv_heads, fused_m, n_splits),
            (num_kv_heads, fused_m, n_splits),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return _ring_gqa_combine_kernel()(
        inputs=[part_o, part_m, part_l],
        template=[
            ("T", dtype),
            ("NUM_HEADS", num_heads),
            ("NUM_KV_HEADS", num_kv_heads),
            ("GQA_RATIO", gqa_ratio),
            ("BLOCK_SIZE", block_size),
            ("NSPLIT", n_splits),
        ],
        grid=(fused_m * RING_GQA_HEAD_DIM, num_kv_heads, 1),
        threadgroup=(RING_GQA_HEAD_DIM, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[dtype],
    )[0]


def ring_gqa_attention(
    q: mx.array,
    ring_k: mx.array,
    ring_v: mx.array,
    block_k: mx.array,
    block_v: mx.array,
    ring_start: mx.array,
    ring_end: mx.array,
    pos: mx.array,
    *,
    window: int | None,
    causal: bool,
    scale: float | None = None,
) -> mx.array:
    """Attend a prefix of block queries to the ring and the full block K/V."""

    block_size = int(q.shape[1])
    block_kv_rows = int(block_k.shape[1])
    if block_size > block_kv_rows or block_kv_rows != int(block_v.shape[1]):
        raise ValueError("block queries must be a prefix of matching key and value rows")
    num_heads = int(q.shape[2])
    head_dim = int(q.shape[3])
    num_kv_heads = int(ring_k.shape[1])
    ring_cap = int(ring_k.shape[2])
    gqa_ratio = num_heads // num_kv_heads
    eff_scale = float(head_dim**-0.5) if scale is None else float(scale)
    dtype = q.dtype

    k_in = ring_k if ring_k.dtype == dtype else ring_k.astype(dtype)
    v_in = ring_v if ring_v.dtype == dtype else ring_v.astype(dtype)
    bk_in = block_k if block_k.dtype == dtype else block_k.astype(dtype)
    bv_in = block_v if block_v.dtype == dtype else block_v.astype(dtype)

    if (
        ring_gqa_split_enabled()
        and dtype in (mx.bfloat16, mx.float16)
        and head_dim == RING_GQA_HEAD_DIM
        and block_size >= 1
        and ring_cap >= 1
        and num_kv_heads >= 1
        and num_heads >= num_kv_heads
        and (num_heads % num_kv_heads) == 0
    ):
        return _ring_gqa_split_dispatch(
            q,
            k_in,
            v_in,
            bk_in,
            bv_in,
            ring_start,
            ring_end,
            pos,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            gqa_ratio=gqa_ratio,
            block_size=block_size,
            ring_cap=ring_cap,
            window=0 if window is None else int(window),
            causal=bool(causal),
            eff_scale=eff_scale,
            dtype=dtype,
        )

    if ring_start.ndim == 0:
        ring_start = ring_start.reshape((1,))
    if ring_end.ndim == 0:
        ring_end = ring_end.reshape((1,))
    if pos.ndim == 0:
        pos = pos.reshape((1,))

    if dtype in (mx.bfloat16, mx.float16) and head_dim == 128 and gqa_ratio >= 4 and (gqa_ratio % 4) == 0:
        head_groups = num_heads // 4
        return _ring_gqa_shared4_kernel(f"{eff_scale:.9e}f")(
            inputs=[q, k_in, v_in, bk_in, bv_in, ring_start, ring_end, pos],
            template=[
                ("T", dtype),
                ("NUM_HEADS", num_heads),
                ("NUM_KV_HEADS", num_kv_heads),
                ("GQA_RATIO", gqa_ratio),
                ("BLOCK_SIZE", block_size),
                ("BLOCK_KV_ROWS", block_kv_rows),
                ("RING_CAP", ring_cap),
                ("WINDOW", 0 if window is None else int(window)),
                ("CAUSAL", 1 if causal else 0),
            ],
            grid=(head_groups * 256, block_size, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, block_size, num_heads * head_dim)],
            output_dtypes=[dtype],
        )[0]

    row_tiles = (block_size + 1) // 2
    return _ring_gqa_kernel(f"{eff_scale:.9e}f")(
        inputs=[q, k_in, v_in, bk_in, bv_in, ring_start, ring_end, pos],
        template=[
            ("T", dtype),
            ("NUM_HEADS", num_heads),
            ("NUM_KV_HEADS", num_kv_heads),
            ("GQA_RATIO", gqa_ratio),
            ("HEAD_DIM", head_dim),
            ("BLOCK_SIZE", block_size),
            ("BLOCK_KV_ROWS", block_kv_rows),
            ("RING_CAP", ring_cap),
            ("WINDOW", 0 if window is None else int(window)),
            ("CAUSAL", 1 if causal else 0),
        ],
        grid=(num_heads * 256, row_tiles, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, block_size, num_heads * head_dim)],
        output_dtypes=[dtype],
    )[0]


def qkv_split_norm_rope(
    qkv: mx.array,
    q_norm_w: mx.array,
    k_norm_w: mx.array,
    pos: mx.array,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rms_eps: float,
    rope_base: float,
    use_rope: bool = True,
) -> tuple[mx.array, mx.array, mx.array]:
    """Split fused ``qkv [1, R, (HQ+2*HKV)*D]`` with Q/K RMSNorm + optional NeoX RoPE."""

    block_size = int(qkv.shape[1])
    dtype = qkv.dtype
    total_heads = int(num_heads) + 2 * int(num_kv_heads)
    qw = q_norm_w if q_norm_w.dtype == dtype else q_norm_w.astype(dtype)
    kw = k_norm_w if k_norm_w.dtype == dtype else k_norm_w.astype(dtype)
    q_out, k_out, v_out = _qkv_split_norm_rope_kernel(
        f"{float(rms_eps):.9e}f",
        f"{float(rope_base):.9e}f",
    )(
        inputs=[qkv, qw, kw, pos],
        template=[
            ("T", dtype),
            ("NUM_HEADS", int(num_heads)),
            ("NUM_KV_HEADS", int(num_kv_heads)),
            ("HEAD_DIM", int(head_dim)),
            ("BLOCK_SIZE", block_size),
            ("USE_ROPE", 1 if use_rope else 0),
        ],
        grid=(total_heads * 32, block_size, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (1, block_size, int(num_heads), int(head_dim)),
            (1, block_size, int(num_kv_heads), int(head_dim)),
            (1, block_size, int(num_kv_heads), int(head_dim)),
        ],
        output_dtypes=[dtype, dtype, dtype],
    )
    return q_out, k_out, v_out


def gated_conv_causal(
    x: mx.array,
    base: mx.array,
    kernels: mx.array,
    *,
    side: int,
    kernel_size: int,
    group_size: int,
    residual: mx.array | None = None,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Single-launch causal gated convolution over block rows (optional residual add)."""

    rows = int(x.shape[1])
    width = int(x.shape[2])
    dtype = x.dtype
    f32_out = out_dtype is not None and out_dtype == mx.float32
    b_in = base if base.dtype == dtype else base.astype(dtype)
    k_in = kernels if kernels.dtype == dtype else kernels.astype(dtype)
    with_res = residual is not None
    inputs = [x, b_in, k_in]
    if with_res:
        assert residual is not None
        res_dtype = mx.float32 if f32_out else dtype
        r_in = residual if residual.dtype == res_dtype else residual.astype(res_dtype)
        inputs.append(r_in)

    tg_x = min(256, max(32, width))
    return _gated_conv_kernel(with_res, f32_out)(
        inputs=inputs,
        template=[
            ("T", dtype),
            ("ROWS", rows),
            ("WIDTH", width),
            ("KERNEL", int(kernel_size)),
            ("GROUP", int(group_size)),
            ("SIDE", int(side)),
        ],
        grid=(width, rows, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[tuple(x.shape)],
        output_dtypes=[mx.float32 if f32_out else dtype],
    )[0]


def kv_split_norm_rope(
    kv: mx.array,
    k_norm_w: mx.array,
    pos: mx.array,
    *,
    num_kv_heads: int,
    head_dim: int,
    rms_eps: float,
    rope_base: float,
    use_rope: bool = True,
) -> tuple[mx.array, mx.array]:
    """Split fused ``kv [1, R, 2*HKV*D]`` into ring-ordered ``(k, v)`` with K RMSNorm + optional RoPE."""

    rows = int(kv.shape[1])
    dtype = kv.dtype
    kw = k_norm_w if k_norm_w.dtype == dtype else k_norm_w.astype(dtype)
    k_out, v_out = _kv_split_norm_rope_kernel(
        f"{float(rms_eps):.9e}f",
        f"{float(rope_base):.9e}f",
    )(
        inputs=[kv, kw, pos],
        template=[
            ("T", dtype),
            ("NUM_KV_HEADS", int(num_kv_heads)),
            ("HEAD_DIM", int(head_dim)),
            ("ROWS", rows),
            ("USE_ROPE", 1 if use_rope else 0),
        ],
        grid=(2 * int(num_kv_heads) * 32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (1, int(num_kv_heads), rows, int(head_dim)),
            (1, int(num_kv_heads), rows, int(head_dim)),
        ],
        output_dtypes=[dtype, dtype],
    )
    return k_out, v_out


def _greedy_chain_walk_mlx(
    anchor_id: mx.array,
    candidate_ids: mx.array,
    table: mx.array,
) -> mx.array:
    """Pure-MLX greedy transition chain walk (CPU/non-Metal fallback, trace-safe)."""

    drafts = int(candidate_ids.shape[0])
    sender = mx.array(0, dtype=mx.int32)
    picked: list[mx.array] = []
    for r in range(drafts):
        row_logits = table[r, 0] if r == 0 else table[r][sender]
        pick = mx.argmax(row_logits, axis=-1).astype(mx.int32)
        picked.append(candidate_ids[r][pick])
        sender = pick
    drafts_arr = mx.stack(picked, axis=0)
    return mx.concatenate(
        [anchor_id.reshape(1, 1), drafts_arr[None, :]], axis=1
    ).astype(mx.int32)


def _sampled_chain_walk_mlx(
    anchor_id: mx.array,
    candidate_ids: mx.array,
    table: mx.array,
    uniforms: mx.array,
    sampler_params: mx.array,
    *,
    independent: bool = False,
) -> tuple[mx.array, mx.array, mx.array]:
    """Pure-MLX sampled transition chain walk matching Metal & Python ``draft_chain``."""

    drafts = int(candidate_ids.shape[0])
    width = int(candidate_ids.shape[1])
    inv_temp = sampler_params[0]
    do_nucleus = (sampler_params[2] > 0.5) & (sampler_params[1] > 0.0) & (sampler_params[1] < 1.0)
    top_p = mx.where(do_nucleus, sampler_params[1], mx.array(mx.inf))
    min_p = sampler_params[3]
    top_k = mx.where(sampler_params[4] > 0.0, sampler_params[4], mx.array(mx.inf))
    cut = do_nucleus | (top_k < width)

    idx_arange = mx.arange(width, dtype=mx.int32)
    zero_f32 = mx.array(0.0, dtype=mx.float32)
    eps_f32 = mx.array(1e-30, dtype=mx.float32)
    neg_big = mx.array(-1e38, dtype=mx.float32)
    width_i32 = mx.array(width, dtype=mx.int32)
    zero_i32 = mx.array(0, dtype=mx.int32)
    uniform_fallback = mx.full((width,), 1.0 / float(width), dtype=mx.float32)

    sender = zero_i32
    picked: list[mx.array] = []
    q_rows: list[mx.array] = []
    sure: list[mx.array] = []
    for r in range(drafts):
        row_logits = table[r, 0] if (independent or r == 0) else table[r][sender]
        finite_mask = mx.isfinite(row_logits)
        safe_logits = mx.where(finite_mask, row_logits, neg_big)
        max_l = mx.max(safe_logits)
        exps = mx.where(
            finite_mask & (safe_logits > -1e37),
            mx.exp((safe_logits - max_l) * inv_temp),
            zero_f32,
        )
        exps = mx.where(mx.isfinite(exps), exps, zero_f32)
        sum_e = mx.sum(exps)
        bad_sum = (~(sum_e > 0.0)) | (~mx.isfinite(sum_e))
        probs = uncut = mx.where(bad_sum, uniform_fallback, exps / mx.maximum(sum_e, eps_f32))

        order = mx.argsort(-probs)
        sorted_p = probs[order]
        cum_before = mx.cumsum(sorted_p) - sorted_p
        keep_sorted = (idx_arange == 0) | ((cum_before < top_p) & (idx_arange < top_k))
        kept_sorted = mx.where(keep_sorted, sorted_p, zero_f32)
        kept_sum = mx.sum(kept_sorted)
        norm_sorted = mx.where(
            (kept_sum > 0.0) & mx.isfinite(kept_sum),
            kept_sorted / mx.maximum(kept_sum, eps_f32),
            sorted_p,
        )
        inv_order = mx.argsort(order)
        nuc_probs = norm_sorted[inv_order]
        probs = mx.where(cut, nuc_probs, probs)

        thresh = min_p * mx.max(probs)
        mp_kept = mx.where(probs >= thresh, probs, zero_f32)
        mp_sum = mx.sum(mp_kept)
        mp_probs = mx.where(
            (mp_sum > 0.0) & mx.isfinite(mp_sum),
            mp_kept / mx.maximum(mp_sum, eps_f32),
            probs,
        )
        probs = mx.where(min_p > 0.0, mp_probs, probs)

        u = uniforms[r]
        nz = probs > 0.0
        cdf = mx.cumsum(probs)
        hit = nz & (cdf > u)
        first_hit = mx.min(mx.where(hit, idx_arange, width_i32))
        last_nz = mx.max(mx.where(nz, idx_arange, zero_i32))
        pick = mx.where(first_hit < width_i32, first_hit, last_nz).astype(mx.int32)

        picked.append(candidate_ids[r][pick])
        q_rows.append(probs)
        sure.append(mx.stack([mx.max(uncut), uncut[pick]]))
        sender = pick

    drafts_arr = mx.stack(picked, axis=0)
    block_ids = mx.concatenate(
        [anchor_id.reshape(1, 1), drafts_arr[None, :]], axis=1
    ).astype(mx.int32)
    q_probs = mx.stack(q_rows, axis=0).astype(mx.float32)
    return block_ids, q_probs, mx.stack(sure).astype(mx.float32)


def greedy_chain_walk(
    anchor_id: mx.array,
    candidate_ids: mx.array,
    table: mx.array,
) -> mx.array:
    """Single-launch 32-thread greedy transition chain walk returning ``[1, D+1]`` int32."""

    drafts = int(candidate_ids.shape[0])
    width = int(candidate_ids.shape[1])
    a_in = anchor_id.astype(mx.int32) if anchor_id.dtype != mx.int32 else anchor_id
    c_in = candidate_ids.astype(mx.int32) if candidate_ids.dtype != mx.int32 else candidate_ids
    t_in = table.astype(mx.float32) if table.dtype != mx.float32 else table
    if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
        return _greedy_chain_walk_mlx(a_in, c_in, t_in)
    return _greedy_chain_walk_kernel()(
        inputs=[a_in, c_in, t_in],
        template=[("DRAFTS", drafts), ("WIDTH", width)],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, drafts + 1)],
        output_dtypes=[mx.int32],
    )[0]


def sampled_chain_walk(
    anchor_id: mx.array,
    candidate_ids: mx.array,
    table: mx.array,
    uniforms: mx.array,
    sampler_params: mx.array,
    *,
    independent: bool = False,
) -> tuple[mx.array, mx.array, mx.array]:
    """Single-launch 32-thread sampled transition chain walk for on-device rounds.

    Returns ``(block_ids [1, D+1] int32, q_probs [D, W] float32, sure [D, 2] float32)``, the first
    two matching Python ``draft_chain`` semantics for ``WIDTH <= 64``. ``sure`` is how sure the
    drafter is, before the request's own cuts: the chance of the row's best word and of the drawn
    one (at temperature 0 the same). ``sampler_params`` are the five numbers of
    ``chain.draft_params``; no setting needs another program. Falls back to trace-safe pure
    MLX on CPU.
    """

    drafts = int(candidate_ids.shape[0])
    width = int(candidate_ids.shape[1])
    if width <= 0 or width > 64:
        raise ValueError(f"sampled_chain_walk supports 1 <= width <= 64, got {width}")
    a_in = anchor_id.astype(mx.int32) if anchor_id.dtype != mx.int32 else anchor_id
    c_in = candidate_ids.astype(mx.int32) if candidate_ids.dtype != mx.int32 else candidate_ids
    t_in = table.astype(mx.float32) if table.dtype != mx.float32 else table
    u_in = uniforms.astype(mx.float32) if uniforms.dtype != mx.float32 else uniforms
    p_in = sampler_params.astype(mx.float32) if sampler_params.dtype != mx.float32 else sampler_params
    if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
        return _sampled_chain_walk_mlx(
            a_in, c_in, t_in, u_in, p_in, independent=independent
        )
    return _sampled_chain_walk_kernel()(
        inputs=[a_in, c_in, t_in, u_in, p_in],
        template=[
            ("DRAFTS", drafts),
            ("WIDTH", width),
            ("INDEPENDENT", 1 if independent else 0),
        ],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, drafts + 1), (drafts, width), (drafts, 2)],
        output_dtypes=[mx.int32, mx.float32, mx.float32],
    )


def metal_propose_kernels_available(
    head_dim: int,
    dtype: mx.Dtype,
) -> bool:
    """Whether the fused block-drafter Metal kernels support ``(head_dim, dtype)``."""

    return (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and dtype in _SUPPORTED_DTYPES
        and int(head_dim) >= 2
        and (int(head_dim) % 2) == 0
        and int(head_dim) <= 256
    )


__all__ = [
    "ENV_RING_GQA_SPLIT",
    "RING_GQA_BN",
    "RING_GQA_HEAD_DIM",
    "RING_GQA_LAZY_RESCALE_LOG2_DELTA",
    "RING_GQA_M1_MAX_THREADS",
    "RING_GQA_MAX_SPLITS",
    "RING_GQA_MAX_TG_BYTES",
    "RING_GQA_SG_M",
    "RingGqaKernelSpec",
    "choose_ring_gqa_splits",
    "gated_conv_causal",
    "greedy_chain_walk",
    "kv_split_norm_rope",
    "metal_propose_kernels_available",
    "qkv_split_norm_rope",
    "ring_gqa_attention",
    "ring_gqa_combine_tg_bytes",
    "ring_gqa_dispatch_geometry",
    "ring_gqa_offline_kernel_specs",
    "ring_gqa_split_enabled",
    "ring_gqa_split_tg_bytes",
    "ring_gqa_split_threads",
    "sampled_chain_walk",
    "select_ring_gqa_bm",
]
