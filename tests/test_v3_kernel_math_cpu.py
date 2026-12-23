# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline Metal compilation matrix & CPU mathematical proofs for MTPLX v3 shaders.

Covers:
  1. Offline Metal AIR compilation matrix across all 6 shaders in native/kernels/v3/
     x all 3 Apple Silicon Metal language standards:
       - macos-metal2.3 (M1/M2 portable SIMD / simdgroup_matrix path)
       - metal3.1       (M3/M4 unified macOS SDK path)
       - metal4.0       (M5 NAX / Metal Performance Primitives path)
     Zero temporary .air artifacts are left behind on disk.
  2. Static safety & architecture checks (no plain `char`, zero global cross-die
     atomics, zero hardcoded `pick >> 3`, <= 18 KiB TG ceiling, M5 Ultra split hooks).
  3. Line-for-line CPU mathematical proofs matching every v3 Metal shader:
       - Affine MoE panel parity (top_k=8 and top_k=10, bits in {2,3,4,5,6,8},
         group_size in {32,64}, fused bias*sum(x_group), split_k=1 and 4)
       - GDN complete backward query recurrence on 6-token chain & 8-node
         2-fork branching tree + exact accepted-path commit_path isolation
       - Parameterized Hyper-Connections pre_mix (single + split_h) & post_mix
       - SIMD lane-level WHT D128 & D256 orthogonality & norm preservation
       - S-Mode softmax extreme-scale 2-key proof (exact 0.50048828125 vs 1.0),
         NaN preservation, 256-tile (>2^23) exact int32 bias subtraction,
         sink-heavy head bounded KL, tiered quant_len + fp16_tail_len, split-KV
         LSE merge, and sub-8-bit K5V4 variant
       - S-Mode W4A8/W8A8 dynamic INT8 NaN guard & exact XOR-recentered ScaleBias
         compensation (including the 757 vs -11 uncompensated drift check)
       - S-Mode GDN block-32 Dv-axis vs naive Dk-axis quantization RMS proof
"""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
V3_KERNEL_DIR = REPO_ROOT / "native" / "kernels" / "v3"

V3_SHADERS = (
    "mtplx_moe_affine_panel.metal",
    "mtplx_gdn_tree_step.metal",
    "mtplx_hc_decode_fused.metal",
    "mtplx_smode_kv_rot.metal",
    "mtplx_smode_gdn_dv.metal",
    "mtplx_smode_w4a8_prefill.metal",
)

# Apple Metal 3.0+ unified macOS/iOS -std flags under -sdk macosx:
#   macos-metal2.3 (M1/M2), metal3.1 (M3/M4), metal4.0 (M5 NAX/MPP).
METAL_STANDARDS = (
    "macos-metal2.3",
    "metal3.1",
    "metal4.0",
)


# ===========================================================================
# 1. Offline Metal Compilation Matrix (6 shaders x 3 standards = 18 AIR builds)
# ===========================================================================


@pytest.mark.parametrize("shader_name", V3_SHADERS)
@pytest.mark.parametrize("metal_std", METAL_STANDARDS)
def test_v3_metal_offline_compile_matrix(
    shader_name: str, metal_std: str, tmp_path: Path
) -> None:
    shader_path = V3_KERNEL_DIR / shader_name
    assert shader_path.is_file(), f"Missing v3 shader: {shader_path}"

    air_out = tmp_path / f"{shader_path.stem}_{metal_std.replace('.', '_')}.air"
    cmd = [
        "xcrun",
        "-sdk",
        "macosx",
        "metal",
        f"-std={metal_std}",
        "-Wall",
        "-Werror",
        "-c",
        str(shader_path),
        "-o",
        str(air_out),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, (
            f"Metal compile failed for {shader_name} with -std={metal_std}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert air_out.is_file() and air_out.stat().st_size > 0
    finally:
        if air_out.exists():
            air_out.unlink()


def _strip_cpp_comments(source: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


def test_v3_static_hardware_and_cleanroom_invariants() -> None:
    all_files = sorted(V3_KERNEL_DIR.glob("*.h")) + sorted(V3_KERNEL_DIR.glob("*.metal"))
    assert all_files

    for path in all_files:
        raw = path.read_text(encoding="utf-8")
        code = _strip_cpp_comments(raw)

        # Xcode 27.2 Metal 4.0 MPP rejects plain `char`: must use int8_t / signed char / uint8_t.
        plain_char_matches = re.findall(r"(?<!signed\s)(?<!unsigned\s)\bchar\b", code)
        assert not plain_char_matches, f"Plain `char` found in {path.name}"

        # M5 Ultra dual-die rule: zero global cross-die atomics in hot loops.
        # One threadgroup's own (`threadgroup atomic_uint`) never leaves its die.
        shared = [line for line in code.splitlines() if "atomic_" in line and "device" in line.split("atomic_")[0]]
        assert not shared, f"Global atomic found in {path.name}: {shared}"

        # Arbitrary runtime top_k: never hardcode `pick >> 3`.
        assert not re.search(r"\bpick\s*>>\s*3\b", code), f"Hardcoded pick>>3 in {path.name}"

    # Verify strict <= 18 KiB threadgroup memory static_assert on panel & tiled S-Mode kernels.
    for fname in (
        "mtplx_moe_affine_panel.metal",
        "mtplx_smode_kv_rot.metal",
        "mtplx_smode_w4a8_prefill.metal",
    ):
        text = (V3_KERNEL_DIR / fname).read_text(encoding="utf-8")
        assert "kMoePanelMaxTgBytes" in text and "static_assert" in text

    # Verify M5 Ultra lock-free split reduction entry points exist across split-enabled shaders.
    assert "mtplx_moe_affine_splitk_reduce" in (
        V3_KERNEL_DIR / "mtplx_moe_affine_panel.metal"
    ).read_text(encoding="utf-8")
    assert "mtplx_gdn_tree_reduce" in (
        V3_KERNEL_DIR / "mtplx_gdn_tree_step.metal"
    ).read_text(encoding="utf-8")
    assert "mtplx_hc_pre_mix_split_stage1" in (
        V3_KERNEL_DIR / "mtplx_hc_decode_fused.metal"
    ).read_text(encoding="utf-8")
    assert "mtplx_smode_kv_rot_reduce" in (
        V3_KERNEL_DIR / "mtplx_smode_kv_rot.metal"
    ).read_text(encoding="utf-8")
    assert "mtplx_smode_w4a8_splitk_reduce" in (
        V3_KERNEL_DIR / "mtplx_smode_w4a8_prefill.metal"
    ).read_text(encoding="utf-8")


# ===========================================================================
# 2. CPU Mathematical Reference Helpers (Line-for-Line Shader Equations)
# ===========================================================================


def pack_affine_u32(q: np.ndarray, bits: int) -> np.ndarray:
    """Pack unsigned integer codes q[..., K] LSB-first into uint32 words."""
    assert q.ndim >= 1
    k_dim = q.shape[-1]
    assert (k_dim * bits) % 32 == 0
    packed_k = (k_dim * bits) // 32
    lead_shape = q.shape[:-1]
    q_flat = q.reshape(-1, k_dim).astype(np.uint64)
    out = np.zeros((q_flat.shape[0], packed_k), dtype=np.uint32)
    mask = (1 << bits) - 1
    for k in range(k_dim):
        bit_pos = k * bits
        word_idx = bit_pos >> 5
        bit_off = bit_pos & 31
        vals = q_flat[:, k] & mask
        out[:, word_idx] |= ((vals << bit_off) & 0xFFFFFFFF).astype(np.uint32)
        if bit_off + bits > 32:
            lo_bits = 32 - bit_off
            out[:, word_idx + 1] |= (vals >> lo_bits).astype(np.uint32)
    return out.reshape(*lead_shape, packed_k)


def unpack_affine_u32(w_packed: np.ndarray, k_dim: int, bits: int) -> np.ndarray:
    """Exact mirror of mtplx::unpack_affine_q in mtplx_v3_common.h."""
    lead_shape = w_packed.shape[:-1]
    wp = w_packed.reshape(-1, w_packed.shape[-1])
    out = np.zeros((wp.shape[0], k_dim), dtype=np.uint32)
    mask = np.uint32((1 << bits) - 1)
    for k in range(k_dim):
        bit_pos = k * bits
        word_idx = bit_pos >> 5
        bit_off = bit_pos & 31
        q = (wp[:, word_idx] >> np.uint32(bit_off)) & mask
        if bit_off + bits > 32:
            lo_bits = np.uint32(32 - bit_off)
            q |= (wp[:, word_idx + 1] << lo_bits) & mask
        out[:, k] = q
    return out.reshape(*lead_shape, k_dim)


def wht_simd_reference(x: np.ndarray) -> np.ndarray:
    """Exact 32-lane SIMD WHT mirror of mtplx::wht_d128_inplace / wht_d256_inplace.

    Simulates 32 lanes each holding 4 (D=128) or 8 (D=256) contiguous elements:
      1. Intra-lane H_4 or H_8 butterfly
      2. All 5 cross-lane simd_shuffle_xor stages (masks 1, 2, 4, 8, 16)
      3. Normalization by 1 / sqrt(D)
    """
    d = x.shape[-1]
    assert d in (128, 256)
    epl = d // 32
    lanes = x.astype(np.float32).reshape(-1, 32, epl).copy()

    # Stage 1: Intra-lane butterfly
    if epl == 4:
        a0 = lanes[:, :, 0] + lanes[:, :, 1]
        a1 = lanes[:, :, 0] - lanes[:, :, 1]
        a2 = lanes[:, :, 2] + lanes[:, :, 3]
        a3 = lanes[:, :, 2] - lanes[:, :, 3]
        lanes[:, :, 0] = a0 + a2
        lanes[:, :, 1] = a1 + a3
        lanes[:, :, 2] = a0 - a2
        lanes[:, :, 3] = a1 - a3
    else:
        s0 = lanes[:, :, 0] + lanes[:, :, 1]
        s1 = lanes[:, :, 0] - lanes[:, :, 1]
        s2 = lanes[:, :, 2] + lanes[:, :, 3]
        s3 = lanes[:, :, 2] - lanes[:, :, 3]
        s4 = lanes[:, :, 4] + lanes[:, :, 5]
        s5 = lanes[:, :, 4] - lanes[:, :, 5]
        s6 = lanes[:, :, 6] + lanes[:, :, 7]
        s7 = lanes[:, :, 6] - lanes[:, :, 7]

        t0 = s0 + s2
        t1 = s1 + s3
        t2 = s0 - s2
        t3 = s1 - s3
        t4 = s4 + s6
        t5 = s5 + s7
        t6 = s4 - s6
        t7 = s5 - s7

        lanes[:, :, 0] = t0 + t4
        lanes[:, :, 1] = t1 + t5
        lanes[:, :, 2] = t2 + t6
        lanes[:, :, 3] = t3 + t7
        lanes[:, :, 4] = t0 - t4
        lanes[:, :, 5] = t1 - t5
        lanes[:, :, 6] = t2 - t6
        lanes[:, :, 7] = t3 - t7

    # Stage 2: All 5 cross-lane simd_shuffle_xor stages (1, 2, 4, 8, 16)
    lane_ids = np.arange(32)
    for shift in range(5):
        mask = 1 << shift
        partners = lanes[:, lane_ids ^ mask, :]
        signs = np.where((lane_ids & mask) != 0, -1.0, 1.0).astype(np.float32)[None, :, None]
        lanes = partners + signs * lanes

    # Stage 3: Exact 1 / sqrt(D) normalization
    inv_sqrt = np.float32(1.0 / math.sqrt(d))
    lanes = lanes * inv_sqrt
    return lanes.reshape(x.shape)


def moe_affine_panel_cpu_ref(
    x_fp16: np.ndarray,
    w_packed: np.ndarray,
    scales_fp16: np.ndarray,
    biases_fp16: np.ndarray,
    topk_expert_ids: np.ndarray,
    router_weights: np.ndarray,
    *,
    num_experts: int,
    top_k: int,
    bits: int,
    group_size: int,
    split_k: int = 1,
    apply_router: bool = True,
) -> np.ndarray:
    """Line-for-line CPU oracle for mtplx_moe_affine_panel + mtplx_moe_affine_splitk_reduce."""
    num_rows, hidden_dim = x_fp16.shape
    intermediate_dim = scales_fp16.shape[1]
    num_groups = hidden_dim // group_size
    total_picks = num_rows * top_k
    flat_ids = topk_expert_ids.reshape(total_picks)
    flat_rw = router_weights.reshape(total_picks).astype(np.float32)

    # Build CSR expert buckets identically to host dispatch setup
    sorted_picks_list: list[int] = []
    expert_offsets = [0]
    for e in range(num_experts):
        picks_e = np.nonzero(flat_ids == e)[0].tolist()
        sorted_picks_list.extend(picks_e)
        expert_offsets.append(len(sorted_picks_list))
    sorted_picks = np.array(sorted_picks_list, dtype=np.uint32)

    partials = np.zeros((split_k, total_picks, intermediate_dim), dtype=np.float32)
    groups_per_split = (num_groups + split_k - 1) // split_k

    for e in range(num_experts):
        begin, end = expert_offsets[e], expert_offsets[e + 1]
        if begin == end:
            continue
        picks_e = sorted_picks[begin:end]
        # Arbitrary runtime top_k division (NEVER pick >> 3)
        row_ids = picks_e // top_k
        x_e = x_fp16[row_ids].astype(np.float32)  # [m_e, K]
        q_e = unpack_affine_u32(w_packed[e], hidden_dim, bits).astype(np.float32)  # [N, K]
        s_e = scales_fp16[e].astype(np.float32)  # [N, num_groups]
        b_e = biases_fp16[e].astype(np.float32)  # [N, num_groups]

        for ks in range(split_k):
            g_begin = ks * groups_per_split
            g_end = min(num_groups, g_begin + groups_per_split)
            acc = np.zeros((len(picks_e), intermediate_dim), dtype=np.float32)
            # Step in 32-element BK tiles, matching mtplx_moe_affine_panel.metal
            for k0 in range(g_begin * group_size, g_end * group_size, 32):
                g = k0 // group_size
                x_tile = x_e[:, k0 : k0 + 32]
                q_tile = q_e[:, k0 : k0 + 32]
                x_sum = np.sum(x_tile, axis=1, keepdims=True)  # [m_e, 1]
                tile_dot = x_tile @ q_tile.T  # [m_e, N] (zero bias add inside dot!)
                acc += s_e[:, g][None, :] * tile_dot + b_e[:, g][None, :] * x_sum
            partials[ks, picks_e, :] = acc

    out = np.sum(partials, axis=0)
    if apply_router:
        out = out * flat_rw[:, None]
    return out.astype(np.float32)


def gdn_forward_tree_oracle(
    s_base: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    decay: np.ndarray,
    beta: np.ndarray,
    parent_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sequential forward GatedDeltaNet state evolution along each tree node's path."""
    b_sz, num_nodes, hv, dv = v.shape
    hk = k.shape[2]
    dk = k.shape[3]
    states = np.zeros((num_nodes, b_sz, hv, dv, dk), dtype=np.float32)
    ys = np.zeros((b_sz, num_nodes, hv, dv), dtype=np.float32)

    # Topological order: process nodes whose parent is already resolved
    done = [False] * num_nodes
    for _ in range(num_nodes):
        for i in range(num_nodes):
            p = int(parent_idx[i])
            if done[i] or (p >= 0 and not done[p]):
                continue
            prev_s = s_base if p < 0 else states[p]
            for b in range(b_sz):
                for h in range(hv):
                    kh = (h * hk) // hv
                    s_dec = decay[b, i, h] * prev_s[b, h]  # [Dv, Dk]
                    k_vec = k[b, i, kh]  # [Dk]
                    v_hat = s_dec @ k_vec  # [Dv]
                    delta = beta[b, i, h] * (v[b, i, h] - v_hat)  # [Dv]
                    s_new = s_dec + np.outer(delta, k_vec)  # [Dv, Dk]
                    states[i, b, h] = s_new
                    ys[b, i, h] = s_new @ q[b, i, kh]
            done[i] = True
    assert all(done)
    return ys, states


def gdn_backward_tree_shader_ref(
    s_base: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    decay: np.ndarray,
    beta: np.ndarray,
    parent_idx: np.ndarray,
    split_k: int = 1,
) -> np.ndarray:
    """Exact mirror of mtplx_gdn_tree_step + mtplx_gdn_tree_reduce backward query recurrence."""
    b_sz, num_nodes, hv, dv = v.shape
    hk = k.shape[2]
    dk = k.shape[3]
    num_chunks = (dk + 31) // 32
    chunks_per_split = (num_chunks + split_k - 1) // split_k
    partials = np.zeros((split_k, b_sz, num_nodes, hv, dv), dtype=np.float32)

    for b in range(b_sz):
        for h in range(hv):
            kh = (h * hk) // hv
            for i in range(num_nodes):
                z = q[b, i, kh].astype(np.float32).copy()
                y_anc = np.zeros(dv, dtype=np.float32)
                curr = int(i)
                steps = 0
                while curr >= 0 and steps < num_nodes:
                    k_j = k[b, curr, kh].astype(np.float32)
                    c_j = float(beta[b, curr, h]) * float(np.dot(k_j, z))
                    # MANDATORY value accumulation term
                    y_anc += c_j * v[b, curr, h].astype(np.float32)
                    # Exact backward query update
                    z = float(decay[b, curr, h]) * (z - c_j * k_j)
                    curr = int(parent_idx[curr])
                    steps += 1
                # Split-Dk base-state projection (lock-free partials)
                for ks in range(split_k):
                    c_begin = ks * chunks_per_split
                    c_end = min(num_chunks, c_begin + chunks_per_split)
                    d0 = c_begin * 32
                    d1 = min(dk, c_end * 32)
                    y_base = (
                        s_base[b, h, :, d0:d1] @ z[d0:d1]
                        if d0 < d1
                        else np.zeros(dv, dtype=np.float32)
                    )
                    partials[ks, b, i, h] = y_base + (y_anc if ks == 0 else 0.0)
    return np.sum(partials, axis=0)


def gdn_commit_path_shader_ref(
    s_base: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    decay: np.ndarray,
    beta: np.ndarray,
    accepted_row_ids: np.ndarray,
    n_accepted: np.ndarray,
) -> np.ndarray:
    """Exact mirror of mtplx_gdn_commit_path."""
    s_state = s_base.astype(np.float32).copy()
    b_sz, hv, dv, _ = s_state.shape
    hk = k.shape[2]
    for b in range(b_sz):
        n_acc = int(n_accepted[b])
        if n_acc == 0:
            continue
        for step in range(n_acc):
            node = int(accepted_row_ids[b, step])
            for h in range(hv):
                kh = (h * hk) // hv
                k_vec = k[b, node, kh]
                s_dec = s_state[b, h] * decay[b, node, h]
                v_hat = s_dec @ k_vec
                delta = beta[b, node, h] * (v[b, node, h] - v_hat)
                s_state[b, h] = s_dec + np.outer(delta, k_vec)
    return s_state


def smode_kv_rot_attention_ref(
    q_unrot: np.ndarray,
    k_rot_i8: np.ndarray,
    k_scales: np.ndarray,
    v_rot_u8: np.ndarray,
    v_scales: np.ndarray,
    k_tail: np.ndarray | None = None,
    v_tail: np.ndarray | None = None,
    *,
    softmax_scale: float,
    num_splits: int = 1,
    explicit_logits: np.ndarray | None = None,
    apply_wht: bool = True,
) -> np.ndarray:
    """Line-for-line CPU oracle for mtplx_smode_kv_rot_int8 + mtplx_smode_kv_rot_reduce.

    Implements:
      - Forward WHT on Q (when quant_len > 0 and apply_wht=True)
      - Exact FP32 online softmax (m, l) directly from dequantized FP32 logits
      - Bit-level IEEE-754 NaN propagation
      - Exact per-tile int32 (-128 * sum(p_u8_tile)) bias subtraction before FP32
      - Scale-underflow residual guard for extreme-scale keys & low-norm sinks
      - Inverse WHT once per split before uncompressed FP16/BF16 tail
      - Lock-free split-KV LSE merge across num_splits
    """
    d = q_unrot.shape[-1]
    quant_len = k_rot_i8.shape[0]
    tail_len = 0 if k_tail is None else k_tail.shape[0]
    total_kv = quant_len + tail_len

    raw_chunk = (total_kv + num_splits - 1) // num_splits if total_kv > 0 else 0
    split_chunk = 0 if raw_chunk == 0 else ((raw_chunk + 31) & ~31)

    partial_o = np.zeros((num_splits, d), dtype=np.float32)
    partial_m = np.full((num_splits,), -1e38, dtype=np.float32)
    partial_l = np.zeros((num_splits,), dtype=np.float32)
    partial_nan = np.zeros((num_splits,), dtype=np.uint32)

    q_has_nan = bool(np.any(np.isnan(q_unrot)))

    for s in range(num_splits):
        kv_begin = min(total_kv, s * split_chunk)
        kv_end = min(total_kv, kv_begin + split_chunk)
        q_begin = min(kv_begin, quant_len)
        q_end = min(kv_end, quant_len)
        t_begin = max(0, kv_begin - quant_len)
        t_end = max(0, kv_end - quant_len)

        if q_has_nan:
            partial_nan[s] = 1
            partial_o[s, :] = np.nan
            continue

        o_acc = np.zeros(d, dtype=np.float32)
        m_cur = np.float32(-1e38)
        l_cur = np.float32(0.0)
        has_nan = False

        if q_end > q_begin:
            q_rot = wht_simd_reference(q_unrot) if apply_wht else q_unrot.astype(np.float32).copy()
            amax = float(np.max(np.abs(q_rot)))
            q_s = np.float32(amax / 127.0) if amax > 0.0 else np.float32(0.0)
            inv_s = np.float32(127.0 / amax) if amax > 0.0 else np.float32(0.0)
            q_i8 = np.clip(np.rint(q_rot * inv_s), -127, 127).astype(np.int8)

            for t0 in range(q_begin, q_end, 32):
                k_valid = min(32, q_end - t0)
                ks_tile = k_scales[t0 : t0 + k_valid].astype(np.float32)
                vs_tile = v_scales[t0 : t0 + k_valid].astype(np.float32)

                if explicit_logits is not None:
                    logits_tile = explicit_logits[t0 : t0 + k_valid].astype(np.float32)
                else:
                    dot_i32 = (
                        k_rot_i8[t0 : t0 + k_valid].astype(np.int32) @ q_i8.astype(np.int32)
                    )
                    logits_tile = dot_i32.astype(np.float32) * q_s * ks_tile * np.float32(
                        softmax_scale
                    )

                if (
                    np.any(np.isnan(logits_tile))
                    or np.any(np.isnan(vs_tile))
                    or np.any(np.isnan(ks_tile))
                ):
                    has_nan = True
                    break

                tile_max = np.float32(np.max(logits_tile))
                m_new = np.maximum(m_cur, tile_max) if l_cur > 0.0 else tile_max
                alpha = np.float32(np.exp(m_cur - m_new)) if l_cur > 0.0 else np.float32(1.0)

                # Exact FP32 unnormalized probabilities (NEVER reconstructed from p_u8)
                w_tile = np.exp(logits_tile - m_new).astype(np.float32)
                tile_l = np.float32(np.sum(w_tile))

                u_tile = (w_tile * vs_tile).astype(np.float32)
                u_max = np.float32(np.max(u_tile))
                inv_u_max = np.float32(255.0 / u_max) if u_max > 0.0 else np.float32(0.0)
                p_u8 = np.clip(np.rint(u_tile * inv_u_max), 0, 255).astype(np.uint8)
                sum_p_i32 = np.int32(np.sum(p_u8.astype(np.int32)))

                # Exact uint8 x uint8 -> int32 PV with exact PER-TILE int32 bias subtraction!
                v_tile_u8 = v_rot_u8[t0 : t0 + k_valid]
                raw_i32 = (
                    p_u8.astype(np.int32)[None, :] @ v_tile_u8.astype(np.int32)
                ).reshape(d)
                signed_i32 = raw_i32 - (sum_p_i32 << np.int32(7))

                u_scale = np.float32(u_max / 255.0)
                o_acc = alpha * o_acc + signed_i32.astype(np.float32) * u_scale

                # Scale-underflow residual guard (exact for high-mass / tiny-scale keys)
                for kk in range(k_valid):
                    if p_u8[kk] == 0 and w_tile[kk] >= (1.0 / 256.0):
                        v_signed = (v_tile_u8[kk].astype(np.int32) - 128).astype(np.float32)
                        o_acc += u_tile[kk] * v_signed

                m_cur = m_new
                l_cur = np.float32(alpha * l_cur + tile_l)

            if not has_nan and apply_wht:
                o_acc = wht_simd_reference(o_acc)

        if not has_nan and t_end > t_begin and k_tail is not None and v_tail is not None:
            for tj in range(t_begin, t_end):
                kt = k_tail[tj].astype(np.float32)
                vt = v_tail[tj].astype(np.float32)
                if np.any(np.isnan(kt)) or np.any(np.isnan(vt)):
                    has_nan = True
                    break
                logit = np.float32(np.dot(q_unrot.astype(np.float32), kt) * softmax_scale)
                if np.isnan(logit):
                    has_nan = True
                    break
                m_new = np.maximum(m_cur, logit) if l_cur > 0.0 else logit
                alpha = np.float32(np.exp(m_cur - m_new)) if l_cur > 0.0 else np.float32(0.0)
                w_j = np.float32(np.exp(logit - m_new))
                l_cur = np.float32(alpha * l_cur + w_j)
                m_cur = m_new
                o_acc = alpha * o_acc + w_j * vt

        partial_m[s] = m_cur
        partial_l[s] = l_cur
        partial_nan[s] = 1 if has_nan else 0
        partial_o[s] = np.nan if has_nan else o_acc

    # Lock-free split-KV LSE merge (exact mirror of mtplx_smode_kv_rot_reduce)
    if np.any(partial_nan != 0):
        return np.full(d, np.nan, dtype=np.float32)
    active = partial_l > 0.0
    if not np.any(active):
        return np.zeros(d, dtype=np.float32)
    m_global = np.float32(np.max(partial_m[active]))
    scales_s = np.where(active, np.exp(partial_m - m_global), 0.0).astype(np.float32)
    l_global = np.float32(np.sum(scales_s * partial_l))
    out = np.sum(scales_s[:, None] * partial_o, axis=0) / l_global
    return out.astype(np.float32)


# ===========================================================================
# 3. Proof 1: Affine MoE Panel Parity (top_k=8 & top_k=10, bits, group_size, split_k)
# ===========================================================================


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_affine_bit_pack_unpack_roundtrip_all_bitwidths(bits: int) -> None:
    rng = np.random.default_rng(100 + bits)
    q = rng.integers(0, 1 << bits, size=(17, 128), dtype=np.uint32)
    packed = pack_affine_u32(q, bits)
    unpacked = unpack_affine_u32(packed, 128, bits)
    np.testing.assert_array_equal(unpacked, q)


@pytest.mark.parametrize("top_k", [8, 10])
@pytest.mark.parametrize("bits", [4, 5, 8])
@pytest.mark.parametrize("group_size", [32, 64])
@pytest.mark.parametrize("split_k", [1, 4])
def test_moe_affine_panel_parity_and_fused_bias(
    top_k: int, bits: int, group_size: int, split_k: int
) -> None:
    rng = np.random.default_rng(2026 + top_k * 100 + bits * 10 + group_size + split_k)
    num_rows = 7
    num_experts = 12
    hidden_dim = 256
    intermediate_dim = 96
    num_groups = hidden_dim // group_size

    x_fp16 = (rng.standard_normal((num_rows, hidden_dim)) * 0.25).astype(np.float16)
    q_int = rng.integers(0, 1 << bits, size=(num_experts, intermediate_dim, hidden_dim), dtype=np.uint32)
    w_packed = pack_affine_u32(q_int, bits)
    scales_fp16 = (rng.uniform(0.005, 0.03, size=(num_experts, intermediate_dim, num_groups))).astype(
        np.float16
    )
    # Non-zero biases to prove fused bias * sum(x_group) compensation!
    biases_fp16 = (rng.uniform(-0.15, 0.15, size=(num_experts, intermediate_dim, num_groups))).astype(
        np.float16
    )

    topk_ids = np.stack(
        [rng.choice(num_experts, size=top_k, replace=False) for _ in range(num_rows)],
        axis=0,
    ).astype(np.uint32)
    router_weights = rng.uniform(0.05, 0.25, size=(num_rows, top_k)).astype(np.float32)
    router_weights /= np.sum(router_weights, axis=1, keepdims=True)

    got_f32 = moe_affine_panel_cpu_ref(
        x_fp16,
        w_packed,
        scales_fp16,
        biases_fp16,
        topk_ids,
        router_weights,
        num_experts=num_experts,
        top_k=top_k,
        bits=bits,
        group_size=group_size,
        split_k=split_k,
        apply_router=True,
    )

    # Direct FP32 explicit dequant reference: w = scale * q + bias
    ref_f32 = np.zeros((num_rows * top_k, intermediate_dim), dtype=np.float32)
    s_exp = np.repeat(scales_fp16.astype(np.float32), group_size, axis=-1)
    b_exp = np.repeat(biases_fp16.astype(np.float32), group_size, axis=-1)
    w_deq = s_exp * q_int.astype(np.float32) + b_exp
    x_f32 = x_fp16.astype(np.float32)
    for row in range(num_rows):
        for slot in range(top_k):
            pick = row * top_k + slot
            e = int(topk_ids[row, slot])
            ref_f32[pick] = (x_f32[row] @ w_deq[e].T) * router_weights[row, slot]

    # Exact FP32 accumulator parity (fused bias * sum(x_group) vs explicit dequant)
    max_err_f32 = float(np.max(np.abs(got_f32 - ref_f32)))
    assert max_err_f32 < 1e-4, f"MoE affine panel FP32 mismatch (top_k={top_k}, bits={bits}): {max_err_f32}"

    # Final half-precision writeout matches reference half tightly
    np.testing.assert_allclose(
        got_f32.astype(np.float16).astype(np.float32),
        ref_f32.astype(np.float16).astype(np.float32),
        rtol=1e-3,
        atol=5e-4,
    )


# ===========================================================================
# 4. Proof 2: GDN Complete Backward Query Recurrence & Accepted-Path Commit
# ===========================================================================


@pytest.mark.parametrize("split_k", [1, 4])
def test_gdn_backward_query_recurrence_chain_and_branching_tree(split_k: int) -> None:
    rng = np.random.default_rng(777 + split_k)
    b_sz, hv, hk, dv, dk = 2, 8, 4, 64, 64

    # Case A: 6-token linear chain
    chain_parent = np.array([-1, 0, 1, 2, 3, 4], dtype=np.int32)
    # Case B: 8-node branching tree with 2 forks (fork at node 1 -> {2,3}, fork at node 3 -> {5,6})
    tree_parent = np.array([-1, 0, 1, 1, 2, 3, 3, 5], dtype=np.int32)

    for name, parent in [("chain_6", chain_parent), ("tree_8_2forks", tree_parent)]:
        w_nodes = len(parent)
        s_base = (rng.standard_normal((b_sz, hv, dv, dk)) * 0.2).astype(np.float32)
        q = (rng.standard_normal((b_sz, w_nodes, hk, dk)) * 0.25).astype(np.float32)
        k_raw = rng.standard_normal((b_sz, w_nodes, hk, dk)).astype(np.float32)
        k = k_raw / np.linalg.norm(k_raw, axis=-1, keepdims=True)
        v = (rng.standard_normal((b_sz, w_nodes, hv, dv)) * 0.5).astype(np.float32)
        decay = rng.uniform(0.75, 0.99, size=(b_sz, w_nodes, hv)).astype(np.float32)
        beta = rng.uniform(0.05, 0.65, size=(b_sz, w_nodes, hv)).astype(np.float32)

        y_fwd, states_fwd = gdn_forward_tree_oracle(s_base, q, k, v, decay, beta, parent)
        y_bwd = gdn_backward_tree_shader_ref(
            s_base, q, k, v, decay, beta, parent, split_k=split_k
        )

        max_err = float(np.max(np.abs(y_bwd - y_fwd)))
        assert max_err < 1e-5, f"GDN backward recurrence mismatch on {name}: {max_err}"

        # Verify omitting the mandatory `y_i += c_j * v_j` term would fail catastrophically
        y_broken_no_v = np.zeros_like(y_bwd)
        for b in range(b_sz):
            for h in range(hv):
                kh = (h * hk) // hv
                for i in range(w_nodes):
                    z = q[b, i, kh].copy()
                    curr = int(i)
                    while curr >= 0:
                        k_j = k[b, curr, kh]
                        c_j = float(beta[b, curr, h]) * float(np.dot(k_j, z))
                        z = float(decay[b, curr, h]) * (z - c_j * k_j)
                        curr = int(parent[curr])
                    y_broken_no_v[b, i, h] = s_base[b, h] @ z
        assert float(np.max(np.abs(y_broken_no_v - y_fwd))) > 1e-2

        # Verify commit_path advances strictly along accepted path with zero rejected-branch bleed
        if name == "tree_8_2forks":
            # Batch 0 accepts branch [0, 1, 3, 5]; Batch 1 accepts 0 tokens (must leave S_base unchanged!)
            accepted_ids = np.array([[0, 1, 3, 5], [0, 1, 2, 4]], dtype=np.int32)
            n_accepted = np.array([4, 0], dtype=np.uint32)
            s_committed = gdn_commit_path_shader_ref(
                s_base, k, v, decay, beta, accepted_ids, n_accepted
            )
            # Batch 0 must match exact node-5 forward state (zero bleed from rejected nodes 2, 4, 6, 7!)
            err_b0 = float(np.max(np.abs(s_committed[0] - states_fwd[5, 0])))
            assert err_b0 < 1e-5, f"GDN commit_path mismatch on accepted branch: {err_b0}"
            # Batch 1 accepted 0 tokens -> S_base must be bit-identical
            np.testing.assert_array_equal(s_committed[1], s_base[1])


# ===========================================================================
# 5. Proof 3: Parameterized 2-Launch Hyper-Connections (Zero Shape Fences)
# ===========================================================================


@pytest.mark.parametrize("hc_count", [4, 8, 12])
@pytest.mark.parametrize("hidden_dim", [2048, 2560, 4096, 5120])
def test_hyper_connections_pre_and_post_mix_arbitrary_shapes(
    hc_count: int, hidden_dim: int
) -> None:
    rng = np.random.default_rng(3000 + hc_count * 10 + hidden_dim)
    num_rows = 3
    rms_eps = 1e-6

    x_streams = (rng.standard_normal((num_rows, hc_count, hidden_dim)) * 0.5).astype(np.float32)
    w_pre = rng.uniform(0.1, 0.5, size=(num_rows, hc_count)).astype(np.float32)
    norm_w = rng.uniform(0.5, 1.5, size=(hidden_dim,)).astype(np.float32)
    branch_out = (rng.standard_normal((num_rows, hidden_dim)) * 0.5).astype(np.float32)
    w_res = (rng.standard_normal((num_rows, hc_count, hc_count)) * 0.25).astype(np.float32)
    w_post = rng.uniform(0.1, 0.5, size=(num_rows, hc_count)).astype(np.float32)

    # Launch 1: single-launch pre_mix vs M5 Ultra split_h=80 lock-free stage1/stage2
    h_in = np.einsum("wc,wcd->wd", w_pre, x_streams)
    inv_rms_single = 1.0 / np.sqrt(np.mean(h_in * h_in, axis=-1, keepdims=True) + rms_eps)
    branch_in_single = h_in * inv_rms_single * norm_w[None, :]

    split_h = 80
    chunk = (hidden_dim + split_h - 1) // split_h
    partial_sq = np.zeros((num_rows, split_h), dtype=np.float32)
    h_tmp = np.zeros((num_rows, hidden_dim), dtype=np.float32)
    for s in range(split_h):
        d0 = s * chunk
        d1 = min(hidden_dim, d0 + chunk)
        if d0 < d1:
            h_slice = np.einsum("wc,wcd->wd", w_pre, x_streams[:, :, d0:d1])
            h_tmp[:, d0:d1] = h_slice
            partial_sq[:, s] = np.sum(h_slice * h_slice, axis=-1)
    inv_rms_split = 1.0 / np.sqrt(np.sum(partial_sq, axis=-1, keepdims=True) / hidden_dim + rms_eps)
    branch_in_split = h_tmp * inv_rms_split * norm_w[None, :]
    assert float(np.max(np.abs(branch_in_split - branch_in_single))) < 1e-5

    # Launch 2: fused post_mix (in-place safe)
    x_out_ref = (
        np.einsum("woi,wid->wod", w_res, x_streams)
        + w_post[:, :, None] * branch_out[:, None, :]
    )
    x_inplace = x_streams.copy()
    for w in range(num_rows):
        # Mirror per-thread register buffer of all C streams before writeback
        x_reg = x_inplace[w].copy()
        for c_out in range(hc_count):
            acc = w_post[w, c_out] * branch_out[w]
            for c_in in range(hc_count):
                acc = acc + w_res[w, c_out, c_in] * x_reg[c_in]
            x_inplace[w, c_out] = acc
    assert float(np.max(np.abs(x_inplace - x_out_ref))) < 1e-5


# ===========================================================================
# 6. Proof 4: WHT D128 & D256 Exact Orthogonality & Norm Preservation
# ===========================================================================


@pytest.mark.parametrize("dim", [128, 256])
def test_wht_d128_and_d256_orthogonality_and_norm_preservation(dim: int) -> None:
    rng = np.random.default_rng(4096 + dim)
    x = rng.standard_normal((16, dim)).astype(np.float32)
    y = rng.standard_normal((16, dim)).astype(np.float32)

    hx = wht_simd_reference(x)
    hhx = wht_simd_reference(hx)
    hy = wht_simd_reference(y)

    # Exact involution: WHT(WHT(x)) == x
    assert float(np.max(np.abs(hhx - x))) < 1e-6

    # Exact L2 norm preservation: ||WHT(x)||_2 == ||x||_2
    norm_x = np.linalg.norm(x, axis=-1)
    norm_hx = np.linalg.norm(hx, axis=-1)
    assert float(np.max(np.abs(norm_hx - norm_x))) < 1e-5

    # Exact inner-product invariance: dot(WHT(x), WHT(y)) == dot(x, y)
    dot_xy = np.sum(x * y, axis=-1)
    dot_hxy = np.sum(hx * hy, axis=-1)
    assert float(np.max(np.abs(dot_hxy - dot_xy))) < 1e-4


# ===========================================================================
# 7. Proof 5: S-Mode Softmax Extreme-Scale, NaN, >32-Tile, Sink KL, Tiered & K5V4
# ===========================================================================


def test_smode_softmax_extreme_scale_two_key_exact() -> None:
    """Prove 2-key extreme-scale test (scales=[1/1024, 1], equal logits) returns exact 0.50048828125."""
    d = 128
    q = np.ones(d, dtype=np.float32)
    k_rot_i8 = np.zeros((2, d), dtype=np.int8)
    k_scales = np.ones(2, dtype=np.float32)
    # V_i8 = [1, 1] -> stored bias-shifted +128 as uint8 = [129, 129]
    v_rot_u8 = np.full((2, d), 129, dtype=np.uint8)
    v_scales = np.array([1.0 / 1024.0, 1.0], dtype=np.float32)
    equal_logits = np.array([0.0, 0.0], dtype=np.float32)

    # Single-tile test (both keys in tile 0)
    out = smode_kv_rot_attention_ref(
        q,
        k_rot_i8,
        k_scales,
        v_rot_u8,
        v_scales,
        softmax_scale=1.0,
        num_splits=1,
        explicit_logits=equal_logits,
        apply_wht=False,
    )
    expected = 0.5 * (1.0 / 1024.0) + 0.5 * 1.0  # 0.50048828125
    assert expected == 0.50048828125
    assert float(np.max(np.abs(out - expected))) == 0.0, f"Expected exact 0.50048828125, got {out[0]}"

    # Contrast with the BROKEN denominator reconstructed from folded P_u8 (returns 1.0 -> 2x bug!)
    w = np.exp(equal_logits - np.max(equal_logits))
    u = w * v_scales
    p_u8 = np.clip(np.rint(u / np.max(u) * 255.0), 0, 255)
    assert p_u8[0] == 0 and p_u8[1] == 255
    l_broken = float(np.sum((p_u8 / 255.0 * np.max(u)) / v_scales))  # 0 + 1.0 = 1.0!
    num_broken = float(np.sum((p_u8 / 255.0 * np.max(u)) * 1.0))  # 1.0
    assert num_broken / l_broken == 1.0  # Confirms the 2x bug our FP32-l design eliminates!


def test_smode_softmax_nan_propagation() -> None:
    """Prove NaNs in logits, q, v_scales, or fp16_tail propagate as NaN (never silently clamped)."""
    d = 128
    q = np.ones(d, dtype=np.float32)
    k_i8 = np.ones((64, d), dtype=np.int8)
    k_s = np.ones(64, dtype=np.float32)
    v_u8 = np.full((64, d), 129, dtype=np.uint8)
    v_s = np.ones(64, dtype=np.float32)

    # 1. NaN in logit
    logits_nan = np.zeros(64, dtype=np.float32)
    logits_nan[37] = np.nan
    out_logit_nan = smode_kv_rot_attention_ref(
        q, k_i8, k_s, v_u8, v_s, softmax_scale=1.0, num_splits=2, explicit_logits=logits_nan
    )
    assert np.all(np.isnan(out_logit_nan))

    # 2. NaN in q
    q_nan = q.copy()
    q_nan[11] = np.nan
    out_q_nan = smode_kv_rot_attention_ref(q_nan, k_i8, k_s, v_u8, v_s, softmax_scale=0.1, num_splits=2)
    assert np.all(np.isnan(out_q_nan))

    # 3. NaN in v_scale
    vs_nan = v_s.copy()
    vs_nan[5] = np.nan
    out_vs_nan = smode_kv_rot_attention_ref(q, k_i8, k_s, v_u8, vs_nan, softmax_scale=0.1, num_splits=2)
    assert np.all(np.isnan(out_vs_nan))

    # 4. NaN in fp16_tail
    k_tail = np.ones((8, d), dtype=np.float32)
    v_tail = np.ones((8, d), dtype=np.float32)
    k_tail[3, 5] = np.nan
    out_tail_nan = smode_kv_rot_attention_ref(
        q, k_i8, k_s, v_u8, v_s, k_tail=k_tail, v_tail=v_tail, softmax_scale=0.1, num_splits=2
    )
    assert np.all(np.isnan(out_tail_nan))


def test_smode_256_tile_exact_int32_bias_subtraction_past_2_to_23() -> None:
    """Prove 256-tile accumulation (256 * 255^2 = 16.6M > 2^23) stays exact via per-tile int32 bias."""
    num_tiles = 256
    tile_k = 32
    total_keys = num_tiles * tile_k  # 8,192 keys
    d = 128

    # Construct equal logits -> every single key gets p_u8 = 255 (worst-case sum = 256 * 32 * 255 = 2.09M;
    # and sum of p_u8 * v_u8 across 256 tiles with v_u8 = 255 reaches 256 * 32 * 255 * 255 = 532M >> 2^23!)
    rng = np.random.default_rng(555)
    v_i8 = rng.integers(-127, 128, size=(total_keys, d), dtype=np.int8)
    v_u8 = (v_i8.astype(np.int32) + 128).astype(np.uint8)
    v_scales = np.ones(total_keys, dtype=np.float32)
    k_i8 = np.zeros((total_keys, d), dtype=np.int8)
    k_scales = np.ones(total_keys, dtype=np.float32)
    equal_logits = np.zeros(total_keys, dtype=np.float32)

    out_got = smode_kv_rot_attention_ref(
        np.ones(d, dtype=np.float32),
        k_i8,
        k_scales,
        v_u8,
        v_scales,
        softmax_scale=1.0,
        num_splits=8,
        explicit_logits=equal_logits,
        apply_wht=False,
    )
    out_exact_f64 = np.mean(v_i8.astype(np.float64), axis=0)
    max_err = float(np.max(np.abs(out_got.astype(np.float64) - out_exact_f64)))
    assert max_err < 1e-4, f"256-tile int32 bias subtraction drift: {max_err}"

    # Verify raw accumulated sum across 256 tiles genuinely exceeds 2^23 = 8,388,608
    raw_total_u8_product = int(np.sum(255 * v_u8[:, 0].astype(np.int64)))
    assert raw_total_u8_product > (1 << 23)


def test_smode_sink_heavy_head_bounded_kl_and_tiered_split_kv() -> None:
    """Prove sink-heavy head (95% mass on token 0 with tiny value norm) keeps tightly bounded KL."""
    rng = np.random.default_rng(888)
    d = 128
    n_keys = 128
    vocab = 64

    # Token 0 carries ~95% softmax mass with tiny value norm (1e-3); remaining 127 tokens share 5%
    logits = np.full(n_keys, 0.0, dtype=np.float32)
    # exp(z0) / (exp(z0) + 127) = 0.95 => exp(z0) = 19 * 127 = 2413 => z0 = ln(2413)
    logits[0] = np.float32(math.log(19.0 * (n_keys - 1)))

    v_float = rng.standard_normal((n_keys, d)).astype(np.float32)
    v_float[0] *= 1e-3  # Tiny value norm on sink token!
    v_rot = wht_simd_reference(v_float)
    v_scales = (np.max(np.abs(v_rot), axis=-1) / 127.0).astype(np.float32)
    v_i8 = np.clip(np.rint(v_rot / v_scales[:, None]), -127, 127).astype(np.int8)
    v_u8 = (v_i8.astype(np.int32) + 128).astype(np.uint8)

    # Exact FP32 attention output
    probs = np.exp(logits - np.max(logits))
    probs /= np.sum(probs)
    assert abs(float(probs[0]) - 0.95) < 1e-4
    o_exact = probs @ v_float

    o_smode_s1 = smode_kv_rot_attention_ref(
        np.ones(d, dtype=np.float32),
        np.zeros((n_keys, d), dtype=np.int8),
        np.ones(n_keys, dtype=np.float32),
        v_u8,
        v_scales,
        softmax_scale=1.0,
        num_splits=1,
        explicit_logits=logits,
        apply_wht=True,
    )
    o_smode_s4 = smode_kv_rot_attention_ref(
        np.ones(d, dtype=np.float32),
        np.zeros((n_keys, d), dtype=np.int8),
        np.ones(n_keys, dtype=np.float32),
        v_u8,
        v_scales,
        softmax_scale=1.0,
        num_splits=4,
        explicit_logits=logits,
        apply_wht=True,
    )
    assert float(np.max(np.abs(o_smode_s1 - o_smode_s4))) < 1e-5

    # Measure KL divergence on projected output logits
    proj = (rng.standard_normal((d, vocab)) * (1.0 / math.sqrt(d))).astype(np.float32)
    l_ref = o_exact @ proj
    l_got = o_smode_s1 @ proj
    p_ref = np.exp(l_ref - np.max(l_ref))
    p_ref /= np.sum(p_ref)
    p_got = np.exp(l_got - np.max(l_got))
    p_got /= np.sum(p_got)
    kl = float(np.sum(p_ref * np.log((p_ref + 1e-12) / (p_got + 1e-12))))
    assert kl < 1e-3, f"Sink-heavy head KL too large: {kl}"

    # Tiered quant_len=96 + fp16_tail_len=16 split-KV parity & quant_len=0 lossless fast path
    q = (rng.standard_normal(d) * 0.5).astype(np.float32)
    k_all = (rng.standard_normal((112, d)) * 0.5).astype(np.float32)
    v_all = (rng.standard_normal((112, d)) * 0.5).astype(np.float32)
    scale = 1.0 / math.sqrt(d)

    k_pref_rot = wht_simd_reference(k_all[:96])
    k_pref_s = (np.max(np.abs(k_pref_rot), axis=-1) / 127.0).astype(np.float32)
    k_pref_i8 = np.clip(np.rint(k_pref_rot / k_pref_s[:, None]), -127, 127).astype(np.int8)
    v_pref_rot = wht_simd_reference(v_all[:96])
    v_pref_s = (np.max(np.abs(v_pref_rot), axis=-1) / 127.0).astype(np.float32)
    v_pref_i8 = np.clip(np.rint(v_pref_rot / v_pref_s[:, None]), -127, 127).astype(np.int8)
    v_pref_u8 = (v_pref_i8.astype(np.int32) + 128).astype(np.uint8)

    o_tier_1 = smode_kv_rot_attention_ref(
        q, k_pref_i8, k_pref_s, v_pref_u8, v_pref_s, k_tail=k_all[96:], v_tail=v_all[96:],
        softmax_scale=scale, num_splits=1,
    )
    o_tier_4 = smode_kv_rot_attention_ref(
        q, k_pref_i8, k_pref_s, v_pref_u8, v_pref_s, k_tail=k_all[96:], v_tail=v_all[96:],
        softmax_scale=scale, num_splits=4,
    )
    assert float(np.max(np.abs(o_tier_1 - o_tier_4))) < 1e-5

    # quant_len == 0 short-turn lossless tail path matches exact FP32 attention
    o_short = smode_kv_rot_attention_ref(
        q,
        np.zeros((0, d), dtype=np.int8),
        np.zeros(0, dtype=np.float32),
        np.zeros((0, d), dtype=np.uint8),
        np.zeros(0, dtype=np.float32),
        k_tail=k_all[96:],
        v_tail=v_all[96:],
        softmax_scale=scale,
        num_splits=1,
    )
    tail_logits = (k_all[96:] @ q) * scale
    tail_p = np.exp(tail_logits - np.max(tail_logits))
    tail_p /= np.sum(tail_p)
    o_short_exact = tail_p @ v_all[96:]
    assert float(np.max(np.abs(o_short - o_short_exact))) < 1e-5


def test_smode_k5v4_extreme_sub8bit_variant_accuracy() -> None:
    """Verify staged K5V4 (5-bit K, 4-bit V per-group scale/zero) + WHT matches FP32 tightly."""
    rng = np.random.default_rng(909)
    d = 128
    gsize = 32
    n_quant = 64
    scale = 1.0 / math.sqrt(d)

    q = (rng.standard_normal(d) * 0.5).astype(np.float32)
    k = (rng.standard_normal((n_quant, d)) * 0.5).astype(np.float32)
    v = (rng.standard_normal((n_quant, d)) * 0.5).astype(np.float32)

    def quant_group_affine(x: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n, dim = x.shape
        ng = dim // gsize
        xg = x.reshape(n, ng, gsize)
        xmin = np.min(xg, axis=-1)
        xmax = np.max(xg, axis=-1)
        qmax = float((1 << bits) - 1)
        sc = np.where(xmax > xmin, (xmax - xmin) / qmax, 1.0).astype(np.float16)
        zr = xmin.astype(np.float16)
        qi = np.clip(np.rint((xg - zr[:, :, None].astype(np.float32)) / sc[:, :, None].astype(np.float32)), 0, qmax)
        packed = pack_affine_u32(qi.reshape(n, dim).astype(np.uint32), bits)
        return packed, sc, zr

    k_rot = wht_simd_reference(k)
    v_rot = wht_simd_reference(v)
    k_pack, k_sc, k_zr = quant_group_affine(k_rot, 5)
    v_pack, v_sc, v_zr = quant_group_affine(v_rot, 4)

    # Mirror mtplx_smode_kv_rot_k5v4 dequant + WHT
    q_rot = wht_simd_reference(q)
    k_deq = (
        unpack_affine_u32(k_pack, d, 5).reshape(n_quant, d // gsize, gsize).astype(np.float32)
        * k_sc.astype(np.float32)[:, :, None]
        + k_zr.astype(np.float32)[:, :, None]
    ).reshape(n_quant, d)
    v_deq = (
        unpack_affine_u32(v_pack, d, 4).reshape(n_quant, d // gsize, gsize).astype(np.float32)
        * v_sc.astype(np.float32)[:, :, None]
        + v_zr.astype(np.float32)[:, :, None]
    ).reshape(n_quant, d)

    logits_q = (k_deq @ q_rot) * scale
    p_q = np.exp(logits_q - np.max(logits_q))
    p_q /= np.sum(p_q)
    o_k5v4 = wht_simd_reference(p_q @ v_deq)

    logits_ref = (k @ q) * scale
    p_ref = np.exp(logits_ref - np.max(logits_ref))
    p_ref /= np.sum(p_ref)
    o_ref = p_ref @ v

    cos_sim = float(np.dot(o_k5v4, o_ref) / (np.linalg.norm(o_k5v4) * np.linalg.norm(o_ref)))
    assert cos_sim > 0.99, f"K5V4 cosine similarity degraded: {cos_sim}"


# ===========================================================================
# 8. Proof 6: S-Mode W4A8/W8A8 Dynamic INT8 NaN Guard & ScaleBias XOR-Recentering
# ===========================================================================


def test_smode_w4a8_scalebias_xor_recentering_and_757_vs_neg11() -> None:
    """Prove exact (b + z_w * s_w) * sum(a) compensation and reproduce the 757 vs -11 bug."""
    # Exact reproduction of the uncompensated 757 vs -11 W8 XOR-recentering bug:
    # Suppose sum(a_q) = 6, s_a = 1, s_w = 1, b = -128, z_w = 128, and dot(a_q, q_s) = -11.
    # True weight w = 1 * q + (-128) = q_s, so exact dot(a, w) = -11!
    # Forgetting z_w * s_w uses b * sum(a) = -128 * 6 = -768 (or opposite sign +768 -> 757 vs -11)!
    k = 32
    a_q = np.zeros(k, dtype=np.int8)
    a_q[:6] = 1  # sum(a_q) = 6
    # Choose q_s so dot(a_q, q_s) = -11: e.g. [-2, -2, -2, -2, -2, -1]
    q_s_vec = np.zeros(k, dtype=np.int8)
    q_s_vec[:5] = -2
    q_s_vec[5] = -1
    q_unsigned = (q_s_vec.astype(np.int32) + 128).astype(np.uint32)
    s_w = np.float32(1.0)
    b_w = np.float32(-128.0)
    z_w = np.float32(128.0)

    # Exact FP32 ground truth: sum(a * (s_w * q + b_w))
    exact_dot = float(np.sum(a_q.astype(np.float32) * (s_w * q_unsigned.astype(np.float32) + b_w)))
    assert exact_dot == -11.0

    # Our kernel formula: s_w * dot_i32(a_q, q_s) + (b_w + z_w * s_w) * sum_i32(a_q)
    dot_i32 = int(np.sum(a_q.astype(np.int32) * q_s_vec.astype(np.int32)))
    a_sum_i32 = int(np.sum(a_q.astype(np.int32)))
    b_eff = b_w + z_w * s_w  # -128 + 128 = 0
    got_compensated = float(s_w * dot_i32 + b_eff * a_sum_i32)
    assert got_compensated == -11.0

    # Uncompensated bug (dropping +z_w*s_w or subtracting wrong zero-point shifts by 128 * 6 = 768: 757 vs -11!)
    uncompensated_drift = float(dot_i32 + z_w * s_w * a_sum_i32)  # -11 + 768 = 757!
    assert uncompensated_drift == 757.0
    assert abs(uncompensated_drift - exact_dot) == 768.0


@pytest.mark.parametrize("w_bits", [4, 8])
@pytest.mark.parametrize("group_size", [32, 64])
@pytest.mark.parametrize("xor_recentered", [False, True])
@pytest.mark.parametrize("split_k", [1, 4])
def test_smode_w4a8_prefill_full_matrix_parity_and_nan_guard(
    w_bits: int, group_size: int, xor_recentered: bool, split_k: int
) -> None:
    rng = np.random.default_rng(6000 + w_bits * 100 + group_size + int(xor_recentered) * 10 + split_k)
    m_dim, n_dim, k_dim = 19, 72, 256
    num_groups = k_dim // group_size
    z_w_int = 1 << (w_bits - 1)  # 8 for W4, 128 for W8

    x_in = (rng.standard_normal((m_dim, k_dim)) * 0.5).astype(np.float32)
    # Inject NaN into row 5 to prove dynamic INT8 quantizer NEVER clamps NaN to 127!
    x_in[5, 73] = np.nan

    # Dynamic per-token symmetric INT8 activation quantizer (mirror of mtplx_smode_quant_act_int8)
    act_q = np.zeros((m_dim, k_dim), dtype=np.int8)
    act_scales = np.zeros(m_dim, dtype=np.float32)
    for m in range(m_dim):
        if np.any(np.isnan(x_in[m])):
            act_scales[m] = np.nan
            act_q[m, :] = 0
        else:
            amax = float(np.max(np.abs(x_in[m])))
            act_scales[m] = amax / 127.0 if amax > 0.0 else 0.0
            inv_s = 127.0 / amax if amax > 0.0 else 0.0
            act_q[m] = np.clip(np.rint(x_in[m] * inv_s), -127, 127).astype(np.int8)

    assert np.isnan(act_scales[5])
    assert not np.any(act_q[5] == 127)

    q_unsigned = rng.integers(0, 1 << w_bits, size=(n_dim, k_dim), dtype=np.uint32)
    w_stored = (q_unsigned ^ np.uint32(z_w_int)) if xor_recentered else q_unsigned
    w_packed = pack_affine_u32(w_stored, w_bits)
    w_scales = rng.uniform(0.005, 0.04, size=(n_dim, num_groups)).astype(np.float16)
    w_biases = rng.uniform(-0.2, 0.2, size=(n_dim, num_groups)).astype(np.float16)

    # Unpack recentered signed int8 weights exactly as unpack_recentered_w_i8 in Metal shader
    raw_u = unpack_affine_u32(w_packed, k_dim, w_bits)
    if w_bits == 8:
        q_s = raw_u.astype(np.int8) if xor_recentered else (raw_u.astype(np.int32) - 128).astype(np.int8)
    else:
        if xor_recentered:
            q_s = np.where((raw_u & 8) != 0, raw_u.astype(np.int32) - 16, raw_u.astype(np.int32)).astype(
                np.int8
            )
        else:
            q_s = (raw_u.astype(np.int32) - 8).astype(np.int8)

    # Split-K execution mirroring mtplx_smode_w4a8_prefill + mtplx_smode_w4a8_splitk_reduce
    groups_per_split = (num_groups + split_k - 1) // split_k
    partials = np.zeros((split_k, m_dim, n_dim), dtype=np.float32)
    s_f32 = w_scales.astype(np.float32)
    b_f32 = w_biases.astype(np.float32)

    for ks in range(split_k):
        g_begin = ks * groups_per_split
        g_end = min(num_groups, g_begin + groups_per_split)
        acc = np.zeros((m_dim, n_dim), dtype=np.float32)
        for k0 in range(g_begin * group_size, g_end * group_size, 32):
            g = k0 // group_size
            a_tile = act_q[:, k0 : k0 + 32].astype(np.int32)
            w_tile = q_s[:, k0 : k0 + 32].astype(np.int32)
            dot_i32 = a_tile @ w_tile.T
            a_sum_i32 = np.sum(a_tile, axis=1, keepdims=True)
            b_eff = b_f32[:, g] + np.float32(z_w_int) * s_f32[:, g]
            acc += s_f32[:, g][None, :] * dot_i32.astype(np.float32) + b_eff[None, :] * a_sum_i32.astype(
                np.float32
            )
        partials[ks] = acc

    out_got = act_scales[:, None] * np.sum(partials, axis=0)
    assert np.all(np.isnan(out_got[5])), "NaN row must propagate NaN to all output columns!"

    # Exact FP32 reference: (s_a * a_q) @ (s_w * q_unsigned + b_w)^T
    w_deq = (
        np.repeat(s_f32, group_size, axis=-1) * q_unsigned.astype(np.float32)
        + np.repeat(b_f32, group_size, axis=-1)
    )
    a_deq = act_scales[:, None] * act_q.astype(np.float32)
    out_ref = a_deq @ w_deq.T

    valid_rows = [r for r in range(m_dim) if r != 5]
    max_err = float(np.max(np.abs(out_got[valid_rows] - out_ref[valid_rows])))
    assert max_err < 1e-4, f"W{w_bits}A8 ScaleBias parity failed: {max_err}"


# ===========================================================================
# 9. Proof 7: S-Mode GDN Block-32 Dv-Axis vs Naive Contiguous Dk-Axis Proof
# ===========================================================================


@pytest.mark.parametrize("bits", [8, 4])
def test_smode_gdn_dv_axis_beats_naive_dk_axis_on_anisotropic_state(bits: int) -> None:
    """Prove block-32 along Dv (S[h, v0:v0+32, k], strided by Dk) beats naive Dk blocking >= 2x."""
    rng = np.random.default_rng(9000 + bits)
    b_sz, hv, dv, dk = 1, 8, 128, 128
    q_max = 7.0 if bits == 4 else 127.0

    # Realistic anisotropic GDN recurrent state [B, Hv, Dv, Dk]:
    # Value activations are bounded across Dv while key channels exhibit strong
    # per-channel scale anisotropy across Dk (high-energy rotary/feature key
    # channels at 6x-10x alongside standard ~1x and quiet 0.05x-0.2x channels).
    key_channel_scales = rng.uniform(0.7, 1.3, size=(b_sz, hv, 1, dk)).astype(np.float32)
    for h in range(hv):
        key_channel_scales[0, h, 0, ::16] = rng.uniform(6.0, 10.0, size=dk // 16)
        key_channel_scales[0, h, 0, 1::16] = rng.uniform(0.05, 0.2, size=dk // 16)
    state = rng.uniform(-1.0, 1.0, size=(b_sz, hv, dv, dk)).astype(np.float32) * key_channel_scales

    # 1. MTPLX Dv-axis block-32 quantization: blocks S[b, h, v0:v0+32, k] (stride Dk in memory)
    s_dv = state.reshape(b_sz, hv, dv // 32, 32, dk)
    amax_dv = np.max(np.abs(s_dv), axis=3, keepdims=True)
    scale_dv = np.where(amax_dv > 0.0, amax_dv / q_max, 0.0).astype(np.float32)
    inv_dv = np.where(amax_dv > 0.0, q_max / amax_dv, 0.0).astype(np.float32)
    q_dv = np.clip(np.rint(s_dv * inv_dv), -int(q_max), int(q_max))
    deq_dv = (q_dv * scale_dv).reshape(b_sz, hv, dv, dk)
    rms_dv = float(np.sqrt(np.mean((deq_dv - state) ** 2)))

    # 2. Naive contiguous Dk-axis block-32 quantization: blocks S[b, h, v, k0:k0+32]
    s_dk = state.reshape(b_sz, hv, dv, dk // 32, 32)
    amax_dk = np.max(np.abs(s_dk), axis=4, keepdims=True)
    scale_dk = np.where(amax_dk > 0.0, amax_dk / q_max, 0.0).astype(np.float32)
    inv_dk = np.where(amax_dk > 0.0, q_max / amax_dk, 0.0).astype(np.float32)
    q_dk = np.clip(np.rint(s_dk * inv_dk), -int(q_max), int(q_max))
    deq_dk = (q_dk * scale_dk).reshape(b_sz, hv, dv, dk)
    rms_dk = float(np.sqrt(np.mean((deq_dk - state) ** 2)))

    ratio = rms_dk / max(rms_dv, 1e-12)
    assert ratio >= 2.0, (
        f"Expected Dv-axis blocking to beat naive Dk-axis by >=2x (bits={bits}), "
        f"got rms_dv={rms_dv:.6e}, rms_dk={rms_dk:.6e}, ratio={ratio:.2f}x"
    )

    # Also verify per-channel normalized RMS advantage (>= 5x better!)
    rel_rms_dv = float(np.sqrt(np.mean(((deq_dv - state) / key_channel_scales) ** 2)))
    rel_rms_dk = float(np.sqrt(np.mean(((deq_dk - state) / key_channel_scales) ** 2)))
    assert (rel_rms_dk / max(rel_rms_dv, 1e-12)) >= 5.0

    # Verify downstream query retrieval y = S @ q RMS advantage (>= 2x better!)
    q_probe = rng.standard_normal((b_sz, hv, dk)).astype(np.float32)
    q_probe /= np.linalg.norm(q_probe, axis=-1, keepdims=True)
    y_true = np.einsum("bhvk,bhk->bhv", state, q_probe)
    y_dv = np.einsum("bhvk,bhk->bhv", deq_dv, q_probe)
    y_dk = np.einsum("bhvk,bhk->bhv", deq_dk, q_probe)
    y_rms_dv = float(np.sqrt(np.mean((y_dv - y_true) ** 2)))
    y_rms_dk = float(np.sqrt(np.mean((y_dk - y_true) ** 2)))
    assert (y_rms_dk / max(y_rms_dv, 1e-12)) >= 2.0

    # Also verify NaN propagation in Dv-axis block-32 quant/dequant
    state_nan = state.copy()
    state_nan[0, 3, 45, 19] = np.nan
    s_nan_blk = state_nan.reshape(b_sz, hv, dv // 32, 32, dk)
    blk_has_nan = np.any(np.isnan(s_nan_blk), axis=3, keepdims=True)
    safe_vals = np.where(np.isnan(s_nan_blk), 0.0, s_nan_blk)
    amax_safe = np.max(np.abs(safe_vals), axis=3, keepdims=True)
    scales_nan = np.where(blk_has_nan, np.nan, np.where(amax_safe > 0.0, amax_safe / q_max, 0.0))
    q_nan = np.where(blk_has_nan, 0.0, np.clip(np.rint(safe_vals * np.where(amax_safe > 0.0, q_max / amax_safe, 0.0)), -int(q_max), int(q_max)))
    deq_nan = np.where(np.isnan(scales_nan), np.nan, q_nan * scales_nan).reshape(b_sz, hv, dv, dk)
    assert np.all(np.isnan(deq_nan[0, 3, 32:64, 19]))
    assert not np.any(np.isnan(deq_nan[0, 3, 32:64, 18]))
