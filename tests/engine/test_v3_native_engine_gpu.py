"""Live Apple Silicon Metal GPU verification for MTPLX v3 Native Round Engine (W2-1).

Exercises real Metal hardware on Apple Silicon (no mocks, no multi-GB checkpoints):
1. NATIVE_API=2 / 0.7.0 backward-compatibility + C1-C6 binary ABI struct size parity.
2. Direct MTLDevice compilation of native/kernels/v3/*.metal (Metal 4.0 M5 NAX & Metal 3.1 SIMD)
   plus MTLFunctionConstantValues specialization and serving-mode compile counter (== 0).
3. Direct GPU execution & numerical parity of:
   - mtplx_hc_decode_fused.metal (pre-mix single-launch, M5 Ultra lock-free split_h, post-mix)
   - mtplx_gdn_tree_step.metal (branching tree verify, split_k reduce, exact path commit)
   - mtplx_moe_affine_panel.metal (4-bit affine decode GEMV + split_k lock-free reduce)
4. Cross-queue stale-completion guard & GPU MTLSharedEvent handoff (B4 fix).
5. Ordered 2-CB CPU/GPU overlap + zero-Python C++ per-row grammar logit mask +
   explicit tree/chain path_row_indices[32] paged KV & GDN commit (B5 fix) + cancel between CBs.
6. A -> B -> A model reload zero-leak check across queues, PSOs, libraries, and wired pins (H15).
7. M1-M5 & M5 Ultra dual-die runtime grid scaling + clearly labeled PROVISIONAL timing readout.
8. Worker-thread OBJC_DEBUG_MISSING_POOLS=YES zero-autorelease-leak verification.
"""

from __future__ import annotations

import ctypes
import gc
import math
import os
import struct
import subprocess
import sys
import threading
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mtplx.engine import contracts, runtime

REPO_ROOT = Path(__file__).resolve().parents[2]
V3_KERNEL_DIR = REPO_ROOT / "native" / "kernels" / "v3"

pytestmark = pytest.mark.skipif(
    not runtime.available(),
    reason=f"native engine unavailable: {runtime.unavailable()}",
)


def _mod():
    return runtime.native_module()


def _pack_affine_u4(q_u8: np.ndarray) -> np.ndarray:
    """Pack unsigned 4-bit integers [..., K] LSB-first into uint32 [..., K // 8]."""
    assert q_u8.shape[-1] % 8 == 0
    reshaped = q_u8.reshape(*q_u8.shape[:-1], -1, 8).astype(np.uint32)
    packed = np.zeros(reshaped.shape[:-1], dtype=np.uint32)
    for lane in range(8):
        packed |= (reshaped[..., lane] & 0xF) << (lane * 4)
    return packed


def _gdn_tree_reference_np(
    s_base: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    decay: np.ndarray,
    beta: np.ndarray,
    parent: np.ndarray,
    apply_q_scale: bool = True,
) -> np.ndarray:
    """Exact scalar forward recurrence reference along each tree node's root-to-node path."""
    B, Hv, Dv, Dk = s_base.shape
    W = q.shape[1]
    Hk = q.shape[2]
    q_scale = (1.0 / math.sqrt(Dk)) if apply_q_scale else 1.0
    out = np.zeros((B, W, Hv, Dv), dtype=np.float32)
    for b in range(B):
        for hv in range(Hv):
            hk = (hv * Hk) // Hv
            for node in range(W):
                chain = []
                cur = int(node)
                while cur >= 0:
                    chain.append(cur)
                    cur = int(parent[cur])
                chain.reverse()
                s = s_base[b, hv].astype(np.float32).copy()
                for t in chain:
                    kt = k[b, t, hk].astype(np.float32)
                    vt = v[b, t, hv].astype(np.float32)
                    dec = float(decay[b, t, hv])
                    bet = float(beta[b, t, hv])
                    s = s * dec
                    v_hat = s @ kt
                    s = s + np.outer(bet * (vt - v_hat), kt)
                qt = q[b, node, hk].astype(np.float32) * q_scale
                out[b, node, hv] = s @ qt
    return out


def _gdn_commit_path_reference_np(
    s_base: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    decay: np.ndarray,
    beta: np.ndarray,
    accepted_rows: list[int],
) -> np.ndarray:
    """Exact sequential state advance strictly along accepted_rows."""
    B, Hv, Dv, Dk = s_base.shape
    Hk = k.shape[2]
    s = s_base.astype(np.float32).copy()
    for b in range(B):
        for hv in range(Hv):
            hk = (hv * Hk) // Hv
            for node in accepted_rows:
                kt = k[b, node, hk].astype(np.float32)
                vt = v[b, node, hv].astype(np.float32)
                dec = float(decay[b, node, hv])
                bet = float(beta[b, node, hv])
                s[b, hv] = s[b, hv] * dec
                v_hat = s[b, hv] @ kt
                s[b, hv] = s[b, hv] + np.outer(bet * (vt - v_hat), kt)
    return s


# ---------------------------------------------------------------------------
# 1. Backward Compatibility & Binary ABI Layout Parity
# ---------------------------------------------------------------------------


def test_v3_abi_layout_and_backward_compat_exports():
    mod = _mod()
    expected_version = (
        Path(__file__).resolve().parents[2] / "native" / "VERSION"
    ).read_text(encoding="utf-8").strip()
    assert mod.NATIVE_API == 2
    assert mod.__version__ == expected_version
    assert mod.SUPPORTS_V3_ROUND_ENGINE is True
    assert mod.SUPPORTS_V3_METAL_REGISTRY is True
    assert mod.SUPPORTS_V3_TREE_COMMIT is True
    assert mod.V3_ABI_VERSION == contracts.ABI_VERSION

    # Verify all 16 legacy required module symbols & 18 legacy Engine methods remain intact.
    for sym in runtime.REQUIRED_NATIVE_SYMBOLS:
        assert hasattr(mod, sym), f"missing required module symbol: {sym}"
    for method in runtime.REQUIRED_ENGINE_METHODS:
        assert hasattr(mod.Engine, method), f"missing required Engine method: {method}"

    # Verify compiled C++20 POD sizes match Python ctypes structs byte-for-byte.
    for name, (cls, expected_size) in contracts.ABI_STRUCT_EXPECTED_SIZES.items():
        assert mod.V3_ABI_SIZES[name] == ctypes.sizeof(cls) == expected_size


# ---------------------------------------------------------------------------
# 2. Direct Pure-Metal Registry, Function Constants & Serving-Mode Counter
# ---------------------------------------------------------------------------


def test_v3_metal_registry_direct_compile_all_shaders_and_function_constants():
    mod = _mod()
    reg = mod.V3MetalRegistry(str(V3_KERNEL_DIR), max_pipelines=128, max_libraries=32)
    info = reg.device_info()
    assert info["device_name"]
    assert info["os_build"]
    assert info["gpu_cores"] > 0
    assert info["chip_tier"] in (1, 2, 3)

    all_v3_kernels = [
        ("mtplx_hc_decode_fused.metal", "mtplx_hc_pre_mix"),
        ("mtplx_hc_decode_fused.metal", "mtplx_hc_pre_mix_split_stage1"),
        ("mtplx_hc_decode_fused.metal", "mtplx_hc_pre_mix_split_stage2"),
        ("mtplx_hc_decode_fused.metal", "mtplx_hc_post_mix"),
        ("mtplx_gdn_tree_step.metal", "mtplx_gdn_tree_step"),
        ("mtplx_gdn_tree_step.metal", "mtplx_gdn_tree_reduce"),
        ("mtplx_gdn_tree_step.metal", "mtplx_gdn_commit_path"),
        ("mtplx_moe_affine_panel.metal", "mtplx_moe_affine_panel"),
        ("mtplx_moe_affine_panel.metal", "mtplx_moe_affine_decode_gemv"),
        ("mtplx_moe_affine_panel.metal", "mtplx_moe_affine_splitk_reduce"),
        ("mtplx_smode_gdn_dv.metal", "mtplx_smode_gdn_dv_quant"),
        ("mtplx_smode_gdn_dv.metal", "mtplx_smode_gdn_dv_dequant"),
        ("mtplx_smode_kv_rot.metal", "mtplx_smode_kv_rot_int8"),
        ("mtplx_smode_kv_rot.metal", "mtplx_smode_kv_rot_k5v4"),
        ("mtplx_smode_kv_rot.metal", "mtplx_smode_kv_rot_reduce"),
        ("mtplx_smode_w4a8_prefill.metal", "mtplx_smode_quant_act_int8"),
        ("mtplx_smode_w4a8_prefill.metal", "mtplx_smode_w4a8_prefill"),
        ("mtplx_smode_w4a8_prefill.metal", "mtplx_smode_w4a8_splitk_reduce"),
    ]

    # Compile across both native tier (Metal 4.0 on M5) and SIMD tier (Metal 3.1 for M3/M4).
    tiers = (3, 2) if info["supports_metal4"] else (2,)
    keys = []
    for fname, fn in all_v3_kernels:
        for tier in tiers:
            h = reg.compile_file(fname, fn, model_id="m_all", chip_tier_override=tier)
            assert h["cache_hit"] is False
            assert h["max_threads_per_tg"] >= 256
            assert info["device_name"] in h["cache_key"]
            assert info["os_build"] in h["cache_key"]
            assert h["source_hash"] in h["cache_key"]
            assert h["spec_key"] in h["cache_key"]
            keys.append(h["cache_key"])

    # Function-constant specialization test on live Metal GPU.
    fc_source = """
    #include <metal_stdlib>
    using namespace metal;
    constant uint32_t kScale [[function_constant(0)]];
    constant bool kAddBias [[function_constant(1)]];
    constant float kBias [[function_constant(2)]];
    kernel void mtplx_test_fc_scale(
        const device float* x [[buffer(0)]],
        device float* y [[buffer(1)]],
        uint gid [[thread_position_in_grid]]) {
      float v = x[gid] * float(kScale);
      if (kAddBias) {
        v += kBias;
      }
      y[gid] = v;
    }
    """
    h_a = reg.compile_source(
        "fc_test.metal",
        fc_source,
        "mtplx_test_fc_scale",
        constants=[(0, "u32", 3), (1, "bool", False), (2, "f32", 0.0)],
        model_id="m_fc",
    )
    h_b = reg.compile_source(
        "fc_test.metal",
        fc_source,
        "mtplx_test_fc_scale",
        constants=[(0, "u32", 5), (1, "bool", True), (2, "f32", 2.5)],
        model_id="m_fc",
    )
    assert h_a["cache_key"] != h_b["cache_key"]
    assert h_a["library_key"] == h_b["library_key"]  # Single library reused for 2 PSOs!

    builder = mod.V3RoundBuilder(reg)
    try:
        x_np = np.arange(32, dtype=np.float32) * 0.5
        x_mx = mx.array(x_np)
        y_a = mx.zeros((32,), dtype=mx.float32)
        y_b = mx.zeros((32,), dtype=mx.float32)
        mx.eval(x_mx, y_a, y_b)

        # Enter serving mode: cached lookups & dispatches MUST NOT compile new pipelines!
        reg.set_serving_mode(True)
        h_a_hit = reg.compile_source(
            "fc_test.metal",
            fc_source,
            "mtplx_test_fc_scale",
            constants=[(0, "u32", 3), (1, "bool", False), (2, "f32", 0.0)],
            model_id="m_fc",
        )
        assert h_a_hit["cache_hit"] is True
        assert reg.pipelines_created_while_serving() == 0

        builder.dispatch_kernel(
            h_a["cache_key"],
            [(0, x_mx, 0, 1), (1, y_a, 0, 2)],
            grid=(32, 1, 1),
            group=(32, 1, 1),
            dispatch_threads=True,
        )
        builder.dispatch_kernel(
            h_b["cache_key"],
            [(0, x_mx, 0, 1), (1, y_b, 0, 2)],
            grid=(32, 1, 1),
            group=(32, 1, 1),
            dispatch_threads=True,
        )
        assert reg.pipelines_created_while_serving() == 0
        np.testing.assert_allclose(np.array(y_a), x_np * 3.0, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.array(y_b), x_np * 5.0 + 2.5, rtol=1e-6, atol=1e-6)

        # Compiling an uncached specialization while serving_mode=True increments the counter.
        reg.compile_source(
            "fc_test.metal",
            fc_source,
            "mtplx_test_fc_scale",
            constants=[(0, "u32", 7), (1, "bool", False), (2, "f32", 0.0)],
            model_id="m_fc",
        )
        assert reg.pipelines_created_while_serving() == 1
        assert builder.receipt_dict()["pipelines_created_while_serving"] == 1
    finally:
        builder.close()
        reg.retire_model_pins("m_all")
        reg.retire_model_pins("m_fc")

    assert reg.stats()["cached_pipelines"] == 0
    assert reg.stats()["cached_libraries"] == 0


# ---------------------------------------------------------------------------
# 3. Direct Dispatch Parity: mtplx_hc_decode_fused.metal (Single + Split-H + Post-Mix)
# ---------------------------------------------------------------------------


def test_v3_direct_dispatch_hc_decode_fused_gpu_parity():
    mod = _mod()
    reg = mod.V3MetalRegistry(str(V3_KERNEL_DIR))
    builder = mod.V3RoundBuilder(reg)
    try:
        h_pre = reg.compile_file("mtplx_hc_decode_fused.metal", "mtplx_hc_pre_mix", model_id="hc")
        h_s1 = reg.compile_file(
            "mtplx_hc_decode_fused.metal", "mtplx_hc_pre_mix_split_stage1", model_id="hc"
        )
        h_s2 = reg.compile_file(
            "mtplx_hc_decode_fused.metal", "mtplx_hc_pre_mix_split_stage2", model_id="hc"
        )
        h_post = reg.compile_file("mtplx_hc_decode_fused.metal", "mtplx_hc_post_mix", model_id="hc")
        reg.set_serving_mode(True)

        rng = np.random.default_rng(42)
        W, C, H = 4, 8, 2560  # C=8 exercises Metal 4 MPP matmul2d(16,32,16) in post_mix on M5!
        eps = 1e-6

        x_f16 = rng.standard_normal((W, C, H)).astype(np.float16)
        w_pre = rng.standard_normal((W, C)).astype(np.float32) * 0.3
        gamma_f16 = (1.0 + 0.1 * rng.standard_normal((H,))).astype(np.float16)
        w_res = rng.standard_normal((W, C, C)).astype(np.float32) * 0.25
        w_post = rng.standard_normal((W, C)).astype(np.float32) * 0.3

        # Golden FP32 reference
        h_in_ref = np.einsum("wc,wch->wh", w_pre, x_f16.astype(np.float32))
        inv_rms_ref = 1.0 / np.sqrt(np.mean(h_in_ref * h_in_ref, axis=-1, keepdims=True) + eps)
        branch_in_ref = h_in_ref * inv_rms_ref * gamma_f16.astype(np.float32)[None, :]
        x_out_ref = (
            np.einsum("woc,wch->woh", w_res, x_f16.astype(np.float32))
            + w_post[:, :, None] * branch_in_ref[:, None, :]
        )

        # MLX unified-memory buffers
        x_mx = mx.array(x_f16)
        w_pre_mx = mx.array(w_pre)
        gamma_mx = mx.array(gamma_f16)
        branch_single = mx.zeros((W, H), dtype=mx.float16)
        inv_rms_single = mx.zeros((W,), dtype=mx.float32)

        split_h = 16
        h_tmp = mx.zeros((W, H), dtype=mx.float32)
        partial_sq = mx.zeros((W, split_h), dtype=mx.float32)
        branch_split = mx.zeros((W, H), dtype=mx.float16)
        inv_rms_split = mx.zeros((W,), dtype=mx.float32)

        w_res_mx = mx.array(w_res)
        w_post_mx = mx.array(w_post)
        x_out_mx = mx.zeros((W, C, H), dtype=mx.float16)
        mx.eval(
            x_mx,
            w_pre_mx,
            gamma_mx,
            branch_single,
            inv_rms_single,
            h_tmp,
            partial_sq,
            branch_split,
            inv_rms_split,
            w_res_mx,
            w_post_mx,
            x_out_mx,
        )

        # 1) Single-launch pre-mix (flags = 1|2 => per_row_weights + write inv_rms)
        desc_single = struct.pack("<IIIfIIII", W, C, H, eps, 3, 0, 1, 0)
        builder.dispatch_kernel(
            h_pre["cache_key"],
            [
                (0, x_mx, 0, 1),
                (1, w_pre_mx, 0, 1),
                (2, gamma_mx, 0, 1),
                (3, branch_single, 0, 2),
                (4, inv_rms_single, 0, 2),
            ],
            inlines=[(5, desc_single)],
            grid=(W, 1, 1),
            group=(256, 1, 1),
        )
        np.testing.assert_allclose(
            np.array(inv_rms_single), inv_rms_ref[:, 0], rtol=2e-3, atol=2e-3
        )
        np.testing.assert_allclose(
            np.array(branch_single).astype(np.float32), branch_in_ref, rtol=5e-3, atol=5e-3
        )

        # 2) Lock-free M5 Ultra split_h=16 pre-mix stage1 + stage2
        desc_split = struct.pack("<IIIfIIII", W, C, H, eps, 3, 0, split_h, 0)
        builder.dispatch_kernel(
            h_s1["cache_key"],
            [
                (0, x_mx, 0, 1),
                (1, w_pre_mx, 0, 1),
                (2, h_tmp, 0, 2),
                (3, partial_sq, 0, 2),
            ],
            inlines=[(4, desc_split)],
            grid=(split_h, W, 1),
            group=(32, 1, 1),
        )
        builder.dispatch_kernel(
            h_s2["cache_key"],
            [
                (0, h_tmp, 0, 1),
                (1, partial_sq, 0, 1),
                (2, gamma_mx, 0, 1),
                (3, branch_split, 0, 2),
                (4, inv_rms_split, 0, 2),
            ],
            inlines=[(5, desc_split)],
            grid=(H // 32, W, 1),
            group=(32, 1, 1),
        )
        np.testing.assert_allclose(
            np.array(branch_split).astype(np.float32), branch_in_ref, rtol=5e-3, atol=5e-3
        )

        # 3) Post-mix residual stream update (32 cols/TG => 80 TGs * 4 rows = 320 TGs)
        builder.dispatch_kernel(
            h_post["cache_key"],
            [
                (0, x_mx, 0, 1),
                (1, branch_split, 0, 1),
                (2, w_res_mx, 0, 1),
                (3, w_post_mx, 0, 1),
                (4, x_out_mx, 0, 2),
            ],
            inlines=[(5, desc_single)],
            grid=(H // 32, W, 1),
            group=(32, 1, 1),
        )
        np.testing.assert_allclose(
            np.array(x_out_mx).astype(np.float32), x_out_ref, rtol=1e-2, atol=1e-2
        )
        assert reg.pipelines_created_while_serving() == 0
    finally:
        builder.close()
        reg.retire_model_pins("hc")


# ---------------------------------------------------------------------------
# 4. Direct Dispatch Parity: mtplx_gdn_tree_step.metal (Tree + Split-Dk + Path Commit)
# ---------------------------------------------------------------------------


def test_v3_direct_dispatch_gdn_tree_step_and_commit_path_gpu_parity():
    mod = _mod()
    reg = mod.V3MetalRegistry(str(V3_KERNEL_DIR))
    builder = mod.V3RoundBuilder(reg)
    try:
        h_step = reg.compile_file("mtplx_gdn_tree_step.metal", "mtplx_gdn_tree_step", model_id="gdn")
        h_red = reg.compile_file("mtplx_gdn_tree_step.metal", "mtplx_gdn_tree_reduce", model_id="gdn")
        h_commit = reg.compile_file(
            "mtplx_gdn_tree_step.metal", "mtplx_gdn_commit_path", model_id="gdn"
        )
        reg.set_serving_mode(True)

        rng = np.random.default_rng(123)
        B, Hv, Hk, Dv, Dk, W = 1, 4, 2, 64, 64, 6
        # Branching tree: root=0 -> (1->3) and (2->4, 2->5).
        # Accepted branch B = [0, 2, 5] (non-contiguous row IDs!).
        parent_np = np.array([-1, 0, 0, 1, 2, 2], dtype=np.int32)
        s_np = (rng.standard_normal((B, Hv, Dv, Dk)) * 0.2).astype(np.float32)
        q_np = (rng.standard_normal((B, W, Hk, Dk)) * 0.3).astype(np.float32)
        k_np = (rng.standard_normal((B, W, Hk, Dk)) * 0.2).astype(np.float32)
        v_np = (rng.standard_normal((B, W, Hv, Dv)) * 0.3).astype(np.float32)
        decay_np = rng.uniform(0.7, 0.95, size=(B, W, Hv)).astype(np.float32)
        beta_np = rng.uniform(0.1, 0.5, size=(B, W, Hv)).astype(np.float32)

        y_ref = _gdn_tree_reference_np(s_np, q_np, k_np, v_np, decay_np, beta_np, parent_np, True)

        s_mx = mx.array(s_np)
        q_mx = mx.array(q_np)
        k_mx = mx.array(k_np)
        v_mx = mx.array(v_np)
        dec_mx = mx.array(decay_np)
        bet_mx = mx.array(beta_np)
        par_mx = mx.array(parent_np)
        out_s1 = mx.zeros((B, W, Hv, Dv), dtype=mx.float32)
        dummy_part = mx.zeros((1,), dtype=mx.float32)

        split_k = 2
        out_s2 = mx.zeros((B, W, Hv, Dv), dtype=mx.float32)
        partials = mx.zeros((split_k, B, W, Hv, Dv), dtype=mx.float32)
        mx.eval(s_mx, q_mx, k_mx, v_mx, dec_mx, bet_mx, par_mx, out_s1, dummy_part, out_s2, partials)

        # Single-split tree step
        desc1 = struct.pack("<IIIIIIIIIIII", B, Hv, Hk, Dv, Dk, W, 32, 1, 1, 0, 0, 0)
        builder.dispatch_kernel(
            h_step["cache_key"],
            [
                (0, s_mx, 0, 1),
                (1, q_mx, 0, 1),
                (2, k_mx, 0, 1),
                (3, v_mx, 0, 1),
                (4, dec_mx, 0, 1),
                (5, bet_mx, 0, 1),
                (6, par_mx, 0, 1),
                (7, out_s1, 0, 2),
                (8, dummy_part, 0, 2),
            ],
            inlines=[(9, desc1)],
            grid=(B * Hv, 1, Dv // 32),
            group=(128, 1, 1),
        )
        np.testing.assert_allclose(np.array(out_s1), y_ref, rtol=1e-4, atol=1e-4)

        # Multi-split (M5 Ultra split_k=2) + lock-free reduce
        desc2 = struct.pack("<IIIIIIIIIIII", B, Hv, Hk, Dv, Dk, W, 32, 1, split_k, 0, 0, 0)
        builder.dispatch_kernel(
            h_step["cache_key"],
            [
                (0, s_mx, 0, 1),
                (1, q_mx, 0, 1),
                (2, k_mx, 0, 1),
                (3, v_mx, 0, 1),
                (4, dec_mx, 0, 1),
                (5, bet_mx, 0, 1),
                (6, par_mx, 0, 1),
                (7, out_s2, 0, 2),
                (8, partials, 0, 2),
            ],
            inlines=[(9, desc2)],
            grid=(B * Hv, 1, (Dv // 32) * split_k),
            group=(128, 1, 1),
        )
        total_elems = B * W * Hv * Dv
        builder.dispatch_kernel(
            h_red["cache_key"],
            [(0, partials, 0, 1), (1, out_s2, 0, 2)],
            inlines=[(2, desc2)],
            grid=(total_elems, 1, 1),
            group=(256, 1, 1),
            dispatch_threads=True,
        )
        np.testing.assert_allclose(np.array(out_s2), y_ref, rtol=1e-4, atol=1e-4)

        # Exact tree-path commit along Branch B = [0, 2, 5] (NOT scalar prefix [0, 1, 2]!)
        accepted_branch = [0, 2, 5]
        s_commit_ref = _gdn_commit_path_reference_np(
            s_np, k_np, v_np, decay_np, beta_np, accepted_branch
        )
        s_naive_prefix = _gdn_commit_path_reference_np(
            s_np, k_np, v_np, decay_np, beta_np, [0, 1, 2]
        )
        assert np.max(np.abs(s_commit_ref - s_naive_prefix)) > 1e-2

        slot = contracts.RoundSlotInput(
            slot_id=0, generation=1, width=W, batch_size=B, capacity=64, offset=10
        )
        commit = contracts.DecisionCommit(
            slot_id=0,
            generation=1,
            path_row_indices=tuple(accepted_branch),
            proposal_law=contracts.ProposalLaw(source=contracts.ProposalSource.MTP_TREE),
        )
        res = builder.execute_two_cb_round(
            bytes(slot.to_abi()),
            bytes(commit.to_abi()),
            gdn_commit={
                "commit_pso_key": h_commit["cache_key"],
                "s_state": s_mx,
                "k_buf": k_mx,
                "v_buf": v_mx,
                "decay_buf": dec_mx,
                "beta_buf": bet_mx,
                "desc_bytes": desc1,
            },
        )
        assert res["error"] == ""
        assert res["status"] == int(contracts.FlightStatus.COMPLETED)
        np.testing.assert_allclose(np.array(s_mx), s_commit_ref, rtol=1e-4, atol=1e-4)
        assert reg.pipelines_created_while_serving() == 0
    finally:
        builder.close()
        reg.retire_model_pins("gdn")


# ---------------------------------------------------------------------------
# 5. Direct Dispatch Parity: mtplx_moe_affine_panel.metal (4-bit Affine + Split-K)
# ---------------------------------------------------------------------------


def test_v3_direct_dispatch_moe_affine_decode_gemv_and_splitk_gpu_parity():
    mod = _mod()
    reg = mod.V3MetalRegistry(str(V3_KERNEL_DIR))
    builder = mod.V3RoundBuilder(reg)
    try:
        h_gemv = reg.compile_file(
            "mtplx_moe_affine_panel.metal", "mtplx_moe_affine_decode_gemv", model_id="moe"
        )
        h_red = reg.compile_file(
            "mtplx_moe_affine_panel.metal", "mtplx_moe_affine_splitk_reduce", model_id="moe"
        )
        reg.set_serving_mode(True)

        rng = np.random.default_rng(77)
        M, E, top_k, H, N, bits, gs = 2, 8, 4, 256, 64, 4, 64
        num_groups = H // gs
        total_picks = M * top_k

        x_f16 = (rng.standard_normal((M, H)) * 0.5).astype(np.float16)
        q_u8 = rng.integers(0, 16, size=(E, N, H), dtype=np.uint8)
        w_packed = _pack_affine_u4(q_u8)
        scales_f16 = rng.uniform(0.02, 0.12, size=(E, N, num_groups)).astype(np.float16)
        biases_f16 = rng.uniform(-0.8, 0.4, size=(E, N, num_groups)).astype(np.float16)
        topk_ids = rng.integers(0, E, size=(total_picks,), dtype=np.uint32)
        router_w = rng.uniform(0.1, 0.5, size=(total_picks,)).astype(np.float32)

        # Golden affine dequant reference: w = scale * q + bias
        ref_out = np.zeros((total_picks, N), dtype=np.float32)
        for pick in range(total_picks):
            r = pick // top_k
            e = int(topk_ids[pick])
            xr = x_f16[r].astype(np.float32)
            w_deq = (
                q_u8[e].reshape(N, num_groups, gs).astype(np.float32)
                * scales_f16[e].astype(np.float32)[:, :, None]
                + biases_f16[e].astype(np.float32)[:, :, None]
            ).reshape(N, H)
            ref_out[pick] = (w_deq @ xr) * float(router_w[pick])

        x_mx = mx.array(x_f16)
        w_mx = mx.array(w_packed)
        s_mx = mx.array(scales_f16)
        b_mx = mx.array(biases_f16)
        ids_mx = mx.array(topk_ids)
        rw_mx = mx.array(router_w)
        out_s1 = mx.zeros((total_picks, N), dtype=mx.float16)
        dummy_part = mx.zeros((1,), dtype=mx.float32)

        split_k = 2
        out_s2 = mx.zeros((total_picks, N), dtype=mx.float16)
        partials = mx.zeros((split_k, total_picks, N), dtype=mx.float32)
        mx.eval(x_mx, w_mx, s_mx, b_mx, ids_mx, rw_mx, out_s1, dummy_part, out_s2, partials)

        # split_k = 1
        desc1 = struct.pack("<IIIIIIIIIIII", M, E, top_k, H, N, bits, gs, 1, 1, 0, 0, 0)
        builder.dispatch_kernel(
            h_gemv["cache_key"],
            [
                (0, x_mx, 0, 1),
                (1, w_mx, 0, 1),
                (2, s_mx, 0, 1),
                (3, b_mx, 0, 1),
                (4, ids_mx, 0, 1),
                (5, rw_mx, 0, 1),
                (6, out_s1, 0, 2),
                (7, dummy_part, 0, 2),
            ],
            inlines=[(8, desc1)],
            grid=(N // 4, total_picks, 1),
            group=(128, 1, 1),
        )
        np.testing.assert_allclose(
            np.array(out_s1).astype(np.float32), ref_out, rtol=1e-2, atol=2e-2
        )

        # split_k = 2 (M5 Ultra lock-free partials + reduce)
        desc2 = struct.pack("<IIIIIIIIIIII", M, E, top_k, H, N, bits, gs, 1, split_k, 0, 0, 0)
        builder.dispatch_kernel(
            h_gemv["cache_key"],
            [
                (0, x_mx, 0, 1),
                (1, w_mx, 0, 1),
                (2, s_mx, 0, 1),
                (3, b_mx, 0, 1),
                (4, ids_mx, 0, 1),
                (5, rw_mx, 0, 1),
                (6, out_s2, 0, 2),
                (7, partials, 0, 2),
            ],
            inlines=[(8, desc2)],
            grid=(N // 4, total_picks, split_k),
            group=(128, 1, 1),
        )
        builder.dispatch_kernel(
            h_red["cache_key"],
            [(0, partials, 0, 1), (1, rw_mx, 0, 1), (2, out_s2, 0, 2)],
            inlines=[(3, desc2)],
            grid=(N, total_picks, 1),
            group=(N, 1, 1),
            dispatch_threads=True,
        )
        np.testing.assert_allclose(
            np.array(out_s2).astype(np.float32), ref_out, rtol=1e-2, atol=2e-2
        )
        assert reg.pipelines_created_while_serving() == 0
    finally:
        builder.close()
        reg.retire_model_pins("moe")


# ---------------------------------------------------------------------------
# 6. Cross-Queue Stale-Completion Guard & Ordered GPU Event Handoff
# ---------------------------------------------------------------------------


def test_cross_queue_stale_completion_guard_real_metal_gpu():
    mod = _mod()
    reg = mod.V3MetalRegistry(str(V3_KERNEL_DIR))
    builder = mod.V3RoundBuilder(reg)
    try:
        probe = builder.run_cross_queue_order_probe(wait_timeout_ms=15)
        assert probe["passed"] is True, f"cross-queue guard failed: {probe}"
        assert probe["fast_q2_completed_first"] is True
        assert probe["q2_written_value"] == 0x12345678
        # Faster Q2 with higher serial MUST NOT release wait_for_mlx while Q1 is still running!
        assert probe["wait_timed_out_while_q1_in_flight"] is True
        assert probe["q1_still_zero_at_timeout"] is True
        assert probe["external_in_flight_at_timeout"] >= 1
        # After Q1 gate releases, wait_for_mlx succeeds AND own-queue consumer ordered via
        # MTLSharedEvent reads Q1's exact written value (zero race!).
        assert probe["wait_succeeded_after_q1_released"] is True
        assert probe["q1_written_value"] == 0xCAFEBABE
        assert probe["own_queue_copied_value"] == 0xCAFEBABE
    finally:
        builder.close()


# ---------------------------------------------------------------------------
# 7. Ordered 2-CB Overlap + Zero-Python Grammar Mask + Paged Tree KV Commit (B4 + B5)
# ---------------------------------------------------------------------------


def test_ordered_2cb_overlap_grammar_mask_and_tree_kv_commit_parity():
    mod = _mod()
    profile = contracts.ExecutionProfile(
        model_type="qwen4_moe",
        hidden_size=256,
        num_layers=2,
        num_attention_layers=1,
        num_recurrent_layers=1,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=32,
        vocab_size=128,
        linear_key_heads=2,
        linear_value_heads=4,
        linear_key_dim=64,
        linear_value_dim=64,
        hc_count=4,
        kv_page_size=4,
    )
    reg = mod.V3MetalRegistry(str(V3_KERNEL_DIR))
    builder = mod.V3RoundBuilder(reg, bytes(profile.to_abi()))
    try:
        # Warm all pipelines BEFORE entering serving mode!
        builder.warm_builtin_kernels(model_id="m_2cb")
        h_hc = reg.compile_file("mtplx_hc_decode_fused.metal", "mtplx_hc_pre_mix", model_id="m_2cb")
        h_gdn = reg.compile_file(
            "mtplx_gdn_tree_step.metal", "mtplx_gdn_tree_step", model_id="m_2cb"
        )
        h_gdn_commit = reg.compile_file(
            "mtplx_gdn_tree_step.metal", "mtplx_gdn_commit_path", model_id="m_2cb"
        )
        reg.set_serving_mode(True)

        rng = np.random.default_rng(2026)
        B, Hkv, cap, W, D = 1, 2, 16, 6, 32
        page_size = 4
        offset = 5  # logical write slots 5, 6, 7 => page 1 (physical page 0 -> slots 1, 2, 3)!
        page_map_np = np.array([[2, 0, 3, 1]], dtype=np.int32)
        accepted_rows = [0, 2, 5]  # Non-contiguous tree branch!

        # Draft HC inputs (CB0)
        C, H = 4, 256
        x_hc = mx.array(rng.standard_normal((W, C, H)).astype(np.float16))
        w_pre = mx.array((rng.standard_normal((W, C)) * 0.2).astype(np.float32))
        gamma = mx.array(np.ones((H,), dtype=np.float16))
        branch_in = mx.zeros((W, H), dtype=mx.float16)
        inv_rms = mx.zeros((W,), dtype=mx.float32)

        # Verify GDN inputs (CB1)
        Hv, Hk, Dv, Dk = 4, 2, 64, 64
        parent_np = np.array([-1, 0, 0, 1, 2, 2], dtype=np.int32)
        s_init = (rng.standard_normal((B, Hv, Dv, Dk)) * 0.15).astype(np.float32)
        s_mx = mx.array(s_init)
        q_mx = mx.array((rng.standard_normal((B, W, Hk, Dk)) * 0.25).astype(np.float32))
        k_gdn = mx.array((rng.standard_normal((B, W, Hk, Dk)) * 0.2).astype(np.float32))
        v_gdn = mx.array((rng.standard_normal((B, W, Hv, Dv)) * 0.25).astype(np.float32))
        dec_gdn = mx.array(rng.uniform(0.75, 0.95, size=(B, W, Hv)).astype(np.float32))
        bet_gdn = mx.array(rng.uniform(0.15, 0.45, size=(B, W, Hv)).astype(np.float32))
        par_mx = mx.array(parent_np)
        gdn_out = mx.zeros((B, W, Hv, Dv), dtype=mx.float32)
        gdn_part = mx.zeros((1,), dtype=mx.float32)

        # Verify logits + zero-Python C++ per-row grammar bitmasks (vocab=128 => 4 uint32 words/row)
        vocab = 128
        logits_init = rng.standard_normal((W, vocab)).astype(np.float32)
        logits_mx = mx.array(logits_init)
        # Distinct allowed token mask per row
        row_masks = []
        allowed_sets = []
        for r in range(W):
            allowed = {r, (r * 7 + 11) % vocab, (r * 13 + 33) % vocab, 127 - r}
            allowed_sets.append(allowed)
            words = [0, 0, 0, 0]
            for tok in allowed:
                words[tok >> 5] |= 1 << (tok & 31)
            row_masks.append(words)
        builder.set_grammar_row_masks(row_masks)

        # Paged KV cache buffers (BF16 / FP16)
        keys_init = np.full((B, Hkv, cap, D), -9.0, dtype=np.float16)
        vals_init = np.full((B, Hkv, cap, D), -7.0, dtype=np.float16)
        new_k_np = rng.standard_normal((B, Hkv, W, D)).astype(np.float16)
        new_v_np = rng.standard_normal((B, Hkv, W, D)).astype(np.float16)
        keys_mx = mx.array(keys_init)
        vals_mx = mx.array(vals_init)
        new_k_mx = mx.array(new_k_np)
        new_v_mx = mx.array(new_v_np)
        pmap_mx = mx.array(page_map_np)

        mx.eval(
            x_hc,
            w_pre,
            gamma,
            branch_in,
            inv_rms,
            s_mx,
            q_mx,
            k_gdn,
            v_gdn,
            dec_gdn,
            bet_gdn,
            par_mx,
            gdn_out,
            gdn_part,
            logits_mx,
            keys_mx,
            vals_mx,
            new_k_mx,
            new_v_mx,
            pmap_mx,
        )

        slot = contracts.RoundSlotInput(
            slot_id=3,
            generation=11,
            width=W,
            kept_count=len(accepted_rows),
            capacity=cap,
            offset=offset,
            rope_delta=-3,
            batch_size=B,
            page_size_tokens=page_size,
            grammar_mask_stride=4,
            grammar_vocab_words=4,
            has_grammar=True,
            has_image_history=True,
        )
        commit = contracts.DecisionCommit(
            slot_id=3,
            generation=11,
            path_row_indices=tuple(accepted_rows),
            proposal_law=contracts.ProposalLaw(source=contracts.ProposalSource.MTP_TREE),
        )

        hc_desc = struct.pack("<IIIfIIII", W, C, H, 1e-6, 3, 0, 1, 0)
        gdn_desc = struct.pack("<IIIIIIIIIIII", B, Hv, Hk, Dv, Dk, W, 32, 1, 1, 0, 0, 0)

        cb0_steps = [
            {
                "pso_key": h_hc["cache_key"],
                "buffers": [
                    (0, x_hc, 0, 1),
                    (1, w_pre, 0, 1),
                    (2, gamma, 0, 1),
                    (3, branch_in, 0, 2),
                    (4, inv_rms, 0, 2),
                ],
                "inlines": [(5, hc_desc)],
                "grid": (W, 1, 1),
                "group": (256, 1, 1),
            }
        ]
        cb1_steps = [
            {
                "pso_key": h_gdn["cache_key"],
                "buffers": [
                    (0, s_mx, 0, 1),
                    (1, q_mx, 0, 1),
                    (2, k_gdn, 0, 1),
                    (3, v_gdn, 0, 1),
                    (4, dec_gdn, 0, 1),
                    (5, bet_gdn, 0, 1),
                    (6, par_mx, 0, 1),
                    (7, gdn_out, 0, 2),
                    (8, gdn_part, 0, 2),
                ],
                "inlines": [(9, gdn_desc)],
                "grid": (B * Hv, 1, Dv // 32),
                "group": (128, 1, 1),
            }
        ]

        res = builder.execute_two_cb_round(
            bytes(slot.to_abi()),
            bytes(commit.to_abi()),
            cb0_steps=cb0_steps,
            cb1_steps=cb1_steps,
            grammar={"logits": logits_mx, "vocab_size": vocab, "dtype_code": 2},
            kv_commit={
                "keys": keys_mx,
                "values": vals_mx,
                "new_k": new_k_mx,
                "new_v": new_v_mx,
                "page_map": pmap_mx,
                "page_size_tokens": page_size,
                "is_ring": False,
                "elem_bytes": 2,
            },
            gdn_commit={
                "commit_pso_key": h_gdn_commit["cache_key"],
                "s_state": s_mx,
                "k_buf": k_gdn,
                "v_buf": v_gdn,
                "decay_buf": dec_gdn,
                "beta_buf": bet_gdn,
                "desc_bytes": gdn_desc,
            },
        )
        assert res["error"] == ""
        assert res["status"] == int(contracts.FlightStatus.COMPLETED)

        # Decode returned binary C3/C4/C6 ABI structs via ctypes.
        flight_abi = contracts.DispatchFlightABI.from_buffer_copy(res["flight_abi"])
        commit_abi = contracts.DecisionCommitABI.from_buffer_copy(res["commit_abi"])
        receipt_abi = contracts.RuntimeReceiptABI.from_buffer_copy(res["receipt_abi"])

        assert flight_abi.cb_count == 2
        assert flight_abi.producer_epoch > 0
        assert flight_abi.consumer_epoch > flight_abi.producer_epoch
        assert (flight_abi.flags & contracts.FLIGHT_FLAG_ORDERED_SHARED_EVENT) != 0
        assert (flight_abi.flags & contracts.FLIGHT_FLAG_OWNS_MLX_REFS) != 0

        assert commit_abi.kv_pub_epoch == res["timing"]["cb1_epoch"]
        assert commit_abi.gdn_pub_epoch == commit_abi.kv_pub_epoch
        assert commit_abi.qsa_tail_mirror_pub_epoch == commit_abi.kv_pub_epoch
        assert commit_abi.mtp_pub_epoch == commit_abi.kv_pub_epoch
        assert commit_abi.committed_offset_after == offset + len(accepted_rows)
        assert (commit_abi.flags & contracts.COMMIT_FLAG_ATOMIC_ALL_LEAVES) != 0

        assert receipt_abi.pipelines_created_while_serving == 0
        assert receipt_abi.python_crossings == 0
        assert receipt_abi.total_rounds == 1
        assert receipt_abi.native_rounds == 1
        assert res["timing"]["grammar_rows_masked"] == W

        # Verify zero-Python per-row grammar mask on GPU logits!
        got_logits = np.array(logits_mx)
        for r in range(W):
            for tok in range(vocab):
                if tok in allowed_sets[r]:
                    assert got_logits[r, tok] == pytest.approx(logits_init[r, tok], abs=1e-6)
                else:
                    assert np.isneginf(got_logits[r, tok]), f"row {r} tok {tok} was not masked"

        # Verify paged tree KV commit: logical slots [5, 6, 7] -> page 1 -> phys page 0 -> [1, 2, 3]!
        expected_k = keys_init.copy()
        expected_v = vals_init.copy()
        for step_idx, src_row in enumerate(accepted_rows):
            logical_dst = offset + step_idx
            phys_page = int(page_map_np[0, logical_dst // page_size])
            phys_dst = phys_page * page_size + (logical_dst % page_size)
            expected_k[0, :, phys_dst, :] = new_k_np[0, :, src_row, :]
            expected_v[0, :, phys_dst, :] = new_v_np[0, :, src_row, :]
        np.testing.assert_array_equal(np.array(keys_mx), expected_k)
        np.testing.assert_array_equal(np.array(vals_mx), expected_v)

        # Verify GDN state commit matched non-contiguous branch [0, 2, 5]!
        s_expected = _gdn_commit_path_reference_np(
            s_init,
            np.array(k_gdn),
            np.array(v_gdn),
            np.array(dec_gdn),
            np.array(bet_gdn),
            accepted_rows,
        )
        np.testing.assert_allclose(np.array(s_mx), s_expected, rtol=1e-4, atol=1e-4)

        # Verify cancellation between CB0 and CB1 leaves CB1 targets completely untouched!
        keys_snapshot = np.array(keys_mx).copy()
        cancel_res = builder.execute_two_cb_round(
            bytes(slot.to_abi()),
            bytes(commit.to_abi()),
            cb0_steps=cb0_steps,
            cb1_steps=cb1_steps,
            kv_commit={
                "keys": keys_mx,
                "values": vals_mx,
                "new_k": mx.zeros_like(new_k_mx),
                "new_v": mx.zeros_like(new_v_mx),
                "page_map": pmap_mx,
                "page_size_tokens": page_size,
                "elem_bytes": 2,
            },
            cancel_after_cb0=True,
        )
        assert cancel_res["status"] == int(contracts.FlightStatus.CANCELLED)
        np.testing.assert_array_equal(np.array(keys_mx), keys_snapshot)
        assert reg.pipelines_created_while_serving() == 0
    finally:
        builder.close()
        reg.retire_model_pins("m_2cb")


# ---------------------------------------------------------------------------
# 8. A -> B -> A Model Reload Zero-Leak Verification (Queues, PSOs, Pins — H15)
# ---------------------------------------------------------------------------


def test_aba_model_reload_zero_leak_queues_psos_and_pins():
    mod = _mod()
    gc.collect()
    baseline_queues = mod.own_queue_count()

    reg = mod.V3MetalRegistry(str(V3_KERNEL_DIR), max_pipelines=64, max_libraries=16)

    for cycle_idx, model_id in enumerate(["model_A", "model_B", "model_A"]):
        eng = mod.Engine(f"reload_{model_id}_{cycle_idx}", False)
        builder = mod.V3RoundBuilder(reg)
        assert mod.own_queue_count() == baseline_queues + 2  # eng queue + builder queue

        # Pin wired buffers scoped to this model in both Engine and V3MetalRegistry.
        weights = [mx.ones((64, 64), dtype=mx.float16) * float(k + 1) for k in range(4)]
        mx.eval(*weights)
        slots = eng.pin_for_model(model_id, weights)
        assert len(slots) == 4
        assert eng.pin_count() == 4
        for w in weights:
            reg.pin_buffer_for_model(model_id, w)
        assert reg.stats()["pinned_buffers"] == 4

        # Warm PSOs scoped to this model, then enter serving mode and confirm 0 serving compiles.
        reg.set_serving_mode(False)
        h_hc = reg.compile_file("mtplx_hc_decode_fused.metal", "mtplx_hc_pre_mix", model_id=model_id)
        h_gdn = reg.compile_file(
            "mtplx_gdn_tree_step.metal", "mtplx_gdn_tree_step", model_id=model_id
        )
        builder.warm_builtin_kernels(model_id=model_id)
        reg.set_serving_mode(True)

        # Re-query cached PSOs while serving => 0 new pipelines created while serving!
        assert reg.compile_file("mtplx_hc_decode_fused.metal", "mtplx_hc_pre_mix", model_id=model_id)["cache_hit"]
        assert reg.compile_file("mtplx_gdn_tree_step.metal", "mtplx_gdn_tree_step", model_id=model_id)["cache_hit"]
        assert reg.pipelines_created_while_serving() == 0
        assert h_hc["cache_key"] and h_gdn["cache_key"]

        # Unload model cleanly: retire pins, PSOs, libraries, and queues!
        retired_eng_pins = eng.retire_model_pins(model_id)
        assert retired_eng_pins == 4
        assert eng.pin_count() == 0

        retire_reg = reg.retire_model_pins(model_id)
        assert retire_reg["retired_buffer_pins"] == 4
        assert retire_reg["evicted_pipelines"] >= 4
        assert retire_reg["evicted_libraries"] >= 3
        assert reg.stats()["cached_pipelines"] == 0
        assert reg.stats()["cached_libraries"] == 0
        assert reg.stats()["pinned_buffers"] == 0

        builder.close()
        del builder, eng, weights
        gc.collect()
        assert mod.own_queue_count() == baseline_queues

    # Verify bounded LRU cap prevents unbounded PSO growth even without explicit retirement.
    bounded = mod.V3MetalRegistry(str(V3_KERNEL_DIR), max_pipelines=4, max_libraries=4)
    tiny_src = """
    #include <metal_stdlib>
    using namespace metal;
    constant uint32_t kTag [[function_constant(0)]];
    kernel void mtplx_lru_probe(device uint32_t* dst [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
      if (gid == 0u) dst[0] = kTag;
    }
    """
    for tag in range(8):
        bounded.compile_source("lru.metal", tiny_src, "mtplx_lru_probe", constants=[(0, "u32", tag)])
    bstats = bounded.stats()
    assert bstats["cached_pipelines"] <= 4
    assert bstats["evictions"] >= 4
    bounded.clear_all()
    assert bounded.stats()["cached_pipelines"] == 0


# ---------------------------------------------------------------------------
# 9. M5 Ultra Dual-Die Grid Scaling & Provisional Dispatch/CB Timing Readout
# ---------------------------------------------------------------------------


def test_m5_ultra_dual_die_grid_scaling_and_provisional_dispatch_timing(capsys):
    mod = _mod()
    reg = mod.V3MetalRegistry(str(V3_KERNEL_DIR))
    builder = mod.V3RoundBuilder(reg)
    try:
        # 1) Runtime grid scaling across M1 (8 cores), M5 Max (40 cores), and M5 Ultra (80 cores).
        hc_m1 = builder.plan_grid("hc_pre_mix", {"num_rows": 1, "hc_count": 4, "hidden_dim": 5120}, override_cores=8)
        hc_max = builder.plan_grid("hc_pre_mix", {"num_rows": 1, "hc_count": 4, "hidden_dim": 5120}, override_cores=40)
        hc_ultra = builder.plan_grid("hc_pre_mix", {"num_rows": 1, "hc_count": 4, "hidden_dim": 5120}, override_cores=80)
        assert hc_ultra["target_min_tgs"] == 160
        assert hc_ultra["split_factor"] == 160
        assert hc_ultra["total_threadgroups"] == 160
        assert hc_ultra["needs_reduce"] is True
        assert hc_max["total_threadgroups"] >= 80
        assert hc_m1["total_threadgroups"] >= 16

        gdn_ultra = builder.plan_grid(
            "gdn_tree_step",
            {"batch_size": 1, "num_heads": 16, "num_k_heads": 8, "dv": 128, "dk": 128, "num_nodes": 4},
            override_cores=80,
        )
        assert gdn_ultra["total_threadgroups"] >= 160
        assert gdn_ultra["split_factor"] >= 3
        assert gdn_ultra["needs_reduce"] is True

        kv_ultra = builder.plan_grid(
            "smode_kv_rot",
            {"num_q_heads": 32, "num_kv_heads": 4, "head_dim": 128, "quant_len": 4096, "q_len": 1},
            override_cores=80,
        )
        assert kv_ultra["total_threadgroups"] >= 80
        assert kv_ultra["split_factor"] >= 10
        assert kv_ultra["needs_reduce"] is True

        moe_ultra = builder.plan_grid(
            "moe_affine_decode_gemv",
            {"num_rows": 1, "num_experts": 256, "top_k": 8, "hidden_dim": 2048, "intermediate_dim": 512, "group_size": 64},
            override_cores=80,
        )
        assert moe_ultra["total_threadgroups"] >= 160

        # 2) Provisional M5 Max 2-CB Metal dispatch & command-buffer timing readout
        #    (PROVISIONAL ONLY — founder laptop active, not an overnight max-fan scored row).
        h_hc = reg.compile_file("mtplx_hc_decode_fused.metal", "mtplx_hc_pre_mix", model_id="bench")
        h_post = reg.compile_file(
            "mtplx_hc_decode_fused.metal", "mtplx_hc_post_mix", model_id="bench"
        )
        builder.warm_builtin_kernels(model_id="bench")
        reg.set_serving_mode(True)

        W, C, H = 4, 8, 2560
        x_mx = mx.ones((W, C, H), dtype=mx.float16)
        w_pre = mx.ones((W, C), dtype=mx.float32) * 0.125
        gamma = mx.ones((H,), dtype=mx.float16)
        branch_in = mx.zeros((W, H), dtype=mx.float16)
        inv_rms = mx.zeros((W,), dtype=mx.float32)
        w_res = mx.ones((W, C, C), dtype=mx.float32) * 0.125
        w_post = mx.ones((W, C), dtype=mx.float32) * 0.125
        x_out = mx.zeros((W, C, H), dtype=mx.float16)
        mx.eval(x_mx, w_pre, gamma, branch_in, inv_rms, w_res, w_post, x_out)

        hc_desc = struct.pack("<IIIfIIII", W, C, H, 1e-6, 3, 0, 1, 0)
        cb0 = [
            {
                "pso_key": h_hc["cache_key"],
                "buffers": [
                    (0, x_mx, 0, 1),
                    (1, w_pre, 0, 1),
                    (2, gamma, 0, 1),
                    (3, branch_in, 0, 2),
                    (4, inv_rms, 0, 2),
                ],
                "inlines": [(5, hc_desc)],
                "grid": (W, 1, 1),
                "group": (256, 1, 1),
            }
        ]
        cb1 = [
            {
                "pso_key": h_post["cache_key"],
                "buffers": [
                    (0, x_mx, 0, 1),
                    (1, branch_in, 0, 1),
                    (2, w_res, 0, 1),
                    (3, w_post, 0, 1),
                    (4, x_out, 0, 2),
                ],
                "inlines": [(5, hc_desc)],
                "grid": (H // 32, W, 1),
                "group": (32, 1, 1),
            }
        ]
        slot_bytes = bytes(
            contracts.RoundSlotInput(slot_id=0, generation=1, width=W, capacity=64, offset=0).to_abi()
        )
        commit_bytes = bytes(
            contracts.DecisionCommit(slot_id=0, generation=1, path_row_indices=(0, 1)).to_abi()
        )

        # Warmup 5 iterations, measure 20 iterations
        samples = []
        for i in range(25):
            r = builder.execute_two_cb_round(slot_bytes, commit_bytes, cb0_steps=cb0, cb1_steps=cb1)
            assert r["error"] == ""
            assert r["status"] == int(contracts.FlightStatus.COMPLETED)
            if i >= 5:
                samples.append(r["timing"])

        assert reg.pipelines_created_while_serving() == 0
        med = lambda k: float(np.median([s[k] for s in samples])) / 1e3  # microseconds
        with capsys.disabled():
            print(
                f"\n[PROVISIONAL M5 Max Metal 2-CB Timing | 20 rounds | W={W} C={C} H={H}] "
                f"cb0_enc={med('cb0_encode_ns'):.1f}us "
                f"cb1_enc={med('cb1_encode_ns'):.1f}us "
                f"overlap_enc={med('overlap_encode_ns'):.1f}us "
                f"cb0_gpu={med('cb0_gpu_ns'):.1f}us "
                f"cb1_gpu={med('cb1_gpu_ns'):.1f}us "
                f"cb_gap={med('cb_gap_ns'):.1f}us "
                f"wall={med('wall_ns'):.1f}us "
                f"pipelines_while_serving={reg.pipelines_created_while_serving()}"
            )
        assert med("wall_ns") > 0.0
        assert med("cb0_gpu_ns") > 0.0
        assert med("cb1_gpu_ns") > 0.0
    finally:
        builder.close()
        reg.retire_model_pins("bench")


# ---------------------------------------------------------------------------
# 10. Zero Autorelease-Pool Leaks on Worker Threads (OBJC_DEBUG_MISSING_POOLS)
# ---------------------------------------------------------------------------


def test_v3_no_autorelease_leaks_on_worker_thread():
    env = dict(os.environ)
    env["OBJC_DEBUG_MISSING_POOLS"] = "YES"
    env["MTPLX_NATIVE_ENGINE_MODULE"] = str(Path(runtime.native_module().__file__).resolve())
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT), *[p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]]
    )
    script = """
import struct, threading
import mlx.core as mx
from mtplx.engine import contracts, runtime

err = []
def worker():
    try:
        mod = runtime.native_module()
        reg = mod.V3MetalRegistry("native/kernels/v3")
        b = mod.V3RoundBuilder(reg)
        b.warm_builtin_kernels(model_id="t")
        h = reg.compile_file("mtplx_hc_decode_fused.metal", "mtplx_hc_pre_mix", model_id="t")
        reg.set_serving_mode(True)
        probe = b.run_cross_queue_order_probe(10)
        assert probe["passed"]
        x = mx.ones((2, 4, 256), dtype=mx.float16)
        w = mx.ones((2, 4), dtype=mx.float32) * 0.25
        g = mx.ones((256,), dtype=mx.float16)
        out = mx.zeros((2, 256), dtype=mx.float16)
        ir = mx.zeros((2,), dtype=mx.float32)
        mx.eval(x, w, g, out, ir)
        desc = struct.pack("<IIIfIIII", 2, 4, 256, 1e-6, 3, 0, 1, 0)
        r = b.execute_two_cb_round(
            bytes(contracts.RoundSlotInput(slot_id=0, generation=1, width=2, capacity=8, offset=0).to_abi()),
            bytes(contracts.DecisionCommit(slot_id=0, generation=1, path_row_indices=(0, 1)).to_abi()),
            cb0_steps=[{
                "pso_key": h["cache_key"],
                "buffers": [(0, x, 0, 1), (1, w, 0, 1), (2, g, 0, 1), (3, out, 0, 2), (4, ir, 0, 2)],
                "inlines": [(5, desc)],
                "grid": (2, 1, 1),
                "group": (256, 1, 1),
            }],
        )
        assert r["error"] == ""
        b.close()
        reg.retire_model_pins("t")
    except BaseException as exc:
        err.append(exc)

t = threading.Thread(target=worker)
t.start()
t.join()
if err:
    raise err[0]
print("OK_NO_MISSING_POOLS")
"""
    done = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(REPO_ROOT),
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert "OK_NO_MISSING_POOLS" in done.stdout
    missing = [line for line in done.stderr.splitlines() if "MISSING POOLS" in line]
    assert not missing, f"{len(missing)} autorelease leaks:\n" + "\n".join(missing[:12])
