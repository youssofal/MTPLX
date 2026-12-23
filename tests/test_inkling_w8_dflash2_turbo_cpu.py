"""CPU-only unit, statistical exactness, and offline Metal 3.1 compilation tests for
W8-3 Turbo DFlash2 Drafter, Zero-Sync GPU Sampled Verify/Tree, Real-Temp Budget,
and Zero-TTFT First-Token Emission.

Runs strictly on CPU (`MLX_DEFAULT_DEVICE=cpu`) with ZERO GPU dispatches.
"""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.generation import PromptState
from mtplx.models.inkling import generation as inkling_generation
from mtplx.models.inkling.dflash2 import (
    AdaptiveTreeBudget,
    CandidateLattice,
    DFlash2Bridge,
    DFlash2Config,
    DFlash2Drafter,
    DraftLinear,
    DraftTree,
    TreeCalib,
    build_draft_tree,
    grouped_dynamic_conv,
    metal_sources_for_syntax_check,
    shape_target_probs,
    verify_tree_sampled,
)
from mtplx.models.inkling.dflash2 import bridge as dflash2_bridge
from mtplx.models.inkling.dflash2 import kernels as dflash2_kernels
from mtplx.models.inkling.dflash2 import model as dflash2_model
from mtplx.models.inkling.dflash2 import tree as dflash2_tree
from mtplx.models.inkling.precision import AffineWeight
from mtplx.sampling import SamplerConfig


@pytest.fixture(autouse=True)
def _force_cpu_device():
    """Pin MLX default device to CPU for every test so zero GPU dispatches occur."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _q9999(df: int) -> float:
    """Chi-square 0.9999 quantile (Wilson-Hilferty): false-alarm rate 1e-4."""
    z = 3.719
    return float(df * (1.0 - 2.0 / (9.0 * df) + z * math.sqrt(2.0 / (9.0 * df))) ** 3)


def _chi2(counts: np.ndarray, probs: np.ndarray, *, min_expected: float = 5.0) -> tuple[float, int]:
    c = np.asarray(counts, dtype=np.float64).reshape(-1)
    expected = np.asarray(probs, dtype=np.float64).reshape(-1) * float(c.sum())
    keep = expected >= min_expected
    obs = list(c[keep])
    exp = list(expected[keep])
    if np.any(~keep):
        pooled_exp = float(expected[~keep].sum())
        if pooled_exp > 0.0:
            obs.append(float(c[~keep].sum()))
            exp.append(pooled_exp)
    obs_arr = np.asarray(obs, dtype=np.float64)
    exp_arr = np.asarray(exp, dtype=np.float64)
    stat = float(((obs_arr - exp_arr) ** 2 / exp_arr).sum())
    return stat, max(1, len(obs_arr) - 1)


def _make_cfg(
    *,
    hidden: int = 128,
    num_layers: int = 3,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 32,
    intermediate: int = 256,
    vocab: int = 96,
    block_size: int = 8,
    sliding_window: int = 16,
    selector_rank: int = 32,
    selector_top_k: int = 8,
) -> DFlash2Config:
    return DFlash2Config.from_dict(
        {
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": hidden,
            "num_hidden_layers": num_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": head_dim,
            "intermediate_size": intermediate,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "sliding_window": sliding_window,
            "layer_types": ["sliding_attention"] * num_layers,
            "is_causal": False,
            "vocab_size": vocab,
            "num_target_layers": 48,
            "dflash_config": {
                "block_size": block_size,
                "mask_token_id": vocab - 1,
                "target_layer_ids": [5, 23, 41, 48],
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "selector_rank": selector_rank,
                "selector_top_k": selector_top_k,
                "final_logit_softcapping": 30.0,
                "selector_softcap_mode": "after_correction",
            },
        }
    )


def _make_weights(cfg: DFlash2Config, *, seed: int = 17, dtype=mx.bfloat16) -> dict[str, mx.array]:
    rng = np.random.default_rng(seed)

    def _w(shape, scale=0.06):
        return mx.array((rng.standard_normal(shape) * scale).astype(np.float32), dtype=dtype)

    h = cfg.hidden_size
    q_out = cfg.num_attention_heads * cfg.head_dim
    kv_out = cfg.num_key_value_heads * cfg.head_dim
    inter = cfg.intermediate_size
    groups = cfg.conv_groups
    ks = cfg.conv_kernel_size

    weights: dict[str, mx.array] = {
        "fc.weight": _w((h, len(cfg.target_layer_ids) * h)),
        "hidden_norm.weight": mx.ones((h,), dtype=dtype),
        "norm.weight": mx.ones((h,), dtype=dtype),
        "candidate_selector.hidden_projection.weight": _w((cfg.selector_rank, h)),
        "candidate_selector.predecessor_codebook": _w((cfg.vocab_size, cfg.selector_rank), 0.1),
        "candidate_selector.successor_codebook": _w((cfg.vocab_size, cfg.selector_rank), 0.1),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        weights[p + "input_layernorm.weight"] = mx.ones((h,), dtype=dtype)
        weights[p + "post_attention_layernorm.weight"] = mx.ones((h,), dtype=dtype)
        weights[p + "self_attn.q_proj.weight"] = _w((q_out, h))
        weights[p + "self_attn.k_proj.weight"] = _w((kv_out, h))
        weights[p + "self_attn.v_proj.weight"] = _w((kv_out, h))
        weights[p + "self_attn.o_proj.weight"] = _w((h, q_out))
        weights[p + "self_attn.q_norm.weight"] = mx.ones((cfg.head_dim,), dtype=dtype)
        weights[p + "self_attn.k_norm.weight"] = mx.ones((cfg.head_dim,), dtype=dtype)
        weights[p + "mlp.gate_proj.weight"] = _w((inter, h))
        weights[p + "mlp.up_proj.weight"] = _w((inter, h))
        weights[p + "mlp.down_proj.weight"] = _w((h, inter))
        weights[p + "attention_conv.base_kernel"] = _w((2, ks, h), 0.15)
        weights[p + "attention_conv.kernel_projection.weight"] = _w((2 * ks * groups, h))
        weights[p + "mlp_conv.base_kernel"] = _w((2, ks, h), 0.15)
        weights[p + "mlp_conv.kernel_projection.weight"] = _w((2 * ks * groups, h))
    return weights


# ---------------------------------------------------------------------------
# 1. Offline Metal 3.1 (-Wall -Werror) Compilation of ALL DFlash2 Kernels
# ---------------------------------------------------------------------------


def test_all_w8_dflash2_metal_kernels_compile_offline_wall_werror():
    """Compile every new & updated Metal shader in dflash2/kernels.py across bfloat16_t,
    half, and float under xcrun -sdk macosx metal -std=metal3.1 -Wall -Werror -c."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available")

    sources = metal_sources_for_syntax_check()
    required = {
        "dyn_conv",
        "dyn_conv_res",
        "swiglu",
        "qkv_prep",
        "ring_mask",
        "selector_edges",
        "tree_builder",
        "target_filter_stats",
        "tree_verify_draw",
        "accept_walk",
    }
    assert required.issubset(set(sources.keys()))

    preamble = "#include <metal_stdlib>\nusing namespace metal;\nusing bfloat16_t = bfloat;\n"
    dtypes = [("bf16", "bfloat16_t"), ("fp16", "half"), ("fp32", "float")]

    sigs = {
        "dyn_conv": """kernel void k_main(
            const device T* x [[buffer(0)]], const device T* dyn [[buffer(1)]],
            const device T* base [[buffer(2)]], device T* y [[buffer(3)]],
            uint3 thread_position_in_grid [[thread_position_in_grid]]) {""",
        "dyn_conv_res": """kernel void k_main(
            const device T* x [[buffer(0)]], const device T* dyn [[buffer(1)]],
            const device T* base [[buffer(2)]], const device T* res [[buffer(3)]],
            device T* y [[buffer(4)]],
            uint3 thread_position_in_grid [[thread_position_in_grid]]) {""",
        "swiglu": """kernel void k_main(
            const device T* gate_up [[buffer(0)]], device T* out [[buffer(1)]],
            uint3 thread_position_in_grid [[thread_position_in_grid]]) {""",
        "qkv_prep": """kernel void k_main(
            const device T* qkv [[buffer(0)]], const device T* q_norm [[buffer(1)]],
            const device T* k_norm [[buffer(2)]], const device int* offsets [[buffer(3)]],
            device T* q_out [[buffer(4)]], device T* k_out [[buffer(5)]],
            device T* v_out [[buffer(6)]],
            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {""",
        "ring_mask": """kernel void k_main(
            const device int* anchor_pos [[buffer(0)]], const device int* ctx_meta [[buffer(1)]],
            device T* mask_out [[buffer(2)]],
            uint3 thread_position_in_grid [[thread_position_in_grid]]) {""",
        "selector_edges": """kernel void k_main(
            const device int* cands [[buffer(0)]], const device float* unary [[buffer(1)]],
            const device T* h_proj [[buffer(2)]], const device T* pred_cb [[buffer(3)]],
            const device T* succ_cb [[buffer(4)]], const device int* anchor [[buffer(5)]],
            const device float* params [[buffer(6)]], device float* all_scores [[buffer(7)]],
            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {""",
        "tree_builder": """kernel void k_main(
            const device int* cands [[buffer(0)]], const device float* scores0 [[buffer(1)]],
            const device float* scores_edges [[buffer(2)]], const device int* copy_ids [[buffer(3)]],
            const device int* copy_lens [[buffer(4)]], const device float* calib_intercepts [[buffer(5)]],
            const device int* params_i [[buffer(6)]], const device float* params_f [[buffer(7)]],
            device int* out_tokens [[buffer(8)]], device int* out_parents [[buffer(9)]],
            device int* out_depths [[buffer(10)]], device uint* out_masks [[buffer(11)]],
            device int* out_hist_idx [[buffer(12)]], device float* out_next_q [[buffer(13)]],
            device float* out_draws [[buffer(14)]], device int* out_meta [[buffer(15)]],
            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {""",
        "target_filter_stats": """kernel void k_main(
            const device T* target_logits [[buffer(0)]], const device int* params_i [[buffer(1)]],
            const device float* params_f [[buffer(2)]], device float* filter_stats [[buffer(3)]],
            device int* filter_meta [[buffer(4)]],
            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
            uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {""",
        "tree_verify_draw": """kernel void k_main(
            const device T* target_logits [[buffer(0)]], const device float* filter_stats [[buffer(1)]],
            const device int* filter_meta [[buffer(2)]], const device int* child_toks [[buffer(3)]],
            const device int* child_rows [[buffer(4)]], const device int* child_is_copy [[buffer(5)]],
            const device int* child_counts [[buffer(6)]], const device int* cand_ids [[buffer(7)]],
            const device float* q_base [[buffer(8)]], const device int* cand_counts [[buffer(9)]],
            const device int* tree_depths [[buffer(10)]], const device int* params_i [[buffer(11)]],
            const device float* params_f [[buffer(12)]], device int* selected_next [[buffer(13)]],
            device int* selected_child_row [[buffer(14)]], device int* child_outcomes [[buffer(15)]],
            device float* child_q_out [[buffer(16)]],
            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
            uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {""",
        "accept_walk": """kernel void k_main(
            const device float* filter_stats [[buffer(0)]], const device int* selected_next [[buffer(1)]],
            const device int* selected_child_row [[buffer(2)]], const device int* params_i [[buffer(3)]],
            device int* packet [[buffer(4)]],
            uint3 thread_position_in_grid [[thread_position_in_grid]]) {""",
    }

    eps_bits = dflash2_kernels._float_to_u32_bits(1e-6)
    log_theta_bits = dflash2_kernels._float_to_u32_bits(math.log(10000.0))

    specs: dict[str, list[tuple[str, str]]] = {
        "dyn_conv": [
            (f"{dt_name}_s{st}_p{pk}", f"using T = {dt}; constant constexpr int B = 2; constant constexpr int L = 8; constant constexpr int H = 2304; constant constexpr int KS = 2; constant constexpr int GS = 16; constant constexpr int STAGE = {st}; constant constexpr int PACKED_DYN = {pk};")
            for dt_name, dt in dtypes
            for st, pk in ((0, 1), (1, 0))
        ],
        "dyn_conv_res": [
            (f"{dt_name}_s1_p1", f"using T = {dt}; constant constexpr int B = 2; constant constexpr int L = 8; constant constexpr int H = 2304; constant constexpr int KS = 2; constant constexpr int GS = 16; constant constexpr int STAGE = 1; constant constexpr int PACKED_DYN = 1;")
            for dt_name, dt in dtypes
        ],
        "swiglu": [
            (dt_name, f"using T = {dt}; constant constexpr int ROWS = 16; constant constexpr int INTER = 6912;")
            for dt_name, dt in dtypes
        ],
        "qkv_prep": [
            (f"{dt_name}_pb{pb}", f"using T = {dt}; constant constexpr int B = {2 if pb else 1}; constant constexpr int L = 8; constant constexpr int QH = 32; constant constexpr int KH = 8; constant constexpr int HD = 128; constant constexpr int EPS_BITS = {eps_bits}; constant constexpr int LOG_THETA_BITS = {log_theta_bits}; constant constexpr int PER_BATCH_OFF = {pb};")
            for dt_name, dt in dtypes
            for pb in (0, 1)
        ],
        "ring_mask": [
            (f"{dt_name}_pb{pb}", f"using T = {dt}; constant constexpr int B = {4 if pb else 1}; constant constexpr int Q_LEN = 8; constant constexpr int CAP = 2048; constant constexpr int WINDOW = 2048; constant constexpr int IS_SLIDING = 1; constant constexpr int PER_BATCH = {pb};")
            for dt_name, dt in dtypes
            for pb in (0, 1)
        ],
        "selector_edges": [
            (f"{dt_name}_ac{ac}", f"using T = {dt}; constant constexpr int M = 7; constant constexpr int K = 16; constant constexpr int R = 256; constant constexpr int AFTER_CORRECTION = {ac};")
            for dt_name, dt in dtypes
            for ac in (0, 1)
        ],
        "tree_builder": [
            ("b1_w16", "constant constexpr int B = 1; constant constexpr int M = 7; constant constexpr int K = 16; constant constexpr int MAX_W = 16; constant constexpr int MAX_COPY = 16; constant constexpr int MAX_D = 16;"),
            ("b4_w16", "constant constexpr int B = 4; constant constexpr int M = 7; constant constexpr int K = 16; constant constexpr int MAX_W = 16; constant constexpr int MAX_COPY = 8; constant constexpr int MAX_D = 16;"),
        ],
        "target_filter_stats": [
            (dt_name, f"using T = {dt}; constant constexpr int V = 201024;")
            for dt_name, dt in dtypes
        ],
        "tree_verify_draw": [
            (dt_name, f"using T = {dt}; constant constexpr int V = 201024; constant constexpr int MAX_C = 8; constant constexpr int MAX_K = 16;")
            for dt_name, dt in dtypes
        ],
        "accept_walk": [
            ("w16", "constant constexpr int MAX_W = 16;"),
            ("w32", "constant constexpr int MAX_W = 32;"),
        ],
    }

    compiled = 0
    with tempfile.TemporaryDirectory() as td:
        for name, variants in specs.items():
            hdr, body = sources[name]
            for variant, tmpl in variants:
                code = f"{preamble}\n{tmpl}\n{hdr}\n{sigs[name]}\n{body}\n}}\n"
                src_path = Path(td) / f"{name}_{variant}.metal"
                air_path = Path(td) / f"{name}_{variant}.air"
                src_path.write_text(code, encoding="utf-8")
                res = subprocess.run(
                    [
                        "xcrun",
                        "-sdk",
                        "macosx",
                        "metal",
                        "-std=metal3.1",
                        "-Wall",
                        "-Werror",
                        "-c",
                        str(src_path),
                        "-o",
                        str(air_path),
                    ],
                    capture_output=True,
                    text=True,
                )
                assert res.returncode == 0, f"Metal compile failed for {name}:{variant}:\n{res.stderr}"
                assert air_path.exists() and air_path.stat().st_size > 0
                compiled += 1
    assert compiled >= 30


# ---------------------------------------------------------------------------
# 2. Pure-CPU 30,000-Draw Statistical Exactness Proof of GPU Sampled Verify
# ---------------------------------------------------------------------------


def test_gpu_target_filter_stats_exact_parity_with_shape_target_probs():
    """Verify target_filter_stats_cpu_sim 4-scalar nucleus predicate matches shape_target_probs
    across temperature=0.8, top_p=0.95, min_p=0.05, top_k=40, ties, and non-finite errors."""
    rng = np.random.default_rng(20261130)
    vocab = 128

    for trial in range(25):
        logits = rng.normal(0.0, 2.0, size=vocab).astype(np.float32)
        if trial == 0:
            # Explicit multi-way ties at K-th cutoff boundary!
            logits[:15] = np.linspace(9.0, 6.0, 15, dtype=np.float32)
            for tid in (90, 50, 30, 110, 20, 70):
                logits[tid] = 4.0
        for temp, tk, tp, mp in (
            (0.8, 40, 0.95, 0.05),
            (0.8, 20, 0.95, 0.0),
            (1.0, 0, 0.95, 0.05),
            (0.7, 0, 1.0, 0.05),
            (0.9, 0, 1.0, 0.0),
            (0.8, 1, 0.95, 0.05),
        ):
            max_l, cut_val, cut_tid, z_nuc, _am, status = dflash2_kernels.target_filter_stats_cpu_sim(
                logits, temperature=temp, top_k=tk, top_p=tp, min_p=mp
            )
            assert status in (0, 2)
            want = shape_target_probs(
                logits.astype(np.float64), temperature=temp, top_p=tp, top_k=tk, min_p=mp
            )
            if status == 0:
                ids = np.arange(vocab, dtype=np.int32)
                inv_t = 1.0 / temp
                ex = np.exp((logits.astype(np.float64) - max_l) * inv_t)
                in_kp = (logits > cut_val) | ((logits == cut_val) & (ids <= cut_tid))
                in_nuc = in_kp & (ex >= mp) if mp > 0.0 else in_kp
                got = np.where(in_nuc, ex / z_nuc, 0.0)
                np.testing.assert_array_equal(got > 0.0, want > 0.0)
                np.testing.assert_allclose(got, want, atol=1e-6)

    bad = np.zeros(vocab, dtype=np.float32)
    bad[13] = float("nan")
    *_, bad_status = dflash2_kernels.target_filter_stats_cpu_sim(
        bad, temperature=0.8, top_k=40, top_p=0.95, min_p=0.05
    )
    assert bad_status == 1


def test_gpu_sampled_multi_child_verify_30k_draws_lossless_exactness():
    """30,000 simulated GPU sampled multi-child rejection draws at temperature=0.8,
    top_p=0.95, min_p=0.05, top_k=40 + hybrid copy-splice children proving 100% lossless
    target distribution preservation (max TV distance < 0.015 and chi-square pass!)."""
    rng = np.random.default_rng(883000)
    vocab = 96
    temp, top_p, min_p, top_k = 0.8, 0.95, 0.05, 40

    raw_logits = np.linspace(1.6, -5.0, vocab, dtype=np.float32) + rng.normal(0.0, 0.25, size=vocab).astype(np.float32)
    raw_logits = np.sort(raw_logits)[::-1].astype(np.float32)
    raw_logits[:12] += np.linspace(1.2, 0.15, 12, dtype=np.float32)
    p_exact = shape_target_probs(
        raw_logits.astype(np.float64),
        temperature=temp,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
    )
    active_support = np.flatnonzero(p_exact > 0.0)
    assert 6 <= active_support.size <= top_k

    # Mismatched draft law q_base spanning BOTH inside AND outside the target nucleus,
    # shaped with _shape_proposal_q to verify shaped proposals remain 100% unbiased!
    draft_scores = raw_logits[:16] + rng.normal(0.0, 1.0, size=16).astype(np.float32)
    cand_ids = np.array(
        list(range(0, 10)) + [45, 50, 55, 60, 70, 80], dtype=np.int32
    )  # 6 candidates strictly outside top_k=40 / min_p!
    q_base = dflash2_tree._shape_proposal_q(
        draft_scores, temperature=temp, top_p=top_p, top_k=top_k, min_p=min_p
    )
    assert float(q_base.sum()) == pytest.approx(1.0, abs=1e-12)
    pos_slots = np.flatnonzero(q_base > 0.0)
    n_stoch = min(3, int(pos_slots.size))

    # Vectorized Plackett-Luce without-replacement draws for 30,000 trials.
    num_draws = 30_000
    log_q = np.log(q_base[pos_slots])
    u_g = rng.uniform(1e-15, 1.0 - 1e-15, size=(num_draws, pos_slots.size))
    keys = log_q[None, :] - np.log(-np.log(u_g))
    top_slots = np.argsort(-keys, axis=1)[:, :n_stoch]
    all_stoch_toks = cand_ids[pos_slots[top_slots]]

    counts = np.zeros(vocab, dtype=np.int64)
    accepted_hits = 0
    for i in range(num_draws):
        ch_toks = all_stoch_toks[i].tolist()
        ch_copy = [False] * len(ch_toks)
        # Hybrid copy-splice child: in-nucleus token 1 on 1/3 of trials, out-of-nucleus 75 on 1/3!
        copy_tok = 1 if (i % 3 == 0) else (75 if (i % 3 == 1) else None)
        if copy_tok is not None and copy_tok not in ch_toks:
            ch_toks.append(copy_tok)
            ch_copy.append(True)
        acc_idx, tok_out = dflash2_kernels.verify_node_gpu_cpu_sim(
            raw_logits,
            child_tokens=ch_toks,
            child_is_copy=ch_copy,
            cand_ids=cand_ids.tolist(),
            q_base=q_base.tolist(),
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            is_stochastic=True,
            rng=rng,
        )
        if acc_idx is not None:
            accepted_hits += 1
        counts[tok_out] += 1

    # ZERO tokens outside exact target support may ever be emitted!
    assert int(counts[p_exact == 0.0].sum()) == 0
    assert accepted_hits > num_draws * 0.35

    emp_p = counts / float(num_draws)
    tvd = 0.5 * float(np.abs(emp_p - p_exact).sum())
    assert tvd < 0.015, f"30K GPU-verify TVD too high: {tvd:.5f}"

    stat, df = _chi2(counts, p_exact)
    bound = _q9999(df)
    assert stat < bound, f"30K GPU-verify chi2 failed: stat={stat:.2f}, df={df}, bound={bound:.2f}"


def test_gpu_verify_env_kill_switch_and_dispatch_fallback(monkeypatch):
    """Verify MTPLX_INKLING_DFLASH2_GPU_VERIFY default ON + =0 kill-switch + status handling."""
    monkeypatch.delenv(dflash2_bridge.GPU_VERIFY_ENV, raising=False)
    assert dflash2_bridge.gpu_verify_enabled() is True
    monkeypatch.setenv(dflash2_bridge.GPU_VERIFY_ENV, "0")
    assert dflash2_bridge.gpu_verify_enabled() is False
    monkeypatch.setenv(dflash2_bridge.GPU_VERIFY_ENV, "1")
    assert dflash2_bridge.gpu_verify_enabled() is True

    # Mock GPU dispatch path on CPU to verify packet decoding, TreeCalib outcomes,
    # status==1 non-finite error, and status==2 boundary fallback!
    tree = DraftTree(
        tokens=np.array([10, 20, 21, 30], dtype=np.int32),
        parents=np.array([-1, 0, 0, 1], dtype=np.int32),
        depths=np.array([0, 1, 1, 2], dtype=np.int32),
        ancestor_masks=np.array([1, 3, 5, 11], dtype=np.uint32),
        children_of=[[1, 2], [3], [], []],
        parent_candidates={0: np.array([20, 21], dtype=np.int32), 1: np.array([30, 31], dtype=np.int32)},
        parent_q_base={0: np.array([0.6, 0.4]), 1: np.array([0.7, 0.3])},
        node_q_cond=np.array([1.0, 0.6, 1.0, 0.7], dtype=np.float32),
        node_cal_prob=np.array([1.0, 0.6, 0.4, 0.7], dtype=np.float32),
        node_is_copy=np.array([False, False, False, False], dtype=bool),
        is_stochastic=True,
    )
    logits = mx.zeros((4, 64), dtype=mx.float32)

    fake_mx_gpu = SimpleNamespace(
        default_device=lambda: "gpu",
        gpu="gpu",
        metal=SimpleNamespace(is_available=lambda: True),
        array=mx.array,
        int32=mx.int32,
        float32=mx.float32,
        eval=mx.eval,
    )
    monkeypatch.setattr(dflash2_bridge, "mx", fake_mx_gpu)

    # 1. Status == 0: accepts child 1 (tok 20), rejects child 3 at row 1 -> bonus 42.
    def _fake_gpu_ok(*_a, **_k):
        pkt = mx.array([1, 0, 0, 1, -1, -1, 20, 42, -1, -1], dtype=mx.int32)
        ch_out = mx.array([[1, 0], [-1, 0], [0, 0], [0, 0]], dtype=mx.int32)
        ch_q = mx.array([[0.6, 0.0], [0.7, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=mx.float32)
        return pkt, ch_out, ch_q

    monkeypatch.setattr(dflash2_bridge, "verify_tree_sampled_gpu", _fake_gpu_ok)
    res = dflash2_bridge._verify_tree_gpu_dispatch(
        tree,
        logits,
        temperature=0.8,
        top_p=0.95,
        top_k=40,
        min_p=0.05,
        stop_token_ids=(),
        remaining=10,
        rng=np.random.default_rng(7),
        position=32,
        use_metal=True,
    )
    assert res is not None
    assert res.accepted_count == 1
    assert res.path_rows == [0, 1]
    assert res.emitted_tokens == [20, 42]
    assert len(res.node_outcomes) == 2
    assert res.node_outcomes[0][0] == 1 and res.node_outcomes[0][3] is True
    assert res.node_outcomes[1][0] == 3 and res.node_outcomes[1][3] is False

    # 2. Status == 2 (FP32 boundary ambiguity) -> cleanly returns None for FP64 fallback!
    monkeypatch.setattr(
        dflash2_bridge,
        "verify_tree_sampled_gpu",
        lambda *_a, **_k: (
            mx.array([0, 2, 0, -1, -1, -1, -1, -1, -1, -1], dtype=mx.int32),
            mx.zeros((4, 2), dtype=mx.int32),
            mx.zeros((4, 2), dtype=mx.float32),
        ),
    )
    assert (
        dflash2_bridge._verify_tree_gpu_dispatch(
            tree,
            logits,
            temperature=0.8,
            top_p=0.95,
            top_k=40,
            min_p=0.05,
            stop_token_ids=(),
            remaining=10,
            rng=np.random.default_rng(7),
            position=32,
            use_metal=True,
        )
        is None
    )

    # 3. Status == 1 (non-finite logits) -> raises ValueError!
    monkeypatch.setattr(
        dflash2_bridge,
        "verify_tree_sampled_gpu",
        lambda *_a, **_k: (
            mx.array([0, 1, 0, -1, -1, -1, -1, -1, -1, -1], dtype=mx.int32),
            mx.zeros((4, 2), dtype=mx.int32),
            mx.zeros((4, 2), dtype=mx.float32),
        ),
    )
    with pytest.raises(ValueError, match="non-finite"):
        dflash2_bridge._verify_tree_gpu_dispatch(
            tree,
            logits,
            temperature=0.8,
            top_p=0.95,
            top_k=40,
            min_p=0.05,
            stop_token_ids=(),
            remaining=10,
            rng=np.random.default_rng(7),
            position=32,
            use_metal=True,
        )


# ---------------------------------------------------------------------------
# 3. Joined QKV / Gate+Up Parity (Dense + Q8 AffineWeight), Fused Conv+Res,
#    Q8 Draft Head Engagement, and Batched draft_lattice_batch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quant_bits,dtype", [(None, mx.float32), (None, mx.bfloat16), (8, mx.bfloat16)])
def test_joined_qkv_and_gate_up_exact_parity_dense_and_q8(monkeypatch, quant_bits, dtype):
    """Verify MTPLX_INKLING_DFLASH2_JOINED_PROJ=1 matches =0 on both dense and Q8 g64
    drafters, leaves nbytes un-bloated, and handles pre-packed AffineWeight joins."""
    cfg = _make_cfg(hidden=128, num_layers=3, intermediate=256, vocab=96, block_size=6)
    base_weights = _make_weights(cfg, seed=401, dtype=dtype)
    rng = np.random.default_rng(402)
    embed_w = mx.array((rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.2).astype(np.float32), dtype=dtype)
    unembed = mx.array((rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.2).astype(np.float32), dtype=dtype)
    taps = [
        mx.array((rng.standard_normal((1, 10, cfg.hidden_size)) * 0.2).astype(np.float32), dtype=dtype)
        for _ in range(4)
    ]

    monkeypatch.setenv(dflash2_model.JOINED_PROJ_ENV, "1")
    assert dflash2_model.joined_proj_enabled() is True
    d_joined = DFlash2Drafter(cfg, dict(base_weights), quant_bits=quant_bits, quant_group_size=64)

    monkeypatch.setenv(dflash2_model.JOINED_PROJ_ENV, "0")
    assert dflash2_model.joined_proj_enabled() is False
    d_split = DFlash2Drafter(cfg, dict(base_weights), quant_bits=quant_bits, quant_group_size=64)

    # Joined drafter has qkv_proj / kv_proj / gate_up_proj AND zero-copy individual views,
    # with ZERO double-counting in nbytes!
    assert d_joined.nbytes == d_split.nbytes
    for layer in d_joined.layers:
        assert layer.qkv_proj is not None
        assert layer.kv_proj is not None
        assert layer.gate_up_proj is not None
        assert isinstance(layer.q_proj, DraftLinear)
        assert isinstance(layer.k_proj, DraftLinear)
        assert isinstance(layer.v_proj, DraftLinear)
        assert isinstance(layer.gate_proj, DraftLinear)
        assert isinstance(layer.up_proj, DraftLinear)
        if quant_bits == 8:
            assert layer.qkv_proj.is_quantized and layer.qkv_proj.bits == 8
            assert layer.gate_up_proj.is_quantized and layer.gate_up_proj.bits == 8
            assert layer.q_proj.is_quantized and layer.gate_proj.is_quantized
    for layer in d_split.layers:
        assert layer.qkv_proj is None and layer.gate_up_proj is None

    ctx_j = d_joined.make_cache()
    ctx_s = d_split.make_cache()
    d_joined.observe(taps, ctx_j, record_undo=False)
    d_split.observe(taps, ctx_s, record_undo=False)

    lat_j = d_joined.draft_lattice(lambda ids: embed_w[ids], unembed, 7, ctx_j, use_metal=False)
    lat_s = d_split.draft_lattice(lambda ids: embed_w[ids], unembed, 7, ctx_s, use_metal=False)
    mx.eval(
        lat_j["candidates"], lat_j["unary"], lat_j["scores0"], lat_j["scores_edges"],
        lat_s["candidates"], lat_s["unary"], lat_s["scores0"], lat_s["scores_edges"],
    )
    tol = 1e-4 if dtype == mx.float32 else 2e-2
    assert float(mx.max(mx.abs(lat_j["unary"] - lat_s["unary"])).item()) < tol
    assert float(mx.max(mx.abs(lat_j["scores0"] - lat_s["scores0"])).item()) < tol
    assert float(mx.max(mx.abs(lat_j["scores_edges"] - lat_s["scores_edges"])).item()) < tol

    # Also test DraftLinear.join on pre-packed AffineWeight Q8 g64 inputs directly!
    w1 = mx.array(rng.standard_normal((64, 128)).astype(np.float32), dtype=mx.bfloat16)
    w2 = mx.array(rng.standard_normal((64, 128)).astype(np.float32), dtype=mx.bfloat16)
    c1, s1, b1 = mx.quantize(w1, group_size=64, bits=8)
    c2, s2, b2 = mx.quantize(w2, group_size=64, bits=8)
    aw1 = AffineWeight(c1, s1, b1, bits=8, group_size=64)
    aw2 = AffineWeight(c2, s2, b2, bits=8, group_size=64)
    joined_aw, (v1, v2) = DraftLinear.join([aw1, aw2], bits=8, group_size=64, allow_join=True)
    assert joined_aw is not None and joined_aw.is_quantized
    x_probe = mx.array(rng.standard_normal((2, 5, 128)).astype(np.float32), dtype=mx.bfloat16)
    y_joined = joined_aw(x_probe)
    y_sep = mx.concatenate([aw1.product(x_probe), aw2.product(x_probe)], axis=-1)
    mx.eval(y_joined, y_sep, v1(x_probe), v2(x_probe))
    assert float(mx.max(mx.abs(y_joined.astype(mx.float32) - y_sep.astype(mx.float32))).item()) < 1e-2


def test_fused_dynamic_conv_stage_and_residual_add_parity():
    """Verify packed STAGE=0/1 grouped_dynamic_conv + fused residual add matches unpacked + add."""
    rng = np.random.default_rng(505)
    bsz, seq_len, hidden, ksize, gs = 3, 7, 64, 2, 16
    groups = hidden // gs

    for dt in (mx.float32, mx.bfloat16):
        x = mx.array(rng.normal(0.0, 0.5, size=(bsz, seq_len, hidden)).astype(np.float32), dtype=dt)
        res = mx.array(rng.normal(0.0, 0.5, size=(bsz, seq_len, hidden)).astype(np.float32), dtype=dt)
        dyn_all = mx.array(rng.normal(0.0, 0.3, size=(bsz, seq_len, 2, ksize, groups)).astype(np.float32), dtype=dt)
        base_all = mx.array(rng.normal(0.0, 0.4, size=(2, ksize, hidden)).astype(np.float32), dtype=dt)

        got0 = grouped_dynamic_conv(x, dyn_all, base_all, gs, stage=0, use_metal=False)
        ref0 = grouped_dynamic_conv(x, dyn_all[:, :, 0, :, :], base_all[0], gs, use_metal=False)
        got1 = grouped_dynamic_conv(x, dyn_all, base_all, gs, stage=1, residual=res, use_metal=False)
        ref1 = (res + grouped_dynamic_conv(x, dyn_all[:, :, 1, :, :], base_all[1], gs, use_metal=False)).astype(dt)
        mx.eval(got0, ref0, got1, ref1)
        assert bool(mx.array_equal(got0, ref0).item())
        assert bool(mx.array_equal(got1, ref1).item())


def test_q8_draft_head_engages_cleanly_and_batch_draft_lattice_matches_solo(monkeypatch):
    """Verify Q8 draft head engages automatically for BF16 target_unembed (zero target mutation,
    clean kill-switch) AND draft_lattice_batch(B=3) matches solo draft_lattice per lane."""
    monkeypatch.delenv(dflash2_model.DRAFT_HEAD_BITS_ENV, raising=False)
    monkeypatch.delenv("MTPLX_INKLING_DRAFT_HEAD_BITS", raising=False)
    monkeypatch.setenv(dflash2_model.JOINED_PROJ_ENV, "1")

    cfg = _make_cfg(hidden=128, num_layers=2, intermediate=256, vocab=96, block_size=6, sliding_window=12)
    weights = _make_weights(cfg, seed=601, dtype=mx.bfloat16)
    rng = np.random.default_rng(602)
    target_unembed = mx.array((rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
    target_copy = mx.array(target_unembed)

    # Default auto engages Q8 g64 draft_unembed cleanly!
    drafter = DFlash2Drafter(cfg, dict(weights), quant_bits=8, target_unembed=target_unembed)
    assert isinstance(drafter.draft_unembed, AffineWeight)
    assert drafter.draft_unembed.bits == 8 and drafter.draft_unembed.group_size == 64
    assert drafter.draft_head(target_unembed) is drafter.draft_unembed
    assert bool(mx.array_equal(target_unembed, target_copy).item())

    # Env kill-switch disables draft_unembed cleanly!
    monkeypatch.setenv(dflash2_model.DRAFT_HEAD_BITS_ENV, "0")
    drafter_off = DFlash2Drafter(cfg, dict(weights), quant_bits=8, target_unembed=target_unembed)
    assert drafter_off.draft_unembed is None
    assert drafter_off.draft_head(target_unembed) is target_unembed
    monkeypatch.delenv(dflash2_model.DRAFT_HEAD_BITS_ENV, raising=False)

    # Batched draft_lattice_batch (B=3 with partial, full, and wrapped rings!) vs solo draft_lattice!
    d_f32 = DFlash2Drafter(cfg, _make_weights(cfg, seed=603, dtype=mx.float32), quant_bits=None)
    embed_w = mx.array((rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.2).astype(np.float32))
    unembed_f32 = mx.array((rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.2).astype(np.float32))

    ctxs = [d_f32.make_cache(dtype=mx.float32) for _ in range(3)]
    # Lane 0: partial (stored=5), Lane 1: full unwrapped (stored=12), Lane 2: wrapped at pos 500!
    d_f32.observe([mx.array(rng.standard_normal((1, 5, cfg.hidden_size)).astype(np.float32) * 0.2) for _ in range(4)], ctxs[0], record_undo=False)
    d_f32.observe([mx.array(rng.standard_normal((1, 12, cfg.hidden_size)).astype(np.float32) * 0.2) for _ in range(4)], ctxs[1], record_undo=False)
    ctxs[2].advance_empty(500)
    d_f32.observe([mx.array(rng.standard_normal((1, 16, cfg.hidden_size)).astype(np.float32) * 0.2) for _ in range(4)], ctxs[2], record_undo=False)
    d_f32.observe([mx.array(rng.standard_normal((1, 4, cfg.hidden_size)).astype(np.float32) * 0.2) for _ in range(4)], ctxs[2], record_undo=False)
    assert ctxs[2].write_idx == 4 and ctxs[2].stored == 12

    anchors = [3, 19, 44]
    batched = d_f32.draft_lattice_batch(
        lambda ids: embed_w[ids], unembed_f32, anchors, ctxs, use_metal=False
    )
    mx.eval(batched["candidates"], batched["unary"], batched["scores0"], batched["scores_edges"])
    assert batched["candidates"].shape == (3, cfg.block_size - 1, cfg.selector_top_k)
    assert batched["scores0"].shape == (3, cfg.selector_top_k)

    for b in range(3):
        solo = d_f32.draft_lattice(
            lambda ids: embed_w[ids], unembed_f32, anchors[b], ctxs[b], use_metal=False
        )
        mx.eval(solo["candidates"], solo["unary"], solo["scores0"], solo["scores_edges"])
        assert bool(mx.array_equal(batched["candidates"][b], solo["candidates"]).item())
        assert float(mx.max(mx.abs(batched["unary"][b] - solo["unary"])).item()) < 1e-4
        assert float(mx.max(mx.abs(batched["scores0"][b] - solo["scores0"])).item()) < 1e-4
        assert float(mx.max(mx.abs(batched["scores_edges"][b] - solo["scores_edges"])).item()) < 1e-4


# ---------------------------------------------------------------------------
# 4. Real-Temp AdaptiveTreeBudget, (4,5,6,8,10,12,16,32) Buckets & Bucket-Fill
# ---------------------------------------------------------------------------


def test_real_temp_adaptive_budget_buckets_nax_tile16_and_bucket_fill():
    """Verify (4,5,6,8,10,12,16,32) default buckets, 16-row NAX global KV tile width,
    (4,6,8,12) calibration, and bucket-fill rule preventing W=5 starvation."""
    # 1. Default buckets are (4, 5, 6, 8, 10, 12, 16, 32).
    b_tiled = AdaptiveTreeBudget(max_width=16, nax=True, long_global_tiled=True)
    assert b_tiled._buckets == (4, 5, 6, 8, 10, 12, 16, 32)
    assert b_tiled.kv_tile_width == 16
    assert b_tiled.draft_cost_ms == pytest.approx(3.5)
    # W=6..8..16 stay inside 1 single NAX global KV pass!
    for w in range(1, 17):
        assert b_tiled.row_groups_for_width(w) == 1
    assert b_tiled.row_groups_for_width(32) == 2

    # 2. calibrate_from_buckets cleanly measures (4, 6, 8, 12).
    b_tiled.calibrate_from_buckets({4: 20.0, 6: 22.5, 8: 25.0, 12: 31.0})
    assert b_tiled._buckets == (4, 6, 8, 12, 16, 32)
    assert b_tiled._base_ms[4] == pytest.approx(20.0)
    assert b_tiled._base_ms[5] == pytest.approx(22.5)
    assert b_tiled._base_ms[6] == pytest.approx(22.5)
    assert b_tiled._base_ms[7] == pytest.approx(25.0)
    assert b_tiled._base_ms[8] == pytest.approx(25.0)
    assert b_tiled._base_ms[12] == pytest.approx(31.0)

    # 3. Bucket-fill rule: when W=5 rounds up to bucket 8, fill_bucket_width fills up to
    #    min(8, ctx_cap, remaining, tree.width) whenever positive marginal nodes exist!
    parents = np.array([-1, 0, 1, 2, 0, 4, 1, 0, 7, 8], dtype=np.int32)
    depths = np.array([0, 1, 2, 3, 1, 2, 2, 1, 2, 3], dtype=np.int32)
    masks = np.zeros(10, dtype=np.uint32)
    children_of: list[list[int]] = [[] for _ in range(10)]
    for i in range(10):
        p = int(parents[i])
        if i > 0:
            children_of[p].append(i)
        masks[i] = np.uint32(1 << i) | (masks[p] if p >= 0 else np.uint32(0))
    tree = DraftTree(
        tokens=np.arange(10, dtype=np.int32),
        parents=parents,
        depths=depths,
        ancestor_masks=masks,
        children_of=children_of,
        node_cal_prob=np.array([1.0, 0.55, 0.65, 0.60, 0.30, 0.55, 0.25, 0.12, 0.50, 0.45], dtype=np.float32),
        node_is_copy=np.zeros(10, dtype=bool),
    )

    b_coarse = AdaptiveTreeBudget(max_width=16, nax=True, long_global_tiled=True)
    b_coarse.calibrate_from_buckets({4: 22.0, 8: 28.0, 12: 36.0, 16: 45.0})
    assert b_coarse.fill_bucket_width(5, tree, context_len=2_048) == 8
    assert b_coarse.fill_bucket_width(5, tree, context_len=150_000) == 8
    assert b_coarse.fill_bucket_width(5, tree, context_len=2_048, remaining=6) == 6
    assert b_coarse.fill_bucket_width(1, tree, context_len=2_048) == 1

    # Also verify choose_width itself never starves W=5 when W=5..8 share bucket 8!
    w_16k = b_coarse.choose_width(tree, context_len=16_384)
    w_150k = b_coarse.choose_width(tree, context_len=150_000)
    assert w_16k == 8
    assert w_150k in (4, 8) and w_150k != 5


# ---------------------------------------------------------------------------
# 5. Zero-TTFT First-Token Emission Order in generation.py
# ---------------------------------------------------------------------------


def test_generation_emits_first_token_before_commit_ar_prompt_state_with_untouched_cache(monkeypatch):
    """Prove token_callback([token0]) is invoked BEFORE _commit_ar_prompt_state and
    dflash2.observe_committed while cache is still 100% untouched at prompt-end state."""
    vocab = 32
    prompt_ids = [1, 2, 3, 4]
    first_tok = 9
    second_tok = 11
    stop_tok = 29

    def _run_scenario(*, emit_first_tok: int, abort_after_first: bool, max_tokens: int):
        events: list[str] = []
        cache_snapshot_at_commit: list[int] = []
        cache_state = {"offset": len(prompt_ids), "mutated": False}

        first_logits = np.full((1, 1, vocab), -8.0, dtype=np.float32)
        first_logits[0, 0, emit_first_tok] = 8.0
        prompt_state = PromptState(
            trunk_cache=[SimpleNamespace(offset=len(prompt_ids), state=cache_state)],
            logits=mx.array(first_logits),
            hidden=mx.zeros((1, 2, 16), dtype=mx.float32),
            committed_mtp_cache=None,
            token_prefix=tuple(prompt_ids),
            cached_tokens=0,
            suffix_tokens=len(prompt_ids),
            cache_hit=False,
            cache_source="none",
            ssd_cache_hit=False,
            ssd_cached_tokens=0,
            ssd_restore_s=0.0,
            cache_restore_time_s=0.0,
            cache_miss_reason="cold",
            prompt_eval_time_s=0.02,
            restore_mode="cold",
            prefill_store_snapshot={},
            restore_served={},
        )

        monkeypatch.setattr(
            inkling_generation,
            "restore_or_prefill_prompt_state",
            lambda *_a, **_k: (events.append("prefill"), prompt_state)[1],
        )

        def _fake_commit_prompt(*_a, **_k):
            events.append("commit_prompt_state")
            cache_snapshot_at_commit.append(cache_state["offset"])
            assert cache_state["mutated"] is False, "cache was mutated before _commit_ar_prompt_state!"
            time.sleep(0.03)  # Simulate synchronous session-bank snapshot latency
            return {"committed": True}

        monkeypatch.setattr(inkling_generation, "_commit_ar_prompt_state", _fake_commit_prompt)

        class _MockDFlash2:
            capture_ids = (5, 23, 41, 48)
            max_tree_width = 8

            def make_context(self):
                return SimpleNamespace(
                    stored=0,
                    logical_len=0,
                    window=64,
                    missing_window_rows=0,
                    advance_empty=lambda _n: None,
                )

            def observe_committed(self, _taps, ctx, **_kw):
                events.append("dflash2_observe_committed")
                ctx.stored = 2
                ctx.logical_len = len(prompt_ids)

            def step(self, **_kw):
                events.append("decode_step")
                cache_state["offset"] += 1
                cache_state["mutated"] = True
                return SimpleNamespace(
                    emitted_tokens=[second_tok],
                    accepted_drafts=0,
                    tree_width=2,
                    proposed_nodes=1,
                    kept_rows=1,
                    stopped=False,
                    copy_spliced=False,
                    path_rows=[0],
                    draft_s=0.001,
                    verify_forward_s=0.002,
                    verify_s=0.003,
                    last_logits=mx.array(first_logits),
                    kept_captures=[],
                )

        rt = SimpleNamespace(
            drafter=None,
            dflash2=_MockDFlash2(),
            dflash2_verifier=SimpleNamespace(verify=lambda *_a, **_k: None, stats=lambda: {}, last_route="mock"),
            model=SimpleNamespace(config={"hidden_size": 4}, embed_tokens=None, unembed=None),
            tokenizer=SimpleNamespace(
                eos_token_id=stop_tok,
                eos_token_ids={stop_tok},
                decode=lambda ids, skip_special_tokens=False: " ".join(str(x) for x in ids),
                convert_tokens_to_ids=lambda _t: -1,
            ),
            trunk_entries=1,
            fast=None,
        )

        aborted = {"flag": False}
        streamed: list[list[int]] = []

        def _on_tokens(batch: list[int]) -> None:
            events.append(f"token_callback:{batch}")
            streamed.append(list(batch))
            if abort_after_first:
                aborted["flag"] = True

        out = inkling_generation.generate(
            rt,
            prompt_ids,
            max_tokens=max_tokens,
            sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            depth=None,
            seed=0,
            stop_token_ids={stop_tok},
            token_callback=_on_tokens,
            prefill_callback=None,
            session_bank=object(),
            session_id="sess-ttft",
            session_restore_mode="clone",
            session_template_hash=None,
            session_draft_head_identity=None,
            session_policy_fingerprint=None,
            capture_final_state=False,
            commit_prompt_state_to_bank=True,
            vision_splice=None,
            constraint=None,
            abort_check=lambda: aborted["flag"],
            first_token_logprobs_top_k=None,
            store_prefix_snapshot=False,
        )
        return out, events, streamed, cache_snapshot_at_commit

    # Scenario A: Normal 2-token generation -> token #1 fires STRICTLY before prompt commit & observe!
    out_a, events_a, streamed_a, snap_a = _run_scenario(
        emit_first_tok=first_tok, abort_after_first=False, max_tokens=2
    )
    assert out_a.tokens == [first_tok, second_tok]
    assert streamed_a == [[first_tok], [second_tok]]
    assert snap_a == [len(prompt_ids)]
    assert events_a.index(f"token_callback:[{first_tok}]") < events_a.index("commit_prompt_state")
    assert events_a.index(f"token_callback:[{first_tok}]") < events_a.index("dflash2_observe_committed")
    assert events_a.index("commit_prompt_state") < events_a.index("decode_step")
    assert out_a.stats.session_prompt_prefix_bank_commit == {"committed": True}
    # Artificial 30 ms sleep in _commit_ar_prompt_state must NOT inflate decode_elapsed_s or prompt_eval_time_s!
    assert out_a.stats.prompt_eval_time_s == pytest.approx(0.02)
    assert out_a.stats.decode_elapsed_s < 0.025
    assert out_a.stats.elapsed_s >= 0.03
    # Inkling includes the first draw in its timer, even with a block drafter.
    from mtplx.server.openai import _decode_timing

    assert _decode_timing(out_a.stats.to_dict())[0] == pytest.approx(out_a.stats.decode_tok_s)

    # Scenario B: Abort fires right after token #1 -> prompt state STILL committed cleanly, zero decode steps!
    out_b, events_b, streamed_b, snap_b = _run_scenario(
        emit_first_tok=first_tok, abort_after_first=True, max_tokens=5
    )
    assert out_b.tokens == [first_tok]
    assert out_b.stats.decode_tok_s == 0.0
    assert streamed_b == [[first_tok]]
    assert snap_b == [len(prompt_ids)]
    assert "commit_prompt_state" in events_b
    assert "decode_step" not in events_b

    # Scenario C: Token #1 is stop token -> prompt state STILL committed cleanly, zero decode steps!
    out_c, events_c, streamed_c, snap_c = _run_scenario(
        emit_first_tok=stop_tok, abort_after_first=False, max_tokens=5
    )
    assert out_c.tokens == [stop_tok]
    assert streamed_c == []
    assert snap_c == [len(prompt_ids)]
    assert "commit_prompt_state" in events_c
    assert "decode_step" not in events_c
