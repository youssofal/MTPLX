"""Pure-CPU unit, parity, offline Metal 3.1, and end-to-end contract tests for W8-5 batched DFlash2."""

from __future__ import annotations

from dataclasses import dataclass
import os
import shutil
import subprocess
import tempfile
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest

from mtplx.mtp_patch import MTPContract
from mtplx.models.inkling import batch_generation as bg
from mtplx.models.inkling import model as inkling_model
from mtplx.models.inkling import runtime as inkling_runtime
from mtplx.models.inkling.cache import (
    materialize_inkling_batch_cache,
    merge_inkling_caches,
)
from mtplx.models.inkling.dflash2 import (
    DFlash2Bridge,
    DFlash2Config,
    DFlash2Drafter,
    DraftTree,
    TreeCalib,
    compact_tree_kv_and_conv,
    tree_relative_bias,
    tree_short_conv,
)
from mtplx.models.inkling.dflash2.tree import TreeVerificationResult, _compute_ancestor_masks
from mtplx.models.inkling.fast import batch_kernels as bk
from mtplx.sampling import NonFiniteLogitsError, SamplerConfig

# Note: pin CPU via the autouse fixture below rather than at module import time so
# collecting this file never leaks mx.cpu as the default device into GPU test modules.


@pytest.fixture(autouse=True)
def _pin_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Tiny Synthetic Inkling 2 Mini + DFlash2 Builders (Pure CPU)
# ---------------------------------------------------------------------------


def _rand_mx(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    *,
    scale: float = 0.08,
    dtype=mx.float32,
) -> mx.array:
    return mx.array((rng.standard_normal(shape) * scale).astype(np.float32), dtype=dtype)


def _make_tiny_inkling_config(
    *,
    vocab: int = 64,
    hidden: int = 64,
    qh: int = 4,
    kh: int = 2,
    hd: int = 16,
    rel_dim: int = 4,
    rel_extent: int = 16,
    window: int = 8,
    num_experts: int = 4,
    top_k: int = 2,
    inter: int = 64,  # a multiple of 64: the library's sorted product on tensor units reads past the row otherwise
) -> dict:
    return {
        "model_type": "inkling2_loop",
        "text_config": {
            "vocab_size": vocab,
            "unpadded_vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": 4,
            "num_attention_heads": qh,
            "num_key_value_heads": kh,
            "head_dim": hd,
            "sliding_window_size": window,
            "local_layer_ids": [0, 2],
            "n_layers_per_attn_res_block": 2,
            "attn_res_normalize_values": True,
            "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 10.0,
            "rel_l2_clip_threshold": 10.0,
            "use_value_norm_no_gamma": True,
            "log_scaling_alpha": 0.1,
            "log_scaling_n_floor": 4,
            "sconv_kernel_size": 4,
            "num_experts": num_experts,
            "num_experts_per_tok": top_k,
            "route_scale": 1.0,
            "mlp_gate_softcap": 10.0,
            "mlp_up_softcap": 10.0,
            "final_logit_softcapping": 30.0,
            "loop_config": {"core_start": 1, "core_end": 3, "num_passes": 2},
            "rel_dim": rel_dim,
            "rel_extent": rel_extent,
            "inter": inter,
        },
        "mtp_config": {
            "target_layer_ids": [1, 3, 5, 6],
            "num_hidden_layers": 1,
            "local_layer_ids": [0],
            "hidden_size": hidden,
            "num_attention_heads": qh,
            "num_key_value_heads": kh,
            "head_dim": hd,
            "sliding_window_size": window,
            "sconv_kernel_size": 4,
            "num_nextn_predict_layers": 3,
        },
        "vision_config": {},
    }


def _make_tiny_inkling_model(seed: int = 17, *, dtype=mx.float32) -> tuple[inkling_model.Model, dict]:
    rng = np.random.default_rng(seed)
    full_cfg = _make_tiny_inkling_config()
    cfg = full_cfg["text_config"]
    h = cfg["hidden_size"]
    qh, kh, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    q_dim, kv_dim = qh * hd, kh * hd
    r_dim = qh * cfg["rel_dim"]
    rel_ext = cfg["rel_extent"]
    vocab = cfg["vocab_size"]
    sconv = cfg["sconv_kernel_size"]
    ne, inter = cfg["num_experts"], cfg["inter"]
    ctrl_rank = 16

    weights: dict[str, mx.array] = {
        "embed.weight": _rand_mx(rng, (vocab, h), scale=0.25, dtype=dtype),
        "embed_norm.weight": mx.ones((h,), dtype=dtype),
        "norm.weight": mx.ones((h,), dtype=dtype),
        "unembed.weight": _rand_mx(rng, (vocab, h), scale=0.25, dtype=dtype),
        "attn_res.output_query": _rand_mx(rng, (1, h), scale=0.1, dtype=mx.float32),
        "middle_cycle_cross_pass_queries": _rand_mx(rng, (2, 2, h), scale=0.1, dtype=mx.float32),
        "middle_cycle_cross_pass_kv_queries": _rand_mx(rng, (2, 2, h), scale=0.1, dtype=mx.float32),
    }

    for idx in range(cfg["num_hidden_layers"]):
        sliding = idx in cfg["local_layer_ids"]
        stem = f"layers.{idx}."
        if idx > 0:
            weights[f"attn_res.attn_queries.{idx - 1}"] = _rand_mx(
                rng, (1 if sliding else 3, h), scale=0.1, dtype=mx.float32
            )
        weights[f"attn_res.mlp_queries.{idx}"] = _rand_mx(rng, (1, h), scale=0.1, dtype=mx.float32)
        if sliding:
            weights[stem + "attn_norm.weight"] = mx.ones((h,), dtype=dtype)
        else:
            for tag in ("q", "k", "v"):
                weights[stem + f"{tag}_input_norm.weight"] = mx.ones((h,), dtype=dtype)
        weights[stem + "mlp_norm.weight"] = mx.ones((h,), dtype=dtype)

        astem = stem + "attn."
        weights[astem + "wq_du.weight"] = _rand_mx(rng, (q_dim, h), scale=0.12, dtype=dtype)
        weights[astem + "wk_dv.weight"] = _rand_mx(rng, (kv_dim, h), scale=0.12, dtype=dtype)
        weights[astem + "wv_dv.weight"] = _rand_mx(rng, (kv_dim, h), scale=0.12, dtype=dtype)
        weights[astem + "wr_du.weight"] = _rand_mx(rng, (r_dim, h), scale=0.12, dtype=dtype)
        weights[astem + "attn_sink_proj.weight"] = _rand_mx(rng, (qh, h), scale=0.1, dtype=dtype)
        weights[astem + "gate_attn.weight"] = _rand_mx(rng, (q_dim, h), scale=0.12, dtype=dtype)
        weights[astem + "wo_ud.weight"] = _rand_mx(rng, (h, q_dim), scale=0.12, dtype=dtype)
        weights[astem + "q_l2_clip.scale"] = mx.ones((qh, hd), dtype=mx.float32)
        weights[astem + "rel_l2_clip.scale"] = mx.ones((qh, cfg["rel_dim"]), dtype=mx.float32)
        weights[astem + "rel_logits_proj.proj"] = _rand_mx(
            rng, (cfg["rel_dim"], rel_ext), scale=0.1, dtype=dtype
        )

        for cname in ("k_sconv", "v_sconv"):
            if sliding:
                weights[astem + f"{cname}.weight"] = _rand_mx(
                    rng, (kv_dim, 1, sconv), scale=0.1, dtype=mx.float32
                )
            else:
                weights[astem + f"{cname}.static_w"] = _rand_mx(
                    rng, (sconv, kv_dim), scale=0.1, dtype=mx.float32
                )
                weights[astem + f"{cname}.weight_proj"] = _rand_mx(
                    rng, (kh * sconv, h), scale=0.1, dtype=dtype
                )

        weights[stem + "attn_sconv.weight"] = _rand_mx(rng, (h, 1, sconv), scale=0.1, dtype=mx.float32)
        weights[stem + "mlp_sconv.weight"] = _rand_mx(rng, (h, 1, sconv), scale=0.1, dtype=mx.float32)

        weights[stem + "mlp.gate.weight"] = _rand_mx(rng, (ne, h), scale=0.1, dtype=mx.float32)
        weights[stem + "mlp.gate.bias"] = mx.zeros((ne,), dtype=mx.float32)
        w13_dense = _rand_mx(rng, (ne, 2 * inter, h), scale=0.12, dtype=mx.float32)
        w2_dense = _rand_mx(rng, (ne, h, inter), scale=0.12, dtype=mx.float32)
        c13, s13, b13 = mx.quantize(w13_dense, group_size=32, bits=8)
        c2, s2, b2 = mx.quantize(w2_dense, group_size=32, bits=8)
        weights[stem + "mlp.experts.w13_weight"] = inkling_model.AffineWeight(
            c13, s13, b13, bits=8, group_size=32
        )
        weights[stem + "mlp.experts.w2_weight"] = inkling_model.AffineWeight(
            c2, s2, b2, bits=8, group_size=32
        )

        if 1 <= idx < 3:
            for ctag in ("attn", "k", "v", "mlp"):
                weights[stem + f"controllers.{ctag}.down_weight"] = _rand_mx(
                    rng, (ctrl_rank, 2 * h), scale=0.1, dtype=dtype
                )
                weights[stem + f"controllers.{ctag}.forget_weight"] = _rand_mx(
                    rng, (h, ctrl_rank), scale=0.1, dtype=dtype
                )
                weights[stem + f"controllers.{ctag}.gain_weight"] = _rand_mx(
                    rng, (h, ctrl_rank), scale=0.1, dtype=dtype
                )

    modes = ["mxfp8"] * cfg["num_hidden_layers"]
    model = inkling_model.Model(full_cfg, weights, modes)
    mx.eval(model.parameters())
    return model, full_cfg


def _make_tiny_dflash2_drafter(
    target_cfg: dict,
    *,
    seed: int = 29,
    block_size: int = 8,
    sliding_window: int = 12,
    quant_bits: int | None = None,
    dtype=mx.float32,
) -> DFlash2Drafter:
    rng = np.random.default_rng(seed)
    h = int(target_cfg["hidden_size"])
    qh = int(target_cfg["num_attention_heads"])
    kh = int(target_cfg["num_key_value_heads"])
    hd = int(target_cfg["head_dim"])
    vocab = int(target_cfg["vocab_size"])
    inter = 96
    sel_rank = 16
    conv_gs = 16
    conv_ks = 2
    raw_cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "dflash2",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": 2,
        "num_attention_heads": qh,
        "num_key_value_heads": kh,
        "head_dim": hd,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "sliding_window": sliding_window,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "is_causal": False,
        "num_target_layers": 6,
        "dflash_config": {
            "block_size": block_size,
            "mask_token_id": vocab - 1,
            "target_layer_ids": [1, 3, 5, 6],
            "conv_group_size": conv_gs,
            "conv_kernel_size": conv_ks,
            "selector_rank": sel_rank,
            "selector_top_k": 8,
            "final_logit_softcapping": 30.0,
            "selector_softcap_mode": "after_correction",
        },
    }
    cfg = DFlash2Config.from_dict(raw_cfg)
    groups = cfg.conv_groups
    weights: dict[str, mx.array] = {
        "fc.weight": _rand_mx(rng, (h, 4 * h), scale=0.08, dtype=dtype),
        "hidden_norm.weight": mx.ones((h,), dtype=dtype),
        "norm.weight": mx.ones((h,), dtype=dtype),
        "candidate_selector.hidden_projection.weight": _rand_mx(rng, (sel_rank, h), scale=0.1, dtype=dtype),
        "candidate_selector.predecessor_codebook": _rand_mx(rng, (vocab, sel_rank), scale=0.1, dtype=dtype),
        "candidate_selector.successor_codebook": _rand_mx(rng, (vocab, sel_rank), scale=0.1, dtype=dtype),
    }
    for li in range(cfg.num_hidden_layers):
        p = f"layers.{li}."
        weights[p + "input_layernorm.weight"] = mx.ones((h,), dtype=dtype)
        weights[p + "post_attention_layernorm.weight"] = mx.ones((h,), dtype=dtype)
        weights[p + "self_attn.q_proj.weight"] = _rand_mx(rng, (qh * hd, h), scale=0.1, dtype=dtype)
        weights[p + "self_attn.k_proj.weight"] = _rand_mx(rng, (kh * hd, h), scale=0.1, dtype=dtype)
        weights[p + "self_attn.v_proj.weight"] = _rand_mx(rng, (kh * hd, h), scale=0.1, dtype=dtype)
        weights[p + "self_attn.o_proj.weight"] = _rand_mx(rng, (h, qh * hd), scale=0.1, dtype=dtype)
        weights[p + "self_attn.q_norm.weight"] = mx.ones((hd,), dtype=dtype)
        weights[p + "self_attn.k_norm.weight"] = mx.ones((hd,), dtype=dtype)
        weights[p + "mlp.gate_proj.weight"] = _rand_mx(rng, (inter, h), scale=0.1, dtype=dtype)
        weights[p + "mlp.up_proj.weight"] = _rand_mx(rng, (inter, h), scale=0.1, dtype=dtype)
        weights[p + "mlp.down_proj.weight"] = _rand_mx(rng, (h, inter), scale=0.1, dtype=dtype)
        weights[p + "attention_conv.base_kernel"] = _rand_mx(rng, (2, conv_ks, h), scale=0.15, dtype=dtype)
        weights[p + "attention_conv.kernel_projection.weight"] = _rand_mx(
            rng, (2 * conv_ks * groups, h), scale=0.08, dtype=dtype
        )
        weights[p + "mlp_conv.base_kernel"] = _rand_mx(rng, (2, conv_ks, h), scale=0.15, dtype=dtype)
        weights[p + "mlp_conv.kernel_projection.weight"] = _rand_mx(
            rng, (2 * conv_ks * groups, h), scale=0.08, dtype=dtype
        )

    drafter = DFlash2Drafter(cfg, dict(weights), quant_bits=quant_bits)
    mx.eval(drafter.parameters())
    return drafter


def _make_tree(tokens: list[int], parents: list[int]) -> DraftTree:
    w = len(tokens)
    p_arr = np.array(parents, dtype=np.int32)
    depths = np.zeros(w, dtype=np.int32)
    children: list[list[int]] = [[] for _ in range(w)]
    for i in range(1, w):
        depths[i] = depths[parents[i]] + 1
        children[parents[i]].append(i)
    return DraftTree(
        tokens=np.array(tokens, dtype=np.int32),
        parents=p_arr,
        depths=depths,
        ancestor_masks=_compute_ancestor_masks(p_arr),
        children_of=children,
        node_q_cond=np.ones(w, dtype=np.float32),
        node_cal_prob=np.full(w, 0.8, dtype=np.float32),
        node_is_copy=np.zeros(w, dtype=bool),
        is_stochastic=False,
    )


class _StubTokenizer:
    eos_token_id = 0
    eos_token_ids = {0}
    inkling_protocol = True

    def convert_tokens_to_ids(self, _tok: str) -> int:
        return -1

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(int(t)) for t in ids)


class _StubBundledDrafter:
    """Minimal bundled-DSpark stub for testing fallback / kill-switch routing."""

    def __init__(self, width: int = 4, vocab: int = 64):
        self.width = width
        self.vocab = vocab
        self.propose_batch_calls = 0
        self.observe_batch_calls = 0

    def make_cache(self):
        return []

    def observe(self, _features, _cache):
        return None

    def observe_batch(self, _features, _caches, _kept, _total):
        self.observe_batch_calls += 1

    def propose_batch(self, _model, anchors, _caches, depth, select_tokens=None):
        self.propose_batch_calls += 1
        B = int(anchors.shape[0])
        a_list = [int(x) for x in anchors.tolist()]
        rows = [[(a + i + 1) % self.vocab for i in range(int(depth))] for a in a_list]
        return mx.array(rows, dtype=mx.int32)


class _TinyInklingRuntime:
    """Lightweight InklingRuntime-compatible harness backed by real Model + DFlash2Bridge."""

    def __init__(
        self,
        model: inkling_model.Model,
        dflash2: DFlash2Bridge | None,
        *,
        drafter: _StubBundledDrafter | None = None,
        with_tokenizer: bool = True,
    ):
        self.model = model
        self.dflash2 = dflash2
        self.drafter = drafter
        self.contract = MTPContract()
        self.mtp_enabled = True
        self.tokenizer = _StubTokenizer() if with_tokenizer else None
        self.trunk_entries = 2 * len(model.visit_order)
        self.verify_batch_calls = 0

    def make_cache(self):
        return self.model.make_cache()

    def forward_ar(
        self,
        input_ids: mx.array,
        cache=None,
        *,
        return_hidden: bool = False,
        input_embeddings=None,
        emit_logits: bool = True,
        logits_keep: int | None = None,
        hidden_variant=None,
    ):
        if cache is None:
            cache = self.make_cache()
        obs = inkling_runtime._dflash2_prefill_observer.get()
        pre_offset = int(cache[0].offset) if cache else 0
        want_caps = bool(return_hidden or (obs is not None and self.dflash2 is not None))
        cap_ids = self.model.capture_ids if want_caps else ()
        hidden, captures = self.model.forward(input_ids, cache, input_embeddings, cap_ids)
        if obs is not None and self.dflash2 is not None and captures:
            inkling_runtime._feed_dflash2_observer(self.dflash2, obs, captures, pre_offset)
        tail = hidden if logits_keep is None else hidden[:, -max(1, logits_keep) :]
        logits = self.model.head(tail) if emit_logits else None
        if return_hidden:
            return logits, mx.concatenate(captures, axis=-1)
        return logits

    def verify_batch(self, blocks: mx.array, batch_cache: list):
        self.verify_batch_calls += 1
        B, W = int(blocks.shape[0]), int(blocks.shape[1])
        logits, features, pending = bk.batch_verify_step(
            self.model, blocks, batch_cache, capture_ids=(), use_metal=False
        )
        return logits, features, pending

    def commit_batch(self, batch_cache: list, features, pending, kept_by_row, _total):
        bk.batch_commit_step(
            batch_cache,
            features,
            pending,
            kept_by_row,
            drafter=self.drafter,
            trunk_entries=self.trunk_entries,
            use_metal=False,
        )


def _reference_greedy_ar(model: inkling_model.Model, prompt_ids: list[int], max_tokens: int, stop: set[int]) -> list[int]:
    cache = model.make_cache()
    hidden, _ = model.forward(mx.array([prompt_ids], dtype=mx.int32), cache, None, ())
    logits = model.head(hidden[:, -1:])
    mx.eval(logits)
    out: list[int] = []
    if max_tokens <= 0:
        return out
    tok = int(mx.argmax(logits[0, 0]).item())
    out.append(tok)
    if tok in stop:
        return out
    while len(out) < max_tokens:
        h_step, _ = model.forward(mx.array([[out[-1]]], dtype=mx.int32), cache, None, ())
        lg = model.head(h_step)
        mx.eval(lg)
        tok = int(mx.argmax(lg[0, 0]).item())
        out.append(tok)
        if tok in stop:
            break
    return out


# ---------------------------------------------------------------------------
# 1. Offline Metal 3.1 Compilation Gate (ZERO GPU Execution)
# ---------------------------------------------------------------------------


def test_all_batch_tree_metal_shaders_compile_metal31_offline():
    """Every Metal shader in batch_kernels.all_metal_shaders() compiles cleanly with -Wall -Werror."""
    xcrun = shutil.which("xcrun")
    if xcrun is None:
        pytest.skip("xcrun not available on host")
    shaders = bk.all_metal_shaders()
    names = {name for name, _ in shaders}
    required_tree_shaders = {
        "mtplx_inkling_batch_tree_short_conv",
        "mtplx_inkling_batch_tree_short_conv_res",
        "mtplx_inkling_batch_tree_heads",
        "mtplx_inkling_batch_tree_rel_attend_single",
        "mtplx_inkling_batch_tree_rel_attend_splitk",
        "mtplx_inkling_batch_tree_expert_combine_conv_nvfp4",
        "mtplx_inkling_batch_tree_expert_combine_conv_mxfp8",
        "mtplx_inkling_batch_tree_expert_combine_conv_rows_nvfp4",
        "mtplx_inkling_batch_tree_expert_combine_conv_rows_mxfp8",
        "mtplx_inkling_batch_tree_rollback_conv",
        "mtplx_inkling_batch_tree_rollback_conv_pair",
        "mtplx_inkling_batch_tree_project_dense",
        "mtplx_inkling_batch_tree_project_affine",
        "mtplx_inkling_batch_tree_attn_output",
    }
    missing = required_tree_shaders - names
    assert not missing, f"Missing expected tree Metal shaders: {sorted(missing)}"

    with tempfile.TemporaryDirectory() as tmpdir:
        for name, src in shaders:
            metal_path = os.path.join(tmpdir, f"{name}.metal")
            air_path = os.path.join(tmpdir, f"{name}.air")
            with open(metal_path, "w", encoding="utf-8") as fh:
                fh.write(src)
            proc = subprocess.run(
                [xcrun, "-sdk", "macosx", "metal", "-std=metal3.1", "-Wall", "-Werror", "-c", metal_path, "-o", air_path],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, (
                f"Metal 3.1 compile failed for {name}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
            assert os.path.exists(air_path) and os.path.getsize(air_path) > 0


# ---------------------------------------------------------------------------
# 2. Tree Kernel & Multi-Round Commit/Rollback Parity (Pure CPU)
# ---------------------------------------------------------------------------


def test_batch_tree_primitives_exact_parity_against_solo_tree_ops():
    """batch_tree_short_conv, batch_tree_heads, batch_tree_rel_attend, batch_tree_rollback_conv match solo ops."""
    model, _ = _make_tiny_inkling_model(seed=101)
    rng = np.random.default_rng(102)
    B, W = 3, 5
    trees = [
        _make_tree([1, 2, 3, 4, 5], [-1, 0, 1, 0, 3]),      # branching: 0->1->2, 0->3->4
        _make_tree([6, 7, 8, 9, 10], [-1, 0, 0, 0, 2]),     # 3-way fanout + child on 2
        _make_tree([11, 12, 13], [-1, 0, 1]),               # shorter width (padded to W=5)
    ]
    ids, anc_masks, depths, hist_idx, W_pad, widths = bk._pack_batch_trees(trees, 4)
    assert W_pad == W and widths == (5, 5, 3)

    # 2a. Static & dynamic batch_tree_short_conv vs solo tree_short_conv
    for layer_idx in (0, 1):
        layer = model.layers[layer_idx]
        conv = layer.convs[0]
        C = int(conv.weight.shape[1])
        x = _rand_mx(rng, (B, W, C), scale=0.3)
        prev = _rand_mx(rng, (B, 3, C), scale=0.3)
        drive = _rand_mx(rng, (B, W, int(layer.q.shape[1])), scale=0.2) if conv.dynamic is not None else None
        change = (drive @ conv.dynamic.T) if drive is not None else None
        got = bk.batch_tree_short_conv(x, prev, conv.weight, hist_idx, change, use_metal=False)
        for b, tree in enumerate(trees):
            tw = tree.width
            want, _ = tree_short_conv(
                x[b : b + 1, :tw],
                prev[b : b + 1],
                conv.weight,
                tree,
                dynamic_weight=conv.dynamic,
                drive=drive[b : b + 1, :tw] if drive is not None else None,
            )
            np.testing.assert_allclose(np.asarray(got[b, :tw]), np.asarray(want[0]), atol=1e-5, rtol=1e-5)

    # 2b. batch_tree_rel_attend vs solo tree_relative_bias + SDPA + sigmoid(gate)
    qh, kh, hd, ext = 4, 2, 16, 16
    cap, window = 8, 8
    q = _rand_mx(rng, (B, W, qh, hd), scale=0.3)
    kc = _rand_mx(rng, (B, kh, cap, hd), scale=0.3)
    vc = _rand_mx(rng, (B, kh, cap, hd), scale=0.3)
    kr = _rand_mx(rng, (B, kh, W, hd), scale=0.3)
    vr = _rand_mx(rng, (B, kh, W, hd), scale=0.3)
    prof = _rand_mx(rng, (B, W, qh, ext), scale=0.2)
    sink = _rand_mx(rng, (B, W, qh), scale=0.2)
    gate = _rand_mx(rng, (B, W, qh * hd), scale=0.3)
    hist_start = [5, 0, 3]  # row 0 wraps around ring!
    hist_count = [7, 4, 8]
    got_hg = bk.batch_tree_rel_attend(
        q, kc, vc, kr, vr, prof, sink, gate,
        hist_start, hist_count, anc_masks, depths,
        window=window, use_metal=False,
    )
    for b, tree in enumerate(trees):
        tw = tree.width
        cnt = hist_count[b]
        slots = (mx.arange(cnt, dtype=mx.int32) + hist_start[b]) % cap
        k_hist = mx.take(kc[b : b + 1], slots, axis=2)
        v_hist = mx.take(vc[b : b + 1], slots, axis=2)
        zero = mx.zeros((1, kh, 1, hd), dtype=mx.float32)
        k_aug = mx.concatenate([k_hist, kr[b : b + 1, :, :tw, :], zero], axis=2)
        v_aug = mx.concatenate([v_hist, vr[b : b + 1, :, :tw, :], zero], axis=2)
        bias = tree_relative_bias(prof[b : b + 1, :tw], sink[b : b + 1, :tw], cnt, tree, window)
        part = mx.fast.scaled_dot_product_attention(
            q[b : b + 1, :tw].transpose(0, 2, 1, 3), k_aug, v_aug, scale=hd**-0.5, mask=bias
        )
        hb = part.transpose(0, 2, 1, 3).reshape(1, tw, qh * hd)
        want_hg = hb * mx.sigmoid(gate[b : b + 1, :tw])
        np.testing.assert_allclose(np.asarray(got_hg[b, :tw]), np.asarray(want_hg[0]), atol=1e-5, rtol=1e-5)

    # 2c. batch_tree_rollback_conv with arbitrary non-linear path_rows
    keep = 3
    widths_c = [8, 8, 12, 12]
    prevs = [_rand_mx(rng, (B, keep, wc)) for wc in widths_c]
    taps = tuple(_rand_mx(rng, (B, W, wc)) for wc in widths_c)
    paths = [[0, 3, 4], [0, 2], [0]]
    tail_src = mx.array(
        [(list(range(keep)) + [keep + r for r in p])[-keep:] for p in paths], dtype=mx.int32
    )
    rolled = bk.batch_tree_rollback_conv(prevs, taps, tail_src, keep, use_metal=False)
    for s_idx, (p, t, out_s) in enumerate(zip(prevs, taps, rolled)):
        full = mx.concatenate([p, t], axis=1)
        for b, path in enumerate(paths):
            expected_idx = (list(range(keep)) + [keep + r for r in path])[-keep:]
            want_b = full[b, mx.array(expected_idx, dtype=mx.int32), :]
            np.testing.assert_allclose(np.asarray(out_s[b]), np.asarray(want_b), atol=1e-6)


def test_batch_tree_verify_and_nonlinear_commit_match_serial_ar_and_solo_tree():
    """Multi-round batch_tree_verify_step + non-linear path_rows commit matches fresh AR & ContextKv."""
    model, full_cfg = _make_tiny_inkling_model(seed=201)
    drafter = _make_tiny_dflash2_drafter(full_cfg["text_config"], seed=202, sliding_window=12)
    dflash2 = DFlash2Bridge(drafter, max_tree_width=8, nax=False)

    prompts = [
        [3, 5, 7, 9, 11, 13, 15, 17, 19],  # len 9 > sliding_window=8 (tests ring wrap!)
        [2, 4, 6, 8],                       # len 4 < sliding_window
        [1, 10, 20, 30, 40, 50],            # len 6
        [12, 14, 16, 18, 20, 22, 24],       # len 7
    ]
    solo_caches = []
    solo_ctxs = []
    batch_ctxs = []
    for p in prompts:
        c_solo = model.make_cache()
        _, caps = model.forward(mx.array([p], dtype=mx.int32), c_solo, None, model.capture_ids)
        solo_caches.append(c_solo)
        ctx_s = dflash2.make_context()
        dflash2.observe_committed(caps, ctx_s, record_undo=False)
        solo_ctxs.append(ctx_s)
        ctx_b = dflash2.make_context()
        dflash2.observe_committed(caps, ctx_b, record_undo=False)
        batch_ctxs.append(ctx_b)

    batch_cache = merge_inkling_caches(solo_caches)

    # Round 1: heterogeneous branching trees with non-linear winning path_rows!
    round_specs = [
        (
            [
                _make_tree([21, 22, 23, 24, 25, 26], [-1, 0, 1, 0, 3, 4]),  # win branch [0, 3, 4, 5]
                _make_tree([31, 32, 33, 34, 35], [-1, 0, 0, 2, 2]),         # win branch [0, 2, 4]
                _make_tree([41, 42, 43, 44], [-1, 0, 1, 0]),                # win root-only [0]
                _make_tree([51, 52, 53, 54, 55, 56], [-1, 0, 1, 2, 0, 4]),  # win prefix [0, 1, 2]
            ],
            [[0, 3, 4, 5], [0, 2, 4], [0], [0, 1, 2]],
        ),
        (
            [
                _make_tree([27, 28, 29, 30], [-1, 0, 0, 2]),  # win [0, 2, 3]
                _make_tree([36, 37, 38, 39], [-1, 0, 1, 2]),  # win [0, 1]
                _make_tree([45, 46, 47, 48], [-1, 0, 0, 1]),  # win [0, 1, 3]
                _make_tree([57, 58, 59, 60], [-1, 0, 1, 0]),  # win [0, 3]
            ],
            [[0, 2, 3], [0, 1], [0, 1, 3], [0, 3]],
        ),
    ]

    committed_seqs = [list(p) for p in prompts]
    for trees, chosen_paths in round_specs:
        # Run batched tree verify
        b_logits, b_feats, pending = bk.batch_tree_verify_step(
            model, trees, batch_cache, capture_ids=model.capture_ids, use_metal=False
        )
        # Compare every real tree row against solo Model.forward(..., tree=tree)
        for b, (tree, path) in enumerate(zip(trees, chosen_paths)):
            tapes = [{} for _ in model.visit_order]
            s_hidden, s_caps = model.forward(
                mx.array(tree.tokens[None, :], dtype=mx.int32),
                solo_caches[b],
                None,
                model.capture_ids,
                tapes,
                tree=tree,
            )
            s_logits = model.head(s_hidden)[0]
            np.testing.assert_allclose(
                np.asarray(b_logits[b, : tree.width]),
                np.asarray(s_logits),
                atol=1e-4,
                rtol=1e-4,
            )
            compact_tree_kv_and_conv(solo_caches[b], tapes, path, tree.width)
            idx_mx = mx.array(path, dtype=mx.int32)
            dflash2.observe_committed([c[:, idx_mx, :] for c in s_caps], solo_ctxs[b], record_undo=False)
            committed_seqs[b].extend(int(tree.tokens[r]) for r in path)

        # Commit batched non-linear paths (KV + 4 conv tails + shared batched ContextKv)
        bk.batch_tree_commit_step(
            batch_cache,
            b_feats,
            pending,
            chosen_paths,
            dflash2=dflash2,
            dflash_ctxs=batch_ctxs,
            use_metal=False,
        )

        # Verify ContextKv logical_len, stored, and K/V contents match solo identically!
        for b in range(len(prompts)):
            assert batch_ctxs[b].logical_len == solo_ctxs[b].logical_len == len(committed_seqs[b])
            assert batch_ctxs[b].stored == solo_ctxs[b].stored
            for li in range(drafter.cfg.num_hidden_layers):
                bk_kv, bv_kv, b_base = batch_ctxs[b].ordered_kv(li)
                sk_kv, sv_kv, s_base = solo_ctxs[b].ordered_kv(li)
                assert b_base == s_base
                np.testing.assert_allclose(np.asarray(bk_kv), np.asarray(sk_kv), atol=1e-5, rtol=1e-5)
                np.testing.assert_allclose(np.asarray(bv_kv), np.asarray(sv_kv), atol=1e-5, rtol=1e-5)

    # Final check: run one more step on batch_cache and compare against FRESH serial full-sequence AR!
    probe_toks = [15, 25, 35, 45]
    probe_trees = [_make_tree([t], [-1]) for t in probe_toks]
    probe_logits, _, _ = bk.batch_tree_verify_step(
        model, probe_trees, batch_cache, capture_ids=(), use_metal=False
    )
    for b, (seq, ptok) in enumerate(zip(committed_seqs, probe_toks)):
        fresh_cache = model.make_cache()
        fh, _ = model.forward(mx.array([[*seq, ptok]], dtype=mx.int32), fresh_cache, None, ())
        fresh_logit = model.head(fh[:, -1:])[0, 0]
        np.testing.assert_allclose(
            np.asarray(probe_logits[b, 0]),
            np.asarray(fresh_logit),
            atol=1e-4,
            rtol=1e-4,
        )


class _Views:
    """An input a recorded step may slice, never index by a plain number: ``array[3]`` is a gather by an index the
    library makes itself. The engine refused a program for good when those four bytes were recycled while it was
    recorded, and eight chats were checked by Python for as long as the server ran (26 December)."""

    def __init__(self, array):
        self.array = array

    def __getattr__(self, name):
        return getattr(self.array, name)

    def __getitem__(self, key):
        assert not isinstance(key, int), f"[{key}] gathers"
        return self.array[key]


def test_the_shared_check_slices_its_inputs_and_never_gathers_from_them(monkeypatch):
    model, full_cfg = _make_tiny_inkling_model(seed=211)
    caches = []
    for prompt in ([3, 5, 7, 9, 11, 13, 15, 17, 19], [2, 4, 6, 8]):
        caches.append(model.make_cache())
        model.forward(mx.array([prompt], dtype=mx.int32), caches[-1], None, ())
    body = bk._batch_tree_verify_flat_forward
    monkeypatch.setattr(bk, "_batch_tree_verify_flat_forward", lambda m, inputs, **how: body(
        m, [*inputs[:4], *map(_Views, inputs[4:7]), *inputs[7:]], **how))
    trees = [_make_tree([5, 6, 7], [-1, 0, 1]), _make_tree([8, 9], [-1, 0])]
    logits, _, _ = bk.batch_tree_verify_step(model, trees, merge_inkling_caches(caches), use_metal=False)
    assert logits.shape[:2] == (2, 3)

    # One chat's draft: its scores are looked at where they are.
    drafter = _make_tiny_dflash2_drafter(full_cfg["text_config"], seed=212)
    size, words = drafter.cfg.hidden_size, drafter.cfg.effective_vocab_size
    best, _, _ = drafter.selector.score_lattice_arrays(
        mx.zeros((1, 3, size)), _Views(mx.zeros((1, 3, words))), mx.array([1], dtype=mx.int32), mx.array([0.0, 1.0]),
        use_metal=False)
    assert best.shape[0] == 3


# ---------------------------------------------------------------------------
# 3. Batched DFlash2 Drafting Parity & Cross-Wave Interface Hooks
# ---------------------------------------------------------------------------


def test_batched_dflash2_drafting_matches_solo_across_heterogeneous_rings():
    """_draft_lattices_batch matches B independent solo draft_lattice calls (empty, partial, wrapped)."""
    model, full_cfg = _make_tiny_inkling_model(seed=301)
    drafter = _make_tiny_dflash2_drafter(
        full_cfg["text_config"], seed=302, block_size=8, sliding_window=10
    )
    dflash2 = DFlash2Bridge(drafter, max_tree_width=6, nax=False)

    # Heterogeneous ContextKv states: empty (0), short (3), exact cap (10), wrapped (17 > 10)!
    prompt_lens = [0, 3, 10, 17]
    anchor_ids = [5, 12, 23, 34]
    ctxs = []
    for idx, plen in enumerate(prompt_lens):
        ctx = dflash2.make_context()
        if plen > 0:
            c = model.make_cache()
            toks = [(idx * 7 + i + 1) % 60 for i in range(plen)]
            _, caps = model.forward(mx.array([toks], dtype=mx.int32), c, None, model.capture_ids)
            dflash2.observe_committed(caps, ctx, record_undo=False)
        ctxs.append(ctx)

    max_pos = 5  # W_round = 6 -> 5 positions needed
    batched = bg._draft_lattices_batch(
        dflash2,
        model.embed_tokens,
        model.unembed,
        anchor_ids,
        ctxs,
        max_positions=max_pos,
        use_metal=False,
    )
    assert len(batched) == len(anchor_ids)
    for b, (aid, ctx) in enumerate(zip(anchor_ids, ctxs)):
        solo_raw = drafter.draft_lattice(
            model.embed_tokens,
            model.unembed,
            aid,
            ctx,
            anchor_pos=ctx.logical_len,
            use_metal=False,
        )
        mx.eval(
            solo_raw["candidates"],
            solo_raw["unary"],
            solo_raw["scores0"],
            solo_raw["scores_edges"],
        )
        assert batched[b].num_positions == max_pos
        np.testing.assert_array_equal(
            batched[b].candidates,
            np.asarray(solo_raw["candidates"], dtype=np.int32)[:max_pos],
        )
        np.testing.assert_allclose(
            batched[b].unary,
            np.asarray(solo_raw["unary"], dtype=np.float32)[:max_pos],
            atol=1e-4,
            rtol=1e-4,
        )
        np.testing.assert_allclose(
            batched[b].scores0,
            np.asarray(solo_raw["scores0"], dtype=np.float32),
            atol=1e-4,
            rtol=1e-4,
        )
        np.testing.assert_allclose(
            batched[b].scores_edges,
            np.asarray(solo_raw["scores_edges"], dtype=np.float32)[: max_pos - 1],
            atol=1e-4,
            rtol=1e-4,
        )


def test_cross_wave_hooks_auto_engage_when_present(monkeypatch):
    """Verify W8-2 attend_nax_multi_slot and W8-3 draft_lattice_batch / verify_trees_batch hooks."""
    # W8-2: attend_nax_multi_slot hook for B <= 4
    calls = []

    class _FakeAttendNax:
        @staticmethod
        def available():
            return True

        @staticmethod
        def attend_nax_multi_slot(q, kc, vc, kr, vr, sink, params_mx, **kwargs):
            mx.eval(params_mx)
            win0 = int(params_mx[0, 3].item())
            calls.append((int(q.shape[0]), kwargs.get("tree"), win0))
            B, W, qh, hd = (int(d) for d in q.shape)
            return mx.zeros((B, W, qh * hd), dtype=q.dtype)

    monkeypatch.setattr(bk, "_attend_nax", _FakeAttendNax)
    q4 = mx.zeros((4, 5, 4, 16), dtype=mx.float32)
    kv4 = mx.zeros((4, 2, 8, 16), dtype=mx.float32)
    kr4 = mx.zeros((4, 2, 5, 16), dtype=mx.float32)
    prof4 = mx.zeros((4, 5, 4, 16), dtype=mx.float32)
    sink4 = mx.zeros((4, 5, 4), dtype=mx.float32)
    gate4 = mx.zeros((4, 5, 64), dtype=mx.float32)
    anc4 = mx.ones((4, 5), dtype=mx.uint32)
    dep4 = mx.zeros((4, 5), dtype=mx.int32)
    out = bk._try_attend_nax_multi_slot(
        q4, kv4, kv4, kr4, kr4, prof4, sink4, gate4,
        mx.zeros((4,), dtype=mx.int32), mx.zeros((4,), dtype=mx.int32),
        anc4, dep4, window=8, gpu=True,
    )
    assert out is not None and out.shape == (4, 5, 64)
    assert calls == [(4, True, 8)]
    # B = 5 > 4 must NOT call attend_nax_multi_slot
    q5 = mx.zeros((5, 4, 4, 16), dtype=mx.float32)
    out5 = bk._try_attend_nax_multi_slot(
        q5, kv4, kv4, kr4, kr4, prof4, sink4, gate4,
        mx.zeros((5,), dtype=mx.int32), mx.zeros((5,), dtype=mx.int32),
        mx.ones((5, 4), dtype=mx.uint32), mx.zeros((5, 4), dtype=mx.int32),
        window=8, gpu=True,
    )
    assert out5 is None and len(calls) == 1

    # W8-3: draft_lattice_batch hook
    draft_hook_calls = []

    class _FakeDrafter:
        def draft_lattice_batch(self, embed_fn, unembed, anchors, ctxs, **kwargs):
            draft_hook_calls.append(list(anchors))
            B = len(anchors)
            return {
                "candidates": mx.zeros((B, 3, 4), dtype=mx.int32),
                "unary": mx.zeros((B, 3, 4), dtype=mx.float32),
                "scores0": mx.zeros((B, 4), dtype=mx.float32),
                "scores_edges": mx.zeros((B, 2, 4, 4), dtype=mx.float32),
            }

    lats = bg._draft_lattices_batch(
        SimpleNamespace(drafter=_FakeDrafter()),
        lambda x: x,
        None,
        [7, 8, 9],
        [object(), object(), object()],
        use_metal=False,
    )
    assert draft_hook_calls == [[7, 8, 9]]
    assert len(lats) == 3 and [l.anchor_id for l in lats] == [7, 8, 9]

    # W8-3: verify_trees_batch hook inside _step_batch_dflash2_round
    model, full_cfg = _make_tiny_inkling_model(seed=305)
    drafter = _make_tiny_dflash2_drafter(full_cfg["text_config"], seed=306)
    dflash2 = DFlash2Bridge(drafter, max_tree_width=4, nax=False)
    verify_hook_calls = []

    def _verify_trees_batch(trees, logits, **kwargs):
        verify_hook_calls.append(len(trees))
        return [
            TreeVerificationResult(
                accepted_count=0,
                path_rows=[0],
                emitted_tokens=[int(mx.argmax(logits[i, 0]).item())],
                stopped=False,
                kept_rows=1,
                node_outcomes=[],
            )
            for i in range(len(trees))
        ]

    dflash2.verify_trees_batch = _verify_trees_batch
    rt = _TinyInklingRuntime(model, dflash2)
    reqs = [
        bg.InklingBatchRequest(
            request_id=f"vh-{i}",
            prompt_ids=(3 + i, 5 + i, 7 + i),
            max_tokens=3,
            sampler=SamplerConfig(temperature=0.0),
            stop_token_ids=frozenset(),
        )
        for i in range(2)
    ]
    res = bg.generate_batch(rt, reqs)
    assert len(res) == 2 and all(len(r.tokens) == 3 for r in res)
    assert len(verify_hook_calls) >= 1 and verify_hook_calls[0] == 2


# ---------------------------------------------------------------------------
# 4. End-to-End Batched DFlash2 Equivalence & Isolation Tests (Pure CPU)
# ---------------------------------------------------------------------------


def test_generate_batch_dflash2_b4_greedy_bit_exact_with_early_retirement():
    """B=4 batched DFlash2 greedy (staggered prompts, early finish 4->3->2->1, stop token) == solo AR."""
    model, full_cfg = _make_tiny_inkling_model(seed=401)
    drafter = _make_tiny_dflash2_drafter(full_cfg["text_config"], seed=402, block_size=8, sliding_window=12)
    dflash2 = DFlash2Bridge(drafter, max_tree_width=6, nax=False)
    rt = _TinyInklingRuntime(model, dflash2)

    # Staggered prompt lengths including > sliding_window=8, and staggered max_tokens for 4->3->2->1!
    prompts = [
        (2, 4, 6, 8, 10, 12, 14, 16, 18, 20),
        (3, 6, 9, 12),
        (5, 10, 15, 20, 25, 30, 35),
        (7, 14, 21, 28, 35),
    ]
    max_toks = [4, 7, 10, 13]
    # Also determine a stop token from slot 1's solo AR sequence to test mid-sequence stop cutoff.
    solo_refs = [_reference_greedy_ar(model, list(p), mt, set()) for p, mt in zip(prompts, max_toks)]
    stop_tok_for_slot1 = solo_refs[1][4]  # stop at 5th token instead of 7
    expected_slot1 = solo_refs[1][:5]

    reqs = [
        bg.InklingBatchRequest(
            request_id=f"g-{i}",
            prompt_ids=prompts[i],
            max_tokens=max_toks[i],
            sampler=SamplerConfig(temperature=0.0),
            stop_token_ids=frozenset({stop_tok_for_slot1}) if i == 1 else frozenset(),
        )
        for i in range(4)
    ]

    results = bg.generate_batch(rt, reqs)
    assert len(results) == 4
    expected = [solo_refs[0], expected_slot1, solo_refs[2], solo_refs[3]]
    for i, (res, want) in enumerate(zip(results, expected)):
        assert res.tokens == want, f"Slot {i} mismatch: got {res.tokens}, want {want}"
        assert res.max_batch_size_observed == 4
        assert res.stats.mode == "mtp"
        assert res.stats.runtime_mtp_enabled is True
        assert res.stats.verify_calls >= 1
    assert results[1].finish_reason == "stop"
    assert results[0].finish_reason == "length"


def test_generate_batch_dflash2_b4_sampled_lossless_and_zero_cross_slot_contamination():
    """B=4 sampled DFlash2 (mixed top_p/top_k/min_p, distinct seeds) has zero cross-slot contamination."""
    model, full_cfg = _make_tiny_inkling_model(seed=501)
    drafter = _make_tiny_dflash2_drafter(full_cfg["text_config"], seed=502, block_size=8, sliding_window=12)
    dflash2 = DFlash2Bridge(drafter, max_tree_width=6, nax=False)
    rt = _TinyInklingRuntime(model, dflash2)

    samplers = [
        SamplerConfig(temperature=0.8, top_p=0.95, top_k=0),
        SamplerConfig(temperature=0.7, top_p=0.9, top_k=12),
        SamplerConfig(temperature=0.9, top_p=0.95, top_k=0, min_p=0.05),
        SamplerConfig(temperature=0.6, top_p=0.85, top_k=8),
    ]
    prompts_a = [
        (3, 6, 9, 12, 15, 18, 21, 24, 27),
        (4, 8, 12, 16, 20),
        (5, 11, 17, 23, 29, 35),
        (2, 5, 8, 11),
    ]
    reqs_a = [
        bg.InklingBatchRequest(
            request_id=f"s-{i}",
            prompt_ids=prompts_a[i],
            max_tokens=10,
            sampler=samplers[i],
            seed=1000 + i,
            stop_token_ids=frozenset(),
        )
        for i in range(4)
    ]
    res_a = bg.generate_batch(rt, reqs_a)
    assert all(len(r.tokens) == 10 for r in res_a)

    # Perturb ONLY slot 3's prompt and seed -> slots 0, 1, 2 MUST produce IDENTICAL tokens!
    reqs_b = [
        bg.InklingBatchRequest(
            request_id=f"s-{i}",
            prompt_ids=(40, 41, 42, 43, 44, 45, 46) if i == 3 else prompts_a[i],
            max_tokens=10,
            sampler=samplers[i],
            seed=9999 if i == 3 else (1000 + i),
            stop_token_ids=frozenset(),
        )
        for i in range(4)
    ]
    res_b = bg.generate_batch(rt, reqs_b)
    for i in range(3):
        assert res_a[i].tokens == res_b[i].tokens, (
            f"Cross-slot contamination detected in slot {i}: {res_a[i].tokens} != {res_b[i].tokens}"
        )


def test_batch_service_dflash2_continuous_batching_solo_cancel_and_error_isolation():
    """InklingMTPBatchService keeps B=1 on solo_runner, runs B>=2 on DFlash2, isolates cancel & error."""
    model, full_cfg = _make_tiny_inkling_model(seed=601)
    drafter = _make_tiny_dflash2_drafter(full_cfg["text_config"], seed=602, block_size=8)
    dflash2 = DFlash2Bridge(drafter, max_tree_width=6, nax=False)
    rt = _TinyInklingRuntime(model, dflash2)
    state = SimpleNamespace(runtime=rt, args=SimpleNamespace(scheduler_mode="mtp_batch"))
    svc = bg.InklingMTPBatchService(state, decode_batch_max=4, batch_wait_s=0.0, auto_schedule=False)

    # 1. B == 1 must stay on untouched solo_runner!
    solo_hits = []
    f_solo = svc.submit(
        bg.InklingBatchRequest(
            request_id="solo-1",
            prompt_ids=(1, 2, 3),
            max_tokens=4,
            sampler=SamplerConfig(temperature=0.0),
            solo_runner=lambda: (solo_hits.append(1) or {"text": "solo", "tokens": [1, 2]}),
        )
    )
    assert svc.pump_once(wait=False) is True
    solo_res = f_solo.result(timeout=5)
    assert solo_hits == [1] and solo_res["_inkling_mtp_batch_solo"] is True

    # 2. B == 3 concurrent with 1 slot cancelled after its first token; healthy siblings match solo AR!
    prompts = [(2, 5, 8, 11), (3, 6, 9, 12, 15), (4, 7, 10, 13, 16, 19)]
    wants = [_reference_greedy_ar(model, list(p), 8, set()) for p in prompts]
    cancel_ev = Event()

    def _cancel_after_first(_toks):
        cancel_ev.set()

    f0 = svc.submit(
        bg.InklingBatchRequest(
            request_id="c-0",
            prompt_ids=prompts[0],
            max_tokens=8,
            sampler=SamplerConfig(temperature=0.0),
            stop_token_ids=frozenset(),
        )
    )
    f1 = svc.submit(
        bg.InklingBatchRequest(
            request_id="c-1",
            prompt_ids=prompts[1],
            max_tokens=8,
            sampler=SamplerConfig(temperature=0.0),
            stop_token_ids=frozenset(),
            cancel_event=cancel_ev,
            token_callback=_cancel_after_first,
        )
    )
    f2 = svc.submit(
        bg.InklingBatchRequest(
            request_id="c-2",
            prompt_ids=prompts[2],
            max_tokens=8,
            sampler=SamplerConfig(temperature=0.0),
            stop_token_ids=frozenset(),
        )
    )
    assert svc.pump_once(wait=False) is True
    assert f0.result(timeout=5)["tokens"] == wants[0]
    assert f2.result(timeout=5)["tokens"] == wants[2]
    with pytest.raises(RuntimeError, match="cancelled"):
        f1.result(timeout=5)

    # 3. Per-slot error isolation (callback error on slot 1 does NOT abort healthy slot 0)
    def _boom(_toks):
        raise ValueError("slot_boom")

    fa = svc.submit(
        bg.InklingBatchRequest(
            request_id="e-0",
            prompt_ids=prompts[0],
            max_tokens=6,
            sampler=SamplerConfig(temperature=0.0),
            stop_token_ids=frozenset(),
        )
    )
    fb = svc.submit(
        bg.InklingBatchRequest(
            request_id="e-1",
            prompt_ids=prompts[1],
            max_tokens=6,
            sampler=SamplerConfig(temperature=0.0),
            stop_token_ids=frozenset(),
            token_callback=_boom,
        )
    )
    assert svc.pump_once(wait=False) is True
    assert fa.result(timeout=5)["tokens"] == wants[0][:6]
    with pytest.raises(ValueError, match="slot_boom"):
        fb.result(timeout=5)


# ---------------------------------------------------------------------------
# 5. Width Sizing, Kill-Switch, Mixed Fallback & Deferred Prompt Commit
# ---------------------------------------------------------------------------


def test_batch_dflash2_width_table_kill_switch_and_mixed_fallback(monkeypatch):
    """Verify adaptive B=1..8 width table, kill-switch, and clean fallback for unsupported features."""
    model, full_cfg = _make_tiny_inkling_model(seed=701)
    drafter = _make_tiny_dflash2_drafter(full_cfg["text_config"], seed=702)
    dflash2 = DFlash2Bridge(drafter, max_tree_width=16, nax=True)

    def _mk_slots(n: int, *, prompt_len: int = 2048, rem: int = 64):
        slots = []
        for i in range(n):
            req = bg.InklingBatchRequest(
                request_id=f"w-{i}",
                prompt_ids=(1,) * prompt_len,
                max_tokens=rem,
                sampler=SamplerConfig(temperature=0.0),
            )
            slots.append(bg._BatchSlot(req, stop_tokens=frozenset()))
        return slots

    monkeypatch.delenv(bg.BATCH_DFLASH2_WIDTH_ENV, raising=False)
    monkeypatch.delenv("MTPLX_INKLING_DFLASH2_MAX_WIDTH", raising=False)
    assert bg._choose_batch_dflash2_width(dflash2, _mk_slots(1)) == 8
    assert bg._choose_batch_dflash2_width(dflash2, _mk_slots(2)) == 8
    assert bg._choose_batch_dflash2_width(dflash2, _mk_slots(3)) == 6
    assert bg._choose_batch_dflash2_width(dflash2, _mk_slots(4)) == 6
    assert bg._choose_batch_dflash2_width(dflash2, _mk_slots(6)) == 4
    assert bg._choose_batch_dflash2_width(dflash2, _mk_slots(8)) == 4
    # Every B keeps B * W <= 32!
    for b_sz in range(1, 9):
        w = bg._choose_batch_dflash2_width(dflash2, _mk_slots(b_sz))
        assert b_sz * w <= 32
    # Remaining == 1 bypasses drafting cleanly (W == 1)
    assert bg._choose_batch_dflash2_width(dflash2, _mk_slots(4, rem=1)) == 1
    # Env width override respected (still capped by 32 // B)
    monkeypatch.setenv(bg.BATCH_DFLASH2_WIDTH_ENV, "5")
    assert bg._choose_batch_dflash2_width(dflash2, _mk_slots(4)) == 5
    monkeypatch.delenv(bg.BATCH_DFLASH2_WIDTH_ENV, raising=False)

    # Kill-switch MTPLX_INKLING_BATCH_DFLASH2=0 falls back cleanly to bundled DSpark!
    stub_dspark = _StubBundledDrafter(width=4, vocab=64)
    rt = _TinyInklingRuntime(model, dflash2, drafter=stub_dspark)
    monkeypatch.setenv(bg.BATCH_DFLASH2_ENV, "0")
    assert bg.batch_dflash2_enabled() is False
    reqs = [
        bg.InklingBatchRequest(
            request_id=f"ks-{i}",
            prompt_ids=(2 + i, 4 + i, 6 + i),
            max_tokens=5,
            sampler=SamplerConfig(temperature=0.0),
            stop_token_ids=frozenset(),
        )
        for i in range(2)
    ]
    res_off = bg.generate_batch(rt, reqs)
    assert len(res_off) == 2 and all(len(r.tokens) == 5 for r in res_off)
    assert stub_dspark.propose_batch_calls >= 1

    # Re-enable DFlash2, but slot 1 uses presence_penalty -> automatic fallback to bundled DSpark!
    monkeypatch.setenv(bg.BATCH_DFLASH2_ENV, "1")
    assert bg.batch_dflash2_enabled() is True
    before_calls = stub_dspark.propose_batch_calls
    reqs_mixed = [
        bg.InklingBatchRequest(
            request_id="mx-0",
            prompt_ids=(2, 4, 6),
            max_tokens=4,
            sampler=SamplerConfig(temperature=0.0),
            stop_token_ids=frozenset(),
        ),
        bg.InklingBatchRequest(
            request_id="mx-1",
            prompt_ids=(3, 5, 7),
            max_tokens=4,
            sampler=SamplerConfig(temperature=0.7, presence_penalty=0.5),
            seed=42,
            stop_token_ids=frozenset(),
        ),
    ]
    res_mixed = bg.generate_batch(rt, reqs_mixed)
    assert len(res_mixed) == 2 and all(len(r.tokens) == 4 for r in res_mixed)
    assert stub_dspark.propose_batch_calls > before_calls


def test_active_multislot_batch_defers_session_bank_prompt_commit_past_decode(monkeypatch):
    """During active B>=2 decode, session-bank prompt commits are deferred until slot completion."""
    model, full_cfg = _make_tiny_inkling_model(seed=801)
    drafter = _make_tiny_dflash2_drafter(full_cfg["text_config"], seed=802)
    dflash2 = DFlash2Bridge(drafter, max_tree_width=4, nax=False)
    rt = _TinyInklingRuntime(model, dflash2)

    events: list[str] = []

    orig_step = bg._step_batch_dflash2_round

    def _trace_step(*args, **kwargs):
        events.append("decode_round")
        return orig_step(*args, **kwargs)

    def _trace_commit(rt_arg, prompt_ids, prompt, **kwargs):
        events.append("prompt_commit")
        return {"stored": True, "tokens": len(prompt_ids)}

    class _FakeBank:
        pass

    def _fake_restore(rt_arg, prompt_ids, **kwargs):
        cache = rt_arg.make_cache()
        logits, hidden = rt_arg.forward_ar(
            mx.array([prompt_ids], dtype=mx.int32), cache=cache, return_hidden=True, logits_keep=1
        )
        mx.eval(logits)
        return SimpleNamespace(
            trunk_cache=cache,
            logits=logits,
            hidden=hidden,
            prompt_eval_time_s=0.001,
            cached_tokens=0,
            suffix_tokens=len(prompt_ids),
            cache_hit=False,
            cache_source="none",
            ssd_cache_hit=False,
            ssd_cached_tokens=0,
            ssd_restore_s=0.0,
            cache_restore_time_s=0.0,
            cache_miss_reason="cold",
            restore_mode="cold",
            prefill_store_snapshot={},
        )

    monkeypatch.setattr(bg, "_step_batch_dflash2_round", _trace_step)
    monkeypatch.setattr(bg, "_commit_ar_prompt_state", _trace_commit)
    monkeypatch.setattr(bg, "restore_or_prefill_prompt_state", _fake_restore)

    reqs = [
        bg.InklingBatchRequest(
            request_id=f"df-{i}",
            prompt_ids=(2 + i, 5 + i, 8 + i),
            max_tokens=5,
            sampler=SamplerConfig(temperature=0.0),
            stop_token_ids=frozenset(),
            session_bank=_FakeBank(),
            session_id=f"sess-{i}",
            commit_prompt_state_to_bank=True,
        )
        for i in range(2)
    ]
    results = bg.generate_batch(rt, reqs)
    assert len(results) == 2
    assert all(r.stats.session_prompt_prefix_bank_commit.get("stored") is True for r in results)
    # Every decode round ran BEFORE the deferred prompt commits!
    first_decode = events.index("decode_round")
    first_commit = events.index("prompt_commit")
    assert first_decode < first_commit, f"Expected prompt_commit deferred past decode: {events}"
    assert events.count("prompt_commit") == 2


def test_dynamic_midflight_arrival_and_ineligible_safeguard_in_continuous_service():
    """Continuous batching supports mid-flight eligible AND ineligible arrivals without DSpark drift."""
    model, full_cfg = _make_tiny_inkling_model(seed=901)
    drafter = _make_tiny_dflash2_drafter(full_cfg["text_config"], seed=902, block_size=8)
    dflash2 = DFlash2Bridge(drafter, max_tree_width=6, nax=False)
    stub_dspark = _StubBundledDrafter(width=4, vocab=64)
    rt = _TinyInklingRuntime(model, dflash2, drafter=stub_dspark)
    state = SimpleNamespace(runtime=rt, args=SimpleNamespace(scheduler_mode="mtp_batch"))
    svc = bg.InklingMTPBatchService(state, decode_batch_max=4, batch_wait_s=0.0, auto_schedule=False)

    prompts = [
        (2, 4, 6, 8, 10, 12),
        (3, 6, 9, 12, 15),
        (5, 10, 15, 20),
        (7, 14, 21, 28),
    ]
    wants = [_reference_greedy_ar(model, list(p), 8, set()) for p in prompts]

    late_futures: list = []
    callback_calls = [0]

    def _enqueue_late_after_first_round(_toks):
        callback_calls[0] += 1
        # Callback 1 fires on token 0 during prefill; callback 2 fires after DFlash2 round 1!
        if callback_calls[0] != 2:
            return
        # Slot 2: eligible DFlash2 arrival; Slot 3: penalized arrival forcing mid-flight W=1 AR fallback
        late_futures.append(
            svc.submit(
                bg.InklingBatchRequest(
                    request_id="late-eligible",
                    prompt_ids=prompts[2],
                    max_tokens=8,
                    sampler=SamplerConfig(temperature=0.0),
                    stop_token_ids=frozenset(),
                )
            )
        )
        late_futures.append(
            svc.submit(
                bg.InklingBatchRequest(
                    request_id="late-penalized",
                    prompt_ids=prompts[3],
                    max_tokens=5,
                    sampler=SamplerConfig(temperature=0.7, presence_penalty=0.4),
                    seed=77,
                    stop_token_ids=frozenset(),
                )
            )
        )

    f0 = svc.submit(
        bg.InklingBatchRequest(
            request_id="init-0",
            prompt_ids=prompts[0],
            max_tokens=8,
            sampler=SamplerConfig(temperature=0.0),
            stop_token_ids=frozenset(),
            token_callback=_enqueue_late_after_first_round,
        )
    )
    f1 = svc.submit(
        bg.InklingBatchRequest(
            request_id="init-1",
            prompt_ids=prompts[1],
            max_tokens=8,
            sampler=SamplerConfig(temperature=0.0),
            stop_token_ids=frozenset(),
        )
    )

    assert svc.pump_once(wait=False) is True
    assert len(late_futures) == 2
    assert f0.result(timeout=5)["tokens"] == wants[0]
    assert f1.result(timeout=5)["tokens"] == wants[1]
    assert late_futures[0].result(timeout=5)["tokens"] == wants[2]
    assert len(late_futures[1].result(timeout=5)["tokens"]) == 5
    # Mid-flight ineligible arrival must NEVER invoke stale bundled DSpark drafter!
    assert stub_dspark.propose_batch_calls == 0


def test_batched_dflash2_bf16_q8_drafter_and_copy_splicing_exact():
    """BF16 model + Q8 g64 DraftLinear DFlash2 drafter + copy splicing matches solo B=1 identically."""
    model, full_cfg = _make_tiny_inkling_model(seed=1001, dtype=mx.bfloat16)
    drafter = _make_tiny_dflash2_drafter(
        full_cfg["text_config"],
        seed=1002,
        block_size=8,
        sliding_window=12,
        quant_bits=8,
        dtype=mx.bfloat16,
    )
    assert drafter.fc.is_quantized and drafter.fc.bits == 8
    dflash2 = DFlash2Bridge(drafter, max_tree_width=6, nax=False)
    rt = _TinyInklingRuntime(model, dflash2)

    # Repeating prompt patterns encourage PromptCopy splicing alongside DFlash2 trees.
    pattern = (3, 7, 11, 15, 19, 23, 27, 31)
    prompts = [
        pattern + pattern,
        (2, 4, 6, 8, 10, 12, 14, 16, 18),
        (5, 10, 15, 5, 10, 15, 5, 10),
        (9, 18, 27, 36, 45),
    ]
    reqs = [
        bg.InklingBatchRequest(
            request_id=f"bf16-{i}",
            prompt_ids=prompts[i],
            max_tokens=7,
            sampler=SamplerConfig(temperature=0.0),
            stop_token_ids=frozenset(),
        )
        for i in range(4)
    ]
    solo_bf16 = [bg.generate_batch(rt, [r])[0].tokens for r in reqs]
    results = bg.generate_batch(rt, reqs)
    assert len(results) == 4
    for i, (res, want) in enumerate(zip(results, solo_bf16)):
        assert res.tokens == want, f"BF16 Q8 slot {i} mismatch vs solo B=1: {res.tokens} != {want}"

    # Also verify FP32 model + Q8 drafter matches raw _reference_greedy_ar bit-for-bit!
    model32, cfg32 = _make_tiny_inkling_model(seed=1001, dtype=mx.float32)
    drafter32 = _make_tiny_dflash2_drafter(
        cfg32["text_config"],
        seed=1002,
        block_size=8,
        sliding_window=12,
        quant_bits=8,
        dtype=mx.float32,
    )
    rt32 = _TinyInklingRuntime(model32, DFlash2Bridge(drafter32, max_tree_width=6, nax=False))
    wants32 = [_reference_greedy_ar(model32, list(p), 7, set()) for p in prompts]
    res32 = bg.generate_batch(rt32, reqs)
    for i, (res, want) in enumerate(zip(res32, wants32)):
        assert res.tokens == want, f"FP32 Q8 slot {i} mismatch vs AR: {res.tokens} != {want}"


def test_batch_tree_verify_replay_site_and_stage_fallbacks():
    """Verify ReplaySite record + native hit contract and CPU fallbacks for tree Stage A/C."""
    model, _ = _make_tiny_inkling_model(seed=1101)
    prompts = [[2, 4, 6, 8], [3, 6, 9, 12]]
    caches = []
    for p in prompts:
        c = model.make_cache()
        model.forward(mx.array([p], dtype=mx.int32), c, None, ())
        caches.append(c)
    batch_cache = merge_inkling_caches(caches)
    trees = [
        _make_tree([10, 11, 12, 13], [-1, 0, 1, 0]),
        _make_tree([20, 21, 22, 23], [-1, 0, 0, 2]),
    ]

    # Exercise ReplaySite recording on call 1 and native replay hit on call 2.
    recorded: dict[str, object] = {}

    class _MockTicket:
        def __init__(self, native: bool, outputs=None):
            self.native = native
            self.outputs = outputs
            self.finished_outputs = None

        def finish(self, outputs):
            self.finished_outputs = outputs
            if not self.native:
                recorded["outputs"] = outputs

        def abandon(self, *_args):
            raise AssertionError("ReplaySite ticket should not abandon")

    class _MockReplaySite:
        def __init__(self):
            self.calls = 0

        def declined(self):
            return False

        def plan(self, geometry, family=None):
            recorded["geometry"] = geometry
            recorded["family"] = family
            return True

        def begin(self, geometry, flat_inputs, *, planned, started, kin):
            self.calls += 1
            recorded["input_len"] = len(flat_inputs)
            if self.calls == 1:
                return _MockTicket(native=False)
            return _MockTicket(native=True, outputs=recorded["outputs"])

    site = _MockReplaySite()
    logits1, feats1, pending1 = bk.batch_tree_verify_step(
        model, trees, batch_cache, capture_ids=model.capture_ids, use_metal=False, _replay_site=site
    )
    assert site.calls == 1
    assert recorded["input_len"] == 7 + 6 * len(model.visit_order)
    assert recorded["geometry"][0] == "tree"
    assert len(feats1) == len(model.capture_ids)

    # Second call serves directly from ticket.native=True without running forward body.
    with patch.object(bk, "_batch_tree_verify_flat_forward", side_effect=AssertionError("should replay")):
        logits2, feats2, pending2 = bk.batch_tree_verify_step(
            model, trees, batch_cache, capture_ids=model.capture_ids, use_metal=False, _replay_site=site
        )
    assert site.calls == 2
    np.testing.assert_array_equal(np.asarray(logits1), np.asarray(logits2))
    assert pending2.total_width == pending1.total_width == 4

    # Exercise batch_tree_project and batch_tree_attn_output CPU fallbacks directly.
    _, _, depths, hist_idx, W_pad, _ = bk._pack_batch_trees(trees, 4)
    rng = np.random.default_rng(1102)
    layer = model.layers[1]  # global layer with dynamic K/V convs + log scaling
    D = int(model.config["hidden_size"])
    x_in = _rand_mx(rng, (1, 2 * W_pad, D))
    k_tail = _rand_mx(rng, (2, 3, int(layer.k.shape[0])))
    v_tail = _rand_mx(rng, (2, 3, int(layer.v.shape[0])))
    proj = bk.batch_tree_project(
        layer, x_in, x_in, x_in, k_tail, v_tail, mx.array([4, 4], dtype=mx.int32),
        hist_idx, depths, B=2, W=W_pad, use_metal=False, allow_cpu_fallback=True,
    )
    assert proj is not None and len(proj) == 8
    assert proj[0].shape == (2, W_pad, 4, 16)
    assert proj[4].shape == (2, 2, W_pad, 16)

    hg = _rand_mx(rng, (2, W_pad, int(layer.out.shape[1])))
    x_bxw = _rand_mx(rng, (2, W_pad, D))
    attn_tail = _rand_mx(rng, (2, 3, D))
    out_c = bk.batch_tree_attn_output(
        hg, layer.out, layer.convs[2].weight, attn_tail, x_bxw, hist_idx,
        boundary=False, use_metal=False, allow_cpu_fallback=True,
    )
    assert out_c is not None and out_c[0].shape == (2, W_pad, D) and out_c[1].shape == (2, W_pad, D)

