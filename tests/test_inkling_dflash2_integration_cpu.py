"""CPU integration, offline Metal compilation, and GPU-ready parity tests for Inkling DFlash2."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtplx.mtp_patch import MTPContract
from mtplx.models.inkling import generation as inkling_generation
from mtplx.models.inkling import model as inkling_model
from mtplx.models.inkling import runtime as inkling_runtime
from mtplx.models.inkling.cache import WindowCache
from mtplx.models.inkling.copy_draft import PromptCopy
from mtplx.models.inkling.dflash2 import (
    DFLASH2_MODE_ENV,
    DFLASH2_PATH_ENV,
    FAST_VERIFY_ENV,
    DFlash2Bridge,
    DFlash2Config,
    DFlash2Drafter,
    DraftTree,
    FastTreeVerifier,
    compact_tree_kv_conv_fast,
    fast_verify_metal_sources_for_syntax_check,
    metal_sources_for_syntax_check,
    tree_conv_hist_indices,
    tree_heads_prep_fast,
    tree_moe_combine_conv_fast,
    tree_rel_attend_fast,
    tree_relative_bias,
    tree_short_conv,
    tree_short_conv_fast,
)
from mtplx.models.inkling.fast.decoder import DECLINED
from mtplx.sampling import SamplerConfig

_FORCE_CPU_ENV = os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu"
if _FORCE_CPU_ENV:
    mx.set_default_device(mx.cpu)


@pytest.fixture(autouse=True)
def _pin_cpu_when_requested(request):
    """Pin MLX default device to CPU for all non-GPU tests so zero Metal dispatches occur on CPU runs."""
    if request.node.name == "test_gpu_metal_fast_verify_kernels_parity" and not _FORCE_CPU_ENV:
        yield
        return
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Helpers: Tiny Synthetic Inkling 2 Mini Model + Matching DFlash2 Sidecar
# ---------------------------------------------------------------------------


def _rand_mx(rng: np.random.Generator, shape: tuple[int, ...], *, scale: float = 0.08, dtype=mx.float32) -> mx.array:
    arr = (rng.standard_normal(shape) * scale).astype(np.float32)
    return mx.array(arr, dtype=dtype)


def _make_tiny_inkling_config(
    *,
    vocab: int = 96,
    hidden: int = 64,
    qh: int = 4,
    kh: int = 2,
    hd: int = 16,
    rel_dim: int = 4,
    rel_extent: int = 16,
    window: int = 8,
    num_experts: int = 4,
    top_k: int = 2,
    inter: int = 32,
) -> dict:
    # 4 unique layers with looped core [1, 3) x 2 passes -> 6 visits total:
    # visit 0: layer 0 (sliding, boundary)
    # visit 1: layer 1 (global, core pass 1)
    # visit 2: layer 2 (sliding, boundary, core pass 1)
    # visit 3: layer 1 (global, core pass 2, cross-pass controller)
    # visit 4: layer 2 (sliding, boundary, core pass 2, cross-pass controller)
    # visit 5: layer 3 (global)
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
        weights[astem + "rel_logits_proj.proj"] = _rand_mx(rng, (cfg["rel_dim"], rel_ext), scale=0.1, dtype=dtype)

        for cname in ("k_sconv", "v_sconv"):
            if sliding:
                weights[astem + f"{cname}.weight"] = _rand_mx(rng, (kv_dim, 1, sconv), scale=0.1, dtype=mx.float32)
            else:
                weights[astem + f"{cname}.static_w"] = _rand_mx(rng, (sconv, kv_dim), scale=0.1, dtype=mx.float32)
                weights[astem + f"{cname}.weight_proj"] = _rand_mx(rng, (kh * sconv, h), scale=0.1, dtype=dtype)

        weights[stem + "attn_sconv.weight"] = _rand_mx(rng, (h, 1, sconv), scale=0.1, dtype=mx.float32)
        weights[stem + "mlp_sconv.weight"] = _rand_mx(rng, (h, 1, sconv), scale=0.1, dtype=mx.float32)

        # Quantized affine experts (supported identically on CPU and GPU via gather_qmm)
        weights[stem + "mlp.gate.weight"] = _rand_mx(rng, (ne, h), scale=0.1, dtype=mx.float32)
        weights[stem + "mlp.gate.bias"] = mx.zeros((ne,), dtype=mx.float32)
        w13_dense = _rand_mx(rng, (ne, 2 * inter, h), scale=0.12, dtype=mx.float32)
        w2_dense = _rand_mx(rng, (ne, h, inter), scale=0.12, dtype=mx.float32)
        c13, s13, b13 = mx.quantize(w13_dense, group_size=32, bits=8)
        c2, s2, b2 = mx.quantize(w2_dense, group_size=32, bits=8)
        weights[stem + "mlp.experts.w13_weight"] = inkling_model.AffineWeight(c13, s13, b13, bits=8, group_size=32)
        weights[stem + "mlp.experts.w2_weight"] = inkling_model.AffineWeight(c2, s2, b2, bits=8, group_size=32)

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
    block_size: int = 5,
    sliding_window: int = 12,
    quant_bits: int | None = 8,
    dtype=mx.float32,
) -> tuple[DFlash2Drafter, dict, dict[str, mx.array]]:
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
    return drafter, raw_cfg, weights


class _StubTokenizer:
    eos_token_id = 0
    eos_token_ids = {0}
    inkling_protocol = True
    _special = {
        "<|message_model|>": 9001,
        "<|content_text|>": 9002,
        "<|content_thinking|>": 9003,
        "<|content_invoke_tool_json|>": 9004,
        "<|content_invoke_tool_text|>": 9005,
        "<|end_message|>": 9006,
        "<|content_model_end_sampling|>": 9007,
    }

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._special.get(tok, -1)

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(int(t)) for t in ids)


class _StubBundledDrafter:
    """Minimal bundled-DSpark stub to verify zero-regression & fallback sync."""

    def __init__(self, width: int = 4, vocab: int = 96):
        self.width = width
        self.vocab = vocab
        self.blocks: list = []
        self.observed_rows = 0
        self.propose_calls = 0

    def make_cache(self):
        return []

    def observe(self, features, cache):
        if features:
            self.observed_rows += int(features[0].shape[1])

    def propose(self, model, anchor, cache, depth, **_kwargs):
        self.propose_calls += 1
        return mx.array([(int(anchor) + i + 1) % self.vocab for i in range(int(depth))], dtype=mx.int32)


class _StubFastDecoder:
    def forward_one(self, *args, **kwargs):
        return DECLINED

    def verify(self, *args, **kwargs):
        return None


class _TinyInklingRuntime:
    """Lightweight CPU InklingRuntime harness exercising real runtime.forward_ar + generation.generate."""

    def __init__(self, model: inkling_model.Model, *, dflash2: DFlash2Bridge | None, drafter=None):
        self.model = model
        self.tokenizer = _StubTokenizer()
        self.contract = MTPContract()
        self.mtp_enabled = True
        self.model_path = Path("/tmp/tiny_inkling")
        self.drafter = drafter
        self.dflash2 = dflash2
        self.dflash2_bytes = int(dflash2.drafter.nbytes) if dflash2 is not None else 0
        self.dflash2_verifier = FastTreeVerifier(self) if dflash2 is not None else None
        self.trunk_entries = len(model.visit_order) * 2
        self.fast = _StubFastDecoder()
        self._counts: dict[str, int] = {}

    def _count(self, key: str, delta: int = 1) -> None:
        self._counts[key] = self._counts.get(key, 0) + delta

    def make_cache(self):
        return self.model.make_cache() + (self.drafter.make_cache() if self.drafter else [])

    def embed_tokens(self, input_ids):
        return self.model.embed_tokens(input_ids)

    def forward_ar(self, *args, **kwargs):
        return inkling_runtime.InklingRuntime.forward_ar(self, *args, **kwargs)

    def verify(self, block, cache):
        return inkling_runtime.InklingRuntime.verify(self, block, cache)

    def commit(self, cache, features, tapes, kept, total):
        return inkling_runtime.InklingRuntime.commit(self, cache, features, tapes, kept, total)


def _serial_ar_greedy(model: inkling_model.Model, prompt_ids: list[int], max_tokens: int, stop: set[int] = frozenset()) -> list[int]:
    cache = model.make_cache()
    h, _ = model.forward(mx.array([prompt_ids], dtype=mx.int32), cache, capture_ids=())
    logits = model.head(h[:, -1:])
    out: list[int] = []
    if max_tokens <= 0:
        return out
    tok = int(mx.argmax(logits[0, -1]).item())
    out.append(tok)
    while len(out) < max_tokens and out[-1] not in stop:
        h, _ = model.forward(mx.array([[out[-1]]], dtype=mx.int32), cache, capture_ids=())
        logits = model.head(h)
        tok = int(mx.argmax(logits[0, -1]).item())
        out.append(tok)
    return out


# ---------------------------------------------------------------------------
# 1. Offline Metal 3.1 Compiler Verification (ALL 7 fast_verify + kernels.py)
# ---------------------------------------------------------------------------


def test_fast_verify_metal_shaders_compile_offline():
    """Verify every Metal kernel in fast_verify.py (and kernels.py) compiles cleanly under Metal 3.1 -Wall -Werror."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available")

    sources = fast_verify_metal_sources_for_syntax_check()
    assert {
        "tree_short_conv",
        "tree_heads_prep",
        "tree_rel_attend_single",
        "tree_rel_attend_split_partials",
        "tree_rel_attend_split_merge",
        "tree_moe_combine_conv",
        "tree_compact_kv_conv",
    }.issubset(set(sources.keys()))

    preamble = "#include <metal_stdlib>\nusing namespace metal;\nusing bfloat16_t = bfloat;\n"

    specs = {
        "tree_short_conv": [
            ("bf16_static", "using T = bfloat16_t; using U = bfloat16_t; constant constexpr int SIZE = 4; constant constexpr int HEADS = 1; constant constexpr bool DYNAMIC = false; constant constexpr bool HAS_PREV = true; constant constexpr bool OUT_RESIDUAL = true; constant constexpr bool HAS_ADD = true; constant constexpr bool WRITE_HIST = false; constant constexpr int FORM = 0; constant constexpr uint DIVISOR = 0x400f5c29u;"),
            ("bf16_dynamic", "using T = bfloat16_t; using U = bfloat16_t; constant constexpr int SIZE = 4; constant constexpr int HEADS = 8; constant constexpr bool DYNAMIC = true; constant constexpr bool HAS_PREV = true; constant constexpr bool OUT_RESIDUAL = false; constant constexpr bool HAS_ADD = false; constant constexpr bool WRITE_HIST = true; constant constexpr int FORM = 1; constant constexpr uint DIVISOR = 0x40400000u;"),
            ("fp16_noprev", "using T = half; using U = float; constant constexpr int SIZE = 4; constant constexpr int HEADS = 1; constant constexpr bool DYNAMIC = false; constant constexpr bool HAS_PREV = false; constant constexpr bool OUT_RESIDUAL = true; constant constexpr bool HAS_ADD = false; constant constexpr bool WRITE_HIST = true; constant constexpr int FORM = 0; constant constexpr uint DIVISOR = 0x400f5c29u;"),
            ("f32_static", "using T = float; using U = float; constant constexpr int SIZE = 4; constant constexpr int HEADS = 1; constant constexpr bool DYNAMIC = false; constant constexpr bool HAS_PREV = true; constant constexpr bool OUT_RESIDUAL = false; constant constexpr bool HAS_ADD = false; constant constexpr bool WRITE_HIST = false; constant constexpr int FORM = 0; constant constexpr uint DIVISOR = 0x400f5c29u;"),
        ],
        "tree_heads_prep": [
            ("bf16_global", "using T = bfloat16_t; using SQ = bfloat16_t; using SR = bfloat16_t; constant constexpr int QH = 24; constant constexpr int KH = 8; constant constexpr int HD = 128; constant constexpr int RD = 16; constant constexpr bool GLOBAL = true; constant constexpr bool VNORM = true; constant constexpr uint QK_CLIP = 0x41200000u; constant constexpr uint REL_CLIP = 0x41200000u; constant constexpr uint CLIP_EPS = 0x358637bdu; constant constexpr uint NORM_EPS = 0x358637bdu; constant constexpr uint LOG_FLOOR = 0x44000000u; constant constexpr uint LOG_ALPHA = 0x3dcccccd;"),
            ("fp16_sliding", "using T = half; using SQ = half; using SR = half; constant constexpr int QH = 24; constant constexpr int KH = 8; constant constexpr int HD = 128; constant constexpr int RD = 16; constant constexpr bool GLOBAL = false; constant constexpr bool VNORM = false; constant constexpr uint QK_CLIP = 0x41200000u; constant constexpr uint REL_CLIP = 0x41200000u; constant constexpr uint CLIP_EPS = 0x358637bdu; constant constexpr uint NORM_EPS = 0x358637bdu; constant constexpr uint LOG_FLOOR = 0x44000000u; constant constexpr uint LOG_ALPHA = 0x3dcccccd;"),
            ("mixed_scale_dtypes", "using T = bfloat16_t; using SQ = bfloat16_t; using SR = float; constant constexpr int QH = 24; constant constexpr int KH = 8; constant constexpr int HD = 128; constant constexpr int RD = 16; constant constexpr bool GLOBAL = true; constant constexpr bool VNORM = true; constant constexpr uint QK_CLIP = 0x41200000u; constant constexpr uint REL_CLIP = 0x41200000u; constant constexpr uint CLIP_EPS = 0x358637bdu; constant constexpr uint NORM_EPS = 0x358637bdu; constant constexpr uint LOG_FLOOR = 0x44000000u; constant constexpr uint LOG_ALPHA = 0x3dcccccd;"),
        ],
        "tree_rel_attend_single": [
            ("bf16_window_gated_rg8", "using T = bfloat16_t; constant constexpr int QH = 24; constant constexpr int GROUP = 3; constant constexpr int HD = 128; constant constexpr int EXTENT = 1024; constant constexpr bool WINDOW = true; constant constexpr bool HAS_GATE = true; constant constexpr int RG = 8; constant constexpr uint SCALE = 0x3db504f3u;"),
            ("bf16_window_gated_rg6", "using T = bfloat16_t; constant constexpr int QH = 24; constant constexpr int GROUP = 3; constant constexpr int HD = 128; constant constexpr int EXTENT = 1024; constant constexpr bool WINDOW = true; constant constexpr bool HAS_GATE = true; constant constexpr int RG = 6; constant constexpr uint SCALE = 0x3db504f3u;"),
            ("fp16_global_nogate_rg4", "using T = half; constant constexpr int QH = 24; constant constexpr int GROUP = 3; constant constexpr int HD = 128; constant constexpr int EXTENT = 1024; constant constexpr bool WINDOW = false; constant constexpr bool HAS_GATE = false; constant constexpr int RG = 4; constant constexpr uint SCALE = 0x3db504f3u;"),
        ],
        "tree_rel_attend_split_partials": [
            ("bf16_split_global", "using T = bfloat16_t; constant constexpr int QH = 24; constant constexpr int GROUP = 3; constant constexpr int HD = 128; constant constexpr int EXTENT = 1024; constant constexpr bool WINDOW = false; constant constexpr int RG = 8; constant constexpr int NG = 2; constant constexpr int NSPLITS = 16; constant constexpr uint SCALE = 0x3db504f3u;"),
            ("bf16_split_window_rg8", "using T = bfloat16_t; constant constexpr int QH = 24; constant constexpr int GROUP = 3; constant constexpr int HD = 128; constant constexpr int EXTENT = 1024; constant constexpr bool WINDOW = true; constant constexpr int RG = 8; constant constexpr int NG = 1; constant constexpr int NSPLITS = 32; constant constexpr uint SCALE = 0x3db504f3u;"),
            ("fp16_split_window_rg6", "using T = half; constant constexpr int QH = 24; constant constexpr int GROUP = 3; constant constexpr int HD = 128; constant constexpr int EXTENT = 1024; constant constexpr bool WINDOW = true; constant constexpr int RG = 6; constant constexpr int NG = 2; constant constexpr int NSPLITS = 32; constant constexpr uint SCALE = 0x3db504f3u;"),
        ],
        "tree_rel_attend_split_merge": [
            ("bf16_gated", "using T = bfloat16_t; constant constexpr int QH = 24; constant constexpr int HD = 128; constant constexpr int NSPLITS = 32; constant constexpr bool HAS_GATE = true;"),
            ("fp16_nogate", "using T = half; constant constexpr int QH = 24; constant constexpr int HD = 128; constant constexpr int NSPLITS = 16; constant constexpr bool HAS_GATE = false;"),
        ],
        "tree_moe_combine_conv": [
            ("bf16_fp4", "using T = bfloat16_t; constant constexpr int MAX_W = 32; constant constexpr int HIDDEN = 2304; constant constexpr int TOP_K = 8; constant constexpr bool FP4 = true; constant constexpr int CONV_FORM = 0; constant constexpr uint DIVISOR = 0x400f5c29u;"),
            ("fp16_fp8", "using T = half; constant constexpr int MAX_W = 32; constant constexpr int HIDDEN = 2304; constant constexpr int TOP_K = 8; constant constexpr bool FP4 = false; constant constexpr int CONV_FORM = 1; constant constexpr uint DIVISOR = 0x400f5c29u;"),
        ],
        "tree_compact_kv_conv": [
            ("bf16_compact", "using T = bfloat16_t; constant constexpr int KH = 8; constant constexpr int HD = 128; constant constexpr int KEEP = 3; constant constexpr int W0 = 1024; constant constexpr int W1 = 1024; constant constexpr int W2 = 2304; constant constexpr int W3 = 2304;"),
        ],
    }

    sigs = {
        "tree_short_conv": """kernel void k_main(
            const device T* x [[buffer(0)]], const device float* prev [[buffer(1)]],
            const device float* weight [[buffer(2)]], const device T* change [[buffer(3)]],
            const device int* hist_idx [[buffer(4)]], const device T* add [[buffer(5)]],
            device U* out [[buffer(6)]], device float* hist [[buffer(7)]],
            constant const int* x_shape [[buffer(8)]], constant const int64_t* x_strides [[buffer(9)]],
            constant const int64_t* prev_strides [[buffer(10)]], constant const int64_t* weight_strides [[buffer(11)]],
            constant const int64_t* change_strides [[buffer(12)]], constant const int64_t* hist_idx_strides [[buffer(13)]],
            constant const int64_t* add_strides [[buffer(14)]],
            uint3 thread_position_in_grid [[thread_position_in_grid]]) {""",
        "tree_heads_prep": """kernel void k_main(
            const device T* q_in [[buffer(0)]], const device T* r_in [[buffer(1)]],
            const device T* k_in [[buffer(2)]], const device T* v_in [[buffer(3)]],
            const device SQ* q_scale [[buffer(4)]], const device SR* r_scale [[buffer(5)]],
            const device int* depths [[buffer(6)]], const device uint* pos [[buffer(7)]],
            device T* q_out [[buffer(8)]], device T* rel_out [[buffer(9)]],
            device T* k_out [[buffer(10)]], device T* v_out [[buffer(11)]],
            constant const int* q_in_shape [[buffer(12)]], constant const int64_t* q_in_strides [[buffer(13)]],
            constant const int64_t* r_in_strides [[buffer(14)]], constant const int64_t* k_in_strides [[buffer(15)]],
            constant const int64_t* v_in_strides [[buffer(16)]], constant const int64_t* q_scale_strides [[buffer(17)]],
            constant const int64_t* r_scale_strides [[buffer(18)]], constant const int64_t* depths_strides [[buffer(19)]],
            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {""",
        "tree_rel_attend_single": """kernel void k_main(
            const device T* q [[buffer(0)]], const device T* kc [[buffer(1)]],
            const device T* vc [[buffer(2)]], const device T* kr [[buffer(3)]],
            const device T* vr [[buffer(4)]], const device T* prof [[buffer(5)]],
            const device T* sink [[buffer(6)]], const device T* gate [[buffer(7)]],
            const device uint* anc_masks [[buffer(8)]], const device int* depths [[buffer(9)]],
            const device uint* params [[buffer(10)]], device T* out [[buffer(11)]],
            constant const int* q_shape [[buffer(12)]], constant const int64_t* q_strides [[buffer(13)]],
            constant const int* kc_shape [[buffer(14)]], constant const int64_t* kc_strides [[buffer(15)]],
            constant const int64_t* vc_strides [[buffer(16)]], constant const int64_t* kr_strides [[buffer(17)]],
            constant const int64_t* vr_strides [[buffer(18)]], constant const int64_t* prof_strides [[buffer(19)]],
            constant const int64_t* sink_strides [[buffer(20)]], constant const int64_t* gate_strides [[buffer(21)]],
            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {""",
        "tree_rel_attend_split_partials": """kernel void k_main(
            const device T* q [[buffer(0)]], const device T* kc [[buffer(1)]],
            const device T* vc [[buffer(2)]], const device T* kr [[buffer(3)]],
            const device T* vr [[buffer(4)]], const device T* prof [[buffer(5)]],
            const device uint* anc_masks [[buffer(6)]], const device int* depths [[buffer(7)]],
            const device uint* params [[buffer(8)]], device float* po [[buffer(9)]],
            device float* pm [[buffer(10)]], device float* pl [[buffer(11)]],
            constant const int* q_shape [[buffer(12)]], constant const int64_t* q_strides [[buffer(13)]],
            constant const int* kc_shape [[buffer(14)]], constant const int64_t* kc_strides [[buffer(15)]],
            constant const int64_t* vc_strides [[buffer(16)]], constant const int64_t* kr_strides [[buffer(17)]],
            constant const int64_t* vr_strides [[buffer(18)]], constant const int64_t* prof_strides [[buffer(19)]],
            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {""",
        "tree_rel_attend_split_merge": """kernel void k_main(
            const device float* po [[buffer(0)]], const device float* pm [[buffer(1)]],
            const device float* pl [[buffer(2)]], const device T* sink [[buffer(3)]],
            const device T* gate [[buffer(4)]], const device uint* params [[buffer(5)]],
            device T* out [[buffer(6)]], constant const int64_t* sink_strides [[buffer(7)]],
            constant const int64_t* gate_strides [[buffer(8)]],
            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {""",
        "tree_moe_combine_conv": """kernel void k_main(
            const device float* raw [[buffer(0)]], const device float* mid_outer [[buffer(1)]],
            const device uint* experts [[buffer(2)]], const device float* prob [[buffer(3)]],
            const device float* expert_outer [[buffer(4)]], const device float* conv_w [[buffer(5)]],
            const device float* tail [[buffer(6)]], const device float* partial [[buffer(7)]],
            const device int* hist_idx [[buffer(8)]], device T* out [[buffer(9)]],
            device float* taps [[buffer(10)]], constant const int* partial_shape [[buffer(11)]],
            constant const int64_t* partial_strides [[buffer(12)]], constant const int64_t* tail_strides [[buffer(13)]],
            constant const int64_t* conv_w_strides [[buffer(14)]], constant const int64_t* hist_idx_strides [[buffer(15)]],
            uint3 thread_position_in_grid [[thread_position_in_grid]]) {""",
        "tree_compact_kv_conv": """kernel void k_main(
            const device T* k_rows [[buffer(0)]], const device T* v_rows [[buffer(1)]],
            const device float* t0 [[buffer(2)]], const device float* t1 [[buffer(3)]],
            const device float* t2 [[buffer(4)]], const device float* t3 [[buffer(5)]],
            const device float* p0 [[buffer(6)]], const device float* p1 [[buffer(7)]],
            const device float* p2 [[buffer(8)]], const device float* p3 [[buffer(9)]],
            const device int* path_rows [[buffer(10)]], const device uint* dims [[buffer(11)]],
            device T* sel_k [[buffer(12)]], device T* sel_v [[buffer(13)]],
            device float* o0 [[buffer(14)]], device float* o1 [[buffer(15)]],
            device float* o2 [[buffer(16)]], device float* o3 [[buffer(17)]],
            uint3 thread_position_in_grid [[thread_position_in_grid]]) {""",
    }

    with tempfile.TemporaryDirectory() as td:
        for name, (hdr, body) in sources.items():
            if name not in specs:
                continue
            for variant, tmpl in specs[name]:
                code = f"{preamble}\n{tmpl}\n{hdr}\n{sigs[name]}\n{body}\n}}\n"
                src_path = Path(td) / f"{name}_{variant}.metal"
                air_path = Path(td) / f"{name}_{variant}.air"
                src_path.write_text(code)
                res = subprocess.run(
                    [
                        "xcrun", "-sdk", "macosx", "metal",
                        "-std=metal3.1", "-Wall", "-Werror",
                        "-c", str(src_path), "-o", str(air_path),
                    ],
                    capture_output=True,
                    text=True,
                )
                assert res.returncode == 0, f"Metal compile failed for {name}:{variant}:\n{res.stderr}"
                assert air_path.exists() and air_path.stat().st_size > 0

    assert len(metal_sources_for_syntax_check()) >= 3


# ---------------------------------------------------------------------------
# 2. FastTreeVerifier vs Model(..., tree=...) vs Serial 1-Token AR Exactness
# ---------------------------------------------------------------------------


def _make_branching_tree(tokens: list[int], parents: list[int]) -> DraftTree:
    w = len(tokens)
    depths = [0] * w
    masks = [0] * w
    children: list[list[int]] = [[] for _ in range(w)]
    for i in range(w):
        p = parents[i]
        if i == 0:
            depths[i] = 0
            masks[i] = 1
        else:
            depths[i] = depths[p] + 1
            masks[i] = masks[p] | (1 << i)
            children[p].append(i)
    return DraftTree(
        tokens=np.array(tokens, dtype=np.int32),
        parents=np.array(parents, dtype=np.int32),
        depths=np.array(depths, dtype=np.int32),
        ancestor_masks=np.array(masks, dtype=np.uint32),
        children_of=children,
        node_q_cond=np.full(w, 0.5, dtype=np.float32),
        node_cal_prob=np.full(w, 0.5, dtype=np.float32),
        node_is_copy=np.zeros(w, dtype=bool),
    )


def test_fast_tree_verifier_and_reference_match_serial_ar_across_ring_wrap():
    """FastTreeVerifier (DecodeState) and verify_reference (Model tree=) match serial 1-token AR bit/float-exact across non-contiguous paths & sliding-window ring wrap."""
    model, _ = _make_tiny_inkling_model(seed=41)
    prompt = [3, 7, 11, 15, 19, 23]  # window=8 -> wraps after 2 more tokens!

    cache_fast = model.make_cache()
    cache_ref = model.make_cache()
    cache_ser = model.make_cache()

    for cache in (cache_fast, cache_ref, cache_ser):
        h, _ = model.forward(mx.array([prompt], dtype=mx.int32), cache, capture_ids=())
        mx.eval(h)

    verifier = FastTreeVerifier(model)

    # 3 rounds with branching trees & non-contiguous winning paths crossing window=8 wrap boundary!
    rounds_spec = [
        # Tree 1 (W=6): 0->1->4, 0->2->5, 0->3 ; pick non-contiguous path [0, 2, 5] (3 tokens -> offset 9 > window 8!)
        (_make_branching_tree([27, 31, 35, 39, 43, 47], [-1, 0, 0, 0, 1, 2]), [0, 2, 5]),
        # Tree 2 (W=5): 0->1->2, 0->3->4 ; pick [0, 3, 4] (offset 12, wrapped ring!)
        (_make_branching_tree([51, 55, 59, 63, 67], [-1, 0, 1, 0, 3]), [0, 3, 4]),
        # Tree 3 (W=4): 0->1->2->3 ; pick [0] only (reject all drafts!)
        (_make_branching_tree([71, 75, 79, 83], [-1, 0, 1, 2]), [0]),
        # Tree 4 (W=3): 0->1, 0->2 ; pick [0, 2]
        (_make_branching_tree([12, 14, 16], [-1, 0, 0]), [0, 2]),
    ]

    for r_idx, (tree, win_path) in enumerate(rounds_spec):
        logits_fast, caps_fast, commit_fast = verifier.verify(tree, cache_fast)
        logits_ref, caps_ref, commit_ref = verifier.verify(tree, cache_ref, force_reference=True)
        mx.eval(logits_fast, logits_ref, *caps_fast, *caps_ref)

        # Verify FastTreeVerifier and Model(..., tree=tree) agree on ALL W nodes!
        diff_fr = float(mx.max(mx.abs(logits_fast - logits_ref)).item())
        assert diff_fr < 1e-4, f"round {r_idx}: fast vs ref logits max diff = {diff_fr}"
        for ci, (cf, cr) in enumerate(zip(caps_fast, caps_ref)):
            cdiff = float(mx.max(mx.abs(cf - cr)).item())
            assert cdiff < 1e-4, f"round {r_idx} cap {ci}: max diff = {cdiff}"

        # Compare every node along the winning path against serial 1-token AR!
        ser_logits = []
        ser_caps = [[] for _ in model.capture_ids]
        for node in win_path:
            tok = int(tree.tokens[node])
            hs, cs = model.forward(mx.array([[tok]], dtype=mx.int32), cache_ser, capture_ids=model.capture_ids)
            ls = model.head(hs)[0, 0]
            mx.eval(ls, *cs)
            ser_logits.append(ls)
            for ci, c in enumerate(cs):
                ser_caps[ci].append(c[0, 0])

        for step_i, node in enumerate(win_path):
            diff_fs = float(mx.max(mx.abs(logits_fast[node] - ser_logits[step_i])).item())
            diff_rs = float(mx.max(mx.abs(logits_ref[node] - ser_logits[step_i])).item())
            assert diff_fs < 1e-4, f"round {r_idx} step {step_i}: fast vs serial diff = {diff_fs}"
            assert diff_rs < 1e-4, f"round {r_idx} step {step_i}: ref vs serial diff = {diff_rs}"
            assert int(mx.argmax(logits_fast[node]).item()) == int(mx.argmax(ser_logits[step_i]).item())
            for ci in range(len(model.capture_ids)):
                cd = float(mx.max(mx.abs(caps_fast[ci][0, node] - ser_caps[ci][step_i])).item())
                assert cd < 1e-4, f"round {r_idx} step {step_i} cap {ci}: fast vs serial diff = {cd}"

        commit_fast(win_path)
        commit_ref(win_path)

        # Verify cache offsets stay identical across all 3 caches!
        for v in range(len(model.visit_order)):
            assert int(cache_fast[2 * v].offset) == int(cache_ser[2 * v].offset)
            assert int(cache_ref[2 * v].offset) == int(cache_ser[2 * v].offset)


# ---------------------------------------------------------------------------
# 3. Runtime Auto-Detect & Zero-Regression Attachment Tests
# ---------------------------------------------------------------------------


def test_inkling_runtime_dflash2_autodetect_and_env_switches(tmp_path: Path, monkeypatch):
    """InklingRuntime attaches self.dflash2 when <model_dir>/drafter/config.json exists, leaves None when absent, and honors MTPLX_INKLING_DFLASH2=off / PATH."""
    model, full_cfg = _make_tiny_inkling_model(seed=53)
    drafter, raw_dcfg, raw_dweights = _make_tiny_dflash2_drafter(full_cfg["text_config"], seed=59, quant_bits=8)

    model_dir = tmp_path / "inkling_pack"
    model_dir.mkdir()

    # Patch heavy I/O loaders so InklingRuntime.__init__ runs purely in memory on CPU.
    monkeypatch.setattr(inkling_runtime, "load_target", lambda _p: (model, {}, full_cfg))
    monkeypatch.setattr(inkling_runtime, "VisionTower", lambda _cfg, _vis: SimpleNamespace(cfg={}, resident=False, nbytes=0))
    monkeypatch.setattr(inkling_runtime, "Drafter", lambda _p, _cfg, _m: _StubBundledDrafter())
    monkeypatch.setattr(inkling_runtime, "_load_tokenizer_resilient", lambda _p, _cfg: _StubTokenizer())
    monkeypatch.setattr(inkling_runtime.prompt_flash, "prove_at_load", lambda: {})
    monkeypatch.setattr(inkling_runtime.expert_fusion, "bind", lambda _m, _p: None)
    monkeypatch.setattr(inkling_runtime, "make_weights_resident", lambda *_a, **_k: None)
    monkeypatch.setattr(inkling_runtime, "FastDecoder", lambda _rt: _StubFastDecoder())
    monkeypatch.setattr(inkling_runtime._buffer_limits, "enable", lambda _n: None)
    monkeypatch.setattr(inkling_runtime.InklingRuntime, "measure_load_extra_bytes", lambda _self: 0)
    proofs = SimpleNamespace(identity={"build": "current"})
    model.proof_pack = lambda _dev: (proofs, "target-recipe")

    monkeypatch.delenv(DFLASH2_PATH_ENV, raising=False)
    monkeypatch.delenv(DFLASH2_MODE_ENV, raising=False)

    # Case A: No sidecar -> self.dflash2 is None, zero byte overhead!
    rt_absent = inkling_runtime.InklingRuntime(model_dir, mtp=True)
    assert rt_absent.dflash2 is None
    assert rt_absent.dflash2_bytes == 0
    assert rt_absent.dflash2_verifier is None
    ring_without = rt_absent.ring_bytes()

    # Case B: Sidecar present at <model_dir>/drafter/ -> auto-attached!
    sidecar_dir = model_dir / "drafter"
    sidecar_dir.mkdir()
    (sidecar_dir / "config.json").write_text(json.dumps(raw_dcfg))
    mx.save_safetensors(str(sidecar_dir / "model.safetensors"), raw_dweights)

    rt_present = inkling_runtime.InklingRuntime(model_dir, mtp=True)
    assert isinstance(rt_present.dflash2, DFlash2Bridge)
    assert rt_present.dflash2_bytes > 0
    assert isinstance(rt_present.dflash2_verifier, FastTreeVerifier)
    assert rt_present.ring_bytes() > ring_without
    assert rt_present.kernel_proofs is proofs
    producer = rt_present.dflash2.history_identity
    assert inkling_runtime.InklingRuntime(model_dir, mtp=True).dflash2.history_identity == producer

    # Case C: MTPLX_INKLING_DFLASH2=off disables auto-attach even when sidecar exists.
    monkeypatch.setenv(DFLASH2_MODE_ENV, "off")
    rt_off = inkling_runtime.InklingRuntime(model_dir, mtp=True)
    assert rt_off.dflash2 is None
    assert rt_off.dflash2_bytes == 0
    assert rt_off.dflash2_verifier is None

    # Case D: Explicit MTPLX_INKLING_DFLASH2_PATH attaches from arbitrary directory.
    monkeypatch.setenv(DFLASH2_MODE_ENV, "auto")
    other_dir = tmp_path / "external_dflash2"
    shutil.copytree(sidecar_dir, other_dir)
    empty_model_dir = tmp_path / "inkling_no_local_drafter"
    empty_model_dir.mkdir()
    monkeypatch.setenv(DFLASH2_PATH_ENV, str(other_dir))

    rt_explicit = inkling_runtime.InklingRuntime(empty_model_dir, mtp=True)
    assert isinstance(rt_explicit.dflash2, DFlash2Bridge)
    assert rt_explicit.dflash2_bytes > 0
    assert rt_explicit.dflash2.history_identity != producer

    monkeypatch.delenv(DFLASH2_PATH_ENV)
    proofs = SimpleNamespace(identity={"build": "changed"})
    assert inkling_runtime.InklingRuntime(model_dir, mtp=True).dflash2.history_identity != producer


# ---------------------------------------------------------------------------
# 4. End-to-End generation.py DFlash2 Integration (Greedy, Sampled, Copy,
#    Stop/MaxTokens, Rollback Switch, Session Restore, & Zero Regression)
# ---------------------------------------------------------------------------


def _call_generate(
    rt,
    prompt_ids: list[int],
    *,
    max_tokens: int = 18,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    stop_token_ids=None,
    seed: int = 123,
    capture_final_state: bool = False,
    session_bank=None,
    session_id=None,
):
    sampler = SamplerConfig(temperature=temperature, top_p=top_p, top_k=top_k)
    return inkling_generation.generate(
        rt,
        prompt_ids,
        max_tokens=max_tokens,
        sampler=sampler,
        depth=None,
        seed=seed,
        stop_token_ids=stop_token_ids if stop_token_ids is not None else set(),
        token_callback=None,
        prefill_callback=None,
        session_bank=session_bank,
        session_id=session_id,
        session_restore_mode="auto",
        session_template_hash=None,
        session_draft_head_identity=None,
        session_policy_fingerprint=None,
        capture_final_state=capture_final_state,
        commit_prompt_state_to_bank=False,
        vision_splice=None,
        constraint=None,
        abort_check=None,
        first_token_logprobs_top_k=None,
        store_prefix_snapshot=False,
    )


def test_generation_dflash2_greedy_exact_with_copy_splicing_and_rollback(monkeypatch):
    """End-to-end generation.py with DFlash2 + intra-turn copy splicing matches serial 1-token AR token-for-token, for both fast and reference verifier modes."""
    model, full_cfg = _make_tiny_inkling_model(seed=67)
    drafter, _, _ = _make_tiny_dflash2_drafter(full_cfg["text_config"], seed=71, block_size=5, sliding_window=12)

    # Repeating pattern in prompt triggers W1-6 PromptCopy splicing during decode!
    prompt = [5, 8, 13, 21, 5, 8, 13, 21, 34, 55]
    max_tokens = 18
    expected = _serial_ar_greedy(model, prompt, max_tokens=max_tokens)

    # 1. FastTreeVerifier enabled (default)
    monkeypatch.setenv(FAST_VERIFY_ENV, "1")
    bridge_fast = DFlash2Bridge(drafter, max_tree_width=12, max_children=4, nax=True)
    stub_dspark = _StubBundledDrafter(width=4, vocab=full_cfg["text_config"]["vocab_size"])
    rt_fast = _TinyInklingRuntime(model, dflash2=bridge_fast, drafter=stub_dspark)

    out_fast = _call_generate(rt_fast, prompt, max_tokens=max_tokens, temperature=0.0, capture_final_state=True)
    assert out_fast.tokens == expected
    assert len(out_fast.tokens) == max_tokens
    assert out_fast.finish_reason == "length"
    assert out_fast.stats.inkling_target_draw == "dflash2_tree_verify"
    assert out_fast.stats.verify_calls >= 1
    assert out_fast.stats.drafted_tokens > 0
    ds = out_fast.stats.inkling_draft_sampling
    assert ds["drafter"] == "dflash2"
    assert ds["draft_n"] == out_fast.stats.drafted_tokens
    assert ds["draft_n_accepted"] == out_fast.stats.accepted_drafts
    assert ds["tree_width"] >= 1.0
    assert ds["fast_verify"]["fast_rounds"] == out_fast.stats.verify_calls
    assert ds["fast_verify"]["reference_rounds"] == 0
    assert stub_dspark.propose_calls == 0  # Bundled DSpark never proposed when DFlash2 active!
    # Final state committed tokens[-1] so cache offset == len(prompt) + len(tokens)
    assert out_fast.final_state is not None
    assert int(out_fast.final_state.final_trunk_cache[0].offset) == len(prompt) + len(expected)
    assert stub_dspark.observed_rows == len(prompt) + len(expected)

    # 2. MTPLX_INKLING_DFLASH2_FAST_VERIFY=0 rollback switch -> reference path, IDENTICAL tokens!
    monkeypatch.setenv(FAST_VERIFY_ENV, "0")
    bridge_ref = DFlash2Bridge(drafter, max_tree_width=12, max_children=4, nax=True)
    rt_ref = _TinyInklingRuntime(model, dflash2=bridge_ref, drafter=None)
    out_ref = _call_generate(rt_ref, prompt, max_tokens=max_tokens, temperature=0.0, capture_final_state=True)
    assert out_ref.tokens == expected
    assert out_ref.stats.inkling_draft_sampling["fast_verify"]["reference_rounds"] == out_ref.stats.verify_calls
    assert out_ref.stats.inkling_draft_sampling["fast_verify"]["fast_rounds"] == 0


def test_generation_dflash2_stop_token_and_sampled_decode(monkeypatch):
    """DFlash2 generation respects stop_token_ids, max_tokens, and lossless sampled decode (temp=1.0, top_p=0.95, top_k=20)."""
    monkeypatch.setenv(FAST_VERIFY_ENV, "1")
    model, full_cfg = _make_tiny_inkling_model(seed=83)
    drafter, _, _ = _make_tiny_dflash2_drafter(full_cfg["text_config"], seed=89, block_size=5, sliding_window=12)
    prompt = [2, 4, 6, 8, 10, 12]

    # Stop token test: stop at the 6th greedy token!
    full_greedy = _serial_ar_greedy(model, prompt, max_tokens=15)
    stop_tok = full_greedy[5]
    expected_until_stop = _serial_ar_greedy(model, prompt, max_tokens=15, stop={stop_tok})

    rt_stop = _TinyInklingRuntime(model, dflash2=DFlash2Bridge(drafter, max_tree_width=10), drafter=None)
    out_stop = _call_generate(rt_stop, prompt, max_tokens=15, temperature=0.0, stop_token_ids={stop_tok})
    assert out_stop.tokens == expected_until_stop
    assert out_stop.tokens[-1] == stop_tok
    assert out_stop.finish_reason == "stop"

    # Sampled decode test (temperature=1.0, top_p=0.95, top_k=20)
    rt_samp = _TinyInklingRuntime(model, dflash2=DFlash2Bridge(drafter, max_tree_width=10), drafter=None)
    out_samp = _call_generate(
        rt_samp, prompt, max_tokens=14, temperature=1.0, top_p=0.95, top_k=20, seed=42
    )
    assert len(out_samp.tokens) == 14
    assert all(0 <= t < full_cfg["text_config"]["vocab_size"] for t in out_samp.tokens)
    assert out_samp.stats.inkling_draft_sampling["drafter"] == "dflash2"
    assert out_samp.stats.inkling_draft_sampling["method"] == "sampled"


def test_generation_dflash2_warm_restore_with_and_without_hidden(monkeypatch):
    """Warm prefix hit with cached hidden seeds DFlash2 cleanly; warm hit without hidden falls back cleanly to bundled DSpark."""
    monkeypatch.setenv(FAST_VERIFY_ENV, "1")
    model, full_cfg = _make_tiny_inkling_model(seed=97)
    drafter, _, _ = _make_tiny_dflash2_drafter(full_cfg["text_config"], seed=101, block_size=5, sliding_window=12)
    prompt = [4, 9, 14, 19, 24]
    expected = _serial_ar_greedy(model, prompt, max_tokens=10)

    def _prefill_state(include_hidden: bool):
        cache = model.make_cache()
        h, caps = model.forward(mx.array([prompt], dtype=mx.int32), cache, capture_ids=model.capture_ids)
        logits = model.head(h[:, -1:])
        hid = mx.concatenate([c[:, -1:, :] for c in caps], axis=-1) if include_hidden else None
        mx.eval(logits, *([hid] if hid is not None else []))
        return SimpleNamespace(
            trunk_cache=cache,
            logits=logits,
            hidden=hid,
            cached_tokens=len(prompt),
            suffix_tokens=0,
            prompt_eval_time_s=0.001,
            cache_hit=True,
            cache_source="session_bank",
            ssd_cache_hit=False,
            ssd_cached_tokens=0,
            ssd_restore_s=0.0,
            cache_restore_time_s=0.001,
            cache_miss_reason="",
            restore_mode="exact",
            prefill_store_snapshot={},
            restore_served={},
            gdn_boundaries=(),
        )

    # 1. Warm hit WITH cached hidden -> seeds DFlash2 and matches exact greedy AR!
    monkeypatch.setattr(inkling_generation, "restore_or_prefill_prompt_state", lambda *a, **k: _prefill_state(True))
    rt_warm = _TinyInklingRuntime(model, dflash2=DFlash2Bridge(drafter, max_tree_width=8), drafter=_StubBundledDrafter())
    out_warm = _call_generate(rt_warm, prompt, max_tokens=10, temperature=0.0)
    assert out_warm.tokens == expected
    assert out_warm.stats.inkling_draft_sampling["drafter"] == "dflash2"

    # 2. Warm hit WITHOUT cached hidden -> falls back cleanly to bundled DSpark and STILL matches exact greedy AR!
    monkeypatch.setattr(inkling_generation, "restore_or_prefill_prompt_state", lambda *a, **k: _prefill_state(False))
    stub_dspark = _StubBundledDrafter(width=4, vocab=full_cfg["text_config"]["vocab_size"])
    rt_fb = _TinyInklingRuntime(model, dflash2=DFlash2Bridge(drafter, max_tree_width=8), drafter=stub_dspark)
    out_fb = _call_generate(rt_fb, prompt, max_tokens=10, temperature=0.0)
    assert out_fb.tokens == expected
    assert "drafter" not in out_fb.stats.inkling_draft_sampling
    assert stub_dspark.propose_calls > 0


def test_dflash2_bridge_multi_turn_and_intra_turn_copy_splicing_exact(monkeypatch):
    """Multi-turn decode + explicit intra-turn copy chain splicing via FastTreeVerifier matches serial AR token-for-token."""
    monkeypatch.setenv(FAST_VERIFY_ENV, "1")
    model, full_cfg = _make_tiny_inkling_model(seed=113)
    drafter, _, _ = _make_tiny_dflash2_drafter(full_cfg["text_config"], seed=117, block_size=5, sliding_window=10)
    bridge = DFlash2Bridge(drafter, max_tree_width=12, max_children=4, nax=True)
    verifier = FastTreeVerifier(model)

    turn1_prompt = [3, 6, 9, 12, 15, 18]
    turn2_user = [21, 24, 27, 30]

    # Run turn 1 + turn 2 with serial 1-token AR ground truth
    ser_turn1 = _serial_ar_greedy(model, turn1_prompt, max_tokens=10)
    ser_turn2 = _serial_ar_greedy(model, turn1_prompt + ser_turn1 + turn2_user, max_tokens=12)

    # Run turn 1 + turn 2 incrementally on ONE persistent cache + ContextKv with copy_ids splicing!
    cache = model.make_cache()
    ctx = bridge.make_context()

    def _prefill_chunk(ids: list[int]) -> mx.array:
        h, caps = model.forward(mx.array([ids], dtype=mx.int32), cache, capture_ids=bridge.capture_ids)
        bridge.observe_committed(caps, ctx, first_pos=ctx.logical_len, record_undo=False)
        logits = model.head(h[:, -1:])
        mx.eval(logits)
        return logits[0, -1]

    def _decode_turn(first_logits: mx.array, total_tokens: int, full_prompt: list[int]) -> tuple[list[int], int]:
        toks = [int(mx.argmax(first_logits).item())]
        spliced_rounds = 0
        while len(toks) < total_tokens:
            rem = total_tokens - len(toks)
            # Supply a synthetic copy chain (including matching ground-truth suffix on half the rounds)
            copy_ids = [toks[-1], (toks[-1] + 1) % 96, (toks[-1] + 2) % 96][:rem]
            out = bridge.step(
                target_verify_fn=lambda tree: verifier.verify(tree, cache, capture_ids=bridge.capture_ids),
                embed_fn=model.embed_tokens,
                target_unembed=model.unembed,
                anchor_id=toks[-1],
                ctx=ctx,
                context_len=len(full_prompt) + len(toks),
                temperature=0.0,
                copy_ids=copy_ids,
                remaining=rem,
                use_metal=False,
            )
            if out.copy_spliced:
                spliced_rounds += 1
            toks.extend(out.emitted_tokens)
        # Commit final pending token of the turn (same as generation.py capture_final_state)
        _prefill_chunk([toks[-1]])
        return toks, spliced_rounds

    l1 = _prefill_chunk(turn1_prompt)
    got_turn1, s1 = _decode_turn(l1, 10, turn1_prompt)
    assert got_turn1 == ser_turn1
    assert s1 >= 1

    l2 = _prefill_chunk(turn2_user)
    got_turn2, s2 = _decode_turn(l2, 12, turn1_prompt + got_turn1 + turn2_user)
    assert got_turn2 == ser_turn2
    assert s2 >= 1
    assert ctx.logical_len == len(turn1_prompt) + len(got_turn1) + len(turn2_user) + len(got_turn2)


def test_generation_zero_regression_when_dflash2_absent():
    """When rt.dflash2 is None, Inkling generation takes the untouched bundled-DSpark path."""
    model, full_cfg = _make_tiny_inkling_model(seed=107)
    prompt = [1, 3, 5, 7, 9, 11]
    expected = _serial_ar_greedy(model, prompt, max_tokens=12)

    stub_dspark = _StubBundledDrafter(width=4, vocab=full_cfg["text_config"]["vocab_size"])
    rt = _TinyInklingRuntime(model, dflash2=None, drafter=stub_dspark)
    out = _call_generate(rt, prompt, max_tokens=12, temperature=0.0)
    assert out.tokens == expected
    assert stub_dspark.propose_calls > 0
    assert out.stats.inkling_target_draw != "dflash2_tree_verify"
    assert "drafter" not in out.stats.inkling_draft_sampling


def test_generation_dflash2_declines_presence_and_frequency_penalties():
    """Requests with non-zero presence_penalty or frequency_penalty must bypass DFlash2 and take
    the exact count-aware sampler path; DFlash2Bridge.step also fails closed if passed penalties."""
    from collections import Counter
    from mtplx.generation import _sample_from_logits

    model, full_cfg = _make_tiny_inkling_model(seed=131)
    drafter, _, _ = _make_tiny_dflash2_drafter(full_cfg["text_config"], seed=137, block_size=5, sliding_window=12)
    prompt = [3, 5, 7, 9, 11]

    for pen_kwargs in ({"presence_penalty": 1.2}, {"frequency_penalty": 0.9}):
        sampler = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0, **pen_kwargs)
        # Serial AR reference with exact count penalties.
        ref_cache = model.make_cache()
        h, _ = model.forward(mx.array([prompt], dtype=mx.int32), ref_cache, capture_ids=())
        logits = model.head(h[:, -1:])
        counts: Counter[int] = Counter()
        rng = np.random.default_rng(77)
        expected: list[int] = []
        tok, _ = _sample_from_logits(logits[0, -1], sampler, rng, token_counts=counts)
        counts[tok] += 1
        expected.append(tok)
        while len(expected) < 12:
            h, _ = model.forward(mx.array([[expected[-1]]], dtype=mx.int32), ref_cache, capture_ids=())
            logits = model.head(h)
            tok, _ = _sample_from_logits(logits[0, -1], sampler, rng, token_counts=counts)
            counts[tok] += 1
            expected.append(tok)

        stub_dspark = _StubBundledDrafter(width=4, vocab=full_cfg["text_config"]["vocab_size"])
        bridge = DFlash2Bridge(drafter, max_tree_width=10)
        rt = _TinyInklingRuntime(model, dflash2=bridge, drafter=stub_dspark)
        out = inkling_generation.generate(
            rt,
            prompt,
            max_tokens=12,
            sampler=sampler,
            depth=None,
            seed=77,
            stop_token_ids=set(),
            token_callback=None,
            prefill_callback=None,
            session_bank=None,
            session_id=None,
            session_restore_mode="auto",
            session_template_hash=None,
            session_draft_head_identity=None,
            session_policy_fingerprint=None,
            capture_final_state=False,
            commit_prompt_state_to_bank=False,
            vision_splice=None,
            constraint=None,
            abort_check=None,
            first_token_logprobs_top_k=None,
            store_prefix_snapshot=False,
        )
        assert out.tokens == expected
        assert stub_dspark.propose_calls > 0
        assert "drafter" not in out.stats.inkling_draft_sampling

        # Direct DFlash2Bridge.step fails closed if penalties are explicitly passed.
        with pytest.raises(ValueError, match="presence_penalty/frequency_penalty"):
            bridge.step(
                target_verify_fn=lambda _t: (mx.zeros((1, 1)), [], lambda _p: None),
                embed_fn=model.embed_tokens,
                target_unembed=model.unembed,
                anchor_id=1,
                ctx=bridge.make_context(),
                context_len=5,
                **pen_kwargs,
                use_metal=False,
            )


@pytest.mark.parametrize("window_mode", [False, True])
def test_tree_rel_attend_fp32_order_invariant_to_masked_siblings(window_mode: bool):
    """Verify row-shared mtplx_inkling_tree_rel_attend (both single-pass and generalized split-K)
    processes committed keys oldest->newest and tree ancestors in strict ascending depth order
    via metal::ctz(rem_mask), so masked siblings NEVER perturb FP32 online-softmax accumulation
    order and single-pass matches serial 1-token AR bit-for-bit across wrapped sliding rings."""
    sources = fast_verify_metal_sources_for_syntax_check()
    single_src = sources["tree_rel_attend_single"][1]
    split_src = sources["tree_rel_attend_split_partials"][1]
    assert "rgroup * RG + rl" in single_src
    assert "metal::ctz(rem_mask)" in single_src
    assert "for (int j = sg; j < rows; j += NSG)" not in single_src
    assert "rgroup * RG + rl" in split_src
    assert "metal::ctz(rem_mask)" in split_src
    assert "if (WINDOW)" in split_src

    rng = np.random.default_rng(31415 + int(window_mode))
    hd = 8
    ctx_len = 25
    win = 16 if window_mode else 0
    cap = win if window_mode else 32
    valid_cnt = min(ctx_len, win) if window_mode else ctx_len
    newest = 9  # wrapped sliding ring!

    kc = rng.normal(0.0, 0.5, size=(cap, hd)).astype(np.float32)
    vc = rng.normal(0.0, 0.5, size=(cap, hd)).astype(np.float32)
    k_path = rng.normal(0.0, 0.5, size=(3, hd)).astype(np.float32)
    v_path = rng.normal(0.0, 0.5, size=(3, hd)).astype(np.float32)
    k_sib = rng.normal(0.0, 0.5, size=(2, hd)).astype(np.float32)
    v_sib = rng.normal(0.0, 0.5, size=(2, hd)).astype(np.float32)
    q_node = rng.normal(0.0, 0.5, size=(hd,)).astype(np.float32)
    prof_node = rng.normal(0.0, 0.2, size=(64,)).astype(np.float32)
    sink_node = np.float32(0.17)

    def _take_step(m_old, l_old, acc_old, kv, vv, dist):
        dot = np.float32(0.0)
        for d in range(hd):
            dot = np.float32(dot + np.float32(q_node[d] * kv[d]))
        bias = prof_node[dist] if 0 <= dist < len(prof_node) else np.float32(0.0)
        logit = np.float32(dot + bias)
        m_new = np.float32(max(float(m_old), float(logit)))
        keep = np.float32(0.0) if np.isneginf(m_old) else np.float32(math.exp(float(np.float32(m_old - m_new))))
        w = np.float32(math.exp(float(np.float32(logit - m_new))))
        acc_new = np.array(
            [np.float32(np.float32(acc_old[d] * keep) + np.float32(w * vv[d])) for d in range(hd)],
            dtype=np.float32,
        )
        l_new = np.float32(np.float32(l_old * keep) + w)
        return m_new, l_new, acc_new

    def _sim_single(kc_in, vc_in, kr_in, vr_in, r, mask_r, depths_in, ctx_l, v_cnt, nw):
        depth_r = int(depths_in[r])
        m_run = np.float32(-np.inf)
        l_run = np.float32(0.0)
        acc = np.zeros(hd, dtype=np.float32)
        n_keys = v_cnt if window_mode else ctx_l
        for p in range(n_keys):
            if window_mode:
                age = (v_cnt - 1) - p
                dist = (age + 1) + depth_r
                if dist >= win:
                    continue
                slot = nw - age
                if slot < 0:
                    slot += cap
            else:
                slot = p
                dist = (ctx_l - p) + depth_r
            m_run, l_run, acc = _take_step(m_run, l_run, acc, kc_in[slot], vc_in[slot], dist)

        rem = int(mask_r)
        while rem:
            lsb = rem & -rem
            j = lsb.bit_length() - 1
            rem ^= lsb
            dist = depth_r - int(depths_in[j])
            if window_mode and (dist < 0 or dist >= win):
                continue
            m_run, l_run, acc = _take_step(m_run, l_run, acc, kr_in[j], vr_in[j], dist)

        m_old = m_run
        m_new = np.float32(max(float(m_old), float(sink_node)))
        keep = np.float32(0.0) if np.isneginf(m_old) else np.float32(math.exp(float(np.float32(m_old - m_new))))
        w = np.float32(math.exp(float(np.float32(sink_node - m_new))))
        acc = np.array([np.float32(acc[d] * keep) for d in range(hd)], dtype=np.float32)
        l_run = np.float32(np.float32(l_run * keep) + w)
        return np.array([np.float32(acc[d] / l_run) for d in range(hd)], dtype=np.float32)

    def _sim_split(kc_in, vc_in, kr_in, vr_in, r, mask_r, depths_in, ctx_l, v_cnt, nw, n_splits=4):
        depth_r = int(depths_in[r])
        n_keys = v_cnt if window_mode else ctx_l
        chunk = (n_keys + n_splits - 1) // n_splits
        pm = np.full(n_splits, -np.inf, dtype=np.float32)
        pl = np.zeros(n_splits, dtype=np.float32)
        po = np.zeros((n_splits, hd), dtype=np.float32)
        for sp in range(n_splits):
            m_run = np.float32(-np.inf)
            l_run = np.float32(0.0)
            acc = np.zeros(hd, dtype=np.float32)
            p_beg = sp * chunk
            p_end = min(p_beg + chunk, n_keys)
            for p in range(p_beg, p_end):
                if window_mode:
                    age = (v_cnt - 1) - p
                    dist = (age + 1) + depth_r
                    if dist >= win:
                        continue
                    slot = nw - age
                    if slot < 0:
                        slot += cap
                else:
                    slot = p
                    dist = (ctx_l - p) + depth_r
                m_run, l_run, acc = _take_step(m_run, l_run, acc, kc_in[slot], vc_in[slot], dist)
            if sp == n_splits - 1:
                rem = int(mask_r)
                while rem:
                    lsb = rem & -rem
                    j = lsb.bit_length() - 1
                    rem ^= lsb
                    dist = depth_r - int(depths_in[j])
                    if window_mode and (dist < 0 or dist >= win):
                        continue
                    m_run, l_run, acc = _take_step(m_run, l_run, acc, kr_in[j], vr_in[j], dist)
            pm[sp] = m_run
            pl[sp] = l_run
            po[sp] = acc
        big = np.float32(max(float(sink_node), float(np.max(pm))))
        denom = np.float32(math.exp(float(np.float32(sink_node - big))))
        out_acc = np.zeros(hd, dtype=np.float32)
        for sp in range(n_splits):
            w = np.float32(0.0) if np.isneginf(pm[sp]) else np.float32(math.exp(float(np.float32(pm[sp] - big))))
            denom = np.float32(denom + np.float32(pl[sp] * w))
            for d in range(hd):
                out_acc[d] = np.float32(out_acc[d] + np.float32(po[sp, d] * w))
        return np.array([np.float32(out_acc[d] / denom) for d in range(hd)], dtype=np.float32)

    # 1. Clean 3-node chain: 0 -> 1 -> 2 (query row r=2, mask=0b111)
    out_chain = _sim_single(kc, vc, k_path, v_path, 2, 0b111, [0, 1, 2], ctx_len, valid_cnt, newest)
    out_chain_sp = _sim_split(kc, vc, k_path, v_path, 2, 0b111, [0, 1, 2], ctx_len, valid_cnt, newest, n_splits=8)

    # 2. Branching tree with 2 masked siblings BEFORE our path:
    kr_branch = np.stack([k_path[0], k_sib[0], k_sib[1], k_path[1], k_path[2]])
    vr_branch = np.stack([v_path[0], v_sib[0], v_sib[1], v_path[1], v_path[2]])
    out_branch = _sim_single(kc, vc, kr_branch, vr_branch, 4, 0b11001, [0, 1, 1, 1, 2], ctx_len, valid_cnt, newest)
    out_branch_sp = _sim_split(kc, vc, kr_branch, vr_branch, 4, 0b11001, [0, 1, 1, 1, 2], ctx_len, valid_cnt, newest, n_splits=8)

    # 3. Serial 1-token AR after committing path[0] and path[1] into kc/vc!
    kc_ser = kc.copy()
    vc_ser = vc.copy()
    if window_mode:
        nw_ser = newest
        for step_i in (0, 1):
            nw_ser = (nw_ser + 1) % cap
            kc_ser[nw_ser] = k_path[step_i]
            vc_ser[nw_ser] = v_path[step_i]
        out_serial = _sim_single(
            kc_ser, vc_ser, k_path[2:3], v_path[2:3], 0, 0b1, [0], ctx_len + 2, min(ctx_len + 2, win), nw_ser
        )
    else:
        kc_ser[ctx_len] = k_path[0]
        vc_ser[ctx_len] = v_path[0]
        kc_ser[ctx_len + 1] = k_path[1]
        vc_ser[ctx_len + 1] = v_path[1]
        out_serial = _sim_single(
            kc_ser, vc_ser, k_path[2:3], v_path[2:3], 0, 0b1, [0], ctx_len + 2, ctx_len + 2, 0
        )

    # Row-shared single-pass is 0-ULP bit-identical across chain, masked siblings, AND serial 1-token AR!
    np.testing.assert_array_equal(out_branch.view(np.uint32), out_chain.view(np.uint32))
    np.testing.assert_array_equal(out_branch.view(np.uint32), out_serial.view(np.uint32))
    # Row-shared split-K (sliding AND global) is 0-ULP sibling-invariant & FP32-exact vs serial AR!
    np.testing.assert_array_equal(out_branch_sp.view(np.uint32), out_chain_sp.view(np.uint32))
    assert float(np.max(np.abs(out_branch_sp - out_serial))) < 1e-6


# ---------------------------------------------------------------------------
# 4b. Native ReplaySite Acceleration (Bucketing, Padding Parity, Split-K, Mock Site)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("units", [False, True], ids=["M1 to M4", "M5"])
def test_every_check_a_round_asks_for_has_a_size_that_is_ready(units, monkeypatch):
    """Near the end of an answer a check has as many rows as words are left. It runs in a size the idle server has
    proved, or the last words of every answer that ends at its limit leave the compiled engine."""
    from mtplx.models.inkling.dflash2 import fast_verify as fv
    from mtplx.models.inkling.dflash2.tree import AdaptiveTreeBudget, max_tree_width_for_context

    ready = set()

    class Proves:
        native_rounds = w1_native_rounds = 0

        def __init__(self, _rt):
            pass

        def verify_decode_state(self, tree, _cache, **_options):
            ready.add(tree.width)
            self.native_rounds += 1
            return mx.zeros((1,)), [], None

    budget = AdaptiveTreeBudget(max_width=16, nax=units)
    rt = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=mx.zeros((64, 4)))),
        dflash2=SimpleNamespace(budget=budget, capture_ids=(0,)),
    )
    monkeypatch.setattr(fv, "FastTreeVerifier", Proves)
    monkeypatch.setattr(fv.engine_site, "_synthetic_cache", lambda *_args: [])
    assert fv.prove(rt, 8192, lambda: False)

    widest = max_tree_width_for_context(100, max_width=budget.max_width, nax=units)
    assert {fv._replay_bucket(rows) for rows in range(2, widest + 1)} <= ready


def test_dflash2_native_replay_bucket_selection_and_padding():
    """Verify _replay_bucket(1..32), _row_group_layout, _pad_tree_inputs safety invariants, and ReplaySite config."""
    from mtplx.models.inkling.dflash2 import fast_verify as fv
    from mtplx.models.inkling.fast import engine_site

    # 1. Fixed bucket selection for every width 1..32: (4, 8, 12, 16, 32).
    assert fv._REPLAY_BUCKETS == (4, 8, 12, 16, 32)
    for r in range(1, 33):
        got = fv._replay_bucket(r)
        if r <= 4:
            assert got == 4
        elif r <= 8:
            assert got == 8
        elif r <= 12:
            assert got == 12
        elif r <= 16:
            assert got == 16
        else:
            assert got == 32

    # Balanced row-sharing layouts (RG <= 8, minimal NG = ceil(rows / 8))
    assert fv._row_group_layout(1) == (1, 1)
    assert fv._row_group_layout(4) == (4, 1)
    assert fv._row_group_layout(8) == (8, 1)
    assert fv._row_group_layout(12) == (6, 2)
    assert fv._row_group_layout(16) == (8, 2)
    assert fv._row_group_layout(32) == (8, 4)

    # 2. Padded tree array builder safety invariants across non-power-of-two and exact widths.
    conv_size = 4
    keep = conv_size - 1
    cases = [
        (2, [-1, 0]),
        (3, [-1, 0, 0]),
        (4, [-1, 0, 0, 1]),
        (6, [-1, 0, 0, 1, 1, 2]),
        (8, [-1, 0, 0, 1, 1, 2, 3, 5]),
        (9, [-1, 0, 0, 1, 1, 2, 2, 3, 4]),
        (11, [-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 7]),
        (12, [-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 7, 8]),
        (15, [-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 9, 10]),
        (16, [-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 9, 10, 12]),
        (20, [-1] + [i // 2 for i in range(19)]),
    ]
    for rows, parents in cases:
        tokens = [10 + i for i in range(rows)]
        tree = _make_branching_tree(tokens, parents)
        w_pad = fv._replay_bucket(rows)
        ids_pad, hist_pad, anc_pad, depths_pad, padded_tree = fv._pad_tree_inputs(tree, w_pad, conv_size)
        mx.eval(ids_pad, hist_pad, anc_pad, depths_pad)

        assert tuple(ids_pad.shape) == (w_pad,) and ids_pad.dtype == mx.int32
        assert tuple(hist_pad.shape) == (w_pad, conv_size) and hist_pad.dtype == mx.int32
        assert tuple(anc_pad.shape) == (w_pad,) and anc_pad.dtype == mx.uint32
        assert tuple(depths_pad.shape) == (w_pad,) and depths_pad.dtype == mx.int32
        assert padded_tree.width == w_pad

        # Real prefix [0..rows-1] is preserved identically.
        np.testing.assert_array_equal(np.asarray(ids_pad[:rows]), tree.tokens)
        np.testing.assert_array_equal(np.asarray(anc_pad[:rows]), tree.ancestor_masks)
        np.testing.assert_array_equal(np.asarray(depths_pad[:rows]), tree.depths)
        expected_hist = np.asarray(tree_conv_hist_indices(tree, conv_size))
        np.testing.assert_array_equal(np.asarray(hist_pad[:rows]), expected_hist)

        # Dummy rows [rows..w_pad-1] mirror root 0 safely with all indices < keep + rows.
        if w_pad > rows:
            assert np.all(np.asarray(ids_pad[rows:]) == int(tree.tokens[0]))
            assert np.all(np.asarray(anc_pad[rows:]) == np.uint32(1))
            assert np.all(np.asarray(depths_pad[rows:]) == 0)
            dummy_hist = np.asarray(hist_pad[rows:])
            assert np.all((dummy_hist >= 0) & (dummy_hist < keep + rows))
            assert np.all((dummy_hist >= 0) & (dummy_hist < conv_size))
            np.testing.assert_array_equal(dummy_hist[0], expected_hist[0])
            assert np.all(padded_tree.parents[rows:] == -1)

    # 3. ReplaySite factory attaches persistent site on rt with split=0, fence_strided=False, weight_tables.
    model, _ = _make_tiny_inkling_model(seed=141)
    rt = _TinyInklingRuntime(model, dflash2=None, drafter=None)
    replay = fv.site(rt)
    assert replay.name == fv.NAME == "inkling.dflash2_verify"
    assert replay._split == 0
    assert replay._fence_strided is False
    assert engine_site.weight_tables in replay._pin_live
    assert fv.site(rt) is replay


@pytest.mark.parametrize("rows", [2, 3, 5, 7, 9, 11, 13, 15])
def test_dflash2_padded_verify_exact_parity_vs_unpadded_and_reference_cpu(rows: int):
    """Padded verify_decode_state (W_pad in 4/8/12/16) matches unpadded verify_decode_state AND
    verify_reference on CPU for logits, captures, and committed KV/conv state across ring wrap."""
    from mtplx.models.inkling.dflash2 import fast_verify as fv
    from mtplx.models.inkling.fast.state import DecodeState

    model, _ = _make_tiny_inkling_model(seed=151 + rows)
    # Prompt length 7 -> window=8 wraps during verify/commit!
    prompt = [3 + (i * 5) % 80 for i in range(7)]

    cache_pad = model.make_cache()
    cache_unpad = model.make_cache()
    cache_ref = model.make_cache()
    for cache in (cache_pad, cache_unpad, cache_ref):
        h, _ = model.forward(mx.array([prompt], dtype=mx.int32), cache, capture_ids=())
        mx.eval(h)

    # Build a branching preorder tree of exact width `rows` with depth >= 1 (>= 2 when rows >= 3).
    parents = [-1]
    for i in range(1, rows):
        if i <= 3:
            parents.append(0)
        elif i % 2 == 0:
            parents.append(i - 2)
        else:
            parents.append(1)
    tokens = [10 + ((i * 7) % 80) for i in range(rows)]
    tree = _make_branching_tree(tokens, parents)
    deep_node = int(np.argmax(tree.depths))
    win_path = tree.path_to_root(deep_node)
    assert len(win_path) >= 2

    w_pad = fv._replay_bucket(rows)
    assert w_pad in fv._REPLAY_BUCKETS and w_pad >= rows

    # 1. Padded run through _run_verify_body + full-W_pad delta commit.
    state_pad = DecodeState(model, cache_pad[: 2 * len(model.visit_order)])
    state_pad.prepare()
    conv_size = int(model.config["sconv_kernel_size"])
    ids_pad, hist_pad, anc_pad, depths_pad, padded_tree = fv._pad_tree_inputs(tree, w_pad, conv_size)
    ctx_len = int(state_pad.length)
    valid_win = min(ctx_len, state_pad.window)
    n_splits_win = fv._window_n_splits(valid_win)
    n_splits_glob = fv._global_n_splits(ctx_len)
    first_local = next(v for v, loc in enumerate(state_pad.local) if loc)
    newest_win = (state_pad.cache[2 * first_local]._idx - 1) % state_pad.window if valid_win > 0 else 0
    params_win = mx.array([ctx_len, valid_win, newest_win, state_pad.window, n_splits_win], dtype=mx.uint32)
    params_glob = mx.array([ctx_len, ctx_len, 0, 0, n_splits_glob], dtype=mx.uint32)

    logits_full, caps_full, deltas_pad = fv._run_verify_body(
        model,
        ids_pad,
        hist_pad,
        anc_pad,
        depths_pad,
        params_win,
        params_glob,
        state_pad,
        padded_tree,
        tuple(model.capture_ids),
        ctx_len=ctx_len,
        n_splits_win=n_splits_win,
        n_splits_glob=n_splits_glob,
        metal_on=False,
    )
    logits_pad = logits_full[0, :rows, :]
    caps_pad = [c[:, :rows, :] for c in caps_full]

    # 2. Unpadded verify_decode_state and verify_reference.
    verifier = FastTreeVerifier(model)
    logits_unpad, caps_unpad, commit_unpad = verifier.verify_decode_state(tree, cache_unpad, use_metal=False)
    logits_ref, caps_ref, commit_ref = verifier.verify_reference(tree, cache_ref)

    mx.eval(
        logits_full, logits_pad, logits_unpad, logits_ref,
        *caps_full, *caps_pad, *caps_unpad, *caps_ref,
        *[a for d in deltas_pad for a in d.arrays()],
    )

    # 1. Dummy rows [rows..w_pad-1] mirror root row 0 (identical argmax + FP32 parity; 0-ULP on
    #    8-row-aligned AMX tiles M in {8, 16} while M in {4, 12} can differ by ~1e-7 in CPU sgemm
    #    between the 8-row tile and 4-row tail microkernel).
    for r_dummy in range(rows, w_pad):
        diff_d0 = float(mx.max(mx.abs(logits_full[0, r_dummy] - logits_full[0, 0])).item())
        assert diff_d0 < 1e-5, f"rows={rows} (W_pad={w_pad}): dummy row {r_dummy} vs row 0 diff={diff_d0}"
        assert int(mx.argmax(logits_full[0, r_dummy]).item()) == int(mx.argmax(logits_full[0, 0]).item())
        if w_pad in (8, 16):
            np.testing.assert_array_equal(
                np.asarray(logits_full[0, r_dummy]).view(np.uint32),
                np.asarray(logits_full[0, 0]).view(np.uint32),
            )

    # 2. Padded (W_pad) vs unpadded (rows) vs verify_reference (rows):
    #    On CPU, Apple Accelerate sgemm chooses M-dependent microkernel tiling (~1e-6 FP32 rounding
    #    between M=rows and M=W_pad), so check tight FP32 parity + exact argmax on every row, AND
    #    verify bit-exactness of tree primitives (tree_short_conv, tree_relative_bias, compaction).
    diff_pu = float(mx.max(mx.abs(logits_pad - logits_unpad)).item())
    diff_pr = float(mx.max(mx.abs(logits_pad - logits_ref)).item())
    assert diff_pu < 1e-4, f"rows={rows} (W_pad={w_pad}): pad vs unpad logits max_diff={diff_pu}"
    assert diff_pr < 1e-4, f"rows={rows} (W_pad={w_pad}): pad vs ref logits max_diff={diff_pr}"
    for r in range(rows):
        assert int(mx.argmax(logits_pad[r]).item()) == int(mx.argmax(logits_unpad[r]).item())
        assert int(mx.argmax(logits_pad[r]).item()) == int(mx.argmax(logits_ref[r]).item())

    for ci, (cp, cu, cr) in enumerate(zip(caps_pad, caps_unpad, caps_ref)):
        assert float(mx.max(mx.abs(cp - cu)).item()) < 1e-4, f"rows={rows} cap {ci}: pad vs unpad diff"
        assert float(mx.max(mx.abs(cp - cr)).item()) < 1e-4, f"rows={rows} cap {ci}: pad vs ref diff"

    # 3. Bit-exact (0 ULP) verification of tree primitives under W_pad padding!
    rng = np.random.default_rng(700 + rows)
    x_real = mx.array(rng.standard_normal((1, rows, 32)).astype(np.float32))
    x_pad = mx.concatenate([x_real, mx.repeat(x_real[:, :1, :], w_pad - rows, axis=1)], axis=1)
    prev_tail = mx.array(rng.standard_normal((1, 3, 32)).astype(np.float32))
    conv_w = mx.array(rng.standard_normal((4, 32)).astype(np.float32))
    co_real, _ = tree_short_conv(x_real, prev_tail, conv_w, tree)
    co_pad, _ = tree_short_conv(x_pad, prev_tail, conv_w, padded_tree)
    mx.eval(co_real, co_pad)
    np.testing.assert_array_equal(
        np.asarray(co_pad[:, :rows, :]).view(np.uint32), np.asarray(co_real).view(np.uint32)
    )
    profs_real = mx.array(rng.standard_normal((1, rows, 4, 16)).astype(np.float32))
    profs_pad = mx.concatenate([profs_real, mx.repeat(profs_real[:, :1, :, :], w_pad - rows, axis=1)], axis=1)
    sink_real = mx.array(rng.standard_normal((1, rows, 4)).astype(np.float32))
    sink_pad = mx.concatenate([sink_real, mx.repeat(sink_real[:, :1, :], w_pad - rows, axis=1)], axis=1)
    b_real = tree_relative_bias(profs_real, sink_real, ctx_len, tree, window=8)
    b_pad = tree_relative_bias(profs_pad, sink_pad, ctx_len, padded_tree, window=8)
    mx.eval(b_real, b_pad)
    np.testing.assert_array_equal(
        np.asarray(b_pad[:, :, :rows, : ctx_len + rows]).view(np.uint32),
        np.asarray(b_real[:, :, :, : ctx_len + rows]).view(np.uint32),
    )
    assert np.all(np.isneginf(np.asarray(b_pad[:, :, :rows, ctx_len + rows : ctx_len + w_pad])))
    np.testing.assert_array_equal(
        np.asarray(b_pad[:, :, :rows, -1:]).view(np.uint32),
        np.asarray(b_real[:, :, :, -1:]).view(np.uint32),
    )
    # Bit-exact compaction of padded W_pad deltas vs unpadded deltas!
    d0 = deltas_pad[0]
    sk_p, sv_p, ot_p = compact_tree_kv_conv_fast(
        d0.keys, d0.values, [cache_pad[1][s] for s in range(4)], d0.taps, win_path, use_metal=False
    )
    sk_s, sv_s, ot_s = compact_tree_kv_conv_fast(
        d0.keys[:, :, :rows, :],
        d0.values[:, :, :rows, :],
        [cache_pad[1][s] for s in range(4)],
        [t[:, :rows, :] for t in d0.taps],
        win_path,
        use_metal=False,
    )
    mx.eval(sk_p, sv_p, *ot_p, sk_s, sv_s, *ot_s)
    np.testing.assert_array_equal(np.asarray(sk_p).view(np.uint32), np.asarray(sk_s).view(np.uint32))
    np.testing.assert_array_equal(np.asarray(sv_p).view(np.uint32), np.asarray(sv_s).view(np.uint32))
    for tp, ts in zip(ot_p, ot_s):
        np.testing.assert_array_equal(np.asarray(tp).view(np.uint32), np.asarray(ts).view(np.uint32))

    # 4. Commit winning path using FULL W_pad deltas (zero pre-slicing!) and compare cache state.
    fv.compact_tree_kv_conv_into_state(state_pad, deltas_pad, win_path, use_metal=False)
    commit_unpad(win_path)
    commit_ref(win_path)

    for visit, layer_idx in enumerate(model.visit_order):
        kv_p, conv_p = cache_pad[2 * visit], cache_pad[2 * visit + 1]
        kv_u, conv_u = cache_unpad[2 * visit], cache_unpad[2 * visit + 1]
        kv_r, conv_r = cache_ref[2 * visit], cache_ref[2 * visit + 1]
        assert int(kv_p.offset) == int(kv_u.offset) == int(kv_r.offset) == len(prompt) + len(win_path)
        mx.eval(kv_p.keys, kv_p.values, kv_u.keys, kv_u.values, kv_r.keys, kv_r.values)
        if model.layers[layer_idx].sliding:
            kp_t, vp_t = inkling_model.temporal_order_kv(kv_p, kv_p.keys, kv_p.values)
            ku_t, vu_t = inkling_model.temporal_order_kv(kv_u, kv_u.keys, kv_u.values)
            kr_t, vr_t = inkling_model.temporal_order_kv(kv_r, kv_r.keys, kv_r.values)
            mx.eval(kp_t, vp_t, ku_t, vu_t, kr_t, vr_t)
            assert float(mx.max(mx.abs(kp_t - ku_t)).item()) < 1e-4
            assert float(mx.max(mx.abs(vp_t - vu_t)).item()) < 1e-4
            assert float(mx.max(mx.abs(kp_t - kr_t)).item()) < 1e-4
            assert float(mx.max(mx.abs(vp_t - vr_t)).item()) < 1e-4
        else:
            n = int(kv_p.offset)
            assert float(mx.max(mx.abs(kv_p.keys[:, :, :n, :] - kv_u.keys[:, :, :n, :])).item()) < 1e-4
            assert float(mx.max(mx.abs(kv_p.values[:, :, :n, :] - kv_u.values[:, :, :n, :])).item()) < 1e-4
            assert float(mx.max(mx.abs(kv_p.keys[:, :, :n, :] - kv_r.keys[:, :, :n, :])).item()) < 1e-4
            assert float(mx.max(mx.abs(kv_p.values[:, :, :n, :] - kv_r.values[:, :, :n, :])).item()) < 1e-4
        for slot in range(4):
            mx.eval(conv_p[slot], conv_u[slot], conv_r[slot])
            assert float(mx.max(mx.abs(conv_p[slot] - conv_u[slot])).item()) < 1e-4
            assert float(mx.max(mx.abs(conv_p[slot] - conv_r[slot])).item()) < 1e-4


def test_dflash2_global_n_splits_bucketing_and_params_mx_passthrough(monkeypatch):
    """Verify _window_n_splits / _global_n_splits bands, row-shared dispatch grids,
    zero-copy/zero-cast tree_heads_prep_fast, and direct params_mx pass-through."""
    from mtplx.models.inkling.dflash2 import fast_verify as fv

    # 1. Context band bucketing (both sliding window and global)
    assert fv._window_n_splits(0) == 1
    assert fv._window_n_splits(255) == 1
    assert fv._window_n_splits(256) == 32
    assert fv._window_n_splits(1024) == 32

    assert fv._global_n_splits(0) == 1
    assert fv._global_n_splits(1) == 1
    assert fv._global_n_splits(255) == 1
    assert fv._global_n_splits(256) == 16
    assert fv._global_n_splits(1024) == 16
    assert fv._global_n_splits(2048) == 16
    assert fv._global_n_splits(2049) == 32
    assert fv._global_n_splits(8192) == 32
    assert fv._global_n_splits(8193) == 64
    assert fv._global_n_splits(16384) == 64
    assert fv._global_n_splits(32768) == 64
    assert fv._global_n_splits(32769) == 128
    assert fv._global_n_splits(200000) == 128

    # 2. Pure-CPU mock dispatch verifying params_mx object identity & row-shared grids (zero GPU ops!).
    calls: list[tuple[str, dict]] = []

    def _fake_kernel(tag: str):
        def _run(**kw):
            calls.append((tag, kw))
            return [mx.zeros(shape, dtype=dt) for shape, dt in zip(kw["output_shapes"], kw["output_dtypes"])]
        return _run

    monkeypatch.setattr(fv, "_gpu_ready", lambda _um: True)
    monkeypatch.setattr(fv, "_tree_rel_attend_single_kernel", lambda: _fake_kernel("single"))
    monkeypatch.setattr(fv, "_tree_rel_attend_split_partials_kernel", lambda: _fake_kernel("partials"))
    monkeypatch.setattr(fv, "_tree_rel_attend_split_merge_kernel", lambda: _fake_kernel("merge"))

    w, qh, kh, hd, ext = 16, 8, 4, 32, 16
    tree = _make_branching_tree(list(range(w)), [-1] + [0] * (w - 1))
    q = mx.zeros((1, w, qh, hd), dtype=mx.float32)
    kc = mx.zeros((1, kh, 64, hd), dtype=mx.float32)
    vc = mx.zeros((1, kh, 64, hd), dtype=mx.float32)
    kr = mx.zeros((1, kh, w, hd), dtype=mx.float32)
    vr = mx.zeros((1, kh, w, hd), dtype=mx.float32)
    prof = mx.zeros((1, w, qh, ext), dtype=mx.float32)
    sink = mx.zeros((1, w, qh), dtype=mx.float32)
    gate = mx.zeros((1, w, qh * hd), dtype=mx.float32)
    anc = mx.array(tree.ancestor_masks, dtype=mx.uint32)
    deps = mx.array(tree.depths, dtype=mx.int32)

    # Case A: Sliding window with valid_count < 256 -> row-shared single kernel, exact params identity.
    params_win1 = mx.array([64, 64, 17, 64, 1], dtype=mx.uint32)
    out_w1 = tree_rel_attend_fast(
        q, kc, vc, kr, vr, prof, sink, tree,
        ctx_len=64, valid_count=64, newest=17, window=64,
        gate_logits=gate, anc_masks_mx=anc, depths_mx=deps,
        params_mx=params_win1, use_metal=True,
    )
    assert tuple(out_w1.shape) == (1, w, qh * hd)
    assert len(calls) == 1 and calls[0][0] == "single"
    assert calls[0][1]["inputs"][-1] is params_win1
    # w=16 -> rg=8, ng=2 -> row-shared grid (ng * 32 * rg, kh, 1)
    assert calls[0][1]["grid"] == (2 * (32 * 8), kh, 1)
    assert calls[0][1]["threadgroup"] == (32 * 8, 1, 1)
    assert ("RG", 8) in calls[0][1]["template"]

    # Case A2: Sliding window with valid_count >= 256 -> generalized row-shared split-K (WINDOW=True)!
    calls.clear()
    params_win32 = mx.array([3000, 1024, 17, 1024, 32], dtype=mx.uint32)
    out_w8 = tree_rel_attend_fast(
        q, kc, vc, kr, vr, prof, sink, tree,
        ctx_len=3000, valid_count=1024, newest=17, window=1024,
        gate_logits=gate, anc_masks_mx=anc, depths_mx=deps,
        params_mx=params_win32, use_metal=True,
    )
    assert tuple(out_w8.shape) == (1, w, qh * hd)
    assert [c[0] for c in calls] == ["partials", "merge"]
    assert calls[0][1]["inputs"][-1] is params_win32
    assert ("WINDOW", True) in calls[0][1]["template"]
    assert calls[0][1]["grid"] == (32 * 2 * (32 * 8), kh, 1)
    assert calls[0][1]["threadgroup"] == (32 * 8, 1, 1)

    # Case A3: W=12 balanced row-sharing layout -> RG=6, NG=2!
    calls.clear()
    w12 = 12
    tree12 = _make_branching_tree(list(range(w12)), [-1] + [0] * (w12 - 1))
    tree_rel_attend_fast(
        q[:, :w12], kc, vc, kr[:, :, :w12], vr[:, :, :w12], prof[:, :w12], sink[:, :w12], tree12,
        ctx_len=1024, valid_count=1024, newest=17, window=1024,
        gate_logits=gate[:, :w12], anc_masks_mx=anc[:w12], depths_mx=deps[:w12],
        params_mx=params_win32, use_metal=True,
    )
    assert [c[0] for c in calls] == ["partials", "merge"]
    assert ("RG", 6) in calls[0][1]["template"] and ("NG", 2) in calls[0][1]["template"]
    assert calls[0][1]["grid"] == (32 * 2 * (32 * 6), kh, 1)
    assert calls[0][1]["threadgroup"] == (32 * 6, 1, 1)

    # Case B: Global with n_splits_override=1 -> row-shared single kernel even when ctx_len > split_threshold!
    calls.clear()
    params_g1 = mx.array([5000, 5000, 0, 0, 1], dtype=mx.uint32)
    tree_rel_attend_fast(
        q, kc, vc, kr, vr, prof, sink, tree,
        ctx_len=5000, valid_count=5000, newest=0, window=0,
        gate_logits=gate, anc_masks_mx=anc, depths_mx=deps,
        params_mx=params_g1, n_splits_override=1, use_metal=True,
    )
    assert len(calls) == 1 and calls[0][0] == "single"
    assert calls[0][1]["inputs"][-1] is params_g1
    assert calls[0][1]["grid"] == (2 * (32 * 8), kh, 1)

    # Case C: Global with n_splits_override in (8, 16, 32, 64) -> split-K partials + merge with exact grids.
    for ns in (8, 16, 32, 64):
        calls.clear()
        params_gs = mx.array([2500, 2500, 0, 0, ns], dtype=mx.uint32)
        out_s = tree_rel_attend_fast(
            q, kc, vc, kr, vr, prof, sink, tree,
            ctx_len=2500, valid_count=2500, newest=0, window=0,
            gate_logits=gate, anc_masks_mx=anc, depths_mx=deps,
            params_mx=params_gs, n_splits_override=ns, use_metal=True,
        )
        assert tuple(out_s.shape) == (1, w, qh * hd)
        assert [c[0] for c in calls] == ["partials", "merge"]
        assert calls[0][1]["inputs"][-1] is params_gs
        assert calls[1][1]["inputs"][-1] is params_gs
        assert ("WINDOW", False) in calls[0][1]["template"]
        # w=16 -> rg=8, ng=2
        assert calls[0][1]["grid"] == (ns * 2 * (32 * 8), kh, 1)
        assert calls[1][1]["grid"] == (hd * qh, w, 1)

    # Case D: tree_heads_prep_fast passes strided 3D slices & BF16 scales directly (0 copy/cast launches!).
    hp_calls: list[dict] = []

    def _fake_hp(**kw):
        hp_calls.append(kw)
        return [mx.zeros(shape, dtype=dt) for shape, dt in zip(kw["output_shapes"], kw["output_dtypes"])]

    monkeypatch.setattr(fv, "_tree_heads_prep_kernel", lambda: _fake_hp)
    joined = mx.zeros((1, 8, qh * hd + qh * 4 + 2 * kh * hd), dtype=mx.bfloat16)
    q_slice = joined[..., : qh * hd]
    r_slice = joined[..., qh * hd : qh * hd + qh * 4]
    k_c = mx.zeros((1, 8, kh * hd), dtype=mx.bfloat16)
    v_c = mx.zeros((1, 8, kh * hd), dtype=mx.bfloat16)
    q_sc = mx.ones((qh, hd), dtype=mx.bfloat16)
    r_sc = mx.ones((qh, 4), dtype=mx.bfloat16)
    fake_layer = SimpleNamespace(
        cfg={
            "qk_l2_clip_threshold": 10.0,
            "rel_l2_clip_threshold": 10.0,
            "use_value_norm_no_gamma": True,
            "log_scaling_n_floor": 512,
            "log_scaling_alpha": 0.1,
        },
        q_scale=q_sc,
        r_scale=r_sc,
        sliding=False,
        eps=1e-6,
    )
    tree_heads_prep_fast(
        fake_layer, q_slice, r_slice, k_c, v_c,
        mx.zeros((8,), dtype=mx.int32), mx.array(100, dtype=mx.uint32), use_metal=True,
    )
    assert len(hp_calls) == 1
    hp_in = hp_calls[0]["inputs"]
    # Exact object identity -> zero reshape copy on strided slices, zero float32 cast on BF16 scales!
    assert hp_in[0] is q_slice
    assert hp_in[1] is r_slice
    assert hp_in[2] is k_c
    assert hp_in[3] is v_c
    assert hp_in[4] is q_sc and hp_in[4].dtype == mx.bfloat16
    assert hp_in[5] is r_sc and hp_in[5].dtype == mx.bfloat16
    assert ("SQ", mx.bfloat16) in hp_calls[0]["template"]
    assert ("SR", mx.bfloat16) in hp_calls[0]["template"]


def test_dflash2_mock_replay_site_integration_and_fallbacks(monkeypatch):
    """Verify FastTreeVerifier ReplaySite lifecycle (plan/begin/finish/native), env rollback,
    declined site fallback, ring_skew refusal, and exact commit on padded W_pad deltas."""
    from mtplx.models.inkling.dflash2 import fast_verify as fv
    from mtplx.models.inkling.fast import engine_site

    model, _ = _make_tiny_inkling_model(seed=163)
    prompt = [4, 8, 12, 16, 20, 24]
    num_visits = len(model.visit_order)
    n_cap = len(model.capture_ids)

    class _MockTicket:
        def __init__(self, kind: str, *, native: bool = False, outputs=None, reason: str = ""):
            self.kind = kind
            self.native = native
            self.outputs = outputs
            self.reason = reason
            self.finished_outputs = None

        def finish(self, outputs) -> None:
            self.finished_outputs = list(outputs)

    class _MockReplaySite:
        def __init__(self):
            self.name = fv.NAME
            self._declined = False
            self.plan_mode = "warming"  # warming | record | native
            self.last_decline = ""
            self.plan_calls: list[tuple] = []
            self.begin_calls: list[tuple] = []
            self.refusals: list[str] = []
            self.tickets: list[_MockTicket] = []
            self.recorded_outputs: dict[tuple, list[mx.array]] = {}

        def declined(self) -> bool:
            return self._declined

        def refuse(self, reason: str) -> None:
            self.last_decline = reason
            self.refusals.append(reason)

        def plan(self, geometry, *, family=None, **_kw) -> bool:
            self.plan_calls.append((geometry, family))
            if self.plan_mode == "warming":
                self.last_decline = "warming"
                return False
            self.last_decline = ""
            return True

        def begin(self, geometry, inputs, *, planned=False, started=None, **_kw) -> _MockTicket:
            self.begin_calls.append((geometry, list(inputs), planned))
            if self.plan_mode == "native":
                t = _MockTicket("native", native=True, outputs=self.recorded_outputs[geometry])
            else:
                t = _MockTicket("record", native=False, reason="recording")
            self.tickets.append(t)
            return t

    def _prefilled_cache():
        c = model.make_cache()
        h, _ = model.forward(mx.array([prompt], dtype=mx.int32), c, capture_ids=())
        mx.eval(h)
        return c

    rt = _TinyInklingRuntime(model, dflash2=None, drafter=None)
    mock_site = _MockReplaySite()
    object.__setattr__(rt, fv._ATTRIBUTE, mock_site)
    verifier = FastTreeVerifier(rt)

    # Enable native replay gate on CPU while keeping _gpu_ready=False (ZERO GPU dispatches!).
    monkeypatch.setenv(fv.NATIVE_REPLAY_ENV, "1")
    monkeypatch.setattr(fv, "_replay_ready", lambda _um: True)
    monkeypatch.setattr(fv.engine_runtime, "mode", lambda: "1")

    tree6 = _make_branching_tree([28, 32, 36, 40, 44, 48], [-1, 0, 0, 1, 1, 2])
    win_path = [0, 2, 5]

    # Reference ground truth on tree6
    cache_ref = _prefilled_cache()
    ref_logits, ref_caps, ref_commit = verifier.verify_reference(tree6, cache_ref)
    mx.eval(ref_logits, *ref_caps)

    # 1. Warming round: plan() returns False -> runs _run_verify_body at W_pad=8, two idle rows behind the six.
    cache_w = _prefilled_cache()
    w_logits, w_caps, w_commit = verifier.verify_decode_state(tree6, cache_w, use_metal=True)
    mx.eval(w_logits, *w_caps)
    assert tuple(w_logits.shape) == (6, model.config["vocab_size"])
    assert len(mock_site.plan_calls) == 1
    assert len(mock_site.begin_calls) == 0
    geom8 = (8, 1, 1, tuple(model.capture_ids), engine_site.identity(rt))
    assert mock_site.plan_calls[0] == (geom8, geom8)
    assert verifier.mlx_replay_rounds == 1
    assert verifier.native_rounds == 0
    assert verifier.last_route == "fast_replay_mlx:warming"
    assert verifier.replay_buckets[8] == 1
    assert float(mx.max(mx.abs(w_logits - ref_logits)).item()) < 1e-4

    # 2. Recording round: plan() True, begin() returns record ticket, finish() captures W_pad=8 outputs.
    mock_site.plan_mode = "record"
    cache_rec = _prefilled_cache()
    rec_logits, rec_caps, _ = verifier.verify_decode_state(tree6, cache_rec, use_metal=True)
    mx.eval(rec_logits, *rec_caps)
    assert len(mock_site.begin_calls) == 1
    b_geom, b_inputs, b_planned = mock_site.begin_calls[0]
    assert b_geom == geom8 and b_planned is True
    # Inputs layout: [ids_pad, hist_idx_pad, anc_masks_pad, depths_pad, params_win, params_glob, pos, *kv_and_tails]
    # Unused newest_a/count_a scalars are omitted so every input is bound (prevents site._dump KeyError(-1)).
    assert len(b_inputs) == 7 + 6 * num_visits
    assert tuple(b_inputs[0].shape) == (8,) and b_inputs[0].dtype == mx.int32
    assert tuple(b_inputs[1].shape) == (8, 4) and b_inputs[1].dtype == mx.int32
    assert tuple(b_inputs[2].shape) == (8,) and b_inputs[2].dtype == mx.uint32
    assert tuple(b_inputs[3].shape) == (8,) and b_inputs[3].dtype == mx.int32
    assert tuple(b_inputs[4].shape) == (5,) and b_inputs[4].dtype == mx.uint32
    assert tuple(b_inputs[5].shape) == (5,) and b_inputs[5].dtype == mx.uint32
    assert b_inputs[6].dtype == mx.uint32
    rec_ticket = mock_site.tickets[-1]
    assert rec_ticket.finished_outputs is not None
    assert len(rec_ticket.finished_outputs) == 1 + n_cap + 6 * num_visits
    mock_site.recorded_outputs[geom8] = rec_ticket.finished_outputs
    assert verifier.mlx_replay_rounds == 2
    assert verifier.last_route == "fast_replay_record"
    np.testing.assert_array_equal(np.asarray(rec_logits).view(np.uint32), np.asarray(w_logits).view(np.uint32))

    # 3. Native round: ticket.native=True serves outputs WITHOUT calling _run_verify_body!
    body_calls = {"n": 0}
    orig_body = fv._run_verify_body

    def _spy_body(*args, **kwargs):
        body_calls["n"] += 1
        return orig_body(*args, **kwargs)

    monkeypatch.setattr(fv, "_run_verify_body", _spy_body)
    mock_site.plan_mode = "native"
    cache_nat = _prefilled_cache()
    nat_logits, nat_caps, nat_commit = verifier.verify_decode_state(tree6, cache_nat, use_metal=True)
    mx.eval(nat_logits, *nat_caps)
    assert body_calls["n"] == 0  # Native replay never built an MLX graph!
    assert verifier.native_rounds == 1
    assert verifier.last_route == "fast_native_w8"
    assert verifier.last_decline is None
    assert mock_site.tickets[-1].finished_outputs is not None
    assert tuple(nat_logits.shape) == (6, model.config["vocab_size"])
    # Bit-identical to the recorded W_pad=8 forward, and FP32-exact vs unpadded reference!
    np.testing.assert_array_equal(np.asarray(nat_logits).view(np.uint32), np.asarray(rec_logits).view(np.uint32))
    assert float(mx.max(mx.abs(nat_logits - ref_logits)).item()) < 1e-4
    for nc, rc_rec, rc_ref in zip(nat_caps, rec_caps, ref_caps):
        assert tuple(nc.shape) == (1, 6, model.config["hidden_size"])
        np.testing.assert_array_equal(np.asarray(nc).view(np.uint32), np.asarray(rc_rec).view(np.uint32))
        assert float(mx.max(mx.abs(nc - rc_ref)).item()) < 1e-4

    # Commit on padded W_pad=8 native deltas matches warming W_pad=8 bit-for-bit AND matches reference!
    nat_commit(win_path)
    w_commit(win_path)
    ref_commit(win_path)
    for visit, layer_idx in enumerate(model.visit_order):
        kv_n, conv_n = cache_nat[2 * visit], cache_nat[2 * visit + 1]
        kv_w, conv_w = cache_w[2 * visit], cache_w[2 * visit + 1]
        kv_r, conv_r = cache_ref[2 * visit], cache_ref[2 * visit + 1]
        assert int(kv_n.offset) == int(kv_w.offset) == int(kv_r.offset) == len(prompt) + len(win_path)
        if model.layers[layer_idx].sliding:
            kn_t, vn_t = inkling_model.temporal_order_kv(kv_n, kv_n.keys, kv_n.values)
            kw_t, vw_t = inkling_model.temporal_order_kv(kv_w, kv_w.keys, kv_w.values)
            kr_t, vr_t = inkling_model.temporal_order_kv(kv_r, kv_r.keys, kv_r.values)
            mx.eval(kn_t, vn_t, kw_t, vw_t, kr_t, vr_t)
            np.testing.assert_array_equal(np.asarray(kn_t).view(np.uint32), np.asarray(kw_t).view(np.uint32))
            np.testing.assert_array_equal(np.asarray(vn_t).view(np.uint32), np.asarray(vw_t).view(np.uint32))
            assert float(mx.max(mx.abs(kn_t - kr_t)).item()) < 1e-4
            assert float(mx.max(mx.abs(vn_t - vr_t)).item()) < 1e-4
        else:
            n = int(kv_n.offset)
            mx.eval(kv_n.keys, kv_n.values, kv_w.keys, kv_w.values, kv_r.keys, kv_r.values)
            np.testing.assert_array_equal(
                np.asarray(kv_n.keys[:, :, :n, :]).view(np.uint32),
                np.asarray(kv_w.keys[:, :, :n, :]).view(np.uint32),
            )
            np.testing.assert_array_equal(
                np.asarray(kv_n.values[:, :, :n, :]).view(np.uint32),
                np.asarray(kv_w.values[:, :, :n, :]).view(np.uint32),
            )
            assert float(mx.max(mx.abs(kv_n.keys[:, :, :n, :] - kv_r.keys[:, :, :n, :])).item()) < 1e-4
            assert float(mx.max(mx.abs(kv_n.values[:, :, :n, :] - kv_r.values[:, :, :n, :])).item()) < 1e-4
        for slot in range(4):
            mx.eval(conv_n[slot], conv_w[slot], conv_r[slot])
            np.testing.assert_array_equal(
                np.asarray(conv_n[slot]).view(np.uint32), np.asarray(conv_w[slot]).view(np.uint32)
            )
            assert float(mx.max(mx.abs(conv_n[slot] - conv_r[slot])).item()) < 1e-4

    # 4. Rollback via MTPLX_INKLING_DFLASH2_NATIVE_REPLAY=0 -> eager fallback.
    monkeypatch.setenv(fv.NATIVE_REPLAY_ENV, "0")
    assert fv.native_replay_enabled() is False
    cache_off = _prefilled_cache()
    off_logits, _, _ = verifier.verify_decode_state(tree6, cache_off, use_metal=True)
    mx.eval(off_logits)
    assert body_calls["n"] == 1
    assert verifier.fast_rounds == 1
    assert verifier.last_decline == "native_disabled_by_env"
    assert float(mx.max(mx.abs(off_logits - ref_logits)).item()) < 1e-4

    # 5. Fallback when replay.declined() is True -> eager fallback.
    monkeypatch.setenv(fv.NATIVE_REPLAY_ENV, "1")
    mock_site._declined = True
    cache_dec = _prefilled_cache()
    dec_logits, _, _ = verifier.verify_decode_state(tree6, cache_dec, use_metal=True)
    mx.eval(dec_logits)
    assert body_calls["n"] == 2
    assert verifier.fast_rounds == 2
    assert verifier.last_decline == "engine_unavailable"

    # 6. Fallback on ring_skew -> calls replay.refuse("ring_skew") and falls back cleanly.
    mock_site._declined = False
    cache_skew = _prefilled_cache()
    from mtplx.models.inkling.fast.state import DecodeState
    DecodeState(model, cache_skew[: 2 * num_visits]).prepare()
    local_visits = [v for v, idx in enumerate(model.visit_order) if model.layers[idx].sliding]
    assert len(local_visits) >= 2
    # Skew the second local visit's _idx so state_inputs detects ring_skew!
    cache_skew[2 * local_visits[1]]._idx = (cache_skew[2 * local_visits[1]]._idx + 1) % model.config["sliding_window_size"] or 1
    # Note: DecodeState.prepare() re-checks _is_ring; make offset >= window so skewed _idx in [1..window] stays ring-valid!
    for v in range(num_visits):
        cache_skew[2 * v].offset = model.config["sliding_window_size"]
    cache_skew[2 * local_visits[0]]._idx = 2
    cache_skew[2 * local_visits[1]]._idx = 3
    verifier.verify_decode_state(tree6, cache_skew, use_metal=True)
    assert "ring_skew" in mock_site.refusals
    assert verifier.last_decline == "ring_skew"
    assert verifier.fast_rounds == 3

    # 7. Stats report all native replay counters & buckets cleanly.
    st = verifier.stats()
    assert st["native_rounds"] == 1
    assert st["mlx_replay_rounds"] == 2
    assert st["fast_rounds"] == 3
    assert st["reference_rounds"] == 1
    assert st["replay_buckets"] == {8: 3}

    # 8. warm() skips cleanly when disabled or on CPU, and measures verify_ms across (4, 8, 12, 16) when live.
    monkeypatch.setenv(fv.NATIVE_REPLAY_ENV, "0")
    w_rep = fv.warm(rt)
    assert w_rep["skipped"] == "disabled"
    monkeypatch.setenv(fv.NATIVE_REPLAY_ENV, "1")
    monkeypatch.setattr(fv, "_replay_ready", lambda _um: False)
    w_rep_cpu = fv.warm(rt)
    assert w_rep_cpu["skipped"] == "no_gpu"

    # Mock live warm() pass on CPU verifying (4, 8, 12, 16) recording + 2 timed native replays!
    class _WarmMockSite:
        def __init__(self):
            self.name = fv.NAME
            self.counters = {"native": 0}
            self._seen: dict[tuple, list[mx.array]] = {}

        def declined(self) -> bool:
            return False

        def plan(self, geometry, **_kw) -> bool:
            return True

        def begin(self, geometry, inputs, **_kw):
            if geometry in self._seen:
                self.counters["native"] += 1
                return _MockTicket("native", native=True, outputs=self._seen[geometry])

            t = _MockTicket("record", native=False, reason="recording")
            orig_finish = t.finish

            def _capture(outs):
                orig_finish(outs)
                self._seen[geometry] = list(outs)

            t.finish = _capture
            return t

        def report(self) -> dict:
            return {"native": self.counters["native"]}

    warm_site = _WarmMockSite()
    object.__setattr__(rt, fv._ATTRIBUTE, warm_site)
    monkeypatch.setattr(fv, "_replay_ready", lambda _um: True)
    monkeypatch.setattr(fv.engine_runtime, "available", lambda: True)
    monkeypatch.setattr(fv.engine_site, "_synthetic_cache", lambda _rt, _len, _seed: _prefilled_cache())
    w_live = fv.warm(rt, widths=(4, 8, 12, 16), length=12)
    assert set(w_live["widths"].keys()) == {4, 8, 12, 16}
    assert set(w_live["verify_ms"].keys()) == {4, 8, 12, 16}
    for bw in (4, 8, 12, 16):
        assert w_live["widths"][bw]["live"] is True
        assert w_live["widths"][bw]["verify_ms"] == w_live["verify_ms"][bw]
        assert w_live["verify_ms"][bw] > 0.0
    # 1 live check + 2 timed native replays per bucket = 12 native calls total.
    assert warm_site.counters["native"] == 12


@pytest.mark.parametrize("nax_hw", [True, False])
def test_inkling_runtime_warms_and_calibrates_dflash2_budget(tmp_path: Path, monkeypatch, nax_hw: bool):
    """InklingRuntime.__init__ calls fast_verify.warm with NAX vs non-NAX reachable widths
    and calibrates self.dflash2.budget with measured verify_ms (never blocking load on failure)."""
    import mtplx.nax_detect as nax_detect
    from mtplx.models.inkling.dflash2 import fast_verify as fv

    monkeypatch.setattr(nax_detect, "nax_available", lambda: nax_hw)

    model, full_cfg = _make_tiny_inkling_model(seed=173)
    _, raw_dcfg, raw_dweights = _make_tiny_dflash2_drafter(full_cfg["text_config"], seed=179, quant_bits=8)

    model_dir = tmp_path / "inkling_cal_pack"
    sidecar_dir = model_dir / "drafter"
    sidecar_dir.mkdir(parents=True)
    (sidecar_dir / "config.json").write_text(json.dumps(raw_dcfg))
    mx.save_safetensors(str(sidecar_dir / "model.safetensors"), raw_dweights)

    monkeypatch.setattr(inkling_runtime, "load_target", lambda _p: (model, {}, full_cfg))
    monkeypatch.setattr(inkling_runtime, "VisionTower", lambda _cfg, _vis: SimpleNamespace(cfg={}, resident=False, nbytes=0))
    monkeypatch.setattr(inkling_runtime, "Drafter", lambda _p, _cfg, _m: None)
    monkeypatch.setattr(inkling_runtime, "_load_tokenizer_resilient", lambda _p, _cfg: _StubTokenizer())
    monkeypatch.setattr(inkling_runtime.prompt_flash, "prove_at_load", lambda: {})
    monkeypatch.setattr(inkling_runtime.expert_fusion, "bind", lambda _m, _p: None)
    monkeypatch.setattr(inkling_runtime, "make_weights_resident", lambda *_a, **_k: None)
    monkeypatch.setattr(inkling_runtime, "FastDecoder", lambda _rt: _StubFastDecoder())
    monkeypatch.setattr(inkling_runtime._buffer_limits, "enable", lambda _n: None)
    monkeypatch.setattr(inkling_runtime.InklingRuntime, "measure_load_extra_bytes", lambda _self: 0)
    monkeypatch.setattr(inkling_runtime, "fast_enabled", lambda: True)
    monkeypatch.setattr(inkling_runtime, "wide_copy_widths", lambda _m: ())
    monkeypatch.setattr(inkling_runtime.engine_site, "warm", lambda _rt, **_k: {"widths": {}})
    monkeypatch.setattr(inkling_runtime.engine_site, "health", lambda: {"executor": {"pool_bytes": 0}})
    monkeypatch.setattr(inkling_runtime._engine_runtime, "release_idle_temporaries", lambda: 0)
    # Pretend GPU is active ONLY inside runtime.py's module-level mx checks without dispatching any Metal kernels!
    fake_mx = SimpleNamespace(
        default_device=lambda: "gpu_sentinel",
        gpu="gpu_sentinel",
        metal=SimpleNamespace(is_available=lambda: True),
        eval=mx.eval,
        clear_cache=lambda: None,
    )
    monkeypatch.setattr(inkling_runtime, "mx", fake_mx)
    model.proof_pack = lambda _dev: ({}, None)
    monkeypatch.delenv(DFLASH2_PATH_ENV, raising=False)
    monkeypatch.delenv(DFLASH2_MODE_ENV, raising=False)

    warm_calls: list[tuple] = []
    expected_widths = (4, 8, 12, 16) if nax_hw else (4, 8)
    all_measured = {4: 24.5, 8: 33.0, 12: 46.0, 16: 60.0}
    measured = {w: all_measured[w] for w in expected_widths}

    def _fake_warm(_rt, widths=(4, 8, 12, 16)):
        warm_calls.append(tuple(widths))
        return {
            "widths": {w: {"live": True, "verify_ms": all_measured[w]} for w in widths},
            "verify_ms": {w: all_measured[w] for w in widths},
        }

    monkeypatch.setattr(fv, "warm", _fake_warm)
    rt = inkling_runtime.InklingRuntime(model_dir, mtp=True)
    assert warm_calls == [expected_widths]
    assert rt.dflash2 is not None
    assert rt.dflash2.budget.nax is nax_hw
    assert rt.dflash2_warm["verify_ms"] == measured
    assert rt.dflash2.budget.calibrated_buckets == measured
    assert rt.dflash2.budget._base_ms[4] == pytest.approx(24.5)
    assert rt.dflash2.budget._base_ms[8] == pytest.approx(33.0)
    if nax_hw:
        assert rt.dflash2.budget._base_ms[12] == pytest.approx(46.0)
        assert rt.dflash2.budget._base_ms[16] == pytest.approx(60.0)

    # Failure during fast_verify.warm must NEVER block model load!
    monkeypatch.setattr(fv, "warm", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("synthetic warm fail")))
    rt_err = inkling_runtime.InklingRuntime(model_dir, mtp=True)
    assert rt_err.dflash2 is not None
    assert "synthetic warm fail" in rt_err.dflash2_warm["error"]


# ---------------------------------------------------------------------------
# 5. GPU Metal Parity Suite (Skipped on CPU; Run by Coordinator on GPU)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    _FORCE_CPU_ENV or not (mx.metal.is_available() and mx.default_device() == mx.gpu),
    reason="GPU Metal parity check requires Metal GPU device (unset MLX_DEFAULT_DEVICE=cpu)",
)
def test_gpu_metal_fast_verify_kernels_parity():
    """Verify compiled Metal tree kernels match bridge.py/CPU references within BF16/FP32 Class-C tolerance."""
    rng = np.random.default_rng(2026)
    tree = _make_branching_tree([10, 11, 12, 13, 14, 15, 16, 17], [-1, 0, 0, 1, 1, 2, 3, 5])
    w = tree.width
    hist_idx = tree_conv_hist_indices(tree, 4)

    # 1. Static + Dynamic tree_short_conv_fast
    x = mx.array(rng.standard_normal((1, w, 256)).astype(np.float32), dtype=mx.bfloat16)
    prev = mx.array(rng.standard_normal((1, 3, 256)).astype(np.float32), dtype=mx.float32)
    weight = mx.array(rng.standard_normal((4, 256)).astype(np.float32), dtype=mx.float32)
    add = mx.array(rng.standard_normal((1, w, 256)).astype(np.float32), dtype=mx.bfloat16)

    out_m, hist_m = tree_short_conv_fast(x, prev, weight, tree, hist_idx=hist_idx, add=add, out_dtype=mx.bfloat16, use_metal=True)
    out_r, hist_r = tree_short_conv(x, prev, weight, tree, add=add, out_dtype=mx.bfloat16)
    mx.eval(out_m, hist_m, out_r, hist_r)
    assert float(mx.max(mx.abs(out_m.astype(mx.float32) - out_r.astype(mx.float32))).item()) < 2e-2
    assert float(mx.max(mx.abs(hist_m - hist_r)).item()) < 1e-5

    dyn_w = mx.array(rng.standard_normal((8 * 4, 64)).astype(np.float32), dtype=mx.bfloat16)
    drive = mx.array(rng.standard_normal((1, w, 64)).astype(np.float32), dtype=mx.bfloat16)
    out_dm, _ = tree_short_conv_fast(x, prev, weight, tree, hist_idx=hist_idx, dynamic_weight=dyn_w, drive=drive, use_metal=True)
    out_dr, _ = tree_short_conv(x, prev, weight, tree, dynamic_weight=dyn_w, drive=drive)
    mx.eval(out_dm, out_dr)
    dm_f, dr_f = out_dm.astype(mx.float32), out_dr.astype(mx.float32)
    rel_rms_d = float((mx.sqrt(mx.mean((dm_f - dr_f) ** 2)) / mx.maximum(mx.sqrt(mx.mean(dr_f ** 2)), 1e-6)).item())
    assert rel_rms_d < 1e-2, f"dynamic conv rel_rms={rel_rms_d}"

    # 2. tree_rel_attend_fast (sliding window + global single + global split-K)
    qh, kh, hd, ext = 24, 8, 128, 32
    q = mx.array(rng.standard_normal((1, w, qh, hd)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    kr = mx.array(rng.standard_normal((1, kh, w, hd)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    vr = mx.array(rng.standard_normal((1, kh, w, hd)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    prof = mx.array(rng.standard_normal((1, w, qh, ext)).astype(np.float32) * 0.1, dtype=mx.bfloat16)
    sink = mx.array(rng.standard_normal((1, w, qh)).astype(np.float32) * 0.1, dtype=mx.bfloat16)
    gate = mx.array(rng.standard_normal((1, w, qh * hd)).astype(np.float32) * 0.2, dtype=mx.bfloat16)

    # 2a. Sliding window ring (wrapped!) — both single-pass and split-K
    win = 16
    kc_w = mx.array(rng.standard_normal((1, kh, win, hd)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    vc_w = mx.array(rng.standard_normal((1, kh, win, hd)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    att_wm = tree_rel_attend_fast(
        q, kc_w, vc_w, kr, vr, prof, sink, tree,
        ctx_len=25, valid_count=win, newest=8, window=win, gate_logits=gate, use_metal=True,
    )
    att_wm_split = tree_rel_attend_fast(
        q, kc_w, vc_w, kr, vr, prof, sink, tree,
        ctx_len=25, valid_count=win, newest=8, window=win, gate_logits=gate,
        use_metal=True, split_threshold=8,
    )
    att_wr = tree_rel_attend_fast(
        q, kc_w, vc_w, kr, vr, prof, sink, tree,
        ctx_len=25, valid_count=win, newest=8, window=win, gate_logits=gate, use_metal=False,
    )
    mx.eval(att_wm, att_wm_split, att_wr)
    assert float(mx.max(mx.abs(att_wm.astype(mx.float32) - att_wr.astype(mx.float32))).item()) < 3e-2
    assert float(mx.max(mx.abs(att_wm_split.astype(mx.float32) - att_wr.astype(mx.float32))).item()) < 3e-2

    # 2b. tree_heads_prep_fast on strided slices + BF16 scales (zero copy/cast)
    rd = 16
    joined_proj = mx.array(
        rng.standard_normal((1, w, qh * hd + qh * rd + 2 * kh * hd)).astype(np.float32) * 0.2,
        dtype=mx.bfloat16,
    )
    q_s = joined_proj[..., : qh * hd]
    r_s = joined_proj[..., qh * hd : qh * hd + qh * rd]
    k_c = joined_proj[..., qh * hd + qh * rd : qh * hd + qh * rd + kh * hd]
    v_c = joined_proj[..., qh * hd + qh * rd + kh * hd :]
    hp_layer = SimpleNamespace(
        cfg={
            "qk_l2_clip_threshold": 10.0,
            "rel_l2_clip_threshold": 10.0,
            "use_value_norm_no_gamma": True,
            "log_scaling_n_floor": 16,
            "log_scaling_alpha": 0.1,
        },
        q_scale=mx.array(rng.uniform(0.5, 1.5, size=(qh, hd)).astype(np.float32), dtype=mx.bfloat16),
        r_scale=mx.array(rng.uniform(0.5, 1.5, size=(qh, rd)).astype(np.float32), dtype=mx.bfloat16),
        sliding=False,
        eps=1e-6,
    )
    depths_mx = mx.array(tree.depths, dtype=mx.int32)
    pos_mx = mx.array(64, dtype=mx.uint32)
    qh_m, rh_m, kh_m, vh_m = tree_heads_prep_fast(hp_layer, q_s, r_s, k_c, v_c, depths_mx, pos_mx, use_metal=True)
    qh_r, rh_r, kh_r, vh_r = tree_heads_prep_fast(hp_layer, q_s, r_s, k_c, v_c, depths_mx, pos_mx, use_metal=False)
    mx.eval(qh_m, rh_m, kh_m, vh_m, qh_r, rh_r, kh_r, vh_r)
    for got_a, ref_a in ((qh_m, qh_r), (rh_m, rh_r), (kh_m, kh_r), (vh_m, vh_r)):
        assert float(mx.max(mx.abs(got_a.astype(mx.float32) - ref_a.astype(mx.float32))).item()) < 2e-2

    # 2b. Global split-K (forced via split_threshold=16)
    ctx_g = 64
    kc_g = mx.array(rng.standard_normal((1, kh, 128, hd)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    vc_g = mx.array(rng.standard_normal((1, kh, 128, hd)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    att_gm = tree_rel_attend_fast(
        q, kc_g, vc_g, kr, vr, prof, sink, tree,
        ctx_len=ctx_g, valid_count=ctx_g, newest=0, window=0, gate_logits=gate,
        use_metal=True, split_threshold=16,
    )
    att_gr = tree_rel_attend_fast(
        q, kc_g, vc_g, kr, vr, prof, sink, tree,
        ctx_len=ctx_g, valid_count=ctx_g, newest=0, window=0, gate_logits=gate,
        use_metal=False,
    )
    mx.eval(att_gm, att_gr)
    assert float(mx.max(mx.abs(att_gm.astype(mx.float32) - att_gr.astype(mx.float32))).item()) < 3e-2

    # 3. compact_tree_kv_conv_fast
    tails = [mx.array(rng.standard_normal((1, 3, c)).astype(np.float32)) for c in (128, 128, 256, 256)]
    taps = [mx.array(rng.standard_normal((1, w, c)).astype(np.float32)) for c in (128, 128, 256, 256)]
    path_rows = [0, 2, 5, 7]
    sk_m, sv_m, ot_m = compact_tree_kv_conv_fast(kr, vr, tails, taps, path_rows, use_metal=True)
    sk_r, sv_r, ot_r = compact_tree_kv_conv_fast(kr, vr, tails, taps, path_rows, use_metal=False)
    mx.eval(sk_m, sv_m, *ot_m, sk_r, sv_r, *ot_r)
    assert bool(mx.array_equal(sk_m, sk_r).item())
    assert bool(mx.array_equal(sv_m, sv_r).item())
    for tm, tr in zip(ot_m, ot_r):
        assert bool(mx.array_equal(tm, tr).item())
