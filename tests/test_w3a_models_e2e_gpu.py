# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Wave 3A-3 Real-Model Live M5 Max GPU E2E Parity & Vision Fast-Lane Suite.

Exercises all Wave 3A-3 deliverables sequentially on real cached packs (NEVER
loading Flash-Next; unloading & clearing Metal cache between packs per Law 5):

1. Universal V3 fences & route plans across all 6 V3 model families
   (``qwen3_5``, ``qwen3_5_moe``, ``qwen4``, ``qwen4_moe``, ``qwen4_exp``,
   ``inkling2_loop``) plus strict Law 2 cell-fencing and zero S-Mode overhead
   when ``compute_mode == "lossless"``.
2. Real Qwen3.5-4B (``Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed``):
   - V3 pure-Metal ``v3_gdn_tree`` (chain + branching tree + zero-bleed commit),
     ``v3_gqa_paged_attend`` (``DIM_MAJOR_V``), and cell-fenced ``v3_dense_mlp``
     (``4 <= M <= 8`` GEMV; ``M == 1`` and ``M > 8`` preserved on stock/Class-A).
   - Live text turn + real synthetic PNG image turn + cached follow-up turn
     proving zero slow fallback, exact parity, session cache hit, and route counters.
3. Real Qwen3.8-27B (``Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed``):
   - All 64 layers wired (48 GDN ``Hv=48,Hk=16`` + 16 GQA ``Hq=24,Hkv=4,D=256`` +
     64 mixed Q4/g32 & Q8/g64 dense MLPs ``5120x17408``).
   - Text + code turn (greedy + Qwen 3.8 native ``temperature=1.0, top_p=0.95, top_k=20``)
     + real PNG image turn + cached follow-up turn using 27B's 333-tensor BF16 vision tower.
   - Lossless vs opt-in S-Mode parity receipt (``TieredRotKVCache``, ``Dv`` GDN state
     compression, prefill-only W4A8 with hard decode refusal, Law 1 vision untouched).
4. Real Inkling-2-Mini (``Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed``):
   - ``native_engine_active == True`` + W8 8-row short-conv M5 regression guard.
   - Untouched W8 B1 oracle vs ``bfloat_mma`` and ``cached_residual_mix`` parity +
     provisional tok/s.
   - C++ ``llguidance`` packed bitmask + ``V3SpeculativeVerifier`` GPU constrained
     JSON schema turn bit-identical to host fallback.
   - Law 1 real synthetic PNG encoding through Inkling's 422-tensor BF16 vision tower.

All reported throughput figures are clearly labeled PROVISIONAL (active laptop).
"""

from __future__ import annotations

import gc
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from PIL import Image
import pytest

from mtplx import demotions, dense_mrope
from mtplx.backends import fences
from mtplx.constrained import constraint_spec_from_response_format
from mtplx.engine.contracts import ChipTier, ComputeMode, KvLayout
from mtplx.generation import generate_mtpk
from mtplx.models.inkling import generation as inkling_gen
from mtplx.models.inkling.fast.decoder import (
    SHORT_CONV_8ROW_M5_REGRESSION_ROWS,
    short_conv_8row_guard,
)
from mtplx.models.inkling.protocol import completion_text
from mtplx.models.qwen35_v3_wiring import (
    V3PagedKvLayerState,
    V3SModeDenseContext,
    install_v3_dense_wiring,
    reset_v3_dense_route_counts,
    uninstall_v3_dense_wiring,
    v3_dense_route_counts,
    v3_tree_verify_and_commit,
    v3_wiring_receipt,
)
from mtplx.runtime import load as load_runtime
from mtplx.sampling import SamplerConfig
from mtplx.session_bank import SessionBank
from mtplx.smode import smode_bytes_allocated, smode_pipelines_built
from mtplx.vision import load_vision_tower, vision_spec_for_model_dir
from mtplx.vision.processing import decode_image, image_pad_token_count, preprocess_images
from mtplx.vision.splice import VisionSplice

def _resolve_pack_path(env_var: str, default_name: str) -> Path:
    override = os.environ.get(env_var, "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".mtplx" / "models" / default_name


_LIVE_E2E_GPU_ENABLED = os.environ.get("MTPLX_RUN_LIVE_E2E_GPU") == "1"
PACK_4B = _resolve_pack_path(
    "MTPLX_TEST_4B_MODEL_PATH",
    "Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed",
)
STAGED_4B_VISION = (
    Path(os.environ["MTPLX_TEST_4B_VISION_PATH"]).expanduser()
    if os.environ.get("MTPLX_TEST_4B_VISION_PATH", "").strip()
    else PACK_4B
)
PACK_27B = _resolve_pack_path(
    "MTPLX_TEST_27B_MODEL_PATH",
    "Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed",
)
PACK_INKLING = _resolve_pack_path(
    "MTPLX_TEST_INKLING_MODEL_PATH",
    "Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed",
)


def _require_gpu() -> None:
    if not _LIVE_E2E_GPU_ENABLED:
        pytest.skip("Real-weight live GPU E2E tests require explicit MTPLX_RUN_LIVE_E2E_GPU=1")
    if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
        pytest.skip("Metal GPU required for W3A-3 live GPU tests")


def _release_gpu_memory() -> None:
    """Law 5: reclaim Metal buffers AFTER the caller clears its runtime references."""
    gc.collect()
    try:
        mx.synchronize()
    except Exception:
        pass
    try:
        mx.clear_cache()
    except Exception:
        pass
    gc.collect()


def _make_synthetic_png_bytes(width: int = 128, height: int = 128) -> bytes:
    """Create a real deterministic 4-quadrant geometric RGB PNG in memory."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    hh, hw = height // 2, width // 2
    arr[:hh, :hw] = (220, 40, 40)       # top-left red
    arr[:hh, hw:] = (40, 190, 60)       # top-right green
    arr[hh:, :hw] = (45, 95, 225)       # bottom-left blue
    arr[hh:, hw:] = (235, 210, 45)      # bottom-right yellow
    # High-contrast center square so patch embeddings carry crisp spatial structure.
    arr[hh - 16 : hh + 16, hw - 16 : hw + 16] = (245, 245, 245)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _content_digest_64(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def _clone_hybrid_caches(src_caches: list[Any], model: Any, *, max_tokens: int = 512) -> tuple[list[Any], list[Any]]:
    """Build two independent exact copies of a prefilled hybrid trunk cache:

    - ``ref_caches``: stock mlx-lm KVCache / ArraysCache copies
    - ``v3_caches``: stock ArraysCache copies for GDN layers + pre-reserved
      ``V3PagedKvLayerState`` (``DIM_MAJOR_V``) copies populated with identical KV
      for full-attention layers.
    """
    from mlx_lm.models.cache import ArraysCache, KVCache

    text_model = getattr(model, "language_model", model)
    inner = getattr(text_model, "model", text_model)
    layers = list(inner.layers)

    ref_caches: list[Any] = []
    v3_caches: list[Any] = []
    for layer, src in zip(layers, src_caches):
        if getattr(layer, "is_linear", False):
            c_ref = ArraysCache(size=len(src.state))
            c_v3 = ArraysCache(size=len(src.state))
            for idx, arr in enumerate(src.state):
                if arr is not None:
                    c_ref[idx] = mx.array(arr)
                    c_v3[idx] = mx.array(arr)
            ref_caches.append(c_ref)
            v3_caches.append(c_v3)
        else:
            offset = int(src.offset)
            k_live = mx.array(src.keys[:, :, :offset, :])
            v_live = mx.array(src.values[:, :, :offset, :])

            c_ref = KVCache()
            c_ref.update_and_fetch(mx.array(k_live), mx.array(v_live))
            ref_caches.append(c_ref)

            attn = layer.self_attn
            pstate = V3PagedKvLayerState(
                num_q_heads=int(attn.num_attention_heads),
                num_kv_heads=int(attn.num_key_value_heads),
                head_dim=int(attn.head_dim),
                max_tokens=max(max_tokens, offset + 64),
                page_size=64,
                dtype=k_live.dtype,
                layout=KvLayout.DIM_MAJOR_V,
            )
            if offset > 0:
                pstate.append_committed(k_live, v_live)
            v3_caches.append(pstate)
    return ref_caches, v3_caches


def _extract_committed_kv(pstate: V3PagedKvLayerState) -> tuple[mx.array, mx.array]:
    """Read ONLY the logically committed prefix ``[0 : pstate.offset]`` from a paged bank."""
    offset = int(pstate.offset)
    page_size = int(pstate.page_size)
    pages = list(pstate.bank._slot_pages[0])
    k_chunks: list[mx.array] = []
    v_chunks: list[mx.array] = []
    rem = offset
    for phys in pages:
        if rem <= 0:
            break
        take = min(page_size, rem)
        k_chunks.append(pstate.bank.k_pages[phys, :, :take, :])
        if pstate.layout == KvLayout.DIM_MAJOR_V:
            v_chunks.append(pstate.bank.v_pages[phys, :, :, :take].transpose(0, 2, 1))
        else:
            v_chunks.append(pstate.bank.v_pages[phys, :, :take, :])
        rem -= take
    k_all = mx.concatenate(k_chunks, axis=1) if k_chunks else mx.zeros((pstate.num_kv_heads, 0, pstate.head_dim), dtype=pstate.dtype)
    v_all = mx.concatenate(v_chunks, axis=1) if v_chunks else mx.zeros((pstate.num_kv_heads, 0, pstate.head_dim), dtype=pstate.dtype)
    mx.eval(k_all, v_all)
    return k_all, v_all


def _run_stock_reference_forward(model: Any, ids: mx.array, caches: list[Any]) -> mx.array:
    """Run stock mlx-lm forward on ``ids [1, W]`` updating ``caches`` in place."""
    text_model = getattr(model, "language_model", model)
    out = text_model(ids, cache=caches)
    mx.eval(out)
    return out


def _build_qwen35_image_prompt(
    rt: Any,
    vision_dir: Path,
    png_bytes: bytes,
    question: str,
) -> tuple[list[int], VisionSplice, Any, int]:
    """Encode a real PNG via ``Qwen3VLVisionTower`` and construct a content-keyed
    ``VisionSplice`` + ``DenseMRopeState`` for a dense Qwen3.5 / Qwen3.8 runtime."""
    spec = vision_spec_for_model_dir(vision_dir)
    assert spec is not None, f"Missing vision spec in {vision_dir}"
    tower = load_vision_tower(vision_dir)

    # Ensure dense M-RoPE adapters are configured on the loaded trunk (including
    # when the vision tower comes from the staged 4B delta directory).
    with open(vision_dir / "config.json", "r", encoding="utf-8") as fh:
        vis_cfg = json.load(fh)
    install = dense_mrope.configure_dense_mrope(rt.model, vis_cfg)
    assert install is not None and install.installed, f"dense_mrope install failed: {install}"

    img = decode_image(png_bytes)
    preproc_path = vision_dir / "preprocessor_config.json"
    if preproc_path.exists():
        with open(preproc_path, "r", encoding="utf-8") as fh:
            preproc_cfg = json.load(fh)
    else:
        preproc_cfg = {
            "patch_size": spec.patch_size,
            "merge_size": spec.spatial_merge_size,
            "temporal_patch_size": spec.temporal_patch_size,
        }
    pixel_values, grids = preprocess_images([img], preproc_cfg)
    embeddings, deepstack_list = tower(pixel_values, grids)
    mx.eval(embeddings)
    deepstack = {int(idx): feat for idx, feat in deepstack_list}
    if deepstack:
        mx.eval(*deepstack.values())

    n_pad = image_pad_token_count(grids[0], merge_size=spec.spatial_merge_size)
    assert int(embeddings.shape[0]) == n_pad

    tok = rt.tokenizer
    prefix_ids = [int(t) for t in tok.encode("<|im_start|>user\n", add_special_tokens=False)]
    suffix_ids = [
        int(t)
        for t in tok.encode(
            f"\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
            add_special_tokens=False,
        )
    ]
    expanded_ids = [
        *prefix_ids,
        int(spec.vision_start_token_id),
        *([int(spec.image_token_id)] * n_pad),
        int(spec.vision_end_token_id),
        *suffix_ids,
    ]
    dm_state = dense_mrope.build_request_state(
        rt.model,
        expanded_ids,
        image_token_id=int(spec.image_token_id),
        image_grids=grids,
        spatial_merge_size=int(spec.spatial_merge_size),
        video_token_id=spec.video_token_id,
    )
    assert dm_state is not None, "Failed to build DenseMRopeState for real image turn"

    splice = VisionSplice(
        image_pad_token_id=int(spec.image_token_id),
        embeddings=embeddings,
        deepstack=deepstack,
        image_digests=(_content_digest_64(png_bytes),),
        pad_counts=(n_pad,),
        image_grids=tuple(grids),
        dense_mrope=dm_state,
    )
    return expanded_ids, splice, tower, n_pad


# ---------------------------------------------------------------------------
# 1. Universal V3 Fences, Cell-Fencing & Zero Lossless S-Mode Overhead
# ---------------------------------------------------------------------------


def test_v3_fences_all_families_and_zero_lossless_smode_overhead() -> None:
    """Verify V3 pure-Metal fences cover all 6 families with zero stale hardcodes,
    strict Law 2 dense MLP cell-fencing, and zero S-Mode allocations in lossless."""
    configs: dict[str, dict[str, Any]] = {
        "qwen3_5_4b": {
            "model_type": "qwen3_5",
            "vision_config": {"depth": 24},
            "text_config": {
                "model_type": "qwen3_5_text",
                "vocab_size": 248320,
                "hidden_size": 2560,
                "intermediate_size": 9216,
                "num_hidden_layers": 32,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "dtype": "bfloat16",
            },
            "quantization": {"bits": 4, "group_size": 64},
        },
        "qwen3_5_27b": {
            "model_type": "qwen3_5",
            "vision_config": {"depth": 27},
            "text_config": {
                "model_type": "qwen3_5_text",
                "vocab_size": 248320,
                "hidden_size": 5120,
                "intermediate_size": 17408,
                "num_hidden_layers": 64,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "dtype": "bfloat16",
            },
            "quantization": {"bits": 4, "group_size": 32},
        },
        "qwen3_5_moe": {
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "vocab_size": 248320,
                "hidden_size": 2048,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "dtype": "bfloat16",
            },
            "quantization": {"bits": 4, "group_size": 64},
        },
        "qwen4_synthetic_dense": {
            "model_type": "qwen4",
            "vision_config": {"depth": 24},
            "text_config": {
                "model_type": "qwen4_text",
                "vocab_size": 248320,
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "num_hidden_layers": 36,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "dtype": "bfloat16",
            },
            "quantization": {"bits": 4, "group_size": 64},
        },
        "qwen4_exp_synthetic_moe": {
            "model_type": "qwen4_exp",
            "vision_config": {"depth": 27},
            "text_config": {
                "model_type": "qwen4_exp_text",
                "vocab_size": 248320,
                "hidden_size": 3072,
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 1024,
                "num_hidden_layers": 48,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "dtype": "bfloat16",
            },
            "quantization": {"bits": 4, "group_size": 64},
        },
        "inkling2_loop": {
            "model_type": "inkling2_loop",
            "vision_config": {"depth": 27},
            "vocab_size": 200064,
            "hidden_size": 2304,
            "intermediate_size": 1152,
            "num_hidden_layers": 24,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "dtype": "bfloat16",
        },
    }

    for name, cfg in configs.items():
        plan_m5 = fences.v3_plan(cfg, is_nax=True, dual_die=False, compute_mode="lossless")
        assert plan_m5 is not None, f"Expected V3RoutePlan for {name}"
        assert plan_m5.family in fences.V3_SUPPORTED_FAMILIES
        assert plan_m5.is_nax is True and plan_m5.dual_die is False
        assert plan_m5.compute_mode == "lossless"

        plan_ultra = fences.v3_plan(cfg, is_nax=True, dual_die=True, compute_mode="lossless")
        assert plan_ultra is not None and plan_ultra.dual_die is True
        plan_simd = fences.v3_plan(cfg, is_nax=False, dual_die=False, compute_mode="lossless")
        assert plan_simd is not None and plan_simd.is_nax is False

        if name == "inkling2_loop":
            # Inkling uses its dedicated native loop round & attention kernels.
            assert plan_m5.capability("v3_gqa_paged_attend").family_applicable is False
            assert any(cap.serves for cap in plan_m5.kernels)
        else:
            # Dense/MoE non-QSA uses DIM_MAJOR_V; QSA-enabled Qwen4 families use TOKEN_MAJOR.
            expected_layout = "token_major" if plan_m5.serves("v3_qsa_index") else "dim_major_v"
            assert plan_m5.serves("v3_gqa_paged_attend") is True
            assert plan_m5.capability("v3_gqa_paged_attend").backend == f"metal4_nax:{expected_layout}"
            assert plan_ultra.capability("v3_gqa_paged_attend").backend == f"metal4_nax_splitk:{expected_layout}"
            assert plan_simd.capability("v3_gqa_paged_attend").backend == f"metal3_simd:{expected_layout}"

    # M1/M2 FP16 64K+ preservation fence (at context_len=65536 on non-NAX FP16)
    fp16_cfg = dict(configs["qwen3_5_4b"])
    fp16_cfg["text_config"] = {**configs["qwen3_5_4b"]["text_config"], "dtype": "float16"}
    plan_fp16_m1 = fences.v3_plan(
        fp16_cfg, is_nax=False, dual_die=False, compute_mode="lossless", context_len=65536
    )
    assert plan_fp16_m1 is not None
    assert plan_fp16_m1.capability("v3_gqa_paged_attend").admitted is False
    assert "fp16" in (plan_fp16_m1.capability("v3_gqa_paged_attend").reason or "").lower()

    # Strict Law 2 cell-fencing on v3_dense_mlp across 4B, 9B, 27B
    for h_dim, i_dim, bits, gs in (
        (2560, 9216, 4, 64),
        (4096, 12288, 4, 64),
        (5120, 17408, 4, 32),
        (5120, 17408, 8, 64),
    ):
        ok1, r1 = fences.v3_dense_mlp_admitted(1, h_dim, i_dim, bits=bits, group_size=gs, dtype="bfloat16", record_decline=False)
        assert (ok1, r1) == (False, "m1_stock_mlx_preserved")
        ok3, r3 = fences.v3_dense_mlp_admitted(3, h_dim, i_dim, bits=bits, group_size=gs, dtype="bfloat16", record_decline=False)
        assert ok3 is False and "below_4" in (r3 or "")
        for m in (4, 5, 6, 7, 8):
            assert fences.v3_dense_mlp_admitted(m, h_dim, i_dim, bits=bits, group_size=gs, dtype="bfloat16", record_decline=False) == (True, None)
        ok16, r16 = fences.v3_dense_mlp_admitted(16, h_dim, i_dim, bits=bits, group_size=gs, dtype="bfloat16", record_decline=False)
        assert ok16 is False and "above_8" in (r16 or "")

    # Zero S-Mode pipelines / bytes in lossless mode
    before_pipes = smode_pipelines_built()
    before_bytes = smode_bytes_allocated()
    lossless_ctx = V3SModeDenseContext(ComputeMode.LOSSLESS, model_type="qwen3_5", num_recurrent_layers=24)
    assert lossless_ctx.active is False and lossless_ctx.profile is None
    assert smode_pipelines_built() == before_pipes
    assert smode_bytes_allocated() == before_bytes


# ---------------------------------------------------------------------------
# 2. Real Qwen3.5-4B: V3 Pure-Metal Wiring + Real PNG Image Turn + Cache Hit
# ---------------------------------------------------------------------------


def test_real_qwen35_4b_gpu_v3_wiring_and_vision_fast_lane(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real M5 Max GPU E2E test on ``Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed``."""
    _require_gpu()
    if not PACK_4B.exists():
        pytest.skip(f"Missing real 4B pack: {PACK_4B}")

    rt = None
    vision_tower = None
    try:
        reset_v3_dense_route_counts()
        before_sm_pipes = smode_pipelines_built()
        before_sm_bytes = smode_bytes_allocated()

        rt = load_runtime(PACK_4B, mtp=True)
        report = install_v3_dense_wiring(rt, compute_mode="lossless")
        assert report.family == "qwen3_5"
        assert report.compute_mode == "lossless"
        assert report.smode_active is False
        assert report.gdn_layers_wired == 24
        assert report.attn_layers_wired == 8
        assert report.mlp_layers_wired == 32
        assert report.mlp_cell_fence == (4, 8)
        assert smode_pipelines_built() == before_sm_pipes
        assert smode_bytes_allocated() == before_sm_bytes

        # --- A. Real 4B V3 pure-Metal kernel parity (chain + branching tree + zero-bleed commit) ---
        prompt_ids = [
            int(t)
            for t in rt.tokenizer.encode(
                "<|im_start|>user\nWrite a 1-line Python factorial function.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n</think>\n",
                add_special_tokens=False,
            )
        ]
        # Prefill stock trunk cache once.
        base_caches = rt.model.make_cache()
        _run_stock_reference_forward(rt.model, mx.array([prompt_ids], dtype=mx.int32), base_caches)
        mx.eval([c.state for c in base_caches])

        # 1) 6-token chain verify + commit vs stock mlx_lm reference.
        chain_tokens = [int(t) for t in rt.tokenizer.encode("def fact(n): return 1 if n", add_special_tokens=False)][:6]
        assert len(chain_tokens) == 6
        ref_caches, v3_caches = _clone_hybrid_caches(base_caches, rt.model)
        reset_v3_dense_route_counts()

        ref_logits = _run_stock_reference_forward(
            rt.model, mx.array([chain_tokens], dtype=mx.int32), ref_caches
        )
        v3_logits, v3_info = v3_tree_verify_and_commit(
            rt,
            mx.array([chain_tokens], dtype=mx.int32),
            v3_caches,
            accepted_row_ids=list(range(6)),
        )
        mx.eval(v3_logits)
        ref_top = np.argmax(np.asarray(ref_logits[0].astype(mx.float32)), axis=-1).tolist()
        v3_top = np.argmax(np.asarray(v3_logits[0].astype(mx.float32)), axis=-1).tolist()
        max_logit_diff = float(
            np.max(np.abs(np.asarray(ref_logits.astype(mx.float32)) - np.asarray(v3_logits.astype(mx.float32))))
        )
        assert v3_top == ref_top, f"4B chain argmax mismatch: v3={v3_top} vs ref={ref_top} (max_diff={max_logit_diff:.4f})"
        assert v3_info["gdn_layers_verified"] == 24
        assert v3_info["paged_attn_layers_verified"] == 8
        counts_chain = v3_dense_route_counts()
        assert counts_chain.get("gdn.v3_tree_verify", 0) >= 24
        assert counts_chain.get("gdn.v3_commit_path", 0) >= 24
        assert counts_chain.get("attn.v3_paged_dim_major_v", 0) >= 8
        assert counts_chain.get("mlp.v3_dense_verify", 0) >= 32
        assert counts_chain.get("gdn.v3_fallback", 0) == 0

        # 2) 6-node branching tree verify + EXACT zero-bleed commit:
        #    Run two competing 6-node trees sharing accepted branch A [0, 1, 2]
        #    but carrying completely different rejected sibling branches B1 vs B2.
        #    Accept strictly branch A [0, 1, 2] in both: committed GDN states,
        #    committed paged KV prefixes, and branch-A logits MUST have ZERO sibling bleed!
        tree_parents = [-1, 0, 1, 0, 3, 4]
        branch_a = chain_tokens[:3]
        branch_b1 = [int(t) for t in rt.tokenizer.encode("return None pass", add_special_tokens=False)][:3]
        branch_b2 = [int(t) for t in rt.tokenizer.encode("raise ValueError break", add_special_tokens=False)][:3]
        assert len(branch_b1) == 3 and len(branch_b2) == 3 and branch_b1 != branch_b2
        _, tree1_caches = _clone_hybrid_caches(base_caches, rt.model)
        _, tree2_caches = _clone_hybrid_caches(base_caches, rt.model)

        tree1_logits, tree1_info = v3_tree_verify_and_commit(
            rt,
            mx.array([branch_a + branch_b1], dtype=mx.int32),
            tree1_caches,
            parent_idx=tree_parents,
            accepted_row_ids=[0, 1, 2],
        )
        tree2_logits, tree2_info = v3_tree_verify_and_commit(
            rt,
            mx.array([branch_a + branch_b2], dtype=mx.int32),
            tree2_caches,
            parent_idx=tree_parents,
            accepted_row_ids=[0, 1, 2],
        )
        mx.eval(tree1_logits, tree2_logits)
        assert tree1_info["is_chain"] is False and tree2_info["is_chain"] is False
        # Zero-bleed check on accepted-branch logits AND all 24 GDN + 8 committed KV layers!
        branch_a_logit_bleed = float(
            np.max(
                np.abs(
                    np.asarray(tree1_logits[:, :3, :].astype(mx.float32))
                    - np.asarray(tree2_logits[:, :3, :].astype(mx.float32))
                )
            )
        )
        assert branch_a_logit_bleed < 1e-4, f"4B accepted-branch logit bleed={branch_a_logit_bleed}"
        max_gdn_bleed = 0.0
        for idx, (c1, c2) in enumerate(zip(tree1_caches, tree2_caches)):
            if isinstance(c1, V3PagedKvLayerState):
                assert c2.offset == c1.offset
                k1, v1 = _extract_committed_kv(c1)
                k2, v2 = _extract_committed_kv(c2)
                kv_diff = max(
                    float(np.max(np.abs(np.asarray(k1.astype(mx.float32)) - np.asarray(k2.astype(mx.float32))))),
                    float(np.max(np.abs(np.asarray(v1.astype(mx.float32)) - np.asarray(v2.astype(mx.float32))))),
                )
                assert kv_diff < 1e-4, f"4B layer {idx} committed KV bleed={kv_diff}"
            else:
                mx.eval(c1[0], c1[1], c2[0], c2[1])
                s_diff = float(np.max(np.abs(np.asarray(c1[1]) - np.asarray(c2[1]))))
                max_gdn_bleed = max(max_gdn_bleed, s_diff)
        assert max_gdn_bleed < 1e-4, f"4B branching tree GDN bleed={max_gdn_bleed}"

        # 3) Cell-fence check: M=1 preserves stock/Class-A, M=16 preserves stock prefill.
        layer0 = rt.model.language_model.model.layers[0]
        h_dim = int(rt.model.language_model.args.hidden_size)
        x_m1 = mx.random.normal((1, 1, h_dim)).astype(mx.bfloat16)
        x_m16 = mx.random.normal((1, 16, h_dim)).astype(mx.bfloat16)
        reset_v3_dense_route_counts()
        mx.eval(layer0.mlp(x_m1), layer0.mlp(x_m16))
        fence_counts = v3_dense_route_counts()
        assert fence_counts.get("mlp.stock_m1_preserved", 0) >= 1
        assert fence_counts.get("mlp.stock_wide_m_preserved", 0) >= 1
        assert fence_counts.get("mlp.v3_dense_verify", 0) == 0

        # --- B. Live 4B text turn via generate_mtpk (speculative_depth=4 -> width 5 in [4..8]) ---
        reset_v3_dense_route_counts()
        greedy = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0)
        text_out = generate_mtpk(
            rt,
            prompt_ids,
            max_tokens=32,
            sampler=greedy,
            speculative_depth=4,
            seed=0,
        )
        assert len(text_out.tokens) > 0 and text_out.text.strip()
        text_counts = v3_dense_route_counts()
        assert text_counts.get("mlp.v3_dense_verify", 0) > 0, f"4B live verify did not engage v3_dense_mlp: {text_counts}"

        # --- C. Real 4B synthetic PNG image turn + cached follow-up turn (Law 1 Vision Fast-Lane) ---
        png_bytes = _make_synthetic_png_bytes(128, 128)
        vision_dir = STAGED_4B_VISION if STAGED_4B_VISION.exists() else None
        assert vision_dir is not None, (
            f"Staged 4B vision pack not found at {STAGED_4B_VISION}; "
            "needed because local Sep-7 4B pack has vision_config=None"
        )
        img_ids, img_splice, vision_tower, n_pad = _build_qwen35_image_prompt(
            rt, vision_dir, png_bytes, "Name the four colors visible in the quadrants."
        )
        bank = SessionBank(max_entries=4, max_bytes=2 * 1024**3)
        demotions_before = demotions.counts()

        # Turn 1: cold image turn on compiled fast lane
        img_turn1 = generate_mtpk(
            rt,
            img_ids,
            max_tokens=20,
            sampler=greedy,
            speculative_depth=4,
            verify_strategy="graphbank",
            seed=0,
            session_bank=bank,
            session_id="w3a3-4b-img",
            commit_prompt_state_to_bank=True,
            vision_splice=img_splice,
        )
        assert len(img_turn1.tokens) > 0
        assert img_turn1.stats.compiled_verify_admission.get("engaged") is True, (
            f"4B image turn did not engage compiled fast lane: {img_turn1.stats.compiled_verify_admission}"
        )
        assert img_turn1.stats.compiled_verify_admission.get("positions") == "vision_delta"
        demotions_after_t1 = demotions.counts()
        assert demotions_after_t1.get("vision_mrope_sequential_fallback", 0) == demotions_before.get("vision_mrope_sequential_fallback", 0)
        assert demotions_after_t1.get("vision_mrope_tensor_offset_call", 0) == demotions_before.get("vision_mrope_tensor_offset_call", 0)

        # Turn 2: multi-turn cached follow-up extending Turn 1's stored image prefix!
        followup_turn_ids = [
            int(t)
            for t in rt.tokenizer.encode(
                "\n<|im_start|>user\nBriefly list only the top-left color.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n</think>\n",
                add_special_tokens=False,
            )
        ]
        followup_ids = [*img_ids, *img_turn1.tokens, *followup_turn_ids]
        dm_followup = dense_mrope.build_request_state(
            rt.model,
            followup_ids,
            image_token_id=img_splice.image_pad_token_id,
            image_grids=img_splice.image_grids or (),
            spatial_merge_size=2,
        )
        assert dm_followup is not None
        followup_splice = VisionSplice(
            image_pad_token_id=img_splice.image_pad_token_id,
            embeddings=img_splice.embeddings,
            deepstack=img_splice.deepstack,
            image_digests=img_splice.image_digests,
            pad_counts=img_splice.pad_counts,
            image_grids=img_splice.image_grids,
            dense_mrope=dm_followup,
        )
        img_turn2 = generate_mtpk(
            rt,
            followup_ids,
            max_tokens=20,
            sampler=greedy,
            speculative_depth=4,
            verify_strategy="graphbank",
            seed=0,
            session_bank=bank,
            session_id="w3a3-4b-img",
            commit_prompt_state_to_bank=True,
            vision_splice=followup_splice,
        )
        assert img_turn2.stats.session_cache_hit is True, (
            f"Expected 4B vision follow-up SessionBank hit, got miss={img_turn2.stats.cache_miss_reason}"
        )
        assert img_turn2.stats.cached_tokens >= n_pad, (
            f"Expected cached_tokens >= {n_pad} (image pad rows), got {img_turn2.stats.cached_tokens}"
        )
        assert img_turn2.stats.compiled_verify_admission.get("engaged") is True
        demotions_after_t2 = demotions.counts()
        assert demotions_after_t2.get("vision_mrope_sequential_fallback", 0) == demotions_before.get("vision_mrope_sequential_fallback", 0)
        assert demotions_after_t2.get("vision_mrope_tensor_offset_call", 0) == demotions_before.get("vision_mrope_tensor_offset_call", 0)

        # Parity check vs eager image verify (MTPLX_DENSE_VISION_COMPILED_VERIFY=0)
        monkeypatch.setenv("MTPLX_DENSE_VISION_COMPILED_VERIFY", "0")
        img_splice.reset()
        eager_img = generate_mtpk(
            rt,
            img_ids,
            max_tokens=20,
            sampler=greedy,
            speculative_depth=4,
            verify_strategy="graphbank",
            seed=0,
            vision_splice=img_splice,
        )
        assert img_turn1.tokens[:8] == eager_img.tokens[:8], (
            f"4B compiled vs eager image prefix mismatch: {img_turn1.tokens[:8]} vs {eager_img.tokens[:8]}"
        )

        print(
            "\n[W3A-3 REAL 4B PROVISIONAL RECEIPT] "
            f"text_decode_tok_s={text_out.stats.decode_tok_s:.1f} (provisional) | "
            f"img_t1_compiled={img_turn1.stats.compiled_verify_admission.get('engaged')} "
            f"rope_delta={img_turn1.stats.compiled_verify_admission.get('rope_delta')} "
            f"img_t1_decode_tok_s={img_turn1.stats.decode_tok_s:.1f} (provisional) | "
            f"img_t2_cached_tokens={img_turn2.stats.cached_tokens}/{len(followup_ids)} "
            f"img_t2_decode_tok_s={img_turn2.stats.decode_tok_s:.1f} (provisional) | "
            f"chain_logit_max_diff={max_logit_diff:.4f} | tree_gdn_bleed={max_gdn_bleed:.2e} | "
            f"v3_counts={v3_wiring_receipt(rt)['route_counts']}"
        )
    finally:
        if rt is not None:
            uninstall_v3_dense_wiring(rt)
        vision_tower = None
        rt = None
        _release_gpu_memory()


# ---------------------------------------------------------------------------
# 3. Real Qwen3.8-27B: Text + Code + Real Image Turn + S-Mode Parity Receipt
# ---------------------------------------------------------------------------


def test_real_qwen38_27b_gpu_v3_wiring_vision_and_smode_parity(monkeypatch) -> None:
    """Real M5 Max GPU E2E test on ``Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed``."""
    _require_gpu()
    if not PACK_27B.exists():
        pytest.skip(f"Missing real 27B pack: {PACK_27B}")

    rt = None
    vision_tower = None
    try:
        reset_v3_dense_route_counts()
        before_sm_pipes = smode_pipelines_built()
        before_sm_bytes = smode_bytes_allocated()

        rt = load_runtime(PACK_27B, mtp=True)
        report = install_v3_dense_wiring(rt, compute_mode="lossless")
        assert report.family == "qwen3_5"
        assert report.compute_mode == "lossless"
        assert report.smode_active is False
        assert report.gdn_layers_wired == 48
        assert report.attn_layers_wired == 16
        assert report.mlp_layers_wired == 64  # all 64 mixed Q4/g32 & Q8/g64 layers
        assert smode_pipelines_built() == before_sm_pipes
        assert smode_bytes_allocated() == before_sm_bytes

        # --- A. Real 27B all-64-layer V3 tree/chain verify + zero-bleed commit ---
        prompt_ids = [
            int(t)
            for t in rt.tokenizer.encode(
                "<|im_start|>user\nWrite a concise Python binary search function.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n</think>\n",
                add_special_tokens=False,
            )
        ]
        base_caches = rt.model.make_cache()
        _run_stock_reference_forward(rt.model, mx.array([prompt_ids], dtype=mx.int32), base_caches)
        mx.eval([c.state for c in base_caches])

        chain_tokens = [int(t) for t in rt.tokenizer.encode("def binary_search(arr, target):", add_special_tokens=False)][:5]
        assert len(chain_tokens) == 5
        ref_caches, v3_caches = _clone_hybrid_caches(base_caches, rt.model)
        reset_v3_dense_route_counts()

        ref_logits = _run_stock_reference_forward(
            rt.model, mx.array([chain_tokens], dtype=mx.int32), ref_caches
        )
        v3_logits, v3_info = v3_tree_verify_and_commit(
            rt,
            mx.array([chain_tokens], dtype=mx.int32),
            v3_caches,
            accepted_row_ids=list(range(5)),
        )
        mx.eval(v3_logits)
        ref_top = np.argmax(np.asarray(ref_logits[0].astype(mx.float32)), axis=-1).tolist()
        v3_top = np.argmax(np.asarray(v3_logits[0].astype(mx.float32)), axis=-1).tolist()
        max_logit_diff = float(
            np.max(np.abs(np.asarray(ref_logits.astype(mx.float32)) - np.asarray(v3_logits.astype(mx.float32))))
        )
        assert v3_top == ref_top, f"27B chain argmax mismatch: v3={v3_top} vs ref={ref_top} (max_diff={max_logit_diff:.4f})"
        assert v3_info["gdn_layers_verified"] == 48
        assert v3_info["paged_attn_layers_verified"] == 16
        counts_27b = v3_dense_route_counts()
        assert counts_27b.get("gdn.v3_tree_verify", 0) >= 48
        assert counts_27b.get("gdn.v3_commit_path", 0) >= 48
        assert counts_27b.get("attn.v3_paged_dim_major_v", 0) >= 16
        assert counts_27b.get("mlp.v3_dense_verify", 0) >= 64
        assert counts_27b.get("gdn.v3_fallback", 0) == 0

        # Branching tree EXACT zero-bleed check on real 27B (two competing sibling branches at same width W=5)
        tree_parents = [-1, 0, 1, 0, 3]
        branch_a = chain_tokens[:3]
        branch_b1 = [int(t) for t in rt.tokenizer.encode("return -1", add_special_tokens=False)][:2]
        branch_b2 = [int(t) for t in rt.tokenizer.encode("raise KeyError", add_special_tokens=False)][:2]
        assert len(branch_b1) == 2 and len(branch_b2) == 2 and branch_b1 != branch_b2
        _, tree1_caches = _clone_hybrid_caches(base_caches, rt.model)
        _, tree2_caches = _clone_hybrid_caches(base_caches, rt.model)
        t1_logits, _ = v3_tree_verify_and_commit(
            rt,
            mx.array([branch_a + branch_b1], dtype=mx.int32),
            tree1_caches,
            parent_idx=tree_parents,
            accepted_row_ids=[0, 1, 2],
        )
        t2_logits, _ = v3_tree_verify_and_commit(
            rt,
            mx.array([branch_a + branch_b2], dtype=mx.int32),
            tree2_caches,
            parent_idx=tree_parents,
            accepted_row_ids=[0, 1, 2],
        )
        mx.eval(t1_logits, t2_logits)
        max_gdn_bleed = 0.0
        for idx, (c1, c2) in enumerate(zip(tree1_caches, tree2_caches)):
            if isinstance(c1, V3PagedKvLayerState):
                assert c2.offset == c1.offset
                k1, v1 = _extract_committed_kv(c1)
                k2, v2 = _extract_committed_kv(c2)
                kv_diff = max(
                    float(np.max(np.abs(np.asarray(k1.astype(mx.float32)) - np.asarray(k2.astype(mx.float32))))),
                    float(np.max(np.abs(np.asarray(v1.astype(mx.float32)) - np.asarray(v2.astype(mx.float32))))),
                )
                assert kv_diff < 1e-4, f"27B layer {idx} committed KV bleed={kv_diff}"
            else:
                mx.eval(c1[1], c2[1])
                max_gdn_bleed = max(
                    max_gdn_bleed,
                    float(np.max(np.abs(np.asarray(c1[1]) - np.asarray(c2[1])))),
                )
        assert max_gdn_bleed < 1e-4, f"27B branching tree GDN bleed={max_gdn_bleed}"

        # Free temporary verify caches before generation & vision turns.
        del ref_caches, v3_caches, tree1_caches, tree2_caches, ref_logits, v3_logits, t1_logits, t2_logits
        gc.collect()
        mx.clear_cache()

        # --- B. Real 27B text + code turn (greedy + Qwen 3.8 native temp=1.0, top_p=0.95, top_k=20) ---
        reset_v3_dense_route_counts()
        greedy = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0)
        code_out = generate_mtpk(
            rt,
            prompt_ids,
            max_tokens=32,
            sampler=greedy,
            speculative_depth=4,
            seed=0,
        )
        assert len(code_out.tokens) > 0 and code_out.text.strip()
        live_counts = v3_dense_route_counts()
        assert live_counts.get("mlp.v3_dense_verify", 0) > 0, f"27B live verify missed v3_dense_mlp: {live_counts}"

        # Qwen 3.8 native sampler turn (strictly temp=1.0, top_p=0.95, top_k=20 — never 0.6!)
        qwen38_native = SamplerConfig(temperature=1.0, top_p=0.95, top_k=20)
        native_out = generate_mtpk(
            rt,
            prompt_ids,
            max_tokens=20,
            sampler=qwen38_native,
            speculative_depth=4,
            seed=42,
        )
        assert len(native_out.tokens) > 0 and native_out.text.strip()

        # --- C. Real 27B PNG image turn + cached follow-up turn using 27B's 333-tensor BF16 vision tower ---
        png_bytes = _make_synthetic_png_bytes(128, 128)
        img_ids, img_splice, vision_tower, n_pad = _build_qwen35_image_prompt(
            rt, PACK_27B, png_bytes, "Describe the colors of the four quadrants briefly."
        )
        bank = SessionBank(max_entries=2, max_bytes=4 * 1024**3)
        demotions_before = demotions.counts()
        img_turn1 = generate_mtpk(
            rt,
            img_ids,
            max_tokens=20,
            sampler=greedy,
            speculative_depth=4,
            verify_strategy="graphbank",
            seed=0,
            session_bank=bank,
            session_id="w3a3-27b-img",
            commit_prompt_state_to_bank=True,
            vision_splice=img_splice,
        )
        assert len(img_turn1.tokens) > 0 and img_turn1.text.strip()
        assert img_turn1.stats.compiled_verify_admission.get("engaged") is True, (
            f"27B image turn did not engage compiled fast lane: {img_turn1.stats.compiled_verify_admission}"
        )
        assert img_turn1.stats.compiled_verify_admission.get("positions") == "vision_delta"
        demotions_t1 = demotions.counts()
        assert demotions_t1.get("vision_mrope_sequential_fallback", 0) == demotions_before.get("vision_mrope_sequential_fallback", 0)
        assert demotions_t1.get("vision_mrope_tensor_offset_call", 0) == demotions_before.get("vision_mrope_tensor_offset_call", 0)

        # Cached multi-turn follow-up on 27B extending Turn 1's stored image prefix
        followup_turn_ids = [
            int(t)
            for t in rt.tokenizer.encode(
                "\n<|im_start|>user\nWhat color is top-left?<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n</think>\n",
                add_special_tokens=False,
            )
        ]
        followup_ids = [*img_ids, *img_turn1.tokens, *followup_turn_ids]
        dm_followup = dense_mrope.build_request_state(
            rt.model,
            followup_ids,
            image_token_id=img_splice.image_pad_token_id,
            image_grids=img_splice.image_grids or (),
            spatial_merge_size=2,
        )
        assert dm_followup is not None
        followup_splice = VisionSplice(
            image_pad_token_id=img_splice.image_pad_token_id,
            embeddings=img_splice.embeddings,
            deepstack=img_splice.deepstack,
            image_digests=img_splice.image_digests,
            pad_counts=img_splice.pad_counts,
            image_grids=img_splice.image_grids,
            dense_mrope=dm_followup,
        )
        img_turn2 = generate_mtpk(
            rt,
            followup_ids,
            max_tokens=16,
            sampler=greedy,
            speculative_depth=4,
            verify_strategy="graphbank",
            seed=0,
            session_bank=bank,
            session_id="w3a3-27b-img",
            commit_prompt_state_to_bank=True,
            vision_splice=followup_splice,
        )
        assert img_turn2.stats.session_cache_hit is True, (
            f"Expected 27B vision follow-up SessionBank hit, got miss={img_turn2.stats.cache_miss_reason}"
        )
        assert img_turn2.stats.cached_tokens >= n_pad
        assert img_turn2.stats.compiled_verify_admission.get("engaged") is True
        del bank
        gc.collect()
        mx.clear_cache()

        # --- D. Real 27B Lossless vs Opt-In S-Mode Parity Receipt ---
        smode_ctx = V3SModeDenseContext(
            ComputeMode.SMODE_STANDARD,
            model_type="qwen3_5",
            num_recurrent_layers=48,
        )
        assert smode_ctx.active is True
        assert smode_ctx.profile.vision_precision == "bf16_untouched"  # Law 1!

        # 1) Real 27B GDN recurrent state [1, 48, 128, 128] Dv-axis quantization receipt
        real_gdn_state = base_caches[0][1]
        assert tuple(int(d) for d in real_gdn_state.shape) == (1, 48, 128, 128)
        comp_state = smode_ctx.compress_gdn_state(real_gdn_state)
        decomp_state = smode_ctx.decompress_gdn_state(comp_state)
        mx.eval(real_gdn_state, decomp_state)
        s_orig_np = np.asarray(real_gdn_state, dtype=np.float32)
        s_rec_np = np.asarray(decomp_state, dtype=np.float32)
        gdn_rel_rmse = float(np.linalg.norm(s_orig_np - s_rec_np) / max(np.linalg.norm(s_orig_np), 1e-6))
        gdn_ratio = float(comp_state.uncompressed_bytes) / max(float(comp_state.compressed_bytes), 1.0)
        assert gdn_ratio > 2.5, f"Expected >2.5x GDN Dv compression, got {gdn_ratio:.2f}x"
        assert gdn_rel_rmse < 0.05, f"Unexpectedly high 27B GDN Dv RMSE={gdn_rel_rmse:.4f}"

        # 2) Real 27B full-attention TieredRotKVCache (rot_int8) vs lossless BF16 reference
        attn_layer_idx = next(i for i, l in enumerate(rt.model.language_model.model.layers) if not getattr(l, "is_linear", False))
        attn_mod = rt.model.language_model.model.layers[attn_layer_idx].self_attn
        seq_t = 384
        rng = np.random.default_rng(7)
        k_syn = mx.array(rng.standard_normal((int(attn_mod.num_key_value_heads), seq_t, int(attn_mod.head_dim))).astype(np.float32)).astype(mx.bfloat16)
        v_syn = mx.array(rng.standard_normal((int(attn_mod.num_key_value_heads), seq_t, int(attn_mod.head_dim))).astype(np.float32)).astype(mx.bfloat16)
        q_syn = mx.array(rng.standard_normal((int(attn_mod.num_attention_heads), 1, int(attn_mod.head_dim))).astype(np.float32)).astype(mx.bfloat16)
        tiered = smode_ctx.make_tiered_kv_cache(
            num_q_heads=int(attn_mod.num_attention_heads),
            num_kv_heads=int(attn_mod.num_key_value_heads),
            head_dim=int(attn_mod.head_dim),
            page_size=64,
        )
        tiered.append(k_syn, v_syn)
        smode_attn_out = tiered.attend(q_syn, softmax_scale=float(attn_mod.scale), causal=True)
        ref_attn_out = mx.fast.scaled_dot_product_attention(
            q_syn[None], k_syn[None], v_syn[None], scale=float(attn_mod.scale)
        )[0]
        mx.eval(smode_attn_out, ref_attn_out)
        a_sm = np.asarray(smode_attn_out.astype(mx.float32)).reshape(-1)
        a_rf = np.asarray(ref_attn_out.astype(mx.float32)).reshape(-1)
        kv_cos = float(np.dot(a_sm, a_rf) / max(np.linalg.norm(a_sm) * np.linalg.norm(a_rf), 1e-9))
        kv_max_abs = float(np.max(np.abs(a_sm - a_rf)))
        assert kv_cos > 0.995, f"27B S-Mode TieredRotKV cosine={kv_cos:.5f}"

        # 3) Real 27B prefill-only W4A8 linear + hard decode refusal
        gate0 = rt.model.language_model.model.layers[0].mlp.gate_proj
        x_pref = mx.array(rng.standard_normal((1, 128, int(rt.model.language_model.args.hidden_size))).astype(np.float32)).astype(mx.bfloat16)
        x_dec = x_pref[:, :1, :]
        if smode_ctx.profile.chip_tier == ChipTier.M5_NAX:
            # M5 uses the native NAX projection by default. Exercise the opt-in kernel too.
            assert smode_ctx.maybe_prefill_w4a8_linear(
                x_pref, gate0, phase="prefill", request_prompt_len=256
            ) is None
            monkeypatch.setenv("MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX", "1")
        assert smode_ctx.maybe_prefill_w4a8_linear(x_dec, gate0, phase="decode", request_prompt_len=128) is None
        w4a8_out = smode_ctx.maybe_prefill_w4a8_linear(x_pref, gate0, phase="prefill", request_prompt_len=256)
        assert w4a8_out is not None
        ref_gate_out = gate0(x_pref)
        mx.eval(w4a8_out, ref_gate_out)
        g_sm = np.asarray(w4a8_out.astype(mx.float32)).reshape(-1)
        g_rf = np.asarray(ref_gate_out.astype(mx.float32)).reshape(-1)
        w4a8_cos = float(np.dot(g_sm, g_rf) / max(np.linalg.norm(g_sm) * np.linalg.norm(g_rf), 1e-9))
        assert w4a8_cos > 0.99, f"27B S-Mode prefill W4A8 cosine={w4a8_cos:.5f}"

        print(
            "\n[W3A-3 REAL 27B PROVISIONAL RECEIPT] "
            f"code_greedy_decode_tok_s={code_out.stats.decode_tok_s:.1f} (provisional) | "
            f"native_t1_decode_tok_s={native_out.stats.decode_tok_s:.1f} (provisional) | "
            f"img_t1_decode_tok_s={img_turn1.stats.decode_tok_s:.1f} (provisional) | "
            f"img_t2_cached_tokens={img_turn2.stats.cached_tokens}/{len(followup_ids)} "
            f"img_t2_decode_tok_s={img_turn2.stats.decode_tok_s:.1f} (provisional) | "
            f"chain_logit_max_diff={max_logit_diff:.4f} | tree_gdn_bleed={max_gdn_bleed:.2e} | "
            f"smode_receipt={{gdn_ratio:{gdn_ratio:.2f}x, gdn_rmse:{gdn_rel_rmse:.4f}, "
            f"rot8_kv_cos:{kv_cos:.5f}, rot8_kv_max_abs:{kv_max_abs:.4f}, "
            f"prefill_w4a8_cos:{w4a8_cos:.5f}, vision:{smode_ctx.profile.vision_precision}}} | "
            f"v3_counts={v3_wiring_receipt(rt)['route_counts']}"
        )
    finally:
        if rt is not None:
            uninstall_v3_dense_wiring(rt)
        vision_tower = None
        rt = None
        _release_gpu_memory()


# ---------------------------------------------------------------------------
# 4. Real Inkling-2-Mini: Native Engine + W2-4 Toggles + V3 GPU Grammar + Vision
# ---------------------------------------------------------------------------


def test_real_inkling2_mini_gpu_v3_toggles_grammar_and_vision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real M5 Max GPU E2E test on ``Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed``."""
    _require_gpu()
    if not PACK_INKLING.exists():
        pytest.skip(f"Missing real Inkling pack: {PACK_INKLING}")

    rt = None
    try:
        rt = load_runtime(PACK_INKLING, mtp=True)

        # Verify native engine active + W8 8-row short-conv M5 regression guard
        state0 = inkling_gen.v3_toggle_state()
        assert state0["native_engine_active"] is True, f"Native engine inactive: {state0}"
        assert short_conv_8row_guard(SHORT_CONV_8ROW_M5_REGRESSION_ROWS, is_m5=True, record=False) == (
            False,
            "w8_m5_8row_short_conv_regression_guarded",
        )
        # Verify v3_toggles clamps MTPLX_INKLING_PROMPT_SHORT_CONV=1 on M5
        monkeypatch.setenv("MTPLX_INKLING_PROMPT_SHORT_CONV", "1")
        monkeypatch.delenv("MTPLX_INKLING_ALLOW_SHORT_CONV_8ROW_M5", raising=False)
        with inkling_gen.v3_toggles(bfloat_mma=True, cached_residual_mix=True) as active_state:
            assert active_state["bfloat_mma"] is True
            assert active_state["cached_residual_mix"] is True
            assert active_state["prompt_short_conv_enabled"] is False
        monkeypatch.delenv("MTPLX_INKLING_PROMPT_SHORT_CONV", raising=False)

        tok = rt.tokenizer
        prompt_text = (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>Write a short Python function `fib(n)` returning the n-th Fibonacci number.<|end_message|>"
        )
        prompt_ids = [int(t) for t in tok.encode(prompt_text, add_special_tokens=False)]
        greedy = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0)

        def _run_inkling(*, bfloat_mma: bool, cached_residual_mix: bool, max_tokens: int = 40):
            with inkling_gen.v3_toggles(
                bfloat_mma=bfloat_mma,
                cached_residual_mix=cached_residual_mix,
            ):
                return generate_mtpk(
                    rt,
                    prompt_ids,
                    max_tokens=max_tokens,
                    sampler=greedy,
                    speculative_depth=4,
                    seed=0,
                )

        # 1) Untouched W8 B1 baseline oracle
        out_b1 = _run_inkling(bfloat_mma=False, cached_residual_mix=False)
        assert len(out_b1.tokens) >= 16 and out_b1.text.strip()
        assert out_b1.stats.inkling_draft_sampling["v3_toggles"]["native_engine_active"] is True
        assert out_b1.stats.inkling_draft_sampling["v3_toggles"]["bfloat_mma"] is False
        assert out_b1.stats.inkling_draft_sampling["v3_toggles"]["cached_residual_mix"] is False

        # 2) Toggle cached_residual_mix=True vs untouched W8 B1 oracle
        out_crm = _run_inkling(bfloat_mma=False, cached_residual_mix=True)
        assert out_crm.stats.inkling_draft_sampling["v3_toggles"]["cached_residual_mix"] is True
        assert out_crm.tokens == out_b1.tokens, (
            f"Inkling cached_residual_mix parity mismatch vs W8 B1:\n"
            f"  B1 : {out_b1.tokens[:20]}\n  CRM: {out_crm.tokens[:20]}"
        )

        # 3) Toggle bfloat_mma=True vs untouched W8 B1 oracle
        out_bf = _run_inkling(bfloat_mma=True, cached_residual_mix=False)
        assert out_bf.stats.inkling_draft_sampling["v3_toggles"]["bfloat_mma"] is True
        assert out_bf.tokens == out_b1.tokens, (
            f"Inkling bfloat_mma parity mismatch vs W8 B1:\n"
            f"  B1: {out_b1.tokens[:20]}\n  BF: {out_bf.tokens[:20]}"
        )

        # 4) Both toggles ON together
        out_both = _run_inkling(bfloat_mma=True, cached_residual_mix=True)
        assert out_both.stats.inkling_draft_sampling["v3_toggles"]["bfloat_mma"] is True
        assert out_both.stats.inkling_draft_sampling["v3_toggles"]["cached_residual_mix"] is True
        assert out_both.tokens == out_b1.tokens

        # --- B. Real Inkling Constrained JSON Schema: C++ bitmask + V3SpeculativeVerifier GPU vs Host ---
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "language": {"type": "string", "enum": ["python", "rust"]},
                "score": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["language", "score"],
        }
        grammar_prompt_text = (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            '<|message_user|><|content_text|>Return JSON with language="python" and score=9.<|end_message|>'
        )
        grammar_prompt_ids = [int(t) for t in tok.encode(grammar_prompt_text, add_special_tokens=False)]
        spec = constraint_spec_from_response_format(
            {
                "type": "json_schema",
                "json_schema": {"name": "lang_score", "strict": True, "schema": schema},
            },
            tokenizer=tok,
        )
        assert spec is not None

        # Warm up llguidance tokenizer & Metal grammar kernels once so V3 vs host
        # provisional tok/s compares warm vs warm honestly.
        monkeypatch.setenv("MTPLX_INKLING_V3_GRAMMAR", "1")
        _warmup_g = generate_mtpk(
            rt,
            grammar_prompt_ids,
            max_tokens=16,
            sampler=greedy,
            speculative_depth=4,
            seed=0,
            constraint=spec.build(tok, prompt_ids=grammar_prompt_ids),
        )
        assert len(_warmup_g.tokens) > 0

        out_g_v3 = generate_mtpk(
            rt,
            grammar_prompt_ids,
            max_tokens=48,
            sampler=greedy,
            speculative_depth=4,
            seed=0,
            constraint=spec.build(tok, prompt_ids=grammar_prompt_ids),
        )
        v3_toggles_g = out_g_v3.stats.inkling_draft_sampling["v3_toggles"]
        assert v3_toggles_g["v3_grammar_rounds"] >= 1, f"Expected V3 GPU grammar rounds, got {v3_toggles_g}"
        assert out_g_v3.stats.constraint_completed is True
        parsed_v3 = json.loads(out_g_v3.text)
        assert set(parsed_v3.keys()) == {"language", "score"}
        assert parsed_v3["language"] in ("python", "rust")

        monkeypatch.setenv("MTPLX_INKLING_V3_GRAMMAR", "0")
        out_g_host = generate_mtpk(
            rt,
            grammar_prompt_ids,
            max_tokens=48,
            sampler=greedy,
            speculative_depth=4,
            seed=0,
            constraint=spec.build(tok, prompt_ids=grammar_prompt_ids),
        )
        assert out_g_v3.tokens == out_g_host.tokens, (
            f"Inkling V3 GPU grammar vs host fallback mismatch:\n"
            f"  V3  : {out_g_v3.tokens}\n  HOST: {out_g_host.tokens}"
        )

        # --- C. Law 1 Real Vision Tower Check on Inkling-2-Mini (422 BF16 tensors) ---
        with open(PACK_INKLING / "processor_config.json", "r", encoding="utf-8") as fh:
            ink_proc_raw = json.load(fh)
        ink_proc = ink_proc_raw.get("image_processor", ink_proc_raw)
        img = decode_image(_make_synthetic_png_bytes(128, 128))
        vis_out = rt.vision_tower.encode(img, ink_proc)
        vis_emb = vis_out[0] if isinstance(vis_out, tuple) else vis_out
        mx.eval(vis_emb)
        assert vis_emb.ndim == 2
        assert int(vis_emb.shape[-1]) == int(rt.model.config["hidden_size"])
        assert bool(mx.all(mx.isfinite(vis_emb)).item()) is True

        print(
            "\n[W3A-3 REAL INKLING-2-MINI PROVISIONAL RECEIPT] "
            f"native_engine_active={state0['native_engine_active']} (v{state0['native_engine_version']}) | "
            f"B1_tok_s={out_b1.stats.decode_tok_s:.1f} | "
            f"cached_residual_mix_tok_s={out_crm.stats.decode_tok_s:.1f} (100% parity) | "
            f"bfloat_mma_tok_s={out_bf.stats.decode_tok_s:.1f} (100% parity) | "
            f"both_tok_s={out_both.stats.decode_tok_s:.1f} (100% parity) | "
            f"v3_grammar_rounds={v3_toggles_g['v3_grammar_rounds']} "
            f"v3_grammar_tok_s={out_g_v3.stats.decode_tok_s:.1f} vs host={out_g_host.stats.decode_tok_s:.1f} "
            f"(100% bit-exact JSON={parsed_v3}) | "
            f"vision_emb_shape={tuple(int(d) for d in vis_emb.shape)} (provisional)"
        )
    finally:
        rt = None
        _release_gpu_memory()
