"""CPU-only unit tests for Flash-Next & Qwen4-35B-A3B fast lanes and memory guards.

Covers:
1. Real config.json + hermetic mirrors for Qwen3.8-Flash-Next (Bare-Speed &
   Optimized-Speed), Qwen4-35B-A3B (Bare-Speed), and Inkling-2-Mini (Bare-Speed).
2. Zero accidental fences across legacy FENCES, MOE_GROUPED_VERIFY, and V3
   ``v3_plan`` on M1-M4 (SIMD), M5 Max (NAX), and M5 Ultra (dual-die NAX).
3. ``family_settings`` tuning for ``qwen4_moe`` & ``fast_lane_env_stamp`` for
   both Flash-Next (``qwen4_exp``) and Qwen4-35B-A3B (``qwen4_moe``), proving
   ``copy_lane`` ``block_k=12`` keeps every verify window strictly inside
   ``hc_verify_read_q8`` (M<=15), ``moe_grouped_verify`` (M<=16), and
   ``v3_gqa_paged_attend`` (M<=16).
4. ``qwen4_m4_stage3`` compatibility, resolved down_mode ('grouped' on
   Flash-Next I=640 vs 'hybrid' on Qwen4-35B-A3B I=512), and ``moe_grouped_verify``
   dispatch across all four stage3 wrapper classes (M=2..16; M=1 falls through).
5. Flash-Next memory-plan & system-memory false-refusal fixes on 128 GB Macs
   with strict Law-5 crash safety preservation (small Macs, starved free pages,
   elevated compressor, heavy swap, and crash detectors remain uncompromised).

Strictly CPU-only: zero full model loads, zero GPU Metal kernel dispatches.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx import context_copy
from mtplx import memory_plan as mp
from mtplx import qwen4_m4_stage3 as stage3
from mtplx import system_memory as sm
from mtplx.backends import family_settings as fs
from mtplx.backends import fences
from mtplx.backends.geometry import Geometry
from mtplx.kernels import moe_grouped_verify as mgv
from mtplx.models.qwen4_exp import DecoderLayer, SparseMoeBlock
from mtplx.server import openai as srv

GIB = 1024**3
MIB = 1024**2

# ---------------------------------------------------------------------------
# Hermetic config fixtures mirroring real ~/.mtplx/models/*/config.json packs
# ---------------------------------------------------------------------------


def _flash_next_config(*, routed_group: int = 32, shared_bits: int = 8) -> dict:
    return {
        "model_type": "qwen4_exp",
        "quantization": {
            "bits": 4,
            "group_size": routed_group,
            "mode": "affine",
        },
        "vision_config": {"hidden_size": 1152, "out_hidden_size": 2560},
        "text_config": {
            "model_type": "qwen4_exp_text",
            "dtype": "bfloat16",
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 12,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "hc_count": 4,
            "hc_lowrank": 320,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "indexer_n_heads": 4,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2560,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
            "mtp": {"num_hidden_layers": 1, "layer_types": ["full_attention"]},
        },
    }


def _qwen4_35b_config() -> dict:
    return {
        "model_type": "qwen4_moe",
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
        "vision_config": {"hidden_size": 1152, "out_hidden_size": 2048},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "dtype": "bfloat16",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "indexer_n_heads": 4,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2048,
            "vocab_size": 248320,
            "max_position_embeddings": 1048576,
            "rope_parameters": {"partial_rotary_factor": 0.25},
            "mtp": {"num_hidden_layers": 1, "layer_types": ["full_attention"]},
        },
    }


def _inkling_config() -> dict:
    return {
        "model_type": "inkling2_loop",
        "hidden_size": 2304,
        "num_hidden_layers": 24,
        "core_start": 6,
        "core_end": 18,
        "num_passes": 3,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "n_routed_experts": 128,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1152,
        "vision_config": {"hidden_size": 1152},
    }


def _load_local_configs() -> list[tuple[str, dict]]:
    models_root = Path.home() / ".mtplx" / "models"
    names = (
        "Qwen3.8-Flash-Next-MTPLX-Bare-Speed",
        "Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
        "Qwen4-35B-A3B-MTPLX-Bare-Speed",
    )
    loaded: list[tuple[str, dict]] = []
    for name in names:
        cfg_path = models_root / name / "config.json"
        if cfg_path.is_file():
            loaded.append((name, json.loads(cfg_path.read_text(encoding="utf-8"))))
    return loaded


# ---------------------------------------------------------------------------
# 1. Fences & V3 Route Plan: Zero Accidental Declines on Flash-Next & 35B
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,cfg",
    [
        ("flash_next_bare", _flash_next_config(routed_group=64, shared_bits=4)),
        ("flash_next_opt", _flash_next_config(routed_group=32, shared_bits=8)),
        ("qwen4_35b_bare", _qwen4_35b_config()),
    ],
)
def test_zero_accidental_fences_on_flash_next_and_qwen4_35b(label: str, cfg: dict) -> None:
    legacy = fences.plan(cfg)
    assert legacy is not None, label
    assert legacy.declined == (), (label, [(v.fence.name, v.why_not) for v in legacy.declined])
    assert legacy.lines() == []

    geom = Geometry.from_config(cfg)
    assert fences.MOE_GROUPED_VERIFY.why_not(geom) == ""
    assert fences.fast_copy_window_max_block_k(cfg) == 14
    assert fences.recommended_fast_copy_block_k(cfg) == 12

    # Zero declines across M1-M4 (SIMD), M5 Max (NAX), and M5 Ultra (dual-die NAX),
    # for every verify width inside M in {1, 2, 4, 8, 9, 13, 15, 16}.
    expected_v3 = {
        "v3_gdn_tree",
        "v3_gqa_paged_attend",
        "v3_affine_moe_panel",
        "v3_hc_decode",
        "v3_qsa_index",
        "v3_vision_fast_lane",
    }
    for is_nax, dual_die in ((False, False), (True, False), (True, True)):
        for vw in (1, 2, 4, 8, 9, 13, 15, 16):
            vp = fences.v3_plan(
                cfg, is_nax=is_nax, dual_die=dual_die, verify_width=vw, context_len=131072
            )
            assert vp is not None
            declined = [
                (k.name, k.reason)
                for k in vp.kernels
                if k.family_applicable and not k.admitted
            ]
            assert declined == [], (label, is_nax, dual_die, vw, declined)
            admitted = {k.name for k in vp.kernels if k.serves}
            assert admitted == expected_v3
            moe_cap = next(k for k in vp.kernels if k.name == "v3_affine_moe_panel")
            assert "coalesced_verify_m2_to_m16" in moe_cap.cell_fence
            hc_cap = next(k for k in vp.kernels if k.name == "v3_hc_decode")
            assert "hc_verify_max_rows=15" in hc_cap.cell_fence

    # Verify old block_k=24 (M=25) would fall outside v3_gqa_paged_attend!
    vp_25 = fences.v3_plan(cfg, is_nax=True, verify_width=25, context_len=131072)
    assert vp_25 is not None
    assert not vp_25.serves("v3_gqa_paged_attend")


def test_real_local_model_configs_have_zero_declines() -> None:
    local = _load_local_configs()
    if not local:
        pytest.skip("local ~/.mtplx/models packs not present on this host")
    for name, cfg in local:
        lp = fences.plan(cfg)
        assert lp is not None and lp.declined == (), (name, lp.declined if lp else None)
        vp = fences.v3_plan(cfg, is_nax=True, verify_width=13, context_len=131072)
        assert vp is not None
        assert [k for k in vp.kernels if k.family_applicable and not k.admitted] == []
        assert fences.MOE_GROUPED_VERIFY.why_not(Geometry.from_config(cfg)) == ""


def test_moe_grouped_verify_fence_allows_decoupled_shared_width_and_fp16() -> None:
    cfg = _flash_next_config()
    cfg["text_config"]["dtype"] = "float16"
    cfg["text_config"]["shared_expert_intermediate_size"] = 1280
    geom = Geometry.from_config(cfg)
    assert fences.MOE_GROUPED_VERIFY.why_not(geom) == ""


def test_inkling_config_v3_plan_admits_loop_and_vision() -> None:
    vp = fences.v3_plan(_inkling_config(), is_nax=True, verify_width=4, context_len=65536)
    assert vp is not None
    assert vp.serves("v3_inkling_loop")
    assert vp.serves("v3_vision_fast_lane")
    assert [k for k in vp.kernels if k.family_applicable and not k.admitted] == []


# ---------------------------------------------------------------------------
# 2. Family Settings: QWEN4_MOE_SETTINGS & Fast-Lane Env Stamps
# ---------------------------------------------------------------------------


def test_qwen4_moe_settings_tuned_for_wide_prefill_and_fast_copy_windows() -> None:
    block = fs.family_settings("qwen4_moe")
    assert block is not None

    # Wide prefill & QSA sparse crossover require tensor-unit GPUs.
    assert block["prefill_wide_chunk_tokens"].value == 4096
    assert block["prefill_wide_chunk_tokens"].source == fs.MEASURED
    assert block["prefill_wide_chunk_tokens"].requires == fs.TENSOR_UNIT_GPU
    assert block["qsa_prefill_wide_min_context"].value == 4096
    assert block["qsa_prefill_wide_min_context"].source == fs.MEASURED
    assert block["qsa_prefill_wide_min_context"].requires == fs.TENSOR_UNIT_GPU

    # Copy lane block_k=12 keeps all verify widths inside hc_verify_read_q8 (M<=15)
    # and moe_grouped_verify (M<=16, pre-compiled rows include 9 and 13).
    copy_lane = block["copy_lane"].value
    assert copy_lane["block_k"] == 12
    assert copy_lane["probation_k"] == 8
    widths = context_copy.ladder_widths((copy_lane["block_k"], copy_lane["probation_k"]))
    assert widths == frozenset({9, 13})
    assert max(widths) <= fences.HC_VERIFY_READ_MAX_ROWS
    assert widths.issubset(set(stage3.MOE_GROUPED_VERIFY_ROWS))

    # Non-NAX stamp carries copy block_k=12 only (never stamps M5 wide prefill).
    assert fs.family_env_stamp("qwen4_moe") == {"MTPLX_CONTEXT_COPY_K": "12"}
    assert fs.family_env_stamp("qwen4_moe", capabilities=(fs.TENSOR_UNIT_GPU,)) == {
        "MTPLX_QWEN4_PREFILL_WIDE_CHUNK": "4096",
        "MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT": "4096",
        "MTPLX_CONTEXT_COPY_K": "12",
    }

    # MoE EV priors are distinct from dense 27B priors.
    priors = block["depth_policy_priors"].value
    assert priors["baseline_tok_s"] > fs.family_settings("qwen3_8")["depth_policy_priors"].value["baseline_tok_s"]
    assert priors["base_depth"] == 3


@pytest.mark.parametrize("family", ("qwen4_exp", "qwen4_moe"))
def test_fast_lane_env_stamp_unlocks_all_fast_lanes_for_flash_next_and_35b(family: str) -> None:
    policy = fs.fast_lane_policy(family)
    assert policy is not None
    assert policy["prefill_wide_chunk_tokens"] == 4096
    assert policy["qsa_prefill_wide_min_context"] == 4096
    assert policy["copy_block_k"] == 12
    assert policy["copy_max_verify_rows"] == 13 <= fences.HC_VERIFY_READ_MAX_ROWS
    assert policy["moe_coalesced"] is True
    assert policy["verify_strategy"] == "batched"

    nax_stamp = fs.fast_lane_env_stamp(family, capabilities=(fs.TENSOR_UNIT_GPU,))
    assert nax_stamp == {
        "MTPLX_QWEN4_PREFILL_WIDE_CHUNK": "4096",
        "MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT": "4096",
        "MTPLX_CONTEXT_COPY_K": "12",
        "MTPLX_QWEN4_MOE_COALESCED": "1",
        "MTPLX_FIXED_M4_COPY_WINDOWS": "1",
        "MTPLX_QWEN4_QPRODUCT": "1",
        "MTPLX_ROW_STABLE_QPRODUCT": "1",
        "MTPLX_QWEN4_DEFERRED_GDN_COMMIT": "1",
        "MTPLX_QWEN4_DRAFT_PROGRAM": "1",
        "MTPLX_QWEN4_ROUND_PROGRAM": "0",
        "MTPLX_QWEN4_MTP_ADVANCE": "1",
        "MTPLX_METAL_TOPK_SAMPLER": "1",
        "MTPLX_PLE_GPU": "auto",
        "MTPLX_PLE_FAST_DECODE": "1",
        "MTPLX_QSA_DENSE_VERIFY_FUSED": "1",
        "MTPLX_QSA_GATHER_MIN_CONTEXT": "2048",
        "MTPLX_FRSPEC_PACK_BITS": "4",
        "MTPLX_HC_PREFILL_NAX": "1",
        "MTPLX_QSA_NAX_HALF2": "1",
    }

    # Without tensor units, NAX-only prefill knobs are NOT stamped, while portable
    # decode fast lanes remain ON and S-Mode / opt-in lanes stay OFF.
    portable_stamp = fs.fast_lane_env_stamp(family, capabilities=())
    assert "MTPLX_QWEN4_PREFILL_WIDE_CHUNK" not in portable_stamp
    assert "MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT" not in portable_stamp
    assert "MTPLX_HC_PREFILL_NAX" not in portable_stamp
    assert "MTPLX_QSA_NAX_HALF2" not in portable_stamp
    assert "MTPLX_QWEN4_HC_VERIFY_Q4" not in portable_stamp
    assert "MTPLX_ADAPTIVE_EV_DEPTH" not in portable_stamp
    assert portable_stamp["MTPLX_CONTEXT_COPY_K"] == "12"
    assert portable_stamp["MTPLX_QWEN4_MOE_COALESCED"] == "1"
    assert portable_stamp["MTPLX_FIXED_M4_COPY_WINDOWS"] == "1"
    assert "MTPLX_QWEN4_HC_VERIFY_Q8" not in portable_stamp
    assert portable_stamp["MTPLX_QWEN4_QPRODUCT"] == "1"
    assert portable_stamp["MTPLX_FRSPEC_PACK_BITS"] == "4"
    assert portable_stamp["MTPLX_QSA_GATHER_MIN_CONTEXT"] == "4096"
    # Explicit hc-q8 opt-in stamps MTPLX_QWEN4_HC_VERIFY_Q8=1.
    q8_stamp = fs.fast_lane_env_stamp(family, capabilities=(), attention_quant="hc-q8")
    assert q8_stamp["MTPLX_QWEN4_HC_VERIFY_Q8"] == "1"


# ---------------------------------------------------------------------------
# 3. qwen4_m4_stage3 + moe_grouped_verify Integration (CPU-Only Mocked)
# ---------------------------------------------------------------------------


class _ArraySpec:
    def __init__(self, shape: tuple[int, ...], dtype) -> None:
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        size = 1
        for dim in self.shape:
            size *= int(dim)
        self.size = size

    def reshape(self, *dims: int) -> "_ArraySpec":
        return _ArraySpec(dims, self.dtype)


def _mock_qproj(bits: int, group: int, out_dims: int, in_dims: int, dtype=mx.bfloat16):
    return SimpleNamespace(
        bits=bits,
        group_size=group,
        mode="affine",
        weight=_ArraySpec((out_dims, in_dims * bits // 32), mx.uint32),
        scales=_ArraySpec((out_dims, in_dims // group), dtype),
        biases=_ArraySpec((out_dims, in_dims // group), dtype),
    )


def _mock_moe_layer(
    *,
    hidden: int,
    inter: int,
    shared_inter: int,
    num_experts: int,
    top_k: int,
    routed_bits: int,
    routed_group: int,
    shared_bits: int,
    shared_group: int,
    dtype=mx.bfloat16,
):
    routed = SimpleNamespace(
        bits=routed_bits,
        group_size=routed_group,
        mode="affine",
        gu_weight=_ArraySpec((num_experts, 2 * inter, hidden * routed_bits // 32), mx.uint32),
        gu_scales=_ArraySpec((num_experts, 2 * inter, hidden // routed_group), dtype),
        gu_biases=_ArraySpec((num_experts, 2 * inter, hidden // routed_group), dtype),
        down_proj=SimpleNamespace(
            bits=routed_bits,
            group_size=routed_group,
            mode="affine",
            weight=_ArraySpec((num_experts, hidden, inter * routed_bits // 32), mx.uint32),
            scales=_ArraySpec((num_experts, hidden, inter // routed_group), dtype),
            biases=_ArraySpec((num_experts, hidden, inter // routed_group), dtype),
        ),
    )
    shared = SimpleNamespace(
        bits=shared_bits,
        group_size=shared_group,
        mode="affine",
        gu_weight=_ArraySpec((2 * shared_inter, hidden * shared_bits // 32), mx.uint32),
        gu_scales=_ArraySpec((2 * shared_inter, hidden // shared_group), dtype),
        gu_biases=_ArraySpec((2 * shared_inter, hidden // shared_group), dtype),
        down_proj=_mock_qproj(shared_bits, shared_group, hidden, shared_inter, dtype=dtype),
    )
    block = SimpleNamespace(
        num_experts=num_experts,
        top_k=top_k,
        norm_topk_prob=True,
        sharding_group=None,
        gate=_mock_qproj(8, 64, num_experts, hidden, dtype=dtype),
        shared_expert_gate=_mock_qproj(shared_bits, shared_group, 1, hidden, dtype=dtype),
        switch_mlp=routed,
        shared_expert=shared,
    )
    return SimpleNamespace(
        mlp=block,
        mlp_hyper_connection=SimpleNamespace(hc_count=4, hidden_size=hidden),
    )


@pytest.mark.parametrize(
    "label,dims,packing,expected_down",
    [
        ("flash_next_bare", (2560, 640, 640, 512, 10), (4, 64, 4, 64), "grouped"),
        ("flash_next_opt", (2560, 640, 640, 512, 10), (4, 32, 8, 64), "grouped"),
        ("qwen4_35b_bare", (2048, 512, 512, 256, 8), (4, 64, 4, 64), "hybrid"),
        ("qwen4_35b_opt", (2048, 512, 512, 256, 8), (4, 32, 8, 64), "hybrid"),
        ("qwen4_35b_qual", (2048, 512, 512, 256, 8), (8, 64, 8, 64), "hybrid"),
    ],
)
@pytest.mark.parametrize("dtype", (mx.bfloat16, mx.float16))
def test_stage3_moe_grouped_verify_compatibility_and_down_mode_resolution(
    label: str, dims, packing, expected_down: str, dtype
) -> None:
    h, inter, si, e, k = dims
    rb, rg, sb, sg = packing
    layer = _mock_moe_layer(
        hidden=h,
        inter=inter,
        shared_inter=si,
        num_experts=e,
        top_k=k,
        routed_bits=rb,
        routed_group=rg,
        shared_bits=sb,
        shared_group=sg,
        dtype=dtype,
    )
    for m in stage3.MOE_GROUPED_VERIFY_ROWS:
        ok, why = stage3.moe_grouped_verify_compatible(layer, rows=m, dtype=dtype)
        assert ok is True and why is None, (label, dtype, m, why)
    assert stage3.resolved_moe_grouped_down_mode(layer, down_mode="auto") == expected_down
    assert stage3.resolved_moe_grouped_down_mode(layer, down_mode="grouped") == "grouped"
    assert stage3.resolved_moe_grouped_down_mode(layer, down_mode="hybrid") == "hybrid"


def test_stage3_all_four_wrappers_dispatch_moe_grouped_verify_for_m2_to_m16(monkeypatch) -> None:
    calls: list[tuple[int, str, bool]] = []

    monkeypatch.setattr(
        mgv,
        "serves",
        lambda block, rows=None, dtype=None: (
            bool(getattr(block, "_mtplx_moe_grouped_verify", None))
            and rows is not None
            and int(rows) in getattr(block, "_mtplx_moe_grouped_verify", ())
        ),
    )

    def _fake_forward(block, x, hyper=None, inject=None, *, down_mode="auto", **_kw):
        rows = int(x.size // x.shape[-1])
        calls.append((rows, str(down_mode), hyper is not None))
        return hyper if hyper is not None else x

    monkeypatch.setattr(mgv, "forward", _fake_forward)

    # 1. Both decoder-layer wrappers (_M4PairedRoutedGluResidualTailDecoderLayer
    #    and _M4RoutedDownResidualTailDecoderLayer) dispatch M in (2, 4, 9, 13, 15, 16)
    #    to moe_grouped_verify and let M=1 fall through.
    for cls in (
        stage3._M4PairedRoutedGluResidualTailDecoderLayer,
        stage3._M4RoutedDownResidualTailDecoderLayer,
    ):
        calls.clear()
        layer = cls.__new__(cls)
        mlp = SimpleNamespace(
            top_k=10,
            _mtplx_moe_grouped_verify=stage3.MOE_GROUPED_VERIFY_ROWS,
            _mtplx_moe_grouped_down_mode="grouped",
        )
        layer.mlp = mlp
        layer.is_linear = False
        layer.attn_hyper_connection = lambda h: (h, h, h)
        layer.self_attn = lambda m, c: m
        layer.mlp_hyper_connection = lambda h, pending=None: (h, h, h)
        layer._mtplx_m4_routed_glu = None
        layer._mtplx_m4_routed_down_residual_tail = None
        layer._mtplx_m4_route = None

        for m in (2, 4, 9, 13, 15, 16):
            hidden = _ArraySpec((1, m, 16), mx.bfloat16)
            out = layer(hidden, input_ids=None, ssm_mask=None, cache=None)
            assert out is hidden
        assert [c[0] for c in calls] == [2, 4, 9, 13, 15, 16]
        assert all(c[1] == "grouped" and c[2] is True for c in calls)

    # 2. Both SparseMoeBlock wrappers (_M4Stage3SparseMoeBlock and
    #    _M4RoutedDownReduceSparseMoeBlock) also dispatch M in (2, 4, 13, 15, 16).
    for cls in (
        stage3._M4Stage3SparseMoeBlock,
        stage3._M4RoutedDownReduceSparseMoeBlock,
    ):
        calls.clear()
        block = cls.__new__(cls)
        block._mtplx_moe_grouped_verify = stage3.MOE_GROUPED_VERIFY_ROWS
        block._mtplx_moe_grouped_down_mode = "auto"
        for m in (2, 4, 13, 15, 16):
            x = _ArraySpec((1, m, 16), mx.bfloat16)
            out = block(x)
            assert out is x
        assert [c[0] for c in calls] == [2, 4, 13, 15, 16]
        assert all(c[1] == "auto" and c[2] is False for c in calls)


def test_install_moe_grouped_verify_is_idempotent_and_validates_down_mode(monkeypatch) -> None:
    layer = _mock_moe_layer(
        hidden=2560,
        inter=640,
        shared_inter=640,
        num_experts=512,
        top_k=10,
        routed_bits=4,
        routed_group=32,
        shared_bits=8,
        shared_group=64,
    )
    install_calls = []

    def _fake_install(layers, *, rows=(4,), down_mode="auto"):
        install_calls.append((len(layers), tuple(rows), down_mode))
        for item in layers:
            item.mlp._mtplx_moe_grouped_verify = tuple(rows)
            item.mlp._mtplx_moe_grouped_down_mode = down_mode
        return {
            "cut": mgv.CUT,
            "layers": len(layers),
            "bound": len(layers),
            "rows": tuple(rows),
            "down_mode": down_mode,
            "declined": {},
        }

    monkeypatch.setattr(mgv, "install", _fake_install)
    first = stage3.install_moe_grouped_verify([layer], down_mode="auto")
    assert first["bound"] == 1
    assert first["resolved_down_mode"] == "grouped"
    assert len(install_calls) == 1

    # Second call with same or subset rows reuses binding without re-running self-checks.
    second = stage3.install_moe_grouped_verify([layer], rows=(4, 9, 13), down_mode="auto")
    assert second["reused_existing_binding"] is True
    assert second["resolved_down_mode"] == "grouped"
    assert len(install_calls) == 1

    with pytest.raises(ValueError, match="down_mode"):
        stage3.install_moe_grouped_verify([layer], down_mode="invalid_mode")


# ---------------------------------------------------------------------------
# 4. Flash-Next Memory Plan & System Memory Guard: No False 507s, Law 5 Intact
# ---------------------------------------------------------------------------


def test_flash_next_128gb_unified_admission_admits_64k_and_128k_with_sparse_crossover(
    monkeypatch,
) -> None:
    monkeypatch.setattr("mtplx.memory_plan.detect_iogpu_wired_limit_bytes", lambda: None)
    fn_cfg = _flash_next_config(routed_group=32, shared_bits=8)
    fn_weights = int(77.33 * GIB)

    assert mp.qsa_sparse_crossover_tokens_for_config(fn_cfg, chunk_size=4096, has_tensor_units=True) == 4096
    assert mp.qsa_sparse_crossover_tokens_for_config(fn_cfg, chunk_size=1024, has_tensor_units=True) == 32768
    assert mp.qsa_sparse_crossover_tokens_for_config(fn_cfg, chunk_size=4096, has_tensor_units=False) is None
    assert mp.qsa_sparse_crossover_tokens_for_config(_inkling_config(), chunk_size=4096, has_tensor_units=True) is None

    # Without sparse crossover (dense mask), 64K & 128K at chunk=4096 exceed 90 GiB.
    dense_128k = mp.plan_unified_admission(
        total_ram_bytes=128 * GIB,
        model_profile=fn_cfg,
        model_weights_bytes=fn_weights,
        context_len=131072,
        lanes=1,
        chunk_size=4096,
    )
    assert dense_128k.admitted is False

    # With Flash-Next's actual M5 sparse crossover (4,096 tokens), 32K, 64K, and 128K
    # all admit cleanly inside the 90 GiB desktop envelope (leaving 38 GiB for macOS!).
    for ctx in (32768, 65536, 131072):
        admitted = mp.plan_unified_admission(
            total_ram_bytes=128 * GIB,
            model_profile=fn_cfg,
            model_weights_bytes=fn_weights,
            context_len=ctx,
            lanes=1,
            chunk_size=4096,
            sparse_crossover_tokens=4096,
        )
        assert admitted.admitted is True, (ctx, admitted.total_projected_peak_bytes / GIB)
        assert admitted.usable_engine_bytes == 90 * GIB
        assert admitted.os_headroom_bytes == 38 * GIB

    # Law 5: same 128K request on a 96 GB Mac (usable 84 GiB) MUST still be refused!
    tight_96 = mp.plan_unified_admission(
        total_ram_bytes=96 * GIB,
        model_profile=fn_cfg,
        model_weights_bytes=fn_weights,
        context_len=131072,
        lanes=1,
        chunk_size=4096,
        resident_floor_bytes=int(83.3 * GIB),
        sparse_crossover_tokens=4096,
    )
    assert tight_96.admitted is False


def test_admission_envelope_honors_resident_floor_on_128gb_without_starving_small_macs(
    monkeypatch,
) -> None:
    monkeypatch.setattr("mtplx.memory_plan.detect_iogpu_wired_limit_bytes", lambda: None)
    # Default 128 GB without high resident floor keeps G5 90 GiB / 38 GiB desktop headroom.
    assert mp.admission_envelope_bytes(128 * GIB) == 90 * GIB
    # Model with 92 GiB resident floor gets 96 GiB (75% share, 32 GiB OS headroom),
    # matching engine_envelope_bytes instead of being crushed back to 90 GiB.
    assert mp.admission_envelope_bytes(128 * GIB, resident_floor_bytes=92 * GIB) == 96 * GIB
    # Model with 100 GiB resident floor gets 112 GiB (16 GiB OS reserve).
    assert mp.admission_envelope_bytes(128 * GIB, resident_floor_bytes=100 * GIB) == 112 * GIB
    # Small Macs NEVER lose their OS/driver floor (2 GiB on 8 GB, 4 GiB on 16/32 GB).
    assert mp.admission_envelope_bytes(8 * GIB, resident_floor_bytes=7 * GIB) <= 6 * GIB
    assert mp.admission_envelope_bytes(16 * GIB, resident_floor_bytes=14 * GIB) <= 12 * GIB
    assert mp.admission_envelope_bytes(32 * GIB, resident_floor_bytes=30 * GIB) <= 28 * GIB

    # End-to-end plan_unified_admission admits a 86 GiB pack with 92 GiB resident floor on 128 GB.
    fn_cfg = _flash_next_config(routed_group=32, shared_bits=8)
    budget = mp.plan_unified_admission(
        total_ram_bytes=128 * GIB,
        model_profile=fn_cfg,
        model_weights_bytes=86 * GIB,
        context_len=32768,
        lanes=1,
        chunk_size=4096,
        resident_floor_bytes=92 * GIB,
        sparse_crossover_tokens=4096,
    )
    assert budget.admitted is True
    assert budget.usable_engine_bytes == 96 * GIB
    assert budget.os_headroom_bytes == 32 * GIB


def test_system_memory_reclaimable_inactive_credit_prevents_false_flash_next_507(monkeypatch) -> None:
    monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_INACTIVE_CREDIT", raising=False)
    monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES", raising=False)
    monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_SHED_FLOOR_BYTES", raising=False)

    # Realistic 128 GB M5 Max with Flash-Next loaded (~85 GiB wired), calm desktop:
    # 3 GiB free + 8 GiB file-backed = 11 GiB available_bytes, PLUS 22 GiB inactive
    # (14 GiB strictly disjoint inactive anonymous pages), only 2 GiB compressed, 0 swap.
    calm_flash_next = sm.SystemMemory(
        available_bytes=11 * GIB,
        total_bytes=128 * GIB,
        level_percent=32,
        free_bytes=3 * GIB,
        file_backed_bytes=8 * GIB,
        wired_bytes=85 * GIB,
        compressor_bytes=2 * GIB,
        swap_used_bytes=0,
        inactive_bytes=22 * GIB,
        purgeable_bytes=0,
        speculative_bytes=0,
        internal_bytes=20 * GIB,
    )
    credit = sm.reclaimable_inactive_credit_bytes(calm_flash_next)
    assert credit == (22 * GIB - 8 * GIB) // 4 == int(3.5 * GIB)
    assert sm.effective_admission_available_bytes(calm_flash_next) == int(14.5 * GIB)
    # A 6 GiB Flash-Next turn previously tripped abort_floor = 91 // 16 = 5.69 GiB
    # (6 + 5.69 = 11.69 > 11.0 GiB -> false 507). With bounded reclaimable credit,
    # it fits cleanly (14.5 >= 11.69 -> shortfall 0).
    assert sm.admission_shortfall_bytes(calm_flash_next, growth_bytes=6 * GIB, floor="abort") == 0
    assert calm_flash_next.to_dict()["reclaimable_inactive_credit_bytes"] == credit

    # Kill switch disables credit cleanly.
    monkeypatch.setenv("MTPLX_SYSTEM_MEMORY_INACTIVE_CREDIT", "0")
    assert sm.reclaimable_inactive_credit_bytes(calm_flash_next) == 0
    assert sm.admission_shortfall_bytes(calm_flash_next, growth_bytes=6 * GIB, floor="abort") > 0


def test_reclaimable_inactive_credit_strict_law5_safety_bounds(monkeypatch) -> None:
    monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_INACTIVE_CREDIT", raising=False)

    base_kwargs = dict(
        available_bytes=11 * GIB,
        total_bytes=128 * GIB,
        level_percent=30,
        free_bytes=3 * GIB,
        file_backed_bytes=8 * GIB,
        wired_bytes=85 * GIB,
        compressor_bytes=2 * GIB,
        swap_used_bytes=0,
        inactive_bytes=24 * GIB,
        purgeable_bytes=0,
    )

    # 1. Zero double-counting: inactive <= file_backed + purgeable -> credit == 0.
    all_file_inactive = sm.SystemMemory(**{**base_kwargs, "inactive_bytes": 8 * GIB})
    assert sm.reclaimable_inactive_credit_bytes(all_file_inactive) == 0

    # 2. Small Macs (< 96 GiB) NEVER get inactive credit (small-Mac Law 5 discipline).
    for small_ram in (16, 24, 32, 48, 64):
        small_reading = sm.SystemMemory(
            **{
                **base_kwargs,
                "total_bytes": small_ram * GIB,
                "wired_bytes": int(small_ram * 0.6 * GIB),
                "available_bytes": 4 * GIB,
                "file_backed_bytes": 1 * GIB,
                "inactive_bytes": 12 * GIB,
            }
        )
        assert sm.reclaimable_inactive_credit_bytes(small_reading) == 0, small_ram

    # 3. Starved free pages (< kernel target): credit == 0 immediately!
    starved = sm.SystemMemory(**{**base_kwargs, "free_bytes": 16 * MIB})
    assert sm.reclaimable_inactive_credit_bytes(starved) == 0

    # 4. Elevated compressor (>= compressor_full // 2 = 16 GiB on 128 GB): credit == 0!
    heavy_comp = sm.SystemMemory(**{**base_kwargs, "compressor_bytes": 16 * GIB})
    assert sm.reclaimable_inactive_credit_bytes(heavy_comp) == 0

    # 5. Heavy swap (>= 8 GiB): credit == 0!
    heavy_swap = sm.SystemMemory(**{**base_kwargs, "swap_used_bytes": 8 * GIB})
    assert sm.reclaimable_inactive_credit_bytes(heavy_swap) == 0

    # 6. Crash detectors (thrashing_base, compressor_full, system_pressure_level) NEVER
    #    use inactive credit and STILL fire CRITICAL under real crash trajectories!
    prev = sm.SystemMemory(
        available_bytes=3 * GIB,
        total_bytes=128 * GIB,
        level_percent=15,
        free_bytes=16 * MIB,
        file_backed_bytes=3 * GIB - 16 * MIB,
        wired_bytes=88 * GIB,
        compressor_bytes=32 * GIB,
        swap_used_bytes=2 * GIB,
        inactive_bytes=20 * GIB,
        monotonic_s=100.0,
    )
    now = sm.SystemMemory(
        available_bytes=3 * GIB,
        total_bytes=128 * GIB,
        level_percent=12,
        free_bytes=16 * MIB,
        file_backed_bytes=3 * GIB - 16 * MIB,
        wired_bytes=88 * GIB,
        compressor_bytes=33 * GIB,
        swap_used_bytes=2 * GIB + 512 * MIB,
        inactive_bytes=20 * GIB,
        monotonic_s=101.0,
    )
    assert sm.reclaimable_inactive_credit_bytes(now) == 0
    assert sm.thrashing_base(now, prev) is prev
    assert sm.compressor_full(now, prev) is True
    assert sm.system_pressure_level(now, prev) == 4


def test_prefill_admission_admits_calm_flash_next_turn_and_refuses_truly_short_turn(
    monkeypatch,
) -> None:
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "auto")
    monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_INACTIVE_CREDIT", raising=False)
    monkeypatch.setattr(srv, "_record_guard_event", lambda state, payload: None)
    monkeypatch.setattr(
        srv,
        "_mlx_memory_stats_live",
        lambda: {
            "ok": True,
            "active_memory_bytes": int(78 * GIB),
            "cache_memory_bytes": int(1 * GIB),
        },
    )
    monkeypatch.setattr(srv, "phys_footprint_bytes", lambda *a, **k: int(82 * GIB))
    monkeypatch.setattr(srv, "_release_allocator_pool", lambda: {"pool_bytes": 0})
    monkeypatch.setattr(srv, "_settle_released_memory", lambda *_a, **_k: None)

    state = SimpleNamespace(
        metal_memory_caps={"memory_limit_bytes": 96 * GIB, "total_ram_bytes": 128 * GIB},
        memory_plan=SimpleNamespace(
            kv_bytes_per_token=24_576,
            kv_bytes_per_token_effective=24_576,
            aux_bytes_per_token=7_872,
            prefill_transient_bytes_per_token=0,
            runtime_transients_bytes=3 * GIB,
            model_weights_bytes=int(77.3 * GIB),
        ),
        dashboard=SimpleNamespace(),
        allow_swap=False,
        runtime=None,
        sessions=None,
    )

    # 64K Flash-Next turn on calm 128 GB Mac (10 GiB free+file + 24 GiB inactive ->
    # +4 GiB bounded inactive credit = 14 GiB effective supply, clearing 5.7 GiB abort floor).
    calm = sm.SystemMemory(
        available_bytes=10 * GIB,
        total_bytes=128 * GIB,
        level_percent=30,
        free_bytes=3 * GIB,
        file_backed_bytes=7 * GIB,
        wired_bytes=85 * GIB,
        compressor_bytes=2 * GIB,
        swap_used_bytes=0,
        inactive_bytes=24 * GIB,
        purgeable_bytes=0,
    )
    monkeypatch.setattr(sm, "_reader", lambda: calm)
    receipt_ok = srv._prefill_admission_shed(
        state, prompt_ids=list(range(65_536)), session_bank=None, session_id="s1"
    )
    assert receipt_ok is None or receipt_ok.get("refused") is not True

    # Same 64K turn when the Mac is ACTUALLY tight (heavy compressor, low free pages):
    # credit drops to 0 and admission MUST refuse with 507 (Law 5 intact!).
    tight = sm.SystemMemory(
        available_bytes=6 * GIB,
        total_bytes=128 * GIB,
        level_percent=14,
        free_bytes=256 * MIB,
        file_backed_bytes=6 * GIB - 256 * MIB,
        wired_bytes=88 * GIB,
        compressor_bytes=24 * GIB,
        swap_used_bytes=4 * GIB,
        inactive_bytes=20 * GIB,
        purgeable_bytes=0,
    )
    monkeypatch.setattr(sm, "_reader", lambda: tight)
    receipt_bad = srv._prefill_admission_shed(
        state, prompt_ids=list(range(65_536)), session_bank=None, session_id="s1"
    )
    assert receipt_bad is not None
    assert receipt_bad.get("refused") is True
    assert receipt_bad.get("refusal_reason") == "system_memory_short_after_reclamation"
