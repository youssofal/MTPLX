"""CPU-only verification suite for MTPLX v3 Wave 1-D deliverables:

1. Six Frozen Contracts (C1-C6) C++20/Python ABI layout parity via clang++.
2. 17+ Term Round Coverage Ledger completeness & hygiene.
3. Unified Physical Admission Budget & ``recommended_max_lanes`` matrix
   (8/16/32/64/128 GB across dense 4B/9B/27B, 35B MoE, Flash-Next, Qwen4
   Dense & MoE including omitted HF defaults, multi-lane, Lossless vs S-Mode).
4. Session Bank schema version + execution profile digest isolation (RAM & SSD)
   and image-turn anchor preservation (W8 ``814bff64d`` + tight-budget tail fix).
5. Persistent versioned Kernel Verdict Table, off-load-path deferred parity
   verifier, zero boot-time timing races, and ``pipelines_created_while_serving == 0``.

Strictly CPU-only (zero GPU model loads, zero Metal kernel execution).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import threading
from types import SimpleNamespace

import pytest

from mtplx.engine.contracts import (
    ABI_VERSION,
    AccessKind,
    ActivationDtype,
    AtomicPublicationEpochs,
    BANK_SCHEMA_VERSION as CONTRACT_BANK_SCHEMA_VERSION,
    BufferExtent,
    ChipTier,
    ComputeMode,
    DecisionCommit,
    DispatchFlight,
    EnergySource,
    ExecutionProfile,
    FlightStatus,
    KvLayout,
    MAX_PATH_ROWS,
    NATIVE_API_VERSION,
    PhaseOperatorRecord,
    ProposalLaw,
    ProposalSource,
    RngCounter,
    RoundSlotInput,
    RuntimeReceipt,
    StopReason,
    StorageAdmission,
    StorageBackend,
    WeightCodec,
    abi_layout_manifest,
)
from mtplx.engine.selfcheck_cache import (
    CACHE_ENV_VAR,
    CACHE_PATH_ENV_VAR,
    SelfCheckFingerprint,
    fingerprint_to_verdict_key,
)
from mtplx.engine.verdict_table import (
    EXACTNESS_CLASS_A,
    EXACTNESS_CLASS_B,
    DeferredParityVerifier,
    KernelVerdictTable,
    ServingPipelineGuard,
    VERDICT_TABLE_ENV_VAR,
    VERDICT_TABLE_PATH_ENV_VAR,
    VerdictKey,
    assert_zero_pipelines_created_while_serving,
    begin_serving,
    chip_tier_from_gpu_family,
    detect_native_api_version,
    detect_os_build,
    end_serving,
    pipelines_created_while_serving,
    record_pipeline_created,
    reset_serving_pipeline_counters,
    serving_phase,
    serving_pipeline_snapshot,
)
from mtplx.memory_plan import (
    GIB,
    MAX_CONCURRENT_LANES,
    ModelMemoryProfile,
    admission_envelope_bytes,
    coarse_draft_vocab_bytes_from_config,
    dense_kv_bytes_per_token_from_config,
    family_transient_peak_bytes,
    gdn_state_bytes_from_config,
    gdn_undo_snapshot_bytes_from_config,
    kv_byte_factor_for_mode,
    os_headroom_floor_bytes,
    plan_memory,
    plan_unified_admission,
    qsa_aux_bytes_per_token_from_config,
    qsa_prefill_transient_bytes_per_token_from_config,
    recommended_max_lanes,
)
from mtplx.session_bank import (
    BANK_SCHEMA_VERSION,
    LEGACY_BANK_SCHEMA_VERSION,
    CacheMissReason,
    SessionBank,
    compute_execution_profile_digest,
)

MIB = 1024 * 1024
REPO_ROOT = Path(__file__).resolve().parents[1]
V3_ABI_HEADER = REPO_ROOT / "native" / "engine" / "v3_abi.h"
ROUND_COVERAGE_DOC = REPO_ROOT / "mtplx" / "engine" / "round_coverage.md"


# ---------------------------------------------------------------------------
# 1. Six Frozen Contracts: C++20 / Python ABI Layout Parity & Round-Trips
# ---------------------------------------------------------------------------


def test_cpp20_header_strict_syntax_check() -> None:
    clangxx = shutil.which("clang++")
    if clangxx is None:
        pytest.skip("clang++ not available on PATH")
    res = subprocess.run(
        [
            clangxx,
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-fsyntax-only",
            "-x",
            "c++",
            str(V3_ABI_HEADER),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"clang++ failed:\nstdout={res.stdout}\nstderr={res.stderr}"


def test_cpp_python_abi_layout_byte_for_byte_parity(tmp_path: Path) -> None:
    """Compile a C++20 dumper against native/engine/v3_abi.h and assert exact
    sizeof and offsetof parity for EVERY field of all 7 ABI structs."""
    clangxx = shutil.which("clang++")
    if clangxx is None:
        pytest.skip("clang++ not available on PATH")

    py_manifest = abi_layout_manifest()
    lines = [
        "#include <cstddef>",
        "#include <cstdio>",
        '#include "v3_abi.h"',
        "using namespace mtplx::v3_abi;",
        "int main() {",
        '  std::printf("{\\n");',
        '  std::printf("  \\"abi_version\\": %u,\\n", kAbiVersion);',
        '  std::printf("  \\"native_api_version\\": %u,\\n", kNativeApiVersion);',
        '  std::printf("  \\"bank_schema_version\\": %u,\\n", kBankSchemaVersion);',
        '  std::printf("  \\"max_path_rows\\": %u,\\n", kMaxPathRows);',
        '  std::printf("  \\"structs\\": {\\n");',
    ]
    struct_names = list(py_manifest.keys())
    for s_idx, s_name in enumerate(struct_names):
        s_info = py_manifest[s_name]
        fields = list(s_info["fields"].keys())
        lines.append(f'  std::printf("    \\"{s_name}\\": {{\\n");')
        lines.append(
            f'  std::printf("      \\"sizeof\\": %zu, \\"fields\\": {{\\n", '
            f"sizeof({s_name}));"
        )
        for f_idx, f_name in enumerate(fields):
            comma = "," if f_idx + 1 < len(fields) else ""
            lines.append(
                f'  std::printf("        \\"{f_name}\\": %zu{comma}\\n", '
                f"offsetof({s_name}, {f_name}));"
            )
        s_comma = "," if s_idx + 1 < len(struct_names) else ""
        lines.append(f'  std::printf("      }}}}{s_comma}\\n");')
    lines.extend(
        [
            '  std::printf("  }\\n");',
            '  std::printf("}\\n");',
            "  return 0;",
            "}",
        ]
    )

    cpp_src = tmp_path / "abi_dump.cpp"
    bin_path = tmp_path / "abi_dump"
    cpp_src.write_text("\n".join(lines) + "\n", encoding="utf-8")

    compile_res = subprocess.run(
        [
            clangxx,
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(V3_ABI_HEADER.parent),
            str(cpp_src),
            "-o",
            str(bin_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compile_res.returncode == 0, f"compile failed:\n{compile_res.stderr}"

    run_res = subprocess.run(
        [str(bin_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    cpp_manifest = json.loads(run_res.stdout)

    assert cpp_manifest["abi_version"] == ABI_VERSION
    assert cpp_manifest["native_api_version"] == NATIVE_API_VERSION
    assert cpp_manifest["bank_schema_version"] == CONTRACT_BANK_SCHEMA_VERSION
    assert cpp_manifest["max_path_rows"] == MAX_PATH_ROWS

    for s_name, py_info in py_manifest.items():
        cpp_info = cpp_manifest["structs"][s_name]
        assert cpp_info["sizeof"] == py_info["sizeof"] == py_info["expected_sizeof"]
        assert cpp_info["fields"] == py_info["fields"], f"Offset mismatch in {s_name}"


def test_c1_execution_profile_immutability_digest_and_roundtrip() -> None:
    p_lossless = ExecutionProfile(
        model_type="qwen4_moe",
        hidden_size=2560,
        num_layers=40,
        num_attention_layers=10,
        num_recurrent_layers=30,
        num_attention_heads=16,
        num_kv_heads=2,
        head_dim=256,
        vocab_size=248320,
        linear_key_heads=16,
        linear_value_heads=48,
        linear_key_dim=128,
        linear_value_dim=128,
        conv_kernel_dim=4,
        hc_count=4,
        hc_lowrank=64,
        num_experts=512,
        experts_per_tok=10,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=256,
        indexer_budget=2048,
        indexer_compress_ratio=16,
        mtp_layers=1,
        weight_codec=WeightCodec.AFFINE_Q4,
        activation_dtype=ActivationDtype.BFLOAT16,
        kv_layout=KvLayout.TOKEN_MAJOR,
        compute_mode=ComputeMode.LOSSLESS,
    )
    # Immutable dataclass: mode cannot be mutated at runtime.
    with pytest.raises(Exception):
        p_lossless.compute_mode = ComputeMode.SMODE_STANDARD  # type: ignore[misc]

    # Mode and KV layout changes MUST produce distinct SHA-256 profile digests.
    base_kwargs = {
        k: v for k, v in p_lossless.__dict__.items() if k != "profile_digest"
    }
    p_smode = ExecutionProfile(**{**base_kwargs, "compute_mode": ComputeMode.SMODE_STANDARD})
    p_dim_major = ExecutionProfile(**{**base_kwargs, "kv_layout": KvLayout.DIM_MAJOR_V})
    assert len(p_lossless.profile_digest) == 64
    assert p_lossless.profile_digest != p_smode.profile_digest
    assert p_lossless.profile_digest != p_dim_major.profile_digest

    # ABI round-trip preserves exact geometry, mode, layout, and digest.
    abi = p_lossless.to_abi()
    restored = ExecutionProfile.from_abi(abi, model_type=p_lossless.model_type)
    assert restored.model_type == p_lossless.model_type
    assert restored.compute_mode == ComputeMode.LOSSLESS
    assert restored.kv_layout == KvLayout.TOKEN_MAJOR
    assert restored.indexer_n_heads == 4
    assert restored.indexer_head_dim == 256
    assert restored.profile_digest == p_lossless.profile_digest


def test_c2_c3_c4_c5_c6_contract_roundtrips() -> None:
    # C2: RoundSlotInput with counter-based RNG and path-local tree metadata.
    c2 = RoundSlotInput(
        slot_id=3,
        generation=42,
        row_id=7,
        parent_id=2,
        depth=3,
        committed_base_offset=4096,
        width=16,
        kept_count=5,
        capacity=8192,
        offset=4101,
        rope_delta=12,
        batch_size=4,
        page_map_ptr=0x1000_2000,
        page_map_len=32,
        page_size_tokens=256,
        kv_token_stride=512,
        kv_head_stride=131072,
        grammar_mask_ptr=0x2000_4000,
        grammar_mask_stride=4096,
        grammar_vocab_words=7760,
        rng=RngCounter(seed=0xDEADBEEF, position=4101, draw=2),
        max_output_tokens=512,
        emitted_tokens=19,
        stop_token_count=2,
        stop_tokens_ptr=0x3000_1000,
        sampled=True,
        has_grammar=True,
        has_image_history=True,
        has_stop_strings=True,
        logprobs_enabled=True,
        steering_enabled=False,
        lookup_copy_active=True,
    )
    c2_rt = RoundSlotInput.from_abi(c2.to_abi())
    assert c2_rt == c2

    # C3: DispatchFlight with typed extents & alias ranges.
    ext0 = BufferExtent(
        buffer_handle=11,
        offset_bytes=0,
        length_bytes=65536,
        binding_index=0,
        access_kind=AccessKind.READ,
        dtype_code=ActivationDtype.BFLOAT16,
        alias_group=0,
    )
    ext1 = BufferExtent(
        buffer_handle=12,
        offset_bytes=4096,
        length_bytes=16384,
        binding_index=1,
        access_kind=AccessKind.ALIAS,
        dtype_code=ActivationDtype.BFLOAT16,
        alias_group=7,
    )
    assert BufferExtent.from_abi(ext0.to_abi()) == ext0
    assert BufferExtent.from_abi(ext1.to_abi()) == ext1

    c3 = DispatchFlight(
        flight_id=99,
        producer_epoch=8,
        consumer_epoch=9,
        extents=(ext0, ext1),
        grid_size=(32, 4, 1),
        threadgroup_size=(256, 1, 1),
        dynamic_tg_bytes=16384,
        indirect_args_ptr=0x4000_0000,
        indirect_args_offset=128,
        scratch_bytes=131072,
        chip_tier=ChipTier.M5_NAX,
        status=FlightStatus.COMPLETED,
        is_indirect=True,
        cb_count=2,
        error_code=0,
        kernel_id=17,
        ordered_shared_event=True,
        owns_mlx_refs=True,
        quarantined_on_error=False,
    )
    c3_rt = DispatchFlight.from_abi(c3.to_abi())
    assert c3_rt.flight_id == 99
    assert c3_rt.chip_tier == ChipTier.M5_NAX
    assert c3_rt.dynamic_tg_bytes == 16384
    assert c3_rt.scratch_bytes == 131072
    assert c3_rt.indirect_args_ptr == 0x4000_0000
    assert c3_rt.producer_epoch == 8
    assert c3_rt.status == FlightStatus.COMPLETED
    assert c3_rt.is_indirect is True
    assert c3_rt.ordered_shared_event is True

    # C4: DecisionCommit carries ordered tree path row indices (NOT bare scalar count!).
    c4 = DecisionCommit(
        slot_id=3,
        generation=42,
        path_row_indices=(0, 3, 7, 12),
        proposal_law=ProposalLaw(
            source=ProposalSource.MTP_TREE,
            proposal_support_size=16,
            target_support_size=248320,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            selected_before_draw=True,
            full_target_residual=True,
            point_mass_copy=False,
            fp64_confirmed=True,
        ),
        consumed_input_count=4,
        emitted_output_count=5,
        accepted_draft_count=4,
        bonus_token_id=151645,
        pending_input_token_id=-1,
        rng_draw_advance=4,
        rng_position_after=4105,
        stop_reason=StopReason.NONE,
        epochs=AtomicPublicationEpochs(
            kv=101,
            gdn=101,
            qsa_tail_mirror=101,
            mtp=101,
            undo_snapshot=100,
        ),
        committed_offset_after=4105,
        undo_required=False,
    )
    c4_rt = DecisionCommit.from_abi(c4.to_abi())
    assert c4_rt.path_row_indices == (0, 3, 7, 12)
    assert c4_rt.consumed_input_count == 4
    assert c4_rt.emitted_output_count == 5
    assert c4_rt.bonus_token_id == 151645
    assert c4_rt.epochs == c4.epochs
    assert c4_rt.proposal_law.source == ProposalSource.MTP_TREE
    assert c4_rt.proposal_law.fp64_confirmed is True
    assert c4_rt.committed_offset_after == 4105

    # C5: StorageAdmission round-trip.
    c5 = StorageAdmission(
        profile_digest="a" * 64,
        bank_schema_version=CONTRACT_BANK_SCHEMA_VERSION,
        storage_backend=StorageBackend.ORDINARY_PAGED,
        compute_mode=ComputeMode.LOSSLESS,
        kv_layout=KvLayout.DIM_MAJOR_V,
        admitted=True,
        granted_lanes=4,
        granted_context_tokens=32768,
        pre_reserved_pages=512,
        cow_tail_pages=1,
        page_size_tokens=256,
        total_ram_bytes=32 * GIB,
        usable_engine_bytes=28 * GIB,
        resident_weights_bytes=16 * GIB,
        committed_kv_bytes=2 * GIB,
        committed_aux_bytes=256 * MIB,
        transient_peak_bytes=512 * MIB,
        os_headroom_bytes=4 * GIB,
        bank_budget_bytes=4 * GIB,
        visibility_epoch=12,
        cow_tail_bytes=16 * MIB,
        coarse_draft_vocab_bytes=180 * MIB,
        gdn_undo_snapshot_bytes=64 * MIB,
    )
    c5_rt = StorageAdmission.from_abi(c5.to_abi())
    assert c5_rt == c5

    # C6: RuntimeReceipt round-trip + JSON serialization.
    c6 = RuntimeReceipt(
        engine_active=True,
        engine_version=ABI_VERSION,
        engine_api_version=NATIVE_API_VERSION,
        compute_mode=ComputeMode.LOSSLESS,
        chip_tier=ChipTier.M5_NAX,
        profile_digest="a" * 64,
        phase_operators=(
            PhaseOperatorRecord(
                phase="decode",
                backend="native_metal",
                codec="affine_q4",
                operator="v3_moe_panel",
            ),
        ),
        total_rounds=64,
        native_rounds=64,
        decline_counters={},
        admitted_bytes=24 * GIB,
        actual_peak_bytes=22 * GIB,
        prefix_matched_tokens=4096,
        prefix_restored_tokens=3072,
        prefix_recomputed_tokens=1024,
        compile_count=0,
        rerecord_count=0,
        pipelines_created_while_serving=0,
        custom_metal_dispatches=640,
        mlx_recorded_dispatches=0,
        python_crossings=64,
        energy_source=EnergySource.IOREPORT,
        energy_joules=12.4,
    )
    c6_rt = RuntimeReceipt.from_abi(c6.to_abi())
    assert c6_rt.engine_active is True
    assert c6_rt.compute_mode == ComputeMode.LOSSLESS
    assert c6_rt.pipelines_created_while_serving == 0
    assert c6_rt.total_rounds == 64
    assert c6_rt.native_rounds == 64
    assert c6_rt.energy_source == EnergySource.IOREPORT
    assert c6_rt.energy_joules == pytest.approx(12.4, rel=1e-4)
    json.dumps(c6.to_dict())


# ---------------------------------------------------------------------------
# 2. 17+ Term Round Coverage Ledger
# ---------------------------------------------------------------------------


def test_round_coverage_ledger_covers_all_17_plus_terms_cleanly() -> None:
    text = ROUND_COVERAGE_DOC.read_text(encoding="utf-8")

    # All 17 exact decline terms from v3k-integration:mtplx/generation.py:13899-13925
    legacy_17 = (
        "greedy_policy",
        "sampled_chain",
        "draft_shortlist",
        "depth_gate",
        "block_verify",
        "draft_program",
        "target_reads",
        "verify_strategy",
        "bank",
        "image",
        "depth",
        "mtp_position_mode",
        "qsa_mtp_precompute",
        "family_capture_commit",
        "lazy_bonus_verify",
        "omit_speculative_bonus",
        "draft_core",
    )
    # Plus the 7 additional real-workflow terms required by W1-D
    workflow_7 = (
        "grammar",
        "stop_strings",
        "tool_call_end",
        "repetition_stop",
        "logprobs",
        "steering",
        "lookup_copy_lane",
    )
    for term in (*legacy_17, *workflow_7):
        assert f"`{term}`" in text, f"Missing required term `{term}` in round_coverage.md"

    # Must use the three v3 dispositions
    for disp in ("ELIMINATED_BY_C2_C4", "HANDLED_NATIVELY", "NARROW_COUNTED_GUARD"):
        assert disp in text


# ---------------------------------------------------------------------------
# 3. Unified Physical Admission Budget & recommended_max_lanes Matrix
# ---------------------------------------------------------------------------


def _dense_4b_config() -> dict:
    return {
        "model_type": "qwen3_5",
        "num_hidden_layers": 32,
        "hidden_size": 2560,
        "vocab_size": 248320,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "layer_types": [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
            for i in range(32)
        ],
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    }


def _dense_9b_config() -> dict:
    return {
        "model_type": "qwen3_5",
        "num_hidden_layers": 36,
        "hidden_size": 4096,
        "vocab_size": 248320,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "layer_types": ["full_attention"] * 36,
    }


def _dense_27b_config() -> dict:
    return {
        "model_type": "qwen3_5",
        "num_hidden_layers": 64,
        "hidden_size": 5120,
        "vocab_size": 248320,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 256,
        "layer_types": [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
            for i in range(64)
        ],
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    }


def _moe_35b_config() -> dict:
    return {
        "model_type": "qwen3_5_moe",
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "vocab_size": 248320,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "layer_types": [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
            for i in range(40)
        ],
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "mtp_num_hidden_layers": 1,
    }


def _flash_next_config() -> dict:
    return {
        "model_type": "qwen4_exp",
        "num_hidden_layers": 40,
        "hidden_size": 2560,
        "vocab_size": 248320,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "indexer_n_heads": 4,
        "indexer_head_dim": 128,
        "layer_types": [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
            for i in range(40)
        ],
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    }


def _qwen4_dense_omitted_defaults_config() -> dict:
    """Simulates HF save_pretrained omitting default indexer_n_heads / indexer_head_dim / layer_types."""
    return {
        "model_type": "qwen4",
        "num_hidden_layers": 40,
        "hidden_size": 4096,
        "vocab_size": 248320,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 256,
    }


def _qwen4_moe_omitted_defaults_config() -> dict:
    """Simulates HF save_pretrained omitting default indexer_n_heads / indexer_head_dim / layer_types."""
    return {
        "model_type": "qwen4_moe",
        "num_hidden_layers": 40,
        "hidden_size": 2560,
        "vocab_size": 248320,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    }


def test_os_headroom_floor_on_8gb_and_16gb_macs() -> None:
    # 8 GB Mac: >= 2 GiB OS/driver floor -> admission ceiling <= 6 GiB (never 7.5 GiB).
    assert os_headroom_floor_bytes(8 * GIB) >= 2 * GIB
    assert admission_envelope_bytes(8 * GIB) <= 6 * GIB

    # 16 GB Mac: >= 4 GiB OS/driver floor -> admission ceiling <= 12 GiB (never 15 GiB).
    assert os_headroom_floor_bytes(16 * GIB) >= 4 * GIB
    assert admission_envelope_bytes(16 * GIB) <= 12 * GIB

    # 32 / 64 / 128 GB Macs keep sane headroom and scale up cleanly.
    for ram_gb in (32, 64, 128):
        total = ram_gb * GIB
        floor = os_headroom_floor_bytes(total)
        # 0: not the GPU memory limit the Mac that runs this test was raised to.
        env = admission_envelope_bytes(total, wired_limit_bytes=0)
        assert floor >= 4 * GIB
        assert env <= total - floor


def test_dense_models_have_zero_qsa_transient_penalty() -> None:
    dense_cfg = _dense_27b_config()
    qsa_cfg = _flash_next_config()

    # Dense 27B MUST have zero QSA aux bytes and zero QSA per-context transient growth!
    assert qsa_aux_bytes_per_token_from_config(dense_cfg) == 0
    t_dense_4k = family_transient_peak_bytes(
        dense_cfg, model_weights_bytes=16 * GIB, context_tokens=4096
    )
    t_dense_128k = family_transient_peak_bytes(
        dense_cfg, model_weights_bytes=16 * GIB, context_tokens=131072
    )
    assert t_dense_128k == t_dense_4k, "Dense model must NOT incur QSA per-context transient slope"

    # Flash-Next / QSA model DOES grow transient peak with context length.
    t_qsa_4k = family_transient_peak_bytes(
        qsa_cfg, model_weights_bytes=22 * GIB, context_tokens=4096
    )
    t_qsa_128k = family_transient_peak_bytes(
        qsa_cfg, model_weights_bytes=22 * GIB, context_tokens=131072
    )
    assert t_qsa_128k > t_qsa_4k


def test_qwen4_omitted_defaults_price_qsa_and_no_ghost_mtp_head() -> None:
    q4_dense = _qwen4_dense_omitted_defaults_config()
    q4_moe = _qwen4_moe_omitted_defaults_config()
    fn_cfg = _flash_next_config()

    # Even with indexer_n_heads/dim omitted by save_pretrained, QSA aux is priced:
    dense_aux = qsa_aux_bytes_per_token_from_config(q4_dense)
    moe_aux = qsa_aux_bytes_per_token_from_config(q4_moe)
    fn_aux = qsa_aux_bytes_per_token_from_config(fn_cfg)
    assert dense_aux > 0
    assert moe_aux > 0
    # Qwen4 (indexer_head_dim=256) prices 2x the QSA aux of Flash-Next (indexer_head_dim=128).
    assert dense_aux > fn_aux
    assert moe_aux > fn_aux

    # Qwen4 Dense's 16-head indexer prices a substantially larger prefill transient
    # than Qwen4 MoE's 4-head indexer.
    dense_trans = qsa_prefill_transient_bytes_per_token_from_config(q4_dense)
    moe_trans = qsa_prefill_transient_bytes_per_token_from_config(q4_moe)
    assert dense_trans > moe_trans > 0

    # Explicit MTP head adds 1 QSA MTP layer; omitting MTP does NOT add a phantom MTP layer.
    q4_dense_with_mtp = {**q4_dense, "mtp_num_hidden_layers": 1}
    assert qsa_aux_bytes_per_token_from_config(q4_dense_with_mtp) > dense_aux


def test_weights_and_coarse_vocab_charged_once_across_lanes() -> None:
    cfg = _moe_35b_config()
    coarse = coarse_draft_vocab_bytes_from_config(cfg, bits=3, group_size=64, enabled=True)
    assert 140 * MIB <= coarse <= 222 * MIB

    gdn_state = gdn_state_bytes_from_config(cfg)
    gdn_undo = gdn_undo_snapshot_bytes_from_config(cfg)
    assert gdn_state > 0
    assert gdn_undo == gdn_state

    profile = ModelMemoryProfile(
        model_weights_bytes=20 * GIB,
        config=cfg,
        kv_layout="dim_major_v",
        has_mtp=True,
        has_coarse_draft_vocab=True,
        coarse_draft_vocab_bits=3,
        has_gdn_undo_snapshot=True,
    )
    b1 = plan_unified_admission(
        total_ram_bytes=64 * GIB,
        model_profile=profile,
        context_len=16384,
        lanes=1,
        compute_mode="lossless",
    )
    b4 = plan_unified_admission(
        total_ram_bytes=64 * GIB,
        model_profile=profile,
        context_len=16384,
        lanes=4,
        compute_mode="lossless",
    )
    assert b1.admitted and b4.admitted
    # Immutable weights and coarse draft vocab are charged ONCE across lanes.
    assert b4.resident_weights_bytes == b1.resident_weights_bytes == 20 * GIB
    assert b4.coarse_draft_vocab_bytes == b1.coarse_draft_vocab_bytes == coarse
    # Per-lane state (KV + GDN + QSA + draft history + GDN undo + COW tail) scales linearly.
    assert b4.per_slot_bytes == b1.per_slot_bytes
    assert b4.committed_kv_bytes == 4 * b1.committed_kv_bytes
    assert b4.committed_gdn_bytes == 4 * b1.committed_gdn_bytes
    assert b4.gdn_undo_snapshot_bytes == 4 * gdn_undo
    assert b4.committed_mtp_history_bytes == 4 * b1.committed_mtp_history_bytes
    assert b4.committed_mtp_history_bytes > 0

    # C5 StorageAdmission contract conversion matches budget exactly.
    c5 = b4.to_storage_admission()
    assert isinstance(c5, StorageAdmission)
    assert c5.granted_lanes == 4
    assert c5.resident_weights_bytes == 20 * GIB
    assert c5.coarse_draft_vocab_bytes == coarse
    assert c5.gdn_undo_snapshot_bytes == 4 * gdn_undo
    assert c5.admitted is True
    # Must round-trip through C5 ABI cleanly!
    assert StorageAdmission.from_abi(c5.to_abi()) == c5


def test_compute_mode_kv_pricing_lossless_vs_smode() -> None:
    cfg = _dense_9b_config()
    raw_kv = dense_kv_bytes_per_token_from_config(cfg)
    assert raw_kv is not None and raw_kv > 0
    f_loss = kv_byte_factor_for_mode("lossless")
    f_std = kv_byte_factor_for_mode("smode_std")
    f_ext = kv_byte_factor_for_mode("smode_extreme")
    assert 0 < f_ext < f_std < f_loss == 1.0

    profile = ModelMemoryProfile(
        model_weights_bytes=6 * GIB,
        config=cfg,
    )
    b_loss = plan_unified_admission(
        total_ram_bytes=16 * GIB,
        model_profile=profile,
        context_len=16384,
        lanes=1,
        compute_mode="lossless",
    )
    b_std = plan_unified_admission(
        total_ram_bytes=16 * GIB,
        model_profile=profile,
        context_len=16384,
        lanes=1,
        compute_mode="smode_std",
    )
    b_ext = plan_unified_admission(
        total_ram_bytes=16 * GIB,
        model_profile=profile,
        context_len=16384,
        lanes=1,
        compute_mode="smode_extreme",
    )
    assert b_ext.committed_kv_bytes < b_std.committed_kv_bytes < b_loss.committed_kv_bytes
    lanes_loss = recommended_max_lanes(16, profile, 16384, compute_mode="lossless")
    lanes_ext = recommended_max_lanes(16, profile, 16384, compute_mode="smode_extreme")
    assert lanes_ext >= lanes_loss


@pytest.mark.parametrize(
    "ram_gb,profile_name,weight_gib,cfg_fn,ctx_len,expected_min,expected_max",
    [
        # 8 GB Mac: 4B fits >= 1 lane at 8K under strict 6 GiB ceiling
        (8, "dense-4b-q4", 3.0, _dense_4b_config, 8192, 1, 8),
        # 8 GB Mac: 9B does NOT fit
        (8, "dense-9b-q4", 6.2, _dense_9b_config, 8192, 0, 0),
        # 16 GB Mac: 9B at 16K fits conservatively (<= 12 GiB ceiling)
        (16, "dense-9b-q4", 6.0, _dense_9b_config, 16384, 1, 4),
        # 16 GB Mac: 27B does NOT fit
        (16, "dense-27b-q4", 16.5, _dense_27b_config, 8192, 0, 0),
        # 32 GB Mac: 27B at 32K fits >= 1 lane (dense zero QSA penalty!)
        (32, "dense-27b-q4", 16.5, _dense_27b_config, 32768, 1, 8),
        # 32 GB Mac: 35B MoE at 16K fits >= 1 lane
        (32, "moe-35b-q4", 20.0, _moe_35b_config, 16384, 1, 8),
        # 64 GB Mac: Flash-Next at 32K scales multi-lane
        (64, "flash-next-q4", 22.0, _flash_next_config, 32768, 2, MAX_CONCURRENT_LANES),
        # 64 GB Mac: Qwen4 Dense (omitted defaults) at 16K fits multi-lane
        (64, "qwen4-dense-q4", 18.0, _qwen4_dense_omitted_defaults_config, 16384, 2, MAX_CONCURRENT_LANES),
        # 128 GB Mac: Qwen4 MoE (omitted defaults) at 32K scales up cleanly
        (128, "qwen4-moe-q4", 44.0, _qwen4_moe_omitted_defaults_config, 32768, 4, MAX_CONCURRENT_LANES),
    ],
)
def test_recommended_max_lanes_full_hardware_and_model_matrix(
    ram_gb: int,
    profile_name: str,
    weight_gib: float,
    cfg_fn,
    ctx_len: int,
    expected_min: int,
    expected_max: int,
) -> None:
    profile = ModelMemoryProfile(
        model_weights_bytes=int(weight_gib * GIB),
        config=cfg_fn(),
        has_coarse_draft_vocab="moe" in profile_name,
    )
    lanes = recommended_max_lanes(ram_gb, profile, ctx_len)
    assert expected_min <= lanes <= expected_max

    if lanes > 0:
        admitted = plan_unified_admission(
            total_ram_bytes=ram_gb * GIB,
            model_profile=profile,
            context_len=ctx_len,
            lanes=lanes,
        )
        assert admitted.admitted is True
        if lanes < MAX_CONCURRENT_LANES:
            overflow = plan_unified_admission(
                total_ram_bytes=ram_gb * GIB,
                model_profile=profile,
                context_len=ctx_len,
                lanes=lanes + 1,
            )
            assert overflow.admitted is False
    else:
        admitted_one = plan_unified_admission(
            total_ram_bytes=ram_gb * GIB,
            model_profile=profile,
            context_len=ctx_len,
            lanes=1,
        )
        assert admitted_one.admitted is False


def test_plan_memory_backward_compat_and_enforce_os_floor() -> None:
    cfg = _dense_9b_config()
    kv_bpt = dense_kv_bytes_per_token_from_config(cfg)
    assert kv_bpt is not None
    p_floor = plan_memory(
        model_weights_bytes=5 * GIB,
        kv_bytes_per_token=kv_bpt,
        model_max_context=131072,
        total_ram_bytes=16 * GIB,
        enforce_os_headroom_floor=True,
        compute_mode="lossless",
    )
    assert p_floor.usable_bytes <= 12 * GIB
    assert p_floor.os_headroom_bytes >= 4 * GIB
    assert p_floor.compute_mode == "lossless"


# ---------------------------------------------------------------------------
# 4. Session Bank Schema Version, Profile Digest & Image-Anchor Preservation
# ---------------------------------------------------------------------------


class _DummyTrimmableKV:
    def __init__(self, offset: int) -> None:
        self.offset = int(offset)
        self.keys = ("k", self.offset)
        self.values = ("v", self.offset)

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        self.offset = max(0, self.offset - int(n))
        return int(n)


class _DummyRuntime:
    model_path = Path("models/v3-test-model")
    mtp_enabled = False

    def make_cache(self):
        return [_DummyTrimmableKV(0)]


def test_session_bank_schema_version_mismatch_triggers_counted_reread() -> None:
    runtime = _DummyRuntime()
    digest_lossless = compute_execution_profile_digest(
        model_path="models/v3-test-model",
        kv_layout="dim_major_v",
        compute_mode="lossless",
    )
    bank = SessionBank(
        max_entries=8,
        max_bytes=16 * MIB,
        per_session_max_bytes=8 * MIB,
        bank_schema_version=BANK_SCHEMA_VERSION,
        execution_profile_digest=digest_lossless,
        kv_layout="dim_major_v",
        compute_mode="lossless",
        strict_schema_version=True,
    )
    tokens = list(range(100, 164))
    entry = bank.put(
        runtime=runtime,
        token_ids=tokens,
        cache=[_DummyTrimmableKV(len(tokens))],
        logits=None,
        hidden=None,
        session_id="sess-schema",
        nbytes_override=1024,
    )
    assert entry is not None
    assert entry.bank_schema_version == BANK_SCHEMA_VERSION
    assert entry.execution_profile_digest == digest_lossless

    # Simulate a legacy v2.13 snapshot lingering in the bank.
    entry.bank_schema_version = LEGACY_BANK_SCHEMA_VERSION

    restored = bank.restore(
        runtime=runtime,
        token_ids=tokens + [999],
        session_id="sess-schema",
    )
    assert restored is None
    assert bank.schema_mismatch_rereads == 1
    assert bank.last_miss_reason == CacheMissReason.SCHEMA_VERSION_MISMATCH.value
    snap = bank.to_dict()
    assert snap["bank_schema_version"] == BANK_SCHEMA_VERSION
    assert snap["schema_mismatch_rereads"] == 1


def test_session_bank_profile_digest_and_compute_mode_isolation_ram_and_ssd(
    tmp_path: Path,
) -> None:
    import time
    import mlx.core as mx
    from mtplx.cache_bank.cold_tier import SessionBankColdTier

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        runtime = _DummyRuntime()
        digest_lossless = compute_execution_profile_digest(
            model_path="models/v3-test-model",
            kv_layout="dim_major_v",
            compute_mode="lossless",
        )
        digest_smode = compute_execution_profile_digest(
            model_path="models/v3-test-model",
            kv_layout="dim_major_v",
            compute_mode="smode_std",
        )
        digest_token_major = compute_execution_profile_digest(
            model_path="models/v3-test-model",
            kv_layout="token_major",
            compute_mode="lossless",
        )
        assert digest_lossless != digest_smode
        assert digest_lossless != digest_token_major

        # 1) RAM isolation: Lossless snapshot MUST NOT restore into S-Mode or token_major.
        bank = SessionBank(
            max_entries=8,
            max_bytes=16 * MIB,
            per_session_max_bytes=8 * MIB,
            bank_schema_version=BANK_SCHEMA_VERSION,
            execution_profile_digest=digest_lossless,
            kv_layout="dim_major_v",
            compute_mode="lossless",
        )
        tokens = list(range(10, 90))
        entry = bank.put(
            runtime=runtime,
            token_ids=tokens,
            cache=[_DummyTrimmableKV(len(tokens))],
            logits=None,
            hidden=None,
            session_id="sess-mode",
            nbytes_override=1024,
        )
        assert entry is not None

        # Matching mode restores cleanly.
        hit = bank.restore(
            runtime=runtime,
            token_ids=tokens + [777],
            session_id="sess-mode",
            execution_profile_digest=digest_lossless,
            kv_layout="dim_major_v",
            compute_mode="lossless",
        )
        assert hit is not None

        # Switching to S-Mode triggers counted profile_digest_mismatch clean re-read.
        miss_smode = bank.restore(
            runtime=runtime,
            token_ids=tokens + [777],
            session_id="sess-mode",
            execution_profile_digest=digest_smode,
            kv_layout="dim_major_v",
            compute_mode="smode_std",
        )
        assert miss_smode is None
        assert bank.profile_digest_mismatch_rereads >= 1
        assert bank.last_miss_reason == CacheMissReason.PROFILE_DIGEST_MISMATCH.value

        # Switching KV layout triggers counted profile_digest_mismatch clean re-read too.
        prev_mismatches = bank.profile_digest_mismatch_rereads
        miss_layout = bank.restore(
            runtime=runtime,
            token_ids=tokens + [777],
            session_id="sess-mode",
            execution_profile_digest=digest_token_major,
            kv_layout="token_major",
            compute_mode="lossless",
        )
        assert miss_layout is None
        assert bank.profile_digest_mismatch_rereads == prev_mismatches + 1

        # 2) SSD ColdTier isolation: v3 lossless entry in SQLite is isolated from v3 S-Mode.
        cold_dir = tmp_path / "cold_tier"
        cold = SessionBankColdTier(
            base_dir=cold_dir,
            mode="on",
            max_bytes=32 * MIB,
            min_prefix_tokens=1,
            block_size=64,
        )
        try:
            from mlx_lm.models.cache import KVCache

            kv = KVCache()
            k_arr = mx.ones((1, 2, len(tokens), 8), dtype=mx.float16)
            v_arr = mx.ones((1, 2, len(tokens), 8), dtype=mx.float16)
            kv.update_and_fetch(k_arr, v_arr)
            mx.eval(kv.keys, kv.values)

            bank_ssd_lossless = SessionBank(
                max_entries=4,
                max_bytes=16 * MIB,
                per_session_max_bytes=8 * MIB,
                cold_tier=cold,
                bank_schema_version=BANK_SCHEMA_VERSION,
                execution_profile_digest=digest_lossless,
                kv_layout="dim_major_v",
                compute_mode="lossless",
            )
            rt_kv = SimpleNamespace(
                model_path=Path("models/v3-test-model"),
                mtp_enabled=False,
                make_cache=lambda: [KVCache()],
            )
            e_ssd = bank_ssd_lossless.put(
                runtime=rt_kv,
                token_ids=tokens,
                cache=[kv],
                logits=mx.zeros((1, 8), dtype=mx.float16),
                hidden=mx.zeros((1, 1, 8), dtype=mx.float16),
                session_id="sess-ssd",
            )
            assert e_ssd is not None
            assert cold.put_entry(e_ssd)
            deadline = time.monotonic() + 5.0
            while cold.stats()["writes_completed"] < 1:
                assert time.monotonic() < deadline, "cold tier write timed out"
                time.sleep(0.02)
            bank_ssd_lossless.clear()

            # Same digest restores from SSD.
            restored_same = bank_ssd_lossless.restore(
                runtime=rt_kv,
                token_ids=tokens + [999],
                session_id="sess-ssd",
            )
            assert restored_same is not None

            # Different compute mode (S-Mode) bank sharing the same ColdTier MUST NOT hit!
            bank_ssd_smode = SessionBank(
                max_entries=4,
                max_bytes=16 * MIB,
                per_session_max_bytes=8 * MIB,
                cold_tier=cold,
                bank_schema_version=BANK_SCHEMA_VERSION,
                execution_profile_digest=digest_smode,
                kv_layout="dim_major_v",
                compute_mode="smode_std",
            )
            restored_other = bank_ssd_smode.restore(
                runtime=rt_kv,
                token_ids=tokens + [999],
                session_id="sess-ssd",
            )
            assert restored_other is None
        finally:
            cold.close()
    finally:
        mx.set_default_device(prev_dev)


def test_image_turn_anchor_preservation_pre_and_post_image_under_tight_budget() -> None:
    """Verify W8 814bff64d pre-image protection AND our P2-2 fix preserving
    post-image anchors when an image ends within tail_backoff (64 tokens) of
    prompt_end under a tight checkpoint budget."""
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache
    from mtplx.cache_state import snapshot_untrimmable_cache
    from mtplx.checkpoint_anchors import record_nbytes
    from mtplx.models.inkling.cache import WindowCache
    from mtplx.vision.splice import _BANK_KEY_FLAG, image_key_runs

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # Layout: 44 system tokens + image [44, 124) + 20 short-caption tokens = 144 tokens.
        # Notice prompt_end - 64 == 80 < 124 (falls strictly inside the image span!).
        text_before = [10 + (i % 7) for i in range(44)]
        image = [_BANK_KEY_FLAG | (0xAA00 + i) for i in range(80)]  # [44, 124)
        text_after = [20 + (i % 7) for i in range(20)]  # [124, 144)
        keyed_tokens = text_before + image + text_after
        assert image_key_runs(keyed_tokens) == [(44, 124)]

        window = WindowCache(max_size=8)
        window.update_and_fetch(
            mx.ones((1, 1, 8, 4), dtype=mx.float16),
            mx.ones((1, 1, 8, 4), dtype=mx.float16),
        )
        kv = KVCache()
        kv.update_and_fetch(
            mx.ones((1, 1, len(keyed_tokens), 4), dtype=mx.float16),
            mx.ones((1, 1, len(keyed_tokens), 4), dtype=mx.float16),
        )
        tails = ArraysCache(1)
        tails[0] = mx.ones((1, 3, 4), dtype=mx.float16)
        cache = [window, tails, kv]
        mx.eval(window.keys, window.values, kv.keys, kv.values, tails[0])

        # Candidate checkpoints include early (8, 16, 24, 32), pre-image (40),
        # stray interior image (64, 96 — MUST be filtered), and post-image (128, 136, 144).
        positions = [8, 16, 24, 32, 40, 64, 96, 128, 136, 144]
        boundaries = [(pos, snapshot_untrimmable_cache(cache), None) for pos in positions]
        one_cp_bytes = int(record_nbytes(boundaries[0]))
        assert one_cp_bytes > 0

        # Tight budget fits ONLY 3 checkpoints out of 10.
        tight_budget = one_cp_bytes * 3
        rt = SimpleNamespace(
            model_path="models/v3-hybrid-vision",
            mtp_enabled=False,
            make_cache=lambda: [WindowCache(max_size=8), ArraysCache(1), KVCache()],
            make_mtp_cache=lambda: [],
        )
        bank = SessionBank(
            max_bytes=1 << 30,
            per_session_max_bytes=1 << 30,
            checkpoint_budget_bytes=tight_budget,
        )
        entry = bank.put(
            runtime=rt,
            token_ids=keyed_tokens,
            cache=cache,
            logits=mx.zeros((1, 8), dtype=mx.float16),
            hidden=mx.zeros((1, 1, 4), dtype=mx.float16),
            session_id="sess-vision-tight",
            gdn_boundaries=boundaries,
            snapshot_epoch=len(keyed_tokens),
        )
        assert entry is not None
        retained_offsets = [int(rec[0]) for rec in entry.gdn_boundaries]
        assert len(retained_offsets) <= 3

        # 1) Interior image boundaries (64, 96) MUST be filtered out.
        assert 64 not in retained_offsets
        assert 96 not in retained_offsets
        # 2) Pre-image anchor (40) MUST survive (W8 814bff64d).
        assert 40 in retained_offsets
        # 3) Post-image anchor (>= 124) MUST ALSO survive under tight budget (P2-2 fix!).
        assert any(off >= 124 for off in retained_offsets), (
            f"Expected post-image anchor >= 124 in {retained_offsets}"
        )
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 5. Persistent Versioned Verdict Table, Deferred Parity & Pipeline Guard
# ---------------------------------------------------------------------------


def _base_verdict_key(**overrides) -> VerdictKey:
    fields = dict(
        gpu_family="applegpu_g17s",
        os_build="27.0.1/26A434",
        mlx_version="0.32.2",
        kernel_source_hash="a" * 64,
        native_api_version=NATIVE_API_VERSION,
        kernel_id="gqa_packed_sdpa",
        profile_sig="v=2;dtype=bfloat16;bits=4;gs=64;layout=affine;tol=0.02",
    )
    fields.update(overrides)
    return VerdictKey(**fields)


@pytest.mark.parametrize(
    "field_name,new_val",
    [
        ("gpu_family", "applegpu_g16s"),
        ("os_build", "27.0.2/26A500"),
        ("mlx_version", "0.33.0"),
        ("kernel_source_hash", "b" * 64),
        ("native_api_version", NATIVE_API_VERSION + 1),
        ("kernel_id", "v3_moe_panel"),
        ("profile_sig", "v=2;dtype=float16;bits=4;gs=64;layout=affine;tol=0.02"),
    ],
)
def test_verdict_table_invalidates_on_every_key_coordinate(
    tmp_path: Path, field_name: str, new_val
) -> None:
    table = KernelVerdictTable(tmp_path / "kernel_verdicts.json")
    k1 = _base_verdict_key()
    assert len(k1.env_tuple()) == 5
    assert (
        table.store_pass(
            k1,
            chosen_variant="gqa_packed_tail_simd",
            dmax=0.001,
            tolerance=0.02,
            exactness_class=EXACTNESS_CLASS_B,
        )
        is True
    )
    hit = table.lookup(k1, max_dmax=0.02)
    assert hit is not None
    assert hit.chosen_variant == "gqa_packed_tail_simd"
    assert hit.timing_race_eliminated is True
    assert table.timing_races_run == 0

    k2 = _base_verdict_key(**{field_name: new_val})
    assert table.lookup(k2, max_dmax=0.02) is None


def test_verdict_table_rejects_failures_and_handles_corruption_and_readonly(
    tmp_path: Path,
) -> None:
    vfile = tmp_path / "kernel_verdicts.json"
    table = KernelVerdictTable(vfile)
    k = _base_verdict_key()

    # Refuses non-ok status, dmax > tol, NaN, inf, negative, empty variant.
    assert table.store_pass(k, chosen_variant="v1", dmax=0.0, status="fallback") is False
    assert table.store_pass(k, chosen_variant="v1", dmax=0.5, tolerance=0.02) is False
    assert table.store_pass(k, chosen_variant="v1", dmax=float("nan"), tolerance=0.02) is False
    assert table.store_pass(k, chosen_variant="v1", dmax=float("inf"), tolerance=0.02) is False
    assert table.store_pass(k, chosen_variant="v1", dmax=-0.01, tolerance=0.02) is False
    assert table.store_pass(k, chosen_variant="   ", dmax=0.0, tolerance=0.02) is False
    assert not vfile.exists()

    # Corrupt JSON / wrong schema degrades cleanly.
    for bad in ("{corrupt", "", json.dumps({"schema_version": 999, "entries": {}})):
        vfile.write_text(bad, encoding="utf-8")
        assert table.lookup(k, max_dmax=0.02) is None

    # Read-only directory degrades cleanly without raising.
    ro_dir = tmp_path / "ro"
    ro_dir.mkdir()
    ro_table = KernelVerdictTable(ro_dir / "kernel_verdicts.json")
    ro_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        if os.access(ro_dir, os.W_OK):
            pytest.skip("write allowed despite 0500 mode")
        assert ro_table.store_pass(k, chosen_variant="v1", dmax=0.0, tolerance=0.02) is False
    finally:
        ro_dir.chmod(stat.S_IRWXU)


def test_verdict_table_prequalified_chip_tiers_and_zero_timing_races(
    tmp_path: Path,
) -> None:
    table = KernelVerdictTable(tmp_path / "kernel_verdicts.json")

    assert chip_tier_from_gpu_family("applegpu_g13g") == ChipTier.M1_M2
    assert chip_tier_from_gpu_family("applegpu_g14s") == ChipTier.M1_M2
    assert chip_tier_from_gpu_family("applegpu_g15g") == ChipTier.M3_M4
    assert chip_tier_from_gpu_family("applegpu_g16s") == ChipTier.M3_M4
    assert chip_tier_from_gpu_family("applegpu_g17s") == ChipTier.M5_NAX
    assert chip_tier_from_gpu_family("applegpu_g17s", force_non_nax=True) == ChipTier.M3_M4

    for gpu_fam, expected_substr in (
        ("applegpu_g13g", "fp16"),
        ("applegpu_g16s", "m3_m4"),
        ("applegpu_g17s", "nax_g17"),
    ):
        k = _base_verdict_key(gpu_family=gpu_fam, kernel_id="v3_moe_panel")
        verdict, needs_deferred = table.resolve_for_load(k, max_dmax=0.05)
        assert verdict.status == "ok"
        assert verdict.source == "prequalified"
        assert verdict.timing_race_eliminated is True
        assert expected_substr in verdict.chosen_variant
        assert needs_deferred is True
    assert table.timing_races_run == 0
    assert detect_os_build() != ""
    assert detect_native_api_version() == NATIVE_API_VERSION


def test_deferred_parity_verifier_off_load_path_and_kernel_selfcheck_integration(
    tmp_path: Path, monkeypatch
) -> None:
    import mlx.core as mx
    from mtplx import kernel_selfcheck

    # 1) Direct DeferredParityVerifier unit test (non-blocking submit -> pass & fail).
    vfile = tmp_path / "verdicts.json"
    table = KernelVerdictTable(vfile)
    verifier = DeferredParityVerifier(table)
    gate = threading.Event()
    passed_events: list[str] = []
    failed_events: list[str] = []

    k_ok = _base_verdict_key(kernel_id="v3_dense_sdpa_dim_major")
    k_bad = _base_verdict_key(kernel_id="v3_qsa_indexer")

    try:
        def slow_ok_probe() -> float:
            gate.wait(timeout=2.0)
            return 0.0

        def slow_bad_probe() -> float:
            gate.wait(timeout=2.0)
            return 1.25

        assert verifier.submit(
            k_ok,
            slow_ok_probe,
            tolerance=0.0,
            chosen_variant="sdpa_dim_major_nax_g17",
            exactness_class=EXACTNESS_CLASS_A,
            on_pass=lambda key, _d: passed_events.append(key.kernel_id),
        )
        assert verifier.submit(
            k_bad,
            slow_bad_probe,
            tolerance=0.02,
            chosen_variant="qsa_indexer_nax_g17",
            on_fail=lambda key, _d, _e: failed_events.append(key.kernel_id),
        )
        # Load path returned immediately before gate opened!
        assert verifier.pending_count() >= 1
        gate.set()
        assert verifier.wait_all(timeout_s=3.0) is True
        assert passed_events == ["v3_dense_sdpa_dim_major"]
        assert failed_events == ["v3_qsa_indexer"]

        # Passing verdict persisted; failing verdict NEVER persisted.
        v_hit, needs_def = table.resolve_for_load(k_ok, max_dmax=0.0)
        assert needs_def is False
        assert v_hit.source == "verdict_table"
        assert table.lookup(k_bad, max_dmax=0.02) is None
    finally:
        verifier.shutdown(wait=True)

    # 2) End-to-end CPU integration through kernel_selfcheck.run_kernel_selfcheck
    #    with a monkeypatched probe (zero Metal GPU calls).
    vtable_path = tmp_path / "selfcheck_verdicts.json"
    legacy_cache_path = tmp_path / "selfcheck_legacy.json"
    vtable = KernelVerdictTable(vtable_path)
    for key in (
        "MTPLX_NAX_VERIFY",
        "MTPLX_QWEN_ROW_OWNED_ROUTER",
        "MTPLX_QWEN_COMBINE_TAIL",
        "MTPLX_NAX_FLASH_ROUTE",
        "MTPLX_NAX_TILE_ROUTE",
        "MTPLX_FUSE_POST_NORM_RESIDUAL",
        "MTPLX_FUSE_GDN_NORM_GATE",
        "MTPLX_FUSE_GDN_POST_CONV",
        "MTPLX_GQA_PACKED_SDPA_BLOCKS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setenv(CACHE_PATH_ENV_VAR, str(legacy_cache_path))
    monkeypatch.setenv(VERDICT_TABLE_PATH_ENV_VAR, str(vtable_path))
    monkeypatch.delenv(CACHE_ENV_VAR, raising=False)
    monkeypatch.delenv(VERDICT_TABLE_ENV_VAR, raising=False)

    probe_calls = {"n": 0}
    probe_gate = threading.Event()

    def cpu_fake_gqa_probe(_mx, _dtype, kernel=None, *, d=128, q_len=4) -> float:
        probe_gate.wait(timeout=2.0)
        probe_calls["n"] += 1
        return 0.001

    monkeypatch.setattr(kernel_selfcheck, "_check_gqa_packed", cpu_fake_gqa_probe)
    reset_serving_pipeline_counters()
    kernel_selfcheck._reset_for_tests()
    try:
        # Cold deferred run returns immediately without waiting for probe_gate!
        r1 = kernel_selfcheck.run_kernel_selfcheck(
            mx.bfloat16, 4, 64, deferred=True, verdict_table=vtable
        )
        assert r1["lanes"]["gqa_packed_sdpa"] == "ok"
        assert r1["timing_races_run"] == 0
        assert r1["pipelines_created_while_serving"] == 0
        assert "gqa_packed_sdpa" in r1["deferred_lanes"]
        assert probe_calls["n"] == 0  # probe has NOT blocked the load path!

        health_during = kernel_selfcheck.report_for_health()
        assert health_during["timing_races_run"] == 0
        assert health_during["pipelines_created_while_serving"] == 0
        json.dumps(health_during)

        # Release background parity check and wait.
        probe_gate.set()
        assert kernel_selfcheck.drain_deferred_selfchecks(timeout_s=3.0) is True
        assert probe_calls["n"] == 1
        assert vtable.entry_count() >= 1

        # Warm boot hits verdict table in O(1); probe is NOT re-executed.
        kernel_selfcheck._reset_for_tests()
        r2 = kernel_selfcheck.run_kernel_selfcheck(
            mx.bfloat16, 4, 64, deferred=True, verdict_table=vtable
        )
        assert r2["lanes"]["gqa_packed_sdpa"] == "ok"
        assert "gqa_packed_sdpa" in r2["verdict_table_hits"]
        assert r2["deferred_lanes"] == []
        assert probe_calls["n"] == 1
    finally:
        probe_gate.set()
        kernel_selfcheck._reset_for_tests()
        reset_serving_pipeline_counters()


def test_serving_pipeline_guard_zero_pipelines_while_serving_and_reload_retirement() -> None:
    guard = ServingPipelineGuard(max_pipeline_budget=128)

    # Load/warm phase for Model A: pipeline creation is allowed and pinned.
    guard.record_pipeline_created("v3_moe_panel_bf16", model_id="model_A", count=40)
    assert guard.pipelines_created_while_serving() == 0
    assert guard.active_pinned_pipelines() == 40
    assert guard.within_pipeline_budget() is True

    # Steady-state serving: zero new pipelines allowed!
    with guard.serving_phase():
        guard.assert_zero_pipelines_created_while_serving()

    # A -> B -> A reload: retiring A frees pins before loading B, keeping total bounded.
    assert guard.retire_model_pipelines("model_A") == 40
    assert guard.active_pinned_pipelines() == 0
    guard.register_model_pipelines("model_B", 64)
    assert guard.active_pinned_pipelines() == 64
    assert guard.retire_model_pipelines("model_B") == 64
    guard.register_model_pipelines("model_A", 40)
    assert guard.active_pinned_pipelines() == 40
    assert guard.within_pipeline_budget() is True

    # Creating a pipeline while serving MUST trip the invariant loudly.
    with guard.serving_phase():
        guard.record_pipeline_created("unexpected_late_pso", model_id="model_A")
        assert guard.pipelines_created_while_serving() == 1
        with pytest.raises(RuntimeError, match="pipelines_created_while_serving=1"):
            guard.assert_zero_pipelines_created_while_serving()

    snap = guard.snapshot()
    assert snap["pipelines_created_while_serving"] == 1
    assert snap["retired_models_count"] == 2
    json.dumps(snap)

    # Global module-level helpers work identically.
    reset_serving_pipeline_counters()
    try:
        record_pipeline_created("warm_pso", model_id="global_A")
        begin_serving()
        assert pipelines_created_while_serving() == 0
        assert_zero_pipelines_created_while_serving()
        end_serving()
        with serving_phase():
            assert_zero_pipelines_created_while_serving()
        assert serving_pipeline_snapshot()["pipelines_created_while_serving"] == 0
    finally:
        reset_serving_pipeline_counters()


def test_selfcheck_fingerprint_to_verdict_key_bridge() -> None:
    fp = SelfCheckFingerprint(
        mtplx_version="3.0.0",
        mlx_version="0.32.2",
        macos_version="27.0.1/26.0.0",
        gpu_arch_or_chip="applegpu_g17s",
        kernel_source_sha256="c" * 64,
        check_id="gqa_packed_sdpa",
        dtype_sig="v=2;dtype=bfloat16",
    )
    vk = fingerprint_to_verdict_key(fp, os_build="27.0.1/26A434", native_api_version=2)
    assert vk.gpu_family == "applegpu_g17s"
    assert vk.os_build == "27.0.1/26A434"
    assert vk.mlx_version == "0.32.2"
    assert vk.kernel_source_hash == "c" * 64
    assert vk.native_api_version == 2
    assert vk.kernel_id == "gqa_packed_sdpa"
    assert vk.profile_sig == "v=2;dtype=bfloat16"


def test_deferred_parity_failure_disables_lane_and_never_persists(
    tmp_path: Path, monkeypatch
) -> None:
    import mlx.core as mx
    from mtplx import kernel_selfcheck

    vtable = KernelVerdictTable(tmp_path / "fail_verdicts.json")
    for key in (
        "MTPLX_NAX_VERIFY",
        "MTPLX_QWEN_ROW_OWNED_ROUTER",
        "MTPLX_QWEN_COMBINE_TAIL",
        "MTPLX_NAX_FLASH_ROUTE",
        "MTPLX_NAX_TILE_ROUTE",
        "MTPLX_FUSE_POST_NORM_RESIDUAL",
        "MTPLX_FUSE_GDN_NORM_GATE",
        "MTPLX_FUSE_GDN_POST_CONV",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "1")
    monkeypatch.setenv(CACHE_PATH_ENV_VAR, str(tmp_path / "fail_legacy.json"))
    monkeypatch.setenv(VERDICT_TABLE_PATH_ENV_VAR, str(tmp_path / "fail_verdicts.json"))

    def failing_probe(_mx, _dtype, kernel=None, *, d=128, q_len=4) -> float:
        return 9.5  # exceeds _SDPA_TOLERANCE

    monkeypatch.setattr(kernel_selfcheck, "_check_gqa_packed", failing_probe)
    kernel_selfcheck._reset_for_tests()
    try:
        r = kernel_selfcheck.run_kernel_selfcheck(
            mx.bfloat16, 4, 64, deferred=True, verdict_table=vtable
        )
        assert "gqa_packed_sdpa" in r["deferred_lanes"]
        assert kernel_selfcheck.drain_deferred_selfchecks(timeout_s=3.0) is True
        assert kernel_selfcheck.lane_disabled("gqa_packed_sdpa") is True
        health = kernel_selfcheck.report_for_health()
        assert health["gqa_packed_sdpa"] == "fallback"
        assert health["deferred_pending"] == 0
        assert vtable.entry_count() == 0
    finally:
        kernel_selfcheck._reset_for_tests()


def test_legacy_v213_ssd_entry_rejected_by_v3_session_bank(tmp_path: Path) -> None:
    """A legacy v2.13 SSD entry (no bsv=3 header in policy_fingerprint) MUST NOT
    restore into a v3 SessionBank, triggering a clean re-read instead of layout corruption."""
    import time
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache
    from mtplx.cache_bank.cold_tier import SessionBankColdTier

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        tokens = list(range(200, 280))
        cold = SessionBankColdTier(
            base_dir=tmp_path / "legacy_ssd",
            mode="on",
            max_bytes=32 * MIB,
            min_prefix_tokens=1,
            block_size=64,
        )
        try:
            kv = KVCache()
            kv.update_and_fetch(
                mx.ones((1, 2, len(tokens), 8), dtype=mx.float16),
                mx.ones((1, 2, len(tokens), 8), dtype=mx.float16),
            )
            mx.eval(kv.keys, kv.values)
            rt_kv = SimpleNamespace(
                model_path=Path("models/v3-legacy-ssd-test"),
                mtp_enabled=False,
                make_cache=lambda: [KVCache()],
            )

            # Store a legacy v2.13 entry (no v3 schema/digest header).
            legacy_bank = SessionBank(
                max_entries=4,
                max_bytes=16 * MIB,
                per_session_max_bytes=8 * MIB,
                cold_tier=cold,
                bank_schema_version=LEGACY_BANK_SCHEMA_VERSION,
                strict_schema_version=False,
            )
            e_legacy = legacy_bank.put(
                runtime=rt_kv,
                token_ids=tokens,
                cache=[kv],
                logits=mx.zeros((1, 8), dtype=mx.float16),
                hidden=mx.zeros((1, 1, 8), dtype=mx.float16),
                session_id="sess-legacy-ssd",
            )
            assert e_legacy is not None
            assert cold.put_entry(e_legacy)
            deadline = time.monotonic() + 5.0
            while cold.stats()["writes_completed"] < 1:
                assert time.monotonic() < deadline
                time.sleep(0.02)

            # Now open a v3 SessionBank on the exact same SSD directory and tokens.
            v3_digest = compute_execution_profile_digest(
                model_path="models/v3-legacy-ssd-test",
                kv_layout="dim_major_v",
                compute_mode="lossless",
            )
            v3_bank = SessionBank(
                max_entries=4,
                max_bytes=16 * MIB,
                per_session_max_bytes=8 * MIB,
                cold_tier=cold,
                bank_schema_version=BANK_SCHEMA_VERSION,
                execution_profile_digest=v3_digest,
                kv_layout="dim_major_v",
                compute_mode="lossless",
                strict_schema_version=True,
            )
            assert (
                v3_bank.restore(
                    runtime=rt_kv,
                    token_ids=tokens + [999],
                    session_id="sess-legacy-ssd",
                )
                is None
            )
        finally:
            cold.close()
    finally:
        mx.set_default_device(prev_dev)


def test_c1_execution_profile_flows_into_unified_admission_and_c5() -> None:
    profile = ExecutionProfile(
        model_type="qwen4",
        hidden_size=4096,
        num_layers=40,
        num_attention_layers=10,
        num_recurrent_layers=30,
        num_attention_heads=32,
        num_kv_heads=4,
        head_dim=256,
        vocab_size=248320,
        linear_key_heads=16,
        linear_value_heads=48,
        linear_key_dim=128,
        linear_value_dim=128,
        conv_kernel_dim=4,
        indexer_n_heads=16,
        indexer_kv_heads=1,
        indexer_head_dim=256,
        indexer_compress_ratio=4,
        compute_mode=ComputeMode.LOSSLESS,
        kv_layout=KvLayout.TOKEN_MAJOR,
    )
    lanes = recommended_max_lanes(
        64, profile, 16384, model_weights_bytes=18 * GIB
    )
    assert lanes >= 1
    budget = plan_unified_admission(
        total_ram_bytes=64 * GIB,
        model_profile=profile,
        context_len=16384,
        lanes=lanes,
        model_weights_bytes=18 * GIB,
    )
    assert budget.admitted is True
    assert budget.profile_digest == profile.profile_digest
    c5 = budget.to_storage_admission()
    assert c5.profile_digest == profile.profile_digest
    assert c5.compute_mode == ComputeMode.LOSSLESS
    assert c5.kv_layout == KvLayout.TOKEN_MAJOR
    assert StorageAdmission.from_abi(c5.to_abi()) == c5
