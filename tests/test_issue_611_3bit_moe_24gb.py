"""Issue #611 regression tests: 3-bit AR-only Qwen3.5 MoE (35B-A3B) on 24 GB Mac.

Pins both halves of the memory-pricing fix for community 3-bit AR-only MoE
packs (such as majentik/Qwen-AgentWorld-35B-A3B-MLX-3bit, 14.14 GiB weights,
no MTP draft head) on 24 GB Macs:
1. ``ar_only_runtime_transients_bytes`` charges 2 GiB (instead of the 3 GiB
   MTP/graphbank reserve) for non-QSA, non-Laguna AR-only packs, so 14.14 GiB
   fits inside the 18 GiB usable budget while keeping the 1 GiB bank floor
   and still refusing packs that genuinely exceed RAM.
2. ``_moe_prefill_bill`` prices compact routed MoE prefill scratch from
   ``_forward_row_bytes`` instead of falling into a 2.25 GiB fixed floor that
   triggered false 507 refusals on 24 GB Macs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import mtplx.server.openai as srv
import mtplx.system_memory as sm
from mtplx.memory_plan import (
    AR_ONLY_RUNTIME_TRANSIENTS_BYTES,
    BANK_FLOOR_BYTES,
    GIB,
    ar_only_runtime_transients_bytes,
    dense_kv_bytes_per_token_from_config,
    plan_memory,
    qsa_aux_bytes_per_token_from_config,
)
from mtplx.server.jit_router import JitError, JitModel, ModelSupervisor
from tests.test_memguard_admission import _Machine, _install, _manager, _state

AGENTWORLD_WEIGHTS_BYTES = 15_179_224_487  # 14.137 GiB across 3 shards

AGENTWORLD_TEXT_CONFIG = {
    "model_type": "qwen3_5_moe_text",
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "full_attention_interval": 4,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "linear_num_key_heads": 16,
    "linear_key_head_dim": 128,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "mtp_num_hidden_layers": 1,
    "max_position_embeddings": 262144,
}

AGENTWORLD_CONFIG = {
    "model_type": "qwen3_5_moe",
    "language_model_only": True,
    "quantization": {"bits": 3, "group_size": 64, "mode": "affine"},
    "text_config": AGENTWORLD_TEXT_CONFIG,
}


def _write_sparse(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        os.ftruncate(handle.fileno(), size)


def _agentworld_runtime():
    args = SimpleNamespace(**AGENTWORLD_TEXT_CONFIG)
    return SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(args=args)),
        mtp_enabled=False,
        model_path=Path("models/Qwen-AgentWorld-35B-A3B-MLX-3bit"),
    )


def _set_mac_memory(monkeypatch, *, total_gib: float, available_gib: float, wired_gib: float):
    monkeypatch.setattr(
        sm,
        "_reader",
        lambda: sm.SystemMemory(
            available_bytes=int(available_gib * GIB),
            total_bytes=int(total_gib * GIB),
            level_percent=int(100 * available_gib / total_gib),
            free_bytes=int(available_gib * GIB) // 2,
            file_backed_bytes=int(available_gib * GIB) // 2,
            wired_bytes=int(wired_gib * GIB),
            compressor_bytes=0,
            swap_used_bytes=0,
        ),
    )


def test_agentworld_3bit_35b_moe_ar_only_fits_24gb_mac():
    kv_bpt = dense_kv_bytes_per_token_from_config(AGENTWORLD_CONFIG)
    aux_bpt = qsa_aux_bytes_per_token_from_config(AGENTWORLD_CONFIG)
    assert kv_bpt == 10 * 2 * 2 * 256 * 2 == 20_480
    assert aux_bpt == 0

    ar_reserve = ar_only_runtime_transients_bytes(AGENTWORLD_CONFIG)
    assert ar_reserve == AR_ONLY_RUNTIME_TRANSIENTS_BYTES == 2 * GIB

    plan_24 = plan_memory(
        total_ram_bytes=24 * GIB,
        model_weights_bytes=AGENTWORLD_WEIGHTS_BYTES,
        kv_bytes_per_token=kv_bpt,
        aux_bytes_per_token=aux_bpt,
        model_max_context=262144,
        runtime_transients_bytes=ar_reserve,
    )
    assert plan_24.model_fits is True
    assert plan_24.runtime_transients_bytes == 2 * GIB
    assert plan_24.bank_floor_bytes == BANK_FLOOR_BYTES
    assert plan_24.context_window_fit >= 40_960

    # Real safety guards stay intact: 16 GB Mac and oversized packs still refuse.
    plan_16 = plan_memory(
        total_ram_bytes=16 * GIB,
        model_weights_bytes=AGENTWORLD_WEIGHTS_BYTES,
        kv_bytes_per_token=kv_bpt,
        aux_bytes_per_token=aux_bpt,
        runtime_transients_bytes=ar_reserve,
    )
    assert plan_16.model_fits is False

    plan_too_heavy = plan_memory(
        total_ram_bytes=24 * GIB,
        model_weights_bytes=int(15.5 * GIB),
        kv_bytes_per_token=kv_bpt,
        aux_bytes_per_token=aux_bpt,
        runtime_transients_bytes=ar_reserve,
    )
    assert plan_too_heavy.model_fits is False

    # QSA hybrids and Laguna keep the full 3 GiB reserve.
    qsa_cfg = {
        "model_type": "qwen4_moe",
        "text_config": {
            "num_hidden_layers": 40,
            "full_attention_interval": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "indexer_n_heads": 4,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
        },
    }
    assert ar_only_runtime_transients_bytes(qsa_cfg) is None
    assert ar_only_runtime_transients_bytes({"model_type": "laguna"}) is None
    assert ar_only_runtime_transients_bytes(None) is None


def test_agentworld_3bit_35b_moe_prefill_bill_and_admission_on_24gb(monkeypatch):
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL_LAYOUT", "auto")
    monkeypatch.setenv("MTPLX_SUSTAINED_DENSE_DECODE_MAX_CONTEXT", "131072")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "auto")
    monkeypatch.delenv("MTPLX_PAGED_KV_QUANT", raising=False)
    monkeypatch.delenv("MTPLX_VLLM_METAL_PAGED_KV_QUANT", raising=False)
    monkeypatch.delenv("MTPLX_HOST_MEMORY_ALLOWANCE_BYTES", raising=False)
    monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES", raising=False)
    monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_SHED_FLOOR_BYTES", raising=False)
    monkeypatch.delenv("MTPLX_SYSTEM_MEMORY_REHEARSAL_AVAILABLE_BYTES", raising=False)
    monkeypatch.setattr(srv, "_record_guard_event", lambda state, payload: None)

    runtime = _agentworld_runtime()
    plan = plan_memory(
        total_ram_bytes=24 * GIB,
        model_weights_bytes=AGENTWORLD_WEIGHTS_BYTES,
        kv_bytes_per_token=20_480,
        aux_bytes_per_token=0,
        runtime_transients_bytes=AR_ONLY_RUNTIME_TRANSIENTS_BYTES,
    )
    manager = _manager(max_bytes=GIB, per_session_max_bytes=GIB)
    _install(
        monkeypatch,
        _Machine(
            manager.bank,
            base_gib=AGENTWORLD_WEIGHTS_BYTES / GIB,
            cache_gib=0.0,
            host_gib=0.8,
        ),
    )
    _set_mac_memory(monkeypatch, total_gib=24, available_gib=3.0, wired_gib=15.0)
    state = _state(manager, plan=plan, runtime=runtime, limit_gib=18, total_gib=24)

    geo = srv._admission_geometry(state)
    assert geo.flat_transient_bytes == AR_ONLY_RUNTIME_TRANSIENTS_BYTES
    short_bytes, short_src = srv._admission_scratch_bytes(
        state, rows=64, prompt_tokens=64, geometry=geo
    )
    mid_bytes, mid_src = srv._admission_scratch_bytes(
        state, rows=1024, prompt_tokens=2048, geometry=geo
    )
    assert short_src == "geometry_moe"
    assert mid_src == "geometry_moe"
    assert short_bytes < int(0.6 * GIB)
    assert mid_bytes < int(1.8 * GIB)

    # Wide MoEs (DeepSeek-class 242,688 B/row) stay conservatively priced.
    wide_args = SimpleNamespace(
        hidden_size=7168,
        num_attention_heads=128,
        num_key_value_heads=128,
        head_dim=128,
        n_routed_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=2048,
        n_shared_experts=1,
    )
    wide_state = SimpleNamespace(runtime=SimpleNamespace(model=SimpleNamespace(args=wide_args)))
    wide_1024, wide_src = srv._admission_scratch_bytes(
        wide_state, rows=1024, prompt_tokens=2048, geometry=geo
    )
    assert wide_src == "geometry_moe"
    assert wide_1024 > int(3.0 * GIB)

    # Admission on a 24 GB Mac with 14.14 GiB weights and 3.0 GiB available
    # admits a 2,048-token prompt (narrowing to 1,024 rows) without false 507.
    session = manager.get_or_create("issue-611")
    assert session.try_begin_generation()
    pricing: dict = {}
    try:
        receipt = srv._prefill_admission_shed(
            state,
            prompt_ids=list(range(1_000_000, 1_002_048)),
            session_bank=manager.bank,
            session_id="issue-611",
            pricing=pricing,
        )
    finally:
        session.end_generation()
    assert receipt.get("refused") is not True

    # Under true low-memory pressure (1.2 GiB free), 507 refusal still fires.
    _set_mac_memory(monkeypatch, total_gib=24, available_gib=1.2, wired_gib=18.0)
    assert session.try_begin_generation()
    try:
        refused = srv._prefill_admission_shed(
            state,
            prompt_ids=list(range(2_000_000, 2_002_048)),
            session_bank=manager.bank,
            session_id="issue-611",
            pricing={},
        )
    finally:
        session.end_generation()
    assert refused.get("refused") is True


def test_jit_router_check_fits_admits_ar_only_3bit_moe_on_24gb_and_preserves_guards(
    tmp_path: Path,
):
    pack_dir = tmp_path / "Qwen-AgentWorld-35B-A3B-MLX-3bit"
    pack_dir.mkdir()
    (pack_dir / "config.json").write_text(
        json.dumps(AGENTWORLD_CONFIG), encoding="utf-8"
    )
    (pack_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": AGENTWORLD_WEIGHTS_BYTES},
                "weight_map": {
                    "model.embed_tokens.weight": "model-00001-of-00003.safetensors",
                    "model.layers.0.self_attn.q_proj.weight": "model-00002-of-00003.safetensors",
                    "lm_head.weight": "model-00003-of-00003.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    shard_size = AGENTWORLD_WEIGHTS_BYTES // 3
    rem = AGENTWORLD_WEIGHTS_BYTES - shard_size * 2
    _write_sparse(pack_dir / "model-00001-of-00003.safetensors", shard_size)
    _write_sparse(pack_dir / "model-00002-of-00003.safetensors", shard_size)
    _write_sparse(pack_dir / "model-00003-of-00003.safetensors", rem)

    model = JitModel(
        "majentik/Qwen-AgentWorld-35B-A3B-MLX-3bit",
        str(pack_dir),
        None,
        frozenset({"majentik/qwen-agentworld-35b-a3b-mlx-3bit"}),
    )

    sup24 = ModelSupervisor(
        raw_argv=["serve", "--jit"],
        discover=lambda: [model],
        ram_gib=24.0,
    )
    sup16 = ModelSupervisor(
        raw_argv=["serve", "--jit"],
        discover=lambda: [model],
        ram_gib=16.0,
    )
    try:
        # AR-only 14.14 GiB pack fits 24 GB Mac cleanly.
        sup24._check_fits(model)

        # Same pack still refuses on 16 GB Mac.
        with pytest.raises(JitError) as exc16:
            sup16._check_fits(model)
        assert exc16.value.status == 503
        assert exc16.value.code == "model_does_not_fit"

        # If an MTP sidecar exists, the full 3 GiB speculative reserve applies
        # and refuses 14.14 GiB + MTP on 24 GB.
        mtp_sidecar = pack_dir / "mtp.safetensors"
        _write_sparse(mtp_sidecar, 1024)
        try:
            with pytest.raises(JitError) as exc_mtp:
                sup24._check_fits(model)
            assert exc_mtp.value.code == "model_does_not_fit"
        finally:
            mtp_sidecar.unlink()

        # If a block drafter directory exists, the full 3 GiB reserve applies.
        drafter_dir = pack_dir / "drafter"
        drafter_dir.mkdir()
        try:
            with pytest.raises(JitError) as exc_bd:
                sup24._check_fits(model)
            assert exc_bd.value.code == "model_does_not_fit"
        finally:
            drafter_dir.rmdir()
    finally:
        sup24.shutdown()
        sup16.shutdown()
