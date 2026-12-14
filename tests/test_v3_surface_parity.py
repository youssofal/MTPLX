"""Law 2 Three-Surface Parity Proof (MTPLX V3).

Proves parity across all three user-facing launch surfaces:
  1. CLI quickstart (`mtplx start --dry-run --json`)
  2. Bare server (`mtplx serve --dry-run --json` & `mtplx.server.openai`)
  3. Launch-lane / app contract (`mtplx.launch_lane.resolve_launch_lane`)

Coverage matrix (pure CPU / synthetic FastAPI TestClient, zero GPU model loads):
  - All 7 Apple Silicon RAM tiers: 8, 16, 32, 64, 128, 256, 512 GB
  - Both Bare Speed and Optimized Speed packs (Qwen 3.8 27B & Flash-Next) plus
    tier-default packs (Qwen 3.5 4B, Ternary-Bonsai-2-27B)
  - All 5 agent client presets: Pi, OpenCode, Hermes, Claude Code, Codex
  - Default `compute_mode == "lossless"` (S-Mode strictly OFF by default, zero
    `--s-mode` flags, zero `mtplx.smode` import) vs opt-in `--s-mode`
    (`smode_std`) and `--s-mode=extreme` (`smode_extreme`) + load-time HTTP 400
    immutability
  - Qwen4 effort ladder (`{xhigh, high, low, off}`, `medium -> high` with
    visible receipt note, zero conflicting `enable_thinking` + `reasoning_effort`
    errors, effort-aware prefix anchor isolation keeping `qsa_pooled_index=v2`
    intact, and Flash-Next `qwen3` codec preservation)
  - Loud engine-off state and live-gated V3 badge metadata on `/health`,
    `/metrics`, request receipts, and CLI dry-run receipts
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import save_file as save_safetensors_np

from mtplx import cli
from mtplx import launch_lane
from mtplx import opencode
from mtplx import pi
from mtplx import release_gates
from mtplx.commands import public as public_cmd
from mtplx.default_models import (
    BONSAI_OPTIMIZED_SPEED_HF_MODEL_ID,
    FLASH_NEXT_BARE_SPEED_HF_MODEL_ID,
    FLASH_NEXT_OPTIMIZED_SPEED_HF_MODEL_ID,
    QWEN38_BARE_SPEED_HF_MODEL_ID,
    QWEN38_OPTIMIZED_SPEED_HF_MODEL_ID,
    select_default_model,
)
from mtplx.engine import runtime as engine_runtime
from mtplx.engine.contracts import ComputeMode
from mtplx.reasoning_effort import QWEN4_EFFORT_LEVELS, resolve_qwen4_reasoning_effort
from mtplx.server import openai as srv
from mtplx.server.dashboard_state import DashboardState
from mtplx.tokenizers.qwen4_encoder import QWEN4_CONTROL_TOKENS

QWEN35_4B_OPTIMIZED_SPEED_HF_MODEL_ID = "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed"
QWEN35_4B_OPTIMIZED_SPEED_V2_HF_MODEL_ID = "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2"

GIB = 1024**3
RAM_TIERS_GB: tuple[int, ...] = (8, 16, 32, 64, 128, 256, 512)
FIVE_CLIENTS: tuple[str, ...] = ("pi", "opencode", "hermes", "claude-code", "codex")
SPEED_PACKS: tuple[tuple[str, str, str], ...] = (
    ("qwen38_27b_bare", QWEN38_BARE_SPEED_HF_MODEL_ID, "qwen3_8"),
    ("qwen38_27b_optimized", QWEN38_OPTIMIZED_SPEED_HF_MODEL_ID, "qwen3_8"),
    ("flash_next_bare", FLASH_NEXT_BARE_SPEED_HF_MODEL_ID, "qwen4_exp"),
    ("flash_next_optimized", FLASH_NEXT_OPTIMIZED_SPEED_HF_MODEL_ID, "qwen4_exp"),
)

ROOT = Path(__file__).resolve().parents[1]
_NATIVE_VERSION = (ROOT / "native" / "VERSION").read_text(encoding="utf-8").strip()


def _hardware_for_ram(ram_gb: int) -> dict[str, Any]:
    return {
        "chip": "Apple M5 Max",
        "brand": "Apple M5 Max",
        "memory_gib": float(ram_gb),
        "memory_bytes": ram_gb * GIB,
        "ram_gb": float(ram_gb),
        "apple_silicon": True,
    }


def _make_minimal_local_pack(tmp_path: Path, *, name: str = "toy_pack") -> Path:
    model_dir = tmp_path / name
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForCausalLM"],
                "hidden_size": 32,
                "num_hidden_layers": 1,
                "mtp_num_hidden_layers": 1,
                "vocab_size": 64,
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}),
        encoding="utf-8",
    )
    save_safetensors_np(
        {"model.embed_tokens.weight": np.zeros((64, 32), dtype=np.float32)},
        str(model_dir / "model.safetensors"),
    )
    mtp_tensors = {
        "mtp.fc.weight": np.zeros((32, 64), dtype=np.float32),
        "mtp.norm.weight": np.zeros((32,), dtype=np.float32),
        "mtp.pre_fc_norm_embedding.weight": np.zeros((32,), dtype=np.float32),
        "mtp.pre_fc_norm_hidden.weight": np.zeros((32,), dtype=np.float32),
        "mtp.layers.0.input_layernorm.weight": np.zeros((32,), dtype=np.float32),
        "mtp.layers.0.post_attention_layernorm.weight": np.zeros((32,), dtype=np.float32),
        "mtp.layers.0.mlp.down_proj.weight": np.zeros((32, 32), dtype=np.float32),
        "mtp.layers.0.mlp.gate_proj.weight": np.zeros((32, 32), dtype=np.float32),
        "mtp.layers.0.mlp.up_proj.weight": np.zeros((32, 32), dtype=np.float32),
        "mtp.layers.0.self_attn.k_norm.weight": np.zeros((32,), dtype=np.float32),
        "mtp.layers.0.self_attn.q_norm.weight": np.zeros((32,), dtype=np.float32),
        "mtp.layers.0.self_attn.k_proj.weight": np.zeros((32, 32), dtype=np.float32),
        "mtp.layers.0.self_attn.q_proj.weight": np.zeros((32, 32), dtype=np.float32),
        "mtp.layers.0.self_attn.v_proj.weight": np.zeros((32, 32), dtype=np.float32),
        "mtp.layers.0.self_attn.o_proj.weight": np.zeros((32, 32), dtype=np.float32),
    }
    save_safetensors_np(mtp_tensors, str(model_dir / "mtp.safetensors"))
    return model_dir


class _SyntheticQwen4Tokenizer:
    def __init__(self) -> None:
        self._special_to_id = {tok: 1000 + i for i, tok in enumerate(QWEN4_CONTROL_TOKENS)}
        self._id_to_special = {v: k for k, v in self._special_to_id.items()}
        self.eos_token_id = self._special_to_id["<|im_end|>"]
        self.chat_template = None

    def convert_tokens_to_ids(self, token: Any) -> Any:
        if isinstance(token, str):
            return self._special_to_id.get(token)
        if isinstance(token, list):
            return [self._special_to_id.get(str(t)) for t in token]
        return None

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        if add_special_tokens and text in self._special_to_id:
            return [self._special_to_id[text]]
        return [int(b) for b in text.encode("utf-8")]

    def decode(self, token_ids: list[int], **_kwargs: Any) -> str:
        out: list[str] = []
        buf = bytearray()
        for tid in token_ids:
            t = int(tid)
            if t in self._id_to_special:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                out.append(self._id_to_special[t])
            elif 0 <= t <= 255:
                buf.append(t)
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)


class _InlineExec:
    def submit(self, fn, *a, **kw):
        from concurrent.futures import Future

        fut: Future = Future()
        try:
            fut.set_result(fn(*a, **kw))
        except BaseException as exc:
            fut.set_exception(exc)
        return fut

    def shutdown(self, **_kw: Any) -> None:
        return None


class _Foreground:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self._count = 0

    def begin_foreground(self) -> None:
        self._count += 1

    def end_foreground(self) -> None:
        self._count = max(0, self._count - 1)

    def has_foreground(self) -> bool:
        return self._count > 0

    def foreground_count(self) -> int:
        return self._count


def _synthetic_qwen4_state(
    *,
    model_type: str = "qwen4",
    compute_mode: ComputeMode = ComputeMode.LOSSLESS,
    reasoning_parser: str = "qwen4",
    model_ref: str = "models/synthetic-qwen4",
) -> SimpleNamespace:
    args = srv.parse_args(["--model", model_ref, "--warmup-tokens", "0", "--no-stats-footer"])
    args.stats_footer = False
    args.reasoning_parser = reasoning_parser
    args.preserve_thinking = "auto"
    args.model_type = model_type
    tok = _SyntheticQwen4Tokenizer()
    cfg = {
        "model_type": model_type,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "hidden_size": 4096,
        "max_position_embeddings": 16384,
    }
    runtime = SimpleNamespace(
        model_path=Path(model_ref),
        backend_id="qwen4_exp",
        mtp_enabled=True,
        tokenizer=tok,
        config=cfg,
    )
    digest = srv._compute_server_profile_digest(
        model_path=model_ref,
        backend_id="qwen4_exp",
        compute_mode=compute_mode,
    )
    fg = _Foreground()
    return SimpleNamespace(
        args=args,
        model_id="qwen4-parity-test",
        lock=fg.lock,
        begin_foreground=fg.begin_foreground,
        end_foreground=fg.end_foreground,
        has_foreground=fg.has_foreground,
        foreground_count=fg.foreground_count,
        runtime=runtime,
        profile=srv.get_profile(args.profile),
        context_window=16384,
        load_time_s=0.1,
        compute_mode=compute_mode,
        execution_profile_digest=digest,
        native_engine_status=srv._native_engine_status_fields(),
        draft_lm_head={"installed": False, "reason": "synthetic"},
        draft_head_identity="parity-draft",
        template_hash="parity-template",
        main_system_prompt_hash=None,
        fast_path_env_status={},
        profile_env_status={},
        mlx_cache_limit_status={"configured": False},
        metal_memory_caps={"applied": False, "reason": "synthetic"},
        mlx_runtime_status={"ok": True, "stock_pypi_layout": True},
        warmup_status={"enabled": False, "ran": False, "tokens": 0},
        last_metrics=[],
        requests_completed=0,
        last_request_at=0.0,
        rate_limiter=srv._RateLimiter(0),
        sessions=srv.EngineSessionManager(),
        model_scheduler=None,
        generation_executor=_InlineExec(),
        postcommit_executor=_InlineExec(),
        dashboard=DashboardState(),
        v3_scheduler_dispatch_enabled=False,
        v3_scheduler=None,
        smode_pipelines_built=0,
    )


def _stub_generation(captured_prompts: list[list[int]], reply_text: str = "<think>ok</think>Done."):
    import time

    def _run(state, prompt_ids, **kwargs):
        captured_prompts.append([int(t) for t in prompt_ids])
        tok = state.runtime.tokenizer
        reply_tokens = tok.encode(reply_text, add_special_tokens=False)
        cb = kwargs.get("token_callback")
        if callable(cb) and reply_tokens:
            cb(reply_tokens)
        obs = dict(kwargs.get("request_observability") or {})
        raw_stats = {
            "generation_mode": "mtp",
            "generated_tokens": len(reply_tokens),
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(reply_tokens),
            "elapsed_s": 0.01,
            "decode_elapsed_s": 0.008,
            "prompt_eval_time_s": 0.002,
            "finish_reason": "stop",
            "verify_calls": 2,
            "accepted_drafts": 1,
            "native_rounds": 2,
            "rounds_total": 2,
            **obs,
        }
        envelope = srv._metrics_envelope(
            stats=raw_stats,
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(reply_tokens),
            request_elapsed_s=0.01,
            token_times=[time.perf_counter()] * max(1, len(reply_tokens)),
            request_started_s=time.perf_counter() - 0.01,
            lock_wait_time_s=0.0,
            session_id=kwargs.get("session_id"),
            session_cache_hit=False,
            cache_miss_reason="cold",
            session_restore_mode="cold",
            mtp_depth=3,
            generation_limits={
                "request_max_tokens": kwargs.get("max_tokens"),
                "effective_max_tokens": kwargs.get("max_tokens") or 128,
            },
            state=state,
        )
        envelope.update(obs)
        raw_stats.update(envelope)
        srv._append_metrics_row(state, dict(envelope))
        return {
            "text": reply_text,
            "tokens": reply_tokens,
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(reply_tokens),
            "finish_reason": "stop",
            "stats": raw_stats,
        }

    return _run


# ---------------------------------------------------------------------------
# 1. All 7 RAM Tiers x Bare Speed / Optimized Speed Three-Surface Lane Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ram_gb", "expected_hf_model", "expected_family", "expected_profile"),
    [
        (8, QWEN35_4B_OPTIMIZED_SPEED_HF_MODEL_ID, "qwen3_5", "sustained"),
        (12, QWEN35_4B_OPTIMIZED_SPEED_V2_HF_MODEL_ID, "qwen3_5", "sustained"),
        (16, "Youssofal/MiMo-V2.6-Qwen-9B-MTPLX-Optimized-Speed", "qwen3_5", "sustained"),
        (32, "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed", "inkling2", "sustained"),
        (36, "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed", "qwen4_moe", "turbo"),
        (48, "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed", "qwen4_moe", "turbo"),
        (64, "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed", "qwen4_moe", "turbo"),
        (128, "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality", "qwen4_moe", "turbo"),
        (256, "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality", "qwen4_moe", "turbo"),
        (512, "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality", "qwen4_moe", "turbo"),
    ],
)
def test_ram_tier_default_pack_and_three_surface_lane_parity(
    ram_gb: int,
    expected_hf_model: str,
    expected_family: str,
    expected_profile: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MTPLX_OPTIMIZED_SPEED_MODEL", raising=False)
    monkeypatch.delenv("MTPLX_QWEN38_OPTIMIZED_SPEED_MODEL", raising=False)
    monkeypatch.delenv("MTPLX_QWEN38_BARE_SPEED_MODEL", raising=False)
    ram_bytes = ram_gb * GIB
    selection = select_default_model(hardware=_hardware_for_ram(ram_gb))
    assert selection.hf_model == expected_hf_model

    lanes = {
        entry_point: launch_lane.comparable_lane(
            launch_lane.resolve_launch_lane(
                client="chat",
                family=expected_family,
                memory_bytes=ram_bytes,
                entry_point=entry_point,
                chip_class="apple_silicon",
            )
        )
        for entry_point in launch_lane.ENTRY_POINTS
    }
    assert lanes["app"] == lanes["start"] == lanes["serve"]
    assert public_cmd._resolved_default_profile_name(
        SimpleNamespace(model=selection.hf_model)
    ) == expected_profile


@pytest.mark.parametrize("ram_gb", RAM_TIERS_GB)
@pytest.mark.parametrize(("pack_label", "pack_hf_id", "family"), SPEED_PACKS)
def test_bare_and_optimized_speed_packs_three_surface_parity_all_ram_tiers(
    ram_gb: int, pack_label: str, pack_hf_id: str, family: str
) -> None:
    ram_bytes = ram_gb * GIB
    lanes = {
        entry_point: launch_lane.comparable_lane(
            launch_lane.resolve_launch_lane(
                client="chat",
                family=family,
                memory_bytes=ram_bytes,
                entry_point=entry_point,
                chip_class="apple_silicon",
            )
        )
        for entry_point in launch_lane.ENTRY_POINTS
    }
    assert lanes["app"] == lanes["start"] == lanes["serve"], (pack_label, ram_gb)
    assert public_cmd._resolved_default_profile_name(
        SimpleNamespace(model=pack_hf_id)
    ) == "turbo", (pack_label, ram_gb)


@pytest.mark.parametrize(("pack_label", "pack_hf_id", "_family"), SPEED_PACKS)
def test_cli_start_and_serve_dry_run_agree_on_bare_and_optimized_packs(
    pack_label: str,
    pack_hf_id: str,
    _family: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pack_dir = _make_minimal_local_pack(tmp_path, name=pack_hf_id.split("/", 1)[-1])
    # Resolve the catalog HF id to our tiny local synthetic pack so serve --dry-run
    # runs offline with zero network/model downloads and zero GPU allocations.
    from mtplx import hf_loader

    monkeypatch.setattr(
        hf_loader,
        "resolve_model_path",
        lambda ref, **_kw: pack_dir if str(ref) == pack_hf_id else Path(str(ref)),
    )
    assert cli.main(["start", "--model", pack_hf_id, "--dry-run", "--json"]) == 0
    start_payload = json.loads(capsys.readouterr().out)

    assert cli.main(["serve", "--model", pack_hf_id, "--dry-run", "--json"]) == 0
    serve_payload = json.loads(capsys.readouterr().out)

    assert start_payload["compute_mode"] == "lossless", pack_label
    assert serve_payload["compute_mode"] == "lossless", pack_label
    assert start_payload["compute_mode_immutable"] is True
    assert serve_payload["compute_mode_immutable"] is True
    assert start_payload["profile"] == serve_payload["profile"] == "turbo", pack_label
    assert start_payload["generation_mode"] == serve_payload["generation_mode"] == "mtp"
    assert not any(str(tok).startswith("--s-mode") for tok in (serve_payload.get("argv") or []))
    assert "--s-mode" not in str(start_payload.get("server_command") or "")


# ---------------------------------------------------------------------------
# 2. All 5 Agent Client Presets x All 7 RAM Tiers + S-Mode Forwarding Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("client_name", FIVE_CLIENTS)
@pytest.mark.parametrize("ram_gb", RAM_TIERS_GB)
@pytest.mark.parametrize("family", ("qwen3_8", "qwen4_exp", "qwen4"))
def test_five_agent_clients_three_surface_lane_and_env_parity(
    client_name: str, ram_gb: int, family: str
) -> None:
    ram_bytes = ram_gb * GIB
    lanes = {
        entry_point: launch_lane.comparable_lane(
            launch_lane.resolve_launch_lane(
                client=client_name,
                family=family,
                memory_bytes=ram_bytes,
                entry_point=entry_point,
                chip_class="apple_silicon",
            )
        )
        for entry_point in launch_lane.ENTRY_POINTS
    }
    assert lanes["app"] == lanes["start"] == lanes["serve"], (client_name, ram_gb, family)
    full_lane = launch_lane.resolve_launch_lane(
        client=client_name,
        family=family,
        memory_bytes=ram_bytes,
        entry_point="start",
        chip_class="apple_silicon",
    )
    assert full_lane["env"] == launch_lane.agent_env_block(client_name, ram_bytes)


@pytest.mark.parametrize(
    ("client_target", "nested_key"),
    [
        ("pi", "pi"),
        ("opencode", "opencode"),
        ("hermes", "hermes"),
        ("claude-code", "agent_client"),
        ("codex", "agent_client"),
    ],
)
def test_five_agent_clients_cli_start_lossless_and_smode_forwarding_parity(
    client_target: str,
    nested_key: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(release_gates, "V3_AGENT_CLIENTS", True)
    pack = _make_minimal_local_pack(tmp_path, name=f"pack_{client_target}")

    # Default: strictly lossless, ZERO --s-mode flag anywhere.
    rc_lossless = cli.main(
        ["start", client_target, "--model", str(pack), "--dry-run", "--json", "--yes"]
    )
    assert rc_lossless == 0
    lossless = json.loads(capsys.readouterr().out)
    assert lossless["compute_mode"] == "lossless"
    assert lossless["compute_mode_immutable"] is True
    assert lossless["runtime_receipt"]["compute_mode"] == "lossless"
    nested_lossless = lossless[nested_key]
    assert "--s-mode" not in str(nested_lossless.get("server_command") or "")

    # Opt-in --s-mode -> smode_std forwarded into nested server_command for ALL 5 clients.
    rc_std = cli.main(
        ["start", client_target, "--model", str(pack), "--s-mode", "--dry-run", "--json", "--yes"]
    )
    assert rc_std == 0
    std = json.loads(capsys.readouterr().out)
    assert std["compute_mode"] == "smode_std"
    assert std["runtime_receipt"]["compute_mode"] == "smode_std"
    std_cmd_tokens = shlex.split(str(std[nested_key]["server_command"]))
    assert "--s-mode" in std_cmd_tokens
    assert "--s-mode=extreme" not in std_cmd_tokens

    # Opt-in --s-mode=extreme -> smode_extreme forwarded into nested server_command for ALL 5 clients.
    rc_ext = cli.main(
        [
            "start",
            client_target,
            "--model",
            str(pack),
            "--s-mode=extreme",
            "--dry-run",
            "--json",
            "--yes",
        ]
    )
    assert rc_ext == 0
    ext = json.loads(capsys.readouterr().out)
    assert ext["compute_mode"] == "smode_extreme"
    assert ext["runtime_receipt"]["compute_mode"] == "smode_extreme"
    ext_cmd_tokens = shlex.split(str(ext[nested_key]["server_command"]))
    assert "--s-mode=extreme" in ext_cmd_tokens

    # All three modes MUST produce distinct profile digests.
    assert len({lossless["profile_digest"], std["profile_digest"], ext["profile_digest"]}) == 3


def test_public_serve_and_quickstart_policy_forwarding_preserves_compute_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pack = _make_minimal_local_pack(tmp_path, name="serve_forward_pack")

    # _with_server_policy_args must carry s_mode from quickstart args to serve args.
    src_std = SimpleNamespace(s_mode="smode_std")
    dst_std = public_cmd._with_server_policy_args(SimpleNamespace(), src_std)
    assert dst_std.s_mode == "smode_std"
    src_none = SimpleNamespace()
    dst_none = public_cmd._with_server_policy_args(SimpleNamespace(), src_none)
    assert dst_none.s_mode is None

    # Bare `mtplx serve` dry-run argv must round-trip cleanly through `mtplx.server.openai.parse_args`.
    for cli_flags, expected_mode, expect_flag in (
        ([], ComputeMode.LOSSLESS, None),
        (["--s-mode"], ComputeMode.SMODE_STANDARD, "--s-mode"),
        (["--s-mode=extreme"], ComputeMode.SMODE_EXTREME, "--s-mode=extreme"),
    ):
        assert (
            cli.main(["serve", "--model", str(pack), *cli_flags, "--dry-run", "--json"]) == 0
        )
        payload = json.loads(capsys.readouterr().out)
        argv = list(payload["argv"])
        assert payload["compute_mode"] == expected_mode.wire_name
        idx = argv.index("mtplx.server.openai") + 1
        server_argv = argv[idx:]
        if expect_flag is None:
            assert not any(tok.startswith("--s-mode") for tok in server_argv)
            assert "MTPLX_COMPUTE_MODE" not in (payload.get("env") or {})
        else:
            assert expect_flag in server_argv
            assert payload["env"]["MTPLX_COMPUTE_MODE"] == expected_mode.wire_name
        parsed_server = srv.parse_args(server_argv)
        assert srv._resolve_server_compute_mode(parsed_server) == expected_mode


# ---------------------------------------------------------------------------
# 3. Default Lossless Zero-Leak & Load-Time Immutability (HTTP 400)
# ---------------------------------------------------------------------------


def test_lossless_default_zero_smode_import_and_load_time_immutability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_smode = {
        k: sys.modules.pop(k)
        for k in list(sys.modules)
        if k == "mtplx.smode" or k.startswith("mtplx.smode.")
    }
    try:
        captured: list[list[int]] = []
        state = _synthetic_qwen4_state(compute_mode=ComputeMode.LOSSLESS)
        monkeypatch.setattr(srv, "_run_generation", _stub_generation(captured))
        client = TestClient(srv.create_app(state))

        health = client.get("/health").json()
        assert health["compute_mode"] == "lossless"
        assert health["smode_pipelines_built"] == 0

        ok = client.post(
            "/v1/chat/completions",
            json={"model": state.model_id, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert ok.status_code == 200
        assert ok.json()["mtplx_stats"]["compute_mode"] == "lossless"
        assert ok.json()["mtplx_stats"]["smode_pipelines_built"] == 0
        assert not any(
            k == "mtplx.smode" or k.startswith("mtplx.smode.") for k in sys.modules
        )

        # Per-request compute_mode / s_mode toggle MUST fail with HTTP 400.
        for route, body in (
            (
                "/v1/chat/completions",
                {
                    "model": state.model_id,
                    "messages": [{"role": "user", "content": "flip"}],
                    "s_mode": "smode_std",
                },
            ),
            (
                "/v1/messages",
                {
                    "model": state.model_id,
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "flip"}],
                    "compute_mode": "smode_extreme",
                },
            ),
            (
                "/v1/responses",
                {
                    "model": state.model_id,
                    "input": "flip",
                    "s_mode": "extreme",
                },
            ),
        ):
            r = client.post(route, json=body)
            assert r.status_code == 400, (route, r.status_code, r.text)
    finally:
        sys.modules.update(saved_smode)


# ---------------------------------------------------------------------------
# 4. Qwen4 Effort Ladder Parity Across Server + Agent Clients + Flash-Next Safety
# ---------------------------------------------------------------------------


def test_qwen4_effort_ladder_client_and_server_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    assert set(QWEN4_EFFORT_LEVELS) == {"off", "low", "high", "xhigh"}

    # medium -> high with visible receipt note; conflicting enable_thinking=False + high -> off, zero error.
    med = resolve_qwen4_reasoning_effort(reasoning_effort="medium")
    assert med.effort == "high"
    assert med.enable_thinking is True
    assert med.note and "medium" in med.note and "high" in med.note
    # Never emit conflicting enable_thinking + reasoning_effort in template_kwargs!
    assert not (
        "enable_thinking" in med.template_kwargs and "reasoning_effort" in med.template_kwargs
    )

    conflict = resolve_qwen4_reasoning_effort(reasoning_effort="high", enable_thinking=False)
    assert conflict.effort == "off"
    assert conflict.enable_thinking is False
    assert conflict.note and "enable_thinking=False" in conflict.note
    assert not (
        "enable_thinking" in conflict.template_kwargs
        and "reasoning_effort" in conflict.template_kwargs
    )

    # OpenCode variants for Qwen4 disable medium/minimal/none and declare xhigh/high/low.
    oc_cfg = opencode.build_opencode_provider_config(
        base_url="http://127.0.0.1:8000/v1",
        model_id="qwen4-parity-test",
        reasoning_effort="high",
        reasoning_effort_levels=("xhigh", "high", "low"),
    )
    variants = oc_cfg["provider"]["mtplx"]["models"]["qwen4-parity-test"]["variants"]
    assert variants["medium"] == {"disabled": True}
    assert variants["minimal"] == {"disabled": True}
    assert variants["none"] == {"disabled": True}
    assert variants["xhigh"] == {"reasoningEffort": "xhigh"}
    assert variants["high"] == {"reasoningEffort": "high"}
    assert variants["low"] == {"reasoningEffort": "low"}

    # Pi config uses thinkingFormat "qwen" and sends enable_thinking + reasoning_effort.
    pi_cfg = pi.build_pi_provider_config(
        base_url="http://127.0.0.1:8000/v1",
        model_id="qwen4-parity-test",
    )
    assert pi_cfg["compat"]["thinkingFormat"] == "qwen"
    assert pi_cfg["compat"]["supportsReasoningEffort"] is True

    # End-to-end across Pi, Codex, Claude Code, Hermes on Qwen4 server state.
    captured: list[list[int]] = []
    state = _synthetic_qwen4_state(model_type="qwen4")
    monkeypatch.setattr(srv, "_run_generation", _stub_generation(captured))
    client = TestClient(srv.create_app(state))

    # Pi default medium -> high with visible note
    r_pi = client.post(
        "/v1/chat/completions",
        headers={"x-mtplx-client": "pi"},
        json={
            "model": state.model_id,
            "enable_thinking": True,
            "reasoning_effort": "medium",
            "messages": [{"role": "user", "content": "Hello from Pi"}],
        },
    )
    assert r_pi.status_code == 200
    pi_stats = r_pi.json()["mtplx_stats"]
    assert pi_stats["resolved_reasoning_effort"] == "high"
    assert "medium" in str(pi_stats.get("reasoning_effort_note") or "")
    assert pi_stats["prefix_anchor_key"].endswith("::effort=high")

    # Hermes conflict enable_thinking=False + reasoning_effort="high" -> off, zero 400 error
    r_hermes = client.post(
        "/v1/chat/completions",
        headers={"user-agent": "hermes-agent/1.0"},
        json={
            "model": state.model_id,
            "enable_thinking": False,
            "reasoning_effort": "high",
            "messages": [{"role": "user", "content": "Hello from Hermes"}],
        },
    )
    assert r_hermes.status_code == 200
    hermes_stats = r_hermes.json()["mtplx_stats"]
    assert hermes_stats["resolved_reasoning_effort"] == "off"
    assert hermes_stats["prefix_anchor_key"].endswith("::effort=off")

    # Claude Code output_config.effort="max" -> xhigh
    r_cc = client.post(
        "/v1/messages",
        headers={"user-agent": "claude-code/2.0"},
        json={
            "model": state.model_id,
            "max_tokens": 32,
            "output_config": {"effort": "max"},
            "messages": [{"role": "user", "content": "Hello from Claude Code"}],
        },
    )
    assert r_cc.status_code == 200
    cc_metrics = client.get("/metrics").json()["latest"]
    assert cc_metrics["resolved_reasoning_effort"] == "xhigh"
    assert cc_metrics["prefix_anchor_key"].endswith("::effort=xhigh")

    # Codex /v1/responses reasoning.effort="medium" -> high with visible note
    r_codex = client.post(
        "/v1/responses",
        headers={"x-mtplx-client": "codex"},
        json={
            "model": state.model_id,
            "reasoning": {"effort": "medium"},
            "input": "Hello from Codex",
        },
    )
    assert r_codex.status_code == 200
    codex_metrics = client.get("/metrics").json()["latest"]
    assert codex_metrics["resolved_reasoning_effort"] == "high"
    assert "medium" in str(codex_metrics.get("reasoning_effort_note") or "")

    # Policy fingerprint separates efforts AND preserves `;`-delimited qsa_pooled_index=v2.
    # Trunk KV fingerprint ends with `::effort=<eff>`, while `_policy_fingerprint`
    # appends `mtp_history_policy=...;draft_head=...` after the trunk component.
    monkeypatch.setattr(srv, "_model_family_for_state", lambda _s: "qwen4_exp")
    fp_high = srv._policy_fingerprint(state, thinking_enabled=True, reasoning_effort="high")
    fp_med = srv._policy_fingerprint(state, thinking_enabled=True, reasoning_effort="medium")
    fp_low = srv._policy_fingerprint(state, thinking_enabled=True, reasoning_effort="low")
    assert fp_high == fp_med
    assert fp_high != fp_low
    assert "qsa_pooled_index=v2" in fp_high.split(";")
    assert "qwen4::effort=high" in fp_high.split(";")
    assert "qwen4::effort=low" in fp_low.split(";")
    assert srv._trunk_kv_policy_fingerprint(
        state, thinking_enabled=True, reasoning_effort="high"
    ).endswith("::effort=high")


def test_flash_next_qwen3_codec_keeps_xhigh_default_distinct_from_qwen4() -> None:
    args = srv.parse_args(["--model", FLASH_NEXT_BARE_SPEED_HF_MODEL_ID, "--warmup-tokens", "0"])
    srv._apply_backend_server_defaults(args, explicit_flags={"model"})
    state = SimpleNamespace(
        args=args,
        runtime=SimpleNamespace(model_path=Path(FLASH_NEXT_BARE_SPEED_HF_MODEL_ID)),
        model_id=FLASH_NEXT_BARE_SPEED_HF_MODEL_ID,
    )
    assert srv._reasoning_effort_for_state(state, thinking_enabled=True) == "xhigh"
    assert srv._reasoning_effort_for_state(state, thinking_enabled=True, request_effort="low") == "low"
    assert srv._reasoning_effort_for_state(state, thinking_enabled=False) is None


# ---------------------------------------------------------------------------
# 5. Loud Engine-Off State & Live-Gated V3 Badge Metadata on /health and CLI
# ---------------------------------------------------------------------------


def test_loud_engine_off_and_shadow_gate_v3_badge_on_health_and_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: list[list[int]] = []
    state = _synthetic_qwen4_state()
    monkeypatch.setattr(srv, "_run_generation", _stub_generation(captured))
    client = TestClient(srv.create_app(state))

    # Case A: Explicitly disabled via MTPLX_NATIVE_ENGINE=0 (loud reason, version strictly None).
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    health_off = client.get("/health").json()
    assert health_off["native_engine_active"] is False
    assert health_off["native_engine_version"] is None
    assert health_off["native_engine_api"] is None
    assert health_off["active_v3_routes"] == []
    assert health_off["native_engine"]["serves"] == []
    assert "MTPLX_NATIVE_ENGINE=0" in str(health_off.get("native_engine_reason") or "")

    capsys.readouterr()
    assert cli.main(["start", "--dry-run", "--json"]) == 0
    cli_off = json.loads(capsys.readouterr().out)
    assert cli_off["native_engine_active"] is False
    assert cli_off["native_engine_version"] is None

    # Case B: Shadow mode with compiled module available — still inactive, version MUST be None!
    monkeypatch.setattr(
        srv,
        "_native_engine_status_fields",
        lambda: {
            "native_engine_active": False,
            "native_engine_version": _NATIVE_VERSION,
            "native_engine_api": 2,
            "native_engine_reason": "shadow_mode",
        },
    )
    health_shadow = client.get("/health").json()
    assert health_shadow["native_engine_active"] is False
    assert health_shadow["native_engine_version"] is None
    assert health_shadow["native_engine_reason"] == "shadow_mode"
    assert health_shadow["active_v3_routes"] == []
    assert health_shadow["native_engine"]["serves"] == []

    capsys.readouterr()
    assert cli.main(["start", "--dry-run", "--json"]) == 0
    cli_shadow = json.loads(capsys.readouterr().out)
    assert cli_shadow["native_engine_active"] is False
    assert cli_shadow["native_engine_version"] is None

    # Case C: Active native engine (api == 2, version == _NATIVE_VERSION) — badge metadata lights up
    # immediately on pre-warmup /health before request #1 completes!
    monkeypatch.setattr(
        srv,
        "_native_engine_status_fields",
        lambda: {
            "native_engine_active": True,
            "native_engine_version": _NATIVE_VERSION,
            "native_engine_api": 2,
            "native_engine_reason": None,
        },
    )
    health_on = client.get("/health").json()
    assert health_on["native_engine_active"] is True
    assert health_on["native_engine_api"] == 2
    assert health_on["native_engine_version"] == _NATIVE_VERSION
    assert health_on["native_engine_reason"] is None
    assert health_on["requests_completed"] == 0
    assert len(health_on["active_v3_routes"]) > 0
    assert health_on["native_engine"]["serves"] == health_on["active_v3_routes"]
    assert "v3_gdn_tree" in health_on["active_v3_routes"]

    # Case D: Active with wrong API (v1) must keep active_v3_routes strictly empty.
    monkeypatch.setattr(
        srv,
        "_native_engine_status_fields",
        lambda: {
            "native_engine_active": True,
            "native_engine_version": "0.6.0",
            "native_engine_api": 1,
            "native_engine_reason": None,
        },
    )
    health_v1 = client.get("/health").json()
    assert health_v1["active_v3_routes"] == []
    assert health_v1["native_engine"]["serves"] == []

    # Case E: Active + API v2 on an unsupported model architecture keeps active_v3_routes strictly empty.
    monkeypatch.setattr(
        srv,
        "_native_engine_status_fields",
        lambda: {
            "native_engine_active": True,
            "native_engine_version": _NATIVE_VERSION,
            "native_engine_api": 2,
            "native_engine_reason": None,
        },
    )
    unsupported = _synthetic_qwen4_state(model_type="llama")
    unsupported.runtime.backend_id = "generic"
    unsupported.runtime.config = {"model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 32}
    unsupported_client = TestClient(srv.create_app(unsupported))
    health_unsupported = unsupported_client.get("/health").json()
    assert health_unsupported["active_v3_routes"] == []
    assert health_unsupported["native_engine"]["serves"] == []
    assert srv._active_v3_routes_for_state(
        unsupported, native_health={"sites": {"qwen4.batch.round": {"calls": 1}}}
    ) == []

    resp_on = client.post(
        "/v1/chat/completions",
        json={"model": state.model_id, "messages": [{"role": "user", "content": "badge"}]},
    )
    assert resp_on.status_code == 200
    stats_on = resp_on.json()["mtplx_stats"]
    assert stats_on["native_engine_active"] is True
    assert stats_on["native_engine_version"] == _NATIVE_VERSION

    capsys.readouterr()
    assert cli.main(["start", "--dry-run", "--json"]) == 0
    cli_on = json.loads(capsys.readouterr().out)
    assert cli_on["native_engine_active"] is True
    assert cli_on["native_engine_version"] == _NATIVE_VERSION


def _resolve_checkout_or_installed_native_binary() -> Path | None:
    """Resolve the compiled native engine binary from env, current checkout, or installed package."""
    for env_name in ("MTPLX_NATIVE_ENGINE_MODULE", "INKLING_TEST_ENGINE"):
        raw = os.environ.get(env_name, "").strip()
        if raw:
            p = Path(raw).expanduser()
            if p.is_file():
                return p.resolve()
    for path in engine_runtime._candidate_paths():
        if path.is_file():
            return path.resolve()
    build_dir = ROOT / "native" / "build"
    if build_dir.is_dir():
        matches = sorted(build_dir.rglob("_engine*.so"))
        if matches:
            return matches[0].resolve()
    return None


def test_live_compiled_native_engine_health_parity_when_binary_present() -> None:
    """Verify real compiled native loader state on /health in an isolated subprocess."""
    candidate = _resolve_checkout_or_installed_native_binary()
    if candidate is None:
        pytest.skip("compiled native engine binary not present in this checkout or installed package")

    probe_code = """
import json, sys
from pathlib import Path
from fastapi.testclient import TestClient
from mtplx.engine import runtime as engine_runtime
from mtplx.server import openai as srv
from tests.test_v3_surface_parity import _synthetic_qwen4_state

expected_path = Path(sys.argv[1]).resolve()
expected_version = sys.argv[2]
state = _synthetic_qwen4_state()
client = TestClient(srv.create_app(state))
health = client.get("/health").json()
loaded_file = (
    str(Path(engine_runtime._NATIVE.__file__).resolve())
    if engine_runtime._NATIVE is not None and getattr(engine_runtime._NATIVE, "__file__", None)
    else None
)
assert loaded_file == str(expected_path), f"loaded {loaded_file!r} != expected {str(expected_path)!r}"
assert health["native_engine_active"] is True, health
assert health["native_engine_api"] == 2, health
assert health["native_engine_version"] == expected_version, health
assert health["native_engine_reason"] is None, health
assert len(health["active_v3_routes"]) > 0, health
assert health["native_engine"]["serves"] == health["active_v3_routes"], health
print(json.dumps({"loaded_file": loaded_file, "version": health["native_engine_version"]}))
"""
    sub_env = os.environ.copy()
    sub_env["MTPLX_NATIVE_ENGINE_MODULE"] = str(candidate)
    sub_env["MTPLX_THERMALFORGE_FORBID_LIVE"] = "1"
    sub_env.pop("MTPLX_NATIVE_ENGINE", None)
    existing_pp = sub_env.get("PYTHONPATH", "")
    sub_env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(ROOT)

    proc = subprocess.run(
        [sys.executable, "-c", probe_code, str(candidate), _NATIVE_VERSION],
        cwd=str(ROOT),
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"subprocess failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert Path(payload["loaded_file"]).resolve() == candidate.resolve()
    assert payload["version"] == _NATIVE_VERSION
