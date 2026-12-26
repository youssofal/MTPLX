"""Pure-CPU regression tests for R-REV-1/R-REV-2 server, CLI, catalog, and download fixes."""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mtplx import cli, hf_loader, model_updates
from mtplx.cache_bank.cold_tier import ServerIdentity, parse_policy_fingerprint
from mtplx.commands import public
from mtplx.engine.contracts import ComputeMode
from mtplx.model_catalog import catalog_model_with_id
from mtplx.models.inkling.dflash2.config import (
    DFLASH2_MODE_ENV,
    SPECULATION_EXPLICIT_ENV,
    dflash2_load_requested,
)
from mtplx.models.inkling.runtime import _maybe_attach_inkling_dflash2
from mtplx.server import openai as openai_mod


def _git_blob_sha1(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def _dflash2_cfg() -> dict[str, Any]:
    return {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 64,
        "vocab_size": 128,
        "block_size": 4,
        "mask_token_id": 127,
        "target_layer_ids": [0, 2],
        "conv_kernel_size": 3,
    }


def _write_safetensors_headers(path: Path, keys: list[str], *, dtype: str = "BF16") -> None:
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for key in keys:
        header[key] = {"dtype": dtype, "shape": [1], "data_offsets": [offset, offset + 2]}
        offset += 2
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        handle.write(b"\x01\x02" * len(keys))


class _FakeStreamResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        chunks: list[bytes | BaseException] = (),
        url: str = "https://huggingface.co/owner/repo/resolve/main/file",
    ) -> None:
        self.status_code = status_code
        self.headers = headers if headers is not None else {}
        self._chunks = list(chunks)
        self.url = url

    def __enter__(self) -> "_FakeStreamResponse":
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False

    def iter_content(self, chunk_size: int = 1024):
        del chunk_size
        for item in self._chunks:
            if isinstance(item, BaseException):
                raise item
            yield item


def _install_hub_mock(
    monkeypatch: pytest.MonkeyPatch,
    *,
    files_meta: dict[str, dict[str, Any]],
    handler: Any,
    sha: str = "a" * 40,
) -> None:
    siblings = []
    for name, meta in files_meta.items():
        lfs = {"sha256": meta["sha256"]} if meta.get("sha256") else None
        siblings.append(
            SimpleNamespace(
                rfilename=name,
                size=meta.get("size"),
                blob_id=meta.get("blob_id"),
                lfs=lfs,
            )
        )

    class _FakeHfApi:
        def model_info(self, repo_id: str, revision: str | None = None, **_kw: Any):
            del repo_id, revision
            return SimpleNamespace(sha=sha, siblings=siblings)

    class _FakeSession:
        def get(self, url: str, headers: dict[str, str] | None = None, **_kw: Any):
            filename = url.split("/resolve/", 1)[1].split("/", 1)[1]
            return handler(filename, url, dict(headers or {}))

    def _hf_hub_url(repo_id: str, filename: str, revision: str | None = None) -> str:
        rev = revision or "main"
        return f"https://huggingface.co/{repo_id}/resolve/{rev}/{filename}"

    def _raise_for_status(resp: Any) -> None:
        if int(getattr(resp, "status_code", 200)) >= 400:
            err = RuntimeError(f"HTTP {resp.status_code}")
            setattr(err, "response", resp)
            raise err

    monkeypatch.setattr(
        hf_loader,
        "_hub_runtime",
        lambda: (_FakeHfApi, _hf_hub_url, _FakeSession, lambda **_k: {}, _raise_for_status),
    )
    monkeypatch.setattr(
        hf_loader,
        "_query_repo_snapshot",
        lambda _repo, revision=None: (sha, dict(files_meta)),
    )
    monkeypatch.setattr(
        model_updates,
        "_query_repo_snapshot",
        lambda _repo, revision=None: (sha, dict(files_meta)),
    )


# ---------------------------------------------------------------------------
# Finding 1: Default lossless Inkling must never activate DFlash2 from pack env
# ---------------------------------------------------------------------------


def test_f1_lossless_strips_pack_speculation_mode_and_gates_inkling_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        DFLASH2_MODE_ENV,
        SPECULATION_EXPLICIT_ENV,
        "MTPLX_SPECULATION_MODE",
        "MTPLX_COMPUTE_MODE",
        "MTPLX_BLOCK_DRAFTER",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setattr(openai_mod, "_served_model_type_is_qwen3_5_moe", lambda _a: False)
    monkeypatch.setattr(openai_mod, "_served_model_type_is_qwen4_exp", lambda _a: False)
    monkeypatch.setattr(openai_mod, "_served_family_env_stamp", lambda _a: {})

    # Default lossless strips pack-supplied MTPLX_SPECULATION_MODE=block-drafter & DFLASH2=1.
    lossless_args = SimpleNamespace(
        generation_mode="mtp",
        verify_strategy="capture_commit",
        scheduler_mode="serial",
        speculation="auto",
    )
    overrides = openai_mod._server_runtime_env_overrides(
        lossless_args,
        {
            "MTPLX_SPECULATION_MODE": "block-drafter",
            "MTPLX_SPECULATION_MODE_EXPLICIT": "1",
            "MTPLX_BLOCK_DRAFTER": "/pack/drafter",
            "MTPLX_INKLING_DFLASH2": "1",
        },
    )
    assert "MTPLX_SPECULATION_MODE" not in overrides
    assert "MTPLX_SPECULATION_MODE_EXPLICIT" not in overrides
    assert "MTPLX_BLOCK_DRAFTER" not in overrides
    assert "MTPLX_INKLING_DFLASH2" not in overrides

    # Explicit --speculation block-drafter keeps the opt-in and stamps explicit flag.
    explicit_args = SimpleNamespace(
        generation_mode="mtp",
        verify_strategy="capture_commit",
        scheduler_mode="serial",
        speculation="block-drafter",
    )
    ov_explicit = openai_mod._server_runtime_env_overrides(explicit_args, {})
    assert ov_explicit["MTPLX_SPECULATION_MODE"] == "block-drafter"
    assert ov_explicit["MTPLX_SPECULATION_MODE_EXPLICIT"] == "1"

    # Profile env validator accepts MTPLX_SPECULATION_MODE_EXPLICIT while pack contracts strip it.
    from mtplx.profiles import (
        apply_profile_env,
        normalize_runtime_env_overrides,
        runtime_env_overrides_from_contract,
    )

    assert normalize_runtime_env_overrides(ov_explicit)["MTPLX_SPECULATION_MODE_EXPLICIT"] == "1"
    scratch_env: dict[str, str] = {}
    apply_profile_env("sustained", environ=scratch_env, runtime_env_overrides=ov_explicit)
    assert scratch_env["MTPLX_SPECULATION_MODE"] == "block-drafter"
    assert scratch_env["MTPLX_SPECULATION_MODE_EXPLICIT"] == "1"
    contract_ov = runtime_env_overrides_from_contract(
        {
            "runtime_env_overrides": {
                "MTPLX_SPECULATION_MODE": "block-drafter",
                "MTPLX_SPECULATION_MODE_EXPLICIT": "1",
            }
        }
    )
    assert "MTPLX_SPECULATION_MODE_EXPLICIT" not in contract_ov

    # Inside dflash2/config.py: ambient/pack MTPLX_SPECULATION_MODE=block-drafter under lossless is rejected.
    monkeypatch.setenv("MTPLX_SPECULATION_MODE", "block-drafter")
    monkeypatch.setenv("MTPLX_COMPUTE_MODE", "lossless")
    assert dflash2_load_requested() == (False, "lossless_requires_smode_or_explicit_opt_in")
    assert dflash2_load_requested(compute_mode="lossless") == (
        False,
        "lossless_requires_smode_or_explicit_opt_in",
    )

    # S-Mode activates DFlash2 (and explicit mtp/off still disables it).
    assert dflash2_load_requested(compute_mode="smode_std") == (
        True,
        "speculation_block_drafter",
    )
    assert dflash2_load_requested(compute_mode="smode_std", speculation_mode="mtp") == (
        False,
        "speculation_mtp",
    )

    # Explicit CLI opt-in flag or explicit kwarg activates DFlash2.
    assert dflash2_load_requested(speculation_mode="block-drafter") == (
        True,
        "speculation_block_drafter",
    )
    monkeypatch.setenv(SPECULATION_EXPLICIT_ENV, "1")
    assert dflash2_load_requested(compute_mode="lossless") == (
        True,
        "speculation_block_drafter",
    )


# ---------------------------------------------------------------------------
# Finding 2: Exact mode must never reuse HC-Q8 / HC-Q4 cached KV or untagged entries
# ---------------------------------------------------------------------------


def test_f2_attention_quant_in_cache_fingerprint_profile_digest_and_cold_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "MTPLX_ATTENTION_QUANT",
        "MTPLX_QWEN4_HC_VERIFY_Q8",
        "MTPLX_QWEN4_HC_VERIFY_Q4",
        "MTPLX_PAGED_KV_QUANT",
        "MTPLX_VLLM_METAL_PAGED_KV_QUANT",
    ):
        monkeypatch.delenv(var, raising=False)

    def _mk_state(attn: str) -> Any:
        return SimpleNamespace(
            args=SimpleNamespace(
                model="/models/qwen4-35b",
                generation_mode="mtp",
                depth=3,
                attention_quant=attn,
                tool_prompt_mode="hybrid",
                preserve_thinking="auto",
                reasoning_parser="qwen4",
            ),
            template_hash="tmpl-1",
            draft_head_identity="draft-1",
            runtime=SimpleNamespace(model_path="/models/qwen4-35b", mtp_enabled=True),
        )

    fp_auto = openai_mod._policy_fingerprint(_mk_state("auto"), thinking_enabled=True)
    fp_exact = openai_mod._policy_fingerprint(_mk_state("exact"), thinking_enabled=True)
    fp_q8 = openai_mod._policy_fingerprint(_mk_state("hc-q8"), thinking_enabled=True)
    fp_q4 = openai_mod._policy_fingerprint(_mk_state("hc-q4"), thinking_enabled=True)

    assert "attention_quant=exact" in fp_auto
    assert fp_auto == fp_exact
    assert "attention_quant=hc-q8" in fp_q8
    assert "attention_quant=hc-q4" in fp_q4
    assert len({fp_exact, fp_q8, fp_q4}) == 3

    # Older untagged persisted entries do not match tagged exact entries and are marked foreign.
    untagged_fp = ";".join(
        part for part in fp_exact.split(";") if not part.startswith("attention_quant=")
    )
    assert untagged_fp != fp_exact
    assert "attention_quant" in openai_mod._SERVER_LEVEL_POLICY_COMPONENTS
    parsed = parse_policy_fingerprint(fp_exact)
    sid = ServerIdentity(
        model_path="/models/qwen4-35b",
        draft_head_identity="draft-1",
        fingerprint_components={
            k: parsed.get(k) for k in openai_mod._SERVER_LEVEL_POLICY_COMPONENTS
        },
    )
    assert sid.is_foreign(
        model_path="/models/qwen4-35b",
        draft_head_identity="draft-1",
        policy_fingerprint=fp_q8,
    )
    assert sid.is_foreign(
        model_path="/models/qwen4-35b",
        draft_head_identity="draft-1",
        policy_fingerprint=untagged_fp,
    )
    assert not sid.is_foreign(
        model_path="/models/qwen4-35b",
        draft_head_identity="draft-1",
        policy_fingerprint=fp_exact,
    )

    # Profile digest also separates exact, hc-q8, and hc-q4 (and normalizes auto -> exact).
    d_auto = openai_mod._compute_server_profile_digest(
        model_path="/models/qwen4-35b",
        backend_id="qwen4_moe",
        compute_mode=ComputeMode.LOSSLESS,
        attention_quant="auto",
    )
    d_exact = openai_mod._compute_server_profile_digest(
        model_path="/models/qwen4-35b",
        backend_id="qwen4_moe",
        compute_mode=ComputeMode.LOSSLESS,
        attention_quant="exact",
    )
    d_q8 = openai_mod._compute_server_profile_digest(
        model_path="/models/qwen4-35b",
        backend_id="qwen4_moe",
        compute_mode=ComputeMode.LOSSLESS,
        attention_quant="hc-q8",
    )
    d_q4 = openai_mod._compute_server_profile_digest(
        model_path="/models/qwen4-35b",
        backend_id="qwen4_moe",
        compute_mode=ComputeMode.LOSSLESS,
        attention_quant="hc-q4",
    )
    assert d_auto == d_exact
    assert len({d_exact, d_q8, d_q4}) == 3

    # Bare MTPLX_ATTENTION_QUANT=hc-q8 without kernel flag enabled MUST report exact
    # (never collide with active --attention-quant hc-q8 KV fingerprint or digest).
    monkeypatch.setenv("MTPLX_ATTENTION_QUANT", "hc-q8")
    assert openai_mod._effective_attention_quant(_mk_state("auto").args) == "exact"
    fp_env_only = openai_mod._policy_fingerprint(_mk_state("auto"), thinking_enabled=True)
    assert fp_env_only == fp_exact
    assert fp_env_only != fp_q8
    d_env_only = openai_mod._compute_server_profile_digest(
        model_path="/models/qwen4-35b",
        backend_id="qwen4_moe",
        compute_mode=ComputeMode.LOSSLESS,
        attention_quant="auto",
    )
    assert d_env_only == d_exact
    assert d_env_only != d_q8

    # Server startup honors MTPLX_ATTENTION_QUANT=hc-q8 identically to --attention-quant hc-q8.
    monkeypatch.setattr(openai_mod, "_served_model_type_is_qwen3_5_moe", lambda _a: False)
    monkeypatch.setattr(openai_mod, "_served_model_type_is_qwen4_exp", lambda _a: False)
    monkeypatch.setattr(openai_mod, "_served_family_env_stamp", lambda _a: {})
    ov_env_q8 = openai_mod._server_runtime_env_overrides(
        SimpleNamespace(
            generation_mode="mtp",
            verify_strategy="capture_commit",
            scheduler_mode="serial",
            attention_quant="auto",
        ),
        {},
    )
    assert ov_env_q8["MTPLX_ATTENTION_QUANT"] == "hc-q8"
    assert ov_env_q8["MTPLX_QWEN4_HC_VERIFY_Q8"] == "1"
    monkeypatch.setenv("MTPLX_QWEN4_HC_VERIFY_Q8", "1")
    assert openai_mod._effective_attention_quant(_mk_state("auto").args) == "hc-q8"
    assert openai_mod._policy_fingerprint(_mk_state("auto"), thinking_enabled=True) == fp_q8
    monkeypatch.delenv("MTPLX_QWEN4_HC_VERIFY_Q8", raising=False)
    monkeypatch.delenv("MTPLX_ATTENTION_QUANT", raising=False)

    # Runtime proof showing Q8 declined forces exact even with --attention-quant hc-q8;
    # checkpoint-native 8b/g64 (zero requantization) stays exact under auto.
    declined_rt = SimpleNamespace(
        _mtplx_hc_verify_read_q8={"installed": False, "modules": 0, "prequantized_modules": 0}
    )
    assert openai_mod._effective_attention_quant(_mk_state("hc-q8").args, runtime=declined_rt) == "exact"
    prequant_rt = SimpleNamespace(
        _mtplx_hc_verify_read_q8={"installed": True, "modules": 40, "prequantized_modules": 40}
    )
    assert openai_mod._effective_attention_quant(_mk_state("auto").args, runtime=prequant_rt) == "exact"


# ---------------------------------------------------------------------------
# Finding 3: Slow SSE reader never blocks shared model thread by default
# ---------------------------------------------------------------------------


def test_f3_sse_stream_queue_default_nonblocking_isolates_slow_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MTPLX_SSE_BACKPRESSURE_TIMEOUT_S", raising=False)
    assert openai_mod.DEFAULT_SSE_BACKPRESSURE_TIMEOUT_S == 0.0
    assert openai_mod._default_sse_backpressure_timeout_s() == 0.0
    monkeypatch.setenv("MTPLX_SSE_BACKPRESSURE_TIMEOUT_S", "0")
    assert openai_mod._default_sse_backpressure_timeout_s() == 0.0

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        slow_cancel = openai_mod._AttributedCancelEvent()
        fast_cancel = openai_mod._AttributedCancelEvent()
        q_slow = openai_mod._LoopFedStreamQueue(loop, maxsize=2, cancel_event=slow_cancel)
        q_fast = openai_mod._LoopFedStreamQueue(loop, maxsize=4, cancel_event=fast_cancel)

        def _model_thread_emit() -> float:
            t0 = time.perf_counter()
            q_slow.put(("tokens", [1]))
            q_slow.put(("tokens", [2]))
            # Saturated slot must cancel immediately without blocking.
            q_slow.put(("tokens", [3]))
            q_slow.put(("tokens", [4]))
            # Healthy sibling stream still receives tokens right away.
            q_fast.put(("tokens", [99]))
            return time.perf_counter() - t0

        elapsed = await asyncio.to_thread(_model_thread_emit)
        assert elapsed < 0.25, f"model thread blocked for {elapsed:.3f}s on slow SSE reader"
        assert q_slow.backpressure_waits == 0
        assert q_slow.overflow_disconnects == 1
        assert q_slow.overflowed is True
        assert slow_cancel.is_set()
        assert slow_cancel.origin == "sse_backpressure_overflow"
        assert not fast_cancel.is_set()
        assert await q_fast.get(timeout=1.0) == ("tokens", [99])

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Finding 4: --speculation off resolves to AR and forwards --speculation
# ---------------------------------------------------------------------------


def test_f4_speculation_off_resolves_to_ar_and_forwards_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert public._generation_mode_from_args(SimpleNamespace(speculation="off")) == "ar"
    assert (
        public._generation_mode_from_args(
            SimpleNamespace(speculation="off", generation_mode="mtp")
        )
        == "ar"
    )
    parsed = openai_mod.parse_args(["--model", "fake-model", "--speculation", "off"])
    assert parsed.speculation == "off"
    assert parsed.generation_mode == "ar"

    model_dir = tmp_path / "pack"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForCausalLM"],
                "text_config": {
                    "model_type": "qwen4_moe",
                    "hidden_size": 64,
                    "num_hidden_layers": 1,
                    "vocab_size": 128,
                },
            }
        ),
        encoding="utf-8",
    )
    _write_safetensors_headers(model_dir / "model.safetensors", ["model.embed_tokens.weight"])

    rc = cli.main(
        ["serve", "--model", str(model_dir), "--speculation", "off", "--dry-run", "--json"]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    argv = [str(tok) for tok in payload["argv"]]
    assert payload["generation_mode"] == "ar"
    assert argv[argv.index("--generation-mode") + 1] == "ar"
    assert "--speculation" in argv
    assert argv[argv.index("--speculation") + 1] == "off"


# ---------------------------------------------------------------------------
# Finding 5: Occupied-port guard checks smode_runtime.speculation_active & realpath
# ---------------------------------------------------------------------------


def test_f5_occupied_port_guard_speculation_active_and_authoritative_realpath(
    tmp_path: Path,
) -> None:
    pack_a = tmp_path / "pack-a"
    pack_b = tmp_path / "pack-b"
    pack_a.mkdir()
    pack_b.mkdir()
    link_a = tmp_path / "pack-a-link"
    link_a.symlink_to(pack_a)

    # Reads smode_runtime.speculation_active.
    health_mtp = {
        "ok": True,
        "model": "shared-alias",
        "model_path": str(pack_a),
        "compute_mode": "lossless",
        "smode_runtime": {"speculation_active": "mtp"},
    }
    assert public._health_speculation_mode(health_mtp) == "mtp"

    # Explicit --speculation mismatch refuses attach.
    args_bd = SimpleNamespace(
        model=str(pack_a),
        model_id="shared-alias",
        speculation="block-drafter",
        _cli_flags={"model", "speculation"},
    )
    mm_spec = public._check_running_server_compatibility(
        args_bd, health_mtp, host="127.0.0.1", port=8000, runtime_model=str(pack_a)
    )
    assert mm_spec is not None
    assert "speculation" in mm_spec["mismatches"]

    # Missing actual speculation on /health MUST also refuse when caller explicitly requested one.
    health_unknown_spec = {
        "ok": True,
        "model": "shared-alias",
        "model_path": str(pack_a),
        "compute_mode": "lossless",
    }
    mm_unknown = public._check_running_server_compatibility(
        args_bd, health_unknown_spec, host="127.0.0.1", port=8000, runtime_model=str(pack_a)
    )
    assert mm_unknown is not None
    assert "speculation" in mm_unknown["mismatches"]

    # Two distinct local paths sharing identical --model-id MUST NOT attach!
    args_b = SimpleNamespace(
        model=str(pack_b),
        model_id="shared-alias",
        speculation="mtp",
        _cli_flags={"model", "model-id", "speculation"},
    )
    mm_path = public._check_running_server_compatibility(
        args_b, health_mtp, host="127.0.0.1", port=8000, runtime_model=str(pack_b)
    )
    assert mm_path is not None
    assert "model" in mm_path["mismatches"]

    # Symlink resolving to the same realpath attaches cleanly.
    args_link = SimpleNamespace(
        model=str(link_a),
        model_id="shared-alias",
        speculation="mtp",
        _cli_flags={"model", "model-id", "speculation"},
    )
    assert (
        public._check_running_server_compatibility(
            args_link, health_mtp, host="127.0.0.1", port=8000, runtime_model=str(link_a)
        )
        is None
    )

    # Explicit --attention-quant mismatch refuses attach (running hc-q8 vs requested exact).
    health_q8 = {
        "ok": True,
        "model": "shared-alias",
        "model_path": str(pack_a),
        "compute_mode": "lossless",
        "smode_runtime": {"speculation_active": "mtp", "attention_quant_active": "hc-q8"},
    }
    assert public._health_attention_quant_mode(health_q8) == "hc-q8"
    args_exact_attn = SimpleNamespace(
        model=str(pack_a),
        model_id="shared-alias",
        attention_quant="exact",
        _cli_flags={"model", "attention-quant"},
    )
    mm_attn = public._check_running_server_compatibility(
        args_exact_attn, health_q8, host="127.0.0.1", port=8000, runtime_model=str(pack_a)
    )
    assert mm_attn is not None
    assert "attention_quant" in mm_attn["mismatches"]
    assert mm_attn["actual_attention_quant"] == "hc-q8"
    assert mm_attn["requested_attention_quant"] == "exact"

    # Missing attention_quant_active refuses explicit non-auto --attention-quant.
    mm_attn_unknown = public._check_running_server_compatibility(
        args_exact_attn, health_mtp, host="127.0.0.1", port=8000, runtime_model=str(pack_a)
    )
    assert mm_attn_unknown is not None
    assert "attention_quant" in mm_attn_unknown["mismatches"]

    # Matching explicit --attention-quant or auto attaches cleanly.
    args_q8_match = SimpleNamespace(
        model=str(pack_a),
        model_id="shared-alias",
        attention_quant="hc-q8",
        _cli_flags={"model", "attention-quant"},
    )
    assert (
        public._check_running_server_compatibility(
            args_q8_match, health_q8, host="127.0.0.1", port=8000, runtime_model=str(pack_a)
        )
        is None
    )
    args_auto_attn = SimpleNamespace(
        model=str(pack_a),
        model_id="shared-alias",
        attention_quant="auto",
        _cli_flags={"model"},
    )
    assert (
        public._check_running_server_compatibility(
            args_auto_attn, health_q8, host="127.0.0.1", port=8000, runtime_model=str(pack_a)
        )
        is None
    )


# ---------------------------------------------------------------------------
# Finding 6: MTP verify-only receipt returns native_round_pct=None (not 100.0)
# ---------------------------------------------------------------------------


def test_f6_mtp_verify_only_native_round_pct_is_none_until_both_stages_observed() -> None:
    assert (
        openai_mod._honest_native_round_pct(
            draft_native_rounds=0,
            draft_total_rounds=0,
            verify_native_rounds=10,
            verify_total_rounds=10,
        )
        is None
    )
    # 0 draft observations + 0/10 verify returns None consistently with contracts.py.
    assert (
        openai_mod._honest_native_round_pct(
            draft_native_rounds=0,
            draft_total_rounds=0,
            verify_native_rounds=0,
            verify_total_rounds=10,
        )
        is None
    )
    # Pure AR reports verify_native_pct.
    assert (
        openai_mod._honest_native_round_pct(
            draft_native_rounds=0,
            draft_total_rounds=0,
            verify_native_rounds=9,
            verify_total_rounds=10,
            require_draft=False,
        )
        == 90.0
    )

    mtp_state = SimpleNamespace(
        compute_mode=ComputeMode.LOSSLESS,
        execution_profile_digest="d" * 64,
        args=SimpleNamespace(model="qwen4", generation_mode="mtp", load_mtp=True),
        runtime=SimpleNamespace(model_path="qwen4", backend_id="qwen4_moe", mtp_enabled=True),
        v3_scheduler=None,
    )
    req_mtp_verify_only = openai_mod._request_runtime_receipt_fields(
        stats={
            "generation_mode": "mtp",
            "verify_native_rounds": 10,
            "verify_total_rounds": 10,
        },
        prompt_tokens=16,
        cached_tokens=0,
        new_prefill_tokens=16,
        state=mtp_state,
    )
    assert req_mtp_verify_only["draft_native_pct"] is None
    assert req_mtp_verify_only["verify_native_pct"] == 100.0
    assert req_mtp_verify_only["native_round_pct"] is None
    assert req_mtp_verify_only["runtime_receipt"]["native_round_pct"] is None

    # Zero draft + 0/10 native verify must return None in BOTH typed RuntimeReceipt and HTTP receipt.
    zero_verify_stats = {
        "generation_mode": "mtp",
        "draft_native_rounds": 0,
        "draft_total_rounds": 0,
        "verify_native_rounds": 0,
        "verify_total_rounds": 10,
    }
    typed_zero = openai_mod.build_runtime_receipt(mtp_state, stats=zero_verify_stats)
    http_zero = openai_mod._request_runtime_receipt_fields(
        stats=zero_verify_stats,
        prompt_tokens=16,
        cached_tokens=0,
        new_prefill_tokens=16,
        state=mtp_state,
    )
    assert typed_zero.native_round_pct is None
    assert typed_zero.to_dict()["native_round_pct"] is None
    assert http_zero["native_round_pct"] is None
    assert http_zero["runtime_receipt"]["native_round_pct"] is None

    req_ar = openai_mod._request_runtime_receipt_fields(
        stats={
            "generation_mode": "ar",
            "verify_native_rounds": 9,
            "verify_total_rounds": 10,
        },
        prompt_tokens=16,
        cached_tokens=0,
        new_prefill_tokens=16,
        state=mtp_state,
    )
    assert req_ar["native_round_pct"] == 90.0


# ---------------------------------------------------------------------------
# Finding 7: Inline V3 scheduler peer-completion race avoids UnboundLocalError
# ---------------------------------------------------------------------------


def test_f7_inline_scheduler_peer_completion_has_no_unbound_local() -> None:
    """When a peer finishes fut before pump_lock is acquired, neither progressed nor slot is unbound."""
    src = Path(openai_mod.__file__).read_text(encoding="utf-8")
    anchor = "pump_lock = getattr(adapter, \"_inline_pump_lock\", None)"
    idx = src.index(anchor)
    snippet = src[idx : idx + 2200]
    assert "slot = None" in snippet
    assert "progressed = False" in snippet
    assert "if fut.done():\n                        break" in snippet
    assert "if slot is None:\n                slot = fut.result()" in snippet

    # Execute the exact loop logic with a future completed while pump_lock is held by a peer.
    fut: concurrent.futures.Future[str] = concurrent.futures.Future()
    pump_lock = threading.Lock()
    pump_lock.acquire()
    entered_wait = threading.Event()

    def _peer() -> None:
        entered_wait.wait(timeout=2.0)
        fut.set_result("completed-slot")
        pump_lock.release()

    t = threading.Thread(target=_peer, daemon=True)
    t.start()

    slot = None
    pumps = 0
    while not fut.done():
        entered_wait.set()
        if not pump_lock.acquire(timeout=0.05):
            continue
        progressed = False
        try:
            if fut.done():
                break
            pumps += 1
            progressed = True
        finally:
            pump_lock.release()
        if fut.done():
            break
        if not progressed:
            slot = fut.result(timeout=0.01)
            break
    if slot is None:
        slot = fut.result()
    t.join(timeout=2.0)
    assert slot == "completed-slot"
    assert pumps == 0


# ---------------------------------------------------------------------------
# Finding 8: Inkling mid-thinking stop repair on ordinary chat (stream + non-stream)
# ---------------------------------------------------------------------------


class _MiniInklingTokenizer:
    _MAP = {
        "<|end_message|>": [101],
        "<|message_model|>": [102],
        "<|content_text|>": [103],
        "<|content_thinking|>": [104],
    }
    eos_token_id = 999

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if text in self._MAP:
            return list(self._MAP[text])
        return [ord(ch) for ch in text]

    def decode(self, ids: list[int], **_kw: Any) -> str:
        rev = {v[0]: k for k, v in self._MAP.items()}
        return "".join(rev.get(int(t), chr(t) if 32 <= int(t) < 127 else "") for t in ids)


def test_f8_inkling_reasoning_split_and_ordinary_chat_nonstream_and_stream_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fastapi = pytest.importorskip("fastapi")
    del fastapi
    from fastapi.testclient import TestClient

    tok = _MiniInklingTokenizer()
    state = SimpleNamespace(
        args=SimpleNamespace(reasoning_parser=None),
        runtime=SimpleNamespace(backend_id="inkling2_loop", tokenizer=tok),
    )
    # Zero false positives on completed answers.
    assert openai_mod._split_reasoning_for_completion_repair(
        state,
        "<|content_thinking|>2+2 is 4.<|end_message|><|message_model|><|content_text|>4",
        prompt_ids=[1, 102, 104],
        thinking_enabled=True,
        is_inkling=True,
    ) == ("2+2 is 4.", "4")
    assert openai_mod._split_reasoning_for_completion_repair(
        state,
        "4",
        prompt_ids=[1, 102, 103],
        thinking_enabled=True,
        is_inkling=True,
    ) == ("", "4")
    # Reasoning-only stop detected cleanly.
    assert openai_mod._split_reasoning_for_completion_repair(
        state,
        "<|content_thinking|>working it out...",
        prompt_ids=[1, 102],
        thinking_enabled=True,
        is_inkling=True,
    ) == ("working it out...", "")
    assert openai_mod._split_reasoning_for_completion_repair(
        state,
        "working it out...",
        prompt_ids=[1, 102, 104],
        thinking_enabled=True,
        is_inkling=True,
    ) == ("working it out...", "")

    # End-to-end non-streaming + streaming ordinary chat (no tools) through create_app.
    from test_server_openai import _fake_streaming_session_state

    app_state = _fake_streaming_session_state()
    app_state.runtime.backend_id = "inkling2_loop"
    app_state.runtime.tokenizer = tok
    app_state.args.stream_interval = 1
    app_state.args.stats_footer = False
    monkeypatch.setattr(
        openai_mod,
        "_render_chat_prompt_ids",
        lambda *_a, **_k: ([1, 102, 104], "prompt"),
        raising=False,
    )

    calls: list[dict[str, Any]] = []
    scripted = [
        ("<|content_thinking|>Let me think", [104, 65, 66, 999], "stop"),
        ("42", [52, 50], "stop"),
    ]

    def _fake_dispatch(_state: Any, prompt_ids: list[int], **kwargs: Any) -> dict[str, Any]:
        idx = len(calls)
        text, tokens, finish = scripted[idx]
        calls.append(
            {
                "prompt_ids": list(prompt_ids),
                "batch_key": kwargs.get("batch_key"),
                "max_tokens": kwargs.get("max_tokens"),
            }
        )
        cb = kwargs.get("token_callback")
        if cb is not None:
            cb(tokens)
        return {
            "text": text,
            "tokens": tokens,
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(tokens),
            "finish_reason": finish,
            "generation_mode": "mtp",
            "stats": {"decode_tok_s": 50.0, "generation_mode": "mtp"},
        }

    monkeypatch.setattr(openai_mod, "_run_generation_dispatched", _fake_dispatch)
    monkeypatch.setattr(openai_mod, "_encode_prompt_for_request", lambda *_a, **_k: [1, 102, 104], raising=False)
    # Build direct non-streaming + streaming calls via FastAPI TestClient.
    client = TestClient(openai_mod.create_app(app_state))
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": app_state.model_id,
            "messages": [{"role": "user", "content": "What is 6*7?"}],
            "stream": False,
            "enable_thinking": True,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert len(calls) == 2
    assert calls[1]["batch_key"] == "chat.nonstream.reasoning_completion_repair"
    assert calls[1]["prompt_ids"][-3:] == [101, 102, 103]
    msg = body["choices"][0]["message"]
    assert msg["content"] == "42"
    assert msg.get("reasoning_content") == "Let me think"

    # Streaming ordinary chat (no tools) repairs too.
    calls.clear()
    sresp = client.post(
        "/v1/chat/completions",
        json={
            "model": app_state.model_id,
            "messages": [{"role": "user", "content": "What is 6*7?"}],
            "stream": True,
            "enable_thinking": True,
        },
    )
    assert sresp.status_code == 200, sresp.text
    assert len(calls) == 2
    assert calls[1]["batch_key"] == "chat.stream.reasoning_completion_repair"
    assert calls[1]["prompt_ids"][-3:] == [101, 102, 103]

    # Completed ordinary chat answer does NOT trigger repair (0 false positives).
    calls.clear()
    scripted_ok = [
        (
            "<|content_thinking|>6*7 is 42<|end_message|><|message_model|><|content_text|>42",
            [104, 65, 101, 102, 103, 52, 50],
            "stop",
        )
    ]
    scripted[:] = scripted_ok
    resp_ok = client.post(
        "/v1/chat/completions",
        json={
            "model": app_state.model_id,
            "messages": [{"role": "user", "content": "What is 6*7?"}],
            "stream": False,
            "enable_thinking": True,
        },
    )
    assert resp_ok.status_code == 200
    assert len(calls) == 1

    # max_tokens=8 with 4-token pass 1 caps pass 2 to max_tokens=4 AND reports total=8 in both modes.
    scripted[:] = [
        ("<|content_thinking|>Wait", [104, 87, 97, 999], "stop"),
        ("42ok", [52, 50, 111, 107], "length"),
    ]
    calls.clear()
    resp_cap = client.post(
        "/v1/chat/completions",
        json={
            "model": app_state.model_id,
            "messages": [{"role": "user", "content": "What is 6*7?"}],
            "stream": False,
            "max_tokens": 8,
            "enable_thinking": True,
        },
    )
    assert resp_cap.status_code == 200, resp_cap.text
    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 8
    assert calls[1]["max_tokens"] == 4
    cap_usage = resp_cap.json()["usage"]
    assert cap_usage["prompt_tokens"] == len(calls[0]["prompt_ids"])
    assert cap_usage["completion_tokens"] == 8
    assert cap_usage["total_tokens"] == len(calls[0]["prompt_ids"]) + 8

    calls.clear()
    sresp_cap = client.post(
        "/v1/chat/completions",
        json={
            "model": app_state.model_id,
            "messages": [{"role": "user", "content": "What is 6*7?"}],
            "stream": True,
            "max_tokens": 8,
            "enable_thinking": True,
        },
    )
    assert sresp_cap.status_code == 200, sresp_cap.text
    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 8
    assert calls[1]["max_tokens"] == 4
    stream_events = [
        json.loads(line[6:])
        for line in sresp_cap.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    final_usage = [ev["usage"] for ev in stream_events if ev.get("usage")]
    assert final_usage
    assert final_usage[-1]["prompt_tokens"] == len(calls[0]["prompt_ids"])
    assert final_usage[-1]["completion_tokens"] == 8
    assert final_usage[-1]["total_tokens"] == len(calls[0]["prompt_ids"]) + 8

    # When pass 1 already consumes max_tokens (4 >= 4), skip repair entirely.
    calls.clear()
    resp_exhausted = client.post(
        "/v1/chat/completions",
        json={
            "model": app_state.model_id,
            "messages": [{"role": "user", "content": "What is 6*7?"}],
            "stream": False,
            "max_tokens": 4,
            "enable_thinking": True,
        },
    )
    assert resp_exhausted.status_code == 200, resp_exhausted.text
    assert len(calls) == 1
    assert resp_exhausted.json()["usage"]["completion_tokens"] == 4


# ---------------------------------------------------------------------------
# Finding 9: Request receipt reports actual executed drafter & decline reason
# ---------------------------------------------------------------------------


def test_f9_request_receipt_reports_executed_drafter_and_decline_reason() -> None:
    bd_state = SimpleNamespace(
        compute_mode=ComputeMode.SMODE_STANDARD,
        execution_profile_digest="e" * 64,
        args=SimpleNamespace(
            model="qwen4",
            generation_mode="mtp",
            load_mtp=True,
            speculation="block-drafter",
        ),
        runtime=SimpleNamespace(
            model_path="qwen4",
            backend_id="qwen4_moe",
            mtp_enabled=True,
            block_drafter=object(),
        ),
        v3_scheduler=None,
    )
    # Structured output bypassed block-drafter -> mtp.
    rec = openai_mod._request_runtime_receipt_fields(
        stats={
            "generation_mode": "mtp",
            "executed_speculation_mode": "mtp",
            "speculation_decline_reason": "structured_output_constraint",
            "draft_native_rounds": 4,
            "draft_total_rounds": 4,
            "verify_native_rounds": 4,
            "verify_total_rounds": 4,
        },
        prompt_tokens=20,
        cached_tokens=0,
        new_prefill_tokens=20,
        state=bd_state,
    )
    assert rec["smode_runtime"]["speculation_active"] == "mtp"
    assert rec["smode_runtime"]["speculation_configured"] == "block-drafter"
    assert rec["smode_runtime"]["speculation_executed"] == "mtp"
    assert rec["smode_runtime"]["speculation_decline_reason"] == "structured_output_constraint"
    assert rec["executed_speculation_mode"] == "mtp"
    assert rec["speculation_decline_reason"] == "structured_output_constraint"
    assert rec["runtime_receipt"]["smode_runtime"]["speculation_active"] == "mtp"

    # Bypassed to AR (off) via generation_mode="ar" + decline reason.
    rec_ar = openai_mod._request_runtime_receipt_fields(
        stats={
            "generation_mode": "ar",
            "block_drafter_decline_reason": "logprobs_requested",
            "verify_native_rounds": 5,
            "verify_total_rounds": 5,
        },
        prompt_tokens=20,
        cached_tokens=0,
        new_prefill_tokens=20,
        state=bd_state,
    )
    assert rec_ar["smode_runtime"]["speculation_active"] == "off"
    assert rec_ar["speculation_decline_reason"] == "logprobs_requested"
    assert rec_ar["native_round_pct"] == 100.0

    # Inkling dflash2_tree_verify / dspark in inkling_draft_sampling.drafter map cleanly in receipt & /health.
    inkling_state = SimpleNamespace(
        compute_mode=ComputeMode.SMODE_STANDARD,
        execution_profile_digest="f" * 64,
        args=SimpleNamespace(model="inkling", generation_mode="mtp", load_mtp=True, speculation="auto"),
        runtime=SimpleNamespace(
            model_path="inkling",
            backend_id="inkling2_loop",
            mtp_enabled=True,
            dflash2=object(),
            dflash2_status={"enabled": True, "requested": True, "selected_drafter": "dflash2"},
        ),
        v3_scheduler=None,
    )
    health_df2 = openai_mod._runtime_receipt_health_fields(inkling_state)
    assert health_df2["smode_runtime"]["speculation_active"] == "block-drafter"

    inkling_lossless_state = SimpleNamespace(
        compute_mode=ComputeMode.LOSSLESS,
        execution_profile_digest="f" * 64,
        args=SimpleNamespace(model="inkling", generation_mode="mtp", load_mtp=True, speculation="auto"),
        runtime=SimpleNamespace(model_path="inkling", backend_id="inkling2_loop", mtp_enabled=True),
        v3_scheduler=None,
        last_metrics=[{"inkling_draft_sampling": {"drafter": "dflash2_tree_verify"}}],
    )
    health_from_last = openai_mod._runtime_receipt_health_fields(inkling_lossless_state)
    assert health_from_last["smode_runtime"]["speculation_active"] == "block-drafter"

    rec_df2 = openai_mod._request_runtime_receipt_fields(
        stats={
            "generation_mode": "mtp",
            "inkling_draft_sampling": {"drafter": "dflash2_tree_verify"},
            "draft_native_rounds": 3,
            "draft_total_rounds": 3,
            "verify_native_rounds": 3,
            "verify_total_rounds": 3,
        },
        prompt_tokens=16,
        cached_tokens=0,
        new_prefill_tokens=16,
        state=SimpleNamespace(
            compute_mode=ComputeMode.LOSSLESS,
            execution_profile_digest="f" * 64,
            args=SimpleNamespace(model="inkling", generation_mode="mtp", load_mtp=True, speculation="auto"),
            runtime=SimpleNamespace(model_path="inkling", backend_id="inkling2_loop", mtp_enabled=True),
            v3_scheduler=None,
        ),
    )
    assert rec_df2["smode_runtime"]["speculation_active"] == "block-drafter"
    assert rec_df2["runtime_receipt"]["smode_runtime"]["speculation_active"] == "block-drafter"

    rec_dspark = openai_mod._request_runtime_receipt_fields(
        stats={
            "generation_mode": "mtp",
            "inkling_draft_sampling": {"drafter": "dspark_v1"},
            "draft_native_rounds": 2,
            "draft_total_rounds": 2,
            "verify_native_rounds": 2,
            "verify_total_rounds": 2,
        },
        prompt_tokens=16,
        cached_tokens=0,
        new_prefill_tokens=16,
        state=inkling_state,
    )
    assert rec_dspark["smode_runtime"]["speculation_active"] == "mtp"
    assert rec_dspark["smode_runtime"]["speculation_configured"] == "block-drafter"
    assert rec_dspark["executed_speculation_mode"] == "mtp"


# ---------------------------------------------------------------------------
# Finding 10: Atomic sibling staging & swap for drafter and trunk updates
# ---------------------------------------------------------------------------


def test_f10_atomic_drafter_and_trunk_updates_never_mix_revisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Updates try a broken download again after 1, 2, 4 ... 30 s: 100 s of waiting, nothing of it looked at here.
    monkeypatch.setattr(hf_loader, "_compute_retry_delay_s", lambda *_a, **_k: 0.0)
    monkeypatch.setattr(
        hf_loader.shutil, "disk_usage", lambda _r: SimpleNamespace(free=100 * 1024**3)
    )

    # A. Drafter (pull_optional_component): fail after config.json, before weights -> old intact!
    drafter = tmp_path / "pack" / "drafter"
    drafter.mkdir(parents=True)
    old_cfg = b'{"ver": 1}'
    old_wt = b"old-weights-v1"
    (drafter / "config.json").write_bytes(old_cfg)
    (drafter / "model.safetensors").write_bytes(old_wt)

    new_cfg = b'{"ver": 2, "resized": true}'
    _wt_payload = b"new-weights-version-2-much-longer"
    _wt_hdr = json.dumps(
        {
            "w": {
                "dtype": "U8",
                "shape": [len(_wt_payload)],
                "data_offsets": [0, len(_wt_payload)],
            }
        }
    ).encode("utf-8")
    new_wt = struct.pack("<Q", len(_wt_hdr)) + _wt_hdr + _wt_payload
    d_meta = {
        "config.json": {"size": len(new_cfg), "sha256": hashlib.sha256(new_cfg).hexdigest()},
        "model.safetensors": {"size": len(new_wt), "sha256": hashlib.sha256(new_wt).hexdigest()},
    }

    def _fail_on_weights(filename: str, url: str, _hdrs: dict[str, str]):
        if filename == "config.json":
            return _FakeStreamResponse(chunks=[new_cfg], url=url)
        return _FakeStreamResponse(chunks=[new_wt[:5], TimeoutError("drop")], url=url)

    _install_hub_mock(monkeypatch, files_meta=d_meta, handler=_fail_on_weights, sha="b" * 40)
    with pytest.raises(hf_loader.PullTransferError):
        hf_loader.pull_optional_component(
            "incoai/Inkling-2-Mini-DFlash2",
            destination=drafter,
            max_retries=0,
        )
    # Live drafter MUST still have old config + old weights together.
    assert (drafter / "config.json").read_bytes() == old_cfg
    assert (drafter / "model.safetensors").read_bytes() == old_wt

    # Now succeed -> swaps complete v2 atomically.
    def _succeed_drafter(filename: str, url: str, hdrs: dict[str, str]):
        if filename == "config.json":
            return _FakeStreamResponse(chunks=[new_cfg], url=url)
        if hdrs.get("Range") == "bytes=5-":
            return _FakeStreamResponse(
                status_code=206,
                headers={"Content-Range": f"bytes 5-{len(new_wt) - 1}/{len(new_wt)}"},
                chunks=[new_wt[5:]],
                url=url,
            )
        return _FakeStreamResponse(chunks=[new_wt], url=url)

    _install_hub_mock(monkeypatch, files_meta=d_meta, handler=_succeed_drafter, sha="b" * 40)
    res_d = hf_loader.pull_optional_component(
        "incoai/Inkling-2-Mini-DFlash2",
        destination=drafter,
        max_retries=0,
    )
    assert res_d["path"] == str(drafter)
    assert (drafter / "config.json").read_bytes() == new_cfg
    assert (drafter / "model.safetensors").read_bytes() == new_wt

    # B. Trunk (update_cached_model): fail after resized config + shard-1, before shard-2!
    cache = tmp_path / "cache"
    cache.mkdir()
    trunk = cache / "owner--trunk"
    trunk.mkdir()
    c_old = b'{"v":1}'
    s1_old = b"shard1-v1"
    s2_old = b"shard2-v1"
    idx_old = json.dumps(
        {
            "weight_map": {
                "a": "model-00001-of-00002.safetensors",
                "b": "model-00002-of-00002.safetensors",
            }
        }
    ).encode("utf-8")
    (trunk / "config.json").write_bytes(c_old)
    (trunk / "model.safetensors.index.json").write_bytes(idx_old)
    (trunk / "model-00001-of-00002.safetensors").write_bytes(s1_old)
    (trunk / "model-00002-of-00002.safetensors").write_bytes(s2_old)
    # Local optional drafter subdir should survive trunk updates untouched.
    (trunk / "drafter").mkdir()
    (trunk / "drafter" / "model.safetensors").write_bytes(b"keep-me")
    (trunk / hf_loader.SOURCE_MARKER_FILE).write_text(
        json.dumps(
            {
                "repo_id": "owner/trunk",
                "resolved_sha": "1" * 40,
                "files": {
                    "config.json": {"size": len(c_old), "sha256": hashlib.sha256(c_old).hexdigest()},
                    "model.safetensors.index.json": {"size": len(idx_old), "sha256": hashlib.sha256(idx_old).hexdigest()},
                    "model-00001-of-00002.safetensors": {"size": len(s1_old), "sha256": hashlib.sha256(s1_old).hexdigest()},
                    "model-00002-of-00002.safetensors": {"size": len(s2_old), "sha256": hashlib.sha256(s2_old).hexdigest()},
                },
            }
        ),
        encoding="utf-8",
    )

    c_new = b'{"v":2,"extra":"x"}'
    s1_new = b"shard1-v2-resized"
    s2_new = b"shard2-v2-resized"
    t_meta = {
        "config.json": {"size": len(c_new), "sha256": hashlib.sha256(c_new).hexdigest()},
        "model.safetensors.index.json": {"size": len(idx_old), "sha256": hashlib.sha256(idx_old).hexdigest()},
        "model-00001-of-00002.safetensors": {"size": len(s1_new), "sha256": hashlib.sha256(s1_new).hexdigest()},
        "model-00002-of-00002.safetensors": {"size": len(s2_new), "sha256": hashlib.sha256(s2_new).hexdigest()},
    }

    def _fail_shard2(filename: str, url: str, _hdrs: dict[str, str]):
        if filename == "config.json":
            return _FakeStreamResponse(chunks=[c_new], url=url)
        if filename == "model-00001-of-00002.safetensors":
            return _FakeStreamResponse(chunks=[s1_new], url=url)
        return _FakeStreamResponse(chunks=[s2_new[:4], TimeoutError("mid-shard2")], url=url)

    _install_hub_mock(monkeypatch, files_meta=t_meta, handler=_fail_shard2, sha="2" * 40)
    manifest = {"schema": 1, "models": {"owner/trunk": {"revision": "2" * 40}}}
    with pytest.raises(hf_loader.PullTransferError):
        model_updates.update_cached_model(
            "owner/trunk",
            cache_dir=cache,
            manifest=manifest,
            progress_callback=lambda _e: None,
        )
    # Live trunk MUST still hold complete v1 (zero mixed resized shards or new config!).
    assert (trunk / "config.json").read_bytes() == c_old
    assert (trunk / "model-00001-of-00002.safetensors").read_bytes() == s1_old
    assert (trunk / "model-00002-of-00002.safetensors").read_bytes() == s2_old

    def _succeed_trunk(filename: str, url: str, hdrs: dict[str, str]):
        data = {
            "config.json": c_new,
            "model-00001-of-00002.safetensors": s1_new,
            "model-00002-of-00002.safetensors": s2_new,
        }[filename]
        if hdrs.get("Range") == "bytes=4-":
            return _FakeStreamResponse(
                status_code=206,
                headers={"Content-Range": f"bytes 4-{len(data) - 1}/{len(data)}"},
                chunks=[data[4:]],
                url=url,
            )
        return _FakeStreamResponse(chunks=[data], url=url)

    _install_hub_mock(monkeypatch, files_meta=t_meta, handler=_succeed_trunk, sha="2" * 40)
    res_t = model_updates.update_cached_model(
        "owner/trunk",
        cache_dir=cache,
        manifest=manifest,
        progress_callback=lambda _e: None,
    )
    assert res_t["path"] == str(trunk)
    assert (trunk / "config.json").read_bytes() == c_new
    assert (trunk / "model-00001-of-00002.safetensors").read_bytes() == s1_new
    assert (trunk / "model-00002-of-00002.safetensors").read_bytes() == s2_new
    assert (trunk / "drafter" / "model.safetensors").read_bytes() == b"keep-me"

    # C. Failed post-pull verification/swap MUST NOT emit premature `complete` event.
    events_fail: list[dict[str, Any]] = []
    c_v3 = b'{"v":3}'
    v3_meta = {
        "config.json": {"size": len(c_v3), "sha256": hashlib.sha256(c_v3).hexdigest()},
        "model.safetensors.index.json": {"size": len(idx_old), "sha256": hashlib.sha256(idx_old).hexdigest()},
        "model-00001-of-00002.safetensors": {"size": len(s1_new), "sha256": hashlib.sha256(s1_new).hexdigest()},
        "model-00002-of-00002.safetensors": {"size": len(s2_new), "sha256": hashlib.sha256(s2_new).hexdigest()},
    }
    _install_hub_mock(
        monkeypatch,
        files_meta=v3_meta,
        handler=lambda fn, url, _h: _FakeStreamResponse(
            chunks=[{"config.json": c_v3, "model.safetensors.index.json": idx_old, "model-00001-of-00002.safetensors": s1_new, "model-00002-of-00002.safetensors": s2_new}[fn]],
            url=url,
        ),
        sha="3" * 40,
    )
    real_swap = model_updates._atomic_swap_directory
    monkeypatch.setattr(
        model_updates,
        "_atomic_swap_directory",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("simulated swap failure")),
    )
    with pytest.raises(OSError, match="simulated swap failure"):
        model_updates.update_cached_model(
            "owner/trunk",
            cache_dir=cache,
            manifest={"schema": 1, "models": {"owner/trunk": {"revision": "3" * 40}}},
            progress_callback=events_fail.append,
        )
    assert not any(ev.get("event") == "complete" for ev in events_fail)
    monkeypatch.setattr(model_updates, "_atomic_swap_directory", real_swap)

    # D. Retry with --installed-path recovers interrupted swap when only backup dir exists.
    backup = cache / f".{trunk.name}.update-backup"
    trunk.rename(backup)
    assert not trunk.exists()
    events_ok: list[dict[str, Any]] = []
    res_rec = model_updates.update_cached_model(
        "owner/trunk",
        cache_dir=cache,
        destination_path=trunk,
        manifest={"schema": 1, "models": {"owner/trunk": {"revision": "3" * 40}}},
        progress_callback=events_ok.append,
    )
    assert res_rec["path"] == str(trunk)
    assert (trunk / "config.json").read_bytes() == c_v3
    assert any(ev.get("event") == "complete" and ev.get("path") == str(trunk) for ev in events_ok)

    # E. Concurrent pull_optional_component installs isolate staging dirs without clobbering or deadlock.
    conc_dest = tmp_path / "pack_conc" / "drafter"
    conc_dest.parent.mkdir(parents=True)
    barrier = threading.Barrier(2, timeout=5.0)
    seen_stages: list[Path] = []
    stage_lock = threading.Lock()
    real_dl_snap = hf_loader._download_snapshot_with_structured_progress

    def _sync_dl_snap(**kwargs: Any):
        stage_dir = Path(kwargs["destination"])
        with stage_lock:
            seen_stages.append(stage_dir)
        barrier.wait()
        return real_dl_snap(**kwargs)

    monkeypatch.setattr(hf_loader, "_download_snapshot_with_structured_progress", _sync_dl_snap)
    _install_hub_mock(
        monkeypatch,
        files_meta=d_meta,
        handler=lambda fn, url, _h: _FakeStreamResponse(
            chunks=[new_cfg if fn == "config.json" else new_wt], url=url
        ),
        sha="b" * 40,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [
            pool.submit(
                hf_loader.pull_optional_component,
                "incoai/Inkling-2-Mini-DFlash2",
                destination=conc_dest,
                max_retries=0,
            )
            for _ in range(2)
        ]
        results = [f.result(timeout=10.0) for f in futs]
    assert len(seen_stages) == 2
    assert seen_stages[0] != seen_stages[1]
    assert all(r["path"] == str(conc_dest) for r in results)
    assert (conc_dest / "config.json").read_bytes() == new_cfg
    assert (conc_dest / "model.safetensors").read_bytes() == new_wt


# ---------------------------------------------------------------------------
# Finding 11: Accept legitimate HF cache blob symlinks on READ; reject writes/escapes
# ---------------------------------------------------------------------------


def test_f11_hf_cache_blob_symlinks_allowed_on_read_only(tmp_path: Path) -> None:
    repo_cache = tmp_path / "models--owner--pack"
    blobs = repo_cache / "blobs"
    snap = repo_cache / "snapshots" / ("a" * 40)
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)

    cfg_blob = blobs / "blob_cfg"
    wt_blob = blobs / "blob_wt"
    cfg_blob.write_bytes(b'{"model_type":"qwen4"}')
    wt_blob.write_bytes(b"weights123")
    (snap / "config.json").symlink_to("../../blobs/blob_cfg")
    (snap / "model.safetensors").symlink_to("../../blobs/blob_wt")
    marker = {
        "files": {
            "config.json": {"size": cfg_blob.stat().st_size},
            "model.safetensors": {"size": wt_blob.stat().st_size},
        }
    }

    res = hf_loader.inspect_required_pack_files(snap, marker=marker)
    assert res["ok"] is True, res
    assert (
        hf_loader.manifest_bytes_on_disk(
            snap,
            [
                hf_loader.RepoFile("config.json", cfg_blob.stat().st_size),
                hf_loader.RepoFile("model.safetensors", wt_blob.stat().st_size),
            ],
        )
        == cfg_blob.stat().st_size + wt_blob.stat().st_size
    )

    # Write-target symlink protection remains strict by default!
    with pytest.raises(RuntimeError, match="unsafe symlink"):
        hf_loader._safe_destination_for_repo_file(
            snap, hf_loader.RepoFile("config.json", None)
        )

    # Symlink escaping blobs/ MUST still be rejected even on read!
    outside = tmp_path / "secret.txt"
    outside.write_text("nope", encoding="utf-8")
    (snap / "escape.json").symlink_to(outside)
    res_esc = hf_loader.inspect_required_pack_files(
        snap, marker={"files": {"escape.json": {"size": 4}}}
    )
    assert res_esc["ok"] is False
    assert "escape.json" in res_esc["missing_files"]

    # Non-HF-cache directory symlinks MUST still be rejected on read!
    plain = tmp_path / "plain-pack"
    plain.mkdir()
    (plain / "config.json").symlink_to(outside)
    assert hf_loader.inspect_required_pack_files(plain)["ok"] is False

    # Subdirectory (e.g. Gemma 4 target/) symlinks into the SAME repo's blobs/ validate cleanly.
    gemma_repo = tmp_path / "models--owner--gemma4"
    gemma_blobs = gemma_repo / "blobs"
    gemma_snap = gemma_repo / "snapshots" / ("d" * 40)
    gemma_target = gemma_snap / "target"
    gemma_asst = gemma_snap / "assistant"
    gemma_blobs.mkdir(parents=True)
    gemma_target.mkdir(parents=True)
    gemma_asst.mkdir(parents=True)
    t_cfg_blob = gemma_blobs / "blob_t_cfg"
    t_wt_blob = gemma_blobs / "blob_t_wt"
    a_cfg_blob = gemma_blobs / "blob_a_cfg"
    a_wt_blob = gemma_blobs / "blob_a_wt"
    t_cfg_blob.write_bytes(b'{"model_type":"gemma4"}')
    t_wt_blob.write_bytes(b"target-weights")
    a_cfg_blob.write_bytes(b'{"model_type":"gemma4_assistant"}')
    a_wt_blob.write_bytes(b"asst-weights")
    (gemma_target / "config.json").symlink_to("../../../blobs/blob_t_cfg")
    (gemma_target / "model.safetensors").symlink_to("../../../blobs/blob_t_wt")
    (gemma_asst / "config.json").symlink_to("../../../blobs/blob_a_cfg")
    (gemma_asst / "model.safetensors").symlink_to("../../../blobs/blob_a_wt")
    (gemma_snap / "mtplx_pair.json").write_text(
        json.dumps({"format_version": 1, "layout": {"target": "target", "assistant": "assistant"}}),
        encoding="utf-8",
    )
    assert hf_loader.inspect_required_pack_files(gemma_target)["ok"] is True
    assert hf_loader.inspect_required_pack_files(gemma_snap)["ok"] is True

    # Cross-repo blobs/ symlink from target/ MUST still be rejected.
    (gemma_target / "cross.json").symlink_to(cfg_blob)
    res_cross = hf_loader.inspect_required_pack_files(
        gemma_target, marker={"files": {"cross.json": {"size": cfg_blob.stat().st_size}}}
    )
    assert res_cross["ok"] is False
    assert "cross.json" in res_cross["missing_files"]


# ---------------------------------------------------------------------------
# Finding 12: Resumed HTTP 206 parses Content-Range total & verifies Git blob SHA
# ---------------------------------------------------------------------------


def test_f12_resumed_206_without_manifest_size_rejects_truncated_and_checks_git_sha(
    tmp_path: Path,
) -> None:
    payload = b"0123456789AB"  # 12 bytes
    dest = tmp_path / "dest"
    dest.mkdir()
    partial = dest / "config.json.incomplete"
    partial.write_bytes(payload[:4])

    seen_ranges: list[str | None] = []

    class _Session:
        def get(self, url: str, headers: dict[str, str] | None = None, **_kw: Any):
            rng = (headers or {}).get("Range")
            seen_ranges.append(rng)
            if rng == "bytes=4-":
                # Server only returns bytes 4..7 of 12! Must NOT publish 8-byte file.
                return _FakeStreamResponse(
                    status_code=206,
                    headers={"Content-Range": "bytes 4-7/12"},
                    chunks=[payload[4:8]],
                    url=url,
                )
            if rng == "bytes=8-":
                return _FakeStreamResponse(
                    status_code=206,
                    headers={"Content-Range": "bytes 8-11/12"},
                    chunks=[payload[8:12]],
                    url=url,
                )
            raise AssertionError(f"unexpected Range={rng!r}")

    repo_file = hf_loader.RepoFile(
        path="config.json",
        size_bytes=None,
        blob_id=_git_blob_sha1(payload),
        sha256=None,
    )
    hf_loader._download_repo_file(
        repo_file,
        repo_id="owner/repo",
        revision="main",
        destination=dest,
        session=_Session(),
        hf_hub_url=lambda repo_id, filename, revision=None: f"https://h/{repo_id}/{filename}",
        build_hf_headers=lambda **_k: {},
        hf_raise_for_status=lambda _r: None,
        callback=None,
        total_bytes=None,
        started_at=0.0,
        progress_interval_s=1.0,
        last_emit_at=0.0,
        last_emit_size=0,
        max_retries=2,
        sleep_fn=lambda _s: None,
    )
    assert seen_ranges == ["bytes=4-", "bytes=8-"]
    assert (dest / "config.json").read_bytes() == payload

    # Corrupt Git blob SHA-1 MUST fail verification and discard partial!
    dest_bad = tmp_path / "dest_bad"
    dest_bad.mkdir()

    class _BadSession:
        def get(self, url: str, **_kw: Any):
            return _FakeStreamResponse(status_code=200, chunks=[b"tampered!"], url=url)

    bad_file = hf_loader.RepoFile(
        path="config.json",
        size_bytes=None,
        blob_id=_git_blob_sha1(b"expected!"),
        sha256=None,
    )
    with pytest.raises(hf_loader.PullTransferError, match="Git blob digest"):
        hf_loader._download_repo_file(
            bad_file,
            repo_id="owner/repo",
            revision="main",
            destination=dest_bad,
            session=_BadSession(),
            hf_hub_url=lambda repo_id, filename, revision=None: f"https://h/{repo_id}/{filename}",
            build_hf_headers=lambda **_k: {},
            hf_raise_for_status=lambda _r: None,
            callback=None,
            total_bytes=None,
            started_at=0.0,
            progress_interval_s=1.0,
            last_emit_at=0.0,
            last_emit_size=0,
            max_retries=0,
            sleep_fn=lambda _s: None,
        )
    assert not (dest_bad / "config.json").exists()
    assert not (dest_bad / "config.json.incomplete").exists()

    # Aria2 download path also enforces Git blob SHA-1 before renaming.
    from mtplx import aria2_downloader

    orig_run_aria2 = aria2_downloader.run_aria2_downloads
    dest_a2_bad = tmp_path / "dest_a2_bad"
    dest_a2_bad.mkdir()

    def _aria2_tampered(downloads: Any, **_kw: Any) -> None:
        for dl in downloads:
            dl.output.write_bytes(b"tampered!")
            dl.output.with_name(dl.output.name + ".aria2").write_bytes(b"ctl")

    aria2_downloader.run_aria2_downloads = _aria2_tampered  # type: ignore[assignment]
    try:
        with pytest.raises(hf_loader.PullTransferError, match="Git blob digest"):
            hf_loader._download_repo_files_with_aria2(
                [bad_file],
                executable="aria2c",
                repo_id="owner/repo",
                revision="main",
                destination=dest_a2_bad,
                hf_hub_url=lambda repo_id, filename, revision=None: f"https://h/{repo_id}/{filename}",
                build_hf_headers=lambda **_k: {},
                token=None,
                callback=None,
                total_bytes=None,
                started_at=0.0,
                progress_interval_s=1.0,
                last_emit_at=0.0,
                last_emit_size=0,
            )
    finally:
        aria2_downloader.run_aria2_downloads = orig_run_aria2  # type: ignore[assignment]
    assert not (dest_a2_bad / "config.json").exists()
    assert not (dest_a2_bad / "config.json.incomplete").exists()
    assert not (dest_a2_bad / "config.json.incomplete.aria2").exists()

    dest_a2_ok = tmp_path / "dest_a2_ok"
    dest_a2_ok.mkdir()

    def _aria2_good(downloads: Any, **_kw: Any) -> None:
        for dl in downloads:
            dl.output.write_bytes(payload)

    aria2_downloader.run_aria2_downloads = _aria2_good  # type: ignore[assignment]
    try:
        hf_loader._download_repo_files_with_aria2(
            [repo_file],
            executable="aria2c",
            repo_id="owner/repo",
            revision="main",
            destination=dest_a2_ok,
            hf_hub_url=lambda repo_id, filename, revision=None: f"https://h/{repo_id}/{filename}",
            build_hf_headers=lambda **_k: {},
            token=None,
            callback=None,
            total_bytes=len(payload),
            started_at=0.0,
            progress_interval_s=1.0,
            last_emit_at=0.0,
            last_emit_size=0,
        )
    finally:
        aria2_downloader.run_aria2_downloads = orig_run_aria2  # type: ignore[assignment]
    assert (dest_a2_ok / "config.json").read_bytes() == payload


# ---------------------------------------------------------------------------
# Finding 13: N-gram multi-shard layer parser detects missing shard 2-of-2
# ---------------------------------------------------------------------------


def test_f13_ngram_layer_shard_parser_detects_missing_shard(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "config.json").write_text(
        json.dumps({"text_config": {"ngram_sidecar": True}}), encoding="utf-8"
    )
    (pack / "ngram-table-layer-5-shard-00001-of-00002.safetensors").write_bytes(b"s1")
    assert hf_loader.missing_ngram_sidecar_files(pack) == [
        "ngram-table-layer-5-shard-00002-of-00002.safetensors"
    ]
    (pack / "ngram-table-layer-5-shard-00002-of-00002.safetensors").write_bytes(b"s2")
    assert hf_loader.missing_ngram_sidecar_files(pack) == []


# ---------------------------------------------------------------------------
# Finding 14: In-pack config-only drafter/ must not shadow complete HF cache DFlash2
# ---------------------------------------------------------------------------


def test_f14_config_only_in_pack_drafter_does_not_shadow_complete_hf_cache(
    tmp_path: Path,
) -> None:
    pack = tmp_path / "inkling"
    in_pack_drafter = pack / "drafter"
    in_pack_drafter.mkdir(parents=True)
    (in_pack_drafter / "config.json").write_text(
        json.dumps(_dflash2_cfg()), encoding="utf-8"
    )

    hf_root = tmp_path / "hf_hub"
    snap = hf_root / "models--incoai--Inkling-2-Mini-DFlash2" / "snapshots" / ("c" * 40)
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps(_dflash2_cfg()), encoding="utf-8")
    (snap / "model.safetensors").write_bytes(b"real-dflash2-weights")

    attached: list[Path] = []

    def _fake_attach(_tcfg: dict, _pack: Path, *, explicit_path: Path, **_kw: Any):
        attached.append(Path(explicit_path))
        return SimpleNamespace(path=explicit_path)

    bridge, status = _maybe_attach_inkling_dflash2(
        pack,
        {"hidden_size": 64, "vocab_size": 128},
        target_unembed=None,
        compute_mode="smode_std",
        cache_roots=[hf_root],
        attach_fn=_fake_attach,
    )
    assert bridge is not None
    assert status["selected_drafter"] == "dflash2"
    assert status["source_dir"] == str(snap)
    assert status["from_hf_cache"] is True
    assert attached == [snap]


# ---------------------------------------------------------------------------
# Finding 15: Gemma 4 vision gate requires vision_config & verified tower tensors
# ---------------------------------------------------------------------------


def test_f15_gemma4_vision_gate_fails_closed_without_config_and_tensors(
    tmp_path: Path,
) -> None:
    entry = catalog_model_with_id("gemma4-optimized-speed")
    assert entry is not None
    assert entry.vision_required is True
    assert entry.expected_vision_tensors == 356
    assert entry.expected_vision_dtypes == frozenset({"BF16"})

    # 0 tower tensors -> fail closed.
    gate_empty = public._inspect_vision_gate(
        "Youssofal/Gemma4-MTPLX-Optimized-Speed",
        {
            "model_type": "gemma4_pair",
            "architecture": "Gemma4AssistantPair",
            "vision": {"declared": False, "tower_tensors": 0},
        },
    )
    assert gate_empty["required"] is True
    assert gate_empty["ok"] is False

    # Local Gemma 4 pair with canonical 355 vision_tower + 1 embed_vision = 356 BF16 tensors, NO vision_config -> fail closed.
    pair_dir = tmp_path / "Gemma4-MTPLX-Optimized-Speed"
    target_dir = pair_dir / "target"
    target_dir.mkdir(parents=True)
    keys = [
        *[f"vision_tower.encoder.layers.{i}.weight" for i in range(355)],
        "embed_vision.embedding_projection.weight",
    ]
    _write_safetensors_headers(target_dir / "vision.safetensors", keys, dtype="BF16")
    (target_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")

    gate_no_cfg = public._inspect_vision_gate(
        "Youssofal/Gemma4-MTPLX-Optimized-Speed",
        {
            "model_dir": str(pair_dir),
            "model_type": "gemma4_pair",
            "gemma4_pair": {"target_model": str(target_dir)},
        },
    )
    assert gate_no_cfg["required"] is True
    assert gate_no_cfg["ok"] is False
    assert "vision_config_missing" in (gate_no_cfg["reason"] or "")

    # Adding vision_config passes cleanly with all 356 canonical keys.
    (target_dir / "config.json").write_text(
        json.dumps({"model_type": "gemma4", "vision_config": {"hidden_size": 32}}),
        encoding="utf-8",
    )
    gate_ok = public._inspect_vision_gate(
        "Youssofal/Gemma4-MTPLX-Optimized-Speed",
        {
            "model_dir": str(pair_dir),
            "model_type": "gemma4_pair",
            "gemma4_pair": {"target_model": str(target_dir)},
        },
    )
    assert gate_ok["required"] is True
    assert gate_ok["ok"] is True
    assert gate_ok["tower_tensors"] == 356

    # 356 vision_tower.* tensors WITHOUT embed_vision.embedding_projection.weight MUST fail closed.
    keys_no_proj = [f"vision_tower.encoder.layers.{i}.weight" for i in range(356)]
    _write_safetensors_headers(target_dir / "vision.safetensors", keys_no_proj, dtype="BF16")
    gate_no_proj = public._inspect_vision_gate(
        "Youssofal/Gemma4-MTPLX-Optimized-Speed",
        {
            "model_dir": str(pair_dir),
            "model_type": "gemma4_pair",
            "gemma4_pair": {"target_model": str(target_dir)},
        },
    )
    assert gate_no_proj["required"] is True
    assert gate_no_proj["ok"] is False
    assert "embed_vision.embedding_projection.weight" in (gate_no_proj["reason"] or "")

    # Non-vision catalog entry (Laguna) stays unaffected.
    gate_laguna = public._inspect_vision_gate(
        "mlx-community/Laguna-S-2.1-oQ4e",
        {"model_type": "llama", "architecture": "LlamaForCausalLM", "vision": {"declared": False}},
    )
    assert gate_laguna["required"] is False
    assert gate_laguna["ok"] is True


# ---------------------------------------------------------------------------
# Finding 16: Scrub signed URL query strings & tokens in --json failure outputs
# ---------------------------------------------------------------------------


def test_f16_json_failure_and_cancel_scrub_signed_urls_in_model_and_target(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret_url = "https://user:pass@cdn.example.com/owner/repo?token=SECRET123&X-Amz-Signature=deadbeef"

    def _boom_pull(*_a: Any, **_k: Any):
        raise RuntimeError(f"failed fetching {secret_url}")

    monkeypatch.setattr(hf_loader, "pull_model", _boom_pull)
    rc_pull = cli.main(["pull", secret_url, "--json"])
    assert rc_pull == 1
    out_pull = capsys.readouterr().out
    assert "SECRET123" not in out_pull
    assert "deadbeef" not in out_pull
    assert "user:pass" not in out_pull
    parsed_pull = json.loads(out_pull)
    assert "?" not in parsed_pull["model"]

    def _cancel_pull(*_a: Any, **_k: Any):
        raise KeyboardInterrupt()

    monkeypatch.setattr(hf_loader, "pull_model", _cancel_pull)
    rc_cancel = cli.main(["pull", secret_url, "--json"])
    assert rc_cancel == 130
    out_cancel = capsys.readouterr().out
    assert "SECRET123" not in out_cancel
    assert "deadbeef" not in out_cancel
    assert "?" not in json.loads(out_cancel)["model"]

    monkeypatch.setattr(
        model_updates,
        "fetch_models_manifest",
        lambda: {"schema": 1, "models": {}},
    )
    monkeypatch.setattr(
        model_updates,
        "update_cached_model",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError(f"upd {secret_url}")),
    )
    rc_upd = cli.main(["models", "--update", secret_url, "--json"])
    assert rc_upd == 1
    out_upd = capsys.readouterr().out
    assert "SECRET123" not in out_upd
    assert "deadbeef" not in out_upd
    assert "user:pass" not in out_upd
    assert "?" not in json.loads(out_upd)["updated"][0]["repo_id"]

    monkeypatch.setattr(
        public,
        "inspect_model",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError(f"insp {secret_url}")),
    )
    rc_insp = cli.main(["inspect", secret_url, "--json"])
    assert rc_insp == 1
    out_insp = capsys.readouterr().out
    assert "SECRET123" not in out_insp
    assert "deadbeef" not in out_insp
    assert "?" not in json.loads(out_insp)["model"]

    monkeypatch.setattr(
        model_updates,
        "install_optional_drafter",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError(f"err {secret_url}")),
    )
    rc_dr = cli.main(["models", "--install-drafter", secret_url, "--json"])
    assert rc_dr == 1
    out_dr = capsys.readouterr().out
    assert "SECRET123" not in out_dr
    assert "deadbeef" not in out_dr
    assert "user:pass" not in out_dr
    assert "?" not in json.loads(out_dr)["target"]

    monkeypatch.setattr(
        model_updates,
        "install_optional_drafter",
        lambda *_a, **_k: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    rc_dr_cancel = cli.main(["models", "--install-drafter", secret_url, "--progress-json"])
    assert rc_dr_cancel == 130
    out_dr_cancel = capsys.readouterr().out
    assert "SECRET123" not in out_dr_cancel
    assert "deadbeef" not in out_dr_cancel

    # inspect --json returning an inspection dict with signed URLs inside vision.header_error,
    # vision_gate.reason, and compatibility.vision_error must scrub every nested string.
    class _FakeInsp:
        def to_dict(self) -> dict[str, Any]:
            return {
                "model_dir": "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed",
                "source": "hf",
                "model_type": "qwen4_moe",
                "architecture": "Qwen4MoeForConditionalGeneration",
                "vision": {
                    "declared": True,
                    "tower_tensors": 333,
                    "header_error": f"shard 403 at {secret_url}",
                },
                "compatibility": {"can_run": True, "exit_code": 0},
            }

    monkeypatch.setattr(public, "inspect_model", lambda *_a, **_k: _FakeInsp())
    rc_insp_hdr = cli.main(["inspect", "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed", "--json"])
    assert rc_insp_hdr == 2
    out_insp_hdr = capsys.readouterr().out
    assert "SECRET123" not in out_insp_hdr
    assert "deadbeef" not in out_insp_hdr
    assert "user:pass" not in out_insp_hdr
    parsed_hdr = json.loads(out_insp_hdr)
    assert "?" not in parsed_hdr["vision"]["header_error"]
    assert "?" not in parsed_hdr["vision_gate"]["reason"]
    assert "?" not in parsed_hdr["compatibility"]["vision_error"]
