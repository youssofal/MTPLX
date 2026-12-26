"""Wave 2-8 CPU tests: CLI + Server compute-mode parity, C6 RuntimeReceipt,
hybrid copying-store post-image anchor synthesis, packaging, and Law 4 checks.
"""

from __future__ import annotations

import json
import re
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException
from safetensors.numpy import save_file as save_safetensors_np

from mtplx import cli
from mtplx.engine import sites
from mtplx.engine.contracts import ComputeMode, EnergySource
from mtplx.generation import _ensure_post_image_prompt_end_boundary
from mtplx.server import openai as srv

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_minimal_local_model_dir(tmp_path: Path) -> Path:
    model_dir = tmp_path / "toy_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForCausalLM"],
                "hidden_size": 32,
                "num_hidden_layers": 1,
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
    return model_dir


# ---------------------------------------------------------------------------
# 1. CLI --s-mode / --s-mode=extreme / --compare-s-mode & C6 RuntimeReceipt
# ---------------------------------------------------------------------------


def test_normalize_s_mode_argv_preserves_positional_args():
    assert cli._normalize_s_mode_argv(["start", "--s-mode", "cli"]) == [
        "start",
        "--s-mode=smode_std",
        "cli",
    ]
    assert cli._normalize_s_mode_argv(["run", "--s-mode", "hello world"]) == [
        "run",
        "--s-mode=smode_std",
        "hello world",
    ]
    assert cli._normalize_s_mode_argv(
        ["serve", "--s-mode", "extreme", "--port", "9000"]
    ) == [
        "serve",
        "--s-mode=extreme",
        "--port",
        "9000",
    ]
    assert cli._normalize_s_mode_argv(["quickstart", "--s-mode=extreme"]) == [
        "quickstart",
        "--s-mode=extreme",
    ]
    assert cli._normalize_s_mode_argv(["start", "--s-mode", "off", "cli"]) == [
        "start",
        "--s-mode=off",
        "cli",
    ]


def test_cli_start_dry_run_defaults_lossless_and_emits_c6_receipt(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(sites, "SITES", weakref.WeakSet())  # a step of an earlier test may still be alive in this process
    model_dir = _make_minimal_local_model_dir(tmp_path)
    rc = cli.main(["start", "--dry-run", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["compute_mode"] == "lossless"
    assert payload["compute_mode_immutable"] is True
    receipt = payload["runtime_receipt"]
    assert receipt["compute_mode"] == "lossless"
    assert isinstance(receipt["profile_digest"], str) and len(receipt["profile_digest"]) == 64
    assert payload["profile_digest"] == receipt["profile_digest"]
    assert isinstance(receipt["engine_active"], bool)
    assert isinstance(receipt["engine_version"], str)
    assert receipt["native_round_pct"] is None
    assert "top_decline_reason" in receipt
    assert "pipelines_created_while_serving" in receipt
    assert receipt["energy_source"] in ("ioreport", "powermetrics", "unavailable")
    assert "energy_joules" in receipt
    # Lossless default MUST NOT emit --s-mode into serve argv.
    assert cli.main(["serve", "--model", str(model_dir), "--dry-run", "--json"]) == 0
    serve_payload = json.loads(capsys.readouterr().out)
    assert serve_payload["compute_mode"] == "lossless"
    assert not any(
        str(tok).startswith("--s-mode") for tok in (serve_payload.get("argv") or [])
    )


def test_cli_s_mode_and_extreme_forward_flags_and_change_profile_digest(tmp_path, capsys):
    model_dir = _make_minimal_local_model_dir(tmp_path)
    assert cli.main(["start", "--model", str(model_dir), "--dry-run", "--json"]) == 0
    lossless = json.loads(capsys.readouterr().out)

    assert (
        cli.main(["start", "--model", str(model_dir), "--s-mode", "cli", "--dry-run", "--json"])
        == 0
    )
    std = json.loads(capsys.readouterr().out)
    assert std["compute_mode"] == "smode_std"
    # "cli" positional target must NOT be swallowed by bare --s-mode!
    assert std["target"] == "terminal"
    assert std["runtime_receipt"]["compute_mode"] == "smode_std"

    assert cli.main(["serve", "--model", str(model_dir), "--s-mode", "--dry-run", "--json"]) == 0
    serve_std = json.loads(capsys.readouterr().out)
    assert serve_std["compute_mode"] == "smode_std"
    assert "--s-mode" in (serve_std.get("argv") or [])
    assert "--s-mode=extreme" not in (serve_std.get("argv") or [])
    assert serve_std["env"]["MTPLX_COMPUTE_MODE"] == "smode_std"

    assert (
        cli.main(["serve", "--model", str(model_dir), "--s-mode=extreme", "--dry-run", "--json"])
        == 0
    )
    extreme = json.loads(capsys.readouterr().out)
    assert extreme["compute_mode"] == "smode_extreme"
    assert extreme["runtime_receipt"]["compute_mode"] == "smode_extreme"
    assert "--s-mode=extreme" in (extreme.get("argv") or [])
    assert extreme["env"]["MTPLX_COMPUTE_MODE"] == "smode_extreme"

    # Distinct compute modes MUST yield distinct profile_digest values.
    digests = {
        lossless["runtime_receipt"]["profile_digest"],
        std["runtime_receipt"]["profile_digest"],
        extreme["runtime_receipt"]["profile_digest"],
    }
    assert len(digests) == 3


def test_cli_quickstart_and_run_support_s_mode_and_compare_s_mode(tmp_path, capsys):
    model_dir = _make_minimal_local_model_dir(tmp_path)

    assert cli.main(["quickstart", "--model", str(model_dir), "--dry-run", "--json"]) == 0
    qs_lossless = json.loads(capsys.readouterr().out)
    assert qs_lossless["compute_mode"] == "lossless"
    assert qs_lossless["runtime_receipt"]["compute_mode"] == "lossless"
    assert "--s-mode" not in str(qs_lossless.get("server_command") or "")

    assert (
        cli.main(
            [
                "quickstart",
                "--model",
                str(model_dir),
                "--s-mode=extreme",
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    qs_extreme = json.loads(capsys.readouterr().out)
    assert qs_extreme["compute_mode"] == "smode_extreme"
    assert "--s-mode=extreme" in str(qs_extreme.get("server_command") or "")

    # --compare-s-mode runs sequential Law 5 phases (lossless then opted-in smode).
    assert cli.main(["run", "--compare-s-mode", "--dry-run", "--json", "Say hello"]) == 0
    cmp_payload = json.loads(capsys.readouterr().out)
    assert cmp_payload["compare_s_mode"] is True
    assert cmp_payload["sequential"] is True
    assert cmp_payload["max_concurrent_model_processes"] == 1
    arms = cmp_payload["arms"]
    assert len(arms) == 2
    assert arms[0]["compute_mode"] == "lossless"
    assert arms[1]["compute_mode"] == "smode_std"


def test_cli_inspect_emits_c6_runtime_receipt(tmp_path, capsys):
    model_dir = _make_minimal_local_model_dir(tmp_path)
    rc = cli.main(["inspect", str(model_dir), "--json"])
    assert rc in (0, 2, 3)
    payload = json.loads(capsys.readouterr().out)
    assert "runtime_receipt" in payload
    receipt = payload["runtime_receipt"]
    assert receipt["compute_mode"] == "lossless"
    assert receipt["energy_source"] in ("ioreport", "powermetrics", "unavailable")
    assert payload["profile_digest"] == receipt["profile_digest"]


def test_cli_rejects_invalid_s_mode_value():
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--s-mode=bogus_mode", "--dry-run", "--json"])
    assert exc.value.code != 0


# ---------------------------------------------------------------------------
# 2. Server Compute-Mode Immutability, C6 RuntimeReceipt & Optional Wave 2 Hooks
# ---------------------------------------------------------------------------


def test_server_parse_args_defaults_lossless_and_parses_s_mode():
    args_default = srv.parse_args(["--model", "dummy"])
    assert srv._parse_s_mode_flag_value(args_default.s_mode) == ComputeMode.LOSSLESS

    args_std = srv.parse_args(["--model", "dummy", "--s-mode"])
    assert srv._parse_s_mode_flag_value(args_std.s_mode) == ComputeMode.SMODE_STANDARD

    args_ext = srv.parse_args(["--model", "dummy", "--s-mode=extreme"])
    assert srv._parse_s_mode_flag_value(args_ext.s_mode) == ComputeMode.SMODE_EXTREME


def test_server_rejects_per_request_compute_mode_mutation(capsys):
    lossless_state = SimpleNamespace(compute_mode=ComputeMode.LOSSLESS)

    # Normal request with no compute_mode/s_mode passes silently.
    srv._reject_per_request_compute_mode_mutation(lossless_state, {"model": "m"})

    # Request trying to flip lossless -> smode_std fails closed with HTTP 400.
    with pytest.raises(HTTPException) as exc:
        srv._reject_per_request_compute_mode_mutation(
            lossless_state, {"model": "m", "compute_mode": "smode_std"}
        )
    assert exc.value.status_code == 400
    assert exc.value.detail["error"] == "compute_mode_immutable"
    assert exc.value.detail["loaded_compute_mode"] == "lossless"
    assert exc.value.detail["requested_compute_mode"] == "smode_std"

    # Request trying s_mode=true on lossless server fails closed with HTTP 400.
    with pytest.raises(HTTPException) as exc_bool:
        srv._reject_per_request_compute_mode_mutation(
            lossless_state, {"model": "m", "s_mode": True}
        )
    assert exc_bool.value.status_code == 400
    assert exc_bool.value.detail["error"] == "compute_mode_immutable"

    # Request trying lossless on smode_extreme server fails closed with HTTP 400.
    extreme_state = SimpleNamespace(compute_mode=ComputeMode.SMODE_EXTREME)
    with pytest.raises(HTTPException) as exc_ext:
        srv._reject_per_request_compute_mode_mutation(
            extreme_state, SimpleNamespace(model_extra={"smode": "off"})
        )
    assert exc_ext.value.status_code == 400
    assert exc_ext.value.detail["loaded_compute_mode"] == "smode_extreme"

    # Redundant matching field warns on stderr and succeeds.
    srv._reject_per_request_compute_mode_mutation(
        extreme_state, {"compute_mode": "smode_extreme"}
    )
    assert "ignoring redundant per-request" in capsys.readouterr().err


def test_server_settings_restart_required_and_capabilities():
    for key in ("compute_mode", "s_mode", "smode"):
        assert key in srv.DASHBOARD_RESTART_REQUIRED_KEYS
    caps = srv._mtplx_app_capabilities()
    assert "compute_mode" in caps["restart_required_settings"]
    assert caps["features"]["s_mode_toggle"] is True
    assert caps["features"]["compute_mode_immutable"] is True
    assert caps["features"]["runtime_receipt_c6"] is True


def test_build_runtime_receipt_and_energy_unavailable_fallback(monkeypatch):
    monkeypatch.setattr(
        srv, "detect_energy_telemetry", lambda: (EnergySource.UNAVAILABLE, None)
    )
    fake_state = SimpleNamespace(
        compute_mode=ComputeMode.SMODE_STANDARD,
        execution_profile_digest="1122334455667788",
        metal_memory_caps={"memory_limit_bytes": 64 * 1024**3},
    )
    fields = srv._runtime_receipt_health_fields(fake_state)
    receipt = fields["runtime_receipt"]
    assert fields["compute_mode"] == "smode_std"
    assert fields["profile_digest"] == "1122334455667788"
    assert fields["energy_source"] == "unavailable"
    assert fields["energy_joules"] is None
    assert receipt["energy_source"] == "unavailable"
    assert receipt["energy_joules"] is None
    assert receipt["admitted_bytes"] == 64 * 1024**3

    # Verify request completion receipt fields carry prefix + stats accounting.
    req_fields = srv._request_runtime_receipt_fields(
        stats={"peak_memory_bytes": 1024},
        prompt_tokens=120,
        cached_tokens=80,
        new_prefill_tokens=40,
    )
    assert req_fields["runtime_receipt"]["prefix_matched_tokens"] == 80
    assert req_fields["runtime_receipt"]["prefix_recomputed_tokens"] == 40
    assert req_fields["runtime_receipt"]["actual_peak_bytes"] == 1024


def test_optional_wave2_hooks_never_import_smode_when_lossless(monkeypatch):
    monkeypatch.delitem(sys.modules, "mtplx.smode", raising=False)
    assert srv._load_optional_smode_hook(ComputeMode.LOSSLESS) is None
    assert "mtplx.smode" not in sys.modules

    # S-Mode hook and V3 scheduler hook degrade cleanly when standalone pre-merge.
    smode_result = srv._load_optional_smode_hook(ComputeMode.SMODE_STANDARD)
    assert smode_result is not None
    # Scheduler hook either returns None (pre-merge) or a class (post-merge).
    sched = srv._load_optional_v3_scheduler_hook()
    assert sched is None or isinstance(sched, type)


# ---------------------------------------------------------------------------
# 3. W1-D Hybrid Copying-Store Post-Image Anchor Fix (mtplx/generation.py)
# ---------------------------------------------------------------------------


class _FakeRecurrentEntry:
    """Minimal recurrent cache entry stub (no Metal required)."""

    def __init__(self, nbytes: int = 4096) -> None:
        self._state = [np.zeros((1, 4, 4), dtype=np.float32)]
        self.offset = 75
        self.nbytes = nbytes
        self.materialize_checkpoints = False

    def __getitem__(self, idx: int):
        return self._state[idx]


def test_hybrid_copying_store_synthesizes_post_image_prompt_end_boundary(monkeypatch):
    from mtplx import generation as gen

    # Force hybrid copying-store mode (one_copy_store=False) and mock snapshot helpers
    # so the test runs purely on CPU without Metal allocation.
    monkeypatch.setattr(gen, "one_copy_store", lambda _rt: False)
    monkeypatch.setattr(gen, "_cache_has_recurrent_entries", lambda _c: True)
    monkeypatch.setattr(
        gen,
        "snapshot_untrimmable_cache",
        lambda _c: [("snap", np.zeros((4,), dtype=np.float32))],
    )
    monkeypatch.setattr(
        gen,
        "detach_array_leaf",
        lambda arr, mode=None: arr,
    )
    monkeypatch.setattr(gen, "_gdn_boundary_tail_backoff", lambda: 64)

    pre_image_record = (8, [("snap_pre", np.zeros((4,), dtype=np.float32))], None)
    mid_image_record = (32, [("snap_mid", np.zeros((4,), dtype=np.float32))], None)
    fake_bank = SimpleNamespace(checkpoint_budget_bytes=1024 * 1024)
    fake_cache = [_FakeRecurrentEntry()]

    # Image spans [10, 60); prompt_len=75; existing boundaries only at 8 and 32
    # (no boundary in [60, 75]). Must synthesize and retain prompt-end anchor at 75!
    updated = _ensure_post_image_prompt_end_boundary(
        [pre_image_record, mid_image_record],
        runtime=SimpleNamespace(),
        trunk_cache=fake_cache,
        hidden=np.zeros((1, 1, 8), dtype=np.float32),
        prompt_len=75,
        image_spans=[(10, 60)],
        session_bank=fake_bank,
        cuts_forwards=False,
        keep_checkpoints=True,
    )
    offsets = [int(rec[0]) for rec in updated]
    assert 75 in offsets, f"Expected synthesized post-image boundary at 75, got {offsets}"
    assert any(off <= 10 for off in offsets), f"Pre-image anchor must survive: {offsets}"

    # Verify no-op guards:
    # (a) cuts_forwards=True -> untouched
    untouched_cuts = _ensure_post_image_prompt_end_boundary(
        [pre_image_record],
        runtime=SimpleNamespace(),
        trunk_cache=fake_cache,
        hidden=None,
        prompt_len=75,
        image_spans=[(10, 60)],
        session_bank=fake_bank,
        cuts_forwards=True,
        keep_checkpoints=True,
    )
    assert [int(r[0]) for r in untouched_cuts] == [8]

    # (b) already has boundary in [60, 75] -> untouched
    existing_post = (64, [("snap_post", np.zeros((4,), dtype=np.float32))], None)
    untouched_covered = _ensure_post_image_prompt_end_boundary(
        [pre_image_record, existing_post],
        runtime=SimpleNamespace(),
        trunk_cache=fake_cache,
        hidden=None,
        prompt_len=75,
        image_spans=[(10, 60)],
        session_bank=fake_bank,
        cuts_forwards=False,
        keep_checkpoints=True,
    )
    assert [int(r[0]) for r in untouched_covered] == [8, 64]

    # (c) text-only turn (no image_spans) -> untouched
    untouched_text = _ensure_post_image_prompt_end_boundary(
        [pre_image_record],
        runtime=SimpleNamespace(),
        trunk_cache=fake_cache,
        hidden=None,
        prompt_len=75,
        image_spans=[],
        session_bank=fake_bank,
        cuts_forwards=False,
        keep_checkpoints=True,
    )
    assert [int(r[0]) for r in untouched_text] == [8]

    # (d) one_copy_store=True -> untouched
    monkeypatch.setattr(gen, "one_copy_store", lambda _rt: True)
    untouched_one_copy = _ensure_post_image_prompt_end_boundary(
        [pre_image_record],
        runtime=SimpleNamespace(),
        trunk_cache=fake_cache,
        hidden=None,
        prompt_len=75,
        image_spans=[(10, 60)],
        session_bank=fake_bank,
        cuts_forwards=False,
        keep_checkpoints=True,
    )
    assert [int(r[0]) for r in untouched_one_copy] == [8]


# ---------------------------------------------------------------------------
# 4. Packaging & Law 4 Clean-Room Verification
# ---------------------------------------------------------------------------


def test_packaging_includes_v3_metal_kernels_abi_and_smode():
    manifest = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "recursive-include native/kernels *.metal *.h" in manifest
    assert "recursive-include native/engine *.h *.mm *.cpp" in manifest

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"mtplx*"' in pyproject
    assert '"smode/**/*.metal"' in pyproject
    assert '"smode/**/*.h"' in pyproject

    # Confirm V3 ABI header and all V3 Metal sources are present on disk.
    assert (REPO_ROOT / "native" / "engine" / "v3_abi.h").is_file()
    v3_dir = REPO_ROOT / "native" / "kernels" / "v3"
    assert (v3_dir / "mtplx_v3_common.h").is_file()
    assert len(list(v3_dir.glob("*.metal"))) >= 6


def test_w2_8_new_files_satisfy_law4_cleanroom():
    forbidden = re.compile(
        r"ported\s+from|adapted\s+from|REFERENCES:TOOLS",
        re.IGNORECASE,
    )
    clean_files = [
        REPO_ROOT / "mtplx" / "vision" / "gemma4_vision_tower.py",
        REPO_ROOT / "mtplx" / "vision" / "__init__.py",
        REPO_ROOT / "apps" / "MTPLXApp" / "Sources" / "MTPLXAppCore" / "Models" / "ComputeMode.swift",
        REPO_ROOT / "apps" / "MTPLXApp" / "Sources" / "MTPLXAppHost" / "Views" / "Common" / "RuntimeReceiptViews.swift",
        REPO_ROOT / "apps" / "MTPLXApp" / "Tests" / "MTPLXAppCoreTests" / "ComputeModeAndReceiptTests.swift",
        REPO_ROOT / "apps" / "MTPLXApp" / "Tests" / "MTPLXAppHostTests" / "SModeAndRuntimeReceiptHostTests.swift",
    ]
    for path in clean_files:
        text = path.read_text(encoding="utf-8")
        hit = forbidden.search(text)
        assert hit is None, f"Clean-room provenance violation in {path}: matched {hit.group(0)!r}"
