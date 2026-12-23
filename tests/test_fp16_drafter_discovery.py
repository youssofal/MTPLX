# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU tests for FP16 block-drafter discovery, S-Mode fallback alerts, and forge_fp16 preservation."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mtplx import generation as gen
from mtplx.block_draft import serve_loop
from mtplx.block_draft.serve_loop import BLOCK_DRAFTER_ENV, resolve_block_drafter_path
from mtplx.commands import forge_fp16
from mtplx.sampling import SamplerConfig


@pytest.fixture(scope="module", autouse=True)
def _cpu_default_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _make_drafter_dir(
    path: Path,
    *,
    cfg: dict[str, Any] | None = None,
    with_weights: bool = True,
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps(cfg or {"model_type": "qwen4_block_drafter", "dtype": "bfloat16"}),
        encoding="utf-8",
    )
    if with_weights:
        _write_safetensors(
            path / "model.safetensors",
            {"norm.weight": ("BF16", _bf16(np.ones(4, dtype=np.float32)))},
        )
    return path


def _bf16(values: Any) -> np.ndarray:
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header: dict[str, Any] = {}
    offset = 0
    blobs: list[bytes] = []
    for name, (dtype, array) in tensors.items():
        blob = np.ascontiguousarray(array).tobytes()
        header[name] = {
            "dtype": dtype,
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        offset += len(blob)
        blobs.append(blob)
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((-len(encoded)) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(blobs))


def _read_tensors(path: Path) -> dict[str, tuple[str, bytes]]:
    length, header = forge_fp16.read_header(path)
    raw = path.read_bytes()[8 + length :]
    return {
        name: (info["dtype"], raw[info["data_offsets"][0] : info["data_offsets"][1]])
        for name, info in header.items()
        if name != "__metadata__"
    }


def _make_parent_pack(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    _write_safetensors(
        folder / "model-00001-of-00001.safetensors",
        {
            "language_model.model.norm.weight": ("BF16", _bf16(np.full(16, 1.5))),
            "language_model.model.layers.0.weight": ("U32", np.arange(8, dtype=np.uint32)),
        },
    )
    (folder / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "text_config": {"dtype": "bfloat16"}}),
        encoding="utf-8",
    )
    (folder / "mtplx_runtime.json").write_text(
        json.dumps({"recommended_profile": "turbo", "forge_provenance": {"forge_recipe": {"body_bits": 4}}}),
        encoding="utf-8",
    )
    return folder


class _DummyKVLayer:
    def __init__(self) -> None:
        self.tokens: list[int] = []

    @property
    def offset(self) -> int:
        return len(self.tokens)

    def append_tokens(self, ids: list[int]) -> None:
        self.tokens.extend(ids)

    def trim(self, n: int) -> int:
        drop = min(int(n), len(self.tokens))
        if drop > 0:
            del self.tokens[-drop:]
        return drop


class _TinyScriptedRuntime:
    """Minimal CPU runtime for exercising generate_mtpk decline telemetry."""

    def __init__(self, model_path: Path, *, vocab: int = 16, hidden: int = 8) -> None:
        self.vocab = vocab
        self.hidden = hidden
        self.model_path = model_path
        self.mtp_enabled = True
        self.backend_id = "qwen3_5"
        self.model = SimpleNamespace(args=SimpleNamespace(model_type="qwen3_5"))
        self.config = SimpleNamespace(model_type="qwen3_5", vocab_size=vocab, hidden_size=hidden)
        self.raw_config = {"model_type": "qwen3_5", "vocab_size": vocab, "hidden_size": hidden}
        self.contract = SimpleNamespace(
            concat_order="hidden_then_embed",
            base_hidden_variant="post_norm",
            mtp_hidden_variant="post_norm",
        )
        self.tokenizer = SimpleNamespace(
            eos_token_id=None,
            eos_token_ids=set(),
            pad_token_id=None,
            decode=lambda ids, **_kw: " ".join(str(int(t)) for t in ids),
        )
        self.a3b_compiled_target_prefix_factory = None
        self.a3b_whole_moe_installed = False
        self.qwen4_relaxed_draft_ties = False
        self.mtp_adapter_path = None
        self.diagnostic_counters: dict[str, int] = {}

    def make_cache(self) -> list[Any]:
        return [_DummyKVLayer()]

    def make_mtp_cache(self) -> None:
        return None

    def embed_tokens(self, input_ids: mx.array) -> mx.array:
        b, seq = int(input_ids.shape[0]), int(input_ids.shape[1])
        return mx.zeros((b, seq, self.hidden), dtype=mx.float32)

    def _one_hot(self, tok: int) -> mx.array:
        arr = np.full((self.vocab,), -10.0, dtype=np.float32)
        arr[int(tok) % self.vocab] = 10.0
        return mx.array(arr)

    def forward_ar(
        self,
        input_ids: mx.array,
        *,
        cache: Any = None,
        return_hidden: bool = False,
        **_kw: Any,
    ):
        ids = [int(x) for x in np.asarray(input_ids).reshape(-1).tolist()]
        cache[0].append_tokens(ids)
        rows = [self._one_hot((tok + 1) % self.vocab) for tok in ids]
        logits = mx.stack(rows, axis=0)[None, :, :]
        if return_hidden:
            return logits, mx.zeros((1, len(ids), self.hidden), dtype=mx.float32)
        return logits

    def forward_ar_capture(
        self,
        input_ids: mx.array,
        *,
        cache: Any = None,
        return_hidden: bool = True,
        **kw: Any,
    ):
        out = self.forward_ar(input_ids, cache=cache, return_hidden=return_hidden, **kw)
        if return_hidden:
            return out[0], out[1], None
        return out, None

    def draft_mtp(
        self, hidden: mx.array, token_ids: mx.array, *, mtp_cache: Any = None, **_kw: Any
    ):
        tok = int(np.asarray(token_ids).reshape(-1)[-1])
        return self._one_hot((tok + 1) % self.vocab)[None, None, :], hidden


def test_resolve_direct_block_drafter_and_env_override_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv(BLOCK_DRAFTER_ENV, raising=False)
    monkeypatch.setattr(serve_loop, "_SIBLING_DRAFTER_LOGGED", set())

    bf16_dir = tmp_path / "Pack"
    fp16_dir = tmp_path / "Pack-FP16"
    override_dir = _make_drafter_dir(tmp_path / "override_drafter")
    bf16_drafter = _make_drafter_dir(bf16_dir / "block_drafter")
    fp16_drafter = _make_drafter_dir(fp16_dir / "block_drafter")

    # Direct <model>/block_drafter wins over BF16 sibling without emitting sibling info log.
    with caplog.at_level(logging.INFO, logger=serve_loop.__name__):
        assert resolve_block_drafter_path(fp16_dir) == fp16_drafter.resolve()
    assert caplog.records == []

    # Explicit env override wins over direct and sibling drafters.
    monkeypatch.setenv(BLOCK_DRAFTER_ENV, str(override_dir))
    assert resolve_block_drafter_path(fp16_dir) == override_dir.resolve()
    assert resolve_block_drafter_path(fp16_dir, env_override=str(bf16_drafter / "config.json")) == bf16_drafter.resolve()

    # Disable tokens return None cleanly.
    for token in ("0", "off", "false", "no", "none"):
        assert resolve_block_drafter_path(fp16_dir, env_override=token) is None

    # Invalid explicit override fails closed (does not fall back to direct or sibling).
    assert resolve_block_drafter_path(fp16_dir, env_override=str(tmp_path / "nonexistent")) is None


@pytest.mark.parametrize("suffix", ["-FP16", "-fp16", "-Fp16"])
def test_resolve_fp16_falls_back_to_bf16_sibling_and_logs_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    suffix: str,
) -> None:
    monkeypatch.delenv(BLOCK_DRAFTER_ENV, raising=False)
    monkeypatch.setattr(serve_loop, "_SIBLING_DRAFTER_LOGGED", set())

    shared_snapshot = _make_drafter_dir(tmp_path / "hf_cache" / "drafter_snap")
    bf16_dir = tmp_path / "Qwen4-35B-A3B-MTPLX-Optimized-Speed"
    bf16_dir.mkdir(parents=True)
    os.symlink(shared_snapshot, bf16_dir / "block_drafter")

    fp16_dir = tmp_path / f"Qwen4-35B-A3B-MTPLX-Optimized-Speed{suffix}"
    fp16_dir.mkdir(parents=True)

    with caplog.at_level(logging.INFO, logger=serve_loop.__name__):
        first = resolve_block_drafter_path(fp16_dir)
        second = resolve_block_drafter_path(fp16_dir)
        third = resolve_block_drafter_path(fp16_dir, env_override="auto")

    assert first == shared_snapshot.resolve()
    assert second == shared_snapshot.resolve()
    assert third == shared_snapshot.resolve()
    info_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert len(info_msgs) == 1
    assert "BF16 sibling drafter" in info_msgs[0]


def test_resolve_fp16_symlinked_pack_dir_checks_link_and_resolved_siblings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv(BLOCK_DRAFTER_ENV, raising=False)
    monkeypatch.setattr(serve_loop, "_SIBLING_DRAFTER_LOGGED", set())

    # Case A: symlinked pack dir where sibling exists only next to the resolved target.
    real_root = tmp_path / "forged"
    link_root = tmp_path / "models"
    real_root.mkdir()
    link_root.mkdir()
    real_bf16_drafter = _make_drafter_dir(real_root / "Pack-v5" / "block_drafter")
    real_fp16 = real_root / "Pack-v5-FP16"
    real_fp16.mkdir()
    link_fp16 = link_root / "Org--Pack-FP16"
    os.symlink(real_fp16, link_fp16)

    with caplog.at_level(logging.INFO, logger=serve_loop.__name__):
        assert resolve_block_drafter_path(link_fp16) == real_bf16_drafter.resolve()
        assert resolve_block_drafter_path(link_fp16) == real_bf16_drafter.resolve()
    assert len([r for r in caplog.records if r.levelno == logging.INFO]) == 1

    # Case B: symlink alias without -FP16 pointing to a real -FP16 target.
    alias_link = link_root / "custom-alias"
    os.symlink(real_fp16, alias_link)
    assert resolve_block_drafter_path(alias_link) == real_bf16_drafter.resolve()

    # Case C: symlink with -FP16 pointing to an unsuffixed real dir; sibling lives next to the link.
    link_bf16_drafter = _make_drafter_dir(link_root / "Org--Other" / "block_drafter")
    unsuffixed_target = real_root / "opaque_id_123"
    unsuffixed_target.mkdir()
    link_other_fp16 = link_root / "Org--Other-FP16"
    os.symlink(unsuffixed_target, link_other_fp16)
    assert resolve_block_drafter_path(link_other_fp16) == link_bf16_drafter.resolve()


def test_resolve_missing_drafter_returns_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(BLOCK_DRAFTER_ENV, raising=False)

    # Non-FP16 pack without drafter.
    plain = tmp_path / "PlainPack"
    plain.mkdir()
    assert resolve_block_drafter_path(plain) is None

    # FP16 pack with no BF16 sibling.
    orphan_fp16 = tmp_path / "Orphan-FP16"
    orphan_fp16.mkdir()
    assert resolve_block_drafter_path(orphan_fp16) is None

    # FP16 pack whose BF16 sibling has block_drafter dir without config.json.
    (tmp_path / "Partial" / "block_drafter").mkdir(parents=True)
    partial_fp16 = tmp_path / "Partial-FP16"
    partial_fp16.mkdir()
    assert resolve_block_drafter_path(partial_fp16) is None

    # Degenerate "-FP16" directory name must never resolve parent/block_drafter.
    _make_drafter_dir(tmp_path / "block_drafter")
    bare_suffix = tmp_path / "-FP16"
    bare_suffix.mkdir()
    assert resolve_block_drafter_path(bare_suffix) is None

    # Broken symlink and empty/None model paths fail closed.
    broken = tmp_path / "Broken-FP16"
    os.symlink(tmp_path / "does-not-exist-FP16", broken)
    assert resolve_block_drafter_path(broken) is None
    assert resolve_block_drafter_path(None) is None
    assert resolve_block_drafter_path("") is None


def test_resolve_rejects_config_only_incomplete_drafter_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(BLOCK_DRAFTER_ENV, raising=False)
    monkeypatch.setattr(serve_loop, "_SIBLING_DRAFTER_LOGGED", set())

    # Direct config-only dir (no *.safetensors) is rejected cleanly.
    plain = tmp_path / "ConfigOnlyDirect"
    _make_drafter_dir(plain / "block_drafter", with_weights=False)
    assert resolve_block_drafter_path(plain) is None

    # Config-only dir with a broken *.safetensors symlink is rejected cleanly.
    broken_wt = tmp_path / "BrokenWeightLink"
    bd_broken = _make_drafter_dir(broken_wt / "block_drafter", with_weights=False)
    os.symlink(tmp_path / "missing.safetensors", bd_broken / "model.safetensors")
    assert resolve_block_drafter_path(broken_wt) is None

    # Valid symlinked *.safetensors (HF blob style) is accepted.
    blob = tmp_path / "blob_weights.bin"
    _write_safetensors(blob, {"norm.weight": ("BF16", _bf16(np.ones(4, dtype=np.float32)))})
    valid_link_pack = tmp_path / "BlobLinkPack"
    bd_valid = _make_drafter_dir(valid_link_pack / "block_drafter", with_weights=False)
    os.symlink(blob, bd_valid / "model.safetensors")
    assert resolve_block_drafter_path(valid_link_pack) == bd_valid.resolve()

    # FP16 pack with config-only BF16 sibling returns None.
    _make_drafter_dir(tmp_path / "ConfigOnlySib" / "block_drafter", with_weights=False)
    sib_fp16 = tmp_path / "ConfigOnlySib-FP16"
    sib_fp16.mkdir()
    assert resolve_block_drafter_path(sib_fp16) is None

    # FP16 pack with config-only direct dir skips it and uses complete BF16 sibling.
    complete_sib = _make_drafter_dir(tmp_path / "RecoverSib" / "block_drafter", with_weights=True)
    recover_fp16 = tmp_path / "RecoverSib-FP16"
    _make_drafter_dir(recover_fp16 / "block_drafter", with_weights=False)
    assert resolve_block_drafter_path(recover_fp16) == complete_sib.resolve()


@pytest.mark.parametrize("suffix", ["-FP16", "-fp16"])
def test_resolve_shared_hf_cache_bf16_sibling_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    suffix: str,
) -> None:
    monkeypatch.delenv(BLOCK_DRAFTER_ENV, raising=False)
    monkeypatch.setattr(serve_loop, "_SIBLING_DRAFTER_LOGGED", set())

    hub = tmp_path / "hub"
    fp16_snap = hub / f"models--Org--Qwen4-35B{suffix}" / "snapshots" / "rev_fp16"
    fp16_snap.mkdir(parents=True)

    bf16_repo = hub / "models--Org--Qwen4-35B"
    old_snap = _make_drafter_dir(bf16_repo / "snapshots" / "rev_old" / "block_drafter")
    main_snap = _make_drafter_dir(bf16_repo / "snapshots" / "rev_main" / "block_drafter")
    newest_snap = _make_drafter_dir(bf16_repo / "snapshots" / "rev_newest" / "block_drafter")
    os.utime(bf16_repo / "snapshots" / "rev_old", (1_700_000_000, 1_700_000_000))
    os.utime(bf16_repo / "snapshots" / "rev_main", (1_700_000_100, 1_700_000_100))
    os.utime(bf16_repo / "snapshots" / "rev_newest", (1_700_000_200, 1_700_000_200))

    # refs/main wins over a newer unreferenced snapshot when complete.
    (bf16_repo / "refs").mkdir(parents=True)
    (bf16_repo / "refs" / "main").write_text("rev_main\n", encoding="utf-8")
    with caplog.at_level(logging.INFO, logger=serve_loop.__name__):
        assert resolve_block_drafter_path(fp16_snap) == main_snap.resolve()
    assert len([r for r in caplog.records if r.levelno == logging.INFO]) == 1

    # Symlink alias pointing into the HF cache snapshot also resolves via resolved base.
    alias = tmp_path / "my-fp16-alias"
    os.symlink(fp16_snap, alias)
    assert resolve_block_drafter_path(alias) == main_snap.resolve()

    # If refs/main is absent or points to a config-only snapshot, fall back to newest complete snapshot.
    (bf16_repo / "snapshots" / "rev_incomplete" / "block_drafter").mkdir(parents=True)
    (bf16_repo / "snapshots" / "rev_incomplete" / "block_drafter" / "config.json").write_text(
        "{}", encoding="utf-8"
    )
    os.utime(bf16_repo / "snapshots" / "rev_incomplete", (1_700_000_999, 1_700_000_999))
    (bf16_repo / "refs" / "main").write_text("rev_incomplete\n", encoding="utf-8")
    assert resolve_block_drafter_path(fp16_snap) == newest_snap.resolve()
    assert old_snap.is_dir()


def test_a_missing_drafter_is_recorded_in_default_mode_and_s_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv(BLOCK_DRAFTER_ENV, raising=False)
    monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False)
    monkeypatch.delenv("MTPLX_COMPUTE_MODE", raising=False)

    empty_fp16 = tmp_path / "NoDrafter-FP16"
    empty_fp16.mkdir()
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr("mtplx.memory_plan.detect_total_ram_bytes", lambda: 128 << 30)
    rt = SimpleNamespace(
        model=SimpleNamespace(),
        config={"model_type": "qwen4_moe"},
        tokenizer=SimpleNamespace(decode=lambda toks: "ok", eos_token_id=None, pad_token_id=None),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=True,
        model_path=str(empty_fp16),
        diagnostic_counters={},
    )
    common = dict(
        mode="mtp",
        max_tokens=4,
        sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
        seed=0,
        stop_token_ids=set(),
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        constraint=None,
        first_token_logprobs_top_k=None,
    )

    # Default mode: this model should draft with the block drafter, so the request says it could not.
    lossless_bypass: dict[str, str] = {}
    assert (
        gen._maybe_generate_block_draft(
            rt, [1, 2, 3], smode_session=None, bypass_out=lossless_bypass, **common
        )
        is None
    )
    assert lossless_bypass["reason"] == "block_draft_no_drafter"

    # Explicit --speculation mtp under S-Mode: user opted out, stay silent.
    mtp_bypass: dict[str, str] = {}
    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        assert (
            gen._maybe_generate_block_draft(
                rt,
                [1, 2, 3],
                smode_session=object(),
                speculation_mode="mtp",
                bypass_out=mtp_bypass,
                **common,
            )
            is None
        )
    assert mtp_bypass == {}
    assert caplog.records == []

    # S-Mode auto with missing drafter records block_draft_no_drafter in bypass_out.
    smode_bypass: dict[str, str] = {}
    assert (
        gen._maybe_generate_block_draft(
            rt,
            [1, 2, 3],
            smode_session=object(),
            speculation_mode="auto",
            bypass_out=smode_bypass,
            **common,
        )
        is None
    )
    assert smode_bypass == {
        "reason": "block_draft_no_drafter",
        "requested_speculation_mode": "auto",
        "executed_speculation_mode": "mtp",
    }

    # Direct S-Mode caller without bypass_out logs a loud WARNING immediately.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        assert (
            gen._maybe_generate_block_draft(
                rt,
                [1, 2, 3],
                smode_session=object(),
                speculation_mode="auto",
                **common,
            )
            is None
        )
    assert any("block_draft_no_drafter=1" in r.getMessage() for r in caplog.records)

    # An explicit --speculation block-drafter records the same reason.
    explicit_bypass: dict[str, str] = {}
    assert (
        gen._maybe_generate_block_draft(
            rt,
            [1, 2, 3],
            smode_session=None,
            speculation_mode="block-drafter",
            bypass_out=explicit_bypass,
            **common,
        )
        is None
    )
    assert explicit_bypass["reason"] == "block_draft_no_drafter"

    # P1-7: explicit MTPLX_BLOCK_DRAFTER disable tokens record block_draft_disabled_by_env.
    with_drafter = tmp_path / "HasDrafter-FP16"
    _make_drafter_dir(with_drafter / "block_drafter")
    rt_with = SimpleNamespace(
        model=SimpleNamespace(),
        config={"model_type": "qwen4_moe"},
        tokenizer=SimpleNamespace(decode=lambda toks: "ok", eos_token_id=None, pad_token_id=None),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=True,
        model_path=str(with_drafter),
        diagnostic_counters={},
    )
    for tok in ("0", "off", "false", "no", "none", "disabled"):
        monkeypatch.setenv(BLOCK_DRAFTER_ENV, tok)
        env_bypass: dict[str, str] = {}
        assert (
            gen._maybe_generate_block_draft(
                rt_with,
                [1, 2, 3],
                smode_session=object(),
                speculation_mode="auto",
                bypass_out=env_bypass,
                **common,
            )
            is None
        )
        assert env_bypass == {
            "reason": "block_draft_disabled_by_env",
            "requested_speculation_mode": "auto",
            "executed_speculation_mode": "mtp",
        }
    monkeypatch.delenv(BLOCK_DRAFTER_ENV, raising=False)


def test_smode_cold_vs_warm_request_level_bypass_accounting_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(BLOCK_DRAFTER_ENV, raising=False)
    monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False)
    monkeypatch.delenv("MTPLX_COMPUTE_MODE", raising=False)

    pack = tmp_path / "Model"
    _make_drafter_dir(pack / "block_drafter")

    def _make_rt(*, warm: bool) -> Any:
        ns = SimpleNamespace(
            model=SimpleNamespace(),
            tokenizer=SimpleNamespace(decode=lambda toks: "ok", eos_token_id=None, pad_token_id=None),
            contract=SimpleNamespace(base_hidden_variant="post_norm"),
            mtp_enabled=True,
            model_path=str(pack),
            diagnostic_counters={},
        )
        if warm:
            ns._mtplx_block_drafter_cache = {(str(pack / "block_drafter"), 4): object()}
        return ns

    base_kw: dict[str, Any] = dict(
        mode="mtp",
        max_tokens=4,
        sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
        seed=0,
        stop_token_ids=set(),
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=object(),
        speculation_mode="auto",
        constraint=None,
        first_token_logprobs_top_k=None,
    )

    cases: list[tuple[dict[str, Any], str]] = [
        ({"constraint": object()}, "block_draft_bypass_structured_output"),
        ({"first_token_logprobs_top_k": 5}, "block_draft_bypass_logprobs"),
        (
            {"sampler": SamplerConfig(temperature=1.0, top_p=0.95, top_k=20, min_p=0.1)},
            "block_draft_bypass_client_controls",
        ),
        (
            {"sampler": SamplerConfig(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.5)},
            "block_draft_bypass_penalties",
        ),
        ({"repetition_stop": True}, "block_draft_bypass_repetition_stop"),
        ({"thinking_guard": SimpleNamespace(enabled=True)}, "block_draft_bypass_thinking_guard"),
        ({"loop_guard": True}, "block_draft_bypass_loop_guard"),
    ]
    for overrides, expected_reason in cases:
        cold_out: dict[str, str] = {}
        warm_out: dict[str, str] = {}
        assert gen._maybe_generate_block_draft(_make_rt(warm=False), [1, 2, 3], bypass_out=cold_out, **{**base_kw, **overrides}) is None
        assert gen._maybe_generate_block_draft(_make_rt(warm=True), [1, 2, 3], bypass_out=warm_out, **{**base_kw, **overrides}) is None
        assert cold_out == warm_out == {
            "reason": expected_reason,
            "requested_speculation_mode": "auto",
            "executed_speculation_mode": "mtp",
        }

    # ar_mode and mtp_disabled keep include_auto_loaded=False (silent on S-Mode auto).
    ar_out: dict[str, str] = {}
    assert gen._maybe_generate_block_draft(_make_rt(warm=False), [1, 2, 3], bypass_out=ar_out, **{**base_kw, "mode": "ar"}) is None
    assert ar_out == {}

    rt_no_mtp = _make_rt(warm=True)
    rt_no_mtp.mtp_enabled = False
    nomtp_out: dict[str, str] = {}
    assert gen._maybe_generate_block_draft(rt_no_mtp, [1, 2, 3], bypass_out=nomtp_out, **base_kw) is None
    assert nomtp_out == {}


@pytest.mark.parametrize(
    ("hot_count", "hot_bs", "cold_bs", "sign_mode", "scale_dtype"),
    [
        (10, 0, 0, "sandwich", "bfloat16"),
        (10, 32, 64, "sandwich", "bfloat16"),
        (10, 32, 32, "pre", "float16"),
        (10, 64, 32, "post", "float16"),
        (0, 0, 32, "sandwich", "bfloat16"),
        (24, 32, 0, "sandwich", "float16"),
    ],
)
def test_target_head_rows_matches_split_precision_lm_head_dequantize_canonical(
    hot_count: int,
    hot_bs: int,
    cold_bs: int,
    sign_mode: str,
    scale_dtype: str,
) -> None:
    from mtplx.block_draft.model import TargetHead
    from mtplx.kernels.split_lm_head import SplitPrecisionLMHead, SplitPrecisionVocabSpec

    vocab, hidden = 24, 128
    rng = np.random.default_rng(1234 + hot_count + hot_bs + cold_bs)
    weight = mx.array(rng.normal(0.0, 0.25, size=(vocab, hidden)).astype(np.float32))
    perm = rng.permutation(vocab).astype(np.uint32)
    spec = SplitPrecisionVocabSpec(
        vocab_size=vocab,
        hidden_size=hidden,
        hot_count=hot_count,
        hot_bits=8,
        cold_bits=4,
        hot_group_size=64,
        cold_group_size=32,
        hot_block_size=hot_bs,
        cold_block_size=cold_bs,
        sign_mode=sign_mode,
        scale_dtype=scale_dtype,
    )
    head = SplitPrecisionLMHead.from_weight(
        weight,
        spec,
        perm,
        als_iters=1,
        use_metal_merge=False,
        use_metal_fwht=False,
    )
    text_model = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=lambda ids: ids),
        lm_head=head,
        args=SimpleNamespace(tie_word_embeddings=False),
    )
    th = TargetHead(text_model)
    canonical = np.asarray(head.dequantize_canonical(mx.float32))

    # 1D, 2D (mixed hot+cold with repeats), 0D scalar, and empty token_ids shapes.
    for ids_np in (
        np.arange(vocab, dtype=np.int32),
        np.array([[0, vocab - 1, 5, 5], [12, 3, 19, 1]], dtype=np.int32),
        np.array(7, dtype=np.int32),
        np.zeros((2, 0), dtype=np.int32),
    ):
        got = th.rows(mx.array(ids_np))
        assert got.dtype == mx.float32
        assert tuple(got.shape) == (*ids_np.shape, hidden)
        want = canonical[ids_np]
        np.testing.assert_allclose(np.asarray(got), want, rtol=0.0, atol=1e-6)


def test_generate_mtpk_smode_missing_drafter_increments_decline_counter_and_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv(BLOCK_DRAFTER_ENV, raising=False)
    monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False)
    monkeypatch.delenv("MTPLX_COMPUTE_MODE", raising=False)

    empty_fp16 = tmp_path / "NoDrafter-FP16"
    empty_fp16.mkdir()
    rt = _TinyScriptedRuntime(empty_fp16)
    rt.config = {"model_type": "qwen4_moe"}
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr("mtplx.memory_plan.detect_total_ram_bytes", lambda: 128 << 30)

    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        out_lossless = gen.generate_mtpk(
            rt,
            [1, 2, 3],
            max_tokens=1,
            sampler=SamplerConfig(temperature=0.0),
            seed=0,
            stop_token_ids=set(),
            speculative_depth=2,
            compute_mode="lossless",
        )
    assert out_lossless.stats.decline_counters.get("block_draft_no_drafter") == 1

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        out_smode = gen.generate_mtpk(
            rt,
            [1, 2, 3],
            max_tokens=1,
            sampler=SamplerConfig(temperature=0.0),
            seed=0,
            stop_token_ids=set(),
            speculative_depth=2,
            compute_mode="smode_std",
        )
    assert out_smode.stats.decline_counters.get("block_draft_no_drafter") == 1
    assert out_smode.stats.v3_runtime_receipt["decline_counters"].get("block_draft_no_drafter") == 1
    assert any("block_draft_no_drafter=1" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("relative_link", [False, True])
def test_forge_fp16_preserves_block_drafter_symlink_untouched(
    tmp_path: Path,
    relative_link: bool,
) -> None:
    # Target includes a BF16 tensor > 65504 (would overflow FP16 if converted).
    ext_drafter = _make_drafter_dir(
        tmp_path / "external_drafter",
        cfg={
            "model_type": "qwen4_block_drafter",
            "dtype": "bfloat16",
            "block_drafting": {"dtype": "bfloat16"},
        },
    )
    ext_weights = ext_drafter / "model.safetensors"
    _write_safetensors(
        ext_weights,
        {"layers.0.mlp.gate_proj.weight": ("BF16", _bf16(np.array([1.0, 70000.0, -70000.0, 0.25])))},
    )
    orig_cfg_bytes = (ext_drafter / "config.json").read_bytes()
    orig_weights_bytes = ext_weights.read_bytes()

    parent = _make_parent_pack(tmp_path / "packs" / "Model")
    link_target: str | Path = (
        os.path.relpath(ext_drafter, parent) if relative_link else ext_drafter
    )
    os.symlink(link_target, parent / "block_drafter")
    (parent / "SHA256SUMS").write_text("0" * 64 + "  config.json\n", encoding="utf-8")

    sibling = tmp_path / "out" / "Model-FP16"
    manifest = forge_fp16.derive(parent, sibling, log=lambda _line: None)

    # Target model weights and root config are cast to FP16.
    assert _read_tensors(sibling / "model-00001-of-00001.safetensors")["language_model.model.norm.weight"][0] == "F16"
    assert json.loads((sibling / "config.json").read_text(encoding="utf-8"))["text_config"]["dtype"] == "float16"

    # Symlinked block_drafter is dereferenced and APFS-cloned into a portable real dir in BF16.
    sib_drafter = sibling / "block_drafter"
    assert sib_drafter.is_dir() and not sib_drafter.is_symlink()
    assert not (sib_drafter / "config.json").is_symlink()
    assert not (sib_drafter / "model.safetensors").is_symlink()
    assert (sib_drafter / "config.json").read_bytes() == orig_cfg_bytes
    assert (sib_drafter / "model.safetensors").read_bytes() == orig_weights_bytes
    assert _read_tensors(sib_drafter / "model.safetensors")["layers.0.mlp.gate_proj.weight"][0] == "BF16"
    # External source remains untouched.
    assert (ext_drafter / "config.json").read_bytes() == orig_cfg_bytes
    assert ext_weights.read_bytes() == orig_weights_bytes
    assert "block_drafter/config.json" in manifest["files_copied"]
    assert "block_drafter/model.safetensors" in manifest["files_copied"]
    assert all(not r["name"].startswith("block_drafter") for r in manifest["safetensors"])
    sums = {
        line.split("  ", 1)[1]: line.split("  ", 1)[0]
        for line in (sibling / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    }
    assert sums["block_drafter/config.json"] == hashlib.sha256(orig_cfg_bytes).hexdigest()
    assert sums["block_drafter/model.safetensors"] == hashlib.sha256(orig_weights_bytes).hexdigest()


def test_forge_fp16_preserves_block_drafter_real_dir_in_bf16_without_casting(
    tmp_path: Path,
) -> None:
    parent = _make_parent_pack(tmp_path / "Model")
    drafter = _make_drafter_dir(
        parent / "block_drafter",
        cfg={
            "model_type": "qwen4_block_drafter",
            "dtype": "bfloat16",
            "torch_dtype": "bfloat16",
            "block_drafting": {"dtype": "bfloat16"},
        },
    )
    # Magnitude 70000 exceeds FP16 max (65504); casting would raise Fp16SiblingError.
    drafter_weights = drafter / "model.safetensors"
    _write_safetensors(
        drafter_weights,
        {"layers.0.mlp.down_proj.weight": ("BF16", _bf16(np.array([0.5, 70000.0, -80000.0, 2.0])))},
    )
    nested_blob = tmp_path / "shared_blob.bin"
    nested_blob.write_bytes(b"bf16-drafter-aux")
    os.symlink(nested_blob, drafter / "aux.bin")
    (parent / "SHA256SUMS").write_text("0" * 64 + "  config.json\n", encoding="utf-8")

    sibling = tmp_path / "Model-FP16"
    manifest = forge_fp16.derive(parent, sibling, log=lambda _line: None)

    # Root pack converted to FP16.
    assert _read_tensors(sibling / "model-00001-of-00001.safetensors")["language_model.model.norm.weight"][0] == "F16"
    assert json.loads((sibling / "config.json").read_text(encoding="utf-8"))["text_config"]["dtype"] == "float16"

    # Bundled block_drafter stays BF16 byte-for-byte (both safetensors and config.json).
    sib_drafter = sibling / "block_drafter"
    assert sib_drafter.is_dir() and not sib_drafter.is_symlink()
    assert (sib_drafter / "model.safetensors").read_bytes() == drafter_weights.read_bytes()
    assert _read_tensors(sib_drafter / "model.safetensors")["layers.0.mlp.down_proj.weight"][0] == "BF16"
    assert (sib_drafter / "config.json").read_bytes() == (drafter / "config.json").read_bytes()
    sib_cfg = json.loads((sib_drafter / "config.json").read_text(encoding="utf-8"))
    assert sib_cfg["dtype"] == "bfloat16"
    assert sib_cfg["torch_dtype"] == "bfloat16"
    assert sib_cfg["block_drafting"]["dtype"] == "bfloat16"
    assert (sib_drafter / "aux.bin").is_file() and not (sib_drafter / "aux.bin").is_symlink()
    assert (sib_drafter / "aux.bin").read_bytes() == b"bf16-drafter-aux"

    assert all(not r["name"].startswith("block_drafter") for r in manifest["safetensors"])
    assert "block_drafter/model.safetensors" in manifest["files_copied"]
    assert "block_drafter/config.json" in manifest["files_copied"]
    assert "block_drafter/aux.bin" in manifest["files_copied"]

    # SHA256SUMS includes every dereferenced block_drafter file with matching digests.
    sums = {
        line.split("  ", 1)[1]: line.split("  ", 1)[0]
        for line in (sibling / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    }
    assert sums["block_drafter/model.safetensors"] == hashlib.sha256(drafter_weights.read_bytes()).hexdigest()
    assert sums["block_drafter/config.json"] == hashlib.sha256((drafter / "config.json").read_bytes()).hexdigest()
    assert sums["block_drafter/aux.bin"] == hashlib.sha256(b"bf16-drafter-aux").hexdigest()
