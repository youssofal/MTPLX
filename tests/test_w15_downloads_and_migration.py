"""Pure-CPU unit tests for W15: resilient downloads, atomic updates, repair-needed
validation, Inkling DFlash2 load gating + delta optional-drafter install,
occupied-port model/mode guard, and CLI plan/JSON hygiene.
"""

from __future__ import annotations

import errno
import hashlib
import json
import ssl
import struct
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mtplx import cli, default_models, hf_loader, model_updates
from mtplx.commands import public
from mtplx.hf_loader import (
    DownloadCancelledError,
    PullTransferError,
    RepoFile,
    SOURCE_MARKER_FILE,
    TRANSFER_MARKER_FILE,
    cached_model_is_complete,
    inspect_required_pack_files,
    pull_model,
    sanitize_download_text,
)
from mtplx.model_updates import (
    STATE_CURRENT,
    STATE_REPAIR_NEEDED,
    check_model_updates,
    install_optional_drafter,
    optional_drafter_status,
    update_cached_model,
)
from mtplx.models.inkling.dflash2.config import (
    DFLASH2_MODE_ENV,
    DFLASH2_PATH_ENV,
    dflash2_dir_has_weights,
    dflash2_load_requested,
    resolve_dflash2_dir,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _HttpError(RuntimeError):
    def __init__(self, message: str, *, status_code: int, response: Any = None) -> None:
        super().__init__(message)
        self.response = response or SimpleNamespace(status_code=status_code, headers={})


class _ScriptedResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        chunks: list[bytes | BaseException] = (),
        headers: dict[str, str] | None = None,
        url: str | None = None,
        history: list[Any] | None = None,
        error_text: str | None = None,
    ) -> None:
        self.status_code = status_code
        self._chunks = list(chunks)
        self.headers = {} if headers is None else dict(headers)
        self.url = url
        self.history = list(history or [])
        self._error_text = error_text

    def __enter__(self) -> _ScriptedResponse:
        return self

    def __exit__(self, *_exc: Any) -> None:
        return None

    def iter_content(self, chunk_size: int = 1024):
        del chunk_size
        for item in self._chunks:
            if isinstance(item, BaseException):
                raise item
            yield item

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            msg = self._error_text or f"HTTP {self.status_code} for {self.url or 'hub'}"
            raise _HttpError(msg, status_code=self.status_code, response=self)


def _install_scripted_hub(
    monkeypatch: pytest.MonkeyPatch,
    *,
    files_meta: dict[str, dict[str, Any]],
    handler: Any,
    sha: str = "a" * 40,
    model_info_failures: list[BaseException] | None = None,
) -> dict[str, Any]:
    calls: dict[str, Any] = {"urls": [], "ranges": [], "model_info_calls": 0}
    pending_info_errors = list(model_info_failures or [])

    class FakeApi:
        def model_info(self, **_kwargs: Any):
            calls["model_info_calls"] += 1
            if pending_info_errors:
                raise pending_info_errors.pop(0)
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
            return SimpleNamespace(sha=sha, siblings=siblings)

    class FakeSession:
        def get(self, url: str, headers: dict[str, str] | None = None, **_kwargs: Any):
            hdrs = dict(headers or {})
            calls["urls"].append(url)
            calls["ranges"].append(hdrs.get("Range"))
            filename = url.split("/resolve/", 1)[1].split("/", 1)[1]
            return handler(filename, url, hdrs)

    def fake_hub_url(*, repo_id: str, filename: str, revision: str | None = None) -> str:
        rev = revision or "main"
        return f"https://huggingface.co/{repo_id}/resolve/{rev}/{filename}"

    def fake_raise(resp: Any) -> None:
        resp.raise_for_status()

    fake_hub = SimpleNamespace(
        HfApi=FakeApi,
        hf_hub_url=fake_hub_url,
        get_session=lambda: FakeSession(),
        snapshot_download=lambda **_kw: pytest.fail("unexpected snapshot_download"),
    )
    fake_utils = SimpleNamespace(
        build_hf_headers=lambda **_kw: {"User-Agent": "mtplx-test"},
        hf_raise_for_status=fake_raise,
        disable_progress_bars=lambda: None,
        enable_progress_bars=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", fake_utils)
    monkeypatch.setattr(hf_loader, "use_system_trust_store", lambda: {})
    return calls


def _dflash2_config_dict() -> dict[str, Any]:
    return {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 2304,
        "num_hidden_layers": 5,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 144,
        "intermediate_size": 6144,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "sliding_window": 2048,
        "vocab_size": 201024,
        "is_causal": False,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "final_logit_softcapping": 30.0,
            "mask_token_id": 200056,
            "selector_rank": 256,
            "selector_softcap_mode": "after_correction",
            "selector_top_k": 16,
            "target_layer_ids": [5, 23, 41, 48],
        },
    }


def _make_minimal_pack(root: Path, name: str = "owner--pack") -> Path:
    pack = root / name
    pack.mkdir(parents=True, exist_ok=True)
    (pack / "config.json").write_text('{"model_type": "qwen3_5"}\n', encoding="utf-8")
    (pack / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    (pack / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}) + "\n",
        encoding="utf-8",
    )
    (pack / "model-00001-of-00001.safetensors").write_bytes(b"trunk-weights")
    return pack


# ---------------------------------------------------------------------------
# 1. Resilient per-shard retry & resume
# ---------------------------------------------------------------------------


def test_p1_4_resumes_across_timeout_429_503_short_body_and_403_redirect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"0123456789abcdef"
    digest = hashlib.sha256(payload).hexdigest()
    cfg = b"{}\n"
    idx = json.dumps({"weight_map": {"w": "shard.safetensors"}}).encode("utf-8")

    files_meta = {
        "config.json": {"size": len(cfg), "blob_id": "b-cfg", "sha256": hashlib.sha256(cfg).hexdigest()},
        "model.safetensors.index.json": {"size": len(idx), "blob_id": "b-idx", "sha256": hashlib.sha256(idx).hexdigest()},
        "shard.safetensors": {"size": len(payload), "blob_id": "b-shard", "sha256": digest},
    }
    shard_attempt = 0

    def handler(filename: str, url: str, headers: dict[str, str]):
        nonlocal shard_attempt
        if filename == "config.json":
            return _ScriptedResponse(chunks=[cfg], url=url)
        if filename == "model.safetensors.index.json":
            return _ScriptedResponse(chunks=[idx], url=url)
        shard_attempt += 1
        if shard_attempt == 1:
            # Deliver 4 bytes then hit a read timeout.
            assert "Range" not in headers
            return _ScriptedResponse(chunks=[payload[:4], TimeoutError("read timed out")], url=url)
        if shard_attempt == 2:
            # 429 with numeric Retry-After > 60s -> must be capped at 60s.
            assert headers.get("Range") == "bytes=4-"
            return _ScriptedResponse(status_code=429, headers={"Retry-After": "120"}, url=url)
        if shard_attempt == 3:
            # 429 with modest numeric Retry-After=7.
            assert headers.get("Range") == "bytes=4-"
            return _ScriptedResponse(status_code=429, headers={"Retry-After": "7"}, url=url)
        if shard_attempt == 4:
            # 503 transient outage.
            assert headers.get("Range") == "bytes=4-"
            return _ScriptedResponse(status_code=503, url=url)
        if shard_attempt == 5:
            # 403 from expired presigned CDN redirect with secret query string.
            assert headers.get("Range") == "bytes=4-"
            signed = "https://cdn-lfs.hf.co/obj?X-Amz-Signature=TOPSECRET999&Expires=1"
            return _ScriptedResponse(
                status_code=403,
                url=signed,
                history=[SimpleNamespace(status_code=302)],
                error_text=f"403 Forbidden for {signed} Bearer hf_secretToken123456",
            )
        if shard_attempt == 6:
            # Short 206 body (writes bytes 4..9 then closes early).
            assert headers.get("Range") == "bytes=4-"
            return _ScriptedResponse(
                status_code=206,
                headers={"Content-Range": f"bytes 4-15/{len(payload)}"},
                chunks=[payload[4:10]],
                url=url,
            )
        # Attempt 7 finishes remaining bytes 10..16.
        assert headers.get("Range") == "bytes=10-"
        return _ScriptedResponse(
            status_code=206,
            headers={"Content-Range": f"bytes 10-15/{len(payload)}"},
            chunks=[payload[10:]],
            url=url,
        )

    calls = _install_scripted_hub(
        monkeypatch,
        files_meta=files_meta,
        handler=handler,
        model_info_failures=[ConnectionResetError("metadata reset")],
    )
    events: list[dict[str, Any]] = []
    slept: list[float] = []

    result = pull_model(
        "owner/resilient",
        cache_dir=tmp_path,
        progress_callback=events.append,
        progress_interval_s=0.0,
        sleep_fn=slept.append,
    )

    dest = Path(result["path"])
    assert (dest / "shard.safetensors").read_bytes() == payload
    assert not (dest / "shard.safetensors.incomplete").exists()
    assert not (dest / TRANSFER_MARKER_FILE).exists()

    # Every shard request reopened the canonical Hub resolve URL.
    shard_urls = [u for u in calls["urls"] if u.endswith("/shard.safetensors")]
    assert len(shard_urls) == 7
    assert all(u.startswith("https://huggingface.co/owner/resilient/resolve/") for u in shard_urls)

    retry_events = [e for e in events if e.get("event") == "retrying"]
    shard_retries = [e for e in retry_events if e.get("file") == "shard.safetensors"]
    assert len(shard_retries) == 6
    assert [e["attempt"] for e in shard_retries] == [1, 2, 3, 4, 5, 6]
    assert shard_retries[0]["byte_offset"] == 4
    assert shard_retries[1]["next_delay_s"] == pytest.approx(60.0)
    assert shard_retries[2]["next_delay_s"] == pytest.approx(7.0)
    assert shard_retries[3]["http_status"] == 503
    assert shard_retries[4]["http_status"] == 403
    assert shard_retries[5]["byte_offset"] == 10
    # Signed query strings & tokens scrubbed everywhere.
    serialized = json.dumps(events)
    assert "TOPSECRET999" not in serialized
    assert "X-Amz-Signature" not in serialized
    assert "hf_secretToken123456" not in serialized
    assert sum(slept) > 0


def test_p1_4_signed_redirect_403_refreshes_only_once_and_permanent_errors_never_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"abcdefgh"
    digest = hashlib.sha256(payload).hexdigest()
    files_meta = {
        "config.json": {"size": len(payload), "blob_id": "b1", "sha256": digest},
    }

    # 1) Signed redirect 403 twice -> refreshes ONCE (2 total GETs), then fails with 403.
    signed = "https://cdn-lfs.hf.co/obj?X-Amz-Signature=LEAKME"
    calls = _install_scripted_hub(
        monkeypatch,
        files_meta=files_meta,
        handler=lambda _fn, _url, _hdr: _ScriptedResponse(
            status_code=403,
            url=signed,
            history=[SimpleNamespace(status_code=302)],
            error_text=f"403 for {signed}",
        ),
    )
    events: list[dict[str, Any]] = []
    with pytest.raises(PullTransferError) as exc_info:
        pull_model(
            "owner/signed403",
            cache_dir=tmp_path / "c1",
            progress_callback=events.append,
            sleep_fn=lambda _s: None,
        )
    assert len(calls["urls"]) == 2
    assert exc_info.value.http_status == 403
    assert exc_info.value.phase == "download"
    assert "LEAKME" not in str(exc_info.value)

    # 2) Canonical 403, 401, 404, TLS verify failure, ENOSPC -> ZERO retries (1 GET).
    permanent_cases: list[tuple[str, Any, int | None]] = [
        ("canonical_403", lambda _fn, url, _h: _ScriptedResponse(status_code=403, url=url), 403),
        ("http_401", lambda _fn, url, _h: _ScriptedResponse(status_code=401, url=url), 401),
        ("http_404", lambda _fn, url, _h: _ScriptedResponse(status_code=404, url=url), 404),
        (
            "tls",
            lambda _fn, _u, _h: (_ for _ in ()).throw(
                ssl.SSLCertVerificationError(1, "CERTIFICATE_VERIFY_FAILED")
            ),
            None,
        ),
        (
            "enospc",
            lambda _fn, _u, _h: _ScriptedResponse(
                chunks=[OSError(errno.ENOSPC, "No space left on device")]
            ),
            None,
        ),
    ]
    for name, handler, expected_status in permanent_cases:
        c = _install_scripted_hub(monkeypatch, files_meta=files_meta, handler=handler)
        ev: list[dict[str, Any]] = []
        with pytest.raises(PullTransferError) as ei:
            pull_model(
                f"owner/{name}",
                cache_dir=tmp_path / name,
                progress_callback=ev.append,
                sleep_fn=lambda _s: None,
            )
        assert len(c["urls"]) == 1, name
        assert not [e for e in ev if e.get("event") == "retrying"], name
        assert ei.value.http_status == expected_status, name


def test_p1_4_strict_206_content_range_rejects_wrong_offset_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"abcdefgh"
    digest = hashlib.sha256(payload).hexdigest()
    files_meta = {
        "config.json": {"size": 3, "blob_id": "bc", "sha256": hashlib.sha256(b"{}\n").hexdigest()},
        "model.safetensors": {"size": len(payload), "blob_id": "bm", "sha256": digest},
    }
    shard_calls = 0

    def handler(filename: str, url: str, headers: dict[str, str]):
        nonlocal shard_calls
        if filename == "config.json":
            return _ScriptedResponse(chunks=[b"{}\n"], url=url)
        shard_calls += 1
        if shard_calls == 1:
            return _ScriptedResponse(chunks=[payload[:3], TimeoutError("drop")], url=url)
        if shard_calls == 2:
            # Server sends mismatched start offset 0 instead of 3!
            assert headers.get("Range") == "bytes=3-"
            return _ScriptedResponse(
                status_code=206,
                headers={"Content-Range": f"bytes 0-7/{len(payload)}"},
                chunks=[payload],
                url=url,
            )
        # After rejecting the bad 206, downloader resets partial and fetches cleanly from 0.
        assert "Range" not in headers
        return _ScriptedResponse(status_code=200, chunks=[payload], url=url)

    _install_scripted_hub(monkeypatch, files_meta=files_meta, handler=handler)
    events: list[dict[str, Any]] = []
    res = pull_model(
        "owner/range",
        cache_dir=tmp_path,
        progress_callback=events.append,
        sleep_fn=lambda _s: None,
    )
    assert (Path(res["path"]) / "model.safetensors").read_bytes() == payload
    assert shard_calls == 3


def test_p1_4_cancel_event_aborts_during_backoff_and_cli_emits_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = b"abcdefgh"
    files_meta = {
        "model.safetensors": {
            "size": len(payload),
            "blob_id": "b1",
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    }
    _install_scripted_hub(
        monkeypatch,
        files_meta=files_meta,
        handler=lambda _fn, url, _h: _ScriptedResponse(status_code=503, url=url),
    )
    cancel = threading.Event()
    slices = 0

    def cancel_on_first_slice(_dt: float) -> None:
        nonlocal slices
        slices += 1
        cancel.set()

    with pytest.raises(DownloadCancelledError) as exc_info:
        pull_model(
            "owner/cancel",
            cache_dir=tmp_path,
            progress_callback=lambda _e: None,
            cancel_event=cancel,
            sleep_fn=cancel_on_first_slice,
        )
    assert slices == 1
    assert exc_info.value.cancel_origin == "cancel_event"
    assert exc_info.value.phase == "download"

    # CLI pull --progress-json emits sanitized structured terminal failure fields.
    def fake_pull_fail(*_a: Any, **_kw: Any):
        raise PullTransferError(
            "failed GET https://cdn.example/x?X-Amz-Signature=SECRET Bearer hf_abc123456789",
            phase="download",
            file="shard.safetensors",
            http_status=503,
            elapsed_since_last_bytes_s=12.5,
        )

    monkeypatch.setattr(hf_loader, "pull_model", fake_pull_fail)
    rc = public.cmd_pull_public(
        SimpleNamespace(model="owner/x", progress_json=True, json=False, cache_dir=str(tmp_path), revision=None)
    )
    assert rc == 1
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    failed = [row for row in lines if row.get("event") == "failed"][-1]
    assert failed["phase"] == "download"
    assert failed["http_status"] == 503
    assert failed["elapsed_since_last_bytes_s"] == 12.5
    assert failed["cancel_origin"] is None
    assert "SECRET" not in failed["detail"]
    assert "hf_abc123456789" not in failed["detail"]
    assert sanitize_download_text("https://user:pass@h.co/p?sig=1") == "https://<redacted>@h.co/p"


# ---------------------------------------------------------------------------
# 2. Atomic sidecar/model updates & transfer marker discipline
# ---------------------------------------------------------------------------


def test_p1_5_interrupted_resized_sidecar_update_keeps_old_working_file_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old_mtp = b"O" * 100
    new_mtp = b"N" * 60
    cfg = json.dumps({"mlx_lm_extra_tensors": {"mtp_file": "mtp.safetensors"}}).encode("utf-8")
    trunk = b"trunk-bytes-v1"
    idx = json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}).encode("utf-8")

    pack = tmp_path / "owner--pack"
    pack.mkdir()
    (pack / "config.json").write_bytes(cfg)
    (pack / "model.safetensors.index.json").write_bytes(idx)
    (pack / "model-00001-of-00001.safetensors").write_bytes(trunk)
    (pack / "mtp.safetensors").write_bytes(old_mtp)

    sha_old = "1" * 40
    sha_new = "2" * 40
    (pack / SOURCE_MARKER_FILE).write_text(
        json.dumps(
            {
                "repo_id": "owner/pack",
                "resolved_sha": sha_old,
                "files": {
                    "config.json": {"size": len(cfg), "blob_id": "b-cfg", "sha256": hashlib.sha256(cfg).hexdigest()},
                    "model.safetensors.index.json": {"size": len(idx), "blob_id": "b-idx", "sha256": hashlib.sha256(idx).hexdigest()},
                    "model-00001-of-00001.safetensors": {"size": len(trunk), "blob_id": "b-trunk", "sha256": hashlib.sha256(trunk).hexdigest()},
                    "mtp.safetensors": {"size": len(old_mtp), "blob_id": "b-mtp-old", "sha256": hashlib.sha256(old_mtp).hexdigest()},
                },
            }
        ),
        encoding="utf-8",
    )

    remote_meta = {
        "config.json": {"size": len(cfg), "blob_id": "b-cfg", "sha256": hashlib.sha256(cfg).hexdigest()},
        "model.safetensors.index.json": {"size": len(idx), "blob_id": "b-idx", "sha256": hashlib.sha256(idx).hexdigest()},
        "model-00001-of-00001.safetensors": {"size": len(trunk), "blob_id": "b-trunk", "sha256": hashlib.sha256(trunk).hexdigest()},
        "mtp.safetensors": {"size": len(new_mtp), "blob_id": "b-mtp-new", "sha256": hashlib.sha256(new_mtp).hexdigest()},
    }

    # Interrupted download writes 20 bytes into mtp.safetensors.incomplete then fails.
    def interrupt_handler(filename: str, url: str, _hdrs: dict[str, str]):
        assert filename == "mtp.safetensors", f"unchanged file {filename} must not re-download"
        return _ScriptedResponse(chunks=[new_mtp[:20], TimeoutError("link dropped")], url=url)

    _install_scripted_hub(monkeypatch, files_meta=remote_meta, handler=interrupt_handler, sha=sha_new)
    with pytest.raises(PullTransferError):
        pull_model(
            "owner/pack",
            cache_dir=tmp_path,
            revision=sha_new,
            force_sync=True,
            destination=pack,
            progress_callback=lambda _e: None,
            max_retries=0,
        )

    # Old working 100-byte sidecar MUST still exist and be untouched!
    assert (pack / "mtp.safetensors").read_bytes() == old_mtp
    assert (pack / "mtp.safetensors.incomplete").read_bytes() == new_mtp[:20]
    assert cached_model_is_complete(pack) is True
    # Transfer marker MUST NOT claim mtp.safetensors has landed.
    transfer = json.loads((pack / TRANSFER_MARKER_FILE).read_text(encoding="utf-8"))
    assert "mtp.safetensors" not in (transfer.get("landed") or [])
    landed_ids = hf_loader._recorded_file_identities(pack, "owner/pack", for_partial=False)
    assert landed_ids["mtp.safetensors"][0] == "b-mtp-old"

    # Low-disk check accounts for remaining delta while old file stays on disk.
    monkeypatch.setattr(hf_loader.shutil, "disk_usage", lambda _r: SimpleNamespace(free=1 * 1024**3))
    with pytest.raises(PullTransferError, match="insufficient free disk space"):
        pull_model(
            "owner/pack",
            cache_dir=tmp_path,
            revision=sha_new,
            force_sync=True,
            destination=pack,
            progress_callback=lambda _e: None,
        )
    assert (pack / "mtp.safetensors").read_bytes() == old_mtp

    # Resume with ample disk finishes remaining 40 bytes and atomically swaps.
    monkeypatch.setattr(hf_loader.shutil, "disk_usage", lambda _r: SimpleNamespace(free=100 * 1024**3))

    def resume_handler(filename: str, url: str, hdrs: dict[str, str]):
        assert filename == "mtp.safetensors"
        assert hdrs.get("Range") == "bytes=20-"
        return _ScriptedResponse(
            status_code=206,
            headers={"Content-Range": f"bytes 20-59/{len(new_mtp)}"},
            chunks=[new_mtp[20:]],
            url=url,
        )

    _install_scripted_hub(monkeypatch, files_meta=remote_meta, handler=resume_handler, sha=sha_new)
    res = pull_model(
        "owner/pack",
        cache_dir=tmp_path,
        revision=sha_new,
        force_sync=True,
        destination=pack,
        progress_callback=lambda _e: None,
    )
    assert res["resolved_sha"] == sha_new
    assert (pack / "mtp.safetensors").read_bytes() == new_mtp
    assert not (pack / "mtp.safetensors.incomplete").exists()
    assert not (pack / TRANSFER_MARKER_FILE).exists()


def test_p1_5_same_size_rollback_scrubs_stale_transfer_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack = _make_minimal_pack(tmp_path)
    (pack / "mtp.safetensors").write_bytes(b"old!")
    (pack / SOURCE_MARKER_FILE).write_text(
        json.dumps(
            {
                "repo_id": "owner/pack",
                "resolved_sha": "sha-old",
                "files": {"mtp.safetensors": {"size": 4, "blob_id": "blob-old"}},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        model_updates,
        "_query_repo_snapshot",
        lambda _r, revision=None: (
            "sha-new",
            {"mtp.safetensors": {"size": 4, "blob_id": "blob-new"}},
        ),
    )

    def failing_pull(repo_id: str, **kwargs: Any):
        dest = Path(kwargs["destination"])
        # Simulate transfer marker recorded replacement identity before crash.
        (dest / TRANSFER_MARKER_FILE).write_text(
            json.dumps(
                {
                    "schema": 2,
                    "repo_id": repo_id,
                    "revision": "sha-new",
                    "files": {"mtp.safetensors": {"blob_id": "blob-new"}},
                    "landed": ["mtp.safetensors"],
                }
            ),
            encoding="utf-8",
        )
        (dest / "mtp.safetensors").write_bytes(b"new!")
        raise RuntimeError("interrupted mid-update")

    monkeypatch.setattr(model_updates, "pull_model", failing_pull)
    manifest = {"schema": 1, "models": {"owner/pack": {"revision": "sha-new"}}}
    with pytest.raises(RuntimeError, match="interrupted mid-update"):
        update_cached_model("owner/pack", cache_dir=tmp_path, manifest=manifest)

    assert (pack / "mtp.safetensors").read_bytes() == b"old!"
    assert not (pack / "mtp.safetensors.stale").exists()
    # Stale transfer marker must NOT vouch for blob-new over restored old bytes!
    assert not (pack / TRANSFER_MARKER_FILE).exists()
    identities = hf_loader._recorded_file_identities(pack, "owner/pack", for_partial=False)
    assert identities["mtp.safetensors"][0] == "blob-old"


# ---------------------------------------------------------------------------
# 3. Required-component validation before reporting current
# ---------------------------------------------------------------------------


def test_p1_6_missing_out_of_index_ngram_sidecar_returns_repair_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack = tmp_path / "Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
    pack.mkdir()
    cfg = {
        "model_type": "qwen4_moe",
        "text_config": {"ngram_sidecar": True},
        "mlx_lm_extra_tensors": {
            "mtp_file": "mtp.safetensors",
            "ngram_file": "ngram-table.safetensors",
        },
    }
    cfg_bytes = json.dumps(cfg).encode("utf-8")
    idx_bytes = json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}).encode("utf-8")
    trunk_bytes = b"trunk"
    mtp_bytes = b"mtp-head"
    (pack / "config.json").write_bytes(cfg_bytes)
    (pack / "model.safetensors.index.json").write_bytes(idx_bytes)
    (pack / "model-00001-of-00001.safetensors").write_bytes(trunk_bytes)
    (pack / "mtp.safetensors").write_bytes(mtp_bytes)
    # ngram-table.safetensors deliberately missing!

    sha = "c" * 40
    marker = {
        "repo_id": "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed",
        "resolved_sha": sha,
        "files": {
            "config.json": {"size": len(cfg_bytes), "blob_id": "bc"},
            "model.safetensors.index.json": {"size": len(idx_bytes), "blob_id": "bi"},
            "model-00001-of-00001.safetensors": {"size": len(trunk_bytes), "blob_id": "bt"},
            "mtp.safetensors": {"size": len(mtp_bytes), "blob_id": "bm"},
            "ngram-table.safetensors": {"size": 12_800_000_000, "blob_id": "bn"},
        },
    }
    (pack / SOURCE_MARKER_FILE).write_text(json.dumps(marker), encoding="utf-8")

    # Fast-stat never hashes the trunk.
    monkeypatch.setattr(
        hf_loader, "_file_sha256", lambda _p: pytest.fail("must not SHA-hash trunk on check")
    )
    assert cached_model_is_complete(pack) is False
    req = inspect_required_pack_files(pack, marker=marker)
    assert req["ok"] is False
    assert req["missing_files"] == ("ngram-table.safetensors",)
    assert req["repair_bytes"] == 12_800_000_000

    manifest = {
        "schema": 1,
        "models": {"Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed": {"revision": sha}},
    }
    rows = check_model_updates(cache_dir=tmp_path, manifest=manifest, use_hub_fallback=False)
    assert len(rows) == 1
    row = rows[0]
    assert row.state == STATE_REPAIR_NEEDED
    assert row.changed_files == ("ngram-table.safetensors",)
    assert row.missing_files == ("ngram-table.safetensors",)
    assert row.update_bytes == 12_800_000_000
    assert row.optional_drafter is not None
    assert row.optional_drafter["kind"] == "block_drafter"
    assert row.optional_drafter["target_subdir"] == "block_drafter"

    # Once present with exact byte size -> current.
    marker["files"]["ngram-table.safetensors"]["size"] = 9
    (pack / SOURCE_MARKER_FILE).write_text(json.dumps(marker), encoding="utf-8")
    (pack / "ngram-table.safetensors").write_bytes(b"123456789")
    assert cached_model_is_complete(pack) is True
    rows_ok = check_model_updates(cache_dir=tmp_path, manifest=manifest, use_hub_fallback=False)
    assert rows_ok[0].state == STATE_CURRENT

    # Wrong size on configured MTP sidecar -> repair-needed with wrong_size_files.
    (pack / "mtp.safetensors").write_bytes(b"x")
    rows_bad_mtp = check_model_updates(cache_dir=tmp_path, manifest=manifest, use_hub_fallback=False)
    assert rows_bad_mtp[0].state == STATE_REPAIR_NEEDED
    assert rows_bad_mtp[0].wrong_size_files == ("mtp.safetensors",)
    assert rows_bad_mtp[0].update_bytes == len(mtp_bytes)


def test_p1_6_models_auto_update_includes_repair_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    updated_calls: list[tuple[str, str | None]] = []
    repair_row = model_updates.ModelUpdateStatus(
        repo_id="owner/broken",
        path=str(tmp_path / "owner--broken"),
        state=STATE_REPAIR_NEEDED,
        local_revision="sha-1",
        remote_revision="sha-1",
        source="manifest",
        update_bytes=1234,
        changed_files=("ngram-table.safetensors",),
        missing_files=("ngram-table.safetensors",),
        is_primary=True,
    )
    monkeypatch.setattr(model_updates, "fetch_models_manifest", lambda: {"schema": 1, "models": {}})
    monkeypatch.setattr(model_updates, "check_model_updates", lambda **_kw: [repair_row])

    def fake_update(repo: str, **kw: Any):
        updated_calls.append((repo, kw.get("destination_path")))
        return {"repo_id": repo, "path": kw.get("destination_path"), "resolved_sha": "sha-1", "size_bytes": 1234, "started_size_bytes": 0}

    monkeypatch.setattr(model_updates, "update_cached_model", fake_update)
    rc = public._cmd_models_update(
        SimpleNamespace(cache_dir=str(tmp_path), json=True, progress_json=False, installed_path=None),
        [],
    )
    assert rc == 0
    assert updated_calls == [("owner/broken", str(tmp_path / "owner--broken"))]
    out = json.loads(capsys.readouterr().out)
    assert out["updated"][0]["repo_id"] == "owner/broken"


# ---------------------------------------------------------------------------
# 4. Inkling DFlash2 load gate + optional drafter delta install
# ---------------------------------------------------------------------------


def test_p0_1_inkling_dflash2_gating_absent_present_and_config_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from mtplx.models.inkling.runtime import _maybe_attach_inkling_dflash2

    monkeypatch.delenv(DFLASH2_MODE_ENV, raising=False)
    monkeypatch.delenv(DFLASH2_PATH_ENV, raising=False)
    monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False)
    monkeypatch.delenv("MTPLX_COMPUTE_MODE", raising=False)

    # Clear shared HF cache resolution via isolated cache_roots.
    empty_hf_cache = tmp_path / "empty_hf_cache"
    empty_hf_cache.mkdir()
    populated_hf_cache = tmp_path / "populated_hf_cache"
    snap = populated_hf_cache / "models--incoai--Inkling-2-Mini-DFlash2" / "snapshots" / "4f9088ea"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps(_dflash2_config_dict()), encoding="utf-8")
    (snap / "model.safetensors").write_bytes(b"fake-dflash2-weights")

    pack = tmp_path / "inkling-pack"
    pack.mkdir()
    (pack / SOURCE_MARKER_FILE).write_text(
        json.dumps({"repo_id": "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed"}),
        encoding="utf-8",
    )
    text_cfg = {"hidden_size": 2304, "num_hidden_layers": 24, "vocab_size": 201024}

    attach_calls: list[Path] = []

    def fake_attach(_tcfg, _path, *, explicit_path, **_kw):
        attach_calls.append(Path(explicit_path))
        return SimpleNamespace(source=Path(explicit_path))

    # A. Default lossless on any Apple Silicon Mac >=32 GB requests DFlash2 automatically
    #    for Inkling, attaches when populated, falls back cleanly to DSpark when
    #    absent/config-only, and skips cleanly on --speculation mtp or <32 GB (24 GB).
    monkeypatch.setattr("mtplx.nax_detect.nax_available", lambda: True)
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "64G")
    assert dflash2_load_requested() == (True, "lossless_default_dflash2")
    assert dflash2_load_requested(speculation_mode="mtp") == (False, "speculation_mtp")
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "24G")
    assert dflash2_load_requested() == (False, "lossless_default")
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "32G")
    monkeypatch.setattr("mtplx.nax_detect.nax_available", lambda: False)
    assert dflash2_load_requested() == (True, "lossless_default_dflash2")

    # On eligible M1-M4 32 GB, populated HF cache attaches cleanly in Lossless auto.
    bridge, status = _maybe_attach_inkling_dflash2(
        pack, text_cfg, target_unembed=None, cache_roots=[populated_hf_cache], attach_fn=fake_attach
    )
    assert bridge is not None
    assert status["selected_drafter"] == "dflash2"
    assert status["source_dir"] == str(snap)
    assert attach_calls == [snap]
    attach_calls.clear()

    # On 24 GB (below 32 GB Inkling floor), Lossless auto stays on bundled DSpark.
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "24G")
    bridge, status = _maybe_attach_inkling_dflash2(
        pack, text_cfg, target_unembed=None, cache_roots=[populated_hf_cache], attach_fn=fake_attach
    )
    assert bridge is None
    assert status["selected_drafter"] == "dspark"
    assert status["reason"] == "lossless_default"
    assert attach_calls == []
    monkeypatch.setattr("mtplx.nax_detect.nax_available", lambda: True)
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "64G")

    # Even with config-only <model_dir>/drafter/ and empty HF cache, lossless never crashes
    # and falls back silently to DSpark (no loud stderr WARNING under lossless auto).
    drafter_dir = pack / "drafter"
    drafter_dir.mkdir()
    (drafter_dir / "config.json").write_text(json.dumps(_dflash2_config_dict()), encoding="utf-8")
    assert dflash2_dir_has_weights(drafter_dir) is False
    assert resolve_dflash2_dir(pack, allow_hf_cache=False) == drafter_dir
    assert resolve_dflash2_dir(pack, allow_hf_cache=False, require_weights=True) is None

    bridge, status = _maybe_attach_inkling_dflash2(
        pack, text_cfg, target_unembed=None, cache_roots=[empty_hf_cache], attach_fn=fake_attach
    )
    assert bridge is None
    assert status["selected_drafter"] == "dspark"
    assert status["requested"] is False
    assert "WARNING" not in capsys.readouterr().err
    assert attach_calls == []

    # B. Under --speculation block-drafter with config-only drafter/: warn loudly with install cmd, NO crash!
    bridge, status = _maybe_attach_inkling_dflash2(
        pack,
        text_cfg,
        target_unembed=None,
        speculation_mode="block-drafter",
        cache_roots=[empty_hf_cache],
        attach_fn=fake_attach,
    )
    assert bridge is None
    assert status["selected_drafter"] == "dspark"
    assert status["reason"] == "drafter_missing_weights"
    assert "mtplx models --install-drafter" in status["install_command"]
    err = capsys.readouterr().err
    assert "WARNING" in err
    assert "mtplx models --install-drafter" in err
    assert attach_calls == []

    # C. Absent drafter under S-Mode -> warn loudly with install cmd, fall back to DSpark.
    (drafter_dir / "config.json").unlink()
    drafter_dir.rmdir()
    bridge, status = _maybe_attach_inkling_dflash2(
        pack,
        text_cfg,
        target_unembed=None,
        compute_mode="smode_std",
        cache_roots=[empty_hf_cache],
        attach_fn=fake_attach,
    )
    assert bridge is None
    assert status["selected_drafter"] == "dspark"
    assert status["reason"] == "drafter_not_found"
    assert "mtplx models --install-drafter" in capsys.readouterr().err

    # D. Present in HF cache under --s-mode -> attaches cleanly!
    bridge, status = _maybe_attach_inkling_dflash2(
        pack,
        text_cfg,
        target_unembed=None,
        compute_mode="smode_std",
        cache_roots=[populated_hf_cache],
        attach_fn=fake_attach,
    )
    assert bridge is not None
    assert status["selected_drafter"] == "dflash2"
    assert status["source_dir"] == str(snap)
    assert attach_calls == [snap]

    # E. Present in <model_dir>/drafter/ under --speculation block-drafter -> attaches in-dir!
    drafter_dir.mkdir()
    (drafter_dir / "config.json").write_text(json.dumps(_dflash2_config_dict()), encoding="utf-8")
    (drafter_dir / "model.safetensors").write_bytes(b"weights")
    bridge, status = _maybe_attach_inkling_dflash2(
        pack,
        text_cfg,
        target_unembed=None,
        speculation_mode="block-drafter",
        cache_roots=[empty_hf_cache],
        attach_fn=fake_attach,
    )
    assert bridge is not None
    assert status["selected_drafter"] == "dflash2"
    assert status["source_dir"] == str(drafter_dir)

    # F. Explicit MTPLX_INKLING_DFLASH2=off overrides S-Mode; =1 enables even in lossless.
    monkeypatch.setenv(DFLASH2_MODE_ENV, "off")
    assert dflash2_load_requested(compute_mode="smode_std", speculation_mode="block-drafter") == (
        False,
        "env_off",
    )
    monkeypatch.setenv(DFLASH2_MODE_ENV, "1")
    assert dflash2_load_requested(compute_mode="lossless", speculation_mode="auto") == (
        True,
        "env_on",
    )


def test_p0_1_optional_drafter_status_and_delta_install_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pack = tmp_path / "Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed"
    pack.mkdir()
    trunk_bytes = b"do-not-redownload-trunk"
    (pack / "config.json").write_text(
        json.dumps({"model_type": "inkling2_loop", "mtp_config": {"num_hidden_layers": 3}}),
        encoding="utf-8",
    )
    (pack / "model.safetensors").write_bytes(trunk_bytes)
    (pack / "mtp.safetensors").write_bytes(b"dspark")
    (pack / SOURCE_MARKER_FILE).write_text(
        json.dumps(
            {
                "repo_id": "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed",
                "resolved_sha": "sha-ink",
            }
        ),
        encoding="utf-8",
    )
    # Isolate from real machine HF cache.
    monkeypatch.setattr(
        "mtplx.models.inkling.dflash2.config.resolve_hf_cache_snapshot",
        lambda **_kw: None,
    )

    st = optional_drafter_status(pack, repo_id="Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed")
    assert st is not None
    assert st["available"] is True
    assert st["installed"] is False
    assert st["kind"] == "dflash2"
    assert st["repo_id"] == "incoai/Inkling-2-Mini-DFlash2"
    assert st["target_subdir"] == "drafter"
    assert st["approx_bytes"] == 989_975_616
    assert "mtplx models --install-drafter" in st["install_command"]

    # Dry-run CLI makes zero downloads.
    rc = cli.main(["models", "--install-drafter", str(pack), "--dry-run", "--json"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True
    assert plan["drafter_repo_id"] == "incoai/Inkling-2-Mini-DFlash2"
    assert plan["target_subdir"] == "drafter"
    assert plan["trunk_redownload"] is False
    assert not (pack / "drafter").exists()

    # Live delta install with transient 503 retry downloads ONLY drafter files!
    d_cfg = json.dumps(_dflash2_config_dict()).encode("utf-8")
    _d_payload = b"dflash2-shard-payload"
    _d_hdr = json.dumps(
        {"w": {"dtype": "U8", "shape": [len(_d_payload)], "data_offsets": [0, len(_d_payload)]}}
    ).encode("utf-8")
    d_wt = struct.pack("<Q", len(_d_hdr)) + _d_hdr + _d_payload
    d_meta = {
        "config.json": {"size": len(d_cfg), "blob_id": "dc", "sha256": hashlib.sha256(d_cfg).hexdigest()},
        "model.safetensors": {"size": len(d_wt), "blob_id": "dw", "sha256": hashlib.sha256(d_wt).hexdigest()},
    }
    wt_calls = 0

    def handler(filename: str, url: str, _hdrs: dict[str, str]):
        nonlocal wt_calls
        if filename == "config.json":
            return _ScriptedResponse(chunks=[d_cfg], url=url)
        wt_calls += 1
        if wt_calls == 1:
            return _ScriptedResponse(status_code=503, url=url)
        return _ScriptedResponse(chunks=[d_wt], url=url)

    _install_scripted_hub(monkeypatch, files_meta=d_meta, handler=handler, sha="d" * 40)
    monkeypatch.setattr(model_updates, "fetch_models_manifest", lambda: None)
    events: list[dict[str, Any]] = []
    res = install_optional_drafter(
        str(pack),
        progress_callback=events.append,
        sleep_fn=lambda _s: None,
    )
    assert res["trunk_redownload"] is False
    assert (pack / "drafter" / "model.safetensors").read_bytes() == d_wt
    assert (pack / "model.safetensors").read_bytes() == trunk_bytes
    assert any(e.get("event") == "retrying" for e in events)
    assert res["optional_drafter"]["installed"] is True
    assert res["optional_drafter"]["location"] == "pack_subdir"


# ---------------------------------------------------------------------------
# 5. Wrong-model / wrong-compute-mode occupied-port guard
# ---------------------------------------------------------------------------


def test_p0_2_occupied_port_refuses_wrong_model_and_wrong_compute_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pack = _make_minimal_pack(tmp_path, "Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed")
    monkeypatch.setattr(public, "_port_is_busy", lambda _h, _p: True)
    launched: list[str] = []
    monkeypatch.setattr(public, "_quickstart_launch_pi_now", lambda **kw: launched.append("pi"))
    monkeypatch.setattr(public, "_quickstart_attach_client", lambda *a, **kw: launched.append("attach"))

    # Case 1: Running server has wrong model AND smode_std while caller requested pack + lossless.
    monkeypatch.setattr(
        public,
        "_http_json",
        lambda _url, **_kw: {
            "ok": True,
            "model": "some-other-model",
            "compute_mode": "smode_std",
        },
    )
    args = SimpleNamespace(
        model=str(pack),
        model_id="qwen4-35b-a3b-bare-speed",
        host="127.0.0.1",
        port=8000,
        profile="auto",
        api_key="mtplx-local",
        depth=2,
        no_mtp=False,
        s_mode="off",
        speculation="auto",
        quickstart_pi=True,
        json=True,
        dry_run=False,
        _model_explicit=True,
        _cli_flags={"model", "s-mode"},
    )
    rc = public.cmd_serve_public(args)
    assert rc == 2
    assert launched == []
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "running_server_mismatch"
    assert payload["port"] == 8000
    assert payload["actual_model"] == "some-other-model"
    assert payload["actual_compute_mode"] == "smode_std"
    assert payload["requested_compute_mode"] == "lossless"
    assert set(payload["mismatches"]) == {"model", "compute_mode"}

    # Case 2: _quickstart_run_pi refuses BEFORE calling write_config=True!
    monkeypatch.setattr(
        public,
        "_quickstart_pi_payload",
        lambda *_a, **_kw: pytest.fail("must not write Pi config on occupied-port mismatch"),
    )
    rc_pre = public._quickstart_run_pi(args, runtime_model=str(pack), inspection={})
    assert rc_pre == 2
    pre_payload = json.loads(capsys.readouterr().out)
    assert pre_payload["error"] == "running_server_mismatch"

    # Case 3: Same model, wrong compute mode (lossless running vs --s-mode requested).
    monkeypatch.setattr(
        public,
        "_http_json",
        lambda _url, **_kw: {
            "ok": True,
            "model": "qwen4-35b-a3b-bare-speed",
            "model_path": str(pack),
            "compute_mode": "lossless",
        },
    )
    args_smode = SimpleNamespace(**{**vars(args), "s_mode": "standard", "quickstart_pi": False, "quickstart_openwebui": True})
    rc_mode = public.cmd_serve_public(args_smode)
    assert rc_mode == 2
    mode_payload = json.loads(capsys.readouterr().out)
    assert mode_payload["mismatches"] == ["compute_mode"]
    assert mode_payload["actual_compute_mode"] == "lossless"
    assert mode_payload["requested_compute_mode"] == "smode_std"

    # Case 4: Same model + same compute mode, explicit --speculation mismatch.
    monkeypatch.setattr(
        public,
        "_http_json",
        lambda _url, **_kw: {
            "ok": True,
            "model": "qwen4-35b-a3b-bare-speed",
            "model_path": str(pack),
            "compute_mode": "smode_std",
            "speculation": "mtp",
        },
    )
    args_spec = SimpleNamespace(
        **{
            **vars(args),
            "s_mode": "standard",
            "speculation": "block-drafter",
            "_cli_flags": {"model", "s-mode", "speculation"},
        }
    )
    rc_spec = public.cmd_serve_public(args_spec)
    assert rc_spec == 2
    assert "speculation" in json.loads(capsys.readouterr().out)["mismatches"]

    # Case 5: Compatible model + compute mode -> reuses cleanly (exit 0)!
    monkeypatch.setattr(
        public,
        "_http_json",
        lambda _url, **_kw: {
            "ok": True,
            "model": "qwen4-35b-a3b-bare-speed",
            "model_path": str(pack),
            "compute_mode": "lossless",
        },
    )
    rc_ok = public.cmd_serve_public(args)
    assert rc_ok == 0
    assert "pi" in launched


def test_p0_2_terminal_attach_guard_refuses_compute_mode_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pack = _make_minimal_pack(tmp_path)
    fake_daemon = SimpleNamespace(
        port=8000,
        model="pack",
        model_path=str(pack),
        owned_by_app=False,
        health={"ok": True, "model": "pack", "model_path": str(pack), "compute_mode": "smode_std"},
    )
    monkeypatch.setattr("mtplx.daemon_client.detect_attachable_daemon", lambda **_kw: fake_daemon)
    monkeypatch.setattr(
        public,
        "_run_attach_chat_for_args",
        lambda *_a, **_kw: pytest.fail("must not attach terminal chat across compute modes"),
    )
    args = SimpleNamespace(
        host="127.0.0.1",
        port=8000,
        yes=True,
        json=True,
        s_mode="off",
        speculation="auto",
        _model_explicit=True,
        _cli_flags={"model", "s-mode"},
    )
    rc = public._terminal_chat_attach_guard(args, runtime_model=str(pack))
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "running_server_mismatch"
    assert payload["mismatches"] == ["compute_mode"]


# ---------------------------------------------------------------------------
# 6. CLI plan, JSON output hygiene, help, and default_models
# ---------------------------------------------------------------------------


def test_p1_11_pi_dry_run_preserves_adaptive_policy_and_s_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pack = _make_minimal_pack(tmp_path)
    rc = cli.main(
        [
            "start",
            "pi",
            "--model",
            str(pack),
            "--adaptive-policy",
            "expected_value",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    server_cmd = payload["pi"]["server_command"]
    assert "--adaptive-policy expected_value" in server_cmd
    assert "--s-mode" not in server_cmd

    rc2 = cli.main(
        [
            "start",
            "pi",
            "--model",
            str(pack),
            "--adaptive-policy",
            "streak",
            "--s-mode",
            "--dry-run",
            "--json",
        ]
    )
    assert rc2 == 0
    payload2 = json.loads(capsys.readouterr().out)
    server_cmd2 = payload2["pi"]["server_command"]
    assert "--adaptive-policy streak" in server_cmd2
    assert "--s-mode" in server_cmd2


def test_p1_11_start_openwebui_json_nonexistent_model_emits_only_json_on_stdout(
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = "/nonexistent-mtplx-w15-audit-pack"
    rc = cli.main(["start", "openwebui", "--yes", "--model", missing, "--json"])
    assert rc == 1
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["error"] == "model_not_available"
    assert parsed["model"] == missing
    assert parsed["target"] == "openwebui"
    # Human progress went to stderr, keeping stdout pure JSON.
    assert "Checking model" in captured.err


def test_p1_11_top_level_help_lists_deepseek_harness(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli.main(["--help"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "DeepSeek Harness" in out


@pytest.mark.parametrize(
    "client_kwargs",
    [
        {"quickstart_opencode": True},
        {"quickstart_hermes": True},
        {"quickstart_agent_client": "claude-code"},
        {"quickstart_agent_client": "codex"},
        {"quickstart_agent_client": "deepseek-harness"},
    ],
)
def test_p0_2_all_client_attach_branches_enforce_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    client_kwargs: dict[str, Any],
) -> None:
    pack = _make_minimal_pack(tmp_path)
    monkeypatch.setattr(public, "_port_is_busy", lambda _h, _p: True)
    monkeypatch.setattr(
        public,
        "_http_json",
        lambda _url, **_kw: {
            "ok": True,
            "model": "wrong-model",
            "compute_mode": "smode_std",
        },
    )
    args = SimpleNamespace(
        model=str(pack),
        model_id="pack",
        host="127.0.0.1",
        port=8000,
        profile="auto",
        api_key="mtplx-local",
        depth=2,
        no_mtp=False,
        s_mode="off",
        speculation="auto",
        json=True,
        dry_run=False,
        _model_explicit=True,
        _cli_flags={"model", "s-mode"},
        **client_kwargs,
    )
    rc = public.cmd_serve_public(args)
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "running_server_mismatch"
    assert set(payload["mismatches"]) == {"model", "compute_mode"}


def test_p0_1_models_check_and_inspect_json_expose_optional_drafter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pack = tmp_path / "Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed"
    pack.mkdir()
    (pack / "config.json").write_text(
        json.dumps({"model_type": "inkling2_loop", "mtp_config": {"num_hidden_layers": 3}}),
        encoding="utf-8",
    )
    (pack / "model.safetensors").write_bytes(b"trunk")
    (pack / "mtp.safetensors").write_bytes(b"dspark")
    (pack / SOURCE_MARKER_FILE).write_text(
        json.dumps(
            {
                "repo_id": "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed",
                "resolved_sha": "sha-1",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "mtplx.models.inkling.dflash2.config.resolve_hf_cache_snapshot",
        lambda **_kw: None,
    )
    monkeypatch.setattr(
        model_updates,
        "fetch_models_manifest",
        lambda: {
            "schema": 1,
            "models": {
                "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed": {"revision": "sha-1"}
            },
        },
    )
    rc = cli.main(["models", "--check", "--json", "--cache-dir", str(tmp_path)])
    assert rc == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["repairs_needed"] == 0
    row = checked["models"][0]
    assert row["state"] == STATE_CURRENT
    assert row["optional_drafter"]["kind"] == "dflash2"
    assert row["optional_drafter"]["repo_id"] == "incoai/Inkling-2-Mini-DFlash2"
    assert row["optional_drafter"]["installed"] is False

    # inspect --json also attaches optional_drafter.
    monkeypatch.setattr(
        public,
        "inspect_model",
        lambda _m: SimpleNamespace(
            to_dict=lambda: {
                "model_dir": str(pack),
                "model_type": "inkling2_loop",
                "compatibility": {"can_run": True, "recognized": True, "exit_code": 0},
            }
        ),
    )
    monkeypatch.setattr(
        public,
        "_inspect_vision_gate",
        lambda *_a, **_kw: {"required": False, "ok": True, "reason": "test_stub"},
    )
    rc_ins = public.cmd_inspect_model_public(
        SimpleNamespace(model=str(pack), json=True, unsafe_force_unverified=False, require_mtp=False)
    )
    assert rc_ins == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["optional_drafter"]["kind"] == "dflash2"
    assert inspected["optional_drafter"]["target_subdir"] == "drafter"


def test_p1_11_select_default_model_honors_recommended_ordering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mtplx.model_catalog import catalog_model_with_id

    qwen4_opt = catalog_model_with_id("qwen4-35b-a3b-optimized-speed")
    assert qwen4_opt is not None
    monkeypatch.delenv(default_models.DEFAULT_MODEL_VARIANT_ENV, raising=False)
    monkeypatch.setenv(default_models.QWEN38_OPTIMIZED_SPEED_MODEL_ENV, "off")
    monkeypatch.setattr(default_models, "_legacy_speed_override_owns_default", lambda: False)
    monkeypatch.setattr(default_models, "recommended_models", lambda **_kw: [qwen4_opt])

    selection = default_models.select_default_model(
        hardware={"chip": "Apple M5 Max", "memory_gib": 64.0},
    )
    assert selection.hf_model == qwen4_opt.hf_model_id
