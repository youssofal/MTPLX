"""Regression tests for targeted --repair-file atomic replacement on same-size corrupt shards."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

import mtplx.hf_loader as hf_loader
import mtplx.model_updates as model_updates
from mtplx.cli import build_parser
from mtplx.commands import public as public_cmd
from mtplx.hf_loader import normalize_repair_files, pull_model
from mtplx.model_updates import update_cached_model


_SHARD_1 = "model-00001-of-00002.safetensors"
_SHARD_2 = "model-00002-of-00002.safetensors"
_COMMIT_SHA = "a" * 40


def _valid_safetensors_bytes(tensor_name: str, payload: bytes) -> bytes:
    header = json.dumps(
        {
            tensor_name: {
                "dtype": "U8",
                "shape": [len(payload)],
                "data_offsets": [0, len(payload)],
            }
        }
    ).encode("utf-8")
    return struct.pack("<Q", len(header)) + header + payload


def _corrupt_same_size_bytes(valid: bytes) -> bytes:
    # Invalid 8-byte header length (exceeds file size) with identical byte length.
    return struct.pack("<Q", len(valid) * 100) + (b"\x00" * (len(valid) - 8))


class _FakeStreamResponse:
    def __init__(self, data: bytes, *, start: int = 0) -> None:
        self._chunk = data[start:]
        self.status_code = 206 if start > 0 else 200
        self.headers = (
            {
                "Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}",
                "Content-Length": str(len(self._chunk)),
            }
            if start > 0
            else {"Content-Length": str(len(data))}
        )

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def iter_content(self, chunk_size: int = 65536):
        if self._chunk:
            yield self._chunk


class _FakeSession:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = dict(files)
        self.requests: list[dict[str, object]] = []

    def get(self, url: str, *, headers=None, stream=True, timeout=None):
        self.requests.append({"url": url, "headers": dict(headers or {})})
        for rel, data in self.files.items():
            if url.endswith("/" + rel):
                start = 0
                range_hdr = (headers or {}).get("Range")
                if isinstance(range_hdr, str) and range_hdr.startswith("bytes="):
                    start = int(range_hdr.split("=", 1)[1].split("-", 1)[0])
                return _FakeStreamResponse(data, start=start)
        raise RuntimeError(f"unexpected fake hub URL: {url}")


def _install_fake_hub_repo(
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, bytes],
    *,
    sha: str = _COMMIT_SHA,
) -> tuple[_FakeSession, dict[str, dict[str, object]]]:
    remote_files: dict[str, dict[str, object]] = {}
    siblings: list[SimpleNamespace] = []
    for rel, data in files.items():
        digest = hashlib.sha256(data).hexdigest()
        blob_id = f"blob-{rel}"
        remote_files[rel] = {"size": len(data), "blob_id": blob_id, "sha256": digest}
        siblings.append(
            SimpleNamespace(
                rfilename=rel,
                size=len(data),
                blob_id=blob_id,
                lfs={"sha256": digest},
            )
        )

    session = _FakeSession(files)

    class _FakeHfApi:
        def model_info(self, repo_id, revision=None, files_metadata=False, token=None):
            return SimpleNamespace(sha=sha, siblings=siblings)

    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda repo_id, revision=None: (sha, remote_files))
    monkeypatch.setattr(model_updates, "_query_repo_snapshot", lambda repo_id, revision=None: (sha, remote_files))
    monkeypatch.setattr(
        hf_loader,
        "_hub_runtime",
        lambda: (
            _FakeHfApi,
            lambda repo_id, filename, revision=None: f"https://fake.hub/{repo_id}/{revision or sha}/{filename}",
            lambda: session,
            lambda token=None: {},
            lambda _resp: None,
        ),
    )
    monkeypatch.setattr(hf_loader, "_require_download_disk_headroom", lambda *a, **k: None)
    monkeypatch.setattr(hf_loader, "use_system_trust_store", lambda: None)
    return session, remote_files


def _seed_installed_pack_with_corrupt_shard2(
    tmp_path: Path,
    *,
    repo_id: str = "mtplx/example",
    sha: str = _COMMIT_SHA,
) -> tuple[Path, dict[str, bytes], bytes]:
    shard1_valid = _valid_safetensors_bytes("w1", b"GOOD-SHARD-1-DATA")
    shard2_valid = _valid_safetensors_bytes("w2", b"GOOD-SHARD-2-DATA")
    shard2_corrupt = _corrupt_same_size_bytes(shard2_valid)
    assert len(shard2_corrupt) == len(shard2_valid)
    assert shard2_corrupt != shard2_valid

    index_bytes = json.dumps(
        {
            "weight_map": {
                "w1": _SHARD_1,
                "w2": _SHARD_2,
            }
        }
    ).encode("utf-8")
    remote_bytes = {
        "config.json": b'{"model_type": "qwen3_5"}\n',
        "tokenizer.json": b"{}\n",
        "model.safetensors.index.json": index_bytes,
        _SHARD_1: shard1_valid,
        _SHARD_2: shard2_valid,
    }

    pack_dir = tmp_path / repo_id.replace("/", "--")
    pack_dir.mkdir(parents=True)
    for rel, data in remote_bytes.items():
        (pack_dir / rel).write_bytes(shard2_corrupt if rel == _SHARD_2 else data)

    marker_files = {
        rel: {
            "size": len(data),
            "blob_id": f"blob-{rel}",
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        for rel, data in remote_bytes.items()
    }
    (pack_dir / ".mtplx-source.json").write_text(
        json.dumps(
            {
                "repo_id": repo_id,
                "revision": None,
                "resolved_sha": sha,
                "files": marker_files,
            }
        ),
        encoding="utf-8",
    )
    return pack_dir, remote_bytes, shard2_corrupt


# ---------------------------------------------------------------------------
# 1. Path normalization and traversal rejection
# ---------------------------------------------------------------------------


def test_normalize_repair_files_cleans_relative_paths_and_deduplicates():
    assert normalize_repair_files(()) == ()
    assert normalize_repair_files(
        ["./model-00001.safetensors", "sub/./shard.safetensors", "model-00001.safetensors"]
    ) == ("model-00001.safetensors", "sub/shard.safetensors")


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        ".",
        "./",
        "../foo",
        "sub/../foo",
        "./../foo",
        "/etc/passwd",
        "~root/secret",
        "sub/dir/",
        "sub\\shard.safetensors",
        "C:/Windows/win.ini",
        "bad\x00name.safetensors",
    ],
)
def test_normalize_repair_files_rejects_unsafe_paths(bad_path: str):
    with pytest.raises(ValueError):
        normalize_repair_files([bad_path])


# ---------------------------------------------------------------------------
# 2. CLI parser and command validation (pull + models --update)
# ---------------------------------------------------------------------------


def test_cli_parsers_accept_repeatable_repair_file():
    parser = build_parser()
    pull_args = parser.parse_args(
        ["pull", "mtplx/example", "--repair-file", "a.safetensors", "--repair-file", "./b.safetensors"]
    )
    assert pull_args.repair_files == ["a.safetensors", "./b.safetensors"]

    pull_default = parser.parse_args(["pull", "mtplx/example"])
    assert pull_default.repair_files == []

    models_args = parser.parse_args(
        [
            "models",
            "--update",
            "mtplx/example",
            "--repair-file",
            "a.safetensors",
            "--repair-file",
            "b.safetensors",
        ]
    )
    assert models_args.repair_files == ["a.safetensors", "b.safetensors"]

    models_default = parser.parse_args(["models", "--update", "mtplx/example"])
    assert models_default.repair_files == []


def test_cli_pull_rejects_traversal_repair_file(capsys):
    args = SimpleNamespace(
        model="mtplx/example",
        cache_dir=None,
        revision=None,
        json=True,
        progress_json=False,
        repair_files=["../foo"],
    )
    rc = public_cmd.cmd_pull_public(args)
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "invalid_request"


def test_cli_pull_threads_normalized_repair_files(monkeypatch, capsys):
    captured: dict[str, object] = {}

    def fake_pull(model, **kwargs):
        captured["model"] = model
        captured.update(kwargs)
        return {
            "repo_id": model,
            "path": "/tmp/mtplx--example",
            "reused_existing": False,
            "size_bytes": 128,
            "has_runtime_contract": True,
        }

    monkeypatch.setattr(hf_loader, "pull_model", fake_pull)
    args = SimpleNamespace(
        model="mtplx/example",
        cache_dir=None,
        revision=None,
        json=True,
        progress_json=False,
        no_drafter=True,
        repair_files=[f"./{_SHARD_2}"],
    )
    rc = public_cmd.cmd_pull_public(args)
    assert rc == 0
    assert captured["model"] == "mtplx/example"
    assert captured["repair_files"] == (_SHARD_2,)
    payload = json.loads(capsys.readouterr().out)
    assert payload["repo_id"] == "mtplx/example"


def test_cli_models_without_update_rejects_repair_file(capsys):
    args = SimpleNamespace(
        models_action=None,
        install_drafter=None,
        update=None,
        check=False,
        json=True,
        progress_json=False,
        repair_files=[_SHARD_2],
    )
    assert public_cmd.cmd_list_public(args) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "invalid_request"


def test_cli_models_update_rejects_traversal_and_multi_repo_repair_file(capsys):
    bad_path_args = SimpleNamespace(
        cache_dir=None,
        json=True,
        progress_json=False,
        installed_path=None,
        repair_files=["../foo"],
    )
    assert public_cmd._cmd_models_update(bad_path_args, ["mtplx/example"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "invalid_request"

    no_repo_args = SimpleNamespace(
        cache_dir=None,
        json=True,
        progress_json=False,
        installed_path=None,
        repair_files=[_SHARD_2],
    )
    assert public_cmd._cmd_models_update(no_repo_args, []) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "invalid_request"


# ---------------------------------------------------------------------------
# 3. pull_model targeted repair (same-size corrupt header)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_progress", [False, True])
def test_pull_model_repair_files_replaces_same_size_corrupt_shard_and_reuses_untouched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_progress: bool,
):
    pack_dir, remote_bytes, shard2_corrupt = _seed_installed_pack_with_corrupt_shard2(tmp_path)
    # Plant a stale partial beside the corrupt shard to confirm it is discarded.
    (pack_dir / f"{_SHARD_2}.incomplete").write_bytes(b"stale-partial")
    shard1_inode_before = (pack_dir / _SHARD_1).stat().st_ino

    session, _ = _install_fake_hub_repo(monkeypatch, remote_bytes)

    # Without repair_files, fast reuse path skips downloading (0 HTTP requests).
    plain_result = pull_model("mtplx/example", cache_dir=tmp_path)
    assert plain_result["reused_existing"] is True
    assert session.requests == []
    assert (pack_dir / _SHARD_2).read_bytes() == shard2_corrupt

    events: list[dict] = []
    repair_result = pull_model(
        "mtplx/example",
        cache_dir=tmp_path,
        progress_callback=events.append if with_progress else None,
        progress_interval_s=0.0,
        repair_files=[f"./{_SHARD_2}"],
    )

    assert repair_result["reused_existing"] is False
    # Only the repaired shard was fetched from the Hub; untouched shards were reused.
    requested_urls = [str(r["url"]) for r in session.requests]
    assert len(requested_urls) == 1
    assert requested_urls[0].endswith("/" + _SHARD_2)
    assert "Range" not in (session.requests[0].get("headers") or {})

    assert (pack_dir / _SHARD_2).read_bytes() == remote_bytes[_SHARD_2]
    assert (pack_dir / _SHARD_1).read_bytes() == remote_bytes[_SHARD_1]
    assert (pack_dir / _SHARD_1).stat().st_ino == shard1_inode_before
    assert not (pack_dir / f"{_SHARD_2}.incomplete").exists()


def test_pull_model_repair_files_preserves_existing_file_if_replacement_fails_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    pack_dir, remote_bytes, shard2_corrupt = _seed_installed_pack_with_corrupt_shard2(tmp_path)
    session, _ = _install_fake_hub_repo(monkeypatch, remote_bytes)
    # Corrupt the server response bytes for shard 2 so sha256 verification fails.
    session.files[_SHARD_2] = b"X" * len(remote_bytes[_SHARD_2])

    with pytest.raises(RuntimeError, match="corrupt download"):
        pull_model(
            "mtplx/example",
            cache_dir=tmp_path,
            repair_files=[_SHARD_2],
        )

    # Atomic staging guarantees the failed transfer never clobbered the file on disk.
    assert (pack_dir / _SHARD_2).read_bytes() == shard2_corrupt
    assert not (pack_dir / f"{_SHARD_2}.incomplete").exists()


def test_pull_model_rejects_traversal_repair_file(tmp_path: Path):
    with pytest.raises(ValueError, match="traversal"):
        pull_model("mtplx/example", cache_dir=tmp_path, repair_files=["../foo"])


# ---------------------------------------------------------------------------
# 4. models --update (update_cached_model) targeted repair on matching revision
# ---------------------------------------------------------------------------


def test_update_cached_model_repair_files_replaces_same_size_corrupt_shard_when_revision_matches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    pack_dir, remote_bytes, _ = _seed_installed_pack_with_corrupt_shard2(tmp_path)
    shard1_inode_before = (pack_dir / _SHARD_1).stat().st_ino
    session, _ = _install_fake_hub_repo(monkeypatch, remote_bytes, sha=_COMMIT_SHA)
    manifest = {"schema": 1, "models": {"mtplx/example": {"revision": _COMMIT_SHA}}}

    result = update_cached_model(
        "mtplx/example",
        cache_dir=tmp_path,
        manifest=manifest,
        repair_files=[f"./{_SHARD_2}"],
    )

    assert Path(result["path"]) == pack_dir
    requested_urls = [str(r["url"]) for r in session.requests]
    assert len(requested_urls) == 1
    assert requested_urls[0].endswith("/" + _SHARD_2)
    assert (pack_dir / _SHARD_2).read_bytes() == remote_bytes[_SHARD_2]
    assert (pack_dir / _SHARD_1).read_bytes() == remote_bytes[_SHARD_1]
    assert (pack_dir / _SHARD_1).stat().st_ino == shard1_inode_before


def test_update_cached_model_rejects_traversal_repair_file(tmp_path: Path):
    with pytest.raises(ValueError, match="traversal"):
        update_cached_model(
            "mtplx/example",
            cache_dir=tmp_path,
            manifest={"schema": 1, "models": {}},
            repair_files=["../foo"],
        )


def test_repair_file_absent_from_remote_fails_closed_and_preserves_local_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    pack_dir, remote_bytes, _ = _seed_installed_pack_with_corrupt_shard2(tmp_path)
    # Local-only user-managed template not present in the remote revision.
    local_template = pack_dir / "chat_template.jinja"
    template_bytes = b"{% for m in messages %}{{ m.content }}{% endfor %}\n"
    local_template.write_bytes(template_bytes)
    template_inode = local_template.stat().st_ino

    session, _ = _install_fake_hub_repo(monkeypatch, remote_bytes, sha=_COMMIT_SHA)
    manifest = {"schema": 1, "models": {"mtplx/example": {"revision": _COMMIT_SHA}}}
    monkeypatch.setattr(model_updates, "fetch_models_manifest", lambda: manifest)

    # 1. Plain pull_model fails closed before any GET and preserves local template.
    with pytest.raises(hf_loader.PullTransferError, match="chat_template.jinja"):
        pull_model(
            "mtplx/example",
            cache_dir=tmp_path,
            repair_files=["chat_template.jinja"],
        )
    assert session.requests == []
    assert local_template.read_bytes() == template_bytes
    assert local_template.stat().st_ino == template_inode

    # 2. CLI `pull --repair-file chat_template.jinja` returns non-zero with 0 GETs.
    pull_args = SimpleNamespace(
        model="mtplx/example",
        cache_dir=str(tmp_path),
        revision=None,
        json=True,
        progress_json=False,
        no_drafter=True,
        repair_files=["./chat_template.jinja"],
    )
    assert public_cmd.cmd_pull_public(pull_args) == 1
    pull_err = json.loads(capsys.readouterr().out)
    assert "chat_template.jinja" in pull_err["detail"]
    assert session.requests == []
    assert local_template.read_bytes() == template_bytes

    # 3. Staged update_cached_model fails closed BEFORE staging/swapping, 0 GETs, preserves file.
    with pytest.raises(hf_loader.PullTransferError, match="chat_template.jinja"):
        update_cached_model(
            "mtplx/example",
            cache_dir=tmp_path,
            manifest=manifest,
            repair_files=["chat_template.jinja"],
        )
    assert session.requests == []
    assert local_template.read_bytes() == template_bytes
    assert local_template.stat().st_ino == template_inode

    # 4. Mixed published + local-only repair targets also fail closed with 0 GETs.
    with pytest.raises(hf_loader.PullTransferError, match="chat_template.jinja"):
        update_cached_model(
            "mtplx/example",
            cache_dir=tmp_path,
            manifest=manifest,
            repair_files=[_SHARD_2, "chat_template.jinja"],
        )
    assert session.requests == []
    assert local_template.read_bytes() == template_bytes

    # 5. CLI `models --update --repair-file chat_template.jinja` exits non-zero and keeps file.
    update_args = SimpleNamespace(
        cache_dir=str(tmp_path),
        json=True,
        progress_json=False,
        installed_path=None,
        repair_files=["chat_template.jinja"],
    )
    assert public_cmd._cmd_models_update(update_args, ["mtplx/example"]) == 1
    update_err = json.loads(capsys.readouterr().out)
    assert "chat_template.jinja" in update_err["updated"][0]["error"]
    assert session.requests == []
    assert local_template.read_bytes() == template_bytes
    assert local_template.stat().st_ino == template_inode
