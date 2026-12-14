from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from types import ModuleType, SimpleNamespace
from pathlib import Path

import pytest

from mtplx.hf_loader import (
    RepoFile,
    _safe_destination_for_repo_file,
    _call_hub_with_anonymous_fallback,
    cached_model_is_complete,
    cached_model_path,
    directory_size_bytes,
    hf_token_for_download,
    hf_token_source,
    hf_cache_report,
    list_cached_models,
    model_library_roots,
    manifest_bytes_on_disk,
    pull_model,
    remove_cached_model,
    repo_id_from_model_ref,
    resolve_cached_model_target,
    resolve_model_path,
    safe_model_name,
    validate_mtplx_model_files,
)
from mtplx.profiles import (
    LEGACY_OPTIMIZED_HF_MODEL_ID,
    OPTIMIZED_SPEED_V1_HF_MODEL_ID,
    OPTIMIZED_SPEED_V2_HF_MODEL_ID,
    QUALITY_HF_MODEL_ID,
)


class _FakeHubResponse:
    def __init__(self, chunks: list[bytes | tuple[bytes, float]], status_code: int = 200):
        self._chunks = chunks
        self.status_code = status_code

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    def iter_content(self, chunk_size: int):
        del chunk_size
        for chunk in self._chunks:
            delay = 0.0
            if isinstance(chunk, tuple):
                data, delay = chunk
            else:
                data = chunk
            if delay > 0:
                time.sleep(delay)
            yield data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeHubSession:
    def __init__(self, files: dict[str, bytes | list[bytes | tuple[bytes, float]]]):
        self.files = files
        self.requests: list[dict[str, object]] = []

    def get(self, url: str, **kwargs):
        filename = url.removeprefix("fake://")
        self.requests.append({"url": url, **kwargs})
        payload = self.files[filename]
        chunks: list[bytes | tuple[bytes, float]]
        if isinstance(payload, bytes):
            chunks = [payload]
        else:
            chunks = payload
        range_header = str((kwargs.get("headers") or {}).get("Range") or "")
        if range_header.startswith("bytes=") and isinstance(payload, bytes):
            offset = int(range_header[len("bytes="):].rstrip("-"))
            if offset >= len(payload):
                return _FakeHubResponse([], status_code=416)
            return _FakeHubResponse([payload[offset:]], status_code=206)
        return _FakeHubResponse(chunks)


def _install_fake_hub(
    monkeypatch,
    files: dict[str, bytes | list[bytes | tuple[bytes, float]]],
    *,
    captured: dict[str, object] | None = None,
    blob_ids: dict[str, str] | None = None,
    sha256: dict[str, str] | None = None,
    sha: str | None = None,
) -> _FakeHubSession:
    captured = captured if captured is not None else {}
    session = _FakeHubSession(files)
    hub = ModuleType("huggingface_hub")
    hub.__path__ = []

    class FakeHfApi:
        def model_info(self, **kwargs):
            captured["model_info_token"] = kwargs.get("token")
            return SimpleNamespace(
                sha=sha,
                siblings=[
                    SimpleNamespace(
                        rfilename=name,
                        size=sum(len(item[0] if isinstance(item, tuple) else item) for item in payload) if isinstance(payload, list) else len(payload),
                        blob_id=(blob_ids or {}).get(name),
                        lfs={"sha256": sha256[name]} if sha256 and name in sha256 else None,
                    )
                    for name, payload in files.items()
                ]
            )

    def fake_hf_hub_url(*, repo_id, filename, revision=None):
        captured["repo_id"] = repo_id
        captured["revision"] = revision
        return f"fake://{filename}"

    hub.HfApi = FakeHfApi
    hub.hf_hub_url = fake_hf_hub_url
    hub.get_session = lambda: session
    hub.snapshot_download = lambda **_kwargs: (_ for _ in ()).throw(
        AssertionError("structured progress should not use snapshot_download")
    )

    utils = ModuleType("huggingface_hub.utils")

    def fake_build_hf_headers(**kwargs):
        captured["headers_token"] = kwargs.get("token")
        return {}

    def fake_hf_raise_for_status(response):
        response.raise_for_status()

    utils.build_hf_headers = fake_build_hf_headers
    utils.hf_raise_for_status = fake_hf_raise_for_status
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", utils)
    return session


def test_repo_id_from_model_ref_accepts_hf_url_and_repo_id():
    assert repo_id_from_model_ref("mtplx/example") == "mtplx/example"
    assert (
        repo_id_from_model_ref("https://huggingface.co/mtplx/example/tree/main")
        == "mtplx/example"
    )
    assert repo_id_from_model_ref("models/local-model") is None


def test_repo_id_from_model_ref_maps_known_public_aliases():
    assert repo_id_from_model_ref("Qwen3.6-27B-MTPLX-Optimized-Quality") == QUALITY_HF_MODEL_ID
    assert (
        repo_id_from_model_ref("Qwen3.6-27B-MTPLX-Optimized-Speed-V2")
        == OPTIMIZED_SPEED_V2_HF_MODEL_ID
    )
    assert (
        repo_id_from_model_ref("Qwen3.6-27B-MTPLX-Optimized-Speed")
        == OPTIMIZED_SPEED_V1_HF_MODEL_ID
    )
    assert repo_id_from_model_ref("Qwen3.6-27B-MTPLX-Optimized") == LEGACY_OPTIMIZED_HF_MODEL_ID


def test_existing_local_cwd_folder_wins_over_public_alias(tmp_path: Path, monkeypatch):
    (tmp_path / "Qwen3.6-27B-MTPLX-Optimized-Quality").mkdir()
    (tmp_path / "mtplx" / "gemma4-mtplx-optimized-speed").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    # Local existing paths always take precedence over alias lookup.
    assert repo_id_from_model_ref("Qwen3.6-27B-MTPLX-Optimized-Quality") is None
    assert repo_id_from_model_ref("./Qwen3.6-27B-MTPLX-Optimized-Quality") is None
    assert repo_id_from_model_ref("mtplx/gemma4-mtplx-optimized-speed") is None
    # Non-existent bare alias still maps to its canonical HF repo.
    assert repo_id_from_model_ref("Qwen3.6-27B-MTPLX-Optimized-Speed-V2") == OPTIMIZED_SPEED_V2_HF_MODEL_ID


def test_safe_model_name_and_cache_path(tmp_path: Path):
    assert safe_model_name("mtplx/example") == "mtplx--example"
    assert cached_model_path("mtplx/example", cache_dir=tmp_path) == tmp_path / "mtplx--example"


def _write_complete_model(root: Path, name: str = "mtplx--example") -> Path:
    model = root / name
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}\n", encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"weights")
    return model


def test_model_library_roots_are_ordered_canonical_and_deduplicated(
    tmp_path: Path, monkeypatch
):
    primary = tmp_path / "primary"
    secondary = tmp_path / "secondary"
    third = tmp_path / "third"
    secondary.mkdir()
    alias = tmp_path / "secondary-alias"
    alias.symlink_to(secondary, target_is_directory=True)
    monkeypatch.setenv("MTPLX_MODEL_DIRS", f"{alias}{os.pathsep}{third}")

    roots = model_library_roots(
        primary, search_dirs=[secondary, primary, secondary]
    )

    assert roots == (
        primary.resolve(),
        secondary.resolve(),
        third.resolve(),
    )


def test_resolve_model_path_uses_cache_for_hf_refs(tmp_path: Path):
    cached = tmp_path / "mtplx--example"
    cached.mkdir()
    (cached / "config.json").write_text("{}\n", encoding="utf-8")
    (cached / "model.safetensors").write_bytes(b"1234")

    assert resolve_model_path("mtplx/example", cache_dir=tmp_path) == cached


def test_resolve_model_path_uses_first_complete_copy_and_explicit_path_first(
    tmp_path: Path,
):
    primary = tmp_path / "primary"
    secondary = tmp_path / "secondary"
    third = tmp_path / "third"
    partial = primary / "mtplx--example"
    partial.mkdir(parents=True)
    (partial / "config.json").write_text("{}\n", encoding="utf-8")
    second_copy = _write_complete_model(secondary)
    third_copy = _write_complete_model(third)

    assert resolve_model_path(
        "mtplx/example", cache_dir=primary, search_dirs=[secondary, third]
    ) == second_copy
    assert resolve_model_path(
        str(third_copy), cache_dir=primary, search_dirs=[secondary]
    ) == third_copy

    (partial / "model.safetensors").write_bytes(b"weights")
    assert resolve_model_path(
        "mtplx/example", cache_dir=primary, search_dirs=[secondary, third]
    ) == partial


def test_resolve_model_path_rejects_unpinned_laguna_cache(tmp_path: Path):
    from mtplx.models.laguna_config import LAGUNA_S_2_1_REPO_ID

    cached = cached_model_path(LAGUNA_S_2_1_REPO_ID, cache_dir=tmp_path)
    cached.mkdir()
    (cached / "config.json").write_text("{}\n", encoding="utf-8")
    (cached / "model.safetensors").write_bytes(b"weights")

    with pytest.raises(FileNotFoundError, match="not cached"):
        resolve_model_path(LAGUNA_S_2_1_REPO_ID, cache_dir=tmp_path)


def test_cached_model_is_complete_rejects_interrupted_indexed_download(tmp_path: Path):
    cached = tmp_path / "mtplx--example"
    cached.mkdir()
    (cached / "config.json").write_text("{}\n", encoding="utf-8")
    (cached / "model.safetensors.index.json").write_text(
        '{"weight_map": {"lm_head.weight": "model-00001-of-00002.safetensors"}}\n',
        encoding="utf-8",
    )

    assert cached_model_is_complete(cached) is False


def test_cached_model_is_complete_rejects_partial_index_even_with_one_shard(
    tmp_path: Path,
):
    cached = tmp_path / "mtplx--example"
    cached.mkdir()
    (cached / "config.json").write_text("{}\n", encoding="utf-8")
    (cached / "model.safetensors.index.json").write_text(
        '{"weight_map": {'
        '"a": "model-00001-of-00002.safetensors", '
        '"b": "model-00002-of-00002.safetensors"'
        '}}\n',
        encoding="utf-8",
    )
    (cached / "model-00001-of-00002.safetensors").write_bytes(b"weights")

    assert cached_model_is_complete(cached) is False


def test_cached_model_is_complete_rejects_incomplete_transfer_marker(tmp_path: Path):
    # A partial whose final file has not landed is an interrupted transfer.
    cached = tmp_path / "mtplx--example"
    cached.mkdir()
    (cached / "config.json").write_text("{}\n", encoding="utf-8")
    (cached / "model.safetensors.incomplete").write_bytes(b"partial")

    assert cached_model_is_complete(cached) is False


def test_cached_model_is_complete_ignores_partial_next_to_landed_weights(tmp_path: Path):
    # A partial next to a landed final file is a leftover of an earlier
    # attempt, not a transfer: the downloader replaces its partial into the
    # final atomically and unlinks a stale final before re-fetching. Treating
    # the leftover as "partial" kept a byte-complete folder on an endless
    # Retry in the app.
    cached = tmp_path / "mtplx--example"
    cached.mkdir()
    (cached / "config.json").write_text("{}\n", encoding="utf-8")
    (cached / "model.safetensors").write_bytes(b"weights")
    (cached / "model.safetensors.incomplete").write_bytes(b"partial")

    assert cached_model_is_complete(cached) is True


def test_cached_model_is_complete_rejects_shards_that_sort_before_index(
    tmp_path: Path,
):
    # Interrupted pull of Qwen/Qwen3.5-122B-A10B: shard names like
    # "model.safetensors-00001-of-00039.safetensors" download before
    # "model.safetensors.index.json", so a cancel leaves complete shards,
    # no index, and no .incomplete marker.
    cached = tmp_path / "mtplx--example"
    cached.mkdir()
    (cached / "config.json").write_text("{}\n", encoding="utf-8")
    (cached / "model.safetensors-00001-of-00039.safetensors").write_bytes(b"weights")

    assert cached_model_is_complete(cached) is False


def test_cached_model_is_complete_accepts_single_file_model(tmp_path: Path):
    cached = tmp_path / "mtplx--example"
    cached.mkdir()
    (cached / "config.json").write_text("{}\n", encoding="utf-8")
    (cached / "model.safetensors").write_bytes(b"weights")

    assert cached_model_is_complete(cached) is True


def test_pull_model_reuses_complete_destination_without_redownload(
    tmp_path: Path, monkeypatch
):
    cached = tmp_path / "mtplx--example"
    cached.mkdir()
    (cached / "config.json").write_text("{}\n", encoding="utf-8")
    (cached / "model.safetensors.index.json").write_text(
        '{"weight_map": {"lm_head.weight": "model-00001-of-00001.safetensors"}}\n',
        encoding="utf-8",
    )
    (cached / "model-00001-of-00001.safetensors").write_bytes(b"weights")

    def fail_snapshot_download(**_kwargs):
        raise AssertionError("complete cached model should not download again")

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=fail_snapshot_download),
    )

    result = pull_model("mtplx/example", cache_dir=tmp_path)

    assert result["path"] == str(cached)
    assert result["reused_existing"] is True
    assert result["resumed_existing"] is False


def test_pull_model_pins_laguna_revision_and_records_source(
    tmp_path: Path, monkeypatch
):
    from mtplx.models.laguna_config import (
        LAGUNA_S_2_1_REPO_ID,
        LAGUNA_S_2_1_REVISION,
        LAGUNA_S_2_1_SHARD_SIZES,
    )

    # This test exercises revision pinning and source-marker recording, not the
    # disk preflight (covered separately). Mock free space so it stays hermetic
    # regardless of the host's actual free disk.
    monkeypatch.setattr(
        "mtplx.hf_loader.shutil.disk_usage",
        lambda _path: SimpleNamespace(free=256 * 1024**3),
    )

    captured: dict[str, object] = {}

    def fake_snapshot_download(**kwargs):
        from mtplx.models import laguna_config

        captured.update(kwargs)
        destination = Path(kwargs["local_dir"])
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "config.json").write_text("{}", encoding="utf-8")
        weight_map = {}
        for index, (name, size) in enumerate(LAGUNA_S_2_1_SHARD_SIZES.items()):
            with (destination / name).open("wb") as handle:
                handle.truncate(size)
            weight_map[f"model.layer.{index}"] = name
        (destination / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map}),
            encoding="utf-8",
        )
        (destination / "tokenizer.json").write_text("{}", encoding="utf-8")
        (destination / "tokenizer_config.json").write_text(
            "{}",
            encoding="utf-8",
        )
        (destination / "generation_config.json").write_text(
            "{}",
            encoding="utf-8",
        )
        (destination / "special_tokens_map.json").write_text(
            "{}",
            encoding="utf-8",
        )
        (destination / "chat_template.jinja").write_text(
            "{{ messages }}",
            encoding="utf-8",
        )
        monkeypatch.setattr(
            laguna_config,
            "LAGUNA_S_2_1_SIDECAR_SHA256",
            {
                name: hashlib.sha256((destination / name).read_bytes()).hexdigest()
                for name in laguna_config.LAGUNA_S_2_1_SIDECAR_SHA256
            },
        )
        return str(destination)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=fake_snapshot_download),
    )

    result = pull_model(LAGUNA_S_2_1_REPO_ID, cache_dir=tmp_path)

    assert captured["revision"] == LAGUNA_S_2_1_REVISION
    assert result["revision"] == LAGUNA_S_2_1_REVISION
    assert result["validation"]["ok"] is True
    assert result["validation"]["missing_files"] == []
    assert result["validation"]["runtime_compatibility"] == "native-ar-only"
    marker = json.loads(
        (Path(result["path"]) / ".mtplx-source.json").read_text(
            encoding="utf-8"
        )
    )
    assert marker == {
        "repo_id": LAGUNA_S_2_1_REPO_ID,
        "revision": LAGUNA_S_2_1_REVISION,
    }

    with pytest.raises(ValueError, match="pinned to revision"):
        pull_model(
            LAGUNA_S_2_1_REPO_ID,
            cache_dir=tmp_path,
            revision="main",
        )


def test_pull_model_rejects_laguna_download_without_disk_headroom(
    tmp_path: Path, monkeypatch
):
    from mtplx.models.laguna_config import LAGUNA_S_2_1_REPO_ID

    monkeypatch.setattr(
        "mtplx.hf_loader.shutil.disk_usage",
        lambda _path: SimpleNamespace(free=8 * 1024**3),
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            snapshot_download=lambda **_kwargs: pytest.fail(
                "download started before disk-space preflight"
            )
        ),
    )

    with pytest.raises(RuntimeError, match="free disk space"):
        pull_model(LAGUNA_S_2_1_REPO_ID, cache_dir=tmp_path)


def test_pull_model_resumes_incomplete_destination(
    tmp_path: Path, monkeypatch
):
    cached = tmp_path / "mtplx--example"
    cached.mkdir()
    (cached / "config.json").write_text("{}\n", encoding="utf-8")
    (cached / "model.safetensors.index.json").write_text(
        '{"weight_map": {"lm_head.weight": "model-00001-of-00001.safetensors"}}\n',
        encoding="utf-8",
    )
    download_cache = cached / ".cache" / "huggingface" / "download"
    download_cache.mkdir(parents=True)
    (download_cache / "model-00001-of-00001.safetensors.incomplete").write_bytes(
        b"partial"
    )
    _install_fake_hub(
        monkeypatch,
        {
            "config.json": b"{}\n",
            "model.safetensors.index.json": b'{"weight_map": {"lm_head.weight": "model-00001-of-00001.safetensors"}}\n',
            "model-00001-of-00001.safetensors": b"weights",
        },
    )
    events: list[dict] = []

    result = pull_model(
        "mtplx/example",
        cache_dir=tmp_path,
        progress_callback=events.append,
        progress_interval_s=0,
    )

    assert result["path"] == str(cached)
    assert result["reused_existing"] is False
    assert result["resumed_existing"] is True
    assert result["started_size_bytes"] > 0
    assert events[0]["event"] == "resume"
    assert "progress" in [event["event"] for event in events]
    assert [event["event"] for event in events[-2:]] == ["verifying", "complete"]


def test_pull_model_resumes_qwen_mtplx_folder_missing_required_sidecars(
    tmp_path: Path, monkeypatch
):
    cached = tmp_path / safe_model_name(QUALITY_HF_MODEL_ID)
    cached.mkdir()
    (cached / "config.json").write_text("{}\n", encoding="utf-8")
    (cached / "model.safetensors.index.json").write_text(
        '{"weight_map": {"lm_head.weight": "model-00001-of-00001.safetensors"}}\n',
        encoding="utf-8",
    )
    (cached / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    _install_fake_hub(
        monkeypatch,
        {
            "config.json": b"{}\n",
            "tokenizer.json": b"{}\n",
            "model.safetensors.index.json": b'{"weight_map": {"lm_head.weight": "model-00001-of-00001.safetensors"}}\n',
            "model-00001-of-00001.safetensors": b"weights",
            "mtp.safetensors": b"mtp",
            "mtplx_runtime.json": b"{}\n",
        },
    )
    events: list[dict] = []

    result = pull_model(
        QUALITY_HF_MODEL_ID,
        cache_dir=tmp_path,
        progress_callback=events.append,
        progress_interval_s=0,
    )

    assert result["reused_existing"] is False
    assert result["resumed_existing"] is True
    assert result["validation"]["ok"] is True
    assert [event["event"] for event in events[-2:]] == ["verifying", "complete"]


def test_pull_model_structured_stream_reports_written_bytes(
    tmp_path: Path, monkeypatch
):
    _install_fake_hub(
        monkeypatch,
        {
            "config.json": b"{}\n",
            "model.safetensors.index.json": b'{"weight_map": {"lm_head.weight": "model-00001-of-00001.safetensors"}}\n',
            "model-00001-of-00001.safetensors": [
                (b"a" * 16, 0.02),
                (b"a" * 48, 0.02),
            ],
        },
    )
    events: list[dict] = []

    pull_model(
        "mtplx/example",
        cache_dir=tmp_path,
        progress_callback=events.append,
        progress_interval_s=0.01,
    )

    progress_events = [event for event in events if event["event"] == "progress"]
    assert any(event.get("delta_bytes", 0) > 0 for event in progress_events)
    assert all(event.get("message") == "Downloading model files" for event in progress_events)


def test_manifest_bytes_on_disk_counts_only_manifest_files(tmp_path: Path):
    destination = tmp_path / "mtplx--example"
    (destination / "sub").mkdir(parents=True)
    (destination / "config.json").write_bytes(b"{}\n")
    (destination / "sub" / "shard.safetensors.incomplete").write_bytes(b"12345")
    (destination / "stale.safetensors").write_bytes(b"0123456789")
    (destination / "model-00001-of-00002.safetensors").write_bytes(b"x" * 200)
    leftovers = destination / ".cache" / "huggingface" / "download"
    leftovers.mkdir(parents=True)
    (leftovers / "model.safetensors.incomplete").write_bytes(b"y" * 300)
    manifest = [
        RepoFile(path="config.json", size_bytes=3),
        RepoFile(path="sub/shard.safetensors", size_bytes=3),
        RepoFile(path="stale.safetensors", size_bytes=4),
        RepoFile(path="missing.json", size_bytes=9),
    ]

    assert directory_size_bytes(destination) > 500
    # landed and matching (3) + partial capped at its expected size (3);
    # the size-mismatched stale copy, the missing file, the shard from a
    # superseded revision, and the hub staging leftover count nothing.
    assert manifest_bytes_on_disk(destination, manifest) == 6


def test_pull_model_progress_never_exceeds_repo_size_with_stale_files(
    tmp_path: Path, monkeypatch
):
    cached = tmp_path / "mtplx--example"
    cached.mkdir()
    (cached / "model-00001-of-00003.safetensors").write_bytes(b"s" * 200)
    leftovers = cached / ".cache" / "huggingface" / "download"
    leftovers.mkdir(parents=True)
    (leftovers / "model-00001-of-00001.safetensors.incomplete").write_bytes(b"l" * 300)
    index = b'{"weight_map": {"lm_head.weight": "model-00001-of-00001.safetensors"}}\n'
    _install_fake_hub(
        monkeypatch,
        {
            "config.json": b"{}\n",
            "model.safetensors.index.json": index,
            "model-00001-of-00001.safetensors": [
                (b"w" * 32, 0.02),
                (b"w" * 32, 0.02),
            ],
        },
    )
    events: list[dict] = []

    result = pull_model(
        "mtplx/example",
        cache_dir=tmp_path,
        progress_callback=events.append,
        progress_interval_s=0.01,
    )

    total = 3 + len(index) + 64
    assert result["started_size_bytes"] == 0
    assert result["resumed_existing"] is False
    assert events[0]["event"] == "start"
    assert events[0]["size_bytes"] == 0
    assert directory_size_bytes(cached) > total
    sized = [event for event in events if event.get("size_bytes") is not None and event.get("total_bytes")]
    assert sized
    assert all(event["size_bytes"] <= event["total_bytes"] for event in sized)
    assert events[-1]["event"] == "complete"
    assert events[-1]["size_bytes"] == total
    assert events[-1]["total_bytes"] == total


def _stub_login_token(monkeypatch, token: str | None) -> None:
    """Pin the `hf auth login` token the real huggingface_hub would read from
    disk, so these tests never depend on this machine's login state."""

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "get_token", lambda: token)


def test_hf_token_resolution_is_env_then_login_then_anonymous(monkeypatch):
    # Three token policies used to coexist: pull sent only HF_TOKEN, doctor
    # reported the login token as present, inspect sent the login token. One
    # resolver now serves them all, and it is the library's own order.
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    _stub_login_token(monkeypatch, None)
    assert hf_token_for_download() is False
    assert hf_token_source() is None

    _stub_login_token(monkeypatch, "hf_login")
    assert hf_token_for_download() == "hf_login"
    assert hf_token_source() == "login"

    monkeypatch.setenv("HF_TOKEN", "hf_explicit")
    assert hf_token_for_download() == "hf_explicit"
    assert hf_token_source() == "environment"

    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_legacy_env")
    assert hf_token_for_download() == "hf_legacy_env"
    assert hf_token_source() == "environment"


class _Refused(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.response = SimpleNamespace(status_code=status_code)


def test_rejected_stored_token_is_retried_anonymously_for_public_repos():
    calls: list[str | bool] = []

    def hub_call(token):
        calls.append(token)
        if token:
            raise _Refused(401)
        return "public-metadata"

    result, token_used = _call_hub_with_anonymous_fallback(hub_call, "hf_stale")

    assert result == "public-metadata"
    assert token_used is False
    assert calls == ["hf_stale", False]


def test_gated_repo_reports_the_original_refusal_after_the_anonymous_retry():
    def hub_call(token):
        raise _Refused(403 if token else 401)

    with pytest.raises(_Refused) as excinfo:
        _call_hub_with_anonymous_fallback(hub_call, "hf_valid_but_not_approved")

    assert excinfo.value.response.status_code == 403


def test_anonymous_fallback_never_retries_without_a_token_or_on_other_errors():
    calls: list[str | bool] = []

    def refused(token):
        calls.append(token)
        raise _Refused(401)

    with pytest.raises(_Refused):
        _call_hub_with_anonymous_fallback(refused, False)
    assert calls == [False]

    calls.clear()

    def offline(token):
        calls.append(token)
        raise OSError("offline")

    with pytest.raises(OSError):
        _call_hub_with_anonymous_fallback(offline, "hf_token")
    assert calls == ["hf_token"]


def test_pull_model_sends_the_login_token_when_one_is_stored(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    captured: dict[str, object] = {}
    _install_fake_hub(
        monkeypatch,
        {
            "config.json": b"{}\n",
            "model.safetensors.index.json": b'{"weight_map": {"lm_head.weight": "model-00001-of-00001.safetensors"}}\n',
            "model-00001-of-00001.safetensors": b"weights",
        },
        captured=captured,
    )
    sys.modules["huggingface_hub"].get_token = lambda: "hf_login"

    pull_model("mtplx/example", cache_dir=tmp_path, progress_callback=lambda _e: None, progress_interval_s=0)

    assert captured["model_info_token"] == "hf_login"
    assert captured["headers_token"] == "hf_login"


def test_pull_model_falls_back_to_anonymous_when_the_stored_token_is_rejected(
    tmp_path: Path, monkeypatch
):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    captured: dict[str, object] = {}
    _install_fake_hub(
        monkeypatch,
        {
            "config.json": b"{}\n",
            "model.safetensors.index.json": b'{"weight_map": {"lm_head.weight": "model-00001-of-00001.safetensors"}}\n',
            "model-00001-of-00001.safetensors": b"weights",
        },
        captured=captured,
    )
    hub = sys.modules["huggingface_hub"]
    hub.get_token = lambda: "hf_revoked"
    original_model_info = hub.HfApi.model_info
    tokens_seen: list[str | bool] = []

    def refusing_model_info(self, **kwargs):
        tokens_seen.append(kwargs.get("token"))
        if kwargs.get("token"):
            raise _Refused(401)
        return original_model_info(self, **kwargs)

    hub.HfApi.model_info = refusing_model_info

    result = pull_model(
        "mtplx/example", cache_dir=tmp_path, progress_callback=lambda _e: None, progress_interval_s=0
    )

    assert result["path"] == str(tmp_path / "mtplx--example")
    # Each metadata call (freshness marker, then the download) tried the
    # stored token once and fell back to anonymous.
    assert len(tokens_seen) >= 2
    assert tokens_seen[::2] == ["hf_revoked"] * (len(tokens_seen) // 2)
    assert tokens_seen[1::2] == [False] * (len(tokens_seen) // 2)
    # Every file fetch sends the credential that actually worked.
    assert captured["headers_token"] is False


def test_hf_cache_report_tells_the_truth_about_the_token(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    _stub_login_token(monkeypatch, None)
    anonymous = hf_cache_report(cache_dir=tmp_path)
    assert anonymous["token_present"] is False
    assert anonymous["token_source"] is None
    assert anonymous["token_used_by_pull"] is False

    _stub_login_token(monkeypatch, "hf_login")
    login = hf_cache_report(cache_dir=tmp_path)
    assert login["token_present"] is True
    assert login["token_source"] == "login"
    assert login["token_used_by_pull"] is True
    assert "hf auth login" in login["token_policy"]

    monkeypatch.setenv("HF_TOKEN", "hf_explicit")
    env = hf_cache_report(cache_dir=tmp_path)
    assert env["token_source"] == "environment"
    assert env["token_used_by_pull"] is True


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("environment", "hugging face token: from HF_TOKEN (used by mtplx pull)"),
        ("login", "hugging face token: from `hf auth login` (used by mtplx pull)"),
        (None, "hugging face token: none (public models need none"),
    ],
)
def test_doctor_human_output_states_the_token_policy(capsys, source, expected):
    from mtplx.commands.public import _render_doctor_report

    report = {
        "environment": {},
        "huggingface": {"token_source": source, "token_present": source is not None},
        "thermal_control": {},
        "tools": {},
    }

    assert _render_doctor_report(SimpleNamespace(summary=False, deep=False), report) == 0
    assert expected in capsys.readouterr().out


def test_pull_model_downloads_public_models_anonymously_by_default(
    tmp_path: Path, monkeypatch
):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    captured: dict[str, object] = {}
    _install_fake_hub(
        monkeypatch,
        {
            "config.json": b"{}\n",
            "model.safetensors.index.json": b'{"weight_map": {"lm_head.weight": "model-00001-of-00001.safetensors"}}\n',
            "model-00001-of-00001.safetensors": b"weights",
        },
        captured=captured,
    )
    events: list[dict] = []

    result = pull_model(
        "mtplx/example",
        cache_dir=tmp_path,
        progress_callback=events.append,
        progress_interval_s=0,
    )

    assert result["path"] == str(tmp_path / "mtplx--example")
    assert captured["model_info_token"] is False
    assert captured["headers_token"] is False
    assert events[0]["total_bytes"] == 81


def test_resolve_model_path_reports_missing_cache(tmp_path: Path):
    try:
        resolve_model_path("mtplx/example", cache_dir=tmp_path)
    except FileNotFoundError as exc:
        assert "mtplx pull mtplx/example" in str(exc)
    else:
        raise AssertionError("expected missing cache error")


def test_resolve_model_path_rejects_missing_local_path(tmp_path: Path):
    missing = tmp_path / "Qwen3.6-27B-MTPLX-Optimized-Quality"
    try:
        resolve_model_path(str(missing), cache_dir=tmp_path)
    except FileNotFoundError as exc:
        assert "not available locally" in str(exc)
        assert str(missing) in str(exc)
    else:
        raise AssertionError("expected missing local path error")


def test_list_and_remove_cached_models(tmp_path: Path):
    (tmp_path / ".tmp").mkdir()
    model = tmp_path / "mtplx--example"
    model.mkdir()
    (model / "config.json").write_text("{}\n", encoding="utf-8")
    (model / "mtplx_runtime.json").write_text("{}\n", encoding="utf-8")
    (model / "small.bin").write_bytes(b"1234")

    rows = list_cached_models(cache_dir=tmp_path)

    assert len(rows) == 1
    assert rows[0].repo_id == "mtplx/example"
    assert rows[0].has_config is True
    assert rows[0].has_runtime_contract is True
    assert rows[0].validation["missing_files"]
    assert rows[0].to_dict()["recommended_profile"] is None
    assert rows[0].size_bytes >= 4

    removed = remove_cached_model("mtplx/example", cache_dir=tmp_path)
    assert removed["removed"] is True
    assert not model.exists()


def _traversal_cache(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A ~/.mtplx-shaped tree: cache dir, a sentinel model, a sibling file."""

    home = tmp_path / "home" / ".mtplx"
    cache = home / "models"
    cache.mkdir(parents=True)
    config = home / "config.toml"
    config.write_text('model = "mtplx/example"\n', encoding="utf-8")
    model = cache / "mtplx--sentinel"
    model.mkdir()
    (model / "weights.bin").write_bytes(b"1234")
    return home, cache, model


@pytest.mark.parametrize("ref", [".", "/", "..", "", "./", "//"])
def test_remove_cached_model_refuses_paths_outside_cache(tmp_path: Path, ref: str):
    # safe_model_name only swaps "/" for "--", so these refs used to resolve
    # onto the models cache itself or its parent (~/.mtplx: bin, config.toml,
    # session-bank, logs) and rmtree took the lot, exit 0, "removed" printed.
    home, cache, model = _traversal_cache(tmp_path)

    with pytest.raises(ValueError) as excinfo:
        remove_cached_model(ref, cache_dir=cache)

    assert repr(ref) in str(excinfo.value)
    assert home.exists()
    assert cache.exists()
    assert (home / "config.toml").exists()
    assert (model / "weights.bin").read_bytes() == b"1234"


def test_remove_cached_model_refuses_dotdot_refs(tmp_path: Path):
    # "../.." names no cached directory. It used to fold to the literal child
    # "..--.." and report a plain miss; refusing every separator-bearing ref
    # keeps the fence one rule, and nothing beside the sentinel may move.
    home, cache, model = _traversal_cache(tmp_path)

    with pytest.raises(ValueError) as excinfo:
        remove_cached_model("../..", cache_dir=cache)

    assert repr("../..") in str(excinfo.value)
    assert home.exists()
    assert cache.exists()
    assert (home / "config.toml").exists()
    assert (model / "weights.bin").read_bytes() == b"1234"


def test_remove_cached_model_removes_legitimate_ref(tmp_path: Path):
    home, cache, model = _traversal_cache(tmp_path)

    result = remove_cached_model("mtplx/sentinel", cache_dir=cache)

    assert Path(result["path"]).parent == cache.resolve()
    assert result["repo_id"] == "mtplx/sentinel"
    assert result["removed"] is True
    assert result["size_bytes_removed"] == 4
    assert not model.exists()
    # Only the model goes; the cache and its siblings survive.
    assert cache.exists()
    assert (home / "config.toml").exists()

    # Missing-entry behaviour is unchanged: a second call is a clean miss.
    again = remove_cached_model("mtplx/sentinel", cache_dir=cache)
    assert again["removed"] is False
    assert again["size_bytes_removed"] == 0


def test_remove_cli_requires_confirmation_without_yes(tmp_path: Path, monkeypatch, capsys):
    from mtplx.cli import main

    home, cache, model = _traversal_cache(tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)

    exit_code = main(["remove", "mtplx/sentinel", "--cache-dir", str(cache)])

    assert exit_code == 1
    assert model.exists()
    assert "--yes" in capsys.readouterr().err


def test_remove_cli_prompt_declines_and_accepts(tmp_path: Path, monkeypatch, capsys):
    from mtplx.cli import main

    home, cache, model = _traversal_cache(tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    monkeypatch.setattr("builtins.input", lambda *_: "n")
    assert main(["remove", "mtplx/sentinel", "--cache-dir", str(cache)]) == 1
    assert model.exists()

    monkeypatch.setattr("builtins.input", lambda *_: "y")
    assert main(["remove", "mtplx/sentinel", "--cache-dir", str(cache)]) == 0
    assert not model.exists()
    assert cache.exists()
    assert (home / "config.toml").exists()


def test_remove_cli_refuses_traversal_even_with_yes(tmp_path: Path, capsys):
    from mtplx.cli import main

    home, cache, model = _traversal_cache(tmp_path)

    exit_code = main(["remove", "..", "--cache-dir", str(cache), "--yes"])

    assert exit_code == 1
    assert "refusing to remove" in capsys.readouterr().err
    assert home.exists()
    assert (home / "config.toml").exists()
    assert (model / "weights.bin").read_bytes() == b"1234"


def test_multi_root_inventory_retains_duplicate_paths_and_root_identity(tmp_path: Path):
    primary = tmp_path / "primary"
    secondary = tmp_path / "secondary"
    first = _write_complete_model(primary)
    second = _write_complete_model(secondary)

    rows = list_cached_models(cache_dir=primary, search_dirs=[secondary])

    assert [row.path for row in rows] == [first, second]
    assert [row.root for row in rows] == [primary.resolve(), secondary.resolve()]
    assert [row.root_index for row in rows] == [0, 1]
    assert [row.is_primary for row in rows] == [True, False]


def test_multi_root_inventory_dedupes_physical_aliases(tmp_path: Path):
    primary = tmp_path / "primary"
    secondary = tmp_path / "secondary"
    model = _write_complete_model(primary)
    secondary.mkdir()
    (secondary / "mtplx--example").symlink_to(model, target_is_directory=True)

    rows = list_cached_models(cache_dir=primary, search_dirs=[secondary])

    assert [row.path for row in rows] == [model]


def test_remove_multi_root_is_ambiguous_and_secondary_is_discovery_only(
    tmp_path: Path,
):
    primary = tmp_path / "primary"
    secondary = tmp_path / "secondary"
    _write_complete_model(primary)
    secondary_copy = _write_complete_model(secondary)

    with pytest.raises(ValueError, match="multiple installed copies"):
        remove_cached_model(
            "mtplx/example", cache_dir=primary, search_dirs=[secondary]
        )

    (primary / "mtplx--example").rename(primary / "unrelated")
    with pytest.raises(ValueError, match="discovery-only root"):
        remove_cached_model(
            "mtplx/example", cache_dir=primary, search_dirs=[secondary]
        )
    result = remove_cached_model("mtplx/example", cache_dir=secondary)
    assert result["removed"] is True
    assert not secondary_copy.exists()


def test_remove_with_an_explicit_root_ignores_copies_in_other_folders(tmp_path: Path):
    primary = tmp_path / "primary"
    secondary = tmp_path / "secondary"
    primary_copy = _write_complete_model(primary)
    secondary_copy = _write_complete_model(secondary)

    repo_id, target = resolve_cached_model_target(
        "mtplx/example",
        cache_dir=primary,
        search_dirs=[secondary],
        explicit_root=True,
    )
    assert (repo_id, target) == ("mtplx/example", primary_copy)

    result = remove_cached_model(
        "mtplx/example",
        cache_dir=primary,
        search_dirs=[secondary],
        explicit_root=True,
    )

    assert result["removed"] is True
    assert not primary_copy.exists()
    assert (secondary_copy / "model.safetensors").is_file()


def test_remove_with_an_explicit_root_never_reaches_into_another_folder(
    tmp_path: Path,
):
    primary = tmp_path / "primary"
    primary.mkdir()
    secondary = tmp_path / "secondary"
    secondary_copy = _write_complete_model(secondary)

    result = remove_cached_model(
        "mtplx/example",
        cache_dir=primary,
        search_dirs=[secondary],
        explicit_root=True,
    )

    assert result["removed"] is False
    assert result["path"] == str(primary.resolve() / "mtplx--example")
    assert (secondary_copy / "model.safetensors").is_file()


def test_remove_cli_cache_dir_flag_selects_that_folder_as_the_refusal_advises(
    tmp_path: Path, monkeypatch, capsys
):
    """The app's exact argv. A second copy in a folder named by
    MTPLX_MODEL_DIRS used to make this ambiguous, and the refusal's own
    advice (pass --cache-dir) was already being followed."""
    from mtplx.cli import main

    primary = tmp_path / "primary"
    secondary = tmp_path / "secondary"
    primary_copy = _write_complete_model(primary)
    secondary_copy = _write_complete_model(secondary)
    monkeypatch.setenv("MTPLX_MODEL_DIRS", str(secondary))

    exit_code = main(
        [
            "remove", "mtplx--example", "--yes", "--missing-ok", "--json",
            "--cache-dir", str(primary),
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert payload["removed"] is True
    assert Path(payload["path"]) == primary_copy
    assert not primary_copy.exists()
    assert (secondary_copy / "model.safetensors").is_file()


def test_remove_cli_without_cache_dir_flag_still_refuses_an_ambiguous_ref(
    tmp_path: Path, monkeypatch, capsys
):
    from mtplx.cli import main

    primary = tmp_path / "primary"
    secondary = tmp_path / "secondary"
    primary_copy = _write_complete_model(primary)
    _write_complete_model(secondary)
    monkeypatch.setenv("MTPLX_MODEL_DIR", str(primary))
    monkeypatch.setenv("MTPLX_MODEL_DIRS", str(secondary))

    exit_code = main(["remove", "mtplx/example", "--yes", "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 2
    assert "multiple installed copies" in payload["detail"]
    assert primary_copy.is_dir()


def test_remove_top_level_symlink_unlinks_without_touching_target(tmp_path: Path):
    primary = tmp_path / "primary"
    primary.mkdir()
    target = _write_complete_model(tmp_path / "external", name="real-model")
    overlay = primary / "mtplx--example"
    overlay.symlink_to(target, target_is_directory=True)

    result = remove_cached_model("mtplx/example", cache_dir=primary)

    assert result["removed"] is True
    assert not overlay.exists()
    assert target.is_dir()
    assert (target / "model.safetensors").is_file()


@pytest.mark.parametrize("model_ref", [".", "..", "--", "owner--..--model"])
def test_remove_rejects_paths_that_escape_or_name_the_cache_root(
    tmp_path: Path, model_ref: str
):
    primary = tmp_path / "primary"
    primary.mkdir()
    marker = tmp_path / "keep.txt"
    marker.write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid cached model reference"):
        remove_cached_model(model_ref, cache_dir=primary)

    assert primary.is_dir()
    assert marker.read_text(encoding="utf-8") == "keep"


def test_pull_writes_primary_even_when_complete_copy_exists_in_search_root(
    tmp_path: Path, monkeypatch
):
    primary = tmp_path / "primary"
    secondary = tmp_path / "secondary"
    _write_complete_model(secondary)
    monkeypatch.setenv("MTPLX_MODEL_DIRS", str(secondary))
    _install_fake_hub(
        monkeypatch,
        {
            "config.json": b"{}\n",
            "model.safetensors": b"primary-weights",
        },
    )

    result = pull_model(
        "mtplx/example",
        cache_dir=primary,
        progress_callback=lambda _event: None,
        progress_interval_s=0,
    )

    assert Path(result["path"]).parent == primary
    assert (primary / "mtplx--example" / "model.safetensors").read_bytes() == b"primary-weights"


def test_pull_rejects_top_level_symlink_destination(tmp_path: Path):
    primary = tmp_path / "primary"
    primary.mkdir()
    target = tmp_path / "target"
    target.mkdir()
    overlay = primary / "mtplx--example"
    overlay.symlink_to(target, target_is_directory=True)

    with pytest.raises(RuntimeError, match="top-level symlink"):
        pull_model("mtplx/example", cache_dir=primary)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can create any directory")
def test_pull_explains_unavailable_model_root(tmp_path: Path):
    # A library on a drive that is not connected resolves to a path nobody can
    # create (mkdir under /Volumes is refused for users); a read-only parent
    # fails the same way. The error names the model directory and the cause.
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    root = locked / "ExternalSSD" / "models"
    try:
        with pytest.raises(RuntimeError, match="is not available") as excinfo:
            pull_model("mtplx/example", cache_dir=root)
    finally:
        locked.chmod(0o700)

    assert str(root) in str(excinfo.value)
    assert "not mounted" in str(excinfo.value)
    assert not root.exists()


def test_pull_explains_model_root_symlink_to_unmounted_volume(tmp_path: Path):
    # The #466 layout: the cache is a symlink onto an external drive. With
    # the drive unplugged the link dangles and mkdir raised FileExistsError
    # for the link itself; the error must say the target volume is missing.
    link = tmp_path / "models"
    target = tmp_path / "unplugged" / "models"
    link.symlink_to(target, target_is_directory=True)

    with pytest.raises(RuntimeError, match="is not available") as excinfo:
        pull_model("mtplx/example", cache_dir=link)

    assert str(target) in str(excinfo.value)
    assert "not mounted" in str(excinfo.value)
    assert link.is_symlink() and not target.exists()


def test_pull_rejects_unsafe_filename_before_snapshot_write(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "mtplx.hf_loader._query_repo_snapshot",
        lambda *_args, **_kwargs: (
            "sha-new",
            {"../escape": {"size": 1, "blob_id": "bad"}},
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            snapshot_download=lambda **_kwargs: pytest.fail("must not write")
        ),
    )

    with pytest.raises(RuntimeError, match="unsafe file path"):
        pull_model("mtplx/example", cache_dir=tmp_path)


@pytest.mark.parametrize(
    "repo_path",
    ["/tmp/escape", "../escape", "nested/../../escape", r"C:\\escape"],
)
def test_repo_file_destination_rejects_absolute_and_parent_paths(
    tmp_path: Path, repo_path: str
):
    with pytest.raises(RuntimeError, match="unsafe file path"):
        _safe_destination_for_repo_file(
            tmp_path, RepoFile(path=repo_path, size_bytes=None)
        )


def test_repo_file_destination_rejects_nested_symlink_parent(tmp_path: Path):
    destination = tmp_path / "model"
    destination.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (destination / "nested").symlink_to(outside, target_is_directory=True)

    with pytest.raises(RuntimeError, match="unsafe symlink component"):
        _safe_destination_for_repo_file(
            destination, RepoFile(path="nested/file.bin", size_bytes=None)
        )


def test_remove_cached_model_unlinks_symlink_without_deleting_target(tmp_path: Path):
    external = tmp_path / "external"
    external.mkdir()
    (external / "weights.safetensors").write_bytes(b"weights")
    cache = tmp_path / "cache"
    cache.mkdir()
    link = cache / "mtplx--example"
    link.symlink_to(external, target_is_directory=True)

    removed = remove_cached_model("mtplx/example", cache_dir=cache)

    assert removed["removed"] is True
    assert removed["size_bytes_removed"] == 0
    assert not link.exists()
    assert not link.is_symlink()
    assert (external / "weights.safetensors").read_bytes() == b"weights"


def test_remove_exact_cache_entry_name_beats_public_alias(tmp_path: Path):
    from mtplx.artifacts import _KNOWN_PUBLIC_MODEL_ALIASES

    alias, canonical_repo = next(
        (key, value) for key, value in _KNOWN_PUBLIC_MODEL_ALIASES.items() if "/" not in key
    )
    hand_named = tmp_path / alias
    hand_named.mkdir()
    (hand_named / "config.json").write_text("{}", encoding="utf-8")
    canonical = tmp_path / safe_model_name(canonical_repo)
    canonical.mkdir()
    (canonical / "config.json").write_text("{}", encoding="utf-8")

    repo_id, target = resolve_cached_model_target(alias, cache_dir=tmp_path)
    assert target == hand_named
    assert repo_id == alias

    removed = remove_cached_model(alias, cache_dir=tmp_path)

    assert removed["path"] == str(hand_named)
    assert not hand_named.exists()
    assert (canonical / "config.json").exists()


def test_remove_alias_still_resolves_when_no_entry_spells_it(tmp_path: Path):
    from mtplx.artifacts import _KNOWN_PUBLIC_MODEL_ALIASES

    alias, canonical_repo = next(
        (key, value) for key, value in _KNOWN_PUBLIC_MODEL_ALIASES.items() if "/" not in key
    )
    canonical = tmp_path / safe_model_name(canonical_repo)
    canonical.mkdir()

    repo_id, target = resolve_cached_model_target(alias, cache_dir=tmp_path)

    assert repo_id == canonical_repo
    assert target == canonical


def test_remove_cached_model_refuses_non_directory_cache_entry(tmp_path: Path):
    entry = tmp_path / "mtplx--example"
    entry.write_text("not a model directory", encoding="utf-8")

    with pytest.raises(ValueError, match="not a directory"):
        remove_cached_model("mtplx/example", cache_dir=tmp_path)

    assert entry.read_text(encoding="utf-8") == "not a model directory"


def test_hf_cache_report_is_no_network(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    cache = tmp_path / "missing-cache"
    report = hf_cache_report(cache_dir=cache)

    assert report["cache_dir"] == str(cache)
    assert report["cache_exists"] is False
    assert report["cached_models"] == 0
    assert "token_present" in report
    assert "disk_free_bytes" in report


def test_validate_mtplx_model_files_reports_required_payload(tmp_path: Path):
    model = tmp_path / "model"
    model.mkdir()
    for name in (
        "config.json",
        "tokenizer.json",
        "model.safetensors.index.json",
        "mtp.safetensors",
    ):
        (model / name).write_text("{}\n", encoding="utf-8")
    (model / "mtplx_runtime.json").write_text('{"arch_id": "qwen3-next-mtp"}\n', encoding="utf-8")

    validation = validate_mtplx_model_files(model)

    assert validation["ok"] is True
    assert validation["missing_files"] == []
    assert validation["contract_arch_id"] == "qwen3-next-mtp"


def test_validate_mtplx_model_files_accepts_configured_nested_mtp_sidecar(tmp_path: Path):
    model = tmp_path / "model"
    (model / "mtp").mkdir(parents=True)
    (model / "config.json").write_text(
        '{"mlx_lm_extra_tensors": {"mtp_file": "mtp/weights.safetensors"}}\n',
        encoding="utf-8",
    )
    for name in ("tokenizer.json", "model.safetensors.index.json"):
        (model / name).write_text("{}\n", encoding="utf-8")
    (model / "mtplx_runtime.json").write_text('{"arch_id": "qwen3-next-mtp"}\n', encoding="utf-8")
    (model / "mtp" / "weights.safetensors").write_bytes(b"mtp")

    validation = validate_mtplx_model_files(model)

    assert validation["ok"] is True
    assert validation["missing_files"] == []
    assert validation["mtp_sidecar_candidates"][0] == "mtp/weights.safetensors"


def _write_complete_single(root: Path, shards: int = 1) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text("{}\n", encoding="utf-8")
    weight_map = {
        f"w{i}": f"model-{i + 1:05d}-of-{shards:05d}.safetensors" for i in range(shards)
    }
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    for name in set(weight_map.values()):
        (root / name).write_bytes(b"weights")


def test_cached_model_is_complete_accepts_assistant_pair_bundle(tmp_path: Path):
    # QA-112: Gemma-4 pair bundles have no top-level config.json; the old
    # check failed them at 100% with "weight shards missing".
    bundle = tmp_path / "Youssofal--Gemma4-MTPLX-Optimized-Speed"
    bundle.mkdir()
    (bundle / "mtplx_pair.json").write_text(
        json.dumps({"layout": {"target": "target", "assistant": "assistant"}}),
        encoding="utf-8",
    )
    _write_complete_single(bundle / "target", shards=4)
    _write_complete_single(bundle / "assistant", shards=1)

    assert cached_model_is_complete(bundle) is True


def test_cached_model_is_complete_rejects_pair_bundle_missing_assistant_shard(
    tmp_path: Path,
):
    bundle = tmp_path / "Youssofal--Gemma4-MTPLX-Optimized-Speed"
    bundle.mkdir()
    (bundle / "mtplx_pair.json").write_text(
        json.dumps({"layout": {"target": "target", "assistant": "assistant"}}),
        encoding="utf-8",
    )
    _write_complete_single(bundle / "target", shards=4)
    # assistant half: index references a shard that never downloaded.
    assistant = bundle / "assistant"
    assistant.mkdir()
    (assistant / "config.json").write_text("{}\n", encoding="utf-8")
    (assistant / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model.safetensors"}}), encoding="utf-8"
    )

    assert cached_model_is_complete(bundle) is False


# --- pull provenance markers + sha freshness (2.9.0 model updater) ---------


def _write_complete_pack(root: Path, name: str = "mtplx--example") -> Path:
    pack = root / name
    pack.mkdir(parents=True, exist_ok=True)
    (pack / "config.json").write_text("{}\n", encoding="utf-8")
    (pack / "model.safetensors.index.json").write_text(
        '{"weight_map": {"lm_head.weight": "model-00001-of-00001.safetensors"}}\n',
        encoding="utf-8",
    )
    (pack / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    return pack


def _install_sha_hub(
    monkeypatch,
    *,
    sha: str | None,
    files: dict[str, tuple[int, str]] | None = None,
    snapshot_writer=None,
    captured: dict | None = None,
):
    captured = captured if captured is not None else {}

    class FakeHfApi:
        def model_info(self, **kwargs):
            captured["model_info_revision"] = kwargs.get("revision")
            if sha is None:
                raise RuntimeError("offline")
            siblings = [
                SimpleNamespace(rfilename=name, size=size, blob_id=blob)
                for name, (size, blob) in (files or {}).items()
            ]
            return SimpleNamespace(sha=sha, siblings=siblings)

    def fail_snapshot(**_kwargs):
        raise AssertionError("snapshot_download must not run for this case")

    def snapshot(**kwargs):
        captured["snapshot_revision"] = kwargs.get("revision")
        return snapshot_writer(**kwargs)

    hub = SimpleNamespace(
        HfApi=FakeHfApi,
        snapshot_download=snapshot if snapshot_writer else fail_snapshot,
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    return captured


def test_pull_model_records_provenance_marker_and_pins_commit(
    tmp_path: Path, monkeypatch
):
    def writer(**kwargs):
        destination = Path(kwargs["local_dir"])
        _write_complete_pack(destination.parent, destination.name)
        return str(destination)

    captured = _install_sha_hub(
        monkeypatch,
        sha="commit-aaa",
        files={"model-00001-of-00001.safetensors": (7, "blob-1")},
        snapshot_writer=writer,
    )

    result = pull_model("mtplx/example", cache_dir=tmp_path)

    assert captured["snapshot_revision"] == "commit-aaa"
    assert result["resolved_sha"] == "commit-aaa"
    marker = json.loads(
        (Path(result["path"]) / ".mtplx-source.json").read_text(encoding="utf-8")
    )
    assert marker["repo_id"] == "mtplx/example"
    assert marker["revision"] is None
    assert marker["resolved_sha"] == "commit-aaa"
    assert marker["files"]["model-00001-of-00001.safetensors"]["blob_id"] == "blob-1"
    assert "engine_version" in marker and "pulled_at" in marker


@pytest.mark.parametrize("old", [None, b"old!"])
def test_markerless_pair_pull_refreshes_the_image_shard(tmp_path, monkeypatch, old):
    repo = "Youssofal/Gemma4-MTPLX-Optimized-Speed"
    root = tmp_path / safe_model_name(repo)
    _write_complete_single(root / "target")
    _write_complete_single(root / "assistant")
    (root / "mtplx_pair.json").write_text('{"layout":{"target":"target","assistant":"assistant"}}')
    image = root / "target/model-vision.safetensors"
    if old:
        image.write_bytes(old)
    assert cached_model_is_complete(root)

    def download(**kwargs):
        image.write_bytes(b"new!")
        return str(root)

    _install_sha_hub(
        monkeypatch,
        sha="a" * 40,
        snapshot_writer=download,
        files={"target/model-vision.safetensors": (4, hashlib.sha1(b"blob 4\0new!").hexdigest())},
    )
    assert not pull_model(repo, cache_dir=tmp_path)["reused_existing"]
    assert image.read_bytes() == b"new!"
    assert pull_model(repo, cache_dir=tmp_path)["reused_existing"]


def test_pull_model_marker_sha_stale_triggers_sync(tmp_path: Path, monkeypatch):
    pack = _write_complete_pack(tmp_path)
    (pack / ".mtplx-source.json").write_text(
        json.dumps(
            {"repo_id": "mtplx/example", "revision": None, "resolved_sha": "commit-aaa"}
        ),
        encoding="utf-8",
    )

    def writer(**kwargs):
        return str(Path(kwargs["local_dir"]))

    captured = _install_sha_hub(
        monkeypatch,
        sha="commit-bbb",
        files={"model-00001-of-00001.safetensors": (7, "blob-2")},
        snapshot_writer=writer,
    )

    result = pull_model("mtplx/example", cache_dir=tmp_path)

    assert result["reused_existing"] is False
    assert captured["snapshot_revision"] == "commit-bbb"
    marker = json.loads((pack / ".mtplx-source.json").read_text(encoding="utf-8"))
    assert marker["resolved_sha"] == "commit-bbb"


def test_pull_model_marker_sha_current_reuses(tmp_path: Path, monkeypatch):
    pack = _write_complete_pack(tmp_path)
    (pack / ".mtplx-source.json").write_text(
        json.dumps(
            {"repo_id": "mtplx/example", "revision": None, "resolved_sha": "commit-aaa"}
        ),
        encoding="utf-8",
    )
    _install_sha_hub(monkeypatch, sha="commit-aaa")

    result = pull_model("mtplx/example", cache_dir=tmp_path)

    assert result["reused_existing"] is True
    assert result["resolved_sha"] == "commit-aaa"


def test_pull_model_marker_sha_offline_errs_on_reuse(tmp_path: Path, monkeypatch):
    pack = _write_complete_pack(tmp_path)
    (pack / ".mtplx-source.json").write_text(
        json.dumps(
            {"repo_id": "mtplx/example", "revision": None, "resolved_sha": "commit-aaa"}
        ),
        encoding="utf-8",
    )
    _install_sha_hub(monkeypatch, sha=None)

    result = pull_model("mtplx/example", cache_dir=tmp_path)

    assert result["reused_existing"] is True


def test_pull_model_force_sync_skips_reuse(tmp_path: Path, monkeypatch):
    pack = _write_complete_pack(tmp_path)
    (pack / ".mtplx-source.json").write_text(
        json.dumps(
            {"repo_id": "mtplx/example", "revision": None, "resolved_sha": "commit-aaa"}
        ),
        encoding="utf-8",
    )

    def writer(**kwargs):
        return str(Path(kwargs["local_dir"]))

    captured = _install_sha_hub(
        monkeypatch,
        sha="commit-aaa",
        files={"model-00001-of-00001.safetensors": (7, "blob-1")},
        snapshot_writer=writer,
    )

    result = pull_model("mtplx/example", cache_dir=tmp_path, force_sync=True)

    assert result["reused_existing"] is False
    assert captured["snapshot_revision"] == "commit-aaa"


_SHARD = "model-00001-of-00001.safetensors"
_INDEX = b'{"weight_map": {"lm_head.weight": "model-00001-of-00001.safetensors"}}\n'


def _remote_pack(weights: bytes) -> dict[str, bytes]:
    return {"config.json": b"{}\n", "model.safetensors.index.json": _INDEX, _SHARD: weights}


def _shard_requests(session) -> list[dict]:
    return [request for request in session.requests if request["url"].endswith(_SHARD)]


def test_pull_model_discards_a_partial_from_a_superseded_blob(tmp_path: Path, monkeypatch):
    cached = tmp_path / "mtplx--example"
    cached.mkdir()
    (cached / f"{_SHARD}.incomplete").write_bytes(b"stale-")
    (cached / ".mtplx-transfer.json").write_text(
        json.dumps({"repo_id": "mtplx/example", "revision": "old", "files": {_SHARD: {"blob_id": "blob-old"}}}),
        encoding="utf-8",
    )
    session = _install_fake_hub(
        monkeypatch, _remote_pack(b"fresh-weights"), blob_ids={_SHARD: "blob-new"}
    )
    events: list[dict] = []

    pull_model("mtplx/example", cache_dir=tmp_path, progress_callback=events.append, progress_interval_s=0)

    assert (cached / _SHARD).read_bytes() == b"fresh-weights"
    assert "Range" not in (_shard_requests(session)[0].get("headers") or {})
    assert events[0]["event"] == "start"
    assert events[0]["size_bytes"] == 0
    assert not (cached / ".mtplx-transfer.json").exists()


def test_pull_model_resumes_a_partial_from_the_same_blob_and_verifies_it(tmp_path: Path, monkeypatch):
    cached = tmp_path / "mtplx--example"
    cached.mkdir()
    (cached / f"{_SHARD}.incomplete").write_bytes(b"fresh-")
    (cached / ".mtplx-transfer.json").write_text(
        json.dumps({"repo_id": "mtplx/example", "revision": None, "files": {_SHARD: {"blob_id": "blob-1"}}}),
        encoding="utf-8",
    )
    session = _install_fake_hub(
        monkeypatch,
        _remote_pack(b"fresh-weights"),
        blob_ids={_SHARD: "blob-1"},
        sha256={_SHARD: hashlib.sha256(b"fresh-weights").hexdigest()},
    )
    events: list[dict] = []

    result = pull_model("mtplx/example", cache_dir=tmp_path, progress_callback=events.append, progress_interval_s=0)

    assert result["resumed_existing"] is True
    assert events[0]["event"] == "resume"
    assert events[0]["size_bytes"] == len(b"fresh-")
    assert (_shard_requests(session)[0]["headers"] or {}).get("Range") == "bytes=6-"
    assert (cached / _SHARD).read_bytes() == b"fresh-weights"
    assert not (cached / f"{_SHARD}.incomplete").exists()


def test_pull_model_discards_a_partial_nothing_vouches_for(tmp_path: Path, monkeypatch):
    cached = tmp_path / "mtplx--example"
    cached.mkdir()
    (cached / f"{_SHARD}.incomplete").write_bytes(b"who-knows")
    session = _install_fake_hub(monkeypatch, _remote_pack(b"fresh-weights"), blob_ids={_SHARD: "blob-1"})

    pull_model("mtplx/example", cache_dir=tmp_path, progress_callback=lambda _e: None, progress_interval_s=0)

    assert "Range" not in (_shard_requests(session)[0].get("headers") or {})
    assert (cached / _SHARD).read_bytes() == b"fresh-weights"


def test_pull_model_replaces_a_landed_file_whose_blob_changed(tmp_path: Path, monkeypatch):
    cached = tmp_path / "mtplx--example"
    cached.mkdir()
    (cached / _SHARD).write_bytes(b"old-weights!!")  # same size as the new blob
    (cached / ".mtplx-transfer.json").write_text(
        json.dumps({"repo_id": "mtplx/example", "revision": "old", "files": {_SHARD: {"blob_id": "blob-old"}}}),
        encoding="utf-8",
    )
    _install_fake_hub(monkeypatch, _remote_pack(b"fresh-weights"), blob_ids={_SHARD: "blob-new"})

    pull_model("mtplx/example", cache_dir=tmp_path, progress_callback=lambda _e: None, progress_interval_s=0)

    assert (cached / _SHARD).read_bytes() == b"fresh-weights"


def test_pull_model_rejects_a_landed_file_whose_sha256_differs(tmp_path: Path, monkeypatch):
    cached = tmp_path / "mtplx--example"
    _install_fake_hub(
        monkeypatch, _remote_pack(b"fresh-weights"), blob_ids={_SHARD: "blob-1"}, sha256={_SHARD: "0" * 64}
    )

    with pytest.raises(RuntimeError, match="corrupt download"):
        pull_model("mtplx/example", cache_dir=tmp_path, progress_callback=lambda _e: None, progress_interval_s=0)

    assert not (cached / _SHARD).exists()
    assert not (cached / f"{_SHARD}.incomplete").exists()


# ---- shared Hugging Face cache (issue #445) -------------------------------


def _hf_cache_snapshot(root: Path, repo_id: str, sha: str = "0123456789abcdef") -> Path:
    """Build the layout `huggingface_hub` writes for a downloaded repo."""
    org, name = repo_id.split("/", 1)
    repo_root = root / f"models--{org}--{name}"
    snapshot = repo_root / "snapshots" / sha
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}\n", encoding="utf-8")
    (snapshot / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(b"weights")
    refs = repo_root / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(sha, encoding="utf-8")
    return snapshot


@pytest.fixture
def hf_hub_cache(tmp_path: Path, monkeypatch) -> Path:
    """Point huggingface_hub at an empty cache of our own."""
    constants = pytest.importorskip("huggingface_hub.constants")
    root = tmp_path / "hf-hub"
    root.mkdir()
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(root))
    return root


def test_resolve_model_path_order_1_explicit_local_path_wins(
    tmp_path: Path, hf_hub_cache: Path
):
    explicit = tmp_path / "on-disk"
    explicit.mkdir()
    (explicit / "config.json").write_text("{}\n", encoding="utf-8")
    _hf_cache_snapshot(hf_hub_cache, "mtplx/example")

    assert resolve_model_path(str(explicit), cache_dir=tmp_path) == explicit


def test_resolve_model_path_order_2_private_cache_beats_the_hf_cache(
    tmp_path: Path, hf_hub_cache: Path
):
    """Existing installs must keep resolving exactly where they always did."""
    private = tmp_path / "mtplx--example"
    private.mkdir()
    (private / "config.json").write_text("{}\n", encoding="utf-8")
    (private / "model.safetensors").write_bytes(b"1234")
    _hf_cache_snapshot(hf_hub_cache, "mtplx/example")

    assert resolve_model_path("mtplx/example", cache_dir=tmp_path) == private


def test_resolve_model_path_order_3_falls_back_to_the_shared_hf_cache(
    tmp_path: Path, hf_hub_cache: Path
):
    """A model another MLX tool already downloaded is not downloaded again."""
    snapshot = _hf_cache_snapshot(hf_hub_cache, "mtplx/example")

    resolved = resolve_model_path("mtplx/example", cache_dir=tmp_path)
    assert resolved.resolve() == snapshot.resolve()


def test_resolve_model_path_order_4_missing_everywhere_still_asks_for_a_pull(
    tmp_path: Path, hf_hub_cache: Path
):
    with pytest.raises(FileNotFoundError, match="mtplx pull mtplx/example"):
        resolve_model_path("mtplx/example", cache_dir=tmp_path)


def test_resolve_model_path_ignores_an_incomplete_hf_snapshot(
    tmp_path: Path, hf_hub_cache: Path
):
    """A half-downloaded shared snapshot must not be served as a real model."""
    snapshot = _hf_cache_snapshot(hf_hub_cache, "mtplx/example")
    (snapshot / "model.safetensors").unlink()

    with pytest.raises(FileNotFoundError, match="mtplx pull mtplx/example"):
        resolve_model_path("mtplx/example", cache_dir=tmp_path)


def test_resolve_model_path_survives_a_hub_lookup_that_raises(
    tmp_path: Path, monkeypatch
):
    """A broken or ancient huggingface_hub must not break local resolution."""
    private = tmp_path / "mtplx--example"
    private.mkdir()
    (private / "config.json").write_text("{}\n", encoding="utf-8")
    (private / "model.safetensors").write_bytes(b"1234")

    import huggingface_hub

    def explode(*args, **kwargs):
        raise RuntimeError("hub is unavailable")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", explode)
    assert resolve_model_path("mtplx/example", cache_dir=tmp_path) == private


def test_cached_model_is_complete_rejects_standalone_mtp_sidecar_zero_byte_and_dangling_symlink(
    tmp_path: Path,
):
    # 1) Standalone mtp.safetensors without trunk weights must NOT satisfy completeness.
    sidecar_only = tmp_path / "sidecar-only"
    sidecar_only.mkdir()
    (sidecar_only / "config.json").write_text("{}\n", encoding="utf-8")
    (sidecar_only / "mtp.safetensors").write_bytes(b"mtp")
    assert cached_model_is_complete(sidecar_only) is False

    # 2) Zero-byte symlink target must fail.
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    empty_blob = blobs / "empty"
    empty_blob.write_bytes(b"")
    zero_dir = tmp_path / "zero-symlink"
    zero_dir.mkdir()
    (zero_dir / "config.json").write_text("{}\n", encoding="utf-8")
    (zero_dir / "model.safetensors").symlink_to(empty_blob)
    assert cached_model_is_complete(zero_dir) is False

    # 3) Dangling symlink must fail.
    dangling_dir = tmp_path / "dangling-symlink"
    dangling_dir.mkdir()
    (dangling_dir / "config.json").write_text("{}\n", encoding="utf-8")
    (dangling_dir / "model.safetensors").symlink_to(blobs / "does-not-exist")
    assert cached_model_is_complete(dangling_dir) is False

    # 4) Valid symlink to non-zero blob passes.
    good_blob = blobs / "good"
    good_blob.write_bytes(b"weights")
    good_dir = tmp_path / "good-symlink"
    good_dir.mkdir()
    (good_dir / "config.json").write_text("{}\n", encoding="utf-8")
    (good_dir / "model.safetensors").symlink_to(good_blob)
    assert cached_model_is_complete(good_dir) is True


def test_laguna_source_marker_rejects_mismatched_resolved_sha(tmp_path: Path):
    from mtplx.hf_loader import _source_marker_matches
    from mtplx.models.laguna_config import LAGUNA_S_2_1_REPO_ID, LAGUNA_S_2_1_REVISION

    model_dir = tmp_path / "laguna"
    model_dir.mkdir()
    (model_dir / ".mtplx-source.json").write_text(
        json.dumps(
            {
                "repo_id": LAGUNA_S_2_1_REPO_ID,
                "revision": LAGUNA_S_2_1_REVISION,
                "resolved_sha": "0" * 40,
            }
        ),
        encoding="utf-8",
    )
    assert (
        _source_marker_matches(
            model_dir, repo_id=LAGUNA_S_2_1_REPO_ID, revision=LAGUNA_S_2_1_REVISION
        )
        is False
    )

    (model_dir / ".mtplx-source.json").write_text(
        json.dumps(
            {
                "repo_id": LAGUNA_S_2_1_REPO_ID,
                "revision": LAGUNA_S_2_1_REVISION,
                "resolved_sha": LAGUNA_S_2_1_REVISION,
            }
        ),
        encoding="utf-8",
    )
    assert (
        _source_marker_matches(
            model_dir, repo_id=LAGUNA_S_2_1_REPO_ID, revision=LAGUNA_S_2_1_REVISION
        )
        is True
    )


def test_structured_pull_update_replaces_same_size_changed_shard_after_transfer_marker_removed(
    tmp_path: Path, monkeypatch
):
    """After a completed pull deletes .mtplx-transfer.json, updating to a new commit with a
    same-size changed shard MUST re-download the shard instead of stamping the new SHA over old bytes.
    """
    from mtplx import aria2_downloader, hf_loader

    old_bytes = b"old-shard-123"
    new_bytes = b"new-shard-456"
    assert len(old_bytes) == len(new_bytes)
    sha_a = "1" * 40
    sha_b = "2" * 40
    old_digest = hashlib.sha256(old_bytes).hexdigest()
    new_digest = hashlib.sha256(new_bytes).hexdigest()

    # 1) Python structured pull: pull commit A -> completes & removes .mtplx-transfer.json,
    #    then update to commit B with same-size changed shard.
    py_cache = tmp_path / "py_cache"
    _install_fake_hub(
        monkeypatch,
        _remote_pack(old_bytes),
        blob_ids={_SHARD: "blob-a"},
        sha256={_SHARD: old_digest},
        sha=sha_a,
    )
    res_a = pull_model(
        "mtplx/example",
        cache_dir=py_cache,
        progress_callback=lambda _e: None,
        progress_interval_s=0,
    )
    cached_py = Path(res_a["path"])
    assert (cached_py / _SHARD).read_bytes() == old_bytes
    assert not (cached_py / ".mtplx-transfer.json").exists()

    _install_fake_hub(
        monkeypatch,
        _remote_pack(new_bytes),
        blob_ids={_SHARD: "blob-b"},
        sha256={_SHARD: new_digest},
        sha=sha_b,
    )
    res_b = pull_model(
        "mtplx/example",
        cache_dir=py_cache,
        progress_callback=lambda _e: None,
        progress_interval_s=0,
    )
    assert res_b["reused_existing"] is False
    assert (cached_py / _SHARD).read_bytes() == new_bytes
    marker_py = json.loads((cached_py / ".mtplx-source.json").read_text(encoding="utf-8"))
    assert marker_py["resolved_sha"] == sha_b

    # 2) Aria2 structured pull: same scenario after completed pull removed .mtplx-transfer.json.
    a2_cache = tmp_path / "a2_cache"
    cached_a2 = a2_cache / "mtplx--example"
    cached_a2.mkdir(parents=True)
    for name, content in _remote_pack(old_bytes).items():
        (cached_a2 / name).write_bytes(content)
    (cached_a2 / ".mtplx-source.json").write_text(
        json.dumps(
            {
                "repo_id": "mtplx/example",
                "revision": None,
                "resolved_sha": sha_a,
                "files": {
                    _SHARD: {
                        "size": len(old_bytes),
                        "blob_id": "blob-a",
                        "sha256": old_digest,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    _install_fake_hub(
        monkeypatch,
        _remote_pack(new_bytes),
        blob_ids={_SHARD: "blob-b"},
        sha256={_SHARD: new_digest},
        sha=sha_b,
    )
    monkeypatch.setattr(hf_loader, "_resolve_download_backend", lambda _req: ("aria2", "/usr/bin/aria2c"))
    aria2_fetched: list[str] = []

    def fake_aria2(downloads, **_kw):
        pack_b = _remote_pack(new_bytes)
        for dl in downloads:
            aria2_fetched.append(dl.display_name)
            dl.output.write_bytes(pack_b[dl.display_name])

    monkeypatch.setattr(aria2_downloader, "run_aria2_downloads", fake_aria2)
    pull_model(
        "mtplx/example",
        cache_dir=a2_cache,
        download_backend="aria2",
        progress_callback=lambda _e: None,
        progress_interval_s=0,
    )
    assert _SHARD in aria2_fetched
    assert (cached_a2 / _SHARD).read_bytes() == new_bytes


def test_r2_3_low_disk_update_preserves_working_revision_a_shards(tmp_path: Path, monkeypatch):
    """R2.3: disk headroom check must run BEFORE _discard_superseded_transfers so rev A survives low disk."""
    from mtplx import hf_loader

    old_bytes = b"working-rev-a-shard"
    new_bytes = b"updated-rev-b-shard"
    sha_a = "1" * 40
    sha_b = "2" * 40
    old_digest = hashlib.sha256(old_bytes).hexdigest()
    new_digest = hashlib.sha256(new_bytes).hexdigest()

    _install_fake_hub(
        monkeypatch,
        _remote_pack(old_bytes),
        blob_ids={_SHARD: "blob-a"},
        sha256={_SHARD: old_digest},
        sha=sha_a,
    )
    res_a = pull_model(
        "mtplx/example",
        cache_dir=tmp_path,
        progress_callback=lambda _e: None,
        progress_interval_s=0,
    )
    cached = Path(res_a["path"])
    assert (cached / _SHARD).read_bytes() == old_bytes

    # Switch remote to rev B and simulate low free disk (< 5 GiB headroom).
    _install_fake_hub(
        monkeypatch,
        _remote_pack(new_bytes),
        blob_ids={_SHARD: "blob-b"},
        sha256={_SHARD: new_digest},
        sha=sha_b,
    )
    monkeypatch.setattr(
        hf_loader.shutil,
        "disk_usage",
        lambda _root: SimpleNamespace(free=1 * 1024**3),
    )

    with pytest.raises(RuntimeError, match="insufficient free disk space"):
        pull_model(
            "mtplx/example",
            cache_dir=tmp_path,
            progress_callback=lambda _e: None,
            progress_interval_s=0,
        )

    # Revision A's working shard MUST still be intact on disk!
    assert (cached / _SHARD).is_file()
    assert (cached / _SHARD).read_bytes() == old_bytes


def test_r2_3_interrupted_transfer_marker_blocks_blind_reuse_of_pin_a(tmp_path: Path, monkeypatch):
    """R2.3: when .mtplx-transfer.json for rev B coexists with .mtplx-source.json for rev A,
    never return reused_existing=True for pin A or delete B's transfer marker unless A's files
    cryptographically match A's manifest on disk."""
    from mtplx import hf_loader

    bytes_a = b"revision-a-bytes"
    bytes_b = b"revision-b-bytes"
    assert len(bytes_a) == len(bytes_b)
    sha_a = "a" * 40
    sha_b = "b" * 40
    digest_a = hashlib.sha256(bytes_a).hexdigest()
    digest_b = hashlib.sha256(bytes_b).hexdigest()

    pack_a = _remote_pack(bytes_a)
    files_a = {
        name: {
            "size": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
        for name, content in pack_a.items()
    }

    cached = tmp_path / "mtplx--example"
    cached.mkdir(parents=True)
    for name, content in pack_a.items():
        (cached / name).write_bytes(content)
    # Completed source marker for A.
    (cached / ".mtplx-source.json").write_text(
        json.dumps(
            {
                "repo_id": "mtplx/example",
                "revision": sha_a,
                "resolved_sha": sha_a,
                "files": files_a,
            }
        ),
        encoding="utf-8",
    )
    # Simulate an interrupted update to B that ALREADY overwrote _SHARD on disk!
    (cached / _SHARD).write_bytes(bytes_b)
    (cached / ".mtplx-transfer.json").write_text(
        json.dumps(
            {
                "repo_id": "mtplx/example",
                "revision": sha_b,
                "files": {_SHARD: {"blob_id": "blob-b", "sha256": digest_b}},
            }
        ),
        encoding="utf-8",
    )

    # 1) Offline pull for pin A MUST refuse reuse AND preserve .mtplx-transfer.json.
    with monkeypatch.context() as mp:
        mp.setattr(hf_loader, "_query_repo_snapshot", lambda _r, revision=None: (None, None))
        mp.setitem(
            sys.modules,
            "huggingface_hub",
            SimpleNamespace(
                snapshot_download=lambda **_kw: (_ for _ in ()).throw(RuntimeError("offline-sync-needed"))
            ),
        )
        with pytest.raises(RuntimeError, match="offline-sync-needed"):
            pull_model("mtplx/example", cache_dir=tmp_path, revision=sha_a)
    assert (cached / ".mtplx-transfer.json").is_file()

    # 2) Online pull for pin A MUST NOT return reused_existing=True — it re-downloads A's shard!
    digests_a = {
        name: hashlib.sha256(content).hexdigest() for name, content in pack_a.items()
    }
    _install_fake_hub(
        monkeypatch,
        pack_a,
        blob_ids={_SHARD: "blob-a"},
        sha256=digests_a,
        sha=sha_a,
    )
    repaired = pull_model(
        "mtplx/example",
        cache_dir=tmp_path,
        revision=sha_a,
        progress_callback=lambda _e: None,
        progress_interval_s=0,
    )
    assert repaired["reused_existing"] is False
    assert (cached / _SHARD).read_bytes() == bytes_a
    assert not (cached / ".mtplx-transfer.json").exists()

    # 3) If a stale transfer marker exists while ALL of A's files DO match A's manifest digests,
    #    reuse succeeds cleanly and clears the stale transfer marker.
    (cached / ".mtplx-transfer.json").write_text(
        json.dumps(
            {
                "repo_id": "mtplx/example",
                "revision": sha_b,
                "files": {_SHARD: {"blob_id": "blob-b", "sha256": digest_b}},
            }
        ),
        encoding="utf-8",
    )
    reused = pull_model(
        "mtplx/example",
        cache_dir=tmp_path,
        revision=sha_a,
        progress_callback=lambda _e: None,
        progress_interval_s=0,
    )
    assert reused["reused_existing"] is True
    assert not (cached / ".mtplx-transfer.json").exists()


def _republished_same_size_mtp_pack(
    tmp_path: Path,
    monkeypatch,
    *,
    remote_size_missing: bool = False,
) -> tuple[Path, Path, str, bytes, bytes]:
    """Finished pull of commit-old followed by remote republish of same-size mtp.safetensors (#746)."""
    from mtplx import hf_loader, model_updates

    mtp = "mtp.safetensors"
    old_bytes = b"old-head-0123"
    new_bytes = b"new-head-4567"
    assert len(old_bytes) == len(new_bytes)

    base = _remote_pack(b"trunk-weights")
    pack = tmp_path / "mtplx--example"
    pack.mkdir(parents=True)
    for name, data in base.items():
        (pack / name).write_bytes(data)
    (pack / mtp).write_bytes(old_bytes)
    files = {
        name: {"size": len(data), "blob_id": f"blob-{name}"}
        for name, data in base.items()
    }
    files[mtp] = {"size": len(old_bytes), "blob_id": "blob-mtp-old"}
    (pack / hf_loader.SOURCE_MARKER_FILE).write_text(
        json.dumps(
            {
                "repo_id": "mtplx/example",
                "revision": None,
                "resolved_sha": "commit-old",
                "files": files,
            }
        ),
        encoding="utf-8",
    )

    remote = {**base, mtp: new_bytes}
    blob_ids = {name: f"blob-{name}" for name in remote}
    blob_ids[mtp] = "blob-mtp-new"
    _install_fake_hub(monkeypatch, remote, blob_ids=blob_ids, sha="commit-new")
    if remote_size_missing:
        hub = sys.modules["huggingface_hub"]
        orig_cls = hub.HfApi

        class SizeMissingHfApi(orig_cls):
            def model_info(self, **kwargs):
                info = super().model_info(**kwargs)
                for sib in info.siblings:
                    if sib.rfilename == mtp:
                        sib.size = None
                return info

        hub.HfApi = SizeMissingHfApi

    snapshot_files = {
        name: {
            "size": None if (remote_size_missing and name == mtp) else len(data),
            "blob_id": blob_ids[name],
        }
        for name, data in remote.items()
    }
    snapshot = ("commit-new", snapshot_files)
    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda *_a, **_k: snapshot)
    monkeypatch.setattr(model_updates, "_query_repo_snapshot", lambda *_a, **_k: snapshot)
    return tmp_path, pack, mtp, old_bytes, new_bytes


def test_pull_replaces_republished_same_size_sidecar_with_blob_id_only(
    tmp_path: Path, monkeypatch
):
    """Issue #746 / PR #749: pull replaces same-size republished sidecar with blob_id only (no sha256)."""
    from mtplx import aria2_downloader, hf_loader, model_updates

    # 1) Python structured pull (mtplx pull / mtplx serve --download)
    py_root, pack, mtp, _old, new = _republished_same_size_mtp_pack(
        tmp_path / "py", monkeypatch
    )
    pull_model(
        "mtplx/example",
        cache_dir=py_root,
        progress_callback=lambda _e: None,
        progress_interval_s=0,
    )
    marker = json.loads((pack / hf_loader.SOURCE_MARKER_FILE).read_text(encoding="utf-8"))
    assert marker["resolved_sha"] == "commit-new"
    assert marker["files"][mtp]["blob_id"] == "blob-mtp-new"
    assert (pack / mtp).read_bytes() == new
    assert not list(pack.glob("*.stale"))
    assert not (pack / hf_loader.TRANSFER_MARKER_FILE).exists()

    rows = model_updates.check_model_updates(cache_dir=py_root, manifest=None)
    row = next(r for r in rows if r.repo_id == "mtplx/example")
    assert row.state == model_updates.STATE_CURRENT

    # 2) aria2 structured pull on the same blob-id-only same-size republish
    a2_root, a2_pack, mtp, _old, new = _republished_same_size_mtp_pack(
        tmp_path / "aria2", monkeypatch
    )
    a2_downloaded: list[str] = []

    def fake_run_aria2(downloads, **_kwargs):
        for dl in downloads:
            a2_downloaded.append(dl.display_name)
            dl.output.parent.mkdir(parents=True, exist_ok=True)
            dl.output.write_bytes(new if dl.display_name == mtp else b"x")

    monkeypatch.setattr(hf_loader, "_resolve_download_backend", lambda _b: ("aria2", "/usr/bin/aria2c"))
    monkeypatch.setattr(aria2_downloader, "run_aria2_downloads", fake_run_aria2)
    pull_model(
        "mtplx/example",
        cache_dir=a2_root,
        download_backend="aria2",
        progress_callback=lambda _e: None,
        progress_interval_s=0,
    )
    assert a2_downloaded == [mtp]
    assert (a2_pack / mtp).read_bytes() == new


def test_pull_preserves_old_same_size_sidecar_on_interrupt_and_replaces_on_retry(
    tmp_path: Path, monkeypatch
):
    """Issue #746 / PR #749: KeyboardInterrupt preserves the old working file; retry finishes replacing it."""
    from mtplx import hf_loader

    root, pack, mtp, old, new = _republished_same_size_mtp_pack(tmp_path, monkeypatch)
    orig_download = hf_loader._download_snapshot_with_structured_progress

    def failing_download(**_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(
        hf_loader, "_download_snapshot_with_structured_progress", failing_download
    )
    with pytest.raises(KeyboardInterrupt):
        pull_model(
            "mtplx/example",
            cache_dir=root,
            progress_callback=lambda _e: None,
            progress_interval_s=0,
        )

    assert (pack / mtp).read_bytes() == old
    marker_after_abort = json.loads(
        (pack / hf_loader.SOURCE_MARKER_FILE).read_text(encoding="utf-8")
    )
    assert marker_after_abort["resolved_sha"] == "commit-old"
    assert not list(pack.glob("*.stale"))

    monkeypatch.setattr(
        hf_loader, "_download_snapshot_with_structured_progress", orig_download
    )
    pull_model(
        "mtplx/example",
        cache_dir=root,
        progress_callback=lambda _e: None,
        progress_interval_s=0,
    )
    assert (pack / mtp).read_bytes() == new
    assert not (pack / hf_loader.TRANSFER_MARKER_FILE).exists()


def test_pull_replaces_republished_same_size_sidecar_when_remote_size_is_none(
    tmp_path: Path, monkeypatch
):
    """Remote metadata missing size still replaces a file whose blob_id changed."""
    root, pack, mtp, _old, new = _republished_same_size_mtp_pack(
        tmp_path, monkeypatch, remote_size_missing=True
    )
    pull_model(
        "mtplx/example",
        cache_dir=root,
        progress_callback=lambda _e: None,
        progress_interval_s=0,
    )
    assert (pack / mtp).read_bytes() == new
