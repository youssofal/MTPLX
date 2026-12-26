"""Tests for reusing Hugging Face cache (HF_HOME / HF_HUB_CACHE) across CLI, catalog, and pull."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mtplx import hf_loader
from mtplx import model_catalog
from mtplx import model_folders
from mtplx.cli import main


def _write_hf_snapshot(
    hub_root: Path,
    repo_id: str,
    sha: str = "abcdef1234567890",
    *,
    complete: bool = True,
    write_ref: bool = True,
    pack_meta: dict | None = None,
) -> Path:
    org, name = repo_id.split("/", 1)
    repo_root = hub_root / f"models--{org}--{name}"
    snap = repo_root / "snapshots" / sha
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "config.json").write_text("{}\n", encoding="utf-8")
    (snap / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    if complete:
        (snap / "model.safetensors").write_bytes(b"weights")
    if pack_meta is not None:
        (snap / "mtplx-pack.json").write_text(json.dumps(pack_meta), encoding="utf-8")
    if write_ref:
        refs = repo_root / "refs"
        refs.mkdir(parents=True, exist_ok=True)
        (refs / "main").write_text(sha, encoding="utf-8")
    return snap


def test_hf_hub_cache_dir_prefers_hf_hub_cache_then_hf_home(tmp_path, monkeypatch):
    hf_home = tmp_path / "custom-hf-home"
    hf_hub = tmp_path / "explicit-hub"
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    assert hf_loader.hf_hub_cache_dir() == hf_home / "hub"

    monkeypatch.setenv("HF_HUB_CACHE", str(hf_hub))
    assert hf_loader.hf_hub_cache_dir() == hf_hub


def test_pull_model_reuses_complete_model_from_hf_home_without_downloading(tmp_path, monkeypatch):
    hf_home = tmp_path / "hf_home"
    hub = hf_home / "hub"
    mtplx_cache = tmp_path / "mtplx_models"
    mtplx_cache.mkdir()
    repo = "someone/example-coder"
    snap = _write_hf_snapshot(hub, repo)
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)

    monkeypatch.setattr(
        hf_loader,
        "_query_repo_snapshot",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not query/download when HF_HOME is reusable")),
    )
    monkeypatch.setattr(hf_loader, "_local_matches_remote_index", lambda *a, **kw: True)

    result = hf_loader.pull_model(repo, cache_dir=mtplx_cache)
    assert result["reused_existing"] is True
    assert Path(result["path"]).resolve() == snap.resolve()
    assert not (mtplx_cache / "someone--example-coder").exists()


def test_pull_model_reuses_a_pack_whose_weights_lie_in_the_shared_store(tmp_path, monkeypatch):
    # huggingface_hub 1.32 and later keeps a large file once for all repos, in <cache>/blobs, and the repo's own blob is a link to it.
    hub = tmp_path / "hf_home/hub"
    mtplx_cache = tmp_path / "mtplx_models"
    mtplx_cache.mkdir()
    repo = "someone/example-coder"
    snap = _write_hf_snapshot(hub, repo)
    stored = hub / "blobs/9f" / ("9f" * 32)
    blob = hub / "models--someone--example-coder/blobs" / ("ab" * 32)
    stored.parent.mkdir(parents=True)
    blob.parent.mkdir()
    (snap / "model.safetensors").rename(stored)
    blob.symlink_to(Path("../../blobs/9f") / stored.name)
    (snap / "model.safetensors").symlink_to(Path("../../blobs") / blob.name)
    index = {"weight_map": {"model.embed_tokens.weight": "model.safetensors"}}
    (snap / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.setattr(hf_loader, "_local_matches_remote_index", lambda *a, **kw: True)

    assert hf_loader.inspect_required_pack_files(snap)["missing_files"] == ()
    result = hf_loader.pull_model(repo, cache_dir=mtplx_cache)
    assert result["reused_existing"] is True
    assert Path(result["path"]).resolve() == snap.resolve()

    # A link that leaves the cache is still no file of the pack.
    (tmp_path / "elsewhere").write_bytes(b"weights")
    (snap / "model.safetensors").unlink()
    (snap / "model.safetensors").symlink_to(tmp_path / "elsewhere")
    assert "model.safetensors" in hf_loader.inspect_required_pack_files(snap)["missing_files"]


def test_pull_model_ignores_incomplete_hf_home_snapshot_and_downloads(tmp_path, monkeypatch):
    hf_home = tmp_path / "hf_home"
    hub = hf_home / "hub"
    mtplx_cache = tmp_path / "mtplx_models"
    repo = "someone/incomplete-model"
    _write_hf_snapshot(hub, repo, complete=False)
    monkeypatch.setenv("HF_HOME", str(hf_home))

    assert hf_loader.resolve_hf_repo_snapshot(repo) is None
    with pytest.raises(FileNotFoundError):
        hf_loader.resolve_model_path(repo, cache_dir=mtplx_cache)


def test_hf_layout_inside_added_model_dirs_works_for_resolve_list_catalog_and_folders(tmp_path, monkeypatch):
    primary = tmp_path / "primary"
    primary.mkdir()
    hf_custom = tmp_path / "external_hf_hub"
    snap = _write_hf_snapshot(
        hf_custom,
        "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed",
        pack_meta={
            "source": "thinkingmachines/Inkling-2-Mini",
            "recipe": "bare-speed",
            "display_name": "Inkling 2 Mini Bare Speed",
        },
    )
    (snap / "mtp.safetensors").write_bytes(b"mtp")
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.setattr(hf_loader, "huggingface_cache_path", lambda _repo_id: None)

    resolved = hf_loader.resolve_model_path(
        "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed",
        cache_dir=primary,
        search_dirs=[hf_custom],
    )
    assert resolved.resolve() == snap.resolve()

    cached = hf_loader.list_cached_models(cache_dir=primary, search_dirs=[hf_custom])
    assert any(m.repo_id == "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed" and m.path.resolve() == snap.resolve() for m in cached)

    installed = model_catalog.scan_installed_models(cache_dir=primary, search_dirs=[hf_custom])
    assert any(
        m.catalog is not None
        and m.catalog.id == "inkling2-mini-bare-speed"
        and m.path.resolve() == snap.resolve()
        for m in installed
    )
    assert model_folders.count_packs(hf_custom) == 1


def test_hf_home_models_appear_in_list_and_scan_and_folders_command(tmp_path, monkeypatch, capsys):
    primary = tmp_path / "primary"
    primary.mkdir()
    hf_home = tmp_path / "hf_home"
    snap = _write_hf_snapshot(hf_home / "hub", "vendor/Local-HF-Model")
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.setenv("MTPLX_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("MTPLX_MODEL_DIR", str(primary))

    cached = hf_loader.list_cached_models()
    assert any(m.repo_id == "vendor/Local-HF-Model" and m.path.resolve() == snap.resolve() for m in cached)

    installed = model_catalog.scan_installed_models()
    assert any(m.name == "vendor/Local-HF-Model" and m.path.resolve() == snap.resolve() for m in installed)

    assert main(["folders", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["huggingface_cache"]["role"] == "huggingface_cache"
    assert payload["huggingface_cache"]["packs"] == 1
    assert payload["huggingface_cache"]["read_only"] is True


def test_pull_model_respects_revision_and_40hex_sha_freshness(tmp_path, monkeypatch):
    hf_home = tmp_path / "hf_home"
    hub = hf_home / "hub"
    mtplx_cache = tmp_path / "mtplx_models"
    mtplx_cache.mkdir()
    repo = "someone/rev-model"
    sha_main = "a" * 40
    sha_v2 = "b" * 40
    snap_main = _write_hf_snapshot(hub, repo, sha=sha_main)
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)

    # 1) Explicit revision="v2" must not reuse refs/main snapshot when v2 isn't local.
    assert hf_loader.huggingface_cache_path(repo, revision="v2") is None

    # 2) Exact 40-hex snapshots/<sha> compares commit SHA against remote:
    #    matching SHA or offline (remote_sha=None) reuses HF_HOME cleanly.
    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda _r, revision=None: (sha_main, None))
    reused = hf_loader.pull_model(repo, cache_dir=mtplx_cache)
    assert reused["reused_existing"] is True
    assert Path(reused["path"]).resolve() == snap_main.resolve()

    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda _r, revision=None: (None, None))
    reused_offline = hf_loader.pull_model(repo, cache_dir=mtplx_cache)
    assert reused_offline["reused_existing"] is True

    # 3) Explicit revision pointing to a 40-hex local snapshot can reuse matching remote SHA
    #    without falling back to main; stale SHA does NOT reuse HF_HOME.
    snap_v2 = _write_hf_snapshot(hub, repo, sha=sha_v2, write_ref=False)
    (hub / "models--someone--rev-model" / "refs" / "v2").write_text(sha_v2, encoding="utf-8")
    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda _r, revision=None: (sha_v2, None))
    reused_v2 = hf_loader.pull_model(repo, cache_dir=mtplx_cache, revision="v2")
    assert reused_v2["reused_existing"] is True
    assert Path(reused_v2["path"]).resolve() == snap_v2.resolve()


def test_iter_hf_cache_models_skips_incomplete_sidecar_snapshot_for_older_complete(tmp_path, monkeypatch):
    import os

    hf_home = tmp_path / "hf_home"
    hub = hf_home / "hub"
    repo = "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed"
    old_snap = _write_hf_snapshot(
        hub,
        repo,
        sha="1" * 40,
        write_ref=False,
        pack_meta={"source": "thinkingmachines/Inkling-2-Mini", "recipe": "bare-speed"},
    )
    (old_snap / "mtp.safetensors").write_bytes(b"mtp")
    new_partial_snap = _write_hf_snapshot(
        hub,
        repo,
        sha="2" * 40,
        write_ref=True,  # refs/main points at newer snapshot missing mtp.safetensors
    )
    os.utime(old_snap, (1000, 1000))
    os.utime(new_partial_snap, (2000, 2000))

    found = hf_loader.iter_hf_cache_models(hub, require_complete=True)
    assert len(found) == 1
    assert found[0][0] == repo
    assert found[0][1].resolve() == old_snap.resolve()


def test_huggingface_cache_path_passes_cache_dir_and_rejects_incomplete_fallback(
    tmp_path, monkeypatch
):
    import sys
    from types import SimpleNamespace

    hf_home = tmp_path / "runtime_hf_home"
    hub = hf_home / "hub"
    repo = "someone/fallback-check"
    # Create a partial snapshot (no weights) inside runtime HF_HOME.
    partial = _write_hf_snapshot(hub, repo, complete=False)
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)

    seen_calls: list[dict] = []

    def fake_snapshot_download(repo_id, **kwargs):
        seen_calls.append({"repo_id": repo_id, **kwargs})
        return str(partial)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=fake_snapshot_download),
    )

    assert hf_loader.huggingface_cache_path(repo) is None
    assert len(seen_calls) == 1
    assert seen_calls[0]["cache_dir"] == str(hub)
    assert seen_calls[0]["local_files_only"] is True


def test_pull_model_offline_rejects_mismatched_commit_pin_and_non_main_snapshot(
    tmp_path, monkeypatch
):
    import sys
    from types import SimpleNamespace

    hf_home = tmp_path / "hf_home"
    hub = hf_home / "hub"
    mtplx_cache = tmp_path / "mtplx_models"
    mtplx_cache.mkdir()
    repo = "someone/pin-test"
    sha_a = "a" * 40
    sha_b = "b" * 40
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)

    # Local writable cache recorded at commit A.
    cached = mtplx_cache / "someone--pin-test"
    cached.mkdir()
    (cached / "config.json").write_text("{}\n", encoding="utf-8")
    (cached / "model.safetensors").write_bytes(b"weights")
    (cached / ".mtplx-source.json").write_text(
        json.dumps({"repo_id": repo, "revision": None, "resolved_sha": sha_a}),
        encoding="utf-8",
    )

    download_attempts: list[dict] = []

    def fail_download(**kwargs):
        download_attempts.append(kwargs)
        raise RuntimeError("offline-no-download")

    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda _r, revision=None: (None, None))
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=fail_download),
    )

    # 1) Offline pull pinned to commit B must NEVER reuse commit A.
    with pytest.raises(RuntimeError, match="offline-no-download"):
        hf_loader.pull_model(repo, cache_dir=mtplx_cache, revision=sha_b)
    assert download_attempts and download_attempts[-1]["revision"] == sha_b

    # 2) Offline pull for named branch "v2" must NOT reuse a "main" cache.
    download_attempts.clear()
    with pytest.raises(RuntimeError, match="offline-no-download"):
        hf_loader.pull_model(repo, cache_dir=mtplx_cache, revision="v2")
    assert download_attempts and download_attempts[-1]["revision"] == "v2"

    # 3) Offline pull for default main (revision=None) must NOT silently treat a
    #    non-main HF_HOME snapshot (refs/main absent, only refs/v2) as fresh main.
    repo2 = "someone/non-main-only"
    _write_hf_snapshot(hub, repo2, sha=sha_b, write_ref=False)
    refs_dir = hub / "models--someone--non-main-only" / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    (refs_dir / "v2").write_text(sha_b, encoding="utf-8")
    download_attempts.clear()
    with pytest.raises(RuntimeError, match="offline-no-download"):
        hf_loader.pull_model(repo2, cache_dir=mtplx_cache)
    assert len(download_attempts) == 1

    # 4) Copied/external-SSD HF snapshot with NO refs/ metadata at all and one
    #    unambiguous snapshot directory MUST be reusable offline when revision=None.
    repo3 = "someone/copied-snapshot"
    copied_snap = _write_hf_snapshot(hub, repo3, sha="d" * 40, write_ref=False)
    download_attempts.clear()
    reused_copied = hf_loader.pull_model(repo3, cache_dir=mtplx_cache)
    assert reused_copied["reused_existing"] is True
    assert Path(reused_copied["path"]).resolve() == copied_snap.resolve()
    assert download_attempts == []


def test_file_sha256_memoizes_by_stat_and_invalidates_on_change(tmp_path, monkeypatch):
    """Repeated SHA-256 verification of an unchanged file during a pull must
    read the file once instead of re-hashing multi-GB shards up to 5x."""
    target = tmp_path / "shard.safetensors"
    target.write_bytes(b"initial-weights-payload")

    open_calls = 0
    orig_open = Path.open

    def counting_open(self, mode="r", *args, **kwargs):
        nonlocal open_calls
        if self == target and "r" in str(mode):
            open_calls += 1
        return orig_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counting_open)
    d1 = hf_loader._file_sha256(target)
    d2 = hf_loader._file_sha256(target)
    d3 = hf_loader._file_sha256(target)
    assert d1 is not None and d1 == d2 == d3
    assert open_calls == 1

    # Mutating size/content invalidates the stat-keyed memo entry immediately.
    target.write_bytes(b"updated-weights-payload-different-size")
    d4 = hf_loader._file_sha256(target)
    assert d4 is not None and d4 != d1
    assert open_calls == 2


def test_pull_model_online_branch_prefers_resolved_sha(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    mtplx_cache = tmp_path / "mtplx_models"
    mtplx_cache.mkdir()
    repo = "someone/branch-pin"
    resolved_sha = "c" * 40
    captured: dict = {}

    def fake_snapshot_download(**kwargs):
        captured.update(kwargs)
        dest = Path(kwargs["local_dir"])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "config.json").write_text("{}\n", encoding="utf-8")
        (dest / "model.safetensors").write_bytes(b"weights")
        return str(dest)

    monkeypatch.setattr(
        hf_loader,
        "_query_repo_snapshot",
        lambda _r, revision=None: (resolved_sha, None),
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=fake_snapshot_download),
    )

    result = hf_loader.pull_model(repo, cache_dir=mtplx_cache, revision="v2")
    assert result["reused_existing"] is False
    assert captured["revision"] == resolved_sha


def test_mtp_sidecar_required_for_inkling_mimo_bonsai_and_flash_next_hf_snapshots(
    tmp_path, monkeypatch
):
    primary = tmp_path / "primary"
    primary.mkdir()
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.setattr(hf_loader, "huggingface_cache_path", lambda _r, **_kw: None)

    packs = [
        (
            "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed",
            {"source": "thinkingmachines/Inkling-2-Mini", "recipe": "bare-speed"},
        ),
        ("Youssofal/MiMo-V2.6-Qwen-9B-MTPLX-Optimized-Speed", None),
        ("Youssofal/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed", None),
        ("Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed", None),
    ]
    for idx, (repo, pack_meta) in enumerate(packs):
        hub = tmp_path / f"hub_{idx}"
        snap = _write_hf_snapshot(hub, repo, sha=f"{idx + 1}" * 40, pack_meta=pack_meta)
        if repo.lower().startswith("youssofal/qwen3."):
            (snap / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "model.safetensors"}}),
                encoding="utf-8",
            )
            (snap / "mtplx_runtime.json").write_text(
                json.dumps({"arch_id": "qwen4-next"}),
                encoding="utf-8",
            )
        # Missing mtp.safetensors -> must be rejected EVERYWHERE even with valid mtplx-pack.json.
        assert hf_loader.resolve_hf_repo_snapshot(repo, hub_cache=hub) is None, repo
        assert hf_loader.iter_hf_cache_models(hub, require_complete=True) == [], repo
        assert hf_loader.list_cached_models(cache_dir=primary, search_dirs=[hub]) == [], repo
        assert model_catalog.scan_installed_models(cache_dir=primary, search_dirs=[hub]) == [], repo
        assert model_folders.count_packs(hub) == 0, repo

        # Adding non-zero mtp.safetensors makes the snapshot ready across all surfaces.
        (snap / "mtp.safetensors").write_bytes(b"mtp")
        assert hf_loader.resolve_hf_repo_snapshot(repo, hub_cache=hub) == snap, repo
        assert len(hf_loader.iter_hf_cache_models(hub, require_complete=True)) == 1, repo
        assert len(hf_loader.list_cached_models(cache_dir=primary, search_dirs=[hub])) == 1, repo
        assert len(model_catalog.scan_installed_models(cache_dir=primary, search_dirs=[hub])) == 1, repo
        assert model_folders.count_packs(hub) == 1, repo


def test_hf_snapshot_missing_tokenizer_rejected_and_count_packs_requires_complete(
    tmp_path, monkeypatch
):
    primary = tmp_path / "primary"
    primary.mkdir()
    hub = tmp_path / "hub"
    repo_no_tok = "someone/no-tokenizer"
    snap = _write_hf_snapshot(hub, repo_no_tok)
    (snap / "tokenizer.json").unlink()

    repo_partial = "someone/config-only"
    _write_hf_snapshot(hub, repo_partial, complete=False)

    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.setattr(hf_loader, "huggingface_cache_path", lambda _r, **_kw: None)

    assert hf_loader.resolve_hf_repo_snapshot(repo_no_tok, hub_cache=hub) is None
    assert hf_loader.list_cached_models(cache_dir=primary, search_dirs=[hub]) == []
    assert model_catalog.scan_installed_models(cache_dir=primary, search_dirs=[hub]) == []
    assert model_folders.count_packs(hub) == 0


def test_pull_model_offline_rejects_contradictory_source_marker_revision_vs_resolved_sha(
    tmp_path, monkeypatch
):
    """A marker claiming revision=B while resolved_sha=A!=B must NEVER pass offline reuse for pin B."""
    import sys
    from types import SimpleNamespace

    mtplx_cache = tmp_path / "mtplx_models"
    repo = "someone/contradictory-marker"
    sha_a = "a" * 40
    sha_b = "b" * 40
    cached = mtplx_cache / "someone--contradictory-marker"
    cached.mkdir(parents=True)
    (cached / "config.json").write_text("{}\n", encoding="utf-8")
    (cached / "model.safetensors").write_bytes(b"commit-a-bytes")
    (cached / ".mtplx-source.json").write_text(
        json.dumps({"repo_id": repo, "revision": sha_b, "resolved_sha": sha_a}),
        encoding="utf-8",
    )
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty-hf"))
    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda _r, revision=None: (None, None))

    assert (
        hf_loader._source_marker_matches(cached, repo_id=repo, revision=sha_b) is False
    )

    attempted_download: list[str | None] = []

    def fake_snapshot_download(**kwargs):
        attempted_download.append(kwargs.get("revision"))
        raise RuntimeError("offline")

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=fake_snapshot_download),
    )
    with pytest.raises(RuntimeError, match="offline"):
        hf_loader.pull_model(repo, cache_dir=mtplx_cache, revision=sha_b)
    assert attempted_download == [sha_b]


def test_hf_refs_apple_double_sidecar_does_not_break_snapshot_resolution(
    tmp_path, monkeypatch
):
    """macOS writes a binary ._<name> sidecar next to files on exFAT/FAT volumes.

    A ._main sitting beside refs/main is not a ref, but it was read as UTF-8
    text, so every resolution against that cache died with UnicodeDecodeError
    before any snapshot was considered (PR #748).
    """
    hf_home = tmp_path / "hf_home"
    hub = hf_home / "hub"
    repo = "someone/exfat-sidecar-model"
    snap = _write_hf_snapshot(hub, repo)
    refs = hub / "models--someone--exfat-sidecar-model" / "refs"
    # AppleDouble header (00 05 16 07) whose byte 37 is 0xb0, as macOS writes it.
    (refs / "._main").write_bytes(b"\x00\x05\x16\x07" + b"\x00" * 33 + b"\xb0\x00\x00\x00")
    (refs / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1\xff\xfe")
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)

    assert hf_loader.resolve_hf_repo_snapshot(repo).resolve() == snap.resolve()
    found = hf_loader.iter_hf_cache_models(hub, require_complete=True)
    assert [row[1].resolve() for row in found] == [snap.resolve()]


def test_pull_model_offline_ignores_dotfile_metadata_in_exfat_refs(
    tmp_path, monkeypatch
):
    """Dot-prefixed macOS metadata in refs/ or snapshots/ must not block offline reuse."""
    hf_home = tmp_path / "hf_home"
    hub = hf_home / "hub"
    mtplx_cache = tmp_path / "mtplx_models"
    mtplx_cache.mkdir()
    repo = "someone/exfat-copied-snapshot"
    snap = _write_hf_snapshot(hub, repo, sha="e" * 40, write_ref=False)
    refs = hub / "models--someone--exfat-copied-snapshot" / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "._main").write_bytes(b"\x00\x05\x16\x07" + b"\x00" * 33 + b"\xb0\x00\x00\x00")
    (refs / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1\xff\xfe")
    (snap.parent / ".Trashes").mkdir()
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda _r, revision=None: (None, None))

    reused = hf_loader.pull_model(repo, cache_dir=mtplx_cache)
    assert reused["reused_existing"] is True
    assert Path(reused["path"]).resolve() == snap.resolve()
