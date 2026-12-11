from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

import mtplx.model_updates as model_updates
from mtplx.hf_loader import SOURCE_MARKER_FILE
from mtplx.model_updates import (
    ENGINE_VERSION,
    STATE_CURRENT,
    STATE_ENGINE_UPDATE_REQUIRED,
    STATE_UNKNOWN,
    STATE_UPDATE_AVAILABLE,
    ModelUpdateStatus,
    _cached_pack_repo_id,
    _diff_against_remote,
    check_model_updates,
    engine_satisfies,
    fetch_models_manifest,
    models_manifest_url,
    update_cached_model,
)


def _write_pack(root: Path, name: str, marker: dict | None = None) -> Path:
    pack = root / name
    pack.mkdir(parents=True)
    (pack / "config.json").write_text("{}\n", encoding="utf-8")
    if marker is not None:
        (pack / SOURCE_MARKER_FILE).write_text(
            json.dumps(marker) + "\n", encoding="utf-8"
        )
    return pack


# --- manifest fetch -------------------------------------------------------


def test_models_manifest_url_env_override(monkeypatch):
    assert models_manifest_url() == model_updates.DEFAULT_MANIFEST_URL
    monkeypatch.setenv(model_updates.MANIFEST_URL_ENV, "https://example.test/m.json")
    assert models_manifest_url() == "https://example.test/m.json"


def _fake_urlopen(payload: bytes):
    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

    def opener(request, timeout=None):
        del request, timeout
        return _Resp(payload)

    return opener


def test_fetch_models_manifest_validates_schema(monkeypatch):
    good = {"schema": 1, "models": {"a/b": {"revision": "abc"}}}
    monkeypatch.setattr(
        model_updates.urllib.request,
        "urlopen",
        _fake_urlopen(json.dumps(good).encode()),
    )
    assert fetch_models_manifest() == good

    for bad in (b"[]", b"not json", json.dumps({"schema": 2, "models": {}}).encode(),
                json.dumps({"schema": 1, "models": []}).encode()):
        monkeypatch.setattr(
            model_updates.urllib.request, "urlopen", _fake_urlopen(bad)
        )
        assert fetch_models_manifest() is None


def test_fetch_models_manifest_offline_returns_none(monkeypatch):
    def boom(*_a, **_k):
        raise OSError("offline")

    monkeypatch.setattr(model_updates.urllib.request, "urlopen", boom)
    assert fetch_models_manifest() is None


# --- version gate ---------------------------------------------------------


def test_engine_satisfies_min_version():
    assert engine_satisfies(None)
    assert engine_satisfies("")
    assert engine_satisfies("0.1.0")
    assert engine_satisfies(ENGINE_VERSION)
    assert not engine_satisfies("99.0.0")


# --- delta estimation -----------------------------------------------------


def test_diff_against_remote_uses_blob_ids_then_sizes():
    marker = {
        "files": {
            "mtp.safetensors": {"size": 100, "blob_id": "old"},
            "config.json": {"size": 10, "blob_id": "cfg"},
            "same-size.bin": {"size": 50, "blob_id": "aaa"},
        }
    }
    remote = {
        "mtp.safetensors": {"size": 60, "blob_id": "new"},
        "config.json": {"size": 10, "blob_id": "cfg"},
        "same-size.bin": {"size": 50, "blob_id": "bbb"},
        "added.json": {"size": 5, "blob_id": "add"},
    }
    total, changed = _diff_against_remote(marker, remote)
    assert changed == ("added.json", "mtp.safetensors", "same-size.bin")
    assert total == 60 + 50 + 5


def test_diff_against_remote_without_local_files_is_unknown():
    assert _diff_against_remote({}, {"a": {"size": 1}}) == (None, ())
    assert _diff_against_remote(None, {"a": {"size": 1}}) == (None, ())


# --- repo id resolution ---------------------------------------------------


def test_cached_pack_repo_id_prefers_marker_then_dirname_then_catalog(tmp_path):
    marked = _write_pack(tmp_path, "anything", {"repo_id": "someone/pack"})
    assert _cached_pack_repo_id(marked) == "someone/pack"

    conventional = _write_pack(tmp_path, "owner--repo-name")
    assert _cached_pack_repo_id(conventional) == "owner/repo-name"

    bare = _write_pack(tmp_path, "Qwen3.8-27B-MTPLX-Optimized-Speed")
    assert (
        _cached_pack_repo_id(bare)
        == "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"
    )

    unknown = _write_pack(tmp_path, "some-random-local-model")
    assert _cached_pack_repo_id(unknown) is None


# --- check_model_updates --------------------------------------------------


def test_check_model_updates_states(tmp_path, monkeypatch):
    _write_pack(
        tmp_path,
        "owner--current",
        {"repo_id": "owner/current", "revision": None, "resolved_sha": "sha-cur"},
    )
    _write_pack(
        tmp_path,
        "owner--stale",
        {
            "repo_id": "owner/stale",
            "revision": None,
            "resolved_sha": "sha-old",
            "files": {"mtp.safetensors": {"size": 100, "blob_id": "old"}},
        },
    )
    _write_pack(tmp_path, "owner--untracked", {"repo_id": "owner/untracked"})
    _write_pack(
        tmp_path,
        "owner--gated",
        {"repo_id": "owner/gated", "resolved_sha": "sha-g1"},
    )

    manifest = {
        "schema": 1,
        "models": {
            "owner/current": {"revision": "sha-cur"},
            "owner/stale": {
                "revision": "sha-new",
                "note": "Quantized MTP head",
            },
            "owner/untracked": {"revision": "sha-u2"},
            "owner/gated": {"revision": "sha-g2", "min_engine_version": "99.0.0"},
        },
    }

    def fake_snapshot(repo_id, *, revision=None):
        assert repo_id == "owner/stale"
        assert revision == "sha-new"
        return "sha-new", {"mtp.safetensors": {"size": 60, "blob_id": "new"}}

    monkeypatch.setattr(model_updates, "_query_repo_snapshot", fake_snapshot)

    rows = {
        row.repo_id: row
        for row in check_model_updates(cache_dir=tmp_path, manifest=manifest)
    }
    assert rows["owner/current"].state == STATE_CURRENT
    assert rows["owner/stale"].state == STATE_UPDATE_AVAILABLE
    assert rows["owner/stale"].update_bytes == 60
    assert rows["owner/stale"].changed_files == ("mtp.safetensors",)
    assert rows["owner/stale"].note == "Quantized MTP head"
    assert rows["owner/untracked"].state == STATE_UNKNOWN
    assert rows["owner/gated"].state == STATE_ENGINE_UPDATE_REQUIRED
    assert rows["owner/gated"].min_engine_version == "99.0.0"


def test_check_model_updates_hub_fallback_for_unlisted_repo(tmp_path, monkeypatch):
    _write_pack(
        tmp_path,
        "owner--offmanifest",
        {"repo_id": "owner/offmanifest", "resolved_sha": "sha-1"},
    )
    monkeypatch.setattr(
        model_updates,
        "_query_repo_snapshot",
        lambda repo_id, *, revision=None: ("sha-2", None),
    )
    rows = check_model_updates(cache_dir=tmp_path, manifest=None)
    assert len(rows) == 1
    assert rows[0].state == STATE_UPDATE_AVAILABLE
    assert rows[0].source == "hub"


def test_check_model_updates_offline_reports_unknown_not_error(tmp_path, monkeypatch):
    _write_pack(
        tmp_path,
        "owner--offline",
        {"repo_id": "owner/offline", "resolved_sha": "sha-1"},
    )
    monkeypatch.setattr(
        model_updates,
        "_query_repo_snapshot",
        lambda repo_id, *, revision=None: (None, None),
    )
    rows = check_model_updates(cache_dir=tmp_path, manifest=None)
    assert rows[0].state == STATE_UNKNOWN
    assert rows[0].source == "none"


def test_check_model_updates_skips_symlink_overlays(tmp_path, monkeypatch):
    real = _write_pack(
        tmp_path, "owner--real", {"repo_id": "owner/real", "resolved_sha": "s1"}
    )
    (tmp_path / "overlay-exp").symlink_to(real)
    monkeypatch.setattr(
        model_updates,
        "_query_repo_snapshot",
        lambda repo_id, *, revision=None: ("s1", None),
    )
    rows = check_model_updates(cache_dir=tmp_path, manifest=None)
    assert [row.repo_id for row in rows] == ["owner/real"]


def test_check_model_updates_retains_duplicate_root_identity(tmp_path):
    primary = tmp_path / "primary"
    secondary = tmp_path / "secondary"
    marker = {"repo_id": "owner/pack", "resolved_sha": "sha-1"}
    first = _write_pack(primary, "owner--pack", marker)
    second = _write_pack(secondary, "owner--pack", marker)
    manifest = {
        "schema": 1,
        "models": {"owner/pack": {"revision": "sha-1"}},
    }

    rows = check_model_updates(
        cache_dir=primary,
        search_dirs=[secondary],
        manifest=manifest,
    )

    assert [row.path for row in rows] == [str(first), str(second)]
    assert [row.root for row in rows] == [
        str(primary.resolve()),
        str(secondary.resolve()),
    ]
    assert [row.root_index for row in rows] == [0, 1]
    assert [row.is_primary for row in rows] == [True, False]


def test_check_model_updates_legacy_cache_size_diff(tmp_path, monkeypatch):
    # Pre-2.9 caches have no provenance marker at all. A size mismatch (or a
    # file missing locally — the mtp.safetensors trap) proves staleness and
    # must surface update-available; equal sizes prove nothing and must stay
    # unknown — never a false current.
    stale = _write_pack(tmp_path, "owner--legacy-stale", None)
    (stale / "mtp.safetensors").write_bytes(b"x" * 100)
    same = _write_pack(tmp_path, "owner--legacy-same", None)
    (same / "mtp.safetensors").write_bytes(b"y" * 60)
    _write_pack(tmp_path, "owner--legacy-trap", None)  # mtp.safetensors absent

    manifest = {
        "schema": 1,
        "models": {
            "owner/legacy-stale": {"revision": "sha-ls"},
            "owner/legacy-same": {"revision": "sha-sm"},
            "owner/legacy-trap": {"revision": "sha-tr"},
        },
    }
    listings = {
        "owner/legacy-stale": {
            "config.json": {"size": 3, "blob_id": "c"},
            "mtp.safetensors": {"size": 60, "blob_id": "n"},
            ".gitattributes": {"size": 1500, "blob_id": "g"},
        },
        "owner/legacy-same": {
            "config.json": {"size": 3, "blob_id": "c"},
            "mtp.safetensors": {"size": 60, "blob_id": "n"},
        },
        "owner/legacy-trap": {
            "config.json": {"size": 3, "blob_id": "c"},
            "mtp.safetensors": {"size": 60, "blob_id": "n"},
        },
    }
    monkeypatch.setattr(
        model_updates,
        "_query_repo_snapshot",
        lambda repo_id, *, revision=None: (revision, listings[repo_id]),
    )

    rows = {
        row.repo_id: row
        for row in check_model_updates(cache_dir=tmp_path, manifest=manifest)
    }

    stale_row = rows["owner/legacy-stale"]
    assert stale_row.state == STATE_UPDATE_AVAILABLE
    assert stale_row.local_revision is None
    assert stale_row.changed_files == ("mtp.safetensors",)
    assert stale_row.update_bytes == 60  # .gitattributes ignored

    assert rows["owner/legacy-same"].state == STATE_UNKNOWN

    trap_row = rows["owner/legacy-trap"]
    assert trap_row.state == STATE_UPDATE_AVAILABLE
    assert trap_row.changed_files == ("mtp.safetensors",)


def test_diff_against_local_dir_unsized_remote_still_flags(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "mtp.safetensors").write_bytes(b"x" * 10)
    update_bytes, changed = model_updates._diff_against_local_dir(
        pack, {"mtp.safetensors": {"size": None, "blob_id": "n"}}
    )
    assert changed == ("mtp.safetensors",)
    assert update_bytes is None  # unsized listing: flag the file, skip the sum


def test_diff_against_local_dir_rejects_unsafe_repo_filename(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()

    with pytest.raises(RuntimeError, match="unsafe file path"):
        model_updates._diff_against_local_dir(
            pack, {"../escape": {"size": 1, "blob_id": "bad"}}
        )


# --- update_cached_model --------------------------------------------------


def _write_same_size_pack(root: Path) -> Path:
    """A complete pack whose marker says same-size.json (4 bytes), a
    tokenizer.json that will grow (2 bytes) and the weights were pulled at
    sha-old."""
    pack = _write_pack(
        root,
        "owner--pack",
        {
            "repo_id": "owner/pack",
            "resolved_sha": "sha-old",
            "files": {
                "same-size.json": {"size": 4, "blob_id": "aaa"},
                "tokenizer.json": {"size": 2, "blob_id": "bbb"},
                "model.safetensors": {"size": 8, "blob_id": "www"},
            },
        },
    )
    (pack / "same-size.json").write_text("old!", encoding="utf-8")
    (pack / "tokenizer.json").write_bytes(b"xx")
    (pack / "model.safetensors").write_bytes(b"w" * 8)
    return pack


def _same_size_remote(monkeypatch) -> None:
    monkeypatch.setattr(
        model_updates,
        "_query_repo_snapshot",
        lambda repo_id, *, revision=None: (
            "sha-new",
            {
                "same-size.json": {"size": 4, "blob_id": "ccc"},
                "tokenizer.json": {"size": 9, "blob_id": "ddd"},
                "model.safetensors": {"size": 8, "blob_id": "www"},
            },
        ),
    )


_MANIFEST = {"schema": 1, "models": {"owner/pack": {"revision": "sha-new"}}}


def test_update_cached_model_pins_manifest_revision_and_sets_same_size_aside(
    tmp_path, monkeypatch
):
    pack = _write_same_size_pack(tmp_path)
    _same_size_remote(monkeypatch)
    captured: dict = {}

    def fake_pull(repo_id, **kwargs):
        captured["repo_id"] = repo_id
        captured.update(kwargs)
        stage = Path(kwargs["destination"])
        # Live pack stays complete and untouched while staging downloads changed files.
        assert stage != pack and stage.parent == pack.parent
        assert (pack / "same-size.json").read_text(encoding="utf-8") == "old!"
        assert not (stage / "same-size.json").exists()
        assert not (stage / "tokenizer.json").exists()
        assert (stage / "model.safetensors").exists()
        (stage / "same-size.json").write_text("new!", encoding="utf-8")
        (stage / "tokenizer.json").write_text("123456789", encoding="utf-8")
        return {"repo_id": repo_id, "path": str(stage)}

    monkeypatch.setattr(model_updates, "pull_model", fake_pull)

    result = update_cached_model("owner/pack", cache_dir=tmp_path, manifest=_MANIFEST)

    assert result["repo_id"] == "owner/pack"
    assert result["path"] == str(pack)
    assert captured["revision"] == "sha-new"
    assert captured["force_sync"] is True
    # Staging runs in a hidden sibling beside the resolved canonical dir and swaps atomically.
    assert Path(captured["destination"]).parent == pack.parent
    assert not Path(captured["destination"]).exists()
    # The refetched files landed atomically in place and no .stale remnants exist.
    assert (pack / "same-size.json").read_text(encoding="utf-8") == "new!"
    assert (pack / "tokenizer.json").read_text(encoding="utf-8") == "123456789"
    assert not list(pack.glob("*.stale"))


def test_update_cached_model_interrupted_pull_leaves_the_pack_complete(
    tmp_path, monkeypatch
):
    """C-09: the size-identical file used to be unlinked before the download
    started, so a Ctrl-C or dropped connection left the pack permanently
    incomplete. It is now renamed aside and renamed back on any failure."""
    from mtplx.hf_loader import cached_model_is_complete

    pack = _write_same_size_pack(tmp_path)
    _same_size_remote(monkeypatch)

    def interrupted_pull(repo_id, **kwargs):
        stage = Path(kwargs["destination"])
        assert stage != pack
        assert (pack / "same-size.json").read_text(encoding="utf-8") == "old!"
        assert not (stage / "same-size.json").exists()
        raise KeyboardInterrupt

    monkeypatch.setattr(model_updates, "pull_model", interrupted_pull)

    with pytest.raises(KeyboardInterrupt):
        update_cached_model("owner/pack", cache_dir=tmp_path, manifest=_MANIFEST)

    assert (pack / "same-size.json").read_text(encoding="utf-8") == "old!"
    assert not (pack / "same-size.json.stale").exists()
    assert cached_model_is_complete(pack)

    def failing_pull(repo_id, **kwargs):
        raise RuntimeError("connection dropped")

    monkeypatch.setattr(model_updates, "pull_model", failing_pull)
    with pytest.raises(RuntimeError, match="connection dropped"):
        update_cached_model("owner/pack", cache_dir=tmp_path, manifest=_MANIFEST)
    assert (pack / "same-size.json").read_text(encoding="utf-8") == "old!"
    assert cached_model_is_complete(pack)


def test_update_cached_model_restores_files_when_pull_returns_an_incomplete_pack(
    tmp_path, monkeypatch
):
    pack = _write_same_size_pack(tmp_path)
    _same_size_remote(monkeypatch)

    def broken_pull(repo_id, **kwargs):
        # Returns as if successful but drops weights from staging and never lands same-size.json.
        stage = Path(kwargs["destination"])
        (stage / "model.safetensors").unlink()
        return {"repo_id": repo_id, "path": str(stage)}

    monkeypatch.setattr(model_updates, "pull_model", broken_pull)

    with pytest.raises(RuntimeError, match="did not produce a complete model|missing|size"):
        update_cached_model("owner/pack", cache_dir=tmp_path, manifest=_MANIFEST)

    assert (pack / "same-size.json").read_text(encoding="utf-8") == "old!"
    assert (pack / "model.safetensors").exists()
    assert not (pack / "same-size.json.stale").exists()


def test_update_cached_model_recovers_copies_left_by_a_killed_update(tmp_path, monkeypatch):
    """A SIGKILL between staging and rollback leaves <name>.stale behind. The
    next update puts a copy back when its original is missing and drops it
    when the original landed."""
    pack = _write_pack(tmp_path, "owner--pack", None)
    (pack / "tokenizer.json").write_text("{}", encoding="utf-8")
    (pack / "model.safetensors").write_bytes(b"weights!")
    (pack / "mtp.safetensors.stale").write_bytes(b"head")  # original missing
    (pack / "config.json.stale").write_text("stale", encoding="utf-8")  # original present
    seen: dict = {}

    def fake_pull(repo_id, **kwargs):
        seen["mtp"] = (pack / "mtp.safetensors").read_bytes()
        seen["stale_left"] = sorted(p.name for p in pack.glob("*.stale"))
        return {"repo_id": repo_id, "path": str(kwargs["destination"])}

    monkeypatch.setattr(model_updates, "pull_model", fake_pull)

    update_cached_model("owner/pack", cache_dir=tmp_path, manifest=_MANIFEST)

    assert seen == {"mtp": b"head", "stale_left": []}
    assert (pack / "config.json").read_text(encoding="utf-8") == "{}\n"


def test_update_cached_model_refuses_symlinked_child(tmp_path, monkeypatch):
    """The parent check used to resolve only the parent, so a symlink planted in
    the cache passed and the file removals followed it outside the cache."""
    cache = tmp_path / "cache"
    cache.mkdir()
    outside = _write_pack(tmp_path / "elsewhere", "owner--pack", {"repo_id": "owner/pack"})
    (outside / "same-size.json").write_text("old!", encoding="utf-8")
    link = cache / "owner--pack"
    link.symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(
        model_updates, "pull_model", lambda *a, **k: pytest.fail("must not pull")
    )
    monkeypatch.setattr(
        model_updates,
        "_query_repo_snapshot",
        lambda *a, **k: pytest.fail("must not query"),
    )

    with pytest.raises(ValueError, match="top-level symlink"):
        update_cached_model(
            "owner/pack", cache_dir=cache, destination_path=link, manifest=_MANIFEST
        )

    assert (outside / "same-size.json").read_text(encoding="utf-8") == "old!"
    assert not list(outside.glob("*.stale"))


def test_update_cached_model_targets_bare_layout_dir(tmp_path, monkeypatch):
    # Forge-built / legacy caches use the bare pack name, not owner--name.
    # The update must be pointed at that directory — otherwise pull_model
    # recomputes the canonical path and does a full re-download into a
    # duplicate dir instead of a delta into the pack it was asked to update.
    bare = _write_pack(tmp_path, "pack", None)
    (bare / "tokenizer.json").write_text("{}", encoding="utf-8")
    (bare / "model.safetensors").write_bytes(b"weights!")
    (bare / "mtp.safetensors").write_bytes(b"x" * 100)

    manifest = {"schema": 1, "models": {"owner/pack": {"revision": "sha-new"}}}
    captured: dict = {}

    def fake_pull(repo_id, **kwargs):
        captured.update(kwargs)
        stage = Path(kwargs["destination"])
        captured["seeded_mtp"] = (stage / "mtp.safetensors").read_bytes()
        return {"repo_id": repo_id, "path": str(stage)}

    monkeypatch.setattr(model_updates, "pull_model", fake_pull)

    result = update_cached_model("owner/pack", cache_dir=tmp_path, manifest=manifest)

    assert result["path"] == str(bare)
    assert captured["seeded_mtp"] == b"x" * 100
    assert Path(captured["destination"]).parent == bare.parent
    assert captured["force_sync"] is True


def test_update_cached_model_prefers_populated_bare_over_empty_canonical(
    tmp_path, monkeypatch
):
    # The app (and any caller) may pre-create the canonical owner--name dir.
    # An empty canonical dir must not shadow the populated legacy dir the
    # update was aimed at, or the delta becomes a full re-download.
    (tmp_path / "owner--pack").mkdir()
    bare = _write_pack(tmp_path, "pack", None)
    (bare / "tokenizer.json").write_text("{}", encoding="utf-8")
    (bare / "model.safetensors").write_bytes(b"weights!")
    (bare / "mtp.safetensors").write_bytes(b"x" * 100)

    manifest = {"schema": 1, "models": {"owner/pack": {"revision": "sha-new"}}}
    captured: dict = {}

    def fake_pull(repo_id, **kwargs):
        captured.update(kwargs)
        stage = Path(kwargs["destination"])
        captured["seeded_mtp"] = (stage / "mtp.safetensors").read_bytes()
        return {"repo_id": repo_id, "path": str(stage)}

    monkeypatch.setattr(model_updates, "pull_model", fake_pull)

    result = update_cached_model("owner/pack", cache_dir=tmp_path, manifest=manifest)

    assert result["path"] == str(bare)
    assert captured["seeded_mtp"] == b"x" * 100


def test_update_cached_model_targets_exact_stale_path_when_duplicate_is_current(
    tmp_path, monkeypatch
):
    canonical = _write_pack(tmp_path, "owner--pack", {"repo_id": "owner/pack"})
    (canonical / "mtp.safetensors").write_bytes(b"current")
    bare = _write_pack(tmp_path, "pack", None)
    (bare / "tokenizer.json").write_text("{}", encoding="utf-8")
    (bare / "model.safetensors").write_bytes(b"weights!")
    (bare / "mtp.safetensors").write_bytes(b"stale")

    manifest = {"schema": 1, "models": {"owner/pack": {"revision": "sha-new"}}}
    captured: dict = {}

    def fake_pull(repo_id, **kwargs):
        captured.update(kwargs)
        stage = Path(kwargs["destination"])
        captured["seeded_mtp"] = (stage / "mtp.safetensors").read_bytes()
        return {"repo_id": repo_id, "path": str(stage)}

    monkeypatch.setattr(model_updates, "pull_model", fake_pull)
    monkeypatch.setattr(
        model_updates,
        "_cached_pack_repo_id",
        lambda path: "owner/pack" if path == bare else None,
    )

    result = update_cached_model(
        "owner/pack",
        cache_dir=tmp_path,
        destination_path=bare,
        manifest=manifest,
    )

    assert result["path"] == str(bare)
    assert captured["seeded_mtp"] == b"stale"
    assert (canonical / "mtp.safetensors").read_bytes() == b"current"


def test_update_cached_model_rejects_top_level_symlink(tmp_path, monkeypatch):
    target = _write_pack(
        tmp_path / "external",
        "real-pack",
        {"repo_id": "owner/pack", "resolved_sha": "sha-old"},
    )
    overlay = tmp_path / "owner--pack"
    overlay.symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(
        model_updates, "pull_model", lambda *_args, **_kwargs: pytest.fail("must not pull")
    )

    with pytest.raises(ValueError, match="top-level symlink"):
        update_cached_model(
            "owner/pack",
            cache_dir=tmp_path,
            destination_path=overlay,
            manifest={"schema": 1, "models": {"owner/pack": {"revision": "new"}}},
        )


def test_update_cached_model_rejects_unsafe_changed_filename(tmp_path, monkeypatch):
    pack = _write_pack(
        tmp_path,
        "owner--pack",
        {
            "repo_id": "owner/pack",
            "resolved_sha": "sha-old",
            "files": {"../escape": {"size": 1, "blob_id": "same"}},
        },
    )
    monkeypatch.setattr(
        model_updates,
        "_query_repo_snapshot",
        lambda *_args, **_kwargs: (
            "sha-new",
            {"../escape": {"size": 1, "blob_id": "same"}},
        ),
    )
    monkeypatch.setattr(
        model_updates, "pull_model", lambda *_args, **_kwargs: pytest.fail("must not pull")
    )

    with pytest.raises(RuntimeError, match="unsafe file path"):
        update_cached_model(
            "owner/pack",
            cache_dir=tmp_path,
            destination_path=pack,
            manifest={
                "schema": 1,
                "models": {"owner/pack": {"revision": "sha-new"}},
            },
        )


def test_cmd_models_update_progress_json_emits_pull_schema(monkeypatch, capsys):
    from types import SimpleNamespace

    from mtplx.commands import public

    monkeypatch.setattr(
        public, "fetch_models_manifest", lambda: {"schema": 1, "models": {}},
        raising=False,
    )
    import mtplx.model_updates as mu

    monkeypatch.setattr(
        mu, "fetch_models_manifest", lambda: {"schema": 1, "models": {}}
    )
    captured: dict = {}

    def fake_update(repo, **kwargs):
        captured.update(kwargs)
        kwargs["progress_callback"](
            {
                "event": "progress",
                "repo_id": repo,
                "delta_bytes": 25,
                "size_bytes": 65,
            }
        )
        return {
            "repo_id": repo,
            "path": "/tmp/pack",
            "resolved_sha": "sha-new",
            "size_bytes": 100,
            "started_size_bytes": 40,
        }

    monkeypatch.setattr(mu, "update_cached_model", fake_update)

    args = SimpleNamespace(
        cache_dir=None,
        json=False,
        progress_json=True,
        installed_path="/tmp/pack",
    )
    rc = public._cmd_models_update(args, ["owner/pack"])
    assert rc == 0
    assert captured["destination_path"] == "/tmp/pack"

    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    kinds = [e["event"] for e in events]
    assert kinds[0] == "resolving"
    assert kinds[-1] == "result"
    assert events[-1]["resolved_sha"] == "sha-new"
    assert events[-1]["delta_bytes"] == 60
    assert events[-1]["downloaded_bytes"] == 25


def test_cmd_models_auto_update_targets_exact_primary_path_only(
    monkeypatch, capsys
):
    from types import SimpleNamespace

    from mtplx.commands import public

    primary = ModelUpdateStatus(
        repo_id="owner/pack",
        path="/primary/bare-pack",
        state=STATE_UPDATE_AVAILABLE,
        local_revision="old",
        remote_revision="new",
        source="manifest",
        root="/primary",
        root_index=0,
        is_primary=True,
    )
    secondary = ModelUpdateStatus(
        repo_id="owner/pack",
        path="/archive/owner--pack",
        state=STATE_UPDATE_AVAILABLE,
        local_revision="older",
        remote_revision="new",
        source="manifest",
        root="/archive",
        root_index=1,
        is_primary=False,
    )
    monkeypatch.setattr(model_updates, "fetch_models_manifest", lambda: {"schema": 1, "models": {}})
    monkeypatch.setattr(model_updates, "check_model_updates", lambda **_kwargs: [primary, secondary])
    calls: list[tuple[str, str | None]] = []

    def fake_update(repo, **kwargs):
        calls.append((repo, kwargs.get("destination_path")))
        return {
            "repo_id": repo,
            "path": kwargs.get("destination_path"),
            "resolved_sha": "new",
            "size_bytes": 10,
            "started_size_bytes": 9,
        }

    monkeypatch.setattr(model_updates, "update_cached_model", fake_update)
    args = SimpleNamespace(
        cache_dir="/primary",
        model_search_dirs=["/archive"],
        json=True,
        progress_json=False,
        installed_path=None,
    )

    assert public._cmd_models_update(args, []) == 0
    assert calls == [("owner/pack", "/primary/bare-pack")]
    assert json.loads(capsys.readouterr().out)["updated"][0]["path"] == "/primary/bare-pack"


def test_update_cached_model_fresh_pull_lets_pull_model_resolve(tmp_path, monkeypatch):
    # Nothing cached at all: pull_model owns destination resolution.
    manifest = {"schema": 1, "models": {"owner/pack": {"revision": "sha-new"}}}
    captured: dict = {}

    def fake_pull(repo_id, **kwargs):
        captured.update(kwargs)
        return {"repo_id": repo_id, "path": str(tmp_path / "owner--pack")}

    monkeypatch.setattr(model_updates, "pull_model", fake_pull)

    update_cached_model("owner/pack", cache_dir=tmp_path, manifest=manifest)

    assert captured["destination"] is None


def test_update_cached_model_engine_gate(tmp_path, monkeypatch):
    manifest = {
        "schema": 1,
        "models": {"owner/pack": {"revision": "x", "min_engine_version": "99.0.0"}},
    }
    monkeypatch.setattr(
        model_updates, "pull_model", lambda *a, **k: pytest.fail("must not pull")
    )
    with pytest.raises(RuntimeError, match="requires MTPLX >= 99.0.0"):
        update_cached_model("owner/pack", cache_dir=tmp_path, manifest=manifest)


def test_status_to_dict_roundtrip():
    row = ModelUpdateStatus(
        repo_id="a/b",
        path="/x",
        state=STATE_CURRENT,
        local_revision="s",
        remote_revision="s",
        source="manifest",
    )
    payload = row.to_dict()
    assert payload["repo_id"] == "a/b"
    assert payload["state"] == STATE_CURRENT
    assert payload["changed_files"] == []


def test_cmd_models_update_threads_normalized_repair_files(monkeypatch, capsys):
    from types import SimpleNamespace

    from mtplx.commands import public

    monkeypatch.setattr(model_updates, "fetch_models_manifest", lambda: {"schema": 1, "models": {}})
    captured: dict = {}

    def fake_update(repo, **kwargs):
        captured["repo"] = repo
        captured.update(kwargs)
        return {
            "repo_id": repo,
            "path": "/primary/owner--pack",
            "resolved_sha": "sha-same",
            "size_bytes": 100,
            "started_size_bytes": 50,
        }

    monkeypatch.setattr(model_updates, "update_cached_model", fake_update)
    args = SimpleNamespace(
        cache_dir="/primary",
        json=True,
        progress_json=False,
        installed_path=None,
        repair_files=["./model-00002-of-00002.safetensors"],
    )

    rc = public._cmd_models_update(args, ["owner/pack"])
    assert rc == 0
    assert captured["repo"] == "owner/pack"
    assert captured["repair_files"] == ("model-00002-of-00002.safetensors",)
    payload = json.loads(capsys.readouterr().out)
    assert payload["updated"][0]["repo_id"] == "owner/pack"


def test_update_cached_model_rejects_unpublished_repair_file_and_preserves_local_copy(
    tmp_path, monkeypatch
):
    pack = _write_same_size_pack(tmp_path)
    template = pack / "chat_template.jinja"
    template_text = "{{ bos_token }}{{ content }}\n"
    template.write_text(template_text, encoding="utf-8")
    template_inode = template.stat().st_ino
    _same_size_remote(monkeypatch)
    monkeypatch.setattr(
        model_updates,
        "pull_model",
        lambda *_args, **_kwargs: pytest.fail("must not pull unpublished repair file"),
    )

    with pytest.raises(RuntimeError, match="chat_template.jinja"):
        update_cached_model(
            "owner/pack",
            cache_dir=tmp_path,
            manifest=_MANIFEST,
            repair_files=["chat_template.jinja"],
        )

    assert template.read_text(encoding="utf-8") == template_text
    assert template.stat().st_ino == template_inode


def _valid_minimal_safetensors_bytes(tensor_name: str = "w", payload: bytes = b"ABCD") -> bytes:
    import struct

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


def _install_fake_drafter_hub(
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, bytes],
    *,
    sha: str = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
) -> list[str]:
    import hashlib
    from types import SimpleNamespace

    import mtplx.hf_loader as hf_loader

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
    fetched: list[str] = []

    class _Resp:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload
            self.status_code = 200
            self.headers = {"Content-Length": str(len(payload))}

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def iter_content(self, chunk_size: int = 65536):
            yield self._payload

    class _Session:
        def get(self, url: str, *, headers=None, stream=True, timeout=None):
            for rel, data in files.items():
                if url.endswith("/" + rel):
                    fetched.append(rel)
                    return _Resp(data)
            raise RuntimeError(f"unexpected URL: {url}")

    class _HfApi:
        def model_info(self, repo_id, revision=None, files_metadata=False, token=None):
            return SimpleNamespace(sha=sha, siblings=siblings)

    monkeypatch.setattr(hf_loader, "_query_repo_snapshot", lambda *_a, **_kw: (sha, remote_files))
    monkeypatch.setattr(
        hf_loader,
        "_hub_runtime",
        lambda: (
            _HfApi,
            lambda repo_id, filename, revision=None: f"https://fake.hub/{repo_id}/{revision or sha}/{filename}",
            lambda: _Session(),
            lambda token=None: {},
            lambda _resp: None,
        ),
    )
    monkeypatch.setattr(hf_loader, "_require_download_disk_headroom", lambda *a, **k: None)
    monkeypatch.setattr(hf_loader, "use_system_trust_store", lambda: None)
    return fetched


def test_corrupt_optional_drafter_reports_not_installed_and_repairs_without_touching_trunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import hashlib
    import struct

    from mtplx.commands import public
    from mtplx.model_updates import install_optional_drafter, optional_drafter_status

    pack = tmp_path / "Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality"
    pack.mkdir()
    (pack / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
    trunk_weights = pack / "model.safetensors"
    trunk_bytes = _valid_minimal_safetensors_bytes("trunk", b"TRUNK-WEIGHTS-KEEP")
    trunk_weights.write_bytes(trunk_bytes)
    trunk_inode = trunk_weights.stat().st_ino

    valid_cfg = json.dumps({"architectures": ["DFlash2DraftModel"], "block_size": 16}).encode("utf-8")
    valid_wt = _valid_minimal_safetensors_bytes("draft.w", b"GOOD-DRAFTER-WEIGHTS")
    # Also place a healthy HF cache snapshot to confirm a corrupt pack subdir is NOT masked.
    hf_snap = tmp_path / "hf_snap"
    hf_snap.mkdir()
    (hf_snap / "config.json").write_bytes(valid_cfg)
    (hf_snap / "model.safetensors").write_bytes(valid_wt)
    monkeypatch.setattr(
        "mtplx.block_draft.serve_loop.resolve_hf_cache_block_drafter_snapshot",
        lambda **_kw: hf_snap,
    )

    drafter_dir = pack / "block_drafter"
    drafter_dir.mkdir()
    # Case 1: Malformed block_drafter/config.json with the EXACT same byte length as remote.
    malformed_cfg = b"{" + (b"!" * (len(valid_cfg) - 1))
    assert len(malformed_cfg) == len(valid_cfg)
    (drafter_dir / "config.json").write_bytes(malformed_cfg)
    (drafter_dir / "model.safetensors").write_bytes(valid_wt)
    (drafter_dir / SOURCE_MARKER_FILE).write_text(
        json.dumps(
            {
                "repo_id": "RadixArk/Qwen4-35B-A3B-Dflash2",
                "resolved_sha": "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
                "files": {
                    "config.json": {
                        "size": len(valid_cfg),
                        "blob_id": "blob-config.json",
                        "sha256": hashlib.sha256(valid_cfg).hexdigest(),
                    },
                    "model.safetensors": {
                        "size": len(valid_wt),
                        "blob_id": "blob-model.safetensors",
                        "sha256": hashlib.sha256(valid_wt).hexdigest(),
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    st_bad_cfg = optional_drafter_status(pack, check_hf_cache=True)
    assert st_bad_cfg is not None
    assert st_bad_cfg["installed"] is False
    assert st_bad_cfg["location"] is None

    dry_bad_cfg = install_optional_drafter(str(pack), manifest=None, dry_run=True)
    assert dry_bad_cfg["already_installed"] is False

    fetched = _install_fake_drafter_hub(
        monkeypatch, {"config.json": valid_cfg, "model.safetensors": valid_wt}
    )
    res_cfg = install_optional_drafter(str(pack), manifest=None)
    assert res_cfg["trunk_redownload"] is False
    assert res_cfg["optional_drafter"]["installed"] is True
    assert res_cfg["optional_drafter"]["location"] == "pack_subdir"
    assert (drafter_dir / "config.json").read_bytes() == valid_cfg
    assert (drafter_dir / "model.safetensors").read_bytes() == valid_wt
    assert "config.json" in fetched
    # Healthy drafter weights were reused and trunk weights stayed completely untouched.
    assert "model.safetensors" not in fetched
    assert trunk_weights.read_bytes() == trunk_bytes
    assert trunk_weights.stat().st_ino == trunk_inode

    # Case 2: Corrupt safetensors header (same byte length as remote) with valid config.json.
    corrupt_wt = struct.pack("<Q", len(valid_wt) * 99) + (b"\x00" * (len(valid_wt) - 8))
    assert len(corrupt_wt) == len(valid_wt)
    (drafter_dir / "model.safetensors").write_bytes(corrupt_wt)

    st_bad_wt = optional_drafter_status(pack, check_hf_cache=True)
    assert st_bad_wt is not None
    assert st_bad_wt["installed"] is False
    assert st_bad_wt["location"] is None

    # Auto-fetch helper MUST NOT skip a corrupt drafter as installed=True.
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("MTPLX_OFFLINE", raising=False)
    monkeypatch.delenv("MTPLX_AUTO_FETCH_DRAFTER", raising=False)
    monkeypatch.setattr("mtplx.nax_detect.lossless_default_dflash2_eligible", lambda _f: True)
    fetched2 = _install_fake_drafter_hub(
        monkeypatch, {"config.json": valid_cfg, "model.safetensors": valid_wt}
    )
    auto_res = public._maybe_auto_fetch_optional_drafter(pack, emit_stderr_note=False)
    assert auto_res is not None
    assert auto_res["attempted"] is True
    assert auto_res["installed"] is True
    assert "model.safetensors" in fetched2
    assert (drafter_dir / "model.safetensors").read_bytes() == valid_wt
    assert trunk_weights.read_bytes() == trunk_bytes
    assert trunk_weights.stat().st_ino == trunk_inode
    st_repaired = optional_drafter_status(pack, check_hf_cache=True)
    assert st_repaired is not None and st_repaired["installed"] is True

    # Case 3: Index referencing missing tensor key -> installed=False.
    (drafter_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"missing.tensor": "model.safetensors"}}),
        encoding="utf-8",
    )
    st_bad_idx = optional_drafter_status(pack, check_hf_cache=True)
    assert st_bad_idx is not None and st_bad_idx["installed"] is False
    (drafter_dir / "model.safetensors.index.json").unlink()
    assert optional_drafter_status(pack, check_hf_cache=True)["installed"] is True

    # Case 4: Unfinished transfer marker -> installed=False.
    (drafter_dir / ".mtplx-transfer.json").write_text("{}", encoding="utf-8")
    assert optional_drafter_status(pack, check_hf_cache=True)["installed"] is False


@pytest.mark.parametrize("force_copy_fallback", [False, True])
def test_install_drafter_refetches_seeded_weight_with_payload_digest_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, force_copy_fallback: bool
):
    import hashlib
    import os

    from mtplx import hf_loader
    from mtplx.hf_loader import PullTransferError
    from mtplx.model_updates import install_optional_drafter, optional_drafter_status

    pack = tmp_path / "Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality"
    pack.mkdir()
    (pack / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
    trunk_weights = pack / "model.safetensors"
    trunk_bytes = _valid_minimal_safetensors_bytes("trunk", b"TRUNK-WEIGHTS-KEEP")
    trunk_weights.write_bytes(trunk_bytes)
    trunk_inode = trunk_weights.stat().st_ino

    valid_cfg = json.dumps({"architectures": ["DFlash2DraftModel"], "block_size": 16}).encode("utf-8")
    valid_wt = _valid_minimal_safetensors_bytes("draft.w", b"GOOD-DRAFTER-WEIGHTS")

    # Initial clean component install so `.mtplx-source.json` records valid digests.
    _install_fake_drafter_hub(
        monkeypatch, {"config.json": valid_cfg, "model.safetensors": valid_wt}
    )
    first_res = install_optional_drafter(str(pack), manifest=None)
    assert first_res["optional_drafter"]["installed"] is True

    drafter_dir = pack / "block_drafter"
    assert (drafter_dir / "model.safetensors").read_bytes() == valid_wt
    assert (drafter_dir / SOURCE_MARKER_FILE).is_file()

    # Flip 1 byte in the tensor payload while keeping header, file size, and source marker intact.
    flipped = bytearray(valid_wt)
    flipped[-1] ^= 0x01
    assert len(flipped) == len(valid_wt)
    assert bytes(flipped) != valid_wt
    (drafter_dir / "model.safetensors").write_bytes(bytes(flipped))

    # Healthy launch check keeps O(1) header check (does not hash full payload).
    assert optional_drafter_status(pack, check_hf_cache=False)["installed"] is True

    if force_copy_fallback:
        def _fail_link(_src, _dst):
            raise OSError("EXDEV simulated")

        monkeypatch.setattr(os, "link", _fail_link)

    fetched = _install_fake_drafter_hub(
        monkeypatch, {"config.json": valid_cfg, "model.safetensors": valid_wt}
    )
    repair_res = install_optional_drafter(str(pack), manifest=None)
    assert repair_res["trunk_redownload"] is False
    assert repair_res["optional_drafter"]["installed"] is True
    # Only the digest-mismatched weight file was refetched; healthy config.json was reused.
    assert fetched == ["model.safetensors"]
    assert (drafter_dir / "model.safetensors").read_bytes() == valid_wt
    assert (drafter_dir / "config.json").read_bytes() == valid_cfg
    assert trunk_weights.read_bytes() == trunk_bytes
    assert trunk_weights.stat().st_ino == trunk_inode

    # Fail closed if the remote still serves wrong bytes during refetch (no infinite loop, dest preserved).
    (drafter_dir / "model.safetensors").write_bytes(bytes(flipped))
    bad_remote_wt = bytearray(valid_wt)
    bad_remote_wt[-2] ^= 0xFF
    remote_sha_good = hashlib.sha256(valid_wt).hexdigest()
    # Install hub where manifest advertises valid_wt sha256 but HTTP serves bad_remote_wt.
    _install_fake_drafter_hub(
        monkeypatch, {"config.json": valid_cfg, "model.safetensors": valid_wt}
    )
    orig_hub_runtime = hf_loader._hub_runtime

    def _corrupt_download_runtime():
        HfApi, hf_hub_url, get_session, build_hf_headers, hf_raise_for_status = orig_hub_runtime()
        orig_session = get_session()

        class _CorruptSession:
            def get(self, url, **kwargs):
                resp = orig_session.get(url, **kwargs)
                if url.endswith("/model.safetensors"):
                    resp.iter_content = lambda chunk_size=65536: iter([bytes(bad_remote_wt)])
                return resp

        return HfApi, hf_hub_url, lambda: _CorruptSession(), build_hf_headers, hf_raise_for_status

    monkeypatch.setattr(hf_loader, "_hub_runtime", _corrupt_download_runtime)
    with pytest.raises(PullTransferError) as exc_info:
        install_optional_drafter(str(pack), manifest=None)
    assert exc_info.value.phase == "verify"
    assert hashlib.sha256((drafter_dir / "model.safetensors").read_bytes()).hexdigest() != remote_sha_good
    assert (drafter_dir / "model.safetensors").read_bytes() == bytes(flipped)
    assert trunk_weights.read_bytes() == trunk_bytes
    assert trunk_weights.stat().st_ino == trunk_inode
