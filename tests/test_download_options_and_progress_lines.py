"""#801: updates and drafters take the download engine that `mtplx pull` takes, and a download that
does not run in a terminal says how far it is."""

from __future__ import annotations

import pytest

from mtplx import cli, model_updates
from mtplx.commands import public
from mtplx.ui import download_progress


@pytest.mark.parametrize(
    "command, fetch",
    [
        (["models", "--update", "owner/pack"], "pull_model"),
        (["models", "--install-drafter", "owner/pack"], "pull_optional_component"),
    ],
)
def test_the_download_engine_reaches_the_download(command, fetch, monkeypatch, tmp_path):
    asked = []

    def download(*_args, **kwargs):
        asked.append(kwargs["download_backend"])
        return {"repo_id": "owner/pack", "path": str(tmp_path), "resolved_sha": "abc", "size_bytes": 1}

    monkeypatch.setattr(model_updates, fetch, download)
    monkeypatch.setattr(model_updates, "fetch_models_manifest", lambda: None)
    monkeypatch.setattr(model_updates, "_resolve_drafter_target_pack", lambda *_a, **_k: (tmp_path, "owner/pack"))
    monkeypatch.setattr(
        model_updates,
        "optional_drafter_status",
        lambda *_a, **_k: {"repo_id": "owner/drafter", "kind": "dflash2", "target_subdir": "dflash2"},
    )
    run = public._cmd_models_update if fetch == "pull_model" else public._cmd_models_install_drafter
    for choice, words in (("python", []), ("aria2", ["--download-backend", "aria2"])):
        args = cli.build_parser().parse_args([*command, "--cache-dir", str(tmp_path), *words])
        assert run(args, ["owner/pack"] if fetch == "pull_model" else "owner/pack") == 0
        assert asked.pop() == choice


def test_outside_a_terminal_every_percent_gets_a_line_and_a_slow_line_one_a_minute(monkeypatch, capsys):
    clock = [0.0]
    monkeypatch.setattr(download_progress.time, "monotonic", lambda: clock[0])
    show = download_progress.from_progress_event_callback(
        progress=download_progress.RichDownloadProgress(repo_id="owner/pack")
    )
    total, size = 20_000_000_000, 0

    def run(minutes, bytes_a_second):
        nonlocal size
        capsys.readouterr()
        for _ in range(int(minutes * 60 / 0.5)):
            clock[0] += 0.5
            size += bytes_a_second // 2
            show({"event": "progress", "size_bytes": size, "total_bytes": total})
        return capsys.readouterr().out.splitlines()

    show({"event": "start", "size_bytes": 0, "total_bytes": total})
    slow = run(minutes=10, bytes_a_second=250_000)
    assert len(slow) == 10
    assert slow[-1].split() == "owner/pack: 0.8% 150.0 MB / 20.0 GB @ 250.0 KB/s 22:03:20 left".split()
    fast = run(minutes=3, bytes_a_second=100_000_000)
    assert len(fast) == 36, "one in 5 seconds at most"
    assert fast[-1].endswith("left")
