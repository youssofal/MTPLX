# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""The drafter a running server should use, whether it does, and what is being done about it.

A pack from an older version has no block drafter, and a download can stop half way. The server
then starts at once on the model's own draft heads, says so in one plain sentence (the log,
``/health`` and the app show the same one) and fetches the file while it answers.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Callable

from mtplx.drafter_choice import BLOCK, HEADS, DrafterChoice

RETRY_S = 600.0


def _env_is(name: str, words: set[str]) -> bool:
    return str(os.environ.get(name) or "").strip().lower() in words


def downloads_allowed() -> bool:
    """False with ``--no-drafter`` or in an offline launch."""

    return not (
        _env_is("MTPLX_AUTO_FETCH_DRAFTER", {"0", "false", "no", "off"})
        or any(_env_is(key, {"1", "true", "yes", "on"}) for key in ("HF_HUB_OFFLINE", "MTPLX_OFFLINE"))
    )


class ServedDrafter:
    """``swaps_live``: a file that arrives is used by the next answer. Inkling builds its round
    around the drafter while it loads, so there it waits for the next start."""

    def __init__(self, choice: DrafterChoice, pack: str | Path | None, *, swaps_live: bool = True) -> None:
        self.choice = choice
        self.pack = Path(pack) if pack else None
        self.swaps_live = swaps_live
        #: Why the block drafter this server should use does not draft, or None when all is well.
        self.problem: str | None = None
        self.download: str | None = None  # running, waiting, done, off
        self.done_bytes = 0
        self.total_bytes: int | None = None
        self._status: dict[str, Any] = {}
        self._stop = threading.Event()

    def look(self, failure: str | None = None) -> None:
        """Work out why the block drafter is not drafting. ``failure``: it is there but did not load."""

        from mtplx.hf_loader import _optional_drafter_dir_has_unfinished_transfer
        from mtplx.model_updates import optional_drafter_status

        self._status = (optional_drafter_status(self.pack) if self.pack else None) or {}
        folder = Path(str(self._status.get("target_path") or ""))
        if not self._status.get("available"):
            self.problem = "does not exist for this model"
        elif failure:
            self.problem = f"could not be loaded ({failure})"
        elif self._status.get("installed"):
            self.problem = None
            return
        elif self._status.get("config_only") or _optional_drafter_dir_has_unfinished_transfer(folder):
            self.problem = "did not finish downloading"
        elif (folder / "config.json").exists():
            self.problem = "is damaged"
        else:
            self.problem = "is not on this Mac yet"
        self.total_bytes = self._status.get("approx_bytes")
        self.download = "off"

    def on_its_way(self) -> bool:
        """True when a later answer of this server will use it, so its memory is planned now."""

        return self._can_fetch() and self.swaps_live

    def _can_fetch(self) -> bool:
        return self.problem is not None and bool(self._status.get("available")) and downloads_allowed()

    def note(self) -> str | None:
        """The one sentence the log, /health and the app show; None when the right drafter runs."""

        if self.problem is None:
            return None
        text = f"The block drafter {self.problem}, so answers use the model's own draft heads"
        if not self._status.get("available"):
            return f"{text}."
        text = f"{text} and are slower."
        then = "Answers switch to it by themselves." if self.swaps_live else "Restart MTPLX once it is here."
        if self.download == "running":
            size = f" ({self.total_bytes / 1e9:.1f} GB)" if self.total_bytes else ""
            return f"{text} It is downloading now{size}. {then}"
        if self.download == "waiting":
            return f"{text} The download failed and is tried again every {RETRY_S / 60:.0f} minutes. {then}"
        if self.download == "done":
            return "The block drafter has arrived. Restart MTPLX to use it."
        command = self._status.get("install_command")
        return f"{text} Get it with: {command}" if command else text

    def report(self, using: str) -> dict[str, Any]:
        """The ``drafter`` block of /health."""

        return {
            "wanted": self.choice.drafter,
            "using": using,
            "why": self.choice.why,
            "chosen_by_user": self.choice.pinned,
            "note": self.note(),
            "download": self.download,
            "done_bytes": self.done_bytes,
            "total_bytes": self.total_bytes,
        }

    def fetch(self, *, arrived: Callable[[], None], say: Callable[[str], None]) -> threading.Thread | None:
        """Download what is missing in the background. ``arrived`` hands it to the server."""

        if not self._can_fetch():
            return None
        self.download = "running"
        thread = threading.Thread(target=self._fetch, args=(arrived, say), name="mtplx-drafter", daemon=True)
        thread.start()
        return thread

    def stop(self) -> None:
        self._stop.set()

    def _progress(self, event: dict[str, Any]) -> None:
        self.done_bytes = int(event.get("size_bytes") or self.done_bytes)
        self.total_bytes = event.get("total_bytes") or self.total_bytes

    def _fetch(self, arrived: Callable[[], None], say: Callable[[str], None]) -> None:
        from mtplx.model_updates import install_optional_drafter

        said = False
        while not self._stop.is_set():
            try:
                install_optional_drafter(
                    str(self.pack), manifest=None, progress_callback=self._progress, cancel_event=self._stop
                )
                self.download = "done"
                if self.swaps_live:
                    self.problem = None
                    arrived()
                say(self.note() or "The block drafter has arrived. Answers use it from now on.")
                return
            except Exception as exc:  # no connection, no space: keep answering, say it once, try again
                self.download = "waiting"
                if not said:
                    say(f"{self.note()} ({type(exc).__name__}: {exc})")
                    said = True
            self._stop.wait(RETRY_S)
            self.download = "running"


__all__ = ["BLOCK", "HEADS", "ServedDrafter", "downloads_allowed"]
