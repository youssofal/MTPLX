# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Metal kernels live in ``.metal`` files beside the Python that launches them.

``foo.py`` opens ``foo.metal`` once, when it is imported, and hands MLX its pieces by name::

    _METAL = metal_beside(__file__)
    mx.fast.metal_kernel(name="foo", source=_METAL["foo.source"], ...)

In ``foo.metal`` a piece is the text between its two marker lines::

    // MARK: - foo.source
    uint row = thread_position_in_grid.x;
    // END foo.source

A piece reaches MLX exactly as written. MLX derives a kernel's arguments from the words in its text, comments
included, and macOS caches the compiled kernel by that text. What stands outside the markers is for readers only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

_LOG = logging.getLogger(__name__)
_MARK = re.compile(r"^// MARK: - (\S+)\n", re.M)
_OPENS = re.compile(r"^_METAL = metal_beside\(__file__\)$", re.M)
_PACKAGE = Path(__file__).parent
_STAMP = "metal_files.json"


class MetalFile(dict):
    """The pieces of one ``.metal`` file, by name."""

    def __init__(self, path: Path):
        self.path = path
        text, at = path.read_text("utf-8") + "\n", 0
        while mark := _MARK.search(text, at):
            end = text.find(f"\n// END {mark[1]}\n", mark.end() - 1)
            if end >= 0:
                self[mark[1]] = text[mark.end():end]
            at = max(mark.end(), end)

    def __missing__(self, name: str) -> str:
        raise KeyError(f"{self.path} has no piece marked {name!r}")


def metal_beside(module_file: str) -> MetalFile:
    """Open the ``.metal`` file beside ``module_file``."""
    path = Path(module_file).with_suffix(".metal")
    if not path.is_file():
        problem = f"{path} is missing, so {Path(module_file).name} has no kernels. Reinstall MTPLX."
        _LOG.error(problem)  # many callers take a slower path when a kernel module does not import
        raise RuntimeError(problem)
    return MetalFile(path)


def kernel_modules(package: Path) -> list[Path]:
    """Every module under ``package`` that keeps its kernels in the ``.metal`` file beside it."""
    return [path for path in sorted(package.rglob("*.py")) if _OPENS.search(path.read_text("utf-8"))]


def _pair_digest(module: Path) -> str:
    return hashlib.sha256(module.read_bytes() + b"\0" + module.with_suffix(".metal").read_bytes()).hexdigest()


def write_stamp(package: Path) -> None:
    """Record each kernel module of a built ``package`` with its ``.metal`` file. A missing file stops the build."""
    stamp = {module.relative_to(package).as_posix(): _pair_digest(module) for module in kernel_modules(package)}
    (package / _STAMP).write_text(json.dumps(stamp, indent=1) + "\n", "utf-8")


def broken_install() -> str | None:
    """The refusal line when an installed copy lost a ``.metal`` file or mixes two builds.

    Asked once per model load, from the files as they are now: an update under a running server is no fault.
    """
    stamp = _PACKAGE / _STAMP
    if not stamp.is_file():
        return None  # a source checkout: git keeps its pairs together
    for name, digest in json.loads(stamp.read_text("utf-8")).items():
        module = _PACKAGE / name
        try:
            if _pair_digest(module) == digest:
                continue
            problem = f"{module} and {module.stem}.metal come from different MTPLX builds."
        except FileNotFoundError as exc:
            problem = f"{exc.filename} is missing."
        return f"{problem} Reinstall MTPLX."
    return None
