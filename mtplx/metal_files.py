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
import re
from functools import lru_cache
from pathlib import Path

_MARK = re.compile(r"^// MARK: - (\S+)\n", re.M)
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
    """Open the ``.metal`` file beside ``module_file``, once it is known to be the one that module was built with."""
    module = Path(module_file)
    path = module.with_suffix(".metal")
    if not path.is_file():
        raise RuntimeError(f"{path} is missing, so {module.name} has no kernels. Reinstall MTPLX.")
    if (stamp := _read_stamp()) and stamp.get(module.relative_to(_PACKAGE).as_posix()) != _pair_digest(module):
        raise RuntimeError(f"{module} and {path.name} come from different MTPLX builds. Reinstall MTPLX.")
    return MetalFile(path)


def _pair_digest(module: Path) -> str:
    return hashlib.sha256(module.read_bytes() + b"\0" + module.with_suffix(".metal").read_bytes()).hexdigest()


def write_stamp(package: Path) -> None:
    """Record every module and ``.metal`` pair of a built ``package``. setup.py calls this for each wheel."""
    modules = [path.with_suffix(".py") for path in sorted(package.rglob("*.metal")) if path.with_suffix(".py").is_file()]
    stamp = {module.relative_to(package).as_posix(): _pair_digest(module) for module in modules}
    (package / _STAMP).write_text(json.dumps(stamp, indent=1) + "\n", "utf-8")


@lru_cache(maxsize=1)
def _read_stamp() -> dict[str, str]:
    """The stamp of an installed copy. A source checkout has none: git keeps its pairs together."""
    path = _PACKAGE / _STAMP
    return json.loads(path.read_text("utf-8")) if path.is_file() else {}
