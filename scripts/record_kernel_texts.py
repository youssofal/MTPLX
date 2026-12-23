#!/usr/bin/env python3
"""Write down the text of every Metal kernel a start builds, for ``mtplx/kernel_prebuild.py``.

    fallback_gate.py --note-kernels NOTES.jsonl --model PACK ...     the gate, and the text of every kernel it met
    record_kernel_texts.py run NOTES.jsonl serve --model PACK ...    or any other command of the CLI
    record_kernel_texts.py pack PACK NOTES.jsonl ...                 write the file that ships for this family

Record on a Mac with tensor units and once more with ``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`` for M1 to M4. A file
that misses a kernel, or holds an old text of one, costs a first start that one build and nothing else.
"""

from __future__ import annotations

import ctypes
import json
import lzma
import os
import re
import runpy
import sys
import tempfile
import threading
from pathlib import Path

TEXT = re.compile(r"\AGenerated source code for `[^`]+`:\n```\n(.*)\n```\n\Z", re.S)


def install(notes: str) -> None:
    """From here on every new kernel's text goes to ``notes``, one JSON line each."""

    import mlx.core as mx

    make, out, met, lock = mx.fast.metal_kernel, open(notes, "a", buffering=1), set(), threading.Lock()

    def noted(kernel, mode, args, kwargs):
        """The call, with what MLX prints about it caught on its way to standard output."""

        with lock, tempfile.TemporaryFile() as caught:
            sys.stdout.flush()
            screen = os.dup(1)
            os.dup2(caught.fileno(), 1)
            try:
                result = kernel(*args, **{**kwargs, "verbose": True})
                ctypes.CDLL(None).fflush(None)
            finally:
                os.dup2(screen, 1)
                os.close(screen)
            caught.seek(0)
            found = TEXT.match(caught.read().decode())
        if found:
            out.write(json.dumps([mode, found.group(1)]) + "\n")
        return result, bool(found)

    def metal_kernel(*args, **kwargs):
        kernel = make(*args, **kwargs)
        name = kwargs.get("name") or args[0]
        mode = (kwargs.get("compile_options") or {}).get("math_mode", "safe")

        def call(*a, **k):
            inputs = [(str(getattr(x, "dtype", type(x))), getattr(x, "ndim", 0), getattr(x, "size", 0) < 8) for x in k["inputs"]]
            key = (id(kernel), name, repr([(n, str(v)) for n, v in k.get("template") or ()]), repr(inputs), repr(k.get("output_dtypes")))
            if key in met or k.get("verbose"):
                return kernel(*a, **k)
            result, caught = noted(kernel, mode, a, k)
            if caught:
                met.add(key)
            return result

        return call

    mx.fast.metal_kernel = metal_kernel


def pack(model: str, notes: list[str]) -> Path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mtplx.kernel_prebuild import texts_file

    path = texts_file(Path(model).expanduser())
    before = set(lzma.open(path, "rt")) if path.exists() else set()
    lines = dict.fromkeys(line for name in notes for line in open(name))
    # What the last version did not have comes first: a start looks at the first few to see whether macOS has them all.
    lines = sorted(lines, key=lambda line: line in before)
    path.parent.mkdir(exist_ok=True)
    with lzma.open(path, "wt", preset=9 | lzma.PRESET_EXTREME) as out:
        out.writelines(lines)
    print(f"{path}: {len(lines)} kernels, {sum(line not in before for line in lines)} of them new, {path.stat().st_size / 1e3:.0f} kB")
    return path


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("run", "pack"):
        sys.exit(__doc__)
    if sys.argv[1] == "pack":
        pack(sys.argv[2], sys.argv[3:])
    else:
        del sys.path[0]  # this folder is not the CLI's
        install(sys.argv[2])
        sys.argv = ["mtplx", *sys.argv[3:]]
        runpy.run_module("mtplx.cli", run_name="__main__")
