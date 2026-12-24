#!/usr/bin/env python3
"""Write down every Metal kernel a start and its chats build, for ``mtplx/kernel_prebuild.py``.

    fallback_gate.py --note-kernels NOTES.jsonl --model PACK ...     the gate, and every kernel its server met
    record_kernel_texts.py run NOTES.jsonl serve --model PACK ...    or any other command of the CLI
    record_kernel_texts.py pack PACK NOTES.jsonl ...                 write the file that ships for this pack

Record on a Mac with tensor units, and once more with ``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`` for M1 to M4. A file that
misses a kernel, or holds an old text of one, costs a first start that one build and nothing else.
"""

from __future__ import annotations

import ctypes
import json
import lzma
import os
import re
import sys
import tempfile
import threading
from ctypes import CFUNCTYPE, POINTER, c_char_p, c_long, c_ulong, c_void_p
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTES_ENV = "MTPLX_NOTE_KERNELS_IN"


def install(notes: str) -> list:
    """From here on every library this process has macOS build from text goes to ``notes``, and the name of every
    program made: one JSON line each. It sits in Metal's own methods, so nothing that MLX or we ask for gets past it.
    Metal calls what this returns as long as the process lives: keep it."""

    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    for name, takes in (("sel_registerName", [c_char_p]), ("objc_getClass", [c_char_p]), ("object_getClass", [c_void_p]),
                        ("class_getInstanceMethod", [c_void_p, c_void_p]), ("method_getImplementation", [c_void_p]),
                        ("method_getTypeEncoding", [c_void_p]), ("class_replaceMethod", [c_void_p, c_void_p, c_void_p, c_void_p])):
        function = getattr(objc, name)
        function.restype, function.argtypes = c_void_p, takes
    metal.MTLCreateSystemDefaultDevice.restype = c_void_p
    device = metal.MTLCreateSystemDefaultDevice()
    kind = objc.object_getClass(device)
    out, lock, address = open(notes, "a"), threading.Lock(), ctypes.cast(objc.objc_msgSend, c_void_p).value

    def ask(to, message, gives=c_void_p):
        return CFUNCTYPE(gives, c_void_p, c_void_p)(address)(to, objc.sel_registerName(message))

    def words(string) -> str:
        return ask(string, b"UTF8String", c_char_p).decode()

    def write(row: dict) -> None:
        with lock:
            out.write(json.dumps(row) + "\n")
            out.flush()

    def text(_device, _message, source, options, *_rest) -> None:
        write({"math": ask(options, b"mathMode", c_long), "text": words(source)})

    def program(_device, _message, function, *_rest) -> None:
        write({"program": words(ask(function, b"name"))})

    def described(_device, _message, descriptor, *_rest) -> None:
        program(None, None, ask(descriptor, b"computeFunction"))

    def constant(_values, _message, value, data_type, index) -> None:
        # Only the plain types MLX hands over have a known size: bool, float, int, uint, short, ushort.
        size = {53: 1, 3: 4, 29: 4, 33: 4, 37: 2, 41: 2}.get(data_type, 0)
        given.__dict__.setdefault("constants", []).append([data_type, index, ctypes.string_at(value, size).hex()])

    def special(_library, _message, descriptor, _error) -> None:
        # MLX sets the constants of one function, then asks for it, all on one thread.
        constants, given.constants = given.__dict__.get("constants", []), []
        if constants and all(value for _, _, value in constants):
            write({"program": words(ask(descriptor, b"specializedName")), "of": words(ask(descriptor, b"name")), "constants": constants})

    given, error, kept = threading.local(), POINTER(c_void_p), []
    empty = CFUNCTYPE(c_void_p, c_void_p, c_void_p, c_char_p)(address)(
        objc.objc_getClass(b"NSString"), objc.sel_registerName(b"stringWithUTF8String:"), b"kernel void nothing() {}")
    library = CFUNCTYPE(c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p)(address)(
        device, objc.sel_registerName(b"newLibraryWithSource:options:error:"), empty, None, None)
    values = objc.object_getClass(ask(objc.objc_getClass(b"MTLFunctionConstantValues"), b"new"))
    for owner, message, takes, note in (
        (kind, b"newLibraryWithSource:options:error:", [c_void_p, c_void_p, error], text),
        (kind, b"newComputePipelineStateWithFunction:error:", [c_void_p, error], program),
        (kind, b"newComputePipelineStateWithFunction:options:reflection:error:", [c_void_p, c_ulong, c_void_p, error], program),
        (kind, b"newComputePipelineStateWithDescriptor:options:reflection:error:", [c_void_p, c_ulong, c_void_p, error], described),
        (values, b"setConstantValue:type:atIndex:", [c_void_p, c_ulong, c_ulong], constant),
        (objc.object_getClass(library), b"newFunctionWithDescriptor:error:", [c_void_p, error], special),
    ):
        shape = CFUNCTYPE(c_void_p, c_void_p, c_void_p, *takes)
        method = objc.class_getInstanceMethod(owner, objc.sel_registerName(message))
        before = shape(objc.method_getImplementation(method))

        def noted(*call, before=before, note=note):
            if not threading.current_thread().name.startswith("kernel-"):  # the start's own building from the file
                note(*call)
            return before(*call)

        instead = shape(noted)
        kept.append(instead)
        objc.class_replaceMethod(owner, objc.sel_registerName(message), ctypes.cast(instead, c_void_p), objc.method_getTypeEncoding(method))
    return kept


def environment(notes: Path) -> dict[str, str]:
    """What makes every Python process of a command take notes: the server is a child of the CLI."""

    folder = Path(tempfile.mkdtemp(prefix="mtplx-notes-"))
    (folder / "sitecustomize.py").write_text(
        "import os, runpy, sys\n"
        "if 'mtplx.server.openai' in sys.orig_argv:\n"
        f"    kept = runpy.run_path({str(Path(__file__).resolve())!r})['install'](os.environ[{NOTES_ENV!r}])\n")
    return {"PYTHONPATH": str(folder), NOTES_ENV: str(notes.resolve())}


def pack(model: str, notes: list[str]) -> Path:
    """Every text once, in the order it was first needed, with the programs that were made from it."""

    sys.path.insert(0, str(ROOT))
    from importlib.metadata import version

    from mtplx.kernel_prebuild import read, texts_file

    texts, programs, special = {}, {}, {}  # the first two with the place in the notes where each first came
    for at, line in enumerate(line for name in notes for line in open(name)):
        row = json.loads(line)
        if "text" in row:
            texts.setdefault((row["math"], row["text"]), at)
        else:
            programs.setdefault(row["program"], at)
            if "of" in row:
                special[row["program"]] = [row["program"], row["of"], row["constants"]]
    lines, left = [], dict(programs)
    for (math_mode, text), at in texts.items():
        # A name is a word of the text it was made from: the function's own, or the one it is exported under.
        # Two texts may carry the same name, so a name found once is looked for in every text.
        found = sorted(set(re.findall(r"\w+", text)) & programs.keys(), key=programs.get)
        for name in found:
            left.pop(name, None)
        if found:
            lines.append((at, [math_mode, found, text]))
    # What is left comes from the library that ships with MLX, some of it made for given constants.
    lines += [(at, [0, [special.get(name, name)], None]) for name, at in left.items()]
    path = texts_file(model)
    had = {text for _, _, text in read(path)} if path.exists() else set()
    path.parent.mkdir(exist_ok=True)
    with lzma.open(path, "wt", preset=6, encoding="utf-8") as out:
        out.write(json.dumps({"mlx": version("mlx")}) + "\n")
        out.writelines(json.dumps(line) + "\n" for _, line in sorted(lines, key=lambda pair: pair[0]))
    new = sum(text is not None and text not in had for _, (_, _, text) in lines)
    print(f"{path}: {len(lines) - len(left)} texts, {new} of them new; {len(programs)} programs, {len(left)} of them from "
          f"MLX's own library; {path.stat().st_size / 1e3:.0f} kB")
    return path


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("run", "pack"):
        sys.exit(__doc__)
    if sys.argv[1] == "pack":
        pack(sys.argv[2], sys.argv[3:])
    else:
        os.execvpe(sys.executable, [sys.executable, "-m", "mtplx.cli", *sys.argv[3:]], {**os.environ, **environment(Path(sys.argv[2]))})
