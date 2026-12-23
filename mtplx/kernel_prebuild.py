"""Build the Metal kernels of a start side by side.

A Mac that starts a version for the first time builds several hundred kernels, and MLX builds
them one after another, each when it is first used. macOS keeps what a program built and asks
only whether the text is the same. So the texts are shipped (``data/kernels-*.xz``, written by
``scripts/record_kernel_texts.py``), and ``before_load`` hands them to macOS on all cores at once.
A start that finds the first few known leaves it there, after some hundredths of a second.

Nothing built here is ever run: MLX brings its own text for every kernel and finds it done. A
text that no longer fits costs its build and changes nothing.
"""

from __future__ import annotations

import ctypes
import json
import logging
import lzma
import os
import platform
import threading
import time
from ctypes import CFUNCTYPE, POINTER, byref, c_bool, c_char_p, c_long, c_ulong, c_void_p
from itertools import islice
from pathlib import Path
from typing import Callable, Iterable, Sequence

LOGGER = logging.getLogger(__name__)
OFF_ENV = "MTPLX_KERNEL_PREBUILD"
_MATH_MODES = {"safe": 0, "relaxed": 1, "fast": 2}  # MTLMathMode
#: The file starts with the kernels that are new in this version. If macOS finds this many at once, it has all of them.
PROBES = 8
KNOWN_S = 0.02  # a kernel macOS knows takes 0.3 ms, one it has to build 40 ms and more
_done = False


def _macos() -> int:
    return int(platform.mac_ver()[0].split(".")[0] or 0)


class _Metal:
    """The few calls of Metal this needs, through the Objective-C runtime."""

    def __init__(self) -> None:
        self._objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        for name, gives, takes in (
            ("sel_registerName", c_void_p, [c_char_p]),
            ("objc_getClass", c_void_p, [c_char_p]),
            ("objc_autoreleasePoolPush", c_void_p, []),
            ("objc_autoreleasePoolPop", None, [c_void_p]),
        ):
            function = getattr(self._objc, name)
            function.restype, function.argtypes = gives, takes
        self._address = ctypes.cast(self._objc.objc_msgSend, c_void_p).value
        metal.MTLCreateSystemDefaultDevice.restype = c_void_p
        self.device = metal.MTLCreateSystemDefaultDevice()
        if not self.device:
            raise RuntimeError("no Metal device")
        # As MLX asks for it: Metal 3.2, 4.0 or 4.1.
        self._language = {15: 0x30002, 26: 0x40000}.get(_macos(), 0x40001)

    def _send(self, to: int, message: bytes, *args: object, takes: Sequence = (), gives: object = c_void_p) -> object:
        # A CFUNCTYPE call lets go of the interpreter until it returns.
        call = CFUNCTYPE(gives, c_void_p, c_void_p, *takes)(self._address)
        return call(to, self._objc.sel_registerName(message), *args)

    def side_by_side(self, on: bool) -> None:
        self._send(self.device, b"setShouldMaximizeConcurrentCompilation:", on, takes=(c_bool,), gives=None)

    def build(self, text: bytes, math_mode: str) -> bool:
        """What MLX does with a kernel's text, up to the point where it could run."""

        send, pool = self._send, self._objc.objc_autoreleasePoolPush()
        try:
            source = send(self._objc.objc_getClass(b"NSString"), b"stringWithCString:encoding:", text, 1, takes=(c_char_p, c_ulong))
            if not source:
                return False
            options = send(send(self._objc.objc_getClass(b"MTLCompileOptions"), b"new"), b"autorelease")
            send(options, b"setMathMode:", _MATH_MODES[math_mode], takes=(c_long,), gives=None)
            send(options, b"setLanguageVersion:", self._language, takes=(c_ulong,), gives=None)
            error = c_void_p()
            library = send(
                self.device, b"newLibraryWithSource:options:error:", source, options, byref(error),
                takes=(c_void_p, c_void_p, POINTER(c_void_p)),
            )
            if not library:
                return False
            names = send(send(library, b"autorelease"), b"functionNames")
            for i in range(send(names, b"count", gives=c_ulong)):
                function = send(library, b"newFunctionWithName:", send(names, b"objectAtIndex:", i, takes=(c_ulong,)), takes=(c_void_p,))
                pipeline = function and send(
                    self.device, b"newComputePipelineStateWithFunction:error:", send(function, b"autorelease"), byref(error),
                    takes=(c_void_p, POINTER(c_void_p)),
                )
                if not pipeline:
                    return False
                send(pipeline, b"autorelease")
            return True
        finally:
            self._objc.objc_autoreleasePoolPop(pool)


def _mlx_preamble() -> bytes:
    """What MLX puts in front of every kernel's text. It is a constant in its library."""

    import mlx.core as mx

    library = (Path(mx.__file__).parent / "lib" / "libmlx.dylib").read_bytes()
    at = library.index(b"mlx/backend/metal/kernels/utils.h")
    return library[library.rindex(b"\0", 0, at) + 1 : library.index(b"\0", at)]


def build(kernels: Iterable[Sequence[str]], threads: int | None = None, say: Callable[[str], None] = lambda line: None) -> dict:
    """Hand ``kernels`` (math mode, text) to macOS on ``threads`` threads and wait for all of them,
    unless it knows the first ``PROBES`` already. ``say`` gets a line when there is something to wait for."""

    began, metal, front, kernels = time.perf_counter(), _Metal(), _mlx_preamble(), iter(kernels)
    built, lock = [0, 0], threading.Lock()

    def one(mode: str, text: str) -> float:
        started = time.perf_counter()
        done = metal.build(front + text.encode(), mode)
        with lock:
            built[not done] += 1
        return time.perf_counter() - started

    def report(known: bool) -> dict:
        return {"known": known, "built": built[0], "refused": built[1], "seconds": round(time.perf_counter() - began, 2)}

    # Ends at the first unknown one, and the others of the first few are built last: a start that is
    # stopped halfway begins again. The very first also opens macOS's store, which takes its time.
    if all(one(*kernel) < KNOWN_S or i == 0 for i, kernel in enumerate(islice(kernels, PROBES))):
        return report(True)
    waiting = list(kernels)

    def work() -> None:
        while True:
            with lock:
                if not waiting:
                    return
                kernel = waiting.pop()
            one(*kernel)

    metal.side_by_side(True)
    try:
        pool = [threading.Thread(target=work, daemon=True) for _ in range(threads or min(8, os.cpu_count() or 4))]
        for thread in pool:
            thread.start()
        pool[0].join(1.0)
        if slow := bool(waiting):
            say(f"Building {len(waiting)} Metal kernels for this Mac, once per version")
        for thread in pool:
            thread.join()
    finally:
        metal.side_by_side(False)
    made = report(False)
    if slow:
        say(f"Metal kernels built in {made['seconds']} s")
    return made


def texts_file(model_path: Path) -> Path | None:
    """The kernels a pack of this family and number format needs on this kind of Mac."""

    from mtplx.nax_detect import nax_available

    if not (model_path / "config.json").is_file():
        return None
    config = json.loads((model_path / "config.json").read_text())
    dtype = (config.get("text_config") or {}).get("dtype") or config.get("dtype") or "bfloat16"
    units = "tensor-units" if nax_available() else "plain"
    return Path(__file__).parent / "data" / f"kernels-{config.get('model_type')}-{dtype}-{units}.xz"


def before_load(model_path: Path | str | None, say: Callable[[str], None] = lambda line: None) -> None:
    """Called once a process, before the engine starts to watch what MLX builds. Never raises."""

    global _done
    from mtplx.engine import runtime as engine

    # The engine keeps every kernel it sees built, so after it has loaded this would only cost memory.
    if _done or engine._REASON is not None or _macos() < 15 or os.environ.get(OFF_ENV, "").strip() == "0":
        return
    try:
        path = texts_file(Path(model_path or "").expanduser())
        if path is not None and path.exists():
            _done = True
            with lzma.open(path, "rt", encoding="utf-8") as lines:
                LOGGER.info("Kernels before the load: %s", build(map(json.loads, lines), say=say))
    except Exception as exc:  # the load builds them itself then, as it always did
        LOGGER.warning("Kernels are built one by one on this start: %s", exc)
