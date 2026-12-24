"""Build the Metal kernels of a start side by side, beside the load.

The first start of a version on a Mac builds some 700 kernel texts and 1,000 programs, and MLX
builds them one after another, each when it is first used: that was 114 of the first 131 seconds
of the Qwen4-35B on an M5 Max. macOS keeps what a program built and asks only whether the text is
the same. So the texts are shipped (``data/kernels/*.xz``, written by
``scripts/record_kernel_texts.py``), and ``begin`` hands them to macOS on every core while Python
imports, the weights load and the first of them are already in use.

Nothing built here is ever run: MLX brings its own text for every kernel and finds it done. A text
that no longer fits costs its build and changes nothing.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import lzma
import os
import platform
import re
import subprocess
import threading
import time
from ctypes import CFUNCTYPE, POINTER, byref, c_bool, c_char_p, c_long, c_ulong, c_void_p
from importlib.metadata import version
from itertools import chain
from pathlib import Path
from typing import Callable, Iterator, Sequence

LOGGER = logging.getLogger(__name__)
OFF_ENV = "MTPLX_KERNEL_PREBUILD"
#: A Mac that has built a file once is asked for this many of its texts only.
PROBES = 4
KNOWN_S = 0.004  # a text macOS knows takes 0.3 ms, one it has to build 10 ms and more
#: macOS builds all of a program's kernels in one compiler process. On a busy M5 Max 8 to 18 at a
#: time took 14 to 28 s for the 35B's in ten runs, whichever it was; 6 took 45 s and 4 took 53 s.
THREADS = 8
#: What some functions of MLX's library leave open, each a yes or a no, and the number it goes by there. The
#: answers end the program's name: ``..._has_batch_n_use_out_source_n_do_axpby_n_align_M_t_align_N_t_align_K_n``.
OPEN = {"has_batch": 10, "use_out_source": 100, "do_axpby": 110, "align_M": 200, "align_N": 201, "align_K": 202}
_ANSWER = f"_({'|'.join(OPEN)})_([tn])"
_begun = False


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
            ("object_getClass", c_void_p, [c_void_p]),
            ("class_getMethodImplementation", c_void_p, [c_void_p, c_void_p]),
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
        # The native engine will keep every program it sees made, and these are not for it: the
        # method as it is before the engine puts its own in front.
        self._program = self._objc.class_getMethodImplementation(
            self._objc.object_getClass(self.device), self._objc.sel_registerName(b"newComputePipelineStateWithFunction:error:"))

    def _send(self, to: int, message: bytes, *args: object, takes: Sequence = (), gives: object = c_void_p,
              method: int | None = None) -> object:
        # A CFUNCTYPE call lets go of the interpreter until it returns.
        call = CFUNCTYPE(gives, c_void_p, c_void_p, *takes)(method or self._address)
        return call(to, self._objc.sel_registerName(message), *args)

    def _string(self, text: bytes) -> int:
        return self._send(self._objc.objc_getClass(b"NSString"), b"stringWithUTF8String:", text, takes=(c_char_p,))

    def side_by_side(self, on: bool) -> None:
        self._send(self.device, b"setShouldMaximizeConcurrentCompilation:", on, takes=(c_bool,), gives=None)

    def library(self, path: Path) -> int:
        """A library that ships built. It is kept: the caller asks for its programs one by one."""

        send, pool, error = self._send, self._objc.objc_autoreleasePoolPush(), c_void_p()
        try:
            url = send(self._objc.objc_getClass(b"NSURL"), b"fileURLWithPath:", self._string(str(path).encode()), takes=(c_void_p,))
            return send(self.device, b"newLibraryWithURL:error:", url, byref(error), takes=(c_void_p, POINTER(c_void_p)))
        finally:
            self._objc.objc_autoreleasePoolPop(pool)

    def _answered(self, library: int, name: str) -> int:
        """The function ``name`` of MLX's library, made as MLX makes it: from the plain one and the answers."""

        send, error, plain = self._send, c_void_p(), re.sub(f"({_ANSWER})+$", "", name)
        answers = send(send(self._objc.objc_getClass(b"MTLFunctionConstantValues"), b"new"), b"autorelease")
        for question, answer in re.findall(_ANSWER, name[len(plain):]):
            send(answers, b"setConstantValue:type:atIndex:", byref(c_bool(answer == "t")), 53, OPEN[question],  # 53: a bool
                 takes=(c_void_p, c_ulong, c_ulong), gives=None)
        wanted = send(self._objc.objc_getClass(b"MTLFunctionDescriptor"), b"functionDescriptor")
        for message, value in ((b"setName:", self._string(plain.encode())), (b"setSpecializedName:", self._string(name.encode())),
                               (b"setConstantValues:", answers)):
            send(wanted, message, value, takes=(c_void_p,), gives=None)
        return send(library, b"newFunctionWithDescriptor:error:", wanted, byref(error), takes=(c_void_p, POINTER(c_void_p)))

    def build(self, text: bytes | None, math_mode: int, names: Sequence[str], library: int | None = None) -> bool:
        """What MLX does with a kernel's text, up to the point where its programs could run."""

        send, pool, error, done = self._send, self._objc.objc_autoreleasePoolPush(), c_void_p(), True
        try:
            if text is not None:
                options = send(send(self._objc.objc_getClass(b"MTLCompileOptions"), b"new"), b"autorelease")
                send(options, b"setMathMode:", math_mode, takes=(c_long,), gives=None)
                send(options, b"setLanguageVersion:", self._language, takes=(c_ulong,), gives=None)
                library = send(
                    self.device, b"newLibraryWithSource:options:error:", self._string(text), options, byref(error),
                    takes=(c_void_p, c_void_p, POINTER(c_void_p)),
                )
                if not library:
                    return False
                send(library, b"autorelease")
            for name in names:
                if text is None and re.search(f"{_ANSWER}$", name):
                    function = self._answered(library, name)
                else:
                    function = send(library, b"newFunctionWithName:", self._string(name.encode()), takes=(c_void_p,))
                    if text is None and function and send(send(function, b"functionConstantsDictionary"), b"count", gives=c_ulong):
                        # Metal ends the process when a function that still has an open question becomes a program.
                        send(function, b"release", gives=None)
                        function = None
                program = function and send(
                    self.device, b"newComputePipelineStateWithFunction:error:", send(function, b"autorelease"), byref(error),
                    takes=(c_void_p, POINTER(c_void_p)), method=self._program,
                )
                if program:
                    send(program, b"autorelease")
                done = done and bool(program)
            return done
        finally:
            self._objc.objc_autoreleasePoolPop(pool)


def build(metal: _Metal, kernels: Iterator[Sequence], threads: int = THREADS, seen: bool = False) -> dict:
    """Hand ``kernels`` (math mode, programs, text) to macOS on ``threads`` threads and wait for all
    of them. ``seen``: this Mac has built them before, so the first few answer for the rest."""

    began, lock, count = time.perf_counter(), threading.Lock(), [0, 0]
    shipped = None

    def one(kernel: Sequence) -> float:
        started = time.perf_counter()
        math_mode, names, text = kernel
        done = metal.build(None if text is None else text.encode(), math_mode, names, shipped)
        with lock:
            count[not done] += 1
        return time.perf_counter() - started

    def report(known: bool) -> dict:
        return {"known": known, "built": count[0], "refused": count[1], "seconds": round(time.perf_counter() - began, 2)}

    if seen:
        # Only a text can say whether macOS knows it. The very first also opens its store, which takes its time.
        first = []
        while sum(text is not None for _, _, text in first) < PROBES and (kernel := next(kernels, None)):
            first.append(kernel)
        if all([one(kernel) < KNOWN_S or i == 0 for i, kernel in enumerate(k for k in first if k[2] is not None)]):
            return report(True)
        kernels = chain(first, kernels)

    broken: list[Exception] = []

    def work() -> None:
        try:
            while True:
                with lock:
                    kernel = next(kernels, None)
                if kernel is None:
                    return
                one(kernel)
        except Exception as exc:  # a damaged file
            broken.append(exc)

    import mlx.core as mx

    shipped = metal.library(Path(mx.__file__).parent / "lib" / "mlx.metallib")
    metal.side_by_side(True)
    try:
        pool = [threading.Thread(target=work, daemon=True, name=f"kernel-{i}") for i in range(min(threads, os.cpu_count() or 4))]
        for thread in pool:
            thread.start()
        for thread in pool:
            thread.join()
    finally:
        metal.side_by_side(False)
    if broken:
        raise broken[0]
    return report(False)


def texts_file(model_path: Path | str | None) -> Path | None:
    """The kernels this pack needs on this kind of Mac: one file for a family, number format, way of
    storing weights, and tensor units or none."""

    from mtplx.nax_detect import nax_available

    folder = Path(model_path or "").expanduser()
    if not (folder / "config.json").is_file():
        return None
    config = json.loads((folder / "config.json").read_text())
    text = config.get("text_config") or {}
    dtype = next(filter(None, (part.get(key) for part in (text, config) for key in ("dtype", "torch_dtype"))), None)
    if dtype is None:
        dtype = "float16" if config.get("mtplx_precision_variant") == "fp16" else "bfloat16"
    # Every way its matrices are stored, whichever matrix it is; a family that does not say names its recipe.
    how = ("bits", "group_size", "mode", "hadamard_block", "sign_mode")
    tables = [part for part in config.values() if isinstance(part, dict)]
    ways = {json.dumps([row.get(key) for key in how]) for table in tables for row in (table, *table.values())
            if isinstance(row, dict) and "bits" in row}
    recipe = folder / "mtplx-pack.json"
    if not ways and recipe.is_file():
        ways.add(str(json.loads(recipe.read_text()).get("recipe")))
    stored = hashlib.sha256("".join(sorted(ways)).encode()).hexdigest()[:8]
    units = "tensor-units" if nax_available() else "plain"
    return Path(__file__).parent / "data" / "kernels" / f"{config.get('model_type')}-{dtype}-{stored}-{units}.xz"


def read(path: Path) -> Iterator[Sequence]:
    """The kernels of a file, unless they were written for another MLX, whose texts differ."""

    with lzma.open(path, "rt", encoding="utf-8") as lines:
        if json.loads(next(lines))["mlx"] == version("mlx"):
            yield from map(json.loads, lines)


def _built_before(path: Path) -> Path:
    """The note that this Mac has built all of this file: macOS forgets its kernels with an update."""

    system = subprocess.run(["sysctl", "-n", "kern.osversion"], capture_output=True, text=True).stdout.strip()
    digest = hashlib.sha256(path.read_bytes() + system.encode()).hexdigest()[:24]
    return Path.home() / ".mtplx" / "cache" / "kernels-built" / f"{path.stem}-{digest}"


def model_of(argv: Sequence[str]) -> str | None:
    """The model a command line names, before anything has parsed it."""

    for i, word in enumerate(argv):
        if word == "--model" and i + 1 < len(argv):
            return argv[i + 1]
        if word.startswith("--model="):
            return word.split("=", 1)[1]
    return None


def begin(model_path: Path | str | None, say: Callable[[str], None] = lambda line: None,
          threads: int = THREADS) -> threading.Thread | None:
    """Start building, once a process and before the engine starts to watch what is made. Returns at
    once and never raises: a kernel that is not ready in time is built where it is needed, as ever."""

    global _begun
    if _begun or not model_path or _macos() < 15 or os.environ.get(OFF_ENV, "").strip() == "0":
        return None
    try:
        path = texts_file(model_path)
        if path is None:
            return None
        if not path.exists():
            # Packs of one family differ in their expert kernels and share most others.
            family, dtype, _, units = path.name.split("-", 3)
            path = min(path.parent.glob(f"{family}-{dtype}-*-{units}"), default=None)
        if path is None:
            return None
        _begun = True
        metal, note = _Metal(), _built_before(path)
    except Exception as exc:
        LOGGER.warning("Kernels are built one by one on this start: %s", exc)
        return None

    def run() -> None:
        try:
            seen = note.exists()
            if not seen:
                say("Building this version's Metal kernels beside the load, once per Mac")
            made = build(metal, read(path), threads, seen)
            if not made["known"]:
                say(f"Metal kernels built in {made['seconds']:.0f} s")
                note.parent.mkdir(parents=True, exist_ok=True)
                note.touch()
            LOGGER.info("Kernels beside the load: %s", made)
        except Exception as exc:  # the load builds them itself then, as it always did
            LOGGER.warning("Kernels are built one by one on this start: %s", exc)

    thread = threading.Thread(target=run, daemon=True, name="kernel-texts")
    thread.start()
    return thread
