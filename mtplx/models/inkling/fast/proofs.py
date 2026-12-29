"""The shared round's first-use proofs, kept on disk: one book per loaded pack, Mac and build.

A shared verify shape (``shared.key_of``) and a shared drafter's stream count (``shared_draft``) serve only after
their first use was proved bit for bit against every stream's own step on this Mac. A proof costs a fresh process
0.3 to 0.8 s a shape (16 streams' first rounds paid 44 of them, about 18 s, at heavy thermal pressure:
``k1-speed5-s16``). The book keeps each passed proof, so a later launch with the same identity reads it instead of
proving again.

What a book is bound to (its identity; a book of another identity is another file):

* everything the pack's kernel proof cache binds (``kernels.first_use.ProofCache.for_pack``: this package's sources
  and native modules and the MLX Metal headers they build against; the mtplx, MLX and mlx-lm versions; the Darwin
  release; the GPU's name and architecture with any override; the M1-to-M4 rehearsal switch; every weight file of the
  pack), and Inkling's recipe digest on top (``head.pack_proofs``);
* the macOS build (``ProductBuildVersion``: the Metal compiler ships with it);
* the compiled engine's bytes when it loads from outside this package (the package's own modules are in the build
  digest above);
* every ``MTPLX_INKLING_*``, ``MTPLX_NATIVE_ENGINE*``, ``MTPLX_FORCE_*``, ``MTPLX_NAX_*`` and ``MLX_*`` switch as
  the book opened. A verdict holds for the switches it was proved under: after a switch changes, the verdicts read
  or proved before do not answer (each set of switches proves for itself), and only proofs under the opening
  switches are written.

Fail closed: a book that cannot be read, does not parse, was cut short, names another identity, holds an entry
that is no shape, or whose checksum (SHA-256 over its identity and verdicts) does not match is set aside: every
shape is proved again, and the next passed proof writes a fresh book over it. Only passed proofs are kept; a
refusal (a disagreement, or a launch the GPU refused) lasts this process and is tried again by the next. At most
``MAX_VERDICTS`` verdicts a book and ``MAX_BOOKS`` books (the least recently opened go first).
``MTPLX_INKLING_PROOF_BOOK=0`` turns the book off (every process proves every shape, as before);
``MTPLX_INKLING_PROOF_DIR`` moves it (default ``~/.mtplx/cache/inkling-shared-proofs``). ``report`` (in
``/health`` as ``inkling_fast.shared_proofs`` and in ``mtplx doctor --explain``) says how many verdicts were read
and how many proofs ran this launch.

The checksum finds a book cut short or edited by hand; it is no seal against someone who can write this folder,
who can as well change the installed code.
"""

from __future__ import annotations

import hashlib
import json
import os
import plistlib
import re
import tempfile
import time
from pathlib import Path
from threading import RLock

from .routes import count

FORMAT = 1
MAX_VERDICTS = 4096
MAX_BOOKS = 16
KINDS = ("step", "draft")
BOOK_ENV, DIR_ENV = "MTPLX_INKLING_PROOF_BOOK", "MTPLX_INKLING_PROOF_DIR"
SWITCH_PREFIXES = ("MTPLX_INKLING_", "MTPLX_NATIVE_ENGINE", "MTPLX_FORCE_", "MTPLX_NAX_", "MLX_")
_BOOK_NAME = re.compile(r"[0-9a-f]{64}\.json")
_LAYOUT = {"format", "identity", "step", "draft", "checksum", "written"}


def enabled():
    """Whether passed proofs are read from and written to disk (``MTPLX_INKLING_PROOF_BOOK``, default on)."""
    return os.environ.get(BOOK_ENV, "on").strip().lower() not in ("0", "off", "false", "no")


def root():
    raw = os.environ.get(DIR_ENV, "").strip()
    return Path(raw).expanduser() if raw else Path.home() / ".mtplx" / "cache" / "inkling-shared-proofs"


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _digest(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def switches():
    """The switches a verdict holds under (module docstring), as the environment has them now."""
    return {k: v for k, v in sorted(os.environ.items())
            if k.startswith(SWITCH_PREFIXES) and k not in (BOOK_ENV, DIR_ENV)}


def macos_build():
    """``"<version> (<build>)"`` of the running macOS, or None."""
    try:
        with open("/System/Library/CoreServices/SystemVersion.plist", "rb") as f:
            info = plistlib.load(f)
    except (OSError, ValueError, plistlib.InvalidFileException):
        return None
    version, build = info.get("ProductVersion"), info.get("ProductBuildVersion")
    return f"{version} ({build})" if version and build else None


def engine_identity():
    """``"package"`` when the compiled engine ships inside this package (its bytes are in the pack cache's build
    digest), the SHA-256 of its file when it loads from elsewhere, ``"none"`` when no engine serves, None when its
    file cannot be read."""
    from mtplx.engine import runtime as engine_runtime

    if not engine_runtime.available():
        return "none"
    package = Path(__file__).resolve().parents[3]
    try:
        path = Path(engine_runtime.native_module().__file__).resolve()
        if package in path.parents:
            return "package"
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except (AttributeError, OSError, TypeError):
        return None


def identity_of(rt):
    """``(identity, None)`` for a loaded Inkling runtime, or ``(None, why)`` when no identity can be told (then the
    book lives in memory only)."""
    cache = getattr(rt, "kernel_proofs", None)
    base = getattr(cache, "identity", None)
    if base is None:
        return None, "no_pack_identity"
    resolver = getattr(getattr(rt, "model", None), "proof_pack", None)
    try:
        import mlx.core as mx

        recipe = resolver(str(mx.default_device()))[1] if resolver is not None else None
    except Exception:  # noqa: BLE001 - no recipe: no identity
        recipe = None
    if recipe is None:
        return None, "no_recipe"
    macos = macos_build()
    if macos is None:
        return None, "no_macos_build"
    engine = engine_identity()
    if engine is None:
        return None, "engine_unreadable"
    ident = {"format": FORMAT, "pack_cache": base, "recipe": recipe, "macos": macos, "engine": engine,
             "switches": switches()}
    plan = getattr(getattr(rt, "model", None), "_mtplx_decensor_plan", None) or getattr(
        rt, "decensor_plan", None
    )
    digest = getattr(plan, "digest", "") if plan is not None and getattr(plan, "active", False) else ""
    if digest:
        ident["decensor"] = str(digest)
    return ident, None


def _step_key(entry):
    """A shape key from its stored form: ``[rows, single]`` or ``[rows, single, [streams a launch, ...]]``."""
    if not isinstance(entry, list) or len(entry) not in (2, 3):
        raise ValueError(f"not a shape: {entry!r}")
    rows, single = entry[0], entry[1]
    if type(rows) is not int or not 1 <= rows <= 4096 or type(single) is not bool:
        raise ValueError(f"not a shape: {entry!r}")
    if len(entry) == 2:
        return (rows, single)
    groups = entry[2]
    if (not isinstance(groups, list) or not groups or
            any(type(n) is not int or not 1 <= n <= 1024 for n in groups)):
        raise ValueError(f"not a shape: {entry!r}")
    return (rows, single, tuple(groups))


def _draft_key(entry):
    if type(entry) is not int or not 2 <= entry <= 1024:
        raise ValueError(f"not a stream count: {entry!r}")
    return entry


_KEY_OF = {"step": _step_key, "draft": _draft_key}


def _stored(kind, key):
    if kind == "draft":
        return int(key)
    return [int(key[0]), bool(key[1]), *([[int(n) for n in key[2]]] if len(key) > 2 else [])]


def _checksum(identity, step, draft):
    return _digest([FORMAT, identity, step, draft])


def _parse(raw, identity):
    """``({"step": set, "draft": set}, None)`` from a book's bytes, or ``(None, why)`` (fail closed)."""
    try:
        saved = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return None, "not_json"
    if not isinstance(saved, dict) or saved.get("format") != FORMAT:
        return None, "format"
    if set(saved) != _LAYOUT:
        return None, "layout"
    if _canonical(saved["identity"]) != _canonical(identity):
        return None, "identity"
    if not isinstance(saved["step"], list) or not isinstance(saved["draft"], list):
        return None, "entries"
    if saved["checksum"] != _checksum(saved["identity"], saved["step"], saved["draft"]):
        return None, "checksum"
    if len(saved["step"]) + len(saved["draft"]) > MAX_VERDICTS:
        return None, "size"
    try:
        return {kind: {_KEY_OF[kind](e) for e in saved[kind]} for kind in KINDS}, None
    except ValueError:
        return None, "entries"


def _write_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", prefix=".book-", suffix=".tmp") as tmp:
        try:
            json.dump(value, tmp, sort_keys=True)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def _prune(folder, keep):
    """Keep the ``MAX_BOOKS`` most recently opened books of ``folder`` (only files named and laid out as books)."""
    books = []
    for path in folder.iterdir():
        if path == keep or path.is_symlink() or not _BOOK_NAME.fullmatch(path.name) or not path.is_file():
            continue
        try:
            saved = json.loads(path.read_bytes())
            if not isinstance(saved, dict) or saved.get("format") != FORMAT or "identity" not in saved:
                continue
            books.append((path.stat().st_mtime, path))
        except (OSError, ValueError, UnicodeDecodeError):
            continue
    books.sort()
    for _mtime, path in books[:max(0, len(books) - (MAX_BOOKS - 1))]:
        path.unlink(missing_ok=True)


class ProofBook:
    """The passed proofs of one loaded pack (module docstring). ``identity`` None: memory only (``why``)."""

    def __init__(self, identity=None, folder=None, *, why=None):
        self._lock = RLock()
        self.identity = json.loads(_canonical(identity)) if identity is not None else None
        self.path = (Path(folder) / f"{_digest(self.identity)}.json"
                     if self.identity is not None and folder is not None else None)
        self.state = "memory" if self.path is None else "new"
        self.why = why
        self._opening = _digest(switches())
        # (switches digest, kind) -> passed keys / refused keys
        self._passed, self._refused = {}, {}
        self.read = dict.fromkeys(KINDS, 0)
        self.proved = dict.fromkeys(KINDS, 0)
        self.refused = dict.fromkeys(KINDS, 0)
        self.reused = dict.fromkeys(KINDS, 0)
        self._from_disk = {kind: set() for kind in KINDS}
        self._reused_keys = {kind: set() for kind in KINDS}
        self.written = 0
        self.write_failures = 0
        self.switches_changed = False
        if self.path is not None:
            self._open()

    def _sets(self, switch_digest, kind):
        return (self._passed.setdefault((switch_digest, kind), set()),
                self._refused.setdefault((switch_digest, kind), set()))

    def _open(self):
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return
        except OSError:
            self._set_aside("unreadable")
            return
        entries, why = _parse(raw, self.identity)
        if why is not None:
            self._set_aside(why)
            return
        for kind in KINDS:
            passed, _refused = self._sets(self._opening, kind)
            passed |= entries[kind]
            self._from_disk[kind] = set(entries[kind])
            self.read[kind] = len(entries[kind])
        self.state = "read"
        count("proofs.book.read", sum(self.read.values()))
        try:
            os.utime(self.path)          # the least recently opened books are pruned first
        except OSError:
            pass

    def _set_aside(self, why):
        self.state, self.why = "set_aside", why
        count(f"proofs.book.set_aside.{why}")
        print(f"[mtplx] inkling: the shared round's proof book {self.path} was set aside ({why}); every shape is "
              "proved again and the next passed proof writes a fresh book", flush=True)

    def _current(self):
        digest = _digest(switches())
        if digest != self._opening and not self.switches_changed:
            self.switches_changed = True
            count("proofs.book.switches_changed")
        return digest

    def verdict(self, kind, key):
        """True (proved, on disk or this process), False (refused this process) or None (prove it)."""
        with self._lock:
            digest = self._current()
            passed, refused = self._sets(digest, kind)
            if key in refused:
                return False
            if key in passed:
                if digest == self._opening and key in self._from_disk[kind] and key not in self._reused_keys[kind]:
                    self._reused_keys[kind].add(key)
                    self.reused[kind] += 1
                    count(f"proofs.book.reused.{kind}")
                return True
            return None

    def record(self, kind, key, ok):
        """A proof's verdict. A pass is written to the book (under the opening switches); a refusal lasts this
        process."""
        with self._lock:
            digest = self._current()
            passed, refused = self._sets(digest, kind)
            if not ok:
                passed.discard(key)
                refused.add(key)
                self.refused[kind] += 1
                count(f"proofs.book.refused.{kind}")
                return
            if key in passed:
                return
            passed.add(key)
            self.proved[kind] += 1
            count(f"proofs.book.proved.{kind}")
            if self.path is not None and digest == self._opening:
                self._write()

    def _write(self):
        keep = {kind: set(self._sets(self._opening, kind)[0]) for kind in KINDS}
        try:
            entries, why = _parse(self.path.read_bytes(), self.identity)
        except OSError:
            entries, why = None, "absent"
        if why is None:                  # another process's passes on the same identity
            for kind in KINDS:
                keep[kind] |= entries[kind]
        if sum(len(v) for v in keep.values()) > MAX_VERDICTS:
            count("proofs.book.full")
            return
        step = sorted((_stored("step", k) for k in keep["step"]), key=_canonical)
        draft = sorted(_stored("draft", k) for k in keep["draft"])
        body = {"format": FORMAT, "identity": self.identity, "step": step, "draft": draft,
                "checksum": _checksum(self.identity, step, draft),
                "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fresh = not self.path.exists()
            _write_json(self.path, body)
            self.written += 1
            count("proofs.book.written")
            if self.state != "read":
                self.state = "written"
            if fresh:
                _prune(self.path.parent, self.path)
        except OSError as exc:
            self.write_failures += 1
            count("proofs.book.write_failed")
            if self.write_failures == 1:
                print(f"[mtplx] inkling: the shared round's proof book {self.path} could not be written ({exc}); "
                      "this process keeps its proofs in memory", flush=True)

    def report(self):
        with self._lock:
            return {"enabled": self.path is not None, "state": self.state, "why": self.why,
                    "path": str(self.path) if self.path is not None else None,
                    "read": dict(self.read), "reused_this_launch": dict(self.reused),
                    "proved_this_launch": dict(self.proved), "refused_this_launch": dict(self.refused),
                    "written": self.written, "write_failures": self.write_failures,
                    "switches_changed": self.switches_changed}


_MEMORY: list = []


def memory_book():
    """The process's book for callers without a runtime (tools, tests): memory only."""
    if not _MEMORY:
        _MEMORY.append(ProofBook(why="no_runtime"))
    return _MEMORY[0]


def open_for(rt):
    """A runtime's book, opened (and read) now."""
    if not enabled():
        return ProofBook(why="off")
    identity, why = identity_of(rt)
    if identity is None:
        return ProofBook(why=why)
    return ProofBook(identity, root())


def book_for(rt):
    """The runtime's book (opened at load; on first use where the load did not), or the process's memory book."""
    if rt is None:
        return memory_book()
    book = getattr(rt, "shared_proofs", None)
    if book is None:
        book = open_for(rt)
        try:
            rt.shared_proofs = book
        except AttributeError:
            pass
    return book


def report(rt=None):
    book = getattr(rt, "shared_proofs", None) if rt is not None else None
    return book.report() if book is not None else {"enabled": False, "state": "not_opened"}


__all__ = ["MAX_BOOKS", "MAX_VERDICTS", "ProofBook", "book_for", "enabled", "identity_of", "memory_book",
           "open_for", "report", "root", "switches"]
