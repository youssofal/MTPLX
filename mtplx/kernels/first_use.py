"""Reuse a cut's install-time proof on the GPU, software and weights that passed it."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import re
import tempfile
import time
from contextlib import contextmanager
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache, wraps
from importlib.metadata import version
from pathlib import Path
from statistics import median
from threading import RLock

from mtplx import __version__
from mtplx.backends import signature
from mtplx.backends.geometry import Geometry

log = logging.getLogger(__name__)


#: A new kernel serves where it is this much faster than the one it would replace.
_RACE_MARGIN = 0.05
#: Pairs that disagree are run again at once, so often in all.
_RACE_TRIES = 3
#: "Not faster" holds a week. Timing never refuses a kernel for good.
_NOT_FASTER_HOLDS_S = 7 * 24 * 60 * 60
_WHY_OLDER = {"loss": "slower on this Mac", "tie": "not faster on this Mac",
              "inconclusive": "not settled on a busy Mac, raced again when it is quiet",
              "win": "found faster since, from the next start on"}
#: Their sizes end with the name of one form of the kernel. A form that serves is enough for its place.
_RACED_IN_FORMS = ("recurrent_rows", "dense_recurrent_rows")
#: A race that cannot wait for an idle minute costs a start or an answer time: once a day is enough.
_NOT_IDLE_HOLDS_S = 24 * 60 * 60
_RACE_ROUNDS, _BUFFER_NS, _MIN_BUFFER_NS, _MAX_REPEATS = 9, 1_500_000, 1_000_000, 4096
_KERNEL_SWITCHES = tuple(f"MTPLX_{kind}_" for kind in ("QWEN4", "QSA", "MOE", "GDN", "HC", "FUSED", "NAX", "GQA"))


def _apart(stock, candidate):
    """What each run of the new kernel cost more than the run of the old one beside it, as a share of the old one's
    usual price, sorted. The two runs of a pair meet the same load, so a busy Mac moves them together."""
    usual = median(stock)
    return sorted((new - old) / usual for old, new in zip(stock, candidate, strict=True))


def _stray(pairs):
    """How many pairs at either end may say otherwise while the middle one still holds, 19 times in 20 (the sign
    test): 1 of 9, 4 of 18, 7 of 27."""
    stray = said_otherwise = 0
    while (said_otherwise := said_otherwise + math.comb(pairs, stray)) * 40 <= 2**pairs:
        stray += 1
    return max(0, stray - 1)


def _race_decision(stock, candidate):
    """The middle pair decides. ``win``: the new kernel is 5% faster or more. ``loss``: 5% slower or more. ``tie``: in
    between. ``inconclusive``: too many pairs say otherwise."""
    if len(stock) < 6 and any(max(arm) > 1.15 * min(arm) for arm in (stock, candidate)):
        return "inconclusive"  # so few pairs agree by chance on a busy Mac
    apart = _apart(stock, candidate)
    stray = _stray(len(apart))
    low, high = apart[stray], apart[-1 - stray]
    if median(apart) <= -_RACE_MARGIN and high < 0:
        return "win"
    if low > -_RACE_MARGIN:
        return "loss" if median(apart) >= _RACE_MARGIN else "tie"
    return "inconclusive"


@lru_cache(maxsize=1)
def _quiet_races():
    """Races run on a quiet M5 Max under each GPU generation's kernels (``scripts/record_kernel_races.py``): what the new
    kernel cost more, by kernel, size and generation."""
    return json.loads((Path(__file__).resolve().parents[1] / "data/quiet_races.json").read_text())["apart"]


def raced_size(shape):
    """A race's size as the table names it. Inkling's shapes begin with the fingerprint of one pack on one Mac."""
    return re.sub(r'"[0-9a-f]{64}",?', "", json.dumps(shape, separators=(",", ":")))


def apart_when_quiet(name, shape):
    """What the new kernel cost more on a quiet Mac at this size, in the measured GPU generation nearest to this Mac's.
    None: never measured."""
    import mlx.core as mx

    raced = _quiet_races().get(name, {}).get(raced_size(shape))
    own = re.search(r"g(\d+)", os.getenv("MLX_METAL_GPU_ARCH") or mx.device_info(mx.gpu).get("architecture") or "")
    return raced[min(raced, key=lambda g: abs(int(g) - int(own[1])))] if raced and own else None


@dataclass(frozen=True)
class GpuRace:
    stock: tuple[int, ...]
    candidate: tuple[int, ...]
    repeats: int
    stock_encode: tuple[int, ...] = ()
    candidate_encode: tuple[int, ...] = ()
    launches: tuple[int, int] | None = None

    def priced_arms(self):
        if not self.stock_encode:
            return self.stock, self.candidate
        return (tuple(gpu + cpu for gpu, cpu in zip(self.stock, self.stock_encode)),
                tuple(gpu + cpu for gpu, cpu in zip(self.candidate, self.candidate_encode)))

    def __iter__(self):
        return iter((min(self.stock), min(self.candidate)))

    def __add__(self, more):
        """The same race, run longer."""
        return replace(self, **{arm: getattr(self, arm) + getattr(more, arm)
                                for arm in ("stock", "candidate", "stock_encode", "candidate_encode")})

    @property
    def apart(self):
        """What the new kernel costs more than the old one, as a share of its price: the middle pair."""
        return median(_apart(*self.priced_arms()))

    def receipt(self):
        fields = {"rounds": len(self.stock), "dispatch_repeats": self.repeats, "price_metric": "gpu",
                  "stock_gpu_max_ns": max(self.stock), "candidate_gpu_max_ns": max(self.candidate)}
        if self.launches is not None:
            fields["stock_launches"], fields["candidate_launches"] = self.launches
        if self.stock_encode:
            stock, candidate = self.priced_arms()
            fields.update(price_metric="encode_plus_gpu", stock_encode_gpu_ns=min(stock),
                          candidate_encode_gpu_ns=min(candidate), stock_encode_gpu_max_ns=max(stock),
                          candidate_encode_gpu_max_ns=max(candidate))
        return fields


def moe_geometry(config):
    """The ordinary recurrent Qwen MoE trunk. Dense and hyper-connection trunks have their own lanes."""
    if signature.family(config) != signature.QWEN3_5_MOE:
        return None
    try:
        geometry = Geometry.from_config(config)
        if geometry.experts is None or geometry.streams != 1:
            raise ValueError("the routed trunk requires experts and one residual stream")
        return geometry
    except (KeyError, TypeError, ValueError) as exc:
        from . import launch_cuts
        reason = f"unreadable routed-expert geometry: {exc}"
        log.warning("%s", reason)
        for name in ("recurrent_projections", "draft_expert_block", "compact_draft_weights",
                     "compact_draft_vocabulary", "sampled_draft_chain", "packed_verify_attention"):
            launch_cuts.declined(name, reason)
        return None


def _as_read_back(plan, reason):
    """The pair as a later load reads it from JSON: the same lists, string keys, key order and plain strings, so a
    cut's consumer sees one plan whether its proof ran now or came from the cache."""
    # Keys become strings first, then sort as the saved file sorts them.
    return json.loads(json.dumps(json.loads(json.dumps([plan, reason])), sort_keys=True))


def places(races):
    """Counts of raced places: all, those the older kernel serves with the reason, and those that change at the next start."""
    sizes = {}
    for race in list(races):
        size = race["shape"][:-1] if race["cut"] in _RACED_IN_FORMS else race["shape"]
        sizes.setdefault((race["cut"], json.dumps(size)), []).append(race)
    older = [min(forms, key=lambda r: r.get("apart", 0)) for forms in sizes.values() if not any(r["serves"] for r in forms)]
    return {"raced": len(sizes), "older_kernel": len(older), "because": dict(Counter(_WHY_OLDER[r["decision"]] for r in older)),
            "new_from_next_start": sum(r.get("from_next_start", False) for r in older)}


def saved_places():
    """The same counts for each pack this version of MTPLX has started on this Mac, from the proofs of its last start."""
    root, last = Path(os.getenv("MTPLX_KERNEL_PROOF_DIR") or Path.home() / ".mtplx/cache/kernel-proofs"), {}
    for marker in sorted(root.glob("*/identity.json"), key=lambda m: m.stat().st_mtime):
        try:
            saved = json.loads(marker.read_bytes())
            if saved["identity"]["mtplx"] == __version__ and not saved["identity"]["architecture_override"]:
                last[Path(saved["pack_path"] or "?").name] = marker.parent
        except (OSError, KeyError, TypeError, ValueError):
            continue
    counts = {}
    for pack, folder in sorted(last.items()):
        try:
            races = [race for f in folder.glob("*-*.json") if (race := json.loads(f.read_bytes()).get("race")) and "serves" in race]
        except (OSError, ValueError):
            continue
        if races:
            counts[pack] = places(races)
    return counts


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _source_digest(*roots: Path) -> str:
    """Hash executable package sources, native kernels and the Metal headers they include."""
    digest = hashlib.sha256()
    extensions = {".py", ".metal", ".h", ".hpp", ".cpp", ".mm", ".so", ".metallib", ".dylib"}
    for root in roots:
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix in extensions)
        for source in files:
            digest.update(str(source.relative_to(root.parent)).encode() + b"\0")
            digest.update(hashlib.sha256(source.read_bytes()).digest())
    return digest.hexdigest()


class Mismatch(str):
    """A completed comparison refuted the cut. Other refusals last one model load."""


class Incomplete(str):
    """A comparison could not finish, including inside a multi-stage proof."""


def _pack_file(path: Path, root: Path):
    name = str(path.relative_to(root))
    if path.is_symlink():
        blob = path.resolve(strict=True)
        if blob.parent.name == "blobs" and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", blob.name):
            return (name, blob.name)
    stat = path.stat()
    return (name, stat.st_size, stat.st_mtime_ns)


def _write_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as tmp:
        try:
            json.dump(value, tmp, sort_keys=True)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def _prune(root, active):
    """Expire self-identifying directories and checksummed records from older builds."""
    cutoff = time.time() - 30 * 86400
    for folder in root.iterdir():
        if folder == active or folder.is_symlink():
            continue
        try:
            if re.fullmatch(r"[0-9a-f]{64}\.json", folder.name):
                if not folder.is_file() or folder.stat().st_mtime >= cutoff:
                    continue
                saved = json.loads(folder.read_bytes())
                if set(saved) not in ({"result", "checksum"}, {"result", "race", "checksum"}):
                    continue
                inputs = [folder.stem, saved["result"]]
                if "race" in saved:
                    inputs.append(saved["race"])
                if _digest(inputs) == saved["checksum"]:
                    folder.unlink(missing_ok=True)
                continue
            if not re.fullmatch(r"[0-9a-f]{64}", folder.name) or not folder.is_dir():
                continue
            marker = folder / "identity.json"
            if marker.is_symlink() or marker.stat().st_mtime >= cutoff:
                continue
            if _digest(json.loads(marker.read_bytes())["identity"]) != folder.name:
                continue
            files = list(folder.iterdir())
            if any(f.is_symlink() or not f.is_file() or
                   (f != marker and not re.fullmatch(r"[A-Za-z0-9_.-]+-[0-9a-f]{64}\.json", f.name))
                   for f in files):
                continue
            for f in files:
                f.unlink(missing_ok=True)
            folder.rmdir()
        except (OSError, KeyError, ValueError, TypeError):
            continue  # another boot may already have collected the directory


class ProofCache:
    """One cache per loaded model. Disk records identify the checked code, operands and GPU."""

    def __init__(self, identity, directory, *, pack_path=None, identity_error=None):
        self.identity = identity
        self.directory = Path(directory) / _digest(identity) if directory is not None else None
        self.pack_path = str(pack_path) if pack_path is not None else None
        self.identity_error = identity_error
        self._memo = {}
        self._races = {}
        self._open = {}  # races to run again while nobody waits
        self._published = set()
        self._lock = RLock()
        self._prepared = False
        self.hits = 0
        self.checks = 0
        #: Set when a check made again at this start said something else than the saved one.
        self.forgotten = False

    @classmethod
    def for_pack(cls, path: Path):
        """Local files survive a remount and content-addressed shards survive a cache move."""
        try:
            import mlx.core as mx
            from mtplx.artifacts import expected_mtp_file
            from mtplx.engine.verdict_table import detect_os_build
            from mtplx.nax_detect import gpu_family_fallback_forced

            info = mx.device_info(mx.gpu)
            weights = set(path.rglob("*.safetensors"))
            sidecar = expected_mtp_file(path)  # rglob does not descend through a linked sidecar directory
            if sidecar.is_file():
                weights.add(sidecar)
            if not weights or not info.get("architecture") or not info.get("device_name"):
                raise ValueError("missing GPU identity or weight shards")
            metadata = [path / name for name in ("config.json", "model.safetensors.index.json", "mtplx_runtime.json")]
            files = [_pack_file(p, path) for p in [*sorted(weights), *(p for p in metadata if p.is_file())]]
            package = Path(__file__).resolve().parents[1]
            roots = [package, Path(mx.__file__).resolve().parent / "include/mlx/backend/metal/kernels"]
            if (package.parent / "pyproject.toml").is_file():
                roots.extend(package.parent / name for name in
                             ("native/engine", "native/bindings", "native/kernels", "native_extensions"))
            if native := os.getenv("MTPLX_NATIVE_ENGINE_MODULE"):
                roots.append(Path(native))
            identity = {
                "schema": 4, "build": _source_digest(*roots), "mtplx": __version__,
                "mlx": mx.__version__, "mlx_lm": version("mlx-lm"), "os": platform.release(), "macos": detect_os_build(),
                "device": info["device_name"], "architecture": info["architecture"],
                "architecture_override": os.getenv("MLX_METAL_GPU_ARCH"),
                "rehearsal": gpu_family_fallback_forced(), "older_gpu_kernels": os.getenv("MTPLX_OLDER_GPU_KERNELS"), "files": files,
                # A switch can change what a kernel does under the same name: its results are kept apart.
                "switches": {k: v for k, v in sorted(os.environ.items()) if k.startswith(_KERNEL_SWITCHES)},
            }
            root = os.getenv("MTPLX_KERNEL_PROOF_DIR") or Path.home() / ".mtplx/cache/kernel-proofs"
            return cls(identity, root, pack_path=path)
        except Exception as exc:  # identity metadata is optional; every shape still gets its live proof
            reason = f"{type(exc).__name__}: {exc}"
            log.warning("Using in-memory kernel proofs for %s: %s", path, reason)
            return cls(None, None, pack_path=path, identity_error=reason)

    def _prepare(self):
        if self._prepared or self.directory is None:
            return
        self._prepared = True
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            _write_json(self.directory / "identity.json", {"identity": self.identity, "pack_path": self.pack_path})
            _prune(self.directory.parent, self.directory)
        except OSError as exc:
            self.identity_error = str(exc)
            log.warning("Using in-memory kernel proofs for %s: %s", self.pack_path, exc)
            self.directory = None

    def race_report(self, name):
        """Per-shape GPU minima and their decision, including results reused from disk."""
        return list(self._races.get(name, {}).values())

    def verdict(self, name, shape, prove, *, race=None):
        """Publish each shape's model-bound decision once per boot, including a refusal."""
        from . import launch_cuts

        with self._lock:
            result = self._decide(name, shape, prove, race)
            key = (name, _digest(shape), race is not None)
            if key not in self._published:
                launch_cuts.model_verdict(name, result[1])
                self._published.add(key)
            return result

    def timing_for(self, name, shape):
        return self._races.get(name, {}).get(_digest([name, shape, True]))

    def decide(self, name, shape, prove, *, race=None, idle=True):
        """Return (plan, reason). prove() returns that pair, race(plan) times the proven kernel beside the one it replaces
        (:class:`GpuRace`, or two GPU times in ns).

        Which of the two is faster is settled by pairs of runs (:func:`_race_decision`). Pairs that disagree, on a busy
        Mac, are run again at once. If they still do, the kernel serves where it was the faster one on a quiet Mac of
        this generation (:func:`apart_when_quiet`), elsewhere the older one, until the idle server has raced them again
        on this Mac (:meth:`race_again`). ``idle=False``: the race holds a chat's memory or changes what serves, so it
        runs again where it is asked for.

        A saved result comes back exactly as it was served when proved. A first probe that fails without a result is
        made again on the next install.
        """
        with self._lock:
            return self._decide(name, shape, prove, race, idle)

    def _decide(self, name, shape, prove, race, idle=True):
        key = _digest([name, shape, bool(race)])
        if key in self._memo:
            return self._memo[key]
        path = self._path(name, key)
        found = self._read(name, key, path)
        if found is not None:
            result, timing = found
            due = race is not None and timing is not None and time.time() >= timing.get("again_after", math.inf)
            if idle or not due:
                if timing is not None:
                    self._races.setdefault(name, {})[key] = {**timing, "from_cache": True}
                if due:
                    self._open[key] = name, shape, prove, race
                self.hits += 1
                self._memo[key] = tuple(result)
                return self._memo[key]

        self.checks += 1
        timing = None
        try:
            plan, reason = prove()
            if (plan is None) == (reason is None):
                raise ValueError("a proof must return either a plan or a decline reason")
            persist = plan is not None or isinstance(reason, Mismatch)
            if plan is not None and race is not None:
                timing = self._race(name, shape, plan, race)
                self._races.setdefault(name, {})[key] = {**timing, "from_cache": False}
                if not timing["serves"]:
                    plan, reason = None, timing["why"]
                if timing["decision"] == "inconclusive":
                    if idle:
                        self._open[key] = name, shape, prove, race
                    else:
                        timing["again_after"] += _NOT_IDLE_HOLDS_S
        except Exception as exc:  # GPU or compiler failure is a verdict for this load only
            plan, reason = None, f"{name} first-use check raised {type(exc).__name__}: {exc}"
            persist = False
        if persist:
            try:
                plan, reason = _as_read_back(plan, reason)
            except (TypeError, ValueError) as exc:
                log.warning("Serving %s's proof for this load only: its result is not JSON: %s", name, exc)
                persist = False
        self._memo[key] = (plan, reason)
        if persist:
            self._write(name, shape, key, path, [plan, reason], timing)
        return self._memo[key]

    def unless_slower(self, name, shape, race):
        """True until this Mac has timed a kernel as the slower one. For kernels that keep the library's bits and won on every
        GPU we could time: they serve from the first start on, the idle server times them beside what they replace
        (:meth:`race_again`), and only a clear loss takes one out, from the next start on and for a week at a time."""
        with self._lock:
            key = _digest([name, shape, "unless slower"])
            timing = (self._read(name, key, self._path(name, key)) or (None, None))[1]
            if timing is None or time.time() >= timing.get("again_after", math.inf):
                self._open[key] = name, shape, lambda: (True, None), race, True
            if timing is None:
                return True
            self._races.setdefault(name, {})[key] = {**timing, "from_cache": True}
            self.hits += 1
            return timing["serves"]

    def _race(self, name, shape, plan, race, unless_slower=False):
        """Time a kernel whose bits are right beside the one it would replace, and say which of the two serves."""
        started, samples, decision, failed = time.perf_counter(), None, "inconclusive", None
        for _ in range(_RACE_TRIES):
            try:
                more = race(plan)
                if not isinstance(more, GpuRace):
                    if any(type(t) is not int or t <= 0 for t in more):
                        raise ValueError("missing Metal command-buffer timestamps")
                    more = GpuRace(*((t,) for t in more), 1)
                samples = more if samples is None else samples + more
                decision = _race_decision(*samples.priced_arms())
            except Exception as exc:  # the bits are right: a timer that fails is not the kernel's fault
                failed = f"{type(exc).__name__}: {exc}"
                break
            if decision != "inconclusive":
                break
        timing = {"cut": name, "shape": shape, "decision": decision, "confirmed": decision != "inconclusive", "serves": decision == "win" or unless_slower and decision != "loss",
                  "measured_s": time.perf_counter() - started}
        if samples is not None:
            timing |= {"stock_gpu_ns": min(samples.stock), "candidate_gpu_ns": min(samples.candidate),
                       "apart": round(samples.apart, 4), **samples.receipt()}
        if failed:
            timing["race_error"] = failed
        if decision == "inconclusive" and not unless_slower and (quiet := apart_when_quiet(name, shape)) is not None:
            timing |= {"apart_when_quiet": quiet, "serves": quiet <= -_RACE_MARGIN}
        if not timing["serves"]:
            cost = f"{samples.apart:+.0%} against the older kernel" if samples is not None else failed
            timing["why"] = f"{decision}: {cost}; {_WHY_OLDER[decision]}"
        if decision != "win":  # also where the table let it serve: it was measured on another Mac
            timing["again_after"] = time.time() + (_NOT_FASTER_HOLDS_S if timing["confirmed"] else 0)
        return timing

    def race_again(self, stop=lambda: False):
        """Run once more, while nobody waits, the races a busy Mac left open and those whose week is over. Returns how
        many stay open. What they say is saved for the next start: this one keeps the kernels its steps were recorded with."""
        for key, (name, shape, prove, race, *unless_slower) in list(self._open.items()):
            if stop():
                break
            with self._lock:
                before = self._races.setdefault(name, {}).get(key, {"serves": True})  # never timed: it serves
                try:
                    plan, reason = prove()
                    if plan is None:
                        raise ValueError(reason)
                    timing = self._race(name, shape, plan, race, *unless_slower)
                    result = list(_as_read_back(*((plan, None) if timing["serves"] else (None, timing["why"]))))
                except Exception as exc:  # noqa: BLE001 - an idle minute changes nothing it cannot finish
                    log.warning("%s was not raced again: %s", name, exc)
                    del self._open[key]
                    continue
                if timing["confirmed"] or timing["serves"]:
                    del self._open[key]
                self._races[name][key] = {**timing, "from_cache": False, "serves": before["serves"],
                                          "from_next_start": timing["serves"] != before["serves"]}
                self._write(name, shape, key, self._path(name, key), result, timing)
        return len(self._open)

    @property
    def unsettled(self):
        """Races that wait for an idle minute."""
        return len(self._open)

    def places(self):
        """How many places a raced kernel has on this model, in how many the older one serves, and why."""
        return places([record for records in list(self._races.values()) for record in list(records.values())])

    def _path(self, name, key):
        self._prepare()
        return self.directory / f"{name}-{key}.json" if self.directory and re.fullmatch(r"[A-Za-z0-9_.-]+", name) else None

    def _read(self, name, key, path):
        """The saved [plan, reason] and timing under ``key``, or None where there is none to trust."""
        if path is None:
            return None
        try:
            saved = json.loads(path.read_bytes())
            result, timing = saved["result"], saved["race"]
            if (saved["checksum"] != _digest([self.identity, key, result, timing]) or len(result) != 2 or
                    (timing is not None and not isinstance(timing, dict))):
                raise ValueError("proof checksum or result layout differs")
            return result, timing
        except FileNotFoundError:
            return None
        except (OSError, KeyError, TypeError, ValueError) as exc:
            log.warning("Checking %s again after reading %s: %s", name, path, exc)
            return None

    def _write(self, name, shape, key, path, result, timing):
        if path is None:
            return
        try:
            _write_json(path, {"cut": name, "shape": shape, "result": result, "race": timing,
                               "checksum": _digest([self.identity, key, result, timing])})
        except OSError as exc:
            log.warning("Could not save %s proof at %s: %s", name, path, exc)

    def recall(self, name, shape):
        """What ``keep`` saved for this pack on this Mac, or None."""
        with self._lock:
            key = _digest([name, shape, "kept"])
            found = self._read(name, key, self._path(name, key))
            self.hits += found is not None
            return found[0][0] if found is not None else None

    def keep(self, name, shape, verdicts):
        """Save the verdicts of a check that went through, refusals included, for later starts."""
        with self._lock:
            key = _digest([name, shape, "kept"])
            self.checks += 1
            self._write(name, shape, key, self._path(name, key), [json.loads(json.dumps(verdicts)), None], None)


#: The proofs of the pack that is being loaded, so a check deep in a load can ask whether this Mac has made it before.
_LOADING = ContextVar("mtplx_loading_proofs", default=None)


@contextmanager
def loading(proofs):
    """The load checks made inside are read back from ``proofs`` where an earlier start has made them. None: all are made."""
    token = _LOADING.set(proofs)
    try:
        yield
    finally:
        _LOADING.reset(token)


def of_this_load():
    """The proofs ``loading`` was given, or None outside a load."""
    return _LOADING.get()


def remembered(name, case):
    """For a load check that returns None, or what is wrong. ``case(*args)`` tells one call from another, weights apart.

    The same build on the same chip, macOS and pack gives the same bits at every start, so the check runs at the first
    start and later ones read its answer. Outside a load it always runs, and so does one that could not finish.
    """
    def wrap(check):
        @wraps(check)
        def run(*args, **kwargs):
            proofs = _LOADING.get()
            if proofs is None:
                return check(*args, **kwargs)

            def prove():
                why = check(*args, **kwargs)
                return (True, None) if why is None else (None, Mismatch(why))

            return proofs.decide(name, case(*args, **kwargs), prove)[1]
        return run
    return wrap


def in_a_round(arm):
    """``arm`` the way a recorded round runs it, for a race."""
    import mlx.core as mx
    from mtplx.attention_context import attention_phase
    from mtplx.compile_state import compiled_step_body

    traced = mx.compile(arm)

    def call(*inputs):
        with attention_phase("decode_verify"), compiled_step_body():
            return traced(*inputs)
    return call


def gpu_minima(stock, candidate, inputs, *, pinned=(), include_encode=False, fresh_inputs=None):
    """Time warmed, interleaved batches on the process engine. A mutable history needs fresh private inputs for every replay.

    Closed-over weights are declared as explicit replay inputs, so timing them cannot
    pin another copy of a model for the lifetime of the process. Each arm reuses one
    set of output/scratch buffers, with a barrier between invocations.
    Unequal launch counts always include encoder time. Callers may also request it for equal counts.
    """
    import mlx.core as mx
    from mtplx.engine.runtime import engine

    executor = engine()
    operands = list(inputs) + list(pinned)
    mx.eval(*operands)

    def fresh():
        private = fresh_inputs(inputs)
        result = list(private) + list(pinned)
        mx.eval(*result)
        return result

    def timed(program):
        receipt, why = executor.time_form(program, fresh() if fresh_inputs else operands, dispatch="concurrent", barriers="recorded", split=0)
        if why or receipt["command_buffers"] != 1 or receipt["gpu_ns"] <= 0:
            raise RuntimeError(why or "missing single-buffer GPU time")
        return int(receipt["gpu_ns"]), int(receipt["encode_ns"])

    programs = []
    for name, arm in (("stock", stock), ("candidate", candidate)):
        mx.eval(arm(*(fresh()[:len(inputs)] if fresh_inputs else inputs)))
        program, _ = executor.record_function(lambda *xs: arm(*xs[:len(inputs)]),
                                              fresh() if fresh_inputs else operands, name=name)
        illegal_writes = any(fresh_inputs is None or index >= len(inputs) for index in program.clobbered_inputs)
        if illegal_writes or not program.ir.steps or any(b.role == "seed" for b in program.ir.buffers):
            raise ValueError(f"{name} timing requires an independently repeatable graph")
        programs.append(program)

    launches = (len(programs[0].ir.steps), len(programs[1].ir.steps))
    include_encode = include_encode or launches[0] != launches[1]
    # Repeating a mutable graph would advance its KV offset inside the same buffer.
    repeats = 1 if fresh_inputs else min(_MAX_REPEATS, max(2, math.ceil(_BUFFER_NS / min(timed(p)[0] for p in programs))))
    while True:
        batches = programs
        if repeats > 1:
            batches = []
            for program in programs:
                steps = program.ir.steps
                between = [replace(steps[0], barrier_before=True), *steps[1:]]
                batches.append(executor.seal(replace(program.ir, steps=steps + between * (repeats - 1))))
        samples = [[], []]
        encodes = [[], []]
        order = (0, 1, 1, 0)
        for trial in range(2 * _RACE_ROUNDS):
            index = order[trial % len(order)]
            elapsed, encode = timed(batches[index])
            if elapsed < _MIN_BUFFER_NS:
                break
            samples[index].append(max(1, round(elapsed / repeats)))
            if include_encode:
                encodes[index].append(max(0, round(encode / repeats)))
        else:
            return GpuRace(tuple(samples[0]), tuple(samples[1]), repeats, tuple(encodes[0]), tuple(encodes[1]), launches)
        if fresh_inputs or repeats == _MAX_REPEATS:
            raise RuntimeError("GPU timing batch was shorter than one millisecond")
        repeats = min(_MAX_REPEATS, math.ceil(_BUFFER_NS * repeats / elapsed))
