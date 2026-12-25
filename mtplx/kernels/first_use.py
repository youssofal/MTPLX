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
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from importlib.metadata import version
from pathlib import Path
from threading import RLock

from mtplx import __version__
from mtplx.backends import signature
from mtplx.backends.geometry import Geometry

log = logging.getLogger(__name__)


# A busy GPU may vary both arms while still pricing every replay of one below the other.
_RACE_MARGIN_PERCENT = 5
_OVERLAP_RETRY_SECONDS = 24 * 60 * 60
_OVERLAP_VISITS = 3
_RACE_ROUNDS, _BUFFER_NS, _MIN_BUFFER_NS, _MAX_REPEATS = 9, 1_500_000, 1_000_000, 4096
_KERNEL_SWITCHES = tuple(f"MTPLX_{kind}_" for kind in ("QWEN4", "QSA", "MOE", "GDN", "HC", "FUSED", "NAX", "GQA"))


def _race_decision(stock, candidate):
    """A separated sub-margin price is a tie. Touching or crossing ranges need another visit."""
    stock_min, candidate_min = min(stock), min(candidate)
    if max(candidate) < stock_min:
        return "win" if candidate_min * 100 <= stock_min * (100 - _RACE_MARGIN_PERCENT) else "tie"
    if max(stock) < candidate_min:
        return "loss" if candidate_min * 100 >= stock_min * (100 + _RACE_MARGIN_PERCENT) else "tie"
    return "inconclusive"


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

    def decide(self, name, shape, prove, *, race=None):
        """Return (plan, reason). prove() returns that pair. Optional race(plan) returns two GPU minima in ns.

        Completed prices survive a reload. Overlapping samples are retried once a day, on at
        most _OVERLAP_VISITS visits in a row. A first probe or timer that fails without a
        measurement is retried on the next install. A saved result comes back exactly as
        it was served when proved.
        """
        with self._lock:
            return self._decide(name, shape, prove, race)

    def _decide(self, name, shape, prove, race):
        key = _digest([name, shape, bool(race)])
        if key in self._memo:
            return self._memo[key]
        path, expired_race = self._path(name, key), None
        found = self._read(name, key, path)
        if found is not None:
            result, timing = found
            retry_after = timing.get("retry_after") if timing else None
            if retry_after is None or time.time() < retry_after:
                if timing is not None:
                    self._races.setdefault(name, {})[key] = {**timing, "from_cache": True}
                self.hits += 1
                self._memo[key] = tuple(result)
                return self._memo[key]
            expired_race = timing

        self.checks += 1
        timing = None
        try:
            plan, reason = prove()
            if (plan is None) == (reason is None):
                raise ValueError("a proof must return either a plan or a decline reason")
            persist = plan is not None or isinstance(reason, Mismatch)
            if plan is not None and race is not None:
                started = time.perf_counter()
                samples = race(plan)
                elapsed = time.perf_counter() - started
                stock, candidate = samples
                if any(type(t) is not int or t <= 0 for t in (stock, candidate)):
                    raise ValueError("missing Metal command-buffer timestamps")
                arms = ((stock,), (candidate,))
                details = {}
                if isinstance(samples, GpuRace):
                    arms = samples.priced_arms()
                    details = samples.receipt()
                decision = _race_decision(*arms)
                timing = {"shape": shape, "stock_gpu_ns": stock, "candidate_gpu_ns": candidate,
                          "decision": decision, "confirmed": decision != "inconclusive", "measured_s": elapsed, **details}
                if decision == "inconclusive":
                    # Overlapping visits are counted in a row. A Mac that is always busy
                    # stops paying for the daily retry; the next install races afresh.
                    previous = expired_race if (expired_race or {}).get("decision") == "inconclusive" else None
                    timing["overlaps"] = int(previous.get("overlaps", 1)) + 1 if previous else 1
                    if timing["overlaps"] < _OVERLAP_VISITS:
                        timing["retry_after"] = time.time() + _OVERLAP_RETRY_SECONDS
                self._races.setdefault(name, {})[key] = {**timing, "from_cache": False}
                if decision != "win":
                    stock_price, candidate_price = map(min, arms)
                    metric = "encode plus GPU" if details.get("price_metric") == "encode_plus_gpu" else "GPU"
                    plan, reason = None, f"{metric} minimum {candidate_price} ns vs stock {stock_price} ns ({decision})"
                    if decision == "inconclusive" and "retry_after" not in timing:
                        reason += f"; ranges overlapped on {timing['overlaps']} visits in a row, not retried on this install"
        except Exception as exc:  # GPU or compiler failure is a verdict for this load only
            plan, reason = None, f"{name} first-use check raised {type(exc).__name__}: {exc}"
            persist = False

        if expired_race is not None and not persist:
            # A failed refresh must not charge the next launch for today's retry again.
            timing = {**expired_race, "retry_after": time.time() + _OVERLAP_RETRY_SECONDS, "retry_error": str(reason)}
            self._races.setdefault(name, {})[key] = {**timing, "from_cache": True}
            persist = True
        if persist:
            # Later loads read this result back as JSON. This load gets the same lists,
            # string keys, key order and plain strings, so a cut's consumer sees one
            # plan whether its proof ran now or came from the cache.
            try:
                # Keys become strings first, then sort as the saved file sorts them.
                plan, reason = json.loads(json.dumps(json.loads(json.dumps([plan, reason])), sort_keys=True))
            except (TypeError, ValueError) as exc:
                log.warning("Serving %s's proof for this load only: its result is not JSON: %s", name, exc)
                persist = False
        self._memo[key] = (plan, reason)
        if persist:
            self._write(name, shape, key, path, [plan, reason], timing)
        return self._memo[key]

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
