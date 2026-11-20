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
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from threading import RLock

from mtplx import __version__
from mtplx.backends import signature
from mtplx.backends.geometry import Geometry

log = logging.getLogger(__name__)


# Tight margins need millisecond buffers and interleaved samples. A losing
# install must reproduce on a separate load before it can retire a shape.
_WIN_PERCENT, _LOSS_PERCENT = 5, 2
_RACE_ROUNDS, _BUFFER_NS, _MIN_BUFFER_NS, _MAX_REPEATS = 9, 1_500_000, 1_000_000, 1024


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
                          candidate_encode_gpu_ns=min(candidate))
        return fields

    def stable(self, margin):
        return all((max(arm) - min(arm)) * 100 <= margin * min(arm)
                   for arm in self.priced_arms())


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

    @classmethod
    def for_pack(cls, path: Path):
        """Local files survive a remount and content-addressed shards survive a cache move."""
        try:
            import mlx.core as mx
            from mtplx.artifacts import expected_mtp_file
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
                roots.extend(package.parent / name for name in ("native/engine", "native/bindings", "native_extensions"))
            if native := os.getenv("MTPLX_NATIVE_ENGINE_MODULE"):
                roots.append(Path(native))
            identity = {
                "schema": 3, "build": _source_digest(*roots), "mtplx": __version__,
                "mlx": mx.__version__, "mlx_lm": version("mlx-lm"), "os": platform.release(),
                "device": info["device_name"], "architecture": info["architecture"],
                "architecture_override": os.getenv("MLX_METAL_GPU_ARCH"),
                "rehearsal": gpu_family_fallback_forced(), "files": files,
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

        Deterministic declines are reusable too. An unavailable cache runs the proof in place.
        A probe or timer that fails leaves the stock path serving and is retried on the next install.
        """
        with self._lock:
            return self._decide(name, shape, prove, race)

    def _decide(self, name, shape, prove, race):
        key = _digest([name, shape, bool(race)])
        if key in self._memo:
            return self._memo[key]
        self._prepare()
        path = self.directory / f"{name}-{key}.json" if self.directory and re.fullmatch(r"[A-Za-z0-9_.-]+", name) else None
        prior_loss = False
        if path is not None:
            try:
                saved = json.loads(path.read_bytes())
                result, timing = saved["result"], saved["race"]
                if saved["checksum"] != _digest([self.identity, key, result, timing]) or len(result) != 2:
                    raise ValueError("proof checksum or result layout differs")
                prior_loss = bool(timing and timing["decision"] == "loss" and not timing["confirmed"])
                if not prior_loss:
                    if timing is not None:
                        self._races.setdefault(name, {})[key] = {**timing, "from_cache": True}
                    self.hits += 1
                    self._memo[key] = tuple(result)
                    return self._memo[key]
            except FileNotFoundError:
                pass
            except (OSError, KeyError, TypeError, ValueError) as exc:
                log.warning("Checking %s again after reading %s: %s", name, path, exc)

        self.checks += 1
        timing = None
        try:
            plan, reason = prove()
            if (plan is None) == (reason is None):
                raise ValueError("a proof must return either a plan or a decline reason")
            persist = plan is not None or isinstance(reason, Mismatch)
            if plan is not None and race is not None:
                samples = race(plan)
                stock, candidate = samples
                if any(type(t) is not int or t <= 0 for t in (stock, candidate)):
                    raise ValueError("missing Metal command-buffer timestamps")
                stock_price, candidate_price = stock, candidate
                if isinstance(samples, GpuRace):
                    stock_price, candidate_price = map(min, samples.priced_arms())
                if candidate_price * 100 <= stock_price * (100 - _WIN_PERCENT):
                    decision, margin = "win", _WIN_PERCENT
                elif candidate_price * 100 >= stock_price * (100 + _LOSS_PERCENT):
                    decision, margin = "loss", _LOSS_PERCENT
                else:
                    decision, margin = "inconclusive", _WIN_PERCENT
                details = {}
                if isinstance(samples, GpuRace):
                    details = samples.receipt()
                    if not samples.stable(margin):
                        decision = "inconclusive"
                timing = {"shape": shape, "stock_gpu_ns": stock, "candidate_gpu_ns": candidate,
                          "decision": decision, "confirmed": decision == "win" or (decision == "loss" and prior_loss),
                          **details}
                self._races.setdefault(name, {})[key] = {**timing, "from_cache": False}
                if decision != "win":
                    metric = "encode plus GPU" if details.get("price_metric") == "encode_plus_gpu" else "GPU"
                    plan, reason = None, f"{metric} minimum {candidate_price} ns vs stock {stock_price} ns ({decision})"
                persist = decision != "inconclusive"
        except Exception as exc:  # GPU or compiler failure is a verdict for this load only
            plan, reason = None, f"{name} first-use check raised {type(exc).__name__}: {exc}"
            persist = False

        self._memo[key] = (plan, reason)
        if prior_loss and not persist and path is not None:
            try:
                path.unlink(missing_ok=True)  # a later loss needs a fresh confirming boot
            except OSError as exc:
                log.warning("Could not clear the earlier loss at %s: %s", path, exc)
        if persist and path is not None:
            result = [plan, reason]
            try:
                _write_json(path, {"cut": name, "shape": shape, "result": result, "race": timing,
                                   "checksum": _digest([self.identity, key, result, timing])})
            except OSError as exc:
                log.warning("Could not save %s proof at %s: %s", name, path, exc)
        return self._memo[key]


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
    if fresh_inputs:
        # A second invocation of the same IR would advance the same logical offset again.
        # Full verify arms are already long enough to price as one command buffer.
        batches, repeats = programs, 1
    else:
        fastest = min(timed(program)[0] for program in programs)
        repeats = min(_MAX_REPEATS, max(2, math.ceil(_BUFFER_NS / fastest)))
        while True:
            batches = []
            for program in programs:
                steps = program.ir.steps
                between = [replace(steps[0], barrier_before=True), *steps[1:]]
                batches.append(executor.seal(replace(program.ir, steps=steps + between * (repeats - 1))))
            fastest = min(timed(batch)[0] for batch in batches)
            if fastest >= _BUFFER_NS or repeats == _MAX_REPEATS:
                break
            repeats = min(_MAX_REPEATS, max(repeats + 1, math.ceil(_BUFFER_NS * repeats / fastest)))
    samples = [[], []]
    encodes = [[], []]
    for n in range(_RACE_ROUNDS):
        for index in ((0, 1) if n % 2 == 0 else (1, 0)):
            elapsed, encode = timed(batches[index])
            if elapsed < _MIN_BUFFER_NS:
                raise RuntimeError("GPU timing batch was shorter than one millisecond")
            samples[index].append(max(1, round(elapsed / repeats)))
            if include_encode:
                encodes[index].append(max(0, round(encode / repeats)))
    return GpuRace(tuple(samples[0]), tuple(samples[1]), repeats, tuple(encodes[0]), tuple(encodes[1]), launches)
