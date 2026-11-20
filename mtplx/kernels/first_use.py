"""Reuse a cut's install-time proof on the GPU, software and weights that passed it."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import time
import tempfile
from importlib.metadata import version
from pathlib import Path
from threading import RLock

from mtplx import __version__
from mtplx.backends import signature
from mtplx.backends.geometry import Geometry

log = logging.getLogger(__name__)


def moe_geometry(config):
    """The ordinary recurrent Qwen MoE trunk. Dense and hyper-connection trunks have their own lanes."""
    if signature.family(config) != signature.QWEN3_5_MOE:
        return None
    try:
        return Geometry.from_config(config)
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
    """Remove only expired, self-identifying proof directories. Leave unrelated files alone."""
    cutoff = time.time() - 30 * 86400
    for folder in root.iterdir():
        if folder == active or folder.is_symlink() or not re.fullmatch(r"[0-9a-f]{64}", folder.name):
            continue
        marker = folder / "identity.json"
        try:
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
        self._lock = RLock()
        self._prepared = False
        self.hits = 0
        self.checks = 0

    @classmethod
    def for_pack(cls, path: Path):
        """Local files survive a remount and content-addressed shards survive a cache move."""
        try:
            import mlx.core as mx
            from mtplx.nax_detect import gpu_family_fallback_forced

            info = mx.device_info(mx.gpu)
            weights = sorted(path.rglob("*.safetensors"))
            if not weights or not info.get("architecture") or not info.get("device_name"):
                raise ValueError("missing GPU identity or weight shards")
            files = [_pack_file(p, path) for p in [*weights, path / "config.json"]]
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
        if path is not None:
            try:
                saved = json.loads(path.read_bytes())
                result, timing = saved["result"], saved["race"]
                if saved["checksum"] != _digest([self.identity, key, result, timing]) or len(result) != 2:
                    raise ValueError("proof checksum or result layout differs")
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
                stock, candidate = race(plan)
                if any(type(t) is not int or t <= 0 for t in (stock, candidate)):
                    raise ValueError("missing Metal command-buffer timestamps")
                if candidate * 100 <= stock * 95:
                    decision = "win"
                elif candidate * 100 >= stock * 102:
                    decision = "loss"
                else:
                    decision = "inconclusive"
                timing = {"shape": shape, "stock_gpu_ns": stock, "candidate_gpu_ns": candidate, "decision": decision}
                self._races.setdefault(name, {})[key] = {**timing, "from_cache": False}
                if decision != "win":
                    plan, reason = None, f"GPU minimum {candidate} ns vs stock {stock} ns ({decision})"
                persist = decision != "inconclusive"
        except Exception as exc:  # GPU or compiler failure is a verdict for this load only
            plan, reason = None, f"{name} first-use check raised {type(exc).__name__}: {exc}"
            persist = False

        self._memo[key] = (plan, reason)
        if persist and path is not None:
            result = [plan, reason]
            try:
                _write_json(path, {"cut": name, "shape": shape, "result": result, "race": timing,
                                   "checksum": _digest([self.identity, key, result, timing])})
            except OSError as exc:
                log.warning("Could not save %s proof at %s: %s", name, path, exc)
        return self._memo[key]


def gpu_minima(stock, candidate, inputs, *, pinned=(), fresh_inputs=None, split=None):
    """Interleave five warmed replays per arm, timing whole Metal command buffers.

    Pin any model weights the arms close over. Supply fresh_inputs for a program that writes its histories.
    """
    import mlx.core as mx
    from mtplx.engine.runtime import Engine

    engine = Engine(label="first-use race")
    mx.eval(inputs, list(pinned))
    engine.pin(list(pinned))

    def operands():
        if fresh_inputs is None:
            return inputs
        private = fresh_inputs(inputs)
        mx.eval(private)
        return private

    programs = []
    for name, arm in (("stock", stock), ("candidate", candidate)):
        mx.eval(arm(*operands()))
        program, _ = engine.record_function(arm, operands(), name=name)
        if split is not None:
            program.split = split
        programs.append(program)
    samples = [[], []]
    for _ in range(5):
        for program, times in zip(programs, samples):
            engine.run(program, operands())
            times.append(engine.last_run()["gpu_ns"])
    return tuple(min(times) for times in samples)
