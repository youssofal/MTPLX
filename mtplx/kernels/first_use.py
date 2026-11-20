"""Reuse a cut's install-time proof on the GPU, software and weights that passed it."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import tempfile
from importlib.metadata import version
from pathlib import Path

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


class ProofCache:
    """One atomic JSON record per cut and operand layout. Plans contain JSON values only."""

    def __init__(self, identity, directory):
        self.identity = identity
        self.directory = directory
        self._memo = {}
        self._races = {}
        self.hits = 0
        self.checks = 0

    @classmethod
    def for_pack(cls, path: Path):
        """Include local weight replacements and the Metal architecture rehearsal in the proof identity."""
        import mlx.core as mx
        from mtplx.nax_detect import gpu_family_fallback_forced

        info = mx.device_info(mx.gpu)
        weights = sorted(path.glob("*.safetensors"))
        files = []
        try:
            for p in [*weights, path / "config.json"]:
                stat = p.stat()
                files.append((p.name, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        except OSError as exc:
            log.warning("Rechecking kernel proofs in memory because pack files cannot be identified: %s", exc)
            return cls(None, None)
        package = Path(__file__).resolve().parents[1]
        roots = [package, Path(mx.__file__).resolve().parent / "include/mlx/backend/metal/kernels"]
        if (package.parent / "pyproject.toml").is_file():
            roots.extend(package.parent / source for source in ("native/engine", "native/bindings", "native_extensions"))
        if native := os.getenv("MTPLX_NATIVE_ENGINE_MODULE"):
            roots.append(Path(native))
        identity = [
            2, _source_digest(*roots), __version__, mx.__version__, version("mlx-lm"), platform.release(),
            info.get("device_name"), info.get("architecture"), os.getenv("MLX_METAL_GPU_ARCH"),
            gpu_family_fallback_forced(), files,
        ]
        directory = Path.home() / ".mtplx" / "cache" / "kernel-proofs"
        identified = weights and info.get("architecture") and info.get("device_name")
        return cls(identity, directory if identified else None)

    def race_report(self, name):
        """Per-shape GPU minima and their decision, including results reused from disk."""
        return list(self._races.get(name, {}).values())

    def decide(self, name, shape, prove, *, race=None):
        """Return (plan, reason). prove() returns that pair. Optional race(plan) returns two GPU minima in ns.

        Deterministic declines are reusable too. An unavailable cache runs the proof in place.
        A probe or timer that fails leaves the stock path serving and is retried on the next install.
        """
        key = _digest([self.identity, name, shape, bool(race)])
        if self.directory and key in self._memo:
            return self._memo[key]
        path = self.directory / (key + ".json") if self.directory else None
        if path is not None:
            try:
                saved = json.loads(path.read_bytes())
                result, timing = saved["result"], saved["race"]
                if saved["checksum"] != _digest([key, result, timing]) or len(result) != 2:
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
                if decision == "inconclusive":
                    return plan, reason
        except Exception as exc:
            return None, f"{name} first-use check raised {type(exc).__name__}: {exc}"

        result = [plan, reason]
        if path is not None:
            self._memo[key] = (plan, reason)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
                try:
                    with tmp:
                        tmp.write(json.dumps({"result": result, "race": timing, "checksum": _digest([key, result, timing])}).encode())
                    os.replace(tmp.name, path)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
            except OSError as exc:
                log.warning("Could not save %s proof at %s: %s", name, path, exc)
        return plan, reason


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
