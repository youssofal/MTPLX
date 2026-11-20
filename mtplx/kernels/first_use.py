"""Reuse a cut's install-time proof on the GPU, software and weights that passed it."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import tempfile
from pathlib import Path

from mtplx import __version__
from mtplx.backends import signature
from mtplx.backends.geometry import Geometry

log = logging.getLogger(__name__)


def moe_geometry(config):
    """The ordinary recurrent Qwen MoE trunk. Dense and hyper-connection trunks have their own lanes."""
    if signature.family(config) != signature.QWEN3_5_MOE:
        return None
    return Geometry.from_config(config)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class ProofCache:
    """One atomic JSON record per cut and operand layout. Plans contain JSON values only."""

    def __init__(self, identity, directory):
        self.identity = identity
        self.directory = directory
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
        for p in [*weights, path / "config.json"]:
            stat = p.stat()
            files.append((p.name, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        identity = [1, __version__, mx.__version__, platform.release(), info.get("device_name"),
                    info.get("architecture"), os.getenv("MLX_METAL_GPU_ARCH"), gpu_family_fallback_forced(), files]
        directory = Path.home() / ".mtplx" / "cache" / "kernel-proofs"
        identified = weights and info.get("architecture") and info.get("device_name")
        return cls(identity, directory if identified else None)

    def decide(self, name, shape, prove, *, race=None):
        """Return (plan, reason). prove() returns that pair. Optional race(plan) returns two GPU minima in ns.

        Deterministic declines are reusable too. An unavailable cache runs the proof in place.
        A probe or timer that fails leaves the stock path serving and is retried on the next install.
        """
        key = _digest([self.identity, name, shape, bool(race)])
        path = self.directory / (key + ".json") if self.directory else None
        if path is not None:
            try:
                saved = json.loads(path.read_bytes())
                result = saved["result"]
                if saved["checksum"] != _digest([key, result]) or len(result) != 2:
                    raise ValueError("proof checksum or result layout differs")
                self.hits += 1
                return tuple(result)
            except FileNotFoundError:
                pass
            except (OSError, KeyError, TypeError, ValueError) as exc:
                log.warning("Checking %s again after reading %s: %s", name, path, exc)

        self.checks += 1
        try:
            plan, reason = prove()
            if plan is not None and reason is None and race is not None:
                stock, candidate = race(plan)
                if min(stock, candidate) <= 0:
                    raise ValueError("missing Metal command-buffer timestamps")
                if candidate * 100 > stock * 95:
                    plan, reason = None, f"GPU minimum {candidate} ns vs stock {stock} ns (needs 5% gain)"
        except Exception as exc:
            return None, f"{name} first-use check raised {type(exc).__name__}: {exc}"

        result = [plan, reason]
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
                try:
                    with tmp:
                        tmp.write(json.dumps({"result": result, "checksum": _digest([key, result])}).encode())
                    os.replace(tmp.name, path)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
            except OSError as exc:
                log.warning("Could not save %s proof at %s: %s", name, path, exc)
        return plan, reason


def gpu_minima(stock, candidate, inputs):
    """Interleave three warmed replays per arm, timing whole Metal command buffers.

    Arms take private read-only input arrays. Use only for a cut whose tile choice can lose.
    """
    import mlx.core as mx
    from mtplx.engine.runtime import Engine
    from mtplx.engine.tools.ktime import _record

    engine = Engine(label="first-use race")
    mx.eval(inputs)
    programs = []
    for name, arm in (("stock", stock), ("candidate", candidate)):
        mx.eval(arm(*inputs))
        program, _ = _record(engine, arm, inputs, name)
        programs.append(program)
    samples = [[], []]
    for _ in range(3):
        for program, times in zip(programs, samples):
            engine.run(program, inputs)
            times.append(engine.last_run()["gpu_ns"])
    return tuple(min(times) for times in samples)
