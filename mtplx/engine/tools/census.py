"""Launch census: what an evaluation launches on the GPU, by block and by kernel.

A launch is one Metal dispatch.  The census answers "how many, of which
kernels, in which part of the round", which is the work list for cutting
launches and the check after every cut.

Three sources feed one table:

* ``dump``: a directory of ProgramIR JSON files written by the native executor
  (``MTPLX_NATIVE_ENGINE_DUMP``).  Works for any model, the real pack included,
  because the files are plain data.
* ``engine``: a live recording through the executor's recorder
  (``record_begin`` / ``record_mark`` / ``record_end``).
* ``dtrace``: a live tape of MLX's Metal encoder taken with DTrace (every
  dispatch MLX makes on its compute encoder, named by the kernel MLX looked up
  last on the same thread).  It needs ``sudo -n dtrace`` and is for developer
  Macs: an independent count, and the count before the executor is built.

In code::

    from mtplx.engine.tools import census
    with census.tape() as t:          # engine recorder when it runs, else dtrace
        t.mark("verify")
        mx.eval(verify(...))
        t.mark("draft")
        mx.eval(draft(...))
    print(census.render(t.result()))

Command line::

    python -m mtplx.engine.tools.census dump DIR [--out FILE.md]
    python -m mtplx.engine.tools.census synth [--rounds 6] [--recipe bare-speed] [--out FILE.md]

A launch count is never a speed claim.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

HOLD_ENV = "MTPLX_TOOLS_HOLD"  # colon-separated files; while one exists no GPU job starts
MARK_PREFIX = "/.mtplx-census/"


def held() -> str:
    """The hold file that exists now, or ''."""

    for raw in (os.environ.get(HOLD_ENV) or "").split(":"):
        if raw and os.path.exists(raw):
            return raw
    return ""


def refuse_if_held() -> None:
    path = held()
    if path:
        raise SystemExit(f"census: {path} exists, not starting")


# ------------------------------------------------------------------ the tape


@dataclass
class Launch:
    kernel: str
    mark: str = ""
    kind: str = ""  # "groups" | "threads" | ""
    grid: tuple[int, int, int] = (0, 0, 0)
    group: tuple[int, int, int] = (0, 0, 0)

    def threads(self) -> int:
        """Threads the launch starts (0 when the source carries no sizes)."""

        x, y, z = self.grid
        n = x * y * z
        if self.kind == "groups":
            tx, ty, tz = self.group
            n *= tx * ty * tz
        return n


@dataclass
class Result:
    source: str
    launches: list[Launch] = field(default_factory=list)
    command_buffers: int | None = None
    notes: list[str] = field(default_factory=list)

    def marks(self) -> list[str]:
        seen: list[str] = []
        for launch in self.launches:
            if launch.mark not in seen:
                seen.append(launch.mark)
        return seen

    def by_mark(self) -> dict[str, list[Launch]]:
        out: dict[str, list[Launch]] = {}
        for launch in self.launches:
            out.setdefault(launch.mark, []).append(launch)
        return out

    def counts(self, mark: str | None = None) -> Counter:
        return Counter(
            launch.kernel for launch in self.launches if mark is None or launch.mark == mark
        )

    def to_obj(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "command_buffers": self.command_buffers,
            "notes": self.notes,
            "launches": [
                [l.mark, l.kernel, l.kind, list(l.grid), list(l.group)] for l in self.launches
            ],
        }

    @classmethod
    def from_obj(cls, obj: dict[str, Any]) -> "Result":
        return cls(
            source=str(obj.get("source", "")),
            command_buffers=obj.get("command_buffers"),
            notes=list(obj.get("notes", [])),
            launches=[
                Launch(kernel=k, mark=m, kind=kind, grid=tuple(grid), group=tuple(group))
                for m, k, kind, grid, group in obj.get("launches", [])
            ],
        )


# -------------------------------------------------------------- kernel families

# First match wins.  Names are Metal function names: MLX's own kernels, the
# kernels of mtplx/kernels (MLX prefixes them ``custom_kernel_``), and the
# elementwise chains mx.compile fuses (named by their op letters and a hash).
FAMILIES: list[tuple[str, str]] = [
    ("hyper-connection read", r"mtplx_hc_|mtplx_hyper"),
    ("gdn", r"gated_delta|mtplx_gdn|gdn_|depthwise_conv|implicit_gemm_conv"),
    ("routed experts", r"m4_route|routed_glu|routed_down|moe_glu|mtplx_moe_|gather_qmv|gather_qmm|gather_mm"),
    ("attention", r"sdpa|mtplx_qsa|m4_rope|qsa_"),
    ("head and sampling", r"lm_head|logits_topk|mbsort|block_sort|logsumexp|softmax|scan_|categorical"),
    ("quantized product", r"affine_q|qmv4|verify_qmv|ternary"),
    ("dense product", r"gemv|steel_gemm|gemm"),
    ("norm", r"^rms|layer_norm"),
    ("fused elementwise", r"^[A-Z][A-Za-z0-9]*_[VSC]+_.*(contiguous|strided)|V2I|f4I|i4I"),
    ("copy", r"copy"),
    ("index build", r"arange|compute_dynamic_offset|gather_front|gather_axis|scatter|eye|full_|zeros"),
    ("reduce", r"reduce|all_|any_"),
    ("elementwise", r"^(v|vv|vs|sv|ss|vn|vvn|vsn|svn|gn?\d|g\d)_|^g\d_|Sigmoid|Multiply|Add|Divide|Select"),
]
_FAMILY_RE = [(name, re.compile(pattern)) for name, pattern in FAMILIES]


def family_of(kernel: str) -> str:
    name = kernel[len("custom_kernel_"):] if kernel.startswith("custom_kernel_") else kernel
    for family, pattern in _FAMILY_RE:
        if pattern.search(name):
            return family
    return "other"


def is_ours(kernel: str) -> bool:
    """A kernel compiled from our own Metal source (mx.fast.metal_kernel)."""

    return kernel.startswith("custom_kernel_")


def short(kernel: str, width: int = 96) -> str:
    name = kernel[len("custom_kernel_"):] if kernel.startswith("custom_kernel_") else kernel
    name = re.sub(r"(_+(bfloat16_t|float|uint32_t|int32_t|bool|floatc|int32_tc|bfloat16_tc|int32_ts)c?)+$", "", name)
    return name if len(name) <= width else name[: width - 1] + "~"


# ------------------------------------------------------------------- DTrace

_DTRACE = r"""
#pragma D option quiet
#pragma D option strsize=320
#pragma D option bufsize=64m
#pragma D option switchrate=100hz
BEGIN { printf("B %d\n", timestamp); }
/* libc++ std::string on Apple arm64: bit 7 of byte 23 is the long flag; a short
   string's characters start at byte 0, a long string's pointer is at byte 0. */
pid$target:libmlx.dylib:*Device*get_kernel*:entry /(*(uint8_t *)copyin(arg1 + 23, 1) & 0x80) == 0/ {
    self->k = copyinstr(arg1);
}
pid$target:libmlx.dylib:*Device*get_kernel*:entry /(*(uint8_t *)copyin(arg1 + 23, 1) & 0x80) != 0/ {
    self->k = copyinstr(*(uint64_t *)copyin(arg1, 8));
}
pid$target:libmlx.dylib:*CommandEncoder*dispatch_threadgroups*:entry {
    this->g = (uint64_t *)copyin(arg1, 24);
    this->t = (uint64_t *)copyin(arg2, 24);
    printf("D %d G %d %d %d %d %d %d %s\n", timestamp, this->g[0], this->g[1], this->g[2],
           this->t[0], this->t[1], this->t[2], self->k != NULL ? self->k : "<unnamed>");
}
pid$target:libmlx.dylib:*CommandEncoder*dispatch_threads*:entry {
    this->g = (uint64_t *)copyin(arg1, 24);
    this->t = (uint64_t *)copyin(arg2, 24);
    printf("D %d T %d %d %d %d %d %d %s\n", timestamp, this->g[0], this->g[1], this->g[2],
           this->t[0], this->t[1], this->t[2], self->k != NULL ? self->k : "<unnamed>");
}
/* macOS shows demangled names; "?" stands for the colons a probe description cannot hold. */
pid$target:libmlx.dylib:*CommandEncoder??commit?std*:entry { printf("C %d\n", timestamp); }
syscall::access:entry /pid == $target/ {
    self->path = copyinstr(arg0);
}
syscall::access:entry /pid == $target && strstr(self->path, "/.mtplx-census/") != NULL/ {
    printf("M %d %s\n", timestamp, self->path);
}
"""


class DTraceTape:
    """Every Metal dispatch MLX makes in this process between start and stop."""

    source = "dtrace"

    def __init__(self) -> None:
        self._dir = Path(tempfile.mkdtemp(prefix="mtplx-census-"))
        self._out = self._dir / "tape.txt"
        self._proc: subprocess.Popen | None = None
        self._result: Result | None = None

    @staticmethod
    def usable() -> str:
        """'' when DTrace can attach to this process, otherwise why not."""

        if sys.platform != "darwin":
            return "not macOS"
        try:
            ok = subprocess.run(["sudo", "-n", "true"], capture_output=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"sudo unavailable: {exc}"
        if ok.returncode != 0:
            return "sudo needs a password"
        return ""

    def start(self) -> "DTraceTape":
        why = self.usable()
        if why:
            raise RuntimeError(f"dtrace tape unavailable: {why}")
        import mlx.core as mx

        # MLX loads its Metal library on first use; the probes need it mapped.
        mx.eval(mx.zeros((1,)) + 1)
        script = self._dir / "tape.d"
        script.write_text(_DTRACE)
        self._proc = subprocess.Popen(
            ["sudo", "-n", "dtrace", "-p", str(os.getpid()), "-s", str(script), "-o", str(self._out)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=open(self._dir / "stderr.txt", "w"),
        )
        deadline = time.time() + 60
        while time.time() < deadline:
            if self._out.exists() and self._out.read_text(errors="replace").startswith("B "):
                return self
            if self._proc.poll() is not None:
                break
            time.sleep(0.05)
        detail = (self._dir / "stderr.txt").read_text(errors="replace")[-400:]
        self.stop()
        raise RuntimeError(f"dtrace did not attach: {detail}")

    def mark(self, label: str) -> None:
        os.access(MARK_PREFIX + label.replace("/", "|"), os.F_OK)

    def stop(self) -> Result:
        if self._result is not None:
            return self._result
        proc, self._proc = self._proc, None
        if proc is not None:
            self.mark("__end__")
            end = MARK_PREFIX + "__end__"
            deadline = time.time() + 20
            while time.time() < deadline and proc.poll() is None:
                text = self._out.read_text(errors="replace") if self._out.exists() else ""
                if end in text:
                    break
                time.sleep(0.05)
            subprocess.run(["sudo", "-n", "kill", "-INT", str(proc.pid)], capture_output=True)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                subprocess.run(["sudo", "-n", "kill", "-KILL", str(proc.pid)], capture_output=True)
        self._result = parse_dtrace(self._out)
        return self._result

    def result(self) -> Result:
        return self.stop()

    def __enter__(self) -> "DTraceTape":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()


def parse_dtrace(path: Path) -> Result:
    events: list[tuple[int, str, list[str]]] = []
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            parts = line.split(" ")
            if len(parts) >= 2 and parts[0] in ("D", "M", "C") and parts[1].isdigit():
                events.append((int(parts[1]), parts[0], parts[2:]))
    # DTrace drains one buffer per CPU; the timestamps restore the order.
    events.sort(key=lambda event: event[0])
    result = Result(source="dtrace")
    mark = ""
    commits = 0
    for _stamp, kind, rest in events:
        if kind == "M":
            label = " ".join(rest)
            label = label[label.index(MARK_PREFIX) + len(MARK_PREFIX):] if MARK_PREFIX in label else label
            if label == "__end__":
                break
            mark = label.replace("|", "/")
        elif kind == "C":
            commits += 1
        elif len(rest) >= 8:
            sizes = [int(v) for v in rest[1:7]]
            result.launches.append(
                Launch(
                    kernel=" ".join(rest[7:]),
                    mark=mark,
                    kind="groups" if rest[0] == "G" else "threads",
                    grid=tuple(sizes[:3]),
                    group=tuple(sizes[3:]),
                )
            )
    result.command_buffers = commits
    return result


# -------------------------------------------------------- the executor's recorder


class EngineTape:
    """The same tape through the native executor's recorder."""

    source = "engine"

    def __init__(self) -> None:
        from mtplx.engine import runtime

        self._engine = runtime.engine()
        self._result: Result | None = None
        self._open = False

    @staticmethod
    def usable() -> str:
        try:
            from mtplx.engine import runtime
        except Exception as exc:  # noqa: BLE001 - reported as the reason
            return f"{type(exc).__name__}: {exc}"
        return "" if runtime.available() else (runtime.unavailable() or "unavailable")

    def start(self) -> "EngineTape":
        self._engine.record_begin(label="census")
        self._open = True
        return self

    def mark(self, label: str) -> None:
        self._engine.record_mark(label)

    def stop(self) -> Result:
        if self._result is None:
            trace = self._engine.record_end() if self._open else None
            self._open = False
            self._result = result_from_steps(_trace_steps(trace), source="engine")
        return self._result

    def result(self) -> Result:
        return self.stop()

    def __enter__(self) -> "EngineTape":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()


def _trace_steps(trace: Any) -> list[Any]:
    """The launches of a recorder trace, whatever container it uses."""

    if trace is None:
        return []
    exported = getattr(trace, "exported", None)
    if callable(exported):
        # The executor's Trace: every step is a tuple, kernel name second, its mark twelfth.
        return [{"kernel_name": step[1], "mark": step[11]} for step in exported().get("steps", [])]
    for name in ("steps", "launches", "events"):
        steps = getattr(trace, name, None)
        if callable(steps):
            steps = steps()
        if steps is not None:
            return list(steps)
    if isinstance(trace, dict):
        return list(trace.get("steps") or [])
    return list(trace)


def _field(step: Any, name: str, default: Any = None) -> Any:
    if isinstance(step, dict):
        return step.get(name, default)
    return getattr(step, name, default)


def result_from_steps(steps: Iterable[Any], *, source: str, name: str = "") -> Result:
    """A census of ProgramIR steps (or recorder steps): marks carry forward."""

    result = Result(source=source)
    mark = name
    for step in steps:
        label = _field(step, "mark", "") or ""
        if label:
            mark = f"{name}/{label}" if name else label
        kernel = _field(step, "kernel_name", None)
        if not kernel:
            continue
        dispatch = _field(step, "dispatch", None) or ("", (0, 0, 0), (0, 0, 0))
        result.launches.append(
            Launch(
                kernel=str(kernel),
                mark=mark,
                kind=str(dispatch[0]),
                grid=tuple(int(v) for v in dispatch[1]),
                group=tuple(int(v) for v in dispatch[2]),
            )
        )
    return result


def tape(backend: str = "auto"):
    """A tape on the best source this process has: the recorder, else DTrace."""

    refuse_if_held()
    if backend in ("auto", "engine") and not EngineTape.usable():
        return EngineTape()
    if backend == "engine":
        raise RuntimeError(f"engine recorder unavailable: {EngineTape.usable()}")
    return DTraceTape()


# -------------------------------------------------------------------- dumps


def from_dump(folder: Path) -> Result:
    """Every ProgramIR JSON under ``folder`` as one census, one mark per program."""

    from mtplx.engine.ir import ProgramIR

    result = Result(source=f"dump {folder}")
    files = sorted(Path(folder).rglob("*.json"))
    for path in files:
        try:
            obj = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(obj, dict) or "steps" not in obj or "buffers" not in obj:
            continue
        program = ProgramIR.from_obj(obj)
        name = program.name or path.stem
        part = result_from_steps(program.steps, source="dump", name=name)
        result.launches.extend(part.launches)
        result.notes.append(
            f"{name}: {program.launches()} launches, signature {program.signature()[:12]}, "
            f"temp bytes {program.bytes_by_role().get('temp', 0):,} ({path.name})"
        )
    if not result.launches:
        result.notes.append("no ProgramIR JSON found")
    return result


# ------------------------------------------------------------------- rendering


def render(result: Result, *, title: str = "Launch census", top: int = 40) -> str:
    marks = result.marks()
    by_mark = result.by_mark()
    lines = [f"# {title}", "", f"Source: {result.source}. A launch is one Metal dispatch.", ""]
    for note in result.notes:
        lines.append(f"- {note}")
    if result.notes:
        lines.append("")

    families = [name for name, _ in FAMILIES] + ["other"]
    table: dict[str, Counter] = {mark: Counter() for mark in marks}
    ours: dict[str, int] = {mark: 0 for mark in marks}
    for mark in marks:
        for launch in by_mark[mark]:
            table[mark][family_of(launch.kernel)] += 1
            ours[mark] += int(is_ours(launch.kernel))
    head = "| family | " + " | ".join(mark or "(unmarked)" for mark in marks) + " | all |"
    lines += ["## Launches by family", "", head, "|---|" + "---:|" * (len(marks) + 1)]
    for family in families:
        row = [table[mark][family] for mark in marks]
        if not any(row):
            continue
        lines.append(f"| {family} | " + " | ".join(str(v) for v in row) + f" | {sum(row)} |")
    totals = [len(by_mark[mark]) for mark in marks]
    lines.append("| **total** | " + " | ".join(f"**{v}**" for v in totals) + f" | **{sum(totals)}** |")
    lines.append(
        "| of which kernels of ours | " + " | ".join(str(ours[mark]) for mark in marks)
        + f" | {sum(ours.values())} |"
    )
    if result.command_buffers is not None:
        lines += ["", f"Command buffers committed while the tape ran: {result.command_buffers}."]

    for mark in marks:
        counts = Counter(launch.kernel for launch in by_mark[mark])
        lines += ["", f"## {mark or '(unmarked)'}: {len(by_mark[mark])} launches, {len(counts)} kernels", "",
                  "| launches | family | kernel |", "|---:|---|---|"]
        for kernel, count in counts.most_common(top):
            lines.append(f"| {count} | {family_of(kernel)} | `{short(kernel)}` |")
        if len(counts) > top:
            rest = sum(count for _k, count in counts.most_common()[top:])
            lines.append(f"| {rest} | | ({len(counts) - top} more kernels) |")
    return "\n".join(lines) + "\n"


def render_tape(result: Result, mark: str | None = None) -> str:
    """The launches in the order they were encoded: the map from a count to the code."""

    lines = []
    last = None
    for index, launch in enumerate(result.launches):
        if mark is not None and launch.mark != mark:
            continue
        if launch.mark != last:
            lines.append(f"--- {launch.mark or '(unmarked)'}")
            last = launch.mark
        grid = "x".join(str(v) for v in launch.grid)
        group = "x".join(str(v) for v in launch.group)
        lines.append(f"{index:5d}  {launch.kind[:1] or '-'} {grid:>14} / {group:<10}  {short(launch.kernel, 150)}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------- command line


def _cmd_dump(args: argparse.Namespace) -> int:
    result = from_dump(Path(args.dir))
    text = render(result, title=f"Launch census of {args.dir}")
    if args.out:
        Path(args.out).write_text(text)
        if args.tape:
            Path(args.out).with_suffix(".tape.txt").write_text(render_tape(result))
        Path(args.out).with_suffix(".json").write_text(json.dumps(result.to_obj()))
    print(text)
    return 0


def _cmd_synth(args: argparse.Namespace) -> int:
    refuse_if_held()
    from mtplx.backends import candidate_shapes
    from mtplx.engine.tools import synth_flash_next as synth

    shape = candidate_shapes.BY_NAME[args.shape] if args.shape else None
    result, report = synth.census_round(
        rounds=args.rounds, backend=args.backend, layers=args.layers, vocab=args.vocab,
        prompt_tokens=args.prompt_tokens, seed=args.seed, recipe=args.recipe, shape=shape,
    )
    result.notes = report + result.notes
    text = render(result, title=f"Launch census, synthetic {args.shape or 'Flash-Next'} at the real geometry")
    if args.out:
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".tape.txt").write_text(render_tape(result))
        Path(args.out).with_suffix(".json").write_text(json.dumps(result.to_obj()))
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mtplx.engine.tools.census", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    dump = sub.add_parser("dump", help="census of a directory of ProgramIR JSON")
    dump.add_argument("dir")
    dump.add_argument("--out")
    dump.add_argument("--tape", action="store_true", help="also write the ordered launch tape")
    dump.set_defaults(fn=_cmd_dump)
    synth = sub.add_parser("synth", help="census of a round on the synthetic real-geometry model")
    synth.add_argument("--rounds", type=int, default=6)
    synth.add_argument("--layers", type=int, default=48)
    synth.add_argument("--vocab", type=int, default=248_320)
    synth.add_argument("--prompt-tokens", type=int, default=48)
    synth.add_argument("--seed", type=int, default=7)
    synth.add_argument("--backend", choices=("auto", "engine", "dtrace"), default="auto")
    synth.add_argument("--recipe", choices=("optimized-speed", "bare-speed"), default="optimized-speed",
                       help="whose packing the synthetic model carries")
    synth.add_argument("--shape", help="a candidate shape at its release sizes (mtplx.backends.candidate_shapes) instead of Flash-Next")
    synth.add_argument("--out")
    synth.set_defaults(fn=_cmd_synth)
    args = parser.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
