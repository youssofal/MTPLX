#!/usr/bin/env python3
"""One command for the owner of an M1 or M2 Mac: how fast is MTPLX here, and what do the older-Mac kernels buy?

    python3 older_mac_check.py --model Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16

It starts your installed ``mtplx`` on a free port with its normal defaults and asks for a short answer, one after 8,000
tokens of Python code and one after 32,000: with the older-Mac kernels, without them, and with them checking eight
drafted tokens at a time instead of four, twice each. Then it prints how fast each way writes and reads. About 20
minutes. Close other heavy apps and plug the Mac in. It needs MTPLX 3.2 or newer. On an M1 or M2 Ultra it also tries a
kernel that is off there until somebody has measured it. It asks the same question four times to see that it answers
the same way each time.

The result is one JSON file with numbers only: chip, memory, versions, speeds, round times, kernel names. Prompts are
built from Python's own source files; no prompt, answer, path or user name is written. Nothing is sent anywhere.
Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import platform
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SWITCH = "MTPLX_OLDER_GPU_KERNELS"
#: What the arm without the older-Mac kernels turns off beside the switch: how a prompt's attention and experts are read.
OLD_READING = {"MTPLX_QWEN4_LAUNCH_CUTS": "a,-prompt_attention", "MTPLX_QWEN4_PREFILL_MOE_GATEUP_TILES": "0",
               "MTPLX_QWEN4_PREFILL_MOE_DOWN_TILES": "0"}
ARMS = {"new": "as it ships", "old": "without the older-Mac kernels", "wide": "eight rows a check"}
#: What the server says about its kernels while it loads, with the reason when one is refused.
KERNEL_LINES = (r"hyper-connection verify read[^\n]{0,160}|expert rows rotated once[^\n]{0,90}|launch cut \w+ (?:on|off[^\n]{0,160})"
                r"|\[(?:one-read-rows|prompt-rows|prompt-attention|prefill-moe-tiles)\][^\n]{0,160}|Block drafter loaded"
                r"|program \w+ live: \d+ launches|moe_grouped_verify[^\n]{0,200}"
                r"|the fast expert step refused[^\n]{0,160}")
KEEP = {"decline_counters", "round_phases_ms", "native_rounds", "accepted_by_depth", "drafted_by_depth", "executed_speculation_mode",
        "block_draft_width_counts", "verify_width_counts", "thermal_pressure", "one_read_rows", "prompt_rows"}


def output(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def machine(mtplx: str) -> dict:
    cores = re.search(r'"gpu-core-count"\s*=\s*(\d+)', output("ioreg", "-rc", "AGXAccelerator", "-d1"))
    return {
        "chip": output("sysctl", "-n", "machdep.cpu.brand_string"),
        "gpu_cores": int(cores[1]) if cores else None,
        "memory_gb": round(int(output("sysctl", "-n", "hw.memsize") or 0) / 2**30),
        "macos": platform.mac_ver()[0],
        "mtplx": output(mtplx, "--version")[:80],
        "on_ac_power": "AC Power" in output("pmset", "-g", "batt"),
        "low_power_mode": "lowpowermode 1" in re.sub(r" +", " ", output("pmset", "-g")),
    }


def not_here(facts: dict) -> str | None:
    """Why both ways would be the same run on this Mac, or None."""

    rehearsed = re.search(r"g1[34][a-z]$", os.environ.get("MLX_METAL_GPU_ARCH", ""))  # how we rehearse an M1 on a newer Mac
    if not re.search(r"\bM[12]\b", facts["chip"]) and not rehearsed:
        return f"This check is for M1 and M2 Macs. On {facts['chip'] or 'this Mac'} MTPLX does not use the kernels it compares, so there is nothing to time."
    version = re.search(r"(\d+)\.(\d+)", facts["mtplx"])
    if version and (int(version[1]), int(version[2])) < (3, 2):
        return f"This check needs MTPLX 3.2 or newer, and you have {version[0]}. Please update first."
    return None


def kernels(console: str) -> list[str]:
    """What the server said about its kernels, without the owner's home folder."""

    said = set(re.findall(KERNEL_LINES, console.replace(str(Path.home()), "~")))
    return [re.sub(r"program \w+ ", "program ", line) for line in sorted(said)]


def code(tokens: int) -> str:
    """About ``tokens`` tokens of Python's own library, the same on every Mac with the same Python."""

    folder, parts, size = Path(os.__file__).parent, [], 0
    for name in ("argparse", "typing", "inspect", "tarfile", "subprocess", "doctest", "pickle", "mailbox", "zipfile", "optparse", "difflib"):
        source = folder / f"{name}.py"
        if source.is_file():
            parts.append(source.read_text(errors="ignore"))
            size += len(parts[-1])
        if size > tokens * 4:
            break
    return "\n".join(parts)[: tokens * 4]


def prompts() -> dict[str, str]:
    ask = "\n```\n\nWrite a new Python module with the same public functions and a simpler design. Think first."
    return {
        "short": "Explain in plain English how you would find out why a small bakery loses money every winter, with rough figures.",
        "8K code": "Part of a Python code base:\n```python\n" + code(8000) + ask,
        "32K code": "Part of a Python code base:\n```python\n" + code(32000) + ask,
    }


def ask(port: int, body: dict, timeout: float = 1200) -> tuple[str | None, str]:
    """Send one request and read it to the end: the error or None, and a fingerprint of the answer (never the answer)."""

    link, seen = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout), hashlib.sha256()
    try:
        link.request("POST", "/v1/chat/completions", json.dumps({"model": "local", "stream": True, **body}), {"Content-Type": "application/json"})
        reply = link.getresponse()
        if reply.status != 200:
            return f"HTTP {reply.status}", ""
        while line := reply.readline():
            if line.startswith(b"data: {"):
                for choice in json.loads(line[6:]).get("choices") or ():
                    delta = choice.get("delta") or {}
                    seen.update("".join(str(delta.get(k) or "") for k in ("reasoning_content", "reasoning", "content")).encode())
        return None, seen.hexdigest()
    except (OSError, ValueError, http.client.HTTPException) as exc:
        return type(exc).__name__, ""
    finally:
        link.close()


def numbers(row: dict) -> dict:
    return {k: v for k, v in row.items() if v is None or isinstance(v, (int, float)) or k in KEEP}


def visit(args, arm: str, scratch: Path, save) -> None:
    """One server: load, warm up, one answer per prompt. ``save`` takes each row as soon as it is there."""

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    log, console = scratch / f"{time.time_ns()}.jsonl", scratch / f"{time.time_ns()}.log"
    env = {k: v for k, v in os.environ.items() if not k.startswith("MTPLX_")}
    env.update({"MTPLX_REQUEST_LOG_JSONL": str(log), "PYTHONUNBUFFERED": "1", SWITCH: "0" if arm == "old" else args.switch})
    env.update({"wide": {"MTPLX_BLOCK_DRAFT_WIDTH": "8"}, "old": OLD_READING}.get(arm, {}))
    command = [args.mtplx, "serve", "--host", "127.0.0.1", "--port", str(port), "--model", args.model, "--yes", "--ssd-session-cache", "off"]
    with console.open("w") as sink:
        server = subprocess.Popen(command, stdout=sink, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        deadline = time.time() + args.load_minutes * 60
        while True:
            if server.poll() is not None:
                raise SystemExit("mtplx stopped while loading. Its last lines:\n" + "\n".join(console.read_text().splitlines()[-12:]))
            if time.time() > deadline:
                raise SystemExit("mtplx did not come up in time; raise --load-minutes if the model is still downloading")
            try:
                link = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                link.request("GET", "/v1/models")
                if link.getresponse().status == 200:
                    break
            except OSError:
                pass
            time.sleep(1)
        for warm in ("Say hello.", "Count from one to sixty in words."):
            ask(port, {"max_tokens": 160, "messages": [{"role": "user", "content": warm}]})
        same = {"max_tokens": 120, "temperature": 0, "messages": [{"role": "user", "content": prompts()["short"]}]}
        answers = [ask(port, same) for _ in range(4)]
        first = {"repeats_agree": all(error is None for error, _ in answers) and len({mark for _, mark in answers}) == 1}
        first["kernels"] = kernels(console.read_text())
        for name, text in prompts().items():
            time.sleep(args.rest)
            error, _ = ask(port, {"max_tokens": args.tokens, "seed": 7, "messages": [{"role": "user", "content": text}]})
            time.sleep(1)
            lines = log.read_text().splitlines() if log.exists() else []
            row = {"arm": arm, "prompt": name, "error": error, **first, **(numbers(json.loads(lines[-1])) if lines and not error else {})}
            save(row)
            first = {}
            phases = row.get("round_phases_ms") or {}
            print(f"  {arm:4}  {name:9} {row.get('decode_tok_s') or 0:6.1f} tok/s   {phases.get('round') or 0:6.1f} ms a round   "
                  f"prompt {row.get('prefill_tok_s') or 0:5.0f} tok/s   {error or ''}", flush=True)
    finally:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description="Speed check for M1 and M2 Macs. Numbers only, nothing is sent.")
    parser.add_argument("--model", required=True, help="a model you use with mtplx: a Hugging Face name or a folder")
    parser.add_argument("--mtplx", default=shutil.which("mtplx"), help="the mtplx command (default: the one on your PATH)")
    parser.add_argument("--order", default="new,old,wide,new,old,wide", help="what each visit runs: " + "; ".join(f"{k} = {v}" for k, v in ARMS.items()))
    parser.add_argument("--tokens", type=int, default=400)
    parser.add_argument("--rest", type=float, default=20, help="seconds to cool before each answer")
    parser.add_argument("--load-minutes", type=float, default=60, help="longest wait for the model, download included")
    parser.add_argument("--out", default="mtplx-older-mac-check.json")
    args = parser.parse_args()
    if not args.mtplx:
        sys.exit("mtplx is not on your PATH; pass --mtplx /path/to/mtplx")
    result = {"machine": machine(args.mtplx), "model": args.model.rstrip("/").split("/")[-1], "rows": []}
    print(json.dumps(result["machine"], indent=1))
    if why := not_here(result["machine"]):
        sys.exit(why)
    args.switch = "ultra" if "Ultra" in result["machine"]["chip"] else "1"

    def save(row: dict) -> None:
        result["rows"].append(row)
        Path(args.out).write_text(json.dumps(result, indent=1))

    with tempfile.TemporaryDirectory(prefix="mtplx-check-") as scratch:
        for arm in args.order.split(","):
            if arm == "wide" and not any(row.get("executed_speculation_mode") == "block-drafter" for row in result["rows"]):
                continue  # this model drafts with its own heads, which choose their depth themselves
            visit(args, arm, Path(scratch), save)
    for title, field in (("writing", "decode_tok_s"), ("reading", "prefill_tok_s")):
        print(f"\n{title + ', tok/s':16}" + "".join(f"{what:>32}" for what in ARMS.values()))
        for name in prompts():
            speeds = {arm: [r[field] for r in result["rows"] if r["arm"] == arm and r["prompt"] == name and r.get(field)] for arm in ARMS}
            print(f"{name:16}" + "".join(f"{statistics.fmean(speeds[arm]):32.1f}" if speeds[arm] else f"{'-':>32}" for arm in ARMS))
    steady = {arm: all(row.get("repeats_agree", True) for row in result["rows"] if row["arm"] == arm) for arm in ("new", "old")}
    if steady["old"] and not steady["new"]:
        print("\nWith the new kernels the same question got different answers at temperature 0. Please say so in the issue.")
    print(f"\nSaved {args.out}. It holds numbers only; please attach it to the issue.")


if __name__ == "__main__":
    main()
