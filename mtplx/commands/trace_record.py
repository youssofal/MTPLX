"""Capture lightweight daemon/system evidence without generating or changing settings."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
import urllib.error
from pathlib import Path
from typing import Any


def system_sample(snapshot: dict[str, Any], thermal: dict[str, Any]) -> dict[str, Any]:
    bank = snapshot.get("session_bank") or {}
    cold = bank.get("cold_tier") or {}
    return {
        "ev": "system",
        "ts": snapshot.get("ts", time.time()),
        "request_ids": [r.get("request_id") for r in snapshot.get("in_flight", [])],
        "mem": snapshot.get("mem"),
        "thermal": thermal,
        "memory_pressure_level": snapshot.get("memory_pressure_level"),
        "memory_pressure_source": snapshot.get("memory_pressure_source"),
        "allocator_fraction": snapshot.get("allocator_fraction"),
        "memory_guard_events": snapshot.get("memory_guard_events"),
        "bank": {
            k: bank.get(k)
            for k in ("entries", "total_nbytes", "effective_max_bytes", "last_miss_reason")
        },
        "cold_tier": {
            k: cold.get(k)
            for k in (
                "writes_completed",
                "restore_hits",
                "restore_misses",
                "entries_evicted",
                "writer_foreground_pauses",
                "writer_foreground_pause_s",
                "writer_backlog_bytes",
            )
        },
    }


def cmd_trace_record(args: Any) -> int:
    from .trace import (
        _TraceAuthError,
        _extract_scheduler_preemption,
        _http_get_json,
        _resolve_live_port,
        _resolve_trace_api_key,
    )

    raw_duration = getattr(args, "duration", 300.0)
    raw_interval = getattr(args, "interval", 2.0)
    duration = float(raw_duration if raw_duration is not None else 300.0)
    interval = float(raw_interval if raw_interval is not None else 2.0)
    if not all(math.isfinite(n) and n > 0 for n in (duration, interval)) or interval < 0.5:
        raise ValueError("Use a positive duration and an interval of at least 0.5 seconds")
    out_arg = getattr(args, "out", None)
    if not out_arg:
        raise ValueError("--out is required")
    path = Path(out_arg).expanduser()
    if path.exists():
        raise FileExistsError(f"Output path already exists: {path}")

    api_key = _resolve_trace_api_key(args)
    host = str(getattr(args, "host", None) or "127.0.0.1")
    port, daemon, auth_required = _resolve_live_port(
        getattr(args, "port", None),
        host=host,
        api_key=api_key,
    )
    if auth_required:
        print(
            str(_TraceAuthError(401, f"http://{host}:{port}/health", has_key=bool(api_key))),
            file=sys.stderr,
        )
        return 1

    try:
        health = (
            dict(daemon.health)
            if daemon is not None and getattr(daemon, "health", None)
            else _http_get_json(host, port, "/health", api_key=api_key, timeout=5.0)
        )
    except _TraceAuthError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, urllib.error.URLError) as exc:
        print(f"(http://{host}:{port}/health not reachable: {exc})", file=sys.stderr)
        return 1

    path.parent.mkdir(parents=True, exist_ok=True)
    # Evidence is append-only in spirit: refuse to replace an earlier run.
    with path.open("x", encoding="utf-8") as handle:
        def write(value: dict[str, Any]) -> None:
            handle.write(json.dumps(value) + "\n")
            handle.flush()

        write({"ev": "runtime", "ts": time.time(), "port": port, "health": health})
        deadline = time.monotonic() + duration
        captured, errors = 0, 0
        while time.monotonic() < deadline:
            started = time.monotonic()
            try:
                snapshot = _http_get_json(
                    host, port, "/v1/mtplx/snapshot", api_key=api_key, timeout=5.0
                )
                try:
                    thermal = _http_get_json(
                        host, port, "/v1/mtplx/thermal/status", api_key=api_key, timeout=5.0
                    )
                except _TraceAuthError:
                    raise
                except (OSError, ValueError, urllib.error.URLError) as exc:
                    thermal = {"ok": False, "error": str(exc)}
                sample = system_sample(snapshot, thermal)
                sched_preempt = _extract_scheduler_preemption(snapshot)
                if sched_preempt:
                    sample["scheduler"] = sched_preempt
                sysctl = shutil.which("sysctl") if sys.platform == "darwin" else None
                if sysctl:
                    swap = subprocess.run(
                        [sysctl, "-n", "vm.swapusage"],
                        capture_output=True,
                        text=True,
                        timeout=2,
                        check=False,
                    )
                    sample["host_swap"] = {
                        "raw": swap.stdout.strip(),
                        "error": swap.stderr.strip(),
                        "exit_code": swap.returncode,
                    }
                write(sample)
                captured += 1
            except _TraceAuthError as exc:
                print(str(exc), file=sys.stderr)
                return 1
            except (OSError, ValueError, RuntimeError, urllib.error.URLError) as exc:
                errors += 1
                write({"ev": "observation_error", "ts": time.time(), "error": str(exc)})
            time.sleep(
                max(0.0, min(deadline - time.monotonic(), interval - (time.monotonic() - started)))
            )
    print(f"wrote {path}: {captured} samples, {errors} observation errors")
    return 0 if captured and not errors else 1
