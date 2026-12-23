"""Per-request flight recorder: durable second-by-second generation telemetry.

Motivated by the 2026-08-21 forensics runs: per-request receipts alone cannot
answer "what was the TPS curve of that 45-minute think?", "is the engine hung
or deriving right now?", or "what did the cancelled turn actually generate?".
The recorder writes a compact JSONL event stream per serve port:

    begin    request accepted (identity, prompt size). Written after the
             request prologue, so after the waits for the session's
             previous turn (its commit and its postcommit); the end event
             carries those waits
    prefill  decode started, i.e. the first token (cached/new split,
             prefill timing)
    s        ~1 Hz while decoding: tokens, instantaneous+cumulative TPS,
             reasoning/content chars, live MTP accepted/drafted-by-depth
    mem      ~1 Hz process-wide while any request is active (prefill + decode):
             footprint, MLX allocator, system memory, bank totals, V3 cohort
    end      ALWAYS written — completion, cancel, disconnect, and orphaned
             streams all land here with whatever was accumulated
    pc       postcommit (idle save) outcomes between requests

Default file: ~/.mtplx/metrics/flight-<port>.jsonl (rotation-cascaded like the
request log). Events are numeric telemetry plus a transient in-memory tail for
the live endpoint; full generated text is persisted separately under
~/.mtplx/metrics/gen/ only for abnormal endings by default (the one case where
the client also loses it), controlled by MTPLX_FLIGHT_TEXT=abnormal|always|off.

Threading: counters are updated from the HTTP event loop (delta/token hooks)
and the model-owner thread (live by-depth publish) as single-writer plain
attributes — readers tolerate tearing, mirroring progress_heartbeat. All disk
I/O happens on one daemon writer thread; hot paths only enqueue. The registry
mutations and snapshots share one lock, mirroring InFlightRegistry.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import queue
import shutil
import threading
import time
import weakref
from collections import deque
from contextlib import suppress
from typing import Any, Callable

from mtplx import thermal_pressure
from mtplx.decode_timing import decode_rate, token_span_rate
from mtplx.server.flight_history import FlightHistory
from mtplx.server.chip_energy import own_cpu_joules

_LOG = logging.getLogger(__name__)

_FLIGHT_LOG_MAX_BYTES = 64 * 1024 * 1024
_FLIGHT_LOG_KEEP_GENERATIONS = 4
_TEXT_CAPTURE_MAX_CHARS = 4_000_000
_TAIL_CHARS = 400
_SAMPLE_INTERVAL_S = 1.0
_TPS_WINDOW = 48
_LIVE_FIELDS = (
    ("generated_tokens", "counter_gen"), ("engine_sample_ts", "engine_sample_ts"),
    ("lookup_rounds", "lookup_rounds"), ("lookup_accepted_tokens", "lookup_accepted_tokens"),
    ("native_program_launches", "native_program_launches"),
    ("native_command_buffers", "native_command_buffers"),
    ("draft_native_rounds", "draft_native_rounds"),
    ("verify_native_rounds", "verify_native_rounds"),
    ("accepted_by_depth", "acc"), ("drafted_by_depth", "drf"),
    ("verify_calls", "vc"), ("verify_time_s", "vt"), ("draft_time_s", "dt"),
    ("verify_forward_time_s", "vft"), ("verify_logits_eval_time_s", "vlt"),
    ("verify_hidden_eval_time_s", "vht"),
    ("verify_target_distribution_time_s", "vdt"),
    ("verify_eval_unattributed_time_s", "vut"),
    ("accept_time_s", "at"), ("commit_time_s", "ct"), ("repair_time_s", "rt"),
    ("snapshot_time_s", "st"), ("bonus_time_s", "bt"),
    ("capture_commit_time_s", "cct"), ("active_memory_bytes", "mem_active"),
    ("cache_memory_bytes", "mem_cache"), ("peak_memory_bytes", "mem_peak"),
    ("verify_route", "route"), ("compiled_verify_calls", "cv"),
    ("eager_verify_calls", "evc"),
)
# Spans of the TTFT breakdown (request_spans) in which the request waited for
# other work instead of doing its own: the previous turn's commit, its
# postcommit, the owner-thread queue and the generation lock.
_WAIT_SPANS = (
    "response_tail_wait_s",
    "postcommit_wait_s",
    "scheduler_queue_s",
    "lock_wait_s",
)
_MEM_INT_KEYS = frozenset(
    "phys_footprint_bytes mlx_active_bytes mlx_cache_bytes mlx_peak_bytes "
    "sys_available_bytes sys_free_bytes sys_compressor_bytes sys_swap_used_bytes sys_wired_bytes "
    "bank_bytes bank_lease_bytes bank_entries bank_lease_entries "
    "v3_active v3_prefill v3_decode v3_waiting v3_postcommit v3_reserved_bytes".split()
)
_MEM_ENUM_KEYS = frozenset("engine_path compute_mode gen_mode scheduler_mode kv_layout energy_basis".split())
_HARDWARE_KEYS = frozenset(
    "gpu_freq_mhz gpu_active_residency_pct gpu_power_w package_w gpu_cltm_clamped_pct "
    "gpu_temp_avg_c soc_hotspot_temp_c fan_rpm telemetry_age_s "
    "gpu_total_j cpu_total_j package_total_j own_cpu_total_j".split()
)


def _safe_label(value: Any) -> str | None:
    wire = getattr(value, "wire_name", None)
    raw = wire if isinstance(wire, str) else (value if isinstance(value, str) else None)
    text = raw.strip() if raw else ""
    return text if text and len(text) <= 48 and text.isprintable() and not any(c in text for c in "/\\: ") else None


def _finite_number(value: Any) -> bool:
    return type(value) is int or (isinstance(value, float) and math.isfinite(value))


def _as_int(value: Any) -> int | None:
    return int(value) if _finite_number(value) else None


def _add_live_fields(sample: dict[str, Any], payload: dict[str, Any]) -> None:
    # The engine counters can lag stream progress. Keep their own token count and timestamp.
    for src, dst in _LIVE_FIELDS:
        value = payload.get(src)
        if dst in ("acc", "drf"):
            if isinstance(value, (list, tuple)) and all(type(n) is int for n in value):
                sample[dst] = value
        elif dst == "route":
            if label := _safe_label(value):
                sample[dst] = label
        elif _finite_number(value):
            sample[dst] = round(value, 3) if isinstance(value, float) else value


def _put_ints(out: dict[str, Any], obj: Any, mapping: tuple[tuple[str, str], ...]) -> None:
    for key, attr in mapping:
        if (val := _as_int(getattr(obj, attr, None))) is not None:
            out[key] = val


def _sample_memory(state: Any = None) -> dict[str, Any]:
    """Non-blocking memory and cached hardware readings on the writer thread."""
    out: dict[str, Any] = {}
    with suppress(Exception):
        from mtplx import os_memory
        if (fp := _as_int(os_memory.phys_footprint_bytes())) is not None:
            out["phys_footprint_bytes"] = fp
    with suppress(Exception):
        import mlx.core as mx
        metal = getattr(mx, "metal", None)
        for k, a in (("mlx_active_bytes", "get_active_memory"), ("mlx_cache_bytes", "get_cache_memory"), ("mlx_peak_bytes", "get_peak_memory")):
            with suppress(Exception):
                if callable(fn := getattr(mx, a, None) or getattr(metal, a, None)) and (v := _as_int(fn())) is not None:
                    out[k] = v
    with suppress(Exception):
        from mtplx import system_memory
        if (sm := system_memory.read_system_memory()) is not None:
            _put_ints(out, sm, (("sys_available_bytes", "available_bytes"), ("sys_free_bytes", "free_bytes"), ("sys_compressor_bytes", "compressor_bytes"), ("sys_swap_used_bytes", "swap_used_bytes"), ("sys_wired_bytes", "wired_bytes")))
    if state is None:
        return out
    with suppress(Exception):
        snapshot = state.overdrive.flight_telemetry_snapshot()
        for key in _HARDWARE_KEYS:
            if _finite_number(value := snapshot.get(key)):
                out[key] = value
    with suppress(Exception):
        energy = state.flight_energy_sample()
        if energy:
            out.update(energy_basis=energy["energy_basis"], cpu_total_j=energy["cpu_energy_joules"],
                       gpu_total_j=energy["gpu_energy_joules"], package_total_j=energy["energy_joules"],
                       own_cpu_total_j=own_cpu_joules())
    if (bank := getattr(getattr(state, "sessions", None), "bank", None)) is not None:
        with suppress(Exception):
            if isinstance(raw := getattr(bank, "_entries", None), dict):
                entries = list(raw.values())
                leases = [e for e in entries if getattr(e, "live_ref_only", False)]
                out.update(bank_bytes=sum(int(getattr(e, "held_nbytes", 0) or 0) for e in entries), bank_lease_bytes=sum(int(getattr(e, "held_nbytes", 0) or 0) for e in leases), bank_entries=len(entries), bank_lease_entries=len(leases))
            else:
                _put_ints(out, bank, (("bank_bytes", "total_nbytes"), ("bank_lease_bytes", "lease_nbytes"), ("bank_lease_entries", "lease_entries")))
                if hasattr(bank, "__len__"):
                    out["bank_entries"] = int(len(bank))
    args = getattr(state, "args", None)
    for k, raw_v in (("compute_mode", getattr(state, "compute_mode", None)), ("gen_mode", getattr(args, "generation_mode", None)), ("scheduler_mode", getattr(args, "scheduler_mode", None))):
        if (lbl := _safe_label(raw_v)):
            out[k] = lbl
    if (v3 := getattr(getattr(state, "v3_scheduler", None), "scheduler", None)) is not None:
        if (kv := _safe_label(getattr(getattr(v3, "config", None), "kv_layout", None))):
            out["kv_layout"] = kv
        v3_lock, acquired = getattr(v3, "_lock", None), False
        try:
            acquired = bool(v3_lock.acquire(blocking=False)) if hasattr(v3_lock, "acquire") else True
            if not acquired:
                out["engine_path"] = "v3_busy"
            else:
                act, pc = len(getattr(v3, "_active", ())), len(getattr(v3, "_postcommit", ()))
                wait = len(getattr(v3, "_waiting", ())) + len(getattr(v3, "_prefix_waiting", ()))
                out.update(
                    v3_active=act, v3_prefill=len(getattr(v3, "_prefill", ())), v3_decode=len(getattr(v3, "_decode_ready", ())),
                    v3_waiting=wait, v3_postcommit=pc,
                    engine_path="v3_shared_batch" if act > 1 else ("v3_single" if act == 1 else ("v3_queued" if (wait or pc) else "solo")),
                )
                _put_ints(out, v3, (("v3_reserved_bytes", "_reserved_bytes"),))
        except Exception:
            pass
        finally:
            if acquired and hasattr(v3_lock, "release"):
                with suppress(Exception):
                    v3_lock.release()
    else:
        out["engine_path"] = state.inkling_streams.lane if getattr(state, "inkling_streams", None) is not None else ("mtp_batch" if (getattr(state, "mtp_batch_service", None) is not None or getattr(state, "inkling_mtp_batch_service", None) is not None) else ("ar_batch" if getattr(state, "ar_batch_service", None) is not None else "solo"))
    return out


class FlightRecord:
    """Mutable per-request accumulator. Field writers: event loop (chars,
    tokens), model-owner thread (live_depth). Snapshot readers copy values."""

    __slots__ = (
        "request_id",
        "session_id",
        "model",
        "stream",
        "started_s",
        "prompt_tokens",
        "prefill",
        "decode_started_s",
        "initial_tokens",
        "last_token_s",
        "gen_tokens",
        "token_times",
        "reasoning_chars",
        "content_chars",
        "tail",
        "text_parts",
        "text_chars",
        "live_depth",
        "last_sample_s",
        "samples",
        "request_priority",
    )

    def __init__(
        self,
        request_id: str,
        *,
        session_id: str | None,
        model: str | None,
        prompt_tokens: int | None,
        stream: bool,
        capture_text: bool,
        request_priority: int = 0,
    ) -> None:
        self.request_id = request_id
        self.session_id = session_id
        self.model = model
        self.stream = stream
        self.started_s = time.time()
        self.prompt_tokens = prompt_tokens
        self.prefill: dict[str, Any] | None = None
        self.decode_started_s: float | None = None
        self.initial_tokens = 0
        self.last_token_s: float | None = None
        self.gen_tokens = 0
        self.token_times: deque[float] = deque(maxlen=_TPS_WINDOW)
        self.reasoning_chars = 0
        self.content_chars = 0
        self.tail: deque[str] = deque(maxlen=16)
        self.text_parts: list[str] | None = [] if capture_text else None
        self.text_chars = 0
        self.live_depth: dict[str, Any] | None = None
        self.last_sample_s = 0.0
        self.samples = 0
        self.request_priority = int(request_priority)

    def tps_window(self) -> float:
        return token_span_rate(list(self.token_times)) or 0.0

    def tps_avg(self, now_s: float) -> float:
        if self.decode_started_s is None:
            return 0.0
        span = now_s - self.decode_started_s
        return decode_rate(self.gen_tokens, span, initial_tokens=self.initial_tokens) or 0.0

    def tail_text(self) -> str:
        return "".join(self.tail)[-_TAIL_CHARS:]


class FlightRecorder:
    """Registry + JSONL writer. A recorder with path=None is fully inert."""

    def __init__(self, path: str | None, *, text_mode: str = "abnormal", memory_sampler: Callable[[], dict[str, Any] | None] | None = None, memory_interval_s: float = _SAMPLE_INTERVAL_S) -> None:
        self.path = path
        self.enabled = bool(path)
        self.text_mode = text_mode if text_mode in {"abnormal", "always", "off"} else "abnormal"
        self._memory_sampler = memory_sampler if self.enabled else None
        self._memory_interval_s = max(0.01, float(memory_interval_s))
        self._last_memory_s: float | None = None
        self._energy_baseline: dict[str, Any] | None = None
        self._records: dict[str, FlightRecord] = {}
        self._recent: deque[dict[str, Any]] = deque(maxlen=10)
        self._lock = threading.Lock()
        self._queue: "queue.SimpleQueue[tuple[str, Any] | None]" = queue.SimpleQueue()
        self._writer: threading.Thread | None = None
        self._lines_written = 0
        self._history = FlightHistory(path) if path else None
        self._write_errors = {"history": 0, "flight": 0}

    # -- writer thread ------------------------------------------------------

    def close(self, *, timeout_s: float = 1.0) -> None:
        if (writer := self._writer) is not None and writer.is_alive():
            self._queue.put(None)
            writer.join(timeout=max(0.0, float(timeout_s)))

    def _sample_memory_if_due(self) -> dict[str, Any] | None:
        if (sampler := self._memory_sampler) is None:
            return None
        with self._lock:
            records = list(self._records.values())
            now_mono = time.monotonic()
            if not records or (self._last_memory_s is not None and now_mono - self._last_memory_s < self._memory_interval_s):
                return None
            self._last_memory_s = now_mono
            ts = time.time()
            active: list[dict[str, Any]] = []
            for r in records:
                depth = r.live_depth if isinstance(r.live_depth, dict) else None
                gen = max(r.gen_tokens, (_as_int(depth.get("generated_tokens")) or 0) if depth else 0)
                entry: dict[str, Any] = {"rid": r.request_id, "phase": "decode" if r.decode_started_s is not None else "prefill", "gen": int(gen), "ctx": (int(r.prompt_tokens) if r.prompt_tokens is not None else 0) + int(gen)}
                if r.prompt_tokens is not None:
                    entry["prompt"] = int(r.prompt_tokens)
                if depth and (route := _safe_label(depth.get("verify_route"))):
                    entry["route"] = route
                active.append(entry)
        sampled = None
        with suppress(Exception):
            sampled = sampler()
        decode_n = sum(e["phase"] == "decode" for e in active)
        event: dict[str, Any] = {"ev": "mem", "ts": ts, "thermal": thermal_pressure.current_level(), "active_count": len(active), "prefill_count": len(active) - decode_n, "decode_count": decode_n, "active": active}
        if isinstance(sampled, dict):
            for k, v in sampled.items():
                if k in _MEM_INT_KEYS and (iv := _as_int(v)) is not None:
                    event[k] = iv
                elif k in _HARDWARE_KEYS and _finite_number(v):
                    event[k] = v
                elif k in _MEM_ENUM_KEYS and (lbl := _safe_label(v)):
                    event[k] = lbl
        self._add_interval_power(event)
        return event

    def _add_interval_power(self, event: dict[str, Any]) -> None:
        """Use aligned device totals, independent of the rate of dashboard refreshes."""
        prev = self._energy_baseline
        self._energy_baseline = event if "energy_basis" in event else None
        if self._energy_baseline is None:
            return
        event.pop("gpu_power_w", None)
        event.pop("package_w", None)
        if prev is None or prev["energy_basis"] != event["energy_basis"]:
            return
        dt = event["ts"] - prev["ts"]
        if not 0 < dt <= 2.5:
            return
        # own_cpu_w is macOS's own count for this server alone. The counts of all programs add up to
        # less than the chip's meter behind cpu_power_w, so the difference is not all other programs.
        for section, label in (("cpu", "cpu_power_w"), ("own_cpu", "own_cpu_w"), ("gpu", "gpu_power_w"), ("package", "package_w")):
            key = section + "_total_j"
            if key in prev and key in event and event[key] > prev[key]:
                event[label] = round((event[key] - prev[key]) / dt, 3)
        if "cpu_power_w" not in event:
            event.pop("package_w", None)

    def _ensure_writer(self) -> None:
        if self._writer is not None and self._writer.is_alive():
            return
        with self._lock:
            if self._writer is not None and self._writer.is_alive():
                return
            self._writer = threading.Thread(
                target=self._writer_loop, name="mtplx-flight-writer", daemon=True
            )
            self._writer.start()

    def _writer_loop(self) -> None:
        try:
            self._drain()
        finally:
            if self._history is not None:
                self._history.close()

    def _write_failed(self, destination: str, exc: Exception) -> None:
        self._write_errors[destination] += 1
        if self._write_errors[destination] == 1:
            _LOG.warning("Could not write %s telemetry (%s)", destination, type(exc).__name__)

    def _drain(self) -> None:
        while True:
            wait_s = None if (self._memory_sampler is None or not self._records) else (0.0 if self._last_memory_s is None else max(0.0, self._memory_interval_s - (time.monotonic() - self._last_memory_s)))
            batch: list[tuple[str, Any]] = []
            stop = False
            with suppress(queue.Empty):
                if (item := self._queue.get() if wait_s is None else self._queue.get(timeout=wait_s)) is None:
                    return
                batch.append(item)
            # Batch-drain: group every queued line into ONE open/write/close so
            # the disk sees one append per burst, not one per event (SSD-wear
            # and syscall frugality; ordering across kinds is preserved).
            with suppress(queue.Empty):
                while True:
                    if (nxt := self._queue.get_nowait()) is None:
                        stop = True
                        break
                    batch.append(nxt)
            lines: list[dict[str, Any]] = []
            try:
                for kind, payload in batch:
                    if kind == "line":
                        lines.append(payload)
                        continue
                    if lines:
                        self._append_lines(lines)
                        lines = []
                    if kind == "text":
                        dest, body = payload
                        os.makedirs(os.path.dirname(dest), exist_ok=True)
                        with open(dest, "w", encoding="utf-8") as sink:
                            sink.write(body)
                    if kind == "forget":
                        shutil.rmtree(payload, ignore_errors=True)
                if not stop and (mem := self._sample_memory_if_due()) is not None:
                    lines.append(mem)
                if lines:
                    self._append_lines(lines)
            except Exception as exc:
                self._write_failed("flight", exc)
            if stop:
                return

    def _append_lines(self, events: list[dict[str, Any]]) -> None:
        path = self.path
        if not path or not events:
            return
        # Keep the index independent of JSONL rotation. The writer alone
        # gets the receipt, and only selected metrics may reach the index.
        try:
            if self._history is not None:
                self._history.append(events)
        except Exception as exc:
            self._write_failed("history", exc)
        finally:
            for event in events:
                event.pop("_receipt", None)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            if os.path.getsize(path) >= _FLIGHT_LOG_MAX_BYTES:
                for gen in range(_FLIGHT_LOG_KEEP_GENERATIONS - 1, 0, -1):
                    older = f"{path}.{gen}"
                    if os.path.exists(older):
                        os.replace(older, f"{path}.{gen + 1}")
                os.replace(path, f"{path}.1")
        except OSError:
            pass
        body = "".join(
            json.dumps(event, ensure_ascii=False, default=str) + "\n"
            for event in events
        )
        with open(path, "a", encoding="utf-8") as sink:
            sink.write(body)
        self._lines_written += len(events)

    def _emit(self, event: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self._ensure_writer()
        self._queue.put(("line", event))

    # -- lifecycle hooks (event loop unless noted) --------------------------

    def begin(
        self,
        request_id: str,
        *,
        session_id: str | None,
        model: str | None,
        prompt_tokens: int | None,
        stream: bool,
        request_priority: int = 0,
    ) -> None:
        if not self.enabled or not request_id:
            return
        prio = int(request_priority)
        record = FlightRecord(
            request_id,
            session_id=session_id,
            model=model,
            prompt_tokens=prompt_tokens,
            stream=stream,
            capture_text=self.text_mode != "off",
            request_priority=prio,
        )
        with self._lock:
            self._records[request_id] = record
        event: dict[str, Any] = {
            "ev": "begin",
            "ts": record.started_s,
            "rid": request_id,
            "session_id": session_id,
            "model": model,
            "prompt_tokens": prompt_tokens,
            "stream": stream,
        }
        if prio != 0:
            event["request_priority"] = prio
        self._emit(event)

    def note_decode_started(self, request_id: str, prefill_state: Any) -> None:
        record = self._records.get(request_id)
        if record is None or record.prefill is not None:
            return
        payload: dict[str, Any] = {}
        if isinstance(prefill_state, dict):
            payload = {
                key: prefill_state.get(key)
                for key in (
                    "tokens_done",
                    "tokens_total",
                    "cached_tokens",
                    "elapsed_s",
                    "prefill_tok_s",
                )
                if prefill_state.get(key) is not None
            }
        record.prefill = payload
        self._emit(
            {
                "ev": "prefill",
                "ts": time.time(),
                "rid": request_id,
                **payload,
            }
        )

    def on_delta(self, request_id: str, field: str, text: str) -> None:
        record = self._records.get(request_id)
        if record is None or not text:
            return
        if field == "reasoning_content":
            record.reasoning_chars += len(text)
        else:
            record.content_chars += len(text)
        record.tail.append(text)
        if record.text_parts is not None and record.text_chars < _TEXT_CAPTURE_MAX_CHARS:
            record.text_parts.append(text)
            record.text_chars += len(text)

    def on_tokens(self, request_id: str, count: int, timestamp_s: float) -> None:
        """Token-batch hook from the SSE drain loop. Also drives sampling: the
        1 Hz cadence rides the token stream itself, so there is no timer thread
        and an idle engine costs nothing."""
        record = self._records.get(request_id)
        if record is None or count <= 0:
            return
        if record.decode_started_s is None:
            record.decode_started_s = timestamp_s
        if timestamp_s == record.decode_started_s:
            record.initial_tokens += count
        record.gen_tokens += count
        record.token_times.extend([timestamp_s] * min(count, _TPS_WINDOW))
        record.last_token_s = timestamp_s
        if timestamp_s - record.last_sample_s >= _SAMPLE_INTERVAL_S:
            record.last_sample_s = timestamp_s
            record.samples += 1
            sample: dict[str, Any] = {
                "ev": "s",
                "ts": time.time(),
                "rid": request_id,
                "gen": record.gen_tokens,
                "tps": round(record.tps_window(), 2),
                "tps_avg": round(record.tps_avg(timestamp_s), 2),
                "rc": record.reasoning_chars,
                "cc": record.content_chars,
                "ctx": (record.prompt_tokens or 0) + record.gen_tokens,
                # Cached by the background sampler; never an OS call here.
                "thermal": thermal_pressure.current_level(),
            }
            depth = record.live_depth
            if depth:
                _add_live_fields(sample, depth)
            self._emit(sample)

    def live_depth_snapshot(self, request_id: str) -> dict[str, Any]:
        """Host-only counters for the dashboard, scoped to this request."""
        record = self._records.get(request_id)
        return dict(record.live_depth or {}) if record is not None else {}

    def live_depth_sink(self, request_id: str) -> Callable[[dict[str, Any]], None] | None:
        """Returns the model-owner-thread publisher for by-depth totals, or
        None when the recorder is off. The callable assigns one dict ref —
        single writer, tear-tolerant readers, no lock (progress_heartbeat
        precedent)."""
        if not self.enabled:
            return None
        record = self._records.get(request_id)
        if record is None:
            return None

        def publish(payload: dict[str, Any]) -> None:
            record.live_depth = payload
            # Non-streaming requests never enter the SSE drain, so on_tokens
            # never fires and the file got begin/end with ZERO samples
            # (found 2026-08-22: an Ivan-harness arm — non-streaming by his
            # protocol — left 75 sample-less requests). The generation-side
            # sink already publishes at most ~1 Hz, so emitting the sample
            # here when the stream side hasn't costs the same one enqueue
            # per second; streamed requests keep their richer stream-side
            # samples (this only fires when on_tokens hasn't sampled).
            now = time.perf_counter()
            if now - record.last_sample_s < _SAMPLE_INTERVAL_S:
                return
            record.last_sample_s = now
            record.samples += 1
            generated = _as_int(payload.get("generated_tokens")) or 0
            sample: dict[str, Any] = {
                "ev": "s",
                "ts": time.time(),
                "rid": request_id,
                "gen": max(generated, record.gen_tokens),
                "rc": record.reasoning_chars,
                "cc": record.content_chars,
                "ctx": (record.prompt_tokens or 0) + max(generated, record.gen_tokens),
                "thermal": thermal_pressure.current_level(),
            }
            if record.token_times:
                # Stream-fed rates only; a non-streaming request has no
                # token-time window and a fabricated 0.0 would read as a
                # stall. trace derives its curve from gen deltas regardless.
                sample["tps"] = round(record.tps_window(), 2)
                sample["tps_avg"] = round(record.tps_avg(now), 2)
            _add_live_fields(sample, payload)
            self._emit(sample)

        return publish

    def emit_route(self, event: dict[str, Any]) -> None:
        """Route Tape record (model-owner thread; enqueue only). The smallest
        public wrapper over _emit so mtplx.route_tape never touches the queue."""
        if not self.enabled:
            return
        self._emit(event)

    def pc(self, session_id: str | None, payload: dict[str, Any]) -> None:
        """Postcommit outcome event (model-owner thread; enqueue only)."""
        if not self.enabled:
            return
        event = {"ev": "pc", "ts": time.time(), "session_id": session_id}
        for key in (
            "action",
            "stored",
            "mode",
            "reason",
            "elapsed_s",
            "retry_scheduled",
            # generation_final receipts: how long the two renders were when
            # the O(1) snapshot was refused, and the committed prefix when
            # it was taken.
            "history_tokens",
            "generation_boundary_tokens",
            "history_suffix_tokens",
            "prefix_len",
            "divergence_token",
            "divergence_offset_in_turn",
            # Per-phase wall of the generation-final commit (#487): which
            # half of a 20 s commit was slow -- history render, vision
            # tower, tokenizer, or the bank put.
            "timing",
        ):
            if key in payload:
                event[key] = payload[key]
        self._emit(event)

    def end(self, request_id: str | None, receipt: dict[str, Any]) -> None:
        """Terminal event — called from the single receipt sink so completion,
        cancellation, and disconnect all funnel here (any thread; enqueue only)."""
        if not self.enabled or not request_id:
            return
        with self._lock:
            record = self._records.pop(request_id, None)
        if record is None:
            return
        now = time.time()
        cancelled = bool(receipt.get("request_cancelled"))
        reason = (
            receipt.get("cancellation_reason")
            if cancelled
            else receipt.get("finish_reason") or "stop"
        )
        event: dict[str, Any] = {
            "ev": "end",
            "ts": now,
            "rid": request_id,
            "session_id": record.session_id,
            "reason": reason,
            "cancelled": cancelled,
            "elapsed_s": round(now - record.started_s, 3),
            "gen": record.gen_tokens,
            "rc": record.reasoning_chars,
            "cc": record.content_chars,
            "samples": record.samples,
        }
        for key in (
            "completion_tokens",
            "prompt_tokens",
            "cached_tokens",
            "new_prefill_tokens",
            "decode_tok_s",
            "energy_joules",
            "joules_per_token",
            "gpu_joules_per_token",
            "cpu_joules_per_token",
            "ttft_s",
            # Thermal pressure at completion and the worst level during the
            # request (mtplx.thermal_pressure; cached, never an OS call).
            "thermal_pressure",
            "thermal_pressure_max",
            # Fork-EV shadow aggregate (MTPLX_FORKEV_TELEMETRY); absent when
            # the instrument is off, so existing flight rows are unchanged.
            "forkev",
        ):
            if receipt.get(key) is not None:
                event[key] = receipt[key]
        # The first two waits happen before begin, so begin-to-prefill alone
        # cannot tell a slow request from one that waited.
        spans = (receipt.get("ttft_spans") or {}).get("exclusive_s") or {}
        for key in _WAIT_SPANS:
            value = spans.get(key)
            if isinstance(value, (int, float)):
                event[key] = round(float(value), 3)
        text = "".join(record.text_parts) if record.text_parts else ""
        if text and (self.text_mode == "always" or (self.text_mode == "abnormal" and cancelled)):
            dest = os.path.join(self._text_folder(record.session_id), f"{request_id}.txt")
            event["text_path"] = dest
            self._ensure_writer()
            self._queue.put(("text", (dest, text)))
        self._emit({**event, "_receipt": receipt})
        with self._lock:
            self._recent.appendleft(
                {k: event[k] for k in event if k not in ("ev",)}
            )

    def _text_folder(self, session_id: str | None) -> str:
        """A folder for each chat, so that the texts of a deleted chat go with it."""
        folder = os.path.join(os.path.dirname(self.path or ""), "gen")
        return os.path.join(folder, hashlib.sha256(session_id.encode()).hexdigest()[:16]) if session_id else folder

    def forget(self, session_id: str) -> None:
        """Delete the texts of a chat's stopped answers, also of one that is just stopping (#802)."""
        if not self.enabled:
            return
        with self._lock:
            for record in self._records.values():
                if record.session_id == session_id:
                    record.text_parts = None
        self._ensure_writer()
        self._queue.put(("forget", self._text_folder(session_id)))

    def sweep(self, request_id: str) -> None:
        """Stream teardown safety net: if the receipt sink never fired for this
        request (unexpected error path), still write an end event."""
        if not self.enabled:
            return
        if request_id in self._records:
            self.end(request_id, {"request_cancelled": True, "cancellation_reason": "orphaned"})

    # -- live snapshot (any thread) -----------------------------------------

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        now_perf = time.perf_counter()
        with self._lock:
            records = list(self._records.values())
            recent = list(self._recent)
        active = []
        for record in records:
            last_perf = record.last_token_s
            active.append(
                {
                    "rid": record.request_id,
                    "session_id": record.session_id,
                    "model": record.model,
                    "request_priority": int(record.request_priority),
                    "phase": "decode" if record.decode_started_s is not None else "prefill",
                    "started_at": record.started_s,
                    "elapsed_s": round(now - record.started_s, 1),
                    "prompt_tokens": record.prompt_tokens,
                    "prefill": record.prefill,
                    "gen_tokens": record.gen_tokens,
                    "tps_now": round(record.tps_window(), 2),
                    "tps_avg": round(record.tps_avg(now_perf), 2),
                    "reasoning_chars": record.reasoning_chars,
                    "content_chars": record.content_chars,
                    "accepted_by_depth": (record.live_depth or {}).get("accepted_by_depth"),
                    "drafted_by_depth": (record.live_depth or {}).get("drafted_by_depth"),
                    "stalled_s": (
                        round(now_perf - last_perf, 1) if last_perf is not None else None
                    ),
                    "tail": record.tail_text(),
                }
            )
        return {
            "enabled": self.enabled,
            "file": self.path,
            "text_mode": self.text_mode,
            "lines_written": self._lines_written,
            "write_errors": self._write_errors.copy(),
            "active": active,
            "recent": recent,
        }


def resolve_flight_recorder(args: Any, *, state: Any = None) -> FlightRecorder:
    """Build the process recorder from --flight-recorder / MTPLX_FLIGHT_RECORDER
    (off|on|<path>; default ON at ~/.mtplx/metrics/flight-<port>.jsonl) and
    MTPLX_FLIGHT_TEXT (abnormal|always|off; default abnormal)."""
    raw = getattr(args, "flight_recorder", None) or os.environ.get(
        "MTPLX_FLIGHT_RECORDER"
    )
    raw = str(raw or "").strip()
    text_mode = (os.environ.get("MTPLX_FLIGHT_TEXT") or "abnormal").strip().lower()
    if raw.lower() in {"0", "off", "false", "no", "none", "disabled"}:
        return FlightRecorder(None, text_mode=text_mode)
    if raw.lower() in {"1", "on", "true", "yes", "enabled"}:
        raw = ""
    state_ref = None
    with suppress(TypeError):
        state_ref = weakref.ref(state)
    sampler = (lambda ref=state_ref: _sample_memory(ref())) if state_ref is not None else _sample_memory
    if raw:
        return FlightRecorder(raw, text_mode=text_mode, memory_sampler=sampler)
    try:
        port = int(getattr(args, "port", 0) or 0)
        metrics_dir = os.path.join(os.path.expanduser("~"), ".mtplx", "metrics")
        os.makedirs(metrics_dir, exist_ok=True)
        return FlightRecorder(os.path.join(metrics_dir, f"flight-{port}.jsonl"), text_mode=text_mode, memory_sampler=sampler)
    except Exception:
        return FlightRecorder(None, text_mode=text_mode)
