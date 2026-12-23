"""Find sustained, within-phase slowdowns from recorded cumulative counters."""

from __future__ import annotations

import math
from bisect import bisect_left
from datetime import UTC, datetime
from itertools import pairwise
from statistics import fmean, median

_HARDWARE = {
    "gpu_freq_mhz": "GPU MHz", "gpu_active_residency_pct": "busy %",
    "gpu_power_w": "GPU W", "cpu_power_w": "CPU W", "own_cpu_w": "MTPLX server W", "package_w": "package W",
    "gpu_cltm_clamped_pct": "clamped %", "gpu_temp_avg_c": "GPU °C",
    "soc_hotspot_temp_c": "hotspot °C", "fan_rpm": "fan RPM", "telemetry_age_s": "age s",
}
_NATIVE = ("draft_native_rounds", "verify_native_rounds", "native_program_launches", "native_command_buffers")
_COUNTERS = ("gen", "vc", "vt", "dt", "lookup_rounds", "lookup_accepted_tokens", *_NATIVE)


def _num(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def _depth_delta(a, b, key):
    x, y = a.get(key), b.get(key)
    if isinstance(x, list) and isinstance(y, list) and len(x) == len(y) and all(map(_num, x + y)):
        return [v - u for u, v in zip(x, y)]
    return []


def _segments(rows, engine, prompt):
    """Keep fresh endpoints on one clock. Some older streams repeat a snapshot for seconds."""
    rounds = any(_num(s.get("vc")) and s["vc"] > 0 for s in rows)
    current = None
    run = []
    for s in rows:
        t, n = (s.get("engine_sample_ts"), s.get("counter_gen")) if engine else (s.get("ts"), s.get("gen"))
        if not (_num(t) and _num(n)) or (rounds and not _num(s.get("vc"))):
            continue
        ctx = s.get("ctx")
        if _num(ctx) and _num(s.get("gen")):
            ctx = ctx - s["gen"] + n
        else:
            ctx = prompt + n if _num(prompt) else None
        phase = "content" if s.get("cc") else "reasoning" if s.get("rc") else "decode"
        row = dict(s, ts=t, gen=n, ctx=ctx)
        if run:
            last = run[-1]
            reset = any(_num(row.get(k)) and _num(last.get(k)) and row[k] < last[k] for k in _COUNTERS)
            reset |= any(d < 0 for key in ("drf", "acc") for d in _depth_delta(last, row, key))
            if not reset and (t == last["ts"] or n == last["gen"] or (rounds and s["vc"] == last["vc"])):
                continue
            if reset or t < last["ts"] or t - last["ts"] > 5 or (phase != current and last["gen"]):
                yield current, run
                run = []
        current = phase
        run.append(row)
    if run:
        yield current, run


def _largest(run):
    """Compare adjacent 10-16 s windows, targeting 15 s. Require the typical rate to fall too."""
    ts = [s["ts"] for s in run]

    def nearest(t):
        k = bisect_left(ts, t)
        return min(max(0, k - 1), min(k, len(ts) - 1), key=lambda x: abs(ts[x] - t))

    def rate(i, j):
        return (run[j]["gen"] - run[i]["gen"]) / (ts[j] - ts[i])

    rates = [rate(i, i + 1) for i in range(len(run) - 1)]
    best = None
    for j, t in enumerate(ts):
        i, k = nearest(t - 15), nearest(t + 15)
        if not (10 <= t - ts[i] <= 16 and 10 <= ts[k] - t <= 16):
            continue
        before = rate(i, j)
        drop = 100 * (before - rate(j, k)) / before
        if drop < 10 or (best and drop <= best[0]):
            continue
        if median(rates[j:k]) <= 0.95 * median(rates[i:j]):
            best = drop, run[i:j + 1], run[j:k + 1]
    return best


def _hardware(out, samples, mem):
    start, end = out["start_ts"], out["end_ts"]
    rows = [m for m in mem if start < m["ts"] <= end]
    levels = ("nominal", "moderate", "heavy", "trapping", "sleeping")
    out["thermal"] = list(dict.fromkeys(s["thermal"] for s in samples if s.get("thermal") in levels))
    if not out["thermal"]:
        out["thermal"] = list(dict.fromkeys(m["thermal"] for m in rows if m.get("thermal") in levels))
    if not rows:
        return
    shared = any(len(m["active"]) > 1 or (m.get("active_count") or 0) > 1 for m in rows)
    out["shared"] = shared
    for key in _HARDWARE:
        values = [m[key] for m in rows if _num(m.get(key))]
        if values:
            out[key] = fmean(values)
    # Device power cannot be assigned to a single overlapping request.
    if shared:
        return
    for component, key in (("package", "package_w"), ("cpu", "cpu_power_w"), ("gpu", "gpu_power_w")):
        times = [m["ts"] for m in rows if _num(m.get(key))]
        if times and all(b - a <= 2 for a, b in pairwise([start, *times, end])):
            out[component + "_joules_per_token"] = out[key] / out["tok_s"]


def _legacy_lookup(receipt):
    # Missing first-position drafts can also be other copy paths or non-drafting rounds.
    lookup = (receipt.get("v3_lookup_chain") or {}).get("rounds")
    drafts = receipt.get("drafted_by_depth") or []
    return (_num(lookup) and drafts and _num(drafts[0]) and receipt.get("context_copy_rounds") == 0
            and receipt.get("verify_calls") == drafts[0] + lookup)


def _window(rows, mem, receipt):
    a, b = rows[0], rows[-1]

    def delta(k):
        if _num(a.get(k)) and _num(b.get(k)) and b[k] >= a[k]:
            return b[k] - a[k]

    seconds = b["ts"] - a["ts"]
    tokens = b["gen"] - a["gen"]
    out = dict(start_ts=a["ts"], end_ts=b["ts"], start_ctx=a["ctx"], end_ctx=b["ctx"],
               tokens=tokens, tok_s=tokens / seconds)
    _hardware(out, rows, mem)
    rounds = delta("vc")
    if not rounds or rounds > tokens:
        return out
    out.update(rounds=rounds, tok_round=tokens / rounds, wall_ms=1000 * seconds / rounds)
    for src, dest in (("vt", "verify_ms"), ("dt", "draft_ms")):
        if (time := delta(src)) is not None:
            out[dest] = 1000 * time / rounds
    for key in (*_NATIVE, "lookup_accepted_tokens"):
        if (count := delta(key)) is not None:
            out[key] = count
    for key in ("native_program_launches", "native_command_buffers"):
        if key in out:
            out[key + "_per_token"] = out[key] / tokens
    drafts, accepted = _depth_delta(a, b, "drf"), _depth_delta(a, b, "acc")
    drafted = drafts[0] if drafts else None
    if drafts and len(drafts) == len(accepted) and all(0 <= c <= d for d, c in zip(drafts, accepted)):
        out["mtp_accept_pct"] = [100 * c / d if d else None for d, c in zip(drafts, accepted)]
    lookup = delta("lookup_rounds")
    if lookup is None and drafted is not None and drafted <= rounds and _legacy_lookup(receipt):
        lookup = rounds - drafted
        out["reuse_estimated"] = True
    if lookup is not None and 0 <= lookup <= rounds:
        out["reuse_pct"] = 100 * lookup / rounds
    # A lookup verifies without drafting. Use first-position proposals for the draft denominator.
    for stage, total in (("draft", drafted), ("verify", rounds)):
        count = out.get(f"{stage}_native_rounds")
        if total and count is not None and count <= total:
            out[f"{stage}_native_pct"] = 100 * count / total
    if "draft_native_pct" in out and "verify_native_pct" in out:
        out["native_round_pct"] = min(out["draft_native_pct"], out["verify_native_pct"])
    return out


def _diagnosis(a, b):
    if not (a.get("rounds") and b.get("rounds")):
        return "Insufficient round counters to explain the drop."
    # Throughput = tokens/round × rounds/s. Compare the two multiplicative changes.
    cadence = a["wall_ms"] / b["wall_ms"]
    yield_ratio = b["tok_round"] / a["tok_round"]
    if abs(cadence - yield_ratio) < 0.05:
        return "Slower rounds and lower tokens per round contributed similarly."
    if yield_ratio < cadence:
        return "Fewer tokens per round dominated."
    if "verify_ms" in a and b.get("verify_ms", 0) > a["verify_ms"]:
        return "Slower rounds dominated. Verification took longer."
    return "Slower rounds dominated."


def analyze_dips(receipt: dict, events: list[dict]) -> dict:
    """Return the largest sustained relative drop per phase. Never use final gauges as samples."""
    rid = receipt.get("request_id")
    rows = [e for e in events if e.get("ev") == "s" and e.get("rid", rid) == rid]
    mem = [e for e in events if e.get("ev") == "mem" and _num(e.get("ts")) and rid
           and any(r.get("rid") == rid for r in e.get("active") or [] if isinstance(r, dict))]
    engine = any(_num(s.get("counter_gen")) and _num(s.get("engine_sample_ts")) for s in rows)
    best = {}
    for phase, run in _segments(rows, engine, receipt.get("prompt_tokens")):
        pair = _largest(run)
        if pair and (phase not in best or pair[0] > best[phase][0]):
            best[phase] = pair
    windows = []
    for phase, (drop, left, right) in best.items():
        a, b = _window(left, mem, receipt), _window(right, mem, receipt)
        windows.append(dict(phase=phase, drop_pct=drop, before=a, after=b, diagnosis=_diagnosis(a, b)))
    return {"windows": windows, "clock": "engine" if engine else "stream"}


def format_dips(result: dict) -> str:
    if not result["windows"]:
        return "  No sustained drop of at least 10% found, or insufficient samples."
    note = " (legacy round estimates)" if result["clock"] == "stream" else ""
    lines = [f"  Sustained decode drops, UTC{note}"]
    for w in result["windows"]:
        lines.append(f"    {w['phase']} -{w['drop_pct']:.1f}%  {w['diagnosis']}")
        for side in ("before", "after"):
            r = w[side]
            span = "-".join(datetime.fromtimestamp(r[k], UTC).strftime("%H:%M:%S")
                            for k in ("start_ts", "end_ts"))
            fields = [f"{side:6} {span}"]
            if r["start_ctx"] is not None and r["end_ctx"] is not None:
                fields.append(f"ctx {r['start_ctx']}-{r['end_ctx']}")
            fields.append(f"{r['tok_s']:.1f} tok/s")
            if "rounds" in r:
                fields.extend([f"{r['tok_round']:.2f} tok/round", f"{r['wall_ms']:.1f} ms/round"])
            for key, label in (("verify_ms", "verify"), ("draft_ms", "draft")):
                if key in r:
                    fields.append(f"{label} {r[key]:.1f} ms")
            if "mtp_accept_pct" in r:
                fields.append("MTP " + "/".join(f"{p:.0f}%" if p is not None else "-" for p in r["mtp_accept_pct"]))
            if "reuse_pct" in r:
                fields.append(f"reuse {'~' if r.get('reuse_estimated') else ''}{r['reuse_pct']:.1f}%")
            if r["thermal"]:
                fields.append("→".join(r["thermal"]))
            lines.append("      " + "  ".join(fields))
            extra = [f"{r[k]:.1f} {label}" for k, label in _HARDWARE.items() if k in r]
            if r.get("shared"):
                extra.append("shared, J/tok unavailable")
            elif "package_joules_per_token" in r:
                extra.append(f"~{r['package_joules_per_token']:.3f} package J/tok")
            for stage in ("draft", "verify"):
                if (pct := r.get(f"{stage}_native_pct")) is not None:
                    extra.append(f"{stage} native {pct:.2f}%")
            if extra:
                lines.append("             " + "  ".join(extra))
    if any("own_cpu_w" in w[side] for w in result["windows"] for side in ("before", "after")):
        lines.append("  CPU W is the chip's meter. MTPLX server W is macOS's count for our server alone. Such counts add up")
        lines.append("  to about 60% of the meter over all programs (M5 Max), so the difference is not all other programs.")
    return "\n".join(lines)
