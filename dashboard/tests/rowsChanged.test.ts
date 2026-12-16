import { describe, expect, test } from "bun:test";
import { METRICS_STREAM_URL } from "../src/lib/sse";
import { mergeSnapshotRows, useDashboardStore } from "../src/state/store";
import type { DashboardSnapshot, MetricsLatest } from "../src/lib/types";

function row(request_id: string, decode_tok_s: number): MetricsLatest {
  return {
    request_id,
    decode_tok_s,
    prompt_tokens: 16,
    completion_tokens: 32,
  };
}

function makeSnapshot(overrides: Partial<DashboardSnapshot> = {}): DashboardSnapshot {
  return {
    ts: 1000,
    model_id: "test-model",
    profile: { name: "sustained" },
    context_window: 32768,
    active_requests: 0,
    in_flight: [],
    latest: null,
    recent: [],
    rolling: {
      sample_count: 0,
      window_s: 300,
      decode_tok_s: { p50: null, p95: null, p99: null, max: null, mean: null },
      ttft_s: { p50: null, p95: null, p99: null, max: null, mean: null },
      prefill_tok_s: { p50: null, p95: null, p99: null, max: null, mean: null },
      series: [],
    },
    lifetime: {
      requests_completed: 0,
      requests_cancelled: 0,
      prompt_tokens: 0,
      completion_tokens: 0,
      cached_tokens: 0,
      drafted_tokens: 0,
      accepted_drafts: 0,
      rejected_drafts: 0,
      max_decode_tok_s: 0,
      max_decode_tok_s_at: null,
      max_decode_tok_s_session_id: null,
      uptime_s: 10,
    },
    sessions: { sessions: [], count: 0 },
    session_bank: {
      max_entries: 16,
      total_nbytes: 0,
      last_miss_reason: null,
      prefixes: [],
      eviction_log: [],
    },
    mem: {
      active_memory_bytes: 1024,
      cache_memory_bytes: 512,
      peak_memory_bytes: 2048,
      active_memory_gib: 0.001,
      cache_memory_gib: 0.0005,
      peak_memory_gib: 0.002,
    },
    thermal: null,
    thermal_when_s: 0,
    settings: {
      profile: "sustained",
      speculation: "auto",
      depth: 3,
      compute_mode: "lossless",
      kv_quant: "off",
      reasoning_effort: "medium",
    },
    machine: {
      model: "Mac",
      chip: "M4",
      unified_memory_bytes: 64 * 1024 ** 3,
    },
    uptime_s: 10,
    ...overrides,
  };
}

describe("dashboard rows=changed stream handling (#792)", () => {
  test("requests rows=changed on the SSE metrics stream", () => {
    expect(METRICS_STREAM_URL).toBe("/v1/mtplx/metrics/stream?rows=changed");
  });

  test("preserves held latest and recent rows when rows_unchanged is true", () => {
    const r1 = row("req-1", 80);
    const r2 = row("req-2", 95);
    const lean = makeSnapshot({
      ts: 1005,
      uptime_s: 15,
      latest: null,
      recent: [],
      rows_unchanged: true,
    });

    const merged = mergeSnapshotRows({ latest: r2, recent: [r1, r2] }, lean);
    expect(merged.latest).toEqual(r2);
    expect(merged.recent).toEqual([r1, r2]);
    expect(merged.snapshot.latest).toEqual(r2);
    expect(merged.snapshot.recent).toEqual([r1, r2]);
    expect(merged.snapshot.uptime_s).toBe(15);
  });

  test("replaces held rows on full snapshots (including empty history)", () => {
    const r1 = row("req-1", 80);
    const r2 = row("req-2", 95);
    const full = makeSnapshot({
      ts: 1010,
      latest: r2,
      recent: [r1, r2],
    });
    const merged = mergeSnapshotRows({ latest: r1, recent: [r1] }, full);
    expect(merged.latest).toEqual(r2);
    expect(merged.recent).toEqual([r1, r2]);

    const cleared = makeSnapshot({ ts: 1020, latest: null, recent: [] });
    const clearedMerged = mergeSnapshotRows({ latest: r2, recent: [r1, r2] }, cleared);
    expect(clearedMerged.latest).toBeNull();
    expect(clearedMerged.recent).toEqual([]);
  });

  test("applySnapshot preserves rows across unchanged ticks and completed events", () => {
    const r1 = row("req-1", 80);
    const r2 = row("req-2", 110);
    useDashboardStore.setState({
      snapshot: null,
      latest: null,
      recent: [],
      pauseStream: false,
    });

    useDashboardStore.getState().applySnapshot(
      makeSnapshot({ ts: 100, uptime_s: 10, latest: r1, recent: [r1] }),
    );
    expect(useDashboardStore.getState().latest).toEqual(r1);
    expect(useDashboardStore.getState().recent).toEqual([r1]);

    // A completed SSE event advances latest before the next full snapshot.
    useDashboardStore.getState().applyEvent({
      kind: "completed",
      when_s: 101,
      envelope: r2,
    });
    expect(useDashboardStore.getState().latest).toEqual(r2);

    // An unchanged snapshot keeps both the advanced latest and held recent rows
    // while still updating live metrics like uptime_s.
    useDashboardStore.getState().applySnapshot(
      makeSnapshot({
        ts: 102,
        uptime_s: 12,
        latest: null,
        recent: [],
        rows_unchanged: true,
      }),
    );
    const state = useDashboardStore.getState();
    expect(state.uptimeS).toBe(12);
    expect(state.latest).toEqual(r2);
    expect(state.recent).toEqual([r1]);
    expect(state.snapshot?.latest).toEqual(r2);
    expect(state.snapshot?.recent).toEqual([r1]);
  });
});
