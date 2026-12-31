import type { EngineHealth } from "./health";

// RuntimeReceiptReadout (RuntimeReceiptViews.swift): what the runtime receipt
// shows, worked out from `/health`. Kept apart from the view so every figure
// and word can be checked without drawing. A stage that has run nothing has
// no percentage and reads "--"; it never reads 100.

export type ReceiptStage = {
  id: string;
  label: string;
  value: string;
  fraction: number | null;
  isShort: boolean;
};

export type ReceiptFallback = { reason: string; count: string };
export type ReceiptSetting = { label: string; value: string };

export type ReceiptReadout = {
  nativeEngineActive: boolean;
  engineFallback: { reason: string } | null;
  engineVersion: string | null;
  stages: ReceiptStage[];
  fallbacks: ReceiptFallback[];
  moreFallbacks: number;
  gettingReady: string | null;
  firstTimeRounds: string | null;
  settings: ReceiptSetting[];
  energy: string | null;
  energyPerToken: string | null;
};

// Below this a measured stage is drawn as falling short.
const FULLY_NATIVE_FLOOR = 99.0;
const REQUIRED_V3_NATIVE_API = 2;

// HealthPayload.firstTimeReasons: why a round ran outside the compiled engine
// when nothing is wrong.
const FIRST_TIME_REASONS = new Set(["request_start", "warming", "key_new", "recording", "verifying"]);

function finiteNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

// DeclineCounters.ranked: fallbacks that happened at least once, most
// frequent first; ties in name order so the list holds still between polls.
function rankedDeclines(counters?: Record<string, number> | null): Array<[string, number]> {
  return Object.entries(counters ?? {})
    .filter(([, count]) => typeof count === "number" && count > 0)
    .sort((a, b) => (a[1] !== b[1] ? b[1] - a[1] : a[0] < b[0] ? -1 : 1)) as Array<[string, number]>;
}

type Coverage = {
  prefillNativePct: number | null;
  draftNativePct: number | null;
  verifyNativePct: number | null;
  reportsRounds: boolean;
  nativeRoundPct: number | null;
  steps: number;
  missed: number;
};

// NativeStageCoverage: the engine's rule, so the app and `/health` read the
// same. On a drafting lane a verify share with no draft round measured says
// nothing about the round and is nil too.
function nativeStageCoverage(health: EngineHealth, receipts: boolean, draftsTokens: boolean): Coverage {
  const receipt = health.runtime_receipt ?? null;
  const pick = (key: "prefill_native_pct" | "draft_native_pct" | "verify_native_pct"): number | null => {
    const fromReceipt = receipts ? finiteNumber(receipt?.[key]) : null;
    return fromReceipt ?? finiteNumber(health[key]);
  };
  const prefillTotal = receipts ? finiteNumber(receipt?.prefill_total_steps) : null;
  const draftTotal = receipts ? finiteNumber(receipt?.draft_total_rounds) : null;
  const verifyTotal = receipts ? finiteNumber(receipt?.verify_total_rounds) : null;
  const measured = (pct: number | null, total: number | null): number | null =>
    pct !== null && total !== null && total > 0 ? pct : null;
  const prefill = measured(pick("prefill_native_pct"), prefillTotal);
  const draft = measured(pick("draft_native_pct"), draftTotal);
  const verify = measured(pick("verify_native_pct"), verifyTotal);
  const reportsRounds = draftTotal !== null || verifyTotal !== null;
  const stages: Array<[number | null, number]> = [
    [prefill, prefillTotal ?? 0],
    [draft, draftTotal ?? 0],
    [verify, verifyTotal ?? 0],
  ];
  const steps = stages.reduce((sum, s) => sum + s[1], 0);
  const missed = stages.reduce((sum, s) => sum + Math.round(s[1] * (1 - (s[0] ?? 100) / 100)), 0);
  let nativeRoundPct: number | null;
  if ((draftTotal ?? 0) > 0 && (verifyTotal ?? 0) > 0) {
    nativeRoundPct = draft !== null && verify !== null ? Math.min(draft, verify) : null;
  } else {
    nativeRoundPct = draftsTokens ? null : verify;
  }
  return { prefillNativePct: prefill, draftNativePct: draft, verifyNativePct: verify, reportsRounds, nativeRoundPct, steps, missed };
}

// "98.4%" for a measured stage, "--" for one that has run nothing.
function stageText(pct: number | null): string {
  if (pct === null || !Number.isFinite(pct)) return "--";
  return `${pct.toFixed(1)}%`;
}

function trimOrNil(raw?: string | null): string | null {
  const trimmed = (raw ?? "").trim();
  return trimmed.length > 0 ? trimmed : null;
}

export function receiptReadout(
  health: EngineHealth,
  joulesPerToken: number | null | undefined,
  t: (s: string) => string,
): ReceiptReadout {
  const receipt = health.runtime_receipt ?? null;
  const receipts = receipt !== null;

  // effectiveNativeEngineActive: the strict live gate for the V3 badge.
  let nativeEngineActive: boolean;
  if (receipt?.engine_active === false || health.native_engine_active === false || health.native_engine?.active === false) {
    nativeEngineActive = false;
  } else {
    const reportedActive =
      receipt?.engine_active === true || health.native_engine_active === true || health.native_engine?.active === true;
    const api = receipt?.engine_api_version ?? health.native_engine_api ?? health.native_api ?? health.native_engine?.api ?? null;
    // effectiveActiveV3Routes: explicit route lists, native phase operators,
    // registered native_engine sites.
    const seen = new Set<string>();
    const routes: string[] = [];
    const appendRoute = (raw?: string | null) => {
      const trimmed = trimOrNil(raw);
      if (trimmed && !seen.has(trimmed)) {
        seen.add(trimmed);
        routes.push(trimmed);
      }
    };
    (health.active_v3_routes ?? []).forEach(appendRoute);
    (receipt?.active_routes ?? []).forEach(appendRoute);
    for (const op of receipt?.phase_operators ?? []) {
      const backend = (op.backend ?? "").trim().toLowerCase();
      if (["mlx", "mlx_fallback", "fallback", "cpu"].includes(backend)) continue;
      const opID = trimOrNil(op.operator_id);
      if (opID) appendRoute(opID);
      else if (backend) appendRoute(op.backend);
    }
    for (const route of health.native_engine?.active_routes ?? []) appendRoute(route);
    // `native_engine.sites` is what the engine could serve, not serving: it
    // still counts as an active route here exactly like the app does.
    const sites = health.native_engine?.sites;
    if (sites) Object.keys(sites).sort().forEach(appendRoute);
    nativeEngineActive = reportedActive && api === REQUIRED_V3_NATIVE_API && routes.length > 0;
  }

  // NativeEngineFallbackNotice.from: the compiled engine did not load.
  let engineFallback: { reason: string } | null = null;
  if (health.native_engine_active === false) {
    const reason = (health.native_engine_reason ?? "").trim();
    if (!reason.startsWith("switched off") && !reason.startsWith("shadow mode")) {
      engineFallback = { reason };
    }
  }

  const versionRaw = trimOrNil(receipt?.engine_version ?? health.native_engine_version);
  const engineVersion = versionRaw !== null && versionRaw !== "0.0.0" ? versionRaw : null;

  // effectiveSModeRuntime: the receipt's statement first.
  const runtime = receipt?.smode_runtime ?? health.smode_runtime ?? null;
  // draftsTokens: the daemon's own statement first, else mode + MTP head.
  const draftsTokens = runtime?.speculation_active
    ? runtime.speculation_active.toLowerCase() !== "off"
    : (health.generation_mode ?? "").toLowerCase() !== "ar" && health.mtp_enabled === true;

  const coverage = nativeStageCoverage(health, receipts, draftsTokens);
  const declines = rankedDeclines(receipt?.decline_counters ?? health.decline_counters);

  // First-time rounds: a start needs a few dozen; more than that, and more
  // than one step in twenty, is not the first time.
  const first = declines.reduce((sum, [reason, count]) => (FIRST_TIME_REASONS.has(reason) ? sum + count : sum), 0);
  const once = first > 0 && first <= Math.max(60, Math.round(coverage.steps / 20));
  const firstTimeRounds = once ? first.toLocaleString("en-US") : null;

  // preparation: sizes recorded ahead after a start (startup.warmup.background).
  let gettingReady: string | null = null;
  const background = (health.startup?.warmup?.background ?? null) as {
    state?: string;
    steps?: Array<{ kind?: string; state?: string }> | null;
  } | null;
  if (background && ["pending", "running"].includes(background.state ?? "") && Array.isArray(background.steps)) {
    const states = background.steps
      .filter((step) => step.kind !== "ladder")
      .map((step) => step.state ?? "")
      .filter((s) => s.length > 0);
    const open = states.filter((s) => ["pending", "waiting_idle", "running", "yielded"].includes(s)).length;
    if (open > 0) {
      gettingReady = t("%@ of %@").replace("%@", String(states.length - open)).replace("%@", String(states.length));
    }
  }

  const explained = once && coverage.missed <= first;
  const stage = (id: string, label: string, pct: number | null): ReceiptStage => ({
    id,
    label,
    value: stageText(pct),
    fraction: pct !== null ? Math.max(0, Math.min(1, pct / 100)) : null,
    isShort: pct !== null && pct < FULLY_NATIVE_FLOOR && !explained,
  });
  const effectiveNativeRoundPct = coverage.reportsRounds
    ? coverage.nativeRoundPct
    : (receipt?.total_rounds ?? 0) > 0
      ? receipt?.native_round_pct ?? health.native_round_pct ?? null
      : null;
  const stages: ReceiptStage[] = [
    stage("native-rounds", t("Native Rounds"), effectiveNativeRoundPct),
    stage("prefill", t("Prefill"), coverage.prefillNativePct),
    stage("draft", t("Draft"), coverage.draftNativePct),
    stage("verify", t("Verify"), coverage.verifyNativePct),
  ];

  const ranked = declines.filter(([reason]) => !(once && FIRST_TIME_REASONS.has(reason)));
  const fallbacks: ReceiptFallback[] = ranked.slice(0, 4).map(([reason, count]) => ({
    reason,
    count: count.toLocaleString("en-US"),
  }));
  const moreFallbacks = Math.max(0, ranked.length - 4);

  const settings: ReceiptSetting[] = [{ label: t("Mode"), value: computeModeLabel(health, t) }];
  const add = (label: string, raw?: string | null) => {
    const trimmed = trimOrNil(raw);
    if (trimmed) settings.push({ label, value: trimmed });
  };
  add(t("Speculation"), runtime?.speculation_active);
  add(t("Attention quant"), runtime?.attention_quant_active);
  add(t("KV cache quant"), runtime?.kv_quant_active);
  add(t("N-Gram Table"), runtime?.ngram_table_active);

  const energySourceRaw = (receipt?.energy_source ?? health.energy_source ?? "unavailable").trim().toLowerCase();
  const energySource = energySourceRaw.length > 0 ? energySourceRaw : "unavailable";
  const energyJoules =
    energySource !== "unavailable" ? finiteNumber(receipt?.energy_joules ?? health.energy_joules) : null;
  const energy = energyJoules !== null ? `${energyJoules.toFixed(2)} J (${energySource.toUpperCase()})` : null;
  const perToken = finiteNumber(joulesPerToken);
  const energyPerToken = perToken !== null ? `${perToken.toFixed(3)} J/tok` : null;

  return {
    nativeEngineActive,
    engineFallback,
    engineVersion,
    stages,
    fallbacks,
    moreFallbacks,
    gettingReady,
    firstTimeRounds,
    settings,
    energy,
    energyPerToken,
  };
}

// The daemon's live compute mode: the receipt's statement first. Unknown or
// missing reads Default, like MTPLXComputeMode.normalized.
export function computeModeLabel(health: EngineHealth, t: (s: string) => string): string {
  const receipt = health.runtime_receipt;
  if (receipt?.smode_runtime?.smode_supported === false) return t("Default");
  const v = (receipt?.compute_mode ?? health.compute_mode ?? "").trim().toLowerCase().replace(/-/g, "_");
  const sMode = ["smode_std", "smode_standard", "standard", "std", "s_mode", "smode",
    "shit_mode", "shitmode", "smode_extreme", "extreme"].includes(v);
  return sMode ? t("S-Mode") : t("Default");
}