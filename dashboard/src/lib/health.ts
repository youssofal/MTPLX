import { useEffect, useState } from "react";

// The engine's `/health`, read the way the app's HealthPayload reads it:
// every field optional, an unexpected type reads as "not said". The panel
// proxies `/health` to the engine while the daemon runs, so the web sees
// exactly what the app sees.

export type SModeRuntimeHealth = {
  mode?: string | null;
  smode_supported?: boolean | null;
  smode_unavailable_reason?: string | null;
  speculation_active?: string | null;
  attention_quant_active?: string | null;
  kv_quant_active?: string | null;
  ngram_table_active?: string | null;
  block_size?: number | null;
  depth_candidates?: number[] | null;
  active_block_width?: number | null;
};

export type RuntimeReceiptPayload = {
  engine_active?: boolean | null;
  engine_version?: string | null;
  engine_api_version?: number | null;
  compute_mode?: string | null;
  active_routes?: string[] | null;
  phase_operators?: Array<{
    backend?: string | null;
    operator_id?: string | null;
  }> | null;
  native_round_pct?: number | null;
  total_rounds?: number | null;
  energy_source?: string | null;
  energy_joules?: number | null;
  prefill_native_pct?: number | null;
  prefill_total_steps?: number | null;
  draft_native_pct?: number | null;
  draft_total_rounds?: number | null;
  verify_native_pct?: number | null;
  verify_total_rounds?: number | null;
  decline_counters?: Record<string, number> | null;
  smode_runtime?: SModeRuntimeHealth | null;
};

export type EngineHealth = {
  ok?: boolean;
  model?: string | null;
  model_path?: string | null;
  generation_mode?: string | null;
  mtp_enabled?: boolean;
  context_window?: number | null;
  fan_mode?: string | null;
  chip?: string | null;
  machine_model?: string | null;
  unified_memory_bytes?: number | null;
  thermal_pressure?: { level?: string | null } | null;
  metal_memory_caps?: { applied?: boolean; memory_limit_bytes?: number | null } | null;
  expert_stream?: { value?: { bytes_on_ssd?: number | null } | null } | null;
  runtime_receipt?: RuntimeReceiptPayload | null;
  native_engine_active?: boolean | null;
  native_engine_version?: string | null;
  native_engine_api?: number | null;
  native_api?: number | null;
  native_engine_reason?: string | null;
  native_engine?: {
    active?: boolean | null;
    api?: number | null;
    active_routes?: string[] | null;
    sites?: Record<string, unknown> | null;
  } | null;
  active_v3_routes?: string[] | null;
  native_round_pct?: number | null;
  prefill_native_pct?: number | null;
  prefill_total_steps?: number | null;
  draft_native_pct?: number | null;
  draft_total_rounds?: number | null;
  verify_native_pct?: number | null;
  verify_total_rounds?: number | null;
  decline_counters?: Record<string, number> | null;
  smode_runtime?: SModeRuntimeHealth | null;
  compute_mode?: string | null;
  energy_source?: string | null;
  energy_joules?: number | null;
  startup?: { warmup?: { background?: unknown } | null } | null;
};

// MTPLXFanMode.normalized: any stored or wire string as a tier; anything
// unknown reads Smart, the retired Overdrive reads Max.
export type FanMode = "default" | "smart" | "max";

export function fanModeNormalized(raw?: string | null): FanMode {
  const v = (raw ?? "").trim().toLowerCase();
  if (["auto", "apple", "apple-default", "system", "off", "default"].includes(v)) return "default";
  if (["max", "maximum", "performance", "sustained-max", "overdrive"].includes(v)) return "max";
  if (["smart", "request", "request-scoped"].includes(v)) return "smart";
  return "smart";
}

export function fanModeTitle(t: (s: string) => string, mode: FanMode): string {
  if (mode === "default") return t("Default");
  if (mode === "smart") return t("Smart");
  return t("Max");
}

export function fanModeHelp(t: (s: string) => string, mode: FanMode): string {
  if (mode === "default") return t("Apple's fan curve owns idle and generation.");
  if (mode === "smart") {
    return t("Fans stay quiet on short turns, ramp gently as heat builds, then return to auto.");
  }
  return t("Fans pin to verified max until you change mode or stop.");
}

// ThermalPressureWording.label: macOS thermal pressure in the app's words.
export function thermalStateLabel(t: (s: string) => string, level?: string | null): string | null {
  switch ((level ?? "").trim().toLowerCase()) {
    case "nominal": return t("Nominal");
    case "moderate": return t("Moderate");
    case "heavy": return t("Heavy (throttling)");
    case "trapping": return t("Trapping (throttling)");
    case "sleeping": return t("Critical (throttling)");
    default: return null;
  }
}

export function isThrottling(level?: string | null): boolean {
  return ["heavy", "trapping", "sleeping"].includes((level ?? "").trim().toLowerCase());
}

// Poll `/health` while it matters (the app polls the daemon constantly and
// SystemTab re-reads thermal state every 2 s while open). A failed poll keeps
// the last good reading; the panel answers 503 while the engine is down.
export function useEngineHealth(enabled: boolean, intervalMs = 2500): EngineHealth | null {
  const [health, setHealth] = useState<EngineHealth | null>(null);
  useEffect(() => {
    if (!enabled) return;
    let alive = true;
    let timer = 0;
    const tick = async () => {
      try {
        const res = await fetch("/health", { cache: "no-store" });
        if (res.ok) {
          const data = (await res.json()) as EngineHealth;
          if (alive) setHealth(data);
        }
      } catch {
        // Engine restarting or panel mid-handoff: keep the last reading.
      }
      if (alive) timer = window.setTimeout(tick, intervalMs);
    };
    void tick();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [enabled, intervalMs]);
  return health;
}