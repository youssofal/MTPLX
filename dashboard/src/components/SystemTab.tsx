import { useEffect, useRef } from "react";
import { AlignLeft, Cpu, Fan, GitBranch, MemoryStick, Scissors, TriangleAlert } from "lucide-react";
import { AppCard, ChromeTag, MetricRow, Pill, SmallButton, StackedBar, StatTile, V3Badge, type StackedSegment } from "./app-ui";
import {
  fanModeHelp,
  fanModeNormalized,
  fanModeTitle,
  isThrottling,
  thermalStateLabel,
  useEngineHealth,
  type EngineHealth,
  type FanMode,
} from "../lib/health";
import { receiptReadout } from "../lib/receipt";
import { fill, fmt } from "../lib/format";
import { useText } from "../lib/language";
import { useDashboardStore } from "../state/store";
import type { ThermalFan } from "../lib/types";

// SystemTab.swift, ported card for card: hardware on top, the runtime
// receipt, memory against the engine's own limit, memory detail, cooling,
// and the fan rings. Both memory surfaces answer the same question - is
// this machine happy?

const GB = 1024 * 1024 * 1024;

function tint(opacity: number, base = "var(--mtplx-type-body)"): string {
  return `color-mix(in srgb, ${base} ${Math.round(opacity * 100)}%, transparent)`;
}

// MARK: - FanRing

// FanRing (SystemTab.swift): circular gauge, actual vs target RPM against
// the fan's max capacity. Canvas draws the arcs (track 270°, value arc,
// target tick); the center readout is DOM so the chrome gradient text and
// the numeric transition stay crisp.
function FanRing({
  label,
  actualRpm,
  targetRpm,
  minRpm,
  maxRpm,
  mode,
  t,
}: {
  label: string;
  actualRpm?: number | null;
  targetRpm?: number | null;
  minRpm?: number | null;
  maxRpm?: number | null;
  mode?: string | null;
  t: (s: string) => string;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animatedRef = useRef(0);
  const theme = useDashboardStore((s) => s.theme);

  const actual = actualRpm ?? 0;
  const target = targetRpm ?? 0;
  const maxR = maxRpm ?? Math.max(1, actual, target);
  const ratio = maxR > 0 ? Math.min(1, actual / maxR) : 0;
  const targetRatio = maxR > 0 ? Math.min(1, target / maxR) : 0;
  const verifiedMax = ratio >= 0.9;
  const success = "var(--mtplx-success)";
  const warning = "var(--mtplx-warning)";

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const context = canvas.getContext("2d");
    if (!context) return;
    const dpr = window.devicePixelRatio || 1;
    const size = 160;
    canvas.width = size * dpr;
    canvas.height = size * dpr;

    const varColor = (name: string): string =>
      getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#888";

    const draw = (animated: number) => {
      context.save();
      context.scale(dpr, dpr);
      context.clearRect(0, 0, size, size);
      const center = size / 2;
      const radius = size / 2 - 8;
      const lineWidth = Math.max(10, radius * 0.14);
      const start = (135 * Math.PI) / 180;

      // Track: 135° around 270° to 45°, round caps, separator.
      context.beginPath();
      context.arc(center, center, radius, start, start + (270 * Math.PI) / 180);
      context.strokeStyle = varColor("--mtplx-separator-strong");
      context.lineWidth = lineWidth;
      context.lineCap = "round";
      context.stroke();

      const sweep = (270 * Math.PI) / 180 * animated;
      if (sweep > 0) {
        context.beginPath();
        context.arc(center, center, radius, start, start + sweep);
        context.strokeStyle = verifiedMax ? success : warning;
        context.lineWidth = lineWidth;
        context.lineCap = "round";
        context.stroke();
      }

      // Target tick across the band, accent steel.
      if (targetRatio > 0 && targetRatio <= 1) {
        const rad = ((135 + 270 * targetRatio) * Math.PI) / 180;
        const innerR = radius - lineWidth / 2 - 2;
        const outerR = radius + lineWidth / 2 + 2;
        context.beginPath();
        context.moveTo(center + innerR * Math.cos(rad), center + innerR * Math.sin(rad));
        context.lineTo(center + outerR * Math.cos(rad), center + outerR * Math.sin(rad));
        context.strokeStyle = varColor("--mtplx-type-hi");
        context.lineWidth = 2;
        context.lineCap = "round";
        context.stroke();
      }
      context.restore();
    };

    // easeOut 0.35 s toward the new ratio, like the app's withAnimation.
    const from = animatedRef.current;
    const startedAt = performance.now();
    let raf = 0;
    const step = (now: number) => {
      const k = Math.min(1, (now - startedAt) / 350);
      const eased = 1 - Math.pow(1 - k, 3);
      animatedRef.current = from + (ratio - from) * eased;
      draw(animatedRef.current);
      if (k < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [ratio, targetRatio, verifiedMax, success, warning, theme]);

  return (
    <div className="fan-ring">
      <div className="fan-ring-canvas">
        <canvas ref={canvasRef} style={{ width: 160, height: 160 }} aria-hidden="true" />
        <div className="fan-ring-center">
          <b className="fan-ring-rpm chrome-text">{fmt.integer(actualRpm)}</b>
          <span className="fan-ring-unit">{t("rpm")}</span>
          {mode ? (
            <span className="fan-ring-mode" style={{ color: verifiedMax ? "var(--mtplx-success)" : tint(0.7) }}>
              {mode.toUpperCase()}
            </span>
          ) : null}
        </div>
      </div>
      <div className="fan-ring-foot">
        <b>{label}</b>
        {targetRpm != null ? <small>{fill(t("target %@ rpm"), [fmt.integer(targetRpm)])}</small> : null}
        {minRpm != null && maxRpm != null && minRpm < maxRpm ? (
          <small>{t("range %lld–%lld").replace("%lld", String(minRpm)).replace("%lld", String(maxRpm))}</small>
        ) : maxRpm != null && maxRpm > 0 ? (
          <small>{fill(t("max %@ rpm"), [fmt.integer(maxRpm)])}</small>
        ) : null}
      </div>
    </div>
  );
}

// MARK: - RuntimeReceiptHUD

function RuntimeReceiptHUD({ health, joulesPerToken }: { health: EngineHealth; joulesPerToken: number | null | undefined }) {
  const t = useText();
  const readout = receiptReadout(health, joulesPerToken, t);
  return (
    <AppCard
      title={t("Runtime Receipt")}
      trailing={
        <span className="receipt-headline">
          {readout.engineVersion ? <small>v{readout.engineVersion}</small> : null}
          {readout.nativeEngineActive ? (
            <V3Badge title={t("MTPLX's Metal engine serves this model on this Mac.")} />
          ) : (
            <ChromeTag text={t("MLX Fallback")} tint="var(--mtplx-warning)" />
          )}
        </span>
      }
    >
      {readout.engineFallback ? (
        <div className="fallback-banner">
          <TriangleAlert size={18} strokeWidth={2.2} style={{ color: "var(--mtplx-warning)", flex: "0 0 auto" }} />
          <div>
            <b>{t("Running without the Metal engine")}</b>
            <p>
              {t("MTPLX's Metal engine did not load, so this model is running on the slower MLX path. Stop and start MTPLX once to repair the runtime. If this notice stays, the engine does not support this Mac yet.")}
              {readout.engineFallback.reason.trim()
                ? " " + fill(t("Reason: %@"), [
                    readout.engineFallback.reason.trim().slice(0, 200) +
                      (readout.engineFallback.reason.trim().length > 200 ? "…" : ""),
                  ])
                : ""}
            </p>
          </div>
        </div>
      ) : null}
      <div className="receipt-stages">
        {readout.stages.map((stage) => (
          <div className="receipt-stage" key={stage.id}>
            <span className="receipt-stage-label">{stage.label.toUpperCase()}</span>
            <b
              className="receipt-stage-value"
              style={{ color: stage.fraction === null ? "var(--mtplx-type-tertiary)" : stage.isShort ? "var(--mtplx-warning)" : "var(--mtplx-type-hi)" }}
            >
              {stage.value}
            </b>
            <div className="receipt-stage-bar">
              {stage.fraction !== null ? (
                <i
                  style={{
                    width: `${Math.max(3, stage.fraction * 100)}%`,
                    background: stage.isShort ? "var(--mtplx-warning)" : "var(--mtplx-accent-chrome)",
                  }}
                />
              ) : null}
            </div>
          </div>
        ))}
      </div>
      {readout.fallbacks.length > 0 ? (
        <div className="receipt-fallbacks">
          <header>{t("Fallbacks").toUpperCase()}</header>
          {readout.fallbacks.map((fallback) => (
            <div className="fallback-row" key={fallback.reason}>
              <span title={fallback.reason}>{fallback.reason}</span>
              <b>{fallback.count}</b>
            </div>
          ))}
          {readout.moreFallbacks > 0 ? (
            <small className="receipt-more">{t("and %lld more").replace("%lld", String(readout.moreFallbacks))}</small>
          ) : null}
        </div>
      ) : null}
      <div className="receipt-facts">
        {readout.settings.map((setting) => (
          <div className="receipt-fact" key={setting.label}>
            <span>{setting.label.toUpperCase()}</span>
            <b>{setting.value}</b>
          </div>
        ))}
        {readout.energy ? (
          <div className="receipt-fact">
            <span>{t("SoC energy since the start").toUpperCase()}</span>
            <b>{readout.energy}</b>
          </div>
        ) : null}
        {readout.energyPerToken ? (
          <div className="receipt-fact" title={t("What the whole chip used while it worked on your answers, reading the prompts included, for each token it wrote since the start.")}>
            <span>{t("Energy per token").toUpperCase()}</span>
            <b>{readout.energyPerToken}</b>
          </div>
        ) : null}
        {readout.gettingReady ? (
          <div className="receipt-fact" title={t("After a start, MTPLX runs the first rounds of each chat length and each number of agents slowly once, to record and check them. In quiet moments it does this ahead of time.")}>
            <span>{t("Getting ready").toUpperCase()}</span>
            <b>{readout.gettingReady}</b>
          </div>
        ) : null}
        {readout.firstTimeRounds ? (
          <div className="receipt-fact" title={t("After a start, MTPLX runs the first rounds of each chat length and each number of agents slowly once, to record and check them. In quiet moments it does this ahead of time.")}>
            <span>{t("First-time rounds").toUpperCase()}</span>
            <b>{readout.firstTimeRounds}</b>
          </div>
        ) : null}
      </div>
    </AppCard>
  );
}

// MARK: - SystemTab

export function SystemTab({ onOpenSettings }: { onOpenSettings?: () => void }) {
  const t = useText();
  const snapshot = useDashboardStore((s) => s.snapshot);
  const machine = useDashboardStore((s) => s.machine);
  const mem = useDashboardStore((s) => s.mem);
  const thermal = useDashboardStore((s) => s.thermal);
  const health = useEngineHealth(true);

  const chip = machine?.chip ?? health?.chip ?? null;
  const machineModel = machine?.machine_model ?? health?.machine_model ?? null;
  const unified = machine?.unified_memory_bytes ?? health?.unified_memory_bytes ?? null;

  // EngineMemoryReading (Readouts.swift): the guard's line - MLX's account
  // plus the host memory it charges, against the Metal limit the engine
  // plans within.
  const active = Math.max(0, Number(mem?.active_memory_bytes ?? 0));
  const pool = Math.max(0, Number(mem?.cache_memory_bytes ?? 0));
  const weightsRaw = Math.max(0, Number(mem?.model_weights_bytes ?? 0));
  const bank = Math.max(0, Number(mem?.session_bank_bytes ?? 0));
  const limitBytes = health?.metal_memory_caps?.memory_limit_bytes ?? snapshot?.memory_plan?.usable_bytes ?? null;
  const mlxBytes = active + pool;
  const allocatorFraction = Number(snapshot?.allocator_fraction ?? 0);
  const guardBytes =
    Number.isFinite(allocatorFraction) && allocatorFraction > 0 && limitBytes
      ? Math.round(allocatorFraction * limitBytes)
      : null;
  const engineReading =
    mem?.ok && limitBytes && limitBytes > 0 && mlxBytes > 0
      ? {
          limitBytes,
          usedBytes: Math.max(guardBytes ?? 0, mlxBytes),
          mlxBytes,
          roomBytes: limitBytes - Math.max(guardBytes ?? 0, mlxBytes),
          chargedOutsideMLXBytes: Math.max(0, Math.max(guardBytes ?? 0, mlxBytes) - mlxBytes),
          fraction: Math.max(guardBytes ?? 0, mlxBytes) / limitBytes,
        }
      : null;
  const peak = Math.max(0, Number(mem?.peak_memory_bytes ?? 0));
  const pressureLevel = Number(snapshot?.memory_pressure_level ?? 0);
  const guardTrimming = (snapshot?.memory_guard_events ?? []).some((event) => {
    const didShed = (event.bank_entries_evicted ?? 0) > 0 || event.action === "allocation_failure_shed";
    const ts = Number(event.ts ?? 0);
    return didShed && ts > 0 && Date.now() / 1000 - ts <= 120;
  });
  const bytesOnSSD = Number(health?.expert_stream?.value?.bytes_on_ssd ?? 0);

  const activeFanMode: FanMode = fanModeNormalized(
    health?.fan_mode ?? (thermal?.fans.length ? thermal.fans[0]?.mode : null),
  );

  const memorySegment = (label: string, bytes: number, color: string): StackedSegment => ({
    label,
    value: bytes,
    tint: color,
    valueLabel: fmt.gigabytes(bytes),
  });
  const peakLegend: StackedSegment[] = peak > 0
    ? [{ label: t("Peak"), value: 0, tint: "var(--mtplx-danger)", valueLabel: fmt.gigabytes(peak) }]
    : [];
  const ssdLegend: StackedSegment[] = bytesOnSSD > 0
    ? [memorySegment(t("On the SSD"), bytesOnSSD, "var(--mtplx-separator-strong)")]
    : [];

  return (
    <div className="system-col">
      {/* Hardware */}
      <AppCard title={t("Hardware")}>
        <div className="hardware-tiles">
          <StatTile
            label={chip === null ? t("Mac model") : t("Chip")}
            value={chip ?? machineModel ?? t("Apple Silicon")}
            icon={<Cpu size={12} strokeWidth={2} />}
            caption={chip === null ? undefined : machineModel ?? undefined}
          />
          <i className="v-divider" aria-hidden="true" />
          <StatTile
            label={t("Unified Memory")}
            value={fmt.gigabytes(unified)}
            icon={<MemoryStick size={12} strokeWidth={2} />}
            tint="var(--mtplx-type-hi)"
          />
          {health ? (
            <>
              <i className="v-divider" aria-hidden="true" />
              <StatTile
                label={t("Context window")}
                value={fmt.integer(health.context_window ?? snapshot?.context_window ?? null)}
                unit="tok"
                icon={<AlignLeft size={12} strokeWidth={2} />}
              />
              <i className="v-divider" aria-hidden="true" />
              <StatTile
                label={t("Generation")}
                value={(health.generation_mode ?? "").toUpperCase()}
                icon={<GitBranch size={12} strokeWidth={2} />}
                tint={health.mtp_enabled ? "var(--mtplx-success)" : "var(--mtplx-type-body)"}
              />
            </>
          ) : null}
        </div>
      </AppCard>

      {/* Runtime Receipt */}
      {health ? (
        <RuntimeReceiptHUD health={health} joulesPerToken={snapshot?.lifetime?.joules_per_token ?? null} />
      ) : null}

      {/* Memory against the engine's limit */}
      <AppCard
        title={t("Memory")}
        subtitle={t("What MTPLX holds, against the limit its memory guard works to.")}
      >
        {mem?.ok && engineReading ? (
          <MemoryEngineBar
            t={t}
            active={active}
            pool={pool}
            weights={Math.min(weightsRaw, active)}
            bank={bank}
            used={engineReading.usedBytes}
            limit={engineReading.limitBytes}
            room={engineReading.roomBytes}
            outside={engineReading.chargedOutsideMLXBytes}
            pressureLevel={pressureLevel}
            guardTrimming={guardTrimming}
            memorySegment={memorySegment}
            peakLegend={peakLegend}
            ssdLegend={ssdLegend}
          />
        ) : mem?.ok && unified && unified > 0 ? (
          <MemoryUnifiedBar
            t={t}
            active={active}
            cache={pool}
            weights={Math.min(weightsRaw, active)}
            bank={bank}
            unified={unified}
            memorySegment={memorySegment}
            peakLegend={peakLegend}
          />
        ) : mem && !mem.ok ? (
          <p className="muted-text">{mem.error ?? t("Memory snapshot unavailable.")}</p>
        ) : (
          <p className="muted-text">{t("Memory stats appear once the model loads.")}</p>
        )}
      </AppCard>

      {/* Memory Detail */}
      <AppCard title={t("Memory Detail")}>
        <div className="memory-detail">
          {weightsRaw > 0 ? (
            <>
              <MetricRow label={t("Model weights")} value={fmt.bytes(mem?.model_weights_bytes)} />
              <MetricRow label={t("Session cache (RAM)")} value={fmt.bytes(mem?.session_bank_bytes ?? 0)} />
              <MetricRow label={t("Generation working set")} value={fmt.bytes(mem?.generation_working_bytes ?? 0)} />
            </>
          ) : null}
          {(snapshot?.memory_plan?.ngram_table_streamed_bytes ?? 0) > 0 ? (
            <MetricRow label={t("N-gram table (streamed from SSD)")} value={fmt.bytes(snapshot?.memory_plan?.ngram_table_streamed_bytes)} />
          ) : null}
          {snapshot?.retrieval?.enabled ? (
            <MetricRow
              label={t("Retrieval models")}
              value={(snapshot.retrieval.resident_bytes ?? 0) > 0 ? fmt.bytes(snapshot.retrieval.resident_bytes) : t("none loaded")}
            />
          ) : null}
          <MetricRow label={t("Active (total in use)")} value={fmt.bytes(mem?.active_memory_bytes)} />
          <MetricRow label={t("Reusable buffer pool")} value={fmt.bytes(mem?.cache_memory_bytes)} />
          {(mem?.phys_footprint_bytes ?? 0) > 0 ? (
            <MetricRow label={t("Process footprint (macOS)")} value={fmt.bytes(mem?.phys_footprint_bytes)} />
          ) : null}
          {mem?.host_overhang_bytes != null ? (
            <MetricRow
              label={t("Host memory outside MLX")}
              value={
                (engineReading?.chargedOutsideMLXBytes ?? 0) > 0
                  ? fill(t("%@ (%@ counted)"), [fmt.bytes(mem.host_overhang_bytes), fmt.bytes(engineReading?.chargedOutsideMLXBytes)])
                  : fmt.bytes(mem.host_overhang_bytes)
              }
            />
          ) : null}
          <MetricRow
            label={t("Peak")}
            value={fmt.bytes(mem?.peak_memory_bytes)}
            tint={peak > (unified ?? 0) * 0.85 ? "var(--mtplx-warning)" : "var(--mtplx-accent-chrome)"}
          />
          {engineReading ? (
            <MetricRow
              label={t("Memory guard reading")}
              value={fill(t("%@ (%@ of limit)"), [fmt.bytes(engineReading.usedBytes), fmt.percent(engineReading.fraction, 0)])}
              tint={engineReading.roomBytes < 0 ? "var(--mtplx-danger)" : "var(--mtplx-accent-chrome)"}
            />
          ) : null}
          {limitBytes ? (
            <>
              <MetricRow label={t("Engine memory limit")} value={fmt.bytes(limitBytes)} />
              {unified && unified > limitBytes ? (
                <MetricRow label={t("Kept for macOS and other apps")} value={fmt.bytes(unified - limitBytes)} />
              ) : null}
            </>
          ) : null}
          <MetricRow label={t("Unified total")} value={fmt.bytes(unified)} />
          {mem && !mem.ok ? (
            <MetricRow label={t("Error")} value={mem.error ?? "unknown"} tint="var(--mtplx-danger)" />
          ) : null}
        </div>
      </AppCard>

      {/* Cooling */}
      <AppCard
        title={t("Cooling")}
        trailing={
          <Pill
            text={fill(t("Fans: %@"), [fanModeTitle(t, activeFanMode)])}
            icon={<Fan size={12} strokeWidth={2} />}
            tint={
              activeFanMode === "max" ? "var(--mtplx-success)"
                : activeFanMode === "smart" ? "var(--mtplx-accent-chrome)"
                  : tint(0.75, "var(--mtplx-type-hi)")
            }
            emphasized={activeFanMode === "max"}
          />
        }
      >
        <div className="cooling-body">
          <div className="cooling-rows">
            <MetricRow
              label={t("Fan mode")}
              value={fanModeTitle(t, activeFanMode)}
              tint={
                activeFanMode === "max" ? "var(--mtplx-success)"
                  : activeFanMode === "smart" ? "var(--mtplx-accent-chrome)"
                    : tint(0.75, "var(--mtplx-type-hi)")
              }
            />
            {thermalStateLabel(t, health?.thermal_pressure?.level) ? (
              <MetricRow
                label={t("Thermal state")}
                value={thermalStateLabel(t, health?.thermal_pressure?.level)!}
                tint={isThrottling(health?.thermal_pressure?.level) ? "var(--mtplx-warning)" : "var(--mtplx-success)"}
              />
            ) : null}
            <MetricRow
              label={t("Thermal Polling")}
              value={t("Live while System is open")}
              tint={tint(0.75)}
            />
          </div>
          <p className="cooling-help">{fanModeHelp(t, activeFanMode)}</p>
          <p className="cooling-note">
            {t("Background thermal polling is off; fan mode and RPMs refresh live while System is open.")}
          </p>
          <div>
            <SmallButton onClick={onOpenSettings}>
              <Fan size={12} strokeWidth={2} />
              {t("Open Cooling settings")}
            </SmallButton>
          </div>
        </div>
      </AppCard>

      {/* Fans */}
      <AppCard title={t("Fans")}>
        {thermal && thermal.ok && thermal.fans.length > 0 ? (
          <div className="fan-rings">
            {thermal.fans.map((fan: ThermalFan, idx: number) => (
              <FanRing
                key={idx}
                label={t("Fan %lld").replace("%lld", String(idx + 1))}
                actualRpm={fan.actual_rpm ?? fan.rpm}
                targetRpm={fan.target_rpm}
                minRpm={fan.raw?.min_rpm}
                maxRpm={fan.max_capacity_rpm ?? thermal.capacity_max_rpm ?? thermal.max_rpm}
                mode={fan.mode ?? activeFanMode}
                t={t}
              />
            ))}
          </div>
        ) : thermal && !thermal.ok ? (
          <p className="muted-text">{t("Can't read fan data. The helper might be missing or doesn't have permission.")}</p>
        ) : (
          <p className="muted-text">{t("Waiting for fan data…")}</p>
        )}
      </AppCard>
    </div>
  );
}

// The bar is the engine's limit; "Room" is what is left under it. The status
// line names used vs limit and the room, and the guard pill appears while
// the guard trims the warm cache.
function MemoryEngineBar({
  t, active, pool, weights, bank, used, limit, room, outside, pressureLevel, guardTrimming,
  memorySegment, peakLegend, ssdLegend,
}: {
  t: (s: string) => string;
  active: number;
  pool: number;
  weights: number;
  bank: number;
  used: number;
  limit: number;
  room: number;
  outside: number;
  pressureLevel: number;
  guardTrimming: boolean;
  memorySegment: (label: string, bytes: number, tint: string) => StackedSegment;
  peakLegend: StackedSegment[];
  ssdLegend: StackedSegment[];
}) {
  const hasAttribution = weights > 0;
  // Derived remainder of active, so the segments always sum to it even when
  // the snapshot raced a prefill.
  const working = Math.max(0, active - weights - bank);
  // Host memory the guard counts, shown once it is a tenth of a GB.
  const showsOutside = outside >= 0.1 * GB;
  const over = Math.max(0, -room);
  const statusTint = over > 0 || pressureLevel >= 4
    ? "var(--mtplx-danger)"
    : pressureLevel >= 2 ? "var(--mtplx-warning)" : "var(--mtplx-success)";
  const segments: StackedSegment[] = [
    ...(hasAttribution
      ? [
          memorySegment(t("Model"), weights, "var(--mtplx-type-hi)"),
          memorySegment(t("Sessions"), bank, "var(--mtplx-cool-chrome)"),
          memorySegment(t("Working"), working, tint(0.75, "var(--mtplx-warning)")),
        ]
      : [memorySegment(t("Active"), active, "var(--mtplx-type-hi)")]),
    memorySegment(t("Reusable"), pool, tint(0.5)),
    ...(showsOutside ? [memorySegment(t("Host memory"), outside, tint(0.6, "var(--mtplx-danger)"))] : []),
    memorySegment(t("Room"), Math.max(0, room), tint(0.35)),
  ];
  return (
    <div className="memory-engine">
      <div className="memory-status-row">
        <i className="dot" style={{ background: statusTint }} aria-hidden="true" />
        <span className="status-text">{fill(t("%@ of the %@ limit"), [fmt.gigabytes(used), fmt.gigabytes(limit)])}</span>
        <span className={"room-text" + (over > 0 ? " over" : "")}>
          {over > 0 ? fill(t("over by %@"), [fmt.gigabytes(over)]) : fill(t("%@ room"), [fmt.gigabytes(room)])}
        </span>
        <span className="grow" />
        {guardTrimming ? (
          <Pill text={t("Guard trimming cache")} icon={<Scissors size={11} strokeWidth={2} />} tint="var(--mtplx-warning)" emphasized />
        ) : null}
      </div>
      <StackedBar
        segments={segments}
        total={Math.max(limit, used)}
        height={22}
        legendExtras={[...peakLegend, ...ssdLegend]}
      />
    </div>
  );
}

// Daemons that report no memory limit: MLX's own account against the Mac's
// RAM, the app's fallback branch.
function MemoryUnifiedBar({
  t, active, cache, weights, bank, unified, memorySegment, peakLegend,
}: {
  t: (s: string) => string;
  active: number;
  cache: number;
  weights: number;
  bank: number;
  unified: number;
  memorySegment: (label: string, bytes: number, tint: string) => StackedSegment;
  peakLegend: StackedSegment[];
}) {
  const working = Math.max(0, active - weights - bank);
  const used = active + cache;
  const headroom = Math.max(0, unified - used);
  const hasAttribution = weights > 0;
  const segments: StackedSegment[] = [
    ...(hasAttribution
      ? [
          memorySegment(t("Model"), Math.min(weights, active), "var(--mtplx-type-hi)"),
          memorySegment(t("Sessions"), bank, "var(--mtplx-cool-chrome)"),
          memorySegment(t("Working"), working, tint(0.75, "var(--mtplx-warning)")),
          memorySegment(t("Reusable"), cache, tint(0.5)),
        ]
      : [
          memorySegment(t("Active"), active, "var(--mtplx-type-hi)"),
          memorySegment(t("Cache"), cache, "var(--mtplx-cool-chrome)"),
        ]),
    memorySegment(t("Headroom"), headroom, tint(0.35)),
  ];
  return <StackedBar segments={segments} total={unified} height={22} legendExtras={peakLegend} />;
}