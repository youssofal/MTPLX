import { AlignLeft, ChartColumn, Cpu, Gauge, Inbox } from "lucide-react";
import { useText } from "../lib/language";
import { PrefillPanel } from "./PrefillPanel";
import { TPSGauge } from "./TPSGauge";
import { TPSTimeSeries } from "./TPSTimeSeries";
import { usePanel } from "./Management";
import { fmtNumber } from "../lib/utils";
import { useDashboardStore, usePrimaryActivePrefill } from "../state/store";

// LiveTab.swift rebuilt 1:1: hero gauge, five-tile row (Context / Cached /
// Memory / 5-min Min-Max / Avg Prefill), per-depth acceptance bars, decode
// chart. Page padding 20, gap 16, background bgOuter.

type Tile = {
  icon: typeof Cpu;
  label: string;
  value: string;
  unit?: string;
  caption?: string;
};

export function OverviewTab() {
  const latest = useDashboardStore((s) => s.latest);
  const t = useText();
  const mem = useDashboardStore((s) => s.mem?.active_memory_bytes);
  const total = useDashboardStore((s) => s.machine?.unified_memory_bytes);
  const rolling = useDashboardStore((s) => s.rolling);
  const recent = useDashboardStore((s) => s.recent);
  const speeds = recent.flatMap((r) => (r.prefill_tok_s != null && r.prefill_tok_s > 0 ? [r.prefill_tok_s] : []));
  const mean = speeds.length ? speeds.reduce((a, b) => a + b, 0) / speeds.length : null;
  const contextWindow = useDashboardStore((s) => s.contextWindow);
  const prefill = usePrimaryActivePrefill();
  const contextLen = prefill.active ? prefill.tokens_done : latest?.context_len;
  const { status } = usePanel();
  const lifted = status?.state === "running";

  const accepted = latest?.accepted_by_depth ?? [];
  const drafted = latest?.drafted_by_depth ?? [];
  const meanProb = latest?.mean_accept_probability_by_depth ?? [];
  const accTotal = drafted.reduce((a, b) => a + b, 0);
  const accAccepted = accepted.reduce((a, b) => a + b, 0);
  const meanAcceptance = accTotal > 0 ? accAccepted / accTotal : null;

  const gb = (n: number) => (n / 2 ** 30).toFixed(1);
  const speed = (n?: number | null) => (n != null ? n.toFixed(1) : "—");
  const tiles: Tile[] = [
    {
      icon: AlignLeft,
      label: t("Context"),
      value: fmtNumber(contextLen),
      unit: contextWindow ? "/ " + fmtNumber(contextWindow) : undefined,
    },
    {
      icon: Inbox,
      label: t("Cached"),
      value: fmtNumber(prefill.active ? prefill.cached_tokens : latest?.cached_tokens),
      unit: t("Tokens"),
    },
    {
      icon: Cpu,
      label: t("Memory"),
      value: mem != null ? gb(mem) : "—",
      unit: total ? "GiB / " + gb(total) : undefined,
    },
    {
      icon: ChartColumn,
      label: t("5-min Min/Max"),
      value: speed(rolling?.min) + " / " + speed(rolling?.max),
      unit: "TPS",
    },
    {
      icon: Gauge,
      label: t("Avg Prefill"),
      value: speed(mean),
      unit: mean != null ? "TPS" : undefined,
    },
  ];

  return (
    <div className="live" data-lifted={lifted}>
      <TPSGauge />
      <div className="tiles">
        {tiles.map((tile) => (
          <div className="live-tile" key={tile.label}>
            <div className="tile-head">
              <tile.icon size={11} strokeWidth={2} />
              <span>{tile.label}</span>
            </div>
            <div className="tile-value">
              <b>{tile.value}</b>
              <small>{tile.unit ?? " "}</small>
            </div>
            <div className="tile-caption">{tile.caption ?? " "}</div>
          </div>
        ))}
      </div>
      <article>
        <h2 style={{ letterSpacing: 3 }}>
          {t("ACCEPTANCE")}
          {meanAcceptance != null && (
            <span style={{ marginLeft: "auto", fontWeight: 500, letterSpacing: 0, textTransform: "none", color: "var(--mtplx-type-secondary)" }}>
              mean P={(100 * meanAcceptance).toFixed(1)}%
            </span>
          )}
        </h2>
        {accTotal > 0 ? (
          <div className="accept-rows">
            {drafted.slice(0, 3).map((draftedAt, i) => {
              const acceptedAt = accepted[i] ?? 0;
              const rate = draftedAt > 0 ? acceptedAt / draftedAt : 0;
              const meanP = meanProb[i];
              return (
                <div className="accept-row" key={i}>
                  <div className="row-top">
                    <b>{"D" + (i + 1)}</b>
                    <small>{(100 * rate).toFixed(1)}% ({fmtNumber(acceptedAt)}/{fmtNumber(draftedAt)})</small>
                  </div>
                  <div className="bar">
                    <i style={{
                      width: `${Math.round(rate * 100)}%`,
                      background: rate >= 0.9
                        ? "var(--mtplx-accent-chrome)"
                        : rate >= 0.7
                          ? "var(--mtplx-accent-warm)"
                          : rate >= 0.5
                            ? "var(--mtplx-warning)"
                            : "var(--mtplx-danger)",
                    }} />
                  </div>
                  <div className="row-sub">
                    {meanP != null ? "mean P=" + (100 * meanP).toFixed(1) + "%" : " "}
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <p>{t("Counters appear after your first response.")}</p>
        )}
      </article>
      <div style={{ marginTop: 16 }}><TPSTimeSeries /></div>
      {prefill.active && <div style={{ marginTop: 16 }}><PrefillPanel /></div>}
    </div>
  );
}