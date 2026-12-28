import { AlignLeft, ChartColumn, Cpu, Gauge, Inbox } from "lucide-react";
import { useLanguage } from "../lib/language";
import { BigNumber, Card } from "./Card";
import { PrefillPanel } from "./PrefillPanel";
import { TPSGauge } from "./TPSGauge";
import { TPSTimeSeries } from "./TPSTimeSeries";
import { TokensServedTile } from "./TokensServedTile";
import { depthTotal, fmtNumber, fmtSeconds, fmtTokS } from "../lib/utils";
import { useDashboardStore, usePrimaryActivePrefill } from "../state/store";

export function OverviewTab() {
  const latest = useDashboardStore((s) => s.latest);
  const inFlight = useDashboardStore((s) => s.inFlight);
  const ru = useLanguage((s) => s.ru);
  const mem = useDashboardStore((s) => s.mem?.active_memory_bytes);
  const total = useDashboardStore((s) => s.machine?.unified_memory_bytes);
  const rolling = useDashboardStore((s) => s.rolling);
  const recent = useDashboardStore((s) => s.recent);
  const speeds = recent.flatMap((r) => r.prefill_tok_s != null && r.prefill_tok_s > 0 ? [r.prefill_tok_s] : []);
  const mean = speeds.length ? speeds.reduce((a, b) => a + b, 0) / speeds.length : null;
  const drafted = depthTotal(latest?.drafted_tokens, latest?.drafted_by_depth ?? []);
  const accepted = depthTotal(latest?.accepted_drafts, latest?.accepted_by_depth ?? []);
  const contextWindow = useDashboardStore((s) => s.contextWindow);

  const sessionBank = useDashboardStore((s) => s.sessionBank);
  const prefill = usePrimaryActivePrefill();
  const contextLen = prefill.active ? prefill.tokens_done : latest?.context_len;
  const contextPct = contextWindow ? Math.min(100, ((contextLen ?? 0) / contextWindow) * 100) : 0;
  const gb = (n: number) => (n / 2 ** 30).toFixed(1) + " GiB";
  const speed = (n?: number | null) => n?.toFixed(1) ?? "—";
  const stats = [
    [AlignLeft, ru ? "Контекст" : "Context", fmtNumber(contextLen), contextWindow ? "/ " + fmtNumber(contextWindow) : ""],
    [Inbox, ru ? "Из кэша" : "Cached", fmtNumber(prefill.active ? prefill.cached_tokens : latest?.cached_tokens), ru ? "токенов" : "tokens"],
    [Cpu, ru ? "Память MLX" : "MLX memory", mem != null ? gb(mem) : "—", total ? "/ " + gb(total) : ""],
    [ChartColumn, ru ? "Мин / макс" : "Min / max", speed(rolling?.min) + " / " + speed(rolling?.max),
      rolling ? rolling.window_s / 60 + (ru ? " мин" : " min") : ""],
    [Gauge, ru ? "Ср. обработка" : "Avg prefill", speed(mean), ru ? "ток/с" : "tps"],
  ] as const;

  return (
    <div className="grid grid-cols-12 gap-4">
      <div className="col-span-12">
        <TPSGauge />
        {prefill.active && <div className="mb-4"><PrefillPanel /></div>}
        <div className="tiles">
          {stats.map(([Icon, label, value, unit]) => (
            <article key={label}>
              <h2><Icon size={15} />{label}</h2>
              <strong>{value}</strong> <small>{unit}</small>
            </article>
          ))}
        </div>
        <article>
          <h2>{ru ? "Принято MTP" : "Acceptance"}</h2>
          {drafted > 0 ? (
            <div className="flex items-center gap-4">
              <strong>{(100 * accepted / drafted).toFixed(1)}%</strong>
              <progress className="grow min-w-0 w-0" value={accepted} max={drafted} />
              <small>{fmtNumber(accepted)} / {fmtNumber(drafted)}</small>
            </div>
          ) : <p>{ru ? "Статистика появится после первого ответа с MTP." : "Counters appear after your first MTP response."}</p>}
        </article>
      </div>
      <div className="col-span-12"><TPSTimeSeries /></div>
      {!prefill.active && <div className="col-span-12"><PrefillPanel /></div>}
      <div className="col-span-12 lg:col-span-4">
        <TokensServedTile />
      </div>

      <div className="col-span-6 lg:col-span-4">
        <Card title="In flight">
          <BigNumber
            value={fmtNumber(inFlight.length)}
            unit="requests"
            tone={inFlight.length > 0 ? "accent" : "default"}
            caption={
              inFlight.length === 0
                ? "idle · waiting for next request"
                : `${inFlight.length} active · oldest ${fmtSeconds(
                    Math.max(...inFlight.map((h) => h.age_s)),
                  )}`
            }
          />
        </Card>
      </div>

      <div className="col-span-6 lg:col-span-4">
        <Card
          title="Cache + context"
          subtitle={
            sessionBank
              ? `${sessionBank.prefixes?.length ?? 0} of ${sessionBank.max_entries} slots`
              : "—"
          }
        >
          <BigNumber
            value={`${contextPct.toFixed(0)}%`}
            unit="context used"
            tone={contextPct >= 95 ? "hot" : contextPct >= 75 ? "warm" : "cool"}
            caption={`${fmtNumber(contextLen)} / ${fmtNumber(contextWindow)} tokens`}
          />
        </Card>
      </div>

      <div className="col-span-12 lg:col-span-6">
        <Card title="Last request" subtitle="from /metrics latest">
          <div className="grid grid-cols-2 gap-3 text-sm">
            <Field label="decode tok/s" value={fmtTokS(latest?.decode_tok_s)} highlight />
            <Field label="ttft" value={fmtSeconds(latest?.ttft_s)} />
            <Field label="prompt eval" value={fmtSeconds(latest?.prompt_eval_time_s)} />
            <Field label="decode" value={fmtSeconds(latest?.decode_elapsed_s)} />
            <Field
              label="prefill tok/s"
              value={fmtTokS(latest?.prefill_tok_s)}
            />
            <Field
              label="cached"
              value={`${fmtNumber(latest?.cached_tokens)} / ${fmtNumber(latest?.prompt_tokens)}`}
            />
          </div>
        </Card>
      </div>

      <div className="col-span-12 lg:col-span-6">
        <Card title="Session" subtitle="from latest envelope">
          <div className="grid grid-cols-2 gap-3 text-sm">
            <Field
              label="session id"
              value={latest?.session_id ? latest.session_id : "—"}
            />
            <Field
              label="cache hit"
              value={latest?.session_cache_hit ? "yes" : "no"}
              highlight={Boolean(latest?.session_cache_hit)}
            />
            <Field
              label="restore mode"
              value={latest?.session_restore_mode ?? "—"}
            />
            <Field
              label="miss reason"
              value={latest?.cache_miss_reason ?? "—"}
            />
            <Field label="mtp depth" value={fmtNumber(latest?.mtp_depth)} />
            <Field label="verify calls" value={fmtNumber(latest?.verify_calls)} />
          </div>
        </Card>
      </div>
    </div>
  );
}

function Field({
  label,
  value,
  highlight = false,
}: {
  label: string;
  value: string;
  highlight?: boolean;
}) {
  return (
    <div className="bg-[var(--bg-elevated)] rounded-md px-3 py-2 border border-[var(--border-soft)]">
      <div className="text-[10px] uppercase tracking-widest text-[var(--text-muted)]">
        {label}
      </div>
      <div
        className={
          "text-sm font-semibold tabular-nums " +
          (highlight ? "text-[var(--accent)]" : "text-[var(--text-primary)]")
        }
      >
        {value}
      </div>
    </div>
  );
}
