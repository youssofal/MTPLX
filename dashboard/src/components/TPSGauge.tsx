import { useDashboardStore, usePrimaryActivePrefill } from "../state/store";
import { arcFraction, decodeFace } from "../lib/gauge";
import { useLanguage } from "../lib/language";

function point(fraction: number, radius: number) {
  const angle = Math.PI * (0.75 + 1.5 * fraction);
  return { x: 150 + radius * Math.cos(angle), y: 150 + radius * Math.sin(angle) };
}

export function TPSGauge() {
  const live = useDashboardStore((s) => s.liveTokS);
  const last = useDashboardStore((s) => s.latest?.decode_tok_s);
  const peak = useDashboardStore((s) => s.rolling?.sticky_all_time_max ?? 0);
  const connected = useDashboardStore((s) => s.connection === "open" && !s.pauseStream);
  const prefill = usePrimaryActivePrefill();
  const ru = useLanguage((s) => s.ru);
  const value = live ?? last;
  const ticks = decodeFace(Math.max(peak, value ?? 0));
  const mark = point(arcFraction(peak, ticks), 136);
  const filling = prefill.active && connected;
  const progress = filling ? prefill.pct / 100 : arcFraction(value ?? 0, ticks);
  const status = !connected ? (ru ? "нет обновлений" : "not live")
    : filling ? (ru ? "обработка" : "prefill")
    : live != null ? (ru ? "генерация" : "decode")
    : last != null ? (ru ? "последний запрос" : "last request")
    : (ru ? "ожидание" : "idle");

  return (
    <svg className="dial" viewBox="0 0 300 264" role="img" aria-label={status}>
      <defs>
        <linearGradient id="metal" x2="0" y2="1">
          <stop stopColor="currentColor" />
          <stop offset=".55" stopColor="var(--text-muted)" />
          <stop offset="1" stopColor="currentColor" />
        </linearGradient>
      </defs>
      <g fill="none" strokeWidth="11" strokeLinecap="round" transform="rotate(135 150 150)">
        <circle cx="150" cy="150" r="136" pathLength="400" stroke="var(--border-soft)" strokeDasharray="300 400" />
        {progress > 0 && <circle cx="150" cy="150" r="136" pathLength="400" stroke="var(--dial)"
          strokeDasharray={Math.min(300, progress * 300) + " 400"} />}
      </g>
      {!filling && peak > 0 && <circle cx={mark.x} cy={mark.y} r="3" fill="currentColor" />}
      <g textAnchor="middle" fill="var(--text-muted)" fontSize="11">
        {!filling && ticks.map((tick, i) => (
          <text key={tick} {...point(i / (ticks.length - 1), 112)} dy="4">{tick}</text>
        ))}
        <text x="150" y="158" fontSize={filling || (value ?? 0) >= 100 ? 49 : 66}
          fontWeight="850" fill="url(#metal)">
          {filling ? prefill.pct.toFixed(1) + "%" : value?.toFixed(1) ?? "—"}
        </text>
        {!filling && <text x="150" y="189" fill="currentColor">{ru ? "ток/с" : "tps"}</text>}
        <text x="150" y="209">{status}</text>
      </g>
    </svg>
  );
}
