import { useDashboardStore, usePrimaryActivePrefill } from "../state/store";
import { arcFraction, decodeFace } from "../lib/gauge";
import { useText } from "../lib/language";

// Flat hero gauge (GaugeView.swift): one hairline track, one fill arc
// (white while decoding, the cool chrome accent during prefill), the
// sticky-max marker dot, and the center stack — rolling chrome digits,
// the mode caption, the state caption. No numeric scale labels.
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
  const t = useText();
  const value = live ?? last;
  const ticks = decodeFace(Math.max(peak, value ?? 0));
  const mark = point(arcFraction(peak, ticks), 136);
  const filling = prefill.active && connected;
  const progress = filling ? prefill.pct / 100 : arcFraction(value ?? 0, ticks);
  const status = t(!connected ? "Offline" : filling ? "Prefill" : live != null ? "Generation" : last != null ? "Last request" : "Idle");

  return (
    <svg className="dial" viewBox="0 0 300 264" role="img" aria-label={status}>
      <defs>
        <linearGradient id="chromeDigits" x1="0" y1="0" x2="0" y2="1">
          <stop stopColor="var(--mtplx-type-gradient-top)" />
          <stop offset=".5" stopColor="var(--mtplx-type-gradient-mid)" />
          <stop offset="1" stopColor="var(--mtplx-type-gradient-bottom)" />
        </linearGradient>
      </defs>
      <g fill="none" strokeWidth="11" strokeLinecap="round" transform="rotate(135 150 150)">
        <circle cx="150" cy="150" r="136" pathLength="400" stroke="var(--mtplx-separator)" strokeDasharray="300 400" />
        {progress > 0 && (
          <circle cx="150" cy="150" r="136" pathLength="400"
            stroke={filling ? "var(--mtplx-cool-chrome)" : "var(--mtplx-type-hi)"}
            strokeDasharray={Math.min(300, progress * 300) + " 400"} />
        )}
      </g>
      {!filling && peak > 0 && <circle cx={mark.x} cy={mark.y} r="2.5" fill="var(--mtplx-type-hi)" opacity=".9" />}
      <g textAnchor="middle">
        <text x="150" y="160" fontSize={filling || (value ?? 0) >= 100 ? 52 : 72}
          fontWeight="900" fontFamily="var(--mtplx-font-rounded)" fill="url(#chromeDigits)">
          {filling ? prefill.pct.toFixed(1) + "%" : value?.toFixed(1) ?? "—"}
        </text>
        {!filling && (
          <text x="150" y="190" fontSize="12" fontFamily="var(--mtplx-font-mono)"
            fill="var(--mtplx-type-secondary)">tps</text>
        )}
        <text x="150" y="210" fontSize="12" fontFamily="var(--mtplx-font-mono)"
          fill="var(--mtplx-type-tertiary)">{status}</text>
      </g>
    </svg>
  );
}