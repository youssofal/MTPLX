import type { CSSProperties, ReactNode } from "react";
import { fmt } from "../lib/format";
import { cn } from "../lib/utils";

// The Mac app's common surfaces (Views/Common/*.swift) as web primitives:
// Card, PillBadge, StatTile, MicroHeader and the truth rows every tab is
// built from. Tints are CSS colours so each surface stays theme-agnostic.

export function AppCard({
  title,
  subtitle,
  trailing,
  className,
  children,
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  trailing?: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  return (
    <section className={cn("app-card", className)}>
      {title || subtitle ? (
        <header className="app-card-head">
          <div className="app-card-titles">
            {title ? <h3 className="app-card-title">{title}</h3> : null}
            {subtitle ? <p className="app-card-subtitle">{subtitle}</p> : null}
          </div>
          {trailing ? <div className="app-card-trailing">{trailing}</div> : null}
        </header>
      ) : null}
      {children}
    </section>
  );
}

// PillBadge.swift: capsule, tint wash 10% (18% emphasized), hairline 25%.
export function Pill({
  text,
  icon,
  tint = "var(--mtplx-type-secondary)",
  emphasized = false,
}: {
  text: ReactNode;
  icon?: ReactNode;
  tint?: string;
  emphasized?: boolean;
}) {
  return (
    <span
      className="pill"
      style={{
        color: emphasized ? tint : "var(--mtplx-type-hi)",
        background: `color-mix(in srgb, ${tint} ${emphasized ? 18 : 10}%, transparent)`,
        borderColor: `color-mix(in srgb, ${tint} 25%, transparent)`,
      }}
    >
      {icon}
      {text}
    </span>
  );
}

// truthRow in ActivityTab.swift: 16px icon, 118px label, rounded value.
export function TruthRow({
  label,
  value,
  icon,
  tint = "var(--mtplx-type-secondary)",
}: {
  label: ReactNode;
  value: ReactNode;
  icon?: ReactNode;
  tint?: string;
}) {
  return (
    <div className="truth-row">
      <span className="truth-icon" style={{ color: tint }}>{icon}</span>
      <span className="truth-label">{label}</span>
      <span className="truth-value">{value}</span>
    </div>
  );
}

// StatTile.swift: 10px heavy mono label, title2 rounded bold value, caption.
export function StatTile({
  label,
  value,
  unit,
  icon,
  tint = "var(--mtplx-accent-chrome)",
  sentence = false,
  caption,
}: {
  label: ReactNode;
  value: ReactNode;
  unit?: ReactNode;
  icon?: ReactNode;
  tint?: string;
  sentence?: boolean;
  caption?: ReactNode;
}) {
  return (
    <div className="stat-tile">
      <div className="stat-tile-label">
        {icon}
        <span>{label}</span>
      </div>
      {sentence ? (
        <div className="stat-tile-sentence" style={{ color: tint }}>{value}</div>
      ) : (
        <div className="stat-tile-value" style={{ color: tint }}>
          {value}
          {unit ? <small>{unit}</small> : null}
        </div>
      )}
      {caption ? <div className="stat-tile-caption">{caption}</div> : null}
    </div>
  );
}

export function MicroHeader({ text, icon }: { text: ReactNode; icon?: ReactNode }) {
  return (
    <div className="micro-header">
      {icon}
      <span>{text}</span>
    </div>
  );
}

export function Hairline({ opacity = 1, style }: { opacity?: number; style?: CSSProperties }) {
  return <div className="hairline" style={{ opacity, ...style }} />;
}

// Small bordered button like the app's `.bordered .controlSize(.small)`.
export function SmallButton({
  onClick,
  disabled,
  title,
  children,
}: {
  onClick?: () => void;
  disabled?: boolean;
  title?: string;
  children: ReactNode;
}) {
  return (
    <button type="button" className="small-button" onClick={onClick} disabled={disabled} title={title}>
      {children}
    </button>
  );
}

// MetricRow.swift: label left at 75% body, rounded medium value right.
export function MetricRow({
  label,
  value,
  tint = "var(--mtplx-accent-chrome)",
}: {
  label: ReactNode;
  value: ReactNode;
  tint?: string;
}) {
  return (
    <div className="metric-row">
      <span>{label}</span>
      <b style={{ color: tint }}>{value}</b>
    </div>
  );
}

// StackedBar.swift: proportional segments on a hairline track, legend of
// dot+label+value below; legendExtras label without taking a share.
export type StackedSegment = {
  label: ReactNode;
  value: number;
  tint: string;
  valueLabel?: string;
};

export function StackedBar({
  segments,
  total,
  height = 22,
  legendExtras = [],
}: {
  segments: StackedSegment[];
  total?: number;
  height?: number;
  legendExtras?: StackedSegment[];
}) {
  const resolved = total && total > 0 ? total : Math.max(1, segments.reduce((sum, s) => sum + s.value, 0));
  return (
    <div className="stacked-wrap">
      <div className="stacked-bar" style={{ height }}>
        {segments.map((s, i) => (
          <div
            key={i}
            style={{ width: `${Math.max(0, (s.value / resolved) * 100)}%`, background: s.tint }}
          />
        ))}
      </div>
      <div className="stacked-legend">
        {[...segments, ...legendExtras].map((s, i) => (
          <span className="legend-item" key={i}>
            <i style={{ background: s.tint }} />
            <span className="legend-label">{s.label}</span>
            <b className="legend-value">{s.valueLabel ?? fmt.percent(s.value / resolved)}</b>
          </span>
        ))}
      </div>
    </div>
  );
}

// ChromeTag (ChromeSegmentedControl.swift): 9.5px heavy mono, uppercase,
// +1.1 tracking, tinted plate at 10% with a 32% hairline.
export function ChromeTag({
  text,
  tint = "var(--mtplx-accent-chrome)",
}: {
  text: string;
  tint?: string;
}) {
  return (
    <span
      className="chrome-tag"
      style={{
        color: tint,
        background: `color-mix(in srgb, ${tint} 10%, transparent)`,
        borderColor: `color-mix(in srgb, ${tint} 32%, transparent)`,
      }}
    >
      {text.toUpperCase()}
    </span>
  );
}

// V3Badge (V3Badge.swift): the boxed red "V3" — MTPLX's Metal engine serves
// this model on this Mac.
export function V3Badge({ title }: { title?: string }) {
  return (
    <span className="v3-badge" title={title} aria-label={title}>
      V3
    </span>
  );
}