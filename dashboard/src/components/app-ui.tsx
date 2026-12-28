import type { CSSProperties, ReactNode } from "react";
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