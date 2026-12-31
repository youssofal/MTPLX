import { useEffect, type ReactNode } from "react";
import {
  Activity,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Cpu,
  Gauge,
  Hammer,
  Pause,
  Play,
  RefreshCw,
  Settings,
  Square,
  Terminal,
} from "lucide-react";
import wordmark from "../../../apps/MTPLXApp/Sources/MTPLXAppHost/Resources/Wordmark/Wordmark.png";
import { useDashboardStore } from "../state/store";
import { useMetricsStream } from "../hooks/useMetricsStream";
import { displayModel, usePanel } from "./Management";
import { ChatDrawer } from "./ChatDrawer";
import { HermesDrawer } from "./HermesDrawer";
import { LanguagePicker } from "./LanguagePicker";
import { useLanguage, useText } from "../lib/language";
import { ReconnectBanner } from "./ReconnectBanner";
import { SessionFilterDropdown } from "./SessionFilterDropdown";
import { SoundToggle } from "./SoundToggle";
import { ThemeToggle } from "./ThemeToggle";
import "../styles/panel.css";

export type TabId = "overview" | "speculative" | "cache" | "memory" | "thermal" | "requests" | "settings" | "forge";

// The app's bottom tab bar shows exactly these four (AppTab.barTabs);
// Settings is a destination opened from the gear in the top strip, so it
// gets no slot here.
const barTabs = [
  ["overview", Gauge, "Live"],
  ["requests", Activity, "Activity"],
  ["memory", Cpu, "System"],
  ["forge", Hammer, "Forge"],
] as const;

type ShellProps = {
  active: TabId;
  onSelect: (tab: TabId) => void;
  children: ReactNode;
  bottomBar?: ReactNode;
};

// RunningIndicator marks (Chrome.swift): idle ring, working ring + travelling
// arc, live ring + solid core, fault triangle. One fixed 12px slot so the
// label beside it never moves.
function StatusMark({ mark }: { mark: "idle" | "working" | "live" | "fault" }) {
  return (
    <span className="status-mark" aria-hidden="true">
      {mark === "fault" ? (
        <AlertTriangle size={10} strokeWidth={2.4} style={{ color: "var(--mtplx-danger)" }} />
      ) : (
        <svg width="12" height="12" viewBox="0 0 12 12">
          <circle
            cx="6" cy="6" r="4.5" fill="none"
            stroke={mark === "live" ? "var(--mtplx-type-hi)" : mark === "working" ? "var(--mtplx-separator-strong)" : "var(--mtplx-type-tertiary)"}
            strokeWidth="1"
          />
          {mark === "working" && (
            <circle className="status-arc" cx="6" cy="6" r="4.5" fill="none"
              stroke="var(--mtplx-type-secondary)" strokeWidth="1.5" strokeLinecap="round"
              strokeDasharray="8.5 19.8" />
          )}
          {mark === "live" && <circle cx="6" cy="6" r="2" fill="var(--mtplx-type-hi)" />}
        </svg>
      )}
    </span>
  );
}

export function Shell({ active, onSelect, children, bottomBar }: ShellProps) {
  const model = useDashboardStore((s) => s.modelId);
  const profile = useDashboardStore((s) => s.profileName);
  const count = useDashboardStore((s) => s.inFlight.length);
  const connection = useDashboardStore((s) => s.connection);
  const paused = useDashboardStore((s) => s.pauseStream);
  const togglePause = useDashboardStore((s) => s.togglePauseStream);
  const code = useLanguage(s => s.code);
  const t = useText();
  const { status, checking, command } = usePanel();
  const running = status?.state === "running";
  const blocked = status?.busy || command.isPending || status?.pending || status?.forge?.exit === null;
  const act = (action: string, label: string) => {
    if (action === "start" || confirm(t(label) + " MTPLX?")) command.mutate({ action });
  };
  const authRequired = useDashboardStore((s) => s.authRequired);
  const chatOpen = useDashboardStore((s) => s.chatOpen);
  const setChatOpen = useDashboardStore((s) => s.setChatOpen);
  const hermesOpen = useDashboardStore((s) => s.hermesOpen);
  const setHermesOpen = useDashboardStore((s) => s.setHermesOpen);
  useMetricsStream(!authRequired && !checking && (!status || running));
  const state = paused ? "Paused" : status?.pending || command.isPending ? "in progress"
    : status?.state === "stopped" ? "Stopped" : connection === "open" ? "Running"
    : connection === "failed" ? "Offline" : "Connecting…";
  const mark: "idle" | "working" | "live" | "fault" =
    connection === "failed" ? "fault"
    : status?.pending || command.isPending ? "working"
    : running || connection === "open" ? "live"
    : "idle";
  useEffect(() => {
    document.documentElement.lang = code;
    document.documentElement.dir = code === "ar" ? "rtl" : "ltr";
  }, [code]);
  useEffect(() => { window.scrollTo(0, 0); }, [active]);

  if (authRequired) return null;
  if (checking) return <div className="stopped">{t("Connecting…")}</div>;

  return (
    <div className="panel">
      <header className="topstrip">
        <div className="topstrip-left">
          <img src={wordmark} alt="MTPLX" />
          <span className="running-indicator" title={t(state)}>
            <StatusMark mark={mark} />
            <b className={running && !paused ? "ink-hi" : ""}>{t(state)}</b>
          </span>
          <i className="topstrip-rule" aria-hidden="true" />
          <button className="model-name" onClick={() => onSelect("forge")}
            title={(displayModel(status?.model ?? model) ?? t("My Models")) + "\n" + t("Change model")}>
            <span>{(displayModel(status?.model ?? model) ?? t("My Models")).toUpperCase()}{running && profile ? ` ${profile}` : ""}</span>
            <ChevronDown size={8} strokeWidth={3} />
          </button>
        </div>
        <div className="topstrip-right">
          <button className="puck" title={t("Refresh")}
            onClick={() => window.location.reload()}>
            <RefreshCw size={13} strokeWidth={2.4} />
          </button>
          <button className={`puck gear${active === "settings" ? " showing" : ""}`} title={t("Settings")}
            aria-current={active === "settings" ? "page" : undefined}
            onClick={() => onSelect("settings")}>
            <Settings size={13} strokeWidth={2.4} />
          </button>
          {status && (
            <button className="puck launch" disabled={blocked}
              title={t(running ? "Stop" : "Start")}
              onClick={() => running ? act("stop", "Stop") : act("start", "Start")}>
              {running ? <Square size={13} fill="currentColor" /> : <Play size={13} fill="currentColor" />}
            </button>
          )}
        </div>
      </header>
      {(!status || running) && <ReconnectBanner />}
      {(command.error || status?.failed) && <p role="alert">{t("Error")} · {command.error?.message ?? state}</p>}
      <main>
        <div className={active === "settings" ? "options" : "hidden"}>
          <LanguagePicker />
          <button title={t(paused ? "Resume" : "Pause")} onClick={togglePause}>
            {paused ? <Play size={16} /> : <Pause size={16} />}
          </button>
          <SessionFilterDropdown /><SoundToggle /><ThemeToggle />
        </div>
        {status && !running && active !== "forge" && active !== "settings" ?
          <div className="stopped">
            <Gauge size={64} strokeWidth={1.4} />
            <h1>{t(state)}</h1>
            <p>{displayModel(status.model)}</p>
            <button disabled={blocked} onClick={() => act("start", "Start")}>{t("Start")}</button>
            <button onClick={() => onSelect("forge")}>{t("My Models")}</button>
          </div> : children}
        {(!status || running) && bottomBar}
      </main>
      <footer>
        <div className="expand-handle">
          <button className="expand" disabled={!!status && !running} onClick={() => setChatOpen(true)}>
            <ChevronUp size={16} />{t("Expand chat")}
          </button>
          {/* Hermes needs no daemon — the agent runs beside the engine — so
              this handle is always live, unlike the chat one. */}
          <button className="expand" onClick={() => setHermesOpen(true)}>
            <Terminal size={15} strokeWidth={2.2} />Hermes
          </button>
        </div>
        <nav className="tabbar">
          {barTabs.map(([id, Icon, en]) => {
            const selected = id === active;
            return (
              <button key={id} aria-current={selected ? "page" : undefined} onClick={() => onSelect(id)}>
                <span className="tab-icon">
                  <Icon size={18} strokeWidth={selected ? 2 : 1.7} />
                  {id === "requests" && count > 0 && <b className="tab-badge">{count > 99 ? "99+" : count}</b>}
                </span>
                <span className="tab-rail" aria-hidden="true" />
                <span className="tab-label">{t(en)}</span>
                <span className="tab-underline" aria-hidden="true">{selected && <i />}</span>
              </button>
            );
          })}
        </nav>
      </footer>
      {chatOpen && <ChatDrawer onClose={() => setChatOpen(false)} />}
      {hermesOpen && <HermesDrawer onClose={() => setHermesOpen(false)} />}
    </div>
  );
}