import { useEffect, useRef, useState, type ReactNode } from "react";
import { Activity, ChevronUp, Cpu, Gauge, Hammer, RotateCw, Square, Pause, Play, SlidersHorizontal, X } from "lucide-react";
import wordmark from "../../../apps/MTPLXApp/Sources/MTPLXAppHost/Resources/Wordmark/Wordmark.png";
import { useDashboardStore } from "../state/store";
import { useMetricsStream } from "../hooks/useMetricsStream";
import { displayModel, usePanel } from "./Management";
import { LanguagePicker } from "./LanguagePicker";
import { useLanguage, useText } from "../lib/language";
import { ReconnectBanner } from "./ReconnectBanner";
import { SessionFilterDropdown } from "./SessionFilterDropdown";
import { SoundToggle } from "./SoundToggle";
import { ThemeToggle } from "./ThemeToggle";
import "../styles/panel.css";

export type TabId = "overview" | "speculative" | "cache" | "memory" | "thermal" | "requests" | "settings" | "forge" | "benchmark";

const groups = [
  ["overview", Gauge, "Live"],
  ["requests", Activity, "Activity"],
  ["memory", Cpu, "System"],
  ["forge", Hammer, "Forge"],
  ["settings", SlidersHorizontal, "Settings"],
] as const;
const system = [["memory", "Memory"], ["cache", "Cache"], ["thermal", "Fans"]] as const;
const activity = [["requests", "Activity"], ["speculative", "MTP"], ["benchmark", "Benchmark"]] as const;

type ShellProps = {
  active: TabId;
  onSelect: (tab: TabId) => void;
  children: ReactNode;
  bottomBar?: ReactNode;
};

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
  const [mounted, setMounted] = useState(false);
  const chat = useRef<HTMLDialogElement>(null);
  const authRequired = useDashboardStore((s) => s.authRequired);
  useMetricsStream(!authRequired && !checking && (!status || running));
  const inSystem = system.some(([id]) => id === active);
  const inActivity = activity.some(([id]) => id === active);
  const state = paused ? "Paused" : status?.pending || command.isPending ? "in progress"
    : status?.state === "stopped" ? "Stopped" : connection === "open" ? "Running"
    : connection === "failed" ? "Offline" : "Connecting…";
  useEffect(() => {
    document.documentElement.lang = code;
    document.documentElement.dir = code === "ar" ? "rtl" : "ltr";
  }, [code]);
  useEffect(() => { window.scrollTo(0, 0); }, [active]);

  if (authRequired) return null;
  if (checking) return <div className="stopped">{t("Connecting…")}</div>;

  return (
    <div className="panel">
      <header className="toolbar">
        <img src={wordmark} alt="MTPLX" />
        <span className={connection === "open" && !paused ? "online" : ""}>{t(state)}</span>
        <button className="truncate grow model-name" onClick={() => onSelect("forge")}>
          {displayModel(status?.model ?? model) ?? t("My Models")} {running && profile} ▾
        </button>
        {status && running && <button disabled={blocked} title={t("Restart")}
          onClick={() => act("restart","Restart")}><RotateCw size={17} /></button>}
        <button onClick={() => onSelect("settings")} title={t("Settings")}>
          <SlidersHorizontal size={17} />
        </button>
        {status && <button title={t(running ? "Stop" : "Start")} disabled={blocked}
          onClick={() => running ? act("stop","Stop") : act("start","Start")}>
          {running ? <Square size={15} fill="currentColor" /> : <Play size={15} fill="currentColor" />}
        </button>}
      </header>
      {(!status || running) && <ReconnectBanner />}
      {(command.error || status?.failed) && <p role="alert">{t("Error")} · {command.error?.message ?? state}</p>}
      <main>
        {(inSystem || inActivity) && <div className="segments">
          {(inSystem ? system : activity).map(([id, en]) => <button key={id} aria-pressed={id === active}
            onClick={() => onSelect(id)}>{t(en)}</button>)}
        </div>}
        <div className={active === "settings" ? "options" : "hidden"}>
          <LanguagePicker />
          <button title={t(paused ? "Resume" : "Pause")} onClick={togglePause}>
            {paused ? <Play size={16} /> : <Pause size={16} />}
          </button>
          <SessionFilterDropdown /><SoundToggle /><ThemeToggle />
        </div>
        {status && !running && active === "settings" ?
          <article><h2>{t("Connection")}</h2><p>MTPLX · 127.0.0.1:{status.engine_port} · {t(state)}</p></article>
          : status && !running && active !== "forge" ?
          <div className="stopped">
            <Gauge size={64} strokeWidth={1.4} />
            <h1>{t(state)}</h1>
            <p>{displayModel(status.model)}</p>
            <button disabled={blocked} onClick={() => act("start","Start")}>{t("Start")}</button>
            <button onClick={() => onSelect("forge")}>{t("My Models")}</button>
          </div> : children}
        {(!status || running) && bottomBar}
      </main>
      <footer>
        <button className="expand" disabled={!!status && !running} onClick={() => { setMounted(true); chat.current?.showModal(); }}>
          <ChevronUp size={16} />{t("Expand chat")}
        </button>
        <nav>
          {groups.map(([id, Icon, en]) => (
            <button key={id} aria-current={(id === active || (id === "memory" && inSystem) || (id === "requests" && inActivity)) ? "page" : undefined}
              onClick={() => onSelect(id)}>
              <Icon size={21} />{t(en)}
              {id === "requests" && count > 0 && <b>{count}</b>}
            </button>
          ))}
        </nav>
      </footer>
      <dialog ref={chat} aria-label={t("Chat")}>
        <button className="expand" onClick={() => chat.current?.close()}>
          <X size={16} />{t("Close chat")}
        </button>
        {mounted && (!status || running) && <iframe title="MTPLX" src="/chat" />}
      </dialog>
    </div>
  );
}
