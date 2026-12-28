import { useEffect, useRef, useState, type ReactNode } from "react";
import { Activity, ChevronUp, Cpu, Gauge, Layers, Pause, Play, SlidersHorizontal, X } from "lucide-react";
import wordmark from "../../../apps/MTPLXApp/Sources/MTPLXAppHost/Resources/Wordmark/Wordmark.png";
import { useDashboardStore } from "../state/store";
import { useLanguage } from "../lib/language";
import { ReconnectBanner } from "./ReconnectBanner";
import { SessionFilterDropdown } from "./SessionFilterDropdown";
import { SoundToggle } from "./SoundToggle";
import { ThemeToggle } from "./ThemeToggle";
import "../styles/panel.css";

export type TabId = "overview" | "speculative" | "cache" | "memory" | "thermal" | "requests" | "settings";

const groups = [
  ["overview", Gauge, "Live", "Обзор"],
  ["requests", Activity, "Activity", "Запросы"],
  ["memory", Cpu, "System", "Система"],
  ["speculative", Layers, "MTP", "MTP"],
  ["settings", SlidersHorizontal, "Settings", "Настройки"],
] as const;
const system = [["memory", "Memory", "Память"], ["cache", "Cache", "Кэш"], ["thermal", "Thermals", "Датчики"]] as const;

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
  const { ru, toggle } = useLanguage();
  const [mounted, setMounted] = useState(false);
  const chat = useRef<HTMLDialogElement>(null);
  const authRequired = useDashboardStore((s) => s.authRequired);
  const inSystem = system.some(([id]) => id === active);
  const state = paused ? ["Paused", "Пауза"]
    : connection === "open" ? ["Running", "Работает"]
    : connection === "unauthorized" ? ["Sign in", "Войти"]
    : connection === "failed" ? ["Offline", "Нет связи"] : ["Connecting", "Подключение"];
  useEffect(() => { document.documentElement.lang = ru ? "ru" : "en"; }, [ru]);
  useEffect(() => { window.scrollTo(0, 0); }, [active]);

  if (authRequired) return null;

  return (
    <div className="panel">
      <header className="toolbar">
        <img src={wordmark} alt="MTPLX" />
        <span className={connection === "open" && !paused ? "online" : ""}>{state[ru ? 1 : 0]}</span>
        <div className="truncate grow" title={model ?? ""}>{model} {profile}</div>
        <button onClick={toggle} title="English / Русский">{ru ? "EN" : "RU"}</button>
        <button onClick={togglePause} title={paused ? (ru ? "Возобновить метрики" : "Resume metrics")
          : (ru ? "Приостановить метрики" : "Pause metrics")}>
          {paused ? <Play size={16} /> : <Pause size={16} />}
        </button>
        <button onClick={() => onSelect("settings")} title={ru ? "Настройки" : "Settings"}>
          <SlidersHorizontal size={17} />
        </button>
      </header>
      <ReconnectBanner />
      <main>
        {inSystem && <div className="segments">
          {system.map(([id, en, label]) => <button key={id} aria-pressed={id === active}
            onClick={() => onSelect(id)}>{ru ? label : en}</button>)}
        </div>}
        <div className={active === "settings" ? "options" : "hidden"}>
          <SessionFilterDropdown /><SoundToggle /><ThemeToggle />
        </div>
        {children}
        {bottomBar}
      </main>
      <footer>
        <button className="expand" onClick={() => { setMounted(true); chat.current?.showModal(); }}>
          <ChevronUp size={16} />{ru ? "Открыть чат" : "Expand chat"}
        </button>
        <nav>
          {groups.map(([id, Icon, en, label]) => (
            <button key={id} aria-current={(id === active || (id === "memory" && inSystem)) ? "page" : undefined}
              onClick={() => onSelect(id)}>
              <Icon size={21} />{ru ? label : en}
              {id === "requests" && count > 0 && <b>{count}</b>}
            </button>
          ))}
        </nav>
      </footer>
      <dialog ref={chat} aria-label={ru ? "Чат" : "Chat"}>
        <button className="expand" onClick={() => chat.current?.close()}>
          <X size={16} />{ru ? "Свернуть чат" : "Collapse chat"}
        </button>
        {mounted && <iframe title="MTPLX" src="/chat" />}
      </dialog>
    </div>
  );
}
