import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowDown,
  ArrowUp,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Fan,
  Gauge,
  HardDrive,
  MemoryStick,
  Minus,
  Package,
  Plus,
  RefreshCw,
  Search,
  Settings as SettingsIcon,
  Share2,
  Trash2,
  TriangleAlert,
  Wrench,
  X,
} from "lucide-react";
import { getJson, postJson } from "../lib/api";
import { cfmt } from "../lib/format";
import { useText } from "../lib/language";
import { useDashboardStore } from "../state/store";
import { LanguagePicker } from "./LanguagePicker";
import { usePanel } from "./Management";
import { WebPanelQr } from "./WebPanelQr";

// SettingsTab.swift + Views/Settings/* as the web Settings page: a sidebar
// of the eight sections beside one section's rows, search across all of them,
// and one save bar for every pending edit. Labels, captions and keywords come
// from SettingsCatalog.swift; the controls and their keys from the page itself.
//
// App-only surfaces are honest about it: no Finder reveals, no terminal
// scans, no drafter download rows. Fan Mode, the scheduling Mode and the
// client-opening picks save the moment they are picked, exactly like the app;
// everything else rides the save bar.

type Raw = Record<string, unknown>;
type SectionId =
  | "general" | "model" | "performance" | "memory" | "cache"
  | "clients" | "cooling" | "advanced";

type AppSettings = {
  path: string;
  version: string | null;
  has_api_key: boolean;
  raw: Raw;
};

const root = "/admin/web/";

// MARK: - Catalog (SettingsCatalog.swift)

const SECTIONS: { id: SectionId; title: string; subtitle: string; icon: typeof Gauge }[] = [
  { id: "general", title: "General", subtitle: "How MTPLX looks and starts.", icon: SettingsIcon },
  { id: "model", title: "Model", subtitle: "Which model MTPLX serves, how it runs, and where models are kept.", icon: Package },
  { id: "performance", title: "Performance", subtitle: "How MTPLX handles several requests at once. Changes apply after a restart.", icon: Gauge },
  { id: "memory", title: "Memory", subtitle: "How much of this Mac the engine may plan with. Restart required.", icon: MemoryStick },
  { id: "cache", title: "Cache", subtitle: "Saved prompts, so the next turn starts without reading everything again.", icon: HardDrive },
  { id: "clients", title: "Clients", subtitle: "How Pi, Hermes, OpenCode and other apps reach MTPLX.", icon: Share2 },
  { id: "cooling", title: "Cooling", subtitle: "Fan behavior while MTPLX generates.", icon: Fan },
  { id: "advanced", title: "Advanced", subtitle: "Rarely needed. Change these with care.", icon: Wrench },
];

const GROUPS: Record<string, { section: SectionId; title: string }> = {
  appearance: { section: "general", title: "Interface" },
  chat: { section: "general", title: "Chat" },
  startup: { section: "general", title: "Startup" },
  info: { section: "general", title: "Info" },
  modelMode: { section: "model", title: "How it runs" },
  modelIdentity: { section: "model", title: "Serving" },
  modelFolders: { section: "model", title: "Model libraries" },
  downloads: { section: "model", title: "Downloads" },
  advancedModel: { section: "model", title: "Advanced Settings" },
  requests: { section: "performance", title: "Requests" },
  batching: { section: "performance", title: "Batching" },
  memoryLimits: { section: "memory", title: "Limits" },
  ramCache: { section: "cache", title: "Memory Cache (RAM)" },
  ssdCache: { section: "cache", title: "Persistent Cache (SSD)" },
  cacheReset: { section: "cache", title: "Reset" },
  connection: { section: "clients", title: "Connection" },
  openIn: { section: "clients", title: "Where clients open" },
  agents: { section: "clients", title: "Agents" },
  fans: { section: "cooling", title: "Fans" },
  engine: { section: "advanced", title: "Engine" },
  retrieval: { section: "advanced", title: "Retrieval endpoints" },
  diagnostics: { section: "advanced", title: "Diagnostics" },
  webDashboard: { section: "advanced", title: "Web dashboard" },
};

type Item = { section: SectionId; group: string; label: string; caption?: string; keywords: string[] };

const ITEMS: Record<string, Item> = {
  appearance: { section: "general", group: "appearance", label: "Appearance", caption: "Jet black, warm cream, or follow macOS.", keywords: ["dark", "light", "theme"] },
  language: { section: "general", group: "appearance", label: "Language", caption: "The language MTPLX uses across the app. Changes apply immediately.", keywords: ["locale"] },
  speedRecordSound: { section: "general", group: "appearance", label: "Sound on new speed record", caption: "Plays a soft chime when your Mac hits a new top speed.", keywords: ["chime", "audio"] },
  chatSystemPrompt: { section: "general", group: "chat", label: "System prompt", caption: "Prepended to built-in Chat turns. Leave empty to send no system message.", keywords: ["system", "prompt", "chat", "instructions", "persona"] },
  launchOnOpen: { section: "general", group: "startup", label: "Start MTPLX when the app opens", caption: "Otherwise you start MTPLX from the toolbar manually.", keywords: ["auto", "launch", "open"] },
  autoRestart: { section: "general", group: "startup", label: "Restart this session's MTPLX after a crash", caption: "Applies to daemons launched after enabling this setting. Retries up to three times with backoff; Stop cancels pending retries.", keywords: ["crash", "recover"] },
  about: { section: "general", group: "info", label: "About MTPLX", caption: "Version, build and licenses.", keywords: ["version"] },
  computeMode: { section: "model", group: "modelMode", label: "Mode", caption: "Default is exact. S-Mode is faster. Applies when MTPLX restarts.", keywords: ["s-mode", "smode", "default", "compute", "lossless", "exact", "speed", "quality", "faster"] },
  ngramTable: { section: "model", group: "modelMode", label: "N-Gram Table", caption: "Where this model keeps its n-gram table. Both are fast: RAM is quickest, Storage streams it from the SSD and saves memory.", keywords: ["ngram", "n-gram", "table", "ram", "storage", "ssd", "memory", "35b", "flash-next"] },
  memoryLimit: { section: "model", group: "modelMode", label: "Memory limit", caption: "The most memory this model may use. Auto takes about three quarters of this Mac's.", keywords: ["ram", "gb", "limit", "ssd", "offload"] },
  model: { section: "model", group: "modelIdentity", label: "Model", caption: "Path or Hugging Face id of the model MTPLX serves. The model menu in the top bar sets it for you.", keywords: ["path", "huggingface", "hf"] },
  contextWindow: { section: "model", group: "modelIdentity", label: "Context window", caption: "Empty serves the largest window this Mac fits.", keywords: ["context", "tokens", "length"] },
  modelFolders: { section: "model", group: "modelFolders", label: "Folders", caption: "Downloads and Forge write to the primary folder. Additional folders are searched in order.", keywords: ["folder", "ssd", "drive", "external", "directory", "library"] },
  downloadMirror: { section: "model", group: "downloads", label: "HF download mirror", caption: "Hugging Face endpoint for model downloads. Your HF token is never sent to a mirror.", keywords: ["hf", "huggingface", "endpoint", "mirror"] },
  advancedControls: { section: "model", group: "advancedModel", label: "Model controls", caption: "Simple uses the engine's own choices. Advanced applies the settings below.", keywords: ["advanced", "simple", "overrides", "expert"] },
  speculation: { section: "model", group: "advancedModel", label: "Speculation", caption: "How the engine drafts tokens ahead of the model.", keywords: ["mtp", "draft", "block drafter", "speculative", "baseline", "ar"] },
  draftDepth: { section: "model", group: "advancedModel", label: "Draft depth", caption: "How many tokens are drafted per step. Auto keeps the depth measured for this model.", keywords: ["depth", "draft", "mtp", "heads"] },
  adaptiveDepth: { section: "model", group: "advancedModel", label: "Adaptive depth", caption: "Stops a draft early when the next token is unlikely to be accepted. Off drafts to the full depth every cycle.", keywords: ["adaptive", "depth", "expected value", "policy"] },
  attentionQuant: { section: "model", group: "advancedModel", label: "Attention quant", caption: "The width attention verification runs at. Auto is exact on Default.", keywords: ["attention", "quant", "hc", "q8", "q4", "exact"] },
  kvQuantization: { section: "model", group: "advancedModel", label: "KV cache quant", keywords: ["kv", "q8", "q4", "int8", "cache", "quantization"] },
  ngramPrewarm: { section: "model", group: "advancedModel", label: "N-gram prewarm", caption: "How much of the n-gram table is read ahead when the model loads.", keywords: ["ngram", "n-gram", "prewarm", "warm", "load"] },
  profile: { section: "model", group: "advancedModel", label: "Engine profile", caption: "Auto picks the recommended profile for the selected model.", keywords: ["profile", "turbo", "sustained", "burst"] },
  schedulingMode: { section: "performance", group: "requests", label: "Mode", caption: "Auto picks a mode for each app. Choose one to use it everywhere.", keywords: ["scheduler", "latency", "throughput", "agent"] },
  concurrencyCap: { section: "performance", group: "requests", label: "Requests at once", caption: "The most requests that run together in the side-by-side modes. The rest wait their turn.", keywords: ["parallel", "concurrency", "requests", "cap", "max active"] },
  decodeBatchMax: { section: "performance", group: "batching", label: "Answers per step", caption: "How many answers share each GPU step when several requests run together. More serves more clients in total, each a little slower. Same modes as above; not used by Flash-Next.", keywords: ["batch", "decode", "batch max"] },
  admissionWindow: { section: "performance", group: "batching", label: "Wait to group requests", caption: "How long a new request waits for others so they can start together. 0 starts at once; any wait adds to that request's first token. Same modes as above; not used by Flash-Next.", keywords: ["batch", "wait", "ms", "admission", "window"] },
  allowSwap: { section: "memory", group: "memoryLimits", label: "Allow swap", caption: "Serve contexts larger than what fits in memory. macOS pages to SSD, so speed drops sharply, but long sessions stop being refused.", keywords: ["swap", "ssd", "pager"] },
  ramPolicy: { section: "cache", group: "ramCache", label: "Allocation policy", caption: "Target default uses the memory the model leaves free; bounded uses the limits below.", keywords: ["ram", "sessionbank", "cache", "prefix"] },
  ramBlockPrefix: { section: "cache", group: "ramCache", label: "Block-prefix restore", caption: "Restore a shared prompt prefix and prefill only the changed suffix.", keywords: ["ram", "sessionbank", "cache", "prefix"] },
  ramMaxEntries: { section: "cache", group: "ramCache", label: "Max entries", caption: "Number of warm prefixes allowed to stay in RAM.", keywords: ["ram", "sessionbank", "cache", "prefix"] },
  ramTotalCap: { section: "cache", group: "ramCache", label: "Total RAM cap", caption: "Auto uses the memory the model leaves free and gives it back when chats need it. Old prompts are evicted past the cap.", keywords: ["ram", "sessionbank", "cache", "prefix"] },
  ramPerSessionCap: { section: "cache", group: "ramCache", label: "Per-session cap", caption: "Maximum RAM cache held by one conversation. Auto keeps it at half to 2/3 of the total cap.", keywords: ["ram", "sessionbank", "cache", "prefix"] },
  ssdPolicy: { section: "cache", group: "ssdCache", label: "Policy", keywords: ["ssd", "disk", "session-bank", "cache", "persistent"] },
  ssdFolder: { section: "cache", group: "ssdCache", label: "Folder", caption: "Defaults to ~/.mtplx/session-bank when blank.", keywords: ["ssd", "disk", "session-bank", "cache", "persistent"] },
  ssdMaxSize: { section: "cache", group: "ssdCache", label: "Max size", caption: "Auto scales with your Mac's RAM tier (16 GB to 100 GB). Old entries are evicted to stay under the cap.", keywords: ["ssd", "disk", "session-bank", "cache", "persistent"] },
  ssdMinPrompt: { section: "cache", group: "ssdCache", label: "Save prompts ≥", caption: "Prompts shorter than this are not saved to SSD.", keywords: ["ssd", "disk", "session-bank", "cache", "persistent"] },
  clearCache: { section: "cache", group: "cacheReset", label: "Clear prompt cache", caption: "Clears every saved prompt cache. Running requests are not affected.", keywords: ["clear", "delete", "reset", "cache"] },
  hostPort: { section: "clients", group: "connection", label: "Host / Port", caption: "Where clients reach MTPLX on this Mac.", keywords: ["port", "host", "lan", "localhost", "127.0.0.1", "url"] },
  apiKey: { section: "clients", group: "connection", label: "API key (optional)", caption: "When set, clients must send this key.", keywords: ["key", "token", "auth", "password"] },
  piOpensIn: { section: "clients", group: "openIn", label: "Pi", caption: "Pi runs in the terminal you pick.", keywords: ["terminal", "open in", "ghostty", "iterm", "warp", "desktop", "app"] },
  openCodeOpensIn: { section: "clients", group: "openIn", label: "OpenCode", caption: "OpenCode Desktop, or OpenCode in the terminal you pick.", keywords: ["terminal", "open in", "ghostty", "iterm", "warp", "desktop", "app"] },
  hermesOpensIn: { section: "clients", group: "openIn", label: "Hermes", caption: "Hermes Desktop, or Hermes in the terminal you pick.", keywords: ["terminal", "open in", "ghostty", "iterm", "warp", "desktop", "app"] },
  claudeCodeOpensIn: { section: "clients", group: "openIn", label: "Claude Code", caption: "Claude Code runs in the terminal you pick.", keywords: ["terminal", "open in", "ghostty", "iterm", "warp", "desktop", "app"] },
  codexOpensIn: { section: "clients", group: "openIn", label: "Codex", caption: "MTPLX's own copy of the Codex app, with its own history, or Codex in the terminal you pick.", keywords: ["terminal", "open in", "ghostty", "iterm", "warp", "desktop", "app"] },
  deepseekHarnessOpensIn: { section: "clients", group: "openIn", label: "DeepSeek Harness", caption: "DeepSeek Harness in your browser, or started from the terminal you pick so you can watch its log. Telemetry is off either way.", keywords: ["terminal", "open in", "browser", "web", "dsh", "deepseek", "telemetry"] },
  agentWorkspace: { section: "clients", group: "agents", label: "Agent workspace", caption: "Pi and Hermes terminal tools start in this folder.", keywords: ["pi", "hermes", "folder", "project"] },
  fanMode: { section: "cooling", group: "fans", label: "Fan Mode", caption: "Default uses Apple's curve. Smart boosts during requests. Max pins verified fans.", keywords: ["fan", "max", "smart", "thermal", "cooling", "heat"] },
  thermalPolling: { section: "cooling", group: "fans", label: "Enable thermal polling", caption: "Required to verify fan ramp before benchmarks.", keywords: ["fan", "rpm", "thermal", "monitor"] },
  executablePath: { section: "advanced", group: "engine", label: "Executable path", caption: "Blank uses the engine that comes with the app.", keywords: ["cli", "binary", "path"] },
  streamCadence: { section: "advanced", group: "engine", label: "Stream cadence", keywords: ["refresh", "interval", "ms", "dashboard"] },
  stallWatchdog: { section: "advanced", group: "engine", label: "Stall watchdog", caption: "Seconds a stalled response waits before it is cancelled. 0 turns this off.", keywords: ["timeout", "stall", "cancel"] },
  embeddingModels: { section: "advanced", group: "retrieval", label: "Embedding models", caption: "One per line: a Hugging Face id or local path, optionally REF=served-id. Serves /v1/embeddings.", keywords: ["embeddings", "rag"] },
  rerankerModels: { section: "advanced", group: "retrieval", label: "Reranker models", caption: "Serves /v1/rerank. Listing the same reference here and above loads one copy of the weights for both roles.", keywords: ["rerank", "rag"] },
  retrievalIdle: { section: "advanced", group: "retrieval", label: "Release when idle", caption: "Minutes of inactivity before retrieval weights are unloaded. 0 keeps them resident; they reload on the next request.", keywords: ["retrieval", "embeddings", "rerank"] },
  retrievalResident: { section: "advanced", group: "retrieval", label: "Models kept resident", caption: "Retrieval models load on first request. Beyond this count the least recently used one is unloaded.", keywords: ["retrieval", "embeddings", "rerank"] },
  webDashboard: { section: "advanced", group: "webDashboard", label: "Keep web dashboard running", caption: "Runs the web panel as its own process so it survives engine restarts.", keywords: ["dashboard", "web", "panel"] },
  webDashboardPort: { section: "advanced", group: "webDashboard", label: "Port", caption: "The address the web panel listens on, separate from the model's port.", keywords: ["port", "web", "panel", "8001"] },
  webDashboardLan: { section: "advanced", group: "webDashboard", label: "Access from local network", caption: "Lets other devices on the local network reach the panel. The model stays on this Mac.", keywords: ["lan", "network", "local", "wifi", "share"] },
  settingsFile: { section: "advanced", group: "diagnostics", label: "Settings file", caption: "Where these settings are saved.", keywords: ["json", "file", "path"] },
};

// The keys the save bar writes. Fan Mode, the scheduling Mode and the client
// opening picks are immediate in the app and stay immediate here, so they are
// not draft keys and never make the page dirty.
const DRAFT_KEYS = [
  "chat_system_prompt", "launch_daemon_on_open", "automatic_daemon_restart",
  "compute_mode", "ngram_table_mode", "memory_limit_gb", "model", "context_window",
  "primary_model_directory", "additional_model_directories", "hf_endpoint",
  "model_controls_mode", "speculation_mode", "draft_depth", "adaptive_depth",
  "attention_quant", "paged_kv_quantization", "ngram_prewarm", "profile",
  "max_active_requests", "decode_batch_max", "batch_wait_ms",
  "allow_swap",
  "ram_session_cache_policy", "ram_session_block_prefix_restore",
  "ram_session_cache_max_entries", "ram_session_cache_max_size",
  "ram_session_cache_per_session_max_size",
  "ssd_session_cache", "ssd_session_cache_dir", "ssd_session_cache_max_size",
  "ssd_session_cache_min_prefix_tokens",
  "host", "port", "hermes_workspace_path",
  "enable_thermal_polling",
  "executable_path", "stream_snapshot_interval_ms", "stream_stall_deadline_s",
  "embedding_models", "reranker_models", "retrieval_idle_timeout",
  "retrieval_max_resident", "keep_web_dashboard_running", "web_dashboard_port",
  "web_dashboard_lan",
] as const;

const SECTION_OF_KEY: Record<string, SectionId> = {};
for (const [id, item] of Object.entries(ITEMS)) SECTION_OF_KEY[id] = item.section;
const KEY_SECTION: Record<string, SectionId> = {
  chat_system_prompt: "general", launch_daemon_on_open: "general", automatic_daemon_restart: "general",
  compute_mode: "model", ngram_table_mode: "model", memory_limit_gb: "model", model: "model",
  context_window: "model", primary_model_directory: "model", additional_model_directories: "model",
  hf_endpoint: "model", model_controls_mode: "model", speculation_mode: "model", draft_depth: "model",
  adaptive_depth: "model", attention_quant: "model", paged_kv_quantization: "model",
  ngram_prewarm: "model", profile: "model",
  max_active_requests: "performance", decode_batch_max: "performance", batch_wait_ms: "performance",
  allow_swap: "memory",
  ram_session_cache_policy: "cache", ram_session_block_prefix_restore: "cache",
  ram_session_cache_max_entries: "cache", ram_session_cache_max_size: "cache",
  ram_session_cache_per_session_max_size: "cache", ssd_session_cache: "cache",
  ssd_session_cache_dir: "cache", ssd_session_cache_max_size: "cache",
  ssd_session_cache_min_prefix_tokens: "cache",
  host: "clients", port: "clients", api_key: "clients", hermes_workspace_path: "clients",
  enable_thermal_polling: "cooling",
  executable_path: "advanced", stream_snapshot_interval_ms: "advanced",
  stream_stall_deadline_s: "advanced", embedding_models: "advanced", reranker_models: "advanced",
  retrieval_idle_timeout: "advanced", retrieval_max_resident: "advanced",
  keep_web_dashboard_running: "advanced", web_dashboard_port: "advanced", web_dashboard_lan: "advanced",
};

// MARK: - Values

const asStr = (raw: Raw, key: string): string => (typeof raw[key] === "string" ? (raw[key] as string) : "");
const asNum = (raw: Raw, key: string): number | null =>
  typeof raw[key] === "number" && Number.isFinite(raw[key] as number) ? (raw[key] as number) : null;
const asBool = (raw: Raw, key: string, fallback: boolean): boolean =>
  typeof raw[key] === "boolean" ? (raw[key] as boolean) : fallback;
const asList = (raw: Raw, key: string): string[] =>
  Array.isArray(raw[key]) ? (raw[key] as unknown[]).filter((x): x is string => typeof x === "string") : [];

const norm = (value: unknown): unknown => (value === undefined ? null : value);
const sameValue = (a: unknown, b: unknown): boolean => JSON.stringify(norm(a)) === JSON.stringify(norm(b));

function diffKeys(draft: Raw, saved: Raw): string[] {
  return DRAFT_KEYS.filter(key => !sameValue(draft[key], saved[key]));
}

// The draft outlives tab switches the way SettingsDraftStore does in the app:
// a draft kept in component state died with every pending edit on navigation.
let moduleDraft: Raw | null = null;

// MARK: - Search

type SearchState = { active: boolean; matches: (itemId: string) => boolean };
const SearchCtx = createContext<SearchState>({ active: false, matches: () => true });

function useSearch(query: string): SearchState {
  return useMemo(() => {
    const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
    if (!words.length) return { active: false, matches: () => true };
    const matches = (itemId: string) => {
      const item = ITEMS[itemId];
      if (!item) return false;
      const haystack = [
        item.label, item.caption ?? "", GROUPS[item.group].title,
        SECTIONS.find(s => s.id === item.section)?.title ?? "",
        ...item.keywords,
      ].map(s => s.toLowerCase());
      return words.every(word => haystack.some(h => h.includes(word)));
    };
    return { active: true, matches };
  }, [query]);
}

// MARK: - Controls

function Seg({ options, value, onChange, compact, disabled }: {
  options: { id: string; title: string }[];
  value: string;
  onChange: (id: string) => void;
  compact?: boolean;
  disabled?: boolean;
}) {
  return (
    <div className={"setg-seg" + (compact ? " compact" : "")} role="group">
      {options.map(o => (
        <button key={o.id} type="button" className={value === o.id ? "on" : ""} disabled={disabled}
          onClick={() => onChange(o.id)}>
          {o.title}
        </button>
      ))}
    </div>
  );
}

function Switch({ on, onChange, label, disabled }: {
  on: boolean; onChange: (next: boolean) => void; label: string; disabled?: boolean;
}) {
  return (
    <button type="button" role="switch" aria-checked={on} aria-label={label} disabled={disabled}
      className={"setg-switch" + (on ? " on" : "")} onClick={() => onChange(!on)}>
      <i aria-hidden="true" />
    </button>
  );
}

function Menu({ options, value, onChange, width, disabled, ariaLabel }: {
  options: { id: string; title: string }[];
  value: string;
  onChange: (id: string) => void;
  width?: number;
  disabled?: boolean;
  ariaLabel: string;
}) {
  return (
    <select className="setg-select" style={width ? { width } : undefined} value={value}
      aria-label={ariaLabel} disabled={disabled} onChange={e => onChange(e.target.value)}>
      {options.map(o => <option key={o.id} value={o.id}>{o.title}</option>)}
    </select>
  );
}

function Field({ value, onChange, placeholder, mono, width, password, ariaLabel }: {
  value: string;
  onChange: (next: string) => void;
  placeholder?: string;
  mono?: boolean;
  width?: number;
  password?: boolean;
  ariaLabel: string;
}) {
  return (
    <input
      className={"setg-input" + (mono ? " mono" : "")}
      style={width ? { width } : undefined}
      type={password ? "password" : "text"}
      value={value}
      placeholder={placeholder}
      aria-label={ariaLabel}
      onChange={e => onChange(e.target.value)}
    />
  );
}

// optionalIntStepper: the number with −/+ around it, empty meaning the
// engine's own choice.
function OptStepper({ value, fallback, min, max, step, onChange, display, suffix, ariaLabel }: {
  value: number | null;
  fallback: number;
  min: number;
  max: number;
  step: number;
  onChange: (next: number | null) => void;
  display?: (value: number | null) => string;
  suffix?: string;
  ariaLabel: string;
}) {
  const t = useText();
  const shown = value ?? fallback;
  const nudge = (delta: number) => {
    const next = Math.min(max, Math.max(min, shown + delta));
    onChange(next);
  };
  return (
    <div className="setg-stepper">
      <button type="button" aria-label={t("Revert")} disabled={value !== null && shown <= min}
        onClick={() => nudge(-step)}>
        <Minus size={12} strokeWidth={2.6} />
      </button>
      <input
        className="setg-stepper-value"
        inputMode="decimal"
        aria-label={ariaLabel}
        value={value === null ? "" : display ? display(value) : String(value)}
        placeholder={display ? display(null) : t("Auto")}
        onChange={e => {
          const text = e.target.value.trim();
          if (!text) { onChange(null); return; }
          const parsed = Number(text.replace(",", "."));
          if (Number.isFinite(parsed)) onChange(Math.min(max, Math.max(min, parsed)));
        }}
      />
      {suffix ? <span className="setg-stepper-suffix">{suffix}</span> : null}
      <button type="button" aria-label={t("Save")} disabled={shown >= max} onClick={() => nudge(step)}>
        <Plus size={12} strokeWidth={2.6} />
      </button>
    </div>
  );
}

// MARK: - Rows and groups

function SGroup({ group, footer, showsHeader = true, children }: {
  group: string;
  footer?: string;
  showsHeader?: boolean;
  children: ReactNode;
}) {
  const t = useText();
  const search = useContext(SearchCtx);
  const meta = GROUPS[group];
  const items = Object.entries(ITEMS).filter(([, item]) => item.group === group);
  if (search.active && !items.some(([id]) => search.matches(id))) return null;
  return (
    <div className="settings-group">
      {showsHeader ? <div className="micro-header settings-group-title"><span>{t(meta.title)}</span></div> : null}
      <div className="settings-card">{children}</div>
      {footer ? <p className="settings-footer">{inlineMarkdown(t(footer))}</p> : null}
    </div>
  );
}

// The footer's `backticks` draw monospaced, like the app's AttributedString.
function inlineMarkdown(text: string): ReactNode[] {
  return text.split(/`([^`]+)`/g).map((part, i) =>
    i % 2 === 1 ? <code key={i}>{part}</code> : <span key={i}>{part}</span>);
}

function RowText({ item, caption, badge }: { item: string; caption?: string; badge?: string }) {
  const t = useText();
  const meta = ITEMS[item];
  const help = caption ?? meta.caption;
  return (
    <div className="settings-row-text">
      <span className="settings-row-label">
        {t(meta.label)}
        {badge ? <span className="settings-row-badge">{badge.toUpperCase()}</span> : null}
      </span>
      {help ? <span className="settings-row-caption">{t(help)}</span> : null}
    </div>
  );
}

function SRow({ item, caption, stacked, disabled, children }: {
  item: string;
  caption?: string;
  stacked?: boolean;
  disabled?: boolean;
  children: ReactNode;
}) {
  const search = useContext(SearchCtx);
  if (!search.matches(item)) return null;
  return (
    <div className={"settings-row" + (stacked ? " stacked" : "") + (disabled ? " dimmed" : "")}>
      <RowText item={item} caption={caption} />
      <div className="settings-row-control">{children}</div>
    </div>
  );
}

// SettingsReadoutRow: the control beside the text and, under them on the same
// row, the plate that states what the selected choice does.
function SReadoutRow({ item, children, readout }: {
  item: string;
  children: ReactNode;
  readout: ReactNode;
}) {
  const search = useContext(SearchCtx);
  if (!search.matches(item)) return null;
  return (
    <div className="settings-row settings-readout-row">
      <div className="settings-readout-top">
        <RowText item={item} />
        <div className="settings-row-control">{children}</div>
      </div>
      <div className="settings-readout-plate">{readout}</div>
    </div>
  );
}

function Readout({ tag, text, flag }: { tag: string; text: string; flag?: string }) {
  return (
    <div className="settings-readout">
      <b>{tag}</b>
      <span>{text}</span>
      {flag ? <code>{flag}</code> : null}
    </div>
  );
}

function SInfo({ item, children }: { item: string; children: ReactNode }) {
  const search = useContext(SearchCtx);
  if (!search.matches(item)) return null;
  return <div className="settings-info">{children}</div>;
}

function SLink({ item, hint, onClick }: { item: string; hint?: string; onClick: () => void }) {
  const t = useText();
  const search = useContext(SearchCtx);
  if (!search.matches(item)) return null;
  const meta = ITEMS[item];
  return (
    <button type="button" className="settings-row settings-link" onClick={onClick}
      aria-label={t(meta.label)}>
      <RowText item={item} />
      {hint ? <span className="settings-link-hint">{hint}</span> : null}
      <ChevronRight size={11} strokeWidth={2.6} />
    </button>
  );
}

// MARK: - The page

export function SettingsTab() {
  const t = useText();
  const queryClient = useQueryClient();
  const { status } = usePanel();
  const running = status?.state === "running";
  const machine = useDashboardStore(s => s.machine);
  const theme = useDashboardStore(s => s.theme);
  const setTheme = useDashboardStore(s => s.setTheme);
  const soundEnabled = useDashboardStore(s => s.soundEnabled);
  const toggleSound = useDashboardStore(s => s.toggleSound);

  const settings = useQuery({
    queryKey: ["app-settings"],
    queryFn: () => getJson<AppSettings>(root + "app-settings"),
    refetchInterval: 10_000,
    retry: false,
  });
  const raw = settings.data?.raw;

  const [draft, setDraftState] = useState<Raw>(moduleDraft ?? {});
  const [searchQuery, setSearchQuery] = useState("");
  const [section, setSection] = useState<SectionId>("general");
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [aboutOpen, setAboutOpen] = useState(false);
  const setOnboardingOpen = useDashboardStore((s) => s.setOnboardingOpen);
  const [apiKeyTouched, setApiKeyTouched] = useState(false);
  const [clearing, setClearing] = useState(false);
  const [optimisticFan, setOptimisticFan] = useState<string | null>(null);
  const [lanIp, setLanIp] = useState<string | null>(null);

  const set = (key: string, value: unknown) => setDraftState(prev => {
    const next = { ...prev, [key]: value };
    moduleDraft = next;
    return next;
  });

  // Pending edits survive a tab switch; an unedited draft follows the
  // persisted configuration, while immediate controls stay aligned so a later
  // Save never reverts them.
  useEffect(() => {
    if (!raw) return;
    const unedited = !moduleDraft || diffKeys(moduleDraft, raw).length === 0;
    const next: Raw = unedited ? { ...raw } : { ...moduleDraft };
    for (const key of ["fan_mode", "scheduling_preset", "scheduler_mode", "batching_preset",
      "pi_opens_in", "opencode_opens_in", "hermes_opens_in", "claude_code_opens_in",
      "codex_opens_in", "deepseek_harness_opens_in"]) {
      next[key] = raw[key];
    }
    moduleDraft = next;
    setDraftState(next);
  }, [raw]);

  const search = useSearch(searchQuery);
  const changed = useMemo(() => (raw ? diffKeys(draft, raw) : []), [draft, raw]);
  const dirty = changed.length > 0 || apiKeyTouched;
  const restartNeeded = running && changed.some(key => key !== "chat_system_prompt");
  const unsavedSections = useMemo(() => {
    const set = new Set<SectionId>();
    for (const key of changed) {
      const target = KEY_SECTION[key];
      if (target) set.add(target);
    }
    if (apiKeyTouched) set.add("clients");
    return set;
  }, [changed, apiKeyTouched]);

  const immediate = useMutation({
    mutationFn: (updates: Raw) => postJson<{ ok: boolean }>(root + "app-settings", { updates }),
    onSuccess: () => {
      setSaveError(null);
      setOptimisticFan(null);
      void queryClient.invalidateQueries({ queryKey: ["app-settings"] });
    },
    onError: (error: Error) => setSaveError(error.message),
  });

  const save = useMutation({
    mutationFn: async () => {
      const updates: Raw = {};
      for (const key of changed) updates[key] = draft[key] ?? null;
      if (Array.isArray(updates.additional_model_directories)) {
        updates.additional_model_directories = (updates.additional_model_directories as string[])
          .map(entry => entry.trim()).filter(Boolean);
      }
      if (apiKeyTouched) {
        const key = typeof draft.api_key === "string" ? draft.api_key.trim() : "";
        updates.api_key = key || null;
      }
      if (Object.keys(updates).length) {
        const result = await postJson<{ ok: boolean; raw: Raw }>(root + "app-settings", { updates });
        if (restartNeeded) await postJson<{ ok: boolean }>(root + "restart", {});
        return result;
      }
      return null;
    },
    onSuccess: () => {
      setSaveError(null);
      setApiKeyTouched(false);
      void queryClient.invalidateQueries({ queryKey: ["app-settings"] });
      void queryClient.invalidateQueries({ queryKey: ["panel"] });
    },
    onError: (error: Error) => setSaveError(error.message),
  });

  const clearCache = async () => {
    if (!confirm(t("Clear all SessionBank entries?"))) return;
    setClearing(true);
    try {
      await postJson<Record<string, unknown>>("/admin/cache/clear", {});
    } finally {
      setClearing(false);
    }
  };

  const revert = () => {
    setSaveError(null);
    setApiKeyTouched(false);
    if (raw) {
      moduleDraft = { ...raw };
      setDraftState({ ...raw });
    }
  };

  // Values every section reads.
  const value = raw ? draft : {};
  const computeMode = asStr(value, "compute_mode") === "smode_std" ? "smode_std" : "lossless";
  const controlsMode = asStr(value, "model_controls_mode") === "advanced" ? "advanced" : "simple";
  const fanMode = optimisticFan ?? (
    asStr(raw ?? {}, "overdrive_mode") !== "off" || asStr(raw ?? {}, "fan_mode") === "overdrive"
      ? "max"
      : asStr(value, "fan_mode") || "default"
  );
  const scheduling = (() => {
    const preset = asStr(value, "scheduling_preset").toLowerCase().replace(/_/g, "-");
    return ["latency", "throughput", "agent"].includes(preset) ? preset : "target-default";
  })();
  const ramPolicy = asStr(value, "ram_session_cache_policy") || "target-default";
  const ssdPolicy = asStr(value, "ssd_session_cache") || "target-default";
  const keepDashboard = asBool(value, "keep_web_dashboard_running", false);
  const dashboardLan = asBool(value, "web_dashboard_lan", false);
  const dashboardPort = asNum(value, "web_dashboard_port") ?? 8001;
  // The panel's own address, the way the app states it: the Mac's LAN IP
  // when the server knows one (a browser cannot learn it on its own), the
  // opened-with hostname until then, loopback when LAN is off.
  useEffect(() => {
    if (!keepDashboard || !dashboardLan) {
      setLanIp(null);
      return;
    }
    let cancelled = false;
    getJson<{ ipv4?: string | null }>("/admin/web/local-address")
      .then(payload => {
        if (!cancelled) {
          setLanIp(typeof payload.ipv4 === "string" && payload.ipv4 ? payload.ipv4 : null);
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [keepDashboard, dashboardLan]);
  const dashboardHost = dashboardLan
    ? (lanIp ?? (typeof window !== "undefined" ? window.location.hostname : "")) || "127.0.0.1"
    : "127.0.0.1";
  const host = asStr(value, "host") || "127.0.0.1";
  const advancedOverrides = ([
    ["speculation_mode", "auto"], ["draft_depth", null], ["adaptive_depth", null],
    ["attention_quant", "auto"], ["paged_kv_quantization", "off"],
    ["ngram_prewarm", "auto"], ["profile", "auto"],
  ] as Array<[string, unknown]>).filter(([key, fallback]) => !sameValue(value[key], fallback)).length;
  const ramGiB = machine?.unified_memory_bytes
    ? Math.floor(machine.unified_memory_bytes / (1024 ** 3)) : null;
  const memoryChoices = [8, 16, 24, 32, 48, 64, 96, 128]
    .filter(g => ramGiB === null || g <= ramGiB);
  const hasApiKey = settings.data?.has_api_key || (apiKeyTouched && typeof draft.api_key === "string" && draft.api_key.length > 0);
  const loopback = ["127.0.0.1", "localhost", "::1", ""].includes(host.trim());
  const wildcard = ["0.0.0.0", "*", "::"].includes(host.trim());

  const chooseScheduling = (preset: string) => {
    const pair = preset === "latency" ? ["serial", "latency"]
      : preset === "throughput" ? ["ar_batch", "throughput"]
      : preset === "agent" ? ["ar_batch", "agent"]
      : ["serial", "latency"];
    immediate.mutate({
      scheduling_preset: preset, scheduler_mode: pair[0], batching_preset: pair[1],
      max_active_requests: null, decode_batch_max: null, batch_wait_ms: null,
    });
  };

  const chooseFan = (mode: string) => {
    if (mode === fanMode) return;
    setOptimisticFan(mode);
    immediate.mutate({ fan_mode: mode });
  };

  const chooseOpening = (key: string, target: string) => immediate.mutate({ [key]: target });

  const launchDefaults = (() => {
    const target = asStr(raw ?? {}, "last_launch_target");
    if (["openCode", "hermes", "claudeCode", "codex", "deepseekHarness"].includes(target)) {
      return { requests: 1, batch: 1, wait: 0 };
    }
    if (["chat", "pi"].includes(target)) return { requests: 2, batch: 2, wait: 50 };
    if (target === "other") return { requests: 4, batch: 4, wait: 50 };
    return { requests: 1, batch: 1, wait: 0 };
  })();

  const showSaveBar = dirty || saveError !== null;

  const sectionPage = (id: SectionId) => (
    <section className="settings-section" id={`settings-section-${id}`} key={id}>
      {sectionHeader(id)}
      {id === "general" ? generalSection() : null}
      {id === "model" ? modelSection() : null}
      {id === "performance" ? performanceSection() : null}
      {id === "memory" ? memorySection() : null}
      {id === "cache" ? cacheSection() : null}
      {id === "clients" ? clientsSection() : null}
      {id === "cooling" ? coolingSection() : null}
      {id === "advanced" ? advancedSection() : null}
    </section>
  );

  const sectionHeader = (id: SectionId) => {
    const meta = SECTIONS.find(s => s.id === id)!;
    const Icon = meta.icon;
    return (
      <header className="settings-section-head">
        <div className="settings-section-titles">
          <span className="settings-section-title">
            <Icon size={13} strokeWidth={2.4} />
            {t(meta.title).toUpperCase()}
          </span>
          <span className="settings-section-subtitle">{t(meta.subtitle)}</span>
        </div>
      </header>
    );
  };

  // MARK: sections

  const generalSection = () => (
    <>
      <SGroup group="appearance">
        <SRow item="appearance">
          <Seg
            options={[
              { id: "system", title: t("System") },
              { id: "dark", title: t("Dark") },
              { id: "light", title: t("Light") },
            ]}
            value={theme === "cream" ? "light" : theme === "system" ? "system" : "dark"}
            onChange={id => setTheme(id === "light" ? "cream" : id === "system" ? "system" : "jet")}
          />
        </SRow>
        <SRow item="language">
          <LanguagePicker />
        </SRow>
        <SRow item="speedRecordSound">
          <Switch on={soundEnabled} onChange={() => toggleSound()} label={t("Sound on new speed record")} />
        </SRow>
      </SGroup>
      <SGroup group="chat">
        <SRow item="chatSystemPrompt" stacked>
          <textarea
            className="setg-input setg-textarea"
            aria-label={t("System prompt")}
            placeholder={t("Optional instructions for built-in Chat…")}
            value={asStr(value, "chat_system_prompt")}
            onChange={e => set("chat_system_prompt", e.target.value)}
          />
        </SRow>
      </SGroup>
      <SGroup group="startup">
        <SRow item="launchOnOpen">
          <Switch on={asBool(value, "launch_daemon_on_open", false)}
            onChange={next => set("launch_daemon_on_open", next)}
            label={t("Start MTPLX when the app opens")} />
        </SRow>
        <SRow item="autoRestart">
          <Switch on={asBool(value, "automatic_daemon_restart", false)}
            onChange={next => set("automatic_daemon_restart", next)}
            label={t("Restart this session's MTPLX after a crash")} />
        </SRow>
      </SGroup>
      <SGroup group="info">
        <SLink item="about" onClick={() => setAboutOpen(true)} />
      </SGroup>
    </>
  );

  const modelSection = () => (
    <>
      <SGroup group="modelMode">
        <SReadoutRow item="computeMode"
          readout={computeMode === "smode_std"
            ? <Readout tag={t("S-Mode")}
                text={t("Faster decode and prefill. Output can differ slightly from Default.")}
                flag="--s-mode" />
            : <Readout tag={t("Default")}
                text={t("Exact. Every token is verified against the model's weights.")} />}>
          <Seg
            options={[
              { id: "lossless", title: t("Default") },
              { id: "smode_std", title: t("S-Mode") },
            ]}
            value={computeMode}
            onChange={id => set("compute_mode", id)}
          />
        </SReadoutRow>
        <SRow item="ngramTable">
          <Seg
            options={[
              { id: "auto", title: t("Auto") },
              { id: "gpu", title: t("RAM") },
              { id: "ssd", title: t("Storage") },
            ]}
            value={["auto", "gpu", "ram", "memory"].includes(asStr(value, "ngram_table_mode"))
              ? (asStr(value, "ngram_table_mode") === "ram" || asStr(value, "ngram_table_mode") === "memory" ? "gpu" : asStr(value, "ngram_table_mode") || "auto")
              : "ssd"}
            onChange={id => set("ngram_table_mode", id)}
          />
        </SRow>
        <SRow item="memoryLimit">
          <Menu
            ariaLabel={t("Memory limit")}
            width={110}
            value={asNum(value, "memory_limit_gb") === null ? "auto" : String(asNum(value, "memory_limit_gb"))}
            onChange={id => set("memory_limit_gb", id === "auto" ? null : Number(id))}
            options={[{ id: "auto", title: t("Auto") },
              ...memoryChoices.map(g => ({ id: String(g), title: cfmt(t("%.0f GB"), [g]) }))]}
          />
        </SRow>
      </SGroup>
      <SGroup group="modelIdentity">
        <SRow item="model" stacked>
          <Field mono ariaLabel={t("Model")} value={asStr(value, "model")}
            onChange={next => set("model", next)} />
        </SRow>
        <SRow item="contextWindow">
          <div className="settings-inline">
            <Field width={110} ariaLabel={t("Context window")} placeholder={t("Auto")}
              value={asNum(value, "context_window") === null ? "" : String(asNum(value, "context_window"))}
              onChange={next => {
                const parsed = Number(next.trim());
                set("context_window", next.trim() && Number.isFinite(parsed)
                  ? Math.max(4096, Math.round(parsed / 1024) * 1024) : null);
              }} />
            <span className="settings-hint">{t("tokens")}</span>
          </div>
        </SRow>
      </SGroup>
      <SGroup group="modelFolders">
        <SRow item="modelFolders" stacked>
          <div className="settings-folders">
            <div className="settings-folder-row">
              <span className="settings-folder-title">{t("Primary")}</span>
              <Field mono ariaLabel={t("Primary")} value={asStr(value, "primary_model_directory")}
                onChange={next => set("primary_model_directory", next)} />
            </div>
            {asList(value, "additional_model_directories").map((path, index, all) => (
              <div className="settings-folder-row" key={index}>
                <span className="settings-folder-title">{cfmt(t("Additional %lld"), [index + 1])}</span>
                <Field mono ariaLabel={cfmt(t("Additional %lld"), [index + 1])} value={path}
                  onChange={next => {
                    const list = [...all];
                    list[index] = next;
                    set("additional_model_directories", list);
                  }} />
                <div className="settings-folder-tools">
                  <button type="button" disabled={index === 0} aria-label={t("Revert")}
                    onClick={() => {
                      const list = [...all];
                      [list[index - 1], list[index]] = [list[index], list[index - 1]];
                      set("additional_model_directories", list);
                    }}>
                    <ArrowUp size={11} strokeWidth={2.6} />
                  </button>
                  <button type="button" disabled={index === all.length - 1} aria-label={t("Save")}
                    onClick={() => {
                      const list = [...all];
                      [list[index + 1], list[index]] = [list[index], list[index + 1]];
                      set("additional_model_directories", list);
                    }}>
                    <ArrowDown size={11} strokeWidth={2.6} />
                  </button>
                  <button type="button" aria-label={t("Clear All")}
                    onClick={() => set("additional_model_directories", all.filter((_, i) => i !== index))}>
                    <Minus size={11} strokeWidth={2.6} />
                  </button>
                </div>
              </div>
            ))}
            <button type="button" className="setg-add"
              onClick={() => set("additional_model_directories", [...asList(value, "additional_model_directories"), ""])}>
              <Plus size={11} strokeWidth={2.6} />{t("Add folder")}
            </button>
          </div>
        </SRow>
      </SGroup>
      <SGroup group="downloads">
        <SRow item="downloadMirror">
          <Field width={240} ariaLabel={t("HF download mirror")} placeholder="https://hf-mirror.com"
            value={asStr(value, "hf_endpoint")}
            onChange={next => set("hf_endpoint", next.trim() ? next : null)} />
        </SRow>
      </SGroup>
      {advancedModelGroup()}
    </>
  );

  // Advanced Settings closes the page, shut until asked for; a search that
  // matches a row behind the header shows it.
  const advancedModelGroup = () => {
    const open = advancedOpen || search.active;
    const items = Object.keys(ITEMS).filter(id => ITEMS[id].group === "advancedModel");
    if (search.active && !items.some(id => search.matches(id))) return null;
    return (
      <div className="settings-group">
        <button type="button" className="settings-advanced-head" aria-expanded={open}
          onClick={() => setAdvancedOpen(!advancedOpen)}>
          <span className="micro-header"><span>{t("Advanced Settings")}</span></span>
          <span className="settings-advanced-trailing">
            {advancedOverrides > 0 ? (
              <span className="settings-advanced-count">{advancedOverrides}</span>
            ) : null}
            <span className="chrome-tag">{controlsMode === "advanced" ? t("Advanced") : t("Simple")}</span>
            {open ? <ChevronDown size={13} strokeWidth={2.4} /> : <ChevronRight size={13} strokeWidth={2.4} />}
          </span>
        </button>
        {open ? (
          <div className={"settings-card" + (controlsMode === "simple" ? " dimmed" : "")}>
            <SRow item="advancedControls">
              <div className="settings-inline">
                {advancedOverrides > 0 ? (
                  <button type="button" className="settings-text-button"
                    title={t("Put every setting below back on the engine's choice.")}
                    onClick={() => {
                      set("speculation_mode", "auto");
                      set("draft_depth", null);
                      set("adaptive_depth", null);
                      set("attention_quant", "auto");
                      set("paged_kv_quantization", "off");
                      set("ngram_prewarm", "auto");
                      set("profile", "auto");
                    }}>
                    {t("Reset")}
                  </button>
                ) : null}
                <Seg compact
                  options={[{ id: "simple", title: t("Simple") }, { id: "advanced", title: t("Advanced") }]}
                  value={controlsMode}
                  onChange={id => set("model_controls_mode", id)} />
              </div>
            </SRow>
            <SRow item="speculation" stacked disabled={controlsMode === "simple"}>
              <Seg compact
                options={[
                  { id: "auto", title: t("Auto") },
                  { id: "mtp", title: t("Native MTP") },
                  { id: "block-drafter", title: t("Block Drafter") },
                  { id: "off", title: t("Off") },
                ]}
                value={["auto", "mtp", "block-drafter", "off"].includes(asStr(value, "speculation_mode"))
                  ? asStr(value, "speculation_mode") : "auto"}
                onChange={id => set("speculation_mode", id)}
                disabled={controlsMode === "simple"} />
            </SRow>
            <SRow item="draftDepth" disabled={controlsMode === "simple"}>
              <Menu width={110} ariaLabel={t("Draft depth")}
                value={asNum(value, "draft_depth") === null ? "auto" : String(asNum(value, "draft_depth"))}
                onChange={id => set("draft_depth", id === "auto" ? null : Number(id))}
                options={[{ id: "auto", title: t("Auto") },
                  ...[1, 2, 3, 4].map(n => ({ id: String(n), title: String(n) }))]} />
            </SRow>
            <SRow item="adaptiveDepth" disabled={controlsMode === "simple"}>
              <Seg compact
                options={[
                  { id: "auto", title: t("Auto") },
                  { id: "on", title: t("On") },
                  { id: "off", title: t("Off") },
                ]}
                value={value.adaptive_depth === true ? "on" : value.adaptive_depth === false ? "off" : "auto"}
                onChange={id => set("adaptive_depth", id === "auto" ? null : id === "on")}
                disabled={controlsMode === "simple"} />
            </SRow>
            <SRow item="attentionQuant" stacked disabled={controlsMode === "simple"}>
              <Seg compact
                options={[
                  { id: "auto", title: t("Auto") },
                  { id: "exact", title: t("Exact") },
                  { id: "hc-q8", title: "HC-Q8" },
                  { id: "hc-q4", title: "HC-Q4" },
                ]}
                value={["auto", "exact", "hc-q8", "hc-q4"].includes(asStr(value, "attention_quant"))
                  ? asStr(value, "attention_quant") : "auto"}
                onChange={id => set("attention_quant", id)}
                disabled={controlsMode === "simple"} />
            </SRow>
            <SRow item="kvQuantization" disabled={controlsMode === "simple"}>
              <Seg compact
                options={[
                  { id: "off", title: t("Off") },
                  { id: "q8", title: "Q8" },
                  { id: "q4", title: "Q4" },
                ]}
                value={["off", "q8", "q4"].includes(asStr(value, "paged_kv_quantization"))
                  ? asStr(value, "paged_kv_quantization") : "off"}
                onChange={id => set("paged_kv_quantization", id)}
                disabled={controlsMode === "simple"} />
            </SRow>
            <SRow item="ngramPrewarm" disabled={controlsMode === "simple"}>
              <Seg compact
                options={[
                  { id: "auto", title: t("Auto") },
                  { id: "all", title: t("All") },
                  { id: "off", title: t("Off") },
                ]}
                value={["auto", "all", "off"].includes(asStr(value, "ngram_prewarm"))
                  ? asStr(value, "ngram_prewarm") : "auto"}
                onChange={id => set("ngram_prewarm", id)}
                disabled={controlsMode === "simple"} />
            </SRow>
            <SRow item="profile" stacked disabled={controlsMode === "simple"}>
              <Seg compact
                options={[
                  { id: "auto", title: t("Auto") },
                  { id: "turbo", title: t("Turbo") },
                  { id: "sustained", title: t("Sustained") },
                  { id: "performance-cold", title: t("Burst") },
                ]}
                value={["auto", "turbo", "sustained", "performance-cold"].includes(asStr(value, "profile"))
                  ? asStr(value, "profile") : "auto"}
                onChange={id => set("profile", id)}
                disabled={controlsMode === "simple"} />
            </SRow>
          </div>
        ) : null}
      </div>
    );
  };

  const performanceSection = () => (
    <>
      <SGroup group="requests">
        <SRow item="schedulingMode">
          <Menu width={190} ariaLabel={t("Mode")} value={scheduling} onChange={chooseScheduling}
            options={[
              { id: "target-default", title: t("Auto") },
              { id: "latency", title: t("Fastest response") },
              { id: "throughput", title: t("Handle multiple at once") },
              { id: "agent", title: t("Long agent tasks") },
            ]} />
        </SRow>
        <SRow item="concurrencyCap">
          <OptStepper ariaLabel={t("Requests at once")} value={asNum(value, "max_active_requests")}
            fallback={launchDefaults.requests} min={1} max={16} step={1}
            onChange={next => set("max_active_requests", next)} />
        </SRow>
      </SGroup>
      <SGroup group="batching">
        <SRow item="decodeBatchMax">
          <OptStepper ariaLabel={t("Answers per step")} value={asNum(value, "decode_batch_max")}
            fallback={launchDefaults.batch} min={1} max={16} step={1}
            onChange={next => set("decode_batch_max", next)} />
        </SRow>
        <SRow item="admissionWindow">
          <OptStepper ariaLabel={t("Wait to group requests")} value={asNum(value, "batch_wait_ms")}
            fallback={launchDefaults.wait} min={0} max={500} step={10} suffix=" ms"
            onChange={next => set("batch_wait_ms", next)} />
        </SRow>
      </SGroup>
    </>
  );

  const memorySection = () => (
    <SGroup group="memoryLimits">
      <SRow item="allowSwap">
        <Switch on={asBool(value, "allow_swap", false)}
          onChange={next => set("allow_swap", next)} label={t("Allow swap")} />
      </SRow>
    </SGroup>
  );

  const cacheSection = () => (
    <>
      <SGroup group="ramCache">
        <SRow item="ramPolicy">
          <Menu width={150} ariaLabel={t("Allocation policy")} value={ramPolicy}
            onChange={id => set("ram_session_cache_policy", id)}
            options={[
              { id: "target-default", title: t("Target default") },
              { id: "bounded", title: t("Bounded") },
              { id: "minimal", title: t("Minimal") },
            ]} />
        </SRow>
        {ramPolicy === "minimal" ? (
          <SInfo item="ramPolicy">
            <div className="settings-info-stack">
              <span className="settings-info-strong">
                {t("Effective cap")} <span className="mono">{t("1 entry / 1 GB")}</span>
              </span>
              <span>{t("Keeps one tiny RAM entry and disables block-prefix restore.")}</span>
            </div>
          </SInfo>
        ) : ramPolicy !== "target-default" ? (
          <>
            <SRow item="ramBlockPrefix">
              <Switch on={asBool(value, "ram_session_block_prefix_restore", true)}
                onChange={next => set("ram_session_block_prefix_restore", next)}
                label={t("Block-prefix restore")} />
            </SRow>
            <SRow item="ramMaxEntries">
              <OptStepper ariaLabel={t("Max entries")}
                value={asNum(value, "ram_session_cache_max_entries")} fallback={8}
                min={1} max={64} step={1}
                onChange={next => set("ram_session_cache_max_entries", next)} />
            </SRow>
            <SRow item="ramTotalCap">
              <Menu width={110} ariaLabel={t("Total RAM cap")}
                value={asStr(value, "ram_session_cache_max_size") || "auto"}
                onChange={id => set("ram_session_cache_max_size", id)}
                options={["auto", "1G", "2G", "4G", "8G", "16G", "24G", "32G", "48G"]
                  .map(size => ({ id: size, title: size === "auto" ? t("Auto") : size }))} />
            </SRow>
            <SRow item="ramPerSessionCap">
              <Menu width={110} ariaLabel={t("Per-session cap")}
                value={asStr(value, "ram_session_cache_per_session_max_size") || "auto"}
                onChange={id => set("ram_session_cache_per_session_max_size", id)}
                options={["auto", "1G", "2G", "4G", "8G", "16G", "24G", "32G"]
                  .map(size => ({ id: size, title: size === "auto" ? t("Auto") : size }))} />
            </SRow>
          </>
        ) : null}
      </SGroup>
      <SGroup group="ssdCache">
        <SRow item="ssdPolicy">
          <Menu width={150} ariaLabel={t("Policy")} value={ssdPolicy}
            onChange={id => set("ssd_session_cache", id)}
            options={[
              { id: "target-default", title: t("Target default") },
              { id: "off", title: t("Off") },
              { id: "on", title: t("Read + write") },
              { id: "write-only", title: t("Write-only") },
            ]} />
        </SRow>
        {ssdPolicy !== "off" ? (
          <>
            <SRow item="ssdFolder" stacked>
              <Field mono ariaLabel={t("Folder")} value={asStr(value, "ssd_session_cache_dir")}
                onChange={next => set("ssd_session_cache_dir", next.trim() ? next : null)} />
            </SRow>
            <SRow item="ssdMaxSize">
              <Menu width={110} ariaLabel={t("Max size")}
                value={asStr(value, "ssd_session_cache_max_size") || "auto"}
                onChange={id => set("ssd_session_cache_max_size", id)}
                options={[
                  { id: "auto", title: t("Auto") },
                  { id: "10GB", title: t("10 GB") },
                  { id: "50GB", title: t("50 GB") },
                  { id: "100GB", title: t("100 GB") },
                  { id: "250GB", title: t("250 GB") },
                  { id: "500GB", title: t("500 GB") },
                  { id: "1TB", title: t("1 TB") },
                ]} />
            </SRow>
            <SRow item="ssdMinPrompt">
              <OptStepper ariaLabel={t("Save prompts ≥")}
                value={asNum(value, "ssd_session_cache_min_prefix_tokens")} fallback={512}
                min={128} max={8192} step={128}
                display={v => cfmt(t("%lld tok"), [v ?? 0])}
                onChange={next => set("ssd_session_cache_min_prefix_tokens", next)} />
            </SRow>
          </>
        ) : null}
      </SGroup>
      <SGroup group="cacheReset"
        footer="To stop or restart the model, use the play button in the top bar.">
        <SRow item="clearCache">
          <button type="button" className="setg-danger" disabled={clearing} onClick={clearCache}>
            <Trash2 size={12} strokeWidth={2.4} />{t("Clear All")}
          </button>
        </SRow>
      </SGroup>
    </>
  );

  const OPENING_ROWS: { item: string; key: string; appName: string; own: boolean }[] = [
    { item: "piOpensIn", key: "pi_opens_in", appName: "Pi", own: false },
    { item: "openCodeOpensIn", key: "opencode_opens_in", appName: "OpenCode", own: true },
    { item: "hermesOpensIn", key: "hermes_opens_in", appName: "Hermes", own: true },
    { item: "claudeCodeOpensIn", key: "claude_code_opens_in", appName: "Claude", own: false },
    { item: "codexOpensIn", key: "codex_opens_in", appName: "Codex", own: false },
    { item: "deepseekHarnessOpensIn", key: "deepseek_harness_opens_in", appName: "DeepSeek Harness web", own: true },
  ];

  const clientsSection = () => (
    <>
      <SGroup group="connection">
        <SRow item="hostPort">
          <div className="settings-inline">
            <Field width={150} ariaLabel="Host" placeholder="127.0.0.1" value={host}
              onChange={next => set("host", next)} />
            <span className="settings-hint">:</span>
            <Field width={72} ariaLabel={t("Port")} placeholder="8000"
              value={asNum(value, "port") === null ? "" : String(asNum(value, "port"))}
              onChange={next => {
                const parsed = Number(next.trim());
                set("port", next.trim() && Number.isFinite(parsed) ? Math.round(parsed) : null);
              }} />
          </div>
        </SRow>
        {!loopback ? (
          <SInfo item="hostPort">
            <span className="settings-warning"
              style={{ color: hasApiKey ? "var(--mtplx-type-tertiary)" : "var(--mtplx-warning)" }}>
              <TriangleAlert size={11} strokeWidth={2.4} />
              {wildcard
                ? t("Serves on every interface (LAN). An API key is required.")
                : t("Non-localhost host: an API key is required.")}
            </span>
          </SInfo>
        ) : null}
        <SRow item="apiKey">
          <Field width={240} password ariaLabel={t("API key (optional)")} placeholder="none"
            value={apiKeyTouched && typeof draft.api_key === "string" ? draft.api_key : ""}
            onChange={next => {
              setApiKeyTouched(true);
              set("api_key", next);
            }} />
        </SRow>
      </SGroup>
      <SGroup group="openIn"
        footer="Shared with mtplx start: `mtplx clients` lists them, `mtplx config set pi_opens_in Ghostty` changes one.">
        {OPENING_ROWS.map(row => {
          const saved = asStr(raw ?? {}, row.key);
          const options = row.own
            ? [{ id: "app", title: cfmt(t("MTPLX's own %@ app"), [row.appName]) }]
            : row.item === "piOpensIn"
              ? []
              : [{ id: "mtplx-app", title: cfmt(t("MTPLX's own %@ app"), [row.appName]) }];
          const terminal = { id: "terminal", title: "Terminal" };
          const all = [...options, terminal];
          const current = all.some(o => o.id === saved) ? saved : all[0]?.id ?? "terminal";
          return (
            <SRow key={row.key} item={row.item}>
              <Menu width={210} ariaLabel={cfmt(t("%@ opens in"), [t(ITEMS[row.item].label)])}
                value={current} onChange={next => chooseOpening(row.key, next)}
                options={all.some(o => o.id === saved) ? all : [{ id: saved, title: saved }, ...all]} />
            </SRow>
          );
        })}
      </SGroup>
      <SGroup group="agents">
        <SRow item="agentWorkspace">
          <Field ariaLabel={t("Agent workspace")} value={asStr(value, "hermes_workspace_path")}
            onChange={next => set("hermes_workspace_path", next)} />
        </SRow>
      </SGroup>
    </>
  );

  const FAN_TIERS = [
    { id: "default", title: t("Default"), help: t("Apple's fan curve owns idle and generation.") },
    { id: "smart", title: t("Smart"), help: t("Fans stay quiet on short turns, ramp gently as heat builds, then return to auto.") },
    { id: "max", title: t("Max"), help: t("Fans pin to verified max until you change mode or stop.") },
  ];

  const coolingSection = () => (
    <SGroup group="fans">
      <SRow item="fanMode">
        <Seg options={FAN_TIERS.map(({ id, title }) => ({ id, title }))}
          value={fanMode} onChange={chooseFan} />
      </SRow>
      <SInfo item="fanMode">
        <div className="settings-fan-grid">
          {FAN_TIERS.map(tier => (
            <div className={"settings-fan-row" + (tier.id === fanMode ? " sel" : "")} key={tier.id}>
              <b style={tier.id === fanMode ? { color: "var(--mtplx-type-hi)" } : undefined}>{tier.title}</b>
              <span>{tier.help}</span>
            </div>
          ))}
        </div>
      </SInfo>
      <SRow item="thermalPolling">
        <Switch on={asBool(value, "enable_thermal_polling", false)}
          onChange={next => set("enable_thermal_polling", next)}
          label={t("Enable thermal polling")} />
      </SRow>
    </SGroup>
  );

  const advancedSection = () => (
    <>
      <SGroup group="engine">
        <SRow item="executablePath" stacked>
          <Field mono ariaLabel={t("Executable path")} placeholder={t("Auto")}
            value={asStr(value, "executable_path")}
            onChange={next => set("executable_path", next.trim() ? next : null)} />
        </SRow>
        <SRow item="streamCadence"
          caption={cfmt(t("Performance Lock overrides this to %lld ms."), [1000])}>
          <OptStepper ariaLabel={t("Stream cadence")}
            value={asNum(value, "stream_snapshot_interval_ms")} fallback={100}
            min={100} max={5000} step={50}
            display={v => cfmt(t("%lld ms"), [v ?? 0])}
            onChange={next => set("stream_snapshot_interval_ms", next)} />
        </SRow>
        <SRow item="stallWatchdog">
          <Field width={80} ariaLabel={t("Stall watchdog")} placeholder="300"
            value={asNum(value, "stream_stall_deadline_s") === null ? "" : String(asNum(value, "stream_stall_deadline_s"))}
            onChange={next => {
              const parsed = Number(next.trim());
              set("stream_stall_deadline_s", next.trim() && Number.isFinite(parsed)
                ? Math.max(0, parsed) : null);
            }} />
        </SRow>
      </SGroup>
      <SGroup group="retrieval"
        footer="Serve embeddings and reranking from this daemon. Leave empty to keep MTPLX chat-only.">
        <SRow item="embeddingModels" stacked>
          <textarea className="setg-input setg-textarea mono" rows={3}
            aria-label={t("Embedding models")} placeholder="mlx-community/Qwen3-Embedding-8B-4bit-DWQ"
            value={asList(value, "embedding_models").join("\n")}
            onChange={e => set("embedding_models",
              e.target.value.split("\n").map(s => s.trim()).filter(Boolean))} />
        </SRow>
        <SRow item="rerankerModels" stacked>
          <textarea className="setg-input setg-textarea mono" rows={3}
            aria-label={t("Reranker models")} placeholder="vserifsaglam/Qwen3-Reranker-4B-4bit-MLX"
            value={asList(value, "reranker_models").join("\n")}
            onChange={e => set("reranker_models",
              e.target.value.split("\n").map(s => s.trim()).filter(Boolean))} />
        </SRow>
        <SRow item="retrievalIdle">
          <Field width={80} ariaLabel={t("Release when idle")} placeholder="0"
            value={asNum(value, "retrieval_idle_timeout") === null ? ""
              : String((asNum(value, "retrieval_idle_timeout") ?? 0) / 60)}
            onChange={next => {
              const parsed = Number(next.trim());
              set("retrieval_idle_timeout", next.trim() && Number.isFinite(parsed)
                ? Math.max(0, parsed) * 60 : null);
            }} />
        </SRow>
        <SRow item="retrievalResident">
          <OptStepper ariaLabel={t("Models kept resident")}
            value={asNum(value, "retrieval_max_resident")} fallback={2}
            min={1} max={8} step={1}
            onChange={next => set("retrieval_max_resident", next)} />
        </SRow>
      </SGroup>
      <SGroup group="webDashboard">
        <SRow item="webDashboard">
          <Switch on={keepDashboard} onChange={next => set("keep_web_dashboard_running", next)}
            label={t("Keep web dashboard running")} />
        </SRow>
        {keepDashboard ? (
          <>
            <SRow item="webDashboardPort">
              <Field width={80} ariaLabel={t("Port")} placeholder="8001"
                value={asNum(value, "web_dashboard_port") === null ? "" : String(asNum(value, "web_dashboard_port"))}
                onChange={next => {
                  const parsed = Number(next.trim());
                  set("web_dashboard_port", next.trim() && Number.isFinite(parsed)
                    ? Math.round(parsed) : null);
                }} />
            </SRow>
            <SRow item="webDashboardLan">
              <Switch on={dashboardLan} onChange={next => set("web_dashboard_lan", next)}
                label={t("Access from local network")} />
            </SRow>
            <SInfo item="webDashboard">
              <span className="mono settings-url">
                {`http://${dashboardHost}:${dashboardPort}/`}
              </span>
              {dashboardLan ? <WebPanelQr host={dashboardHost} port={dashboardPort} /> : null}
            </SInfo>
            {dashboardLan && !hasApiKey ? (
              <SInfo item="webDashboardLan">
                <span className="settings-warning" style={{ color: "var(--mtplx-warning)" }}>
                  <TriangleAlert size={11} strokeWidth={2.4} />
                  {t("The panel is open to the local network without an API key. Anyone on the network can reach it.")}
                </span>
              </SInfo>
            ) : null}
          </>
        ) : null}
      </SGroup>
      <SGroup group="diagnostics">
        <SRow item="settingsFile" caption={settings.data?.path}>
          <button type="button" className="setg-ghost"
            onClick={() => void navigator.clipboard?.writeText(settings.data?.path ?? "")}>
            <Copy size={11} strokeWidth={2.4} />{t("Copy")}
          </button>
        </SRow>
      </SGroup>
    </>
  );

  if (settings.isPending) return <div className="stopped">{t("Connecting…")}</div>;
  if (settings.isError || !settings.data) {
    return <div className="stopped"><h1>{t("Error")}</h1><p>{settings.error?.message}</p></div>;
  }

  const navItems = SECTIONS.filter(s => !search.active ||
    Object.entries(ITEMS).some(([id, item]) => item.section === s.id && search.matches(id)));

  return (
    <SearchCtx.Provider value={search}>
      <div className="settings-layout">
        <aside className="settings-sidebar">
          <div className="settings-search">
            <Search size={11} strokeWidth={2.4} />
            <input
              aria-label={t("Search settings")}
              placeholder={t("Search settings")}
              value={searchQuery}
              onChange={e => setSearchQuery(e.target.value)}
            />
            {searchQuery ? (
              <button type="button" aria-label={t("Clear")} onClick={() => setSearchQuery("")}>
                <X size={11} strokeWidth={2.6} />
              </button>
            ) : null}
          </div>
          <nav className="settings-nav">
            {navItems.map(s => {
              const Icon = s.icon;
              const selected = !search.active && section === s.id;
              return (
                <button key={s.id} type="button" aria-current={selected ? "page" : undefined}
                  className={"settings-nav-item" + (selected ? " on" : "")}
                  onClick={() => {
                    if (search.active) {
                      document.getElementById(`settings-section-${s.id}`)
                        ?.scrollIntoView({ behavior: "smooth", block: "start" });
                    } else {
                      setSection(s.id);
                      window.scrollTo({ top: 0 });
                    }
                  }}>
                  <Icon size={12} strokeWidth={2.4} />
                  <span>{t(s.title)}</span>
                  <i className={"settings-dot" + (unsavedSections.has(s.id) ? " on" : "")}
                    aria-label={unsavedSections.has(s.id) ? t("Unsaved changes") : undefined} />
                </button>
              );
            })}
          </nav>
          <div className="settings-chips">
            {navItems.map(s => (
              <button key={s.id} type="button"
                className={"settings-chip" + (!search.active && section === s.id ? " on" : "")}
                onClick={() => setSection(s.id)}>
                {t(s.title)}
                <i className={"settings-dot" + (unsavedSections.has(s.id) ? " on" : "")} />
              </button>
            ))}
          </div>
        </aside>
        <div className="settings-divider" aria-hidden="true" />
        <div className="settings-pane">
          <div className="settings-scroll">
            {search.active ? (
              navItems.length ? navItems.map(s => sectionPage(s.id)) : (
                <div className="settings-no-match">
                  <Search size={18} strokeWidth={2} />
                  <span>{cfmt(t("No settings match “%@”."), [searchQuery.trim()])}</span>
                </div>
              )
            ) : sectionPage(section)}
          </div>
          {showSaveBar ? (
            <div className="settings-savebar" role="status">
              <i className={"settings-savebar-dot" + (saveError ? " error" : "")} />
              <div className="settings-savebar-text">
                <b>{saveError ? t("Last save error") : t("Unsaved changes")}</b>
                <span className={saveError ? "error" : ""}>{saveError ?? t("Save to apply, or revert.")}</span>
              </div>
              <button type="button" className="setg-ghost" disabled={save.isPending} onClick={revert}>
                {t("Revert")}
              </button>
              <button type="button" className="setg-prominent" disabled={save.isPending}
                onClick={() => save.mutate()}>
                {save.isPending ? <RefreshCw size={12} strokeWidth={2.4} className="spin" />
                  : restartNeeded ? <RefreshCw size={12} strokeWidth={2.4} />
                  : <CheckCircle2 size={12} strokeWidth={2.4} />}
                {restartNeeded ? t("Apply + Restart") : t("Save")}
              </button>
            </div>
          ) : null}
        </div>
      </div>
      {aboutOpen ? (
        <div className="settings-modal-backdrop" onClick={() => setAboutOpen(false)}>
          <div className="settings-modal" role="dialog" aria-label={t("About MTPLX")}
            onClick={e => e.stopPropagation()}>
            <header>
              <b>{t("About MTPLX")}</b>
              <button type="button" aria-label={t("Close chat")} onClick={() => setAboutOpen(false)}>
                <X size={13} strokeWidth={2.4} />
              </button>
            </header>
            <div className="settings-modal-body">
              <span className="settings-modal-version">MTPLX {settings.data.version ?? ""}</span>
              <span className="settings-modal-path">
                {t("Settings file")}: <code>{settings.data.path}</code>
              </span>
              <button
                type="button"
                className="settings-about-rerun"
                onClick={() => {
                  setAboutOpen(false);
                  setOnboardingOpen(true);
                }}
              >
                {t("Set up")}
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </SearchCtx.Provider>
  );
}