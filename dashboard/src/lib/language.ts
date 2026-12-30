import { create } from "zustand";
import { postJson } from "./api";

declare const __APP_LOCALES__: Record<string, Record<string, string>>;
const tables = typeof __APP_LOCALES__ !== "undefined" ? __APP_LOCALES__ : { en: {} };
export const languages = Object.keys(tables);
const key = "mtplx.dashboard.language";
const initial = typeof window === "undefined" ? "en" : localStorage.getItem(key) ?? navigator.language;
const locale = languages.find(l => l === initial) ??
  languages.find(l => l.split("-")[0] === initial.split("-")[0]) ?? "en";

/** Resolve a code the way the panel resolves a browser preference: exact
 *  match first, then the language part. Returns null for a code the panel
 *  ships no strings for. */
export function resolveLanguage(code: string): string | null {
  return languages.find(l => l === code) ??
    languages.find(l => l.split("-")[0] === code.split("-")[0]) ?? null;
}

export function translate(code: string, text: string) {
  return tables[code]?.[text] || text;
}

/** Every shipped translation of one key, English literal first: the app
 *  reads the same set to decide whether a stored title is still the
 *  "no title yet" placeholder in any language (ChatConversationTitle.swift). */
export function localeVariants(key: string): string[] {
  const out = [key];
  for (const code of languages) {
    const value = tables[code]?.[key];
    if (value && !out.includes(value)) out.push(value);
  }
  return out;
}

export const useLanguage = create<{ code: string; choose: (code: string) => void }>((set) => ({
  code: locale,
  choose: (code) => {
    localStorage.setItem(key, code);
    set({ code });
    // 1:1 with the app: the same settings.json key the app's LanguageStore
    // writes (AppLanguage.rawValue doubles as the .lproj name the panel's
    // locale tables are keyed by); the app's file watcher applies it live.
    postJson("/admin/web/app-settings", {
      updates: { app_language: code },
    }).catch(() => undefined);
  },
}));

/** Apply the language the app's settings.json states (the app changed it,
 * or another browser did): cache + state only, no write-back. An unknown
 * code is ignored, exactly like the app's decoder ignores one. */
export function syncLanguageFromServer(code: string | null) {
  if (!code) return;
  const resolved = resolveLanguage(code);
  if (!resolved || resolved === useLanguage.getState().code) return;
  try {
    localStorage.setItem(key, resolved);
  } catch {
    // ignore
  }
  useLanguage.setState({ code: resolved });
}

export function useText() {
  const code = useLanguage(s => s.code);
  return (text: string) => translate(code, text);
}
