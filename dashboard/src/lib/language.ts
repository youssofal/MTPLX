import { create } from "zustand";

declare const __APP_LOCALES__: Record<string, Record<string, string>>;
const tables = typeof __APP_LOCALES__ !== "undefined" ? __APP_LOCALES__ : { en: {} };
export const languages = Object.keys(tables);
const key = "mtplx.dashboard.language";
const initial = typeof window === "undefined" ? "en" : localStorage.getItem(key) ?? navigator.language;
const locale = languages.find(l => l === initial) ??
  languages.find(l => l.split("-")[0] === initial.split("-")[0]) ?? "en";

export function translate(code: string, text: string) {
  return tables[code]?.[text] || text;
}

export const useLanguage = create<{ code: string; choose: (code: string) => void }>((set) => ({
  code: locale,
  choose: (code) => {
    localStorage.setItem(key, code);
    set({ code });
  },
}));

export function useText() {
  const code = useLanguage(s => s.code);
  return (text: string) => translate(code, text);
}
