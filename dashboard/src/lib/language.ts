import { create } from "zustand";

const key = "mtplx.dashboard.language";
export const useLanguage = create<{ ru: boolean; toggle: () => void }>((set) => ({
  ru: typeof window !== "undefined" &&
    (localStorage.getItem(key) ?? navigator.language).startsWith("ru"),
  toggle: () => set(({ ru }) => {
    localStorage.setItem(key, ru ? "en" : "ru");
    return { ru: !ru };
  }),
}));
