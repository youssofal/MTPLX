import { getJson } from "./api";

// The three settings the app and the panel sync 1:1 through the app's
// settings.json: `app_language` (the BCP 47 code LanguageStore mirrors),
// `app_appearance` (AppAppearance.rawValue: system/dark/light) and
// `sound_enabled`. The app's stores write these keys and watch the file,
// so a panel-side write applies to the running app live; this reader is
// the panel's side of the loop — what the app (or another browser) wrote.

export type AppPreferences = {
  language: string | null;
  appearance: string | null;
  sound: boolean | null;
};

const EMPTY: AppPreferences = { language: null, appearance: null, sound: null };

/** Read the synced preferences from the app's settings file. An absent or
 *  unreadable payload answers all-null: the panel keeps its own cached
 *  values until the file states otherwise. */
export async function fetchAppPreferences(): Promise<AppPreferences> {
  try {
    const payload = await getJson<{ raw?: Record<string, unknown> }>("/admin/web/app-settings");
    const raw = payload.raw ?? {};
    return {
      language: typeof raw.app_language === "string" ? raw.app_language : null,
      appearance: typeof raw.app_appearance === "string" ? raw.app_appearance : null,
      sound: typeof raw.sound_enabled === "boolean" ? raw.sound_enabled : null,
    };
  } catch {
    return EMPTY;
  }
}