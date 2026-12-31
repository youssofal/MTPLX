import { languages, useLanguage, useText } from "../lib/language";

export function LanguagePicker() {
  const { code, choose } = useLanguage();
  const t = useText();
  return <select className="language" value={code} aria-label={t("Language")}
    onChange={e => choose(e.target.value)}>
    {languages.map(l => <option key={l} value={l}>
      {new Intl.DisplayNames([l], { type: "language" }).of(l)}
    </option>)}
  </select>;
}
