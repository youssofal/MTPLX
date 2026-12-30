// Web port of the app's first-launch wizard (Views/Onboarding/*):
// OnboardingStepContainer.swift (card + footer + progress capsule),
// OnboardingPrimaryButton, and the seven steps in OnboardingStep order
// (language, welcome, hardwareScan, modelPick, runtimeSetup, download,
// tune). The wizard gates the panel on first launch (a localStorage flag),
// can be skipped with "Skip for now", and reopens from the About sheet.
//
// The steps use the panel's existing capabilities instead of the app's
// subprocesses: the language list is the dashboard's, the hardware summary
// reads the engine snapshot's machine info, model rows come from
// /admin/web/models with the Hugging Face row probing through
// /admin/web/probe, downloads run through the panel's pull job with its
// progress stream, and the tune step renders the app's safe-default card
// because the browser cannot run the tune benchmark. Honest downscale
// recorded in MEMORY.md.

import { useEffect, useState, type ReactNode } from "react";
import { ArrowRight, Check, ChevronLeft, Cpu, Search, ShieldCheck, Zap } from "lucide-react";
import wordmark from "../../../apps/MTPLXApp/Sources/MTPLXAppHost/Resources/Wordmark/Wordmark.png";
import { languages, useLanguage, useText } from "../lib/language";
import { cfmt, fill, fmt } from "../lib/format";
import { getJson, postJson } from "../lib/api";
import { useDashboardStore } from "../state/store";
import { displayModel, usePanel } from "./Management";

const STEPS = [
  "language",
  "welcome",
  "hardwareScan",
  "modelPick",
  "runtimeSetup",
  "download",
  "tune",
] as const;

// The rows of `GET /admin/web/models` (a projection of `mtplx models
// --json`): id, display name and the absolute local path.
type ModelEntry = {
  id?: string;
  name?: string;
  path?: string;
  size_bytes?: number;
};

type ModelPick =
  | { kind: "installed"; path: string; label: string }
  | { kind: "repo"; repo: string }
  | null;

function languageName(code: string): string {
  try {
    return new Intl.DisplayNames([code], { type: "language" }).of(code) ?? code;
  } catch {
    return code;
  }
}

// MARK: - Container (OnboardingStepContainer.swift)

function StepContainer(props: {
  title?: string;
  subtitle?: string;
  stepIndex: number;
  onBack?: () => void;
  centerPrimary?: boolean;
  primary: ReactNode;
  children: ReactNode;
}) {
  const t = useText();
  const fraction = (props.stepIndex + 1) / STEPS.length;
  return (
    <div className="ob-stage">
      <div className="ob-card" key={STEPS[props.stepIndex]}>
        {props.title ? (
          <div className="ob-head">
            <h1>{props.title}</h1>
            {props.subtitle && <p>{props.subtitle}</p>}
          </div>
        ) : null}
        <div className={props.title ? "ob-body" : "ob-body ob-body-plain"}>{props.children}</div>
        <div className={`ob-foot${props.centerPrimary ? " ob-foot-center" : ""}`}>
          {props.centerPrimary ? (
            props.primary
          ) : (
            <>
              {props.onBack && (
                <button className="ob-back" onClick={props.onBack} aria-label={t("Back to previous step")}>
                  <ChevronLeft size={11} strokeWidth={2.6} />
                  {t("Back")}
                </button>
              )}
              <span className="ob-foot-spacer" />
              {props.primary}
            </>
          )}
        </div>
      </div>
      <div className="ob-progress" aria-hidden="true">
        <span className="ob-track">
          <i style={{ width: `${Math.max(8, fraction * 100)}%` }} />
        </span>
        <b>{cfmt(t("Step %lld of %lld"), [props.stepIndex + 1, STEPS.length])}</b>
      </div>
    </div>
  );
}

// MARK: - Primary button (OnboardingPrimaryButton.swift)

function PrimaryButton(props: { title: string; enabled?: boolean; onClick: () => void }) {
  const enabled = props.enabled !== false;
  return (
    <button
      className={`ob-cta${enabled ? "" : " dim"}`}
      disabled={!enabled}
      onClick={props.onClick}
    >
      {props.title}
      <ArrowRight size={11} strokeWidth={3} style={{ opacity: enabled ? 1 : 0 }} />
    </button>
  );
}

// MARK: - Overlay

export function OnboardingOverlay({ onDone }: { onDone: () => void }) {
  const t = useText();
  const { code, choose } = useLanguage();
  const finishOnboarding = useDashboardStore((s) => s.finishOnboarding);
  const setOnboardingOpen = useDashboardStore((s) => s.setOnboardingOpen);
  const machine = useDashboardStore((s) => s.snapshot?.machine ?? null);
  const { status } = usePanel();

  const [step, setStep] = useState(0);
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [version, setVersion] = useState<string | null>(null);
  const [pick, setPick] = useState<ModelPick>(null);
  const [repoInput, setRepoInput] = useState("");
  const [probeState, setProbeState] = useState<"idle" | "checking" | "ok" | "failed">("idle");
  const [probeError, setProbeError] = useState<string | null>(null);
  const [scanRevealed, setScanRevealed] = useState(false);
  const [download, setDownload] = useState<"idle" | "running" | "failed">("idle");
  const [saveError, setSaveError] = useState<string | null>(null);

  const goNext = () => setStep((s) => Math.min(STEPS.length - 1, s + 1));
  const goBack = () => setStep((s) => Math.max(0, s - 1));

  // Esc steps backwards through the flow, like the app.
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.key !== "Escape") return;
      if (step > 0) {
        event.preventDefault();
        goBack();
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [step]);

  // Model rows and the runtime version load once.
  useEffect(() => {
    getJson<ModelEntry[]>("/admin/web/models")
      .then((list) => setModels(Array.isArray(list) ? list : []))
      .catch(() => setModels([]));
    getJson<{ version: string | null }>("/admin/web/app-settings")
      .then((payload) => setVersion(payload.version ?? null))
      .catch(() => setVersion(null));
  }, []);

  // The hardware scan holds the ring briefly, then reveals (the app's
  // choreography); the machine info comes from the engine snapshot.
  useEffect(() => {
    if (step !== 2 || scanRevealed) return;
    const timer = window.setTimeout(() => setScanRevealed(true), 1150);
    return () => window.clearTimeout(timer);
  }, [step, scanRevealed]);

  const pull = status?.pull ?? null;
  const downloadFailed = pull?.exit != null && pull.exit !== 0;
  const downloadDone = pull?.exit === 0;

  // An installed pick skips the download step, like the app: the card says
  // so and the flow moves on by itself.
  const skipDownload = pick?.kind === "installed";
  useEffect(() => {
    if (step !== 5 || !skipDownload) return;
    const timer = window.setTimeout(goNext, 1200);
    return () => window.clearTimeout(timer);
  }, [step, skipDownload]);

  const modelLabel = displayModel(status?.model) ?? t("Model");

  const complete = () => {
    // The app stamps Apple-epoch seconds (JSONEncoder's default date
    // strategy, read back by Python as +978 307 200 for Unix) under
    // snake_case keys — the panel writes the exact same fields so the
    // app's onboarding gate reads the wizard's completion.
    const appleNow = Math.round(Date.now() / 1000) - 978_307_200;
    const updates: Record<string, unknown> = {
      onboarding_completed_at: appleNow,
      language_prompt_completed_at: appleNow,
    };
    if (pick?.kind === "installed") updates.model = pick.path;
    if (pick?.kind === "repo") updates.model = pick.repo;
    postJson<{ ok: boolean }>("/admin/web/app-settings", { updates })
      .then(() => {
        setSaveError(null);
        finishOnboarding();
        onDone();
      })
      .catch((error: unknown) => {
        setSaveError(error instanceof Error ? error.message : t("Something went wrong."));
      });
  };

  const startDownload = () => {
    if (pick?.kind !== "repo") return;
    setDownload("running");
    postJson<{ ok: boolean }>("/admin/web/pull", { repo: pick.repo }).catch((error: unknown) => {
      setDownload("failed");
      setProbeError(error instanceof Error ? error.message : null);
    });
  };

  const stopDownload = () => {
    postJson<Record<string, unknown>>("/admin/web/cancel", {}).catch(() => undefined);
    setDownload("failed");
  };

  const checkRepo = () => {
    const repo = repoInput.trim();
    if (!repo) return;
    setProbeState("checking");
    setProbeError(null);
    postJson<Record<string, unknown>>("/admin/web/probe", { repo })
      .then(() => {
        setProbeState("ok");
        setPick({ kind: "repo", repo });
      })
      .catch((error: unknown) => {
        setProbeState("failed");
        setProbeError(error instanceof Error ? error.message : t("Something went wrong."));
      });
  };

  const gib = machine?.unified_memory_bytes
    ? Math.round(machine.unified_memory_bytes / 1_073_741_824)
    : null;

  const progress = pull?.progress;
  const totalBytes = Number(progress?.total_bytes ?? 0);
  const fraction = totalBytes > 0
    ? Math.min(1, Number(progress?.size_bytes ?? 0) / totalBytes)
    : 0;

  let body: React.ReactNode = null;
  if (step === 0) {
    body = (
      <StepContainer
        title={t("Choose your language")}
        subtitle={t("MTPLX will use this language everywhere. You can change it later in Settings.")}
        stepIndex={0}
        primary={<PrimaryButton title={t("Continue")} onClick={goNext} />}
      >
        <div className="ob-lang-list">
          {languages.map((lang) => (
            <button
              key={lang}
              className={`ob-lang${lang === code ? " selected" : ""}`}
              onClick={() => choose(lang)}
            >
              {languageName(lang)}
            </button>
          ))}
        </div>
      </StepContainer>
    );
  } else if (step === 1) {
    body = (
      <StepContainer
        stepIndex={1}
        centerPrimary
        primary={<PrimaryButton title={t("Get Started")} onClick={goNext} />}
      >
        <div className="ob-welcome">
          <img src={wordmark} alt="MTPLX" className="ob-wordmark" />
          <p className="ob-tagline">{t("The fastest way to run local AI.")}</p>
          <div className="ob-pills">
            <span className="ob-pill"><Zap size={11} strokeWidth={2.4} />{t("2–3× faster")}</span>
            <span className="ob-pill"><Cpu size={11} strokeWidth={2.4} />{t("Auto-tuned")}</span>
            <span className="ob-pill"><ShieldCheck size={11} strokeWidth={2.4} />{t("On-device")}</span>
          </div>
        </div>
      </StepContainer>
    );
  } else if (step === 2) {
    body = (
      <StepContainer
        title={t("Your Mac")}
        subtitle={t("Optimizing setup for your hardware.")}
        stepIndex={2}
        onBack={goBack}
        primary={<PrimaryButton title={t("Next")} enabled={scanRevealed} onClick={goNext} />}
      >
        <div className="ob-scan">
          <span className="ob-ring" aria-hidden="true">
            <svg width="80" height="80" viewBox="0 0 80 80">
              <circle cx="40" cy="40" r="38" fill="none" stroke="var(--mtplx-separator)" strokeWidth="4" />
              <circle
                cx="40" cy="40" r="38" fill="none"
                stroke="var(--mtplx-type-body)" strokeWidth="4" strokeLinecap="round"
                strokeDasharray={2 * Math.PI * 38}
                strokeDashoffset={2 * Math.PI * 38 * (1 - (scanRevealed ? 1 : 0.85))}
                transform="rotate(-90 40 40)"
                style={{ transition: "stroke-dashoffset .85s ease-in-out" }}
              />
            </svg>
            {scanRevealed ? <Check size={28} strokeWidth={2.6} /> : <Cpu size={28} strokeWidth={1.8} />}
          </span>
          {scanRevealed && (
            <div className="ob-hw">
              {machine?.chip && <b className="ob-hw-chip">{machine.chip}</b>}
              <div className="ob-hw-stats">
                {gib !== null && (
                  <span className="ob-stat">
                    <b>{cfmt(t("%.0f GB"), [gib])}</b>
                    <i>{t("Unified Memory")}</i>
                  </span>
                )}
              </div>
            </div>
          )}
        </div>
      </StepContainer>
    );
  } else if (step === 3) {
    body = (
      <StepContainer
        title={t("Recommended models")}
        subtitle={
          machine?.chip && gib !== null
            ? cfmt(t("Chosen for %@ with %.0f GB unified memory."), [machine.chip, gib])
            : t("Chosen for Apple Silicon and MTPLX speed.")
        }
        stepIndex={3}
        onBack={goBack}
        primary={<PrimaryButton title={t("Next")} enabled={pick !== null} onClick={goNext} />}
      >
        <div className="ob-models">
          {models.map((entry) => {
            // The app's completion writes the absolute local path when the
            // model is installed, so the pick carries `path` (the folder),
            // falling back to the id for rows without one.
            const path = entry.path ?? entry.id ?? "";
            const selected = pick?.kind === "installed" && pick.path === path;
            return (
              <button
                key={path}
                className={`ob-model-row${selected ? " selected" : ""}`}
                onClick={() => setPick({ kind: "installed", path, label: entry.name ?? path })}
              >
                <span className="ob-model-title">{entry.name ?? entry.id ?? path}</span>
                <span className="ob-badges">
                  <span className="ob-badge installed">{t("Installed")}</span>
                </span>
              </button>
            );
          })}
          <div className={`ob-model-row ob-hf${pick?.kind === "repo" ? " selected" : ""}`}>
            <span className="ob-model-title">{t("Use a different model from Hugging Face")}</span>
            <span className="ob-model-sub">{t("Paste any org/repo with MTPLX weights.")}</span>
            <span className="ob-hf-row">
              <input
                value={repoInput}
                placeholder="org/repo"
                aria-label={t("Use a different model from Hugging Face")}
                onChange={(e) => setRepoInput(e.target.value)}
              />
              <button
                className="ob-check"
                disabled={probeState === "checking" || repoInput.trim().length === 0}
                onClick={checkRepo}
              >
                <Search size={11} strokeWidth={2.4} />
                {probeState === "checking" ? t("Checking...") : t("Check Model")}
              </button>
            </span>
            {probeError && <span className="ob-probe-error">{probeError}</span>}
          </div>
        </div>
      </StepContainer>
    );
  } else if (step === 4) {
    body = (
      <StepContainer
        title={t("Setting up MTPLX")}
        subtitle={t("Engine, fan control, and your command line: a one-time setup.")}
        stepIndex={4}
        onBack={goBack}
        primary={<PrimaryButton title={t("Continue")} onClick={goNext} />}
      >
        <div className="ob-runtime">
          <div className="ob-runtime-row done">
            <Check size={15} strokeWidth={2.4} />
            <span className="ob-runtime-text">
              <b>{t("MTPLX engine")}</b>
              {version && <i>{version}</i>}
            </span>
          </div>
        </div>
      </StepContainer>
    );
  } else if (step === 5) {
    const running = download === "running" && !downloadDone && !downloadFailed;
    body = (
      <StepContainer
        title={t("Download model")}
        subtitle={t("Files land in ~/.mtplx/models. Resume is automatic.")}
        stepIndex={5}
        onBack={running ? undefined : goBack}
        primary={
          skipDownload ? (
            <PrimaryButton title={t("Skipping...")} enabled={false} onClick={() => undefined} />
          ) : running ? (
            <PrimaryButton title={t("Stop")} onClick={stopDownload} />
          ) : downloadFailed ? (
            <PrimaryButton title={t("Retry")} onClick={startDownload} />
          ) : downloadDone ? (
            <PrimaryButton title={t("Continue")} onClick={goNext} />
          ) : (
            <PrimaryButton title={t("Start download")} onClick={startDownload} />
          )
        }
      >
        {skipDownload ? (
          <div className="ob-download-done">
            <Check size={22} strokeWidth={2.4} />
            <b>{t("Already on your Mac")}</b>
            <i>{t("Skipping download. Moving on.")}</i>
          </div>
        ) : (
          <div className="ob-download">
            <span className="ob-progress-ring" aria-hidden="true">
              <svg width="80" height="80" viewBox="0 0 80 80">
                <circle cx="40" cy="40" r="38" fill="none" stroke="var(--mtplx-separator)" strokeWidth="4" />
                <circle
                  cx="40" cy="40" r="38" fill="none"
                  stroke="var(--mtplx-type-body)" strokeWidth="4" strokeLinecap="round"
                  strokeDasharray={2 * Math.PI * 38}
                  strokeDashoffset={2 * Math.PI * 38 * (1 - fraction)}
                  transform="rotate(-90 40 40)"
                  style={{ transition: "stroke-dashoffset .4s ease-out" }}
                />
              </svg>
            </span>
            {progress && (
              <span className="ob-download-meta">
                <b>{fmt.fileSize(Number(progress.size_bytes ?? 0))}</b>
                <i>{fill(t("of %@"), [fmt.fileSize(Number(progress.total_bytes ?? 0), 2)])}</i>
              </span>
            )}
            {downloadFailed && (
              <span className="ob-probe-error">{t("Download failed")}</span>
            )}
            {downloadDone && (
              <span className="ob-download-done-label">{t("Downloaded")}</span>
            )}
          </div>
        )}
      </StepContainer>
    );
  } else {
    body = (
      <StepContainer
        title={t("You're set")}
        stepIndex={6}
        onBack={goBack}
        primary={<PrimaryButton title={t("Open Dashboard")} onClick={complete} />}
      >
        <div className="ob-tune">
          <div className="ob-tune-card">
            <b>{fill(t("%@ is ready."), [modelLabel])}</b>
            <i>{t("MTPLX picks the draft settings for this model.")}</i>
          </div>
          {saveError && <span className="ob-probe-error">{saveError}</span>}
        </div>
      </StepContainer>
    );
  }

  return (
    <div className="ob-overlay" role="dialog" aria-label="MTPLX">
      {body}
      <button
        className="ob-skip"
        onClick={() => {
          // The app has no skip: completion is the only way to stamp
          // `onboarding_completed_at`. The panel's escape hatch is a
          // session dismissal only — nothing is written, so the wizard
          // comes back on the next load until it is truly completed.
          setOnboardingOpen(false);
          onDone();
        }}
      >
        {t("Skip for now")}
      </button>
    </div>
  );
}