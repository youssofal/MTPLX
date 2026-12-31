// Web port of the app's BenchmarkOverlay (Views/Benchmark/*): the AIME 2026
// full-screen surface — header with state-tinted hero chip and live stats,
// the pre-run hero + previous runs, the 10×3 question grid, the live card
// (problem, reasoning stream, answer hero, telemetry strip), the post-run
// summary and the per-question review sheet. State comes from the engine's
// benchmark API: GET /v1/mtplx/benchmarks/aime/{active,<run_id>,history}
// polled, plus the SSE stream for the live reasoning/answer deltas.
// Closing the overlay never cancels a run (BenchmarkOverlay.swift); a
// terminal run stays presented until "Clear run" (or the close puck, which
// mirrors the app's clear-on-terminal-close) discards it.
import { useEffect, useRef, useState, type ReactNode } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  BadgeCheck,
  CircleHelp,
  Hourglass,
  Image as ImageIcon,
  OctagonX,
  Pause,
  Play,
  RefreshCw,
  RotateCw,
  Sigma,
  SkipForward,
  TriangleAlert,
  X,
  Zap,
} from "lucide-react";
import wordmark from "../../../apps/MTPLXApp/Sources/MTPLXAppHost/Resources/Wordmark/Wordmark.png";
import { cfmt } from "../lib/format";
import { useText } from "../lib/language";
import { getJson, postJson } from "../lib/api";
import { useDashboardStore, usePrimaryActivePrefill } from "../state/store";
import { usePanel } from "./Management";

const aime = "/v1/mtplx/benchmarks/aime/";
const QUICK_QUESTION_LIMIT = 3;

type RunStateName = "idle" | "running" | "paused" | "done" | "cancelled" | "error";
type QuestionStatus = "pending" | "correct" | "wrong" | "abstain";

type QuestionRow = {
  idx: number;
  id: string;
  set: string;
  expected: number | null;
  extracted: number | null;
  status: QuestionStatus;
  durationMs: number | null;
  reasoningTokens: number;
  answerTokens: number;
  problemText: string;
  reasoning: string;
};

type Snapshot = {
  run_id: string;
  state: RunStateName;
  model: string;
  total: number;
  score: number;
  accuracy: number | null;
  current_idx: number;
  current_request_id: string | null;
  started_at: string | number | null;
  elapsed_ms: number | null;
  paused: boolean;
  per_question: {
    idx: number;
    id: string;
    set: string;
    expected: number;
    extracted: number | null;
    status: string | null;
    duration_ms: number | null;
    reasoning_token_count: number;
    answer_token_count: number;
  }[];
};

type HistoryRun = {
  run_id: string;
  state: string;
  score: number;
  total: number;
  accuracy: number | null;
  duration_ms: number | null;
  model: string;
  ended_at: string | null;
};

type VerificationState = {
  running: boolean;
  resolution: string | null;
  proposed: number | null;
  verified: number | null;
  verifierAnswers: (number | null)[];
};

// The app derives the in-set problem number from the run position the same
// way (BenchmarkOrchestrator.swift: idx <= 15 ? idx : idx - 15); the stream
// events carry id/set but not index.
function problemIndex(idx: number): number {
  return idx <= 15 ? idx : idx - 15;
}

// Mirrors LiveAnswerExtractor: keep an 8192-char tail, take the last
// \boxed{<int>} found in it.
function extractBoxed(tail: string): number | null {
  const matches = [...tail.matchAll(/\\boxed\{(\d+)\}/g)];
  const last = matches[matches.length - 1];
  return last ? Number(last[1]) : null;
}

function wordCount(text: string): number {
  return text ? text.split(/\s+/).filter(Boolean).length : 0;
}

function problemCleaned(raw: string): string {
  return raw.replace(/\[asy\][\s\S]*?\[\/asy\]/g, "").trim();
}

function elapsedString(seconds: number): string {
  const total = Math.max(0, Math.trunc(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
}

function durationString(ms: number, t: (s: string) => string): string {
  const seconds = ms / 1000;
  if (seconds < 60) return `${Math.round(seconds)}s`;
  return cfmt(t("%lldm %llds"), [Math.floor(seconds / 60), Math.trunc(seconds) % 60]);
}

// Score banding shared by the summary hero and the history rows
// (BenchSummaryCard / BenchHistoryRow): 90%+ success, 70%+ chrome, 50%+
// warning, else danger; cancelled/error keep their semantic color.
function scoreColor(state: RunStateName, score: number, total: number): string {
  if (state === "error") return "var(--mtplx-danger)";
  if (state === "cancelled") return "var(--mtplx-warning)";
  const rate = total > 0 ? score / total : 0;
  if (rate >= 0.9) return "var(--mtplx-success)";
  if (rate >= 0.7) return "var(--mtplx-accent-chrome)";
  if (rate >= 0.5) return "var(--mtplx-warning)";
  return "var(--mtplx-danger)";
}

export function BenchmarkOverlay() {
  const open = useDashboardStore((s) => s.benchmarkOpen);
  if (!open) return null;
  return <BenchmarkSurface />;
}

function BenchmarkSurface() {
  const t = useText();
  const cache = useQueryClient();
  const { status: panel, command } = usePanel();
  const engineRunning = panel?.state === "running";
  const setOpen = useDashboardStore((s) => s.setBenchmarkOpen);

  const [shownRunId, setShownRunId] = useState<string | null>(null);
  const [startPending, setStartPending] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [pausePending, setPausePending] = useState(false);
  const [skipPending, setSkipPending] = useState(false);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const [problemExpanded, setProblemExpanded] = useState(false);
  const [rows, setRows] = useState<QuestionRow[]>([]);
  const [live, setLive] = useState({ reasoning: "", answer: "", extracted: null as number | null });
  const [verification, setVerification] = useState<VerificationState | null>(null);
  const [tick, setTick] = useState(0);
  const liveRef = useRef(live);
  liveRef.current = live;
  const tailRef = useRef("");
  const rowsRef = useRef<QuestionRow[]>([]);
  rowsRef.current = rows;
  const lastQuestionRef = useRef<{ idx: number; id: string; set: string; problem: string } | null>(null);

  const history = useQuery({
    queryKey: ["aime-history"],
    queryFn: () => getJson<{ runs: HistoryRun[] }>(aime + "history"),
    retry: false,
  });
  const active = useQuery({
    queryKey: ["aime-active"],
    queryFn: () => getJson<{ active_run_id: string | null }>(aime + "active"),
    refetchInterval: 2500,
    retry: false,
  });

  // An active run hydrates the overlay; a terminal snapshot stays presented
  // (the app keeps it until discarded).
  useEffect(() => {
    const id = active.data?.active_run_id;
    if (id && !shownRunId) setShownRunId(id);
  }, [active.data, shownRunId]);

  const [snap, setSnap] = useState<Snapshot | null>(null);
  const runFetch = useMutation({
    mutationFn: () => getJson<Snapshot>(aime + encodeURIComponent(shownRunId as string)),
    onSuccess: (data) => setSnap(data),
  });
  const state0: RunStateName = snap?.state ?? "idle";
  const terminal0 = state0 === "done" || state0 === "cancelled" || state0 === "error";
  useEffect(() => {
    if (!shownRunId) {
      setSnap(null);
      return;
    }
    // One fetch on mount / state flip, then a poll while the run is live;
    // a terminal snapshot stops polling (the presented run stays on screen).
    runFetch.mutate();
    if (terminal0) return;
    const id = window.setInterval(() => runFetch.mutate(), 2000);
    return () => window.clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shownRunId, terminal0]);

  const state: RunStateName = state0;
  const terminal = terminal0;

  // Merge each snapshot into the rows, keeping the live-captured problem
  // text and reasoning transcript (the snapshot carries counts, not text).
  // A question_started that landed before the first snapshot is re-applied
  // from lastQuestionRef so the live card never waits on the poll.
  useEffect(() => {
    if (!snap) return;
    setRows(() => {
      const seeded = snap.per_question.map((q) => {
        const old = rowsRef.current.find((p) => p.idx === q.idx);
        const status = (q.status ?? "pending") as QuestionStatus;
        return {
          idx: q.idx,
          id: q.id,
          set: q.set,
          expected: q.expected,
          extracted: q.extracted ?? old?.extracted ?? null,
          status,
          durationMs: q.duration_ms ?? old?.durationMs ?? null,
          reasoningTokens: q.reasoning_token_count ?? old?.reasoningTokens ?? 0,
          answerTokens: q.answer_token_count ?? old?.answerTokens ?? 0,
          problemText: old?.problemText ?? "",
          reasoning: old?.reasoning ?? "",
        };
      });
      const question = lastQuestionRef.current;
      if (question) {
        const i = seeded.findIndex((r) => r.idx === question.idx);
        if (i >= 0) {
          seeded[i] = {
            ...seeded[i],
            id: question.id || seeded[i].id,
            set: question.set || seeded[i].set,
            problemText: question.problem,
          };
        }
      }
      return seeded;
    });
  }, [snap]);

  // A paused snapshot clears the optimistic "Pausing…" flag.
  useEffect(() => {
    if (snap?.state === "paused") setPausePending(false);
  }, [snap?.state]);

  // The daemon reports `idle` when no run exists: nothing is presented, so
  // fall back to the empty state (the app's orchestrator sits in .idle).
  useEffect(() => {
    if (snap?.state === "idle") {
      setShownRunId(null);
      setSnap(null);
      setRows([]);
    }
  }, [snap?.state]);

  // Live stream: reasoning/answer deltas, verification, question results.
  useEffect(() => {
    if (!shownRunId || terminal) return;
    const source = new EventSource(aime + encodeURIComponent(shownRunId) + "/stream");
    const on = (name: string, fn: (data: Record<string, unknown>) => void) =>
      source.addEventListener(name, (event) => {
        try {
          fn(JSON.parse((event as MessageEvent).data) as Record<string, unknown>);
        } catch {
          // keep-alive / malformed frames are ignored like the app's decoder
        }
      });
    const refetch = () => runFetch.mutate();
    on("question_started", (d) => {
      const idx = Number(d.idx);
      lastQuestionRef.current = {
        idx,
        id: String(d.id ?? ""),
        set: String(d.set ?? ""),
        problem: String(d.problem ?? ""),
      };
      setRows((prev) =>
        prev.map((r) =>
          r.idx === idx
            ? { ...r, id: String(d.id ?? r.id), set: String(d.set ?? r.set), problemText: String(d.problem ?? ""), status: "pending", extracted: null }
            : r,
        ),
      );
      tailRef.current = "";
      setLive({ reasoning: "", answer: "", extracted: null });
      setVerification(null);
      setPausePending(false);
      setSkipPending(false);
    });
    on("reasoning_delta", (d) => {
      const text = String(d.text ?? "");
      if (text) setLive((v) => ({ ...v, reasoning: v.reasoning + text }));
    });
    on("answer_delta", (d) => {
      const text = String(d.text ?? "");
      if (!text) return;
      tailRef.current = (tailRef.current + text).slice(-8192);
      const boxed = extractBoxed(tailRef.current);
      setLive((v) => ({ ...v, answer: v.answer + text, extracted: boxed ?? v.extracted }));
    });
    on("answer_verification_started", (d) =>
      setVerification({
        running: true,
        resolution: null,
        proposed: (d.proposed_answer as number | null) ?? null,
        verified: null,
        verifierAnswers: [],
      }),
    );
    on("answer_verification_done", (d) =>
      setVerification({
        running: false,
        resolution: (d.resolution as string | null) ?? null,
        proposed: (d.proposed_answer as number | null) ?? null,
        verified: (d.verified_answer as number | null) ?? null,
        verifierAnswers: (d.verifier_answers as (number | null)[]) ?? [],
      }),
    );
    on("question_done", (d) => {
      const idx = Number(d.idx);
      setRows((prev) =>
        prev.map((r) =>
          r.idx === idx
            ? {
                ...r,
                extracted: (d.extracted as number | null) ?? r.extracted,
                expected: (d.expected as number | null) ?? r.expected,
                status: (d.status as QuestionStatus | undefined) ?? "pending",
                durationMs: (d.duration_ms as number | null) ?? r.durationMs,
                reasoningTokens: (d.reasoning_token_count as number | undefined) ?? r.reasoningTokens,
                answerTokens: (d.answer_token_count as number | undefined) ?? r.answerTokens,
                reasoning: liveRef.current.reasoning,
              }
            : r,
        ),
      );
      refetch();
    });
    on("run_paused", () => {
      setPausePending(false);
      refetch();
    });
    on("run_resumed", refetch);
    const settled = (d: Record<string, unknown>) => {
      const message = typeof d.message === "string" ? d.message : typeof d.error === "string" ? d.error : null;
      if (message) setErrorBanner(message);
      refetch();
      void cache.invalidateQueries({ queryKey: ["aime-history"] });
    };
    on("run_done", settled);
    on("run_cancelled", settled);
    on("error", settled);
    return () => source.close();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shownRunId, terminal]);

  // Elapsed ticks once a second while the run is live.
  useEffect(() => {
    if (terminal) return;
    const id = window.setInterval(() => setTick((v) => v + 1), 1000);
    return () => window.clearInterval(id);
  }, [terminal]);
  void tick;

  const elapsedS = terminal
    ? (snap?.elapsed_ms ?? 0) / 1000
    : snap?.started_at
      ? (Date.now() - (typeof snap.started_at === "number" ? snap.started_at * 1000 : Date.parse(snap.started_at))) / 1000
      : 0;
  const total = snap?.total ?? 0;
  const score = snap?.score ?? 0;
  const resolved = terminal || state === "running" || state === "paused"
    ? rows.filter((r) => r.status !== "pending").length
    : 0;
  const currentIdx = snap?.current_idx ?? 0;
  const currentRow = rows.find((r) => r.idx === currentIdx) ?? null;
  const answerGraded = !!currentRow && currentRow.status !== "pending";

  const start = (limit?: number) => {
    if (startPending) return;
    if (!engineRunning) {
      // The app's orchestrator loads the model first; on the web the CTA
      // hands the start to the panel command instead (startButtonTitle's
      // "Start" branch).
      command.mutate({ action: "start" });
      return;
    }
    setStartPending(true);
    postJson<{ run_id: string }>(aime + "start", {
      year: 2026,
      ...(limit ? { question_limit: limit } : {}),
    })
      .then((res) => {
        setShownRunId(res.run_id);
        setRows([]);
        lastQuestionRef.current = null;
        setLive({ reasoning: "", answer: "", extracted: null });
        setVerification(null);
        setErrorBanner(null);
      })
      .catch((err: Error) => {
        if (err.message.includes("run_in_progress")) {
          setErrorBanner(t("Another AIME run is already active."));
          void active.refetch();
        } else {
          setErrorBanner(cfmt(t("Failed to start AIME run: %@"), [err.message]));
        }
      })
      .finally(() => setStartPending(false));
  };

  const act = (action: "pause" | "resume" | "skip" | "cancel") => {
    if (!shownRunId) return;
    if (action === "pause") setPausePending(true);
    if (action === "skip") setSkipPending(true);
    postJson(aime + encodeURIComponent(shownRunId) + "/" + action, {})
      .then(() => runFetch.mutate())
      .catch((err: Error) => setErrorBanner(err.message))
      .finally(() => {
        setPausePending(false);
        setSkipPending(false);
      });
  };

  const clearPresentedRun = () => {
    setShownRunId(null);
    setSnap(null);
    setRows([]);
    setSelectedIdx(null);
    void history.refetch();
  };

  // Close puck / Esc: a terminal run is cleared back to the empty state; a
  // live run only hides (the run keeps going, like the app).
  const handleClose = () => {
    if (terminal) {
      clearPresentedRun();
      return;
    }
    setOpen(false);
  };

  useEffect(() => {
    function handler(e: KeyboardEvent) {
      if (e.key === "Escape" && selectedIdx !== null) {
        setSelectedIdx(null);
        return;
      }
      if (e.key === "Escape") handleClose();
    }
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedIdx, terminal, shownRunId]);

  const startTitle = startPending
    ? engineRunning
      ? t("Starting AIME...")
      : t("Starting runtime...")
    : engineRunning
      ? t("Run AIME 2026")
      : t("Start");
  const startIcon = startPending ? <Hourglass size={11} strokeWidth={2.6} /> : <Play size={11} fill="currentColor" strokeWidth={2.6} />;

  const runLabel = total > 0 && total < 30 ? cfmt(t("%lld-problem Quick Check"), [total]) : t("30 competition problems");
  const stateLabel =
    state === "idle" ? "ready"
    : state === "running" || state === "paused" ? "live"
    : state === "done" ? "complete"
    : state === "cancelled" ? "cancelled"
    : t("needs review");
  const trailingLabel = state === "cancelled" ? t("SCORE") : t("ACCURACY");
  const accuracyLabel =
    state === "cancelled"
      ? cfmt(t("%lld correct"), [score])
      : snap?.accuracy != null
        ? `${Math.round(snap.accuracy * 100)}%`
        : "--";

  const heroTint =
    state === "done" ? "var(--mtplx-success)"
    : state === "error" ? "var(--mtplx-danger)"
    : state === "cancelled" ? "var(--mtplx-warning)"
    : "var(--mtplx-accent-chrome)";

  return (
    <div className="bench-overlay" role="dialog" aria-label={t("AIME 2026")}>
      <div className="bench-backdrop" onClick={handleClose} />
      <div className="bench-panel">
        <header className="bench-header">
          <img className="bench-wordmark" src={wordmark} alt="MTPLX" />
          <span className="bench-hero-chip" style={{ color: heroTint }}>
            <Sigma size={20} strokeWidth={2} />
          </span>
          <div className="bench-title">
            <b>{t("AIME 2026")}</b>
            <small>{cfmt("%@, %@", [runLabel, stateLabel])}</small>
          </div>
          <div className="bench-stats">
            <span className="bench-stat"><small>{t("ELAPSED")}</small><b>{elapsedString(elapsedS)}</b></span>
            <span className="bench-stat"><small>{t("RESOLVED")}</small><b>{total > 0 ? `${resolved} / ${total}` : "--"}</b></span>
            <span className="bench-stat"><small>{trailingLabel}</small><b>{accuracyLabel}</b></span>
          </div>
          <div className="bench-ctas">
            {(state === "idle" || terminal) && (
              <>
                <button className="bench-cta secondary" disabled={startPending}
                  title={t("Runs the first 3 AIME 2026 problems as a bounded health check.")}
                  onClick={() => start(QUICK_QUESTION_LIMIT)}>
                  <Zap size={11} fill="currentColor" strokeWidth={2.4} />{t("Quick Check")}
                </button>
                <button className="bench-cta primary" disabled={startPending}
                  title={t("Runs all 30 AIME 2026 problems.")}
                  onClick={() => start()}>
                  {startIcon}{startTitle}
                </button>
              </>
            )}
            {state === "running" && (
              <>
                <button className="bench-cta secondary" disabled={pausePending || skipPending} onClick={() => act("pause")}>
                  {pausePending ? <Hourglass size={11} strokeWidth={2.4} /> : <Pause size={11} fill="currentColor" strokeWidth={2.4} />}
                  {pausePending ? t("Pausing…") : t("Pause")}
                </button>
                <button className="bench-cta secondary" disabled={skipPending} onClick={() => act("skip")}>
                  {skipPending ? <Hourglass size={11} strokeWidth={2.4} /> : <SkipForward size={11} fill="currentColor" strokeWidth={2.4} />}
                  {skipPending ? t("Skipping…") : t("Skip")}
                </button>
                <button className="bench-cta danger" onClick={() => act("cancel")}>
                  <X size={11} strokeWidth={2.6} />{t("Cancel")}
                </button>
              </>
            )}
            {state === "paused" && (
              <>
                <button className="bench-cta primary" onClick={() => act("resume")}>
                  <Play size={11} fill="currentColor" strokeWidth={2.4} />{t("Resume")}
                </button>
                <button className="bench-cta danger" onClick={() => act("cancel")}>
                  <X size={11} strokeWidth={2.6} />{t("Cancel")}
                </button>
              </>
            )}
          </div>
          <button className="bench-close" title={t("Close")} aria-label={t("Close benchmark")} onClick={handleClose}>
            <X size={12} strokeWidth={2.8} />
          </button>
        </header>
        <div className="bench-divider" />
        {state === "running" || state === "paused" ? (
          <div className="bench-body-fill">
            <Banners />
            <QuestionGrid rows={rows} currentIdx={currentIdx} onSelect={setSelectedIdx} />
            <LiveCard
              currentIdx={currentIdx}
              total={total}
              row={currentRow}
              live={live}
              answerGraded={answerGraded}
              state={state}
              verification={verification}
              problemExpanded={problemExpanded}
              onToggleProblem={() => setProblemExpanded((v) => !v)}
            />
          </div>
        ) : (
          <div className="bench-body-scroll">
            <Banners />
            {terminal ? (
              <>
                <QuestionGrid rows={rows} currentIdx={currentIdx} onSelect={setSelectedIdx} />
                <SummaryCard
                  state={state}
                  score={score}
                  resolved={resolved}
                  total={total}
                  accuracy={snap?.accuracy ?? null}
                  elapsedS={elapsedS}
                  model={snap?.model ?? ""}
                  onQuickCheck={() => start(QUICK_QUESTION_LIMIT)}
                  onRunFull={() => start()}
                  onClear={clearPresentedRun}
                />
              </>
            ) : (
              <EmptyState
                history={history.data?.runs ?? []}
                runTitle={startTitle}
                runIcon={startIcon}
                runEnabled={!startPending}
                onRun={() => start()}
                onQuickCheck={() => start(QUICK_QUESTION_LIMIT)}
              />
            )}
          </div>
        )}
      </div>
      {selectedIdx !== null && (
        <QuestionDetail
          row={rows.find((r) => r.idx === selectedIdx) ?? null}
          total={Math.max(total, selectedIdx)}
          onClose={() => setSelectedIdx(null)}
        />
      )}
    </div>
  );

  function Banners() {
    return (
      <>
        {errorBanner && (
          <div className="bench-banner error">
            <TriangleAlert size={13} strokeWidth={2.4} />
            <span>{errorBanner}</span>
            <button onClick={() => setErrorBanner(null)}>{t("Dismiss")}</button>
          </div>
        )}
        {(state === "paused" || pausePending) && (
          <div className="bench-banner warning">
            <Pause size={13} strokeWidth={2.4} />
            <span>{cfmt(t("Stopping problem %lld..."), [currentIdx])}</span>
            <button onClick={() => act("resume")}>{t("Cancel pause")}</button>
          </div>
        )}
      </>
    );
  }
}

// MARK: - Header stat / grid / tiles

function QuestionGrid({ rows, currentIdx, onSelect }: { rows: QuestionRow[]; currentIdx: number; onSelect: (idx: number) => void }) {
  const t = useText();
  return (
    <div className="bench-grid">
      {rows.map((row) => {
        const running = row.status === "pending" && row.problemText.length > 0 && row.idx === currentIdx;
        const reviewable = row.status !== "pending";
        const index = problemIndex(row.idx);
        const base = cfmt(t("Q%lld · %@ #%lld"), [row.idx, row.set, index]);
        const tooltip =
          row.status === "pending" ? (running ? cfmt(t("%@: solving…"), [base]) : base)
          : row.status === "correct" ? cfmt(t("%@: correct (answer %lld)"), [base, row.expected])
          : row.status === "wrong" ? (row.extracted != null
            ? cfmt(t("%@: wrong, expected %lld, got %lld"), [base, row.expected, row.extracted])
            : cfmt(t("%@: wrong, expected %lld"), [base, row.expected]))
          : cfmt(t("%@: no parseable answer (expected %lld)"), [base, row.expected]);
        return (
          <button
            key={row.idx}
            className={`bench-tile ${row.status}${running ? " running" : ""}`}
            title={tooltip}
            disabled={!reviewable}
            onClick={() => onSelect(row.idx)}
          >
            {row.status === "pending" ? <span>{row.idx}</span>
              : row.status === "correct" ? <BadgeCheck size={13} strokeWidth={2.6} />
              : row.status === "wrong" ? <X size={12} strokeWidth={2.8} />
              : <OctagonX size={12} strokeWidth={2.6} />}
          </button>
        );
      })}
    </div>
  );
}

// MARK: - Live card

function LiveCard(props: {
  currentIdx: number;
  total: number;
  row: QuestionRow | null;
  live: { reasoning: string; answer: string; extracted: number | null };
  answerGraded: boolean;
  state: RunStateName;
  verification: VerificationState | null;
  problemExpanded: boolean;
  onToggleProblem: () => void;
}) {
  const t = useText();
  const { currentIdx, total, row, live, answerGraded, state, verification } = props;
  const displayTotal = Math.max(total, currentIdx);
  const cleaned = row ? problemCleaned(row.problemText) : "";
  // Telemetry mirrors BenchLiveTelemetry's sources: decode is the live
  // progress reading of the request in flight; prefill is the active
  // prefill's speed, falling back to the last completed one.
  const decode = useDashboardStore((s) => s.liveTokS);
  const prefill = usePrimaryActivePrefill();
  const lastPrefill = useDashboardStore((s) => s.lastCompletedPrefill?.prefill_tok_s ?? null);
  const prefillTokS = prefill.active ? prefill.prefill_tok_s : lastPrefill;

  const pill =
    state === "running"
      ? verification?.running
        ? { icon: <BadgeCheck size={11} strokeWidth={2.4} />, label: t("Checking"), color: "var(--mtplx-accent-chrome)" }
        : verification
          ? (() => {
              const disputed = !!verification.resolution && (verification.resolution.includes("disagreed") || verification.resolution.includes("disputed"));
              const corrected = verification.proposed != null && verification.verified != null && verification.proposed !== verification.verified;
              const checked = verification.verifierAnswers.some((v) => v != null);
              const label = disputed ? t("Disputed") : corrected ? t("Corrected") : checked ? t("Checked") : t("Unverified");
              const color = disputed || corrected || !checked ? "var(--mtplx-warning)" : "var(--mtplx-success)";
              const icon = disputed || !checked
                ? <TriangleAlert size={11} fill="currentColor" strokeWidth={2.2} />
                : corrected
                  ? <RefreshCw size={11} strokeWidth={2.4} />
                  : <BadgeCheck size={11} fill="currentColor" strokeWidth={2.2} />;
              return { icon, label, color };
            })()
          : { icon: <span className="bench-dots" aria-hidden="true"><i /><i /><i /></span>, label: t("Solving"), color: "var(--mtplx-accent-chrome)" }
      : state === "paused"
        ? { icon: <Pause size={11} fill="currentColor" strokeWidth={2.4} />, label: t("Paused"), color: "var(--mtplx-warning)" }
        : state === "done"
          ? { icon: <BadgeCheck size={11} fill="currentColor" strokeWidth={2.2} />, label: t("Done"), color: "var(--mtplx-success)" }
          : null;

  const answerColor =
    answerGraded && row && live.extracted != null
      ? live.extracted === row.expected
        ? "var(--mtplx-success)"
        : "var(--mtplx-danger)"
      : undefined;

  return (
    <section className="bench-live-card">
      <div className="bench-live-head">
        {row && row.problemText ? (
          <>
            <b>{cfmt(t("Problem %lld of %lld"), [currentIdx, displayTotal])}</b>
            <small>· {row.set} #{problemIndex(row.idx)}</small>
          </>
        ) : (
          <small className="waiting">{t("Waiting for problem…")}</small>
        )}
        {pill && (
          <span className="bench-status-pill" style={{ color: pill.color }}>
            {pill.icon}{pill.label}
          </span>
        )}
      </div>
      {row && row.problemText && (
        <div className="bench-problem">
          <div className={props.problemExpanded ? "bench-problem-text" : "bench-problem-text clamp"}>
            {cleaned}
          </div>
          {(cleaned.length > 320) && (
            <button className="bench-problem-toggle" onClick={props.onToggleProblem}>
              {props.problemExpanded ? t("Show less") : t("Show more")}
            </button>
          )}
          {row.problemText.includes("[asy]") && row.problemText.includes("[/asy]") && (
            <a className="bench-aops" href={`https://artofproblemsolving.com/wiki/index.php?title=2026_${row.set.replaceAll(" ", "_")}_Problems`} target="_blank" rel="noreferrer">
              <ImageIcon size={10} strokeWidth={2.4} />{t("Figure on AoPS")}
            </a>
          )}
        </div>
      )}
      <div className="bench-divider" />
      <div className="bench-live-row">
        <div className="bench-reasoning">
          <small>{t("REASONING")}</small>
          <div className="bench-reasoning-box">
            {live.reasoning || <span className="bench-muted">…</span>}
          </div>
        </div>
        <div className="bench-answer">
          <small>{t("FINAL ANSWER")}</small>
          <div className="bench-answer-box">
            <b className={answerGraded ? "graded" : ""} style={answerColor ? { color: answerColor } : undefined}>
              {live.extracted != null ? live.extracted : "--"}
            </b>
            {answerGraded && row && live.extracted != null && live.extracted !== row.expected && (
              <small>{cfmt(t("expected %lld"), [row.expected])}</small>
            )}
          </div>
        </div>
      </div>
      <div className="bench-divider" />
      <div className="bench-telemetry">
        <TelemetryCell label={t("DECODE")} value={decode} digits={1} unit="tok/s" emphasised />
        <TelemetryCell label={t("PREFILL")} value={prefillTokS} digits={0} unit="tok/s" />
        <TelemetryCell label={t("REASONING")} integer={wordCount(live.reasoning)} unit="tok" />
        <TelemetryCell label={t("ANSWER")} integer={wordCount(live.answer)} unit="tok" />
      </div>
    </section>
  );
}

function TelemetryCell(props: { label: string; value?: number | null; digits?: number; integer?: number; unit?: string; emphasised?: boolean }) {
  const text = props.integer != null
    ? props.integer.toLocaleString("en-US")
    : props.value != null && Number.isFinite(props.value)
      ? props.value.toFixed(props.digits ?? 0)
      : "--";
  return (
    <span className="bench-telemetry-cell">
      <small>{props.label}</small>
      <b className={props.emphasised ? "em" : ""}>
        {text}
        {props.unit && (props.integer != null || props.value != null) && <i>{props.unit}</i>}
      </b>
    </span>
  );
}

// MARK: - Empty state / history

function EmptyState(props: {
  history: HistoryRun[];
  runTitle: string;
  runIcon: ReactNode;
  runEnabled: boolean;
  onRun: () => void;
  onQuickCheck: () => void;
}) {
  const t = useText();
  return (
    <div className="bench-empty">
      <div className="bench-hero">
        <span className="bench-hero-chip big"><Sigma size={28} strokeWidth={2} /></span>
        <div>
          <h1>{t("Run AIME 2026")}</h1>
          <p>{t("Watch your Mac solve all 30 AIME 2026 problems live: reasoning, decode speed, and a per-question score grid as it goes.")}</p>
          <div className="bench-hero-ctas">
            <button className="bench-cta primary" disabled={!props.runEnabled} onClick={props.onQuickCheck}
              title={t("Runs the first 3 AIME 2026 problems as a bounded health check.")}>
              <Zap size={11} fill="currentColor" strokeWidth={2.4} />{t("Quick Check")}
            </button>
            <button className="bench-cta ghost" disabled={!props.runEnabled} onClick={props.onRun}
              title={t("Runs all 30 AIME 2026 problems.")}>
              {props.runIcon}{props.runTitle}
            </button>
          </div>
        </div>
      </div>
      {props.history.length > 0 && (
        <div className="bench-history">
          <div className="bench-history-head">
            <small>{t("PREVIOUS RUNS")}</small>
            <small className="right">{t("Saved on your Mac")}</small>
          </div>
          <div className="bench-history-list">
            {props.history.map((run, i) => (
              <HistoryRow key={run.run_id} run={run} first={i === 0} />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function HistoryRow({ run, first }: { run: HistoryRun; first: boolean }) {
  const t = useText();
  const color = scoreColor((run.state as RunStateName) ?? "done", run.score, run.total);
  const date = run.ended_at
    ? new Date(run.ended_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })
    : run.run_id;
  const modelShort = run.model.split("/").pop() ?? run.model;
  const subtitle = run.duration_ms != null
    ? cfmt(t("%@ · %lld min · state %@"), [modelShort, Math.max(1, Math.round(run.duration_ms / 60000)), run.state])
    : cfmt(t("%@ · state %@"), [modelShort, run.state]);
  const accuracy = run.accuracy != null ? `${Math.round(run.accuracy * 100)}%` : "--";
  return (
    <div className={`bench-history-row${first ? " first" : ""}`}>
      <div className="bench-history-text">
        <b>{date}</b>
        <small>{subtitle}</small>
      </div>
      <span className="bench-score-pill" style={{ color, borderColor: color }}>
        <b>{run.score}</b><i>/ {run.total}</i>
      </span>
      <small className="bench-history-acc">{accuracy}</small>
    </div>
  );
}

// MARK: - Summary card

function SummaryCard(props: {
  state: RunStateName;
  score: number;
  resolved: number;
  total: number;
  accuracy: number | null;
  elapsedS: number;
  model: string;
  onQuickCheck: () => void;
  onRunFull: () => void;
  onClear: () => void;
}) {
  const t = useText();
  const perfect = props.state === "done" && props.score === props.total && props.total > 0;
  const stateLabel =
    props.state === "done" ? (perfect ? t("PERFECT RUN") : t("RUN COMPLETE"))
    : props.state === "cancelled" ? t("CANCELLED")
    : props.state === "error" ? t("ERRORED")
    : "--";
  const stateColor =
    props.state === "done" ? (perfect ? "var(--mtplx-success)" : "var(--mtplx-accent-chrome)")
    : props.state === "cancelled" ? "var(--mtplx-warning)"
    : props.state === "error" ? "var(--mtplx-danger)"
    : "var(--mtplx-type-tertiary)";
  const color = scoreColor(props.state, props.score, props.total);
  const accuracyLabel =
    props.state === "cancelled"
      ? (() => {
          const missed = Math.max(0, props.resolved - props.score);
          const left = Math.max(0, props.total - props.resolved);
          return missed > 0
            ? cfmt(t("%lld correct · %lld missed · %lld left"), [props.score, missed, left])
            : cfmt(t("%lld correct · %lld left"), [props.score, left]);
        })()
      : props.accuracy != null
        ? `${(props.accuracy * 100).toFixed(1)}%`
        : "--";
  const modelShort = props.model.split("/").pop() ?? props.model;
  return (
    <section className="bench-summary">
      {perfect && (
        <span className="bench-confetti" aria-hidden="true">
          {Array.from({ length: 24 }, (_, i) => (
            <i key={i} style={{ left: `${(i * 41) % 100}%`, animationDelay: `${(i % 8) * 0.12}s`, background: i % 3 === 0 ? "var(--mtplx-success)" : i % 3 === 1 ? "var(--mtplx-accent-chrome)" : "var(--mtplx-wash)" }} />
          ))}
        </span>
      )}
      <div className="bench-summary-hero">
        <small style={{ color: stateColor }}>{stateLabel}</small>
        <b style={{ color }}>{props.score} / {props.total}</b>
        <small className="acc" style={{ color }}>{accuracyLabel}</small>
      </div>
      <div className="bench-summary-meta">
        <span><small>{t("DURATION")}</small><b>{elapsedString(props.elapsedS)}</b></span>
        <span><small>{t("MODEL")}</small><b>{modelShort}</b></span>
        <span><small>{t("STATE")}</small><b>{props.state.toUpperCase()}</b></span>
      </div>
      <div className="bench-summary-actions">
        <button className="bench-cta primary" onClick={props.onQuickCheck}>
          <Zap size={11} fill="currentColor" strokeWidth={2.4} />{t("Quick Check")}
        </button>
        <button className="bench-cta ghost" onClick={props.onRunFull}>
          <RotateCw size={11} strokeWidth={2.4} />{t("Run AIME 2026")}
        </button>
        <button className="bench-cta ghost plain" onClick={props.onClear}>{t("Clear run")}</button>
      </div>
    </section>
  );
}

// MARK: - Question detail sheet

function QuestionDetail({ row, total, onClose }: { row: QuestionRow | null; total: number; onClose: () => void }) {
  const t = useText();
  if (!row) return null;
  const accent =
    row.status === "correct" ? "var(--mtplx-success)"
    : row.status === "wrong" ? "var(--mtplx-danger)"
    : row.status === "abstain" ? "var(--mtplx-warning)"
    : "var(--mtplx-accent-chrome)";
  const verdictTitle =
    row.status === "correct" ? t("Correct")
    : row.status === "wrong" ? t("Wrong")
    : row.status === "abstain" ? t("No answer")
    : t("Not solved yet");
  const glyph =
    row.status === "correct" ? <BadgeCheck size={30} strokeWidth={2.2} />
    : row.status === "wrong" ? <OctagonX size={30} strokeWidth={2.2} />
    : <CircleHelp size={30} strokeWidth={2.2} />;
  return (
    <div className="bench-detail-backdrop" onClick={onClose}>
      <div className="bench-detail" role="dialog" aria-label={cfmt(t("Problem %lld of %lld"), [row.idx, total])} onClick={(e) => e.stopPropagation()}>
        <header>
          <div>
            <b>{cfmt(t("Problem %lld of %lld"), [row.idx, Math.max(total, row.idx)])}</b>
            <small>{row.set} #{problemIndex(row.idx)}</small>
          </div>
          <button className="bench-close" aria-label={t("Close")} onClick={onClose}>
            <X size={12} strokeWidth={2.8} />
          </button>
        </header>
        <div className="bench-detail-scroll">
          <div className="bench-verdict">
            <span className="bench-verdict-glyph" style={{ color: accent, borderColor: accent }}>{glyph}</span>
            <div>
              <b style={{ color: accent }}>{verdictTitle}</b>
              <div className="bench-chips">
                <span><small>{t("ANSWER")}</small><b style={{ color: accent }}>{row.extracted ?? "--"}</b></span>
                <span><small>{t("EXPECTED")}</small><b>{row.expected ?? "--"}</b></span>
                {row.durationMs != null && (
                  <span><small>{t("TIME")}</small><b>{durationString(row.durationMs, t)}</b></span>
                )}
              </div>
            </div>
          </div>
          <div className="bench-detail-block">
            <small>{t("PROBLEM")}</small>
            <div className="bench-detail-box">{problemCleaned(row.problemText)}</div>
          </div>
          <div className="bench-detail-block">
            <small>{t("REASONING")}</small>
            {row.reasoning ? (
              <div className="bench-detail-box scroll">{row.reasoning}</div>
            ) : (
              <p className="bench-muted-note">
                {t("The reasoning for this problem wasn't saved. Reopen a problem you solved in this session to read its full working.")}
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}