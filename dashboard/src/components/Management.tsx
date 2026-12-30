import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { getJson, postJson } from "../lib/api";
import { useText } from "../lib/language";
import { Card } from "./Card";

export type Status = {
  state: string; model: string; busy: boolean; pending?: boolean;
  engine_port: number; failed: boolean;
  forge: null | { exit: number | null; steps: { stage: string; progress: number }[] };
  pull?: null | {
    exit: number | null; repo: string | null;
    progress?: { size_bytes?: number; total_bytes?: number; rate_bps?: number };
  };
};
const root = "/admin/web/";
const aime = "/v1/mtplx/benchmarks/aime/";

export function displayModel(reference?: string | null) {
  return reference?.split("/").pop()?.replace(/^.*?--/, "").replaceAll("-", " ");
}

export function usePanel() {
  const cache = useQueryClient();
  const status = useQuery({
    queryKey: ["panel"], retry: false,
    queryFn: () => getJson<Status>(root + "status"),
    refetchInterval: query => query.state.error?.message.startsWith("404") ? false : 2000,
  });
  const command = useMutation({
    mutationFn: ({ action, model, repo }: { action: string; model?: string; repo?: string }) =>
      postJson<{ message?: string; verdict?: string }>(root + action, { model, repo }),
    onSettled: () => {
      void cache.invalidateQueries({ queryKey: ["panel"] });
      void cache.invalidateQueries({ queryKey: ["models"] });
    },
  });
  return { status: status.data, checking: status.isPending, command };
}

type Run = {run_id: string; state: string; score: number; total: number; current_idx: number};
export function Benchmark() {
  const t = useText();
  const [limit, setLimit] = useState(1);
  const run = useQuery({
    queryKey: ["aime"], refetchInterval: 2500, retry: false,
    queryFn: async () => {
      const { active_run_id } = await getJson<{ active_run_id: string | null }>(aime + "active");
      return active_run_id ? getJson<Run>(aime + encodeURIComponent(active_run_id)) : null;
    },
  });
  const history = useQuery({queryKey: ["aime-history", run.data?.run_id],
    queryFn: () => getJson<{runs: Run[]}>(aime + "history")});
  const update = useMutation({
    mutationFn: (action: string) => postJson(aime + (run.data ? encodeURIComponent(run.data.run_id) + "/" : "")
      + action, { question_limit: limit, year: 2026 }),
    onSuccess: () => { void run.refetch(); },
  });
  return <div className="management"><Card title="AIME 2026">
    <div className="manage-row">
      {run.data ? <>
        <span>{run.data.state} · {run.data.score}/{run.data.total}</span>
        {["Pause","Resume","Skip","Cancel"].map(action => <button key={action} disabled={update.isPending}
          onClick={() => update.mutate(action.toLowerCase())}>{t(action)}</button>)}
      </> : <>
        <select value={limit} onChange={e => setLimit(Number(e.target.value))} aria-label="AIME 2026">
          {[1,5,10,15,30].map(n => <option key={n}>{n}</option>)}
        </select>
        <button disabled={update.isPending || !run.isSuccess} onClick={() => update.mutate("start")}>{t("Start")}</button>
      </>}
    </div>
    {(update.error || run.error) && <p role="alert">{(update.error ?? run.error)?.message}</p>}
    {history.data?.runs.map(r => <div className="manage-row" key={r.run_id}>
      {r.run_id}<strong>{r.score} / {r.total}</strong>
    </div>)}
  </Card></div>;
}
