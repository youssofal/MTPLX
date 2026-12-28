import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { getJson, postJson } from "../lib/api";
import { useText } from "../lib/language";
import { Card } from "./Card";

type Status = {
  state: string; model: string; busy: boolean; pending?: boolean;
  engine_port: number; failed: boolean;
  forge: null | { exit: number | null; steps: { stage: string; progress: number }[] };
};
type Model = { name: string; id: string; size_bytes: number; path: string };
type Repo = { repo: string; downloads: number };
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

export function Forge() {
  const [tab, select] = useState("My Models");
  const [repo, edit] = useState("");
  const [query, search] = useState("");
  const { status, command } = usePanel();
  const t = useText();
  const models = useQuery({
    queryKey: ["models"], queryFn: () => getJson<Model[]>(root + "models"),
    enabled: !!status && tab === "My Models",
  });
  const discover = useQuery({
    queryKey: ["discover", query], enabled: !!status && tab === "Discover",
    queryFn: () => getJson<Repo[]>(root + "discover?query=" + encodeURIComponent(query)),
  });
  const building = status?.forge?.exit === null;
  const blocked = building || command.isPending || status?.pending || status?.busy;
  const error = command.error ?? (tab === "Discover" ? discover.error : models.error);
  return <div className="management">
    <div className="segments">{["My Models", "Discover", "Create"].map(label =>
      <button key={label} aria-pressed={tab === label} onClick={() => select(label)}>{t(label)}</button>)}</div>
    <Card title={t(tab)} subtitle={displayModel(status?.model)}>
      {!status ? t("Forge backend not available") : <>
        {tab === "My Models" && <>
          {models.isPending && t("Loading model")}
          {models.data?.map(m => <div key={m.path} className="manage-row">
            <div><strong>{m.name}</strong><small>{(m.size_bytes / 2 ** 30).toFixed(1)} GiB</small></div>
            <button disabled={blocked} onClick={() => {
              if (status.state !== "running" || confirm(t("Change model") + " · " + m.name + "?"))
                command.mutate({ action: "start", model: m.path });
            }}>{t(status.state === "running" ? "Change model" : "Start")}</button>
          </div>)}
        </>}
        {tab === "Discover" && <>
          <form className="manage-row" onSubmit={e => {
            e.preventDefault();
            search(String(new FormData(e.currentTarget).get("query") || "MTPLX"));
          }}>
            <input name="query" defaultValue={query} placeholder="MTPLX" aria-label={t("Search")} />
            <button>{t("Search")}</button>
          </form>
          {discover.isFetching && t("Loading models from Hugging Face…")}
          {discover.data?.map(m => <div key={m.repo} className="manage-row">
            <a target="_blank" rel="noreferrer" href={"https://huggingface.co/" + m.repo}>{m.repo}</a>
            <small>{m.downloads} ↓</small>
          </div>)}
        </>}
        {tab === "Create" && <>
          <div className="manage-row">
            <input value={repo} placeholder="owner/repository" aria-label={t("Source")}
              onChange={e => { edit(e.target.value.trim()); command.reset(); }} />
            <button disabled={!repo || blocked} onClick={() => command.mutate({action:"probe", repo})}>
              {t("Check Model")}
            </button>
            <button disabled={!repo || blocked || status.state !== "stopped" || !command.data?.verdict ||
              command.data.verdict === "probe_failed"} onClick={() => {
              if (confirm(t("Build") + " · " + repo + "?")) command.mutate({action:"build", repo});
            }}>{t("Build")}</button>
          </div>
          {status.state !== "stopped" && <p>{t("A model is loaded")}</p>}
          <p>{command.data?.message ?? command.data?.verdict}</p>
        </>}
        {status.forge && <div>
          {status.forge.steps.map(s => <div key={s.stage} className="manage-row">
            {s.stage}<progress max={1} value={s.progress} />
          </div>)}
          {building ? <button disabled={command.isPending} onClick={() => command.mutate({action:"cancel"})}>
            {t("Cancel build")}</button> : t(status.forge.exit === 0 ? "Ready" : "Build failed")}
        </div>}
        {command.isPending && <p>{t("in progress")}…</p>}
        {error && <p role="alert">{error.message}</p>}
      </>}
    </Card>
  </div>;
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
