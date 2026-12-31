import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowDownCircle,
  ArrowRight,
  ArrowUpRight,
  BadgeCheck,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Globe,
  Hammer,
  Inbox,
  Link2,
  Loader2,
  OctagonX,
  Play,
  Plus,
  RefreshCw,
  Search,
  Sparkles,
  Trash2,
  TriangleAlert,
  WandSparkles,
  WifiOff,
  X,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { getJson, postJson } from "../lib/api";
import { cfmt, fmt } from "../lib/format";
import { useText } from "../lib/language";
import type { Status } from "./Management";
import { usePanel } from "./Management";

// Web twin of the app's Forge tab (Views/Tabs/ForgeTab.swift +
// Views/Forge/*): the segmented Create | Discover | My Models header with
// its "+ New build" CTA, the Source-stage wizard card, the Hugging Face
// discover wall and the local-forge browser. Data comes from the panel's
// /admin/web endpoints; the app-only surfaces (Open in Finder, the publish
// hand-off, orphan-run recovery) have no web counterpart and stay out.

const root = "/admin/web/";
// MTPLX's verified creator handle (ForgeDiscoverView.swift): every model
// under huggingface.co/youssofal/... wears the blue check.
const verifiedCreatorHandle = "youssofal";

export type ForgeEntry = {
  id: string;
  local_path: string;
  directory_name: string;
  branded_name: string;
  source_repo: string | null;
  forged_at: string | null;
  published_repo: string | null;
  size_on_disk: number;
  depth: number | null;
  multiplier: number | null;
  tok_s_at_build: number | null;
  base_trunk: string | null;
  recipe: {
    body_bits: number | null;
    body_mode: string | null;
    body_group_size: number | null;
  } | null;
  sampler: { temperature?: number; top_p?: number; top_k?: number } | null;
  profile: string | null;
  mtplx_version: string | null;
  raw: Record<string, unknown> | null;
};

type DiscoveryEntry = {
  repo: string;
  owner: string;
  branded_name: string;
  downloads: number;
  size_bytes?: number;
  license?: string;
};

type ProbeResult = {
  verdict: string;
  forgeable: boolean;
  hf_repo?: string;
  source_format: string;
  has_mtp_weights: boolean;
  estimated_size_bytes?: number | null;
  message: string;
  diagnostic?: string;
};

type SubMode = "create" | "discover" | "mine";

// The eight wizard steps of ForgeCreateView.swift; the web drives the same
// progress capsule, with the CLI build standing in for the internal stages.
const forgeStepLabels = [
  "Source", "Plan", "Convert", "Calibrate", "Verify", "Brand", "Done", "Publish",
] as const;

function Chip({ text, icon }: { text: string; icon?: React.ReactNode }) {
  return (
    <span className="forge-chip">
      {icon}
      {text}
    </span>
  );
}

// EmptyStateView.swift: light 36pt glyph, chrome headline, centred body copy.
function EmptyState({
  icon: Icon,
  title,
  message,
  action,
  actionLabel,
}: {
  icon: LucideIcon;
  title: string;
  message: string;
  action?: () => void;
  actionLabel?: string;
}) {
  const t = useText();
  return (
    <div className="forge-empty">
      <Icon size={36} strokeWidth={1.1} aria-hidden="true" />
      <h3 className="chrome-text">{title}</h3>
      <p>{message}</p>
      {action ? (
        <button type="button" className="forge-empty-action" onClick={action}>
          {actionLabel ?? t("Start")}
        </button>
      ) : null}
    </div>
  );
}

// ForgePrimaryButton (ForgeCreateView.swift): pill CTA, typeBody fill when
// enabled, wash 6% + typeSecondary when not.
function ForgePrimaryButton({
  title,
  enabled = true,
  onClick,
}: {
  title: string;
  enabled?: boolean;
  onClick: () => void;
}) {
  return (
    <button type="button" className="forge-primary" disabled={!enabled} onClick={onClick}>
      <span>{title}</span>
      <ArrowRight size={11} strokeWidth={2.8} />
    </button>
  );
}

// ForgeStageShell (ForgeCreateView.swift): the 560pt wizard card — progress
// capsule on top, hero chip, title/subtitle, content slot, Back + CTA footer.
function ForgeStageShell({
  label,
  step,
  symbol,
  tint = "var(--mtplx-accent-chrome)",
  title,
  subtitle,
  onBack,
  children,
  footer,
}: {
  label: string;
  step: number;
  symbol: LucideIcon;
  tint?: string;
  title: string;
  subtitle?: string;
  onBack?: () => void;
  children?: React.ReactNode;
  footer?: React.ReactNode;
}) {
  const t = useText();
  const total = forgeStepLabels.length;
  const Symbol = symbol;
  return (
    <div className="forge-stage-scroll">
      <div className="forge-card">
        <div className="forge-progress">
          <span className="forge-progress-label">
            {cfmt(t("%@  ·  Step %lld of %lld"), [label.toUpperCase(), step, total])}
          </span>
          <div className="forge-progress-track" aria-hidden="true">
            <i style={{ width: `${(step / total) * 100}%` }} />
          </div>
        </div>
        <div
          className="forge-hero"
          style={{
            color: tint,
            background: `color-mix(in srgb, ${tint} 10%, transparent)`,
            borderColor: `color-mix(in srgb, ${tint} 25%, transparent)`,
          }}
          aria-hidden="true"
        >
          <Symbol size={20} strokeWidth={2} />
        </div>
        <div className="forge-card-head">
          <h2>{title}</h2>
          {subtitle ? <p>{subtitle}</p> : null}
        </div>
        {children ? <div className="forge-card-body">{children}</div> : null}
        <div className="forge-card-foot">
          {onBack ? (
            <button type="button" className="forge-back" onClick={onBack}>
              <ChevronLeft size={11} strokeWidth={2.4} />
              {t("Back")}
            </button>
          ) : null}
          <span className="forge-foot-spacer" />
          {footer}
        </div>
      </div>
    </div>
  );
}

// ForgeSourceProbeRow (SourceStage.swift): tinted verdict tile under the
// input row — success/accent/danger/warning per verdict, diagnostic line,
// format chips.
const probeVerdicts: Record<string, { color: string; icon: LucideIcon }> = {
  forgeable: { color: "var(--mtplx-success)", icon: CheckCircle2 },
  already_mtplx: { color: "var(--mtplx-accent-chrome)", icon: BadgeCheck },
  no_mtp_heads: { color: "var(--mtplx-danger)", icon: OctagonX },
  unsupported_source: { color: "var(--mtplx-danger)", icon: OctagonX },
  probe_failed: { color: "var(--mtplx-warning)", icon: WifiOff },
};

const sourceFormatLabels: Record<string, string> = {
  bf16_native: "BF16 native",
  mlx_affine: "MLX-affine",
  mlx_affine_with_mtp: "MLX-affine + MTP",
  compressed_tensors_awq: "compressed-tensors AWQ",
  compressed_tensors_nvfp4: "compressed-tensors NVFP4",
  hf_safetensors: "HF Safetensors",
};

function ProbeTile({ probe }: { probe: ProbeResult }) {
  const t = useText();
  const verdict = probeVerdicts[probe.verdict] ?? probeVerdicts.probe_failed;
  const VerdictIcon = verdict.icon;
  const formatLabel = sourceFormatLabels[probe.source_format] ?? t("Unknown format");
  return (
    <div
      className="forge-probe"
      style={{
        background: `color-mix(in srgb, ${verdict.color} 8%, transparent)`,
        borderColor: `color-mix(in srgb, ${verdict.color} 36%, transparent)`,
      }}
    >
      <div className="forge-probe-head">
        <VerdictIcon size={12} strokeWidth={2.2} style={{ color: verdict.color, flexShrink: 0, marginTop: 2 }} />
        <span>{probe.message}</span>
      </div>
      {probe.diagnostic ? <p className="forge-probe-diagnostic">{probe.diagnostic}</p> : null}
      <div className="forge-probe-chips">
        <Chip text={formatLabel} />
        {probe.has_mtp_weights ? <Chip text={t("MTP weights")} icon={<Sparkles size={9} strokeWidth={2} />} /> : null}
        {probe.estimated_size_bytes && probe.estimated_size_bytes > 0 ? (
          <Chip text={fmt.fileSize(probe.estimated_size_bytes)} />
        ) : null}
      </div>
    </div>
  );
}

// ForgeCreate: the wizard. Source stage with the repo field + Check probe;
// the CLI build stands in for the internal stages and reports its progress
// through /admin/web/status.
function ForgeCreate({
  status,
  onSubMode,
}: {
  status: Status;
  onSubMode: (mode: SubMode) => void;
}) {
  const t = useText();
  const [repo, setRepo] = useState("");
  const probe = useMutation({
    mutationFn: (source: string) => postJson<ProbeResult>(root + "probe", { repo: source }),
    retry: false,
  });
  const command = usePanel().command;
  const forge = status.forge;
  const building = forge !== null && forge.exit === null;
  const finished = forge !== null && forge.exit !== null;
  const canCheck = repo.trim().length > 0 && !probe.isPending && !command.isPending;

  // The progress capsule follows the build: while the CLI runs, its newest
  // stage names the step; a finished run lands on Done.
  const currentStage = forge?.steps.at(-1)?.stage;
  const stageIndex = currentStage
    ? forgeStepLabels.findIndex((label) => label.toLowerCase() === currentStage.toLowerCase())
    : -1;
  const stepIndex = building
    ? Math.max(1, stageIndex)
    : finished
      ? (stageIndex >= 0 ? stageIndex : 6)
      : 0;
  const stepLabel = building || (finished && stageIndex >= 0)
    ? currentStage!
    : forgeStepLabels[stepIndex];

  const startBuild = () => {
    if (!confirm(t("Build") + " · " + repo.trim() + "?")) return;
    command.mutate({ action: "build", repo: repo.trim() });
  };

  if (building) {
    return (
      <ForgeStageShell
        label={stepLabel}
        step={stepIndex + 1}
        symbol={Hammer}
        title={t("Build")}
        subtitle={repo.trim()}
        footer={
          <button type="button" className="forge-cancel" disabled={command.isPending}
            onClick={() => command.mutate({ action: "cancel" })}>
            {t("Cancel build")}
          </button>
        }
      >
        <div className="forge-build-steps">
          {forge?.steps.map((step) => (
            <div className="forge-build-row" key={step.stage}>
              <span>{step.stage}</span>
              <div className="forge-build-track" aria-hidden="true">
                <i style={{ width: `${Math.round(Math.min(1, Math.max(0, step.progress)) * 100)}%` }} />
              </div>
            </div>
          ))}
          {command.isPending ? <p className="forge-note">{t("in progress")}…</p> : null}
          {command.error ? <p role="alert">{command.error.message}</p> : null}
        </div>
      </ForgeStageShell>
    );
  }

  if (finished) {
    const failed = forge!.exit !== 0;
    return (
      <ForgeStageShell
        label={stepLabel}
        step={stepIndex + 1}
        symbol={failed ? TriangleAlert : CheckCircle2}
        tint={failed ? "var(--mtplx-danger)" : "var(--mtplx-success)"}
        title={failed ? t("Build failed") : t("Ready")}
        subtitle={failed ? undefined : repo.trim() || undefined}
        onBack={failed ? () => command.reset() : undefined}
        footer={
          failed ? (
            <ForgePrimaryButton title={t("Build")} enabled={repo.trim().length > 0} onClick={startBuild} />
          ) : (
            <ForgePrimaryButton title={t("My Models")} onClick={() => onSubMode("mine")} />
          )
        }
      />
    );
  }

  return (
    <ForgeStageShell
      label={t("Source")}
      step={1}
      symbol={Link2}
      title={t("Pick a model")}
      subtitle={t("Paste a Hugging Face link, or the path of a model folder on this Mac. It is checked before anything downloads.")}
      footer={
        <ForgePrimaryButton
          title={t("Next")}
          enabled={probe.data?.verdict === "forgeable"}
          onClick={startBuild}
        />
      }
    >
      <div className="forge-input-row">
        <input
          className="forge-repo"
          value={repo}
          placeholder="org/repo"
          aria-label={t("Source")}
          onChange={(event) => { setRepo(event.target.value.trim()); probe.reset(); }}
          onKeyDown={(event) => { if (event.key === "Enter" && canCheck) probe.mutate(repo.trim()); }}
        />
        <button type="button" className="forge-check" disabled={!canCheck}
          onClick={() => probe.mutate(repo.trim())}>
          {probe.isPending ? <Loader2 size={11} className="forge-spin" /> : null}
          <span>{t(probe.isPending ? "Checking…" : "Check")}</span>
        </button>
      </div>
      <p className="forge-helper">
        {t("Example: `cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit`\nor `https://huggingface.co/Qwen/Qwen3.6-27B`.")
          .replaceAll("\\n", "\n")
          .split("`")
          .map((part, index) =>
            index % 2 === 1 ? <code key={index}>{part}</code> : <span key={index} style={{ whiteSpace: "pre-line" }}>{part}</span>,
          )}
      </p>
      {probe.data ? <ProbeTile probe={probe.data} /> : null}
      {probe.error ? <p role="alert">{probe.error.message}</p> : null}
      {command.error ? <p role="alert">{command.error.message}</p> : null}
    </ForgeStageShell>
  );
}

// DiscoveryCard.swift: one card on the wall — owner line with the verified
// tick, download count, branded name, hairline chips, Install + View on HF.
const verifiedBlue = "rgb(29, 155, 240)";

function formatDownloads(count: number, t: (text: string) => string): string {
  if (count >= 1_000_000) return cfmt(t("%.1fM"), [count / 1_000_000]);
  if (count >= 1_000) return `${(count / 1_000).toFixed(1)}k`;
  return String(count);
}

function DiscoveryCard({
  entry,
  verified,
  installing,
  installed,
  onInstall,
}: {
  entry: DiscoveryEntry;
  verified: boolean;
  installing: boolean;
  installed: boolean;
  onInstall: () => void;
}) {
  const t = useText();
  return (
    <article className="discovery-card">
      <div className="discovery-head">
        <Hammer size={11} strokeWidth={2.2} style={{ color: "var(--mtplx-type-tertiary)" }} />
        <span className="discovery-owner" style={{ color: verified ? "var(--mtplx-type-body)" : "var(--mtplx-type-tertiary)" }}>
          {entry.owner}
        </span>
        {verified ? (
          <BadgeCheck size={11} strokeWidth={2.2} style={{ color: verifiedBlue }}
            aria-label={t("Verified MTPLX creator")} />
        ) : null}
        <span className="discovery-spacer" />
        <span className="discovery-downloads">
          <ArrowDownCircle size={9} strokeWidth={2.2} />
          {formatDownloads(entry.downloads, t)}
        </span>
      </div>
      <h4 className="discovery-name">{entry.branded_name}</h4>
      <div className="discovery-chips">
        {entry.size_bytes ? <Chip text={fmt.fileSize(entry.size_bytes)} /> : null}
        {entry.license ? <Chip text={entry.license} /> : null}
      </div>
      <div className="discovery-actions">
        {installed ? (
          <span className="discovery-installed">
            <CheckCircle2 size={11} strokeWidth={2.2} style={{ color: "var(--mtplx-success)" }} />
            {t("Installed")}
          </span>
        ) : (
          <button type="button" className="discovery-install" disabled={installing} onClick={onInstall}>
            {installing ? <Loader2 size={11} className="forge-spin" /> : <ArrowDownCircle size={11} strokeWidth={2.2} />}
            <span>{t(installing ? "Installing…" : "Install")}</span>
          </button>
        )}
        <a
          className="discovery-hf"
          href={`https://huggingface.co/${entry.repo}`}
          target="_blank"
          rel="noreferrer"
          title={cfmt(t("Open %@ on huggingface.co"), [entry.repo])}
        >
          <ArrowUpRight size={10.5} strokeWidth={2.2} />
          {t("View on HF")}
        </a>
      </div>
    </article>
  );
}

// ForgeDiscoverView.swift: search + All/Verified pill + Refresh over the
// HF wall; verified-creator entries pinned first in the All view.
function ForgeDiscover({ status }: { status: Status }) {
  const t = useText();
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<"all" | "verified">("all");
  const command = usePanel().command;
  const discover = useQuery({
    queryKey: ["discover"],
    queryFn: () => getJson<DiscoveryEntry[]>(root + "discover?query=MTPLX"),
    retry: false,
  });
  const models = useQuery({
    queryKey: ["models"],
    queryFn: () => getJson<{ id: string; path: string }[]>(root + "models"),
    retry: false,
  });
  const cache = useQueryClient();

  const installing = status.pull?.exit === null ? status.pull.repo : null;
  const installedRepos = useMemo(() => {
    const set = new Set<string>();
    for (const model of models.data ?? []) {
      set.add(model.id);
      const leaf = model.path.split("/").pop() ?? "";
      if (leaf.includes("--")) set.add(leaf.replaceAll("--", "/"));
    }
    return set;
  }, [models.data]);

  const visible = useMemo(() => {
    const entries = discover.data ?? [];
    const query = search.trim().toLowerCase();
    const searched = query
      ? entries.filter((entry) =>
          [entry.branded_name, entry.owner, entry.repo].some((field) =>
            field.toLowerCase().includes(query),
          ),
        )
      : entries;
    const verified = searched.filter((entry) => entry.owner.toLowerCase() === verifiedCreatorHandle);
    const others = searched.filter((entry) => entry.owner.toLowerCase() !== verifiedCreatorHandle);
    return filter === "all" ? [...verified, ...others] : verified;
  }, [discover.data, search, filter]);

  const install = (repo: string) => {
    command.mutate({ action: "pull", repo });
    void cache.invalidateQueries({ queryKey: ["models"] });
  };

  return (
    <div className="forge-discover">
      <div className="forge-toolbar">
        <div className="forge-search">
          <Search size={11} strokeWidth={2.2} />
          <input
            value={search}
            placeholder={t("Search models, creators…")}
            aria-label={t("Search models, creators…")}
            onChange={(event) => setSearch(event.target.value)}
          />
          {search ? (
            <button type="button" aria-label={t("Clear search")} onClick={() => setSearch("")}>
              <X size={12} strokeWidth={2.2} />
            </button>
          ) : null}
        </div>
        <span className="forge-toolbar-spacer" />
        <div className="forge-filter-pill" role="group" aria-label={t("Discover")}>
          {(["all", "verified"] as const).map((value) => (
            <button
              key={value}
              type="button"
              aria-pressed={filter === value}
              className={filter === value ? "on" : ""}
              onClick={() => setFilter(value)}
            >
              {t(value === "all" ? "All" : "Verified")}
            </button>
          ))}
        </div>
        <button type="button" className="forge-refresh" disabled={discover.isFetching}
          onClick={() => discover.refetch()}>
          <RefreshCw size={10.5} strokeWidth={2.2} />
          {t("Refresh")}
        </button>
      </div>
      <div className="forge-rule" />
      <div className="forge-discover-body">
        {discover.isPending ? (
          <div className="forge-loading">
            <Loader2 size={16} className="forge-spin" />
            <span>{t("Loading models from Hugging Face…")}</span>
          </div>
        ) : discover.error ? (
          <EmptyState
            icon={TriangleAlert}
            title={t("Couldn't load models")}
            message={t("Something went wrong. Try again.")}
            action={() => discover.refetch()}
            actionLabel={t("Retry")}
          />
        ) : visible.length === 0 ? (
          filter === "verified" && (discover.data?.length ?? 0) > 0 ? (
            <EmptyState
              icon={BadgeCheck}
              title={t("No verified models right now")}
              message={t("Switch to All to browse community models.")}
            />
          ) : (
            <EmptyState
              icon={Globe}
              title={t("No MTPLX models on Hugging Face yet")}
              message={t("Be the first. Head to Create and build one.")}
            />
          )
        ) : (
          <div className="discovery-grid">
            {visible.map((entry) => (
              <DiscoveryCard
                key={entry.repo}
                entry={entry}
                verified={entry.owner.toLowerCase() === verifiedCreatorHandle}
                installing={installing === entry.repo}
                installed={installedRepos.has(entry.repo)}
                onInstall={() => install(entry.repo)}
              />
            ))}
          </div>
        )}
        {command.error ? <p role="alert">{command.error.message}</p> : null}
      </div>
    </div>
  );
}

// ForgeMineView.swift: two-column browser — forged-model cards on the left,
// detail panel (summary facts + the runtime file) on the right.
function ForgeMine({
  status,
  onUseModel,
}: {
  status: Status;
  onUseModel?: () => void;
}) {
  const t = useText();
  const cache = useQueryClient();
  const [selected, setSelected] = useState<string | null>(null);
  const [showsRuntimeFile, setShowsRuntimeFile] = useState(false);
  const command = usePanel().command;
  const forged = useQuery({
    queryKey: ["forged"],
    queryFn: () => getJson<ForgeEntry[]>(root + "forged"),
    retry: false,
  });
  const hide = useMutation({
    mutationFn: (model: string) => postJson<Record<string, unknown>>(root + "hide", { model }),
    onSuccess: () => { void cache.invalidateQueries({ queryKey: ["forged"] }); },
  });

  const entries = forged.data ?? [];
  const entry = entries.find((row) => row.id === selected) ?? entries[0];

  const use = () => {
    if (!entry) return;
    if (status.state === "running" && !confirm(t("Change model") + " · " + entry.branded_name + "?")) return;
    command.mutate({ action: "start", model: entry.local_path });
    onUseModel?.();
  };

  const remove = () => {
    if (!entry) return;
    if (!confirm(
      t("Remove this model from MTPLX?") + "\n" +
      t("This unregisters the model from the picker only. The files on disk stay intact. Delete the folder from Finder if you want to free the space."),
    )) return;
    hide.mutate(entry.directory_name);
  };

  const facts = useMemo(() => {
    if (!entry) return [] as Array<{ label: string; value: string; detail?: string }>;
    const rows: Array<{ label: string; value: string; detail?: string }> = [];
    const base = entry.source_repo ?? entry.base_trunk;
    if (base) rows.push({ label: t("Base model"), value: base });
    if (entry.depth && entry.depth > 0 && entry.multiplier && entry.multiplier > 1) {
      rows.push({
        label: t("Speed"),
        value: cfmt(t("%.2f× baseline at depth %lld"), [entry.multiplier, entry.depth]),
        detail: entry.tok_s_at_build != null
          ? cfmt(t("%.1f tok/s at build time"), [entry.tok_s_at_build])
          : undefined,
      });
    }
    if (entry.recipe?.body_bits != null) {
      rows.push({
        label: t("Weights"),
        value: cfmt(t("%lld-bit %@, group size %lld"), [
          entry.recipe.body_bits,
          entry.recipe.body_mode === "hadamard" ? t("Hadamard") : t("Affine"),
          entry.recipe.body_group_size ?? 0,
        ]),
      });
    }
    if (entry.size_on_disk > 0) {
      rows.push({ label: t("Size on disk"), value: fmt.fileSize(entry.size_on_disk) });
    }
    const sampler = entry.sampler;
    if (sampler?.temperature != null && sampler.top_p != null && sampler.top_k != null) {
      const number = (value: number) => value.toLocaleString(undefined, {
        minimumFractionDigits: 1,
        maximumFractionDigits: 2,
      });
      rows.push({
        label: t("Sampler"),
        value: cfmt(t("temperature %@ · top-p %@ · top-k %lld"), [
          number(sampler.temperature), number(sampler.top_p), sampler.top_k,
        ]),
      });
    }
    if (entry.profile) rows.push({ label: t("Profile"), value: entry.profile });
    if (entry.mtplx_version) {
      rows.push({ label: t("Built with"), value: cfmt(t("MTPLX %@"), [entry.mtplx_version]) });
    }
    rows.push({
      label: t("Hugging Face"),
      value: entry.published_repo ?? t("Not published"),
    });
    return rows;
  }, [entry, t]);

  if (forged.isPending) {
    return (
      <div className="forge-loading">
        <Loader2 size={16} className="forge-spin" />
        <span>{t("Loading model")}</span>
      </div>
    );
  }
  if (forged.error) {
    return (
      <EmptyState
        icon={TriangleAlert}
        title={t("Couldn't load models")}
        message={t("Something went wrong. Try again.")}
        action={() => forged.refetch()}
        actionLabel={t("Retry")}
      />
    );
  }
  if (entries.length === 0) {
    return (
      <EmptyState
        icon={Inbox}
        title={t("No forged models yet")}
        message={t("Run a Forge build under the Create tab and your models will land here for re-verification, publishing, and inspection.")}
      />
    );
  }

  return (
    <div className="forge-mine">
      <div className="forge-mine-list">
        {entries.map((row) => {
          const isSelected = row.id === entry?.id;
          return (
            <button
              key={row.id}
              type="button"
              className={`forge-entry${isSelected ? " on" : ""}`}
              onClick={() => { setSelected(row.id); setShowsRuntimeFile(false); }}
            >
              <span className="forge-entry-title">
                <Hammer size={11} strokeWidth={2.2} style={{ color: isSelected ? "var(--mtplx-accent-chrome)" : "var(--mtplx-type-tertiary)" }} />
                {row.branded_name}
              </span>
              {row.source_repo ? <span className="forge-entry-repo">{row.source_repo}</span> : null}
              <span className="forge-entry-chips">
                {row.depth && row.depth > 0 ? <Chip text={cfmt(t("D%lld"), [row.depth])} /> : null}
                {row.multiplier && row.multiplier > 1 ? <Chip text={cfmt(t("%.2f× baseline"), [row.multiplier])} /> : null}
                {row.size_on_disk > 0 ? <Chip text={fmt.fileSize(row.size_on_disk)} /> : null}
                {row.published_repo ? (
                  <Chip text={t("published")} icon={<BadgeCheck size={9} strokeWidth={2} />} />
                ) : null}
              </span>
            </button>
          );
        })}
      </div>
      {entry ? (
        <div className="forge-mine-detail">
          <div className="forge-detail-head">
            <h3>{entry.branded_name}</h3>
            {entry.forged_at ? (
              <p>{cfmt(t("Forged %@"), [new Date(entry.forged_at).toLocaleString()])}</p>
            ) : null}
            <code>{entry.local_path}</code>
          </div>
          <div className="forge-detail-actions">
            <button type="button" className="forge-action forge-action-emphasis" disabled={command.isPending} onClick={use}>
              <Play size={11} fill="currentColor" strokeWidth={0} />
              {t("Use")}
            </button>
            <button type="button" className="forge-action forge-action-danger" disabled={hide.isPending} onClick={remove}>
              <Trash2 size={11} strokeWidth={2.2} />
              {t("Remove")}
            </button>
          </div>
          {hide.error ? <p role="alert">{hide.error.message}</p> : null}
          {command.error ? <p role="alert">{command.error.message}</p> : null}
          <div className="forge-facts">
            {facts.map((fact) => (
              <div className="forge-fact" key={fact.label}>
                <span className="forge-fact-label">{fact.label.toUpperCase()}</span>
                <span className="forge-fact-value">
                  {fact.value}
                  {fact.detail ? <small>{fact.detail}</small> : null}
                </span>
              </div>
            ))}
          </div>
          {entry.raw && Object.keys(entry.raw).length > 0 ? (
            <>
              <button type="button" className="forge-runtime-toggle" aria-expanded={showsRuntimeFile}
                onClick={() => setShowsRuntimeFile((open) => !open)}>
                <ChevronRight size={9} strokeWidth={2.6}
                  style={{ transform: showsRuntimeFile ? "rotate(90deg)" : undefined, transition: "transform 0.18s" }} />
                <span className="forge-runtime-label">{t("Runtime file").toUpperCase()}</span>
                <code>mtplx_runtime.json</code>
              </button>
              {showsRuntimeFile ? (
                <pre className="forge-runtime-json">{JSON.stringify(entry.raw, null, 2)}</pre>
              ) : null}
            </>
          ) : (
            <p className="forge-note">{t("mtplx_runtime.json missing or unreadable.")}</p>
          )}
        </div>
      ) : null}
    </div>
  );
}

// ForgeTab.swift: the tab shell — segmented header, divider, sub-mode body.
export function ForgeTab({ onUseModel }: { onUseModel?: () => void }) {
  const t = useText();
  const [sub, setSub] = useState<SubMode>("create");
  const { status } = usePanel();
  const building = status?.forge?.exit === null;

  if (!status) {
    return (
      <EmptyState
        icon={Hammer}
        title={t("Forge backend not available")}
        message={t("Install or update MTPLX to use Forge. The rest of the app still works without it.")}
      />
    );
  }

  const segments: Array<[SubMode, LucideIcon, string]> = [
    ["create", WandSparkles, "Create"],
    ["discover", Globe, "Discover"],
    ["mine", Inbox, "My Models"],
  ];

  return (
    <div className="forge">
      <header className="forge-header">
        <div className="forge-title">
          <Hammer size={14} strokeWidth={2.2} />
          <span>{t("Forge")}</span>
        </div>
        <div className="forge-seg" role="tablist" aria-label={t("Forge")}>
          {segments.map(([id, Icon, en]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={sub === id}
              className={sub === id ? "on" : ""}
              onClick={() => setSub(id)}
            >
              <Icon size={10.5} strokeWidth={2.2} />
              <span>{t(en)}</span>
            </button>
          ))}
        </div>
        <button
          type="button"
          className="forge-cta"
          title={t(building ? "A build is in progress. Go back to it." : "Start a new build")}
          onClick={() => setSub("create")}
        >
          {building ? <ArrowRight size={10.5} strokeWidth={2.6} /> : <Plus size={10.5} strokeWidth={2.8} />}
          <span>{t(building ? "Continue build" : "New build")}</span>
        </button>
      </header>
      <div className="forge-rule" />
      {sub === "create" ? (
        <ForgeCreate status={status} onSubMode={setSub} />
      ) : sub === "discover" ? (
        <ForgeDiscover status={status} />
      ) : (
        <ForgeMine status={status} onUseModel={onUseModel} />
      )}
    </div>
  );
}