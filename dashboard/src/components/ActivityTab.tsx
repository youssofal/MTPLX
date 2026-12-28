// The Activity tab, rebuilt 1:1 against the Mac app's ActivityTab.swift:
// in-flight first, then why the last turn was fast or slow (Speed + Cache
// truth), recent completions, cache summary, SessionBank and engine
// sessions. Common surfaces come from app-ui.tsx (Card.swift, PillBadge.swift,
// StatTile.swift); strings come from the app's localization tables.
import { useState } from "react";
import {
  AlignLeft,
  BadgeCheck,
  Box,
  Brain,
  Clock,
  Filter,
  Gauge,
  GitBranch,
  HardDrive,
  HelpCircle,
  Inbox,
  Layers,
  MemoryStick,
  Moon,
  Radio,
  SlidersHorizontal,
  Thermometer,
  Trash,
  TriangleAlert,
  User,
  Users,
  Wrench,
  X,
  Zap,
} from "lucide-react";
import { api } from "../lib/api";
import { missReason } from "../lib/cacheExplanation";
import { fmt, fill } from "../lib/format";
import { useText } from "../lib/language";
import type { InFlightSnapshot, MetricsLatest, SessionBank, SessionBankPrefix, SessionRow, SessionsPayload } from "../lib/types";
import { useDashboardStore } from "../state/store";
import { AppCard, Hairline, MicroHeader, Pill, SmallButton, StatTile, TruthRow } from "./app-ui";

const ACCENT = "var(--mtplx-accent-chrome)";
const SECONDARY = "var(--mtplx-type-secondary)";
const SUCCESS = "var(--mtplx-success)";
const WARNING = "var(--mtplx-warning)";
const DANGER = "var(--mtplx-danger)";

type T = (text: string) => string;

// MARK: - Readouts (ported from ActivityTab.swift)

function userSpeedText(l: MetricsLatest | null, t: T): string {
  if (!l) return t("No request completed yet.");
  const parts: string[] = [];
  if (l.decode_tok_s != null) parts.push(`${fmt.tps(l.decode_tok_s)} ${t("tok/s generation")}`);
  if (l.together_tok_s != null) parts.push(`${t("all agents")} ${fmt.tps(l.together_tok_s)} ${t("tok/s")}`);
  if (l.request_tok_s != null) parts.push(`${fmt.tps(l.request_tok_s)} ${t("tok/s end-to-end")}`);
  const elapsed = l.request_elapsed_s ?? l.elapsed_s;
  if (elapsed != null) parts.push(`${t("elapsed")} ${fmt.duration(elapsed)}`);
  const completion = l.completion_tokens ?? l.generated_tokens;
  if (completion != null) parts.push(`${fmt.integer(completion)} ${t("output tok")}`);
  return parts.length ? parts.join(" · ") : t("No speed data yet.");
}

function thinkingSummary(l: MetricsLatest | null, t: T): string | null {
  const reasoningEnd = l?.reasoning_s;
  if (reasoningEnd == null || !Number.isFinite(reasoningEnd) || reasoningEnd < 0) return null;
  const tokens = l?.reasoning_tokens;
  if (tokens != null && tokens <= 0) return null;
  const ttft = l?.ttft_s;
  const firstToken = ttft != null && Number.isFinite(ttft) && ttft >= 0 && ttft <= reasoningEnd ? ttft : 0;
  const seconds = reasoningEnd - firstToken;
  let text = tokens != null
    ? fill(t("thought for %@, %@ tokens"), [fmt.thinkingSeconds(seconds), fmt.integer(tokens)])
    : fill(t("thought for %@"), [fmt.thinkingSeconds(seconds)]);
  const first = l?.first_visible_s;
  if (first != null && Number.isFinite(first)) {
    text += " · " + (l?.first_visible_kind === "tool_call"
      ? fill(t("first tool call at %@"), [fmt.thinkingSeconds(first)])
      : fill(t("first answer at %@"), [fmt.thinkingSeconds(first)]));
  }
  return text;
}

function reasoningParts(l: MetricsLatest): string[] {
  const mode = l.request_reasoning_mode ?? (l.request_enable_thinking === false ? "off" : "on");
  const parts = [`reasoning ${mode}`];
  const last = parts.length - 1;
  if (l.request_enable_thinking === false && mode !== "off") parts[last] += " -> off";
  if (l.request_enable_thinking_override === true) parts[last] += " override";
  if (l.request_reasoning_parser === "none") parts.push("parser off");
  if (l.strip_assistant_reasoning_history === true) parts.push("history stripped");
  else if (l.preserve_thinking_effective === false) parts.push("history not preserved");
  return parts;
}

function decodeSpeedText(l: MetricsLatest | null, t: T): string {
  if (!l) return t("No decode data yet.");
  const parts: string[] = [];
  if (l.decode_tok_s != null) parts.push(`${t("generation")} ${fmt.tps(l.decode_tok_s)}`);
  if (l.display_decode_tok_s != null && l.display_decode_tok_s !== l.decode_tok_s) {
    parts.push(`${t("window")} ${fmt.tps(l.display_decode_tok_s)}`);
  }
  if (l.server_tok_s != null) parts.push(`${t("server")} ${fmt.tps(l.server_tok_s)}`);
  if (l.decode_elapsed_s != null) parts.push(`${t("decode")} ${fmt.duration(l.decode_elapsed_s)}`);
  return parts.length ? parts.join(" · ") : t("No decode data yet.");
}

function prefillSpeedText(l: MetricsLatest | null, t: T): string {
  if (!l) return t("No prefill data yet.");
  const parts: string[] = [];
  if (l.ttft_s != null) parts.push(`${t("TTFT")} ${fmt.duration(l.ttft_s)}`);
  if (l.readable_prefill_tok_s != null) {
    parts.push(l.prefill_throttled
      ? `${fmt.tps(l.readable_prefill_tok_s)} ${t("tok/s")}, ${t("throttled")}`
      : `${fmt.tps(l.readable_prefill_tok_s)} ${t("tok/s")}`);
  }
  if (l.cached_tokens != null && l.cached_tokens > 0) parts.push(`${fmt.integer(l.cached_tokens)} ${t("cached")}`);
  if (l.new_prefill_tokens != null) parts.push(`${fmt.integer(l.new_prefill_tokens)} ${t("new")}`);
  if (l.ssd_cache_hit === true && l.ssd_restore_s != null) {
    parts.push(`${t("SSD restore")} ${fmt.duration(l.ssd_restore_s)}`);
  }
  return parts.length ? parts.join(" · ") : t("No prefill data yet.");
}

function verifyCostText(l: MetricsLatest | null, t: T): string {
  if (!l) return t("No verify data yet.");
  const calls = l.verify_calls;
  if (calls == null || calls <= 0) return t("Baseline or no speculative verify calls.");
  const parts = [`${fmt.integer(calls)} ${t("calls")}`];
  if (l.verify_time_s != null) {
    parts.push(`${t("total")} ${fmt.duration(l.verify_time_s)}`);
    parts.push(`${fmt.milliseconds(l.verify_time_s / Math.max(1, calls))}/${t("call")}`);
    const completion = l.completion_tokens ?? l.generated_tokens;
    if (completion != null && completion > 0) {
      parts.push(`${fmt.milliseconds(l.verify_time_s / completion)}/${t("output tok")}`);
    }
  }
  if (l.verify_forward_time_s != null) parts.push(`${t("forward")} ${fmt.duration(l.verify_forward_time_s)}`);
  return parts.join(" · ");
}

function promptPressureText(l: MetricsLatest | null, t: T): string {
  if (!l) return t("No prompt data yet.");
  const parts: string[] = [];
  if (l.prompt_tokens != null) parts.push(`${fmt.integer(l.prompt_tokens)} ${t("prompt tok")}`);
  const raw = l.transcript_raw_message_chars;
  const canonical = l.transcript_canonical_message_chars;
  if (raw != null && canonical != null && raw > 0) {
    const saved = Math.max(0, raw - canonical);
    parts.push(`${fmt.integer(canonical)} ${t("chars")}`);
    if (saved > 0) parts.push(`${t("saved")} ${fmt.integer(saved)}`);
  }
  if (l.transcript_canonicalized === true) parts.push(t("compacted"));
  if (l.transcript_compacted_active_read_chars != null && l.transcript_compacted_active_read_chars > 0) {
    parts.push(`${t("read saved")} ${fmt.integer(l.transcript_compacted_active_read_chars)}`);
  }
  return parts.length ? parts.join(" · ") : t("No prompt data yet.");
}

function speedVerdict(l: MetricsLatest | null, t: T): { label: string; tint: string; emphasized: boolean } {
  if (!l) return { label: t("waiting"), tint: SECONDARY, emphasized: false };
  const userRate = l.together_tok_s ?? l.decode_tok_s ?? l.request_tok_s;
  const displayRate = l.decode_tok_s ?? l.display_decode_tok_s;
  const prompt = l.prompt_tokens ?? 0;
  if (userRate != null) {
    if (prompt >= 10_000 && userRate >= 25) return { label: t("long turn healthy"), tint: SUCCESS, emphasized: false };
    if (prompt >= 10_000 && userRate < 20) return { label: t("long turn slow"), tint: WARNING, emphasized: true };
    if (userRate >= 30) return { label: t("healthy"), tint: SUCCESS, emphasized: false };
    if (displayRate != null && displayRate >= 30 && userRate >= 25) {
      return { label: t("decode healthy"), tint: SUCCESS, emphasized: false };
    }
    if (userRate < 15) return { label: t("slow"), tint: WARNING, emphasized: true };
    return { label: t("watch"), tint: WARNING, emphasized: false };
  }
  return { label: t("no speed sample"), tint: SECONDARY, emphasized: false };
}

function decodeTint(l: MetricsLatest | null): string {
  const rate = l?.together_tok_s ?? l?.decode_tok_s ?? l?.display_decode_tok_s;
  if (rate == null) return SECONDARY;
  if (rate >= 30) return SUCCESS;
  if (rate < 20) return WARNING;
  return ACCENT;
}

function prefillTint(l: MetricsLatest | null): string {
  if (!l) return SECONDARY;
  if (l.prefill_throttled && l.readable_prefill_tok_s != null) return WARNING;
  if (l.session_cache_hit === true || (l.cached_tokens ?? 0) > 0) return SUCCESS;
  if ((l.ttft_s ?? 0) > 8) return WARNING;
  return ACCENT;
}

function verifyTint(l: MetricsLatest | null): string {
  const calls = l?.verify_calls;
  const verify = l?.verify_time_s;
  if (l == null || calls == null || calls <= 0 || verify == null) return SECONDARY;
  return verify * 1000 / Math.max(1, calls) > 100 ? WARNING : ACCENT;
}

function promptPressureTint(l: MetricsLatest | null): string {
  if (!l) return SECONDARY;
  const prompt = l.prompt_tokens ?? 0;
  if (prompt >= 16_000) return WARNING;
  if (l.transcript_canonicalized === true) return SUCCESS;
  return SECONDARY;
}

function cacheVerdictLabel(v: MetricsLatest["request_cache_verdict"]): string {
  if (v === "hit") return "hit";
  if (v === "miss") return "miss";
  return "--";
}

function cacheVerdictTint(v: MetricsLatest["request_cache_verdict"]): string {
  if (v === "hit") return SUCCESS;
  if (v === "miss") return SECONDARY;
  return `color-mix(in srgb, ${SECONDARY} 65%, transparent)`;
}

function cacheTruthText(l: MetricsLatest | null, t: T): string {
  if (!l) return t("No request completed yet.");
  if (l.request_cache_verdict === "hit") {
    const parts = ["hit"];
    if (l.cache_source) parts.push(l.cache_source.toUpperCase());
    if (l.cached_tokens != null && l.cached_tokens > 0) parts.push(`${fmt.integer(l.cached_tokens)} ${t("cached")}`);
    if (l.new_prefill_tokens != null) parts.push(`${fmt.integer(l.new_prefill_tokens)} ${t("new")}`);
    if (l.ssd_restore_s != null && l.ssd_restore_s > 0) parts.push(`${t("restore")} ${fmt.duration(l.ssd_restore_s)}`);
    return parts.join(" · ");
  }
  if (l.request_cache_verdict === "miss") {
    return `${t("miss")} · ${missReason(l.cache_miss_reason, t) ?? t("new or uncached request")}`;
  }
  const reason = missReason(l.cache_miss_reason, t);
  return reason ? `${t("unknown")} · ${reason}` : t("unknown · no cache verdict from the model");
}

function frontierTruthText(l: MetricsLatest | null, t: T): string {
  if (!l) return t("No frontier data yet.");
  const policy = l.live_frontier_policy ?? "none";
  if (l.live_frontier_result_turn === true) {
    if (l.live_frontier_hit === true) {
      const mode = l.live_frontier_restore_mode ?? l.session_restore_mode ?? policy;
      if (l.opencode_tool_history_live_frontier_restore === true || mode === "reference_lease") {
        return t("hit · exact live frontier");
      }
      if (mode.includes("near_prefix")) return t("hit · near prefix restore");
      if (mode.includes("clone")) return t("hit · snapshot restore");
      return `${t("hit")} · ${mode}`;
    }
    return `${t("miss")} · ${missReason(l.live_frontier_miss_reason ?? l.cache_miss_reason, t) ?? policy}`;
  }
  if (l.request_session_keep_live_ref === true) {
    if (l.opencode_tool_history_live_frontier_restore === true || policy.includes("live_reference")) {
      return t("armed for next tool result · exact live frontier");
    }
    return `${t("armed for next tool result")} · ${policy}`;
  }
  if (l.request_session_keep_live_ref_reason) return `${policy} · ${l.request_session_keep_live_ref_reason}`;
  return policy;
}

function transcriptTruthText(l: MetricsLatest | null, t: T): string {
  if (!l) return t("No transcript data yet.");
  const raw = l.transcript_raw_message_chars ?? 0;
  const canonical = l.transcript_canonical_message_chars ?? raw;
  const saved = Math.max(0, raw - canonical);
  const toolSaved = (l.transcript_compacted_tool_result_chars ?? 0)
    + (l.transcript_compacted_active_tool_result_chars ?? 0)
    + (l.transcript_compacted_active_read_chars ?? 0);
  if (raw <= 0) return t("No transcript data yet.");
  const parts = [`${fmt.integer(canonical)} ${t("chars")}`];
  if (saved > 0) parts.push(`${t("saved")} ${fmt.integer(saved)}`);
  if (toolSaved > 0) parts.push(`${t("tool output compacted")} ${fmt.integer(toolSaved)}`);
  if (l.transcript_compacted_active_tool_result_read_hints != null && l.transcript_compacted_active_tool_result_read_hints > 0) {
    parts.push(`${fmt.integer(l.transcript_compacted_active_tool_result_read_hints)} ${t("next-read hints")}`);
  }
  const files = l.transcript_inspection_read_budget_candidate_messages;
  const maxLines = l.transcript_inspection_read_budget_max_lines_per_file;
  if (files != null && files > 1 && maxLines != null) {
    parts.push(`${t("read digest budget")} ${files}x${maxLines} ${t("lines")}`);
  }
  return parts.join(" · ");
}

function compactToolList(names: string[] | null | undefined, limit = 5): string {
  const clean = (names ?? []).map((n) => n.trim()).filter((n) => n.length > 0);
  if (!clean.length) return "none";
  const visible = clean.slice(0, Math.min(clean.length, Math.max(1, limit))).join(", ");
  const remaining = clean.length - Math.min(clean.length, Math.max(1, limit));
  return remaining > 0 ? `${visible}, +${remaining}` : visible;
}

function toolSurfaceText(l: MetricsLatest | null, t: T): string {
  if (!l) return t("No tool data yet.");
  const client = l.request_client_hint ?? "client";
  const hidden = l.request_hidden_tool_names ?? [];
  if (l.request_filtered_tool_count != null) {
    let active = `${client} · ${fmt.integer(l.request_filtered_tool_count)} ${t("active")}`;
    if (l.request_filtered_tool_names?.length) active += `: ${compactToolList(l.request_filtered_tool_names)}`;
    const parts = [active];
    if (hidden.length) parts.push(`${t("hid")} ${fmt.integer(hidden.length)}: ${compactToolList(hidden)}`);
    return parts.join(" · ");
  }
  if (l.request_filtered_tool_names?.length) {
    return `${client} · ${fmt.integer(l.request_filtered_tool_names.length)} ${t("active")}: ${compactToolList(l.request_filtered_tool_names)}`;
  }
  if (l.request_tools_hidden_by_bridge === true && hidden.length) {
    return `${client} · 0 ${t("active")} · ${t("hid")} ${fmt.integer(hidden.length)}: ${compactToolList(hidden)}`;
  }
  if (l.request_tool_names?.length) {
    return `${client} · ${fmt.integer(l.request_tool_names.length)} ${t("advertised")}: ${compactToolList(l.request_tool_names)}`;
  }
  if (l.request_tool_count != null && l.request_tool_count > 0) {
    return `${client} · ${fmt.integer(l.request_tool_count)} ${t("advertised")}`;
  }
  return `${client} · ${t("no tools advertised")}`;
}

function generationTruthText(l: MetricsLatest | null): string {
  if (!l) return "No generation data yet.";
  return [...reasoningParts(l)].join(" · ");
}

function responseCapText(l: MetricsLatest | null, t: T): string {
  if (!l) return t("No cap data yet.");
  const parts: string[] = [];
  if (l.uncapped_response_requested === true) parts.push(t("request uncapped"));
  else if (l.request_max_tokens != null) parts.push(`${t("request")} ${fmt.integer(l.request_max_tokens)}`);
  else parts.push(`${t("request")} --`);
  if (l.effective_max_tokens != null) parts.push(`${t("effective")} ${fmt.integer(l.effective_max_tokens)}`);
  if (l.decode_lease_tokens != null && l.effective_max_tokens !== l.decode_lease_tokens) {
    parts.push(`${t("lease")} ${fmt.integer(l.decode_lease_tokens)}`);
  }
  if (l.server_cap_applied === true) {
    parts.push(l.server_max_response_tokens != null
      ? `${t("server cap")} ${fmt.integer(l.server_max_response_tokens)}`
      : t("server cap"));
  }
  if (l.context_cap_applied === true) parts.push(t("context cap"));
  if (l.uncapped_response_lease_applied === true) parts.push(t("uncapped lease"));
  return parts.join(" · ");
}

function prefillCell(l: MetricsLatest): string {
  if (l.readable_prefill_tok_s != null) return fmt.tps(l.readable_prefill_tok_s);
  if (l.cached_tokens != null && l.cached_tokens > 0) return "cached";
  return "--";
}

// MARK: - Cards

function InFlightCard({ requests, t }: { requests: InFlightSnapshot[]; t: T }) {
  const [cancellingId, setCancellingId] = useState<string | null>(null);
  const subtitle = requests.length
    ? (requests.length > 1 ? `${requests.length} ${t("requests")}` : `${requests.length} ${t("active")}`)
    : t("No active requests.");
  const cancel = async (requestId: string) => {
    setCancellingId(requestId);
    try { await api.postCancel(requestId); } finally { setCancellingId(null); }
  };
  return (
    <AppCard title={t("In Flight")} subtitle={subtitle}
      trailing={requests.length === 0
        ? <Pill text={t("idle")} icon={<Moon size={10} />} />
        : undefined}>
      {requests.length === 0 ? (
        <p className="hint-text">{t("Live requests will show up here. Hit Cancel to stop one.")}</p>
      ) : (
        <div className="inflight-list">
          {requests.map((request) => {
            const prefill = request.prefill_state;
            const prefillActive = prefill != null && (prefill.phase === "started" || prefill.phase === "chunk");
            const progress = prefillActive && prefill.tokens_total > 0
              ? (prefill.tokens_done ?? 0) / prefill.tokens_total
              : null;
            return (
              <div className="inflight-row" key={request.request_id}>
                <div className="inflight-top">
                  <span className="dot" style={{ background: request.cancelled ? DANGER : SUCCESS }} />
                  <b className="inflight-id">{fmt.shortId(request.request_id)}</b>
                  <small>{fill(t("· %@ ago"), [fmt.relative(request.age_s)])}</small>
                  {request.session_id?.trim() ? (
                    <Pill text={`${t("session")} ${fmt.fingerprint(request.session_id)}`} icon={<User size={10} />} tint={ACCENT} />
                  ) : null}
                  {prefillActive && progress != null ? (
                    <Pill text={`${t("PREFILL")} ${fmt.percent(progress, 0)}`} icon={<Gauge size={10} />} tint={WARNING} emphasized />
                  ) : null}
                  <span className="grow" />
                  <SmallButton onClick={() => cancel(request.request_id)}
                    disabled={request.cancelled || cancellingId === request.request_id}>
                    {cancellingId === request.request_id
                      ? <span className="spinner" />
                      : <><X size={11} />{t("Cancel")}</>}
                  </SmallButton>
                </div>
                <p className="inflight-digest">{request.prompt_digest || request.prompt_preview}</p>
                <div className="inflight-meta">
                  <span><AlignLeft size={10} />{fmt.integer(request.prompt_tokens)} {t("prompt tok")}</span>
                  {request.generated_tokens != null && request.generated_tokens > 0 ? (
                    <span>{fmt.integer(request.generated_tokens)} {t("output tok")}</span>
                  ) : null}
                  {request.model ? <span><Box size={10} />{request.model}</span> : null}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </AppCard>
  );
}

function SpeedTruthCard({ latest, t }: { latest: MetricsLatest | null; t: T }) {
  const verdict = speedVerdict(latest, t);
  const thinking = thinkingSummary(latest, t);
  return (
    <AppCard className="turn-card" title={t("Speed")} subtitle={t("Where the last agent turn spent time.")}
      trailing={<Pill text={verdict.label} tint={verdict.tint}
        icon={verdict.tint === SECONDARY ? <Clock size={10} /> : verdict.emphasized ? <TriangleIcon /> : <BadgeCheck size={10} />}
        emphasized={verdict.emphasized} />}>
      <div className="turn-scroll">
        <TruthRow label={t("User speed")} value={userSpeedText(latest, t)} icon={<Gauge size={12} />} tint={verdict.tint} />
        <TruthRow label={t("Thinking")} value={thinking ?? "--"} icon={<Brain size={12} />}
          tint={thinking ? ACCENT : SECONDARY} />
        <TruthRow label={t("Agent lane")} value={latest ? reasoningParts(latest).join(" · ") : "--"}
          icon={<GitBranch size={12} />}
          tint={latest?.request_enable_thinking === false ? WARNING
            : latest?.request_tools_hidden_by_bridge === true ? SUCCESS : ACCENT} />
        <TruthRow label={t("Decode")} value={decodeSpeedText(latest, t)} icon={<Zap size={12} />} tint={decodeTint(latest)} />
        <TruthRow label={t("Prefill")} value={prefillSpeedText(latest, t)} icon={<Gauge size={12} />} tint={prefillTint(latest)} />
        <TruthRow label={t("Verify cost")} value={verifyCostText(latest, t)} icon={<BadgeCheck size={12} />} tint={verifyTint(latest)} />
        <TruthRow label={t("Prompt pressure")} value={promptPressureText(latest, t)} icon={<AlignLeft size={12} />}
          tint={promptPressureTint(latest)} />
      </div>
    </AppCard>
  );
}

function TriangleIcon() {
  return (
    <svg width="10" height="10" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M12 3 22 21H2Z" />
    </svg>
  );
}

function CacheTruthCard({ latest, t }: { latest: MetricsLatest | null; t: T }) {
  const frontierBadge = latest
    ? (latest.live_frontier_result_turn === true
      ? (latest.live_frontier_hit === true ? t("frontier hit") : t("frontier miss"))
      : latest.request_session_keep_live_ref === true ? t("frontier armed") : null)
    : null;
  return (
    <AppCard className="turn-card" title={t("Cache")} subtitle={t("Why the last agent turn was fast or slow.")}
      trailing={frontierBadge ? (
        <Pill text={frontierBadge}
          icon={latest?.live_frontier_hit === true ? <Zap size={10} /> : <GitBranch size={10} />}
          tint={latest?.live_frontier_hit === false ? WARNING : ACCENT}
          emphasized={latest?.live_frontier_hit === true} />
      ) : undefined}>
      <div className="turn-scroll">
        <TruthRow label={t("Request cache")} value={cacheTruthText(latest, t)}
          icon={latest?.request_cache_verdict === "hit" ? <MemoryStick size={12} />
            : latest?.request_cache_verdict === "miss" ? <TriangleAlert size={12} /> : <HelpCircle size={12} />}
          tint={cacheVerdictTint(latest?.request_cache_verdict)} />
        <TruthRow label={t("Live frontier")} value={frontierTruthText(latest, t)}
          icon={latest?.request_session_keep_live_ref === true ? <Zap size={12} /> : <Layers size={12} />}
          tint={latest?.live_frontier_hit === false ? WARNING : ACCENT} />
        <TruthRow label={t("Transcript")} value={transcriptTruthText(latest, t)} icon={<AlignLeft size={12} />}
          tint={latest?.transcript_canonicalized === true ? SUCCESS : SECONDARY} />
        <TruthRow label={t("Tool surface")} value={toolSurfaceText(latest, t)}
          icon={latest?.request_tools_hidden_by_bridge === true ? <SlidersHorizontal size={12} /> : <Wrench size={12} />}
          tint={latest?.request_tools_hidden_by_bridge === true ? SUCCESS : SECONDARY} />
        <TruthRow label={t("Generation")} value={generationTruthText(latest)} icon={<Brain size={12} />}
          tint={latest?.request_enable_thinking === false ? WARNING : ACCENT} />
        <TruthRow label={t("Response cap")} value={responseCapText(latest, t)} icon={<Filter size={12} />}
          tint={latest?.server_cap_applied === true || latest?.context_cap_applied === true
            || latest?.uncapped_response_lease_applied === true ? WARNING : SECONDARY} />
      </div>
    </AppCard>
  );
}

function RecentCard({ recent, t }: { recent: MetricsLatest[]; t: T }) {
  return (
    <AppCard title={t("Recent")}
      subtitle={recent.length === 0 ? t("Nothing recorded yet.") : `${recent.length} ${t("requests")}`}
      trailing={recent.length > 0
        ? <Pill text={t("live updates")} icon={<Radio size={10} />} tint={SUCCESS} />
        : undefined}>
      {recent.length === 0 ? (
        <p className="hint-text tall">{t("Finished requests will show up here.")}</p>
      ) : (
        <div className="recent-table">
          <div className="recent-head">
            <span>{t("Session")}</span><span>{t("Decode")}</span><span>{t("Prefill")}</span>
            <span>{t("TTFT")}</span><span>{t("Tokens")}</span><span>{t("Cache")}</span>
          </div>
          <Hairline />
          {recent.slice(0, 32).map((metric, i) => (
            <div className="recent-entry" key={metric.completed_at_s ?? i}>
              <div className="recent-row">
                <span className="recent-session">{fmt.fingerprint(metric.session_id)}</span>
                <span className="recent-num">{fmt.tps(metric.decode_tok_s)}</span>
                <span className="recent-num muted">
                  {metric.prefill_throttled && metric.readable_prefill_tok_s != null ? (
                    <Thermometer size={9} style={{ color: WARNING }} aria-label={t("Read while macOS was slowing the GPU because the Mac was hot.")} />
                  ) : null}
                  {prefillCell(metric)}
                </span>
                <span className="recent-num muted">{fmt.duration(metric.ttft_s)}</span>
                <span className="recent-num">{fmt.integer(metric.generated_tokens ?? metric.completion_tokens)}</span>
                <span className="recent-verdict" style={{ color: cacheVerdictTint(metric.request_cache_verdict) }}>
                  {cacheVerdictLabel(metric.request_cache_verdict)}
                </span>
              </div>
              {thinkingSummary(metric, t) ? (
                <div className="recent-thinking"><Brain size={10} />{thinkingSummary(metric, t)}</div>
              ) : null}
              {i < Math.min(recent.length, 32) - 1 ? <Hairline opacity={0.3} /> : null}
            </div>
          ))}
        </div>
      )}
    </AppCard>
  );
}

function CacheSummaryCard({ sessions, sessionBank, t }: {
  sessions: SessionsPayload | null; sessionBank: SessionBank | null; t: T;
}) {
  const lastMiss = missReason(sessionBank?.last_miss_reason, t);
  return (
    <AppCard title={t("Cache Summary")}>
      <div className="stat-row">
        <StatTile label={t("Sessions")} value={fmt.integer(sessions?.count ?? sessions?.sessions.length)}
          icon={<Users size={10} />} tint={ACCENT} />
        <span className="v-divider" />
        <StatTile label={t("Bank size")} value={fmt.bytes(sessionBank?.total_nbytes)}
          icon={<Inbox size={10} />} tint={SECONDARY} />
        <span className="v-divider" />
        <StatTile label={t("Bank capacity")} value={fmt.integer(sessionBank?.max_entries)}
          icon={<Layers size={10} />} tint={SECONDARY} />
        <span className="v-divider" />
        <StatTile label={t("Last miss")} value={lastMiss ?? "--"} sentence
          icon={<HelpCircle size={10} />} tint={lastMiss ? WARNING : SECONDARY} />
      </div>
    </AppCard>
  );
}

function BankPrefixTile({ prefix, t }: { prefix: SessionBankPrefix; t: T }) {
  const now = Date.now() / 1000;
  const age = Math.max(0, now - prefix.last_access_s);
  const hot = age < 60;
  return (
    <div className="bank-tile" style={hot ? { borderColor: `color-mix(in srgb, ${SUCCESS} 55%, transparent)` } : undefined}>
      <div className="bank-tile-top">
        <span className="dot" style={{ background: hot ? SUCCESS : "var(--mtplx-type-tertiary)" }} />
        <b>{fmt.fingerprint(prefix.session_id)}</b>
        <span className="grow" />
        <small>{fmt.relative(age)}</small>
      </div>
      <div className="bank-tile-meta">
        <span><AlignLeft size={10} />{fmt.integer(prefix.prefix_len)} {t("tok")}</span>
        <span><HardDrive size={10} />{fmt.bytes(prefix.nbytes)}</span>
      </div>
      <div className="bank-tile-state">
        {prefix.has_live_ref === true
          ? <Pill text={t("live")} icon={<Zap size={10} />} tint={ACCENT} />
          : <Pill text={t("cached")} icon={<BadgeCheck size={10} />} />}
        <small>{prefix.hits} {t("hits")}</small>
      </div>
    </div>
  );
}

function BankCard({ sessionBank, t }: { sessionBank: SessionBank | null; t: T }) {
  const [clearing, setClearing] = useState(false);
  const prefixes = sessionBank?.prefixes ?? [];
  const evictions = sessionBank?.eviction_log ?? [];
  const clearAll = async () => {
    if (!window.confirm(`${t("Clear all cache entries?")}\n${t("Clears every saved prompt cache. Running requests are not affected.")}`)) return;
    setClearing(true);
    try { await api.postClearCache(); } finally { setClearing(false); }
  };
  return (
    <AppCard title={t("SessionBank")} subtitle={t("Block-prefix reuse across requests and restarts.")}
      trailing={<SmallButton onClick={clearAll} disabled={clearing}><Trash size={11} />{t("Clear All")}</SmallButton>}>
      {prefixes.length > 0 ? (
        <div className="bank-grid">
          {prefixes.map((prefix) => <BankPrefixTile prefix={prefix} t={t} key={prefix.session_id} />)}
        </div>
      ) : (
        <p className="hint-text tall">{t("Cached chats will show up here as you use the app.")}</p>
      )}
      {evictions.length > 0 ? (
        <>
          <Hairline style={{ margin: "4px 0" }} />
          <MicroHeader text={t("Recent evictions")} icon={<Inbox size={10} />} />
          <div className="eviction-list">
            {evictions.slice(0, 6).map((eviction, i) => (
              <div className="eviction-row" key={i}>
                <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke={WARNING} strokeWidth="2" aria-hidden="true">
                  <circle cx="12" cy="12" r="9" /><path d="M9 12h6" />
                </svg>
                <span>{eviction.reason || "unknown"}</span>
                <span className="grow" />
                {eviction.session_id?.trim() ? (
                  <small>{fmt.fingerprint(eviction.session_id)}</small>
                ) : null}
              </div>
            ))}
          </div>
        </>
      ) : null}
    </AppCard>
  );
}

function SessionsCard({ sessions, sessionBank, t }: {
  sessions: SessionsPayload | null; sessionBank: SessionBank | null; t: T;
}) {
  const [clearingSession, setClearingSession] = useState<string | null>(null);
  const rows = sessions?.sessions ?? [];
  const hitsFor = (session: SessionRow) =>
    sessionBank?.prefixes.find((p) => p.session_id === session.session_id)?.hits ?? 0;
  const clearSession = async (sessionId: string) => {
    setClearingSession(sessionId);
    try { await api.postClearSession(sessionId); } finally { setClearingSession(null); }
  };
  return (
    <AppCard title={t("Engine Sessions")}>
      {rows.length > 0 ? (
        <div className="session-list">
          {rows.map((session, i) => (
            <div key={session.session_id}>
              <div className="session-row">
                <span className="dot" style={{ background: session.in_flight === true ? SUCCESS : SECONDARY }} />
                <b>{fmt.fingerprint(session.session_id)}</b>
                <span className="grow" />
                <span className="session-meta"><AlignLeft size={10} />{fmt.integer(session.prefix_len)} {t("tok")}</span>
                <span className="session-meta"><HardDrive size={10} />{fmt.bytes(session.bytes)}</span>
                {hitsFor(session) > 0 ? <small className="session-hits">{hitsFor(session)} {t("hits")}</small> : null}
                <small className="session-age">{fmt.relative(session.age_s ?? Date.now() / 1000 - session.last_access_s)}</small>
                <button type="button" className="borderless" title={t("Drop this session's cached prefix")}
                  aria-label={t("Clear session cache")} disabled={clearingSession === session.session_id}
                  onClick={() => clearSession(session.session_id)}>
                  {clearingSession === session.session_id ? <span className="spinner" /> : <Trash size={12} />}
                </button>
              </div>
              {i < rows.length - 1 ? <Hairline opacity={0.3} /> : null}
            </div>
          ))}
        </div>
      ) : (
        <p className="hint-text tall">{t("No active sessions.")}</p>
      )}
    </AppCard>
  );
}

export function ActivityTab() {
  const snapshot = useDashboardStore((s) => s.snapshot);
  const inFlight = useDashboardStore((s) => s.inFlight);
  const sessions = useDashboardStore((s) => s.sessions);
  const sessionBank = useDashboardStore((s) => s.sessionBank ?? s.sessions?.session_bank ?? null);
  const t = useText();
  const latest = snapshot?.latest ?? null;
  return (
    <div className="activity-col">
      <InFlightCard requests={inFlight} t={t} />
      <SpeedTruthCard latest={latest} t={t} />
      <CacheTruthCard latest={latest} t={t} />
      <RecentCard recent={snapshot?.recent ?? []} t={t} />
      <CacheSummaryCard sessions={sessions} sessionBank={sessionBank} t={t} />
      <BankCard sessionBank={sessionBank} t={t} />
      <SessionsCard sessions={sessions} sessionBank={sessionBank} t={t} />
    </div>
  );
}