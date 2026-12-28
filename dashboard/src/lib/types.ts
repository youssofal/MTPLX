// Type definitions for the MTPLX dashboard surface. These shapes mirror
// the Python-side `_mtplx_dashboard_snapshot` payload, `PUBLIC_MTPLX_STATS_KEYS`,
// `SessionBank.to_dict()`, and `EngineSessionManager.list_sessions()`.

export type MetricsLatest = {
  // ---- volume ----
  prompt_tokens?: number | null;
  cached_tokens?: number | null;
  new_prefill_tokens?: number | null;
  completion_tokens?: number | null;
  generated_tokens?: number | null;
  // ---- timing ----
  elapsed_s?: number | null;
  request_elapsed_s?: number | null;
  prompt_eval_time_s?: number | null;
  decode_elapsed_s?: number | null;
  ttft_s?: number | null;
  // Where the time to first token went, span by span (request_spans.py).
  ttft_spans?: {
    exclusive_s?: Record<string, number | null> | null;
  } | null;
  // ---- rates ----
  tok_s?: number | null;
  decode_tok_s?: number | null;
  prefill_tok_s?: number | null;
  request_tok_s?: number | null;
  server_tok_s?: number | null;
  sliding_decode_tok_s_first_32?: number | null;
  sliding_decode_tok_s_first_64?: number | null;
  sliding_decode_tok_s_last_32?: number | null;
  sliding_decode_tok_s_last_64?: number | null;
  // ---- speculative-decoding ----
  mtp_depth?: number | null;
  speculative_depth?: number | null;
  verify_calls?: number | null;
  accepted_drafts?: number | null;
  rejected_drafts?: number | null;
  drafted_tokens?: number | null;
  accepted_by_depth?: number[] | null;
  drafted_by_depth?: number[] | null;
  mean_accept_probability_by_depth?: number[] | null;
  correction_tokens?: number | null;
  bonus_tokens?: number | null;
  // ---- verify-decomposition (added by the dashboard) ----
  verify_time_s?: number | null;
  draft_time_s?: number | null;
  accept_time_s?: number | null;
  repair_time_s?: number | null;
  target_forward_time_s?: number | null;
  verify_forward_time_s?: number | null;
  verify_eval_time_s?: number | null;
  verify_logits_eval_time_s?: number | null;
  verify_hidden_eval_time_s?: number | null;
  verify_target_distribution_time_s?: number | null;
  verify_eval_unattributed_time_s?: number | null;
  snapshot_time_s?: number | null;
  commit_time_s?: number | null;
  capture_commit_time_s?: number | null;
  rollback_time_s?: number | null;
  graphbank?: Record<string, unknown> | null;
  repair_time_by_reject_depth_s?: Record<string, number> | null;
  // ---- when the request finished (wall clock, seconds) ----
  completed_at_s?: number | null;
  // ---- cancellation (a request that did not run to the end) ----
  request_cancelled?: boolean | null;
  cancellation_reason?: string | null;
  cancellation_elapsed_s?: number | null;
  stream_cancelled_by_client?: boolean | null;
  // ---- cache ----
  // null on a cancelled request whose prefill had not finished: unknown.
  session_cache_hit?: boolean | null;
  cache_miss_reason?: string | null;
  cache_source?: string | null;
  session_restore_mode?: string | null;
  session_id?: string | null;
  // ---- refusal / error (a request the server turned away or failed) ----
  error_kind?: string | null;
  error_status?: number | null;
  error_detail?: string | null;
  refusal_reason?: string | null;
  retry_when?: string | null;
  retry_can_succeed?: boolean | null;
  context_len?: number | null;
  lock_wait_time_s?: number | null;
  // ---- memory ----
  peak_memory_bytes?: number | null;
  // ---- reasoning ----
  reasoning_reentries?: number | null;
  reasoning_tokens?: number | null;
  answer_tokens?: number | null;
  // ---- server caps ----
  request_max_tokens?: number | null;
  server_max_response_tokens?: number | null;
  effective_max_tokens?: number | null;
  remaining_context_tokens?: number | null;
  server_cap_applied?: boolean | null;
  context_cap_applied?: boolean | null;
  uncapped_response_requested?: boolean | null;
  uncapped_response_lease_applied?: boolean | null;
  decode_lease_tokens?: number | null;
  // ---- activity-tab readouts (ActivityTab.swift) ----
  together_tok_s?: number | null;
  display_decode_tok_s?: number | null;
  readable_prefill_tok_s?: number | null;
  prefill_throttled?: boolean | null;
  request_cache_verdict?: "hit" | "miss" | "unknown" | null;
  ssd_cache_hit?: boolean | null;
  ssd_restore_s?: number | null;
  live_frontier_policy?: string | null;
  live_frontier_result_turn?: boolean | null;
  live_frontier_hit?: boolean | null;
  live_frontier_miss_reason?: string | null;
  live_frontier_restore_mode?: string | null;
  request_session_keep_live_ref?: boolean | null;
  request_session_keep_live_ref_reason?: string | null;
  opencode_tool_history_live_frontier_restore?: boolean | null;
  transcript_raw_message_chars?: number | null;
  transcript_canonical_message_chars?: number | null;
  transcript_canonicalized?: boolean | null;
  transcript_compacted_tool_result_chars?: number | null;
  transcript_compacted_active_tool_result_chars?: number | null;
  transcript_compacted_active_read_chars?: number | null;
  transcript_compacted_active_tool_result_read_hints?: number | null;
  transcript_inspection_read_budget_candidate_messages?: number | null;
  transcript_inspection_read_budget_max_lines_per_file?: number | null;
  request_client_hint?: string | null;
  request_hidden_tool_names?: string[] | null;
  request_filtered_tool_count?: number | null;
  request_filtered_tool_names?: string[] | null;
  request_tools_hidden_by_bridge?: boolean | null;
  request_tool_names?: string[] | null;
  request_tool_count?: number | null;
  request_reasoning_mode?: string | null;
  request_enable_thinking?: boolean | null;
  request_enable_thinking_override?: boolean | null;
  request_reasoning_parser?: string | null;
  strip_assistant_reasoning_history?: boolean | null;
  preserve_thinking_effective?: boolean | null;
  reasoning_s?: number | null;
  first_visible_s?: number | null;
  first_visible_kind?: string | null;
};

export type RollingTPSPoint = {
  t: number;
  tok_s: number;
  session_id: string | null;
};

export type RollingMetricsSnapshot = {
  window_s: number;
  count: number;
  min: number | null;
  max: number | null;
  mean: number | null;
  p50: number | null;
  p95: number | null;
  history: RollingTPSPoint[];
  live_history: RollingTPSPoint[];
  max_per_session: Record<string, number>;
  sticky_all_time_max: number;
  sticky_all_time_max_when_s: number;
  sticky_all_time_max_session_id: string | null;
  all_time_min: number | null;
};

export type LifetimeSnapshot = {
  started_at_s: number;
  uptime_s: number;
  prompt_tokens_total: number;
  completion_tokens_total: number;
  cached_tokens_total: number;
  tokens_total: number;
  requests_total: number;
  cancelled_total: number;
  joules_per_token?: number | null;
};

export type PrefillState = {
  phase: "started" | "chunk" | "completed" | "cancelled";
  tokens_done?: number;
  tokens_total: number;
  cached_tokens?: number;
  new_prefill_tokens?: number;
  elapsed_s?: number;
  prefill_tok_s?: number | null;
  chunk_size?: number;
  cache_hit?: boolean;
  started_s?: number;
};

export type InFlightSnapshot = {
  request_id: string;
  started_s: number;
  age_s: number;
  session_id: string | null;
  model: string | null;
  prompt_preview: string;
  prompt_tokens: number | null;
  generated_tokens?: number | null;
  prompt_digest?: string | null;
  last_progress: Record<string, unknown>;
  prefill_state: PrefillState | null;
  cancelled: boolean;
};

export type SessionBankPrefix = {
  session_id: string;
  prefix_len: number;
  hits: number;
  nbytes: number;
  created_at_s: number;
  last_access_s: number;
  policy_fingerprint?: string | null;
  has_live_ref?: boolean;
};

export type EvictionEntry = {
  session_id?: string;
  reason: string;
  when_s: number;
};

// `SessionBankColdTier.stats()`, nested in the bank as `cold_tier` (and served
// alone at /admin/cache/ssd). Only the fields the dashboard reads.
export type ColdTierStats = {
  enabled: boolean;
  max_bytes?: number;
  effective_max_bytes?: number;
  entries?: number;
  bytes?: number;
  physical_bytes?: number;
  logical_bytes?: number;
  dedupe_ratio?: number;
  sessions?: number;
  entries_without_session?: number;
  oldest_created_at_s?: number | null;
  newest_created_at_s?: number | null;
  never_restored_entries?: number;
  writer_queue_depth?: number;
  writer_backlog_bytes?: number;
  restore_hits?: number;
  restore_misses?: number;
  restore_failures?: number;
  entries_evicted?: number;
};

export type SessionBank = {
  max_entries: number;
  max_bytes?: number | null;
  effective_max_bytes?: number | null;
  idle_ttl_s?: number | null;
  entries?: number;
  total_nbytes: number;
  last_miss_reason: string | null;
  prefixes: SessionBankPrefix[];
  eviction_log: EvictionEntry[];
  cold_tier?: ColdTierStats;
};

export type SessionRow = {
  session_id: string;
  prefix_len: number;
  bytes: number;
  in_flight?: boolean;
  last_finish_reason?: string | null;
  last_cache_miss_reason?: string | null;
  boundaries?: number[];
  last_access_s: number;
  age_s?: number;
};

export type SessionsPayload = {
  sessions: SessionRow[];
  count: number;
  session_bank?: SessionBank;
};

export type MemSnapshot = {
  ok: boolean;
  active_memory_bytes?: number | null;
  cache_memory_bytes?: number | null;
  peak_memory_bytes?: number | null;
  model_weights_bytes?: number | null;
  session_bank_bytes?: number | null;
  generation_working_bytes?: number | null;
  phys_footprint_bytes?: number | null;
  host_overhang_bytes?: number | null;
  error?: string;
};

export type ThermalFan = {
  rpm: number;
  target_rpm?: number | null;
  actual_rpm?: number | null;
  max_capacity_rpm?: number | null;
  mode?: string | null;
  // The tool's own entry (ThermalForge): carries min_rpm the fan ring reads.
  raw?: { min_rpm?: number | null; max_rpm?: number | null } | null;
};

export type ThermalSnapshot = {
  ok: boolean;
  min_rpm: number | null;
  max_rpm: number | null;
  capacity_max_rpm?: number | null;
  fans: ThermalFan[];
};

export type MutableSettings = {
  depth: number;
  temperature: number;
  top_p: number;
  top_k: number;
  presence_penalty: number;
  max_response_tokens: number | null;
  stream_interval: number;
  enable_thinking: boolean;
  reasoning_parser: string;
};

export type MachineInfo = {
  chip: string | null;
  machine_model: string | null;
  unified_memory_bytes: number | null;
};

export type ProfileInfo = {
  name: string;
  [key: string]: unknown;
};

export type HealthPayload = {
  ok: boolean;
  model: string;
  model_path: string;
  generation_mode: string;
  load_mtp: boolean;
  mtp_enabled: boolean;
  depth: number;
  profile: ProfileInfo;
  context_window: number;
  max_response_tokens: number | null;
  warmup: Record<string, unknown>;
  foreground_active: number;
  active_requests: number;
  last_request_started_at: number;
  requests_completed: number;
  last_request_at: number;
  reasoning_parser: string;
  load_time_s?: number;
  machine_model: string | null;
  unified_memory_bytes: number | null;
  [key: string]: unknown;
};

export type RetrievalStatus = {
  enabled: boolean;
  resident_bytes?: number;
  models?: unknown[];
};

export type MemoryPlanStatus = {
  available?: boolean;
  usable_bytes?: number | null;
  ngram_table_streamed_bytes?: number | null;
};

export type MemoryGuardEventRow = {
  ts?: number | null;
  action?: string | null;
  bank_entries_evicted?: number | null;
};

export type DashboardSnapshot = {
  ts: number;
  model_id: string;
  profile: ProfileInfo;
  retrieval?: RetrievalStatus | null;
  context_window: number;
  active_requests: number;
  in_flight: InFlightSnapshot[];
  latest: MetricsLatest | null;
  recent: MetricsLatest[];
  rows_unchanged?: boolean;
  rolling: RollingMetricsSnapshot;
  lifetime: LifetimeSnapshot;
  sessions: SessionsPayload;
  session_bank: SessionBank;
  mem: MemSnapshot;
  thermal: ThermalSnapshot | null;
  thermal_when_s: number;
  allocator_fraction?: number;
  memory_pressure_level?: number;
  memory_plan?: MemoryPlanStatus | null;
  memory_guard_events?: MemoryGuardEventRow[] | null;
  settings: MutableSettings;
  machine: MachineInfo;
  uptime_s: number;
};

export type ProgressEvent = {
  kind: "progress";
  when_s: number;
  request_id: string;
  progress: {
    completion_tokens: number;
    decode_started_s?: number;
    decode_tok_s?: number | null;
    session_id?: string | null;
    request_id?: string;
  };
};

export type CompletedEvent = {
  kind: "completed";
  when_s: number;
  envelope: MetricsLatest;
};

export type NewMaxTPSEvent = {
  kind: "new_max_tps";
  when_s: number;
  tok_s: number;
  session_id: string | null;
};

export type ThermalEvent = {
  kind: "thermal";
  when_s: number;
  thermal: ThermalSnapshot;
};

export type PrefillEvent = {
  kind: "prefill";
  when_s: number;
  request_id: string;
  session_id: string | null;
  phase: "started" | "chunk" | "completed" | "cancelled";
  tokens_done?: number;
  tokens_total: number;
  cached_tokens?: number;
  new_prefill_tokens?: number;
  elapsed_s?: number;
  prefill_tok_s?: number | null;
  chunk_size?: number;
  cache_hit?: boolean;
  started_s?: number;
};

export type SnapshotEvent = {
  kind: "snapshot";
  // Backend sends the whole snapshot under this kind
} & DashboardSnapshot;

export type BusEvent =
  | ProgressEvent
  | CompletedEvent
  | NewMaxTPSEvent
  | ThermalEvent
  | PrefillEvent
  | SnapshotEvent;

export type ConnectionState =
  | "idle"
  | "connecting"
  | "open"
  | "reconnecting"
  | "failed"
  | "unauthorized";

export type PrefillRow = {
  t: number;
  session_id: string | null;
  prompt_tokens: number;
  cached_tokens: number;
  new_prefill_tokens: number;
  prompt_eval_time_s: number;
  prefill_tok_s: number | null;
  ttft_s: number | null;
  session_cache_hit: boolean;
  cache_miss_reason: string | null;
  context_len: number;
  model_id: string;
};

export type PrefillHistoryPayload = {
  capacity: number;
  history: PrefillRow[];
};
