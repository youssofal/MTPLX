"""Durable, metrics-only companion to the rotating flight log."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import zlib
from contextlib import closing
from pathlib import Path

# Never serialize a raw event or receipt. In particular, new client metadata,
# token IDs, message previews, session identifiers and paths stay out by default.
_NUMBERS = frozenset("""
    ts stream prompt_tokens request_priority tokens_done tokens_total cached_tokens elapsed_s
    gen tps tps_avg rc cc ctx vc vt dt vft vlt vht vdt vut at ct rt st bt cct cv evc
    mem_active mem_cache mem_peak counter_gen lookup_rounds lookup_accepted_tokens engine_sample_ts
    cancelled samples response_tail_wait_s postcommit_wait_s scheduler_queue_s lock_wait_s
    active_count prefill_count decode_count phys_footprint_bytes mlx_active_bytes mlx_cache_bytes
    mlx_peak_bytes sys_available_bytes sys_free_bytes sys_compressor_bytes sys_swap_used_bytes
    sys_wired_bytes bank_bytes bank_lease_bytes bank_entries bank_lease_entries v3_active
    v3_prefill v3_decode v3_waiting v3_postcommit v3_reserved_bytes
    gpu_freq_mhz gpu_active_residency_pct gpu_power_w cpu_power_w package_w gpu_cltm_clamped_pct
    gpu_total_j cpu_total_j package_total_j own_cpu_total_j own_cpu_w
    gpu_temp_avg_c soc_hotspot_temp_c fan_rpm telemetry_age_s powermode battery_pct
    logged_at_s completed_at_s request_received_monotonic_s request_elapsed_s decode_elapsed_s
    request_cancelled request_vision_images active_priority prefill_preemptions prefill_preemption_wait_s
    request_session_context_first
    completion_tokens new_prefill_tokens ssd_cached_tokens ssd_suffix_tokens ssd_cache_hit ssd_restore_s
    session_cache_hit stable_prefix_len prompt_cached_share_pct cumulative_prompt_cached_share_pct
    prefix_reuse_pct cumulative_prefix_reuse_pct prefix_matched_tokens prefix_restored_tokens
    prefix_recomputed_tokens v3_prefix_matched_tokens v3_prefix_restored_tokens
    paged_kv_capacity_tokens paged_kv_num_blocks paged_kv_quant paged_turboquant history_bits operand_bits
    paged_active_array_calls paged_kv_quant_attention_calls paged_kv_quant_dequant_calls
    paged_kv_quant_dequant_tokens paged_kv_quant_kernel_calls paged_gqa_sdpa_calls
    attention_dense_fallback_calls prefill_dense_fallback_calls decode_dense_fallback_calls
    partitioned_paged_calls prefill_partitioned_paged_calls decode_partitioned_paged_calls
    context_len remaining_context_tokens request_max_tokens effective_max_tokens server_max_response_tokens
    server_cap_applied context_cap_applied uncapped_response_requested uncapped_response_lease_applied
    prefill_tok_s prefill_compute_tok_s prefill_wall_tok_s prompt_tps ttft_s request_tok_s server_tok_s
    decode_tok_s display_decode_tok_s sliding_decode_tok_s_first_32 sliding_decode_tok_s_first_64
    sliding_decode_tok_s_first_128 sliding_decode_tok_s_first_256 sliding_decode_tok_s_last_32
    sliding_decode_tok_s_last_64 sliding_decode_tok_s_last_128 sliding_decode_tok_s_last_256
    producer_gap_ms_p95 producer_gap_ms_max producer_gaps_over_200ms commit_gap_ms_p95 commit_gap_ms_p99
    first_visible_s first_answer_s reasoning_tokens reasoning_s reasoning_reentries answer_tokens
    answer_s reasoning_chars content_chars request_enable_thinking tool_call_count
    mtp_depth requested_mtp_depth request_effective_mtp_depth verify_calls accepted_drafts rejected_drafts
    drafted_tokens correction_tokens bonus_tokens block_draft_width context_copy_probes context_copy_active
    context_copy_rounds context_copy_drafted_tokens context_copy_accepted_tokens context_copy_accepted_blocks
    context_copy_native_rounds context_copy_own_tokens context_copy_rewritten_rounds context_copy_saved_ms
    sampled_draft_chain_rounds sampled_draft_chain_cuts v3_decode_rounds v3_prefill_chunks
    native_engine_active native_engine_api engine_active engine_api_version abi_version lossless
    prefill_native_steps prefill_total_steps prefill_native_pct draft_native_rounds draft_total_rounds
    draft_native_pct verify_native_rounds verify_total_rounds verify_native_pct native_round_pct
    session_native_round_pct_weighted total_rounds native_rounds rounds native mlx native_share
    decline_count top_decline_reason_count compile_count rerecord_count pipelines_created_while_serving
    smode_pipelines_built custom_metal_dispatches mlx_recorded_dispatches python_crossings
    native_program_launches native_command_buffers energy_joules joules_per_token
    gpu_joules_per_token cpu_joules_per_token gpu_energy_joules cpu_energy_joules
    active_memory_bytes cache_memory_bytes peak_memory_bytes admitted_bytes actual_peak_bytes
    request_temperature request_top_k request_top_p effective_temperature effective_top_k effective_top_p
    effective_min_p effective_presence_penalty effective_frequency_penalty effective_repetition_penalty
    draft_sampler_resolved_temperature draft_sampler_policy_temperature draft_sampler_policy_top_k
    draft_sampler_policy_top_p sampler_policy_temperature sampler_policy_top_k sampler_policy_top_p
    sampler_policy_request_temperature sampler_policy_request_top_k sampler_policy_request_top_p
    pre_first_token_setup_s discarded_attempt_wall_s attempts server_attempts target_distribution_share
    lazy_bonus_verify_calls target_distribution_materialized_rows target_distribution_materialized_windows
    repetition_stop_triggered clear_cache_events calls compiled_calls fallback_calls eager_calls
    native_calls launches_total custom_launches_total mlx_recorded_launches_total command_buffers_total
    launches_per_run command_buffers_per_run encode_ms_per_run gpu_ms_per_run cpu_ms_per_run
    native_wall_ms_per_run record_s seal_s verify_s sum_s
    prompt_eval_time_s cache_restore_time_s verify_time_s verify_forward_time_s verify_eval_time_s
    verify_logits_eval_time_s verify_hidden_eval_time_s verify_joint_eval_time_s
    verify_target_distribution_time_s lazy_bonus_commit_time_s verify_eval_unattributed_time_s
    target_forward_time_s draft_time_s accept_time_s repair_time_s snapshot_time_s commit_time_s
    capture_commit_time_s rollback_time_s bonus_time_s fused_round_time_s constraint_mask_time_s
    mtp_history_append_settle_time_s mtp_history_final_settle_time_s clear_cache_time_s
    trunk_cache_materialize_time_s dirty_detach_time_s live_output_detach_time_s state_rebase_time_s
    state_root_eval_time_s capture_commit_detach_time_s trace_accounting_time_s prompt_state_total_time_s
    prompt_state_unattributed_time_s first_primary_sample_time_s lock_wait_time_s paged_active_array_time_s
    paged_kv_quant_dequant_time_s growth_handoff_materialize_time_s demote_time_s
    requested_matched actual_restore_point entry_prefix_len boundary_restore encode_completed lazy_kv
    prefix_len stored suffix_tokens nbytes held_nbytes history_suffix_tokens mtp_snapshot_elapsed_s put_elapsed_s
""".split())
_LABELS = frozenset("""
    model served_model_id compute_mode generation_mode gen_mode scheduler_mode scheduler_lane
    engine_path kv_layout route thermal thermal_pressure thermal_pressure_max thermal_pressure_prefill_max
    power_source precision precision_effective dtype chip_tier engine engine_version native_engine_version
    mtplx_version prefill_coverage_basis top_decline_reason energy_source energy_scope energy_basis cache_source cache_miss_reason
    session_restore_mode finish_reason finish_stop_origin cancellation_reason reason first_visible_kind
    resolved_reasoning_effort effective_reasoning_effort request_reasoning_effort reasoning_effort
    draft_sampler_policy draft_sampler_policy_source sampler_policy executed_speculation_mode
    speculation_decline_reason speculation_configured speculation_executed speculation_active
    mode attention_quant_active kv_quant_active ngram_table_active origin endpoint
    phase backend codec operator storage_restore_mode skip_reason paged_kv_quant_mode
    mtp_history_policy sampled_draft_chain_status native_engine_reason repetition_stop_reason
""".split())
_ARRAYS = {"acc", "drf", "accepted_by_depth", "drafted_by_depth", "mean_accept_probability_by_depth"}
_SECTIONS = {
    "runtime_receipt", "smode_runtime", "native_rounds", "compiled_verify", "native_engine",
    "draft_program", "ttft_spans", "mlx_cache_cleanup",
    "session_restore_served", "session_prefill_store", "session_postcommit_snapshot",
    "session_prompt_prefix_bank_commit", "postcommit_wait",
}
_COUNTERS = frozenset("""
    decline_counters mlx_reasons fallback_reasons fallback v3_lookup_chain round_phases_ms
    native_site_dispatches verify_width_counts prefill_routes prefill_system_memory first_round
    exclusive_s after_first_token details timing_ms check_timing_ms dispatch_ms context_copy_timing_s
    repair_time_by_reject_depth_s forkev
    dynamic_paged_kv gpu_keepalive timing put_timing
""".split())
_LABEL = re.compile(r"(?!sk-|hf_|ghp_|github_pat_|xox[baprs]-)[a-zA-Z0-9_][a-zA-Z0-9_.:+-]{0,127}")


def _label(value) -> bool:
    return isinstance(value, str) and bool(_LABEL.fullmatch(value))


def _number(value) -> bool:
    return isinstance(value, int) or isinstance(value, float) and math.isfinite(value)


def _counters(values: dict) -> dict:
    """Numeric leaves only, under engine-generated counter and timer names."""
    out = {}
    for key, value in values.items():
        if _label(key) and key not in {"session_id", "api_key", "args", "argv", "secret"}:
            if _number(value):
                out[key] = value
            elif isinstance(value, dict):
                out[key] = _counters(value)
    return out


def _metrics(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if k in _NUMBERS and (v is None or _number(v)):
            out[k] = v
        elif k in _LABELS and _label(v):
            out[k] = v
        elif k in _ARRAYS and isinstance(v, (list, tuple)) and all(map(_number, v)):
            out[k] = v
        elif k in _SECTIONS and isinstance(v, dict):
            out[k] = _metrics(v)
        elif k in _COUNTERS and isinstance(v, dict):
            out[k] = _counters(v)
        elif k == "producer_tokens_by_second" and isinstance(v, dict):
            out[k] = {str(s): n for s, n in v.items() if str(s).isdigit() and _number(n)}
        elif k == "round_timing_ms" and isinstance(v, list):
            out[k] = [_counters(t) for t in v if isinstance(t, dict)]
        elif k == "prefill_forwards" and isinstance(v, dict):
            out[k] = {a: x for a, x in v.items() if a in ("rows", "wall_s", "ngram_wait_s")
                      and isinstance(x, list) and all(map(_number, x))}
        elif k in ("served_backends", "retry_paths") and isinstance(v, list):
            out[k] = [name for name in v if _label(name)]
        elif k == "phase_operators" and isinstance(v, list):
            out[k] = [_metrics(op) for op in v if isinstance(op, dict)]
        elif k in {"profile_digest", "runtime_wheel_sha256"} and isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v):
            out[k] = v
    return out


def _active_requests(event: dict) -> list[dict]:
    active = []
    for member in event.get("active") or ():
        if not isinstance(member, dict) or not _label(member.get("rid")):
            continue
        entry = {"rid": member["rid"]}
        for key in ("phase", "route"):
            if _label(member.get(key)):
                entry[key] = member[key]
        for key in ("ctx", "gen", "prompt"):
            if _number(member.get(key)):
                entry[key] = member[key]
        active.append(entry)
    return active


def _pack(row: dict) -> bytes:
    return zlib.compress(json.dumps(row, separators=(",", ":")).encode(), level=1)


# A process samples memory once per timestamp. Link it to N active requests
# without storing N copies of the hardware data or the N-member active list.
_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
CREATE TABLE IF NOT EXISTS events (
    rid TEXT, ts REAL, kind TEXT, data BLOB, PRIMARY KEY (rid, ts, kind)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS memory (ts REAL PRIMARY KEY, data BLOB) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS active (rid TEXT, ts REAL, PRIMARY KEY (rid, ts)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS requests (rid TEXT PRIMARY KEY, logged REAL, model TEXT, data BLOB);
CREATE INDEX IF NOT EXISTS recent ON requests (logged DESC, rid, model);
"""


class FlightHistory:
    """One connection, created and used only by the flight writer."""

    def __init__(self, path: str):
        self.path = Path(f"{path}.sqlite3").expanduser() if path else None
        self._db: sqlite3.Connection | None = None

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    def append(self, events: list[dict]) -> None:
        if not events or self.path is None:
            return
        if self._db is None:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not self.path.exists():
                self.path.touch(mode=0o600)
            self._db = sqlite3.connect(self.path)
            try:
                self._db.executescript(_SCHEMA)
            except sqlite3.Error:
                self.close()
                raise
        with self._db as db:
            for event in events:
                kind, ts, rid = event.get("ev"), event.get("ts"), event.get("rid")
                if not _number(ts):
                    continue
                if kind == "mem":
                    active = _active_requests(event)
                    if active:
                        data = _pack(dict(ev=kind, active=active, **_metrics(event)))
                        db.execute("INSERT INTO memory VALUES (?, ?) ON CONFLICT DO NOTHING", (ts, data))
                        db.executemany("INSERT INTO active VALUES (?, ?) ON CONFLICT DO NOTHING",
                                       ((a["rid"], ts) for a in active))
                    continue
                if kind not in ("begin", "prefill", "s", "end") or not _label(rid):
                    continue
                row = _metrics(event)
                db.execute("INSERT INTO events VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
                           (rid, ts, kind, _pack(dict(ev=kind, rid=rid, **row))))
                if kind == "end":
                    receipt = event.get("_receipt")
                    if isinstance(receipt, dict) and not receipt.get("warmup"):
                        metrics = _metrics(receipt)
                        metrics["request_id"] = rid
                        if metrics.get("logged_at_s") is None:
                            metrics["logged_at_s"] = ts
                        db.execute("INSERT INTO requests VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
                                   (rid, metrics["logged_at_s"], metrics.get("served_model_id"), _pack(metrics)))


def _read(path: str, query: str, params: tuple) -> list[dict]:
    db = Path(f"{path}.sqlite3").expanduser()
    if not path or not db.is_file():
        return []
    with closing(sqlite3.connect(db.absolute().as_uri() + "?mode=ro", uri=True)) as conn:
        return [json.loads(zlib.decompress(row[-1])) for row in conn.execute(query, params)]


def load_history(path: str, *, request: str | None = None, limit: int = 20,
                 model: str | None = None) -> list[dict]:
    """Most recent user receipts first. Match literal request and model substrings."""
    query = "SELECT data FROM requests WHERE 1"
    params = []
    if request == "latest":
        limit = min(limit, 1)
    elif request and re.fullmatch(r"(?:chatcmpl-|cmpl-|resp_)[0-9a-f]{32}", request):
        query += " AND rid=?"
        params.append(request)
    elif request:
        query += " AND instr(rid, ?)"
        params.append(request)
    if model:
        query += " AND instr(lower(model), lower(?))"
        params.append(model)
    return _read(path, query + " ORDER BY logged DESC LIMIT ?", (*params, max(0, limit)))


def load_events(path: str, rid: str) -> list[dict]:
    return _read(path, """
        SELECT ts, data FROM events WHERE rid=?
        UNION ALL
        SELECT a.ts, m.data FROM active a JOIN memory m USING (ts) WHERE a.rid=?
        ORDER BY ts
    """, (rid, rid))
