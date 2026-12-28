// Port of the Mac app's `CacheExplanation.missReason` (CacheExplanation.swift):
// a plain sentence for a cache or frontier miss code; null for no code. The
// app translates every sentence through `tr`, so the web runs them through the
// same locale tables via `t`.

const bankSentences: Record<string, string> = {
  new_session: "New conversation: nothing saved for it yet",
  prefix_divergence_at_token: "The conversation history changed, so the saved state no longer matched",
  model_mismatch: "The model changed since this conversation was saved",
  template_mismatch: "The chat template changed since this conversation was saved",
  policy_mismatch: "Generation settings changed since this conversation was saved",
  schema_version_mismatch: "Saved state was written by a different MTPLX cache version",
  profile_digest_mismatch: "Compute mode or runtime settings changed since this conversation was saved",
  evicted: "Saved state was removed from memory",
  background_bypass: "Background requests do not use the cache",
  session_busy: "The conversation was busy with another request",
  snapshot_desync: "The saved state was out of step with the conversation and was not used",
  no_snapshot_coverage: "No saved state covers this point of the conversation",
  no_gdn_boundaries: "No saved state covers this point of the conversation",
  oversized_snapshot_skipped: "The conversation was too large to keep in memory",
  block_prefix_disabled: "Restoring part of a conversation is turned off",
  ssd_cache_off: "The SSD cache is off",
  ssd_cache_write_only: "The SSD cache is only saving, not restoring",
  ssd_empty_lookup: "Nothing is saved in the SSD cache yet",
  ssd_prefix_miss: "No saved state for this conversation in memory or on the SSD",
  ssd_prefix_not_better_than_ram: "The copy in memory was as good as the one on the SSD",
  ssd_prefix_shadowed_by_resident_duplicate: "The copy in memory was as good as the one on the SSD",
  ssd_prefix_boundary_below_floor: "The copy in memory was as good as the one on the SSD",
  ssd_format_mismatch: "The SSD copy was saved by a different MTPLX version or model setup",
  ssd_mtp_epoch_mismatch: "The SSD copy was saved by a different MTPLX version or model setup",
  legacy_ssd_cache_archived: "The SSD copy was saved by a different MTPLX version or model setup",
  ssd_payload_missing: "The SSD copy was incomplete",
  ssd_missing_mtp_generation_state: "The SSD copy was incomplete",
  ssd_missing_mtp_history: "The SSD copy was incomplete",
  vision_request_cache_bypass: "This image request could not use the cache",
  opencode_tool_history_cache_bypass: "This tool history could not use the cache",
  request_cache_bypass: "The cache was skipped for this request",
  mtp_batch_cold_prefill: "Batched requests could not reuse the saved state",
};

function frontierSentence(code: string, bank: (k: string) => string | null): string | null {
  switch (code) {
    case "miss_no_tool_result":
      return "This turn did not carry a tool result";
    case "miss_no_assistant_tool_frontier":
      return "No earlier tool call to resume from";
    case "miss_unknown_tool_id":
      return "A tool result did not match any earlier tool call";
    case "miss_live_frontier_not_armed":
      return "The previous turn did not keep its live state for a tool result";
    case "miss_wrong_session_or_no_prior_frontier":
      return "No earlier turn of this conversation to resume from";
    case "miss_template_changed":
      return bank("template_mismatch");
    case "miss_policy_changed":
      return bank("policy_mismatch");
    case "miss_model_changed":
      return bank("model_mismatch");
    case "miss_cache_evicted":
      return bank("evicted");
    case "miss_snapshot_desync":
      return bank("snapshot_desync");
    case "miss_live_frontier_consumed_or_missing":
      return bank("no_snapshot_coverage");
    case "miss_prompt_prefix_changed":
      return bank("prefix_divergence_at_token");
    default:
      return null;
  }
}

export function missReason(
  code: string | null | undefined,
  t: (text: string) => string,
): string | null {
  const raw = code?.trim();
  if (!raw) return null;
  const lower = raw.toLowerCase();
  const bank = (k: string) => bankSentences[k] ?? null;
  const sentence = frontierSentence(lower, bank) ?? bank(lower);
  if (sentence) return t(sentence);
  // The frontier prefixes the bank's own code when it has no reason of its
  // own ("miss_" + code).
  if (lower.startsWith("miss_")) {
    const stripped = bank(lower.slice(5));
    if (stripped) return t(stripped);
  }
  if (lower.startsWith("below_block_min_match")) return t("Too little of the conversation matched to restore");
  if (lower.startsWith("ssd_restore_error")) return t("Reading the saved state from the SSD failed");
  if (lower.startsWith("ar_batch_")) return t("Batched requests could not reuse the saved state");
  // Unknown codes get a general sentence, never the code.
  return t("The cache could not be used for this request");
}