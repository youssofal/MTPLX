import Foundation

/// The Qwen 4 generation as the app tells it apart, one place for every
/// surface that names a family before (or without) a running daemon.
///
/// Three families, mirroring the engine (mtplx/backends/descriptors.py):
///   - `qwen4`      released dense Qwen 4 trunks
///   - `qwen4_moe`  released Qwen 4 mixture-of-experts trunks (Qwen4-35B-A3B)
///   - `qwen4_exp`  the Qwen 3.8 Flash-Next preview
///
/// All three share the official sampler (1.0 / 0.95 / 20). The released pair
/// has its own reasoning codec and effort ladder (xhigh / high / low / off,
/// default high); Flash-Next keeps the Qwen think-tag codec and its own
/// ladder (xhigh / medium / low, default xhigh).
public enum Qwen4Family {
    public static let dense = "qwen4"
    public static let moe = "qwen4_moe"
    public static let flashNext = "qwen4_exp"

    /// Every Qwen 4 generation family.
    public static let all: Set<String> = [dense, moe, flashNext]

    /// The released pair (engine QWEN4_REASONING_CODEC).
    public static func isReleased(_ family: String?) -> Bool {
        guard let family = family?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return false }
        return family == dense || family == moe
    }

    /// Any of the three.
    public static func isQwen4Generation(_ family: String?) -> Bool {
        guard let family = family?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return false }
        return all.contains(family)
    }

    // MARK: Sampler (engine QWEN4_EXP_SAMPLER_DEFAULTS, all three families)

    public static let temperature = 1.0
    public static let topP = 0.95
    public static let topK = 20

    // MARK: Reasoning (released pair)

    /// Engine QWEN4_REASONING_CODEC.effort_levels, in the engine's order.
    /// "off" is the ladder's bottom rung: the app's effort dial shows the
    /// three thinking levels and reaches "off" through the Reasoning switch.
    public static let releasedEffortLevels = ["xhigh", "high", "low", "off"]
    /// Chat and coding agents alike (default_effort / default_agent_effort).
    public static let releasedDefaultEffort = "high"

    // MARK: Reasoning (Flash-Next)

    /// Engine QWEN4_EXP_REASONING_CODEC.effort_levels.
    public static let flashNextEffortLevels = ["xhigh", "medium", "low"]
    public static let flashNextDefaultEffort = "xhigh"
    /// Coding-agent lanes (default_agent_effort).
    public static let flashNextAgentEffort = "medium"

    // MARK: Draft depth (qwen4_moe)

    /// Engine QWEN4_MOE_DRAFT_SEMANTICS.default: on the 35B-A3B each extra
    /// verify row wakes more routed experts, and depth 2 outruns depth 3.
    public static let moeDefaultDepth = 2

    // MARK: Naming

    /// The Qwen 4 family a name, id, repo, `model_type` or architecture
    /// string states, or nil when it names no Qwen 4 model.
    ///
    /// Engine twins: descriptors._QWEN4_EXP_ONLY_MARKER (Flash-Next first, its
    /// names also carry "Qwen3.8"), _QWEN4_MOE_MARKER and
    /// _QWEN4_RELEASED_MARKER. "Qwen4-35B" is the mixture-of-experts trunk
    /// whether or not the name says "moe": the engine learns that from the
    /// checkpoint, the app has to know it from the name.
    public static func family(forHint raw: String) -> String? {
        let text = raw
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "_", with: "-")
        guard !text.isEmpty else { return nil }
        if matches(text, "flash[.-]?next|qwen[.-]?4[.-]?exp") {
            return flashNext
        }
        guard matches(text, "qwen[.-]?4") else { return nil }
        if matches(text, "qwen[.-]?4[.-]?moe|qwen[.-]?4[.-]?35b") {
            return moe
        }
        return dense
    }

    private static func matches(_ text: String, _ pattern: String) -> Bool {
        text.range(of: pattern, options: .regularExpression) != nil
    }
}
