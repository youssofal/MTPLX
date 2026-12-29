import Foundation

public struct AppCapabilities: Codable, Equatable, Sendable {
    public struct SnapshotInterval: Codable, Equatable, Sendable {
        public var defaultMs: Int
        public var minMs: Int
        public var maxMs: Int
        public var nativeDefaultMs: Int
        public var performanceLockMs: Int

        enum CodingKeys: String, CodingKey {
            case defaultMs = "default_ms"
            case minMs = "min_ms"
            case maxMs = "max_ms"
            case nativeDefaultMs = "native_default_ms"
            case performanceLockMs = "performance_lock_ms"
        }
    }

    public var ok: Bool
    public var name: String
    public var apiVersion: Int
    public var endpoints: [String: String]
    public var mutableSettings: [String]
    public var restartRequiredSettings: [String]
    public var snapshotInterval: SnapshotInterval
    public var features: [String: Bool]
    public var scheduler: DynamicObject?

    enum CodingKeys: String, CodingKey {
        case ok
        case name
        case apiVersion = "api_version"
        case endpoints
        case mutableSettings = "mutable_settings"
        case restartRequiredSettings = "restart_required_settings"
        case snapshotInterval = "snapshot_interval"
        case features
        case scheduler
    }
}

/// Describes how the loaded backend exposes its speculative-decode depth
/// control, so the UI can render the right range/label/unit per model
/// (Qwen = "Draft depth" 1-3, Gemma = "Draft block" 2-8) instead of a
/// hardcoded D1-D3. Mirrors `DraftSemantics.to_dict()` on the server.
public struct DraftControl: Codable, Equatable, Sendable {
    public var supported: Bool?
    public var requestField: String?
    public var displayLabel: String?
    public var defaultValue: Int?
    public var minimum: Int?
    public var maximum: Int?
    public var unit: String?
    public var valueLabels: [String]?

    public init(
        supported: Bool? = nil,
        requestField: String? = nil,
        displayLabel: String? = nil,
        defaultValue: Int? = nil,
        minimum: Int? = nil,
        maximum: Int? = nil,
        unit: String? = nil,
        valueLabels: [String]? = nil
    ) {
        self.supported = supported
        self.requestField = requestField
        self.displayLabel = displayLabel
        self.defaultValue = defaultValue
        self.minimum = minimum
        self.maximum = maximum
        self.unit = unit
        self.valueLabels = valueLabels
    }

    enum CodingKeys: String, CodingKey {
        case supported
        case requestField = "request_field"
        case displayLabel = "display_label"
        case defaultValue = "default"
        case minimum
        case maximum
        case unit
        case valueLabels = "value_labels"
    }
}

public struct SamplingDefaults: Codable, Equatable, Sendable {
    public var temperature: Double?
    public var topP: Double?
    public var topK: Int?
    public var familyDefaultReason: String?

    public init(
        temperature: Double? = nil,
        topP: Double? = nil,
        topK: Int? = nil,
        familyDefaultReason: String? = nil
    ) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.familyDefaultReason = familyDefaultReason
    }

    enum CodingKeys: String, CodingKey {
        case temperature
        case topP = "top_p"
        case topK = "top_k"
        case familyDefaultReason = "family_default_reason"
    }
}

public struct ReasoningPolicy: Codable, Equatable, Sendable {
    public var supported: Bool
    public var parser: String?
    public var displayName: String?
    public var modes: [String]
    public var defaultMode: String?
    public var historyPolicy: String?
    public var effortLevels: [String]?
    public var defaultEffort: String?

    public init(
        supported: Bool,
        parser: String? = nil,
        displayName: String? = nil,
        modes: [String] = ["auto", "on", "off"],
        defaultMode: String? = nil,
        historyPolicy: String? = nil,
        effortLevels: [String] = [],
        defaultEffort: String? = nil
    ) {
        self.supported = supported
        self.parser = parser
        self.displayName = displayName
        self.modes = modes
        self.defaultMode = defaultMode
        self.historyPolicy = historyPolicy
        self.effortLevels = effortLevels
        self.defaultEffort = defaultEffort
    }

    enum CodingKeys: String, CodingKey {
        case supported
        case parser
        case displayName = "display_name"
        case modes
        case defaultMode = "default"
        case historyPolicy = "history_policy"
        case effortLevels = "effort_levels"
        case defaultEffort = "default_effort"
    }
}

public struct TunePolicy: Codable, Equatable, Sendable {
    public var supported: Bool
    public var supportedFamilies: [String]
    public var controlField: String?
    public var candidates: [String]
    public var unsupportedReason: String?

    enum CodingKeys: String, CodingKey {
        case supported
        case supportedFamilies = "supported_families"
        case controlField = "control_field"
        case candidates
        case unsupportedReason = "unsupported_reason"
    }
}

public struct KVQuantPolicy: Codable, Equatable, Sendable {
    public var supported: Bool
    public var modes: [String]
    public var restartRequired: Bool?
    public var proofLevel: String?
    public var disabledReason: String?

    public init(
        supported: Bool,
        modes: [String],
        restartRequired: Bool? = nil,
        proofLevel: String? = nil,
        disabledReason: String? = nil
    ) {
        self.supported = supported
        self.modes = modes
        self.restartRequired = restartRequired
        self.proofLevel = proofLevel
        self.disabledReason = disabledReason
    }

    enum CodingKeys: String, CodingKey {
        case supported
        case modes
        case restartRequired = "restart_required"
        case proofLevel = "proof_level"
        case disabledReason = "disabled_reason"
    }
}

public struct ContextWindowPolicy: Codable, Equatable, Sendable {
    public var supported: Bool
    public var minimum: Int?
    public var maximum: Int?
    public var defaultValue: Int?
    public var step: Int?
    public var source: String?
    public var unit: String?

    public init(
        supported: Bool = true,
        minimum: Int? = nil,
        maximum: Int? = nil,
        defaultValue: Int? = nil,
        step: Int? = nil,
        source: String? = nil,
        unit: String? = nil
    ) {
        self.supported = supported
        self.minimum = minimum
        self.maximum = maximum
        self.defaultValue = defaultValue
        self.step = step
        self.source = source
        self.unit = unit
    }

    enum CodingKeys: String, CodingKey {
        case supported
        case minimum
        case maximum
        case defaultValue = "default"
        case step
        case source
        case unit
    }
}

public struct ModelControls: Codable, Equatable, Sendable {
    public var schemaVersion: Int?
    public var modelRef: String?
    public var modelFamily: String?
    public var backendID: String?
    public var architectureID: String?
    public var supportLevel: String?
    public var displayName: String?
    public var draftControl: DraftControl?
    public var sampling: SamplingDefaults?
    public var reasoning: ReasoningPolicy?
    public var tune: TunePolicy?
    public var kvQuant: KVQuantPolicy?
    public var contextWindow: ContextWindowPolicy?

    public init(
        schemaVersion: Int? = nil,
        modelRef: String? = nil,
        modelFamily: String? = nil,
        backendID: String? = nil,
        architectureID: String? = nil,
        supportLevel: String? = nil,
        displayName: String? = nil,
        draftControl: DraftControl? = nil,
        sampling: SamplingDefaults? = nil,
        reasoning: ReasoningPolicy? = nil,
        tune: TunePolicy? = nil,
        kvQuant: KVQuantPolicy? = nil,
        contextWindow: ContextWindowPolicy? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.modelRef = modelRef
        self.modelFamily = modelFamily
        self.backendID = backendID
        self.architectureID = architectureID
        self.supportLevel = supportLevel
        self.displayName = displayName
        self.draftControl = draftControl
        self.sampling = sampling
        self.reasoning = reasoning
        self.tune = tune
        self.kvQuant = kvQuant
        self.contextWindow = contextWindow
    }

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case modelRef = "model_ref"
        case modelFamily = "model_family"
        case backendID = "backend_id"
        case architectureID = "architecture_id"
        case supportLevel = "support_level"
        case displayName = "display_name"
        case draftControl = "draft_control"
        case sampling
        case reasoning
        case tune
        case kvQuant = "kv_quant"
        case contextWindow = "context_window"
    }
}

public struct MutableSettings: Codable, Equatable, Sendable {
    public var generationMode: String?
    public var depth: Int?
    /// Maximum speculative depth/block the loaded backend supports
    /// (server `depth_max`). Drives the depth slider's upper bound so it
    /// adapts to the model instead of a hardcoded 3.
    public var depthMax: Int?
    /// Full per-model draft-control descriptor (label/unit/min/max).
    public var draftControl: DraftControl?
    public var modelControls: ModelControls?
    public var modelFamily: String?
    public var architectureID: String?
    public var supportLevel: String?
    public var reasoningPolicy: ReasoningPolicy?
    public var kvQuantPolicy: KVQuantPolicy?
    public var tunePolicy: TunePolicy?
    public var contextWindowPolicy: ContextWindowPolicy?
    public var samplingDefaults: SamplingDefaults?
    public var temperature: Double?
    public var topP: Double?
    public var topK: Int?
    /// OpenAI-style presence penalty (0 = exact no-op). Live-mutable via
    /// `/v1/mtplx/settings`; the daemon maps it onto its
    /// `--default-presence-penalty` server default.
    public var presencePenalty: Double?
    public var maxResponseTokens: Int?
    public var streamInterval: Int?
    public var enableThinking: Bool?
    public var reasoningParser: String?
    public var reasoning: String?
    public var reasoningEffort: String?
    public var managedClientControls: String?
    /// The prefill chunk the user pinned, or nil when the engine chooses.
    /// A push of 0 returns a running daemon to its own choice.
    public var prefillChunkTokens: Int?
    /// Read-only: the chunk an unpinned request plans with (the family's
    /// memory-gated width where it has one). The server drops it on echo.
    public var prefillChunkTokensDefault: Int?
    /// `none` or a policy name (`expected_value`). Live-mutable like
    /// `depth`; the daemon builds its depth policy per request.
    public var adaptivePolicy: String?
    /// False for a family that owns its own draft policy; the app hides
    /// the Adaptive depth toggle then.
    public var adaptiveDepthSupported: Bool?
    /// Read-only, sent while the block drafter owns drafting: the
    /// block width M in use, and the widths it may pick from.
    public var blockDraftWidth: Int?
    public var blockDraftCandidates: [Int]?

    public init(
        generationMode: String? = nil,
        depth: Int? = nil,
        depthMax: Int? = nil,
        draftControl: DraftControl? = nil,
        modelControls: ModelControls? = nil,
        modelFamily: String? = nil,
        architectureID: String? = nil,
        supportLevel: String? = nil,
        reasoningPolicy: ReasoningPolicy? = nil,
        kvQuantPolicy: KVQuantPolicy? = nil,
        tunePolicy: TunePolicy? = nil,
        contextWindowPolicy: ContextWindowPolicy? = nil,
        samplingDefaults: SamplingDefaults? = nil,
        temperature: Double? = nil,
        topP: Double? = nil,
        topK: Int? = nil,
        presencePenalty: Double? = nil,
        maxResponseTokens: Int? = nil,
        streamInterval: Int? = nil,
        enableThinking: Bool? = nil,
        reasoningParser: String? = nil,
        reasoning: String? = nil,
        reasoningEffort: String? = nil,
        managedClientControls: String? = nil,
        prefillChunkTokens: Int? = nil,
        prefillChunkTokensDefault: Int? = nil,
        adaptivePolicy: String? = nil,
        adaptiveDepthSupported: Bool? = nil,
        blockDraftWidth: Int? = nil,
        blockDraftCandidates: [Int]? = nil
    ) {
        self.generationMode = generationMode
        self.depth = depth
        self.depthMax = depthMax
        self.draftControl = draftControl
        self.modelControls = modelControls
        self.modelFamily = modelFamily
        self.architectureID = architectureID
        self.supportLevel = supportLevel
        self.reasoningPolicy = reasoningPolicy
        self.kvQuantPolicy = kvQuantPolicy
        self.tunePolicy = tunePolicy
        self.contextWindowPolicy = contextWindowPolicy
        self.samplingDefaults = samplingDefaults
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.presencePenalty = presencePenalty
        self.maxResponseTokens = maxResponseTokens
        self.streamInterval = streamInterval
        self.enableThinking = enableThinking
        self.reasoningParser = reasoningParser
        self.reasoning = reasoning
        self.reasoningEffort = reasoningEffort
        self.managedClientControls = managedClientControls
        self.prefillChunkTokens = prefillChunkTokens
        self.prefillChunkTokensDefault = prefillChunkTokensDefault
        self.adaptivePolicy = adaptivePolicy
        self.adaptiveDepthSupported = adaptiveDepthSupported
        self.blockDraftWidth = blockDraftWidth
        self.blockDraftCandidates = blockDraftCandidates
    }

    enum CodingKeys: String, CodingKey {
        case generationMode = "generation_mode"
        case depth
        case depthMax = "depth_max"
        case draftControl = "draft_control"
        case modelControls = "model_controls"
        case modelFamily = "model_family"
        case architectureID = "architecture_id"
        case supportLevel = "support_level"
        case reasoningPolicy = "reasoning_policy"
        case kvQuantPolicy = "kv_quant_policy"
        case tunePolicy = "tune_policy"
        case contextWindowPolicy = "context_window_policy"
        case samplingDefaults = "sampling_defaults"
        case temperature
        case topP = "top_p"
        case topK = "top_k"
        case presencePenalty = "presence_penalty"
        case maxResponseTokens = "max_response_tokens"
        case streamInterval = "stream_interval"
        case enableThinking = "enable_thinking"
        case reasoningParser = "reasoning_parser"
        case reasoning
        case reasoningEffort = "reasoning_effort"
        case managedClientControls = "managed_client_controls"
        case prefillChunkTokens = "prefill_chunk_tokens"
        case prefillChunkTokensDefault = "prefill_chunk_tokens_default"
        case adaptivePolicy = "adaptive_policy"
        case adaptiveDepthSupported = "adaptive_depth_supported"
        case blockDraftWidth = "block_draft_width"
        case blockDraftCandidates = "block_draft_candidates"
    }
}

public struct PrefillState: Codable, Equatable, Sendable {
    public var phase: String
    public var tokensDone: Int?
    public var tokensTotal: Int
    public var cachedTokens: Int?
    public var newPrefillTokens: Int?
    public var elapsedS: Double?
    public var promptEvalTimeS: Double?
    public var prefillTokS: Double?
    public var prefillComputeTokS: Double?
    public var prefillWallTokS: Double?
    public var cumulativePrefillTokS: Double?
    public var livePrefillTokS: Double?
    public var chunkSize: Int?
    public var chunkElapsedS: Double?
    public var chunkPrefillTokS: Double?
    public var cacheHit: Bool?
    public var cacheSource: String?
    public var ssdCacheHit: Bool?
    public var ssdCachedTokens: Int?
    public var ssdRestoreS: Double?
    public var ssdSuffixTokens: Int?
    public var startedS: Double?
    /// Why this prompt is read again and how long it should take (the
    /// server's `reread`, published before the replay); nil from older
    /// daemons and before the restore finished.
    public var reread: PrefillReread?

    public init(
        phase: String,
        tokensDone: Int? = nil,
        tokensTotal: Int = 0,
        cachedTokens: Int? = nil,
        newPrefillTokens: Int? = nil,
        elapsedS: Double? = nil,
        promptEvalTimeS: Double? = nil,
        prefillTokS: Double? = nil,
        prefillComputeTokS: Double? = nil,
        prefillWallTokS: Double? = nil,
        cumulativePrefillTokS: Double? = nil,
        livePrefillTokS: Double? = nil,
        chunkSize: Int? = nil,
        chunkElapsedS: Double? = nil,
        chunkPrefillTokS: Double? = nil,
        cacheHit: Bool? = nil,
        cacheSource: String? = nil,
        ssdCacheHit: Bool? = nil,
        ssdCachedTokens: Int? = nil,
        ssdRestoreS: Double? = nil,
        ssdSuffixTokens: Int? = nil,
        startedS: Double? = nil,
        reread: PrefillReread? = nil
    ) {
        self.phase = phase
        self.tokensDone = tokensDone
        self.tokensTotal = tokensTotal
        self.cachedTokens = cachedTokens
        self.newPrefillTokens = newPrefillTokens
        self.elapsedS = elapsedS
        self.promptEvalTimeS = promptEvalTimeS
        self.prefillTokS = prefillTokS
        self.prefillComputeTokS = prefillComputeTokS
        self.prefillWallTokS = prefillWallTokS
        self.cumulativePrefillTokS = cumulativePrefillTokS
        self.livePrefillTokS = livePrefillTokS
        self.chunkSize = chunkSize
        self.chunkElapsedS = chunkElapsedS
        self.chunkPrefillTokS = chunkPrefillTokS
        self.cacheHit = cacheHit
        self.cacheSource = cacheSource
        self.ssdCacheHit = ssdCacheHit
        self.ssdCachedTokens = ssdCachedTokens
        self.ssdRestoreS = ssdRestoreS
        self.ssdSuffixTokens = ssdSuffixTokens
        self.startedS = startedS
        self.reread = reread
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        // Older daemons or partial prefill frames can omit `phase` or
        // `tokens_total` (#753). Default gracefully so a snapshot frame never
        // fails decoding and forces an SSE reconnect loop.
        self.phase = try container.decodeIfPresent(String.self, forKey: .phase) ?? "running"
        self.tokensDone = try container.decodeIfPresent(Int.self, forKey: .tokensDone)
        self.tokensTotal = try container.decodeIfPresent(Int.self, forKey: .tokensTotal) ?? 0
        self.cachedTokens = try container.decodeIfPresent(Int.self, forKey: .cachedTokens)
        self.newPrefillTokens = try container.decodeIfPresent(Int.self, forKey: .newPrefillTokens)
        self.elapsedS = try container.decodeIfPresent(Double.self, forKey: .elapsedS)
        self.promptEvalTimeS = try container.decodeIfPresent(Double.self, forKey: .promptEvalTimeS)
        self.prefillTokS = try container.decodeIfPresent(Double.self, forKey: .prefillTokS)
        self.prefillComputeTokS = try container.decodeIfPresent(Double.self, forKey: .prefillComputeTokS)
        self.prefillWallTokS = try container.decodeIfPresent(Double.self, forKey: .prefillWallTokS)
        self.cumulativePrefillTokS = try container.decodeIfPresent(Double.self, forKey: .cumulativePrefillTokS)
        self.livePrefillTokS = try container.decodeIfPresent(Double.self, forKey: .livePrefillTokS)
        self.chunkSize = try container.decodeIfPresent(Int.self, forKey: .chunkSize)
        self.chunkElapsedS = try container.decodeIfPresent(Double.self, forKey: .chunkElapsedS)
        self.chunkPrefillTokS = try container.decodeIfPresent(Double.self, forKey: .chunkPrefillTokS)
        self.cacheHit = try container.decodeIfPresent(Bool.self, forKey: .cacheHit)
        self.cacheSource = try container.decodeIfPresent(String.self, forKey: .cacheSource)
        self.ssdCacheHit = try container.decodeIfPresent(Bool.self, forKey: .ssdCacheHit)
        self.ssdCachedTokens = try container.decodeIfPresent(Int.self, forKey: .ssdCachedTokens)
        self.ssdRestoreS = try container.decodeIfPresent(Double.self, forKey: .ssdRestoreS)
        self.ssdSuffixTokens = try container.decodeIfPresent(Int.self, forKey: .ssdSuffixTokens)
        self.startedS = try container.decodeIfPresent(Double.self, forKey: .startedS)
        self.reread = try container.decodeIfPresent(PrefillReread.self, forKey: .reread)
    }

    enum CodingKeys: String, CodingKey {
        case phase
        case tokensDone = "tokens_done"
        case tokensTotal = "tokens_total"
        case cachedTokens = "cached_tokens"
        case newPrefillTokens = "new_prefill_tokens"
        case elapsedS = "elapsed_s"
        case promptEvalTimeS = "prompt_eval_time_s"
        case prefillTokS = "prefill_tok_s"
        case prefillComputeTokS = "prefill_compute_tok_s"
        case prefillWallTokS = "prefill_wall_tok_s"
        case cumulativePrefillTokS = "cumulative_prefill_tok_s"
        case livePrefillTokS = "live_prefill_tok_s"
        case chunkSize = "chunk_size"
        case chunkElapsedS = "chunk_elapsed_s"
        case chunkPrefillTokS = "chunk_prefill_tok_s"
        case cacheHit = "cache_hit"
        case cacheSource = "cache_source"
        case ssdCacheHit = "ssd_cache_hit"
        case ssdCachedTokens = "ssd_cached_tokens"
        case ssdRestoreS = "ssd_restore_s"
        case ssdSuffixTokens = "ssd_suffix_tokens"
        case startedS = "started_s"
        case reread
    }
}

public struct InFlightRequest: Codable, Equatable, Sendable, Identifiable {
    public var id: String { requestId }
    public var requestId: String
    public var startedS: Double
    public var ageS: Double
    public var sessionId: String?
    public var model: String?
    public var promptPreview: String
    public var promptTokens: Int?
    public var lastProgress: DynamicObject
    public var prefillState: PrefillState?
    public var cancelled: Bool
    public var executedSpeculationMode: String? = nil
    /// Writes now, by the engine's word: false while it reads its prompt or waits for another's.
    public var writing: Bool? = nil

    public var generatedTokens: Int? {
        lastProgress.values["completion_tokens"]?.intValue ?? lastProgress.values["generated_tokens"]?.intValue
    }

    /// The attention context grows during generation, even though the input
    /// prompt stays fixed. Read this request's counters, never another turn's.
    public var contextTokens: Int? {
        guard let promptTokens else { return nil }
        return max(0, promptTokens) + max(0, generatedTokens ?? 0)
    }

    enum CodingKeys: String, CodingKey {
        case requestId = "request_id"
        case startedS = "started_s"
        case ageS = "age_s"
        case sessionId = "session_id"
        case model
        case promptPreview = "prompt_preview"
        case promptTokens = "prompt_tokens"
        case lastProgress = "last_progress"
        case prefillState = "prefill_state"
        case cancelled
        case executedSpeculationMode = "executed_speculation_mode"
        case writing
    }
}

/// Lifecycle-aware headline decode reading for the gauge. Models the
/// three states the user actually cares about, with explicit semantics
/// instead of relying on whether `latest.decode_tok_s` happens to be
/// non-nil at any given instant:
///
/// - `.absent` - no decode reading observed this daemon run (idle
///   between launch and the first request).
/// - `.live(value)` - there is an in-flight request and decode tokens
///   are actively streaming.
/// - `.held(value, completedAt:)` - the most recent request has
///   completed; the gauge holds at the request's final average until
///   another request starts or the daemon stops.
public enum HeadlineDecodeReading: Equatable, Sendable {
    case absent
    case live(Double)
    case held(value: Double, completedAt: Date)

    public var value: Double? {
        switch self {
        case .absent: return nil
        case .live(let v): return v
        case .held(let v, _): return v
        }
    }

    public var isLive: Bool {
        if case .live = self { return true }
        return false
    }

    public var isHeld: Bool {
        if case .held = self { return true }
        return false
    }
}

/// Spring-friendly mirrors of the noisiest live metrics. Populated by
/// `MTPLXBackendStore` via a short EMA over each progress frame so the
/// UI can read a stable value without flickering between two integers
/// per second.
public struct SmoothedMetrics: Equatable, Sendable {
    public var verifyCalls: Double?
    public var cachedTokens: Double?
    /// `accepted / drafted` per depth, smoothed to bar width.
    public var acceptanceRateByDepth: [Double]
    /// Server-reported mean acceptance probability per depth, smoothed.
    public var meanAcceptByDepth: [Double]

    public init(
        verifyCalls: Double? = nil,
        cachedTokens: Double? = nil,
        acceptanceRateByDepth: [Double] = [],
        meanAcceptByDepth: [Double] = []
    ) {
        self.verifyCalls = verifyCalls
        self.cachedTokens = cachedTokens
        self.acceptanceRateByDepth = acceptanceRateByDepth
        self.meanAcceptByDepth = meanAcceptByDepth
    }

    /// Average of `meanAcceptByDepth`, or `nil` when no data has been
    /// observed yet.
    public var meanAcceptance: Double? {
        guard !meanAcceptByDepth.isEmpty else {
            guard !acceptanceRateByDepth.isEmpty else { return nil }
            return acceptanceRateByDepth.reduce(0.0, +) / Double(acceptanceRateByDepth.count)
        }
        return meanAcceptByDepth.reduce(0.0, +) / Double(meanAcceptByDepth.count)
    }
}

public struct AcceptanceCounterRow: Equatable, Sendable {
    public var label: String
    public var accepted: Int
    public var drafted: Int

    public init(label: String, accepted: Int, drafted: Int) {
        self.label = label
        self.accepted = accepted
        self.drafted = drafted
    }

    public var rate: Double {
        drafted > 0 ? Double(accepted) / Double(drafted) : 0
    }
}

public enum RequestCacheVerdict: Equatable, Sendable {
    case hit
    case miss
    case unknown
}

public struct MetricsLatest: Codable, Equatable, Sendable {
    public var values: [String: JSONValue]

    public init(values: [String: JSONValue] = [:]) {
        self.values = values
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        self.values = try container.decode([String: JSONValue].self)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(values)
    }

    public var decodeTokS: Double? { values["decode_tok_s"]?.doubleValue }
    /// What all requests write together while this one is not alone; `decodeTokS` is its own share.
    public var togetherTokS: Double? { values["together_tok_s"]?.doubleValue }
    public var prefillTokS: Double? { values["prefill_tok_s"]?.doubleValue }
    public var ttftS: Double? { values["ttft_s"]?.doubleValue }
    public var sessionId: String? { values["session_id"]?.stringValue }
    public var cacheSource: String? { values["cache_source"]?.stringValue }
    public var ssdCacheHit: Bool? { values["ssd_cache_hit"]?.boolValue }
    public var ssdCachedTokens: Int? { values["ssd_cached_tokens"]?.intValue }
    public var ssdRestoreS: Double? { values["ssd_restore_s"]?.doubleValue }
    public var ssdSuffixTokens: Int? { values["ssd_suffix_tokens"]?.intValue }
    /// Kind of first visible output the stream sent after reasoning
    /// (`"tool_call"`, `"text"`, or nil from older servers).
    public var firstVisibleKind: String? {
        guard let raw = values["first_visible_kind"]?.stringValue else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }
    /// Why the engine ended this answer before it was done, in its own words. Nil for every answer that ended well.
    public var failure: String? {
        guard values["stream_error"]?.boolValue == true else { return nil }
        return values["error_detail"]?.stringValue ?? ""
    }
    /// Effective reasoning effort resolved by the engine for this request
    /// (e.g. `"xhigh"`, `"high"`, `"medium"`, `"low"`).
    public var resolvedReasoningEffort: String? {
        let keys = ["resolved_reasoning_effort", "effective_reasoning_effort", "reasoning_effort"]
        for key in keys {
            if let raw = values[key]?.stringValue {
                let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty { return trimmed }
            }
        }
        return nil
    }
    public var draftTimeS: Double? { values["draft_time_s"]?.doubleValue }
    public var verifyTimeS: Double? { values["verify_time_s"]?.doubleValue }
    public var verifyForwardTimeS: Double? { values["verify_forward_time_s"]?.doubleValue }
    public var requestCacheVerdict: RequestCacheVerdict {
        switch values["session_cache_hit"]?.boolValue {
        case true: return .hit
        case false: return .miss
        case nil: return .unknown
        }
    }

    public func acceptanceCounterRows() -> [AcceptanceCounterRow] {
        let acceptedByDepth = intArrayValue(for: "accepted_by_depth")
        if !acceptedByDepth.isEmpty {
            let draftedByDepth = intArrayValue(for: "drafted_by_depth")
            let verifyCallsFallback = values["verify_calls"]?.intValue ?? 0
            return acceptedByDepth.enumerated().compactMap { idx, acceptedCount in
                let drafted = draftedByDepth.indices.contains(idx)
                    ? draftedByDepth[idx]
                    : verifyCallsFallback
                guard drafted > 0 else { return nil }
                return AcceptanceCounterRow(
                    label: tr("D%lld", idx + 1),
                    accepted: acceptedCount,
                    drafted: drafted
                )
            }
        }

        guard let accepted = values["accepted_drafts"]?.intValue,
              let drafted = values["drafted_tokens"]?.intValue,
              drafted > 0
        else { return [] }

        return [
            AcceptanceCounterRow(
                label: tr("ALL"),
                accepted: accepted,
                drafted: drafted
            ),
        ]
    }

    private func intArrayValue(for key: String) -> [Int] {
        guard case let .array(items)? = values[key] else { return [] }
        return items.compactMap(\.intValue)
    }
}

public struct RollingTPSPoint: Codable, Equatable, Sendable {
    public var t: Double
    public var tokS: Double
    public var sessionId: String?

    enum CodingKeys: String, CodingKey {
        case t
        case tokS = "tok_s"
        case sessionId = "session_id"
    }
}

public struct RollingMetrics: Codable, Equatable, Sendable {
    public var windowS: Double
    public var count: Int
    public var min: Double?
    public var max: Double?
    public var mean: Double?
    public var p50: Double?
    public var p95: Double?
    public var history: [RollingTPSPoint]
    public var liveHistory: [RollingTPSPoint]
    public var stickyAllTimeMax: Double

    enum CodingKeys: String, CodingKey {
        case windowS = "window_s"
        case count
        case min
        case max
        case mean
        case p50
        case p95
        case history
        case liveHistory = "live_history"
        case stickyAllTimeMax = "sticky_all_time_max"
    }
}

public struct LifetimeSnapshot: Codable, Equatable, Sendable {
    public var startedAtS: Double
    public var uptimeS: Double
    public var promptTokensTotal: Int
    public var completionTokensTotal: Int
    public var cachedTokensTotal: Int
    public var tokensTotal: Int
    public var requestsTotal: Int
    public var cancelledTotal: Int
    /// Prompt reads of 2,048 or more new tokens since the server started,
    /// their tokens and their seconds (the token-weighted read speed), the
    /// fastest one, and how many ran on a throttled chip. Nil from older
    /// servers.
    public var prefillReadsTotal: Int?
    public var prefillReadTokensTotal: Int?
    public var prefillReadSecondsTotal: Double?
    public var prefillReadPeakTokS: Double?
    public var prefillThrottledReadsTotal: Int?
    /// Whole-chip energy of the answers since the server started, for each
    /// token they wrote. Nil before the first one, where energy is not
    /// measured, and from older servers.
    public var joulesPerToken: Double?

    enum CodingKeys: String, CodingKey {
        case startedAtS = "started_at_s"
        case uptimeS = "uptime_s"
        case promptTokensTotal = "prompt_tokens_total"
        case completionTokensTotal = "completion_tokens_total"
        case cachedTokensTotal = "cached_tokens_total"
        case tokensTotal = "tokens_total"
        case requestsTotal = "requests_total"
        case cancelledTotal = "cancelled_total"
        case prefillReadsTotal = "prefill_reads_total"
        case prefillReadTokensTotal = "prefill_read_tokens_total"
        case prefillReadSecondsTotal = "prefill_read_seconds_total"
        case prefillReadPeakTokS = "prefill_read_peak_tok_s"
        case prefillThrottledReadsTotal = "prefill_throttled_reads_total"
        case joulesPerToken = "joules_per_token"
    }
}

public struct SessionBankPrefix: Codable, Equatable, Identifiable, Sendable {
    public var sessionId: String
    public var tokenHash: String?
    public var prefixLen: Int
    public var hits: Int
    public var cumulativeHits: Int?
    public var nbytes: Int
    public var heldNbytes: Int?
    public var createdAtS: Double
    public var lastAccessS: Double
    public var policyFingerprint: String?
    public var hasLiveRef: Bool?

    public init(
        sessionId: String,
        tokenHash: String? = nil,
        prefixLen: Int,
        hits: Int,
        cumulativeHits: Int? = nil,
        nbytes: Int,
        heldNbytes: Int? = nil,
        createdAtS: Double,
        lastAccessS: Double,
        policyFingerprint: String? = nil,
        hasLiveRef: Bool? = nil
    ) {
        self.sessionId = sessionId
        self.tokenHash = tokenHash
        self.prefixLen = prefixLen
        self.hits = hits
        self.cumulativeHits = cumulativeHits
        self.nbytes = nbytes
        self.heldNbytes = heldNbytes
        self.createdAtS = createdAtS
        self.lastAccessS = lastAccessS
        self.policyFingerprint = policyFingerprint
        self.hasLiveRef = hasLiveRef
    }

    /// Bytes actually held in RAM for this prefix. Live-reference leases carry
    /// `nbytes == 0` while `held_nbytes` holds the true KV cache footprint.
    public var effectiveNbytes: Int {
        max(heldNbytes ?? 0, nbytes)
    }

    /// Cumulative hit count for this prefix, preferring explicit cumulative
    /// totals when present.
    public var effectiveHits: Int {
        max(cumulativeHits ?? 0, hits)
    }

    // One conversation can retain several distinct prefix snapshots.
    // Keep each tile stable as its hit count and access time change.
    public var id: String {
        if let tokenHash, !tokenHash.isEmpty {
            return "\(sessionId):\(tokenHash)"
        }
        return "\(sessionId):\(prefixLen):\(createdAtS):\(policyFingerprint ?? "")"
    }

    enum CodingKeys: String, CodingKey {
        case sessionId = "session_id"
        case tokenHash = "token_hash"
        case prefixLen = "prefix_len"
        case hits
        case cumulativeHits = "cumulative_hits"
        case nbytes
        case heldNbytes = "held_nbytes"
        case createdAtS = "created_at_s"
        case lastAccessS = "last_access_s"
        case policyFingerprint = "policy_fingerprint"
        case hasLiveRef = "has_live_ref"
    }
}

public struct SessionBankColdTier: Codable, Equatable, Sendable {
    public var enabled: Bool?
    public var restorable: Bool?
    public var mode: String?
    public var dir: String?
    public var manifestPath: String?
    public var formatVersion: Int?
    public var entries: Int?
    public var bytes: Int?
    public var logicalBytes: Int?
    public var physicalBytes: Int?
    public var livePhysicalBytes: Int?
    public var managedFileBytes: Int?
    public var managedDiskBytes: Int?
    public var databaseFileBytes: Int?
    public var databaseDiskBytes: Int?
    public var untrackedFileBytes: Int?
    public var untrackedDiskBytes: Int?
    public var managedFileCount: Int?
    public var managedDirCount: Int?
    public var diskUsageScanS: Double?
    public var diskUsageLastScanS: Double?
    public var diskUsageScanPending: Bool?
    public var diskUsageStale: Bool?
    public var dedupedBytes: Int?
    public var dedupeRatio: Double?
    public var maxBytes: Int?
    public var minPrefixTokens: Int?
    public var blockSize: Int?
    public var writerQueueDepth: Int?
    public var writesEnqueued: Int?
    public var writesCompleted: Int?
    public var writeFailures: Int?
    public var writtenBytesSinceStart: Int?
    public var dedupedBlobHits: Int?
    public var entriesEvicted: Int?
    public var restoreHits: Int?
    public var restoreMisses: Int?
    public var restoreFailures: Int?
    public var corruptEntries: Int?
    public var lastMissReason: String?
    public var lastArchivePath: String?

    enum CodingKeys: String, CodingKey {
        case enabled
        case restorable
        case mode
        case dir
        case manifestPath = "manifest_path"
        case formatVersion = "format_version"
        case entries
        case bytes
        case logicalBytes = "logical_bytes"
        case physicalBytes = "physical_bytes"
        case livePhysicalBytes = "live_physical_bytes"
        case managedFileBytes = "managed_file_bytes"
        case managedDiskBytes = "managed_disk_bytes"
        case databaseFileBytes = "database_file_bytes"
        case databaseDiskBytes = "database_disk_bytes"
        case untrackedFileBytes = "untracked_file_bytes"
        case untrackedDiskBytes = "untracked_disk_bytes"
        case managedFileCount = "managed_file_count"
        case managedDirCount = "managed_dir_count"
        case diskUsageScanS = "disk_usage_scan_s"
        case diskUsageLastScanS = "disk_usage_last_scan_s"
        case diskUsageScanPending = "disk_usage_scan_pending"
        case diskUsageStale = "disk_usage_stale"
        case dedupedBytes = "deduped_bytes"
        case dedupeRatio = "dedupe_ratio"
        case maxBytes = "max_bytes"
        case minPrefixTokens = "min_prefix_tokens"
        case blockSize = "block_size"
        case writerQueueDepth = "writer_queue_depth"
        case writesEnqueued = "writes_enqueued"
        case writesCompleted = "writes_completed"
        case writeFailures = "write_failures"
        case writtenBytesSinceStart = "written_bytes_since_start"
        case dedupedBlobHits = "deduped_blob_hits"
        case entriesEvicted = "entries_evicted"
        case restoreHits = "restore_hits"
        case restoreMisses = "restore_misses"
        case restoreFailures = "restore_failures"
        case corruptEntries = "corrupt_entries"
        case lastMissReason = "last_miss_reason"
        case lastArchivePath = "last_archive_path"
    }
}

public struct SessionBank: Codable, Equatable, Sendable {
    public var maxEntries: Int?
    public var maxBytes: Int?
    public var perSessionMaxBytes: Int?
    public var entries: Int?
    public var totalNbytes: Int?
    public var heldNbytes: Int?
    public var leaseNbytes: Int?
    public var hits: Int?
    public var ramHits: Int?
    public var ssdHits: Int?
    public var cumulativeHits: Int?
    public var lastMissReason: String?
    public var lastRestoreSource: String?
    public var lastSsdRestoreS: Double?
    public var lastPrefixDiagnostic: DynamicObject?
    public var coldTier: SessionBankColdTier?
    public var prefixes: [SessionBankPrefix]?
    public var evictionLog: [DynamicObject]?

    enum CodingKeys: String, CodingKey {
        case maxEntries = "max_entries"
        case maxBytes = "max_bytes"
        case perSessionMaxBytes = "per_session_max_bytes"
        case entries
        case totalNbytes = "total_nbytes"
        case heldNbytes = "held_nbytes"
        case leaseNbytes = "lease_nbytes"
        case hits
        case ramHits = "ram_hits"
        case ssdHits = "ssd_hits"
        case cumulativeHits = "cumulative_hits"
        case lastMissReason = "last_miss_reason"
        case lastRestoreSource = "last_restore_source"
        case lastSsdRestoreS = "last_ssd_restore_s"
        case lastPrefixDiagnostic = "last_prefix_diagnostic"
        case coldTier = "cold_tier"
        case prefixes
        case evictionLog = "eviction_log"
    }

    public var restoreHitCount: Int {
        let coldHits = coldTier?.restoreHits ?? 0
        let prefixHits = prefixes?.reduce(0) { $0 + max(0, $1.effectiveHits) } ?? 0
        let tierSum = (ramHits ?? 0) + (ssdHits ?? 0)
        return max(coldHits, prefixHits, hits ?? 0, tierSum, cumulativeHits ?? 0)
    }

    /// Total bytes held in RAM across the bank, preserving `held_nbytes` and
    /// `lease_nbytes` so live-reference entries never misreport as 0 KB.
    public var effectiveTotalNbytes: Int? {
        let prefixSum = prefixes?.reduce(0) { $0 + max(0, $1.effectiveNbytes) } ?? 0
        let explicitMax = [totalNbytes, heldNbytes, leaseNbytes].compactMap { $0 }.max()
        if prefixSum > 0 {
            return max(explicitMax ?? 0, prefixSum)
        }
        return explicitMax
    }

    public var lastEffectiveCachedTokens: Int? {
        guard let values = lastPrefixDiagnostic?.values else { return nil }
        if let miss = values["miss_reason"]?.stringValue?.trimmingCharacters(in: .whitespacesAndNewlines),
           !miss.isEmpty {
            return nil
        }
        if let nearest = positiveInt(values["nearest_boundary_tokens"]) {
            return nearest
        }
        if let common = positiveInt(values["common_prefix_tokens"]) {
            return common
        }
        return positiveInt(values["stored_prefix_len"])
    }

    public var lastEffectiveCacheSource: String? {
        if let source = lastPrefixDiagnostic?.values["cache_source"]?.stringValue,
           let normalized = normalizedCacheSource(source) {
            return normalized
        }
        if let source = lastRestoreSource,
           let normalized = normalizedCacheSource(source) {
            return normalized
        }
        return nil
    }

    public var hasEffectiveCacheHit: Bool {
        lastEffectiveCachedTokens != nil || restoreHitCount > 0
    }

    private func positiveInt(_ value: JSONValue?) -> Int? {
        guard let intValue = value?.intValue, intValue > 0 else { return nil }
        return intValue
    }

    private func normalizedCacheSource(_ raw: String) -> String? {
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !normalized.isEmpty, normalized != "none", normalized != "cold" else { return nil }
        return normalized
    }
}

public struct SessionRow: Codable, Equatable, Sendable, Identifiable {
    public struct Boundary: Codable, Equatable, Sendable {
        public var nbytes: Int?
        public var heldNbytes: Int?

        enum CodingKeys: String, CodingKey {
            case nbytes
            case heldNbytes = "held_nbytes"
        }
    }

    public var id: String { sessionId }
    public var sessionId: String
    public var prefixLen: Int
    public var bytes: Int
    public var heldNbytes: Int?
    public var heldBytes: Int?
    public var nbytes: Int?
    public var hits: Int?
    public var cumulativeHits: Int?
    public var boundaries: [Boundary]?
    public var inFlight: Bool?
    public var lastAccessS: Double

    /// Non-zero memory held by this session, reading `held_nbytes` / `nbytes`
    /// and boundary sizes whenever `bytes` is 0 on a live-reference session.
    public var effectiveBytes: Int {
        let boundaryMax = boundaries?.reduce(0) { acc, boundary in
            max(acc, max(boundary.heldNbytes ?? 0, boundary.nbytes ?? 0))
        } ?? 0
        return max(bytes, heldNbytes ?? 0, heldBytes ?? 0, nbytes ?? 0, boundaryMax)
    }

    public var effectiveHits: Int? {
        [hits, cumulativeHits].compactMap { $0 }.max()
    }

    enum CodingKeys: String, CodingKey {
        case sessionId = "session_id"
        case prefixLen = "prefix_len"
        case bytes
        case heldNbytes = "held_nbytes"
        case heldBytes = "held_bytes"
        case nbytes
        case hits
        case cumulativeHits = "cumulative_hits"
        case boundaries
        case inFlight = "in_flight"
        case lastAccessS = "last_access_s"
    }
}

public struct SessionsPayload: Codable, Equatable, Sendable {
    public var sessions: [SessionRow]
    public var count: Int
    public var sessionBank: SessionBank?

    enum CodingKeys: String, CodingKey {
        case sessions
        case count
        case sessionBank = "session_bank"
    }
}

public struct MemSnapshot: Codable, Equatable, Sendable {
    public var ok: Bool
    public var activeMemoryBytes: Int?
    public var cacheMemoryBytes: Int?
    public var peakMemoryBytes: Int?
    /// Attribution buckets: `active` split into what users actually ask
    /// about. Weights come from shard file sizes, the bank figure is exact,
    /// working set is the derived remainder (live KV + activations).
    public var modelWeightsBytes: Int?
    public var sessionBankBytes: Int?
    public var generationWorkingBytes: Int?
    /// What macOS counts for the daemon process (the counter jetsam reads),
    /// and the part of it MLX's own account (active + pool) does not explain.
    public var physFootprintBytes: Int?
    public var hostOverhangBytes: Int?
    public var error: String?

    enum CodingKeys: String, CodingKey {
        case ok
        case activeMemoryBytes = "active_memory_bytes"
        case cacheMemoryBytes = "cache_memory_bytes"
        case peakMemoryBytes = "peak_memory_bytes"
        case modelWeightsBytes = "model_weights_bytes"
        case sessionBankBytes = "session_bank_bytes"
        case generationWorkingBytes = "generation_working_bytes"
        case physFootprintBytes = "phys_footprint_bytes"
        case hostOverhangBytes = "host_overhang_bytes"
        case error
    }
}

/// The daemon's machine memory plan (issue #305): what fits this Mac, what
/// the serving defaults resolved to, and whether the user overcommitted.
/// Absent on daemons built before the memory governor shipped.
public struct MemoryPlanStatus: Codable, Equatable, Sendable {
    public var available: Bool
    public var unavailableReason: String?
    public var totalRamBytes: Int?
    public var usableBytes: Int?
    public var modelWeightsBytes: Int?
    /// Flash-Next n-gram table bytes when it streams from SSD (file-backed,
    /// reclaimable - deliberately NOT in weights or Active). Nil/0 for
    /// every other model and when the table is RAM-resident.
    public var ngramTableStreamedBytes: Int?
    public var contextWindowFit: Int?
    public var contextWindowResolved: Int?
    public var contextMachineBound: Bool?
    public var contextOvercommitted: Bool?
    public var modelFits: Bool?
    public var bankIdleMaxBytes: Int?
    public var bankSteadyBytes: Int?
    public var headroomBytes: Int?
    public var notes: [String]?

    enum CodingKeys: String, CodingKey {
        case available
        case unavailableReason = "unavailable_reason"
        case totalRamBytes = "total_ram_bytes"
        case usableBytes = "usable_bytes"
        case modelWeightsBytes = "model_weights_bytes"
        case ngramTableStreamedBytes = "ngram_table_streamed_bytes"
        case contextWindowFit = "context_window_fit"
        case contextWindowResolved = "context_window_resolved"
        case contextMachineBound = "context_machine_bound"
        case contextOvercommitted = "context_overcommitted"
        case modelFits = "model_fits"
        case bankIdleMaxBytes = "bank_idle_max_bytes"
        case bankSteadyBytes = "bank_steady_bytes"
        case headroomBytes = "headroom_bytes"
        case notes
    }
}

public struct ThermalFan: Codable, Equatable, Sendable {
    public var rpm: Int?
    public var targetRpm: Int?
    public var actualRpm: Int?
    public var maxCapacityRpm: Int?
    public var mode: String?
    public var raw: DynamicObject?

    public init(
        rpm: Int? = nil,
        targetRpm: Int? = nil,
        actualRpm: Int? = nil,
        maxCapacityRpm: Int? = nil,
        mode: String? = nil,
        raw: DynamicObject? = nil
    ) {
        self.rpm = rpm
        self.targetRpm = targetRpm
        self.actualRpm = actualRpm
        self.maxCapacityRpm = maxCapacityRpm
        self.mode = mode
        self.raw = raw
    }

    /// Best reading for the fan's current speed.
    public var effectiveRpm: Int? {
        actualRpm ?? rpm
    }

    /// Hardware minimum RPM from the raw sensor payload when present.
    public var minCapacityRpm: Int? {
        raw?.values["min_rpm"]?.intValue
    }

    enum CodingKeys: String, CodingKey {
        case rpm
        case targetRpm = "target_rpm"
        case actualRpm = "actual_rpm"
        case maxCapacityRpm = "max_capacity_rpm"
        case mode
        case raw
    }
}

public struct ThermalSnapshot: Codable, Equatable, Sendable {
    public var ok: Bool
    public var minRpm: Int?
    public var maxRpm: Int?
    public var capacityMinRpm: Int?
    public var capacityMaxRpm: Int?
    public var fans: [ThermalFan]

    public init(
        ok: Bool,
        minRpm: Int? = nil,
        maxRpm: Int? = nil,
        capacityMinRpm: Int? = nil,
        capacityMaxRpm: Int? = nil,
        fans: [ThermalFan] = []
    ) {
        self.ok = ok
        self.minRpm = minRpm
        self.maxRpm = maxRpm
        self.capacityMinRpm = capacityMinRpm
        self.capacityMaxRpm = capacityMaxRpm
        self.fans = fans
    }

    /// Parses a server `fan_summary` payload (from `/v1/mtplx/thermal/status`
    /// or `/health`) into a typed `ThermalSnapshot`.
    public static func from(fanSummary values: [String: JSONValue]?) -> ThermalSnapshot? {
        guard let values, !values.isEmpty else { return nil }
        let ok = values["ok"]?.boolValue ?? false
        let minRpm = values["min_rpm"]?.intValue
        let maxRpm = values["max_rpm"]?.intValue
        let capacityMinRpm = values["capacity_min_rpm"]?.intValue
        let capacityMaxRpm = values["capacity_max_rpm"]?.intValue
        var parsedFans: [ThermalFan] = []
        if case let .array(items)? = values["fans"] {
            for item in items {
                guard case let .object(fanDict) = item else { continue }
                let rawObj: DynamicObject?
                if case let .object(rawDict)? = fanDict["raw"] {
                    rawObj = DynamicObject(values: rawDict)
                } else {
                    rawObj = nil
                }
                parsedFans.append(
                    ThermalFan(
                        rpm: fanDict["rpm"]?.intValue,
                        targetRpm: fanDict["target_rpm"]?.intValue,
                        actualRpm: fanDict["actual_rpm"]?.intValue,
                        maxCapacityRpm: fanDict["max_capacity_rpm"]?.intValue ?? rawObj?.values["max_rpm"]?.intValue,
                        mode: fanDict["mode"]?.stringValue,
                        raw: rawObj
                    )
                )
            }
        }
        return ThermalSnapshot(
            ok: ok,
            minRpm: minRpm,
            maxRpm: maxRpm,
            capacityMinRpm: capacityMinRpm,
            capacityMaxRpm: capacityMaxRpm,
            fans: parsedFans
        )
    }

    enum CodingKeys: String, CodingKey {
        case ok
        case minRpm = "min_rpm"
        case maxRpm = "max_rpm"
        case capacityMinRpm = "capacity_min_rpm"
        case capacityMaxRpm = "capacity_max_rpm"
        case fans
    }
}

public struct MachineInfo: Codable, Equatable, Sendable {
    public var chipName: String?
    public var machineModel: String?
    public var unifiedMemoryBytes: Int?

    enum CodingKeys: String, CodingKey {
        case chipName = "chip"
        case machineModel = "machine_model"
        case unifiedMemoryBytes = "unified_memory_bytes"
    }
}

public struct HealthPayload: Codable, Equatable, Sendable {
    public struct Startup: Codable, Equatable, Sendable {
        public var launchId: String?
        public var pid: Int?
        public var startedAt: Double?
        public var modelId: String?
        public var modelControls: ModelControls?
        public var warmup: DynamicObject?

        enum CodingKeys: String, CodingKey {
            case launchId = "launch_id"
            case pid
            case startedAt = "started_at"
            case modelId = "model_id"
            case modelControls = "model_controls"
            case warmup
        }
    }

    public struct Thermal: Codable, Equatable, Sendable {
        public var maxRequested: Bool?
        public var maxVerified: Bool?
        public var actualRampVerified: Bool?
        public var fanSummary: DynamicObject?
        public var smart: DynamicObject?
        public var verifiedAt: String?
        public var verified: DynamicObject?

        enum CodingKeys: String, CodingKey {
            case maxRequested = "max_requested"
            case maxVerified = "max_verified"
            case actualRampVerified = "actual_ramp_verified"
            case fanSummary = "fan_summary"
            case smart
            case verifiedAt = "verified_at"
            case verified
        }
    }

    public var ok: Bool
    public var model: String
    public var modelPath: String
    public var generationMode: String
    public var loadMtp: Bool
    public var mtpEnabled: Bool
    public var depth: Int
    public var profile: DynamicObject
    public var contextWindow: Int
    /// The conversation length this daemon executes (`/health`
    /// `execution_window`); nil from older daemons.
    public var executionWindow: ServedExecutionWindow?
    public var maxResponseTokens: Int?
    public var activeRequests: Int
    public var fanMode: String?
    public var fanBoostActive: Bool?
    public var smartFanActiveCount: Int?
    public var smartFanLastTransitionAt: Double?
    public var smartFanLastError: String?
    public var reasoningParser: String
    public var chipName: String?
    public var machineModel: String?
    public var unifiedMemoryBytes: Int?
    public var scheduler: DynamicObject?
    public var sessionBank: SessionBank?
    /// The SSD tier's stats, read leniently (the low-disk banner reads it).
    public var ssdSessionCache: SSDSessionCacheHealth?
    public var startup: Startup?
    public var thermal: Thermal?
    /// macOS thermal pressure as the engine samples it, read leniently (the
    /// Live tab's heat notice reads it).
    public var thermalPressure: ThermalPressureHealth?
    /// The experimental GPU clock and thermal governor's live state, read
    /// leniently (Settings › Cooling shows it). Nil from a daemon that does
    /// not report it.
    public var overdrive: OverdriveHealth?
    public var vision: VisionCapability?
    /// Whether the server can serve Claude's tool search for the model it
    /// has loaded (`/health` `anthropic_tool_search`), read leniently. Nil
    /// from a daemon that does not report it.
    public var anthropicToolSearch: AnthropicToolSearchHealth?
    /// The Metal memory limit the engine configured: the line its memory
    /// guard measures against (`/health` `metal_memory_caps`).
    public var metalMemoryCaps: MetalMemoryCaps?
    /// Set while part of the model is read from the SSD as it is needed
    /// (`/health` `expert_stream`).
    public var expertStream: LenientHealthValue<ExpertStream>?
    /// Native Metal engine live state (`/health` `native_engine_*` and `native_engine`).
    public var nativeEngine: NativeEngineHealthPayload?
    public var nativeEngineActive: Bool?
    public var nativeEngineVersion: String?
    public var nativeEngineAPI: Int?
    public var nativeAPI: Int?
    public var nativeEngineReason: String?
    public var activeV3Routes: [String]?
    /// C6 RuntimeReceipt (`/health` `runtime_receipt` + top-level summary fields).
    public var runtimeReceipt: RuntimeReceiptPayload?
    public var computeMode: String?
    public var profileDigest: String?
    public var nativeRoundPct: Double?
    public var topDeclineReason: String?
    public var pipelinesCreatedWhileServing: Int?
    public var energySource: String?
    public var energyJoules: Double?
    /// Stage coverage (`/health` `prefill_native_pct`, `draft_native_pct`,
    /// `verify_native_pct` and their counts), each read leniently. The same
    /// keys inside `runtime_receipt` win when both are sent.
    public var prefillNativeSteps: LenientHealthValue<Int>?
    public var prefillTotalSteps: LenientHealthValue<Int>?
    public var prefillNativePct: LenientHealthValue<Double>?
    public var draftNativeRounds: LenientHealthValue<Int>?
    public var draftTotalRounds: LenientHealthValue<Int>?
    public var draftNativePct: LenientHealthValue<Double>?
    public var verifyNativeRounds: LenientHealthValue<Int>?
    public var verifyTotalRounds: LenientHealthValue<Int>?
    public var verifyNativePct: LenientHealthValue<Double>?
    /// How often each fallback was taken, by reason (`decline_counters`).
    public var declineCounters: DeclineCounters?
    /// What the daemon actually runs under the selected mode (`smode_runtime`).
    public var smodeRuntime: SModeRuntimeHealth?
    /// Which drafter it should use and what it does about a missing one.
    public var drafter: DrafterHealth?

    /// The parts of a model that take turns in memory: how many of each
    /// layer's are there, and what they take.
    public struct ExpertStream: Codable, Equatable, Sendable {
        public var residentGb: Double
        public var slotsPerLayer: Int
        public var expertsPerLayer: Int

        enum CodingKeys: String, CodingKey {
            case residentGb = "resident_gb"
            case slotsPerLayer = "slots_per_layer"
            case expertsPerLayer = "experts_per_layer"
        }

        /// What of the model is on the SSD alone.
        public var bytesOnSSD: Int {
            guard slotsPerLayer > 0 else { return 0 }
            return Int(residentGb * Double(expertsPerLayer - slotsPerLayer) / Double(slotsPerLayer) * 1_073_741_824)
        }
    }

    /// Detailed `/health` `"native_engine"` report from `mtplx/engine/sites.py`.
    public struct NativeEngineHealthPayload: Codable, Equatable, Sendable {
        public var mode: String?
        public var active: Bool?
        public var available: Bool?
        public var api: Int?
        public var moduleVersion: String?
        public var reason: String?
        public var serves: [String]?
        public var activeRoutes: [String]?
        public var sites: [String: DynamicObject]?

        enum CodingKeys: String, CodingKey {
            case mode
            case active
            case available
            case api
            case moduleVersion = "module_version"
            case reason
            case serves
            case activeRoutes = "active_routes"
            case sites
        }
    }

    /// Authoritative C6 RuntimeReceipt payload mirrored from `mtplx/engine/contracts.py`.
    public struct RuntimeReceiptPayload: Codable, Equatable, Sendable {
        public struct PhaseOperatorPayload: Codable, Equatable, Sendable {
            public var phase: String?
            public var backend: String?
            public var codec: String?
            public var operatorId: String?
            public var exactnessClass: String?
            public var notes: String?

            public init(
                phase: String? = nil,
                backend: String? = nil,
                codec: String? = nil,
                operatorId: String? = nil,
                exactnessClass: String? = nil,
                notes: String? = nil
            ) {
                self.phase = phase
                self.backend = backend
                self.codec = codec
                self.operatorId = operatorId
                self.exactnessClass = exactnessClass
                self.notes = notes
            }

            enum CodingKeys: String, CodingKey {
                case phase
                case backend
                case codec
                case operatorId = "operator_id"
                case exactnessClass = "exactness_class"
                case notes
            }
        }

        public var abiVersion: Int?
        /// Nil when the daemon leaves it out. Optional so a receipt
        /// without it cannot make `/health` undecodable: the liveness
        /// watchdog reads the same payload and would count a live
        /// daemon as gone.
        public var engineActive: Bool?
        public var engineVersion: String?
        public var engineApiVersion: Int?
        public var computeMode: String?
        public var chipTier: String?
        public var profileDigest: String?
        public var phaseOperators: [PhaseOperatorPayload]?
        public var activeRoutes: [String]?
        public var nativeRoundPct: Double?
        public var totalRounds: Int?
        public var nativeRounds: Int?
        public var declineCount: Int?
        public var topDeclineReason: String?
        public var topDeclineReasonCount: Int?
        public var admittedBytes: Int?
        public var actualPeakBytes: Int?
        public var prefixMatchedTokens: Int?
        public var prefixRestoredTokens: Int?
        public var prefixRecomputedTokens: Int?
        public var compileCount: Int?
        public var rerecordCount: Int?
        public var pipelinesCreatedWhileServing: Int?
        public var energySource: String?
        public var energyJoules: Double?
        public var prefillNativeSteps: LenientHealthValue<Int>?
        public var prefillTotalSteps: LenientHealthValue<Int>?
        public var prefillNativePct: LenientHealthValue<Double>?
        public var draftNativeRounds: LenientHealthValue<Int>?
        public var draftTotalRounds: LenientHealthValue<Int>?
        public var draftNativePct: LenientHealthValue<Double>?
        public var verifyNativeRounds: LenientHealthValue<Int>?
        public var verifyTotalRounds: LenientHealthValue<Int>?
        public var verifyNativePct: LenientHealthValue<Double>?
        public var declineCounters: DeclineCounters?
        public var smodeRuntime: SModeRuntimeHealth?

        public init(
            abiVersion: Int? = 1,
            engineActive: Bool? = nil,
            engineVersion: String? = nil,
            engineApiVersion: Int? = nil,
            computeMode: String? = nil,
            chipTier: String? = nil,
            profileDigest: String? = nil,
            phaseOperators: [PhaseOperatorPayload]? = nil,
            activeRoutes: [String]? = nil,
            nativeRoundPct: Double? = nil,
            totalRounds: Int? = nil,
            nativeRounds: Int? = nil,
            declineCount: Int? = nil,
            topDeclineReason: String? = nil,
            topDeclineReasonCount: Int? = nil,
            admittedBytes: Int? = nil,
            actualPeakBytes: Int? = nil,
            prefixMatchedTokens: Int? = nil,
            prefixRestoredTokens: Int? = nil,
            prefixRecomputedTokens: Int? = nil,
            compileCount: Int? = nil,
            rerecordCount: Int? = nil,
            pipelinesCreatedWhileServing: Int? = nil,
            energySource: String? = nil,
            energyJoules: Double? = nil
        ) {
            self.abiVersion = abiVersion
            self.engineActive = engineActive
            self.engineVersion = engineVersion
            self.engineApiVersion = engineApiVersion
            self.computeMode = computeMode
            self.chipTier = chipTier
            self.profileDigest = profileDigest
            self.phaseOperators = phaseOperators
            self.activeRoutes = activeRoutes
            self.nativeRoundPct = nativeRoundPct
            self.totalRounds = totalRounds
            self.nativeRounds = nativeRounds
            self.declineCount = declineCount
            self.topDeclineReason = topDeclineReason
            self.topDeclineReasonCount = topDeclineReasonCount
            self.admittedBytes = admittedBytes
            self.actualPeakBytes = actualPeakBytes
            self.prefixMatchedTokens = prefixMatchedTokens
            self.prefixRestoredTokens = prefixRestoredTokens
            self.prefixRecomputedTokens = prefixRecomputedTokens
            self.compileCount = compileCount
            self.rerecordCount = rerecordCount
            self.pipelinesCreatedWhileServing = pipelinesCreatedWhileServing
            self.energySource = energySource
            self.energyJoules = energyJoules
        }

        enum CodingKeys: String, CodingKey {
            case abiVersion = "abi_version"
            case engineActive = "engine_active"
            case engineVersion = "engine_version"
            case engineApiVersion = "engine_api_version"
            case computeMode = "compute_mode"
            case chipTier = "chip_tier"
            case profileDigest = "profile_digest"
            case phaseOperators = "phase_operators"
            case activeRoutes = "active_routes"
            case nativeRoundPct = "native_round_pct"
            case totalRounds = "total_rounds"
            case nativeRounds = "native_rounds"
            case declineCount = "decline_count"
            case topDeclineReason = "top_decline_reason"
            case topDeclineReasonCount = "top_decline_reason_count"
            case admittedBytes = "admitted_bytes"
            case actualPeakBytes = "actual_peak_bytes"
            case prefixMatchedTokens = "prefix_matched_tokens"
            case prefixRestoredTokens = "prefix_restored_tokens"
            case prefixRecomputedTokens = "prefix_recomputed_tokens"
            case compileCount = "compile_count"
            case rerecordCount = "rerecord_count"
            case pipelinesCreatedWhileServing = "pipelines_created_while_serving"
            case energySource = "energy_source"
            case energyJoules = "energy_joules"
            case prefillNativeSteps = "prefill_native_steps"
            case prefillTotalSteps = "prefill_total_steps"
            case prefillNativePct = "prefill_native_pct"
            case draftNativeRounds = "draft_native_rounds"
            case draftTotalRounds = "draft_total_rounds"
            case draftNativePct = "draft_native_pct"
            case verifyNativeRounds = "verify_native_rounds"
            case verifyTotalRounds = "verify_total_rounds"
            case verifyNativePct = "verify_native_pct"
            case declineCounters = "decline_counters"
            case smodeRuntime = "smode_runtime"
        }
    }

    /// Required native Metal ABI version for the V3 engine badge.
    public static let requiredV3NativeAPI = 2

    /// Resolved live compute mode from `/health` (`runtime_receipt` or top-level).
    public var effectiveComputeMode: MTPLXComputeMode {
        MTPLXComputeMode.normalized(runtimeReceipt?.computeMode ?? computeMode)
    }

    /// Resolved native Metal engine API version from `/health`.
    public var effectiveNativeEngineAPI: Int? {
        runtimeReceipt?.engineApiVersion ?? nativeEngineAPI ?? nativeAPI ?? nativeEngine?.api
    }

    /// Active V3 native routes reported on `/health` (from explicit V3 route lists,
    /// C6 `phase_operators` backed by native V3 operators, or registered `native_engine.sites`).
    public var effectiveActiveV3Routes: [String] {
        var seen = Set<String>()
        var routes: [String] = []
        func appendRoute(_ raw: String?) {
            let trimmed = (raw ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, seen.insert(trimmed).inserted else { return }
            routes.append(trimmed)
        }
        for route in activeV3Routes ?? [] {
            appendRoute(route)
        }
        for route in runtimeReceipt?.activeRoutes ?? [] {
            appendRoute(route)
        }
        for op in runtimeReceipt?.phaseOperators ?? [] {
            let backend = (op.backend ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if backend == "mlx" || backend == "mlx_fallback" || backend == "fallback" || backend == "cpu" {
                continue
            }
            if let opID = op.operatorId, !opID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                appendRoute(opID)
            } else if !backend.isEmpty {
                appendRoute(op.backend)
            }
        }
        for route in nativeEngine?.activeRoutes ?? [] {
            appendRoute(route)
        }
        // `native_engine.serves` is what the engine could serve, not what
        // it is serving: counting it lit the badge for a model that ran
        // entirely on the fallback path.
        if let sites = nativeEngine?.sites {
            for name in sites.keys.sorted() {
                appendRoute(name)
            }
        }
        return routes
    }

    /// Strict live gate for the Red V3 Badge: lights up ONLY when `/health`
    /// confirms active native V3 (`native_engine_active == true`,
    /// `native_api == 2`, and non-empty active V3 routes).
    public var effectiveNativeEngineActive: Bool {
        if runtimeReceipt?.engineActive == false || nativeEngineActive == false || nativeEngine?.active == false {
            return false
        }
        let reportedActive = (runtimeReceipt?.engineActive == true)
            || (nativeEngineActive == true)
            || (nativeEngine?.active == true)
        guard reportedActive else { return false }
        guard effectiveNativeEngineAPI == Self.requiredV3NativeAPI else { return false }
        return !effectiveActiveV3Routes.isEmpty
    }

    /// True when the daemon drafts (MTP or a block drafter), false on a
    /// one-token-at-a-time lane. Its own statement of what it runs comes
    /// first; a daemon that does not say is read from its generation mode
    /// and MTP head, the same three inputs the server's rule reads.
    public var draftsTokens: Bool {
        if let active = effectiveSModeRuntime?.speculationActive {
            return active.lowercased() != "off"
        }
        return generationMode.lowercased() != "ar" && mtpEnabled
    }

    /// Stage coverage as the daemon reports it, `runtime_receipt` first.
    public var nativeStageCoverage: NativeStageCoverage {
        let receipt = runtimeReceipt
        return NativeStageCoverage(
            prefillTotalSteps: receipt?.prefillTotalSteps?.value ?? prefillTotalSteps?.value,
            prefillNativePct: receipt?.prefillNativePct?.value ?? prefillNativePct?.value,
            draftTotalRounds: receipt?.draftTotalRounds?.value ?? draftTotalRounds?.value,
            draftNativePct: receipt?.draftNativePct?.value ?? draftNativePct?.value,
            verifyTotalRounds: receipt?.verifyTotalRounds?.value ?? verifyTotalRounds?.value,
            verifyNativePct: receipt?.verifyNativePct?.value ?? verifyNativePct?.value,
            draftStageApplies: draftsTokens
        )
    }

    /// Share of rounds that ran on the Metal engine, or nil when no round
    /// has run: a daemon that has served nothing has no percentage, and the
    /// app shows "--" for it, never 100.
    ///
    /// From the stage counts where the daemon sends them (the smaller of
    /// draft and verify, or verify alone for a model that does not draft).
    /// A daemon from before the stage counts sends one figure, which is
    /// kept only when it also reports at least one round.
    public var effectiveNativeRoundPct: Double? {
        let stages = nativeStageCoverage
        if stages.reportsRounds {
            return stages.nativeRoundPct
        }
        guard let total = runtimeReceipt?.totalRounds, total > 0 else {
            return nil
        }
        return runtimeReceipt?.nativeRoundPct ?? nativeRoundPct
    }

    /// Every fallback the daemon counted, most frequent first.
    public var effectiveDeclineCounters: [(reason: String, count: Int)] {
        (runtimeReceipt?.declineCounters ?? declineCounters)?.ranked ?? []
    }

    /// Why a round ran outside the compiled engine when nothing is wrong: it
    /// was the first of its size, which the engine records and checks once
    /// after a start before its own program may write.
    public static let firstTimeReasons: Set<String> = [
        "request_start", "warming", "key_new", "recording", "verifying",
    ]

    /// Sizes of chat and group the engine has recorded ahead after a start,
    /// of how many (`startup.warmup.background`). It goes on in quiet moments.
    /// Nil when it is through or has given up, and from a daemon that does not
    /// say. The prompt ladder at the end is left out: it waits for a minute and
    /// a half of quiet, and real prompts do its work.
    public var preparation: (done: Int, of: Int)? {
        guard case .object(let plan)? = startup?.warmup?.values["background"],
              ["pending", "running"].contains(plan["state"]?.stringValue),
              case .array(let steps)? = plan["steps"] else { return nil }
        let states = steps.compactMap { step -> String? in
            guard case .object(let step) = step, step["kind"]?.stringValue != "ladder" else { return nil }
            return step["state"]?.stringValue
        }
        let open = states.filter { ["pending", "waiting_idle", "running", "yielded"].contains($0) }.count
        return open > 0 ? (states.count - open, states.count) : nil
    }

    /// What the daemon runs under the selected mode, if it says.
    public var effectiveSModeRuntime: SModeRuntimeHealth? {
        runtimeReceipt?.smodeRuntime ?? smodeRuntime
    }

    /// Top decline reason reported by the native engine, if any.
    public var effectiveTopDeclineReason: String? {
        let raw = runtimeReceipt?.topDeclineReason ?? topDeclineReason
        if let raw, !raw.isEmpty { return raw }
        return effectiveDeclineCounters.first?.reason
    }

    /// Resolved energy telemetry source (`ioreport`, `powermetrics`, or `unavailable`).
    public var effectiveEnergySource: String {
        let raw = (runtimeReceipt?.energySource ?? energySource ?? "unavailable")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return raw.isEmpty ? "unavailable" : raw
    }

    /// Resolved whole-chip SoC energy (CPU + GPU + DRAM + ANE) in joules since
    /// the engine started, idle time included, or `nil` when unavailable.
    public var effectiveEnergyJoules: Double? {
        guard effectiveEnergySource != "unavailable" else { return nil }
        guard let joules = runtimeReceipt?.energyJoules ?? energyJoules, joules.isFinite else {
            return nil
        }
        return joules
    }

    /// Formatted energy readout with explicit `"Unavailable"` fallback when telemetry is absent.
    public var formattedEnergyReadout: String {
        guard effectiveEnergySource != "unavailable" else {
            return "Unavailable"
        }
        if let joules = effectiveEnergyJoules {
            return String(format: "%.2f J (%@)", joules, effectiveEnergySource.uppercased())
        }
        return "Unavailable"
    }

    /// What Claude Code and the Claude app are told about tool search
    /// (`ENABLE_TOOL_SEARCH`, `toolSearchEnabled`): off only when the server
    /// says outright that it cannot serve it. A server that does not say (an
    /// older one) gets it on, as `mtplx start claude-code` reads the same
    /// field (`health.get("anthropic_tool_search") is not False`).
    public var servesAnthropicToolSearch: Bool {
        anthropicToolSearch?.supported != false
    }

    public struct VisionCapability: Codable, Equatable, Sendable {
        public var enabled: Bool
        public var formats: [String]?
    }

    public struct MetalMemoryCaps: Codable, Equatable, Sendable {
        public var applied: Bool?
        public var memoryLimitBytes: Int?

        enum CodingKeys: String, CodingKey {
            case applied
            case memoryLimitBytes = "memory_limit_bytes"
        }
    }

    enum CodingKeys: String, CodingKey {
        case ok
        case model
        case modelPath = "model_path"
        case generationMode = "generation_mode"
        case loadMtp = "load_mtp"
        case mtpEnabled = "mtp_enabled"
        case depth
        case profile
        case contextWindow = "context_window"
        case executionWindow = "execution_window"
        case maxResponseTokens = "max_response_tokens"
        case activeRequests = "active_requests"
        case fanMode = "fan_mode"
        case fanBoostActive = "fan_boost_active"
        case smartFanActiveCount = "smart_fan_active_count"
        case smartFanLastTransitionAt = "smart_fan_last_transition_at"
        case smartFanLastError = "smart_fan_last_error"
        case reasoningParser = "reasoning_parser"
        case chipName = "chip"
        case machineModel = "machine_model"
        case unifiedMemoryBytes = "unified_memory_bytes"
        case scheduler
        case sessionBank = "session_bank"
        case ssdSessionCache = "ssd_session_cache"
        case startup
        case thermal
        case thermalPressure = "thermal_pressure"
        case overdrive
        case vision
        case anthropicToolSearch = "anthropic_tool_search"
        case metalMemoryCaps = "metal_memory_caps"
        case expertStream = "expert_stream"
        case nativeEngine = "native_engine"
        case nativeEngineActive = "native_engine_active"
        case nativeEngineVersion = "native_engine_version"
        case nativeEngineAPI = "native_engine_api"
        case nativeAPI = "native_api"
        case nativeEngineReason = "native_engine_reason"
        case activeV3Routes = "active_v3_routes"
        case runtimeReceipt = "runtime_receipt"
        case computeMode = "compute_mode"
        case profileDigest = "profile_digest"
        case nativeRoundPct = "native_round_pct"
        case topDeclineReason = "top_decline_reason"
        case pipelinesCreatedWhileServing = "pipelines_created_while_serving"
        case energySource = "energy_source"
        case energyJoules = "energy_joules"
        case prefillNativeSteps = "prefill_native_steps"
        case prefillTotalSteps = "prefill_total_steps"
        case prefillNativePct = "prefill_native_pct"
        case draftNativeRounds = "draft_native_rounds"
        case draftTotalRounds = "draft_total_rounds"
        case draftNativePct = "draft_native_pct"
        case verifyNativeRounds = "verify_native_rounds"
        case verifyTotalRounds = "verify_total_rounds"
        case verifyNativePct = "verify_native_pct"
        case declineCounters = "decline_counters"
        case smodeRuntime = "smode_runtime"
        case drafter
    }
}

/// `/health` `"drafter"`. Any other shape reads as nothing to say.
public struct DrafterHealth: Codable, Equatable, Sendable {
    /// One plain sentence while the block drafter this engine should use
    /// does not draft; nil when all is well.
    public var note: String?

    enum CodingKeys: String, CodingKey {
        case note
    }

    public init(note: String? = nil) {
        self.note = note
    }

    public init(from decoder: Decoder) {
        note = try? decoder.container(keyedBy: CodingKeys.self).decodeIfPresent(String.self, forKey: .note)
    }
}

/// One `/health` number read on its own. A value of the wrong type reads
/// as nil and never makes `/health` undecodable: the liveness watchdog
/// would count a live daemon as gone.
public struct LenientHealthValue<Value: Codable & Equatable & Sendable>: Codable, Equatable, Sendable {
    public var value: Value?

    public init(_ value: Value? = nil) {
        self.value = value
    }

    public init(from decoder: Decoder) {
        value = try? decoder.singleValueContainer().decode(Value.self)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        if let value {
            try container.encode(value)
        } else {
            try container.encodeNil()
        }
    }
}

/// `/health` `decline_counters`: how many times each fallback was taken,
/// by reason. Read leniently; an entry that is not a count is skipped.
public struct DeclineCounters: Codable, Equatable, Sendable {
    public var counts: [String: Int]

    public init(_ counts: [String: Int] = [:]) {
        self.counts = counts
    }

    public init(from decoder: Decoder) {
        let raw = (try? decoder.singleValueContainer().decode([String: JSONValue].self)) ?? [:]
        counts = raw.compactMapValues { value in
            guard let number = value.doubleValue, number.isFinite, number >= 0 else { return nil }
            return Int(number)
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(counts)
    }

    /// Fallbacks that happened at least once, most frequent first; ties in
    /// name order so the list holds still between polls.
    public var ranked: [(reason: String, count: Int)] {
        counts
            .filter { $0.value > 0 }
            .sorted { $0.value != $1.value ? $0.value > $1.value : $0.key < $1.key }
            .map { (reason: $0.key, count: $0.value) }
    }

    public var total: Int {
        counts.values.reduce(0, +)
    }
}

/// `/health` `smode_runtime`: what the daemon actually runs under the
/// selected mode. Every field is optional and read on its own.
public struct SModeRuntimeHealth: Codable, Equatable, Sendable {
    public var mode: String?
    public var smodeSupported: Bool?
    public var smodeUnavailableReason: String?
    public var speculationActive: String?
    public var attentionQuantActive: String?
    public var kvQuantActive: String?
    public var ngramTableActive: String?
    /// The block drafter's configured width M, when it owns drafting.
    public var blockSize: Int?
    /// The widths the block drafter may pick from.
    public var depthCandidates: [Int]?
    /// The width of the round it is running now.
    public var activeBlockWidth: Int?
    /// Rounds verified at each width in the last request, by width.
    public var lastVerifyWidthCounts: [String: Int]?

    public init(
        mode: String? = nil,
        smodeSupported: Bool? = nil,
        smodeUnavailableReason: String? = nil,
        speculationActive: String? = nil,
        attentionQuantActive: String? = nil,
        kvQuantActive: String? = nil,
        ngramTableActive: String? = nil,
        blockSize: Int? = nil,
        depthCandidates: [Int]? = nil,
        activeBlockWidth: Int? = nil,
        lastVerifyWidthCounts: [String: Int]? = nil
    ) {
        self.mode = mode
        self.smodeSupported = smodeSupported
        self.smodeUnavailableReason = smodeUnavailableReason
        self.speculationActive = speculationActive
        self.attentionQuantActive = attentionQuantActive
        self.kvQuantActive = kvQuantActive
        self.ngramTableActive = ngramTableActive
        self.blockSize = blockSize
        self.depthCandidates = depthCandidates
        self.activeBlockWidth = activeBlockWidth
        self.lastVerifyWidthCounts = lastVerifyWidthCounts
    }

    enum CodingKeys: String, CodingKey {
        case mode
        case smodeSupported = "smode_supported"
        case smodeUnavailableReason = "smode_unavailable_reason"
        case speculationActive = "speculation_active"
        case attentionQuantActive = "attention_quant_active"
        case kvQuantActive = "kv_quant_active"
        case ngramTableActive = "ngram_table_active"
        case blockSize = "block_size"
        case depthCandidates = "depth_candidates"
        case activeBlockWidth = "active_block_width"
        case lastVerifyWidthCounts = "last_verify_width_counts"
    }

    public init(from decoder: Decoder) {
        self.init()
        guard let container = try? decoder.container(keyedBy: CodingKeys.self) else { return }
        func text(_ key: CodingKeys) -> String? {
            guard let raw = try? container.decodeIfPresent(String.self, forKey: key) else { return nil }
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? nil : trimmed
        }
        mode = text(.mode)
        smodeSupported = try? container.decodeIfPresent(Bool.self, forKey: .smodeSupported)
        smodeUnavailableReason = text(.smodeUnavailableReason)
        speculationActive = text(.speculationActive)
        attentionQuantActive = text(.attentionQuantActive)
        kvQuantActive = text(.kvQuantActive)
        ngramTableActive = text(.ngramTableActive)
        blockSize = try? container.decodeIfPresent(Int.self, forKey: .blockSize)
        depthCandidates = try? container.decodeIfPresent([Int].self, forKey: .depthCandidates)
        activeBlockWidth = try? container.decodeIfPresent(Int.self, forKey: .activeBlockWidth)
        lastVerifyWidthCounts = try? container.decodeIfPresent(
            [String: Int].self, forKey: .lastVerifyWidthCounts
        )
    }

    /// True while the block drafter owns drafting. The MTP depth
    /// (D1 to D3) and the adaptive depth policy do not apply then.
    public var blockDrafterActive: Bool {
        Self.namesBlockDrafter(speculationActive)
    }

    /// Whether a wire value names the block drafter, however it is spelled
    /// ("block-drafter", "block_drafter", "dflash2", "dflash2-block-draft",
    /// "dflash2_block_draft", "dflash2-tree-verify", "dflash2_tree_verify").
    public static func namesBlockDrafter(_ raw: String?) -> Bool {
        guard let raw else { return false }
        let key = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "_", with: "-")
        return key == "block-drafter" || key.hasPrefix("dflash2")
    }

    /// Where the n-gram table lives now, when the daemon names one of the
    /// two concrete placements (`gpu` or `ssd`). Returns `nil` for `"off"`,
    /// `"auto"`, empty, or unrecognized strings.
    public var ngramTablePlacement: MTPLXNgramTableMode? {
        switch ModelControlText.folded(ngramTableActive) {
        case "gpu", "ram", "memory": return .gpu
        case "ssd", "storage", "disk": return .ssd
        default: return nil
        }
    }
}

/// Share of the work each stage ran on the Metal engine. A stage that has
/// run nothing has no percentage (nil), which the app shows as "--".
public struct NativeStageCoverage: Equatable, Sendable {
    public let prefillNativePct: Double?
    public let draftNativePct: Double?
    public let verifyNativePct: Double?
    /// True when the daemon sends the draft or verify round counts.
    public let reportsRounds: Bool
    /// The smaller of draft and verify; verify alone on a lane that does
    /// not draft; nil before the first round. On a drafting lane a verify
    /// share with no draft round measured says nothing about the round
    /// and is nil too. The engine's rule (`compute_native_round_pct`), so
    /// the app and `/health` read the same.
    public let nativeRoundPct: Double?
    /// Steps of all stages, and those of them that ran outside the Metal engine.
    public let steps: Int
    public let missed: Int

    public init(
        prefillTotalSteps: Int?,
        prefillNativePct: Double?,
        draftTotalRounds: Int?,
        draftNativePct: Double?,
        verifyTotalRounds: Int?,
        verifyNativePct: Double?,
        draftStageApplies: Bool
    ) {
        func measured(_ pct: Double?, total: Int?) -> Double? {
            guard let pct, pct.isFinite, let total, total > 0 else { return nil }
            return pct
        }
        let prefill = measured(prefillNativePct, total: prefillTotalSteps)
        let draft = measured(draftNativePct, total: draftTotalRounds)
        let verify = measured(verifyNativePct, total: verifyTotalRounds)
        self.prefillNativePct = prefill
        self.draftNativePct = draft
        self.verifyNativePct = verify
        reportsRounds = draftTotalRounds != nil || verifyTotalRounds != nil
        let stages = [(prefill, prefillTotalSteps ?? 0), (draft, draftTotalRounds ?? 0), (verify, verifyTotalRounds ?? 0)]
        steps = stages.reduce(0) { $0 + $1.1 }
        missed = stages.reduce(0) { $0 + Int((Double($1.1) * (1 - ($1.0 ?? 100) / 100)).rounded()) }
        if (draftTotalRounds ?? 0) > 0, (verifyTotalRounds ?? 0) > 0 {
            nativeRoundPct = draft.flatMap { draft in verify.map { min(draft, $0) } }
        } else {
            nativeRoundPct = draftStageApplies ? nil : verify
        }
    }

    /// "98.4%" for a measured stage, "--" for one that has run nothing.
    public static func text(_ pct: Double?) -> String {
        guard let pct, pct.isFinite else { return "--" }
        return String(format: "%.1f%%", pct)
    }
}

/// `/health` `anthropic_tool_search`: a bare true or false. Read on its own
/// and never throwing, so a value of an unexpected type reads as "not said"
/// and cannot make `/health` undecodable: the liveness watchdog would count a
/// live daemon as gone.
public struct AnthropicToolSearchHealth: Codable, Equatable, Sendable {
    /// Nil when the daemon sent something other than true or false.
    public var supported: Bool?

    public init(supported: Bool? = nil) {
        self.supported = supported
    }

    public init(from decoder: Decoder) {
        supported = try? decoder.singleValueContainer().decode(Bool.self)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        if let supported {
            try container.encode(supported)
        } else {
            try container.encodeNil()
        }
    }
}

/// What `/health` publishes as `execution_window`: the conversation length,
/// prompt plus answer, the daemon executes (`tokens`). Pi and OpenCode are
/// configured from it instead of the raw window setting, and it is Pi's
/// answer ceiling (`ClientContextBudget`). The half-window `answer_tokens`
/// that daemons built from 59288061 also send is not read.
public struct ServedExecutionWindow: Codable, Equatable, Sendable {
    public var tokens: Int
    public var basis: String?

    public init(tokens: Int, basis: String? = nil) {
        self.tokens = tokens
        self.basis = basis
    }
}

public struct RetrievalModelStatus: Codable, Equatable, Sendable, Identifiable {
    /// The id clients pass as `"model"`. Not unique on its own: one reference
    /// serving both roles is the supported shared-backend case and appears
    /// twice under the same served id.
    public var servedId: String
    public var role: String
    public var modelRef: String
    public var loaded: Bool
    public var resident: Bool
    public var maxTokens: Int
    public var batchSize: Int
    /// Shard size on disk. MLX holds weights in unified memory that never
    /// shows up in process RSS, so this is the only honest attribution.
    public var weightBytes: Int
    public var requests: Int
    public var items: Int
    public var tokens: Int
    public var errors: Int
    public var computeSeconds: Double
    public var loadSeconds: Double
    public var lastUsedS: Double?
    public var lastError: String?
    public var itemsPerSecond: Double?
    public var avgLatencyMs: Double?

    /// Retrieval models load on first request, so "configured" and "ready" are
    /// different states a user needs to tell apart at a glance.
    /// Composite identity, so a reference registered as both embedder and
    /// reranker yields two distinct rows instead of colliding in a ForEach.
    public var id: String { "\(role):\(servedId)" }

    public var isEmbedding: Bool { role == "embedding" }
    public var hasBeenUsed: Bool { requests > 0 }
    /// A model that only ever failed must not read as merely idle.
    public var hasFailed: Bool { errors > 0 }

    enum CodingKeys: String, CodingKey {
        case servedId = "id"
        case role
        case modelRef = "model_ref"
        case loaded
        case resident
        case maxTokens = "max_tokens"
        case batchSize = "batch_size"
        case weightBytes = "weightBytes"
        case requests
        case items
        case tokens
        case errors
        case computeSeconds = "computeSeconds"
        case loadSeconds = "loadSeconds"
        case lastUsedS = "lastUsedS"
        case lastError = "lastError"
        case itemsPerSecond = "itemsPerSecond"
        case avgLatencyMs = "avgLatencyMs"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        servedId = try container.decode(String.self, forKey: .servedId)
        role = try container.decodeIfPresent(String.self, forKey: .role) ?? "embedding"
        modelRef = try container.decodeIfPresent(String.self, forKey: .modelRef) ?? servedId
        loaded = try container.decodeIfPresent(Bool.self, forKey: .loaded) ?? false
        resident = try container.decodeIfPresent(Bool.self, forKey: .resident) ?? false
        maxTokens = try container.decodeIfPresent(Int.self, forKey: .maxTokens) ?? 0
        batchSize = try container.decodeIfPresent(Int.self, forKey: .batchSize) ?? 0
        weightBytes = try container.decodeIfPresent(Int.self, forKey: .weightBytes) ?? 0
        requests = try container.decodeIfPresent(Int.self, forKey: .requests) ?? 0
        items = try container.decodeIfPresent(Int.self, forKey: .items) ?? 0
        tokens = try container.decodeIfPresent(Int.self, forKey: .tokens) ?? 0
        errors = try container.decodeIfPresent(Int.self, forKey: .errors) ?? 0
        computeSeconds = try container.decodeIfPresent(Double.self, forKey: .computeSeconds) ?? 0
        loadSeconds = try container.decodeIfPresent(Double.self, forKey: .loadSeconds) ?? 0
        lastUsedS = try container.decodeIfPresent(Double.self, forKey: .lastUsedS)
        lastError = try container.decodeIfPresent(String.self, forKey: .lastError)
        itemsPerSecond = try container.decodeIfPresent(Double.self, forKey: .itemsPerSecond)
        avgLatencyMs = try container.decodeIfPresent(Double.self, forKey: .avgLatencyMs)
    }

    public init(
        servedId: String,
        role: String,
        modelRef: String = "",
        loaded: Bool = false,
        resident: Bool = false,
        maxTokens: Int = 0,
        batchSize: Int = 0,
        weightBytes: Int = 0,
        requests: Int = 0,
        items: Int = 0,
        tokens: Int = 0,
        errors: Int = 0,
        computeSeconds: Double = 0,
        loadSeconds: Double = 0,
        lastUsedS: Double? = nil,
        lastError: String? = nil,
        itemsPerSecond: Double? = nil,
        avgLatencyMs: Double? = nil
    ) {
        self.servedId = servedId
        self.role = role
        self.modelRef = modelRef
        self.loaded = loaded
        self.resident = resident
        self.maxTokens = maxTokens
        self.batchSize = batchSize
        self.weightBytes = weightBytes
        self.requests = requests
        self.items = items
        self.tokens = tokens
        self.errors = errors
        self.computeSeconds = computeSeconds
        self.loadSeconds = loadSeconds
        self.lastUsedS = lastUsedS
        self.lastError = lastError
        self.itemsPerSecond = itemsPerSecond
        self.avgLatencyMs = avgLatencyMs
    }
}

public struct RetrievalStatus: Codable, Equatable, Sendable {
    public var enabled: Bool
    public var maxResident: Int
    public var resident: [String]
    /// Weights currently held by retrieval models, counted once per backend.
    public var residentBytes: Int
    public var models: [RetrievalModelStatus]

    public var embedders: [RetrievalModelStatus] { models.filter { $0.role == "embedding" } }
    public var rerankers: [RetrievalModelStatus] { models.filter { $0.role == "rerank" } }

    enum CodingKeys: String, CodingKey {
        case enabled
        case maxResident = "max_resident"
        case resident
        case residentBytes = "resident_bytes"
        case models
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        enabled = try container.decodeIfPresent(Bool.self, forKey: .enabled) ?? false
        maxResident = try container.decodeIfPresent(Int.self, forKey: .maxResident) ?? 0
        resident = try container.decodeIfPresent([String].self, forKey: .resident) ?? []
        residentBytes = try container.decodeIfPresent(Int.self, forKey: .residentBytes) ?? 0
        models = try container.decodeIfPresent([RetrievalModelStatus].self, forKey: .models) ?? []
    }

    public init(enabled: Bool = false, maxResident: Int = 0, resident: [String] = [], residentBytes: Int = 0, models: [RetrievalModelStatus] = []) {
        self.enabled = enabled
        self.maxResident = maxResident
        self.resident = resident
        self.residentBytes = residentBytes
        self.models = models
    }
}

public struct DashboardSnapshot: Codable, Equatable, Sendable {
    /// Equal in everything but the engine's own clock (`ts`, `uptimeS` and
    /// the lifetime block's copy of it), which moves in every snapshot
    /// whether or not anything happened.
    static func sameOffTheClock(_ one: DashboardSnapshot?, _ other: DashboardSnapshot?) -> Bool {
        guard var one, var other else { return one == nil && other == nil }
        (one.ts, one.uptimeS, one.lifetime.uptimeS) = (0, 0, 0)
        (other.ts, other.uptimeS, other.lifetime.uptimeS) = (0, 0, 0)
        return one == other
    }

    public var ts: Double
    public var modelId: String
    public var profile: DynamicObject
    public var contextWindow: Int
    public var activeRequests: Int
    public var inFlight: [InFlightRequest]
    public var latest: MetricsLatest?
    public var recent: [MetricsLatest]
    public var prefillRates: PrefillRateSummary?
    public var rolling: RollingMetrics
    public var lifetime: LifetimeSnapshot
    public var sessions: SessionsPayload
    public var sessionBank: SessionBank
    public var mem: MemSnapshot
    public var thermal: ThermalSnapshot?
    public var thermalWhenS: Double?
    public var settings: MutableSettings
    /// Optional server-resolved reasoning effort on the snapshot.
    public var resolvedReasoningEffort: String?
    public var scheduler: DynamicObject?
    public var machine: MachineInfo
    public var uptimeS: Double
    /// Absent on daemons built before retrieval shipped, so it decodes to a
    /// disabled status rather than failing the whole snapshot.
    public var retrieval: RetrievalStatus?
    /// macOS/allocator memory pressure (1 normal, 2 warning, 4 critical;
    /// 0/absent unknown) and the machine memory plan. Both absent on
    /// pre-governor daemons.
    public var memoryPressureLevel: Int?
    /// Which signal produced the level: "macos" (system-wide pressure,
    /// often another process allocating) or "allocator" (this engine's
    /// Metal footprint near its limit). Absent on older daemons.
    public var memoryPressureSource: String?
    /// (active+cache)/metal-limit at the same guard tick.
    public var allocatorFraction: Double?
    public var memoryPlan: MemoryPlanStatus?
    /// The guard's action ring (pressure trims, ceiling evictions). The
    /// level alone says "the allocator ran close to its limit for a tick";
    /// only these events say caches were actually shed - the banner must
    /// not claim shedding without one (2026-08-28: warning-level ticks
    /// during multi-session prefill showed the shedding banner while the
    /// ring was empty).
    public var memoryGuardEvents: [MemoryGuardEvent]?
    /// True on a stream snapshot that left out the request rows because they
    /// did not change since the stream last sent them (`latest` is null and
    /// `recent` empty then): the rows already held still stand.
    public var rowsUnchanged: Bool?

    enum CodingKeys: String, CodingKey {
        case ts
        case modelId = "model_id"
        case profile
        case contextWindow = "context_window"
        case activeRequests = "active_requests"
        case inFlight = "in_flight"
        case latest
        case recent
        case prefillRates = "prefill_rates"
        case rolling
        case lifetime
        case sessions
        case sessionBank = "session_bank"
        case mem
        case thermal
        case thermalWhenS = "thermal_when_s"
        case settings
        case resolvedReasoningEffort = "resolved_reasoning_effort"
        case scheduler
        case machine
        case uptimeS = "uptime_s"
        case retrieval
        case memoryPressureLevel = "memory_pressure_level"
        case memoryPressureSource = "memory_pressure_source"
        case allocatorFraction = "allocator_fraction"
        case memoryPlan = "memory_plan"
        case memoryGuardEvents = "memory_guard_events"
        case rowsUnchanged = "rows_unchanged"
    }

    /// This snapshot with the request rows of `held` when the stream left
    /// them out as unchanged; otherwise this snapshot as it came.
    public func keepingRows(of held: DashboardSnapshot?) -> DashboardSnapshot {
        guard rowsUnchanged == true, let held else { return self }
        var merged = self
        merged.latest = held.latest
        merged.recent = held.recent
        return merged
    }
}

public struct MemoryGuardEvent: Codable, Equatable, Sendable {
    public var ts: Double?
    public var action: String?
    public var bankEntriesEvicted: Int?

    enum CodingKeys: String, CodingKey {
        case ts
        case action
        case bankEntriesEvicted = "bank_entries_evicted"
    }

    /// True when this event represents caches actually being given back -
    /// entries evicted, or the allocation-failure shed (which always
    /// clears the allocator cache even at zero evictions).
    public var didShed: Bool {
        (bankEntriesEvicted ?? 0) > 0 || action == "allocation_failure_shed"
    }
}

/// The same measured chunks as the live prefill dial, aggregated by compute
/// time. Waiting, cache restore and MTP history have separate latency receipts.
public struct PrefillRateSummary: Codable, Equatable, Sendable {
    public var tokens: Int
    public var computeTimeS: Double
    public var peakTokS: Double?

    public var averageTokS: Double? {
        guard tokens > 0, computeTimeS.isFinite, computeTimeS > 0 else { return nil }
        return Double(tokens) / computeTimeS
    }

    enum CodingKeys: String, CodingKey {
        case tokens
        case computeTimeS = "compute_time_s"
        case peakTokS = "peak_tok_s"
    }
}

public struct PrefillHistoryPayload: Codable, Equatable, Sendable {
    public var capacity: Int
    public var history: [DynamicObject]
}

// MARK: - Fan mode (V1 thermal control)

public struct FanModeRequest: Codable, Equatable, Sendable {
    public var mode: String
    public var requireActualRamp: Bool
    public var timeoutS: Double?

    public init(mode: String, requireActualRamp: Bool = false, timeoutS: Double? = nil) {
        self.mode = mode
        self.requireActualRamp = requireActualRamp
        self.timeoutS = timeoutS
    }

    enum CodingKeys: String, CodingKey {
        case mode
        case requireActualRamp = "require_actual_ramp"
        case timeoutS = "timeout_s"
    }
}

public struct FanModeResponse: Codable, Equatable, Sendable {
    public var verified: Bool
    public var currentMode: String?
    public var fanSummary: DynamicObject?
    public var result: DynamicObject?

    enum CodingKeys: String, CodingKey {
        case verified
        case currentMode = "current_mode"
        case fanSummary = "fan_summary"
        case result
    }

    public init(
        verified: Bool,
        currentMode: String? = nil,
        fanSummary: DynamicObject? = nil,
        result: DynamicObject? = nil
    ) {
        self.verified = verified
        self.currentMode = currentMode
        self.fanSummary = fanSummary
        self.result = result
    }
}

// MARK: - Model registry (/v1/models)

public struct ModelsResponse: Codable, Equatable, Sendable {
    public struct Model: Codable, Equatable, Sendable, Identifiable {
        public var id: String
        public var object: String?
        public var ownedBy: String?

        enum CodingKeys: String, CodingKey {
            case id
            case object
            case ownedBy = "owned_by"
        }
    }

    public var object: String
    public var data: [Model]
}
