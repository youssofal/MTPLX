import Foundation

// MARK: - Lenient settings decoding

/// One stored settings value that could not be decoded and fell back to
/// its default: `path` is the JSON location (`port`,
/// `custom_models[1]`, `tuned_control_records_by_model.<model>`), `reason`
/// the decoder's complaint.
public struct SettingsDecodeIssue: Equatable, Sendable, CustomStringConvertible {
    public let path: String
    public let reason: String

    public init(path: String, reason: String) {
        self.path = path
        self.reason = reason
    }

    public var description: String { "\(path): \(reason)" }

    static func path(_ codingPath: [any CodingKey]) -> String {
        var text = ""
        for key in codingPath {
            if let index = key.intValue {
                text += "[\(index)]"
            } else {
                text += text.isEmpty ? key.stringValue : ".\(key.stringValue)"
            }
        }
        return text
    }

    /// A short, log-friendly rendering of a decoding failure.
    static func describe(_ error: Error) -> String {
        switch error as? DecodingError {
        case .typeMismatch(let type, let context)?:
            return "expected \(type)" + (context.debugDescription.isEmpty ? "" : " (\(context.debugDescription))")
        case .valueNotFound(let type, _)?:
            return "expected \(type), found null"
        case .keyNotFound(let key, _)?:
            return "missing \(key.stringValue)"
        case .dataCorrupted(let context)?:
            return context.debugDescription.isEmpty ? "malformed value" : context.debugDescription
        default:
            return String(describing: error)
        }
    }
}

/// Collects the fields a settings decode had to degrade. Installed in
/// `Decoder.userInfo` by the settings store so the configuration decoder
/// and the per-element wrappers can report without changing the
/// `Codable` surface; a decode without a collector still degrades
/// leniently and simply has nowhere to report.
public final class SettingsDecodeIssues: @unchecked Sendable {
    public static let userInfoKey = CodingUserInfoKey(rawValue: "com.mtplx.app.settingsDecodeIssues")!

    private let lock = NSLock()
    private var issues: [SettingsDecodeIssue] = []
    private var notes: [String] = []

    public init() {}

    /// A value that was read fine but moved to its replacement (a retired
    /// tier), for the log. Not a degraded field.
    public func note(_ text: String) {
        lock.withLock { notes.append(text) }
    }

    public var allNotes: [String] {
        lock.withLock { notes }
    }

    public func record(path: [any CodingKey], error: Error) {
        let issue = SettingsDecodeIssue(
            path: SettingsDecodeIssue.path(path),
            reason: SettingsDecodeIssue.describe(error)
        )
        lock.withLock { issues.append(issue) }
    }

    public func record(_ issue: SettingsDecodeIssue) {
        lock.withLock { issues.append(issue) }
    }

    public var all: [SettingsDecodeIssue] {
        lock.withLock { issues }
    }

    static func installed(in decoder: any Decoder) -> SettingsDecodeIssues? {
        decoder.userInfo[userInfoKey] as? SettingsDecodeIssues
    }
}

/// Decodes one element of a collection, or records the failure and yields
/// nil, so one malformed custom model or tuned record never sinks the rest
/// of its collection.
struct LenientElement<Value: Decodable>: Decodable {
    let value: Value?

    init(from decoder: any Decoder) {
        do {
            value = try Value(from: decoder)
        } catch {
            value = nil
            SettingsDecodeIssues.installed(in: decoder)?.record(path: decoder.codingPath, error: error)
        }
    }
}

extension KeyedDecodingContainer {
    /// `decodeIfPresent` that treats a wrong-typed or malformed value like
    /// a missing one: the field falls back to its default and the failure
    /// is recorded with its coding path instead of failing the whole file.
    func lenientDecodeIfPresent<Value: Decodable>(
        _ type: Value.Type,
        forKey key: Key,
        issues: SettingsDecodeIssues?
    ) -> Value? {
        do {
            return try decodeIfPresent(type, forKey: key)
        } catch {
            issues?.record(path: codingPath + [key], error: error)
            return nil
        }
    }

    /// Lenient array decode: a wrong-typed array falls back to nil, and a
    /// malformed element is skipped while its siblings load.
    func lenientDecodeArrayIfPresent<Element: Decodable>(
        of type: Element.Type,
        forKey key: Key,
        issues: SettingsDecodeIssues?
    ) -> [Element]? {
        lenientDecodeIfPresent([LenientElement<Element>].self, forKey: key, issues: issues)?
            .compactMap(\.value)
    }

    /// Lenient string-keyed dictionary decode with the same per-entry
    /// tolerance as the array form.
    func lenientDecodeDictionaryIfPresent<Value: Decodable>(
        of type: Value.Type,
        forKey key: Key,
        issues: SettingsDecodeIssues?
    ) -> [String: Value]? {
        lenientDecodeIfPresent([String: LenientElement<Value>].self, forKey: key, issues: issues)?
            .compactMapValues(\.value)
    }
}

public struct TunedControlRecord: Codable, Equatable, Sendable {
    public var schemaVersion: Int
    public var modelID: String
    public var modelFamily: String
    public var backendID: String
    public var controlField: String
    public var controlValue: Int
    public var candidates: [String]
    public var tunedAt: Date

    public init(
        schemaVersion: Int = 1,
        modelID: String,
        modelFamily: String,
        backendID: String,
        controlField: String,
        controlValue: Int,
        candidates: [String],
        tunedAt: Date
    ) {
        self.schemaVersion = schemaVersion
        self.modelID = modelID
        self.modelFamily = modelFamily
        self.backendID = backendID
        self.controlField = controlField
        self.controlValue = controlValue
        self.candidates = candidates
        self.tunedAt = tunedAt
    }

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case modelID = "model_id"
        case modelFamily = "model_family"
        case backendID = "backend_id"
        case controlField = "control_field"
        case controlValue = "control_value"
        case candidates
        case tunedAt = "tuned_at"
    }
}

public struct MTPLXAppConfiguration: Codable, Equatable, Sendable {
    /// The daemon's own default (`mtplx serve --stream-stall-deadline-s`);
    /// the flag is only passed when the user changed it.
    public static let defaultStreamStallDeadlineSeconds: Double = 300

    /// The web panel's default port. The engine keeps `port` (default 8000);
    /// the panel sits next to it so both are easy to reach by hand.
    public static let defaultWebDashboardPort: Int = 8001

    /// Clamps a stored web-panel port into the valid TCP range, falling back
    /// to the default when absent or nonsense.
    public static func normalizedWebDashboardPort(_ raw: Int?) -> Int {
        guard let raw, raw > 0, raw <= 65_535 else { return defaultWebDashboardPort }
        return raw
    }

    public var executablePath: String?
    public var model: String {
        didSet { if model != oldValue { switchMemoryLimit(from: oldValue) } }
    }
    public var profile: String
    public var host: String
    public var port: Int
    public var keepWebDashboardRunning = false
    /// The web panel listens on its own port, separate from the engine's
    /// `port`. The model keeps the main port (default 8000); the panel takes
    /// this one (default 8001). Added 2026-12-28 when the dashboard stopped
    /// evicting the engine from 8000.
    public var webDashboardPort: Int = MTPLXAppConfiguration.defaultWebDashboardPort
    /// When on, the panel binds 0.0.0.0 so other devices on the LAN can reach
    /// it. The engine stays loopback-only; LAN clients only ever see the panel.
    public var webDashboardLan = false
    /// One-shot guard for the 2026-12-28 port-split migration: builds before
    /// this evicted the engine from 8000 to 8001 when the dashboard was on.
    /// This moves that engine back to 8000 once and parks the panel on 8001.
    public var webDashboardPortMigrated = false
    public var generationMode: String
    public var loadMTP: Bool
    public var schedulerMode: String
    public var batchingPreset: String
    /// Explicit scheduling picker state. `target-default` means the
    /// selected launch target owns scheduler/batching defaults; concrete
    /// values like `latency`, `throughput`, and `agent` force that mode
    /// even for Pi/OpenCode.
    public var schedulingPreset: String
    public var maxActiveRequests: Int?
    public var decodeBatchMax: Int?
    public var batchWaitMs: Double?
    public var prefillChunkTokens: Int?
    public var experimentalMTPCohorts: Bool
    /// Models served on /v1/embeddings, as `REF` or `REF=SERVED_ID`.
    public var embeddingModels: [String]
    /// Models served on /v1/rerank. The same REF in both roles loads once.
    public var rerankerModels: [String]
    /// How many retrieval models stay resident before the oldest is unloaded.
    public var retrievalMaxResident: Int
    /// Seconds of inactivity before retrieval weights are released; 0 = never.
    public var retrievalIdleTimeout: Double
    /// Seconds a stream may wait on a model owner that makes no progress
    /// before it is failed; 0 turns the watchdog off (issue #448). Passed to
    /// the daemon as `--stream-stall-deadline-s`, because a LaunchServices
    /// app never sees a shell `export`.
    public var streamStallDeadlineSeconds: Double
    /// Adaptive depth, an Advanced Settings override. On lets the engine
    /// stop a draft early when the next token is unlikely to be accepted;
    /// off drafts to the full depth every cycle. Applied live through
    /// `/v1/mtplx/settings`. `nil` keeps the launch target's own preset;
    /// `true` names the expected-value policy at launch; `false` passes an
    /// explicit `none`. Like every Advanced override it reaches the launch
    /// only in Advanced mode (`effectiveAdaptiveDepth`).
    public var adaptiveDepth: Bool?
    public var ramSessionCachePolicy: String
    public var ramSessionBlockPrefixRestore: Bool
    public var ramSessionCacheMaxEntries: Int
    public var ramSessionCacheMaxSize: String
    public var ramSessionCachePerSessionMaxSize: String
    /// KV cache width, an Advanced Settings override (`mtplx serve
    /// --kv-quant`): "off" (the model's own width), "q8" or "q4".
    public var pagedKVQuantization: String
    /// `Default | S-Mode` (`mtplx serve --s-mode`): "lossless" (Default,
    /// exact) or "smode_std". Changing it restarts the daemon.
    public var computeMode: String
    /// Whether the Advanced Settings overrides apply: "simple" (the
    /// engine's defaults) or "advanced". The overrides are `profile`,
    /// `adaptiveDepth`, `pagedKVQuantization`, `speculationMode`,
    /// `attentionQuant`, `ngramPrewarm` and `draftDepth`; each is kept
    /// while the page is in Simple mode and sent only in Advanced mode.
    public var modelControlsMode: String
    /// Advanced override (`mtplx serve --speculation`): "auto", "mtp",
    /// "block-drafter" or "off".
    public var speculationMode: String
    /// Advanced override (`mtplx serve --attention-quant`): "auto",
    /// "exact", "hc-q8" or "hc-q4".
    public var attentionQuant: String
    /// Where the n-gram table lives (`mtplx serve --ngram-table`): "ssd"
    /// (Storage, default), "auto" (RAM when it fits), or "gpu" (RAM). Shown
    /// at the top of Settings > Model for the models that have a table, and
    /// sent whenever it is not Storage (`ssd`).
    public var ngramTableMode: String
    /// Advanced override (`mtplx serve --ngram-prewarm`): "auto", "all"
    /// or "off".
    public var ngramPrewarm: String
    /// Advanced override: a draft depth pinned for every launch target
    /// (`mtplx serve --depth`). `nil` keeps the target's own depth.
    public var draftDepth: Int?
    public var ssdSessionCache: String
    public var ssdSessionCacheDir: String?
    public var ssdSessionCacheMaxSize: String
    public var ssdSessionCacheMinPrefixTokens: Int
    public var contextWindow: Int?
    /// Family that owns the explicit context-window override. Missing
    /// means legacy Qwen-era settings; those do not apply to Gemma,
    /// Step, GLM, DeepSeek, or custom models.
    public var contextWindowModelFamily: String?
    /// Durable sampler controls from the Settings popover. These are
    /// sent to a live daemon and carried into app-native runs such as
    /// Chat and AIME. External client targets keep their own measured
    /// launch presets so one experiment cannot silently slow them.
    public var temperature: Double?
    public var topP: Double?
    public var topK: Int?
    /// One-shot guard for the 2026-07-02 legacy-sampler migration: once
    /// true, sanitize never touches the sampler again, so a deliberate
    /// 1.0/0.95/20 (or anything else) persists. Fresh configs start
    /// migrated-false, run the check once, and flip it.
    public var samplerLegacyTripleMigrated: Bool
    /// One-shot guards for the 2026-07-03 turbo-release migrations
    /// (legacy default profile -> "auto"; 250 ms stream cadence -> 100).
    public var profileLegacyDefaultMigrated: Bool
    public var streamCadenceMigrated: Bool
    /// One-shot guard for the 2026-09-23 prefill-chunk migration: builds
    /// before it saved the inference panel's 2,048 fallback as if the user
    /// had chosen it (see `sanitize`).
    public var prefillChunkFallbackMigrated: Bool
    /// One-shot guard for the 2026-12-08 n-gram table default flip
    /// (legacy saved default `"auto"` -> `"ssd"`, so existing users do not
    /// stay pinned to ~12 GB wired RAM; any `"auto"` chosen after sticks).
    /// False only for a settings file written before the flip: a
    /// configuration this build creates holds no legacy default, so the
    /// Auto a new user picks is kept at the next launch.
    public var ngramTableDefaultMigrated: Bool
    /// OpenAI-style presence penalty (0 = exact no-op; Qwen recommends 0
    /// for coding). Round-trips through the daemon's live settings like
    /// temperature/topP/topK.
    public var presencePenalty: Double?
    public var reasoning: String?
    public var reasoningEffort: String?
    /// Last user-selected reasoning effort remembered per canonical family
    /// bucket so hopping through a family without effort levels (for example
    /// Qwen 4 -> Qwen 3.6 -> Qwen 4) restores the saved level.
    public var reasoningEffortByFamily: [String: String]
    public var controlClientSettings: Bool
    /// Family that owns the persisted sampler/reasoning values above.
    /// Missing means legacy Qwen-era settings; those are back-compatible
    /// only with Qwen families.
    public var liveSettingsModelFamily: String?
    public var apiKey: String?
    public var enableThermalPolling: Bool
    public var streamSnapshotIntervalMs: Int
    public var performanceLock: Bool
    public var launchDaemonOnOpen: Bool
    /// Opt-in app-managed recovery after an abnormal daemon exit. It applies
    /// to launches created in this app session; the launch command and API key
    /// remain process-memory-only in DaemonSupervisor.
    public var automaticDaemonRestart: Bool
    /// When on, the app launches Hermes in auto-approve ("YOLO") mode so
    /// the agent runs tools without prompting. Off makes Hermes ask for
    /// approval. Applies the next time Hermes is started.
    public var hermesAutoApprove: Bool
    /// Fan policy for daemon launches and live mode changes.
    /// `smart` is the V1 default: fans boost only during visible generation.
    public var fanMode: String
    /// Legacy compatibility for configs saved before `fan_mode`.
    /// New code should use `fanMode`; this mirrors `fanMode == "max"`.
    public var pinFansAtMaxOnStart: Bool
    /// Most recently picked `mtplx start <target>` surface. Menu
    /// commands and startup defaults can reuse it, but the stopped-state
    /// Play button still opens the picker so users are never trapped in
    /// yesterday's client surface.
    public var lastLaunchTarget: String
    /// Project root handed to terminal coding agents launched by MTPLX.
    /// Pi uses this as its shell cwd; Hermes uses it for both terminal
    /// commands and file tools, so relative paths stay anchored to the
    /// same workspace.
    public var hermesWorkspacePath: String
    /// Last Hermes profile chosen from the app-owned Hermes agent
    /// picker. The app uses this only to resume the last agent when
    /// the user presses Play again; it never mutates Hermes profile
    /// config on disk.
    public var lastHermesProfile: String?
    /// Durable Hermes session id (`session_key` / saved session id)
    /// for the last app-owned Hermes agent. Ephemeral dashboard ports
    /// and auth tokens are intentionally not persisted.
    public var lastHermesSessionID: String?
    /// User-facing title for the last Hermes session, if Hermes had
    /// one. This is display-only and may be stale if the session was
    /// renamed outside MTPLXApp.
    public var lastHermesSessionTitle: String?
    /// Timestamp when the user finished the first-launch onboarding
    /// flow. `nil` means onboarding has not yet been completed - the
    /// app gates the entire shell on this and renders the onboarding
    /// experience instead. Set once at the end of `FinishStep` and
    /// never cleared by the runtime.
    public var onboardingCompletedAt: Date?
    /// When the user was asked to pick the app language. Onboarding's
    /// Language step stamps it for new installs; every install that
    /// finished onboarding before that step existed (pre-2.11) is asked
    /// once, on the first launch after the update, by the language
    /// prompt sheet - and stamped no matter how the sheet was closed.
    /// `nil` means "never asked". Never cleared by the runtime.
    public var languagePromptCompletedAt: Date?
    /// Launches of the app's own server that reached a loaded, ready model
    /// (`MTPLXBackendStore.finishReadyDaemon`), counted up to
    /// `starPromptLoadThreshold` for the one-time GitHub star prompt.
    /// Adopting a server at app open, an automatic restart after a crash
    /// and the embedding and reranker helpers do not count.
    public var successfulModelLoads: Int
    /// When the star prompt was answered: the star button, the issue
    /// button, the close button or Escape. `nil` means never answered.
    /// Never cleared by the runtime, so the prompt shows at most once.
    public var starPromptCompletedAt: Date?
    /// Depth picked by onboarding or the most recent `mtplx tune` run
    /// on this Mac. Threaded into `mtplx serve --depth N` so every
    /// daemon launch honours the selected value. `nil` means the app
    /// should use the daemon default.
    public var lastTunedDepth: Int?
    /// When the depth above was measured by a real tune run. Safe
    /// defaults chosen during onboarding intentionally leave this nil.
    public var lastTunedAt: Date?
    /// Versioned tuning state for the selected model control. The
    /// legacy integer above is still decoded for Qwen back-compat, but
    /// non-Qwen families must never inherit it.
    public var tunedControlRecord: TunedControlRecord?
    /// Model-scoped tune records keyed by local install paths and HF
    /// repo ids. This prevents a tune result from one downloaded model
    /// from leaking into another model that happens to share a family.
    public var tunedControlRecordsByModel: [String: TunedControlRecord]
    /// User-added Hugging Face models shown in the top-left model
    /// picker. Official models stay in `MTPLXModelOption.officialCatalog`;
    /// this array is only the user's personal additions.
    public var customModels: [MTPLXModelOption]
    /// The only model-library root that receives downloads and Forge output.
    public var primaryModelDirectory: String
    /// Ordered read-only discovery roots. Missing volumes remain configured so
    /// they become available again when the user reconnects them.
    public var additionalModelDirectories: [String]
    /// User's Hugging Face handle, captured the first time they
    /// publish a forged model so subsequent Publish flows can pre-fill
    /// the `<handle>/<branded-name>` repo field. Persisted only when
    /// the user explicitly publishes; we never sniff this from the
    /// Keychain token or filesystem.
    public var huggingFaceHandle: String?
    /// Optional Hugging Face endpoint override for model downloads
    /// (issue #96: huggingface.co is blocked in mainland China). Applied
    /// to daemon and pull subprocesses as HF_ENDPOINT; the stored HF
    /// token never travels to a non-official endpoint.
    public var hfEndpoint: String?
    /// Optional hard memory cap for the daemon, in whole GB (issue #431).
    /// `nil` leaves the engine's own plan in charge (75% of RAM, bounded);
    /// a value is passed down as `--memory-limit <N>G` and
    /// `MTPLX_MEMORY_LIMIT_BYTES` so the launched daemon sizes its allocator
    /// caps and its context fit against the number the user can see in Settings.
    /// It is the limit of the model in `model`; every other model's waits in
    /// `memoryLimitByModel`.
    public var memoryLimitGB: Int?
    /// The limits of the models not in use, in GB by catalog id. 36 GB is
    /// plenty for one model and too little to load the next.
    public private(set) var memoryLimitByModel: [String: Int] = [:]
    /// Headless maximum memory limit (`--memory-limit max` /
    /// `MTPLX_MEMORY_LIMIT_BYTES=max`, issue #548): uses everything outside
    /// macOS's own reserve when `memoryLimitGB` is `nil`.
    public var memoryLimitMax: Bool
    /// "I know what I'm doing" swap opt-in (issue #427). On, the daemon
    /// launches with MTPLX_ALLOW_SWAP=1, which drops the machine-fit clamp
    /// on the context window and accepts paging instead of refusing the
    /// request. Off is the shipped default: the fit clamp stays.
    public var allowSwap: Bool
    /// Models the user hid from the top-left model menu's normal list. The
    /// list is shared with `mtplx models hide`: the app writes the menu's
    /// row id (`MTPLXModelOption.id`), the command line writes the catalog
    /// id or the repo or folder name, and `ModelPickerArrangement` reads
    /// either. The model in use is always listed, hidden or not, and the
    /// menu's manage mode lists every hidden model so it can be shown
    /// again. Hiding never touches the files on disk.
    public var hiddenModels: [String]
    /// The user's own order for the model menu, in the same names as
    /// `hiddenModels`. Rows it does not name (a model added later) follow
    /// in catalog order; entries that name no row right now (a model on a
    /// drive that is not connected) keep their place for when it returns.
    public var modelOrder: [String]
    /// Overdrive: early fans and High Power Mode on AC power while the
    /// daemon runs (`mtplx serve --overdrive balanced|max`). It works the
    /// same on Default and S-Mode and changes no output. Off is the shipped
    /// default and sends no flag (a 2.12.0 runtime has none); the launch
    /// unsets MTPLX_OVERDRIVE_MODE instead, so an inherited tier never
    /// outranks the switch.
    public var overdriveMode: MTPLXOverdriveMode
    /// Optional system prompt prepended to built-in macOS Chat turns
    /// (issue #621). Empty (or whitespace-only) sends no system message
    /// and leaves existing Chat behavior and external API clients untouched.
    public var chatSystemPrompt: String
    /// The user's app language as a BCP 47 code (AppLanguage.rawValue).
    /// The web panel writes this key and the app watches the file, so a
    /// language picked in the browser lands in the running app too — the
    /// two surfaces stay in sync 1:1 through settings.json. `nil` means no
    /// explicit choice is stored yet; `LanguageStore` then falls back to
    /// UserDefaults and finally the macOS preferred languages.
    public var appLanguage: String?
    /// The user's appearance preference (AppAppearance.rawValue:
    /// `system`, `dark`, `light`). Synced with the web panel through
    /// settings.json under the same 1:1 rule as `appLanguage`; `nil` keeps
    /// the UserDefaults mirror in charge.
    public var appAppearance: String?
    /// Whether the app plays its subtle sound cues (ThemeStore's
    /// `soundEnabled`). Synced with the web panel through settings.json;
    /// `nil` keeps the UserDefaults mirror in charge.
    public var soundEnabled: Bool?

    public init(
        executablePath: String? = nil,
        model: String = MTPLXAppConfiguration.launchDefaultModelPath,
        profile: String = "auto",
        host: String = "127.0.0.1",
        port: Int = 8000,
        generationMode: String = "mtp",
        loadMTP: Bool = true,
        schedulerMode: String = "serial",
        batchingPreset: String = "latency",
        schedulingPreset: String = "target-default",
        maxActiveRequests: Int? = nil,
        decodeBatchMax: Int? = nil,
        batchWaitMs: Double? = nil,
        prefillChunkTokens: Int? = nil,
        experimentalMTPCohorts: Bool = false,
        embeddingModels: [String] = [],
        rerankerModels: [String] = [],
        retrievalMaxResident: Int = 2,
        retrievalIdleTimeout: Double = 0,
        streamStallDeadlineSeconds: Double = MTPLXAppConfiguration.defaultStreamStallDeadlineSeconds,
        adaptiveDepth: Bool? = nil,
        ramSessionCachePolicy: String = "target-default",
        ramSessionBlockPrefixRestore: Bool = true,
        ramSessionCacheMaxEntries: Int = 8,
        ramSessionCacheMaxSize: String = "auto",
        ramSessionCachePerSessionMaxSize: String = "auto",
        pagedKVQuantization: String = "off",
        computeMode: String = MTPLXComputeMode.lossless.rawValue,
        modelControlsMode: String = MTPLXModelControlsMode.simple.rawValue,
        speculationMode: String = MTPLXSpeculationMode.auto.rawValue,
        attentionQuant: String = MTPLXAttentionQuant.auto.rawValue,
        ngramTableMode: String = MTPLXNgramTableMode.ssd.rawValue,
        ngramPrewarm: String = MTPLXNgramPrewarm.auto.rawValue,
        draftDepth: Int? = nil,
        ssdSessionCache: String = "target-default",
        ssdSessionCacheDir: String? = nil,
        ssdSessionCacheMaxSize: String = "auto",
        ssdSessionCacheMinPrefixTokens: Int = 512,
        contextWindow: Int? = nil,
        contextWindowModelFamily: String? = nil,
        temperature: Double? = nil,
        topP: Double? = nil,
        topK: Int? = nil,
        samplerLegacyTripleMigrated: Bool = false,
        profileLegacyDefaultMigrated: Bool = false,
        streamCadenceMigrated: Bool = false,
        prefillChunkFallbackMigrated: Bool = false,
        ngramTableDefaultMigrated: Bool = true,
        presencePenalty: Double? = nil,
        reasoning: String? = nil,
        reasoningEffort: String? = nil,
        reasoningEffortByFamily: [String: String] = [:],
        controlClientSettings: Bool = true,
        liveSettingsModelFamily: String? = nil,
        apiKey: String? = nil,
        enableThermalPolling: Bool = false,
        streamSnapshotIntervalMs: Int = 100,
        performanceLock: Bool = false,
        launchDaemonOnOpen: Bool = false,
        automaticDaemonRestart: Bool = false,
        hermesAutoApprove: Bool = true,
        fanMode: String? = nil,
        pinFansAtMaxOnStart: Bool = false,
        lastLaunchTarget: String = LaunchTarget.chat.rawValue,
        hermesWorkspacePath: String = MTPLXAppConfiguration.defaultHermesWorkspacePath(),
        lastHermesProfile: String? = nil,
        lastHermesSessionID: String? = nil,
        lastHermesSessionTitle: String? = nil,
        onboardingCompletedAt: Date? = nil,
        languagePromptCompletedAt: Date? = nil,
        successfulModelLoads: Int = 0,
        starPromptCompletedAt: Date? = nil,
        lastTunedDepth: Int? = nil,
        lastTunedAt: Date? = nil,
        tunedControlRecord: TunedControlRecord? = nil,
        tunedControlRecordsByModel: [String: TunedControlRecord] = [:],
        customModels: [MTPLXModelOption] = [],
        primaryModelDirectory: String = ModelLibrary.defaultPrimaryDirectory().path,
        additionalModelDirectories: [String] = [],
        huggingFaceHandle: String? = nil,
        hfEndpoint: String? = nil,
        memoryLimitGB: Int? = nil,
        memoryLimitMax: Bool = false,
        allowSwap: Bool = false,
        hiddenModels: [String] = [],
        modelOrder: [String] = [],
        overdriveMode: MTPLXOverdriveMode = .off,
        chatSystemPrompt: String = "",
        appLanguage: String? = nil,
        appAppearance: String? = nil,
        soundEnabled: Bool? = nil
    ) {
        self.executablePath = executablePath
        self.model = model
        self.profile = profile
        self.host = host
        self.port = port
        self.generationMode = generationMode
        self.loadMTP = loadMTP
        self.schedulerMode = schedulerMode
        self.batchingPreset = batchingPreset
        self.schedulingPreset = Self.normalizedSchedulingPreset(
            schedulingPreset,
            schedulerMode: schedulerMode,
            batchingPreset: batchingPreset
        )
        self.maxActiveRequests = maxActiveRequests
        self.decodeBatchMax = decodeBatchMax
        self.batchWaitMs = batchWaitMs
        self.prefillChunkTokens = prefillChunkTokens
        self.experimentalMTPCohorts = experimentalMTPCohorts
        self.embeddingModels = embeddingModels
        self.rerankerModels = rerankerModels
        self.retrievalMaxResident = retrievalMaxResident
        self.retrievalIdleTimeout = retrievalIdleTimeout
        self.streamStallDeadlineSeconds = max(0, streamStallDeadlineSeconds)
        self.adaptiveDepth = adaptiveDepth
        self.ramSessionCachePolicy = ramSessionCachePolicy
        self.ramSessionBlockPrefixRestore = ramSessionBlockPrefixRestore
        self.ramSessionCacheMaxEntries = ramSessionCacheMaxEntries
        self.ramSessionCacheMaxSize = ramSessionCacheMaxSize
        self.ramSessionCachePerSessionMaxSize = ramSessionCachePerSessionMaxSize
        self.pagedKVQuantization = MTPLXKVQuant.normalized(pagedKVQuantization)
        self.computeMode = MTPLXComputeMode.normalized(computeMode).rawValue
        self.modelControlsMode = MTPLXModelControlsMode.normalized(modelControlsMode).rawValue
        self.speculationMode = MTPLXSpeculationMode.normalized(speculationMode).rawValue
        self.attentionQuant = MTPLXAttentionQuant.normalized(attentionQuant).rawValue
        self.ngramTableMode = MTPLXNgramTableMode.normalized(ngramTableMode).rawValue
        self.ngramPrewarm = MTPLXNgramPrewarm.normalized(ngramPrewarm).rawValue
        self.draftDepth = draftDepth
        self.ssdSessionCache = ssdSessionCache
        self.ssdSessionCacheDir = ssdSessionCacheDir
        self.ssdSessionCacheMaxSize = ssdSessionCacheMaxSize
        self.ssdSessionCacheMinPrefixTokens = ssdSessionCacheMinPrefixTokens
        self.contextWindow = contextWindow
        self.contextWindowModelFamily = contextWindowModelFamily
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.samplerLegacyTripleMigrated = samplerLegacyTripleMigrated
        self.profileLegacyDefaultMigrated = profileLegacyDefaultMigrated
        self.streamCadenceMigrated = streamCadenceMigrated
        self.prefillChunkFallbackMigrated = prefillChunkFallbackMigrated
        self.ngramTableDefaultMigrated = ngramTableDefaultMigrated
        self.presencePenalty = presencePenalty
        self.reasoning = reasoning
        self.reasoningEffort = reasoningEffort
        self.reasoningEffortByFamily = reasoningEffortByFamily
        self.controlClientSettings = controlClientSettings
        self.liveSettingsModelFamily = liveSettingsModelFamily
        self.apiKey = apiKey
        self.enableThermalPolling = enableThermalPolling
        self.streamSnapshotIntervalMs = streamSnapshotIntervalMs
        self.performanceLock = performanceLock
        self.launchDaemonOnOpen = launchDaemonOnOpen
        self.automaticDaemonRestart = automaticDaemonRestart
        self.hermesAutoApprove = hermesAutoApprove
        let resolvedFanMode = MTPLXFanMode.normalized(
            fanMode ?? (pinFansAtMaxOnStart ? MTPLXFanMode.max.rawValue : MTPLXFanMode.smart.rawValue)
        )
        self.fanMode = resolvedFanMode.rawValue
        self.pinFansAtMaxOnStart = resolvedFanMode == .max
        self.lastLaunchTarget = lastLaunchTarget
        self.hermesWorkspacePath = Self.normalizedHermesWorkspacePath(hermesWorkspacePath)
        self.lastHermesProfile = lastHermesProfile
        self.lastHermesSessionID = lastHermesSessionID
        self.lastHermesSessionTitle = lastHermesSessionTitle
        self.onboardingCompletedAt = onboardingCompletedAt
        self.languagePromptCompletedAt = languagePromptCompletedAt
        self.successfulModelLoads = max(0, successfulModelLoads)
        self.starPromptCompletedAt = starPromptCompletedAt
        self.lastTunedDepth = lastTunedDepth
        self.lastTunedAt = lastTunedAt
        self.tunedControlRecord = tunedControlRecord
        self.tunedControlRecordsByModel = tunedControlRecordsByModel
        self.customModels = customModels
        let modelLibrary = ModelLibrary(
            primaryDirectory: primaryModelDirectory,
            additionalDirectories: additionalModelDirectories
        )
        self.primaryModelDirectory = modelLibrary.primaryDirectory.path
        self.additionalModelDirectories = modelLibrary.additionalDirectories.map(\.path)
        self.huggingFaceHandle = huggingFaceHandle
        self.hfEndpoint = hfEndpoint
        let normalizedLimitGB = Self.normalizedMemoryLimitGB(memoryLimitGB)
        self.memoryLimitGB = normalizedLimitGB
        self.memoryLimitMax = normalizedLimitGB == nil ? memoryLimitMax : false
        self.allowSwap = allowSwap
        self.hiddenModels = Self.normalizedModelIDList(hiddenModels)
        self.modelOrder = Self.normalizedModelIDList(modelOrder)
        self.overdriveMode = overdriveMode
        self.chatSystemPrompt = chatSystemPrompt
        self.appLanguage = appLanguage
        self.appAppearance = appAppearance
        self.soundEnabled = soundEnabled
    }

    /// Trimmed system prompt for built-in Chat, or `nil` when empty or whitespace-only.
    public static func normalizedChatSystemPrompt(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    /// Effective built-in Chat system prompt ready to prepend, or `nil` when unset.
    public var effectiveChatSystemPrompt: String? {
        Self.normalizedChatSystemPrompt(chatSystemPrompt)
    }

    /// Whether this launch owes the user the one-time language prompt:
    /// onboarding is done (a fresh install is still inside onboarding,
    /// whose Language step is the prompt) and nobody has asked yet.
    public var shouldOfferLanguagePrompt: Bool {
        onboardingCompletedAt != nil && languagePromptCompletedAt == nil
    }

    /// The star prompt asks after this many successful model loads.
    public static let starPromptLoadThreshold = 3

    /// Whether the app owes the user the one-time GitHub star prompt:
    /// onboarding is done, the third successful model load has happened
    /// and the prompt was never answered. When it actually appears is the
    /// app's call (a quiet moment: no sheet, popover, download, benchmark
    /// or request in flight).
    public var shouldOfferStarPrompt: Bool {
        onboardingCompletedAt != nil
            && starPromptCompletedAt == nil
            && successfulModelLoads >= Self.starPromptLoadThreshold
    }

    /// `defaultLocalModelPath()` for this Mac, worked out once. A default
    /// configuration is built on every settings decode and by every store
    /// that starts from defaults, several times before the first frame; the
    /// Mac's chip and memory do not change while the app runs.
    public static let launchDefaultModelPath: String = defaultLocalModelPath()

    /// Fresh installs must be portable. Installed local copies are discovered
    /// by the model catalog; the default configuration should never point at
    /// a developer machine path.
    public static func defaultLocalModelPath(
        for hardware: DetectedHardware = HardwareInspector.detectLocalHardware()
    ) -> String {
        if let model = MTPLXModelOption.hardwareAwareOfficialCatalog(
            hardware: hardware, includeInstalledOverrides: false
        ).first {
            return model.hfModelID
        }
        // No fitting model (an Intel Mac): keep the portable configuration
        // placeholder. Onboarding still gates the actual choice.
        return "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"
    }

    public static func defaultHermesWorkspacePath() -> String {
        let fileManager = FileManager.default
        if let documents = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first,
           fileManager.fileExists(atPath: documents.path) {
            return documents.path
        }
        return NSHomeDirectory()
    }

    public static func normalizedHermesWorkspacePath(_ raw: String?) -> String {
        let trimmed = (raw ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return defaultHermesWorkspacePath()
        }
        return (trimmed as NSString).expandingTildeInPath
    }

    public var modelLibrary: ModelLibrary {
        ModelLibrary(
            primaryDirectory: primaryModelDirectory,
            additionalDirectories: additionalModelDirectories
        )
    }

    public mutating func normalizeModelDirectories() {
        let normalized = modelLibrary
        primaryModelDirectory = normalized.primaryDirectory.path
        additionalModelDirectories = normalized.additionalDirectories.map(\.path)
    }

    /// Moves the write root without hiding the previous library. The old
    /// primary becomes the first additional root unless it resolves to the
    /// same physical directory as the new primary.
    public mutating func setPrimaryModelDirectory(
        _ path: String,
        preservePrevious: Bool = true
    ) {
        let previous = primaryModelDirectory
        primaryModelDirectory = path
        if preservePrevious {
            additionalModelDirectories.insert(previous, at: 0)
        }
        normalizeModelDirectories()
    }

    public mutating func addModelDirectories(_ paths: [String]) {
        additionalModelDirectories.append(contentsOf: paths)
        normalizeModelDirectories()
    }

    public mutating func rememberCustomModel(repoID: String) {
        guard let option = MTPLXModelOption.customHuggingFaceModel(repoID: repoID) else {
            return
        }
        guard MTPLXModelOption.option(matching: option.hfModelID) == nil else {
            return
        }
        customModels.removeAll { existing in
            existing.matches(option.hfModelID) || option.matches(existing.hfModelID)
        }
        customModels.append(option)
    }

    @discardableResult
    public mutating func removeCustomModel(id: String) -> Bool {
        let originalCount = customModels.count
        customModels.removeAll { $0.id == id }
        return customModels.count != originalCount
    }

    /// Persist a locally-forged model into the picker. Called by the
    /// Forge wizard's Registered stage when the build completes;
    /// dedup is by id (same branded name re-forged) AND by local
    /// path (an existing entry pointing at the same directory wins).
    public mutating func rememberForgedModel(
        brandedName: String,
        localPath: String,
        sizeBytes: Int64 = 0,
        peakMemoryGiB: Double = 0
    ) {
        guard let option = MTPLXModelOption.forgedModel(
            brandedName: brandedName,
            localPath: localPath,
            sizeBytes: sizeBytes,
            peakMemoryGiB: peakMemoryGiB
        ) else { return }
        customModels.removeAll { existing in
            existing.id == option.id || existing.localCandidates.contains(localPath)
        }
        customModels.append(option)
    }

    /// Persist a model folder the user chose into the picker, so switching
    /// back to it later is a click instead of the path again. Dedup is by
    /// path (an entry that already points at this folder - forged, Hugging
    /// Face, or local - is already its row and stays) and by id (a newly
    /// chosen folder wins over an older folder of the same name). A
    /// catalog model's own install directory is never recorded: the
    /// catalog row already launches it.
    public mutating func rememberLocalFolderModel(path: String) {
        guard let option = MTPLXModelOption.localFolderModel(path: path) else { return }
        let folder = option.hfModelID
        guard !MTPLXModelOption.officialCatalog.contains(where: { $0.hasLocalCandidate(at: folder) }),
              !customModels.contains(where: { $0.hasLocalCandidate(at: folder) })
        else { return }
        customModels.removeAll { $0.id == option.id }
        customModels.append(option)
    }

    public mutating func applyForgeRuntimeDefaults(
        modelPath: String,
        verification: ForgeVerification,
        sourceRepo: String? = nil,
        tunedAt: Date = Date()
    ) {
        guard verification.bestDepth > 0 else { return }
        let family = Self.forgeRuntimeFamily(modelPath: modelPath, sourceRepo: sourceRepo)
        model = modelPath
        generationMode = "mtp"
        loadMTP = true
        liveSettingsModelFamily = family
        if MTPLXModelOption.supportsTune(family: family) {
            lastTunedDepth = verification.bestDepth
        }
        lastTunedAt = tunedAt
        let record = TunedControlRecord(
            modelID: modelPath,
            modelFamily: family,
            backendID: Self.forgeBackendID(for: family),
            controlField: Self.forgeTuneControlField(for: family),
            controlValue: verification.bestDepth,
            candidates: Self.forgeTuneCandidates(for: family),
            tunedAt: tunedAt
        )
        tunedControlRecord = record
        for key in Self.tuneRecordKeys(modelPath: modelPath, repoID: sourceRepo) {
            tunedControlRecordsByModel[key] = record
        }
    }

    private static func forgeRuntimeFamily(modelPath: String, sourceRepo: String?) -> String {
        let pathFamily = MTPLXModelOption.modelFamily(for: modelPath)
        if pathFamily != "unknown" { return pathFamily }
        if let sourceRepo {
            let sourceFamily = MTPLXModelOption.modelFamily(for: sourceRepo)
            if sourceFamily != "unknown" { return sourceFamily }
        }
        return pathFamily
    }

    private static func forgeTuneControlField(for family: String) -> String {
        family == "gemma4" ? "draft_block_size" : "depth"
    }

    private static func forgeBackendID(for family: String) -> String {
        switch family {
        case "gemma4": return "gemma4_assistant"
        case "step": return "step3p5_mtp"
        case "deepseek": return "deepseek_v3_mtp"
        case "glm": return "glm4_moe_mtp"
        default: return "qwen3_next"
        }
    }

    private static func forgeTuneCandidates(for family: String) -> [String] {
        family == "gemma4"
            ? ["2", "3", "4", "5", "6", "7", "8"]
            : ["1", "2", "3"]
    }

    enum CodingKeys: String, CodingKey {
        case executablePath = "executable_path"
        case model
        case profile
        case host
        case port
        case keepWebDashboardRunning = "keep_web_dashboard_running"
        case webDashboardPort = "web_dashboard_port"
        case webDashboardLan = "web_dashboard_lan"
        case webDashboardPortMigrated = "web_dashboard_port_migrated"
        case generationMode = "generation_mode"
        case loadMTP = "load_mtp"
        case schedulerMode = "scheduler_mode"
        case batchingPreset = "batching_preset"
        case schedulingPreset = "scheduling_preset"
        case maxActiveRequests = "max_active_requests"
        case decodeBatchMax = "decode_batch_max"
        case batchWaitMs = "batch_wait_ms"
        case prefillChunkTokens = "prefill_chunk_tokens"
        case experimentalMTPCohorts = "experimental_mtp_cohorts"
        case embeddingModels = "embedding_models"
        case rerankerModels = "reranker_models"
        case retrievalMaxResident = "retrieval_max_resident"
        case retrievalIdleTimeout = "retrieval_idle_timeout"
        case streamStallDeadlineSeconds = "stream_stall_deadline_s"
        case adaptiveDepth = "adaptive_depth"
        case ramSessionCachePolicy = "ram_session_cache_policy"
        case ramSessionBlockPrefixRestore = "ram_session_block_prefix_restore"
        case ramSessionCacheMaxEntries = "ram_session_cache_max_entries"
        case ramSessionCacheMaxSize = "ram_session_cache_max_size"
        case ramSessionCachePerSessionMaxSize = "ram_session_cache_per_session_max_size"
        case pagedKVQuantization = "paged_kv_quantization"
        case computeMode = "compute_mode"
        case modelControlsMode = "model_controls_mode"
        case speculationMode = "speculation_mode"
        case attentionQuant = "attention_quant"
        case ngramTableMode = "ngram_table_mode"
        case ngramPrewarm = "ngram_prewarm"
        case draftDepth = "draft_depth"
        case ssdSessionCache = "ssd_session_cache"
        case ssdSessionCacheDir = "ssd_session_cache_dir"
        case ssdSessionCacheMaxSize = "ssd_session_cache_max_size"
        case ssdSessionCacheMinPrefixTokens = "ssd_session_cache_min_prefix_tokens"
        case contextWindow = "context_window"
        case contextWindowModelFamily = "context_window_model_family"
        case temperature
        case topP = "top_p"
        case topK = "top_k"
        case samplerLegacyTripleMigrated = "sampler_legacy_triple_migrated"
        case profileLegacyDefaultMigrated = "profile_legacy_default_migrated"
        case streamCadenceMigrated = "stream_cadence_migrated"
        case prefillChunkFallbackMigrated = "prefill_chunk_fallback_migrated"
        case ngramTableDefaultMigrated = "ngram_table_default_migrated"
        case presencePenalty = "presence_penalty"
        case reasoning
        case reasoningEffort = "reasoning_effort"
        case reasoningEffortByFamily = "reasoning_effort_by_family"
        case controlClientSettings = "control_client_settings"
        case liveSettingsModelFamily = "live_settings_model_family"
        case apiKey = "api_key"
        case enableThermalPolling = "enable_thermal_polling"
        case streamSnapshotIntervalMs = "stream_snapshot_interval_ms"
        case performanceLock = "performance_lock"
        case launchDaemonOnOpen = "launch_daemon_on_open"
        case automaticDaemonRestart = "automatic_daemon_restart"
        case hermesAutoApprove = "hermes_auto_approve"
        case fanMode = "fan_mode"
        case pinFansAtMaxOnStart = "pin_fans_at_max_on_start"
        case lastLaunchTarget = "last_launch_target"
        case hermesWorkspacePath = "hermes_workspace_path"
        case lastHermesProfile = "last_hermes_profile"
        case lastHermesSessionID = "last_hermes_session_id"
        case lastHermesSessionTitle = "last_hermes_session_title"
        case onboardingCompletedAt = "onboarding_completed_at"
        case languagePromptCompletedAt = "language_prompt_completed_at"
        case successfulModelLoads = "successful_model_loads"
        case starPromptCompletedAt = "star_prompt_completed_at"
        case lastTunedDepth = "last_tuned_depth"
        case lastTunedAt = "last_tuned_at"
        case tunedControlRecord = "tuned_control_record"
        case tunedControlRecordsByModel = "tuned_control_records_by_model"
        case customModels = "custom_models"
        case primaryModelDirectory = "primary_model_directory"
        case additionalModelDirectories = "additional_model_directories"
        case huggingFaceHandle = "hugging_face_handle"
        case hfEndpoint = "hf_endpoint"
        case memoryLimitGB = "memory_limit_gb"
        case memoryLimitByModel = "memory_limit_gb_by_model"
        case memoryLimitMax = "memory_limit_max"
        case allowSwap = "allow_swap"
        case hiddenModels = "hidden_models"
        case modelOrder = "model_order"
        case overdriveMode = "overdrive_mode"
        case chatSystemPrompt = "chat_system_prompt"
        case appLanguage = "app_language"
        case appAppearance = "app_appearance"
        case soundEnabled = "sound_enabled"
    }

    /// Keys older builds wrote that this build reads once and never writes.
    private enum RetiredCodingKeys: String, CodingKey {
        /// The Speed and quality dial ("quality", "balanced", "speed").
        case precision
    }

    /// Field-lenient decoder. A missing key falls back to the default, and
    /// so does a wrong-typed or malformed value: one bad field (a hand edit,
    /// a downgrade after a newer build changed a type, a future record
    /// schema bump) must never make the whole file unreadable, because an
    /// unreadable file used to send the user back through onboarding and
    /// then overwrite their custom models, API key, tuned records and
    /// mirror settings with defaults. Each degraded field is reported to the
    /// `SettingsDecodeIssues` collector when the decoder carries one. The
    /// only failures that still throw are structural - the document is not
    /// a JSON object at all - and the settings store treats those as an
    /// unreadable file to be set aside, not decoded.
    public init(from decoder: Decoder) throws {
        let defaults = MTPLXAppConfiguration()
        let issues = SettingsDecodeIssues.installed(in: decoder)
        let container = try decoder.container(keyedBy: CodingKeys.self)
        func field<Value: Decodable>(_ type: Value.Type, _ key: CodingKeys) -> Value? {
            container.lenientDecodeIfPresent(type, forKey: key, issues: issues)
        }
        executablePath = field(String.self, .executablePath)
        model = field(String.self, .model) ?? defaults.model
        profile = field(String.self, .profile) ?? defaults.profile
        host = field(String.self, .host) ?? defaults.host
        port = field(Int.self, .port) ?? defaults.port
        keepWebDashboardRunning = field(Bool.self, .keepWebDashboardRunning) ?? false
        let decodedWebDashboardPort = field(Int.self, .webDashboardPort)
        webDashboardPort = Self.normalizedWebDashboardPort(decodedWebDashboardPort)
        webDashboardLan = field(Bool.self, .webDashboardLan) ?? false
        webDashboardPortMigrated = field(Bool.self, .webDashboardPortMigrated) ?? false
        // One-shot migration (2026-12-28): earlier builds evicted the engine
        // from 8000 to 8001 when the dashboard was on. A file from before the
        // port split carries no `web_dashboard_port`, so that 8001 is the
        // bump's fingerprint: move the engine back to 8000 and park the panel
        // on 8001. A file that already states the web port is left alone.
        if !webDashboardPortMigrated {
            if port == 8001 && decodedWebDashboardPort == nil {
                port = 8000
                webDashboardPort = MTPLXAppConfiguration.defaultWebDashboardPort
            }
            webDashboardPortMigrated = true
        }
        generationMode = field(String.self, .generationMode) ?? defaults.generationMode
        loadMTP = field(Bool.self, .loadMTP) ?? defaults.loadMTP
        schedulerMode = field(String.self, .schedulerMode) ?? defaults.schedulerMode
        batchingPreset = field(String.self, .batchingPreset) ?? defaults.batchingPreset
        let decodedSchedulingPreset = field(String.self, .schedulingPreset)
        schedulingPreset = Self.normalizedSchedulingPreset(
            decodedSchedulingPreset ?? defaults.schedulingPreset,
            schedulerMode: schedulerMode,
            batchingPreset: batchingPreset,
            inferLegacyModePair: false
        )
        maxActiveRequests = field(Int.self, .maxActiveRequests)
        decodeBatchMax = field(Int.self, .decodeBatchMax)
        batchWaitMs = field(Double.self, .batchWaitMs)
        prefillChunkTokens = field(Int.self, .prefillChunkTokens)
        experimentalMTPCohorts = field(Bool.self, .experimentalMTPCohorts) ?? defaults.experimentalMTPCohorts
        embeddingModels = container.lenientDecodeArrayIfPresent(of: String.self, forKey: .embeddingModels, issues: issues)
            ?? defaults.embeddingModels
        rerankerModels = container.lenientDecodeArrayIfPresent(of: String.self, forKey: .rerankerModels, issues: issues)
            ?? defaults.rerankerModels
        retrievalMaxResident = field(Int.self, .retrievalMaxResident) ?? defaults.retrievalMaxResident
        retrievalIdleTimeout = field(Double.self, .retrievalIdleTimeout) ?? defaults.retrievalIdleTimeout
        streamStallDeadlineSeconds = max(
            0, field(Double.self, .streamStallDeadlineSeconds) ?? defaults.streamStallDeadlineSeconds
        )
        adaptiveDepth = field(Bool.self, .adaptiveDepth)
        ramSessionCachePolicy = field(String.self, .ramSessionCachePolicy) ?? defaults.ramSessionCachePolicy
        ramSessionBlockPrefixRestore = field(Bool.self, .ramSessionBlockPrefixRestore) ?? defaults.ramSessionBlockPrefixRestore
        ramSessionCacheMaxEntries = field(Int.self, .ramSessionCacheMaxEntries) ?? defaults.ramSessionCacheMaxEntries
        ramSessionCacheMaxSize = field(String.self, .ramSessionCacheMaxSize) ?? defaults.ramSessionCacheMaxSize
        ramSessionCachePerSessionMaxSize = field(String.self, .ramSessionCachePerSessionMaxSize) ?? defaults.ramSessionCachePerSessionMaxSize
        var storedKVQuant = MTPLXKVQuant.normalized(field(String.self, .pagedKVQuantization))
        // The retired Speed and quality dial. Away from Quality it ran the
        // 8-bit KV cache and nothing else, so that is what it becomes.
        let retiredPrecision = (try? decoder.container(keyedBy: RetiredCodingKeys.self))
            .flatMap { try? $0.decodeIfPresent(String.self, forKey: .precision) }?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if storedKVQuant == "off", retiredPrecision == "balanced" || retiredPrecision == "speed" {
            storedKVQuant = "q8"
        }
        pagedKVQuantization = storedKVQuant
        let storedComputeMode = field(String.self, .computeMode)
        computeMode = MTPLXComputeMode.normalized(storedComputeMode).rawValue
        if MTPLXComputeMode.namesRetiredExtremeTier(storedComputeMode) {
            issues?.note("compute_mode: S-Mode Extreme was retired; this setting now reads S-Mode (smode_std)")
        }
        speculationMode = MTPLXSpeculationMode.normalized(field(String.self, .speculationMode)).rawValue
        attentionQuant = MTPLXAttentionQuant.normalized(field(String.self, .attentionQuant)).rawValue
        ngramTableMode = MTPLXNgramTableMode.normalized(field(String.self, .ngramTableMode)).rawValue
        ngramPrewarm = MTPLXNgramPrewarm.normalized(field(String.self, .ngramPrewarm)).rawValue
        draftDepth = field(Int.self, .draftDepth)
        ssdSessionCache = field(String.self, .ssdSessionCache) ?? defaults.ssdSessionCache
        ssdSessionCacheDir = field(String.self, .ssdSessionCacheDir)
        ssdSessionCacheMaxSize = field(String.self, .ssdSessionCacheMaxSize) ?? defaults.ssdSessionCacheMaxSize
        ssdSessionCacheMinPrefixTokens = field(Int.self, .ssdSessionCacheMinPrefixTokens) ?? defaults.ssdSessionCacheMinPrefixTokens
        contextWindow = field(Int.self, .contextWindow)
        contextWindowModelFamily = field(String.self, .contextWindowModelFamily)
        temperature = field(Double.self, .temperature).map(Self.samplerValue)
        topP = field(Double.self, .topP).map(Self.samplerValue)
        topK = field(Int.self, .topK)
        samplerLegacyTripleMigrated = field(Bool.self, .samplerLegacyTripleMigrated) ?? false
        profileLegacyDefaultMigrated = field(Bool.self, .profileLegacyDefaultMigrated) ?? false
        streamCadenceMigrated = field(Bool.self, .streamCadenceMigrated) ?? false
        prefillChunkFallbackMigrated = field(Bool.self, .prefillChunkFallbackMigrated) ?? false
        ngramTableDefaultMigrated = field(Bool.self, .ngramTableDefaultMigrated) ?? false
        presencePenalty = field(Double.self, .presencePenalty).map(Self.samplerValue)
        reasoning = field(String.self, .reasoning)
        reasoningEffort = field(String.self, .reasoningEffort)
        reasoningEffortByFamily = container.lenientDecodeDictionaryIfPresent(
            of: String.self,
            forKey: .reasoningEffortByFamily,
            issues: issues
        ) ?? defaults.reasoningEffortByFamily
        controlClientSettings = field(Bool.self, .controlClientSettings) ?? true
        liveSettingsModelFamily = field(String.self, .liveSettingsModelFamily)
        apiKey = field(String.self, .apiKey)
        enableThermalPolling = field(Bool.self, .enableThermalPolling) ?? defaults.enableThermalPolling
        streamSnapshotIntervalMs = field(Int.self, .streamSnapshotIntervalMs) ?? defaults.streamSnapshotIntervalMs
        performanceLock = field(Bool.self, .performanceLock) ?? defaults.performanceLock
        launchDaemonOnOpen = field(Bool.self, .launchDaemonOnOpen) ?? defaults.launchDaemonOnOpen
        automaticDaemonRestart = field(Bool.self, .automaticDaemonRestart) ?? defaults.automaticDaemonRestart
        hermesAutoApprove = field(Bool.self, .hermesAutoApprove) ?? defaults.hermesAutoApprove
        let decodedFanMode = field(String.self, .fanMode)
        let decodedOverdrive = MTPLXOverdriveMode.normalized(field(String.self, .overdriveMode))
        let migratedFromOverdrive =
            MTPLXFanMode.namesRetiredOverdriveTier(decodedFanMode) || decodedOverdrive.isEnabled
        let legacyPin = field(Bool.self, .pinFansAtMaxOnStart)
        let legacyFallback: String
        if let legacyPin {
            legacyFallback = legacyPin ? MTPLXFanMode.max.rawValue : MTPLXFanMode.default.rawValue
        } else {
            legacyFallback = defaults.fanMode
        }
        let resolvedFanMode: MTPLXFanMode = migratedFromOverdrive
            ? .max
            : MTPLXFanMode.normalized(decodedFanMode ?? legacyFallback)
        fanMode = resolvedFanMode.rawValue
        pinFansAtMaxOnStart = resolvedFanMode == .max
        lastLaunchTarget = field(String.self, .lastLaunchTarget) ?? defaults.lastLaunchTarget
        hermesWorkspacePath = Self.normalizedHermesWorkspacePath(
            field(String.self, .hermesWorkspacePath) ?? defaults.hermesWorkspacePath
        )
        lastHermesProfile = field(String.self, .lastHermesProfile)
        lastHermesSessionID = field(String.self, .lastHermesSessionID)
        lastHermesSessionTitle = field(String.self, .lastHermesSessionTitle)
        onboardingCompletedAt = field(Date.self, .onboardingCompletedAt)
        languagePromptCompletedAt = field(Date.self, .languagePromptCompletedAt)
        successfulModelLoads = max(0, field(Int.self, .successfulModelLoads) ?? 0)
        starPromptCompletedAt = field(Date.self, .starPromptCompletedAt)
        lastTunedDepth = field(Int.self, .lastTunedDepth)
        lastTunedAt = field(Date.self, .lastTunedAt)
        // A tune record with a missing or mistyped field carries nothing
        // usable, so the record is skipped as a whole and its siblings
        // load; the legacy single record follows the same rule.
        tunedControlRecord = field(TunedControlRecord.self, .tunedControlRecord)
        tunedControlRecordsByModel = container.lenientDecodeDictionaryIfPresent(
            of: TunedControlRecord.self,
            forKey: .tunedControlRecordsByModel,
            issues: issues
        ) ?? defaults.tunedControlRecordsByModel
        customModels = container.lenientDecodeArrayIfPresent(of: MTPLXModelOption.self, forKey: .customModels, issues: issues)
            ?? defaults.customModels
        huggingFaceHandle = field(String.self, .huggingFaceHandle)
        hfEndpoint = field(String.self, .hfEndpoint)
        let decodedLimitGB = Self.normalizedMemoryLimitGB(field(Int.self, .memoryLimitGB))
        memoryLimitGB = decodedLimitGB
        memoryLimitByModel = container.lenientDecodeDictionaryIfPresent(
            of: Int.self,
            forKey: .memoryLimitByModel,
            issues: issues
        ) ?? [:]
        memoryLimitMax = decodedLimitGB == nil
            ? (field(Bool.self, .memoryLimitMax) ?? defaults.memoryLimitMax)
            : false
        allowSwap = field(Bool.self, .allowSwap) ?? defaults.allowSwap
        primaryModelDirectory = field(String.self, .primaryModelDirectory) ?? defaults.primaryModelDirectory
        additionalModelDirectories = container.lenientDecodeArrayIfPresent(
            of: String.self, forKey: .additionalModelDirectories, issues: issues
        ) ?? defaults.additionalModelDirectories
        // A wrong-typed list falls back to empty (nothing hidden, catalog
        // order) and a wrong-typed entry is skipped while its siblings load.
        hiddenModels = Self.normalizedModelIDList(
            container.lenientDecodeArrayIfPresent(of: String.self, forKey: .hiddenModels, issues: issues) ?? []
        )
        modelOrder = Self.normalizedModelIDList(
            container.lenientDecodeArrayIfPresent(of: String.self, forKey: .modelOrder, issues: issues) ?? []
        )
        // Overdrive was removed from the Mac app UI; any persisted Overdrive
        // choice migrates cleanly to Max Fans with overdrive_mode = "off".
        overdriveMode = .off
        chatSystemPrompt = field(String.self, .chatSystemPrompt) ?? defaults.chatSystemPrompt
        // The three preferences the web panel syncs 1:1. A wrong-typed or
        // unknown value degrades to nil (the store then keeps the
        // UserDefaults mirror in charge) like every other lenient field.
        appLanguage = field(String.self, .appLanguage)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        appAppearance = field(String.self, .appAppearance)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        soundEnabled = field(Bool.self, .soundEnabled)
        if migratedFromOverdrive {
            issues?.note("cooling: Overdrive was removed; migrated to Max fans with overdrive_mode = off")
        }
        // A file from before Advanced Settings states no mode. Overrides it
        // already carries (a picked profile, a KV width, an adaptive depth
        // switch) were in force, so they stay in force: the file opens in
        // Advanced mode. A file with none opens in Simple mode.
        if let storedMode = field(String.self, .modelControlsMode) {
            modelControlsMode = MTPLXModelControlsMode.normalized(storedMode).rawValue
            sanitizeLaunchCriticalFields()
        } else {
            modelControlsMode = MTPLXModelControlsMode.simple.rawValue
            sanitizeLaunchCriticalFields()
            // "Load MTP head" off was the old page's way to say no drafting;
            // Speculation Off is that choice now.
            if !loadMTP {
                selectSpeculation(.off)
            }
            if hasAdvancedOverrides {
                modelControlsMode = MTPLXModelControlsMode.advanced.rawValue
            }
        }
    }

    // MARK: - Advanced Settings overrides

    /// True in Advanced mode, where the overrides below reach the launch.
    public var advancedControlsActive: Bool {
        MTPLXModelControlsMode.normalized(modelControlsMode) == .advanced
    }

    /// True when any Advanced override is away from the engine's default.
    public var hasAdvancedOverrides: Bool {
        advancedOverrideCount > 0
    }

    /// How many Advanced overrides are away from the engine's default.
    public var advancedOverrideCount: Int {
        [
            MTPLXSpeculationMode.normalized(speculationMode) != .auto,
            draftDepth != nil,
            adaptiveDepth != nil,
            MTPLXAttentionQuant.normalized(attentionQuant) != .auto,
            MTPLXKVQuant.normalized(pagedKVQuantization) != "off",
            MTPLXNgramPrewarm.normalized(ngramPrewarm) != .auto,
            profile.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() != "auto",
        ]
        .filter { $0 }
        .count
    }

    /// The Speculation choice the page shows. Off whenever the launch is
    /// baseline (one token at a time, or no MTP head loaded), however it got
    /// that way; otherwise the stored override.
    public var speculationSelection: MTPLXSpeculationMode {
        if generationMode == "ar" || !loadMTP { return .off }
        let stored = MTPLXSpeculationMode.normalized(speculationMode)
        return stored == .off ? .auto : stored
    }

    /// Picks a Speculation choice. Off is also the baseline generation mode
    /// with no MTP head loaded, so the two older switches it replaces
    /// (generation mode, load MTP head) always agree with it.
    public mutating func selectSpeculation(_ mode: MTPLXSpeculationMode) {
        speculationMode = mode.rawValue
        generationMode = mode == .off ? "ar" : "mtp"
        loadMTP = mode != .off
    }

    /// Switches between Simple and Advanced. The stored overrides are kept
    /// either way. Speculation Off carries the baseline generation mode,
    /// which is sent in both modes, so Simple hands drafting back to the
    /// engine and Advanced restores the choice.
    public mutating func setModelControlsMode(_ mode: MTPLXModelControlsMode) {
        modelControlsMode = mode.rawValue
        if MTPLXSpeculationMode.normalized(speculationMode) == .off {
            generationMode = mode == .advanced ? "ar" : "mtp"
            loadMTP = mode != .advanced
        }
    }

    /// Puts every Advanced override back on the engine's default.
    public mutating func resetAdvancedOverrides() {
        selectSpeculation(.auto)
        draftDepth = nil
        adaptiveDepth = nil
        attentionQuant = MTPLXAttentionQuant.auto.rawValue
        pagedKVQuantization = "off"
        ngramPrewarm = MTPLXNgramPrewarm.auto.rawValue
        profile = "auto"
    }

    /// An Advanced override set from outside the Settings page (the Model
    /// controls popover's adaptive depth switch) puts the page in Advanced
    /// mode, so what was just picked is what the next launch runs.
    ///
    /// Coming from Simple, the other stored overrides were not in force.
    /// They go back to the engine's choice first, so the next launch
    /// differs from the last one by the depth policy alone: a stored Q4
    /// KV cache once came back on with this switch. The generation mode
    /// is sent in both modes and stays as it is.
    public mutating func setAdaptiveDepthOverride(_ value: Bool?) {
        if value != nil, !advancedControlsActive {
            let (mode, mtp) = (generationMode, loadMTP)
            resetAdvancedOverrides()
            (generationMode, loadMTP) = (mode, mtp)
            setModelControlsMode(.advanced)
        }
        adaptiveDepth = value
    }

    /// The adaptive depth switch as the launch reads it: the stored value
    /// in Advanced mode, the target's own preset (nil) in Simple mode.
    public var effectiveAdaptiveDepth: Bool? {
        advancedControlsActive ? adaptiveDepth : nil
    }

    /// The compute mode as the launch reads it. Returns `.lossless` when the
    /// model does not support S-Mode, preserving the saved `computeMode` so
    /// switching back to a supported model keeps the user's choice.
    public func effectiveComputeMode(
        modelFamily: String,
        hasLocalDrafter: Bool = false,
        hasOptionalDrafter: Bool = false
    ) -> MTPLXComputeMode {
        guard MTPLXComputeMode.isSModeSupported(
            forFamily: modelFamily,
            hasLocalDrafter: hasLocalDrafter,
            hasOptionalDrafter: hasOptionalDrafter
        ) else {
            return .lossless
        }
        return MTPLXComputeMode.normalized(computeMode)
    }

    /// The speculation override as the launch reads it.
    public var effectiveSpeculationMode: MTPLXSpeculationMode {
        advancedControlsActive ? MTPLXSpeculationMode.normalized(speculationMode) : .auto
    }

    /// The speculation override scoped to a model family: drops
    /// `block-drafter` back to `.auto` on models without block-drafter support.
    public func effectiveSpeculationMode(
        modelFamily: String,
        hasLocalDrafter: Bool = false,
        hasOptionalDrafter: Bool = false
    ) -> MTPLXSpeculationMode {
        let mode = effectiveSpeculationMode
        if mode == .blockDrafter,
           !MTPLXComputeMode.isBlockDrafterSupported(
               forFamily: modelFamily,
               hasLocalDrafter: hasLocalDrafter,
               hasOptionalDrafter: hasOptionalDrafter
           )
        {
            return .auto
        }
        return mode
    }

    /// The attention width as the launch reads it. Only the Qwen 4
    /// generation has the choice; on any other model it is the engine's own.
    public func effectiveAttentionQuant(modelFamily family: String) -> MTPLXAttentionQuant {
        guard advancedControlsActive, MTPLXAttentionQuant.isOffered(forFamily: family) else { return .auto }
        return MTPLXAttentionQuant.normalized(attentionQuant)
    }

    /// The KV cache width the launch states, Off included: nil in Simple
    /// mode and on a model without a quantized KV lane, where the launch
    /// says nothing and the engine keeps its own.
    public func effectiveKVQuant(modelFamily family: String) -> String? {
        guard advancedControlsActive, MTPLXKVQuant.isOffered(forFamily: family) else { return nil }
        return MTPLXKVQuant.normalized(pagedKVQuantization)
    }

    /// The n-gram prewarm as the launch reads it, on the models that have
    /// a table to read ahead.
    public func effectiveNgramPrewarm(modelFamily family: String) -> MTPLXNgramPrewarm {
        guard advancedControlsActive, MTPLXNgramPrewarm.isOffered(forFamily: family) else { return .auto }
        return MTPLXNgramPrewarm.normalized(ngramPrewarm)
    }

    /// Known pack byte size for `model` from the official catalog or registered
    /// custom models, or `0` when unknown.
    public var resolvedModelPackBytes: Int64 {
        if let official = MTPLXModelOption.option(matching: model), official.sizeBytes > 0 {
            return official.sizeBytes
        }
        if let custom = customModels.first(where: { $0.matches(model) }), custom.sizeBytes > 0 {
            return custom.sizeBytes
        }
        return 0
    }

    /// The n-gram table placement as the launch reads it. Not an Advanced
    /// override: it applies in both modes, on the models that have a table.
    /// Because `ngramTableMode` is stored app-wide, a RAM (`gpu`) choice made
    /// for a smaller model downgrades to `auto` whenever the active model does
    /// not fit safely inside this Mac's Metal working set plus headroom (or
    /// when its local pack size is unknown), letting the engine's byte-level
    /// admission check stream from storage instead of force-pinning.
    public func effectiveNgramTableMode(
        modelFamily family: String,
        packBytes: Int64? = nil,
        macBytes: Int64 = HardwareInspector.memoryBytes
    ) -> MTPLXNgramTableMode {
        guard MTPLXNgramTableMode.isOffered(forFamily: family) else { return .ssd }
        let mode = MTPLXNgramTableMode.normalized(ngramTableMode)
        guard mode == .gpu else { return mode }
        let bytes = packBytes ?? resolvedModelPackBytes
        guard bytes > 0 else { return .auto }
        return NgramTableMemoryHint.pinnedFits(packBytes: bytes, macBytes: macBytes) ? .gpu : .auto
    }

    /// The pinned draft depth as the launch reads it.
    public func effectiveDraftDepth(modelFamily family: String) -> Int? {
        guard advancedControlsActive else { return nil }
        return MTPLXDraftDepth.validated(draftDepth, family: family)
    }

    /// The engine profile as the launch reads it: "auto" in Simple mode.
    public var effectiveProfile: String {
        advancedControlsActive ? profile : "auto"
    }

    /// Model-menu id lists as they are stored: trimmed, no empty entries,
    /// each id once, first occurrence kept. Order is the user's and is
    /// never sorted.
    public static func normalizedModelIDList(_ raw: [String]) -> [String] {
        var seen = Set<String>()
        var result: [String] = []
        result.reserveCapacity(raw.count)
        for entry in raw {
            let id = entry.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !id.isEmpty, seen.insert(id).inserted else { continue }
            result.append(id)
        }
        return result
    }

    /// Engine-launchable allowlists. SYNC PAIR: mtplx/profiles.py
    /// PROFILE_CHOICES and mtplx GENERATION_MODES. A value outside these
    /// kills `mtplx serve` at argument parsing, which the user experiences
    /// as a daemon that is degraded on every start, so any persisted
    /// config must decode back to something launchable - or to "auto",
    /// which launches with no --profile flag at all.
    static let engineProfiles: Set<String> = [
        "stable", "performance-cold", "sustained", "turbo", "exact",
        "max-diagnostic",
    ]

    /// "auto" is persistable but never launchable: it means "use the
    /// recommended profile for the selected model" and is resolved to a
    /// concrete engine profile by the command builder before argv.
    static let persistedProfiles: Set<String> = engineProfiles.union(["auto"])
    static let engineGenerationModes: Set<String> = ["mtp", "ar"]

    /// The normalized value when it is engine-launchable, else nil.
    /// "auto", typos, and every other string return nil: the caller
    /// omits `--profile` entirely and the engine - the single owner of
    /// default-profile resolution - picks the per-artifact profile
    /// (turbo for the flagships) and reports it on /health. The old
    /// coercion to "sustained" here was the app-side half of the
    /// historic resolve-to-sustained bug class: it turned "no explicit
    /// choice" into an explicit sustained pick the engine had to obey.
    public static func launchableProfile(_ raw: String) -> String? {
        let value = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return engineProfiles.contains(value) ? value : nil
    }

    public static func launchableGenerationMode(_ raw: String) -> String {
        let value = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return engineGenerationModes.contains(value) ? value : "mtp"
    }

    /// Environment additions for Hugging Face downloads when the user
    /// configured a mirror. huggingface_hub sends the stored token to
    /// whatever HF_ENDPOINT points at, so both token variables are
    /// overridden to empty alongside any non-official endpoint. Returns
    /// nil when no valid mirror is configured (including the official
    /// host, where nothing should change).
    /// Largest memory cap the picker accepts, in GB. Well past the 512 GB
    /// M3 Ultra so no real Mac is clamped, small enough that a typo cannot
    /// overflow the byte conversion.
    public static let maximumMemoryLimitGB = 2048

    /// Another model is served: the limit so far stays with the old one, and
    /// the new one gets its own back. A limit above what the engine takes by
    /// itself comes along: it holds every model, as it did when there was
    /// one limit for all of them.
    private mutating func switchMemoryLimit(from previous: String) {
        guard memoryLimitGB != nil || !memoryLimitByModel.isEmpty else { return }
        let (old, new) = (Self.memoryLimitKey(previous), Self.memoryLimitKey(model))
        // The same model by another name: its folder instead of its repo.
        guard old != new else { return }
        let limit = memoryLimitGB
        let automatic = ModelFeasibility.automaticMemoryGiB(macGiB: HardwareInspector.memoryGiB)
        memoryLimitByModel[old] = limit
        memoryLimitGB = memoryLimitByModel.removeValue(forKey: new)
            ?? limit.flatMap { Double($0) > automatic ? $0 : nil }
    }

    private static func memoryLimitKey(_ model: String) -> String {
        MTPLXModelOption.option(matching: model)?.id ?? model
    }

    /// A sampler setting as a slider shows it. Steps of 0.05 added up in
    /// binary arrive as 0.9500000000000001, which the engine takes for a
    /// setting of its own beside the model's 0.95.
    public static func samplerValue(_ raw: Double) -> Double {
        (raw * 10_000).rounded() / 10_000
    }

    /// Clamp a user-entered memory cap. Zero, negatives, and nonsense fall
    /// back to `nil` (engine default) rather than launching a daemon with a
    /// cap it cannot honor. 1 GB is the floor: below that no model loads.
    public static func normalizedMemoryLimitGB(_ raw: Int?) -> Int? {
        guard let raw, raw > 0 else { return nil }
        return min(max(raw, 1), maximumMemoryLimitGB)
    }

    /// CLI flag value for `mtplx serve --memory-limit` (`"<N>G"`, `"max"`, or `nil`).
    public static func memoryLimitCLIValue(
        memoryLimitGB: Int?,
        memoryLimitMax: Bool = false
    ) -> String? {
        if let gigabytes = normalizedMemoryLimitGB(memoryLimitGB) {
            return "\(gigabytes)G"
        }
        return memoryLimitMax ? "max" : nil
    }

    /// Daemon environment for the Settings memory card (issues #431, #427, #548).
    ///
    /// `MTPLX_MEMORY_LIMIT_BYTES` (env form of `mtplx serve --memory-limit`)
    /// sizes the Metal allocator caps (bytes or `"max"`), and `MTPLX_ALLOW_SWAP`
    /// (env form of `mtplx serve --allow-swap`) drops the machine-fit context
    /// clamp. An unset limit and a swap toggle left off contribute nothing, so
    /// an untouched card launches a byte-identical daemon.
    public static func memoryOverrideEnvironment(
        memoryLimitGB: Int?,
        memoryLimitMax: Bool = false,
        allowSwap: Bool
    ) -> [String: String] {
        var environment: [String: String] = [:]
        if let gigabytes = normalizedMemoryLimitGB(memoryLimitGB) {
            environment["MTPLX_MEMORY_LIMIT_BYTES"] = String(Int64(gigabytes) * 1024 * 1024 * 1024)
        } else if memoryLimitMax {
            environment["MTPLX_MEMORY_LIMIT_BYTES"] = "max"
        }
        if allowSwap {
            environment["MTPLX_ALLOW_SWAP"] = "1"
        }
        return environment
    }

    /// Picker-level normalization of the Performance mode selection. The
    /// Settings picker, the persisted `scheduling_preset`, and the launch
    /// resolver all read the choice through this one function so a tag can
    /// never drift away from what gets saved (2026-09-03, issue #398).
    public static func schedulingPresetSelection(_ raw: String) -> String {
        switch raw
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "_", with: "-")
        {
        case "latency", "serial-latency":
            return "latency"
        case "throughput", "ar-batch-throughput":
            return "throughput"
        case "agent", "ar-batch-agent":
            return "agent"
        default:
            return "target-default"
        }
    }

    public static func hfMirrorEnvironment(_ rawEndpoint: String?) -> [String: String]? {
        guard let rawEndpoint else { return nil }
        let trimmed = rawEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              let url = URL(string: trimmed),
              let scheme = url.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              let host = url.host, !host.isEmpty
        else {
            return nil
        }
        if host.lowercased() == "huggingface.co" {
            return nil
        }
        return [
            "HF_ENDPOINT": trimmed,
            "HF_TOKEN": "",
            "HUGGING_FACE_HUB_TOKEN": "",
        ]
    }

    /// Early V1 builds wrote picker values the engine never accepted
    /// ("auto", "sustained-max"). "sustained-max" meant sustained plus
    /// pinned fans, so the fan intent survives the profile rewrite.
    public mutating func sanitizeLaunchCriticalFields() {
        normalizeModelDirectories()
        let profileValue = profile.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if profileValue == "sustained-max" || profileValue == "sustained_max" {
            fanMode = MTPLXFanMode.max.rawValue
            pinFansAtMaxOnStart = true
        }
        // "auto" persists as-is (the launch omits --profile so the engine
        // resolves per model); unknown strings normalize to "auto" too -
        // never to a concrete profile the user did not pick.
        profile = Self.persistedProfiles.contains(profileValue)
            ? profileValue
            : "auto"
        generationMode = Self.launchableGenerationMode(generationMode)
        // One-shot migration (2026-07-03, turbo release): a persisted
        // "sustained" predating the Auto option was never a choice - it
        // was the field's default. Migrate it to "auto" once so the
        // recommended per-model profile (turbo for the 27Bs) applies;
        // any profile picked after this keeps winning forever.
        if !profileLegacyDefaultMigrated {
            if profile == "sustained" {
                profile = "auto"
            }
            profileLegacyDefaultMigrated = true
        }
        // One-shot migration (2026-07-03): 250 ms stream snapshots alias
        // against 8-bit verify steps (200-300 ms late in generation) -
        // the founder's freeze-then-vomit stutter. 100 ms is the new
        // default; a cadence chosen after this migration sticks.
        if !streamCadenceMigrated {
            if streamSnapshotIntervalMs == 250 {
                streamSnapshotIntervalMs = 100
            }
            streamCadenceMigrated = true
        }
        // Legacy sampler migration (2026-07-02): before the 27B launch
        // family existed, its sampler fell through to the CLI default
        // (1.0/0.95/20) and the app persisted that effective triple back
        // to settings, which then overrode any later per-model preset.
        // The exact untouched triple is a fingerprint of "never chosen",
        // so it yields back to preset authority (Qwen3.6 thinking spec
        // is 0.6/0.95/20 - founder-confirmed). Any other combination is
        // treated as a deliberate user choice and preserved.
        if !samplerLegacyTripleMigrated {
            if temperature == 1.0, topP == 0.95, topK == 20 {
                temperature = nil
                topP = nil
                topK = nil
            }
            samplerLegacyTripleMigrated = true
        }
        // Prefill-chunk migration (2026-09-23): the inference panel showed
        // 2,048 when nothing was stored and put that fallback into every
        // live-settings push, which the app then saved, so one temperature
        // change launched every later daemon with --prefill-chunk-tokens
        // 2048. That pins the model's forward chunk and skips the family's
        // own memory-gated width (4,096 rows for Flash-Next on M5, measured
        // faster). A stored 2,048 is the fingerprint of the fallback; it
        // yields back to the engine's choice once. A value chosen after
        // this migration sticks.
        if !prefillChunkFallbackMigrated {
            if prefillChunkTokens == 2048 {
                prefillChunkTokens = nil
            }
            prefillChunkFallbackMigrated = true
        }
        // One-shot migration (2026-12-08): earlier builds wrote `"auto"` as
        // the default n-gram table mode (which pins ~12 GB wired RAM on
        // high-RAM Macs). Move that legacy default once to `"ssd"` (Storage);
        // an `"auto"` chosen after this migration sticks.
        if !ngramTableDefaultMigrated {
            if MTPLXNgramTableMode.normalized(ngramTableMode) == .auto {
                ngramTableMode = MTPLXNgramTableMode.ssd.rawValue
            }
            ngramTableDefaultMigrated = true
        }
        // Retired experimental cohorts toggle (hidden from Settings UI):
        // always clear any persisted `true` so users cannot remain trapped
        // emitting `--experimental-mtp-cohorts`.
        experimentalMTPCohorts = false
        // Overdrive was removed from the Mac app UI: normalize any legacy
        // Overdrive state to Max Fans with overdriveMode = .off.
        if MTPLXFanMode.namesRetiredOverdriveTier(fanMode) || overdriveMode.isEnabled {
            fanMode = MTPLXFanMode.max.rawValue
            pinFansAtMaxOnStart = true
        }
        overdriveMode = .off
    }

    public mutating func applySchedulingPreset(_ raw: String) {
        let normalized = Self.normalizedSchedulingPreset(
            raw,
            schedulerMode: schedulerMode,
            batchingPreset: batchingPreset,
            inferLegacyModePair: false
        )
        schedulingPreset = normalized
        switch normalized {
        case "latency":
            schedulerMode = "serial"
            batchingPreset = "latency"
        case "throughput":
            schedulerMode = "ar_batch"
            batchingPreset = "throughput"
        case "agent":
            schedulerMode = "ar_batch"
            batchingPreset = "agent"
        default:
            schedulerMode = "serial"
            batchingPreset = "latency"
        }
        maxActiveRequests = nil
        decodeBatchMax = nil
        batchWaitMs = nil
    }

    public func compatibleContextWindowOverride() -> Int? {
        compatibleContextWindowOverride(modelFamily: MTPLXModelOption.modelFamily(for: model))
    }

    /// `compatibleContextWindowOverride()` for a caller that already holds
    /// `MTPLXModelOption.modelFamily(for: model)`. Resolving the family can
    /// read the model's metadata files from disk, and the Settings popover
    /// asks on every render and slider step.
    public func compatibleContextWindowOverride(modelFamily family: String) -> Int? {
        guard let raw = contextWindow, raw > 0 else { return nil }
        if let storedFamily = contextWindowModelFamily {
            guard MTPLXModelOption.settingsFamiliesCompatible(
                stored: storedFamily,
                current: family
            ) else { return nil }
        } else if !MTPLXModelOption.supportsTune(family: family) {
            return nil
        }
        // The checkpoint's own declared window wins over the family table:
        // a Qwen4 pack that ships 1M must not be clamped to the table's
        // 256k default on the way to the server.
        let maximum = MTPLXModelOption.maxContextWindow(for: model, family: family)
        let snapped = Int((Double(raw) / 1024.0).rounded()) * 1024
        return max(4_096, min(maximum, snapped))
    }

    public func compatibleTunedDepth() -> Int? {
        compatibleTunedDepth(modelFamily: MTPLXModelOption.modelFamily(for: model))
    }

    /// `compatibleTunedDepth()` for a caller that already holds
    /// `MTPLXModelOption.modelFamily(for: model)` (no metadata read).
    public func compatibleTunedDepth(modelFamily family: String) -> Int? {
        guard MTPLXModelOption.supportsTune(family: family) else {
            return nil
        }
        return compatibleTunedControlValue(controlField: "depth", modelFamily: family)
    }

    public func compatibleTunedControlValue(controlField: String) -> Int? {
        compatibleTunedControlValue(
            controlField: controlField,
            modelFamily: MTPLXModelOption.modelFamily(for: model)
        )
    }

    /// `compatibleTunedControlValue(controlField:)` for a caller that
    /// already holds `MTPLXModelOption.modelFamily(for: model)`.
    public func compatibleTunedControlValue(controlField: String, modelFamily family: String) -> Int? {
        let requestedField = controlField.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !requestedField.isEmpty else { return nil }
        if let record = tunedControlRecordForCurrentModel(),
           record.schemaVersion == 1,
           record.controlField == requestedField,
           record.modelFamily == family,
           (scopedTuneRecordMatchesCurrentModel(record) || MTPLXModelOption.modelsMatch(record.modelID, model)),
           Self.tunedControlValueIsValid(record.controlValue, family: family, controlField: requestedField)
        {
            return record.controlValue
        }
        // A tuned record that belongs to a DIFFERENT model means the
        // legacy lastTunedDepth is that model's residue too - a 35B
        // onboarding tune must not leak into a 27B launch and pull the
        // release model off its contract depth (QA-107).
        if let record = tunedControlRecordForCurrentModel(),
           !scopedTuneRecordMatchesCurrentModel(record),
           !MTPLXModelOption.modelsMatch(record.modelID, model)
        {
            return nil
        }
        guard requestedField == "depth",
              MTPLXModelOption.supportsTune(family: family),
              let raw = lastTunedDepth,
              (1...3).contains(raw)
        else {
            return nil
        }
        return raw
    }

    public mutating func saveTuneResult(
        modelPath: String,
        repoID: String?,
        family: String,
        result: TuneResult,
        tunedAt: Date = Date()
    ) {
        saveTunedControl(
            modelPath: modelPath,
            repoID: repoID,
            family: family,
            controlValue: Self.preferredMTPControlValue(family: family, result: result),
            tunedAt: tunedAt
        )
    }

    public mutating func saveSafeTunedDefault(
        modelPath: String,
        repoID: String?,
        family: String,
        tunedAt: Date = Date()
    ) {
        saveTunedControl(
            modelPath: modelPath,
            repoID: repoID,
            family: family,
            controlValue: Self.safeMTPControlValue(for: family),
            tunedAt: tunedAt
        )
    }

    private mutating func saveTunedControl(
        modelPath: String,
        repoID: String?,
        family: String,
        controlValue: Int,
        tunedAt: Date
    ) {
        let controlField = Self.forgeTuneControlField(for: family)
        guard Self.tunedControlValueIsValid(controlValue, family: family, controlField: controlField) else {
            return
        }
        let candidates = TuneCandidate.candidates(forFamily: family).map(\.displayLabel)
        let record = TunedControlRecord(
            modelID: modelPath,
            modelFamily: family,
            backendID: Self.forgeBackendID(for: family),
            controlField: controlField,
            controlValue: controlValue,
            candidates: candidates.isEmpty ? Self.forgeTuneCandidates(for: family) : candidates,
            tunedAt: tunedAt
        )
        generationMode = "mtp"
        loadMTP = true
        liveSettingsModelFamily = family
        if controlField == "depth" {
            lastTunedDepth = controlValue
        } else {
            lastTunedDepth = nil
        }
        lastTunedAt = tunedAt
        tunedControlRecord = record
        for key in Self.tuneRecordKeys(modelPath: modelPath, repoID: repoID) {
            tunedControlRecordsByModel[key] = record
        }
    }

    private func tunedControlRecordForCurrentModel() -> TunedControlRecord? {
        for key in Self.tuneRecordKeys(modelPath: model, repoID: nil) {
            if let record = tunedControlRecordsByModel[key],
               MTPLXModelOption.modelsMatch(record.modelID, model) || key == Self.tuneRecordKey(model)
            {
                return record
            }
        }
        if let scoped = tunedControlRecordsByModel.values.first(where: {
            MTPLXModelOption.modelsMatch($0.modelID, model)
        }) {
            return scoped
        }
        return tunedControlRecord
    }

    private func scopedTuneRecordMatchesCurrentModel(_ record: TunedControlRecord) -> Bool {
        for key in Self.tuneRecordKeys(modelPath: model, repoID: nil) {
            if tunedControlRecordsByModel[key] == record {
                return true
            }
        }
        return false
    }

    private static func preferredMTPControlValue(family: String, result: TuneResult) -> Int {
        let controlField = forgeTuneControlField(for: family)
        if result.bestDepth > 0,
           tunedControlValueIsValid(result.bestDepth, family: family, controlField: controlField)
        {
            return result.bestDepth
        }
        if let bestMTP = result.allCandidates
            .filter({ $0.candidate != .ar })
            .filter({ tunedControlValueIsValid($0.candidate.controlValue, family: family, controlField: controlField) })
            .max(by: { $0.tokS < $1.tokS })
        {
            return bestMTP.candidate.controlValue
        }
        return safeMTPControlValue(for: family)
    }

    private static func safeMTPControlValue(for family: String) -> Int {
        family == "gemma4" ? 6 : 2
    }

    private static func tuneRecordKeys(modelPath: String, repoID: String?) -> [String] {
        var keys: [String] = []
        func append(_ raw: String?) {
            guard let raw else { return }
            let key = tuneRecordKey(raw)
            guard !key.isEmpty, !keys.contains(key) else { return }
            keys.append(key)
        }
        append(modelPath)
        append(NSString(string: modelPath).expandingTildeInPath)
        append(URL(fileURLWithPath: modelPath).lastPathComponent)
        append(repoID)
        if let repoID {
            append(repoID.replacingOccurrences(of: "/", with: "--"))
        }
        return keys
    }

    private static func tuneRecordKey(_ raw: String) -> String {
        raw.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "\\", with: "/")
    }

    private static func tunedControlValueIsValid(
        _ value: Int,
        family: String,
        controlField: String
    ) -> Bool {
        switch (family, controlField) {
        case ("qwen3_5", "depth"), ("qwen3_6", "depth"):
            return (1...3).contains(value)
        case ("qwen3_8", "depth"):
            // The artifact carries deeper training depths, but live serving
            // is safety-capped at D3 until the D4 daemon death is root-caused.
            return (1...3).contains(value)
        case ("gemma4", "draft_block_size"):
            return (2...8).contains(value)
        default:
            return false
        }
    }

    public func effectiveContextWindow(default defaultValue: Int) -> Int {
        compatibleContextWindowOverride()
            ?? min(MTPLXModelOption.maxContextWindow(for: model), max(4_096, defaultValue))
    }

    private static func normalizedSchedulingPreset(
        _ raw: String,
        schedulerMode: String,
        batchingPreset: String,
        inferLegacyModePair: Bool = true
    ) -> String {
        let normalized = raw
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "_", with: "-")
        switch normalized {
        case "target-default", "default", "auto", "":
            guard inferLegacyModePair else { return "target-default" }
            if schedulerMode == "ar_batch" && batchingPreset == "throughput" {
                return "throughput"
            }
            if schedulerMode == "ar_batch" && batchingPreset == "agent" {
                return "agent"
            }
            // Legacy settings files stored serial/latency even when the
            // user had never chosen a scheduling override. Treat that
            // pair as target-default unless the new explicit preset says
            // otherwise.
            return "target-default"
        default:
            // One table for the concrete tags, shared with the Settings
            // picker so a menu label can never drift from what is saved.
            return schedulingPresetSelection(normalized)
        }
    }
}

public struct DaemonCommand: Equatable, Sendable {
    public var executableURL: URL
    public var arguments: [String]
    public var environment: [String: String]
    /// Variables the child must start without, whatever the app's own
    /// process inherited. `environment` is merged over the app's
    /// environment at spawn, so leaving a key out of it does not unset it.
    public var unsetEnvironmentKeys: Set<String>

    public init(
        executableURL: URL,
        arguments: [String],
        environment: [String: String] = [:],
        unsetEnvironmentKeys: Set<String> = []
    ) {
        self.executableURL = executableURL
        self.arguments = arguments
        self.environment = environment
        self.unsetEnvironmentKeys = unsetEnvironmentKeys
    }

    /// The environment the spawned daemon sees: the command's variables over
    /// the inherited ones, less every key the command unsets.
    public func childEnvironment(inheriting inherited: [String: String]) -> [String: String] {
        var merged = inherited.merging(environment) { _, new in new }
        for key in unsetEnvironmentKeys {
            merged.removeValue(forKey: key)
        }
        return merged
    }
}

// MARK: - Secret redaction for logged or exported argv

extension DaemonCommand {
    /// Stand-in for a secret value in any logged or exported command line.
    public static let redactedValue = "<redacted>"

    /// Flag-name suffixes whose following value is a secret. `--api-key`
    /// is the one the daemon takes today; the suffix rule covers every
    /// future `*-key`, `*-token`, `*-secret` and `*-password` flag without
    /// another edit here. `--api-key-file` ends in `-file` and is a path,
    /// so it is deliberately not matched.
    private static let secretFlagSuffixes = ["-key", "-token", "-secret", "-password"]

    /// True when `argument` is a flag whose value must never be logged.
    /// Accepts both `--flag` and `--flag=value` spellings.
    public static func isSecretFlag(_ argument: String) -> Bool {
        guard argument.hasPrefix("-") else { return false }
        var name = argument.drop { $0 == "-" }.lowercased()
        if let equals = name.firstIndex(of: "=") {
            name = String(name[..<equals])
        }
        guard !name.isEmpty else { return false }
        return secretFlagSuffixes.contains { name.hasSuffix($0) }
    }

    /// `arguments` with every secret flag value replaced by
    /// `redactedValue`. Every other argument is returned unchanged, in
    /// order, so the result still reads as the command that ran.
    public static func redactingSecrets(in arguments: [String]) -> [String] {
        var redacted: [String] = []
        redacted.reserveCapacity(arguments.count)
        var maskNext = false
        for argument in arguments {
            if maskNext {
                redacted.append(redactedValue)
                maskNext = false
                continue
            }
            guard isSecretFlag(argument) else {
                redacted.append(argument)
                continue
            }
            if let equals = argument.firstIndex(of: "=") {
                redacted.append(String(argument[...equals]) + redactedValue)
            } else {
                redacted.append(argument)
                maskNext = true
            }
        }
        return redacted
    }

    /// The arguments as they may appear in logs, diagnostics, or bug
    /// reports.
    public var redactedArguments: [String] {
        Self.redactingSecrets(in: arguments)
    }

    /// The full command line with secrets masked. This is the only form
    /// of the command that may be written to a log store or exported.
    public var redactedCommandLine: String {
        ([executableURL.path] + redactedArguments).joined(separator: " ")
    }
}
