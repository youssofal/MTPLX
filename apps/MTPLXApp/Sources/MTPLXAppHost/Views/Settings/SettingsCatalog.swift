import SwiftUI
import MTPLXAppCore

// MARK: - Settings catalog
//
// Every setting the Settings page shows, in one place: which section and
// group it lives in, its label, its one-line help and extra search words.
// Rows read their label and caption from here, so search, the sidebar's
// match counts and what is on screen can never disagree. Changing a label
// here never touches a saved setting: the stored keys live in
// `MTPLXAppConfiguration`, `ThemeStore` and `LanguageStore`.

/// The Settings page's sections, in sidebar order.
enum SettingsSection: String, CaseIterable, Identifiable, Hashable, Sendable {
    case general
    case model
    case performance
    case memory
    case cache
    case clients
    case cooling
    case advanced

    var id: String { rawValue }

    var title: String {
        switch self {
        case .general: return tr("General")
        case .model: return tr("Model")
        case .performance: return tr("Performance")
        case .memory: return tr("Memory")
        case .cache: return tr("Cache")
        case .clients: return tr("Clients")
        case .cooling: return tr("Cooling")
        case .advanced: return tr("Advanced")
        }
    }

    var subtitle: String {
        switch self {
        case .general: return tr("How MTPLX looks and starts.")
        case .model: return tr("Which model MTPLX serves, how it runs, and where models are kept.")
        case .performance: return tr("How MTPLX handles several requests at once. Changes apply after a restart.")
        case .memory: return tr("How much of this Mac the engine may plan with. Restart required.")
        case .cache: return tr("Saved prompts, so the next turn starts without reading everything again.")
        case .clients: return tr("How Pi, Hermes, OpenCode and other apps reach MTPLX.")
        case .cooling: return tr("Fan behavior while MTPLX generates.")
        case .advanced: return tr("Rarely needed. Change these with care.")
        }
    }

    var systemImage: String {
        switch self {
        case .general: return "gearshape"
        case .model: return "shippingbox"
        case .performance: return "speedometer"
        case .memory: return "memorychip"
        case .cache: return "internaldrive"
        case .clients: return "point.3.connected.trianglepath.dotted"
        case .cooling: return "fan"
        case .advanced: return "wrench.and.screwdriver"
        }
    }

    var groups: [SettingsGroupID] {
        SettingsGroupID.allCases.filter { $0.section == self }
    }

    var items: [SettingsItem] {
        SettingsItem.allCases.filter { $0.group.section == self && $0.isOffered }
    }
}

/// The titled groups inside each section, in page order.
enum SettingsGroupID: String, CaseIterable, Hashable, Sendable {
    case appearance, chat, startup, info
    case modelMode, modelIdentity, modelFolders, downloads, advancedModel
    case requests, batching
    case memoryLimits
    case ramCache, ssdCache, cacheReset
    case connection, openIn, agents
    case fans
    case engine, retrieval, diagnostics, webDashboard

    var section: SettingsSection {
        switch self {
        case .appearance, .chat, .startup, .info: return .general
        case .modelMode, .modelIdentity, .modelFolders, .downloads, .advancedModel: return .model
        case .requests, .batching: return .performance
        case .memoryLimits: return .memory
        case .ramCache, .ssdCache, .cacheReset: return .cache
        case .connection, .openIn, .agents: return .clients
        case .fans: return .cooling
        case .engine, .retrieval, .diagnostics, .webDashboard: return .advanced
        }
    }

    var title: String {
        switch self {
        case .appearance: return tr("Interface")
        case .chat: return tr("Chat")
        case .startup: return tr("Startup")
        case .info: return tr("Info")
        case .modelMode: return tr("How it runs")
        case .modelIdentity: return tr("Serving")
        case .modelFolders: return tr("Model libraries")
        case .downloads: return tr("Downloads")
        case .advancedModel: return tr("Advanced Settings")
        case .requests: return tr("Requests")
        case .batching: return tr("Batching")
        case .memoryLimits: return tr("Limits")
        case .ramCache: return tr("Memory Cache (RAM)")
        case .ssdCache: return tr("Persistent Cache (SSD)")
        case .cacheReset: return tr("Reset")
        case .connection: return tr("Connection")
        case .openIn: return tr("Where clients open")
        case .agents: return tr("Agents")
        case .fans: return tr("Fans")
        case .engine: return tr("Engine")
        case .retrieval: return tr("Retrieval endpoints")
        case .diagnostics: return tr("Diagnostics")
        case .webDashboard: return tr("Web dashboard")
        }
    }

    var items: [SettingsItem] {
        SettingsItem.allCases.filter { $0.group == self && $0.isOffered }
    }
}

/// One setting (or one read-only line) on the Settings page.
enum SettingsItem: String, CaseIterable, Hashable, Sendable {
    // General
    case appearance, language, speedRecordSound, menuBarItem
    case chatSystemPrompt
    case launchOnOpen, autoRestart
    case about
    // Model
    case computeMode, fasterDrafter, ngramTable, memoryLimit
    case model, contextWindow
    case modelFolders
    case downloadMirror
    case advancedControls
    case speculation, draftDepth, adaptiveDepth, attentionQuant, kvQuantization
    case ngramPrewarm, profile
    // Performance
    case schedulingMode, concurrencyCap
    case decodeBatchMax, admissionWindow, mtpCohorts
    // Memory
    case allowSwap
    // Cache
    case ramPolicy, ramBlockPrefix, ramMaxEntries, ramTotalCap, ramPerSessionCap
    case ssdPolicy, ssdFolder, ssdMaxSize, ssdMinPrompt
    case clearCache
    // Clients
    case hostPort, apiKey, webDashboard
    case webDashboardPort, webDashboardLan
    case piOpensIn, openCodeOpensIn, hermesOpensIn, claudeCodeOpensIn, codexOpensIn, deepseekHarnessOpensIn
    case agentWorkspace
    case hermes
    // Cooling
    case fanMode, thermalPolling
    // Advanced
    case executablePath, streamCadence, stallWatchdog
    case embeddingModels, rerankerModels, retrievalIdle, retrievalResident
    case logs, settingsFile

    /// Whether this release shows the setting: the opening of a client that arrives in MTPLX 3
    /// (`LaunchTarget.v3AgentClients`) and hidden no-op experimental switches stay out of Settings.
    var isOffered: Bool {
        switch self {
        case .claudeCodeOpensIn: return LaunchTarget.claudeCode.isOffered()
        case .codexOpensIn: return LaunchTarget.codex.isOffered()
        case .deepseekHarnessOpensIn: return LaunchTarget.deepseekHarness.isOffered()
        case .mtpCohorts: return false
        default: return true
        }
    }

    var group: SettingsGroupID {
        switch self {
        case .appearance, .language, .speedRecordSound, .menuBarItem: return .appearance
        case .chatSystemPrompt: return .chat
        case .launchOnOpen, .autoRestart: return .startup
        case .about: return .info
        case .computeMode, .fasterDrafter, .ngramTable, .memoryLimit: return .modelMode
        case .model, .contextWindow: return .modelIdentity
        case .modelFolders: return .modelFolders
        case .downloadMirror: return .downloads
        case .advancedControls, .speculation, .draftDepth, .adaptiveDepth, .attentionQuant,
             .kvQuantization, .ngramPrewarm, .profile:
            return .advancedModel
        case .schedulingMode, .concurrencyCap: return .requests
        case .decodeBatchMax, .admissionWindow, .mtpCohorts: return .batching
        case .allowSwap: return .memoryLimits
        case .ramPolicy, .ramBlockPrefix, .ramMaxEntries, .ramTotalCap, .ramPerSessionCap: return .ramCache
        case .ssdPolicy, .ssdFolder, .ssdMaxSize, .ssdMinPrompt: return .ssdCache
        case .clearCache: return .cacheReset
        case .hostPort, .apiKey: return .connection
        case .webDashboard, .webDashboardPort, .webDashboardLan: return .webDashboard
        case .piOpensIn, .openCodeOpensIn, .hermesOpensIn, .claudeCodeOpensIn, .codexOpensIn,
             .deepseekHarnessOpensIn:
            return .openIn
        case .agentWorkspace: return .agents
        case .hermes: return .agents
        case .fanMode, .thermalPolling: return .fans
        case .executablePath, .streamCadence, .stallWatchdog: return .engine
        case .embeddingModels, .rerankerModels, .retrievalIdle, .retrievalResident: return .retrieval
        case .logs, .settingsFile: return .diagnostics
        }
    }

    var section: SettingsSection { group.section }

    var label: String {
        switch self {
        case .appearance: return tr("Appearance")
        case .language: return tr("Language")
        case .speedRecordSound: return tr("Sound on new speed record")
        case .menuBarItem: return tr("Speed in the menu bar")
        case .chatSystemPrompt: return tr("System prompt")
        case .launchOnOpen: return tr("Start MTPLX when the app opens")
        case .autoRestart: return tr("Restart this session's MTPLX after a crash")
        case .about: return tr("About MTPLX")
        case .computeMode: return tr("Mode")
        case .fasterDrafter: return tr("Faster drafter")
        case .ngramTable: return tr("N-Gram Table")
        case .model: return tr("Model")
        case .contextWindow: return tr("Context window")
        case .modelFolders: return tr("Folders")
        case .advancedControls: return tr("Model controls")
        case .speculation: return tr("Speculation")
        case .draftDepth: return tr("Draft depth")
        case .adaptiveDepth: return tr("Adaptive depth")
        case .attentionQuant: return tr("Attention quant")
        case .kvQuantization: return tr("KV cache quant")
        case .ngramPrewarm: return tr("N-gram prewarm")
        case .profile: return tr("Engine profile")
        case .downloadMirror: return tr("HF download mirror")
        case .schedulingMode: return tr("Mode")
        case .concurrencyCap: return tr("Requests at once")
        case .decodeBatchMax: return tr("Answers per step")
        case .admissionWindow: return tr("Wait to group requests")
        case .mtpCohorts: return tr("Faster parallel requests (experimental)")
        case .memoryLimit: return tr("Memory limit")
        case .allowSwap: return tr("Allow swap")
        case .ramPolicy: return tr("Allocation policy")
        case .ramBlockPrefix: return tr("Block-prefix restore")
        case .ramMaxEntries: return tr("Max entries")
        case .ramTotalCap: return tr("Total RAM cap")
        case .ramPerSessionCap: return tr("Per-session cap")
        case .ssdPolicy: return tr("Policy")
        case .ssdFolder: return tr("Folder")
        case .ssdMaxSize: return tr("Max size")
        case .ssdMinPrompt: return tr("Save prompts ≥")
        case .clearCache: return tr("Clear prompt cache")
        case .hostPort: return tr("Host / Port")
        case .webDashboard: return tr("Keep web dashboard running")
        case .webDashboardPort: return tr("Port")
        case .webDashboardLan: return tr("Access from local network")
        case .apiKey: return tr("API key (optional)")
        case .piOpensIn: return tr("Pi")
        case .openCodeOpensIn: return tr("OpenCode")
        case .hermesOpensIn: return tr("Hermes")
        case .claudeCodeOpensIn: return tr("Claude Code")
        case .codexOpensIn: return tr("Codex")
        case .deepseekHarnessOpensIn: return tr("DeepSeek Harness")
        case .agentWorkspace: return tr("Agent workspace")
        case .hermes: return "Hermes"
        case .fanMode: return tr("Fan Mode")
        case .thermalPolling: return tr("Enable thermal polling")
        case .executablePath: return tr("Executable path")
        case .streamCadence: return tr("Stream cadence")
        case .stallWatchdog: return tr("Stall watchdog")
        case .embeddingModels: return tr("Embedding models")
        case .rerankerModels: return tr("Reranker models")
        case .retrievalIdle: return tr("Release when idle")
        case .retrievalResident: return tr("Models kept resident")
        case .logs: return tr("Logs")
        case .settingsFile: return tr("Settings file")
        }
    }

    /// The row's one line of help. A few rows replace it with text that
    /// depends on the Mac or the model (`SettingsRow.caption`).
    var caption: String? {
        switch self {
        case .appearance: return tr("Jet black, warm cream, or follow macOS.")
        case .language: return tr("The language MTPLX uses across the app. Changes apply immediately.")
        case .speedRecordSound: return tr("Plays a soft chime when your Mac hits a new top speed.")
        case .menuBarItem: return tr("Shows whether MTPLX is running and, while it answers, how fast. Click it for quick controls.")
        case .chatSystemPrompt: return tr("Prepended to built-in Chat turns. Leave empty to send no system message.")
        case .launchOnOpen: return tr("Otherwise you start MTPLX from the toolbar manually.")
        case .autoRestart: return tr("Applies to daemons launched after enabling this setting. Retries up to three times with backoff; Stop cancels pending retries.")
        case .about: return tr("Version, build and licenses.")
        case .computeMode: return tr("Default is exact. S-Mode is faster. Applies when MTPLX restarts.")
        // The row writes its own help from the drafter's state; this is
        // what search reads for a model that offers one.
        case .fasterDrafter: return tr("An optional add-on that drafts whole blocks on models that offer one. Downloads only the drafter; the model itself is not downloaded again.")
        case .ngramTable: return tr("Where this model keeps its n-gram table. Both are fast: RAM is quickest, Storage streams it from the SSD and saves memory.")
        case .model: return tr("Path or Hugging Face id of the model MTPLX serves. The model menu in the top bar sets it for you.")
        case .contextWindow: return tr("Empty serves the largest window this Mac fits.")
        case .advancedControls: return tr("Simple uses the engine's own choices. Advanced applies the settings below.")
        case .speculation: return tr("How the engine drafts tokens ahead of the model.")
        case .draftDepth: return tr("How many tokens are drafted per step. Auto keeps the depth measured for this model.")
        case .adaptiveDepth: return tr("Stops a draft early when the next token is unlikely to be accepted. Off drafts to the full depth every cycle.")
        case .attentionQuant: return tr("The width attention verification runs at. Auto is exact on Default.")
        case .kvQuantization: return nil
        case .ngramPrewarm: return tr("How much of the n-gram table is read ahead when the model loads.")
        case .profile: return tr("Auto picks the recommended profile for the selected model.")
        case .modelFolders: return tr("Downloads and Forge write to the primary folder. Additional folders are searched in order.")
        case .downloadMirror: return tr("Hugging Face endpoint for model downloads. Your HF token is never sent to a mirror.")
        case .schedulingMode: return tr("Auto picks a mode for each app. Choose one to use it everywhere.")
        case .concurrencyCap: return tr("The most requests that run together in the side-by-side modes. The rest wait their turn.")
        case .decodeBatchMax: return tr("How many answers share each GPU step when several requests run together. More serves more clients in total, each a little slower. Same modes as above; not used by Flash-Next.")
        case .admissionWindow: return tr("How long a new request waits for others so they can start together. 0 starts at once; any wait adds to that request's first token. Same modes as above; not used by Flash-Next.")
        case .mtpCohorts: return tr("A switch for a feature still in testing. In this version it changes nothing on any model; leave it off.")
        case .memoryLimit: return tr("The most memory this model may use. Auto takes about three quarters of this Mac's.")
        case .allowSwap: return tr("Serve contexts larger than what fits in memory. macOS pages to SSD, so speed drops sharply, but long sessions stop being refused.")
        case .ramPolicy: return tr("Target default uses the memory the model leaves free; bounded uses the limits below.")
        case .ramBlockPrefix: return tr("Restore a shared prompt prefix and prefill only the changed suffix.")
        case .ramMaxEntries: return tr("Number of warm prefixes allowed to stay in RAM.")
        case .ramTotalCap: return tr("Auto uses the memory the model leaves free and gives it back when chats need it. Old prompts are evicted past the cap.")
        case .ramPerSessionCap: return tr("Maximum RAM cache held by one conversation. Auto keeps it at half to 2/3 of the total cap.")
        case .ssdPolicy: return nil
        case .ssdFolder: return tr("Defaults to ~/.mtplx/session-bank when blank.")
        case .ssdMaxSize: return tr("Auto scales with your Mac's RAM tier (16 GB to 100 GB). Old entries are evicted to stay under the cap.")
        case .ssdMinPrompt: return tr("Prompts shorter than this are not saved to SSD.")
        case .clearCache: return tr("Clears every saved prompt cache. Running requests are not affected.")
        case .hostPort: return tr("Where clients reach MTPLX on this Mac.")
        case .webDashboard: return tr("Runs the web panel as its own process so it survives engine restarts.")
        case .webDashboardPort: return tr("The address the web panel listens on, separate from the model's port.")
        case .webDashboardLan: return tr("Lets other devices on the local network reach the panel. The model stays on this Mac.")
        case .apiKey: return tr("When set, clients must send this key.")
        case .piOpensIn: return tr("Pi runs in the terminal you pick.")
        case .openCodeOpensIn: return tr("OpenCode Desktop, or OpenCode in the terminal you pick.")
        case .hermesOpensIn: return tr("Hermes Desktop, or Hermes in the terminal you pick.")
        case .claudeCodeOpensIn: return tr("Claude Code runs in the terminal you pick.")
        case .codexOpensIn: return tr("MTPLX's own copy of the Codex app, with its own history, or Codex in the terminal you pick.")
        case .deepseekHarnessOpensIn: return tr("DeepSeek Harness in your browser, or started from the terminal you pick so you can watch its log. Telemetry is off either way.")
        case .agentWorkspace: return tr("Pi and Hermes terminal tools start in this folder.")
        case .hermes: return tr("Agent handoff, tools, and gateway state.")
        case .fanMode: return tr("Default uses Apple's curve. Smart boosts during requests. Max pins verified fans.")
        case .thermalPolling: return tr("Required to verify fan ramp before benchmarks.")
        case .executablePath: return tr("Blank uses the engine that comes with the app.")
        case .streamCadence: return nil
        case .stallWatchdog: return tr("Seconds a stalled response waits before it is cancelled. 0 turns this off.")
        case .embeddingModels: return tr("One per line: a Hugging Face id or local path, optionally REF=served-id. Serves /v1/embeddings.")
        case .rerankerModels: return tr("Serves /v1/rerank. Listing the same reference here and above loads one copy of the weights for both roles.")
        case .retrievalIdle: return tr("Minutes of inactivity before retrieval weights are unloaded. 0 keeps them resident; they reload on the next request.")
        case .retrievalResident: return tr("Retrieval models load on first request. Beyond this count the least recently used one is unloaded.")
        case .logs: return tr("Engine and app logs for this session.")
        case .settingsFile: return tr("Where these settings are saved.")
        }
    }

    /// Words a user may type that are not in the label or caption: units,
    /// abbreviations, the names other apps use for the same thing.
    var keywords: [String] {
        switch self {
        case .appearance: return ["dark", "light", "theme"]
        case .language: return ["locale"]
        case .speedRecordSound: return ["chime", "audio"]
        case .menuBarItem: return ["menu bar", "status", "tok/s", "tray", "menubar"]
        case .chatSystemPrompt: return ["system", "prompt", "chat", "instructions", "persona"]
        case .launchOnOpen: return ["auto", "launch", "open"]
        case .autoRestart: return ["crash", "recover"]
        case .about: return ["version"]
        case .computeMode: return ["s-mode", "smode", "default", "compute", "lossless", "exact", "speed", "quality", "faster"]
        case .fasterDrafter: return ["drafter", "dflash", "block drafter", "s-mode", "smode", "download", "upgrade", "speed", "faster"]
        case .ngramTable: return ["ngram", "n-gram", "table", "ram", "storage", "ssd", "memory", "35b", "flash-next"]
        case .model: return ["path", "huggingface", "hf"]
        case .contextWindow: return ["context", "tokens", "length"]
        case .advancedControls: return ["advanced", "simple", "overrides", "expert"]
        case .speculation: return ["mtp", "draft", "block drafter", "speculative", "baseline", "ar"]
        case .draftDepth: return ["depth", "draft", "mtp", "heads"]
        case .adaptiveDepth: return ["adaptive", "depth", "expected value", "policy"]
        case .attentionQuant: return ["attention", "quant", "hc", "q8", "q4", "exact"]
        case .kvQuantization: return ["kv", "q8", "q4", "int8", "cache", "quantization"]
        case .ngramPrewarm: return ["ngram", "n-gram", "prewarm", "warm", "load"]
        case .profile: return ["profile", "turbo", "sustained", "burst"]
        case .modelFolders: return ["folder", "ssd", "drive", "external", "directory", "library"]
        case .downloadMirror: return ["hf", "huggingface", "endpoint", "mirror"]
        case .schedulingMode: return ["scheduler", "latency", "throughput", "agent"]
        case .concurrencyCap: return ["parallel", "concurrency", "requests", "cap", "max active"]
        case .decodeBatchMax: return ["batch", "decode", "batch max"]
        case .admissionWindow: return ["batch", "wait", "ms", "admission", "window"]
        case .mtpCohorts: return ["mtp", "batch", "experimental", "cohorts"]
        case .memoryLimit: return ["ram", "gb", "limit", "ssd", "offload"]
        case .allowSwap: return ["swap", "ssd", "pager"]
        case .ramPolicy, .ramBlockPrefix, .ramMaxEntries, .ramTotalCap, .ramPerSessionCap:
            return ["ram", "sessionbank", "cache", "prefix"]
        case .ssdPolicy, .ssdFolder, .ssdMaxSize, .ssdMinPrompt:
            return ["ssd", "disk", "session-bank", "cache", "persistent"]
        case .clearCache: return ["clear", "delete", "reset", "cache"]
        case .hostPort: return ["port", "host", "lan", "localhost", "127.0.0.1", "url"]
        case .webDashboard: return ["dashboard", "web", "panel"]
        case .webDashboardPort: return ["port", "web", "panel", "8001"]
        case .webDashboardLan: return ["lan", "network", "local", "wifi", "share"]
        case .apiKey: return ["key", "token", "auth", "password"]
        case .piOpensIn, .openCodeOpensIn, .hermesOpensIn, .claudeCodeOpensIn, .codexOpensIn:
            return ["terminal", "open in", "ghostty", "iterm", "warp", "desktop", "app"]
        case .deepseekHarnessOpensIn:
            return ["terminal", "open in", "browser", "web", "dsh", "deepseek", "telemetry"]
        case .agentWorkspace: return ["pi", "hermes", "folder", "project"]
        case .hermes: return ["gateway", "agent", "tools"]
        case .fanMode: return ["fan", "max", "smart", "thermal", "cooling", "heat"]
        case .thermalPolling: return ["fan", "rpm", "thermal", "monitor"]
        case .executablePath: return ["cli", "binary", "path"]
        case .streamCadence: return ["refresh", "interval", "ms", "dashboard"]
        case .stallWatchdog: return ["timeout", "stall", "cancel"]
        case .embeddingModels: return ["embeddings", "rag"]
        case .rerankerModels: return ["rerank", "rag"]
        case .retrievalIdle, .retrievalResident: return ["retrieval", "embeddings", "rerank"]
        case .logs: return ["log", "debug"]
        case .settingsFile: return ["json", "file", "path"]
        }
    }

    /// Rows that appear only once this item is set a certain way: the RAM
    /// and SSD cache limits show under a non-default policy. Search shows
    /// the policy row for a match in any of them, so a search for "ssd size"
    /// lands on the control that reveals the row, not on an empty group.
    var reveals: [SettingsItem] {
        switch self {
        case .ramPolicy: return [.ramBlockPrefix, .ramMaxEntries, .ramTotalCap, .ramPerSessionCap]
        case .ssdPolicy: return [.ssdFolder, .ssdMaxSize, .ssdMinPrompt]
        // The switch that opens Advanced Settings shows for a search that
        // matches any row behind it.
        case .advancedControls:
            return [.speculation, .draftDepth, .adaptiveDepth, .attentionQuant, .kvQuantization,
                    .ngramPrewarm, .profile]
        default: return []
        }
    }

    /// Everything search reads for this item, in the current language.
    var searchText: [String] {
        [label, caption ?? "", group.title, section.title] + keywords
    }
}

// MARK: - Search

/// The query typed into the Settings search field. A row shows when every
/// word of the query appears somewhere in its label, help, group, section
/// or keywords.
struct SettingsSearch: Equatable, Sendable {
    var query: String = ""

    private var words: [String] {
        query
            .split(whereSeparator: \.isWhitespace)
            .map(String.init)
            .filter { !$0.isEmpty }
    }

    var isActive: Bool { !words.isEmpty }

    func matches(_ item: SettingsItem) -> Bool {
        let words = words
        guard !words.isEmpty else { return true }
        return ([item] + item.reveals).contains { candidate in
            let haystack = candidate.searchText
            return words.allSatisfy { word in
                haystack.contains { $0.localizedStandardContains(word) }
            }
        }
    }

    func matches(_ group: SettingsGroupID) -> Bool {
        !isActive || group.items.contains(where: matches)
    }

    /// Whether the sidebar lists this section: every section without a
    /// query, only the sections with a matching row during a search.
    func hasMatches(_ section: SettingsSection) -> Bool {
        !isActive || section.items.contains(where: matches)
    }
}

private struct SettingsSearchKey: EnvironmentKey {
    static let defaultValue = SettingsSearch()
}

extension EnvironmentValues {
    var settingsSearch: SettingsSearch {
        get { self[SettingsSearchKey.self] }
        set { self[SettingsSearchKey.self] = newValue }
    }
}
