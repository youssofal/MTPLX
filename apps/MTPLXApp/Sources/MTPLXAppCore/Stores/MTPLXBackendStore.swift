import Combine
import Foundation
#if canImport(AppKit)
import AppKit
#endif

public enum PendingModelDownloadLaunchAction: String, Equatable, Sendable {
    case start
    case restart
}

/// What the last app-launched daemon actually got on its command line for
/// scheduling, plus the Settings selection that produced it.
///
/// Issue #398: the app logged only `app_stop_all_invoked` around a restart,
/// so "my pick never reached the daemon" and "my pick ran and the UI forgot
/// it" were indistinguishable from the outside. Recording the flags read
/// back out of the built argv makes the answer readable in the app's own
/// log pane and in the AIME diagnostics file, and it gives Settings a true
/// "running now" value to compare the picker against.
public struct DaemonLaunchScheduling: Equatable, Sendable {
    public var schedulerMode: String
    public var batchingPreset: String
    /// Normalized Performance picker selection at launch time.
    public var selectedPreset: String
    /// `mtplx start <target>` surface, or "none" for a bare serve.
    public var target: String

    public init(
        schedulerMode: String,
        batchingPreset: String,
        selectedPreset: String,
        target: String
    ) {
        self.schedulerMode = schedulerMode
        self.batchingPreset = batchingPreset
        self.selectedPreset = selectedPreset
        self.target = target
    }
}

public struct PendingModelDownload: Identifiable, Equatable, Sendable {
    public var id: String
    public var repoID: String
    public var displayName: String
    public var shortName: String
    public var target: LaunchTarget?
    public var launchAction: PendingModelDownloadLaunchAction
    public var totalBytes: Int64?
    public var destinationPath: String
    /// Immutable write root captured when the operation is presented.
    public var cacheRoot: String

    public init(
        repoID: String,
        displayName: String,
        shortName: String,
        target: LaunchTarget?,
        launchAction: PendingModelDownloadLaunchAction,
        totalBytes: Int64?,
        destinationPath: String,
        cacheRoot: String? = nil
    ) {
        let resolvedRoot = cacheRoot
            ?? URL(fileURLWithPath: destinationPath).deletingLastPathComponent().path
        self.id = "\(repoID)|\(resolvedRoot)|\(target?.rawValue ?? "default")|\(launchAction.rawValue)"
        self.repoID = repoID
        self.displayName = displayName
        self.shortName = shortName
        self.target = target
        self.launchAction = launchAction
        self.totalBytes = totalBytes
        self.destinationPath = destinationPath
        self.cacheRoot = resolvedRoot
    }
}

public struct PendingModelTune: Identifiable, Equatable, Sendable {
    public var id: String
    public var repoID: String
    public var installedPath: String
    public var displayName: String
    public var shortName: String
    public var modelFamily: String
    public var target: LaunchTarget?
    public var launchAction: PendingModelDownloadLaunchAction
    public var candidates: [TuneCandidate]

    public init(
        repoID: String,
        installedPath: String,
        displayName: String,
        shortName: String,
        modelFamily: String,
        target: LaunchTarget?,
        launchAction: PendingModelDownloadLaunchAction,
        candidates: [TuneCandidate]
    ) {
        self.id = "\(repoID)|\(installedPath)|\(launchAction.rawValue)"
        self.repoID = repoID
        self.installedPath = installedPath
        self.displayName = displayName
        self.shortName = shortName
        self.modelFamily = modelFamily
        self.target = target
        self.launchAction = launchAction
        self.candidates = candidates
    }
}

public enum BenchmarkDaemonReadinessError: Error, Equatable, LocalizedError {
    case modelDownloadRequired(String)
    case startupFailed(String)
    case unreachable(URL)

    public var errorDescription: String? {
        switch self {
        case .modelDownloadRequired(let model):
            return tr("Download %@ before running the benchmark.", model)
        case .startupFailed(let reason):
            return tr("Couldn't start MTPLX for the benchmark: %@", reason)
        case .unreachable(let url):
            return tr("Can't reach MTPLX at %@.", url.absoluteString)
        }
    }
}

public enum CachedModelRemovalError: Error, Equatable, LocalizedError {
    case selectedModel
    case servedByRunningDaemon
    case transferInProgress
    case outsideManagedCache

    public var errorDescription: String? {
        switch self {
        case .selectedModel:
            return tr("Switch to another model before removing this download.")
        case .servedByRunningDaemon:
            return tr("MTPLX is running this model. Switch models or stop MTPLX first.")
        case .transferInProgress:
            return tr("Wait for the current model download or update to finish.")
        case .outsideManagedCache:
            return tr("This model is outside the MTPLX download folder and was left untouched.")
        }
    }
}

public enum ModelSwitchError: Error, Equatable, LocalizedError, CustomStringConvertible, Sendable {
    case startupFailed(String)

    public var description: String {
        switch self {
        case .startupFailed(let message):
            return message
        }
    }

    public var errorDescription: String? { description }
}

public struct ClientHandoffNotice: Equatable, Sendable {
    public let target: LaunchTarget
    public let status: String
    public let detail: String
    public let isWarning: Bool
    /// The client's window is on its way, and nothing has gone wrong.
    public var isOpening = false

    public static func opening(_ target: LaunchTarget) -> ClientHandoffNotice {
        ClientHandoffNotice(
            target: target,
            status: tr("Opening %@…", target.title),
            detail: tr("The model is ready. On a busy Mac a new window can take a while."),
            isWarning: false,
            isOpening: true
        )
    }

    public static func openCode(result: OpenCodeDesktopResult) -> ClientHandoffNotice {
        let status: String
        let detail: String
        let isWarning: Bool

        switch result.action {
        case .unavailable:
            status = tr("Needs OpenCode Desktop")
            detail = tr("MTPLX is running, but OpenCode Desktop was not found at /Applications/OpenCode.app.")
            isWarning = true
        case .opened:
            status = tr("OpenCode opened")
            detail = result.detail
            isWarning = false
        case .relaunched:
            status = tr("OpenCode reloaded")
            detail = result.detail
            isWarning = false
        case .focused:
            status = tr("OpenCode focused")
            detail = result.detail
            isWarning = false
        }

        return ClientHandoffNotice(
            target: .openCode,
            status: status,
            detail: detail,
            isWarning: isWarning
        )
    }

    public static func pi(result: PiLaunchResult) -> ClientHandoffNotice? {
        if result.action == .launched && !result.launchedProcessIDs.isEmpty {
            return nil
        }
        let detail = result.action == .unavailable
            ? result.detail
            : tr("MTPLX opened Terminal, but no Pi agent process was detected. Install Pi, then pick Pi again.")
        return ClientHandoffNotice(
            target: .pi,
            status: result.action == .unavailable ? tr("%@ did not start", "Pi") : tr("Pi not detected"),
            detail: detail,
            isWarning: true
        )
    }

    public static func hermes(result: HermesLaunchResult) -> ClientHandoffNotice? {
        guard result.action == .unavailable else { return nil }
        return ClientHandoffNotice(
            target: .hermes,
            status: tr("%@ did not start", "Hermes"),
            detail: result.detail,
            isWarning: true
        )
    }

    /// Claude Code and Codex: a notice only when the client did not start.
    public static func agentCLI(result: AgentCLILaunchResult) -> ClientHandoffNotice? {
        guard result.action == .unavailable else { return nil }
        return ClientHandoffNotice(
            target: result.client.target,
            status: tr("%@ did not start", result.client.displayName),
            detail: result.detail,
            isWarning: true
        )
    }
}

@MainActor
public final class MTPLXBackendStore: ObservableObject {
    @Published public private(set) var daemonState: DaemonState = .stopped
    @Published public private(set) var daemonRestartStatus: DaemonRestartStatus = .idle
    @Published public private(set) var daemonRestartCount: Int = 0
    @Published public private(set) var daemonRestartEligibility: DaemonRestartEligibility = .noDaemon
    @Published public private(set) var connectionState: MetricsConnectionState = .idle
    @Published public private(set) var startupPhase: DaemonStartupPhase = .idle
    @Published public private(set) var health: HealthPayload?
    /// Seconds the running daemon has gone without answering /health while
    /// its process and port still look alive (issue #487): "busy", not dead.
    /// nil whenever the last probe was answered.
    @Published public private(set) var daemonUnresponsiveFor: TimeInterval?
    @Published public private(set) var capabilities: AppCapabilities?
    /// Stored on every snapshot, so its clock is always current. Announced
    /// only when something besides the engine's timestamp and uptime
    /// changed: those two differ in every snapshot, and an idle engine
    /// would otherwise wake every view once a second for nothing. An idle
    /// engine still announces itself every 15 seconds, for anything drawn
    /// from the snapshot's clock; the "12s ago" labels keep their own time
    /// (`AgeLabel`).
    public private(set) var snapshot: DashboardSnapshot? {
        willSet {
            let now = newValue?.ts ?? 0
            if now - announcedSnapshotTs >= 15 || !DashboardSnapshot.sameOffTheClock(snapshot, newValue) {
                announcedSnapshotTs = now
                objectWillChange.send()
            }
        }
    }
    private var announcedSnapshotTs: Double = 0
    @LiveTelemetryField public private(set) var latest: MetricsLatest?
    /// Most recent valid completed user turn (non-warmup, non-cancelled, non-error).
    @Published public private(set) var lastCompleted: MetricsLatest?
    @Published public private(set) var rolling: RollingMetrics?
    @Published public private(set) var inFlight: [InFlightRequest] = []
    @Published public private(set) var sessions: SessionsPayload?
    @Published public private(set) var sessionBank: SessionBank?
    @Published public private(set) var mem: MemSnapshot?
    @Published public private(set) var thermal: ThermalSnapshot?
    /// Memory governor telemetry (issue #305): macOS/allocator pressure
    /// level and the daemon's machine memory plan. 0 / nil until a
    /// governor-aware daemon reports.
    @Published public private(set) var memoryPressureLevel: Int = 0
    /// "macos" or "allocator" - which signal produced the level above.
    /// nil until a source-aware (2.10+) daemon reports.
    @Published public private(set) var memoryPressureSource: String?
    @Published public private(set) var memoryPlan: MemoryPlanStatus?
    /// Scheduling flags the most recent app-owned daemon launch carried
    /// (issue #398). nil until this app session has launched a daemon.
    @Published public private(set) var lastLaunchScheduling: DaemonLaunchScheduling?
    /// True when the guard's event ring shows caches actually shed within
    /// the recency window - the banner's "shedding" claim keys off this,
    /// never off the pressure level alone (a warning-level tick during a
    /// prefill spike sheds nothing: the guard is edge-triggered, defers
    /// while busy, and protects the active session).
    @Published public private(set) var memoryGuardRecentShed: Bool = false
    @Published public private(set) var settings: MutableSettings?
    @Published public private(set) var scheduler: DynamicObject?
    @Published public private(set) var prefillStatus: DynamicObject?
    @Published public private(set) var logs: [LogEntry] = []
    /// Current fan mode reported by the daemon. `nil`
    /// when no fan_mode endpoint has been called yet this session.
    @Published public private(set) var currentFanMode: String? = nil
    /// Set while Max is the saved choice and the running engine does not
    /// hold the fans: the fan helper is missing or lost its permission, so
    /// the model runs and macOS runs the fans. Nil once Max is held, another
    /// tier is chosen, or the engine stops.
    @Published public private(set) var fanModeApplyNotice: String? = nil
    /// True while `setUpFanControl` installs the fan helper.
    @Published public private(set) var settingUpFanControl = false
    /// Installs the fan helper. Injected by tests, which never touch fans.
    var fanControlSetup: (@Sendable () async -> FanControlSetupResult)?
    /// Last `/v1/mtplx/thermal/status` response - includes detection
    /// (whether thermalforge is installed) and the underlying fan
    /// summary. UI uses `detection.available` to decide whether to
    /// show the FanModeToggle at all.
    @Published public private(set) var thermalStatus: DynamicObject? = nil
    /// Recent prefill envelopes returned by `/v1/mtplx/prefill_history`.
    /// Surfaced in the Cache tab + LiveTab idle-prefill caption.
    @Published public private(set) var prefillHistory: PrefillHistoryPayload? = nil
    /// `/v1/models` list, populated lazily for the About sheet.
    @Published public private(set) var models: ModelsResponse? = nil
    /// Number of completed user requests we've actually observed since
    /// the current daemon started - via `.completed` SSE frames, or via
    /// a finished request's receipt arriving on the snapshot poller
    /// (`noteSnapshotCompletionEvidence`). The daemon's own
    /// `lifetime.requestsTotal` counts the model warm-up as a request
    /// (it does emit decode tokens), so we can't trust it to gate "is
    /// this a real user request?" - we count our own, and warmup-marked
    /// receipts never tick this.
    @Published public private(set) var observedCompletionCount: Int = 0
    /// Dedup key for snapshot-derived completion evidence (see
    /// `noteSnapshotCompletionEvidence`).
    private var snapshotCompletionFingerprint: String?
    /// Counted exactly, announced once: only whether it has left zero is
    /// shown (`hasObservedCurrentRunMetrics`), and a published counter woke
    /// every observer of the store on each progress frame.
    public private(set) var observedUserMetricEventCount: Int = 0 {
        willSet {
            if (observedUserMetricEventCount == 0) != (newValue == 0) {
                objectWillChange.send()
            }
        }
    }

    // MARK: Live telemetry gate
    //
    // The engine sends a progress frame ten times a second while it decodes.
    // Each one rewrites `latest`, `smoothedMetrics` and `headlineDecode`, and
    // as ordinary published fields each write woke everything that observes
    // the store: with Settings open, its projection rebuilt and compared the
    // whole configuration ten times a second for numbers it never shows,
    // on the main thread, beside the decode.
    //
    // Those three are `LiveTelemetryField`s. Their `$` publishers carry every
    // frame, so a reader that wants the stream subscribes to the field. The
    // store's own `objectWillChange` fires for a frame only while someone is
    // reading the fields: a read stamps the frame count, and a frame that
    // finds the last read more than `liveDemandFrameWindow` frames back is
    // applied in silence. A surface that shows the numbers reads them on
    // every pass, so it is never starved; one that does not is left asleep.
    // Snapshots, completions and resets always announce themselves, so a
    // silent value is at most one snapshot old to anyone who looks later,
    // and a read is answered from storage that is always current.
    static let liveDemandFrameWindow: UInt64 = 2
    private var liveFrameEpoch: UInt64 = 0
    private var liveReadEpoch: UInt64 = 0
    private var applyingMetricsEvent = false
    private var liveWritesAnnounce = true
    /// Progress frames applied without waking the store's observers.
    private(set) var silentProgressFrameCount = 0

    /// The latest progress frame for a reader that redraws on snapshots,
    /// not on frames. Reading `latest` itself asks for a wake-up on every
    /// frame; a reader that is always mounted (the window shell) would
    /// keep that demand open on every screen for as long as the engine runs.
    public var latestAtRest: MetricsLatest? { _latest.atRest }

    fileprivate func noteLiveTelemetryRead() {
        // The store's own event handling reads these fields to merge into
        // them. That is not someone looking.
        if !applyingMetricsEvent {
            liveReadEpoch = liveFrameEpoch
        }
    }

    fileprivate func liveTelemetryWillChange() {
        if liveWritesAnnounce {
            objectWillChange.send()
        }
    }

    /// Once per accepted progress frame: do its writes wake the observers?
    private func beginProgressFrame() {
        let watched = liveFrameEpoch &- liveReadEpoch <= Self.liveDemandFrameWindow
        liveFrameEpoch &+= 1
        liveWritesAnnounce = watched
        if !watched {
            silentProgressFrameCount += 1
        }
    }
    @Published public private(set) var piTerminalAgentRunning: Bool = false
    @Published public private(set) var piTerminalAgentProcessIDs: [Int] = []
    @Published public private(set) var piTerminalLaunchCommand: String?
    @Published public private(set) var piTerminalLaunchDetail: String?
    @Published public private(set) var clientHandoffNotice: ClientHandoffNotice?
    /// Banner shown while a launch runs on a fallback port because the
    /// configured one was occupied. Stays until the next user-initiated
    /// start; the fallback itself is never persisted (issue #503).
    @Published public private(set) var portFallbackNotice: String?
    /// Issue #503: the configured port while a launch runs on a fallback
    /// port. A relocated port used to be saved to settings, so one wedged
    /// daemon at one restart moved every client pinned to the configured
    /// port for good. Settings keep the configured port, every
    /// user-initiated start tries it again, and a save made meanwhile
    /// writes the configured port back unless the user changed the port on
    /// purpose (see `persistConfiguration`).
    private var activePortFallback: (configured: Int, fallback: Int)?
    /// The MTPLX server the next launch attaches to instead of loading the
    /// model a second time (found by the port preflight, used once).
    private var pendingAttach: (port: Int, health: HealthPayload)?
    /// The engine the app shows is an MTPLX server it did not start: one that
    /// already served this model when Start was pressed (`mtplx serve` in a
    /// terminal, a server another copy of the app runs). The app never stops
    /// or restarts it, never pushes launch settings into it and never drives
    /// or restores its fans. Cleared when the app launches a daemon of its
    /// own or Stop lets go of it.
    @Published public private(set) var attachedToOutsideServer = false
    /// Live-tab note about that server: that the app uses it instead of
    /// loading the model again, and after Stop, that it keeps running.
    @Published public private(set) var outsideServerNotice: String?
    /// Where an MTPLX server on this Mac usually listens besides the
    /// configured port: `mtplx serve`'s default and the ports `mtplx start`
    /// gives its clients; the CLI probes the same set before it loads a model.
    nonisolated static let runningServerProbePorts = [8000, 18083, 18084, 18085]
    /// Test seam: the ports probed besides the configured one.
    var runningServerProbePortsOverride: [Int]?
    /// One-line, dismissable banner shown when `settings.json` could not be
    /// read at launch and was set aside (see `loadPersistedSettings`).
    @Published public private(set) var settingsRecoveryNotice: SettingsRecoveryNotice?
    /// A configuration change (Settings, the model picker, Forge) that
    /// failed before its restart reached the running daemon, which keeps
    /// serving the previous configuration (#528). Shown as its own
    /// dismissable notice, so the engine's badge keeps telling the truth
    /// about the engine. Cleared by the next change, a start request or
    /// Dismiss.
    @Published public private(set) var configurationChangeFailure: String?
    /// Last startup or model-load failure message captured by this store.
    /// Kept across transient state transitions so subsequent model picks still
    /// route through `startDaemon` instead of silently no-oping, and cleared
    /// once a new launch begins, the daemon becomes ready, or the user stops it.
    @Published public private(set) var lastStartupFailureMessage: String?
    /// True after the user dismisses the top-of-window startup failure banner;
    /// reset whenever a new failure occurs or the daemon starts/stops cleanly.
    @Published public private(set) var startupFailureBannerDismissed: Bool = false
    @Published public private(set) var pendingModelDownload: PendingModelDownload?
    @Published public private(set) var modelDownloadProgress: DownloadProgressSnapshot?
    @Published public private(set) var modelDownloadFailure: String?
    @Published public private(set) var packIntegrityReports: [String: ModelPackIntegrityReport] = [:]
    @Published public private(set) var isModelDownloading: Bool = false
    @Published public private(set) var pendingModelTune: PendingModelTune?
    @Published public private(set) var modelTuneCandidatesLanded: [TuneCandidate: TuneCandidateResult] = [:]
    @Published public private(set) var modelTuneResult: TuneResult?
    @Published public private(set) var modelTuneFailure: String?
    @Published public private(set) var modelTuneStatusMessage: String?
    @Published public private(set) var isModelTuning: Bool = false
    @Published public private(set) var runtimeUpdateSnapshot: MTPLXRuntimeUpdateSnapshot?
    @Published public private(set) var runtimeUpdateFailure: String?
    /// Lifecycle-aware headline decode reading driven by progress,
    /// completion, and snapshot events. The gauge reads this instead
    /// of probing `latest.decode_tok_s` directly, which means the
    /// displayed value: (a) is driven by the live request's current
    /// `decode_tok_s`, (b) holds at the last request's final average
    /// after completion instead of falling to zero, and (c) is reset
    /// cleanly on daemon stop/start so the next session begins from
    /// `.absent` rather than carrying the previous run's number.
    @LiveTelemetryField public private(set) var headlineDecode: HeadlineDecodeReading = .absent
    /// Spring-friendly mirrors of the noisiest hot-path metrics.
    /// Acceptance bars, depth count, verify count, and cached tokens
    /// flicker on raw SSE data because each progress frame slightly
    /// shifts the numerator/denominator. A short EMA over each value
    /// removes the flicker without lying about steady-state magnitudes
    /// - the headline value still settles to the real number, it just
    /// gets there without strobing between two integers per frame.
    @LiveTelemetryField public private(set) var smoothedMetrics: SmoothedMetrics = SmoothedMetrics()
    /// Monotonic per-request token. Bumped whenever a brand-new request
    /// identity is first observed, so views that keep their own
    /// per-request UI state (most notably the acceptance bars' last-good
    /// rows) can clear cleanly instead of bleeding the previous request's
    /// values into the next request's prefill window - the "acceptance
    /// shows prematurely" symptom.
    @Published public private(set) var metricsRequestGeneration: Int = 0
    /// Identity (request_id ?? session_id) of the request the live
    /// metrics currently describe. Drives the reset above.
    private var trackedRequestKey: String? = nil
    /// Once a request completes, its live metrics are frozen at the final
    /// values until a new request arrives. Idle snapshot polls keep
    /// arriving carrying the just-finished request's counters; without
    /// this freeze the EMA would keep converging after generation ended,
    /// which reads as acceptance "creeping up" once the answer is done.
    private var smoothedFrozen: Bool = false
    private let smoothedAlpha: Double = 0.25
    /// One coherent (generated-tokens, decode-elapsed) sample for the
    /// current request, used to compute the headline decode rate the
    /// Open WebUI way (tokens ÷ time, a single converging average). Held
    /// in the store - not recomputed per frame - because snapshot frames
    /// routinely omit `decode_elapsed_s` while progress frames carry it,
    /// so a per-frame recompute flipped the gauge between the cumulative
    /// value and the raw `decode_tok_s` fallback (the two-value bounce).
    /// Both fields are monotonic within a request; reset per request.

    public var hasObservedCurrentRunMetrics: Bool {
        observedUserMetricEventCount > 0 || observedCompletionCount > 0
    }

    public var snapshotFreshnessMaxAge: TimeInterval {
        2 * Double(metricsSnapshotIntervalMs) / 1000
    }

    public var inFlightSubtitle: String {
        Self.inFlightSubtitle(
            inFlight: inFlight,
            snapshot: snapshot,
            daemonState: daemonState,
            connectionState: connectionState,
            now: Date().timeIntervalSince1970,
            maxAge: snapshotFreshnessMaxAge
        )
    }

    nonisolated static func inFlightSubtitle(
        inFlight: [InFlightRequest],
        snapshot: DashboardSnapshot?,
        daemonState: DaemonState,
        connectionState: MetricsConnectionState,
        now: TimeInterval,
        maxAge: TimeInterval
    ) -> String {
        guard !inFlight.isEmpty else { return tr("No active requests.") }
        guard daemonState == .running, connectionState == .open, let snapshot,
              snapshot.inFlight == inFlight,
              (0...maxAge).contains(now - snapshot.ts) else {
            return tr("%lld requests", inFlight.count)
        }
        if let partition = snapshot.liveRequestPartition(now: now, maxAge: maxAge) {
            if partition.waitingCount > 0 {
                return tr("%lld active", partition.activeCount)
                    + " · " + String(partition.waitingCount) + " " + tr("waiting")
            }
            return tr("%lld active", partition.activeCount)
        }
        if inFlight.count > 1 || snapshot.hasUnmatchedQueueActivity {
            return tr("%lld requests", inFlight.count)
        }
        return tr("%lld active", inFlight.count)
    }

    public var settingsURL: URL {
        settingsStore.settingsURL
    }

    // @Published: config-only changes (model swap while stopped, settings
    // edits without a restart) must invalidate SwiftUI projections - the
    // picker header label read a stale source indefinitely without this.
    @Published public private(set) var configuration: MTPLXAppConfiguration

    /// Host-supplied hook invoked on the main actor immediately after a
    /// daemon launch reaches `running` for a specific target. The host
    /// (`MTPLXApp`) wires this to `router.showChat()` when the target is
    /// `.chat`, so the app flips into the in-app chat surface as soon as
    /// the daemon is ready. Kept as a single callback rather than a
    /// hard dependency on `AppRouter` so MTPLXAppCore does not need to
    /// import MTPLXAppHost. Target is optional because callers like
    /// `applyConfiguration` derive it from persisted settings and may
    /// pass `nil` if the persisted value doesn't parse.
    public var onDaemonReady: (@MainActor (LaunchTarget?) -> Void)?

    private let settingsStore: MTPLXSettingsStore
    private let commandBuilder: MTPLXCommandBuilder
    private let supervisor: DaemonSupervisor
    /// See `init(browserAuthSession:)`; nil in production.
    private let browserAuthSession: URLSession?
    private let openCodeIntegration: OpenCodeIntegration
    private let piIntegration: PiIntegration
    private let hermesIntegration: HermesIntegration
    public let modelDownloader: ModelDownloader
    private let autoTuner: AutoTuner
    private let runtimeUpdateService: MTPLXRuntimeUpdateService
    /// True while a start waits on the runtime install, so a late status
    /// from it cannot relabel a launch that has already moved on.
    private var preparingRuntimeForStart = false
    /// Packs this app run already tried to fetch a drafter for. One try per
    /// pack per run: an offline Mac pays for the attempt once, and the
    /// download in Settings stays for a retry by hand.
    private var drafterAutoFetchAttempted: Set<String> = []
    /// The fetch a start is waiting on, so Stop can end it.
    private var drafterAutoFetchTask: Task<DrafterAutoFetch.Outcome, Never>?
    /// A launch fetches a missing drafter, except in a test run: a test
    /// that starts a daemon must never reach the model hub from the Mac it
    /// runs on. Tests of the fetch call it directly with a stand-in CLI.
    private let fetchesDrafterOnLaunch = !MTPLXBackendStore.isRunningUnderXCTest
    private let localFanRestorer: @Sendable () async -> Bool
    private let localFanAutoVerifier: @Sendable () async -> Bool
    private let fanModeSetter: @Sendable (MTPLXAPIClient, String, Bool, Double?) async throws -> FanModeResponse
    private let beforePostStartRefresh: @Sendable () async -> Void
    private let beforeThermalStatusRefresh: @Sendable () async -> Void
    /// Test seam for the narrow window immediately before a client launcher
    /// performs external work. Production uses a no-op; lifecycle checks on
    /// both sides make delayed completions harmless.
    private let beforeClientHandoffLaunch: @Sendable (LaunchTarget) async -> Void
    /// Test seam: after `refreshStaticState`'s requests have answered,
    /// before the answers are read. Production uses the no-op.
    private let beforeStaticStateAnswersAreRead: @Sendable () async -> Void
    /// Keeps the stale-handoff gate observable without asking package tests to
    /// start a real AppKit desktop client.
    private let cancelOpenCodeDesktop: (MTPLXDesktopHandoffIdentity) -> Bool
    private var launchedPiAgentPIDs: Set<Int> = []
    /// Store-owned terminal launches are reaped by their UUID receipts, never
    /// by a process-list scan. The PID set remains presentation-only.
    private var launchedPiHandoffLeases: [UUID: MTPLXTerminalHandoffLease] = [:]
    private var launchedHermesHandoffLeases: [UUID: MTPLXTerminalHandoffLease] = [:]
    /// Claude Code and Codex Terminal handoffs, reaped like Pi's and Hermes's.
    private var launchedAgentCLIHandoffLeases: [UUID: (client: AgentCLIClient, lease: MTPLXTerminalHandoffLease)] = [:]
    /// The Codex app copies MTPLX opened, by process: Stop and a daemon exit
    /// end exactly these, never the user's own Codex app.
    private var launchedCodexDesktopInstances: [Int32: CodexDesktopInstance] = [:]
    private let agentCLIIntegration: AgentCLIIntegration
    /// The DeepSeek Harness browser-app servers (`dsh web`) MTPLX started:
    /// Stop and a daemon exit end exactly these, never the user's own.
    private var launchedDeepSeekHarnessServers: Set<Int32> = []
    private let deepSeekHarnessIntegration = DeepSeekHarnessIntegration()
    private var activeClientHandoffID: UUID?
    private var streamTask: Task<Void, Never>?
    private var healthWatchTask: Task<Void, Never>?
    private var daemonTransportGeneration = 0
    private var modelDownloadTask: Task<Void, Never>?
    private var modelTuneTask: Task<Void, Never>?
    private var lateHealthRecoveryTask: Task<Void, Never>?
    /// Background refresh of the runtime card; see
    /// `scheduleRuntimeUpdateStatusRefresh`.
    private var runtimeUpdateStatusRefreshTask: Task<Void, Never>?
    /// The slow part of stopping the daemon (fan restore + graceful
    /// SIGTERM/reap of the serve child) runs here, detached from the
    /// instant UI flip, so the Stop/Play control isn't frozen for the ~5s
    /// the process takes to exit. Start paths and app-termination await
    /// this so a new launch never races a half-finished teardown
    /// (`.alreadyRunning`) and quitting never orphans the daemon.
    private var daemonTeardownTask: Task<Void, Never>?
    private var pendingLiveSettings: MutableSettings?
    private var pendingLiveSettingsModel: String?
    private var liveSettingsModel: String?
    private var lastProgressPublishS: TimeInterval = 0
    private var fanRestoreRequiredOnStop: Bool = false
    /// Whether a server this app copy launched or adopted ran since the fans
    /// were last restored. Only such a server can have set the fans for this
    /// copy, so Stop and Quit restore them only then (or when a fan mode is
    /// known to be set). A copy that never ran a server leaves the fans as
    /// it found them: on 17 Nov a QA copy that never started anything reset
    /// the Mac's fans to auto when it quit, during another tool's run, and
    /// for a user the same quit undid another copy's cooling. Internal so
    /// the tests can stand for a server that ran.
    var ownServerRanSinceFanRestore = false
    // Only edits made after the launch arguments were fixed. The carried
    // settings can include defaults from a previous daemon or target.
    private var launchEdits: (model: String, patch: MutableSettings)?
    private var activeLaunchID: String? {
        didSet {
            if activeLaunchID != oldValue { launchEdits = nil }
        }
    }
    private var cancelledLaunchIDs: Set<String> = []
    private var lastDaemonTarget: LaunchTarget?
    private var recoveredAutomaticRestartGeneration = 0
    private var lastAppliedSupervisionRevision = -1
    private var lastTerminalCleanupLifecycleEpoch = 0
    /// The start request running now (#528). It runs on a task this store
    /// owns; the window's launch task, a menu item or Hermes only await it.
    /// When the start ran on the caller's own task, closing the main window
    /// during a model load cancelled that task, the cancellation reached
    /// the supervisor's health wait, the supervisor stopped the loading
    /// daemon, and the badge read "Degraded: CancellationError()".
    /// Requests that arrive while it runs wait for it instead of racing it
    /// for the supervisor: the loser used to get `alreadyRunning`, publish
    /// Degraded over the daemon the winner launched, and replace the
    /// winner's launch id so the winner could not finish either.
    /// `stopGeneration` is the count of Stops and reaps when it began.
    private var runningStart: (id: UUID, task: Task<Void, Never>, stopGeneration: Int)?
    /// Bumped by Stop and by the reap path. A start that began under an
    /// older value has been cancelled, however far it still has to unwind,
    /// and a later request must not settle for its outcome.
    private var stopGeneration = 0
    /// Set when another server answered on the port of the daemon of this
    /// lifecycle and the app let that daemon go (#528). The terminal
    /// cleanup then shows this reason as Degraded instead of Stopped, so the
    /// cause stays on screen rather than inviting a Start that moves ports.
    private var portLoss: (lifecycleEpoch: Int, reason: String)?
    private let daemonStartupTimeoutSeconds: TimeInterval = 600

    public init(
        configuration: MTPLXAppConfiguration = MTPLXAppConfiguration(),
        settingsStore: MTPLXSettingsStore = MTPLXSettingsStore(),
        commandBuilder: MTPLXCommandBuilder = MTPLXCommandBuilder(),
        supervisor: DaemonSupervisor = DaemonSupervisor(),
        openCodeIntegration: OpenCodeIntegration = OpenCodeIntegration(),
        piIntegration: PiIntegration = PiIntegration(),
        hermesIntegration: HermesIntegration = HermesIntegration(),
        agentCLIIntegration: AgentCLIIntegration = AgentCLIIntegration(),
        modelDownloader: ModelDownloader = ModelDownloader(),
        autoTuner: AutoTuner = AutoTuner(),
        runtimeUpdateService: MTPLXRuntimeUpdateService? = nil,
        localFanRestorer: (@Sendable () async -> Bool)? = nil,
        localFanAutoVerifier: (@Sendable () async -> Bool)? = nil,
        fanModeSetter: (@Sendable (MTPLXAPIClient, String, Bool, Double?) async throws -> FanModeResponse)? = nil,
        beforePostStartRefresh: (@Sendable () async -> Void)? = nil,
        beforeThermalStatusRefresh: (@Sendable () async -> Void)? = nil,
        beforeClientHandoffLaunch: (@Sendable (LaunchTarget) async -> Void)? = nil,
        beforeStaticStateAnswersAreRead: (@Sendable () async -> Void)? = nil,
        openCodeDesktopCanceller: ((MTPLXDesktopHandoffIdentity) -> Bool)? = nil,
        modelUpdateChecker: (@Sendable () async throws -> [ModelUpdateInfo])? = nil,
        // Test seam for the browser sign-in ticket request. Production
        // uses a fresh short-timeout session per hand-off.
        browserAuthSession: URLSession? = nil
    ) {
        self.configuration = configuration
        self.lastSyncedModelArrangement = PersistedModelArrangement(configuration)
        self.settingsStore = settingsStore
        self.browserAuthSession = browserAuthSession
        self.commandBuilder = commandBuilder
        self.supervisor = supervisor
        self.openCodeIntegration = openCodeIntegration
        self.piIntegration = piIntegration
        self.hermesIntegration = hermesIntegration
        self.agentCLIIntegration = agentCLIIntegration
        self.modelDownloader = modelDownloader
        self.modelUpdateChecker = modelUpdateChecker
        self.autoTuner = autoTuner
        self.runtimeUpdateService = runtimeUpdateService
            ?? MTPLXRuntimeUpdateService(environment: commandBuilder.environment)
        self.localFanRestorer = localFanRestorer ?? {
            await MTPLXBackendStore.restoreFanModeWithLocalThermalforge()
        }
        self.localFanAutoVerifier = localFanAutoVerifier ?? {
            await MTPLXBackendStore.localFansReportAuto()
        }
        self.fanModeSetter = fanModeSetter ?? { client, mode, requireActualRamp, timeoutS in
            try await client.setFanMode(
                mode,
                requireActualRamp: requireActualRamp,
                timeoutS: timeoutS
            )
        }
        self.beforePostStartRefresh = beforePostStartRefresh ?? {}
        self.beforeThermalStatusRefresh = beforeThermalStatusRefresh ?? {}
        self.beforeClientHandoffLaunch = beforeClientHandoffLaunch ?? { _ in }
        self.beforeStaticStateAnswersAreRead = beforeStaticStateAnswersAreRead ?? {}
        self.cancelOpenCodeDesktop = openCodeDesktopCanceller
            ?? { identity in openCodeIntegration.cancelLaunchedDesktop(identity) }
        self.supervisor.setAutomaticRestartEnabled(configuration.automaticDaemonRestart)
        self.supervisor.setStatusObserver { [weak self] snapshot in
            Task { @MainActor [weak self] in
                self?.applySupervisorSnapshot(snapshot)
            }
        }
    }

    /// Load `settings.json`. A file with some bad fields loads with those
    /// fields at their defaults (each one logged); a file that cannot be
    /// read at all is set aside beside itself and the app starts from
    /// defaults with `settingsRecoveryNotice` naming the preserved file, so
    /// the reset is visible and the user's original bytes survive the next
    /// save.
    public func loadPersistedSettings() {
        let result = settingsStore.loadWithRecovery()
        var loaded = result.configuration
        if shouldPromoteStaleOpenCodeTarget(loaded) {
            loaded.lastLaunchTarget = LaunchTarget.openCode.rawValue
            try? settingsStore.save(loaded)
        }
        if let saved = LaunchTarget(rawValue: loaded.lastLaunchTarget), !saved.isOffered() {
            // A target this release does not offer (Claude Code, Codex and DeepSeek Harness arrive in
            // MTPLX 3), saved by a build that did: the Start button resumes at Chat instead.
            loaded.lastLaunchTarget = LaunchTarget.chat.rawValue
            try? settingsStore.save(loaded)
        }
        if !result.migrationNotes.isEmpty {
            // A retired value (S-Mode Extreme) was read as its replacement.
            // Write the file once so `mtplx start`, which reads the same
            // file, never meets the retired spelling.
            try? settingsStore.save(loaded)
        }
        configuration = loaded
        lastSyncedModelArrangement = PersistedModelArrangement(loaded)
        seedLiveSettingsFromConfiguration(loaded)
        supervisor.setAutomaticRestartEnabled(loaded.automaticDaemonRestart)
        settingsRecoveryNotice = result.recovery
        var lines = result.degradedFields.map { issue in
            "settings: \(issue.path) could not be read (\(issue.reason)); using the default"
        }
        lines.append(contentsOf: result.migrationNotes.map { "settings: \($0)" })
        switch result.recovery {
        case .unreadableFileKept(let preservedAt, let reason)?:
            lines.append(
                "settings: \(settingsStore.settingsURL.path) could not be read (\(reason)); "
                    + "kept as \(preservedAt.path) and started from defaults"
            )
        case .unreadableFileLeftInPlace(let url, let reason, let moveFailure)?:
            lines.append(
                "settings: \(url.path) could not be read (\(reason)) and could not be moved aside "
                    + "(\(moveFailure)); started from defaults"
            )
        case nil:
            break
        }
        guard !lines.isEmpty else { return }
        Task { [supervisor] in
            for line in lines {
                await supervisor.logs.append(line, stream: .system)
            }
        }
    }

    public func dismissSettingsRecoveryNotice() {
        settingsRecoveryNotice = nil
    }

    public func dismissConfigurationChangeFailure() {
        configurationChangeFailure = nil
    }

    public func dismissStartupFailureBanner() {
        startupFailureBannerDismissed = true
    }

    /// Startup/crash failure currently eligible for the persistent top banner.
    /// Automatically clears when the daemon starts, runs, or stops cleanly.
    public var visibleStartupFailureMessage: String? {
        guard !startupFailureBannerDismissed else { return nil }
        switch daemonState {
        case .degraded(let reason):
            let trimmed = reason.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { return trimmed }
            return lastStartupFailureMessage
        case .crashed(let status):
            if let message = lastStartupFailureMessage, !message.isEmpty {
                return message
            }
            if case .failed(let phaseMessage) = startupPhase, !phaseMessage.isEmpty {
                return phaseMessage
            }
            return status.map { tr("Crashed (exit code %@).", String($0)) } ?? tr("Crashed.")
        default:
            return nil
        }
    }

    /// What the banner says. A model that was running and is gone did not
    /// fail to start.
    public var failureBannerText: String? {
        visibleStartupFailureMessage.map {
            lastStartupFailureMessage == nil ? $0 : tr("Model failed to start: %@", $0)
        }
    }

    private func clearStartupFailureTracking() {
        lastStartupFailureMessage = nil
        startupFailureBannerDismissed = false
    }

    private func recordStartupFailure(_ message: String) {
        lastStartupFailureMessage = message
        startupFailureBannerDismissed = false
    }

    private func claimCurrentLifecycleEpochForFailure() {
        let epoch = supervisor.supervisionSnapshot().lifecycleEpoch
        if epoch > 0 {
            lastTerminalCleanupLifecycleEpoch = max(
                lastTerminalCleanupLifecycleEpoch,
                epoch
            )
        }
    }

    private func startupFailureErrorAfterRecovery() -> ModelSwitchError? {
        switch daemonState {
        case .degraded(let message):
            let trimmed = message.trimmingCharacters(in: .whitespacesAndNewlines)
            return .startupFailed(trimmed.isEmpty ? (lastStartupFailureMessage ?? tr("Startup failed")) : trimmed)
        case .crashed(let status):
            if let message = lastStartupFailureMessage, !message.isEmpty {
                return .startupFailed(message)
            }
            if case .failed(let phaseMessage) = startupPhase, !phaseMessage.isEmpty {
                return .startupFailed(phaseMessage)
            }
            let detail = status.map { tr("Crashed (exit code %@).", String($0)) } ?? tr("Crashed.")
            return .startupFailed(detail)
        default:
            return nil
        }
    }

    public func saveSettings(_ next: MTPLXAppConfiguration) throws {
        let next = normalizedFanModeConfiguration(keepingStarPromptRecord(next))
        configuration = next
        // Only seed live settings from configuration while no daemon is running;
        // doing so while live would wipe the running daemon's `modelControls`,
        // `reasoningPolicy`, and `samplingDefaults` on every Fan Mode,
        // Performance Lock, or Scheduling save.
        if daemonState != .running && !supervisor.isRunning() {
            seedLiveSettingsFromConfiguration(next)
        }
        supervisor.setAutomaticRestartEnabled(next.automaticDaemonRestart)
        try persistConfiguration(next)
    }

    /// What saving the first-run setup came to.
    public enum OnboardingCompletion: Equatable, Sendable {
        case saved
        /// The settings file could not be written; the reason, for the user.
        case saveFailed(String)
    }

    /// Saves the setup the first-run wizard arrived at. `saveSettings`
    /// applies the configuration before it writes, so after a failed write
    /// the setup is still in force for this session and calling this again
    /// is the whole retry: no model is downloaded or tuned a second time.
    public func completeOnboarding(_ setup: MTPLXAppConfiguration) -> OnboardingCompletion {
        do {
            try saveSettings(setup)
            return .saved
        } catch {
            return .saveFailed(error.localizedDescription)
        }
    }

    /// Keep `fanMode` canonical and `pinFansAtMaxOnStart` strictly synchronized
    /// so saved settings and launch commands never drift apart.
    private func normalizedFanModeConfiguration(
        _ source: MTPLXAppConfiguration
    ) -> MTPLXAppConfiguration {
        var next = source
        let normalized = (MTPLXFanMode.namesRetiredOverdriveTier(source.fanMode) || source.overdriveMode.isEnabled)
            ? MTPLXFanMode.max
            : MTPLXFanMode.normalized(source.fanMode)
        next.fanMode = normalized.rawValue
        next.pinFansAtMaxOnStart = MTPLXCommandBuilder.fanModePinsMaxFans(normalized)
        next.overdriveMode = .off
        return next
    }

    /// One more launch reached a loaded, ready model. Counted for the
    /// one-time star prompt until it is due, then never again: at most
    /// `starPromptLoadThreshold` settings writes per install. Touches no
    /// live setting and nothing the server reads.
    func recordSuccessfulModelLoad() {
        guard configuration.starPromptCompletedAt == nil,
              configuration.successfulModelLoads < MTPLXAppConfiguration.starPromptLoadThreshold
        else { return }
        var next = configuration
        next.successfulModelLoads += 1
        persistStarPromptRecord(next)
    }

    /// The star prompt was answered (the star button, the issue button, the
    /// close button or Escape): stamped so it never shows again.
    public func markStarPromptCompleted(at date: Date = Date()) {
        guard configuration.starPromptCompletedAt == nil else { return }
        var next = configuration
        next.starPromptCompletedAt = date
        persistStarPromptRecord(next)
    }

    private func persistStarPromptRecord(_ next: MTPLXAppConfiguration) {
        configuration = next
        do {
            try persistConfiguration(next)
        } catch {
            Task { [supervisor] in
                await supervisor.logs.append(
                    "settings: could not save the star prompt record (\(error.localizedDescription)); it is kept for this session",
                    stream: .system
                )
            }
        }
    }

    /// The star prompt's record is the app's, not the user's: a Settings
    /// draft or any other copy taken before a load was counted, or before
    /// the prompt was answered, must not wind it back (which would show the
    /// prompt again). The count only grows and the stamp only appears.
    private func keepingStarPromptRecord(_ next: MTPLXAppConfiguration) -> MTPLXAppConfiguration {
        var kept = next
        kept.successfulModelLoads = max(next.successfulModelLoads, configuration.successfulModelLoads)
        kept.starPromptCompletedAt = next.starPromptCompletedAt ?? configuration.starPromptCompletedAt
        return kept
    }

    /// Whether a live daemon may still be reading the entry. The daemon
    /// keeps its model's weight files mapped for as long as the process
    /// lives, so the model `/health` reports stays off limits until the
    /// daemon is verifiably gone. The selection alone is not enough: a
    /// switch to a model that still has to download leaves the previous
    /// daemon serving the old entry while `configuration.model` already
    /// points at the new one.
    nonisolated static func runningDaemonReads(
        installedPath: String,
        repoID: String,
        daemonState: DaemonState,
        healthModel: String?,
        healthModelPath: String?
    ) -> Bool {
        switch daemonState {
        case .stopped, .crashed:
            return false
        case .starting, .warming, .running, .degraded, .stopping:
            break
        }
        let installed = NSString(string: installedPath).expandingTildeInPath
        let standardizedInstalled = NSString(string: installed).standardizingPath
        for candidate in [healthModelPath, healthModel].compactMap({ $0 }) {
            let expanded = NSString(string: candidate).expandingTildeInPath
            if NSString(string: expanded).standardizingPath == standardizedInstalled {
                return true
            }
            if candidate.caseInsensitiveCompare(repoID) == .orderedSame {
                return true
            }
        }
        return false
    }

    /// Commit a Performance mode pick straight to settings.json.
    ///
    /// Issue #398: Mode used to live in the Settings draft behind a Save
    /// button in a different card, and the tab's `@State` dies whenever the
    /// user navigates away, so "pick a mode, go start the model" silently
    /// threw the pick away and the picker was back on Auto. Mode is one
    /// discrete global, like Appearance and Language, so it saves on
    /// selection and the next daemon launch reads it from disk. It stays
    /// restart-required: the running daemon is not touched here.
    public func applySchedulingPresetSelection(_ raw: String) throws {
        var next = configuration
        next.applySchedulingPreset(MTPLXAppConfiguration.schedulingPresetSelection(raw))
        guard next != configuration else { return }
        try saveSettings(next)
    }

    /// Record the scheduling flags a launch is about to hand the daemon
    /// (issue #398). Read back out of the built argv so the record is what
    /// actually ran, never what the resolver meant to run.
    private func recordLaunchScheduling(
        command: DaemonCommand,
        configuration: MTPLXAppConfiguration,
        target: LaunchTarget?,
        launchID: String
    ) async {
        let scheduling = DaemonLaunchScheduling(
            schedulerMode: MTPLXCommandBuilder.flagValue("--scheduler-mode", in: command.arguments)
                ?? "unset",
            batchingPreset: MTPLXCommandBuilder.flagValue("--batching-preset", in: command.arguments)
                ?? "unset",
            selectedPreset: MTPLXAppConfiguration.schedulingPresetSelection(
                configuration.schedulingPreset
            ),
            target: target?.rawValue ?? "none"
        )
        lastLaunchScheduling = scheduling
        AIMEDiagnostics.record(
            "daemon_launch_scheduling",
            fields: [
                "scheduler_mode": .string(scheduling.schedulerMode),
                "batching_preset": .string(scheduling.batchingPreset),
                "scheduling_preset": .string(scheduling.selectedPreset),
                "launch_target": .string(scheduling.target),
                "launch_id": .string(launchID),
                "memory_limit_gb": .int(configuration.memoryLimitGB ?? 0),
                "allow_swap": .bool(configuration.allowSwap)
            ],
            flushImmediately: true,
            force: true
        )
        await supervisor.logs.append(
            "launch scheduling: --scheduler-mode \(scheduling.schedulerMode) "
                + "--batching-preset \(scheduling.batchingPreset) "
                + "(Settings mode \(scheduling.selectedPreset), target \(scheduling.target))",
            stream: .system
        )
    }

    /// Return a removable CLI reference only for entries of the primary
    /// model folder, the one folder the app downloads into. User-selected
    /// folders, Forge output elsewhere and the additional model folders
    /// (read-only by contract) never receive the destructive picker action.
    public func cachedModelReference(forInstalledPath path: String) -> String? {
        modelDownloader.cachedModelReference(
            forInstalledPath: path,
            cacheRoot: primaryModelDirectoryURL
        )
    }

    /// The primary model folder exactly as `configuration.modelLibrary`
    /// resolves it, without canonicalizing the additional folders as well:
    /// the picker asks once per installed row.
    private var primaryModelDirectoryURL: URL {
        ModelLibrary.canonicalURL(for: configuration.primaryModelDirectory)
    }

    public func removeCachedModel(
        repoID: String,
        installedPath: String
    ) async throws -> CachedModelRemovalResult {
        let primaryDirectory = primaryModelDirectoryURL
        guard let entryName = modelDownloader.cachedEntryName(
                  forInstalledPath: installedPath,
                  cacheRoot: primaryDirectory
              ),
              entryName.replacingOccurrences(of: "--", with: "/")
                  .caseInsensitiveCompare(repoID) == .orderedSame
        else {
            throw CachedModelRemovalError.outsideManagedCache
        }
        guard !isModelDownloading, modelPackUpdatingRepoID == nil else {
            throw CachedModelRemovalError.transferInProgress
        }

        let expandedSelected = (configuration.model as NSString).expandingTildeInPath
        let expandedInstalled = (installedPath as NSString).expandingTildeInPath
        let selectedOption = downloadableModelOption(for: repoID)
        guard expandedSelected != expandedInstalled,
              configuration.model.caseInsensitiveCompare(repoID) != .orderedSame,
              selectedOption?.matches(configuration.model) != true
        else {
            throw CachedModelRemovalError.selectedModel
        }
        guard !Self.runningDaemonReads(
            installedPath: installedPath,
            repoID: repoID,
            daemonState: daemonState,
            healthModel: health?.model,
            healthModelPath: health?.modelPath
        ) else {
            throw CachedModelRemovalError.servedByRunningDaemon
        }

        let result = try await modelDownloader.removeCachedModel(
            directoryName: entryName,
            cacheRoot: primaryDirectory
        )
        modelUpdates.removeAll {
            $0.repoID.caseInsensitiveCompare(repoID) == .orderedSame
        }
        if modelPackUpdateNeedsRestart?.repoID.caseInsensitiveCompare(repoID) == .orderedSame {
            modelPackUpdateNeedsRestart = nil
        }
        return result
    }

    private var cachedLocalDrafterModel: String?
    private var cachedLocalDrafterPresent = false

    /// Cached check for a local `block_drafter/` or `drafter/` directory inside
    /// `configuration.model`, refreshed only when the model path changes or a
    /// drafter install finishes so 500ms SSE ticks perform zero filesystem I/O.
    public var configuredModelHasLocalDrafter: Bool {
        let model = configuration.model
        if cachedLocalDrafterModel != model {
            cachedLocalDrafterModel = model
            cachedLocalDrafterPresent = MTPLXComputeMode.hasLocalBlockDrafter(atModelPath: model)
        }
        return cachedLocalDrafterPresent
    }

    /// True when the configured model advertises an optional block drafter
    /// in the latest update check rows.
    public var configuredModelHasOptionalDrafter: Bool {
        hasOptionalDrafter(forModel: configuration.model)
    }

    /// The one answer to "does this pack publish an optional drafter" that
    /// Settings, the header and every launch read.
    func hasOptionalDrafter(forModel model: String) -> Bool {
        modelUpdates.checkRow(forModel: model)?.offersOptionalDrafter == true
    }

    /// True when the configured model supports S-Mode (by family, local
    /// drafter directory, or advertised optional drafter).
    public var isSModeSupportedForConfiguredModel: Bool {
        let family = MTPLXModelOption.modelFamily(for: configuration.model)
        if MTPLXComputeMode.isSModeSupported(forFamily: family) { return true }
        if configuredModelHasOptionalDrafter { return true }
        return configuredModelHasLocalDrafter
    }

    /// Active compute mode: live server mode when running, falling back to the
    /// effective launch mode for the configured model (`.lossless` on models
    /// without S-Mode support while preserving the saved preference).
    public var activeComputeMode: MTPLXComputeMode {
        if case .running = daemonState, let health {
            if health.effectiveSModeRuntime?.smodeSupported == false {
                return .lossless
            }
            let live = health.effectiveComputeMode
            if live.isSMode || health.runtimeReceipt != nil || health.computeMode != nil {
                if live.isSMode,
                   health.effectiveSModeRuntime?.smodeSupported == nil,
                   health.effectiveSModeRuntime?.blockDrafterActive != true
                {
                    let liveModel = health.modelPath.isEmpty ? health.model : health.modelPath
                    let liveFamily = MTPLXModelOption.modelFamily(for: liveModel)
                    if !liveFamily.isEmpty, liveFamily != "unknown",
                       !MTPLXComputeMode.isSModeSupported(
                           forFamily: liveFamily,
                           hasLocalDrafter: liveModel == configuration.model
                               ? configuredModelHasLocalDrafter
                               : MTPLXComputeMode.hasLocalBlockDrafter(atModelPath: liveModel),
                           hasOptionalDrafter: liveModel == configuration.model && configuredModelHasOptionalDrafter
                       )
                    {
                        return .lossless
                    }
                }
                return live
            }
        }
        let family = MTPLXModelOption.modelFamily(for: configuration.model)
        return configuration.effectiveComputeMode(
            modelFamily: family,
            hasLocalDrafter: configuredModelHasLocalDrafter,
            hasOptionalDrafter: configuredModelHasOptionalDrafter
        )
    }

    /// Persist a new immutable compute mode and restart the daemon when running.
    /// Ignores requests to turn on S-Mode for an unsupported model.
    public func setComputeMode(_ mode: MTPLXComputeMode) async throws {
        if mode.isSMode && !isSModeSupportedForConfiguredModel {
            return
        }
        var next = configuration
        next.computeMode = mode.rawValue
        try await applyConfiguration(next, restartIfRunning: true)
    }

    public func applyConfiguration(
        _ next: MTPLXAppConfiguration,
        restartIfRunning: Bool = true
    ) async throws {
        let next = normalizedFanModeConfiguration(keepingStarPromptRecord(next))
        let previous = configuration
        let shouldRecoverFromFailure: Bool
        switch daemonState {
        case .degraded, .crashed:
            shouldRecoverFromFailure = true
        default:
            shouldRecoverFromFailure = lastStartupFailureMessage != nil
        }
        let shouldRestart = restartIfRunning && supervisor.isRunning()
        let target = LaunchTarget(rawValue: next.lastLaunchTarget)
        configuration = next
        try persistConfiguration(next)
        supervisor.setAutomaticRestartEnabled(next.automaticDaemonRestart)
        if !shouldRestart {
            seedLiveSettingsFromConfiguration(next)
        }
        if !shouldRestart, restartIfRunning, shouldRecoverFromFailure {
            // Degraded, crashed, or prior startup failure means the user
            // expects MTPLX to load the newly picked model even though the
            // supervisor no longer tracks a running process. Route through the
            // full start path instead of silently no-oping, and propagate any
            // startup failure back to callers like ModelPickerOverlay.
            await startDaemon(target: target)
            if pendingModelDownload == nil,
               let failure = startupFailureErrorAfterRecovery()
            {
                throw failure
            }
            return
        }
        guard shouldRestart else { return }
        if attachedToOutsideServer {
            // The engine the app shows was started outside it: restarting
            // would stop a server that is not the app's and load the model
            // beside it. The change is saved for the app's own next start.
            let message = tr(
                "The MTPLX server on port %@ was started outside the app, so the app cannot restart it with this change. The change is saved and applies the next time the app starts MTPLX itself.",
                String(next.port)
            )
            configurationChangeFailure = message
            await supervisor.logs.append(
                "restart skipped: the server on port \(next.port) was started outside this app; the change is saved for the app's own next start",
                stream: .system
            )
            return
        }
        if let message = modelDriveNotConnectedMessage(for: next) ?? modelFolderGoneMessage(for: next) {
            // The running daemon keeps the previous model; nothing is
            // downloaded again onto this Mac.
            configurationChangeFailure = message
            await supervisor.logs.append("restart skipped: \(message)", stream: .system)
            return
        }
        if await promptForModelDownloadIfNeeded(
            configuration: next,
            target: target,
            launchAction: .restart
        ) {
            configurationBehindQuestion = previous
            return
        }

        // Don't let a backgrounded Stop teardown race the restart's own
        // stop()->start() and surface as `.alreadyRunning`.
        await awaitDaemonTeardown()
        let launchID = UUID().uuidString
        let recoveryTarget = target
        // What a failure before the restart reaches the running daemon has
        // to put back (#528).
        let holdBeforeChange = supervisor.currentHold()
        let presentationBeforeChange = (state: daemonState, phase: startupPhase)
        let terminalCleanupEpochBeforeChange = lastTerminalCleanupLifecycleEpoch
        configurationChangeFailure = nil
        clearStartupFailureTracking()
        do {
            supervisor.setAutomaticRestartEnabled(next.automaticDaemonRestart)
            lastDaemonTarget = target
            try await prepareRuntimeForDaemonStart()
            // S-Mode switched on for a pack with no drafter yet: fetch it
            // while the old engine still serves, so the new one starts in
            // the mode that was asked for. A Stop pressed during the fetch
            // ends it, and the engine stays stopped: the change is saved
            // and applies at the next start.
            let stopsBeforeFetch = stopGeneration
            if fetchesDrafterOnLaunch,
               await installDrafterIfLaunchUsesIt(configuration: next) != nil,
               stopGeneration != stopsBeforeFetch {
                return
            }
            if target == .openCode {
                let result = try openCodeIntegration.sync(configuration: next)
                await supervisor.logs.append(
                    "synced OpenCode config \(result.configPath) -> \(result.baseURL) \(result.modelReference)",
                    stream: .system
                )
            }
            if target == .pi {
                let result = try piIntegration.sync(configuration: next)
                await supervisor.logs.append(
                    "synced Pi config \(result.configPath) -> \(result.baseURL) \(result.modelReference)",
                    stream: .system
                )
            }
            if target == .hermes {
                let result = try hermesIntegration.sync(configuration: next)
                await supervisor.logs.append(
                    "synced Hermes profile \(result.profileName) \(result.configPath) -> \(result.baseURL) \(result.modelReference)",
                    stream: .system
                )
            }
            streamTask?.cancel()
            streamTask = nil
            lateHealthRecoveryTask?.cancel()
            lateHealthRecoveryTask = nil
            healthWatchTask?.cancel()
            healthWatchTask = nil
            connectionState = .connecting
            daemonState = .stopping
            // The restart's own stop() publishes a terminal snapshot for the
            // current lifecycle epoch. Claim that epoch first (mirroring
            // stopDaemon) so passive terminal cleanup can't fire mid-swap -
            // it was restoring fans to auto and stomping the Stopping chrome
            // between the old daemon's exit and the new launch.
            let restartLifecycleEpoch = supervisor.supervisionSnapshot().lifecycleEpoch
            if restartLifecycleEpoch > 0 {
                lastTerminalCleanupLifecycleEpoch = max(
                    lastTerminalCleanupLifecycleEpoch,
                    restartLifecycleEpoch
                )
            }
            if next.model != previous.model {
                // New model, new metrics: never render the old daemon's
                // health/snapshot under the new selection (mirrors
                // startDaemon's wipe; also lets the header label fall
                // through to the fresh selection immediately).
                clearLiveMetricsState()
            }
            let command = try commandBuilder.buildServeCommand(
                configuration: next,
                target: target,
                launchID: launchID,
                hasOptionalDrafter: hasOptionalDrafter(forModel: next.model)
            )
            await recordLaunchScheduling(
                command: command,
                configuration: next,
                target: target,
                launchID: launchID
            )
            startupPhase = .launching
            activeLaunchID = launchID
            // Drop any stale fan mode from the prior daemon or Stop restore so
            // startup reflects the newly launched daemon's real mode.
            currentFanMode = nil
            let startupHealth = try await supervisor.restart(
                command: command,
                healthBaseURL: configuredBaseURL,
                apiKey: next.apiKey,
                probeHealth: true,
                timeoutSeconds: daemonStartupTimeoutSeconds,
                expectedLaunchID: launchID,
                requireActualFanRamp: requiresStartupFanRamp(next),
                onPhase: { phase in
                    Task { @MainActor [weak self] in
                        guard let self, self.activeLaunchID == launchID else { return }
                        self.startupPhase = phase
                    }
                }
            )
            if let startupHealth {
                health = startupHealth
                // The daemon was launched with --fan-mode from this exact
                // configuration; an unverified ramp must not blank the UI
                // back to the "smart" default the nil mapping implies.
                currentFanMode = verifiedFanMode(from: startupHealth)
                    ?? MTPLXFanMode.normalized(next.fanMode).rawValue
                fanRestoreRequiredOnStop = fanRestoreRequiredOnStop
                    || modeRequiresFanRestore(currentFanMode)
            }
            let lifecycleEpoch = supervisor.supervisionSnapshot().lifecycleEpoch
            await finishReadyDaemon(
                target: target,
                configuration: next,
                replaceExistingClient: true,
                launchID: launchID,
                lifecycleEpoch: lifecycleEpoch
            )
            if activeLaunchID == launchID {
                activeLaunchID = nil
            }
        } catch {
            if activeLaunchID == launchID {
                activeLaunchID = nil
            }
            if case DaemonSupervisorError.alreadyRunning = error {
                // Another lifecycle claimed the supervisor between this
                // restart's stop and its start (#528). Its daemon, fans and
                // recovery are its own: no fan restore, no Degraded and no
                // late recovery for a launch that never ran. The caller
                // still learns that this restart did not happen.
                await reconcileHeldDaemon()
                throw error
            }
            if case .held = holdBeforeChange, supervisor.currentHold() == holdBeforeChange {
                // The change failed before the restart reached the running
                // daemon (runtime preparation, a client config write, or
                // building the command), so that daemon still serves the
                // previous configuration. The engine is fine: keep showing
                // and monitoring it, leave its fans alone, and show the
                // failed change on its own. This used to publish Degraded
                // over the serving daemon, restore its max fans to auto and
                // stop monitoring it.
                let failureDescription = Self.humanizedStartFailure(
                    error,
                    port: configuration.port
                )
                configurationChangeFailure = failureDescription
                daemonState = presentationBeforeChange.state
                startupPhase = presentationBeforeChange.phase
                // The restart claimed this daemon's terminal callback before
                // it built the command; hand it back so an exit of the
                // daemon that keeps serving is still noticed.
                lastTerminalCleanupLifecycleEpoch = terminalCleanupEpochBeforeChange
                await supervisor.logs.append(
                    "configuration change failed before the running daemon was restarted; it keeps serving the previous configuration: \(failureDescription)",
                    stream: .system
                )
                await refreshLogs()
                // The restart may already have closed the live stats and the
                // watchdog; reconnect them to the daemon that keeps serving.
                await reconcileHeldDaemon()
                throw error
            }
            let failedPhase = startupPhase
            // Claim the failed launch's lifecycle epoch before any await so
            // queued termination/stop snapshots from this launch cannot race
            // in and clobber `.degraded(failureDescription)` to `.stopped`.
            claimCurrentLifecycleEpochForFailure()
            // A failed swap must not leave fans pinned at max with no
            // daemon running (mirrors the fresh-start failure path).
            if shouldRestoreFansAfterFailedStartup(phase: failedPhase) {
                let restored = await restoreFansLocally(
                    successLog: "fan profile restored after failed model swap"
                )
                if !restored {
                    await supervisor.logs.append(
                        "fan restore fallback failed after failed model swap",
                        stream: .system
                    )
                }
            }
            let failureDescription = Self.humanizedStartFailure(
                error,
                port: configuration.port
            )
            if Self.failureIndicatesRuntimeDeathBeforeReady(error) {
                // The venv may no longer import mlx (torn upgrade / foreign
                // pip session). Ask the bootstrapper to re-prove imports on
                // the next launch; it rebuilds the venv if the probe fails.
                MTPLXRuntimeBootstrapper.requestRuntimeImportRecheck(
                    environment: commandBuilder.environment
                )
            }
            claimCurrentLifecycleEpochForFailure()
            recordStartupFailure(failureDescription)
            connectionState = .idle
            daemonState = .degraded(failureDescription)
            startupPhase = .failed(failureDescription)
            await refreshLogs()
            if Self.shouldScheduleLateHealthRecovery(
                for: error,
                isProcessRunning: supervisor.isRunning()
            ) {
                scheduleLateHealthRecovery(
                    launchID: launchID,
                    target: recoveryTarget,
                    failureDescription: failureDescription
                )
            }
            throw error
        }
    }

    public func startDaemon() async {
        await startDaemon(target: defaultLaunchTarget(for: configuration))
    }

    public func attachExistingDaemonIfOwned() async {
        await awaitDaemonTeardown()
        guard !supervisor.isRunning() else { return }
        do {
            let target = defaultLaunchTarget(for: configuration)
            let command = (try? commandBuilder.buildServeCommand(
                configuration: configuration,
                target: target,
                launchID: UUID().uuidString,
                hasOptionalDrafter: hasOptionalDrafter(forModel: configuration.model)
            )) ?? DaemonCommand(
                executableURL: URL(fileURLWithPath: "/usr/bin/true"),
                arguments: ["--model", configuration.model]
            )
            guard let adoptedHealth = try await supervisor.adoptExistingIfAppOwned(
                command: command,
                healthBaseURL: configuredBaseURL,
                apiKey: configuration.apiKey,
                requireActualFanRamp: requiresStartupFanRamp(configuration)
            ) else {
                return
            }
            clearLiveMetricsState(target: target)
            // A server of this copy's own that sets the fans (an unknown mode
            // counts as one); Default leaves them to macOS.
            let adoptedFanMode = verifiedFanMode(from: adoptedHealth)
            ownServerRanSinceFanRestore = ownServerRanSinceFanRestore
                || adoptedFanMode.map { MTPLXFanMode.normalized($0) != .default } ?? true
            health = adoptedHealth
            currentFanMode = adoptedFanMode ?? fanMode(for: configuration).rawValue
            fanRestoreRequiredOnStop = fanRestoreRequiredOnStop
                || modeRequiresFanRestore(currentFanMode)
            clearStartupFailureTracking()
            daemonState = .running
            startupPhase = .ready
            try await refreshStaticState()
            try await flushPendingLiveSettingsIfNeeded(target: target)
            startMetricsStream()
            await refreshThermalStatus()
        } catch {
            await refreshLogs()
        }
    }

    /// Start the daemon with the per-`mtplx-start-<target>` preset
    /// merged onto the user's Settings. Picking a target persists it as
    /// `lastLaunchTarget` so a subsequent click can skip the picker.
    public func startDaemon(target: LaunchTarget?) async {
        // The window's launch task runs again when a window reopens, Start
        // can be pressed while a model loads, and Hermes or the benchmark
        // ask for a ready daemon. A start already running owns the outcome;
        // a second request waits for it (#528).
        while let running = runningStart {
            // Deciding and awaiting must not be split by another await; the
            // log lines go out on their own tasks.
            if running.stopGeneration == stopGeneration {
                Task { [supervisor] in
                    await supervisor.logs.append(
                        "start requested while another start is in flight; joining it",
                        stream: .system
                    )
                }
                await running.task.value
                return
            }
            // A Stop cancelled that start after it began (Restart is Stop
            // then Start). Joining it would end this request with the
            // cancelled one and launch nothing, so wait for it to unwind
            // and then start.
            Task { [supervisor] in
                await supervisor.logs.append(
                    "start requested after a Stop cancelled the start in flight; starting once it has unwound",
                    stream: .system
                )
            }
            await running.task.value
        }
        let id = UUID()
        let generation = stopGeneration
        // Not a child of the caller's task: cancelling the caller (a closed
        // window) must not cancel the launch. Awaiting the value from a
        // cancelled task still waits for it.
        let task = Task { @MainActor [self] in
            await runStartRequest(target: target, stopGeneration: generation)
            if runningStart?.id == id {
                runningStart = nil
            }
        }
        runningStart = (id, task, generation)
        await task.value
    }

    /// Whether a Stop (or a reap) came after the start request that began
    /// under `generation` (#528). Stop could finish while a start was still
    /// preparing (the runtime check, the port preflight): nothing had been
    /// launched, so Stop had nothing to cancel, and the start went on to
    /// launch after Stop. The start checks this after every await before
    /// it launches.
    private func startWasStopped(since generation: Int) -> Bool {
        stopGeneration != generation
    }

    /// End a start that a Stop overtook before it launched anything. The
    /// Stop owns the engine state; undo only what the start itself changed.
    private func abandonStoppedStart(during step: String) async {
        pendingAttach = nil
        if let fallback = activePortFallback {
            // The fallback port belonged to the launch that is not happening.
            var next = configuration
            next.port = fallback.configured
            configuration = next
            activePortFallback = nil
        }
        portFallbackNotice = nil
        if startupPhase == .launching {
            startupPhase = .idle
        }
        await supervisor.logs.append(
            "start abandoned: Stop was pressed while it was \(step); nothing was launched",
            stream: .system
        )
    }

    private func runStartRequest(target: LaunchTarget?, stopGeneration generation: Int) async {
        // A Stop or a reap may still be tearing the previous daemon down;
        // what the supervisor holds is only known once that has finished.
        await awaitDaemonTeardown()
        if startWasStopped(since: generation) {
            await abandonStoppedStart(during: "waiting for the previous daemon to stop")
            return
        }
        portLoss = nil
        configurationChangeFailure = nil
        clearStartupFailureTracking()
        switch supervisor.currentHold() {
        case .held(let held):
            // This app already runs a daemon: reconnect to it. Asking the
            // supervisor to start again threw `alreadyRunning`, which the
            // badge showed as "Degraded" over a healthy daemon until the
            // app was quit (#528). No launch, no fan change, no port change.
            await supervisor.logs.append(
                "start requested while daemon launch \(held.launchID ?? "unknown") is running; reconnecting to it instead of launching",
                stream: .system
            )
            await reconcileHeldDaemon()
            return
        case .settling:
            // An automatic restart, a model swap or a stop holds the
            // supervisor and publishes its own outcome.
            await supervisor.logs.append(
                "start requested while a launch, restart or stop is in progress; leaving it to finish",
                stream: .system
            )
            return
        case .none:
            break
        }
        clientHandoffNotice = nil
        portFallbackNotice = nil
        outsideServerNotice = nil
        fanModeApplyNotice = nil
        if let fallback = activePortFallback {
            // Issue #503: a fallback lives for one launch. The user pressed
            // Play again, so the configured port gets another try (the
            // occupant may be gone) and the notice above goes with it.
            var next = configuration
            next.port = fallback.configured
            configuration = next
            activePortFallback = nil
        }
        await startDaemon(target: target, attemptedPortRemediation: false, stopGeneration: generation)
    }

    /// `attemptedPortRemediation` bounds the relaunch to one retry: a
    /// port-conflict failure remediates (replace our own stale daemon,
    /// or move to a free port) and relaunches once; a second failure
    /// surfaces through the normal degraded path.
    private func startDaemon(
        target: LaunchTarget?,
        attemptedPortRemediation: Bool,
        stopGeneration generation: Int
    ) async {
        // `mtplx serve` refuses non-loopback binds without an API key
        // (validate_server_security_args) - the process exits at argparse
        // and the app used to surface only a generic "Degraded" (issue
        // #109). Fail the launch here with the actionable sentence instead.
        let bindHost = configuration.host
        if !MTPLXServerURLs.isLoopbackBind(bindHost),
           (configuration.apiKey ?? "").isEmpty {
            let message =
                "Serving on \(bindHost) exposes MTPLX beyond this Mac, so an "
                + "API key is required. Set one under Settings → API key, or "
                + "change the host back to 127.0.0.1."
            recordStartupFailure(message)
            daemonState = .degraded(message)
            startupPhase = .failed(message)
            await supervisor.logs.append(
                "launch blocked: host \(bindHost) requires an API key",
                stream: .system
            )
            return
        }
        let target = target ?? defaultLaunchTarget(for: configuration)
        if let target {
            var next = configuration
            next.lastLaunchTarget = target.rawValue
            configuration = next
            try? persistConfiguration(next)
        }
        if let message = modelDriveNotConnectedMessage(for: configuration)
            ?? modelFolderGoneMessage(for: configuration)
        {
            recordStartupFailure(message)
            daemonState = .degraded(message)
            startupPhase = .failed(message)
            await supervisor.logs.append("launch blocked: \(message)", stream: .system)
            return
        }
        if await promptForModelDownloadIfNeeded(
            configuration: configuration,
            target: target,
            launchAction: .start
        ) {
            return
        }
        // Wipe stale snapshot/lifetime/rolling/sticky-max state from
        // the previous daemon session BEFORE handing off to the new
        // one. Without this the gauge shows the previous run's last
        // decode reading the moment the user clicks Play.
        clearLiveMetricsState(target: target)
        lateHealthRecoveryTask?.cancel()
        lateHealthRecoveryTask = nil
        // A just-issued Stop may still be reaping the previous serve
        // process in the background; wait for it so supervisor.start()
        // doesn't trip `.alreadyRunning`.
        await awaitDaemonTeardown()
        if startWasStopped(since: generation) {
            await abandonStoppedStart(during: "waiting for the previous daemon to stop")
            return
        }
        healthWatchTask?.cancel()
        healthWatchTask = nil
        let launchID = UUID().uuidString
        var supersededPresentation: (DaemonState, DaemonStartupPhase)?
        var supersededLaunchID: String?
        var attaching = false
        var attachedBefore = false
        do {
            supervisor.setAutomaticRestartEnabled(configuration.automaticDaemonRestart)
            lastDaemonTarget = target
            try await prepareRuntimeForDaemonStart()
            if startWasStopped(since: generation) {
                await abandonStoppedStart(during: "checking the runtime")
                return
            }
            // Pre-flight the configured port before any integration writes
            // its config: adoptable app-owned daemons are left for the
            // supervisor, stale app-owned daemons are replaced in place,
            // and everything else moves us to the next free port so the
            // user never sees a raw "port occupied" failure.
            await preflightConfiguredPort(
                target: target,
                launchID: launchID,
                isCurrent: { !self.startWasStopped(since: generation) }
            )
            if startWasStopped(since: generation) {
                await abandonStoppedStart(during: "checking who holds the port")
                return
            }
            // A server that already holds this model is shown as it is;
            // only a launch of this app's own fetches a drafter for it.
            if pendingAttach == nil, fetchesDrafterOnLaunch {
                await installDrafterIfLaunchUsesIt(configuration: configuration)
                if startWasStopped(since: generation) {
                    await abandonStoppedStart(during: "installing the faster drafter")
                    return
                }
            }
            if target == .openCode {
                let result = try openCodeIntegration.sync(configuration: configuration)
                await supervisor.logs.append(
                    "synced OpenCode config \(result.configPath) -> \(result.baseURL) \(result.modelReference)",
                    stream: .system
                )
            }
            if target == .pi {
                let result = try piIntegration.sync(configuration: configuration)
                await supervisor.logs.append(
                    "synced Pi config \(result.configPath) -> \(result.baseURL) \(result.modelReference)",
                    stream: .system
                )
            }
            if target == .hermes {
                let result = try hermesIntegration.sync(configuration: configuration)
                await supervisor.logs.append(
                    "synced Hermes profile \(result.profileName) \(result.configPath) -> \(result.baseURL) \(result.modelReference)",
                    stream: .system
                )
            }
            // A selection saved while the server loads belongs to the next launch.
            let launchConfiguration = configuration
            let command = try commandBuilder.buildServeCommand(
                configuration: launchConfiguration,
                target: target,
                launchID: launchID,
                hasOptionalDrafter: hasOptionalDrafter(forModel: launchConfiguration.model)
            )
            await recordLaunchScheduling(
                command: command,
                configuration: launchConfiguration,
                target: target,
                launchID: launchID
            )
            // The last check before the launch. From here on a Stop cancels
            // the launch through `activeLaunchID` and the supervisor.
            if startWasStopped(since: generation) {
                await abandonStoppedStart(during: "preparing the launch")
                return
            }
            // Another lifecycle can claim the supervisor while this request
            // prepares (an adoption, an automatic restart, a model swap).
            // Keep what this request replaces so it can hand it back.
            supersededPresentation = (daemonState, startupPhase)
            supersededLaunchID = activeLaunchID
            daemonState = .starting
            startupPhase = .launching
            // The run before this one is over, and so is its red banner.
            if case .failed = connectionState { connectionState = .idle }
            activeLaunchID = launchID
            let startupHealth: HealthPayload?
            if let attach = pendingAttach, attach.port == configuration.port {
                // The model is already served on this Mac: show that server
                // and set the clients up against it. Never load a second copy;
                // if it cannot be held, say who holds the model and stop here.
                pendingAttach = nil
                attaching = true
                // From here the fans and settings are its owner's: whatever
                // ends this attempt, the app restores no fans it never set.
                attachedBefore = attachedToOutsideServer
                attachedToOutsideServer = true
                guard let attached = try await supervisor.attachRunningServer(
                    healthBaseURL: configuredBaseURL,
                    apiKey: configuration.apiKey
                ) else {
                    throw DaemonSupervisorError.portOccupied(pid: attach.health.startup?.pid, launchID: nil)
                }
                outsideServerNotice = tr(
                    "Port %@ already serves this model from an MTPLX server started outside the app, so the app shows that server instead of loading the model a second time. Stop disconnects the app and leaves that server running.",
                    String(configuration.port)
                )
                labelOutsideServerVersion(pid: attached.startup?.pid)
                // Its scheduler is whatever its owner started it with; the
                // flags this start would have used say nothing about it.
                lastLaunchScheduling = nil
                startupHealth = attached
                health = attached
                currentFanMode = verifiedFanMode(from: attached)
            } else {
                pendingAttach = nil
                attachedToOutsideServer = false
                // Drop any stale `"default"` left behind by a prior Stop fan
                // restore so UI controls and health probes during launch read
                // the new launch's configured fan mode until verified.
                currentFanMode = nil
                // From here this copy's own server may set the fans: Max pins
                // them, Smart raises them under load. Default leaves them to
                // macOS, so Stop and Quit leave them too: resetting them would
                // override whatever holds them (17 Nov: a run's keeper held
                // them at max while a QA copy quit).
                ownServerRanSinceFanRestore = ownServerRanSinceFanRestore
                    || fanMode(for: configuration) != .default
                startupHealth = try await supervisor.start(
                    command: command,
                    healthBaseURL: configuredBaseURL,
                    apiKey: configuration.apiKey,
                    probeHealth: true,
                    timeoutSeconds: daemonStartupTimeoutSeconds,
                    expectedLaunchID: launchID,
                    requireActualFanRamp: requiresStartupFanRamp(configuration),
                    adoptExistingAppOwnedDaemon: true,
                    onPhase: { phase in
                        Task { @MainActor [weak self] in
                            guard let self, self.activeLaunchID == launchID else { return }
                            self.startupPhase = phase
                        }
                    }
                )
                if let startupHealth {
                    health = startupHealth
                    currentFanMode = verifiedFanMode(from: startupHealth)
                        ?? fanMode(for: configuration).rawValue
                    fanRestoreRequiredOnStop = fanRestoreRequiredOnStop
                        || modeRequiresFanRestore(currentFanMode)
                    if NativeEngineFallbackNotice.from(startupHealth) != nil {
                        // This copy's own server came up without its compiled
                        // engine. Have the next start check the runtime: it
                        // reinstalls a venv whose engine cannot load, once
                        // per bundled wheel.
                        MTPLXRuntimeBootstrapper.requestRuntimeImportRecheck(
                            environment: commandBuilder.environment
                        )
                    }
                }
            }
            let lifecycleEpoch = supervisor.supervisionSnapshot().lifecycleEpoch
            await finishReadyDaemon(
                target: target,
                configuration: launchConfiguration,
                replaceExistingClient: true,
                launchID: launchID,
                lifecycleEpoch: lifecycleEpoch
            )
            if activeLaunchID == launchID {
                activeLaunchID = nil
            }
        } catch {
            if attaching, case DaemonSupervisorError.alreadyRunning = error {
                attachedToOutsideServer = attachedBefore
            }
            if case DaemonSupervisorError.alreadyRunning = error {
                // The supervisor was claimed between this request's check
                // and its launch (#528). The daemon that holds it is not
                // this request's to judge: hand back the state and launch
                // id it replaced, restore no fans, publish no Degraded and
                // schedule no recovery for a launch that never ran. Then
                // reconnect if that daemon is already up.
                cancelledLaunchIDs.remove(launchID)
                if activeLaunchID == launchID {
                    activeLaunchID = supersededLaunchID
                }
                if daemonState == .starting,
                   startupPhase == .launching,
                   case let (previousState, previousPhase)? = supersededPresentation {
                    daemonState = previousState
                    startupPhase = previousPhase
                }
                await reconcileHeldDaemon()
                return
            }
            if attaching {
                // Nothing was launched: no port to remediate, no fans this
                // app set, no late daemon to wait for. The server that holds
                // the model stays as it is; the plain message says where.
                // The attempt's own end (a stopped snapshot) is this
                // request's to report, so the passive cleanup stands down.
                lastTerminalCleanupLifecycleEpoch = max(
                    lastTerminalCleanupLifecycleEpoch,
                    supervisor.supervisionSnapshot().lifecycleEpoch
                )
                attachedToOutsideServer = false
                outsideServerNotice = nil
                let failureDescription = Self.humanizedStartFailure(error, port: configuration.port)
                if activeLaunchID == launchID {
                    activeLaunchID = nil
                }
                if cancelledLaunchIDs.remove(launchID) != nil {
                    clearStartupFailureTracking()
                    daemonState = .stopped
                    startupPhase = .idle
                    connectionState = .idle
                } else {
                    recordStartupFailure(failureDescription)
                    daemonState = .degraded(failureDescription)
                    startupPhase = .failed(failureDescription)
                    await supervisor.logs.append(
                        "attach refused: \(failureDescription) No model was loaded.",
                        stream: .system
                    )
                }
                await refreshLogs()
                return
            }
            if !attemptedPortRemediation,
               !cancelledLaunchIDs.contains(launchID),
               !startWasStopped(since: generation),
               Self.failureIndicatesPortConflict(error),
               await remediatePortConflict(target: target, launchID: launchID) {
                if activeLaunchID == launchID {
                    activeLaunchID = nil
                }
                await supervisor.logs.append(
                    "retrying daemon launch after port remediation",
                    stream: .system
                )
                await startDaemon(target: target, attemptedPortRemediation: true, stopGeneration: generation)
                return
            }
            let failureDescription = Self.humanizedStartFailure(
                error,
                port: configuration.port
            )
            let failedPhase = startupPhase
            let startupWasCancelled = cancelledLaunchIDs.remove(launchID) != nil
            if activeLaunchID == launchID {
                activeLaunchID = nil
            }

            if startupWasCancelled {
                claimCurrentLifecycleEpochForFailure()
                if requiresStartupFanRamp(configuration) {
                    let restored = await restoreFansLocally(
                        successLog: "fan profile restored after canceled startup"
                    )
                    if !restored {
                        await supervisor.logs.append(
                            "fan restore fallback failed after canceled startup",
                            stream: .system
                        )
                    }
                }
                clearStartupFailureTracking()
                daemonState = .stopped
                startupPhase = .idle
                connectionState = .idle
                await refreshLogs()
                return
            }

            // Claim the failed launch's lifecycle epoch before any await so
            // queued termination/stop snapshots cannot clobber `.degraded(...)`.
            claimCurrentLifecycleEpochForFailure()
            if shouldRestoreFansAfterFailedStartup(phase: failedPhase) {
                let restored = await restoreFansLocally(
                    successLog: "fan profile restored after failed startup"
                )
                if !restored {
                    await supervisor.logs.append(
                        "fan restore fallback failed after failed startup",
                        stream: .system
                    )
                }
            }
            if Self.failureIndicatesRuntimeDeathBeforeReady(error) {
                // The venv may no longer import mlx (torn upgrade / foreign
                // pip session). Ask the bootstrapper to re-prove imports on
                // the next launch; it rebuilds the venv if the probe fails.
                MTPLXRuntimeBootstrapper.requestRuntimeImportRecheck(
                    environment: commandBuilder.environment
                )
            }
            claimCurrentLifecycleEpochForFailure()
            recordStartupFailure(failureDescription)
            daemonState = .degraded(failureDescription)
            startupPhase = .failed(failureDescription)
            await refreshLogs()
            if Self.shouldScheduleLateHealthRecovery(
                for: error,
                isProcessRunning: supervisor.isRunning()
            ) {
                scheduleLateHealthRecovery(
                    launchID: launchID,
                    target: target,
                    failureDescription: failureDescription
                )
            }
        }
    }

    /// Resolve who owns the configured port before launching.
    ///
    /// - Adoptable app-owned daemon: do nothing; `supervisor.start`
    ///   adopts it on the same port.
    /// - Stale app-owned daemon (ours, but a different model/config):
    ///   replace it in place. Bumping ports here would strand a model in
    ///   memory next to the new one - the exact double-load this app
    ///   promises to prevent.
    /// - CLI-started MTPLX server or a foreign app: never touch someone
    ///   else's process; move to the next free port, persist it, and
    ///   surface a one-line banner.
    ///
    /// `isCurrent` is false once a Stop has overtaken the start that runs
    /// this preflight (#528): nothing is terminated and the port is not moved
    /// after that.
    func preflightConfiguredPort(
        target: LaunchTarget?,
        launchID: String,
        isCurrent: () -> Bool = { true }
    ) async {
        pendingAttach = nil
        // Issue #409: a foreign-looking occupant is re-probed over the
        // settle window before the port is moved - a draining MTPLX
        // daemon (stop/start, or the predecessor of an in-app update)
        // clears on its own and must never cost the user their port.
        let occupant = await PortPreflight.classifySettled(
            baseURL: configuredBaseURL,
            apiKey: configuration.apiKey,
            settleTimeoutSeconds: portSettleTimeoutSeconds
        )
        guard isCurrent() else { return }
        // Who keeps the configured port from this launch; nil once it can
        // use it.
        let occupantDescription: String?
        switch occupant {
        case .free:
            occupantDescription = nil
        case .mtplxServer(let existing):
            let probeCommand = try? commandBuilder.buildServeCommand(
                configuration: configuration,
                target: target,
                launchID: launchID,
                hasOptionalDrafter: hasOptionalDrafter(forModel: configuration.model)
            )
            if let probeCommand,
               supervisor.canAdoptExisting(
                   existing,
                   for: probeCommand,
                   requireActualFanRamp: requiresStartupFanRamp(configuration)
               ) {
                return
            }
            if existing.startup?.launchId?.isEmpty == false,
               let stalePID = existing.startup?.pid {
                await supervisor.logs.append(
                    "replacing stale app-owned daemon pid \(stalePID) on port \(configuration.port)",
                    stream: .system
                )
                guard isCurrent() else { return }
                await supervisor.terminateExternalDaemon(rootPID: pid_t(stalePID))
                occupantDescription = nil
            } else if target != .benchmark,
                      Self.servesSameModel(existing, expectedModelPath: configuration.model) {
                // Never load a second copy of a model an MTPLX server on
                // this Mac already serves (two Flash-Next loads do not fit
                // in 128 GB): attach to that server instead.
                await prepareAttach(port: configuration.port, health: existing)
                return
            } else {
                occupantDescription = tr("an MTPLX server started outside the app")
            }
        case .unauthorized:
            occupantDescription = tr("a server requiring a different API key")
        case .foreign:
            // Issue #503: a daemon this app launched that wedged
            // mid-inference keeps its listener while /health never answers,
            // so by probe alone it reads as "another app" and the app moved
            // off its own port. Process identity settles it: the launch
            // marker the supervisor puts in every daemon's environment.
            let port = configuration.port
            let wedged = await Task.detached(priority: .userInitiated) {
                PortPreflight.appOwnedListener(port: port)
            }.value
            guard isCurrent() else { return }
            var stillHeld = true
            if let wedged {
                await supervisor.logs.append(
                    "port preflight: \(port) held by a wedged app-owned daemon "
                    + "pid \(wedged.pid) (launch \(wedged.launchID)); reaping it and keeping the port",
                    stream: .system
                )
                guard isCurrent() else { return }
                await supervisor.terminateExternalDaemon(rootPID: wedged.pid)
                if await PortPreflight.waitUntilBindable(
                    port,
                    bindHost: configuration.host,
                    timeoutSeconds: 5
                ) {
                    stillHeld = false
                } else {
                    await supervisor.logs.append(
                        "port preflight: \(port) still held after reaping pid \(wedged.pid)",
                        stream: .system
                    )
                }
            }
            occupantDescription = stillHeld ? tr("another app") : nil
        }
        guard isCurrent() else { return }
        // Before this start loads the model anywhere, look on the other
        // ports an MTPLX server usually listens on.
        if let server = await runningServerServingThisModel(otherThan: configuration.port, target: target) {
            guard isCurrent() else { return }
            await prepareAttach(port: server.port, health: server.health)
            return
        }
        guard isCurrent(), let occupantDescription else { return }
        let occupiedPort = configuration.port
        guard
            let freePort = PortPreflight.nextFreePort(
                after: occupiedPort,
                bindHost: configuration.host
            )
        else {
            // No port available; let supervisor.start surface the failure.
            return
        }
        applyPortFallback(from: occupiedPort, to: freePort, occupant: occupantDescription)
        await supervisor.logs.append(
            "port preflight: \(occupiedPort) occupied by \(occupantDescription); "
            + "using \(freePort) for this launch, settings keep \(occupiedPort)",
            stream: .system
        )
    }

    /// Issue #503: run this launch on `freePort` without touching settings.
    /// `activePortFallback` remembers the configured port so a save made
    /// meanwhile writes it back and the next start tries it again.
    private func applyPortFallback(from occupiedPort: Int, to freePort: Int, occupant: String) {
        var next = configuration
        next.port = freePort
        configuration = next
        activePortFallback = (
            configured: activePortFallback?.configured ?? occupiedPort,
            fallback: freePort
        )
        portFallbackNotice = tr(
            "Port %@ was in use by %@. MTPLX is using port %@ for now; the port in Settings is unchanged and will be tried again at the next start.",
            String(occupiedPort),
            occupant,
            String(freePort)
        )
    }

    /// The next launch attaches to the MTPLX server on `port` instead of
    /// loading the model. The port is this launch's only, as a fallback port
    /// is: settings keep the configured one, tried again at the next start.
    private func prepareAttach(port: Int, health: HealthPayload) async {
        pendingAttach = (port, health)
        if port != configuration.port {
            let configured = configuration.port
            var next = configuration
            next.port = port
            configuration = next
            activePortFallback = (
                configured: activePortFallback?.configured ?? configured,
                fallback: port
            )
        }
        await supervisor.logs.append(
            "port preflight: the MTPLX server on port \(port) (pid \(health.startup?.pid.map(String.init) ?? "unknown"), "
                + "launch \(health.startup?.launchId ?? "none")) already serves \(health.modelPath); "
                + "attaching to it instead of loading a second copy",
            stream: .system
        )
    }

    /// An MTPLX server on one of the usual MTPLX ports other than
    /// `configuredPort` that already serves the model this start would load:
    /// `mtplx serve`'s default and the ports `mtplx start` gives its clients,
    /// the set the CLI probes before it loads a model. The benchmark never
    /// attaches: it runs only on the app's own daemon (#528).
    private func runningServerServingThisModel(
        otherThan configuredPort: Int,
        target: LaunchTarget?
    ) async -> (port: Int, health: HealthPayload)? {
        guard target != .benchmark else { return nil }
        for port in runningServerProbePortsOverride ?? Self.runningServerProbePorts
        where port != configuredPort {
            guard case .mtplxServer(let health) = await PortPreflight.classify(
                baseURL: MTPLXServerURLs.baseURL(bindHost: "127.0.0.1", port: port),
                apiKey: configuration.apiKey,
                timeoutSeconds: 1
            ), Self.servesSameModel(health, expectedModelPath: configuration.model)
            else { continue }
            return (port, health)
        }
        return nil
    }

    /// Whether `health` serves the model folder `expectedModelPath` names,
    /// however either path is spelled (a `~`, a symlinked folder).
    nonisolated static func servesSameModel(_ health: HealthPayload, expectedModelPath: String) -> Bool {
        guard health.ok, !health.modelPath.isEmpty, !expectedModelPath.isEmpty else { return false }
        func normalized(_ path: String) -> String {
            URL(fileURLWithPath: NSString(string: path).expandingTildeInPath)
                .standardizedFileURL
                .resolvingSymlinksInPath()
                .path
        }
        return normalized(health.modelPath) == normalized(expectedModelPath)
    }

    /// Every settings write goes through here so a port fallback never
    /// reaches disk (issue #503): while a launch runs on a fallback port the
    /// configured port is written instead, unless `next` carries a port the
    /// user chose on purpose, which ends the fallback.
    private func persistConfiguration(_ next: MTPLXAppConfiguration) throws {
        var toPersist = next
        if let fallback = activePortFallback {
            if next.port == fallback.fallback {
                toPersist.port = fallback.configured
            } else {
                activePortFallback = nil
            }
        }
        // The model-menu lists the app did not touch are the file's, not
        // this process's copy: `mtplx models hide` may have written them
        // since the app last read the file.
        toPersist = settingsStore.mergingExternalModelArrangement(
            into: toPersist,
            lastSynced: lastSyncedModelArrangement
        )
        // The three preferences the web panel syncs 1:1 are the file's,
        // not this process's copy: the panel (or the app's own preference
        // stores) may have written them since the app last read the file.
        // The file is always the source of truth for these keys, so a save
        // must never overwrite what it states.
        if let prefs = settingsStore.externalPreferences() {
            toPersist.appLanguage = prefs.language
            toPersist.appAppearance = prefs.appearance
            toPersist.soundEnabled = prefs.sound
        }
        try settingsStore.save(toPersist)
        adoptModelArrangement(PersistedModelArrangement(toPersist))
    }

    /// The model-menu lists (`hidden_models`, `model_order`) as the app last
    /// loaded them from or wrote them to `settings.json`. A list that still
    /// equals this was not edited in the app since.
    private var lastSyncedModelArrangement: PersistedModelArrangement

    private func adoptModelArrangement(_ arrangement: PersistedModelArrangement) {
        if let hidden = arrangement.hiddenModels, configuration.hiddenModels != hidden {
            configuration.hiddenModels = hidden
        }
        if let order = arrangement.modelOrder, configuration.modelOrder != order {
            configuration.modelOrder = order
        }
        lastSyncedModelArrangement = PersistedModelArrangement(configuration)
    }

    /// Re-read the model-menu lists from `settings.json`, so the model
    /// manager opens on what `mtplx models hide|show|order` wrote while the
    /// app was running. Every app edit of these lists is saved at once, so
    /// there is never an unsaved in-app edit for this to replace.
    public func refreshModelArrangementFromDisk() {
        adoptModelArrangement(settingsStore.persistedModelArrangement())
    }

    /// How long a foreign-looking port is re-probed before it is moved
    /// (issue #409). Tests shorten it; the product keeps the shared default.
    var portSettleTimeoutSeconds: TimeInterval = PortPreflight.settleTimeoutSeconds

    /// Test seam: run the port pre-flight and report the resulting port and
    /// fallback notice as Sendable values.
    func preflightOutcomeForTest(
        target: LaunchTarget?,
        launchID: String
    ) async -> (port: Int, notice: String?) {
        await preflightConfiguredPort(target: target, launchID: launchID)
        return (configuration.port, portFallbackNotice)
    }

    /// One-shot remediation between launch attempts after the bind
    /// itself failed. The standard preflight handles occupants it can
    /// see (replace our own stale daemon in place, sidestep foreign
    /// listeners). When the probe sees nothing yet the bind still
    /// failed, trust the bind error over the probe: IPv6-only and
    /// other-user wildcard listeners are invisible to a localhost HTTP
    /// probe but still collide, so move to the next free port outright.
    func remediatePortConflict(
        target: LaunchTarget?,
        launchID: String
    ) async -> Bool {
        let occupiedPort = configuration.port
        let occupant = await PortPreflight.classifySettled(
            baseURL: configuredBaseURL,
            apiKey: configuration.apiKey,
            settleTimeoutSeconds: portSettleTimeoutSeconds
        )
        switch occupant {
        case .mtplxServer, .unauthorized, .foreign:
            await preflightConfiguredPort(target: target, launchID: launchID)
            return true
        case .free:
            guard
                let freePort = PortPreflight.nextFreePort(
                    after: occupiedPort,
                    bindHost: configuration.host
                )
            else {
                return false
            }
            applyPortFallback(from: occupiedPort, to: freePort, occupant: tr("another app"))
            await supervisor.logs.append(
                "launch hit a port conflict on \(occupiedPort) the probe could not see; "
                + "using \(freePort) for this launch, settings keep \(occupiedPort)",
                stream: .system
            )
            return true
        }
    }

    /// True when a launch failure means the port itself was lost:
    /// the supervisor's pre-spawn probe found a foreign MTPLX daemon,
    /// or the serve process exited with its own port-busy error.
    nonisolated static func failureIndicatesPortConflict(_ error: Error) -> Bool {
        if case DaemonSupervisorError.portOccupied = error {
            return true
        }
        if case DaemonSupervisorError.launchFailed(let detail) = error {
            let lowered = detail.lowercased()
            return lowered.contains("already in use") || lowered.contains("errno 48")
        }
        return false
    }

    /// True when a launch failure points to a broken Python/MLX/dyld runtime
    /// venv (torn mlx upgrade, missing module, dynamic linker mismatch), as
    /// opposed to cancellations, port conflicts, timeouts, or incompatible
    /// model checkpoints / weight-load errors.
    nonisolated static func failureIndicatesRuntimeDeathBeforeReady(_ error: Error) -> Bool {
        guard !failureIndicatesPortConflict(error) else { return false }
        guard case DaemonSupervisorError.launchFailed(let detail) = error else {
            return false
        }
        let lowered = detail.lowercased()
        guard lowered.contains("daemon exited") else { return false }
        let runtimeIndicators = [
            "modulenotfounderror",
            "importerror",
            "no module named",
            "cannot import name",
            "library not loaded",
            "dyld",
            "symbol not found",
            "dlopen(",
            "image not found",
            "bad cpu type",
            "incompatible architecture",
            "bad interpreter",
            "cannot execute binary",
        ]
        if runtimeIndicators.contains(where: { lowered.contains($0) }) {
            return true
        }
        // Immediate death during Process.run() carries no stderr tail; treat
        // a bare exit-during-launch status without detail as a broken binary.
        return lowered.hasPrefix("daemon exited during launch with status ") && !lowered.contains(":")
    }

    /// True when late health recovery makes sense after a startup failure:
    /// only on readiness/fan-ramp timeouts where the child process is still
    /// running, never after the process already exited.
    nonisolated static func shouldScheduleLateHealthRecovery(
        for error: Error,
        isProcessRunning: Bool
    ) -> Bool {
        guard isProcessRunning else { return false }
        switch error {
        case DaemonSupervisorError.healthTimeout, DaemonSupervisorError.fanRampTimeout:
            return true
        default:
            return false
        }
    }

    /// Adds the attached server's MTPLX version to its notice when it is
    /// not this app's: an old `mtplx serve` from a terminal otherwise reads
    /// as the app's own engine. `/health` carries no version, so it is read
    /// from the server's own command, off the main thread.
    private func labelOutsideServerVersion(pid: Int?) {
        let environment = commandBuilder.environment
        guard let pid, let appVersion = AttachedServerVersion.appVersion(environment: environment) else {
            return
        }
        Task { [weak self] in
            let serverVersion = await Task.detached(priority: .utility) {
                AttachedServerVersion.version(ofProcess: Int32(pid), environment: environment)
            }.value
            guard let self,
                  self.attachedToOutsideServer,
                  self.health?.startup?.pid == pid,
                  let notice = self.outsideServerNotice,
                  let label = AttachedServerVersion.notice(serverVersion: serverVersion, appVersion: appVersion),
                  !notice.hasSuffix(label)
            else { return }
            self.outsideServerNotice = notice + " " + label
        }
    }

    /// Occupant-aware and stderr-aware copy for startup failures. Port
    /// collisions get a sentence a user can act on, and daemon launch exits
    /// surface the concise `error:` or Python exception line instead of raw
    /// traceback frames.
    public nonisolated static func humanizedStartFailure(_ error: Error, port: Int) -> String {
        if case DaemonSupervisorError.portOccupied(_, let launchID) = error {
            if launchID != nil {
                return tr("Port %@ is running another MTPLX server. Stop it where it was started, or run `mtplx stop --port %@` in Terminal, then press Play.", String(port), String(port))
            }
            return tr("Port %@ is held by an MTPLX server started outside the app. Press Ctrl-C in its terminal or run `mtplx stop --port %@`, then press Play.", String(port), String(port))
        }
        if case ModelSwitchError.startupFailed(let message) = error {
            return message
        }
        if case DaemonSupervisorError.launchFailed(let detail) = error,
           let concise = extractConciseLaunchFailure(from: detail)
        {
            return concise
        }
        if let localized = error as? LocalizedError,
           let description = localized.errorDescription?.trimmingCharacters(in: .whitespacesAndNewlines),
           !description.isEmpty
        {
            return description
        }
        return String(describing: error)
    }

    private nonisolated static let pythonExceptionPattern = try! NSRegularExpression(
        pattern: #"^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)):\s*(.+)$"#
    )

    /// Extracts the last concise `error:` / Python exception / dynamic-linker
    /// line from a supervisor launch-failure detail, stripping the supervisor
    /// prefix and Python traceback frames. Returns `nil` when no explicit error
    /// line is present so callers keep the raw supervisor detail.
    private nonisolated static func extractConciseLaunchFailure(from detail: String) -> String? {
        let prefixes = [
            "daemon exited before /health became ready:",
            "daemon exited during launch with status ",
        ]
        var body = detail
        if let prefix = prefixes.first(where: { detail.lowercased().hasPrefix($0) }),
           let colonIndex = detail.firstIndex(of: ":"),
           detail.distance(from: detail.startIndex, to: colonIndex) >= prefix.count - 1
        {
            body = String(detail[detail.index(after: colonIndex)...])
        } else {
            return nil
        }

        let segments = body
            .components(separatedBy: " | ")
            .flatMap { $0.split(whereSeparator: \.isNewline).map(String.init) }
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }

        var compatibilityReason: String?
        for line in segments.reversed() {
            let lowered = line.lowercased()
            if lowered.hasPrefix("daemon exited with status ")
                || lowered == "daemon stopped"
                || lowered.hasPrefix("launched ")
                || lowered.hasPrefix("traceback (most recent call last):")
                || lowered.hasPrefix("file \"")
            {
                continue
            }
            if lowered.hasPrefix("reason:") {
                let stripped = line.dropFirst("reason:".count)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !stripped.isEmpty && compatibilityReason == nil {
                    compatibilityReason = stripped
                }
                continue
            }
            if lowered.hasPrefix("error:") {
                let stripped = line.dropFirst("error:".count)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if let compatibilityReason,
                   stripped.lowercased() == "model cannot run with mtplx"
                {
                    return compatibilityReason
                }
                return stripped.isEmpty ? (compatibilityReason ?? line) : stripped
            }
            if let range = line.range(of: ": error:", options: .caseInsensitive) {
                let stripped = line[range.upperBound...]
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if let compatibilityReason,
                   stripped.lowercased() == "model cannot run with mtplx"
                {
                    return compatibilityReason
                }
                return stripped.isEmpty ? (compatibilityReason ?? line) : stripped
            }
            if lowered.hasPrefix("dyld[")
                || lowered.hasPrefix("dyld:")
                || lowered.hasPrefix("library not loaded:")
                || lowered.hasPrefix("symbol not found:")
            {
                return line
            }
            let nsLine = line as NSString
            let fullRange = NSRange(location: 0, length: nsLine.length)
            if let match = pythonExceptionPattern.firstMatch(in: line, range: fullRange) {
                let rawType = nsLine.substring(with: match.range(at: 1))
                let shortType = rawType.split(separator: ".").last.map(String.init) ?? rawType
                let message = nsLine.substring(with: match.range(at: 2))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                return message.isEmpty ? shortType : "\(shortType): \(message)"
            }
        }
        return compatibilityReason
    }

    /// Explicit refresh of the runtime card (About sheet's Check button).
    /// Reads the installed CLI and the published manifest; the manifest
    /// fetch is bounded to a few seconds. Nothing on a daemon launch path
    /// awaits this.
    public func refreshRuntimeUpdateStatus() async {
        runtimeUpdateSnapshot = await runtimeUpdateService.refreshSnapshot()
        runtimeUpdateFailure = nil
    }

    /// Background refresh of the runtime card. Used at app launch and after
    /// every launch-path runtime decision so the card reflects the venv the
    /// launch actually used, without Play, Restart or first launch waiting
    /// on mtplx.com or on the `mtplx --version` probe. A newer request
    /// supersedes an in-flight one, and a failure the launch path recorded
    /// is left in place for the user to read.
    public func scheduleRuntimeUpdateStatusRefresh() {
        runtimeUpdateStatusRefreshTask?.cancel()
        runtimeUpdateStatusRefreshTask = Task { [weak self, runtimeUpdateService] in
            let snapshot = await runtimeUpdateService.refreshSnapshot()
            guard !Task.isCancelled, let self else { return }
            self.runtimeUpdateSnapshot = snapshot
        }
    }

    public func updateRuntimeWithHomebrew() async {
        do {
            let bootstrapper = MTPLXRuntimeBootstrapper(environment: commandBuilder.environment)
            let action = runtimeUpdateSnapshot?.action
            // The install spawns venv/pip/brew subprocesses and waits on
            // them; on the main actor that froze the whole UI for the
            // install duration - or forever when the child wedged (#158).
            let executable: URL = try await Task.detached(priority: .userInitiated) {
                switch action {
                case .updateBundledRequired:
                    // App-owned runtimes refresh from the bundled wheel, not brew.
                    return try bootstrapper.installOrUpdate()
                default:
                    return try bootstrapper.upgradeHomebrewRuntime()
                }
            }.value
            runtimeUpdateSnapshot = MTPLXRuntimeUpdateService.snapshot(
                manifest: try? await runtimeUpdateService.fetchManifest(),
                environment: commandBuilder.environment.merging(["PATH": executable.deletingLastPathComponent().path]) { current, _ in current }
            )
            runtimeUpdateFailure = nil
        } catch {
            runtimeUpdateFailure = (error as? LocalizedError)?.errorDescription
                ?? error.localizedDescription
        }
    }

    /// Fetches the pack's block drafter before a launch that drafts with it
    /// and finds none on disk; the engine says which launches do
    /// (`DrafterAutoFetch`). It never fails the launch: offline, an error or
    /// a Stop leave the engine on the model's own draft heads, and it keeps
    /// trying while it answers. Nil when this launch has nothing to fetch.
    @discardableResult
    func installDrafterIfLaunchUsesIt(
        configuration: MTPLXAppConfiguration
    ) async -> DrafterAutoFetch.Outcome? {
        // A transfer the user started owns the pack until it ends.
        guard modelPackUpdatingRepoID == nil else { return nil }
        let row = modelUpdates.checkRow(
            installedPath: DrafterAutoFetch.packFolder(for: configuration.model)?.path,
            repoID: MTPLXModelOption.option(matching: configuration.model)?.hfModelID ?? configuration.model
        )
        let decision = DrafterAutoFetch.decision(
            configuration: configuration,
            checkRow: row?.optionalDrafter
        )
        guard case .fetch(let pack, let drafterFolder) = decision,
              drafterAutoFetchAttempted.insert(pack.path).inserted
        else { return nil }

        let phaseBefore = startupPhase
        startupPhase = .installingDrafter
        await supervisor.logs.append(
            "this launch drafts with the block drafter and \(pack.path) has none; fetching it first",
            stream: .system
        )
        let downloader = modelDownloader
        let environment = MTPLXAppConfiguration.hfMirrorEnvironment(configuration.hfEndpoint) ?? [:]
        let task = Task.detached(priority: .userInitiated) {
            await DrafterAutoFetch.fetch(
                pack: pack,
                drafterFolder: drafterFolder,
                downloader: downloader,
                environment: environment
            )
        }
        drafterAutoFetchTask = task
        let outcome = await task.value
        drafterAutoFetchTask = nil
        if startupPhase == .installingDrafter { startupPhase = phaseBefore }

        switch outcome {
        case .installed:
            cachedLocalDrafterModel = nil
            clearCorruptOptionalDrafterIssues(forPath: pack.path)
            if let row, let index = modelUpdates.firstIndex(where: { $0.id == row.id }) {
                modelUpdates[index].optionalDrafter?.installed = true
            }
            await supervisor.logs.append("faster drafter installed into \(pack.path)", stream: .system)
        case .failedOpen(let reason):
            await supervisor.logs.append(
                "the faster drafter was not installed (\(reason)); starting with the model's own MTP head",
                stream: .system
            )
        }
        return outcome
    }

    /// Make sure a runtime exists before spawning the daemon. The decision
    /// is local (bundled wheel, app-owned venv); the runtime card's
    /// manifest comparison and version probe run afterwards in the
    /// background rather than ahead of the launch.
    private func prepareRuntimeForDaemonStart() async throws {
        startupPhase = .launching
        preparingRuntimeForStart = true
        defer {
            preparingRuntimeForStart = false
            scheduleRuntimeUpdateStatusRefresh()
        }
        do {
            _ = try await runtimeUpdateService.prepareRuntimeForLaunch { [weak self] key in
                // The routine check is one version probe and stays
                // "Launching". An install, a repair, or a wait on another
                // install takes minutes: name it.
                guard key != "Checking MTPLX runtime" else { return }
                Task { @MainActor [weak self] in
                    guard let self, self.preparingRuntimeForStart else { return }
                    self.startupPhase = .updatingRuntime
                }
            }
            runtimeUpdateFailure = nil
        } catch {
            runtimeUpdateFailure = (error as? LocalizedError)?.errorDescription
                ?? error.localizedDescription
            throw error
        }
    }

    /// Old browser chat surface for the Open WebUI launch target.
    public var webChatURL: URL {
        authenticatedBrowserURL(nextPath: "/", fallback: baseURL)
    }

    /// Browser dashboard URL used by explicit dashboard actions.
    public var browserDashboardURL: URL {
        authenticatedBrowserURL(
            nextPath: "/dashboard/",
            fallback: baseURL.appendingPathComponent("dashboard")
        )
    }

    /// The key-in-query sign-in URL. This is the fallback only: it lands
    /// the API key in browser history, so the open path below asks the
    /// daemon for a one-time ticket first and uses this when it cannot.
    private func authenticatedBrowserURL(nextPath: String, fallback: URL) -> URL {
        guard let apiKey = activeAPIKey, !apiKey.isEmpty else {
            return fallback
        }
        let authURL = baseURL
            .appendingPathComponent("mtplx")
            .appendingPathComponent("browser-auth")
        guard var components = URLComponents(url: authURL, resolvingAgainstBaseURL: false) else {
            return fallback
        }
        components.queryItems = [
            URLQueryItem(name: "mtplx_api_key", value: apiKey),
            URLQueryItem(name: "next", value: nextPath)
        ]
        return components.url ?? fallback
    }

    /// The URL to hand the browser for `nextPath`. With no key configured
    /// the plain page URL; with a key, a one-time ticket URL minted by the
    /// daemon (`POST /mtplx/browser-auth/ticket`, bounded to a few seconds,
    /// off the main actor) so the key never appears in a URL. If the
    /// ticket cannot be minted for any reason - an older daemon answering
    /// 404, a network failure, a timeout - the key-in-query URL is used so
    /// the button never goes dead.
    func browserURL(nextPath: String, plain: URL) async -> URL {
        let fallback = authenticatedBrowserURL(nextPath: nextPath, fallback: plain)
        guard let apiKey = activeAPIKey, !apiKey.isEmpty else {
            return plain
        }
        let client = browserAuthSession.map { MTPLXAPIClient(baseURL: baseURL, apiKey: apiKey, session: $0) }
            ?? MTPLXAPIClient.browserAuthClient(baseURL: baseURL, apiKey: apiKey)
        do {
            return try await client.browserAuthTicket(next: nextPath).url
        } catch {
            await supervisor.logs.append(
                "browser sign-in ticket unavailable (\(error)); opening with the key in the URL instead",
                stream: .system
            )
            return fallback
        }
    }

    /// Open the old browser chat surface in the user's default browser.
    public func openWebChat() {
        Task { [weak self] in
            guard let self else { return }
            let url = await self.browserURL(nextPath: "/", plain: self.baseURL)
            Self.openInBrowser(url)
        }
    }

    /// Open the React live dashboard in the user's default browser.
    /// Exposed for users who explicitly ask for the browser dashboard
    /// (menu bar / About sheet) - no longer wired to a LaunchTarget.
    public func openBrowserDashboard() {
        Task { [weak self] in
            guard let self else { return }
            let url = await self.browserURL(
                nextPath: "/dashboard/",
                plain: self.baseURL.appendingPathComponent("dashboard")
            )
            Self.openInBrowser(url)
        }
    }

    private static func openInBrowser(_ url: URL) {
        #if canImport(AppKit)
        AppKit.NSWorkspace.shared.open(url)
        #endif
    }

    public func stopDaemon() async {
        // Stop is a real product boundary: when the top-right button says
        // Stop, no app-owned server should keep listening in the background.
        // Show Stopping while the process family is being reaped, then only
        // return to Stopped after the wrapper, model server child, and thermal
        // sidecar have been signalled and verified gone.
        // This path owns its local client/metrics cleanup. Mark the active
        // lifecycle before asking the supervisor to stop so its terminal
        // snapshot cannot run a duplicate passive cleanup afterward.
        stopGeneration &+= 1
        drafterAutoFetchTask?.cancel()
        let stoppingLifecycleEpoch = supervisor.supervisionSnapshot().lifecycleEpoch
        if stoppingLifecycleEpoch > 0 {
            lastTerminalCleanupLifecycleEpoch = max(
                lastTerminalCleanupLifecycleEpoch,
                stoppingLifecycleEpoch
            )
        }
        if let launchID = activeLaunchID {
            cancelledLaunchIDs.insert(launchID)
            activeLaunchID = nil
        }
        // Only fans this copy's own server may have set are restored; a copy
        // that ran no server, or ran it with Default fans, leaves them alone
        // (ownServerRanSinceFanRestore).
        let shouldRestoreFans = shouldRestoreFanModeOnStop()
        let shouldWarnIfFanRestoreFails = shouldRestoreFans
        let startupPID = heldDaemonStartupPID()
        let attachedPort = attachedToOutsideServer ? configuration.port : nil
        portLoss = nil
        let piHandoffsToStop = Array(launchedPiHandoffLeases.values)
        let hermesHandoffsToStop = Array(launchedHermesHandoffLeases.values)
        let agentCLIHandoffsToStop = Array(launchedAgentCLIHandoffLeases.values)
        let codexDesktopInstancesToStop = Array(launchedCodexDesktopInstances.values)
        let deepSeekHarnessServersToStop = Array(launchedDeepSeekHarnessServers)
        launchedDeepSeekHarnessServers.removeAll()
        modelDownloadTask?.cancel()
        modelDownloadTask = nil
        isModelDownloading = false
        lateHealthRecoveryTask?.cancel()
        lateHealthRecoveryTask = nil
        healthWatchTask?.cancel()
        healthWatchTask = nil
        streamTask?.cancel()
        streamTask = nil
        daemonTransportGeneration &+= 1
        launchedPiAgentPIDs.removeAll()
        launchedPiHandoffLeases.removeAll()
        launchedHermesHandoffLeases.removeAll()
        launchedAgentCLIHandoffLeases.removeAll()
        launchedCodexDesktopInstances.removeAll()
        piTerminalAgentRunning = false
        piTerminalAgentProcessIDs = []
        piTerminalLaunchCommand = nil
        piTerminalLaunchDetail = nil
        clientHandoffNotice = nil
        activeClientHandoffID = nil
        clearStartupFailureTracking()
        daemonState = .stopping
        startupPhase = .idle
        connectionState = .idle
        clearLiveMetricsState()

        // Serialize against any in-flight teardown so Stop and Restart never
        // race each other, then await the new teardown. This keeps the chrome
        // disabled until the server is really gone.
        let previousTeardown = daemonTeardownTask
        daemonTeardownTask = Task { @MainActor [self] in
            var fanRestoreSucceeded = shouldRestoreFans
                ? await restoreFansLocally(successLog: "fan profile restored locally on stop")
                : true
            if !fanRestoreSucceeded, shouldWarnIfFanRestoreFails {
                await supervisor.logs.append(
                    "local fan restore failed before daemon stop; will retry after process teardown",
                    stream: .system
                )
            }
            await previousTeardown?.value
            let stoppedHermes = hermesHandoffsToStop.reduce(into: 0) { count, lease in
                if hermesIntegration.cancelTerminalHandoff(lease) { count += 1 }
            }
            if stoppedHermes > 0 {
                await supervisor.logs.append(
                    "stopped \(stoppedHermes) Hermes Terminal handoff(s)",
                    stream: .system
                )
            }
            let stoppedPi = piHandoffsToStop.reduce(into: 0) { count, lease in
                if piIntegration.cancelTerminalHandoff(lease) { count += 1 }
            }
            if stoppedPi > 0 {
                await supervisor.logs.append(
                    "stopped \(stoppedPi) Pi Terminal handoff(s)",
                    stream: .system
                )
            }
            await stopAgentCLIHandoffs(agentCLIHandoffsToStop, after: "")
            await stopCodexDesktopInstances(codexDesktopInstancesToStop, after: "")
            await stopDeepSeekHarnessServers(deepSeekHarnessServersToStop, after: "")
            let additionalPIDs = startupPID.map { [$0] } ?? []
            await supervisor.stop(additionalProcessIDs: additionalPIDs)
            // The fans were handed back before the daemon stopped. A second
            // `auto` here used to run on every Stop and wrote a second,
            // false "Reset to Apple defaults" line to the fan log. It runs
            // now only if the first restore failed, or if a read of the
            // helper's status shows the stopping daemon pinned the fans
            // again on its way out.
            let localFanRestoreSucceeded: Bool
            if !shouldRestoreFans {
                localFanRestoreSucceeded = true
            } else if fanRestoreSucceeded, await localFanAutoVerifier() {
                localFanRestoreSucceeded = true
            } else {
                localFanRestoreSucceeded = await restoreFansLocally(
                    successLog: "fan profile restored with local ThermalForge after daemon stop"
                )
            }
            if localFanRestoreSucceeded {
                fanRestoreSucceeded = true
            } else if !fanRestoreSucceeded, shouldWarnIfFanRestoreFails {
                await supervisor.logs.append(
                    "fan restore fallback failed; check ThermalForge status",
                    stream: .system
                )
            }
            daemonState = .stopped
            startupPhase = .idle
            connectionState = .idle
            if !fanRestoreSucceeded, shouldWarnIfFanRestoreFails {
                currentFanMode = nil
            }
            if let attachedPort {
                // The supervisor let go of a server this app did not start;
                // it keeps serving. Say so where the user just pressed Stop.
                attachedToOutsideServer = false
                outsideServerNotice = tr(
                    "The MTPLX server on port %@ keeps running: it was started outside the app, so Stop only disconnected the app. To stop it, press Ctrl-C in its terminal or run `mtplx stop --port %@`.",
                    String(attachedPort),
                    String(attachedPort)
                )
            }
            await refreshLogs()
        }
        await daemonTeardownTask?.value
    }

    /// Wait for the detached daemon teardown (fan restore + process reap)
    /// to finish. Start paths await this before launching so a new daemon
    /// never collides with the previous one's still-terminating process,
    /// and app-termination awaits it so quitting never orphans the daemon.
    public func awaitDaemonTeardown() async {
        await daemonTeardownTask?.value
    }

    // MARK: - Model-pack updates (Sparkle for models, 2.9.0)

    /// Latest `mtplx models --check` rows. Refreshed on picker open (6 h
    /// throttle) and on demand; every failure degrades to "no information".
    @Published public private(set) var modelUpdates: [ModelUpdateInfo] = []
    /// repo currently being delta-transferred (an update, a repair or a
    /// drafter install), or nil. One transfer runs at a time.
    @Published public private(set) var modelPackUpdatingRepoID: String? = nil
    /// Human line under the running transfer ("12.4 MB/s", a retry, ...).
    @Published public private(set) var modelPackUpdateStatus: String? = nil
    /// Set when the updated pack is the one the running daemon serves -
    /// the head swap only applies after a restart.
    @Published public private(set) var modelPackUpdateNeedsRestart: ModelUpdateInfo? = nil
    /// The transfer the app last started into an installed pack: which
    /// pack, what for, and, once it stopped without finishing, why. The
    /// place it was started from reads this to show progress or the reason
    /// with a way to try again. Nil when idle or finished.
    @Published public private(set) var modelPackTransfer: ModelPackTransfer? = nil
    private var lastModelUpdateCheckAt: Date?
    /// A freshness check was asked for mid-generation and is owed.
    private(set) var modelUpdateCheckDeferred = false
    private var modelPackUpdateTask: Task<Void, Never>?
    /// Counts transfers, so the events of one that was stopped can never be
    /// read as the events of the next.
    private var modelPackTransferSerial = 0
    private let modelUpdateChecker: (@Sendable () async throws -> [ModelUpdateInfo])?

    public var availableModelPackUpdates: [ModelUpdateInfo] {
        modelUpdates.filter { $0.isUpdateAvailable && $0.canUpdateInPlace }
    }

    /// Records or clears a locally computed pack integrity report keyed by its
    /// canonical folder path so the store and picker share one repair truth.
    public func setPackIntegrityReport(_ report: ModelPackIntegrityReport?, forPath path: String) {
        let canonical = ModelLibrary.canonicalURL(for: path).path
        if let report, !report.isValid {
            if packIntegrityReports[canonical] != report {
                packIntegrityReports[canonical] = report
            }
            if report.hasCorruptOptionalDrafter {
                cachedLocalDrafterModel = nil
                markOptionalDrafterNotInstalled(forCanonicalPath: canonical)
            }
        } else if packIntegrityReports[canonical] != nil {
            packIntegrityReports.removeValue(forKey: canonical)
        }
    }

    private func markOptionalDrafterNotInstalled(forCanonicalPath canonicalPath: String) {
        for index in modelUpdates.indices {
            guard let updatePath = modelUpdates[index].path,
                  ModelLibrary.canonicalURL(for: updatePath).path == canonicalPath
            else { continue }
            if modelUpdates[index].optionalDrafter?.installed == true {
                modelUpdates[index].optionalDrafter?.installed = false
            }
        }
    }

    private func clearCorruptOptionalDrafterIssues(forPath path: String) {
        let canonicalPath = ModelLibrary.canonicalURL(for: path).path
        guard let existing = packIntegrityReports[canonicalPath] else { return }
        let remaining = existing.issues.filter { $0.kind != .corruptDrafter }
        if remaining.isEmpty {
            packIntegrityReports.removeValue(forKey: canonicalPath)
        } else {
            packIntegrityReports[canonicalPath] = ModelPackIntegrityReport(
                directory: existing.directory,
                expectedRepoID: existing.expectedRepoID,
                checkedWeightShards: existing.checkedWeightShards,
                checkedOptionalDrafter: true,
                issues: remaining
            )
        }
    }

    /// True when local integrity verification recorded a corrupt optional
    /// drafter inside `update`'s folder.
    public func hasCorruptOptionalDrafter(for update: ModelUpdateInfo) -> Bool {
        guard let path = update.path else { return false }
        let canonical = ModelLibrary.canonicalURL(for: path).path
        return packIntegrityReports[canonical]?.hasCorruptOptionalDrafter == true
    }

    /// True when `update`'s optional faster drafter can be installed or repaired
    /// via `models --install-drafter`, even if stale check metadata previously
    /// reported `installed = true`.
    public func isDrafterInstallableOrRepairable(for update: ModelUpdateInfo) -> Bool {
        let corruptDrafter = hasCorruptOptionalDrafter(for: update)
        if let drafter = update.optionalDrafter {
            return drafter.available && (!drafter.installed || corruptDrafter)
        }
        return corruptDrafter
    }

    /// Active local integrity failure for `update`'s folder, if any. Includes
    /// drafter-only failures whenever the optional drafter is repairable so the
    /// picker and store route Repair straight to `models --install-drafter`.
    public func localPackIntegrityReport(for update: ModelUpdateInfo) -> ModelPackIntegrityReport? {
        guard let path = update.path else { return nil }
        let canonical = ModelLibrary.canonicalURL(for: path).path
        guard let report = packIntegrityReports[canonical], !report.isValid else {
            return nil
        }
        if report.isOptionalDrafterOnlyFailure, update.optionalDrafter?.available == false {
            return nil
        }
        return report
    }

    /// True when `update` needs repair either from the remote manifest check
    /// (`state == "repair-needed"`) or from a local structural integrity failure.
    public func isPackRepairNeeded(_ update: ModelUpdateInfo) -> Bool {
        update.isRepairNeeded || localPackIntegrityReport(for: update) != nil
    }

    /// Packs with a required file missing, wrong-sized, or structurally corrupt,
    /// in the folder the app may write to. Each is fixed by fetching those files alone.
    public var repairableModelPacks: [ModelUpdateInfo] {
        modelUpdates.filter { isPackRepairNeeded($0) && $0.canUpdateInPlace }
    }

    /// A progress frame this recent means a decode is running, whatever the
    /// last snapshot listed.
    private static let generationQuietSeconds: TimeInterval = 2

    /// A request is being served: listed in flight, prefilling, or sending
    /// progress frames.
    private var isGenerationActive: Bool {
        !inFlight.isEmpty
            || prefillStatus != nil
            || Date().timeIntervalSince1970 - lastProgressPublishS < Self.generationQuietSeconds
    }

    /// The check asked for while the model was generating, run once it is
    /// not: every metrics event asks, and the first one to find the model
    /// idle starts it.
    private func runDeferredModelUpdateCheckIfIdle() {
        guard modelUpdateCheckDeferred, !isGenerationActive else { return }
        modelUpdateCheckDeferred = false
        Task { [weak self] in
            await self?.refreshModelUpdates()
        }
    }

    public func refreshModelUpdates(force: Bool = false) async {
        if !force,
           let last = lastModelUpdateCheckAt,
           Date().timeIntervalSince(last) < 6 * 3600 {
            return
        }
        // The check is a `mtplx models --check-updates` subprocess: a Python
        // start, a scan of every model folder and a call to the hub. Opening
        // Settings mid-answer started one beside the decode. It waits for
        // the answer to finish; a check the user asked for by hand does not.
        if !force, isGenerationActive {
            modelUpdateCheckDeferred = true
            return
        }
        modelUpdateCheckDeferred = false
        lastModelUpdateCheckAt = Date()
        do {
            let rows: [ModelUpdateInfo]
            if let modelUpdateChecker {
                rows = try await modelUpdateChecker()
            } else {
                let library = configuration.modelLibrary
                rows = try await modelDownloader.checkModelUpdates(
                    cacheRoot: library.primaryDirectory,
                    searchRoots: library.additionalDirectories
                )
            }
            modelUpdates = rows.map { row in
                var adjusted = row
                if hasCorruptOptionalDrafter(for: row) {
                    adjusted.optionalDrafter?.installed = false
                }
                return adjusted
            }
        } catch {
            // Offline or CLI hiccup: keep whatever we knew, never surface
            // an error for a background freshness check.
            await supervisor.logs.append(
                "model update check failed: \(error.localizedDescription)",
                stream: .system
            )
        }
    }

    /// One-click delta update or repair: rides `mtplx models --update
    /// --progress-json`, which pins to the published revision, handles
    /// legacy cache layouts, and skips size-identical files - a re-published
    /// MTP head costs the head, not the trunk, and a repair costs the
    /// missing files alone. Serving is untouched until the user restarts.
    public func updateModelPack(_ update: ModelUpdateInfo) {
        let localReport = localPackIntegrityReport(for: update)
        if let localReport,
           localReport.isOptionalDrafterOnlyFailure,
           !update.isRepairNeeded
        {
            installFasterDrafter(for: update)
            return
        }
        let isRepair = update.isRepairNeeded || localReport != nil
        guard update.isUpdateAvailable || isRepair else { return }
        let repairFiles = localReport?.repairableRelativeFiles ?? []
        let cacheRoot = update.path
            .map { URL(fileURLWithPath: $0).deletingLastPathComponent() }
            ?? configuration.modelLibrary.primaryDirectory
        startModelPackTransfer(
            update,
            kind: isRepair ? .repair : .update,
            expectedBytes: update.updateBytes,
            progressFolder: update.path.map { URL(fileURLWithPath: $0) }
        ) { downloader, environment, exit in
            downloader.stream(
                repo: update.repoID,
                totalBytes: nil,
                extraEnvironment: environment,
                update: true,
                sizeProbePath: update.path,
                cacheRoot: cacheRoot,
                repairFiles: repairFiles,
                exit: exit
            )
        }
    }

    /// One-click install or repair of a pack's optional faster drafter: rides
    /// `mtplx models --install-drafter --progress-json`, which fetches the
    /// drafter into the pack's own folder and never touches the model's weights.
    /// The pack keeps serving as it is; S-Mode picks the drafter up at the
    /// next start.
    public func installFasterDrafter(for update: ModelUpdateInfo) {
        guard isDrafterInstallableOrRepairable(for: update), let packPath = update.path else { return }
        let pack = URL(fileURLWithPath: packPath)
        let drafterFolder = MTPLXModelOption.resolveOptionalDrafterTargetURL(
            forPackAt: packPath,
            optionalDrafter: update.optionalDrafter,
            repoID: update.repoID
        )
        let expectedBytes = update.optionalDrafter?.approxBytes
        startModelPackTransfer(
            update,
            kind: .drafter,
            expectedBytes: expectedBytes,
            progressFolder: drafterFolder
        ) { downloader, environment, exit in
            downloader.installDrafterStream(
                target: packPath,
                drafterDirectory: drafterFolder,
                totalBytes: expectedBytes,
                extraEnvironment: environment,
                cacheRoot: pack.deletingLastPathComponent(),
                exit: exit
            )
        }
    }

    /// Stops the running transfer. What it fetched stays on disk, so
    /// starting it again resumes.
    ///
    /// The transfer stays the running one until its CLI has exited: the
    /// CLI is still writing the pack's staging folder on its way out, and
    /// a transfer started in that window (an immediate Try again) put a
    /// second writer into the same folder.
    public func cancelModelPackTransfer() {
        guard modelPackUpdatingRepoID != nil, modelPackTransfer?.isStopping != true else { return }
        modelPackTransfer?.isStopping = true
        modelPackUpdateTask?.cancel()
    }

    /// Clears the note a failed transfer left, once the user has read it.
    public func dismissModelPackTransferFailure() {
        guard modelPackTransfer?.isRunning == false else { return }
        modelPackTransfer = nil
    }

    private func startModelPackTransfer(
        _ update: ModelUpdateInfo,
        kind: ModelPackTransferKind,
        expectedBytes: Int64?,
        progressFolder: URL?,
        stream: @escaping @Sendable (ModelDownloader, [String: String], ProcessExitSignal) -> AsyncStream<DownloadEvent>
    ) {
        guard update.canUpdateInPlace, modelPackUpdatingRepoID == nil else { return }
        modelPackTransferSerial += 1
        let serial = modelPackTransferSerial
        modelPackUpdatingRepoID = update.repoID
        modelPackUpdateStatus = tr("Preparing…")
        modelPackTransfer = ModelPackTransfer(packID: update.id, kind: kind)
        let downloader = modelDownloader
        // A mirror the user set for downloads serves these too; without it
        // an update on a network that blocks huggingface.co never starts.
        let environment = MTPLXAppConfiguration.hfMirrorEnvironment(configuration.hfEndpoint) ?? [:]
        // Detached, like every other consumer of `stream`: the baseline
        // walk stats every file in the pack, and building the stream
        // resolves the runtime (version probe, wheel fingerprint, a
        // possible reinstall) and spawns the CLI synchronously inside
        // AsyncStream's build closure. On the main actor that froze the
        // window for the Python cold start, or for minutes when the
        // app-owned venv needed its post-update reinstall.
        modelPackUpdateTask = Task.detached(priority: .userInitiated) { [weak self] in
            let startedBytes = progressFolder.map(Self.directorySizeForUpdateProgress)
            let exited = ProcessExitSignal()
            var end = ModelPackTransferEnd.interrupted
            for await event in stream(downloader, environment, exited) {
                guard let self else { return }
                switch await self.handleModelPackTransferEvent(
                    event,
                    serial: serial,
                    expectedBytes: expectedBytes,
                    startedBytes: startedBytes
                ) {
                case .proceed:
                    break
                case .ended(let reached):
                    end = reached
                case .abandoned:
                    return
                }
            }
            // Stop closes the stream at once; the CLI exits a moment later.
            await exited.wait()
            await self?.finishModelPackTransfer(update, kind: kind, serial: serial, end: end)
        }
    }

    private enum ModelPackTransferEnd {
        case completed
        case failed(String)
        /// The stream closed with no verdict: the user stopped it.
        case interrupted
    }

    private enum ModelPackTransferEventOutcome {
        case proceed
        case ended(ModelPackTransferEnd)
        /// Another transfer took this one's place while the stream was
        /// live; its state is no longer this task's to touch.
        case abandoned
    }

    private func handleModelPackTransferEvent(
        _ event: DownloadEvent,
        serial: Int,
        expectedBytes: Int64?,
        startedBytes: Int64?
    ) -> ModelPackTransferEventOutcome {
        guard modelPackTransferSerial == serial, modelPackUpdatingRepoID != nil else { return .abandoned }
        switch event {
        case .started, .status:
            break
        case .progress(let bytesOnDisk, _, let speed, _):
            var line = speed > 1024
                ? "\(Self.formatUpdateBytes(Int64(speed)))/s"
                : "Syncing…"
            if let startedBytes, let total = expectedBytes, total > 0 {
                let done = max(0, bytesOnDisk - startedBytes)
                let pct = min(100, Int((Double(done) / Double(total)) * 100))
                line = tr("%lld%% · %@", pct, line)
            }
            modelPackUpdateStatus = line
        case .stalled(let seconds):
            modelPackUpdateStatus = tr("Stalled for %llds, still trying", Int(seconds))
        case .retrying(let retry):
            // The CLI is trying again by itself: a status, never a failure.
            modelPackUpdateStatus = retry.reconnectingLine
        case .complete:
            return .ended(.completed)
        case .failed(_, let stderrTail):
            // The CLI spent its own retries before it said this.
            let reason = stderrTail.split(separator: "\n").last.map(String.init) ?? ""
            return .ended(.failed(friendlyDownloadFailure(reason)))
        case .cancelled:
            return .ended(.interrupted)
        }
        return .proceed
    }

    private func finishModelPackTransfer(
        _ update: ModelUpdateInfo,
        kind: ModelPackTransferKind,
        serial: Int,
        end: ModelPackTransferEnd
    ) async {
        guard modelPackTransferSerial == serial else { return }
        modelPackUpdatingRepoID = nil
        modelPackUpdateStatus = nil
        modelPackUpdateTask = nil
        switch end {
        case .failed(let reason):
            modelPackTransfer?.failure = reason
            return
        case .interrupted:
            modelPackTransfer = nil
            return
        case .completed:
            if kind == .drafter {
                guard let path = update.path else {
                    let report = ModelPackIntegrityReport(
                        directory: "",
                        checkedOptionalDrafter: true,
                        issues: [
                            ModelPackIntegrityIssue(
                                kind: .corruptDrafter,
                                detail: "drafter pack path is missing"
                            ),
                        ]
                    )
                    modelPackTransfer?.failure = report.recoveryMessage
                    return
                }
                let canonicalPath = ModelLibrary.canonicalURL(for: path).path
                let drafterDir = MTPLXModelOption.resolveOptionalDrafterTargetURL(
                    forPackAt: path,
                    optionalDrafter: update.optionalDrafter,
                    repoID: update.repoID
                )
                let report = await Task.detached(priority: .userInitiated) {
                    MTPLXModelOption.verifyOptionalDrafter(
                        at: drafterDir.path,
                        verifySafetensorsHeaders: true
                    )
                }.value
                if !report.isValid {
                    packIntegrityReports[canonicalPath] = report
                    cachedLocalDrafterModel = nil
                    markOptionalDrafterNotInstalled(forCanonicalPath: canonicalPath)
                    modelPackTransfer?.failure = report.recoveryMessage
                    return
                }
                clearCorruptOptionalDrafterIssues(forPath: path)
            } else if let path = update.path,
                      MTPLXModelOption.directoryLooksLikeModelPack(
                          at: URL(fileURLWithPath: path, isDirectory: true)
                      )
            {
                let canonicalPath = ModelLibrary.canonicalURL(for: path).path
                let downloader = modelDownloader
                let expectedRepo = update.repoID
                let report = await Task.detached(priority: .userInitiated) {
                    downloader.verifyDownloadedPack(
                        at: path,
                        expectedRepoID: expectedRepo,
                        verifySafetensorsHeaders: true
                    )
                }.value
                if !report.isValid {
                    packIntegrityReports[canonicalPath] = report
                    modelPackTransfer?.failure = report.recoveryMessage
                    return
                }
                packIntegrityReports.removeValue(forKey: canonicalPath)
            }
            modelPackTransfer = nil
        }
        if kind == .drafter {
            cachedLocalDrafterModel = nil
            if let index = modelUpdates.firstIndex(where: { $0.id == update.id }) {
                // Shown as installed at once. The check below confirms it from
                // disk, and a check that cannot run leaves this in place.
                modelUpdates[index].optionalDrafter?.installed = true
            }
        }
        // The running daemon has the old tensors mapped; flag the
        // restart affordance when the pack is the one it serves (matched
        // on the served model path). A drafter is loaded by S-Mode, and by
        // Default mode where the engine says it drafts with it; any other
        // Default server has nothing to restart for.
        let daemonIsLive: Bool
        switch daemonState {
        case .running, .warming: daemonIsLive = true
        default: daemonIsLive = false
        }
        if daemonIsLive,
           kind != .drafter || activeComputeMode.isSMode
               || update.optionalDrafter?.defaultInLossless == true,
           let servedPath = health?.modelPath,
           let updatedPath = update.path,
           servedPath == updatedPath || servedPath.hasPrefix(updatedPath + "/") {
            modelPackUpdateNeedsRestart = update
        }
        await refreshModelUpdates(force: true)
    }

    /// Restart the running daemon so an updated pack's tensors are loaded.
    public func restartToApplyModelUpdate() async {
        modelPackUpdateNeedsRestart = nil
        try? await applyConfiguration(configuration, restartIfRunning: true)
    }

    private static func formatUpdateBytes(_ bytes: Int64) -> String {
        let formatter = ByteCountFormatter()
        formatter.countStyle = .file
        return formatter.string(fromByteCount: bytes)
    }

    /// Baseline byte count for the pack-update progress line. Walks every
    /// file in the pack, so it is `nonisolated` and only ever called from
    /// the detached update task.
    nonisolated private static func directorySizeForUpdateProgress(_ url: URL) -> Int64 {
        (try? FileManager.default.subpathsOfDirectory(atPath: url.path))
            .map { subpaths in
                subpaths.reduce(Int64(0)) { sum, subpath in
                    let full = url.appendingPathComponent(subpath).path
                    let size = (try? FileManager.default.attributesOfItem(atPath: full)[.size] as? Int64) ?? 0
                    return sum + (size ?? 0)
                }
            } ?? 0
    }

    @discardableResult
    public func ensureDaemonReadyForBenchmark() async throws -> HealthPayload {
        // Only the app's own daemon is a ready daemon (#528). Any healthy
        // server at the configured port used to count: with nothing held,
        // `mtplx serve` started in a terminal got the benchmark, and the
        // pending live settings were posted to it.
        let holdBeforeProbe = supervisor.currentHold()
        if let existing = try? await apiClient.health(), existing.ok,
           try answerIsTheHeldDaemon(existing, askedOf: holdBeforeProbe) {
            health = existing
            currentFanMode = verifiedFanMode(from: existing)
                ?? currentFanMode
                ?? fanMode(for: configuration).rawValue
            fanRestoreRequiredOnStop = fanRestoreRequiredOnStop
                || modeRequiresFanRestore(currentFanMode)
            try await flushPendingLiveSettingsIfNeeded(target: .benchmark)
            return existing
        }

        await startDaemon(target: .benchmark)

        if let pendingModelDownload {
            throw BenchmarkDaemonReadinessError.modelDownloadRequired(
                pendingModelDownload.shortName
            )
        }

        if case .degraded(let reason) = daemonState {
            throw BenchmarkDaemonReadinessError.startupFailed(reason)
        }

        let holdAfterStart = supervisor.currentHold()
        if let ready = try? await apiClient.health(), ready.ok,
           try answerIsTheHeldDaemon(ready, askedOf: holdAfterStart) {
            health = ready
            currentFanMode = verifiedFanMode(from: ready)
                ?? currentFanMode
                ?? fanMode(for: configuration).rawValue
            fanRestoreRequiredOnStop = fanRestoreRequiredOnStop
                || modeRequiresFanRestore(currentFanMode)
            try await flushPendingLiveSettingsIfNeeded(target: .benchmark)
            return ready
        }

        throw BenchmarkDaemonReadinessError.unreachable(baseURL)
    }

    /// What was chosen and set before the app asked whether to download
    /// another model, while the one in use goes on running.
    private var configurationBehindQuestion: MTPLXAppConfiguration?

    /// Cancel. The model that kept running is the chosen one again, with the
    /// settings the pick had put back to the other model's defaults, and the
    /// next start does not ask for the same download. A model the pick added
    /// to the list stays in it.
    public func dismissModelDownloadPrompt() {
        guard !isModelDownloading, !isModelTuning else { return }
        if var previous = configurationBehindQuestion, supervisor.isRunning() {
            previous.customModels = configuration.customModels
            previous.hiddenModels = configuration.hiddenModels
            configuration = previous
            try? persistConfiguration(previous)
        }
        configurationBehindQuestion = nil
        pendingModelDownload = nil
        modelDownloadProgress = nil
        modelDownloadFailure = nil
        clearModelTuneState()
    }

    /// Present the shared model-download sheet for an arbitrary Hugging
    /// Face repo. Used by Forge Discover's Install so it goes through the
    /// exact same proven flow as the top-left picker download: a progress
    /// sheet with %/ETA/cancel and friendly auth/network errors, and on
    /// completion the model is remembered as a custom model (so it shows
    /// up in the top-left picker) and the daemon starts/restarts against
    /// it. If the weights are already on disk, it just registers + selects
    /// the model instead of re-pulling.
    public func presentModelDownload(
        repoID: String,
        displayName: String? = nil,
        shortName: String? = nil,
        totalBytes: Int64? = nil
    ) {
        let trimmed = repoID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !isModelDownloading, !isModelTuning else { return }
        let option = MTPLXModelOption.option(matching: trimmed)
            ?? MTPLXModelOption.customHuggingFaceModel(repoID: trimmed)
        let library = configuration.modelLibrary
        let target = defaultLaunchTarget(for: configuration)
        let launchAction: PendingModelDownloadLaunchAction = supervisor.isRunning() ? .restart : .start
        if let installedPath = option?.installedLocalPath(in: library) {
            Task { @MainActor [weak self] in
                do {
                    try await self?.finishModelInstall(
                        repoID: trimmed,
                        installedPath: installedPath,
                        target: target,
                        launchAction: launchAction
                    )
                } catch {
                    self?.modelDownloadFailure = self?.friendlyDownloadFailure(String(describing: error))
                }
            }
            return
        }
        let resolvedBytes: Int64? = {
            if let totalBytes, totalBytes > 0 { return totalBytes }
            if let option, option.sizeBytes > 0 { return option.sizeBytes }
            return nil
        }()
        let destination = modelDownloader.cachedModelPath(
            for: trimmed,
            cacheRoot: library.primaryDirectory
        )
        pendingModelDownload = PendingModelDownload(
            repoID: trimmed,
            displayName: displayName ?? option?.displayName ?? trimmed,
            shortName: shortName ?? option?.shortName ?? trimmed,
            target: target,
            launchAction: launchAction,
            totalBytes: resolvedBytes,
            destinationPath: destination.path,
            cacheRoot: destination.deletingLastPathComponent().path
        )
        modelDownloadProgress = nil
        modelDownloadFailure = nil
        clearModelTuneState()
    }

    public func cancelModelDownload() {
        modelDownloadTask?.cancel()
        modelDownloadTask = nil
        isModelDownloading = false
        if var snapshot = modelDownloadProgress, !snapshot.isComplete {
            snapshot.bytesPerSecond = 0
            snapshot.etaSeconds = nil
            snapshot.stalledSeconds = 0
            snapshot.statusMessage = tr("Paused")
            modelDownloadProgress = snapshot
        }
    }

    public func cancelPendingModelTune() {
        modelTuneTask?.cancel()
        modelTuneTask = nil
        isModelTuning = false
        modelTuneStatusMessage = nil
    }

    public func downloadPendingModelAndStart() {
        guard let request = pendingModelDownload, !isModelDownloading, !isModelTuning else { return }
        modelDownloadTask?.cancel()
        modelDownloadFailure = nil
        modelTuneFailure = nil
        if let progress = modelDownloadProgress,
           progress.isComplete,
           modelDownloader.verifyDownloadedPack(
               at: progress.destinationPath,
               expectedRepoID: request.repoID,
               verifySafetensorsHeaders: true
           ).isValid
        {
            Task { @MainActor [weak self] in
                do {
                    guard let self else { return }
                    if self.beginPostDownloadTuneIfSupported(
                        request: request,
                        installedPath: progress.destinationPath
                    ) {
                        return
                    }
                    try await self.finishModelInstall(
                        repoID: request.repoID,
                        installedPath: progress.destinationPath,
                        target: request.target,
                        launchAction: request.launchAction
                    )
                    self.clearModelDownloadAndTuneState()
                } catch {
                    self?.modelDownloadFailure = self?.friendlyDownloadFailure(String(describing: error))
                }
            }
            return
        }
        let targetDestination = modelDownloadProgress?.destinationPath ?? request.destinationPath
        let targetReport =
            packIntegrityReports[ModelLibrary.canonicalURL(for: targetDestination).path]
            ?? packIntegrityReports[ModelLibrary.canonicalURL(for: request.destinationPath).path]
        let drafterRepairPackPath = targetReport?.isOptionalDrafterOnlyFailure == true
            ? (targetReport?.directory ?? targetDestination)
            : nil
        let repairFiles = targetReport?.repairableRelativeFiles ?? []
        modelDownloadProgress = nil
        isModelDownloading = true
        let downloader = modelDownloader
        let extraEnvironment =
            MTPLXAppConfiguration.hfMirrorEnvironment(configuration.hfEndpoint) ?? [:]
        modelDownloadTask = Task.detached(priority: .userInitiated) { [weak self, downloader, request, extraEnvironment, repairFiles, drafterRepairPackPath] in
            let eventStream: AsyncStream<DownloadEvent>
            if let drafterRepairPackPath {
                let drafterDir = MTPLXModelOption.resolveOptionalDrafterTargetURL(
                    forPackAt: drafterRepairPackPath,
                    repoID: request.repoID
                )
                eventStream = downloader.installDrafterStream(
                    target: drafterRepairPackPath,
                    drafterDirectory: drafterDir,
                    totalBytes: nil,
                    extraEnvironment: extraEnvironment,
                    cacheRoot: URL(fileURLWithPath: request.cacheRoot, isDirectory: true)
                )
            } else {
                eventStream = downloader.stream(
                    repo: request.repoID,
                    totalBytes: request.totalBytes,
                    extraEnvironment: extraEnvironment,
                    cacheRoot: URL(fileURLWithPath: request.cacheRoot, isDirectory: true),
                    repairFiles: repairFiles
                )
            }
            for await event in eventStream {
                if Task.isCancelled { break }
                let forwarded: DownloadEvent
                if let drafterRepairPackPath, case .complete(let bytes, _) = event {
                    let packBytes = max(
                        bytes,
                        ModelDownloader.recursiveSize(
                            of: URL(fileURLWithPath: drafterRepairPackPath, isDirectory: true)
                        )
                    )
                    forwarded = .complete(bytesOnDisk: packBytes, path: drafterRepairPackPath)
                } else {
                    forwarded = event
                }
                await self?.handleModelDownloadEvent(forwarded, request: request)
            }
        }
    }

    /// Zero every `@Published` metric that came from the daemon's
    /// metrics stream / snapshot endpoint. Called on stop AND at the
    /// start of `startDaemon(target:)`. The live settings picked in the
    /// app are carried into the launch as far as its target takes them
    /// (`liveSettingsCarriedIntoTarget`): reasoning on every target, the
    /// sampler on the chat lanes only.
    public func clearLiveMetricsState(target: LaunchTarget? = nil) {
        let carriedSettings = carryableLiveSettingsForCurrentModel(target: target)
        // "The model runs, and macOS runs the fans" is about a running engine.
        fanModeApplyNotice = nil
        health = nil
        capabilities = nil
        snapshot = nil
        latest = nil
        lastCompleted = nil
        rolling = nil
        inFlight = []
        sessions = nil
        sessionBank = nil
        mem = nil
        thermal = nil
        settings = carriedSettings
        pendingLiveSettings = carriedSettings
        pendingLiveSettingsModel = carriedSettings == nil ? nil : configuration.model
        liveSettingsModel = carriedSettings == nil ? nil : configuration.model
        scheduler = nil
        prefillStatus = nil
        prefillHistory = nil
        thermalStatus = nil
        memoryPressureLevel = 0
        memoryPressureSource = nil
        memoryPlan = nil
        memoryGuardRecentShed = false
        models = nil
        observedCompletionCount = 0
        observedUserMetricEventCount = 0
        snapshotCompletionFingerprint = nil
        lastProgressPublishS = 0
        headlineDecode = .absent
        smoothedMetrics = SmoothedMetrics()
        trackedRequestKey = nil
        smoothedFrozen = false
        metricsRequestGeneration &+= 1
    }

    public func refreshStaticState(
        isCurrent: (() -> Bool)? = nil,
        markUnreachableOnTransportFailure: Bool = true
    ) async throws {
        let hold = supervisor.currentHold()
        let client = apiClient
        do {
            async let health = client.health()
            async let capabilities = client.capabilities()
            async let sessions = client.sessions()
            let fetchedHealth = try await health
            let fetchedCapabilities = try await capabilities
            let fetchedSessions = try await sessions
            await beforeStaticStateAnswersAreRead()
            guard isCurrent?() ?? true else { return }
            switch source(of: fetchedHealth, askedOf: hold) {
            case .stale:
                return
            case .anotherServer(let held):
                releaseDaemonToAnotherServer(fetchedHealth, held: held)
                throw DaemonSupervisorError.portOccupied(
                    pid: fetchedHealth.startup?.pid,
                    launchID: fetchedHealth.startup?.launchId
                )
            case .heldDaemon, .unattributed:
                break
            }
            self.health = fetchedHealth
            self.capabilities = fetchedCapabilities
            self.sessions = fetchedSessions
            await refreshPrefillHistory(isCurrent: isCurrent)
            guard isCurrent?() ?? true else { return }
            await refreshModels(isCurrent: isCurrent)
            guard isCurrent?() ?? true else { return }
            let refreshedLogs = await supervisor.logs.snapshot()
            guard isCurrent?() ?? true else { return }
            logs = refreshedLogs
        } catch is DecodingError {
            // The daemon answered; only the app-side schema mapping failed.
            // Never treat a decode bug as a dead daemon (2026-07-06 reap).
            throw MTPLXAPIClientError.invalidResponse
        } catch {
            guard isCurrent?() ?? true else { throw error }
            if markUnreachableOnTransportFailure {
                await markDaemonUnreachableUnlessAlive(
                    reason: tr("MTPLX lost contact with the model server. Start it again.")
                )
            }
            throw error
        }
    }

    public func refreshSnapshot() async throws {
        do {
            apply(snapshot: try await apiClient.snapshot())
        } catch is DecodingError {
            throw MTPLXAPIClientError.invalidResponse
        } catch {
            await markDaemonUnreachableUnlessAlive(
                reason: tr("MTPLX lost contact with live metrics. Start it again.")
            )
            throw error
        }
    }

    private var defersLiveSettingsUntilReady: Bool {
        activeLaunchID != nil && daemonState != .running && !attachedToOutsideServer
    }

    public func updateLiveSettings(_ next: MutableSettings) async throws {
        let livePatch = Self.liveSettingsUpdatePatch(from: next)
        // Only the caller's own patch counts as a depth choice; the
        // merged snapshot always carries the daemon's current depth.
        let depthIsExplicitSelection = next.depth != nil
        let daemonIsRunning = daemonState == .running || supervisor.isRunning()
        // A spawned process can still be loading, with no settings endpoint.
        // Keep edits separate from the full snapshot until health is ready.
        if !daemonIsRunning || defersLiveSettingsUntilReady {
            let merged = mergedLiveSettingsPatch(next, onto: carryableLiveSettingsForCurrentModel())
            if defersLiveSettingsUntilReady {
                let prior = launchEdits?.model == configuration.model ? launchEdits?.patch : nil
                var patch = mergedLiveSettingsPatch(livePatch, onto: prior)
                // Adaptive depth applies to this session only.
                patch.adaptivePolicy = livePatch.adaptivePolicy ?? prior?.adaptivePolicy
                launchEdits = (configuration.model, patch)
            }
            settings = merged
            liveSettingsModel = configuration.model
            pendingLiveSettings = merged
            pendingLiveSettingsModel = configuration.model
            try? persistLiveSettings(next, depthIsExplicitSelection: depthIsExplicitSelection)
            return
        }
        do {
            settings = try await apiClient.updateSettings(livePatch)
            liveSettingsModel = configuration.model
            pendingLiveSettings = nil
            pendingLiveSettingsModel = nil
            try? persistLiveSettings(next, depthIsExplicitSelection: depthIsExplicitSelection)
        } catch {
            if let daemonSettings = try? await apiClient.settings() {
                settings = daemonSettings
                liveSettingsModel = configuration.model
            }
            pendingLiveSettings = nil
            pendingLiveSettingsModel = nil
            throw error
        }
    }

    public func refreshLiveSettingsFromDaemon(persist: Bool = false) async throws {
        guard !defersLiveSettingsUntilReady else { return }
        guard daemonState == .running || supervisor.isRunning() else { return }
        adoptDaemonSettings(try await apiClient.settings(), persist: persist)
    }

    func takeLaunchEdits(id: String, model: String, target: LaunchTarget?) -> MutableSettings? {
        guard activeLaunchID == id, let edits = launchEdits else { return nil }
        launchEdits = nil
        guard !attachedToOutsideServer, edits.model == model, model == configuration.model else { return nil }
        return Self.liveSettingsCarriedIntoTarget(edits.patch, target: target, configuration: configuration)
    }

    private func adoptDaemonSettings(_ daemonSettings: MutableSettings, persist: Bool) {
        // A snapshot or an earlier settings read may still carry the launch defaults.
        guard !defersLiveSettingsUntilReady else { return }
        _ = persist
        // Passive reads from SSE snapshots or `/v1/mtplx/settings` update the
        // in-memory live view only. They must never write daemon defaults,
        // per-target presets, AR-only fallback modes, or an attached outside
        // server's flags back over the user's saved `configuration`.
        if settings != daemonSettings {
            settings = daemonSettings
        }
        liveSettingsModel = configuration.model
        pendingLiveSettings = nil
        pendingLiveSettingsModel = nil
    }

    /// The patch a direct live update posts. It is the carried patch plus
    /// the adaptive depth policy: the policy is live on the daemon that is
    /// running now, but it is not carried into the next launch (the launch
    /// arguments own it through `adaptiveDepth`), and a family that owns its
    /// draft policy rejects the key, so the carry path leaves it out.
    nonisolated static func liveSettingsUpdatePatch(from settings: MutableSettings) -> MutableSettings {
        var patch = liveMutableSettingsPatch(from: settings)
        patch.adaptivePolicy = settings.adaptivePolicy
        return patch
    }

    nonisolated static func liveMutableSettingsPatch(from settings: MutableSettings) -> MutableSettings {
        MutableSettings(
            generationMode: settings.generationMode,
            depth: settings.depth,
            temperature: settings.temperature,
            topP: settings.topP,
            topK: settings.topK,
            presencePenalty: settings.presencePenalty,
            maxResponseTokens: settings.maxResponseTokens,
            streamInterval: settings.streamInterval,
            enableThinking: settings.enableThinking,
            reasoningParser: settings.reasoningParser,
            reasoning: settings.reasoning,
            reasoningEffort: settings.reasoningEffort,
            managedClientControls: settings.managedClientControls,
            prefillChunkTokens: settings.prefillChunkTokens
        )
    }

    private func flushPendingLiveSettingsIfNeeded(target: LaunchTarget? = nil) async throws {
        guard let pending = pendingLiveSettings else { return }
        guard pendingLiveSettingsModel == nil || pendingLiveSettingsModel == configuration.model else {
            pendingLiveSettings = nil
            pendingLiveSettingsModel = nil
            return
        }
        guard let livePatch = Self.liveSettingsCarriedIntoTarget(
            pending,
            target: target,
            configuration: configuration
        ) else {
            pendingLiveSettings = nil
            pendingLiveSettingsModel = nil
            return
        }
        settings = try await apiClient.updateSettings(livePatch)
        liveSettingsModel = configuration.model
        pendingLiveSettings = nil
        pendingLiveSettingsModel = nil
    }

    private func flushFreshLaunchLiveOnlySettingsIfNeeded(
        isCurrent: (() -> Bool)? = nil
    ) async throws {
        guard let pending = pendingLiveSettings else { return }
        guard pendingLiveSettingsModel == nil || pendingLiveSettingsModel == configuration.model else {
            pendingLiveSettings = nil
            pendingLiveSettingsModel = nil
            return
        }
        guard let liveOnlyPatch = Self.liveOnlySettingsPatchAfterFreshLaunch(from: pending) else {
            pendingLiveSettings = nil
            pendingLiveSettingsModel = nil
            return
        }
        let updatedSettings = try await apiClient.updateSettings(liveOnlyPatch)
        guard isCurrent?() ?? true else { return }
        settings = updatedSettings
        liveSettingsModel = configuration.model
        pendingLiveSettings = nil
        pendingLiveSettingsModel = nil
    }

    private nonisolated static func liveOnlySettingsPatchAfterFreshLaunch(
        from settings: MutableSettings
    ) -> MutableSettings? {
        let patch = MutableSettings(
            maxResponseTokens: settings.maxResponseTokens,
            streamInterval: settings.streamInterval
        )
        return patch.hasMutableLiveValue ? patch : nil
    }

    private func carryableLiveSettingsForCurrentModel(target: LaunchTarget? = nil) -> MutableSettings? {
        func compatible(_ settings: MutableSettings) -> MutableSettings? {
            Self.liveSettingsCarriedIntoTarget(
                settings,
                target: target,
                configuration: configuration
            )
        }
        if let pending = pendingLiveSettings,
           pendingLiveSettingsModel == nil || pendingLiveSettingsModel == configuration.model {
            return compatible(pending)
        }
        if let settings,
           liveSettingsModel == nil || liveSettingsModel == configuration.model {
            return compatible(settings)
        }
        return persistedLiveSettings(from: configuration, target: target)
    }

    private func seedLiveSettingsFromConfiguration(_ configuration: MTPLXAppConfiguration) {
        if let persisted = persistedLiveSettings(from: configuration) {
            settings = persisted
            pendingLiveSettings = persisted
            pendingLiveSettingsModel = configuration.model
            liveSettingsModel = configuration.model
        } else {
            settings = nil
            pendingLiveSettings = nil
            pendingLiveSettingsModel = nil
            liveSettingsModel = nil
        }
    }

    private func persistLiveSettings(
        _ settings: MutableSettings,
        depthIsExplicitSelection: Bool = false
    ) throws {
        var next = configuration
        let family = MTPLXModelOption.modelFamily(for: configuration.model)
        next.liveSettingsModelFamily = family
        if let generationMode = normalizedGenerationMode(settings.generationMode) {
            next.generationMode = generationMode
        }
        persistDraftControlSelection(
            into: &next,
            settings: settings,
            family: family,
            depthIsExplicitSelection: depthIsExplicitSelection
        )
        if let temperature = settings.temperature { next.temperature = temperature }
        if let topP = settings.topP { next.topP = topP }
        if let topK = settings.topK { next.topK = topK }
        if let presencePenalty = settings.presencePenalty {
            next.presencePenalty = presencePenalty
        }
        if let reasoning = normalizedReasoning(settings.reasoning) {
            next.reasoning = reasoning
        }
        // Only a key the patch carries is written: a patch that sets the
        // adaptive depth leaves the saved effort alone. "auto" is not a
        // choice either. It is what a daemon started without an effort
        // reports, so a patch that echoes it back must not replace an
        // effort the user picked (xhigh, saved, then read back as high).
        if let reasoningEffort = normalizedReasoningEffort(settings.reasoningEffort),
           reasoningEffort != "auto" || normalizedReasoningEffort(next.reasoningEffort) == nil {
            next.reasoningEffort = reasoningEffort
        }
        if let prefillChunkTokens = settings.prefillChunkTokens {
            // 0 is the push that hands the chunk back to the engine.
            next.prefillChunkTokens = prefillChunkTokens > 0 ? prefillChunkTokens : nil
        }
        if let policy = settings.managedClientControls, ["app", "client"].contains(policy) {
            next.controlClientSettings = policy == "app"
        }
        configuration = next
        try persistConfiguration(next)
    }

    private func persistDraftControlSelection(
        into configuration: inout MTPLXAppConfiguration,
        settings: MutableSettings,
        family: String,
        depthIsExplicitSelection: Bool
    ) {
        // The tuned record is a per-model measurement (onboarding tune
        // or an explicit user depth choice). A merged live-settings
        // snapshot always carries the daemon's current depth, so
        // persisting it from reasoning/sampler riders would silently
        // erase the user's tune with whatever depth the launch preset
        // happened to run (QA-104 leg B).
        guard depthIsExplicitSelection,
              normalizedGenerationMode(settings.generationMode) != "ar",
              let value = settings.depth
        else {
            return
        }
        let controlField = Self.draftControlField(from: settings, family: family)
        guard Self.draftControlValueIsValid(
            value,
            family: family,
            controlField: controlField
        ) else {
            return
        }
        configuration.tunedControlRecord = TunedControlRecord(
            modelID: configuration.model,
            modelFamily: family,
            backendID: Self.backendID(for: family),
            controlField: controlField,
            controlValue: value,
            candidates: Self.draftControlCandidates(for: family, controlField: controlField),
            tunedAt: Date()
        )
        if controlField == "depth" {
            configuration.lastTunedDepth = value
        }
    }

    private func persistedLiveSettings(
        from configuration: MTPLXAppConfiguration,
        target: LaunchTarget? = nil
    ) -> MutableSettings? {
        guard persistedLiveSettingsCompatible(with: configuration) else { return nil }
        var persisted = MutableSettings(managedClientControls: configuration.controlClientSettings ? "app" : "client")
        var hasValue = true
        if let generationMode = normalizedGenerationMode(configuration.generationMode),
           generationMode == "ar" || configuration.liveSettingsModelFamily != nil
        {
            persisted.generationMode = generationMode
            hasValue = true
        }
        if let temperature = configuration.temperature {
            persisted.temperature = temperature
            hasValue = true
        }
        if let topP = configuration.topP {
            persisted.topP = topP
            hasValue = true
        }
        if let topK = configuration.topK {
            persisted.topK = topK
            hasValue = true
        }
        if let presencePenalty = configuration.presencePenalty {
            persisted.presencePenalty = presencePenalty
            hasValue = true
        }
        if let reasoning = normalizedReasoning(configuration.reasoning) {
            persisted.reasoning = reasoning
            persisted.enableThinking = ChatReasoningPolicy.enableThinking(
                explicitMode: reasoning,
                modelFamily: MTPLXModelOption.modelFamily(for: configuration.model)
            )
            hasValue = true
        }
        if let reasoningEffort = normalizedReasoningEffort(configuration.reasoningEffort) {
            persisted.reasoningEffort = reasoningEffort
            hasValue = true
        }
        if persisted.generationMode != "ar",
           let controlValue = Self.persistedDraftControlValue(from: configuration)
        {
            persisted.depth = controlValue
            hasValue = true
        }
        if let prefillChunkTokens = configuration.prefillChunkTokens {
            persisted.prefillChunkTokens = prefillChunkTokens
            hasValue = true
        }
        return hasValue
            ? Self.liveSettingsCarriedIntoTarget(
                persisted,
                target: target,
                configuration: configuration
            )
            : nil
    }

    private func persistedLiveSettingsCompatible(with configuration: MTPLXAppConfiguration) -> Bool {
        let currentFamily = MTPLXModelOption.modelFamily(for: configuration.model)
        if let storedFamily = configuration.liveSettingsModelFamily,
           !storedFamily.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            return MTPLXModelOption.settingsFamiliesCompatible(
                stored: storedFamily,
                current: currentFamily
            )
        }
        return MTPLXModelOption.supportsTune(family: currentFamily)
    }

    private func normalizedReasoning(_ raw: String?) -> String? {
        guard let raw else { return nil }
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "auto", "on", "off":
            return raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        default:
            return nil
        }
    }

    private func normalizedGenerationMode(_ raw: String?) -> String? {
        guard let raw else { return nil }
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "mtp", "ar":
            return raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        default:
            return nil
        }
    }

    private func normalizedReasoningEffort(_ raw: String?) -> String? {
        guard let raw else { return nil }
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "auto", "low", "medium", "high", "xhigh":
            return raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        default:
            return nil
        }
    }

    /// The live settings a daemon started for `target` is given once it is
    /// up. The sampler follows the launch argv's own rule
    /// (`MTPLXCommandBuilder.targetCarriesSettingsSampler`): a coding agent
    /// is launched on its preset's sampler, or the family's, and is not
    /// handed the Settings sampler a moment later. This used to carry it to
    /// every target, so Pi started from the app ran on a sampler that
    /// `mtplx start pi` never sets, against a draft sampler still on the
    /// pack's own. Reasoning is carried everywhere, as the argv carries it.
    nonisolated static func liveSettingsCarriedIntoTarget(
        _ settings: MutableSettings,
        target: LaunchTarget?,
        configuration: MTPLXAppConfiguration
    ) -> MutableSettings? {
        var carried = settings
        if !MTPLXCommandBuilder.targetCarriesSettingsSampler(target) {
            carried.temperature = nil
            carried.topP = nil
            carried.topK = nil
        }
        if !targetCarriesSettingsReasoning(target, model: configuration.model) {
            carried.enableThinking = nil
            carried.reasoning = nil
            carried.reasoningEffort = nil
        }
        return carried.hasMutableLiveValue ? carried : nil
    }

    private nonisolated static func targetCarriesSettingsReasoning(
        _ target: LaunchTarget?,
        model: String
    ) -> Bool {
        _ = target
        _ = model
        return true
    }

    private static func persistedDraftControlValue(from configuration: MTPLXAppConfiguration) -> Int? {
        let family = MTPLXModelOption.modelFamily(for: configuration.model)
        let controlField = family == "gemma4" ? "draft_block_size" : "depth"
        if controlField == "depth" {
            return configuration.compatibleTunedDepth()
        }
        return configuration.compatibleTunedControlValue(controlField: controlField)
    }

    private static func draftControlField(from settings: MutableSettings, family: String) -> String {
        if let field = settings.draftControl?.requestField?.trimmingCharacters(in: .whitespacesAndNewlines),
           !field.isEmpty
        {
            return field
        }
        return family == "gemma4" ? "draft_block_size" : "depth"
    }

    private static func draftControlValueIsValid(
        _ value: Int,
        family: String,
        controlField: String
    ) -> Bool {
        switch (family, controlField) {
        case ("qwen3_5", "depth"), ("qwen3_6", "depth"), ("qwen3_8", "depth"), ("step", "depth"):
            return (1...3).contains(value)
        case ("gemma4", "draft_block_size"):
            return (2...8).contains(value)
        default:
            return false
        }
    }

    private static func backendID(for family: String) -> String {
        switch family {
        case "gemma4": return "gemma4_assistant"
        case "step": return "step3p5_mtp"
        case "deepseek": return "deepseek_v3_mtp"
        case "glm": return "glm4_moe_mtp"
        default: return "qwen3_next"
        }
    }

    private static func draftControlCandidates(for family: String, controlField: String) -> [String] {
        if family == "gemma4" || controlField == "draft_block_size" {
            return ["2", "3", "4", "5", "6", "7", "8"]
        }
        return ["1", "2", "3"]
    }

    private func mergedLiveSettingsPatch(_ patch: MutableSettings, onto base: MutableSettings?) -> MutableSettings {
        var merged = base ?? MutableSettings()
        if let generationMode = patch.generationMode { merged.generationMode = generationMode }
        if let depth = patch.depth { merged.depth = depth }
        if let temperature = patch.temperature { merged.temperature = temperature }
        if let topP = patch.topP { merged.topP = topP }
        if let topK = patch.topK { merged.topK = topK }
        if let presencePenalty = patch.presencePenalty {
            merged.presencePenalty = presencePenalty
        }
        merged.maxResponseTokens = patch.maxResponseTokens
        if let streamInterval = patch.streamInterval { merged.streamInterval = streamInterval }
        if let enableThinking = patch.enableThinking { merged.enableThinking = enableThinking }
        if let reasoningParser = patch.reasoningParser { merged.reasoningParser = reasoningParser }
        if let reasoning = patch.reasoning { merged.reasoning = reasoning }
        if let reasoningEffort = patch.reasoningEffort { merged.reasoningEffort = reasoningEffort }
        if let policy = patch.managedClientControls { merged.managedClientControls = policy }
        if let prefillChunkTokens = patch.prefillChunkTokens {
            merged.prefillChunkTokens = prefillChunkTokens
        }
        return merged
    }

    public func cancel(requestId: String) async throws {
        _ = try await apiClient.cancel(requestId: requestId)
    }

    public func clearCache() async throws {
        try await apiClient.clearCache()
        self.sessions = try await apiClient.sessions()
    }

    public func clearSession(sessionId: String) async throws {
        _ = try await apiClient.clearSession(sessionId: sessionId)
        self.sessions = try await apiClient.sessions()
    }

    /// Dashboard snapshot cadence floor. Every snapshot is built and
    /// JSON-encoded inside the serving process while it decodes (sessions,
    /// bank, the last request rows, memory, scheduler) and fanned out to
    /// every dashboard observer on the main actor. The engine builds them at
    /// the requested cadence only while a request runs (it floors idle
    /// streams at 1 s), so this is the cadence during every request, from
    /// Pi, OpenCode or the app's own chat. The live gauge does not wait on
    /// snapshots: it reads progress frames, which keep the configured
    /// cadence (`shouldPublishProgressFrame`). The README's native cadence.
    static let dashboardSnapshotFloorMs = 500
    /// Performance mode's cadence, also used while the window cannot be seen.
    static let quietMetricsIntervalMs = 1000

    /// Whether the app's window can be seen (AppKit's occlusion state: not
    /// minimized, hidden or fully covered). Nobody sees a snapshot or a
    /// progress frame otherwise, so both drop to the quiet cadence.
    private(set) var dashboardVisible = true

    var metricsSnapshotIntervalMs: Int {
        if configuration.performanceLock {
            return Self.quietMetricsIntervalMs
        }
        let chosen = max(configuration.streamSnapshotIntervalMs, Self.dashboardSnapshotFloorMs)
        // Hidden slows the stream down, never up: a user who chose 2 s or
        // 5 s keeps it while nobody can see the window.
        return dashboardVisible ? chosen : max(chosen, Self.quietMetricsIntervalMs)
    }

    /// Window visibility hook (the host reports AppKit's occlusion state).
    /// Reopens the metrics stream at the new cadence, also while it is still
    /// connecting or reconnecting: the client reuses the interval it was
    /// started with for every reconnect, so a change made then would
    /// otherwise last until the next restart. An open stream keeps `.open`
    /// throughout so the status dot never blinks for it.
    public func setDashboardVisible(_ visible: Bool) {
        guard dashboardVisible != visible else { return }
        let previousInterval = metricsSnapshotIntervalMs
        dashboardVisible = visible
        guard streamTask != nil,
              metricsSnapshotIntervalMs != previousInterval
        else { return }
        startMetricsStream(retainingOpenState: true)
    }

    public func startMetricsStream(retainingOpenState: Bool = false) {
        streamTask?.cancel()
        daemonTransportGeneration &+= 1
        let transportGeneration = daemonTransportGeneration
        let client = MetricsStreamClient(apiClient: apiClient)
        let interval = metricsSnapshotIntervalMs
        // A cadence-only reopen must not move the chrome backwards. A
        // healthy stream keeps `.open`: the chrome would otherwise flip to
        // "Connecting" and pulse for a reconnect the user never saw fail. A
        // reconnecting one keeps `.reconnecting`, so its return to `.open`
        // still runs the held-daemon check (#528); a window coming back
        // after sleep is both a reconnect and a visibility change.
        let keepOpen: Bool
        switch connectionState {
        case .open, .reconnecting:
            keepOpen = retainingOpenState
        default:
            keepOpen = false
        }
        streamTask = Task { [weak self] in
            await client.connect(
                snapshotIntervalMs: interval,
                onState: { state in
                    let reconnected = await MainActor.run { () -> Bool in
                        guard self?.daemonTransportGeneration == transportGeneration else { return false }
                        if keepOpen, state == .connecting { return false }
                        let wasReconnecting: Bool
                        if case .reconnecting? = self?.connectionState {
                            wasReconnecting = true
                        } else {
                            wasReconnecting = false
                        }
                        self?.connectionState = state
                        return wasReconnecting && state == .open
                    }
                    // The stream came back after dropping (a sleep, a
                    // network blip): check the engine against the daemon
                    // this app holds, so a stale badge heals without a
                    // restart (#528). Off the stream's own loop, which
                    // must keep reading.
                    if reconnected {
                        Task { @MainActor in
                            await self?.reconcileHeldDaemon()
                        }
                    }
                },
                onEvent: { event in
                    await MainActor.run {
                        guard self?.daemonTransportGeneration == transportGeneration else { return }
                        self?.apply(event: event)
                    }
                }
            )
        }
        startDaemonHealthWatchdog()
    }

    func applySupervisorSnapshot(_ snapshot: DaemonSupervisionSnapshot) {
        // The supervisor invokes its callback serially, but this store must
        // hop onto MainActor. Ignore an older Task that arrives after a newer
        // snapshot rather than moving the visible state backwards.
        guard snapshot.revision > lastAppliedSupervisionRevision else { return }
        lastAppliedSupervisionRevision = snapshot.revision
        // Status observers run after the supervisor releases its lock, so a
        // terminal callback from lifecycle N can arrive while lifecycle N+1
        // is already running. Revision order alone cannot distinguish that
        // case; never let an older lifecycle mutate or tear down the live
        // store state for the current daemon.
        let currentSupervisorSnapshot = supervisor.supervisionSnapshot()
        guard snapshot.lifecycleEpoch >= currentSupervisorSnapshot.lifecycleEpoch else {
            return
        }
        daemonRestartStatus = snapshot.restartStatus
        daemonRestartCount = snapshot.restartCount
        daemonRestartEligibility = snapshot.restartEligibility

        switch snapshot.restartStatus {
        case .scheduled:
            daemonState = .crashed({
                if case .crashed(let status) = snapshot.state { return status }
                return nil
            }())
            startupPhase = .failed("MTPLX crashed; automatic restart is scheduled.")
            connectionState = .connecting
        case .restarting:
            daemonState = .starting
            startupPhase = .launching
            connectionState = .connecting
        case .runningAfterRestart(let attempt):
            clearStartupFailureTracking()
            daemonState = .running
            startupPhase = .ready
            guard snapshot.recoveryGeneration > recoveredAutomaticRestartGeneration else { return }
            recoveredAutomaticRestartGeneration = snapshot.recoveryGeneration
            Task { @MainActor [weak self] in
                await self?.recoverAfterAutomaticRestart(attempt: attempt)
            }
        case .exhausted(let attempts, let status):
            cleanupTerminalDaemonSessionIfNeeded(
                lifecycleEpoch: snapshot.lifecycleEpoch,
                terminalState: .crashed(status),
                terminalStartupPhase: .failed(
                    tr("MTPLX crashed repeatedly; automatic recovery stopped after %lld attempts.", attempts)
                ),
                terminalConnectionState: .failed(tr("Automatic restart circuit breaker is open."))
            )
        case .idle:
            // Normal startup phases remain owned by the explicit start path.
            // Terminal transitions must still mirror so a clean exit becomes
            // visible as .stopped instead of leaving stale .running chrome.
            switch snapshot.state {
            case .stopped:
                // Observers run outside the supervisor lock, so a newer
                // terminal snapshot can legitimately arrive before its prior
                // running snapshot. Lifecycle epochs make this idempotent
                // without depending on callback arrival order; epoch zero is
                // only the initial/no-daemon state and must never clear live
                // store state.
                guard snapshot.lifecycleEpoch > lastTerminalCleanupLifecycleEpoch
                else { break }
                if let loss = portLoss, loss.lifecycleEpoch == snapshot.lifecycleEpoch {
                    // The app let this daemon go because another server
                    // answers on its port (#528). Stopped would hide why.
                    cleanupTerminalDaemonSessionIfNeeded(
                        lifecycleEpoch: snapshot.lifecycleEpoch,
                        terminalState: .degraded(loss.reason),
                        terminalStartupPhase: .failed(loss.reason),
                        terminalConnectionState: .failed(loss.reason)
                    )
                    break
                }
                cleanupTerminalDaemonSessionIfNeeded(
                    lifecycleEpoch: snapshot.lifecycleEpoch,
                    terminalState: .stopped,
                    terminalStartupPhase: .idle,
                    terminalConnectionState: .idle
                )
            case .crashed:
                if case .crashed(let status) = snapshot.state {
                    cleanupTerminalDaemonSessionIfNeeded(
                        lifecycleEpoch: snapshot.lifecycleEpoch,
                        terminalState: .crashed(status),
                        terminalStartupPhase: .failed(tr("MTPLX crashed and is no longer running.")),
                        terminalConnectionState: .failed(tr("MTPLX crashed and is no longer running."))
                    )
                }
            case .starting, .warming, .running, .degraded, .stopping:
                break
            }
        }
    }

    private func cleanupTerminalDaemonSessionIfNeeded(
        lifecycleEpoch: Int,
        terminalState: DaemonState,
        terminalStartupPhase: DaemonStartupPhase,
        terminalConnectionState: MetricsConnectionState
    ) {
        let currentSupervisorSnapshot = supervisor.supervisionSnapshot()
        guard lifecycleEpoch >= currentSupervisorSnapshot.lifecycleEpoch else { return }
        guard lifecycleEpoch > lastTerminalCleanupLifecycleEpoch else { return }
        lastTerminalCleanupLifecycleEpoch = lifecycleEpoch
        // A daemon can exit cleanly or terminally crash without the user
        // pressing Stop. Mirror the local teardown, but never call
        // supervisor.stop() here: this is a notification from that supervisor
        // and re-entry would race it.
        if activeLaunchID != nil {
            // This is a terminal supervisor outcome, not an explicit user
            // Stop. Clear the ID so post-start work can no longer claim the
            // launch, but do not mark it user-cancelled: a run failure must
            // still surface as a visible failed/degraded startup.
            activeLaunchID = nil
        }
        let shouldRestoreFans = shouldRestoreFansAfterTerminalExit()
        let piHandoffsToStop = Array(launchedPiHandoffLeases.values)
        let hermesHandoffsToStop = Array(launchedHermesHandoffLeases.values)
        let agentCLIHandoffsToStop = Array(launchedAgentCLIHandoffLeases.values)
        let codexDesktopInstancesToStop = Array(launchedCodexDesktopInstances.values)
        let deepSeekHarnessServersToStop = Array(launchedDeepSeekHarnessServers)
        healthWatchTask?.cancel()
        healthWatchTask = nil
        streamTask?.cancel()
        streamTask = nil
        daemonTransportGeneration &+= 1
        lateHealthRecoveryTask?.cancel()
        lateHealthRecoveryTask = nil
        launchedPiAgentPIDs.removeAll()
        // Keep exact ownership until the asynchronous terminal gate proves
        // this remains a true terminal exit. Automatic recovery returns at
        // that gate, and a later explicit Stop must still be able to reap the
        // client it originally launched.
        piTerminalAgentRunning = false
        piTerminalAgentProcessIDs = []
        piTerminalLaunchCommand = nil
        piTerminalLaunchDetail = nil
        clientHandoffNotice = nil
        activeClientHandoffID = nil
        switch terminalState {
        case .crashed, .degraded:
            startupFailureBannerDismissed = false
        case .stopped:
            clearStartupFailureTracking()
        default:
            break
        }
        connectionState = terminalConnectionState
        startupPhase = terminalStartupPhase
        daemonState = terminalState
        clearLiveMetricsState()

        // Client terminal handoffs do not automatically exit just because the
        // daemon did. Reap them through the same serialized path as explicit
        // Stop, but do not call supervisor.stop(): this method is itself
        // running in response to that supervisor's termination notification.
        let previousTeardown = daemonTeardownTask
        daemonTeardownTask = Task { @MainActor [self] in
            await previousTeardown?.value
            // A new lifecycle waits for this teardown before starting. Keep
            // this second gate for delayed terminal callbacks: an old
            // callback must never reset a newer daemon's fan policy.
            let terminalLifecycleIsCurrent = {
                let latest = self.supervisor.supervisionSnapshot()
                // A greater epoch has already claimed the store. A smaller
                // epoch only occurs in synthetic observer-order tests, where
                // this terminal cleanup remains the most recent real session.
                guard latest.lifecycleEpoch <= lifecycleEpoch else { return false }
                guard latest.lifecycleEpoch == lifecycleEpoch else { return true }
                switch latest.restartStatus {
                case .scheduled, .restarting, .runningAfterRestart:
                    return false
                case .idle, .exhausted:
                    return true
                }
            }
            guard terminalLifecycleIsCurrent() else { return }
            if shouldRestoreFans {
                let restored = await restoreFansLocally(
                    successLog: "fan profile restored locally after daemon exit",
                    isCurrent: terminalLifecycleIsCurrent
                )
                guard terminalLifecycleIsCurrent() else { return }
                if !restored {
                    currentFanMode = nil
                    await supervisor.logs.append(
                        "fan restore fallback failed after daemon exit; check ThermalForge status",
                        stream: .system
                    )
                }
            }
            // Remove only the snapshot we are about to reap. A new lifecycle
            // may have acquired a different lease while this teardown waited.
            for lease in hermesHandoffsToStop {
                launchedHermesHandoffLeases.removeValue(forKey: lease.handoffID)
            }
            for lease in piHandoffsToStop {
                launchedPiHandoffLeases.removeValue(forKey: lease.handoffID)
            }
            for handoff in agentCLIHandoffsToStop {
                launchedAgentCLIHandoffLeases.removeValue(forKey: handoff.lease.handoffID)
            }
            for instance in codexDesktopInstancesToStop {
                launchedCodexDesktopInstances.removeValue(forKey: instance.processID)
            }
            for pid in deepSeekHarnessServersToStop {
                launchedDeepSeekHarnessServers.remove(pid)
            }
            let stoppedHermes = hermesHandoffsToStop.reduce(into: 0) { count, lease in
                if hermesIntegration.cancelTerminalHandoff(lease) { count += 1 }
            }
            if stoppedHermes > 0 {
                await supervisor.logs.append(
                    "stopped \(stoppedHermes) Hermes Terminal handoff(s) after daemon exit",
                    stream: .system
                )
            }
            let stoppedPi = piHandoffsToStop.reduce(into: 0) { count, lease in
                if piIntegration.cancelTerminalHandoff(lease) { count += 1 }
            }
            if stoppedPi > 0 {
                await supervisor.logs.append(
                    "stopped \(stoppedPi) Pi Terminal handoff(s) after daemon exit",
                    stream: .system
                )
            }
            await stopAgentCLIHandoffs(agentCLIHandoffsToStop, after: " after daemon exit")
            await stopCodexDesktopInstances(codexDesktopInstancesToStop, after: " after daemon exit")
            await stopDeepSeekHarnessServers(deepSeekHarnessServersToStop, after: " after daemon exit")
            await refreshLogs()
        }
    }

    var hasActiveDaemonTransportForTesting: Bool {
        streamTask != nil || healthWatchTask != nil
    }

    /// Records the processes created by the Pi Terminal handoff. Kept as one
    /// operation so lifecycle cleanup can safely snapshot and reap them.
    func recordLaunchedPiAgentProcessIDs(_ processIDs: [Int]) {
        launchedPiAgentPIDs.formUnion(processIDs)
        piTerminalAgentRunning = !launchedPiAgentPIDs.isEmpty
        piTerminalAgentProcessIDs = Array(launchedPiAgentPIDs).sorted()
    }

    /// Quitting Pi by hand tells the app nothing, so whoever shows "Pi
    /// running" asks here first: is the process still there, and still the one
    /// MTPLX opened? One system call for each.
    public func refreshPiTerminalAgentState() {
        let alive = launchedPiAgentPIDs.filter { pid in
            guard let lease = launchedPiHandoffLeases.values.first(where: { $0.processID == pid }) else {
                return kill(pid_t(pid), 0) == 0
            }
            return MTPLXTerminalHandoffLease.processHasExactHandoffID(pid_t(pid), handoffID: lease.handoffID)
        }.sorted()
        guard alive != piTerminalAgentProcessIDs else { return }
        piTerminalAgentProcessIDs = alive
        piTerminalAgentRunning = !alive.isEmpty
    }

    /// Registers the real ownership receipt and its presentation PID as one
    /// operation. Package tests use this narrow seam to exercise lifecycle
    /// cleanup without inventing a Terminal process discovery fixture.
    func recordLaunchedPiTerminalHandoffLease(_ lease: MTPLXTerminalHandoffLease) {
        launchedPiHandoffLeases[lease.handoffID] = lease
        recordLaunchedPiAgentProcessIDs([lease.processID])
    }

    /// Hermes has no Pi-style presentation state, but it still needs the
    /// exact receipt retained across automatic daemon recovery.
    func recordLaunchedHermesTerminalHandoffLease(_ lease: MTPLXTerminalHandoffLease) {
        launchedHermesHandoffLeases[lease.handoffID] = lease
    }

    func recordLaunchedAgentCLITerminalHandoffLease(
        _ lease: MTPLXTerminalHandoffLease,
        client: AgentCLIClient
    ) {
        launchedAgentCLIHandoffLeases[lease.handoffID] = (client, lease)
    }

    func recordLaunchedCodexDesktopInstance(_ instance: CodexDesktopInstance) {
        launchedCodexDesktopInstances[instance.processID] = instance
    }

    var codexDesktopInstanceProcessIDsForTesting: Set<Int32> {
        Set(launchedCodexDesktopInstances.keys)
    }

    /// Ends the Codex app copies MTPLX opened, each by its own process (off
    /// the main actor: a copy gets a few seconds to close its databases).
    private func stopCodexDesktopInstances(_ instances: [CodexDesktopInstance], after context: String) async {
        guard !instances.isEmpty else { return }
        let stopped = await Task.detached(priority: .userInitiated) {
            instances.reduce(into: 0) { count, instance in
                if CodexDesktopIntegration.end(instance) { count += 1 }
            }
        }.value
        if stopped > 0 {
            await supervisor.logs.append(
                "closed \(stopped) Codex app copy (pid \(instances.map { String($0.processID) }.joined(separator: ", ")))\(context)",
                stream: .system
            )
        }
    }

    var terminalHandoffLeaseIDsForTesting: Set<UUID> {
        Set(launchedPiHandoffLeases.keys)
            .union(launchedHermesHandoffLeases.keys)
            .union(launchedAgentCLIHandoffLeases.keys)
    }

    /// Reaps Claude Code and Codex handoffs by their exact receipts.
    private func stopAgentCLIHandoffs(
        _ handoffs: [(client: AgentCLIClient, lease: MTPLXTerminalHandoffLease)],
        after context: String
    ) async {
        for client in AgentCLIClient.allCases {
            let stopped = handoffs.filter { $0.client == client }.reduce(into: 0) { count, handoff in
                if agentCLIIntegration.cancelTerminalHandoff(handoff.lease) { count += 1 }
            }
            if stopped > 0 {
                await supervisor.logs.append(
                    "stopped \(stopped) \(client.displayName) Terminal handoff(s)\(context)",
                    stream: .system
                )
            }
        }
    }

    /// Applies one metrics event as the stream would. Each call counts as
    /// its own frame: the progress throttle's clock is rewound first.
    func applyMetricsEventForTesting(_ event: MetricsStreamEvent) {
        lastProgressPublishS = 0
        apply(event: event)
    }

    /// Package tests can exercise transport-failure policy without starting a
    /// real server just to drive the visible running state.
    func setDaemonStateForTesting(_ state: DaemonState, launchID: String? = nil) {
        daemonState = state
        activeLaunchID = launchID
    }

    /// Package tests can inspect live-health compute mode resolution without
    /// spawning a daemon.
    func setHealthForTesting(_ payload: HealthPayload?) {
        health = payload
    }

    private func recoverAfterAutomaticRestart(attempt: Int) async {
        let snapshot = supervisor.supervisionSnapshot()
        guard case .runningAfterRestart(let activeAttempt) = snapshot.restartStatus,
              activeAttempt == attempt,
              snapshot.lifecycleEpoch > 0
        else { return }
        await supervisor.logs.append(
            "app observed automatic daemon recovery (attempt \(attempt)); reconnecting metrics",
            stream: .system
        )
        // The supervisor has already passed its restart health check. One
        // immediate refresh miss is not confirmation that this daemon died;
        // the normal watchdog owns that decision with its two-miss policy.
        await beforePostStartRefresh()
        guard daemonSessionIsCurrent(
            lifecycleEpoch: snapshot.lifecycleEpoch,
            launchID: nil,
            recoveryGeneration: snapshot.recoveryGeneration
        ) else { return }
        _ = await refreshPostStartState(
            target: lastDaemonTarget,
            configuration: configuration,
            lifecycleEpoch: snapshot.lifecycleEpoch,
            recoveryGeneration: snapshot.recoveryGeneration
        )
        await refreshLogs()
    }

    /// View → Refresh and the toolbar refresh button (#528). The engine
    /// state comes first and does not depend on the data panels decoding:
    /// reconnect to the daemon this app holds, then reload the panels.
    public func refresh() async {
        await reconcileHeldDaemon()
        // The panels describe a running engine. Read from the port while the
        // engine starts, is degraded or is stopped, they show whatever
        // answers there, and a failed read during a model load reached the
        // unreachable-daemon path and reaped the loading daemon.
        guard daemonState == .running else { return }
        try? await refreshStaticState()
        try? await refreshSnapshot()
    }

    /// Who answered a healthy /health (#528).
    private enum HealthSource {
        /// The daemon this app runs: the answer carries its launch id.
        case heldDaemon
        /// Something else answers where the held daemon listens.
        case anotherServer(HeldDaemon)
        /// No daemon is held yet, or the held one has no launch id.
        case unattributed
        /// The supervisor holds something else than when the request went
        /// out (a restart, a stop or an adoption landed meanwhile). The
        /// answer describes a daemon that is no longer the app's: dropped,
        /// never acted on.
        case stale
    }

    /// `health` supplies the pid that Stop and the reap path signal and the
    /// watchdog's process evidence, so only an answer carrying the held
    /// daemon's launch id may become `health`. A server that took the port
    /// answers /health too. `hold` is what the supervisor held when the
    /// request went out: an answer from the daemon a restart replaced names
    /// the old launch id, and read against the replacement it looked like
    /// another server, which made the app reap its own new daemon.
    private func source(of payload: HealthPayload, askedOf hold: DaemonHold) -> HealthSource {
        guard supervisor.currentHold() == hold else { return .stale }
        guard case .held(let held) = hold,
              let heldLaunchID = held.launchID
        else { return .unattributed }
        return payload.startup?.launchId == heldLaunchID ? .heldDaemon : .anotherServer(held)
    }

    /// The pid /health reported for the daemon this app runs, when that
    /// answer carried the daemon's launch id. Stop and the reap path add it
    /// to the process family they signal (the model server can outlive its
    /// wrapper). A pid from any other answer may belong to a server that
    /// took the port, and is never signalled (#528).
    private func heldDaemonStartupPID() -> pid_t? {
        guard let startup = health?.startup,
              let pid = startup.pid,
              let launchID = startup.launchId,
              launchID == supervisor.activeLaunchID()
        else { return nil }
        return pid_t(pid)
    }

    /// Another server answers /health where this app's daemon listens: the
    /// daemon lost its port. Typically an adopted daemon exited (the app
    /// gets no exit callback for a process it did not launch) and
    /// `mtplx serve`, started in a terminal, took the port. The app lets its
    /// daemon go through the reap path, keeps the other server's pid out of
    /// `health` so Stop never signals it, and stays Degraded naming the
    /// other server rather than falling to Stopped (#528).
    /// `answer` is nil when the server did not identify itself (an
    /// undecodable /health, or 401/403) and the held daemon is known gone.
    private func releaseDaemonToAnotherServer(_ answer: HealthPayload?, held: HeldDaemon) {
        switch daemonState {
        case .stopped, .stopping, .crashed:
            return
        case .running, .warming, .starting, .degraded:
            break
        }
        let port = held.baseURL.port.map { String($0) } ?? held.baseURL.absoluteString
        let reason: String
        let identity: String
        if let answer {
            if let pid = answer.startup?.pid {
                reason = tr(
                    "Another MTPLX server holds port %@ (pid %@); this app is not connected to it.",
                    port,
                    String(pid)
                )
            } else {
                reason = tr("Another MTPLX server holds port %@; this app is not connected to it.", port)
            }
            let answeredLaunch = answer.startup?.launchId ?? "none"
            let answeredPID = answer.startup?.pid.map { String($0) } ?? "unknown"
            identity = "launch \(answeredLaunch), pid \(answeredPID)"
        } else {
            reason = tr("Another server holds port %@; this app is not connected to it.", port)
            identity = "it did not identify itself, and daemon launch \(held.launchID ?? "unknown") no longer runs"
        }
        if health?.startup?.launchId != held.launchID {
            health = nil
        }
        let heldLaunch = held.launchID ?? "unknown"
        let address = held.baseURL.absoluteString
        Task { [supervisor] in
            await supervisor.logs.append(
                "another server answers /health at \(address) (\(identity)); letting go of daemon launch \(heldLaunch) and leaving that server alone",
                stream: .system
            )
        }
        portLoss = (held.lifecycleEpoch, reason)
        reapDaemon(reason: reason)
    }

    /// Something answered at the held daemon's address without identifying
    /// itself (an undecodable /health, or 401/403). That proves a live
    /// server, not a live daemon of this app: an adopted daemon gives no
    /// exit callback, and one that exited left its port to whatever took
    /// it, which kept the badge Running for good (#528). If the held
    /// daemon's process is gone, let it go. Returns whether it did.
    private func releaseIfTheHeldDaemonIsGone(askedOf hold: DaemonHold) -> Bool {
        guard case .held(let held) = hold,
              supervisor.currentHold() == hold,
              !supervisor.heldDaemonIsRunning()
        else { return false }
        releaseDaemonToAnotherServer(nil, held: held)
        return true
    }

    /// The benchmark's readiness check: true only for an answer from the
    /// daemon the app holds. Another server on the held daemon's port ends
    /// the check with that server named; an answer from a server the app
    /// does not hold, or a stale one, is simply not a ready daemon.
    private func answerIsTheHeldDaemon(_ payload: HealthPayload, askedOf hold: DaemonHold) throws -> Bool {
        switch source(of: payload, askedOf: hold) {
        case .heldDaemon:
            return true
        case .anotherServer(let held):
            releaseDaemonToAnotherServer(payload, held: held)
            if case .degraded(let reason) = daemonState {
                throw BenchmarkDaemonReadinessError.startupFailed(reason)
            }
            throw BenchmarkDaemonReadinessError.unreachable(held.baseURL)
        case .unattributed:
            if case .none = hold, payload.startup?.launchId?.isEmpty != false {
                // A server the app never launched (no app launch id, such
                // as `mtplx serve` from a terminal) holds the configured
                // port. It is not the app's daemon, and loading a second
                // model beside it is not the benchmark's call: say so, as
                // Play's port check does.
                let port = String(configuration.port)
                throw BenchmarkDaemonReadinessError.startupFailed(
                    tr("Port %@ is held by an MTPLX server started outside the app. Press Ctrl-C in its terminal or run `mtplx stop --port %@`, then press Play.", port, port)
                )
            }
            // An app-owned daemon the app does not hold yet: the start that
            // follows adopts it, or replaces it when it no longer matches.
            return false
        case .stale:
            return false
        }
    }

    /// Reconnect the store to the daemon the supervisor already holds
    /// (#528). A start request that finds one, Refresh, and a live-stats
    /// stream that comes back after dropping all run this. It never
    /// launches, stops or restarts a daemon, never touches the fans, and
    /// keeps the metrics on screen.
    ///
    /// One /health probe, at the address the daemon was verified at, decides:
    /// - the held daemon answers healthy under its own launch id: the engine
    ///   is running. The badge says so, and a missing or dropped live-stats
    ///   stream and a missing watchdog start again.
    /// - a server answers there under another launch id, or none: this
    ///   app's daemon no longer holds its port. The app lets it go and
    ///   names the other server (`releaseDaemonToAnotherServer`).
    /// - no answer it can attribute (busy, 401, an undecodable payload):
    ///   nothing changes. A busy daemon stays Running and only the
    ///   watchdog decides that a silent one is gone (#487).
    func reconcileHeldDaemon() async {
        await awaitDaemonTeardown()
        // The probe and any restarted transport go to the address the held
        // daemon was verified at, which is `baseURL` while it is held.
        guard case .held(let held) = supervisor.currentHold() else { return }
        let stateBefore = daemonState
        // The supervisor can be healthy before startup edits have reached it.
        guard stateBefore != .stopping, !defersLiveSettingsUntilReady else { return }
        let probeClient = MTPLXAPIClient.livenessProbe(
            baseURL: held.baseURL,
            apiKey: activeAPIKey
        )
        let answer = await probeClient.livenessWithinDeadline(
            seconds: Self.watchdogProbeDeadlineSeconds
        )
        probeClient.session.finishTasksAndInvalidate()
        // A Stop, a reap, a swap or a newer daemon that arrived while the
        // probe was out owns the state now.
        guard supervisor.currentHold() == .held(held), daemonState == stateBefore else { return }
        guard case .healthy(let payload) = answer, payload.ok,
              let heldLaunchID = held.launchID
        else {
            switch answer {
            case .aliveUndecodable, .aliveUnauthorized:
                if releaseIfTheHeldDaemonIsGone(askedOf: .held(held)) {
                    return
                }
            case .healthy, .unreachable:
                break
            }
            if shouldProbeDaemonHealth, healthWatchTask == nil {
                startDaemonHealthWatchdog()
            }
            return
        }
        guard payload.startup?.launchId == heldLaunchID else {
            releaseDaemonToAnotherServer(payload, held: held)
            return
        }
        health = payload
        daemonUnresponsiveFor = nil
        currentFanMode = verifiedFanMode(from: payload)
            ?? currentFanMode
            ?? fanMode(for: configuration).rawValue
        // A recovery still waiting for some other launch has nothing to do.
        lateHealthRecoveryTask?.cancel()
        lateHealthRecoveryTask = nil
        if daemonState != .running {
            clearStartupFailureTracking()
            daemonState = .running
            startupPhase = .ready
        }
        if streamTask == nil || connectionState != .open {
            startMetricsStream()
        } else if healthWatchTask == nil {
            startDaemonHealthWatchdog()
        }
    }

    public func markDaemonUnreachable(reason: String) {
        Task { @MainActor [weak self] in
            await self?.markDaemonUnreachableUnlessAlive(reason: reason)
        }
    }

    private var shouldProbeDaemonHealth: Bool {
        switch daemonState {
        case .running, .warming:
            return true
        case .stopped, .starting, .degraded, .stopping, .crashed:
            return false
        }
    }

    /// Per-probe budget for the running-daemon watchdog. A healthy
    /// daemon answers /health in milliseconds even mid-decode; one
    /// that can't answer twice in a row within this window is wedged
    /// for UI purposes (QA-113's alive-but-unresponsive shape), not
    /// merely slow.
    private static let watchdogProbeDeadlineSeconds: TimeInterval = 10

    /// Issue #487: a daemon inside a long generation-final prefix commit
    /// answered nothing on /health for 19-25 s and was reaped on the second
    /// missed probe while its commit succeeded. A daemon whose process is
    /// alive and whose port still accepts a TCP connection is "busy", never
    /// dead; it is reaped only after this much unbroken silence, or the
    /// moment its process is gone or its port closes.
    private static let watchdogBusyGraceSeconds: TimeInterval = 90
    /// TCP handshake budget for the port half of the liveness evidence.
    private static let watchdogPortProbeSeconds: TimeInterval = 1

    private static func describe(_ reason: DaemonReapReason) -> String {
        switch reason {
        case .processGone:
            return "the daemon process is gone"
        case .portClosed:
            return "the daemon port no longer accepts connections"
        case .unresponsiveGraceExpired(let seconds):
            return "no /health answer for \(Int(seconds)) s with the process still alive"
        }
    }

    /// Process + port truth for the watchdog and the single-failure paths,
    /// gathered off the main actor. The daemon's own reported pid wins over
    /// the supervisor's root (the wrapper), an adopted daemon has neither
    /// and is judged by its port alone.
    private func gatherDaemonLivenessEvidence() async -> DaemonLivenessEvidence {
        let pid = heldDaemonStartupPID() ?? supervisor.daemonProcessIdentifier()
        // Alive means still the app's daemon, not merely an occupied pid
        // (#528): a pid is reused once its process has exited.
        let processAlive = pid.map { supervisor.pidRunsHeldDaemon($0) }
        let url = baseURL
        // Read the main-actor constant here; the detached probe must not
        // touch actor-isolated state.
        let portProbeSeconds = Self.watchdogPortProbeSeconds
        let portAccepting = await Task.detached(priority: .utility) {
            TCPConnectProbe.accepts(url: url, timeoutSeconds: portProbeSeconds)
        }.value
        return DaemonLivenessEvidence(processAlive: processAlive, portAccepting: portAccepting)
    }

    /// Liveness gate for the single-failure paths (a refresh that timed out,
    /// a chat stream that lost its connection). Those callers used to reap
    /// on ONE failed request; a daemon mid-commit fails exactly that way
    /// while alive. When process and port say alive the daemon is treated
    /// as busy and the watchdog keeps the decision; otherwise the old reap
    /// runs unchanged.
    private func markDaemonUnreachableUnlessAlive(reason: String) async {
        switch daemonState {
        case .running, .warming, .starting:
            break
        case .stopped, .degraded, .stopping, .crashed:
            return
        }
        let transportGeneration = daemonTransportGeneration
        let evidence = await gatherDaemonLivenessEvidence()
        guard daemonTransportGeneration == transportGeneration else { return }
        if evidence.indicatesLiveDaemon {
            await supervisor.logs.append(
                "daemon did not answer (\(reason)) but its process is alive and the port accepts connections; treating it as busy, the watchdog reaps only after \(Int(Self.watchdogBusyGraceSeconds)) s of silence",
                stream: .system
            )
            return
        }
        markDaemonUnreachableIfNeeded(reason: reason)
    }

    private func startDaemonHealthWatchdog() {
        healthWatchTask?.cancel()
        let watchdogTransportGeneration = daemonTransportGeneration
        let probeClient = MTPLXAPIClient.livenessProbe(
            baseURL: baseURL,
            apiKey: activeAPIKey
        )
        healthWatchTask = Task { @MainActor [weak self] in
            defer { probeClient.session.finishTasksAndInvalidate() }
            var tracker = DaemonLivenessTracker(
                missesBeforeReap: 2,
                busyGraceSeconds: Self.watchdogBusyGraceSeconds
            )
            var loggedUndecodable = false
            var loggedBusy = false
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 3_000_000_000)
                guard let self, !Task.isCancelled else { return }
                guard self.daemonTransportGeneration == watchdogTransportGeneration else { return }
                guard self.shouldProbeDaemonHealth else {
                    tracker.recordAnswer()
                    continue
                }
                let holdAtProbe = self.supervisor.currentHold()
                let liveness = await probeClient.livenessWithinDeadline(
                    seconds: Self.watchdogProbeDeadlineSeconds
                )
                guard !Task.isCancelled,
                      self.daemonTransportGeneration == watchdogTransportGeneration
                else { return }
                switch liveness {
                case .healthy(let health) where health.ok:
                    switch self.source(of: health, askedOf: holdAtProbe) {
                    case .stale:
                        // The daemon this probe asked is no longer the one
                        // held; the next round asks the current one.
                        continue
                    case .anotherServer(let held):
                        // The answer is not this app's daemon: an adopted
                        // daemon exited and another server took its port
                        // (#528). Its pid must never become `health`.
                        self.releaseDaemonToAnotherServer(health, held: held)
                        return
                    case .heldDaemon, .unattributed:
                        break
                    }
                    tracker.recordAnswer()
                    loggedBusy = false
                    if self.daemonUnresponsiveFor != nil {
                        self.daemonUnresponsiveFor = nil
                    }
                    if self.health != health {
                        self.health = health
                    }
                    // Keep the last-known mode when a probe can't verify:
                    // blanking here flipped the fan toggle to the "smart"
                    // nil-default every 3 s on daemons without a receipt.
                    let resolvedFanMode = self.verifiedFanMode(from: health)
                        ?? self.currentFanMode
                        ?? self.fanMode(for: self.configuration).rawValue
                    if self.currentFanMode != resolvedFanMode {
                        self.currentFanMode = resolvedFanMode
                    }
                    continue
                case .healthy:
                    // Answered but self-reported not-ok: treat as a miss so a
                    // daemon stuck unhealthy still gets reaped eventually.
                    break
                case .aliveUndecodable(let detail):
                    // The daemon answered 2xx - it is alive. A payload the
                    // app cannot decode is an app-schema bug, never grounds
                    // to kill a serving process (2026-07-06: the watchdog
                    // reaped a healthy daemon 95 s after an OpenCode run
                    // because one /health field stopped matching Codable).
                    // Unless the app's daemon no longer runs: then the
                    // answer comes from another server on its port (#528).
                    if self.releaseIfTheHeldDaemonIsGone(askedOf: holdAtProbe) {
                        return
                    }
                    tracker.recordAnswer()
                    self.daemonUnresponsiveFor = nil
                    if !loggedUndecodable {
                        guard self.daemonTransportGeneration == watchdogTransportGeneration else { return }
                        loggedUndecodable = true
                        let excerpt = String(detail.prefix(300))
                        await self.supervisor.logs.append(
                            "health payload undecodable; daemon is alive, watchdog standing down on schema (\(excerpt))",
                            stream: .system
                        )
                    }
                    continue
                case .aliveUnauthorized:
                    // 401/403 proves a live daemon; an API-key mismatch is a
                    // configuration problem, never grounds to reap. Unless
                    // the app's daemon no longer runs (#528).
                    if self.releaseIfTheHeldDaemonIsGone(askedOf: holdAtProbe) {
                        return
                    }
                    tracker.recordAnswer()
                    self.daemonUnresponsiveFor = nil
                    if !loggedUndecodable {
                        guard self.daemonTransportGeneration == watchdogTransportGeneration else { return }
                        loggedUndecodable = true
                        await self.supervisor.logs.append(
                            "health probe rejected with 401/403; daemon is alive, check the API key in Settings",
                            stream: .system
                        )
                    }
                    continue
                case .unreachable:
                    break
                }
                // A miss. Process + port truth decides (issue #487): a daemon
                // mid-commit is silent on /health for 20 s but alive.
                let evidence = await self.gatherDaemonLivenessEvidence()
                guard !Task.isCancelled,
                      self.daemonTransportGeneration == watchdogTransportGeneration
                else { return }
                let verdict = tracker.recordMiss(
                    evidence: evidence,
                    now: ProcessInfo.processInfo.systemUptime
                )
                switch verdict {
                case .waiting:
                    continue
                case .busy(let unresponsiveFor):
                    self.daemonUnresponsiveFor = unresponsiveFor
                    if !loggedBusy {
                        loggedBusy = true
                        await self.supervisor.logs.append(
                            "daemon has not answered /health for \(Int(unresponsiveFor)) s but its process is alive and the port accepts connections; treating it as busy (reap only after \(Int(Self.watchdogBusyGraceSeconds)) s of silence)",
                            stream: .system
                        )
                    }
                    continue
                case .reap(let why):
                    guard self.daemonTransportGeneration == watchdogTransportGeneration else { return }
                    await self.supervisor.logs.append(
                        "daemon watchdog reaping: \(Self.describe(why))",
                        stream: .system
                    )
                    self.markDaemonUnreachableIfNeeded(
                        reason: tr("MTPLX lost contact with the model server. Start it again.")
                    )
                    return
                }
            }
        }
    }

    private func markDaemonUnreachableIfNeeded(reason: String) {
        switch daemonState {
        case .running, .warming, .starting:
            break
        case .stopped, .degraded, .stopping, .crashed:
            return
        }
        reapDaemon(reason: reason)
    }

    /// Show `reason` as Degraded and stop the supervisor's daemon family in
    /// the background.
    private func reapDaemon(reason: String) {
        let startupPID = heldDaemonStartupPID()
        let wasAttached = attachedToOutsideServer
        // The reap stops the supervisor like Stop does; a start request
        // after it must launch rather than join a start the reap ended.
        stopGeneration &+= 1
        activeLaunchID = nil
        healthWatchTask?.cancel()
        healthWatchTask = nil
        streamTask?.cancel()
        streamTask = nil
        lateHealthRecoveryTask?.cancel()
        lateHealthRecoveryTask = nil
        connectionState = .failed(reason)
        startupFailureBannerDismissed = false
        daemonState = .degraded(reason)
        startupPhase = .failed(reason)
        daemonUnresponsiveFor = nil
        clearLiveMetricsState()

        let previousTeardown = daemonTeardownTask
        daemonTeardownTask = Task { @MainActor [self] in
            await previousTeardown?.value
            await supervisor.logs.append(
                "daemon became unreachable; reaping stale process family",
                stream: .system
            )
            let additionalPIDs = startupPID.map { [$0] } ?? []
            await supervisor.stop(graceSeconds: 1.0, additionalProcessIDs: additionalPIDs)
            if wasAttached {
                // The server the app showed is gone; nothing is attached.
                attachedToOutsideServer = false
                outsideServerNotice = nil
            }
            await refreshLogs()
        }
    }

    public func refreshLogs() async {
        logs = await supervisor.logs.snapshot()
    }

    /// The selected pack lives on a drive that is not plugged in. It is not
    /// missing: never offer to download it again onto this Mac (the #573
    /// shape, a picked folder swapped for a download); say which drive to
    /// plug in. Nil for a repo id, an available path or a plain missing one.
    func modelDriveNotConnectedMessage(for configuration: MTPLXAppConfiguration) -> String? {
        let selected = NSString(string: configuration.model).expandingTildeInPath
        let volume: String
        if selected.hasPrefix("/"),
           case .notConnected(let pathVolume) = SharedModelFolders.availability(of: selected) {
            volume = pathVolume
        } else if !selected.hasPrefix("/"),
                  let remembered = ModelFolderIndex.notConnectedPack(
                      for: configuration.model, library: configuration.modelLibrary
                  ),
                  downloadableModelOption(for: configuration.model)?
                      .installedLocalPath(in: configuration.modelLibrary) == nil {
            // A repo id whose pack was last seen on a drive that is unplugged
            // (and has no readable copy elsewhere).
            volume = remembered.volume
        } else {
            return nil
        }
        let folder = (selected as NSString).lastPathComponent
        let name = MTPLXModelOption.pickerCatalog(
            customModels: configuration.customModels,
            currentModel: configuration.model,
            modelLibrary: configuration.modelLibrary
        ).first(where: { $0.matches(configuration.model) })?.displayName
            ?? folder.replacingOccurrences(of: "--", with: "/")
        return tr(
            "%@ is on the drive %@, which is not connected. Plug it in and start again, or pick another model.",
            name,
            (volume as NSString).lastPathComponent
        )
    }

    /// The selected model is a folder of one's own, picked or built with
    /// Forge, and the folder was moved, renamed or deleted. Nobody has it for
    /// a download, so offering one ended in an error. Nil while the folder is
    /// there, and for a model that Hugging Face has.
    func modelFolderGoneMessage(for configuration: MTPLXAppConfiguration) -> String? {
        let selected = NSString(string: configuration.model).expandingTildeInPath
        guard selected.hasPrefix("/"), !FileManager.default.fileExists(atPath: selected) else { return nil }
        if let option = downloadableModelOption(for: configuration.model),
           MTPLXModelOption.normalizedHuggingFaceRepoID(option.hfModelID) != nil
           || option.installedLocalPath(in: configuration.modelLibrary) != nil
        {
            return nil
        }
        let folder = selected as NSString
        return tr(
            "%@ was moved, renamed or deleted. Put it back and start again, or pick another model. It was in %@.",
            MTPLXModelOption.localFolderModel(path: selected)?.displayName ?? folder.lastPathComponent,
            (folder.deletingLastPathComponent as NSString).abbreviatingWithTildeInPath
        )
    }

    /// What Start needs to know about the selected model's files, found
    /// off the main thread: the window keeps drawing while folders are read.
    private enum SelectedModelFiles: Sendable {
        /// Complete at the selected path, with what is wrong inside its
        /// weight files if anything is; or nothing the app can download.
        case ready(damage: ModelPackIntegrityReport?)
        /// A complete copy in one of the model folders.
        case installed(at: String)
        case missing(MTPLXModelOption)
    }

    private nonisolated static func selectedModelFiles(
        for configuration: MTPLXAppConfiguration
    ) async -> SelectedModelFiles {
        await Task.detached(priority: .userInitiated) {
            // The usual Start: a complete pack at the selected path. That
            // one folder is all it reads; the catalog of every installed
            // pack is built only when it is not there.
            let selectedPath = NSString(string: configuration.model).expandingTildeInPath
            if FileManager.default.fileExists(atPath: selectedPath),
               MTPLXModelOption.hasCompleteInstall(at: selectedPath)
            {
                // The model list may still be showing this pack as its
                // folder looks (the launch after an update). The one pack
                // Start loads is verified here, headers included.
                return .ready(damage: MTPLXModelOption.brokenPackReport(at: selectedPath))
            }
            let library = configuration.modelLibrary
            let option = MTPLXModelOption.pickerCatalog(
                customModels: configuration.customModels,
                currentModel: configuration.model,
                modelLibrary: library
            ).first(where: { $0.matches(configuration.model) })
                ?? MTPLXModelOption.customHuggingFaceModel(repoID: configuration.model)
            guard let option else { return .ready(damage: nil) }
            if let installedPath = option.installedLocalPath(in: library) {
                return .installed(at: installedPath)
            }
            return .missing(option)
        }.value
    }

    /// The selected model, when this Mac is too small for it. The engine
    /// would load itself first and then refuse, which reads as a failure.
    nonisolated static func modelTooLarge(
        for configuration: MTPLXAppConfiguration,
        macGiB: Double = HardwareInspector.memoryGiB
    ) -> MTPLXModelOption? {
        guard let model = MTPLXModelOption.option(matching: configuration.model),
              ModelMemoryNote(model: model, ramGiB: macGiB)?.runs == false
        else { return nil }
        return model
    }

    private func promptForModelDownloadIfNeeded(
        configuration: MTPLXAppConfiguration,
        target: LaunchTarget?,
        launchAction: PendingModelDownloadLaunchAction
    ) async -> Bool {
        let option: MTPLXModelOption
        if let tooLarge = Self.modelTooLarge(for: configuration) {
            // On disk or not: the sheet says which Mac the model needs and
            // offers no download.
            option = tooLarge
        } else {
            switch await Self.selectedModelFiles(for: configuration) {
            case .ready(let damage):
                if let damage { setPackIntegrityReport(damage, forPath: damage.directory) }
                return false
            case .installed(let installedPath):
                // Settings may have changed while the files were read: move the
                // model alone, and only if it is still the one that was asked.
                if configuration.model != installedPath, self.configuration.model == configuration.model {
                    self.configuration.model = installedPath
                    try? persistConfiguration(self.configuration)
                }
                return false
            case .missing(let missing):
                option = missing
            }
        }
        let library = configuration.modelLibrary

        let destination = modelDownloader.cachedModelPath(
            for: option.hfModelID,
            cacheRoot: library.primaryDirectory
        )
        pendingModelDownload = PendingModelDownload(
            repoID: option.hfModelID,
            displayName: option.displayName,
            shortName: option.shortName,
            target: target,
            launchAction: launchAction,
            totalBytes: option.sizeBytes > 0 ? option.sizeBytes : nil,
            destinationPath: destination.path,
            cacheRoot: destination.deletingLastPathComponent().path
        )
        modelDownloadProgress = nil
        modelDownloadFailure = nil
        clearStartupFailureTracking()
        // Asked over a running model, which goes on until the new one is here.
        if launchAction == .start {
            daemonState = .stopped
            startupPhase = .idle
        }
        return true
    }

    private func downloadableModelOption(for model: String) -> MTPLXModelOption? {
        let rows = MTPLXModelOption.pickerCatalog(
            customModels: configuration.customModels,
            currentModel: model,
            modelLibrary: configuration.modelLibrary
        )
        if let match = rows.first(where: { $0.matches(model) }) {
            return match
        }
        return MTPLXModelOption.customHuggingFaceModel(repoID: model)
    }

    func handleModelDownloadEvent(
        _ event: DownloadEvent,
        request: PendingModelDownload
    ) async {
        switch event {
        case .started(let path):
            modelDownloadFailure = nil
            modelDownloadProgress = DownloadProgressSnapshot(
                destinationPath: path,
                bytesOnDisk: 0,
                totalBytes: request.totalBytes,
                bytesPerSecond: 0,
                etaSeconds: nil,
                stalledSeconds: 0,
                isComplete: false,
                statusMessage: "Resolving files"
            )
        case .status(let message, let bytes, let total, let path):
            modelDownloadFailure = nil
            var snapshot = modelDownloadProgress ?? DownloadProgressSnapshot(
                destinationPath: path ?? request.destinationPath,
                bytesOnDisk: bytes ?? 0,
                totalBytes: total ?? request.totalBytes,
                bytesPerSecond: 0,
                etaSeconds: nil,
                stalledSeconds: 0,
                isComplete: false,
                statusMessage: message
            )
            if let path { snapshot.destinationPath = path }
            if let bytes { snapshot.bytesOnDisk = bytes }
            if let total { snapshot.totalBytes = total }
            snapshot.statusMessage = message
            snapshot.retry = nil
            modelDownloadProgress = snapshot
        case .progress(let bytes, let total, let smoothed, let eta):
            modelDownloadFailure = nil
            modelDownloadProgress = DownloadProgressSnapshot(
                destinationPath: modelDownloadProgress?.destinationPath ?? request.destinationPath,
                bytesOnDisk: bytes,
                totalBytes: total,
                bytesPerSecond: smoothed,
                etaSeconds: eta,
                stalledSeconds: 0,
                isComplete: false,
                statusMessage: "Downloading"
            )
        case .retrying(let retry):
            // The CLI is trying again by itself. The download is still
            // running: no failure, no Resume button, nothing to press.
            modelDownloadFailure = nil
            modelDownloadProgress = (modelDownloadProgress ?? DownloadProgressSnapshot(
                destinationPath: request.destinationPath,
                bytesOnDisk: 0,
                totalBytes: request.totalBytes,
                bytesPerSecond: 0,
                etaSeconds: nil,
                stalledSeconds: 0,
                isComplete: false
            )).waiting(on: retry)
        case .stalled(let seconds):
            modelDownloadFailure = nil
            if var snapshot = modelDownloadProgress {
                snapshot.stalledSeconds = seconds
                snapshot.bytesPerSecond = 0
                snapshot.etaSeconds = nil
                snapshot.statusMessage = tr("Waiting on Hugging Face")
                modelDownloadProgress = snapshot
            }
        case .complete(let bytes, let path):
            let downloader = modelDownloader
            let expectedRepo = request.repoID
            let report = await Task.detached(priority: .userInitiated) {
                downloader.verifyDownloadedPack(
                    at: path,
                    expectedRepoID: expectedRepo,
                    verifySafetensorsHeaders: true
                )
            }.value
            let canonicalPath = ModelLibrary.canonicalURL(for: path).path
            guard report.isValid else {
                packIntegrityReports[canonicalPath] = report
                modelDownloadProgress = DownloadProgressSnapshot(
                    destinationPath: path,
                    bytesOnDisk: bytes,
                    totalBytes: request.totalBytes ?? bytes,
                    bytesPerSecond: 0,
                    etaSeconds: nil,
                    stalledSeconds: 0,
                    isComplete: false,
                    statusMessage: "Incomplete"
                )
                modelDownloadFailure = report.recoveryMessage
                isModelDownloading = false
                modelDownloadTask = nil
                return
            }
            packIntegrityReports.removeValue(forKey: canonicalPath)
            modelDownloadFailure = nil
            modelDownloadProgress = DownloadProgressSnapshot(
                destinationPath: path,
                bytesOnDisk: bytes,
                totalBytes: request.totalBytes ?? bytes,
                bytesPerSecond: 0,
                etaSeconds: 0,
                stalledSeconds: 0,
                isComplete: true,
                statusMessage: "Ready"
            )
            isModelDownloading = false
            modelDownloadTask = nil
            // The last pack check has no row for a pack that just landed.
            // Held for its 6 hours it kept the new pack's drafter and
            // update actions out of the picker; the next look checks again.
            lastModelUpdateCheckAt = nil
            if beginPostDownloadTuneIfSupported(request: request, installedPath: path) {
                return
            }
            do {
                try await finishModelInstall(
                    repoID: request.repoID,
                    installedPath: path,
                    target: request.target,
                    launchAction: request.launchAction
                )
                clearModelDownloadAndTuneState()
            } catch {
                modelDownloadFailure = friendlyDownloadFailure(String(describing: error))
            }
        case .failed(_, let stderrTail):
            modelDownloadFailure = friendlyDownloadFailure(stderrTail)
            isModelDownloading = false
            modelDownloadTask = nil
        case .cancelled:
            isModelDownloading = false
            modelDownloadTask = nil
            if var snapshot = modelDownloadProgress, !snapshot.isComplete {
                snapshot.bytesPerSecond = 0
                snapshot.etaSeconds = nil
                snapshot.stalledSeconds = 0
                snapshot.statusMessage = tr("Paused")
                modelDownloadProgress = snapshot
            }
        }
    }

    public func runPendingModelTune() {
        guard let request = pendingModelTune, !isModelTuning else { return }
        modelTuneTask?.cancel()
        modelTuneFailure = nil
        modelTuneResult = nil
        modelTuneStatusMessage = tr("Preparing max fans and loading model")
        modelTuneCandidatesLanded = [:]
        isModelTuning = true
        let tuner = autoTuner
        modelTuneTask = Task { [weak self] in
            for await event in tuner.stream(modelPath: request.installedPath, candidates: request.candidates) {
                if Task.isCancelled { break }
                await MainActor.run {
                    self?.handleModelTuneEvent(event, request: request)
                }
            }
        }
    }

    public func skipPendingModelTune() {
        guard let request = pendingModelTune, !isModelTuning else { return }
        modelTuneFailure = nil
        modelTuneStatusMessage = nil
        modelTuneResult = nil
        modelTuneCandidatesLanded = [:]
        Task { @MainActor [weak self] in
            do {
                try self?.saveDownloadedModelInstall(
                    repoID: request.repoID,
                    installedPath: request.installedPath,
                    tuneResult: nil,
                    useSafeTuneDefault: true
                )
                try await self?.continueDownloadedModelLaunch(request)
                self?.clearModelDownloadAndTuneState()
            } catch {
                self?.modelTuneFailure = self?.friendlyDownloadFailure(String(describing: error))
            }
        }
    }

    public func startPendingTunedModel() {
        guard let request = pendingModelTune, !isModelTuning else { return }
        Task { @MainActor [weak self] in
            do {
                try await self?.continueDownloadedModelLaunch(request)
                self?.clearModelDownloadAndTuneState()
            } catch {
                self?.modelTuneFailure = self?.friendlyDownloadFailure(String(describing: error))
            }
        }
    }

    private func handleModelTuneEvent(_ event: TuneEvent, request: PendingModelTune) {
        guard pendingModelTune == request else { return }
        switch event {
        case .installingFanControl(let message):
            modelTuneStatusMessage = message
        case .started:
            modelTuneStatusMessage = tr("Preparing max fans and loading model")
        case .candidateLanded(let result):
            modelTuneStatusMessage = nil
            modelTuneCandidatesLanded[result.candidate] = result
        case .completed(let result):
            modelTuneStatusMessage = tr("Saved")
            modelTuneResult = result
            for entry in result.allCandidates {
                modelTuneCandidatesLanded[entry.candidate] = entry
            }
            isModelTuning = false
            modelTuneTask = nil
            do {
                try saveDownloadedModelInstall(
                    repoID: request.repoID,
                    installedPath: request.installedPath,
                    tuneResult: result,
                    useSafeTuneDefault: true
                )
            } catch {
                modelTuneFailure = friendlyDownloadFailure(String(describing: error))
            }
        case .failed(_, let stderrTail):
            modelTuneStatusMessage = nil
            modelTuneFailure = stderrTail.isEmpty ? tr("Tuning failed.") : stderrTail
            isModelTuning = false
            modelTuneTask = nil
        case .cancelled:
            modelTuneStatusMessage = nil
            isModelTuning = false
            modelTuneTask = nil
        }
    }

    private func beginPostDownloadTuneIfSupported(
        request: PendingModelDownload,
        installedPath: String
    ) -> Bool {
        let pathFamily = MTPLXModelOption.modelFamily(for: installedPath)
        let repoFamily = MTPLXModelOption.modelFamily(for: request.repoID)
        let family = pathFamily == "unknown" ? repoFamily : pathFamily
        let candidates = TuneCandidate.candidates(forFamily: family)
        guard !candidates.isEmpty else { return false }
        pendingModelTune = PendingModelTune(
            repoID: request.repoID,
            installedPath: installedPath,
            displayName: request.displayName,
            shortName: request.shortName,
            modelFamily: family,
            target: request.target,
            launchAction: request.launchAction,
            candidates: candidates
        )
        modelTuneCandidatesLanded = [:]
        modelTuneResult = nil
        modelTuneFailure = nil
        modelTuneStatusMessage = nil
        return true
    }

    private func finishModelInstall(
        repoID: String,
        installedPath: String,
        target: LaunchTarget?,
        launchAction: PendingModelDownloadLaunchAction
    ) async throws {
        try saveDownloadedModelInstall(
            repoID: repoID,
            installedPath: installedPath,
            tuneResult: nil,
            useSafeTuneDefault: false
        )
        switch launchAction {
        case .restart:
            try await applyConfiguration(configuration, restartIfRunning: true)
        case .start:
            await startDaemon(target: target)
        }
    }

    @discardableResult
    private func saveDownloadedModelInstall(
        repoID: String,
        installedPath: String,
        tuneResult: TuneResult?,
        useSafeTuneDefault: Bool
    ) throws -> MTPLXAppConfiguration {
        var next = configuration
        next.model = installedPath
        next.rememberCustomModel(repoID: repoID)
        let pathFamily = MTPLXModelOption.modelFamily(for: installedPath)
        let repoFamily = MTPLXModelOption.modelFamily(for: repoID)
        let family = pathFamily == "unknown" ? repoFamily : pathFamily
        if let tuneResult {
            next.saveTuneResult(
                modelPath: installedPath,
                repoID: repoID,
                family: family,
                result: tuneResult
            )
        } else if useSafeTuneDefault {
            next.saveSafeTunedDefault(
                modelPath: installedPath,
                repoID: repoID,
                family: family
            )
        }
        try saveSettings(next)
        return next
    }

    private func continueDownloadedModelLaunch(_ request: PendingModelTune) async throws {
        switch request.launchAction {
        case .restart:
            try await applyConfiguration(configuration, restartIfRunning: true)
        case .start:
            await startDaemon(target: request.target)
        }
    }

    private func clearModelDownloadAndTuneState() {
        configurationBehindQuestion = nil
        pendingModelDownload = nil
        modelDownloadProgress = nil
        modelDownloadFailure = nil
        clearModelTuneState()
    }

    private func clearModelTuneState() {
        modelTuneTask?.cancel()
        modelTuneTask = nil
        pendingModelTune = nil
        modelTuneCandidatesLanded = [:]
        modelTuneResult = nil
        modelTuneFailure = nil
        modelTuneStatusMessage = nil
        isModelTuning = false
    }

    private func friendlyDownloadFailure(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let lower = trimmed.lowercased()
        if lower.contains("401") || lower.contains("403") || lower.contains("gated") || lower.contains("private") {
            return tr("This Hugging Face repo is private or gated. Set HF_TOKEN or HUGGING_FACE_HUB_TOKEN, then try again.")
        }
        if lower.contains("no space left") || lower.contains("not enough free disk") {
            return tr("There is not enough free disk space to finish this download.")
        }
        if lower.contains("timed out") || lower.contains("network") || lower.contains("connection") {
            if MTPLXAppConfiguration.hfMirrorEnvironment(configuration.hfEndpoint) == nil {
                return tr("The download could not reach Hugging Face. Check the network connection and try again. If huggingface.co is blocked on your network, set an HF download mirror in Settings under Model > Downloads, for example https://hf-mirror.com.")
            }
            return tr("The download could not reach Hugging Face. Check the network connection and try again.")
        }
        return trimmed.isEmpty ? tr("Download failed. Try again.") : trimmed
    }

    /// The fan mode a launch of `configuration` runs with: the saved one,
    /// or Default where the saved one pins fans this Mac does not have. The
    /// same rule as the launch argv, so the store never waits for a ramp
    /// the launch did not ask for.
    private func fanMode(for configuration: MTPLXAppConfiguration) -> MTPLXFanMode {
        MTPLXFanMode.normalized(configuration.fanMode)
            .launchable(fanless: MTPLXFanHardware.isFanless(environment: commandBuilder.environment))
    }

    private func requiresStartupFanRamp(_ configuration: MTPLXAppConfiguration) -> Bool {
        MTPLXCommandBuilder.fanModePinsMaxFans(fanMode(for: configuration))
    }

    /// Every mode but Default sets the fans, so Stop has them to hand back.
    private func modeRequiresFanRestore(_ mode: String?) -> Bool {
        MTPLXFanMode.normalized(mode) != .default
    }

    private var canApplyFanModeLive: Bool {
        switch daemonState {
        case .running, .warming:
            return true
        default:
            return false
        }
    }

    /// Authoritative fan mode for UI controls: the live daemon's active mode
    /// while running or warming, otherwise the persisted launch preference in
    /// `configuration` (never the `"default"` hardware restore state written on
    /// Stop).
    public var effectiveFanMode: MTPLXFanMode {
        if canApplyFanModeLive, let currentFanMode {
            return MTPLXFanMode.normalized(currentFanMode)
        }
        return fanMode(for: configuration)
    }

    /// POST `/v1/mtplx/thermal/fan_mode {"mode": mode}` and update
    /// `currentFanMode` to whatever the daemon verified. On failure
    /// `currentFanMode` rolls back to the previous live value without
    /// clobbering concurrent `configuration` edits.
    public func setFanMode(_ mode: String) async throws {
        try await setFanMode(mode, isCurrent: nil, persistSelection: true)
    }

    /// Lifecycle-scoped variant used by post-start verification and tests.
    /// When `persistSelection` is `false`, the daemon is brought in line with
    /// the saved startup pin without ever rewriting `configuration.fanMode`.
    func setFanMode(
        _ mode: String,
        isCurrent: (() -> Bool)?,
        persistSelection: Bool = true
    ) async throws {
        guard isCurrent?() ?? true else { return }
        let previous = currentFanMode
        let fanMode = MTPLXFanMode.normalized(mode)
        let canonicalMode = fanMode.rawValue
        if persistSelection { fanModeApplyNotice = nil }
        if !canApplyFanModeLive {
            guard isCurrent?() ?? true else { return }
            if persistSelection {
                var next = configuration
                next.fanMode = canonicalMode
                next.pinFansAtMaxOnStart = MTPLXCommandBuilder.fanModePinsMaxFans(fanMode)
                guard isCurrent?() ?? true else { return }
                try saveSettings(next)
            }
            guard isCurrent?() ?? true else { return }
            currentFanMode = nil
            fanRestoreRequiredOnStop = false
            return
        }
        do {
            let pinsMaxFans = MTPLXCommandBuilder.fanModePinsMaxFans(fanMode)
            let result = try await fanModeSetter(
                apiClient,
                canonicalMode,
                pinsMaxFans,
                pinsMaxFans ? 25 : nil
            )
            guard isCurrent?() ?? true else { return }
            let reportedMode = result.currentMode.map { MTPLXFanMode.normalized($0) }
            if result.verified {
                let applied = reportedMode ?? fanMode
                currentFanMode = applied.rawValue
                fanRestoreRequiredOnStop = modeRequiresFanRestore(currentFanMode)
            } else if let reportedMode {
                currentFanMode = reportedMode.rawValue
                fanRestoreRequiredOnStop = fanRestoreRequiredOnStop || modeRequiresFanRestore(currentFanMode)
            } else {
                currentFanMode = previous
            }
            if persistSelection {
                // Keep the user's requested choice rather than letting an
                // unverified daemon fallback silently rewrite `fan_mode` to
                // `"default"` in settings.json.
                let modeToPersist = result.verified ? (reportedMode ?? fanMode) : fanMode
                var next = configuration
                next.fanMode = modeToPersist.rawValue
                next.pinFansAtMaxOnStart = MTPLXCommandBuilder.fanModePinsMaxFans(modeToPersist)
                guard isCurrent?() ?? true else { return }
                try saveSettings(next)
                if pinsMaxFans { noteWhetherMaxFansAreHeld() }
            }
        } catch {
            guard isCurrent?() ?? true else { return }
            currentFanMode = previous
            throw error
        }
    }

    /// Pull thermal detection + current mode + fan summary.
    public func refreshThermalStatus(isCurrent: (() -> Bool)? = nil) async {
        await beforeThermalStatusRefresh()
        let fetchedThermalStatus = try? await apiClient.thermalStatus()
        guard isCurrent?() ?? true else { return }
        if thermalStatus != fetchedThermalStatus {
            thermalStatus = fetchedThermalStatus
        }
        if let mode = fetchedThermalStatus?.values["current_mode"]?.stringValue, !mode.isEmpty {
            let normalized = MTPLXFanMode.normalized(mode).rawValue
            if currentFanMode != normalized {
                currentFanMode = normalized
            }
            fanRestoreRequiredOnStop = modeRequiresFanRestore(currentFanMode)
        }
    }

    /// Whether Stop (and Quit, which runs Stop) restores the fans. A server
    /// of this copy's own ran, or a fan mode is known to be set: yes, even
    /// when the state looks default. Nothing of the kind: no, whatever the
    /// saved preference says, because nothing here set the fans and someone
    /// else may have (another MTPLX copy, the fan tool itself).
    private func shouldRestoreFanModeOnStop() -> Bool {
        // A server started outside the app keeps the fans its owner set.
        if attachedToOutsideServer {
            return false
        }
        if ownServerRanSinceFanRestore || fanRestoreRequiredOnStop {
            return true
        }
        // A mode this copy knows is set. (An unknown mode is not one:
        // `MTPLXFanMode.normalized(nil)` reads as Smart, which made every
        // Stop restore.)
        if let mode = currentFanMode, modeRequiresFanRestore(mode) {
            return true
        }
        if health?.thermal?.actualRampVerified == true {
            return true
        }
        if let mode = thermalStatus?.values["current_mode"]?.stringValue?.lowercased(),
           mode == "max" || mode == "performance" {
            return true
        }
        return false
    }

    private func shouldRestoreFansAfterFailedStartup(phase: DaemonStartupPhase) -> Bool {
        guard requiresStartupFanRamp(configuration) else { return false }
        switch phase {
        case .waitingForOwnedHealth, .preparingForThisMac, .rampingFans, .warming:
            return true
        case .idle, .updatingRuntime, .installingDrafter, .launching, .ready, .failed:
            return fanRestoreRequiredOnStop || modeRequiresFanRestore(currentFanMode)
        }
    }

    /// Passive terminal cleanup must restore a verified or configured max
    /// startup ramp too. Unlike an explicit Stop, do not infer this from the
    /// default smart preference alone: no daemon-owned max ramp may have
    /// happened in that case, and a terminal callback must not create a new
    /// hardware side effect just because the app exited.
    private func shouldRestoreFansAfterTerminalExit() -> Bool {
        // A server started outside the app keeps the fans its owner set.
        if attachedToOutsideServer { return false }
        // Until the server has named its fan mode, the one it was started with
        // counts: an unknown mode reads as Smart, also after a Default start.
        if fanRestoreRequiredOnStop || modeRequiresFanRestore(currentFanMode ?? fanMode(for: configuration).rawValue) {
            return true
        }
        if health?.thermal?.actualRampVerified == true {
            return true
        }
        if let mode = thermalStatus?.values["current_mode"]?.stringValue?.lowercased(),
           mode == "max" || mode == "performance" {
            return true
        }
        // This also covers a stale post-start fan response that physically
        // succeeded but was intentionally not allowed to mutate store state.
        return requiresStartupFanRamp(configuration)
    }

    @discardableResult
    private func restoreFansLocally(
        successLog: String,
        isCurrent: (() -> Bool)? = nil
    ) async -> Bool {
        guard isCurrent?() ?? true else { return false }
        if attachedToOutsideServer {
            // Its fans belong to whoever started it; the app set nothing.
            return true
        }
        let restored = await localFanRestorer()
        // The physical restore may have completed while a newer daemon was
        // starting. Do not let this terminal lifecycle change its fan state,
        // warning, or log presentation after that handoff.
        guard isCurrent?() ?? true else { return false }
        if restored {
            fanRestoreRequiredOnStop = false
            ownServerRanSinceFanRestore = false
            currentFanMode = MTPLXFanMode.default.rawValue
            await supervisor.logs.append(successLog, stream: .system)
        } else if Self.liveThermalforgeForbidden() {
            await supervisor.logs.append(
                "fan restore not run: \(Self.forbidLiveThermalforgeKey) is set, the fan helper stays untouched",
                stream: .system
            )
        }
        return restored
    }

    /// The switch that keeps this process off the fans altogether: a run
    /// that pins them itself (an unattended benchmark holding them at max)
    /// sets it so that no Stop, Quit or crash cleanup here hands them back.
    nonisolated static let forbidLiveThermalforgeKey = "MTPLX_THERMALFORGE_FORBID_LIVE"

    nonisolated static func liveThermalforgeForbidden(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        switch environment[forbidLiveThermalforgeKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "1", "true", "yes", "on": return true
        default: return false
        }
    }

    /// Whether this process may run the fan helper: never inside a test
    /// run, never while the forbid switch is set.
    nonisolated static var fanHardwareAllowed: Bool {
        !isRunningUnderXCTest && !liveThermalforgeForbidden()
    }

    nonisolated private static func defaultThermalforgeCandidates() -> [String] {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        return [
            "\(home)/.mtplx/bin/thermalforge",
            "/opt/homebrew/bin/thermalforge",
            "/usr/local/bin/thermalforge"
        ]
    }

    /// Whether the fan helper reports every fan on auto. A read only: it
    /// sets nothing and logs nothing. True when the helper cannot be asked
    /// (a test run, the forbid switch, no helper installed), since nothing
    /// then contradicts a restore that already succeeded.
    nonisolated static func localFansReportAuto(
        candidates: [String]? = nil,
        hardwareAllowed: Bool = fanHardwareAllowed
    ) async -> Bool {
        guard hardwareAllowed else { return true }
        return await Task.detached(priority: .utility) {
            let candidates = candidates ?? defaultThermalforgeCandidates()
            guard let path = candidates.first(where: {
                FileManager.default.isExecutableFile(atPath: $0)
            }) else { return true }
            return thermalforgeReportsAuto(path)
        }.value
    }

    /// True inside an XCTest process. The fan restore drives real AppleSMC
    /// hardware, so a test run must never reach it: every store a test
    /// built without a `localFanRestorer` used to reset the Mac's fans.
    nonisolated static var isRunningUnderXCTest: Bool {
        let environment = ProcessInfo.processInfo.environment
        return environment["XCTestConfigurationFilePath"] != nil
            || environment["XCTestBundlePath"] != nil
            || NSClassFromString("XCTestCase") != nil
    }

    /// `candidates` and `marker` default to the real helper paths and the
    /// real `~/.mtplx/max-active.json`; tests pass their own, with
    /// `hardwareAllowed: true` for a stand-in helper. `sudoPath` is the
    /// privileged launcher tried first; nil (always, in a test run or under
    /// the forbid switch) runs the helper unprivileged only.
    nonisolated static func externalFanLockHeld() -> Bool {
        let env = ProcessInfo.processInfo.environment
        if env["XCTestConfigurationFilePath"] != nil { return false }
        let path = env["MTPLX_FAN_LOCK_PATH"].flatMap { $0.isEmpty ? nil : $0 }
            ?? "\(FileManager.default.homeDirectoryForCurrentUser.path)/.mtplx/locks/thermalforge-max.lock"
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        if flock(fd, LOCK_EX | LOCK_NB) == 0 {
            flock(fd, LOCK_UN)
            return false
        }
        return errno == EWOULDBLOCK
    }

    nonisolated static func restoreFanModeWithLocalThermalforge(
        candidates: [String]? = nil,
        marker: URL? = nil,
        hardwareAllowed: Bool = fanHardwareAllowed,
        sudoPath: String? = fanHardwareAllowed ? "/usr/bin/sudo" : nil
    ) async -> Bool {
        guard hardwareAllowed else { return false }
        if candidates == nil && externalFanLockHeld() { return false }
        return await Task.detached(priority: .utility) {
            let home = FileManager.default.homeDirectoryForCurrentUser.path
            let marker = marker ?? URL(fileURLWithPath: "\(home)/.mtplx/max-active.json")
            let candidates = candidates ?? defaultThermalforgeCandidates()
            for path in candidates where FileManager.default.isExecutableFile(atPath: path) {
                if restoreFanMode(withThermalforge: path, marker: marker, sudoPath: sudoPath) {
                    return true
                }
            }
            return false
        }.value
    }

    /// The commands that hand the fans back, in the order they are tried.
    /// Privileged first: the fans are set by root, so only a root `auto`
    /// resets them. The helper run unprivileged resets nothing, returns 0
    /// and still writes "Reset to Apple defaults" to the user's fan log:
    /// tried first, it left a false line there on every Stop. It stays as
    /// the fallback for a Mac with no passwordless rule for the helper.
    nonisolated static func fanRestoreInvocations(
        thermalforge path: String,
        sudoPath: String?
    ) -> [(executable: String, arguments: [String])] {
        var invocations: [(executable: String, arguments: [String])] = []
        if let sudoPath {
            invocations.append((sudoPath, ["-n", path, "auto"]))
        }
        invocations.append((path, ["auto"]))
        return invocations
    }

    nonisolated private static func restoreFanMode(
        withThermalforge path: String,
        marker: URL,
        sudoPath: String?
    ) -> Bool {
        let invocations = fanRestoreInvocations(thermalforge: path, sudoPath: sudoPath)
            .filter { FileManager.default.isExecutableFile(atPath: $0.executable) }

        for attempt in 0..<4 {
            for (executable, arguments) in invocations {
                let result = runFanCommand(executable: executable, arguments: arguments)
                guard result.exitCode == 0 else { continue }
                if thermalforgeReportsAuto(path) {
                    try? FileManager.default.removeItem(at: marker)
                    return true
                }
            }
            if attempt < 3 {
                Thread.sleep(forTimeInterval: 0.25)
            }
        }
        return false
    }

    nonisolated private static func thermalforgeReportsAuto(_ path: String) -> Bool {
        let result = runFanCommand(executable: path, arguments: ["status"])
        guard result.exitCode == 0,
              let data = result.stdout.data(using: .utf8),
              let payload = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            return false
        }
        guard let fans = payload["fans"] as? [[String: Any]], !fans.isEmpty else {
            return false
        }
        return fans.allSatisfy { fan in
            let mode = (fan["mode"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            let target = doubleValue(fan["target_rpm"])
            return mode == "auto" || (target.map { $0 <= 100 } ?? false)
        }
    }

    nonisolated private static func doubleValue(_ raw: Any?) -> Double? {
        if let number = raw as? NSNumber {
            return number.doubleValue
        }
        if let string = raw as? String {
            return Double(string)
        }
        return raw as? Double
    }

    private struct FanCommandResult {
        var exitCode: Int32
        var stdout: String
    }

    nonisolated private static func runFanCommand(
        executable: String,
        arguments: [String],
        timeout: TimeInterval = 20
    ) -> FanCommandResult {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        let stdout = Pipe()
        let stderr = Pipe()
        process.standardOutput = stdout
        process.standardError = stderr

        // Same contract as the runtime installer's watchdogged run() (#158):
        // drain pipes as data arrives (a child that fills the 64KB pipe
        // buffer before exit deadlocks a read-after-wait), and never wait
        // on a child without a deadline - a wedged thermalforge/sudo must
        // cost one timeout window, not park the restore loop forever. A
        // timeout returns a nonzero exit code, which the retry loops
        // already treat as "try the next invocation".
        let output = SubprocessTailBuffer(capacity: 16384)
        stdout.fileHandleForReading.readabilityHandler = { handle in
            let chunk = handle.availableData
            if !chunk.isEmpty { output.append(chunk) }
        }
        stderr.fileHandleForReading.readabilityHandler = { handle in
            _ = handle.availableData
        }
        defer {
            stdout.fileHandleForReading.readabilityHandler = nil
            stderr.fileHandleForReading.readabilityHandler = nil
        }

        let finished = DispatchSemaphore(value: 0)
        process.terminationHandler = { _ in finished.signal() }

        do {
            try process.run()
        } catch {
            return FanCommandResult(exitCode: 127, stdout: "")
        }
        if finished.wait(timeout: .now() + timeout) == .timedOut {
            process.terminate()
            if finished.wait(timeout: .now() + 5) == .timedOut {
                kill(process.processIdentifier, SIGKILL)
                _ = finished.wait(timeout: .now() + 2)
            }
            return FanCommandResult(exitCode: -2, stdout: output.snapshot())
        }
        return FanCommandResult(
            exitCode: process.terminationStatus,
            stdout: output.snapshot()
        )
    }

    func finishReadyDaemon(
        target: LaunchTarget?,
        configuration: MTPLXAppConfiguration,
        replaceExistingClient: Bool,
        launchID: String?,
        lifecycleEpoch: Int,
        postSettings: @MainActor (MTPLXAPIClient, MutableSettings) async throws -> MutableSettings = {
            try await $0.updateSettings($1)
        }
    ) async {
        func isCurrent() -> Bool {
            daemonSessionIsCurrent(lifecycleEpoch: lifecycleEpoch, launchID: launchID, recoveryGeneration: nil)
        }
        guard isCurrent() else { return }
        // Running enables Send. Apply only this launch's explicit changes
        // first, including any newer edit made during the settings request.
        while let launchID, let patch = takeLaunchEdits(id: launchID, model: configuration.model, target: target) {
            do {
                let updated = try await postSettings(apiClient, patch)
                guard isCurrent() else { return }
                if launchEdits == nil, configuration.model == self.configuration.model {
                    settings = updated
                }
            } catch {
                await supervisor.logs.append("could not apply startup edits: \(error)", stream: .system)
                guard isCurrent() else { return }
                configurationChangeFailure = error.localizedDescription
            }
        }
        clearStartupFailureTracking()
        daemonState = .running
        startupPhase = .ready
        recordSuccessfulModelLoad()
        let handoffCompleted = await launchClientHandoff(
            target: target,
            configuration: configuration,
            replaceExisting: replaceExistingClient,
            lifecycleEpoch: lifecycleEpoch,
            launchID: launchID
        )
        guard handoffCompleted else { return }
        await beforePostStartRefresh()
        guard isCurrent() else { return }
        _ = await refreshPostStartState(
            target: target,
            configuration: configuration,
            lifecycleEpoch: lifecycleEpoch,
            recoveryGeneration: nil
        )
    }

    private func launchClientHandoff(
        target: LaunchTarget?,
        configuration: MTPLXAppConfiguration,
        replaceExisting: Bool,
        lifecycleEpoch: Int,
        launchID: String?
    ) async -> Bool {
        guard daemonSessionIsCurrent(
            lifecycleEpoch: lifecycleEpoch,
            launchID: launchID,
            recoveryGeneration: nil
        ) else { return false }
        let isCurrent = {
            self.daemonSessionIsCurrent(
                lifecycleEpoch: lifecycleEpoch,
                launchID: launchID,
                recoveryGeneration: nil
            )
        }
        await syncClientWindowWithDaemon(target: target, configuration: configuration)
        guard isCurrent() else { return false }
        // What the last start said is over, and a client that takes its time is
        // announced: it has not failed, and nobody has forgotten it.
        clientHandoffNotice = nil
        let announcement = Task { @MainActor in
            try await Task.sleep(for: .seconds(3))
            guard !Task.isCancelled, let target, isCurrent() else { return }
            clientHandoffNotice = .opening(target)
        }
        defer {
            announcement.cancel()
            if clientHandoffNotice?.isOpening == true { clientHandoffNotice = nil }
        }
        if target == .hermes {
            let handoffID = UUID()
            guard await launchHermesTerminalHandoff(
                configuration: configuration,
                replaceExisting: replaceExisting,
                isCurrent: isCurrent,
                handoffID: handoffID
            ) else { return false }
        }
        if target == .openCode {
            let handoffID = UUID()
            guard isCurrent() else { return false }
            await beforeClientHandoffLaunch(.openCode)
            guard isCurrent() else { return false }
            // OpenCode Desktop by default; OpenCode's terminal UI when a
            // terminal is picked for it (Settings, or `opencode_opens_in`).
            let inTerminal = ClientOpenings.currentSurface(.openCode) == ClientOpenings.terminalChoice
            let desktop = inTerminal
                ? await openCodeIntegration.launchInTerminal(configuration: configuration)
                : await openCodeIntegration.reloadDesktopAfterDaemonReady(
                    servedModelID: OpenCodeIntegration.modelID(for: configuration.model),
                    isCurrent: isCurrent
                )
            guard continueOpenCodeHandoff(desktop, handoffID: handoffID, isCurrent: isCurrent) else {
                return false
            }
            let notice = inTerminal
                ? ClientHandoffNotice(
                    target: .openCode,
                    status: desktop.didOpen ? tr("OpenCode opened") : tr("OpenCode did not open"),
                    detail: desktop.detail,
                    isWarning: !desktop.didOpen
                )
                : ClientHandoffNotice.openCode(result: desktop)
            guard continueOpenCodeHandoff(desktop, handoffID: handoffID, isCurrent: isCurrent) else {
                return false
            }
            clientHandoffNotice = notice
            activeClientHandoffID = handoffID
            guard continueOpenCodeHandoff(desktop, handoffID: handoffID, isCurrent: isCurrent) else {
                return false
            }
            await supervisor.logs.append(
                "OpenCode \(inTerminal ? "terminal" : "Desktop") handoff \(desktop.action.rawValue): \(desktop.detail)",
                stream: .system
            )
            guard continueOpenCodeHandoff(desktop, handoffID: handoffID, isCurrent: isCurrent) else {
                return false
            }
        }
        if target == .pi {
            let handoffID = UUID()
            guard await launchPiTerminalHandoff(
                configuration: configuration,
                replaceExisting: replaceExisting,
                isCurrent: isCurrent,
                handoffID: handoffID
            ) else { return false }
        }
        if let client = AgentCLIClient(target: target) {
            let handoffID = UUID()
            guard await launchAgentCLITerminalHandoff(
                client: client,
                configuration: configuration,
                replaceExisting: replaceExisting,
                isCurrent: isCurrent,
                handoffID: handoffID
            ) else { return false }
        }
        if target == .deepseekHarness {
            guard await launchDeepSeekHarnessHandoff(
                configuration: configuration,
                replaceExisting: replaceExisting,
                isCurrent: isCurrent
            ) else { return false }
        }
        guard isCurrent() else { return false }
        onDaemonReady?(target)
        return isCurrent()
    }

    /// DeepSeek Harness on the daemon that just came up, through `mtplx
    /// connect deepseek-harness --open` (its browser app by default, its
    /// terminal app when a terminal is picked for it). A browser-app server
    /// from an earlier Start is ended first, so the new one serves this
    /// daemon's model and window.
    private func launchDeepSeekHarnessHandoff(
        configuration: MTPLXAppConfiguration,
        replaceExisting: Bool,
        isCurrent: @escaping () -> Bool
    ) async -> Bool {
        guard isCurrent() else { return false }
        let previous = Array(launchedDeepSeekHarnessServers)
        if replaceExisting, !previous.isEmpty {
            launchedDeepSeekHarnessServers.removeAll()
            await stopDeepSeekHarnessServers(previous, after: " before reopening it")
            guard isCurrent() else { return false }
        } else if !previous.isEmpty {
            return isCurrent()
        }
        await beforeClientHandoffLaunch(.deepseekHarness)
        guard isCurrent() else { return false }
        let handoffID = UUID()
        let launch = await deepSeekHarnessIntegration.launch(
            host: configuration.host,
            port: configuration.port,
            apiKey: activeAPIKey,
            workspace: PiIntegration.resolvedWorkspacePath(configuration: configuration),
            executablePath: configuration.executablePath,
            servedModelID: health?.model
        )
        if let pid = launch.processID {
            launchedDeepSeekHarnessServers.insert(pid)
        }
        guard isCurrent() else {
            if let pid = launch.processID {
                launchedDeepSeekHarnessServers.remove(pid)
                await stopDeepSeekHarnessServers([pid], after: " (launch superseded)")
            }
            return false
        }
        await supervisor.logs.append(
            "DeepSeek Harness handoff \(launch.opened ? "launched" : "unavailable"): \(launch.detail); command: \(launch.command)",
            stream: .system
        )
        guard isCurrent() else { return false }
        clientHandoffNotice = ClientHandoffNotice(
            target: .deepseekHarness,
            status: launch.opened
                ? (launch.surface == "web"
                    ? tr("DeepSeek Harness opened in your browser")
                    : tr("%@ opened in %@", "DeepSeek Harness", launch.terminal ?? "Terminal"))
                : tr("DeepSeek Harness did not open"),
            detail: launch.detail,
            isWarning: !launch.opened
        )
        activeClientHandoffID = handoffID
        return isCurrent()
    }

    /// Ends the DeepSeek Harness browser-app servers MTPLX started (off the
    /// main actor: each gets a few seconds to close its sessions).
    private func stopDeepSeekHarnessServers(_ pids: [Int32], after context: String) async {
        guard !pids.isEmpty else { return }
        let stopped = await Task.detached(priority: .userInitiated) {
            pids.reduce(into: 0) { count, pid in
                if DeepSeekHarnessIntegration.end(processID: pid) { count += 1 }
            }
        }.value
        if stopped > 0 {
            await supervisor.logs.append(
                "stopped \(stopped) DeepSeek Harness browser app server(s)\(context)",
                stream: .system
            )
        }
    }

    /// Brings Pi's or OpenCode's window to the one the running daemon
    /// executes (`/health` `execution_window`) before the client launches.
    /// The write before the daemon started could only use the window setting,
    /// which on 2026-09-29 told Pi 262,144 tokens the engine could not serve.
    private func syncClientWindowWithDaemon(
        target: LaunchTarget?,
        configuration: MTPLXAppConfiguration
    ) async {
        guard target == .pi || target == .openCode,
              let served = health?.executionWindow,
              served.tokens > 0
        else { return }
        do {
            if target == .openCode {
                let result = try openCodeIntegration.sync(
                    configuration: configuration,
                    servedWindow: served,
                    liveVision: health?.vision?.enabled
                )
                if result.didChange {
                    await supervisor.logs.append(
                        "OpenCode window set to the daemon's \(served.tokens) tokens, output limit \(OpenCodeIntegration.outputLimit(forContextWindow: served.tokens))",
                        stream: .system
                    )
                }
            }
            if target == .pi {
                let result = try piIntegration.sync(
                    configuration: configuration,
                    servedWindow: served,
                    liveVision: health?.vision?.enabled
                )
                if result.didChange {
                    await supervisor.logs.append(
                        "Pi window set to the daemon's \(served.tokens) tokens",
                        stream: .system
                    )
                }
            }
        } catch {
            await supervisor.logs.append(
                "could not set the client window from the daemon: \(String(describing: error))",
                stream: .system
            )
        }
    }

    private func refreshPostStartState(
        target: LaunchTarget?,
        configuration: MTPLXAppConfiguration,
        lifecycleEpoch: Int,
        recoveryGeneration: Int?
    ) async -> Bool {
        guard daemonSessionIsCurrent(
            lifecycleEpoch: lifecycleEpoch,
            launchID: nil,
            recoveryGeneration: recoveryGeneration
        ) else { return false }
        do {
            try await refreshStaticState(isCurrent: {
                self.daemonSessionIsCurrent(
                    lifecycleEpoch: lifecycleEpoch,
                    launchID: nil,
                    recoveryGeneration: recoveryGeneration
                )
            }, markUnreachableOnTransportFailure: recoveryGeneration == nil)
        } catch {
            await supervisor.logs.append(
                "post-start state refresh failed: \(String(describing: error))",
                stream: .system
            )
        }
        guard daemonSessionIsCurrent(
            lifecycleEpoch: lifecycleEpoch,
            launchID: nil,
            recoveryGeneration: recoveryGeneration
        ) else { return false }
        // Never push the next model's pending settings into this one or
        // overwrite the settings of a server started outside the app.
        if !attachedToOutsideServer, configuration.model == self.configuration.model {
            do {
                try await flushFreshLaunchLiveOnlySettingsIfNeeded(isCurrent: {
                    self.daemonSessionIsCurrent(
                        lifecycleEpoch: lifecycleEpoch,
                        launchID: nil,
                        recoveryGeneration: recoveryGeneration
                    )
                })
            } catch {
                await supervisor.logs.append(
                    "post-start settings sync failed: \(String(describing: error))",
                    stream: .system
                )
            }
        }
        guard daemonSessionIsCurrent(
            lifecycleEpoch: lifecycleEpoch,
            launchID: nil,
            recoveryGeneration: recoveryGeneration
        ) else { return false }
        guard await startMetricsAndRefreshThermal(
            lifecycleEpoch: lifecycleEpoch,
            recoveryGeneration: recoveryGeneration
        ) else { return false }
        if attachedToOutsideServer {
            startupPhase = .ready
        } else {
            do {
                try await verifyPinnedFansAfterStartup(
                    configuration: self.configuration,
                    isCurrent: {
                        self.daemonSessionIsCurrent(
                            lifecycleEpoch: lifecycleEpoch,
                            launchID: nil,
                            recoveryGeneration: recoveryGeneration
                        )
                    }
                )
            } catch {
                guard daemonSessionIsCurrent(
                    lifecycleEpoch: lifecycleEpoch,
                    launchID: nil,
                    recoveryGeneration: recoveryGeneration
                ) else { return false }
                startupPhase = .ready
                await supervisor.logs.append(
                    "post-start fan verification failed: \(String(describing: error))",
                    stream: .system
                )
            }
        }
        return daemonSessionIsCurrent(
            lifecycleEpoch: lifecycleEpoch,
            launchID: nil,
            recoveryGeneration: recoveryGeneration
        )
    }

    func startMetricsAndRefreshThermal(
        lifecycleEpoch: Int,
        recoveryGeneration: Int?
    ) async -> Bool {
        guard daemonSessionIsCurrent(
            lifecycleEpoch: lifecycleEpoch,
            launchID: nil,
            recoveryGeneration: recoveryGeneration
        ) else { return false }
        startMetricsStream()
        let startedTransportGeneration = daemonTransportGeneration
        await refreshThermalStatus(isCurrent: {
            self.daemonSessionIsCurrent(
                lifecycleEpoch: lifecycleEpoch,
                launchID: nil,
                recoveryGeneration: recoveryGeneration
            )
        })
        guard daemonSessionIsCurrent(
            lifecycleEpoch: lifecycleEpoch,
            launchID: nil,
            recoveryGeneration: recoveryGeneration
        ) else {
            // A newer lifecycle may have started its own stream while this
            // lifecycle awaited thermal status. Only cancel the stream whose
            // generation we created.
            if daemonTransportGeneration == startedTransportGeneration {
                streamTask?.cancel()
                streamTask = nil
                daemonTransportGeneration &+= 1
            }
            return false
        }
        return true
    }

    private func daemonSessionIsCurrent(
        lifecycleEpoch: Int,
        launchID: String?,
        recoveryGeneration: Int?
    ) -> Bool {
        let snapshot = supervisor.supervisionSnapshot()
        guard snapshot.lifecycleEpoch == lifecycleEpoch,
              snapshot.state == .running
        else { return false }
        if let launchID,
           (activeLaunchID != launchID || cancelledLaunchIDs.contains(launchID)) {
            return false
        }
        if let recoveryGeneration,
           snapshot.recoveryGeneration != recoveryGeneration {
            return false
        }
        return true
    }

    private func verifyPinnedFansAfterStartup(
        configuration: MTPLXAppConfiguration,
        isCurrent: @escaping () -> Bool
    ) async throws {
        guard requiresStartupFanRamp(configuration) else { return }
        guard isCurrent() else { return }
        startupPhase = .rampingFans
        defer { if isCurrent() { noteWhetherMaxFansAreHeld() } }
        try await setFanMode(
            MTPLXFanMode.max.rawValue,
            isCurrent: isCurrent,
            persistSelection: false
        )
        guard isCurrent() else { return }
        await refreshThermalStatus(isCurrent: isCurrent)
        guard isCurrent() else { return }
        startupPhase = .ready
    }

    /// Max was asked of a running engine. When the fans are not held, the
    /// readout says Default, which is what they are on, and one sentence
    /// says why. Never Max on screen while macOS runs the fans.
    private func noteWhetherMaxFansAreHeld() {
        if let currentFanMode, MTPLXFanMode.normalized(currentFanMode) == .max {
            fanModeApplyNotice = nil
            return
        }
        // No mode reported would read as the saved one, which is Max.
        if currentFanMode == nil { currentFanMode = MTPLXFanMode.default.rawValue }
        fanModeApplyNotice = tr(
            "Max is saved, but MTPLX cannot hold the fans right now: its fan helper is missing or has lost its permission. The model runs, and macOS runs the fans."
        )
    }

    /// Install the fan helper (macOS asks for the password once), then
    /// put the running engine on the saved Max. The engine has already
    /// failed to hold the fans, so nothing is asked first: a helper that
    /// is on disk without its permission also reports itself available.
    public func setUpFanControl() async {
        guard !settingUpFanControl else { return }
        guard fanControlSetup != nil || Self.fanHardwareAllowed else { return }
        settingUpFanControl = true
        defer { settingUpFanControl = false }
        let environment = commandBuilder.environment
        let executablePath = configuration.executablePath
        let setup = fanControlSetup ?? {
            await Task.detached(priority: .userInitiated) {
                do {
                    let executable = try MTPLXCommandBuilder.resolveInstalledExecutable(
                        explicitPath: executablePath,
                        environment: environment
                    )
                    return FanControlInstaller(processEnvironment: environment)
                        .install(executable: executable, subprocess: SubprocessInterruptBox())
                } catch {
                    let message = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
                    return FanControlSetupResult(ok: false, exitCode: nil, message: message)
                }
            }.value
        }
        let result = await setup()
        guard result.ok else {
            fanModeApplyNotice = result.message
            return
        }
        fanModeApplyNotice = nil
        guard canApplyFanModeLive, requiresStartupFanRamp(configuration) else { return }
        try? await setFanMode(MTPLXFanMode.max.rawValue, isCurrent: nil, persistSelection: false)
        noteWhetherMaxFansAreHeld()
    }

    private func launchHermesTerminalHandoff(
        configuration: MTPLXAppConfiguration,
        replaceExisting: Bool,
        isCurrent: @escaping () -> Bool,
        handoffID: UUID
    ) async -> Bool {
        guard isCurrent() else { return false }
        if replaceExisting {
            let stopped = launchedHermesHandoffLeases.values.reduce(into: 0) { count, lease in
                if hermesIntegration.cancelTerminalHandoff(lease) { count += 1 }
            }
            launchedHermesHandoffLeases.removeAll()
            guard isCurrent() else { return false }
            if stopped > 0 {
                guard isCurrent() else { return false }
                await supervisor.logs.append(
                    "stopped \(stopped) previous Hermes Terminal handoff(s)",
                    stream: .system
                )
                guard isCurrent() else { return false }
            }
        } else if !launchedHermesHandoffLeases.isEmpty {
            return isCurrent()
        }

        // Desktop-first (2026-07-16): the built Hermes Desktop app is the
        // default handoff, matching the OpenCode card's flow; CLI-only
        // installs keep the Terminal path.
        guard isCurrent() else { return false }
        await beforeClientHandoffLaunch(.hermes)
        guard isCurrent() else { return false }
        let launch = await hermesIntegration.launch(
            configuration: configuration,
            isCurrent: isCurrent
        )
        guard isCurrent() else {
            reapStaleHermesHandoff(launch, handoffID: handoffID)
            return false
        }
        if let lease = launch.terminalHandoffLease {
            recordLaunchedHermesTerminalHandoffLease(lease)
        }
        if let notice = ClientHandoffNotice.hermes(result: launch) {
            guard isCurrent() else {
                reapStaleHermesHandoff(launch, handoffID: handoffID)
                return false
            }
            clientHandoffNotice = notice
            activeClientHandoffID = handoffID
        }
        guard isCurrent() else {
            reapStaleHermesHandoff(launch, handoffID: handoffID)
            return false
        }
        await supervisor.logs.append(
            "Hermes handoff \(launch.action.rawValue): \(launch.detail)",
            stream: .system
        )
        guard isCurrent() else {
            reapStaleHermesHandoff(launch, handoffID: handoffID)
            return false
        }
        return true
    }

    private func launchPiTerminalHandoff(
        configuration: MTPLXAppConfiguration,
        replaceExisting: Bool,
        isCurrent: @escaping () -> Bool,
        handoffID: UUID
    ) async -> Bool {
        guard isCurrent() else { return false }
        if replaceExisting && !launchedPiHandoffLeases.isEmpty {
            let stopped = launchedPiHandoffLeases.values.reduce(into: 0) { count, lease in
                if piIntegration.cancelTerminalHandoff(lease) { count += 1 }
            }
            launchedPiHandoffLeases.removeAll()
            launchedPiAgentPIDs.removeAll()
            piTerminalAgentRunning = false
            piTerminalAgentProcessIDs = []
            if stopped > 0 {
                guard isCurrent() else { return false }
                await supervisor.logs.append(
                    "stopped \(stopped) previous Pi Terminal handoff(s)",
                    stream: .system
                )
                guard isCurrent() else { return false }
            }
        } else if !replaceExisting && !launchedPiHandoffLeases.isEmpty {
            return isCurrent()
        }

        guard isCurrent() else { return false }
        // The last Pi's card reads "Pi not detected" while the new one opens.
        piTerminalLaunchCommand = nil
        piTerminalLaunchDetail = nil
        await beforeClientHandoffLaunch(.pi)
        guard isCurrent() else { return false }
        let launch = await piIntegration.launchInTerminal(
            configuration: configuration,
            isCurrent: isCurrent
        )
        guard isCurrent() else {
            reapStalePiHandoff(launch, handoffID: handoffID)
            return false
        }
        if let lease = launch.terminalHandoffLease {
            recordLaunchedPiTerminalHandoffLease(lease)
        }
        if launch.terminalHandoffLease == nil {
            recordLaunchedPiAgentProcessIDs(launch.launchedProcessIDs)
        }
        piTerminalLaunchCommand = launch.command
        piTerminalLaunchDetail = launch.detail
        clientHandoffNotice = ClientHandoffNotice.pi(result: launch)
        activeClientHandoffID = handoffID
        guard isCurrent() else {
            reapStalePiHandoff(launch, handoffID: handoffID)
            return false
        }
        await supervisor.logs.append(
            "Pi handoff \(launch.action.rawValue): \(launch.detail)",
            stream: .system
        )
        guard isCurrent() else {
            reapStalePiHandoff(launch, handoffID: handoffID)
            return false
        }
        return true
    }

    /// Claude Code or Codex in Terminal, on the daemon that just came up: its
    /// address, its key, the model it serves and the window it executes.
    private func launchAgentCLITerminalHandoff(
        client: AgentCLIClient,
        configuration: MTPLXAppConfiguration,
        replaceExisting: Bool,
        isCurrent: @escaping () -> Bool,
        handoffID: UUID
    ) async -> Bool {
        guard isCurrent() else { return false }
        let existing = launchedAgentCLIHandoffLeases.values.filter { $0.client == client }
        if replaceExisting {
            let stopped = existing.reduce(into: 0) { count, handoff in
                if agentCLIIntegration.cancelTerminalHandoff(handoff.lease) { count += 1 }
            }
            for handoff in existing {
                launchedAgentCLIHandoffLeases.removeValue(forKey: handoff.lease.handoffID)
            }
            if stopped > 0 {
                guard isCurrent() else { return false }
                await supervisor.logs.append(
                    "stopped \(stopped) previous \(client.displayName) Terminal handoff(s)",
                    stream: .system
                )
                guard isCurrent() else { return false }
            }
        } else if !existing.isEmpty {
            return isCurrent()
        }

        guard isCurrent() else { return false }
        await beforeClientHandoffLaunch(client.target)
        guard isCurrent() else { return false }
        // Where the user picked (Settings, or `codex_opens_in` /
        // `claude_code_opens_in`): Codex as MTPLX's own copy of its app by
        // default when a proven build is installed, Claude Code as MTPLX's
        // own copy of the Claude app only when picked (experimental); the
        // client's CLI in the picked terminal otherwise or if that fails.
        var terminalNotice: ClientHandoffNotice?
        let opensAppCopy = ClientOpenings.currentSurface(client.target) == ClientOpenings.mtplxApp
        if client == .claudeCode, opensAppCopy {
            if let app = ClaudeDesktopIntegration.findApp() {
                let activeModelRef = MTPLXModelOption.activeModelReference(
                    configured: configuration.model,
                    liveModel: health?.model ?? snapshot?.modelId,
                    liveModelPath: health?.modelPath
                )
                let activeModelDisplayName = MTPLXModelOption.displayName(
                    for: activeModelRef,
                    customModels: configuration.customModels
                )
                let desktop = await agentCLIIntegration.launchClaudeDesktop(
                    app: app,
                    baseURL: baseURL,
                    apiKey: activeAPIKey,
                    toolSearch: health?.servesAnthropicToolSearch ?? true,
                    modelDisplayName: activeModelDisplayName,
                    contextWindow: health?.executionWindow?.tokens
                )
                await supervisor.logs.append(
                    "Claude desktop handoff \(desktop.action.rawValue): \(desktop.detail); command: \(desktop.command)",
                    stream: .system
                )
                guard isCurrent() else { return false }
                if desktop.action == .launched {
                    return true
                }
                terminalNotice = ClientHandoffNotice(
                    target: .claudeCode,
                    status: tr("%@ opened in %@", client.displayName, ClientOpenings.currentTerminal(.claudeCode).terminalName),
                    detail: tr("MTPLX could not open the Claude app: %@", desktop.detail),
                    isWarning: true
                )
            } else {
                terminalNotice = ClientHandoffNotice(
                    target: .claudeCode,
                    status: tr("%@ opened in %@", client.displayName, ClientOpenings.currentTerminal(.claudeCode).terminalName),
                    detail: tr("The Claude app is not installed, so Claude Code opened in the terminal."),
                    isWarning: false
                )
            }
        }
        if client == .codex, opensAppCopy, let app = CodexDesktopIntegration.findApp() {
            if app.supported {
                // A copy from an earlier Start is closed and reopened on this
                // daemon (launchCodexDesktop also closes any copy on MTPLX's
                // folder that this store did not record).
                let previous = Array(launchedCodexDesktopInstances.values)
                if replaceExisting {
                    launchedCodexDesktopInstances.removeAll()
                    await stopCodexDesktopInstances(previous, after: " before reopening it")
                    guard isCurrent() else { return false }
                } else if !previous.isEmpty {
                    return isCurrent()
                }
                let desktop = await agentCLIIntegration.launchCodexDesktop(
                    app: app,
                    configuration: configuration,
                    baseURL: baseURL,
                    apiKey: activeAPIKey,
                    servedWindow: health?.executionWindow
                )
                await supervisor.logs.append(
                    "Codex desktop handoff \(desktop.action.rawValue): \(desktop.detail); command: \(desktop.command)",
                    stream: .system
                )
                if let instance = desktop.codexDesktopInstance {
                    recordLaunchedCodexDesktopInstance(instance)
                }
                guard isCurrent() else {
                    if let instance = desktop.codexDesktopInstance {
                        launchedCodexDesktopInstances.removeValue(forKey: instance.processID)
                        await stopCodexDesktopInstances([instance], after: " (launch superseded)")
                    }
                    return false
                }
                if desktop.action == .launched {
                    return true
                }
                terminalNotice = ClientHandoffNotice(
                    target: .codex,
                    status: tr("%@ opened in %@", client.displayName, ClientOpenings.currentTerminal(.codex).terminalName),
                    detail: tr("MTPLX could not open the Codex app: %@", desktop.detail),
                    isWarning: true
                )
            } else {
                terminalNotice = ClientHandoffNotice(
                    target: .codex,
                    status: tr("%@ opened in %@", client.displayName, ClientOpenings.currentTerminal(.codex).terminalName),
                    detail: tr(
                        "Update the Codex app to %@ or later to use it with MTPLX.",
                        CodexDesktopIntegration.minimumVersion.map(String.init).joined(separator: ".")
                    ),
                    isWarning: false
                )
            }
        }
        let launch = await agentCLIIntegration.launchInTerminal(
            client: client,
            configuration: configuration,
            baseURL: baseURL,
            apiKey: activeAPIKey,
            servedWindow: health?.executionWindow,
            toolSearch: health?.servesAnthropicToolSearch ?? true,
            isCurrent: isCurrent
        )
        guard isCurrent() else {
            reapStaleAgentCLIHandoff(launch, handoffID: handoffID)
            return false
        }
        if let lease = launch.terminalHandoffLease {
            recordLaunchedAgentCLITerminalHandoffLease(lease, client: client)
        }
        if let notice = ClientHandoffNotice.agentCLI(result: launch) ?? terminalNotice {
            clientHandoffNotice = notice
            activeClientHandoffID = handoffID
        }
        await supervisor.logs.append(
            "\(client.displayName) handoff \(launch.action.rawValue): \(launch.detail); command: \(launch.command)",
            stream: .system
        )
        guard isCurrent() else {
            reapStaleAgentCLIHandoff(launch, handoffID: handoffID)
            return false
        }
        return true
    }

    private func reapStaleAgentCLIHandoff(
        _ launch: AgentCLILaunchResult,
        handoffID: UUID
    ) {
        if let lease = launch.terminalHandoffLease {
            _ = agentCLIIntegration.cancelTerminalHandoff(lease)
            launchedAgentCLIHandoffLeases.removeValue(forKey: lease.handoffID)
        }
        clearClientHandoffNotice(for: handoffID)
    }

    private func clearClientHandoffNotice(for handoffID: UUID) {
        guard activeClientHandoffID == handoffID else { return }
        clientHandoffNotice = nil
        activeClientHandoffID = nil
    }

    private func reapStaleHermesHandoff(
        _ launch: HermesLaunchResult,
        handoffID: UUID
    ) {
        if let lease = launch.terminalHandoffLease {
            _ = hermesIntegration.cancelTerminalHandoff(lease)
            launchedHermesHandoffLeases.removeValue(forKey: lease.handoffID)
        } else if let identity = launch.desktopHandoffIdentity {
            _ = hermesIntegration.cancelLaunchedDesktop(identity)
        }
        clearClientHandoffNotice(for: handoffID)
    }

    @discardableResult
    func continueOpenCodeHandoff(
        _ launch: OpenCodeDesktopResult,
        handoffID: UUID,
        isCurrent: () -> Bool
    ) -> Bool {
        guard isCurrent() else {
            reapStaleOpenCodeHandoff(launch, handoffID: handoffID)
            return false
        }
        return true
    }

    private func reapStaleOpenCodeHandoff(
        _ launch: OpenCodeDesktopResult,
        handoffID: UUID
    ) {
        if let identity = launch.launchedDesktopIdentity {
            _ = cancelOpenCodeDesktop(identity)
        }
        clearClientHandoffNotice(for: handoffID)
    }

    private func reapStalePiHandoff(
        _ launch: PiLaunchResult,
        handoffID: UUID
    ) {
        if let lease = launch.terminalHandoffLease {
            _ = piIntegration.cancelTerminalHandoff(lease)
            launchedPiHandoffLeases.removeValue(forKey: lease.handoffID)
            launchedPiAgentPIDs.remove(lease.processID)
        }
        piTerminalAgentRunning = !launchedPiAgentPIDs.isEmpty
        piTerminalAgentProcessIDs = Array(launchedPiAgentPIDs).sorted()
        if activeClientHandoffID == handoffID {
            piTerminalLaunchCommand = nil
            piTerminalLaunchDetail = nil
            clearClientHandoffNotice(for: handoffID)
        }
    }

    public func refreshPrefillHistory(isCurrent: (() -> Bool)? = nil) async {
        let fetchedPrefillHistory = try? await apiClient.prefillHistory()
        guard isCurrent?() ?? true else { return }
        prefillHistory = fetchedPrefillHistory
    }

    public func refreshModels(isCurrent: (() -> Bool)? = nil) async {
        let fetchedModels = try? await apiClient.models()
        guard isCurrent?() ?? true else { return }
        models = fetchedModels
    }

    /// Up-to-date `MTPLXAPIClient` derived from the current
    /// configuration. Public so adjacent stores (e.g. `ChatViewModel`)
    /// can stay in sync with port / API-key changes without holding a
    /// stale reference.
    public var apiClient: MTPLXAPIClient {
        MTPLXAPIClient(baseURL: baseURL, apiKey: activeAPIKey)
    }

    /// The API key requests to the running daemon carry: the one it was
    /// launched or adopted with while a daemon is held, else the configured
    /// one (#528). A configuration change that failed before its restart
    /// left the new key in `configuration` while the old daemon kept the
    /// old one, and every request, the chat included, got 401 under a
    /// Running badge.
    public var activeAPIKey: String? {
        if let connection = supervisor.activeConnection() {
            return connection.apiKey
        }
        return configuration.apiKey
    }

    /// Connectable daemon base URL. The configured host is a BIND address;
    /// wildcard binds (0.0.0.0 / ::) resolve to 127.0.0.1 for the app's own
    /// connections - probing http://0.0.0.0 made the port preflight, the
    /// startup health wait, and the watchdog all fail against a healthy LAN
    /// daemon (issue #109). The verbatim bind host still flows to `--host`
    /// via MTPLXCommandBuilder.
    ///
    /// While a daemon runs (or is launching), this is where it listens, not
    /// what the configuration says now (#528). A port fallback (#503) runs a
    /// launch on another port while settings keep the configured one, and
    /// reopening the window reloads settings from disk; the chat, the
    /// dashboard, the watchdog and every other request used to follow the
    /// reloaded port to whatever held it.
    public var baseURL: URL {
        supervisor.activeBaseURL() ?? configuredBaseURL
    }

    /// Where the next launch will listen: the configured bind host and port,
    /// connectable. Launches, adoption and the port preflight use this.
    public var configuredBaseURL: URL {
        MTPLXServerURLs.baseURL(
            bindHost: configuration.host,
            port: configuration.port
        )
    }

    var hasActiveLateHealthRecoveryForTesting: Bool {
        lateHealthRecoveryTask != nil
    }

    private func scheduleLateHealthRecovery(
        launchID: String,
        target: LaunchTarget?,
        failureDescription: String
    ) {
        // The supervisor tears down a timed-out child before throwing.
        // A process running after failure cleanup can be its replacement.
        guard supervisor.isRunning(), supervisor.activeLaunchID() == launchID else { return }
        lateHealthRecoveryTask?.cancel()
        lateHealthRecoveryTask = Task { @MainActor [weak self] in
            guard let self else { return }
            defer {
                if !Task.isCancelled {
                    self.lateHealthRecoveryTask = nil
                }
            }
            do {
                self.startupPhase = .waitingForOwnedHealth
                let recoveredHealth = try await self.supervisor.waitForExistingHealth(
                    healthBaseURL: self.configuredBaseURL,
                    apiKey: self.configuration.apiKey,
                    timeoutSeconds: self.daemonStartupTimeoutSeconds,
                    expectedLaunchID: launchID,
                    requireActualFanRamp: self.requiresStartupFanRamp(self.configuration),
                    onPhase: { phase in
                        Task { @MainActor [weak self] in
                            guard let self, self.lateHealthRecoveryTask != nil else { return }
                            self.startupPhase = phase
                        }
                    }
                )
                guard !Task.isCancelled else { return }
                self.health = recoveredHealth
                self.currentFanMode = self.verifiedFanMode(from: recoveredHealth)
                    ?? self.fanMode(for: self.configuration).rawValue
                self.fanRestoreRequiredOnStop = self.fanRestoreRequiredOnStop
                    || self.modeRequiresFanRestore(self.currentFanMode)
                let lifecycleEpoch = self.supervisor.supervisionSnapshot().lifecycleEpoch
                await self.finishReadyDaemon(
                    target: target,
                    configuration: self.configuration,
                    replaceExistingClient: true,
                    launchID: nil,
                    lifecycleEpoch: lifecycleEpoch
                )
            } catch {
                guard !Task.isCancelled else { return }
                self.startupPhase = .failed(failureDescription)
                await self.refreshLogs()
            }
        }
    }

    private func update<Value: Equatable>(
        _ field: ReferenceWritableKeyPath<MTPLXBackendStore, Value>,
        _ value: Value
    ) {
        if self[keyPath: field] != value {
            self[keyPath: field] = value
        }
    }

    private func apply(snapshot incoming: DashboardSnapshot) {
        let wasApplyingMetricsEvent = applyingMetricsEvent
        applyingMetricsEvent = true
        defer {
            applyingMetricsEvent = wasApplyingMetricsEvent
            runDeferredModelUpdateCheckIfIdle()
        }
        if incoming.rowsUnchanged != true,
           let completed = Self.lastValidCompletedTurn(in: incoming),
           lastCompleted != completed {
            lastCompleted = completed
        }
        let snapshot = incoming.keepingRows(of: self.snapshot)
        self.snapshot = snapshot
        // Merge the snapshot's `latest` into the existing one rather than
        // replacing it wholesale. Snapshot frames interleave with the SSE
        // `.progress`/`.completed` frames, and a snapshot's in-flight
        // `latest` routinely omits fields the stream already populated -
        // most visibly `accepted_by_depth`. The old wholesale replace
        // nulled those fields on every poll, so any view that keys off a
        // field's presence (the per-depth acceptance bars above all)
        // strobed present/absent roughly twice a second. `mergeLatestValues`
        // keeps stable cross-frame fields alive while still resetting
        // cleanly when a new request_id / session_id arrives, and a
        // latest-less snapshot no longer wipes the live readout.
        if let incoming = snapshot.latest, shouldAcceptSnapshotLatest(snapshot) {
            // A warmup row (startup pass or the daemon's idle warm ladder)
            // must never replace a real request's receipt: daemons without
            // the ring-side fix publish ladder rungs into snapshot
            // `latest`, and this merge was quietly swapping the user's
            // finished-request counters (acceptance above all) for the
            // rung's. Merge a warmup row only when we hold nothing better.
            let incomingIsWarmup = incoming.values["warmup"]?.boolValue == true
            let existingIsReal = latest.map { $0.values["warmup"]?.boolValue != true } ?? false
            if !(incomingIsWarmup && existingIsReal) {
                let merged = Self.mergeLatestValues(existing: latest?.values ?? [:],
                                                    incoming: incoming.values)
                let mergedLatest = MetricsLatest(values: merged)
                if latest != mergedLatest { latest = mergedLatest }
                updateSmoothedMetrics(mergedLatest)
                if snapshot.inFlight.isEmpty {
                    noteSnapshotCompletionEvidence(mergedLatest)
                }
            }
        }
        // A snapshot repeats most of what the last one said. Each field is
        // written, and its observers woken, only when it changed.
        update(\.rolling, snapshot.rolling)
        update(\.inFlight, snapshot.inFlight)
        if !snapshot.inFlight.contains(where: Self.hasActivePrefill) {
            update(\.prefillStatus, nil)
        }
        update(\.sessions, snapshot.sessions)
        update(\.sessionBank, snapshot.sessionBank)
        update(\.mem, snapshot.mem)
        update(\.thermal, snapshot.thermal)
        update(\.memoryPressureLevel, snapshot.memoryPressureLevel ?? 0)
        update(\.memoryPressureSource, snapshot.memoryPressureSource)
        update(\.memoryPlan, snapshot.memoryPlan)
        update(\.memoryGuardRecentShed, Self.guardShedRecently(
            snapshot.memoryGuardEvents,
            now: Date().timeIntervalSince1970
        ))
        if daemonState == .running || supervisor.isRunning() {
            adoptDaemonSettings(snapshot.settings, persist: false)
        } else {
            settings = carryableLiveSettingsForCurrentModel() ?? snapshot.settings
            liveSettingsModel = settings == nil ? nil : configuration.model
        }
        update(\.scheduler, snapshot.scheduler)
        // A dashboard snapshot's `latest` is the daemon's most recent
        // completed request, while current request progress lives under
        // `in_flight[].last_progress`. During generation, accepting that
        // completed `latest` would make the hero gauge alternate between
        // the live current TPS and the previous/peak-like completed TPS.
        if shouldAcceptSnapshotLatest(snapshot),
           let value = headlineDecodeTPS(from: latest, live: !snapshot.inFlight.isEmpty) {
            updateHeadlineDecode(value: value, isCompletion: snapshot.inFlight.isEmpty)
        }
        recordAIMEBackendMetrics(
            "backend_snapshot",
            values: snapshot.latest?.values,
            extra: [
                "published": .bool(true),
                "source": .string("snapshot")
            ]
        )
    }

    private func apply(event: MetricsStreamEvent) {
        applyingMetricsEvent = true
        defer {
            applyingMetricsEvent = false
            liveWritesAnnounce = true
            runDeferredModelUpdateCheckIfIdle()
        }
        switch event {
        case .snapshot(let snapshot):
            apply(snapshot: snapshot)
        case .progress(let payload):
            let progressValues = payload.values["progress"]?.objectValue ?? payload.values
            AIMEDiagnostics.signpost(.backendMetricsReceive)
            recordAIMEBackendMetrics(
                "backend_progress_received",
                values: progressValues,
                extra: [
                    "published": .bool(false),
                    "source": .string("progress")
                ]
            )
            guard shouldPublishProgressFrame() else {
                recordAIMEBackendMetrics(
                    "backend_progress_throttled",
                    values: progressValues,
                    extra: [
                        "published": .bool(false),
                        "source": .string("progress")
                    ]
                )
                return
            }
            if let progress = payload.values["progress"]?.objectValue {
                beginProgressFrame()
                // Merge into the existing latest payload rather than
                // replacing it. The progress sub-payload often omits
                // fields the snapshot pre-populated (e.g.
                // `display_decode_tok_s`, the sliding decode window
                // keys). Replacing wholesale caused the decode hero to
                // alternate between two integers as the
                // `displayDecodeTokS` cascade picked a different source
                // each frame.
                let besideFollowed = isAboutAnotherRequest(progress)
                let merged = besideFollowed ? progress : Self.mergeLatestValues(
                    existing: latest?.values ?? [:], incoming: progress
                )
                let mergedLatest = MetricsLatest(values: merged)
                if !besideFollowed {
                    latest = mergedLatest
                    updateSmoothedMetrics(mergedLatest)
                }
                if let value = headlineDecodeTPS(from: mergedLatest, live: true) {
                    updateHeadlineDecode(value: value, isCompletion: false)
                }
                if prefillStatus != nil, Self.hasDecodeProgress(progress) {
                    prefillStatus = nil
                }
                observedUserMetricEventCount += 1
                recordAIMEBackendMetrics(
                    "backend_progress_published",
                    values: merged,
                    extra: [
                        "published": .bool(true),
                        "source": .string("progress")
                    ]
                )
            }
        case .completed(let payload):
            // Completion frames carry the full envelope so they can
            // safely replace `latest`.
            let envelope = MetricsLatest(values: payload.values["envelope"]?.objectValue ?? payload.values)
            latest = envelope
            if Self.isValidCompletedTurn(envelope), lastCompleted != envelope {
                lastCompleted = envelope
            }
            // The request is over: its progress frames no longer count as
            // a decode in progress, and the next request's first frame is
            // not held back by this one's throttle.
            lastProgressPublishS = 0
            // Prime the snapshot-evidence dedup key so the next idle
            // poll does not count this same request a second time.
            snapshotCompletionFingerprint = Self.completionFingerprint(of: envelope.values)
                ?? snapshotCompletionFingerprint
            // Snap the smoothed metrics to the request's exact final
            // values, then freeze them so subsequent idle snapshot polls
            // can't keep nudging acceptance/cached upward after the
            // request has already finished.
            updateSmoothedMetrics(envelope, snapToFinal: true)
            smoothedFrozen = true
            // A turn that ends while others write leaves the dial to them.
            let othersWrite = inFlight.contains {
                $0.writing == true && $0.requestId != envelope.values["request_id"]?.stringValue
            }
            if !othersWrite, let value = headlineDecodeTPS(from: envelope, live: false) {
                updateHeadlineDecode(value: value, isCompletion: true)
            }
            prefillStatus = nil
            observedUserMetricEventCount += 1
            observedCompletionCount += 1
            AIMEDiagnostics.signpost(.backendMetricsReceive)
            recordAIMEBackendMetrics(
                "backend_completed",
                values: envelope.values,
                extra: [
                    "published": .bool(true),
                    "source": .string("completed")
                ]
            )
        case .thermal(let payload):
            if let thermalValues = payload.values["thermal"]?.objectValue,
               let value = try? Self.decode(ThermalSnapshot.self, from: DynamicObject(values: thermalValues)) {
                thermal = value
            } else if let value = try? Self.decode(ThermalSnapshot.self, from: payload) {
                thermal = value
            }
        case .prefill(let payload):
            // Prompts read side by side report in turn. The gauge follows the
            // first until it is read; it used to jump between them.
            if let followed = inFlight.first(where: Self.hasActivePrefill)?.requestId,
               let request = payload.values["request_id"]?.stringValue, request != followed {
                break
            }
            if Self.prefillPhase(in: payload) == "completed" {
                prefillStatus = nil
            } else {
                prefillStatus = payload
            }
        default:
            break
        }
    }

    private func recordAIMEBackendMetrics(
        _ name: String,
        values: [String: JSONValue]?,
        extra: [String: AIMEDiagnosticValue] = [:]
    ) {
        guard AIMEDiagnostics.isEnabled else { return }
        let latestValues = latest?.values
        let requestID = values?["request_id"]?.stringValue
            ?? latestValues?["request_id"]?.stringValue
        let tokenCount = values?["completion_tokens"]?.intValue
            ?? values?["generated_tokens"]?.intValue
            ?? latestValues?["completion_tokens"]?.intValue
            ?? latestValues?["generated_tokens"]?.intValue
        let intervalS: TimeInterval
        switch name {
        case "backend_snapshot":
            intervalS = 2
        case "backend_progress_received":
            intervalS = 2
        case "backend_progress_throttled":
            intervalS = 5
        default:
            intervalS = 1
        }
        let force = name == "backend_completed"
        guard AIMEDiagnostics.shouldRecordCadenced(
            name,
            intervalS: intervalS,
            tokenCount: tokenCount,
            identity: requestID,
            force: force
        ) else { return }

        var fields = values.map { AIMEDiagnostics.metricFields(from: $0) } ?? [:]
        if let latest {
            fields.merge(AIMEDiagnostics.metricFields(from: latest.values, prefix: "latest_")) { _, new in new }
        }
        fields.merge(AIMEDiagnostics.inFlightFields(inFlight)) { _, new in new }
        fields.merge(extra) { _, new in new }
        AIMEDiagnostics.record(name, fields: fields)
    }

    private static func decode<T: Decodable>(_ type: T.Type, from object: DynamicObject) throws -> T {
        let data = try JSONEncoder().encode(object.values)
        return try JSONDecoder().decode(T.self, from: data)
    }

    /// How often a progress frame reaches the store's observers (the live
    /// gauge and decode headline): the configured cadence, 100 ms by
    /// default, independent of the slower snapshot cadence.
    var progressFrameIntervalMs: Int {
        if configuration.performanceLock {
            return Self.quietMetricsIntervalMs
        }
        let chosen = max(100, configuration.streamSnapshotIntervalMs)
        return dashboardVisible ? chosen : max(chosen, Self.quietMetricsIntervalMs)
    }

    private func shouldPublishProgressFrame() -> Bool {
        let now = Date().timeIntervalSince1970
        let intervalS = Double(progressFrameIntervalMs) / 1000.0
        guard now - lastProgressPublishS >= intervalS else { return false }
        lastProgressPublishS = now
        return true
    }

    /// A shed within this window keeps the banner's "shedding" copy honest
    /// across snapshot polls; past it, an elevated level with a quiet ring
    /// downgrades to the tight-memory copy.
    nonisolated static let memoryGuardShedRecencyS: Double = 120

    nonisolated static func guardShedRecently(
        _ events: [MemoryGuardEvent]?,
        now: Double
    ) -> Bool {
        guard let events, !events.isEmpty else { return false }
        return events.contains { event in
            guard event.didShed else { return false }
            guard let ts = event.ts else { return false }
            return now - ts <= memoryGuardShedRecencyS
        }
    }

    private static func hasActivePrefill(_ request: InFlightRequest) -> Bool {
        guard let phase = request.prefillState?.phase else { return false }
        return phase == "started" || phase == "chunk"
    }

    /// Headline decode rate for the hero gauge.
    ///
    /// The center gauge means "current decode TPS", not best, rolling,
    /// display-window, or cumulative average. While a request streams that
    /// is the rate of the phase the answer is in (reasoning, answer, tool
    /// call): the server's `phase_tok_s`. The cumulative `decode_tok_s`
    /// divided every token by the time since the first one, so a slow
    /// reasoning phase held the gauge near 40 through answers decoding at
    /// 57 to 79 (2026-09-29). A phase-aware frame without a phase rate yet
    /// (the first second of decode) leaves the gauge where it is rather
    /// than showing the spiky early cumulative figure. A completed request
    /// is held at its receipt's cumulative `decode_tok_s`, the honest
    /// whole-request summary.
    ///
    /// With several requests at work the gauge is the Mac's, not one of
    /// theirs: it shows what they write together, live and held. On
    /// 2026-12-25 five agents wrote 158 tok/s and it read 30.
    private func headlineDecodeTPS(from latest: MetricsLatest?, live: Bool) -> Double? {
        guard let latest else { return nil }
        if let together = latest.togetherTokS, together > 0 { return together }
        return Self.headlineDecodeTPS(values: latest.values, live: live)
    }

    /// The tiles and bars describe one request and stay with it until it
    /// ends. The frames of others beside it only move the gauge: taken in
    /// turn, they changed every tile ten times a second.
    private func isAboutAnotherRequest(_ progress: [String: JSONValue]) -> Bool {
        guard !smoothedFrozen, let followed = trackedRequestKey,
              let request = progress["request_id"]?.stringValue, request != followed else { return false }
        return inFlight.contains { $0.requestId == followed }
    }

    nonisolated static func headlineDecodeTPS(
        values: [String: JSONValue],
        live: Bool
    ) -> Double? {
        func positive(_ key: String) -> Double? {
            guard let value = values[key]?.doubleValue, value.isFinite, value > 0 else {
                return nil
            }
            return value
        }
        if live {
            if let phase = positive("phase_tok_s") { return phase }
            if values["decode_phase"] != nil { return nil }
        }
        return positive("decode_tok_s")
    }

    /// Push a new headline reading through the lifecycle state machine.
    /// `isCompletion == true` (from `.completed` events or post-request
    /// snapshots) promotes to `.held`; otherwise stays `.live`. Identical
    /// held values are dropped so repeated idle snapshots don't churn the
    /// publisher with a fresh `completedAt` every poll.
    private func updateHeadlineDecode(value: Double, isCompletion: Bool) {
        if isCompletion {
            if case .held(let held, _) = headlineDecode, abs(held - value) < 0.01 {
                return
            }
            headlineDecode = .held(value: value, completedAt: Date())
        } else {
            headlineDecode = .live(value)
        }
    }

    /// Observe the identity of the request the latest metrics describe.
    /// When it changes, reset all per-request live metrics so the next
    /// request starts clean (no stale acceptance bars, no carried cached
    /// count) and bump `metricsRequestGeneration` so views can clear
    /// their own held UI state. Single chokepoint for per-request reset.
    private func noteRequestIdentity(_ key: String?) {
        guard let key, !key.isEmpty, key != trackedRequestKey else { return }
        trackedRequestKey = key
        // New request: reset the per-request scalars (cached tokens,
        // verify count, decode-rate sample) and unfreeze - but KEEP the
        // acceptance arrays. The bars should keep showing the previous
        // request's values and smoothly EMA-transition into the new ones
        // once they arrive, instead of blanking/flickering on every send.
        var next = smoothedMetrics
        next.cachedTokens = nil
        next.verifyCalls = nil
        smoothedMetrics = next
        smoothedFrozen = false
        metricsRequestGeneration &+= 1
    }

    /// Update `smoothedMetrics` from the latest payload. Resets on a new
    /// request identity (via `noteRequestIdentity`), freezes after the
    /// request completes (so idle polls can't keep nudging the EMA), and
    /// - when `snapToFinal` is set, on the `.completed` envelope - writes
    /// the exact final values rather than an EMA step.
    private func updateSmoothedMetrics(_ latest: MetricsLatest, snapToFinal: Bool = false) {
        // Track identity by request_id ONLY. Falling back to session_id
        // made the key flip between progress frames (which carry
        // request_id) and dashboard snapshots (which may carry only
        // session_id), so the per-request reset fired spuriously every
        // frame and the acceptance bars flickered appear/disappear within
        // a single request.
        noteRequestIdentity(latest.values["request_id"]?.stringValue)
        // After completion the metrics are frozen at the final values
        // until the next request arrives. Snap-to-final is allowed
        // through because it *is* the completion write.
        if smoothedFrozen && !snapToFinal { return }

        var next = smoothedMetrics
        let alpha = snapToFinal ? 1.0 : smoothedAlpha

        if let verifyCalls = Self.doubleField(latest, "verify_calls") {
            next.verifyCalls = Self.ema(previous: next.verifyCalls,
                                         incoming: verifyCalls,
                                         alpha: alpha)
        }
        if let cachedTokens = Self.doubleField(latest, "cached_tokens"), cachedTokens > 0 {
            // Cached tokens is a per-request prefill constant, not a
            // noisy rate. EMA-ing it made it strobe between two values
            // whenever a snapshot and a progress frame disagreed (one
            // carries the count, the other carries 0). Hold the
            // per-request max instead - monotonic and flicker-proof.
            next.cachedTokens = max(next.cachedTokens ?? 0, cachedTokens)
        }

        let acceptanceRows = latest.acceptanceCounterRows()
        if !acceptanceRows.isEmpty {
            let rates = acceptanceRows.map(\.rate)
            next.acceptanceRateByDepth = snapToFinal
                ? rates
                : Self.emaArray(
                    previous: next.acceptanceRateByDepth,
                    incoming: rates,
                    alpha: alpha
                )
        }

        let means = Self.doubleArrayField(latest, "mean_accept_probability_by_depth")
        if !means.isEmpty {
            next.meanAcceptByDepth = snapToFinal
                ? means
                : Self.emaArray(
                    previous: next.meanAcceptByDepth,
                    incoming: means,
                    alpha: alpha
                )
        } else if snapToFinal || latest.values["mean_accept_probability_by_depth"] != nil {
            next.meanAcceptByDepth = []
        }

        if next != smoothedMetrics {
            smoothedMetrics = next
        }
    }

    private static func doubleField(_ latest: MetricsLatest, _ key: String) -> Double? {
        latest.values[key]?.doubleValue
    }

    private static func doubleArrayField(_ latest: MetricsLatest, _ key: String) -> [Double] {
        guard case let .array(items)? = latest.values[key] else { return [] }
        return items.compactMap { $0.doubleValue }
    }

    private static func ema(previous: Double?, incoming: Double, alpha: Double) -> Double {
        guard let previous else { return incoming }
        return previous + alpha * (incoming - previous)
    }

    private static func emaArray(
        previous: [Double],
        incoming: [Double],
        alpha: Double
    ) -> [Double] {
        if previous.isEmpty || previous.count != incoming.count {
            return incoming
        }
        return zip(previous, incoming).map { prev, next in
            prev + alpha * (next - prev)
        }
    }

    /// Merge an incoming progress payload into the existing latest
    /// values without dropping stable cross-frame fields. Incoming keys
    /// always win for their own slot, but any key not present in the
    /// incoming payload survives from the previous frame. This is what
    /// keeps `display_decode_tok_s` and the sliding decode window keys
    /// alive across progress frames that only carry raw `decode_tok_s`,
    /// so the gauge cascade does not flip between integer values.
    private static func mergeLatestValues(
        existing: [String: JSONValue],
        incoming: [String: JSONValue]
    ) -> [String: JSONValue] {
        var merged = existing
        // If the incoming payload represents a new request (different
        // `request_id` or `session_id`), drop the stale carryover so
        // smoothing does not pull from an old session.
        if let newRequestId = incoming["request_id"]?.stringValue,
           let oldRequestId = existing["request_id"]?.stringValue,
           newRequestId != oldRequestId {
            merged = [:]
        } else if let newSessionId = incoming["session_id"]?.stringValue,
                  let oldSessionId = existing["session_id"]?.stringValue,
                  newSessionId != oldSessionId {
            merged = [:]
        }
        for (key, value) in incoming {
            merged[key] = value
        }
        return merged
    }

    private func shouldAcceptSnapshotLatest(_ snapshot: DashboardSnapshot) -> Bool {
        guard let incoming = snapshot.latest else { return false }
        guard !snapshot.inFlight.isEmpty else { return true }
        guard let incomingRequestID = incoming.values["request_id"]?.stringValue,
              !incomingRequestID.isEmpty else {
            return false
        }
        return snapshot.inFlight.contains { $0.requestId == incomingRequestID }
    }

    nonisolated public static func isValidCompletedTurn(
        _ row: MetricsLatest,
        inFlight: [InFlightRequest] = []
    ) -> Bool {
        let v = row.values
        guard v["warmup"]?.boolValue != true,
              v["request_cancelled"]?.boolValue != true,
              v["stream_error"]?.boolValue != true,
              v["dashboard_progress_published"]?.boolValue != true
        else { return false }
        let finish = v["finish_reason"]?.stringValue?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if finish == "error" || finish == "cancelled" {
            return false
        }
        if finish == nil || finish?.isEmpty == true {
            if let rid = v["request_id"]?.stringValue, !rid.isEmpty,
               inFlight.contains(where: { $0.requestId == rid }) {
                return false
            }
            let tokens = v["completion_tokens"]?.doubleValue ?? v["generated_tokens"]?.doubleValue ?? 0
            return tokens > 0
        }
        return true
    }

    nonisolated private static func lastValidCompletedTurn(
        in snapshot: DashboardSnapshot
    ) -> MetricsLatest? {
        snapshot.recent.last(where: { isValidCompletedTurn($0, inFlight: snapshot.inFlight) })
            ?? snapshot.latest.flatMap { isValidCompletedTurn($0, inFlight: snapshot.inFlight) ? $0 : nil }
    }

    /// Identity of a finished, non-warmup request receipt, or nil when the
    /// row is warmup / has no completed decode. `request_id` when present;
    /// otherwise a composite of fields that are stable for one finished
    /// request and virtually never collide across two (warmup rows and
    /// some lanes publish `request_id: null`).
    nonisolated static func completionFingerprint(of values: [String: JSONValue]) -> String? {
        guard values["warmup"]?.boolValue != true else { return nil }
        guard let completion = values["completion_tokens"]?.doubleValue,
              completion > 0 else { return nil }
        if let requestID = values["request_id"]?.stringValue, !requestID.isEmpty {
            return requestID
        }
        let parts = [
            "session_id", "completion_tokens", "prompt_tokens", "ttft_s",
            "decode_tok_s",
        ].map { key in
            values[key].map(String.init(describing:)) ?? ""
        }
        return parts.joined(separator: "|")
    }

    /// Completion evidence from the snapshot poller. `observedCompletionCount`
    /// historically ticked only on `.completed` SSE frames, but the stream
    /// has no replay: a frame missed during a reconnect (long generations)
    /// or finished before we attached left the Live tab's gates at zero
    /// forever - "engine finished decoding but acceptance still shows the
    /// placeholder" - even though every snapshot poll was already carrying
    /// the finished request's counters. Snapshot `latest` is the daemon's
    /// most recent completed request, so a non-warmup completed row observed
    /// while nothing is in flight is completion evidence of the same rank as
    /// a stream frame; the fingerprint keeps idle polls from re-counting the
    /// same request.
    private func noteSnapshotCompletionEvidence(_ mergedLatest: MetricsLatest) {
        guard let fingerprint = Self.completionFingerprint(of: mergedLatest.values) else { return }
        guard fingerprint != snapshotCompletionFingerprint else { return }
        snapshotCompletionFingerprint = fingerprint
        observedCompletionCount += 1
    }

    private static func prefillPhase(in payload: DynamicObject) -> String? {
        if let phase = payload.values["phase"]?.stringValue {
            return phase
        }
        if let nested = payload.values["prefill"]?.objectValue {
            return nested["phase"]?.stringValue
        }
        return nil
    }

    private static func hasDecodeProgress(_ values: [String: JSONValue]) -> Bool {
        if let completion = values["completion_tokens"]?.doubleValue, completion > 0 {
            return true
        }
        if let generated = values["generated_tokens"]?.doubleValue, generated > 0 {
            return true
        }
        if let decodeElapsed = values["decode_elapsed_s"]?.doubleValue, decodeElapsed > 0 {
            return true
        }
        if let decodeTPS = values["decode_tok_s"]?.doubleValue, decodeTPS > 0 {
            return true
        }
        return false
    }

    private func verifiedFanMode(from health: HealthPayload) -> String? {
        if let fanMode = health.fanMode, !fanMode.isEmpty {
            return MTPLXFanMode.normalized(fanMode).rawValue
        }
        if health.thermal?.actualRampVerified == true {
            return MTPLXFanMode.max.rawValue
        }
        return nil
    }
}

private func defaultLaunchTarget(for configuration: MTPLXAppConfiguration) -> LaunchTarget? {
    if shouldPromoteStaleOpenCodeTarget(configuration) {
        return .openCode
    }
    return LaunchTarget(rawValue: configuration.lastLaunchTarget)
}

private func shouldPromoteStaleOpenCodeTarget(_ configuration: MTPLXAppConfiguration) -> Bool {
    configuration.lastLaunchTarget == LaunchTarget.chat.rawValue
        && configuration.port == 18083
        && configuration.schedulerMode == "ar_batch"
        && configuration.batchingPreset == "agent"
        && configuration.ssdSessionCache == "on"
}

private extension MutableSettings {
    var hasMutableLiveValue: Bool {
        generationMode != nil
            || depth != nil
            || temperature != nil
            || topP != nil
            || topK != nil
            || presencePenalty != nil
            || maxResponseTokens != nil
            || streamInterval != nil
            || enableThinking != nil
            || reasoningParser != nil
            || reasoning != nil
            || reasoningEffort != nil
            || managedClientControls != nil
            || adaptivePolicy != nil
            || prefillChunkTokens != nil
    }
}

public struct LiveRequestPartition: Equatable, Sendable {
    public let activeRequestIDs: Set<String>
    public let waitingRequestIDs: Set<String>

    public var activeCount: Int { activeRequestIDs.count }
    public var waitingCount: Int { waitingRequestIDs.count }
}

extension DashboardSnapshot {
    private var isInklingModel: Bool {
        let normalized = modelId.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased().replacingOccurrences(of: "_", with: "-")
        return normalized.contains("inkling-2") || normalized.contains("inkling2")
    }

    private func isInklingBatch(_ batch: [String: JSONValue]) -> Bool {
        if let rawBackend = batch["backend"], rawBackend != .null {
            return rawBackend.stringValue == "inkling2_loop"
        }
        return isInklingModel
    }

    var hasUnmatchedQueueActivity: Bool {
        guard let fields = scheduler?.values else { return false }
        if Qwen4Family.family(forHint: modelId) == Qwen4Family.moe,
           let v3 = fields["v3_scheduler"]?.objectValue {
            let active = v3["active"]?.intValue ?? 0
            let waiting = (v3["waiting"]?.intValue ?? 0) + (v3["prefix_waiting"]?.intValue ?? 0)
            return active > 0 || waiting > 0
        }
        if let batch = fields["mtp_batch"]?.objectValue, isInklingBatch(batch) {
            let active = batch["active"]?.intValue ?? 0
            let pending = batch["pending"]?.intValue ?? 0
            return active > 0 || pending > 0
        }
        return false
    }

    /// Single source of truth partitioning live in-flight request IDs into
    /// scheduler-proven active and waiting sets within one fresh frame.
    public func liveRequestPartition(now: TimeInterval, maxAge: TimeInterval) -> LiveRequestPartition? {
        guard (0...maxAge).contains(now - ts), !inFlight.isEmpty, activeRequests == inFlight.count,
              let fields = scheduler?.values, fields["active_requests"]?.intValue == activeRequests else {
            return nil
        }
        let inFlightIDs = Set(inFlight.map(\.requestId).filter { !$0.isEmpty })
        guard inFlightIDs.count == activeRequests else { return nil }
        if Qwen4Family.family(forHint: modelId) == Qwen4Family.moe {
            guard let v3 = fields["v3_scheduler"]?.objectValue,
                  let queued = v3["waiting"]?.intValue, queued >= 0,
                  let prefix = v3["prefix_waiting"]?.intValue, prefix >= 0,
                  case .array(let slots) = v3["active_slots"],
                  v3["active"]?.intValue == slots.count,
                  slots.count + queued + prefix == activeRequests else {
                return nil
            }
            let activeIDs = Set(
                slots.compactMap { $0.objectValue?["request_id"]?.stringValue }.filter { !$0.isEmpty }
            )
            guard activeIDs.count == slots.count, activeIDs.isSubset(of: inFlightIDs) else {
                return nil
            }
            let waitingIDs = inFlightIDs.subtracting(activeIDs)
            guard waitingIDs.count == queued + prefix else { return nil }
            return LiveRequestPartition(activeRequestIDs: activeIDs, waitingRequestIDs: waitingIDs)
        }
        guard let batch = fields["mtp_batch"]?.objectValue, isInklingBatch(batch) else {
            return nil
        }
        guard let active = batch["active"]?.intValue, active >= 0,
              let pending = batch["pending"]?.intValue, pending >= 0,
              active + pending == activeRequests,
              case .array(let rawActive) = batch["active_request_ids"],
              case .array(let rawPending) = batch["pending_request_ids"],
              rawActive.count == active, rawPending.count == pending else {
            return nil
        }
        let activeIDs = Set(rawActive.compactMap(\.stringValue).filter { !$0.isEmpty })
        let pendingIDs = Set(rawPending.compactMap(\.stringValue).filter { !$0.isEmpty })
        guard activeIDs.count == active, pendingIDs.count == pending,
              activeIDs.isDisjoint(with: pendingIDs),
              activeIDs.union(pendingIDs) == inFlightIDs else {
            return nil
        }
        return LiveRequestPartition(activeRequestIDs: activeIDs, waitingRequestIDs: pendingIDs)
    }

    /// HTTP tracks all unfinished requests. Only count queued slots when
    /// the scheduler accounts for this same set in the same live frame.
    func waitingRequestCount(now: TimeInterval, maxAge: TimeInterval) -> Int? {
        guard let partition = liveRequestPartition(now: now, maxAge: maxAge),
              partition.waitingCount > 0 else { return nil }
        return partition.waitingCount
    }
}

private extension JSONValue {
    var objectValue: [String: JSONValue]? {
        if case .object(let value) = self { value } else { nil }
    }
}

// MARK: - LiveTelemetryField

/// A store field written by every progress frame. It publishes like
/// `@Published` through its `$` publisher, which carries every write, but it
/// leaves the decision to wake the store's own observers to the store
/// (`MTPLXBackendStore.liveTelemetryWillChange`), and it tells the store when
/// it is read (`noteLiveTelemetryRead`). See "Live telemetry gate".
@propertyWrapper
@MainActor
public struct LiveTelemetryField<Value> {
    private let subject: CurrentValueSubject<Value, Never>

    public init(wrappedValue: Value) {
        subject = CurrentValueSubject(wrappedValue)
    }

    public var projectedValue: AnyPublisher<Value, Never> {
        subject.eraseToAnyPublisher()
    }

    /// The value, read without counting as someone watching the frames.
    fileprivate var atRest: Value { subject.value }

    @available(*, unavailable, message: "a live telemetry field lives on MTPLXBackendStore")
    public var wrappedValue: Value {
        get { fatalError("unavailable") }
        set { fatalError("unavailable") }
    }

    public static subscript(
        _enclosingInstance store: MTPLXBackendStore,
        wrapped _: ReferenceWritableKeyPath<MTPLXBackendStore, Value>,
        storage storageKeyPath: ReferenceWritableKeyPath<MTPLXBackendStore, LiveTelemetryField<Value>>
    ) -> Value {
        get {
            store.noteLiveTelemetryRead()
            return store[keyPath: storageKeyPath].subject.value
        }
        set {
            store.liveTelemetryWillChange()
            store[keyPath: storageKeyPath].subject.value = newValue
        }
    }
}
