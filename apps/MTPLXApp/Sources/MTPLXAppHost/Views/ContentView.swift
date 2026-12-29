import Combine
import SwiftUI
import MTPLXAppCore

// MARK: - ContentView
//
// MTPLX V1 shell, redesigned: the tab bar and Settings are ALWAYS
// accessible whether the daemon is running or not. The old
// welcome/warming takeover screens are gone. Daemon state shows as
// a state pill in the top strip + an empty-state on the Live tab
// when nothing is running yet. Start/Stop lives in the top strip.

private struct ContentViewBackendSnapshot: Equatable {
    let daemonState: DaemonState
    let connectionState: MetricsConnectionState
    let startupPhase: DaemonStartupPhase
    let configuration: MTPLXAppConfiguration
    let activeModelLabel: String
    let visionEnabled: Bool
    let inFlightCount: Int
    let modelDownloadPresented: Bool
    let modelDownloadBusy: Bool
    let inferenceParams: InferenceParamsSnapshot
    // Pack-update state must live in the projection: the shell renders from
    // this snapshot only, so any field read off the store directly is frozen
    // at the last unrelated re-render. On a quiet dashboard that meant the
    // update banner never appeared and a clicked Update showed no progress.
    let modelUpdates: [ModelUpdateInfo]
    let modelPackUpdatingRepoID: String?
    let modelPackUpdateStatus: String?
    let modelPackUpdateNeedsRestart: ModelUpdateInfo?
    let modelPackTransfer: ModelPackTransfer?
    let packIntegrityReports: [String: ModelPackIntegrityReport]
    let settingsRecoveryNotice: SettingsRecoveryNotice?
    let configurationChangeFailure: String?
    let startupFailureMessage: String?
    /// Max is saved and the running engine does not hold the fans.
    let fanNotice: String?
    let settingUpFanControl: Bool

    @MainActor
    init(backend: MTPLXBackendStore, configuredModelFamily: String) {
        daemonState = backend.daemonState
        connectionState = backend.connectionState
        startupPhase = backend.startupPhase
        configuration = backend.configuration
        activeModelLabel = MTPLXModelOption.activeModelReference(
            configured: backend.configuration.model,
            liveModel: backend.health?.model ?? backend.snapshot?.modelId,
            liveModelPath: backend.health?.modelPath
        )
        visionEnabled = MTPLXModelOption.supportsVision(
            model: backend.configuration.model,
            liveVision: backend.health?.vision?.enabled
        )
        inFlightCount = backend.inFlight.count
        modelDownloadPresented = backend.pendingModelDownload != nil
        modelDownloadBusy = backend.isModelDownloading || backend.isModelTuning
        inferenceParams = InferenceParamsSnapshot(
            backend: backend,
            configuredModelFamily: configuredModelFamily
        )
        modelUpdates = backend.modelUpdates
        modelPackUpdatingRepoID = backend.modelPackUpdatingRepoID
        modelPackUpdateStatus = backend.modelPackUpdateStatus
        modelPackUpdateNeedsRestart = backend.modelPackUpdateNeedsRestart
        modelPackTransfer = backend.modelPackTransfer
        packIntegrityReports = backend.packIntegrityReports
        settingsRecoveryNotice = backend.settingsRecoveryNotice
        configurationChangeFailure = backend.configurationChangeFailure
        startupFailureMessage = backend.failureBannerText
        fanNotice = backend.fanModeApplyNotice
        settingUpFanControl = backend.settingUpFanControl
    }
}

/// Projects the monolithic backend store onto the handful of values that can
/// actually change the app shell. Metrics still arrive at full cadence, but
/// equal projections never invalidate chrome, popovers, or chat scaffolding.
@MainActor
private final class ContentViewBackendProjection: ObservableObject {
    @Published private(set) var snapshot: ContentViewBackendSnapshot

    private weak var backend: MTPLXBackendStore?
    private var backendCancellable: AnyCancellable?
    private var refreshPending = false
    private var familyModel: String
    private var configuredModelFamily: String

    init(backend: MTPLXBackendStore) {
        let model = backend.configuration.model
        let family = MTPLXModelOption.modelFamily(for: model)
        self.backend = backend
        familyModel = model
        configuredModelFamily = family
        snapshot = ContentViewBackendSnapshot(
            backend: backend,
            configuredModelFamily: family
        )
        backendCancellable = backend.objectWillChange.sink { [weak self] _ in
            self?.scheduleRefresh()
        }
    }

    private func scheduleRefresh() {
        guard !refreshPending else { return }
        refreshPending = true
        Task { @MainActor [weak self] in
            await Task.yield()
            guard let self else { return }
            refreshPending = false
            guard let backend else { return }
            let model = backend.configuration.model
            if model != familyModel {
                familyModel = model
                configuredModelFamily = MTPLXModelOption.modelFamily(for: model)
            }
            let next = ContentViewBackendSnapshot(
                backend: backend,
                configuredModelFamily: configuredModelFamily
            )
            if next != snapshot {
                snapshot = next
            }
        }
    }
}

struct ContentView: View {
    private let backend: MTPLXBackendStore
    @StateObject private var backendProjection: ContentViewBackendProjection
    @EnvironmentObject private var themeStore: ThemeStore
    @EnvironmentObject private var router: AppRouter
    @EnvironmentObject private var languageStore: LanguageStore

    @MainActor
    init(backend: MTPLXBackendStore) {
        self.backend = backend
        _backendProjection = StateObject(
            wrappedValue: ContentViewBackendProjection(backend: backend)
        )
    }

    var body: some View {
        Group {
            switch router.onboardingPhase {
            case .onboarding:
                OnboardingExperienceView()
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            case .completed:
                // A new identity per language tears the shell down and
                // rebuilds it, so every cached tr() string re-resolves at
                // once. Onboarding is left out: its language step observes
                // the store directly and the orchestrator must survive.
                appShell
                    .id(languageStore.language)
            }
        }
        // Allow the window to shrink to a thin bar. The dashboard reflows
        // (gauge shrinks, tiles wrap) below the old 1080×720 floor; tabs
        // are scroll views, so they degrade gracefully when narrow.
        // WindowSizingTuner enforces the same floor via
        // `window.contentMinSize` while turning OFF the hosting view's
        // content-derived extrema (the streaming minSize storm); this
        // .frame stays as the source of truth for the floor value and
        // as the fallback when the tuner is disabled.
        .frame(minWidth: 420, minHeight: 540)
        .background(WindowSizingTuner())
        .background(WindowVisibilityReporter { [backend] visible in
            backend.setDashboardVisible(visible)
        })
        .sheet(isPresented: $router.logsSheetPresented) {
            LogsSheet()
                .environmentObject(backend)
                .environmentObject(themeStore)
        }
        .sheet(isPresented: $router.aboutSheetPresented) {
            AboutSheet()
                .environmentObject(backend)
                .environmentObject(themeStore)
        }
        .sheet(isPresented: $router.languagePromptPresented, onDismiss: markLanguagePromptCompleted) {
            // Attached here, outside `appShell`'s language-keyed identity,
            // so switching languages inside the sheet rebuilds the shell
            // underneath without tearing the sheet itself down.
            LanguagePromptSheet()
                .environmentObject(languageStore)
                .environmentObject(themeStore)
        }
        .sheet(isPresented: modelDownloadSheetPresented) {
            ModelDownloadSheet()
                .environmentObject(backend)
                .environmentObject(themeStore)
                .interactiveDismissDisabled(backendProjection.snapshot.modelDownloadBusy)
        }
        // One switch for every surface in the window that holds its motion
        // in Performance mode (the chat surfaces, the S-Mode outlines).
        .environment(\.mtplxPerformanceLock, backendProjection.snapshot.configuration.performanceLock)
        .appliesBrand()
    }

    /// Every way out of the language prompt (Continue, Escape, the
    /// window closing) lands here, so "only once" holds without the
    /// sheet needing to know how it was closed.
    private func markLanguagePromptCompleted() {
        guard backend.configuration.languagePromptCompletedAt == nil else { return }
        var config = backend.configuration
        config.languagePromptCompletedAt = Date()
        try? backend.saveSettings(config)
    }

    private var modelDownloadSheetPresented: Binding<Bool> {
        Binding(
            get: { backendProjection.snapshot.modelDownloadPresented },
            set: { isPresented in
                if !isPresented {
                    backend.dismissModelDownloadPrompt()
                }
            }
        )
    }

    /// The pre-existing app shell - extracted from `body` verbatim so
    /// the onboarding branch can replace it cleanly without duplicating
    /// chrome / overlay setup.
    @ViewBuilder
    private var appShell: some View {
        let snapshot = backendProjection.snapshot
        ZStack(alignment: .top) {
            Brand.pianoRadial
                .ignoresSafeArea()

            if router.benchmarkOverlayPresented {
                // AIME is a benchmark, so it gets a quiet foreground surface:
                // no background LiveTab charts, gauge animation, tab bar, or
                // hidden chat/hermes overlays burning SwiftUI work underneath.
                BenchmarkOverlay()
                    .transition(.asymmetric(
                        insertion: .opacity.combined(with: .scale(scale: 0.98, anchor: .center)),
                        removal: .opacity
                    ))
                    .zIndex(15)
            } else {
                VStack(spacing: 0) {
                    // The chrome strips are fixed-height anchors at the
                    // top and bottom of the window. They get a higher
                    // `layoutPriority` than the body so SwiftUI always
                    // gives them their intrinsic size first and the body
                    // only ever gets whatever's left over.
                    TopChromeStrip(
                        backend: backend,
                        daemonState: snapshot.daemonState,
                        connectionState: snapshot.connectionState,
                        activeModelLabel: snapshot.activeModelLabel,
                        configuration: snapshot.configuration
                    )
                        .layoutPriority(2)
                    if let failure = snapshot.startupFailureMessage {
                        StartupFailureBanner(
                            reason: failure,
                            onViewLogs: { router.presentLogs() },
                            onDismiss: { backend.dismissStartupFailureBanner() }
                        )
                        .layoutPriority(2)
                    } else {
                        ConnectionIssueBanner(state: snapshot.connectionState)
                            .layoutPriority(2)
                    }
                    if let notice = snapshot.settingsRecoveryNotice {
                        SettingsRecoveryBanner(notice: notice) {
                            backend.dismissSettingsRecoveryNotice()
                        }
                        .layoutPriority(2)
                    }
                    if let failure = snapshot.configurationChangeFailure {
                        ConfigurationChangeFailureBanner(reason: failure) {
                            backend.dismissConfigurationChangeFailure()
                        }
                        .layoutPriority(2)
                    }
                    if let notice = snapshot.fanNotice {
                        FanNoticeBanner(message: notice, settingUp: snapshot.settingUpFanControl) {
                            Task { await backend.setUpFanControl() }
                        }
                        .layoutPriority(2)
                    }

                    // Dashboard + BottomTabBar are rendered for the normal
                    // app shell. Benchmark mode intentionally unmounts this
                    // subtree above so hidden charts cannot keep diffing while
                    // the model is solving AIME. Chat and Hermes get the same
                    // quiet background treatment below: keep chrome/navigation
                    // mounted, but do not keep Live charts or dashboard tabs
                    // diffing underneath a foreground work surface.
                    ZStack(alignment: .top) {
                        dashboardLayer
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                            .clipped()

                        if router.primaryMode == .chat {
                            ChatOverlay(
                                daemonState: snapshot.daemonState,
                                startupPhase: snapshot.startupPhase,
                                selectedModel: snapshot.configuration.model,
                                visionEnabled: snapshot.visionEnabled,
                                performanceLock: snapshot.configuration.performanceLock
                            ) {
                                withAnimation(chatOverlayAnimation) {
                                    router.showDashboard()
                                }
                            }
                            .equatable()
                            .transition(chatOverlayTransition)
                            .zIndex(1)
                        } else if router.primaryMode == .hermes {
                            HermesOverlay {
                                withAnimation(chatOverlayAnimation) {
                                    router.showDashboard()
                                }
                            }
                            .transition(chatOverlayTransition)
                            .zIndex(1)
                        } else if snapshot.daemonState.kind == .running {
                            // Expand-chat tab only renders when the
                            // daemon is running - chat needs a daemon
                            // to talk to, so a "pull chat up" handle
                            // would be misleading when the model is
                            // stopped. The tab slides down out of view
                            // on the same chatOverlayTransition the
                            // moment the daemon transitions out of
                            // .running, and slides back up when it
                            // returns.
                            VStack(spacing: 0) {
                                Spacer(minLength: 0)
                                SurfaceExpandTab(surface: router.expandableSurface) {
                                    withAnimation(chatOverlayAnimation) {
                                        router.reopenExpandableSurface()
                                    }
                                }
                                .padding(.bottom, 12)
                            }
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                            .allowsHitTesting(true)
                            .transition(chatOverlayTransition)
                            .zIndex(0)
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .clipped()
                    .layoutPriority(0)
                    .animation(chatOverlayAnimation, value: chatSlotKey)

                    BottomTabBar(
                        inFlightCount: snapshot.inFlightCount,
                        daemonState: snapshot.daemonState,
                        performanceLock: snapshot.configuration.performanceLock
                    )
                        .layoutPriority(2)
                }

                // Floating layers above the dashboard. NewMaxToast is the
                // pre-existing top-right toast; the two overlays are the
                // Play-button picker and the inference-params dropdown -
                // all anchored to the window, not to any particular tab.
                NewMaxToast()
                LaunchOverlay(
                    backend: backend,
                    configuration: snapshot.configuration,
                    presented: $router.launchPickerPresented
                )
                    .equatable()
                ModelPickerOverlay(
                    backend: backend,
                    configuration: snapshot.configuration,
                    daemonState: snapshot.daemonState,
                    presented: $router.modelPickerPresented,
                    modelUpdates: snapshot.modelUpdates,
                    modelPackUpdatingRepoID: snapshot.modelPackUpdatingRepoID,
                    modelPackUpdateStatus: snapshot.modelPackUpdateStatus,
                    modelPackUpdateNeedsRestart: snapshot.modelPackUpdateNeedsRestart,
                    modelPackTransfer: snapshot.modelPackTransfer,
                    packIntegrityReports: snapshot.packIntegrityReports
                )
                    .equatable()
            }

            // Reachable from both the normal shell and the benchmark header.
            InferenceParamsOverlay(
                backend: backend,
                snapshot: snapshot.inferenceParams,
                presented: $router.inferenceParamsPresented,
                openAllSettings: { [router] in
                    // Reachable from the benchmark header too; closing the
                    // overlay does not cancel a run.
                    if router.benchmarkOverlayPresented { router.closeBenchmark() }
                    router.openSettings()
                }
            )
                .equatable()
                .zIndex(20)

            // The one-time GitHub star prompt, above everything in the
            // window; it waits for a quiet moment (StarPromptPresenter).
            StarPromptLayer(performanceLock: snapshot.configuration.performanceLock)
                .zIndex(30)
        }
        .animation(.smooth(duration: 0.32), value: router.benchmarkOverlayPresented)
    }

    // MARK: - Chat overlay choreography
    //
    // Shared transition + animation between the chat overlay panel
    // and the bottom-centre expand tab so opening / closing reads as
    // one continuous slide rather than two unrelated animations.

    private var chatOverlayTransition: AnyTransition {
        .move(edge: .bottom).combined(with: .opacity)
    }

    /// Spring tuned for the chat drawer slide. Response 0.42 gives a
    /// long enough window-close feel that the close direction reads
    /// as a glide rather than a snap; damping 0.86 lands the panel
    /// without overshoot.
    private var chatOverlayAnimation: Animation? {
        guard !backendProjection.snapshot.configuration.performanceLock,
              !themeStore.reduceMotionPreference else {
            return nil
        }
        return .spring(response: 0.42, dampingFraction: 0.86)
    }

    /// Animation trigger key for the work-surface slot. Combines primaryMode
    /// + daemon-running state + selected collapsed surface so the implicit .animation modifier
    /// fires on either transition (open / close chat, OR daemon
    /// stopped while on the dashboard so the expand tab needs to
    /// slide away).
    private var chatSlotKey: String {
        let mode = router.primaryMode == .chat ? "chat" : "dash"
        let surface = router.primaryMode == .hermes ? "hermes" : mode
        let daemon = backendProjection.snapshot.daemonState.kind == .running ? "on" : "off"
        return "\(surface)|\(daemon)|\(router.expandableSurface.rawValue)"
    }

    @ViewBuilder
    private var dashboardLayer: some View {
        if router.primaryMode == .dashboard {
            DashboardSurface()
        } else {
            DashboardBackdropSurface()
        }
    }
}

// MARK: - DashboardSurface

struct DashboardSurface: View {
    @EnvironmentObject private var router: AppRouter
    @EnvironmentObject private var backend: MTPLXBackendStore

    /// The floating "Expand chat" handle hovers at the bottom-centre of
    /// this surface whenever it's visible (daemon running, dashboard
    /// mode). Reserve matching bottom clearance so a tab's bottom-most
    /// control - e.g. the KV-Quant option at the end of Settings - scrolls
    /// clear of it instead of sitting hidden under the pill.
    private var expandChatPillVisible: Bool {
        router.primaryMode == .dashboard && backend.daemonState.kind == .running
    }

    /// Tabs that reserve their own bottom scroll padding inside their
    /// `ScrollView` so their backgrounds extend cleanly behind the pill.
    private var tabManagesOwnBottomClearance: Bool {
        switch router.selection {
        case .live, .activity, .system: return true
        case .forge, .settings: return false
        }
    }

    var body: some View {
        Group {
            switch router.selection {
            case .live: LiveTab()
            case .activity: ActivityTab()
            case .system: SystemTab()
            case .forge: ForgeTab()
            case .settings: SettingsTab()
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .safeAreaInset(edge: .bottom, spacing: 0) {
            if expandChatPillVisible && !tabManagesOwnBottomClearance {
                Color.clear.frame(height: DashboardLayout.expandChatBottomClearance)
            }
        }
    }
}

private struct DashboardBackdropSurface: View {
    var body: some View {
        Brand.pianoRadial
            .ignoresSafeArea()
            .accessibilityHidden(true)
    }
}

// MARK: - Window notices

private extension View {
    /// The band every top-of-window notice sits on.
    func windowNoticeSurface(_ tint: Color) -> some View {
        padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(tint.opacity(0.14))
            .overlay(
                Rectangle()
                    .fill(tint.opacity(0.35))
                    .frame(height: 0.5),
                alignment: .bottom
            )
    }
}

/// What every top-of-window notice is made of: a symbol, its words, and
/// buttons beside them. A narrow window gives the words the whole width and
/// up to eight lines, with the buttons below: at 420 points two lines ended
/// before the part that says what to do.
struct WindowNotice<Buttons: View>: View {
    let symbol: String
    let words: String
    let tint: Color
    var lines = 2
    var cut = Text.TruncationMode.tail
    @ViewBuilder let buttons: Buttons

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) {
                icon
                text
                    .lineLimit(lines)
                    .truncationMode(cut)
                    .help(words)
                    .frame(idealWidth: 420, alignment: .leading)
                Spacer(minLength: 8)
                buttons
            }
            VStack(alignment: .trailing, spacing: 6) {
                HStack(alignment: .top, spacing: 10) {
                    icon
                    text
                        .lineLimit(8)
                        .help(words)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                HStack(spacing: 10) { buttons }
            }
        }
        .windowNoticeSurface(tint)
    }

    private var icon: some View {
        Image(systemName: symbol)
            .font(.callout)
            .foregroundStyle(tint)
    }

    private var text: some View {
        Text(words)
            .font(.system(.callout, design: .monospaced))
            .foregroundStyle(Brand.textHighlight)
    }
}

/// Above every page, the chat included, once per start: Max is saved and
/// the running engine does not hold the fans. One button puts the fan
/// helper back. Dismiss puts the notice away until the next start; the
/// fan setting keeps saying it for as long as it is true.
private struct FanNoticeBanner: View {
    let message: String
    let settingUp: Bool
    let onSetUp: () -> Void
    @State private var dismissed = false

    var body: some View {
        if !dismissed {
            WindowNotice(symbol: "fan", words: message, tint: Brand.warning) {
                FanControlSetupButton(running: settingUp, action: onSetUp)
                    .buttonStyle(.bordered)
                Button(tr("Dismiss")) { dismissed = true }
                    .buttonStyle(.borderless)
                    .controlSize(.small)
            }
        }
    }
}

// MARK: - SettingsRecoveryBanner

/// One-line, dismissable top-of-window notice: `settings.json` could not be
/// read at launch, the app started from defaults, and the original file
/// was kept beside it. Same shape as `ConnectionIssueBanner`, with a
/// Reveal in Finder action so the user can find what was preserved.
private struct SettingsRecoveryBanner: View {
    let notice: SettingsRecoveryNotice
    let onDismiss: () -> Void

    var body: some View {
        WindowNotice(symbol: "doc.badge.exclamationmark", words: message, tint: Brand.warning, lines: 1, cut: .middle) {
            Button(tr("Reveal in Finder")) {
                NSWorkspace.shared.activateFileViewerSelecting([notice.fileURL])
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            Button(tr("Dismiss"), action: onDismiss)
                .buttonStyle(.borderless)
                .controlSize(.small)
        }
    }

    private var message: String {
        switch notice {
        case .unreadableFileKept(let preservedAt, _):
            return tr(
                "Settings could not be read, so MTPLX is using defaults. The unreadable file was kept as %@.",
                preservedAt.lastPathComponent
            )
        case .unreadableFileLeftInPlace(let url, _, _):
            return tr(
                "Settings could not be read, so MTPLX is using defaults. %@ could not be set aside and will be replaced on the next save.",
                url.lastPathComponent
            )
        }
    }
}

/// Dismissable notice: a configuration change failed before its
/// restart reached the running daemon, which keeps serving the previous
/// configuration (#528). The engine badge stays about the engine; this
/// says what happened to the change.
private struct ConfigurationChangeFailureBanner: View {
    let reason: String
    let onDismiss: () -> Void

    var body: some View {
        WindowNotice(symbol: "exclamationmark.triangle", words: message, tint: Brand.warning) {
            Button(tr("Dismiss"), action: onDismiss)
                .buttonStyle(.borderless)
                .controlSize(.small)
        }
    }

    private var message: String {
        tr("The change could not be applied, so MTPLX is still running the previous settings: %@", reason)
    }
}

/// Persistent, dismissable top-of-window banner shown when model startup or
/// switching fails (or the daemon crashes). Shows the concise cause with
/// one-click access to Logs and clears automatically once a model starts.
private struct StartupFailureBanner: View {
    let reason: String
    let onViewLogs: () -> Void
    let onDismiss: () -> Void

    var body: some View {
        WindowNotice(symbol: "exclamationmark.triangle.fill", words: reason, tint: Brand.danger) {
            Button(tr("View Logs"), action: onViewLogs)
                .buttonStyle(.bordered)
                .controlSize(.small)
            Button(tr("Dismiss"), action: onDismiss)
                .buttonStyle(.borderless)
                .controlSize(.small)
        }
    }
}

// MARK: - ModelDownloadSheet

struct ModelDownloadSheet: View {
    @EnvironmentObject private var backend: MTPLXBackendStore
    @EnvironmentObject private var themeStore: ThemeStore

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            header
            if !refused {
                details
                if pendingTune != nil {
                    tuneBlock
                } else {
                    progressBlock
                }
            }
            if let failure = backend.modelDownloadFailure {
                failureBanner(failure, title: tr("Download failed"))
            }
            if let failure = backend.modelTuneFailure {
                failureBanner(failure, title: tr("Tuning didn't finish"))
            }
            actionRow
        }
        .padding(24)
        .frame(width: 520, alignment: .leading)
        .background(Brand.bgInner)
        .appliesAppearance()
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label(
                headerTitle,
                systemImage: headerIcon
            )
                .font(.system(size: 18, weight: .semibold, design: .rounded))
                .foregroundStyle(Brand.typeHi)
            Text(headerSubtitle)
                .font(.system(size: 12.5))
                .foregroundStyle(Brand.typeSecondary)
                .fixedSize(horizontal: false, vertical: true)
            if pendingTune == nil, !refused, let memoryNote {
                Text(memoryNote.text)
                    .font(.system(size: 12.5))
                    .foregroundStyle(Brand.typeSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    /// That the model runs partly from the SSD here, or that this Mac is too
    /// small for it: said before the download, not after it.
    private var memoryNote: ModelMemoryNote? {
        guard let request, let model = MTPLXModelOption.option(matching: request.repoID) else { return nil }
        return ModelMemoryNote(
            model: model,
            ramGiB: HardwareInspector.memoryGiB,
            limitGB: backend.configuration.memoryLimitGB,
            isExternal: ModelStoreVolume.isExternal(request.destinationPath)
        )
    }

    /// This Mac cannot run the model: the sheet says so and offers no
    /// download.
    private var refused: Bool {
        pendingTune == nil && memoryNote?.runs == false
    }

    private var details: some View {
        VStack(alignment: .leading, spacing: 10) {
            detailRow(label: tr("Model"), value: pendingTune?.repoID ?? request?.repoID ?? "Unknown")
            detailRow(label: tr("Destination"), value: pendingTune?.installedPath ?? progress?.destinationPath ?? request?.destinationPath ?? "")
            if let total = progress?.totalBytes ?? request?.totalBytes {
                detailRow(label: tr("Size"), value: Format.fileSize(total, fractionDigits: 2))
            }
            if let pendingTune {
                detailRow(label: tr("Candidates"), value: pendingTune.candidates.map(\.displayLabel).joined(separator: ", "))
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(Brand.cardSurface)
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .stroke(Brand.separator, lineWidth: 0.5)
                )
        )
    }

    private var progressBlock: some View {
        VStack(alignment: .leading, spacing: 10) {
            progressBar
            statusRow
            telemetryRow
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var progressBar: some View {
        let fraction = progress?.fraction ?? 0
        return GeometryReader { proxy in
            let width = max(0, proxy.size.width)
            let filled = min(width, max(backend.isModelDownloading ? 10 : 0, width * CGFloat(fraction)))
            ZStack(alignment: .leading) {
                Capsule()
                    .fill(Brand.separator.opacity(0.55))
                Capsule()
                    .fill(backend.isModelDownloading ? Brand.accentChrome : Brand.typeBody)
                    .frame(width: filled, height: 8)
                    .animation(themeStore.reduceMotionPreference ? nil : .easeInOut(duration: 0.25), value: fraction)
            }
        }
        .frame(height: 8, alignment: .leading)
        .frame(maxWidth: .infinity)
        .clipShape(Capsule())
        .clipped()
        .accessibilityLabel(tr("Download progress"))
        .accessibilityValue(tr("%lld percent", Int(fraction * 100)))
    }

    private var statusRow: some View {
        let bytes = progress?.bytesOnDisk ?? 0
        let total = progress?.totalBytes ?? request?.totalBytes
        let fraction = progress?.fraction ?? 0
        // The daemon counts only the repo's own files now; an older daemon
        // still reports the whole folder, so never print past the repo size.
        let shown = total.map { min(bytes, $0) } ?? bytes
        return HStack(spacing: 10) {
            Text(Format.fileSize(shown, fractionDigits: 2))
                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                .foregroundStyle(Brand.typeHi)
                .monospacedDigit()
            if let total {
                Text(tr("of %@", Format.fileSize(total, fractionDigits: 2)))
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(Brand.typeSecondary)
                    .monospacedDigit()
            }
            Spacer()
            Text(String(format: "%.0f%%", fraction * 100))
                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                .foregroundStyle(Brand.typeSecondary)
                .monospacedDigit()
        }
    }

    private var telemetryRow: some View {
        let rate = progress?.bytesPerSecond ?? 0
        let eta = progress?.etaSeconds
        let stalled = progress?.stalledSeconds ?? 0
        return HStack(spacing: 16) {
            if let retry = progress?.retry, backend.isModelDownloading {
                // The CLI is trying again on its own. The wait replaces the
                // speed and the ETA; the download is still running.
                DownloadRetryLine(retry: retry)
            } else {
                if let message = progress?.statusMessage, !message.isEmpty {
                    Text(message)
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundStyle(stalled >= 30 ? Brand.warning : Brand.typeSecondary)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
                Text(Format.transferRate(rate))
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundStyle(rate > 50_000 ? Brand.typeSecondary : Brand.typeTertiary)
                    .monospacedDigit()
                if stalled == 0, let eta, eta > 0 {
                    Text(tr("ETA %@", formatDuration(eta)))
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundStyle(Brand.typeTertiary)
                        .monospacedDigit()
                }
                if stalled >= 30 {
                    Label(tr("Stalled for %llds", stalled), systemImage: "exclamationmark.triangle.fill")
                        .font(.caption2)
                        .foregroundStyle(Brand.warning)
                }
            }
            Spacer()
        }
    }

    private var tuneBlock: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let result = backend.modelTuneResult {
                tuneResultCard(result)
            } else {
                if let status = backend.modelTuneStatusMessage {
                    tuneStatusBanner(status)
                }
                ForEach(pendingTune?.candidates ?? [], id: \.self) { candidate in
                    candidateRow(for: candidate)
                }
                if !backend.isModelTuning && backend.modelTuneFailure == nil {
                    Text(tr("Run tuning now, or skip and use the default MTP setting."))
                        .font(.system(size: 11.5))
                        .foregroundStyle(Brand.typeTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func tuneStatusBanner(_ status: String) -> some View {
        HStack(spacing: 10) {
            ProgressView()
                .controlSize(.small)
            Text(status)
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(Brand.typeSecondary)
                .lineLimit(2)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(10)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(Brand.cardSurface)
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .stroke(Brand.separator, lineWidth: 0.5)
                )
        )
    }

    private func candidateRow(for candidate: TuneCandidate) -> some View {
        let landed = backend.modelTuneCandidatesLanded[candidate]
        let isRunning = backend.isModelTuning
            && backend.modelTuneStatusMessage == nil
            && landed == nil
            && previousCandidatesDone(before: candidate)
        return HStack(spacing: 12) {
            Group {
                if landed != nil {
                    Image(systemName: "checkmark.circle.fill")
                        .foregroundStyle(Brand.success)
                } else if isRunning {
                    ProgressView()
                        .controlSize(.small)
                } else {
                    Image(systemName: "circle.dotted")
                        .foregroundStyle(Brand.typeTertiary)
                }
            }
            .font(.system(size: 15, weight: .medium))
            .frame(width: 18, height: 18)

            Text(candidate.displayLabel)
                .font(.system(size: 12.5, weight: .semibold))
                .foregroundStyle(Brand.typeHi)
                .lineLimit(1)
            Spacer(minLength: 10)
            if let landed {
                Text(formatTokS(landed.tokS))
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                    .foregroundStyle(Brand.typeBody)
                    .monospacedDigit()
            } else if isRunning {
                Text(tr("running"))
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(Brand.typeSecondary)
            } else {
                Text(verbatim: "--")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(Brand.typeTertiary)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(Brand.cardSurface)
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .stroke(Brand.separator, lineWidth: 0.5)
                )
        )
    }

    private func tuneResultCard(_ result: TuneResult) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Image(systemName: "checkmark.circle.fill")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(Brand.success)
                Text(tr("%@ saved", savedCandidateLabel(for: result)))
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Brand.typeHi)
                Spacer()
                if result.bestTokS > 0 {
                    Text(formatTokS(result.bestTokS))
                        .font(.system(size: 12, weight: .semibold, design: .monospaced))
                        .foregroundStyle(Brand.typeSecondary)
                        .monospacedDigit()
                }
            }
            ForEach(pendingTune?.candidates ?? [], id: \.self) { candidate in
                candidateRow(for: candidate)
            }
        }
    }

    @ViewBuilder
    private var actionRow: some View {
        if pendingTune != nil {
            tuneActionRow
        } else {
            downloadActionRow
        }
    }

    private var downloadActionRow: some View {
        HStack(spacing: 10) {
            Button {
                if backend.isModelDownloading {
                    backend.cancelModelDownload()
                } else {
                    backend.dismissModelDownloadPrompt()
                }
            } label: {
                Label(
                    backend.isModelDownloading ? tr("Stop") : (refused ? tr("Close") : tr("Cancel")),
                    systemImage: backend.isModelDownloading ? "stop.fill" : "xmark"
                )
            }
            .buttonStyle(ModelDownloadSecondaryButtonStyle())
            .keyboardShortcut(.cancelAction)

            Spacer()

            if !backend.isModelDownloading, !refused {
                Button {
                    backend.downloadPendingModelAndStart()
                } label: {
                    Label(primaryTitle, systemImage: "arrow.down.circle.fill")
                }
                .buttonStyle(ModelDownloadPrimaryButtonStyle())
                .keyboardShortcut(.defaultAction)
            }
        }
    }

    private var tuneActionRow: some View {
        HStack(spacing: 10) {
            Button {
                if backend.isModelTuning {
                    backend.cancelPendingModelTune()
                } else {
                    backend.dismissModelDownloadPrompt()
                }
            } label: {
                Label(
                    backend.isModelTuning ? tr("Stop") : tr("Cancel"),
                    systemImage: backend.isModelTuning ? "stop.fill" : "xmark"
                )
            }
            .buttonStyle(ModelDownloadSecondaryButtonStyle())
            .keyboardShortcut(.cancelAction)

            Spacer()

            if !backend.isModelTuning {
                if backend.modelTuneResult != nil {
                    Button {
                        backend.startPendingTunedModel()
                    } label: {
                        Label(startTitle, systemImage: "play.fill")
                    }
                    .buttonStyle(ModelDownloadPrimaryButtonStyle())
                    .keyboardShortcut(.defaultAction)
                } else {
                    Button {
                        backend.skipPendingModelTune()
                    } label: {
                        Label(
                            backend.modelTuneFailure == nil ? tr("Skip") : tr("Skip and Use Default"),
                            systemImage: "forward.fill"
                        )
                    }
                    .buttonStyle(ModelDownloadSecondaryButtonStyle())

                    Button {
                        backend.runPendingModelTune()
                    } label: {
                        Label(backend.modelTuneFailure == nil ? tr("Run Tuning") : tr("Retry"), systemImage: "speedometer")
                    }
                    .buttonStyle(ModelDownloadPrimaryButtonStyle())
                    .keyboardShortcut(.defaultAction)
                }
            }
        }
    }

    private func detailRow(label: String, value: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text(label.uppercased())
                .font(.system(size: 10, weight: .bold, design: .monospaced))
                .foregroundStyle(Brand.typeTertiary)
                .frame(width: 92, alignment: .leading)
            Text(value.isEmpty ? "--" : value)
                .font(.system(size: 11.5, design: .monospaced))
                .foregroundStyle(Brand.typeSecondary)
                .lineLimit(2)
                // .tail, not .middle: multi-line middle truncation is a
                // macOS 26 layout-spin trigger (streamwar A7).
                .truncationMode(.tail)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func failureBanner(_ message: String, title: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.system(size: 14))
                .foregroundStyle(Brand.danger)
            VStack(alignment: .leading, spacing: 4) {
                Text(title)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(Brand.typeHi)
                Text(message)
                    .font(.system(size: 11))
                    .foregroundStyle(Brand.typeSecondary)
                    .lineLimit(4)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(Brand.danger.opacity(0.08))
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .stroke(Brand.danger.opacity(0.4), lineWidth: 0.5)
                )
        )
    }

    private var request: PendingModelDownload? {
        backend.pendingModelDownload
    }

    private var progress: DownloadProgressSnapshot? {
        backend.modelDownloadProgress
    }

    private var pendingTune: PendingModelTune? {
        backend.pendingModelTune
    }

    private var headerTitle: String {
        if let pendingTune {
            if backend.isModelTuning {
                return tr("Tuning %@", pendingTune.shortName)
            }
            if backend.modelTuneResult != nil {
                return tr("%@ tuned", pendingTune.shortName)
            }
            return tr("Tune %@?", pendingTune.shortName)
        }
        let name = request?.shortName ?? tr("model")
        return refused ? name : tr("Download %@?", name)
    }

    private var headerSubtitle: String {
        if pendingTune != nil {
            if backend.modelTuneResult != nil {
                return tr("MTPLX saved the measured setting for this model.")
            }
            return tr("MTPLX can test this model on your Mac and save the fastest MTP setting. Fans may ramp for a few minutes.")
        }
        if refused, let memoryNote { return memoryNote.text }
        return tr("This model isn't on this Mac yet. It downloads once, then starts by itself.")
    }

    private var headerIcon: String {
        if pendingTune != nil {
            if backend.modelTuneResult != nil { return "checkmark.circle.fill" }
            return "speedometer"
        }
        return refused ? "memorychip" : "arrow.down.circle.fill"
    }

    private var primaryTitle: String {
        if backend.modelDownloadFailure != nil {
            return tr("Retry")
        }
        if progress?.isComplete == true {
            return request?.launchAction == .restart ? tr("Restart") : tr("Start")
        }
        if request?.launchAction == .restart {
            return tr("Download & Restart")
        }
        return tr("Download & Start")
    }

    private var startTitle: String {
        pendingTune?.launchAction == .restart ? tr("Restart") : tr("Start")
    }

    private func previousCandidatesDone(before candidate: TuneCandidate) -> Bool {
        let candidates = pendingTune?.candidates ?? []
        guard let index = candidates.firstIndex(of: candidate), index > 0 else { return true }
        for earlier in candidates[..<index] {
            if backend.modelTuneCandidatesLanded[earlier] == nil {
                return false
            }
        }
        return true
    }

    private func savedCandidateLabel(for result: TuneResult) -> String {
        if result.bestCandidate != .ar {
            return result.bestCandidate.displayLabel
        }
        if let bestMTP = result.allCandidates
            .filter({ $0.candidate != .ar })
            .max(by: { $0.tokS < $1.tokS })
        {
            return bestMTP.candidate.displayLabel
        }
        return pendingTune?.modelFamily == "gemma4" ? TuneCandidate.block6.displayLabel : TuneCandidate.d2.displayLabel
    }

    private func formatDuration(_ seconds: Double) -> String {
        let total = Int(max(0, seconds))
        let h = total / 3600
        let m = (total % 3600) / 60
        let s = total % 60
        if h > 0 { return tr("%lldh %lldm", h, m) }
        if m > 0 { return tr("%lldm %llds", m, s) }
        return tr("%llds", s)
    }

    private func formatTokS(_ value: Double) -> String {
        guard value > 0 else { return "--" }
        return tr("%.1f tps", value)
    }
}

private struct ModelDownloadPrimaryButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 12, weight: .semibold, design: .rounded))
            .labelStyle(.titleAndIcon)
            .foregroundStyle(Brand.bgOuter)
            .padding(.horizontal, 14)
            .frame(height: 34)
            .background(
                Capsule()
                    .fill(Brand.typeBody.opacity(configuration.isPressed ? 0.82 : 1))
            )
    }
}

private struct ModelDownloadSecondaryButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 12, weight: .semibold, design: .rounded))
            .labelStyle(.titleAndIcon)
            .foregroundStyle(Brand.typeSecondary)
            .padding(.horizontal, 12)
            .frame(height: 34)
            .background(
                Capsule()
                    .fill(Brand.cardSurface.opacity(configuration.isPressed ? 0.7 : 1))
                    .overlay(Capsule().stroke(Brand.separator, lineWidth: 0.5))
            )
    }
}
