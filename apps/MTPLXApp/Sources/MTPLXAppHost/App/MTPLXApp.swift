import SwiftUI
import SwiftData
import AppKit
import Dispatch
import MTPLXAppCore

@MainActor
final class AppStopCoordinator: ObservableObject {
    @Published private(set) var isStoppingEverything = false

    var stopAllHandler: ((_ reason: String) async -> Void)?

    func stopAll(reason: String = "unspecified") async {
        guard !isStoppingEverything else { return }
        isStoppingEverything = true
        defer { isStoppingEverything = false }
        await stopAllHandler?(reason)
    }
}

/// Quit waits for the clean-up, which ends when the server's process is gone:
/// the server may need some seconds to save its chats. Whoever opens MTPLX
/// again in those seconds wants MTPLX, so the quit is called off and the same
/// app stays, with the server still on its way out. A start in it waits for
/// that server to be gone, as every start does.
@MainActor
final class AppTerminationCoordinator {
    static let shared = AppTerminationCoordinator()

    /// Stops everything the app runs; returns when the server's process is gone.
    var cleanup: (() async -> Void)?
    /// Takes the menu bar item out for a quit and puts it back for a reopen.
    var showMenuBarItem: ((Bool) -> Void)?
    /// What a launch does once its window is up, for an app opened again
    /// during a quit; runs when that quit's clean-up has ended.
    var afterReopen: (() async -> Void)?

    /// A quit is waiting for the clean-up.
    private(set) var isQuitting = false
    private var end: (() -> Void)?
    private var isCleaningUp = false

    /// `end` ends the app; it runs when the clean-up has, unless MTPLX was
    /// opened again meanwhile. A quit that follows such a reopen while the
    /// first clean-up still runs waits for that same clean-up.
    func quit(end: @escaping () -> Void) {
        isQuitting = true
        self.end = end
        showMenuBarItem?(false)
        guard !isCleaningUp else { return }
        isCleaningUp = true
        Task { @MainActor in
            await cleanup?()
            isCleaningUp = false
            if isQuitting {
                self.end?()
            } else {
                await afterReopen?()
            }
        }
    }

    /// MTPLX was opened again. True when that called a waiting quit off.
    func reopen() -> Bool {
        guard isQuitting else { return false }
        AppQuitChildren.shared.quitWasCalledOff()
        isQuitting = false
        end = nil
        showMenuBarItem?(true)
        return true
    }
}

private final class MTPLXApplicationDelegate: NSObject, NSApplicationDelegate {
    /// The windows a quit took off the screen, for a reopen to put back.
    private var windowsHiddenForQuit: [NSWindow] = []

    func applicationWillFinishLaunching(_ notification: Notification) {
        // One window, no document tabs: without this macOS adds Show Tab
        // Bar and Show All Tabs to the View and Window menus.
        NSWindow.allowsAutomaticWindowTabbing = false
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        // The server may need some seconds to save its chats. Whoever quits is done with
        // MTPLX and sees nothing of that: the windows and the Dock icon go at once.
        // A second Quit in those seconds changes nothing: AppKit does not ask again
        // while a quit waits, so the server is never left behind half saved.
        // The menu bar item goes first, so its own window is not among those kept.
        AppTerminationCoordinator.shared.quit {
            sender.reply(toApplicationShouldTerminate: true)
        }
        let visible = sender.windows.filter(\.isVisible)
        windowsHiddenForQuit += visible.filter { $0.styleMask.contains(.titled) }
        visible.forEach { $0.orderOut(nil) }
        sender.setActivationPolicy(.accessory)
        return .terminateLater
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        // Opened again (Dock, Finder, Spotlight, `open -a`) while a quit waits for the
        // server: macOS wakes this hidden app, not a new one. It used to show a window
        // and then end under it. Now the quit is off and the app is back as it was.
        guard AppTerminationCoordinator.shared.reopen() else { return true }
        sender.reply(toApplicationShouldTerminate: false)
        sender.setActivationPolicy(.regular)
        windowsHiddenForQuit.forEach { $0.orderFront(nil) }
        windowsHiddenForQuit = []
        MenuBarController.showMainWindow()
        return false
    }
}

private final class AppMemoryPressureMonitor {
    private var source: DispatchSourceMemoryPressure?

    func start() {
        guard source == nil else { return }
        let pressureSource = DispatchSource.makeMemoryPressureSource(
            eventMask: [.warning, .critical],
            queue: .main
        )
        pressureSource.setEventHandler {
            ChatRenderCaches.clearMemoryPressureSensitiveCaches()
        }
        pressureSource.resume()
        source = pressureSource
    }
}

@main
struct MTPLXApp: App {
    @NSApplicationDelegateAdaptor(MTPLXApplicationDelegate.self) private var appDelegate
    // Retain the backend without subscribing the whole Scene to its metrics.
    // ContentView projects shell state; live views observe their own updates.
    @State private var backend: MTPLXBackendStore
    @StateObject private var themeStore = ThemeStore()
    /// Language choice; constructed in init() so tr() answers in the
    /// persisted language before the first body evaluation.
    @StateObject private var languageStore: LanguageStore
    @StateObject private var router = AppRouter()
    /// Settings tab editing session. Owned here, like the router, so the
    /// draft a user is editing survives the dashboard rebuilding the tab
    /// on every selection change.
    @StateObject private var settingsDrafts = SettingsDraftStore()
    @StateObject private var chatViewModel: ChatViewModel
    @StateObject private var hermesAgentStore: HermesAgentStore
    @StateObject private var stopCoordinator: AppStopCoordinator
    @StateObject private var appUpdater = MTPLXAppUpdater()
    /// Forge orchestrator lives at the app root so wizard state +
    /// in-flight build progress survive tab switches. Without this
    /// the user would lose mid-build progress every time they
    /// switched to Live or Settings.
    @StateObject private var forgeOrchestrator = ForgeOrchestrator()
    /// Benchmark orchestrator lives at the app root so an in-flight
    /// AIME run survives overlay close (the BenchmarkOverlay is
    /// dismissable but does NOT cancel the run). Same lifetime
    /// guarantee as forgeOrchestrator.
    @StateObject private var benchmarkOrchestrator: BenchmarkOrchestrator
    /// What the chat store had to do at launch to open (kept aside an
    /// unreadable store, or fell back to memory). Lives at the app root so
    /// the sidebar's banner survives until the user dismisses it.
    @StateObject private var chatStoreRecovery: ChatStoreRecoveryState
    /// MTPLX in the menu bar (#692): an AppKit status item fed from the
    /// backend at most once a second (MenuBarController.swift). Held like the
    /// backend, not as a StateObject: nothing in this Scene observes it, so
    /// a new reading writes the item's title and never re-evaluates the Scene.
    @State private var menuBarController: MenuBarController
    /// The one-time GitHub star prompt after the third model load. Held
    /// like the backend: only `StarPromptLayer` observes it.
    @State private var starPrompt = StarPromptPresenter()
    private let chatContainer: ModelContainer
    private let memoryPressureMonitor = AppMemoryPressureMonitor()

    init() {
        // Opened from a shell inside another coding agent, the app would
        // start its engine and every client inside that agent's session.
        ClientOpenings.leaveAgentSession()
        AppWebCache.keepNothing()
        // Existing users skip onboarding, so the legacy terminal symlink is
        // migrated on every app launch, before a terminal can run the
        // bundled Python through it without the signature-safe bytecode
        // cache environment. It reads and may rewrite files under ~/.mtplx,
        // which nothing in the window waits for, so it runs off the main
        // thread instead of ahead of the first frame.
        Task.detached(priority: .utility) {
            _ = try? RuntimeSetupService.migrateLegacyTerminalShimIfNeeded()
            AppWebCache.deleteLeftovers()
            // The cream wordmark is re-toned from the shipped raster one
            // pixel at a time, once. Doing it here keeps that pass off the
            // first light-mode frame.
            _ = wordmarkNSImage(for: .light)
        }
        let languageStore = LanguageStore()
        // The one place the real app is assembled, so the one place a failed
        // start is written to the user's ~/.mtplx/logs (#504). Every other
        // construction, tests included, keeps the supervisor's default of
        // writing nothing.
        let backend = MTPLXBackendStore(
            supervisor: DaemonSupervisor(
                logStore: BoundedLogStore(persistenceURL: BoundedLogStore.defaultPersistenceURL()),
                startFailureReportURL: StartFailureReport.defaultURL()
            )
        )
        // Existing users skip onboarding, so after an in-app update nothing
        // else brings the terminal's `mtplx` to this version. Once per app
        // version, off the main thread; a new user's onboarding does it.
        if backend.configuration.onboardingCompletedAt != nil {
            Task.detached(priority: .utility) {
                RuntimeSetupService().syncTerminalCLIAfterAppUpdate()
            }
        }
        let hermesAgentStore = HermesAgentStore()
        let benchmarkOrchestrator = BenchmarkOrchestrator()
        let stopCoordinator = AppStopCoordinator()
        // A store that will not open is kept beside itself and replaced
        // with a fresh one, or the app runs on memory for this session;
        // the notice reaches the chat sidebar so neither is silent.
        let openedStore = ChatStore.open()
        let container = openedStore.container
        let chatStoreRecovery = ChatStoreRecoveryState(notice: openedStore.notice)
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { [backend] in
                MTPLXChatClient(apiClient: backend.apiClient)
            },
            modelName: { [backend] in
                backend.health?.model
                    ?? backend.snapshot?.modelId
                    ?? backend.configuration.model
            },
            reasoningEnabledProvider: { [backend] in
                if let enableThinking = backend.settings?.enableThinking {
                    return enableThinking
                }
                return ChatReasoningPolicy.enableThinking(
                    explicitMode: backend.settings?.reasoning
                        ?? backend.configuration.reasoning,
                    modelControls: backend.settings?.modelControls,
                    modelFamily: backend.settings?.modelFamily
                        ?? backend.configuration.liveSettingsModelFamily
                )
            },
            onDaemonUnreachable: { [backend] in
                backend.markDaemonUnreachable(
                    reason: "MTPLX lost contact with the model server. Start it again."
                )
            },
            performanceLock: backend.configuration.performanceLock,
            performanceLockPublisher: backend.$configuration
                .map(\.performanceLock)
                .removeDuplicates()
                .eraseToAnyPublisher(),
            systemPromptProvider: { [backend] in
                backend.configuration.chatSystemPrompt
            },
            contextWindow: { [backend] in
                backend.health?.executionWindow?.tokens ?? backend.health?.contextWindow
            }
        )
        let webDashboard = WebDashboardService(backend: backend)
        _backend = State(initialValue: backend)
        _languageStore = StateObject(wrappedValue: languageStore)
        _chatViewModel = StateObject(wrappedValue: viewModel)
        _hermesAgentStore = StateObject(wrappedValue: hermesAgentStore)
        _stopCoordinator = StateObject(wrappedValue: stopCoordinator)
        _benchmarkOrchestrator = StateObject(wrappedValue: benchmarkOrchestrator)
        _chatStoreRecovery = StateObject(wrappedValue: chatStoreRecovery)
        let menuBarReadout = MenuBarReadout()
        menuBarReadout.attach(to: backend)
        let menuBarController = MenuBarController(readout: menuBarReadout) {
            [backend, stopCoordinator, languageStore] in
            // Built when the panel opens, released when it closes. Its own
            // ThemeStore reads the same stored look as the window's.
            AnyView(
                MenuBarDashboard()
                    .environmentObject(backend)
                    .environmentObject(stopCoordinator)
                    .environmentObject(ThemeStore())
                    .environmentObject(languageStore)
                    .environment(\.locale, languageStore.language.locale)
                    .environment(\.layoutDirection, languageStore.language.isRightToLeft ? .rightToLeft : .leftToRight)
            )
        }
        _menuBarController = State(initialValue: menuBarController)
        // After launch: the status bar takes items once the app has finished launching.
        DispatchQueue.main.async { menuBarController.start() }
        self.chatContainer = container
        memoryPressureMonitor.start()
        stopCoordinator.stopAllHandler = { [backend, viewModel, hermesAgentStore, benchmarkOrchestrator] reason in
            let stack = Thread.callStackSymbols.prefix(12).joined(separator: "\n")
            AIMEDiagnostics.record(
                "app_stop_all_invoked",
                fields: [
                    "reason": .string(reason),
                    "benchmark_run_id": .string(benchmarkOrchestrator.runID ?? ""),
                    "benchmark_state": .string(benchmarkOrchestrator.state.rawValue),
                    "daemon_state": .string(backend.daemonState.kind.rawValue),
                    "call_stack": .string(stack)
                ],
                flushImmediately: true,
                force: true
            )
            if benchmarkOrchestrator.runID != nil || benchmarkOrchestrator.state.isLive {
                await benchmarkOrchestrator.cancel(reason: "app_stop_all:\(reason)")
            }
            // Every conversation's in-flight turn, not just the visible
            // one - chat turns are per-conversation since issue #324.
            await viewModel.cancelAllTurns()
            await backend.stopDaemon()
            await hermesAgentStore.stop()
        }
        AppTerminationCoordinator.shared.cleanup = { [stopCoordinator, backend, webDashboard] in
            webDashboard.stop()
            // A pack download, a tune or a Forge build runs as its own
            // child. Left behind by a quit, most of all the quit an app
            // update asks for, it keeps writing while the new app
            // reinstalls the runtime under it.
            await AppQuitChildren.shared.stopAll()
            await stopCoordinator.stopAll(reason: "app_termination")
            // stopDaemon() now detaches the slow process reap; wait for it
            // here so quitting the app never orphans the serve child.
            await backend.awaitDaemonTeardown()
        }
        AppTerminationCoordinator.shared.showMenuBarItem = { [menuBarController] shown in
            if shown { menuBarController.start() } else { menuBarController.stop() }
        }
        AppTerminationCoordinator.shared.afterReopen = { [backend] in
            if backend.configuration.onboardingCompletedAt != nil, backend.configuration.launchDaemonOnOpen {
                await backend.startDaemon()
            }
        }
    }

    var body: some Scene {
        WindowGroup("MTPLX", id: "main") {
            ContentView(backend: backend)
                .background(MenuBarOpenWindowBridge())
                .environmentObject(backend)
                .environmentObject(themeStore)
                .environmentObject(languageStore)
                // Live language switch: every tr() lookup already answers
                // in the new language once the store publishes; the locale
                // drives SwiftUI's own number/date formatting and the
                // layout direction flips the whole tree for Arabic.
                .environment(\.locale, languageStore.language.locale)
                .environment(\.layoutDirection, languageStore.language.isRightToLeft ? .rightToLeft : .leftToRight)
                .environmentObject(router)
                .environmentObject(settingsDrafts)
                .environmentObject(chatViewModel)
                .environmentObject(hermesAgentStore)
                .environmentObject(stopCoordinator)
                .environmentObject(forgeOrchestrator)
                .environmentObject(benchmarkOrchestrator)
                .environmentObject(chatStoreRecovery)
                .environmentObject(starPrompt)
                .modelContainer(chatContainer)
                .task {
                    // Wire the benchmark orchestrator to read the
                    // freshest MTPLXAPIClient every call so mid-run
                    // port/key changes in Settings don't strand it.
                    // The readiness hook starts/adopts the daemon path
                    // before the first AIME request, so the benchmark
                    // button is product-real even from a cold app.
                    benchmarkOrchestrator.attach(
                        apiClientProvider: { [backend] in backend.apiClient },
                        daemonReadinessProvider: { [backend] in
                            _ = try await backend.ensureDaemonReadyForBenchmark()
                            try? await backend.refreshSnapshot()
                        },
                        startOptionsProvider: { [backend] in
                            BenchmarkStartOptions(settings: backend.settings)
                        }
                    )
                    backend.loadPersistedSettings()
                    // Onboarding gate: if the user has never finished
                    // the first-launch flow, the entire window takes
                    // over with `OnboardingExperienceView` and the
                    // daemon stays stopped - there's nothing useful to
                    // do until they pick a model and download it. The
                    // decision reads the persisted settings alone, so a
                    // brand-new user never sees the dashboard shell
                    // while a network check is pending.
                    if backend.configuration.onboardingCompletedAt == nil {
                        router.onboardingPhase = .onboarding
                    } else {
                        router.onboardingPhase = .completed
                        // Installs that onboarded before the Language
                        // step existed are asked once, here, so they
                        // learn the app speaks their language and where
                        // to change it. Stamped on dismiss (ContentView).
                        if backend.configuration.shouldOfferLanguagePrompt {
                            router.languagePromptPresented = true
                        }
                    }
                    // The runtime card (installed CLI version, published
                    // manifest) is advisory: refresh it in the background
                    // and never ahead of the onboarding decision or a
                    // daemon launch.
                    backend.scheduleRuntimeUpdateStatusRefresh()
                    Task(priority: .utility) { await backend.refreshLogs() }
                    // Daemon-ready handoff: launch targets with their own
                    // user surface should open only after the server is
                    // actually responding. Chat flips into the native
                    // surface; Open WebUI opens the old browser chat root.
                    backend.onDaemonReady = { [weak backend, router] target in
                        switch target {
                        case .chat:
                            router.showChat()
                        case .openWebUI:
                            backend?.openWebChat()
                        case .hermes:
                            router.showHermesBrowse()
                        default:
                            break
                        }
                    }
                    starPrompt.attach(
                        backend: backend,
                        router: router,
                        benchmark: benchmarkOrchestrator,
                        forge: forgeOrchestrator
                    )
                    // No auto-start during onboarding - the user hasn't
                    // even picked a model yet. After onboarding, the
                    // launch-on-open preference still applies for power
                    // users who set it true.
                    if router.onboardingPhase == .onboarding {
                        return
                    }
                    if backend.configuration.launchDaemonOnOpen {
                        await backend.startDaemon()
                    } else {
                        await backend.attachExistingDaemonIfOwned()
                    }
                }
                .overlay(alignment: .bottomTrailing) {
                    if let pending = appUpdater.pendingUpdate {
                        UpdateAvailableToast(
                            update: pending,
                            onInstall: { appUpdater.installPendingUpdate() },
                            onLater: { appUpdater.dismissPendingUpdate() }
                        )
                        .padding(.trailing, 20)
                        // Clear the tab bar instead of covering
                        // Forge/Settings.
                        .padding(.bottom, 84)
                        .transition(
                            .asymmetric(
                                insertion: .move(edge: .bottom).combined(with: .opacity),
                                removal: .opacity
                            )
                        )
                    }
                }
                .animation(
                    .spring(response: 0.4, dampingFraction: 0.8),
                    value: appUpdater.pendingUpdate
                )
        }
        .windowStyle(.hiddenTitleBar)
        // The 420×540 floor is pinned as an explicit AppKit
        // `contentMinSize` by WindowSizingTuner. `.contentMinSize`
        // resizability kept `.minSize` in the hosting view's sizing
        // options, which re-derives window extrema with a FULL
        // `sizeThatFits` walk of the transcript on every constraint
        // invalidation (34% of the idle main thread on a long chat;
        // the 2026-08-17 streaming-freeze field regression).
        .windowResizability(.automatic)
        // Open at a generous default. Without this the window opens close to
        // its 420pt minimum, which crushed wide surfaces like the AIME
        // benchmark header on first launch ("default sizing" looked squashed).
        .defaultSize(width: 1240, height: 820)
        .commands {
            CommandGroup(replacing: .newItem) {}

            // `replacing` (not `after`): the system's default About
            // item would otherwise sit alongside ours (QA-124).
            CommandGroup(replacing: .appInfo) {
                Button(tr("About MTPLX…")) { router.presentAbout() }
                CheckForUpdatesCommand(updater: appUpdater, languageStore: languageStore)
            }

            // Where every Mac app keeps it: MTPLX has no Settings scene, so
            // the standard item opens the Settings page in the window.
            CommandGroup(replacing: .appSettings) {
                Button(tr("Settings…")) {
                    if router.benchmarkOverlayPresented { router.closeBenchmark() }
                    router.openSettings()
                }
                .keyboardShortcut(",", modifiers: [.command])
            }

            CommandGroup(after: .appInfo) {
                Divider()

                Button(tr("Start MTPLX")) {
                    Task { await backend.startDaemon() }
                }
                .keyboardShortcut("r", modifiers: [.command])

                Button(tr("Stop MTPLX")) {
                    Task {
                        await stopCoordinator.stopAll(reason: "menu_stop_daemon")
                    }
                }
                .keyboardShortcut(".", modifiers: [.command])

                Button(tr("Restart MTPLX")) {
                    Task {
                        await stopCoordinator.stopAll(reason: "menu_restart_daemon")
                        await backend.startDaemon()
                    }
                }
                .keyboardShortcut("r", modifiers: [.command, .shift])

                Divider()

                Button(tr("Toggle Performance Lock")) {
                    Task {
                        var config = backend.configuration
                        config.performanceLock.toggle()
                        try? backend.saveSettings(config)
                        backend.startMetricsStream()
                    }
                }
                .keyboardShortcut("l", modifiers: [.command, .option])
            }

            // Into the system View menu (beside Enter Full Screen), not a
            // second menu of the same name.
            CommandGroup(before: .toolbar) {
                ForEach(Array(AppTab.allCases.enumerated()), id: \.element.id) { index, tab in
                    Button(tab.title) {
                        router.select(tab)
                    }
                    .keyboardShortcut(KeyEquivalent(Character("\(index + 1)")), modifiers: [.command])
                }
                Divider()
                Button(tr("Next Tab")) { router.nextTab() }
                    .keyboardShortcut("]", modifiers: [.command])
                Button(tr("Previous Tab")) { router.previousTab() }
                    .keyboardShortcut("[", modifiers: [.command])
                Divider()
                Button(router.benchmarkOverlayPresented ? tr("Close Benchmark") : tr("Open Benchmark")) {
                    if router.benchmarkOverlayPresented {
                        router.closeBenchmark()
                    } else {
                        router.openBenchmark()
                    }
                }
                .keyboardShortcut("b", modifiers: [.command])
                Divider()
                Button(tr("Open Logs…")) { router.presentLogs() }
                    .keyboardShortcut("l", modifiers: [.command, .shift])
                Button(tr("Refresh")) {
                    Task { await backend.refresh() }
                }
                .keyboardShortcut("r", modifiers: [.command, .option])
            }

            CommandMenu(tr("Chat")) {
                Button(tr("New Chat")) {
                    if router.primaryMode != .chat { router.showChat() }
                    _ = chatViewModel.createNewConversation()
                }
                .keyboardShortcut("n", modifiers: [.command])
                Button(router.chatSidebarCollapsed ? tr("Show Sidebar") : tr("Hide Sidebar")) {
                    withAnimation(.smooth(duration: 0.22)) {
                        router.chatSidebarCollapsed.toggle()
                    }
                }
                .keyboardShortcut("/", modifiers: [.command])
                .disabled(router.primaryMode != .chat)
                Divider()
                Button(tr("Toggle Web Search")) {
                    chatViewModel.webSearchEnabled.toggle()
                }
                .keyboardShortcut("g", modifiers: [.command, .shift])
                .disabled(chatViewModel.current == nil)
                Divider()
                // Its own shortcut, not Esc: the chat surface owns Esc
                // (stop while streaming, close when idle - see
                // ChatEscapePolicy), and two Esc bindings left the
                // outcome to responder order.
                Button(tr("Stop Generating")) {
                    Task { await chatViewModel.cancel() }
                }
                .keyboardShortcut(".", modifiers: [.command, .shift])
                .disabled(!chatViewModel.isStreaming)
            }
        }
    }
}
