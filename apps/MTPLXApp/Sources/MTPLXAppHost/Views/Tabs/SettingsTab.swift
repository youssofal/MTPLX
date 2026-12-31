import Combine
import SwiftUI
import MTPLXAppCore
#if canImport(AppKit)
import AppKit
#endif

// MARK: - SettingsTab
//
// The Settings page: a sidebar of sections (General, Model, Performance,
// Memory, Cache, Clients, Cooling, Advanced) beside one section's rows,
// search across all of them, and one save bar for every pending edit.
// Opened from the gear in the top bar and Cmd-,. The controls, their
// bindings and what they save are the same ones the page always had; the
// catalog (`SettingsCatalog.swift`) says where each one lives.

private struct SettingsBackendSnapshot: Equatable {
    let configuration: MTPLXAppConfiguration
    let configuredModelFamily: String
    let configuredModelHasLocalDrafter: Bool
    let daemonRunning: Bool
    /// The cooling tier the control shows.
    let cooling: CoolingTierReadout
    /// Max is saved and the running engine does not hold the fans.
    let fanNotice: String?
    let settingUpFanControl: Bool
    /// Set while the block drafter owns drafting, in Default mode or
    /// S-Mode, so the MTP depth rows say they do not apply.
    let blockDrafter: BlockDrafterReadout?
    let lastLaunchScheduling: DaemonLaunchScheduling?
    let daemonRestartStatus: DaemonRestartStatus
    let daemonRestartEligibility: DaemonRestartEligibility
    let snapshotIntervalBounds: AppCapabilities.SnapshotInterval?
    let memoryPlan: MemoryPlanStatus?
    let settings: MutableSettings?
    let startupModelControls: ModelControls?
    /// The configured model's catalog entry, nil when it is not a catalog
    /// pack: the memory lines are worked out from its sizes.
    let configuredModelOption: MTPLXModelOption?
    /// It can run partly from its drive, and that is not the Mac's own.
    let configuredModelIsExternal: Bool
    /// Where the running daemon keeps the n-gram table, when it says.
    let ngramTableRunning: MTPLXNgramTableMode?
    /// The engine's check row for the configured model, once a check has
    /// run. Its optional faster drafter is offered beside the mode.
    let configuredModelCheck: ModelUpdateInfo?
    /// What the configured model's optional faster drafter asks of the
    /// user, nil for the many models that have none.
    let fasterDrafter: FasterDrafterState?
    /// A pack transfer is running, so another cannot start.
    let modelPackTransferBusy: Bool

    @MainActor
    init(
        backend: MTPLXBackendStore,
        configuredModelFamily: String,
        configuredModelHasLocalDrafter: Bool,
        configuredModelOption: MTPLXModelOption?,
        configuredModelIsExternal: Bool,
        configuredModelRepoID: String,
        configuredModelFolder: String?
    ) {
        configuration = backend.configuration
        self.configuredModelFamily = configuredModelFamily
        self.configuredModelHasLocalDrafter = configuredModelHasLocalDrafter
        self.configuredModelOption = configuredModelOption
        self.configuredModelIsExternal = configuredModelIsExternal
        configuredModelCheck = backend.modelUpdates.checkRow(
            installedPath: configuredModelFolder,
            repoID: configuredModelRepoID
        )
        fasterDrafter = configuredModelCheck.flatMap {
            FasterDrafterState.resolve(
                check: $0,
                transfer: backend.modelPackTransfer,
                status: backend.modelPackUpdateStatus,
                drafterCorrupt: backend.hasCorruptOptionalDrafter(for: $0)
            )
        }
        modelPackTransferBusy = backend.modelPackUpdatingRepoID != nil
        ngramTableRunning = backend.daemonState.kind == .running
            ? backend.health?.effectiveSModeRuntime?.ngramTablePlacement
            : nil
        daemonRunning = backend.daemonState.kind == .running || backend.daemonState.kind == .warming
        cooling = CoolingTierReadout(backend: backend)
        fanNotice = backend.fanModeApplyNotice
        settingUpFanControl = backend.settingUpFanControl
        blockDrafter = daemonRunning
            ? BlockDrafterReadout(health: backend.health, settings: backend.settings)
            : nil
        lastLaunchScheduling = backend.lastLaunchScheduling
        daemonRestartStatus = backend.daemonRestartStatus
        daemonRestartEligibility = backend.daemonRestartEligibility
        snapshotIntervalBounds = backend.capabilities?.snapshotInterval
        memoryPlan = backend.memoryPlan
        settings = backend.settings
        startupModelControls = backend.health?.startup?.modelControls
    }
}

/// Projects `MTPLXBackendStore` down to the low-frequency fields `SettingsTab`
/// actually renders. High-frequency 500ms SSE metrics, thermal RPM polls, and
/// health checks produce equal snapshots and never trigger a Settings re-render
/// or scroll/layout jump.
@MainActor
private final class SettingsBackendProjection: ObservableObject {
    @Published private(set) var snapshot: SettingsBackendSnapshot

    private weak var backend: MTPLXBackendStore?
    private var backendCancellable: AnyCancellable?
    private var refreshPending = false
    private var familyModel: String
    private var configuredModelFamily: String
    private var configuredModelHasLocalDrafter: Bool
    private var configuredModelOption: MTPLXModelOption?
    private var configuredModelIsExternal: Bool
    /// The configured model's Hugging Face repo, looked up once per model:
    /// the name the engine's check rows are matched by.
    private var configuredModelRepoID: String
    /// The configured model's folder when it is one, resolved once per
    /// model the way the engine lists its packs; nil for a model named by
    /// its repo. A folder is matched to its own check row and no other.
    private var configuredModelFolder: String?

    init(backend: MTPLXBackendStore) {
        let model = backend.configuration.model
        let family = MTPLXModelOption.modelFamily(for: model)
        let option = MTPLXModelOption.option(matching: model)
        let repoID = option?.hfModelID ?? model
        let folder = Self.resolvedFolder(model)
        let hasLocalDrafter = backend.configuredModelHasLocalDrafter
        self.backend = backend
        familyModel = model
        configuredModelFamily = family
        configuredModelHasLocalDrafter = hasLocalDrafter
        let isExternal = Self.isExternal(option, folder: folder)
        configuredModelOption = option
        configuredModelIsExternal = isExternal
        configuredModelRepoID = repoID
        configuredModelFolder = folder
        snapshot = SettingsBackendSnapshot(
            backend: backend,
            configuredModelFamily: family,
            configuredModelHasLocalDrafter: hasLocalDrafter,
            configuredModelOption: option,
            configuredModelIsExternal: isExternal,
            configuredModelRepoID: repoID,
            configuredModelFolder: folder
        )
        backendCancellable = backend.objectWillChange.sink { [weak self] _ in
            self?.scheduleRefresh()
        }
    }

    func refreshNow() {
        refreshPending = false
        guard let backend else { return }
        let model = backend.configuration.model
        if model != familyModel {
            familyModel = model
            configuredModelFamily = MTPLXModelOption.modelFamily(for: model)
            configuredModelOption = MTPLXModelOption.option(matching: model)
            configuredModelRepoID = configuredModelOption?.hfModelID ?? model
            configuredModelFolder = Self.resolvedFolder(model)
            configuredModelIsExternal = Self.isExternal(configuredModelOption, folder: configuredModelFolder)
        }
        configuredModelHasLocalDrafter = backend.configuredModelHasLocalDrafter
        let next = SettingsBackendSnapshot(
            backend: backend,
            configuredModelFamily: configuredModelFamily,
            configuredModelHasLocalDrafter: configuredModelHasLocalDrafter,
            configuredModelOption: configuredModelOption,
            configuredModelIsExternal: configuredModelIsExternal,
            configuredModelRepoID: configuredModelRepoID,
            configuredModelFolder: configuredModelFolder
        )
        if next != snapshot {
            snapshot = next
        }
    }

    private static func isExternal(_ option: MTPLXModelOption?, folder: String?) -> Bool {
        option?.streamedSpeed != nil && folder.map(ModelStoreVolume.isExternal) ?? false
    }

    private static func resolvedFolder(_ model: String) -> String? {
        let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("/") || trimmed.hasPrefix("~") || trimmed.hasPrefix("file://") else {
            return nil
        }
        return ModelLibrary.canonicalURL(for: trimmed).path
    }

    private func scheduleRefresh() {
        guard !refreshPending else { return }
        refreshPending = true
        Task { @MainActor [weak self] in
            await Task.yield()
            guard let self else { return }
            refreshNow()
        }
    }
}

struct SettingsTab: View {
    @EnvironmentObject private var backend: MTPLXBackendStore

    var body: some View {
        SettingsTabBridge(backend: backend).equatable()
    }
}

private struct SettingsTabBridge: View, Equatable {
    let backend: MTPLXBackendStore

    nonisolated static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.backend === rhs.backend
    }

    var body: some View {
        SettingsTabContent(backend: backend)
    }
}

private struct SettingsTabContent: View {
    private let backend: MTPLXBackendStore
    @StateObject private var projection: SettingsBackendProjection
    @EnvironmentObject private var themeStore: ThemeStore
    @EnvironmentObject private var languageStore: LanguageStore
    @State private var languagePopoverPresented = false

    // Working copy of the persisted configuration. Saved on demand.
    // Live-mutable sampling/depth/reasoning knobs live in the
    // chrome-strip Model controls popover - they aren't duplicated here.
    // The draft is owned above this tab (`SettingsDraftStore`, injected
    // at the app root): the dashboard rebuilds the tab on every
    // selection, so a draft kept in `@State` here died - with every
    // pending edit - the moment the user looked at another tab.
    @EnvironmentObject private var drafts: SettingsDraftStore
    @State private var pendingClearAll = false
    @State private var clearingCache = false
    @State private var searchQuery = ""
    /// A section the content should scroll to (sidebar click while the
    /// search shows several sections).
    @State private var scrollTarget: SettingsSection?
    /// Optimistic Fan Mode selection while a live `/thermal/fan_mode` update is
    /// in flight, preventing a single-frame bounce back to the previous segment.
    @State private var optimisticFanMode: MTPLXFanMode?
    @State private var fanModePending = false
    /// Advanced Settings is closed until asked for. Opening it changes
    /// nothing about what runs; the Simple | Advanced switch inside does.
    @State private var advancedExpanded = false
    /// Quiet emphasis for the S-Mode unavailable notice after a click.
    @State private var sModeUnavailableHighlighted = false

    @EnvironmentObject private var router: AppRouter

    @MainActor
    init(backend: MTPLXBackendStore) {
        self.backend = backend
        _projection = StateObject(
            wrappedValue: SettingsBackendProjection(backend: backend)
        )
    }

    private var persistedConfiguration: MTPLXAppConfiguration {
        projection.snapshot.configuration
    }

    private var draftConfig: MTPLXAppConfiguration {
        get { drafts.draft }
        nonmutating set { drafts.draft = newValue }
    }

    private var isApplying: Bool {
        get { drafts.isApplying }
        nonmutating set { drafts.isApplying = newValue }
    }

    private var lastSaveError: String? {
        get { drafts.lastSaveError }
        nonmutating set { drafts.lastSaveError = newValue }
    }

    private var search: SettingsSearch { SettingsSearch(query: searchQuery) }

    /// Below this width the sidebar becomes a row of chips over the
    /// content, so the rows keep their room on a narrow window.
    private static let sidebarMinimumWidth: CGFloat = 720
    private static let sidebarWidth: CGFloat = 210
    private static let contentMaxWidth: CGFloat = 760

    var body: some View {
        GeometryReader { geo in
            let unsaved = unsavedSections
            Group {
                if geo.size.width < Self.sidebarMinimumWidth {
                    VStack(alignment: .leading, spacing: 10) {
                        SettingsSearchField(query: $searchQuery)
                            .padding(.horizontal, 16)
                            .padding(.top, 14)
                        SettingsSectionChips(
                            selection: $router.settingsSection,
                            search: search,
                            unsaved: unsaved,
                            onSelect: selectSection
                        )
                        contentPane
                    }
                } else {
                    HStack(spacing: 0) {
                        SettingsSidebar(
                            selection: $router.settingsSection,
                            query: $searchQuery,
                            search: search,
                            unsaved: unsaved,
                            onSelect: selectSection
                        )
                        .frame(width: Self.sidebarWidth)
                        .background(Brand.bgInner.opacity(0.55))
                        Rectangle()
                            .fill(Brand.separator)
                            .frame(width: Brand.hairline)
                        contentPane
                    }
                }
            }
            .frame(width: geo.size.width, height: geo.size.height, alignment: .topLeading)
        }
        .background(Brand.bgOuter)
        .environment(\.settingsSearch, search)
        .onAppear {
            // Pending edits survive a tab switch; only an unedited draft
            // follows the persisted configuration, while immediate/external
            // controls (Fan Mode, Scheduling, live reasoning/sampler) stay
            // aligned so a later Save never reverts them.
            projection.refreshNow()
            let current = backend.configuration
            drafts.adoptIfUnedited(current)
            drafts.syncNonDraftedFields(from: current)
        }
        .onChange(of: projection.snapshot.configuration) { _, newConfiguration in
            drafts.adoptIfUnedited(newConfiguration)
            drafts.syncNonDraftedFields(from: newConfiguration)
        }
        .confirmationDialog(
            tr("Clear all SessionBank entries?"),
            isPresented: $pendingClearAll
        ) {
            Button(tr("Clear All"), role: .destructive) {
                clearingCache = true
                Task {
                    defer { Task { @MainActor in clearingCache = false } }
                    try? await backend.clearCache()
                }
            }
            Button(tr("Cancel"), role: .cancel) {}
        } message: {
            Text(tr("Clears every saved prompt cache. Running requests are not affected."))
        }
    }

    private func selectSection(_ section: SettingsSection) {
        if search.isActive {
            scrollTarget = section
        } else {
            router.settingsSection = section
        }
    }

    // MARK: - Content

    private var contentPane: some View {
        let showSaveBar = settingsDirty || lastSaveError != nil
        return ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 36) {
                    if search.isActive {
                        let matching = SettingsSection.allCases.filter(search.hasMatches)
                        if matching.isEmpty {
                            noMatches
                        }
                        ForEach(matching) { section in
                            sectionPage(section)
                                .id(section)
                        }
                    } else {
                        sectionPage(router.settingsSection)
                    }
                }
                .padding(.horizontal, 28)
                .padding(.top, 24)
                // Reserve constant bottom room so showing or hiding the
                // floating save bar never changes the scroll viewport height
                // or triggers a layout reflow across the Settings page.
                .padding(.bottom, 104)
                .frame(maxWidth: Self.contentMaxWidth, alignment: .leading)
                .frame(maxWidth: .infinity, alignment: .center)
            }
            // A new section starts at its top, not where the last one
            // was scrolled to.
            .id(search.isActive ? "search" : router.settingsSection.rawValue)
            .scrollIndicators(.automatic)
            .onChange(of: scrollTarget) { _, target in
                guard let target else { return }
                withAnimation(.smooth(duration: 0.25)) {
                    proxy.scrollTo(target, anchor: .top)
                }
                scrollTarget = nil
            }
        }
        .overlay(alignment: .bottom) {
            Group {
                if showSaveBar {
                    let restartNeeded = daemonRunning && pendingEditsRequireDaemonRestart
                    SettingsSaveBar(
                        running: restartNeeded,
                        applying: isApplying,
                        error: lastSaveError,
                        onSave: { saveAndMaybeRestart(restart: restartNeeded) },
                        onRevert: {
                            lastSaveError = nil
                            revertDraft()
                        }
                    )
                    .frame(maxWidth: Self.contentMaxWidth)
                    .padding(.horizontal, 24)
                    .padding(.bottom, 14)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                }
            }
            .animation(.smooth(duration: 0.18), value: showSaveBar)
        }
    }

    private var noMatches: some View {
        VStack(alignment: .leading, spacing: 6) {
            Image(systemName: "magnifyingglass")
                .font(.system(size: 18, weight: .medium))
                .foregroundStyle(Brand.typeTertiary)
            Text(tr("No settings match “%@”.", searchQuery.trimmingCharacters(in: .whitespaces)))
                .font(.system(size: 13, weight: .medium))
                .foregroundStyle(Brand.typeSecondary)
        }
        .padding(.top, 40)
        .frame(maxWidth: .infinity, alignment: .center)
    }

    @ViewBuilder
    private func sectionPage(_ section: SettingsSection) -> some View {
        VStack(alignment: .leading, spacing: 22) {
            SettingsSectionHeader(section: section) {
                sectionHeaderAccessory(section)
            }
            switch section {
            case .general: generalSection
            case .model: modelSection
            case .performance: performanceSection
            case .memory: memorySection
            case .cache: cacheSection
            case .clients: clientsSection
            case .cooling: coolingSection
            case .advanced: advancedSection
            }
        }
    }

    @ViewBuilder
    private func sectionHeaderAccessory(_ section: SettingsSection) -> some View {
        switch section {
        case .performance:
            // Mode saves the moment it is picked but only reaches a running
            // engine on its next start: say so where the control is.
            if schedulingRestartPending && daemonRunning {
                PillBadge(text: tr("restart to apply"), systemImage: "arrow.clockwise.circle.fill", tint: .mtplxWarning, emphasized: true)
            }
        default:
            EmptyView()
        }
    }

    /// Which sections hold edits that are not saved yet, for the
    /// sidebar's dots. The save bar itself keys off `settingsDirty`, so a
    /// field missing here can never hide an unsaved edit.
    private var unsavedSections: Set<SettingsSection> {
        let draft = normalizedDraftConfigurationForSave(against: persistedConfiguration)
        let saved = normalizedConfigurationForSave(persistedConfiguration)
        guard draft != saved else { return [] }
        var sections: Set<SettingsSection> = []
        if draft.launchDaemonOnOpen != saved.launchDaemonOnOpen
            || draft.automaticDaemonRestart != saved.automaticDaemonRestart
            || draft.chatSystemPrompt != saved.chatSystemPrompt {
            sections.insert(.general)
        }
        if draft.model != saved.model
            || draft.profile != saved.profile
            || draft.generationMode != saved.generationMode
            || draft.loadMTP != saved.loadMTP
            || draft.contextWindow != saved.contextWindow
            || MTPLXComputeMode.normalized(draft.computeMode) != MTPLXComputeMode.normalized(saved.computeMode)
            || draft.ngramTableMode != saved.ngramTableMode
            || draft.memoryLimitGB != saved.memoryLimitGB
            || draft.modelControlsMode != saved.modelControlsMode
            || draft.speculationMode != saved.speculationMode
            || draft.draftDepth != saved.draftDepth
            || draft.adaptiveDepth != saved.adaptiveDepth
            || draft.attentionQuant != saved.attentionQuant
            || draft.pagedKVQuantization != saved.pagedKVQuantization
            || draft.ngramPrewarm != saved.ngramPrewarm
            || draft.primaryModelDirectory != saved.primaryModelDirectory
            || draft.additionalModelDirectories != saved.additionalModelDirectories
            || draft.hfEndpoint != saved.hfEndpoint {
            sections.insert(.model)
        }
        if draft.maxActiveRequests != saved.maxActiveRequests
            || draft.decodeBatchMax != saved.decodeBatchMax
            || draft.batchWaitMs != saved.batchWaitMs
            || draft.experimentalMTPCohorts != saved.experimentalMTPCohorts {
            sections.insert(.performance)
        }
        if draft.allowSwap != saved.allowSwap {
            sections.insert(.memory)
        }
        if draft.ramSessionCachePolicy != saved.ramSessionCachePolicy
            || draft.ramSessionBlockPrefixRestore != saved.ramSessionBlockPrefixRestore
            || draft.ramSessionCacheMaxEntries != saved.ramSessionCacheMaxEntries
            || draft.ramSessionCacheMaxSize != saved.ramSessionCacheMaxSize
            || draft.ramSessionCachePerSessionMaxSize != saved.ramSessionCachePerSessionMaxSize
            || draft.ssdSessionCache != saved.ssdSessionCache
            || draft.ssdSessionCacheDir != saved.ssdSessionCacheDir
            || draft.ssdSessionCacheMaxSize != saved.ssdSessionCacheMaxSize
            || draft.ssdSessionCacheMinPrefixTokens != saved.ssdSessionCacheMinPrefixTokens {
            sections.insert(.cache)
        }
        if draft.host != saved.host
            || draft.port != saved.port
            || draft.apiKey != saved.apiKey
            || draft.hermesWorkspacePath != saved.hermesWorkspacePath {
            sections.insert(.clients)
        }
        if draft.enableThermalPolling != saved.enableThermalPolling {
            sections.insert(.cooling)
        }
        if draft.executablePath != saved.executablePath
            || draft.streamSnapshotIntervalMs != saved.streamSnapshotIntervalMs
            || draft.streamStallDeadlineSeconds != saved.streamStallDeadlineSeconds
            || draft.keepWebDashboardRunning != saved.keepWebDashboardRunning
            || draft.webDashboardPort != saved.webDashboardPort
            || draft.webDashboardLan != saved.webDashboardLan
            || draft.embeddingModels != saved.embeddingModels
            || draft.rerankerModels != saved.rerankerModels
            || draft.retrievalIdleTimeout != saved.retrievalIdleTimeout
            || draft.retrievalMaxResident != saved.retrievalMaxResident {
            sections.insert(.advanced)
        }
        return sections
    }

    // MARK: - General

    @ViewBuilder
    private var generalSection: some View {
        SettingsGroup(group: .appearance) {
            SettingsRow(item: .appearance) {
                Picker(tr("Appearance"), selection: $themeStore.appearance) {
                    ForEach(AppAppearance.allCases) { option in
                        Text(tr(option.title)).tag(option)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .fixedSize()
            }
            SettingsRow(item: .language) {
                languageControl
            }
            SettingsToggleRow(item: .speedRecordSound, isOn: $themeStore.soundEnabled)
            SettingsToggleRow(item: .menuBarItem, isOn: $themeStore.showMenuBarItem)
        }

        SettingsGroup(group: .chat) {
            SettingsRow(item: .chatSystemPrompt, layout: .stacked) {
                ZStack(alignment: .topLeading) {
                    if draftConfig.chatSystemPrompt.isEmpty {
                        Text(tr("Optional instructions for built-in Chat…"))
                            .font(.system(size: 12))
                            .foregroundStyle(Brand.typeTertiary)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 8)
                            .allowsHitTesting(false)
                    }
                    TextEditor(text: $drafts.draft.chatSystemPrompt)
                        .font(.system(size: 12))
                        .foregroundStyle(Brand.typeBody)
                        .scrollContentBackground(.hidden)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 4)
                        .frame(minHeight: 76, maxHeight: 160)
                }
                .background {
                    RoundedRectangle(cornerRadius: Brand.Radii.s, style: .continuous)
                        .fill(Brand.wash.opacity(0.05))
                        .overlay {
                            RoundedRectangle(cornerRadius: Brand.Radii.s, style: .continuous)
                                .strokeBorder(Brand.separator, lineWidth: Brand.hairline)
                        }
                }
                .accessibilityLabel(SettingsItem.chatSystemPrompt.label)
            }
        }

        SettingsGroup(group: .startup) {
            SettingsToggleRow(item: .launchOnOpen, isOn: $drafts.draft.launchDaemonOnOpen)
            SettingsToggleRow(item: .autoRestart, isOn: $drafts.draft.automaticDaemonRestart)
            if let restartStatusText {
                SettingsInfoRow(item: .autoRestart) {
                    Text(restartStatusText)
                }
            }
        }

        SettingsGroup(group: .info) {
            SettingsLinkRow(item: .about) {
                router.presentAbout()
            }
        }
    }

    /// Same searchable picker as the onboarding step, in a popover so the
    /// row stays one line tall. Picking applies immediately: the store
    /// activates the language and the app shell re-renders.
    private var languageControl: some View {
        let language = languageStore.language
        return HStack(spacing: 10) {
            Text(language.flag)
                .font(.system(size: 18))
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 1) {
                Text(language.nativeName)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(Brand.typeHi)
                // One line when the two names match ("English", not
                // "English / English").
                if language.englishName != language.nativeName {
                    Text(language.englishName)
                        .font(.system(size: 10))
                        .foregroundStyle(Brand.typeTertiary)
                }
            }
            .accessibilityElement(children: .combine)
            .accessibilityLabel(tr("Current language: %@", language.nativeName))
            Button(tr("Change…")) {
                languagePopoverPresented = true
            }
            .buttonStyle(MTPLXGhostButton())
            .popover(isPresented: $languagePopoverPresented, arrowEdge: .bottom) {
                // The popover is its own window on macOS, so it applies the
                // appearance preference itself; without this it follows the
                // macOS setting and renders dark inside a light app.
                LanguagePickerList(onPick: { _ in languagePopoverPresented = false })
                    .frame(width: 320, height: 400)
                    .padding(12)
                    .environmentObject(languageStore)
                    .environmentObject(themeStore)
                    .appliesAppearance()
            }
        }
    }

    // MARK: - Model
    //
    // Top of the page: the choices everyone should see, each with a
    // plain-English readout of what the selected one does. The mode is the
    // same dial that heads the Model controls popover. Then where the
    // model comes from. Advanced Settings closes the page, shut until asked
    // for, and its overrides ride a launch only in Advanced mode.

    @ViewBuilder
    private var modelSection: some View {
        let supported = settingsModelSupportsSMode
        let unavailableReason = supported ? nil : tr("S-Mode isn't available for this model.")
        let computeMode = draftConfig.effectiveComputeMode(
            modelFamily: settingsModelFamily,
            hasLocalDrafter: settingsModelHasLocalDrafter,
            hasOptionalDrafter: settingsModelHasOptionalDrafter
        )
        let inklingNeedsDrafter = settingsInklingNeedsDrafterDownload
        SettingsGroup(group: .modelMode) {
            SettingsReadoutRow(item: .computeMode) {
                SModeRedDialView(
                    mode: Binding(
                        get: { computeMode },
                        set: { next in
                            guard supported || !next.isSMode else { return }
                            if !drafts.saveComputeModeIfStopped(next, backend: backend) {
                                drafts.draft.computeMode = next.rawValue
                            }
                        }
                    ),
                    identifier: ModelControlIdentifier.computeMode,
                    motionEnabled: settingsMotionEnabled,
                    sModeUnavailableReason: unavailableReason,
                    onUnavailableTap: { sModeUnavailableHighlighted = true }
                )
            } readout: {
                StableReadoutStack(choices: MTPLXComputeMode.allCases, selection: computeMode) { choice in
                    ModelControlReadout(
                        tag: ModelControlWording.computeModeTag(choice),
                        text: unavailableReason ?? choice.explanation,
                        detail: unavailableReason != nil
                            ? MTPLXComputeMode.lossless.explanation
                            : (inklingNeedsDrafter
                                ? tr("Download the faster drafter below to use S-Mode on this model.")
                                : nil),
                        flag: supported ? choice.cliFlagDisplay : nil,
                        reservedTags: ModelControlWording.computeModeTags,
                        identifier: ModelControlIdentifier.computeModeExplanation
                    )
                }
                .padding(.horizontal, sModeUnavailableHighlighted && !supported ? 8 : 0)
                .padding(.vertical, sModeUnavailableHighlighted && !supported ? 5 : 0)
                .background {
                    if sModeUnavailableHighlighted && !supported {
                        RoundedRectangle(cornerRadius: Brand.Radii.s, style: .continuous)
                            .fill(Brand.wash.opacity(0.05))
                            .overlay {
                                RoundedRectangle(cornerRadius: Brand.Radii.s, style: .continuous)
                                    .strokeBorder(Brand.separatorStrong, lineWidth: Brand.hairline)
                            }
                    }
                }
            }
            fasterDrafterRow
            if MTPLXNgramTableMode.isOffered(forFamily: settingsModelFamily) {
                ngramTableRow
            }
            memoryLimitRow
        }
        .onChange(of: draftConfig.model) { _, _ in
            sModeUnavailableHighlighted = false
        }
        // Opening the Model page is the moment to learn what the configured
        // pack offers or needs; the store keeps this to one check per 6 h.
        .task { await backend.refreshModelUpdates() }

        SettingsGroup(group: .modelIdentity) {
            SettingsRow(item: .model, layout: .stacked) {
                TextField("", text: $drafts.draft.model)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(.callout, design: .monospaced))
            }
            SettingsRow(item: .contextWindow) {
                HStack(spacing: 8) {
                    // Empty (nil) shows "Auto": the engine serves the
                    // largest window this Mac fits. A zero here read as a
                    // zero-token window.
                    TextField(
                        "",
                        value: contextWindowBinding,
                        format: .number,
                        prompt: Text(tr("Auto"))
                    )
                    .textFieldStyle(.roundedBorder)
                    .multilineTextAlignment(.trailing)
                    .frame(width: 110)
                    Text(tr("tokens"))
                        .font(.caption)
                        .foregroundStyle(Brand.typeTertiary)
                    Text(tr("max %@", Self.formatTokens(settingsModelMaxContext)))
                        .font(.caption)
                        .foregroundStyle(Brand.typeTertiary)
                }
                .fixedSize()
            }
        }

        // Model folders. APPFX hands over a self-contained view for this
        // group; until then it holds the folder list the page always had.
        SettingsGroup(group: .modelFolders) {
            SettingsRow(item: .modelFolders, layout: .stacked) {
                modelFoldersContent
            }
        }

        SettingsGroup(group: .downloads) {
            SettingsRow(item: .downloadMirror) {
                // Verbatim prompt: a URL in a localized title renders as a
                // blue link and reads as a value that is already set.
                TextField(
                    "",
                    text: Binding(
                        get: { draftConfig.hfEndpoint ?? "" },
                        set: { draftConfig.hfEndpoint = $0.isEmpty ? nil : $0 }
                    ),
                    prompt: Text(verbatim: "https://hf-mirror.com")
                )
                .textFieldStyle(.roundedBorder)
                .frame(width: 240)
            }
        }

        advancedModelGroup
    }

    private var settingsMotionEnabled: Bool {
        !persistedConfiguration.performanceLock && !themeStore.reduceMotionPreference
    }

    /// The configured model's optional faster drafter, directly under the
    /// mode it serves. Absent for a model that has none, and while the
    /// model field holds a model that is not saved yet: the drafter belongs
    /// to the pack on disk, not to a name being typed.
    @ViewBuilder
    private var fasterDrafterRow: some View {
        if draftConfig.model == persistedConfiguration.model,
           let state = projection.snapshot.fasterDrafter,
           let check = projection.snapshot.configuredModelCheck {
            SettingsRow(
                item: .fasterDrafter,
                caption: FasterDrafterSettingsWording.caption(
                    state,
                    servesDefaultMode: check.optionalDrafter?.defaultInLossless ?? false,
                    nanoSelection: settingsModelFamily == "nemochonk" ? draftConfig.effectiveSpeculationMode : nil
                ),
                layout: Self.fasterDrafterLayout(state)
            ) {
                FasterDrafterSettingsControl(
                    state: state,
                    canStart: !projection.snapshot.modelPackTransferBusy,
                    install: { backend.installFasterDrafter(for: check) },
                    stop: { backend.cancelModelPackTransfer() }
                )
            }
        }
    }

    /// The Terminal command is too long for the trailing edge.
    private static func fasterDrafterLayout(_ state: FasterDrafterState) -> SettingsRowLayout {
        if case .readOnly = state { return .stacked }
        return .trailing
    }

    /// The n-gram table's memory line, from the pack's size.
    private var ngramTableHint: NgramTableMemoryHint? {
        NgramTableMemoryHint(
            packBytes: settingsModelOption?.sizeBytes ?? 0,
            macBytes: HardwareInspector.memoryBytes,
            tableGigabytes: NgramTableMemoryHint.tableGigabytes(forFamily: settingsModelFamily)
        )
    }

    /// What one n-gram placement means for the configured pack on this Mac.
    private func ngramTableReadout(_ mode: MTPLXNgramTableMode) -> ModelControlReadout {
        let detail = ModelControlWording.ngramTableDetail(
            mode,
            hint: ngramTableHint,
            running: draftConfig.model == persistedConfiguration.model
                ? projection.snapshot.ngramTableRunning
                : nil,
            partlyOnSSD: settingsModelOption.flatMap {
                ModelMemoryNote(model: $0, ramGiB: HardwareInspector.memoryGiB, limitGB: draftConfig.memoryLimitGB)
            }?.runs == true
        )
        let isQwen4MoE = settingsModelFamily == Qwen4Family.moe
        return ModelControlReadout(
            tag: mode.title,
            text: (mode == .ssd && isQwen4MoE)
                ? tr("Streams the 12.8 GB n-gram table from SSD to save memory with near-RAM speed.")
                : ModelControlWording.ngramTableText(mode),
            detail: detail?.text ?? (
                (mode == .auto && isQwen4MoE)
                    ? tr("Saves about 12.8 GB of RAM when streamed from SSD.")
                    : nil
            ),
            detailIsCaution: detail?.caution ?? false,
            flag: mode.cliArguments.isEmpty ? nil : mode.cliArguments.joined(separator: " "),
            reservedTags: MTPLXNgramTableMode.allCases.map(\.title),
            identifier: ModelControlIdentifier.ngramTableExplanation
        )
    }

    @ViewBuilder
    private var ngramTableRow: some View {
        let mode = MTPLXNgramTableMode.normalized(draftConfig.ngramTableMode)
        SettingsReadoutRow(item: .ngramTable) {
            ChromeSegmentedControl(
                segments: MTPLXNgramTableMode.allCases.map {
                    .init(id: $0.rawValue, value: $0, title: $0.title)
                },
                selection: Binding(
                    get: { MTPLXNgramTableMode.normalized(draftConfig.ngramTableMode) },
                    set: { drafts.draft.ngramTableMode = $0.rawValue }
                ),
                identifier: ModelControlIdentifier.ngramTable,
                label: SettingsItem.ngramTable.label
            )
        } readout: {
            StableReadoutStack(
                choices: MTPLXNgramTableMode.allCases,
                selection: mode,
                readout: ngramTableReadout
            )
        }
        .animation(settingsMotionEnabled ? .easeOut(duration: 0.18) : nil, value: mode)
    }

    /// The catalog's entry for the model in the field, nil for a model it
    /// does not know. The projection holds the saved model's.
    private var settingsModelOption: MTPLXModelOption? {
        draftConfig.model == persistedConfiguration.model
            ? projection.snapshot.configuredModelOption
            : MTPLXModelOption.option(matching: draftConfig.model)
    }

    /// The most memory the model may use (issues #431, #427). For a model
    /// that can run partly from the SSD the help ends with what the chosen
    /// amount means. A Mac with nothing to choose shows no row.
    @ViewBuilder
    private var memoryLimitRow: some View {
        let model = settingsModelOption
        let macGiB = HardwareInspector.memoryGiB
        let limit = draftConfig.memoryLimitGB
        let choices = ModelFeasibility.memoryLimitChoices(for: model, ramGiB: macGiB, current: limit)
        if !choices.isEmpty {
            SettingsRow(item: .memoryLimit, caption: ModelControlWording.memoryLimitCaption(
                model,
                macGiB: macGiB,
                limit: limit,
                isExternal: draftConfig.model == persistedConfiguration.model && projection.snapshot.configuredModelIsExternal
            )) {
                Picker(SettingsItem.memoryLimit.label, selection: $drafts.draft.memoryLimitGB) {
                    Text(tr("Auto")).tag(Int?.none)
                    ForEach(choices, id: \.self) { gigabytes in
                        Text(tr("%.0f GB", Double(gigabytes))).tag(Int?.some(gigabytes))
                    }
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .frame(width: 110, alignment: .trailing)
                .accessibilityIdentifier(ModelControlIdentifier.memoryLimit)
            }
        }
    }

    // MARK: - Model > Advanced Settings

    @ViewBuilder
    private var advancedModelGroup: some View {
        if search.matches(SettingsGroupID.advancedModel) {
            let mode = MTPLXModelControlsMode.normalized(draftConfig.modelControlsMode)
            // A search that matches a row behind the header shows it.
            let open = advancedExpanded || search.isActive
            VStack(alignment: .leading, spacing: 8) {
                AdvancedSettingsHeader(
                    expanded: $advancedExpanded,
                    mode: mode,
                    overrideCount: draftConfig.advancedOverrideCount,
                    motionEnabled: settingsMotionEnabled
                )
                if open {
                    advancedModelRows(mode: mode)
                        .transition(.opacity)
                }
            }
            .onAppear {
                // Overrides that are in force are never behind a closed header.
                if mode == .advanced { advancedExpanded = true }
            }
        }
    }

    @ViewBuilder
    private func advancedModelRows(mode: MTPLXModelControlsMode) -> some View {
        let family = settingsModelFamily
        let overrides = draftConfig.advancedOverrideCount
        SettingsGroup(group: .advancedModel, showsHeader: false) {
            SettingsRow(item: .advancedControls) {
                HStack(spacing: 10) {
                    if overrides > 0 {
                        Button(tr("Reset")) {
                            drafts.draft.resetAdvancedOverrides()
                        }
                        .buttonStyle(.borderless)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(Brand.typeSecondary)
                        .help(tr("Put every setting below back on the engine's choice."))
                        .accessibilityIdentifier(ModelControlIdentifier.advancedReset)
                    }
                    ChromeSegmentedControl(
                        segments: [
                            .init(id: "simple", value: MTPLXModelControlsMode.simple, title: tr("Simple")),
                            .init(id: "advanced", value: MTPLXModelControlsMode.advanced, title: tr("Advanced")),
                        ],
                        selection: Binding(
                            get: { MTPLXModelControlsMode.normalized(draftConfig.modelControlsMode) },
                            set: { drafts.draft.setModelControlsMode($0) }
                        ),
                        identifier: ModelControlIdentifier.advancedMode,
                        label: SettingsItem.advancedControls.label,
                        size: .compact
                    )
                }
            }
            Group {
                advancedSpeculationRow(family: family)
                if let blockDrafter = projection.snapshot.blockDrafter {
                    // The running engine drafts whole blocks: MTP depth and
                    // its adaptive policy are not in play, so the two rows
                    // give way to what is.
                    SettingsRow(
                        item: .draftDepth,
                        caption: tr("The block drafter is drafting, so MTP depth is not in use.")
                    ) {
                        ChromeTag(text: blockDrafter.label, uppercased: false)
                    }
                } else {
                    advancedDraftDepthRow(family: family)
                    advancedAdaptiveDepthRow(family: family)
                }
                advancedAttentionQuantRow(family: family)
                advancedKVQuantRow
                advancedNgramPrewarmRow(family: family)
                advancedProfileRow
            }
            // In Simple the stored choices stay visible but do not apply.
            .disabled(mode == .simple)
            .opacity(mode == .simple ? 0.5 : 1)
        }
    }

    private static var notForThisModel: String { tr("Not available for this model.") }

    @ViewBuilder
    private func advancedSpeculationRow(family: String) -> some View {
        let offered = MTPLXDraftDepth.range(forFamily: family) != nil
        let blockDrafterOffered = settingsModelSupportsBlockDrafter
        let choices = MTPLXSpeculationMode.allCases.filter { blockDrafterOffered || $0 != .blockDrafter }
        let selection: MTPLXSpeculationMode = (!blockDrafterOffered && draftConfig.speculationSelection == .blockDrafter)
            ? .auto
            : draftConfig.speculationSelection
        SettingsRow(
            item: .speculation,
            caption: offered ? selection.help : Self.notForThisModel,
            layout: .stacked
        ) {
            ChromeSegmentedControl(
                segments: choices.map {
                    .init(id: $0.rawValue, value: $0, title: $0.title)
                },
                selection: Binding(
                    get: { selection },
                    set: { next in
                        guard blockDrafterOffered || next != .blockDrafter else { return }
                        drafts.draft.selectSpeculation(next)
                    }
                ),
                identifier: ModelControlIdentifier.speculation,
                label: SettingsItem.speculation.label,
                size: .compact
            )
            .disabled(!offered)
        }
    }

    @ViewBuilder
    private func advancedDraftDepthRow(family: String) -> some View {
        let range = MTPLXDraftDepth.range(forFamily: family)
        let binding = Binding<Int?>(
            get: { MTPLXDraftDepth.validated(draftConfig.draftDepth, family: family) },
            set: { drafts.draft.draftDepth = $0 }
        )
        SettingsRow(item: .draftDepth, caption: range == nil ? Self.notForThisModel : nil) {
            if let range, range.count <= 4 {
                ChromeSegmentedControl(
                    segments: [.init(id: "auto", value: Int?.none, title: tr("Auto"))]
                        + range.map { .init(id: String($0), value: Int?.some($0), title: String($0)) },
                    selection: binding,
                    identifier: ModelControlIdentifier.draftDepth,
                    label: SettingsItem.draftDepth.label,
                    size: .compact
                )
            } else {
                // Gemma's draft block runs 2 to 8: too many for keys.
                Picker(SettingsItem.draftDepth.label, selection: binding) {
                    Text(tr("Auto")).tag(Int?.none)
                    ForEach(Array(range ?? 1...1), id: \.self) { value in
                        Text(verbatim: String(value)).tag(Int?.some(value))
                    }
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .frame(width: 110)
                .disabled(range == nil)
                .accessibilityIdentifier(ModelControlIdentifier.draftDepth)
            }
        }
    }

    @ViewBuilder
    private func advancedAdaptiveDepthRow(family: String) -> some View {
        // A depth-style drafter (1 to 3) whose launch keeps a depth policy.
        let offered = MTPLXDraftDepth.range(forFamily: family) == 1...3 && family != "step"
        SettingsRow(item: .adaptiveDepth, caption: offered ? nil : Self.notForThisModel) {
            ChromeSegmentedControl(
                segments: [
                    .init(id: "auto", value: Bool?.none, title: tr("Auto")),
                    .init(id: "on", value: Bool?.some(true), title: tr("On")),
                    .init(id: "off", value: Bool?.some(false), title: tr("Off")),
                ],
                selection: $drafts.draft.adaptiveDepth,
                identifier: ModelControlIdentifier.adaptiveDepth,
                label: SettingsItem.adaptiveDepth.label,
                size: .compact
            )
            .disabled(!offered)
        }
    }

    @ViewBuilder
    private func advancedAttentionQuantRow(family: String) -> some View {
        let offered = MTPLXAttentionQuant.isOffered(forFamily: family)
        let selection = MTPLXAttentionQuant.normalized(draftConfig.attentionQuant)
        SettingsRow(
            item: .attentionQuant,
            caption: offered ? selection.help : tr("Only Qwen 4 models have this choice."),
            layout: .stacked
        ) {
            ChromeSegmentedControl(
                segments: MTPLXAttentionQuant.allCases.map {
                    .init(id: $0.rawValue, value: $0, title: $0.title)
                },
                selection: Binding(
                    get: { MTPLXAttentionQuant.normalized(draftConfig.attentionQuant) },
                    set: { drafts.draft.attentionQuant = $0.rawValue }
                ),
                identifier: ModelControlIdentifier.attentionQuant,
                label: SettingsItem.attentionQuant.label,
                size: .compact
            )
            .disabled(!offered)
        }
    }

    @ViewBuilder
    private var advancedKVQuantRow: some View {
        let policy = settingsKVQuantPolicy
        let supported = settingsKVQuantSupported(policy)
        SettingsRow(item: .kvQuantization, caption: kvQuantCaption) {
            ChromeSegmentedControl(
                segments: settingsKVQuantModes(policy).map {
                    .init(id: $0, value: $0, title: Self.kvQuantDisplayLabel($0))
                },
                selection: kvQuantSelectionBinding(policy),
                identifier: ModelControlIdentifier.kvQuant,
                label: SettingsItem.kvQuantization.label,
                size: .compact
            )
            .disabled(!supported)
        }
    }

    @ViewBuilder
    private func advancedNgramPrewarmRow(family: String) -> some View {
        let offered = MTPLXNgramPrewarm.isOffered(forFamily: family)
        SettingsRow(
            item: .ngramPrewarm,
            caption: offered ? nil : tr("Only models with an n-gram table have this choice.")
        ) {
            ChromeSegmentedControl(
                segments: MTPLXNgramPrewarm.allCases.map {
                    .init(id: $0.rawValue, value: $0, title: $0.title)
                },
                selection: Binding(
                    get: { MTPLXNgramPrewarm.normalized(draftConfig.ngramPrewarm) },
                    set: { drafts.draft.ngramPrewarm = $0.rawValue }
                ),
                identifier: ModelControlIdentifier.ngramPrewarm,
                label: SettingsItem.ngramPrewarm.label,
                size: .compact
            )
            .disabled(!offered)
        }
    }

    @ViewBuilder
    private var advancedProfileRow: some View {
        SettingsRow(item: .profile, layout: .stacked) {
            // Only persistable profiles may appear here; a stray value
            // persists into config and kills serve at argparse ("auto" is
            // resolved to a concrete engine profile before launch).
            ChromeSegmentedControl(
                segments: [
                    .init(id: "auto", value: "auto", title: tr("Auto")),
                    .init(id: "turbo", value: "turbo", title: tr("Turbo")),
                    .init(id: "sustained", value: "sustained", title: tr("Sustained")),
                    .init(id: "performance-cold", value: "performance-cold", title: tr("Burst")),
                ],
                selection: $drafts.draft.profile,
                identifier: ModelControlIdentifier.engineProfile,
                label: SettingsItem.profile.label,
                size: .compact
            )
        }
    }

    private var modelFoldersContent: some View {
        VStack(alignment: .leading, spacing: 10) {
            modelDirectoryRow(
                title: tr("Primary"),
                path: draftConfig.primaryModelDirectory
            ) {
                Button(tr("Choose")) { choosePrimaryModelDirectory() }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }

            if !draftConfig.additionalModelDirectories.isEmpty {
                Divider().overlay(Brand.separator)
            }

            ForEach(
                Array(draftConfig.additionalModelDirectories.enumerated()),
                id: \.offset
            ) { index, path in
                modelDirectoryRow(title: tr("Additional %lld", index + 1), path: path) {
                    HStack(spacing: 4) {
                        Button {
                            moveAdditionalModelDirectory(from: index, by: -1)
                        } label: {
                            Image(systemName: "chevron.up")
                        }
                        .disabled(index == 0)

                        Button {
                            moveAdditionalModelDirectory(from: index, by: 1)
                        } label: {
                            Image(systemName: "chevron.down")
                        }
                        .disabled(index == draftConfig.additionalModelDirectories.count - 1)

                        Button {
                            draftConfig.additionalModelDirectories.remove(at: index)
                        } label: {
                            Image(systemName: "minus.circle")
                        }
                    }
                    .buttonStyle(.borderless)
                }
            }

            Button {
                addModelDirectories()
            } label: {
                Label(tr("Add folder"), systemImage: "plus")
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
        }
    }

    // MARK: - Performance (concurrency + batching)
    //
    // Maps to: schedulerMode (serial|ar_batch|continuous), batchingPreset
    // (latency|throughput|agent), maxActiveRequests, decodeBatchMax,
    // batchWaitMs, experimentalMTPCohorts. These are restart-required so the
    // same Save+Restart button is used. Prefill chunk size lives under Quick
    // settings because the daemon can apply it to the next request.

    @ViewBuilder
    private var performanceSection: some View {
        SettingsGroup(group: .requests) {
            SettingsRow(item: .schedulingMode) {
                Picker(tr("Mode"), selection: schedulerPresetBinding) {
                    Text(tr("Auto")).tag("target-default")
                    Text(tr("Fastest response")).tag("latency")
                    Text(tr("Handle multiple at once")).tag("throughput")
                    Text(tr("Long agent tasks")).tag("agent")
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .fixedSize()
            }
            // The picker says what the next launch will use; this says
            // what the daemon in front of you actually launched with.
            // Issue #398 could not tell those two apart at all.
            if daemonRunning, let launched = projection.snapshot.lastLaunchScheduling {
                SettingsInfoRow(item: .schedulingMode) {
                    Text(tr(
                        "Running now: %@ (%@ / %@).",
                        schedulingPresetLabel(launched.selectedPreset),
                        launched.schedulerMode,
                        launched.batchingPreset
                    ))
                    .textSelection(.enabled)
                }
            }
            SettingsRow(item: .concurrencyCap) {
                optionalIntStepper(
                    value: $drafts.draft.maxActiveRequests,
                    defaultValue: defaultMaxActiveRequests,
                    range: 1...16
                )
            }
        }

        SettingsGroup(group: .batching) {
            SettingsRow(item: .decodeBatchMax) {
                optionalIntStepper(
                    value: $drafts.draft.decodeBatchMax,
                    defaultValue: defaultDecodeBatchMax,
                    range: 1...16
                )
            }
            SettingsRow(item: .admissionWindow) {
                optionalDoubleStepper(
                    value: $drafts.draft.batchWaitMs,
                    defaultValue: defaultBatchWaitMs,
                    range: 0...500,
                    step: 10,
                    suffix: " ms",
                    width: 64
                )
            }
            if SettingsItem.mtpCohorts.isOffered {
                SettingsToggleRow(item: .mtpCohorts, isOn: $drafts.draft.experimentalMTPCohorts)
            }
        }
    }

    // MARK: - Memory (swap)
    //
    // Issue #427: a 32 GB Mac that used to run 60-70k contexts under 2.9.x
    // was clamped to 40960 by the fit calculation, and asked for an "I know
    // what I'm doing" escape hatch. The limit itself (#431) is a choice for
    // each model and stands on the Model page.

    @ViewBuilder
    private var memorySection: some View {
        SettingsGroup(group: .memoryLimits) {
            SettingsToggleRow(item: .allowSwap, isOn: $drafts.draft.allowSwap)
            SettingsInfoRow(item: .allowSwap) {
                Label(memoryPlanCaption, systemImage: "memorychip")
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    // MARK: - Cache (RAM SessionBank, SSD bank, reset)

    @ViewBuilder
    private var cacheSection: some View {
        SettingsGroup(group: .ramCache) {
            SettingsRow(item: .ramPolicy) {
                Picker(tr("Allocation policy"), selection: $drafts.draft.ramSessionCachePolicy) {
                    Text(tr("Target default")).tag("target-default")
                    Text(tr("Bounded")).tag("bounded")
                    Text(tr("Minimal")).tag("minimal")
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .fixedSize()
            }

            if draftConfig.ramSessionCachePolicy == "minimal" {
                SettingsInfoRow(item: .ramPolicy) {
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 6) {
                            Text(tr("Effective cap"))
                            Text(tr("1 entry / 1 GB"))
                                .monospacedDigit()
                        }
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(Brand.typeBody)
                        Text(tr("Keeps one tiny RAM entry and disables block-prefix restore."))
                    }
                }
            } else if draftConfig.ramSessionCachePolicy != "target-default" {
                SettingsToggleRow(
                    item: .ramBlockPrefix,
                    isOn: $drafts.draft.ramSessionBlockPrefixRestore
                )
                SettingsRow(item: .ramMaxEntries) {
                    Stepper(
                        value: $drafts.draft.ramSessionCacheMaxEntries,
                        in: 1...64
                    ) {
                        Text("\(draftConfig.ramSessionCacheMaxEntries)")
                            .font(.system(.body, design: .rounded).weight(.semibold))
                            .monospacedDigit()
                            .frame(width: 32, alignment: .trailing)
                    }
                    .fixedSize()
                }
                SettingsRow(item: .ramTotalCap) {
                    cacheSizePicker(
                        selection: $drafts.draft.ramSessionCacheMaxSize,
                        values: ["auto", "1G", "2G", "4G", "8G", "16G", "24G", "32G", "48G"]
                    )
                }
                SettingsRow(item: .ramPerSessionCap) {
                    cacheSizePicker(
                        selection: $drafts.draft.ramSessionCachePerSessionMaxSize,
                        values: ["auto", "1G", "2G", "4G", "8G", "16G", "24G", "32G"]
                    )
                }
            }

            SettingsRAMCacheUsageRow(backend: backend)
        }

        SettingsGroup(group: .ssdCache) {
            SettingsRow(item: .ssdPolicy, caption: ssdPolicyCaption) {
                Picker(tr("Policy"), selection: $drafts.draft.ssdSessionCache) {
                    Text(tr("Target default")).tag("target-default")
                    Text(tr("Off")).tag("off")
                    Text(tr("Read + write")).tag("on")
                    Text(tr("Write-only")).tag("write-only")
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .fixedSize()
            }

            if effectiveSSDSessionCache != "off" {
                SettingsRow(item: .ssdFolder, layout: .stacked) {
                    HStack(spacing: 6) {
                        TextField("",
                                  text: Binding(
                                    get: { draftConfig.ssdSessionCacheDir ?? "" },
                                    set: { draftConfig.ssdSessionCacheDir = $0.isEmpty ? nil : $0 }
                                  ))
                            .textFieldStyle(.roundedBorder)
                            .font(.system(.caption, design: .monospaced))
                        if let dir = draftConfig.ssdSessionCacheDir, !dir.isEmpty {
                            Button {
                                NSWorkspace.shared.open(URL(fileURLWithPath: dir))
                            } label: { Image(systemName: "folder") }
                                .buttonStyle(.borderless)
                                .help(tr("Open folder in Finder"))
                                .accessibilityLabel(tr("Reveal in Finder"))
                        }
                    }
                }
                SettingsRow(item: .ssdMaxSize) {
                    Picker(tr("Max size"), selection: $drafts.draft.ssdSessionCacheMaxSize) {
                        Text(tr("Auto")).tag("auto")
                        Text(tr("10 GB")).tag("10GB")
                        Text(tr("50 GB")).tag("50GB")
                        Text(tr("100 GB")).tag("100GB")
                        Text(tr("250 GB")).tag("250GB")
                        Text(tr("500 GB")).tag("500GB")
                        Text(tr("1 TB")).tag("1TB")
                    }
                    .pickerStyle(.menu)
                    .labelsHidden()
                    .fixedSize()
                }
                SettingsRow(item: .ssdMinPrompt) {
                    Stepper(
                        value: $drafts.draft.ssdSessionCacheMinPrefixTokens,
                        in: 128...8192,
                        step: 128
                    ) {
                        Text(tr("%lld tok", draftConfig.ssdSessionCacheMinPrefixTokens))
                            .font(.system(.body, design: .rounded).weight(.semibold))
                            .monospacedDigit()
                            .frame(width: 96, alignment: .trailing)
                    }
                    .fixedSize()
                }
                SettingsSSDCacheUsageRow(backend: backend)
            }
        }

        SettingsGroup(
            group: .cacheReset,
            footer: tr("To stop or restart the model, use the play button in the top bar.")
        ) {
            SettingsRow(item: .clearCache) {
                Button(role: .destructive) {
                    pendingClearAll = true
                } label: {
                    HStack(spacing: 6) {
                        if clearingCache {
                            ProgressView().controlSize(.mini)
                        } else {
                            Image(systemName: "trash")
                        }
                        Text(tr("Clear All"))
                    }
                }
                .buttonStyle(.bordered)
                .tint(Brand.danger)
                .disabled(clearingCache)
            }
        }
    }

    // MARK: - Clients

    @ViewBuilder
    private var clientsSection: some View {
        SettingsGroup(group: .connection) {
            SettingsRow(item: .hostPort) {
                HStack(spacing: 6) {
                    TextField("127.0.0.1", text: $drafts.draft.host)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 150)
                    Text(verbatim: ":")
                        .foregroundStyle(Brand.typeTertiary)
                    TextField(
                        "8000",
                        value: $drafts.draft.port,
                        format: .number.grouping(.never)
                    )
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 72)
                }
            }
            if !MTPLXServerURLs.isLoopbackBind(draftConfig.host) {
                SettingsInfoRow(item: .hostPort) {
                    Label(
                        MTPLXServerURLs.isWildcardBind(draftConfig.host)
                            ? tr("Serves on every interface (LAN). An API key is required.")
                            : tr("Non-localhost host: an API key is required."),
                        systemImage: "exclamationmark.triangle"
                    )
                    .foregroundStyle(
                        (draftConfig.apiKey ?? "").isEmpty
                            ? Brand.warning
                            : Brand.typeTertiary
                    )
                }
            }
            SettingsRow(item: .apiKey) {
                SecureField(
                    "none",
                    text: Binding(
                        get: { draftConfig.apiKey ?? "" },
                        set: { draftConfig.apiKey = $0.isEmpty ? nil : $0 }
                    )
                )
                .textFieldStyle(.roundedBorder)
                .frame(width: 240)
            }
        }

        SettingsGroup(
            group: .openIn,
            footer: tr("Shared with mtplx start: `mtplx clients` lists them, `mtplx config set pi_opens_in Ghostty` changes one.")
        ) {
            ClientOpeningRows()
        }

        SettingsHermesGroup(
            backend: backend,
            hermesWorkspacePath: $drafts.draft.hermesWorkspacePath,
            onChooseWorkspace: chooseHermesWorkspace
        )
    }

    // MARK: - Cooling

    // One control, three tiers, lowest first: Default | Smart | Max.

    @ViewBuilder
    private var coolingSection: some View {
        SettingsGroup(group: .fans) {
            SettingsRow(item: .fanMode) {
                FanModeToggle(
                    activeMode: activeFanMode,
                    pending: fanModePending,
                    onSelect: commitFanMode
                )
            }
            SettingsInfoRow(item: .fanMode) {
                Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 12, verticalSpacing: 4) {
                    ForEach(FanModeToggle.offeredTiers, id: \.self) { mode in
                        let selected = mode == activeFanMode
                        GridRow {
                            // Reserve semibold width so picking a tier never
                            // shifts column 2 descriptions horizontally.
                            Text(mode.title)
                                .font(.system(size: 11, weight: .semibold))
                                .hidden()
                                .overlay(alignment: .leading) {
                                    Text(mode.title)
                                        .font(.system(size: 11, weight: selected ? .semibold : .medium))
                                        .foregroundStyle(selected ? Brand.typeHi : Brand.typeTertiary)
                                }
                            Text(mode.help)
                                .foregroundStyle(selected ? Brand.typeBody : Brand.typeTertiary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
            }
            if let note = FanModeToggle.fanlessNote {
                SettingsInfoRow(item: .fanMode) {
                    Text(note)
                        .foregroundStyle(Brand.typeTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            // Max saved, fans not held: say so, with the way to get them back.
            if let notice = projection.snapshot.fanNotice {
                SettingsInfoRow(item: .fanMode) {
                    VStack(alignment: .leading, spacing: 6) {
                        Text(notice)
                            .foregroundStyle(Brand.warning)
                            .fixedSize(horizontal: false, vertical: true)
                        FanControlSetupButton(running: projection.snapshot.settingUpFanControl) {
                            Task { await backend.setUpFanControl() }
                        }
                    }
                }
            }
            SettingsToggleRow(item: .thermalPolling, isOn: $drafts.draft.enableThermalPolling)
            SettingsCoolingFanStatusRow(
                backend: backend,
                thermalPollingEnabled: persistedConfiguration.enableThermalPolling
            )
        }
    }

    // MARK: - Advanced

    @ViewBuilder
    private var advancedSection: some View {
        SettingsGroup(group: .engine) {
            SettingsRow(item: .executablePath, layout: .stacked) {
                TextField(
                    tr("Auto"),
                    text: Binding(
                        get: { draftConfig.executablePath ?? "" },
                        set: { draftConfig.executablePath = $0.isEmpty ? nil : $0 }
                    )
                )
                .textFieldStyle(.roundedBorder)
                .font(.system(.callout, design: .monospaced))
            }
            streamCadenceRow
            SettingsRow(item: .stallWatchdog) {
                TextField(
                    "300",
                    value: Binding(
                        get: { draftConfig.streamStallDeadlineSeconds },
                        set: { draftConfig.streamStallDeadlineSeconds = max(0, $0) }
                    ),
                    format: .number.precision(.fractionLength(0))
                )
                .textFieldStyle(.roundedBorder)
                .multilineTextAlignment(.trailing)
                .frame(width: 80)
            }
        }

        retrievalGroup

        webDashboardGroup

        SettingsGroup(group: .diagnostics) {
            SettingsLinkRow(item: .logs, trailingHint: "⇧⌘L") {
                router.presentLogs()
            }
            SettingsRow(item: .settingsFile, caption: settingsFilePathHint) {
                Button(tr("Reveal in Finder")) {
                    NSWorkspace.shared.activateFileViewerSelecting([backend.settingsURL])
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }
        }
    }

    @ViewBuilder
    private var webDashboardGroup: some View {
        SettingsGroup(group: .webDashboard) {
            SettingsToggleRow(item: .webDashboard, isOn: $drafts.draft.keepWebDashboardRunning)
            if drafts.draft.keepWebDashboardRunning {
                SettingsRow(item: .webDashboardPort) {
                    TextField(
                        "8001",
                        value: $drafts.draft.webDashboardPort,
                        format: .number.grouping(.never)
                    )
                    .textFieldStyle(.roundedBorder)
                    .multilineTextAlignment(.trailing)
                    .frame(width: 80)
                }
                SettingsToggleRow(item: .webDashboardLan, isOn: $drafts.draft.webDashboardLan)
                SettingsInfoRow(item: .webDashboard) {
                    Text(webDashboardURLHint)
                        .textSelection(.enabled)
                        .font(.system(.callout, design: .monospaced))
                }
                if drafts.draft.webDashboardLan && (draftConfig.apiKey ?? "").isEmpty {
                    SettingsInfoRow(item: .webDashboardLan) {
                        Label(
                            tr("The panel is open to the local network without an API key. Anyone on the network can reach it."),
                            systemImage: "exclamationmark.triangle"
                        )
                        .foregroundStyle(Brand.warning)
                        .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
        }
    }

    /// The address the web panel answers on, for the settings info row.
    private var webDashboardURLHint: String {
        let port = MTPLXAppConfiguration.normalizedWebDashboardPort(draftConfig.webDashboardPort)
        if draftConfig.webDashboardLan, let lan = MTPLXLocalAddress.primaryIPv4() {
            return "http://\(lan):\(port)/"
        }
        return "http://127.0.0.1:\(port)/"
    }

    @ViewBuilder
    private var streamCadenceRow: some View {
        let bounds = projection.snapshot.snapshotIntervalBounds
        let minMs = bounds?.minMs ?? 100
        let maxMs = bounds?.maxMs ?? 5000
        let perfLockMs = bounds?.performanceLockMs ?? 1000
        SettingsRow(
            item: .streamCadence,
            caption: tr("Performance Lock overrides this to %lld ms.", perfLockMs)
        ) {
            Stepper(
                value: $drafts.draft.streamSnapshotIntervalMs,
                in: minMs...maxMs,
                step: 50
            ) {
                Text(tr("%lld ms", draftConfig.streamSnapshotIntervalMs))
                    .font(.system(.body, design: .rounded).weight(.medium))
                    .monospacedDigit()
                    .frame(minWidth: 72, alignment: .trailing)
            }
            .fixedSize()
        }
    }

    // MARK: - Retrieval (embeddings + reranking)
    //
    // Maps to: embeddingModels, rerankerModels, retrievalMaxResident. Purely
    // additive - with nothing configured the endpoints answer 404 and the chat
    // runtime is untouched. Restart-required, because the served set is built
    // when the daemon starts.

    @ViewBuilder
    private var retrievalGroup: some View {
        SettingsGroup(
            group: .retrieval,
            footer: tr("Serve embeddings and reranking from this daemon. Leave empty to keep MTPLX chat-only.")
        ) {
            SettingsRow(item: .embeddingModels, layout: .stacked) {
                TextField(
                    "mlx-community/Qwen3-Embedding-8B-4bit-DWQ",
                    text: modelListBinding(\.embeddingModels),
                    axis: .vertical
                )
                .textFieldStyle(.roundedBorder)
                .font(.system(.callout, design: .monospaced))
                .lineLimit(2...6)
            }
            SettingsRow(item: .rerankerModels, layout: .stacked) {
                TextField(
                    "vserifsaglam/Qwen3-Reranker-4B-4bit-MLX",
                    text: modelListBinding(\.rerankerModels),
                    axis: .vertical
                )
                .textFieldStyle(.roundedBorder)
                .font(.system(.callout, design: .monospaced))
                .lineLimit(2...6)
            }
            SettingsRow(item: .retrievalIdle) {
                TextField(
                    "0",
                    value: Binding(
                        get: { draftConfig.retrievalIdleTimeout / 60 },
                        set: { draftConfig.retrievalIdleTimeout = max(0, $0) * 60 }
                    ),
                    format: .number.precision(.fractionLength(0))
                )
                .textFieldStyle(.roundedBorder)
                .multilineTextAlignment(.trailing)
                .frame(width: 80)
            }
            SettingsRow(item: .retrievalResident) {
                Stepper(
                    value: $drafts.draft.retrievalMaxResident,
                    in: 1...8
                ) {
                    Text("\(draftConfig.retrievalMaxResident)")
                        .font(.system(.callout, design: .monospaced))
                        .frame(width: 24, alignment: .trailing)
                }
                .fixedSize()
            }
        }
    }
    // MARK: - Helpers (bindings, defaults, formatting)

    private func revertDraft() {
        drafts.reset(to: backend.configuration)
    }

    /// Mode saves the moment it is picked (issue #398). It was first made
    /// to do so because the tab's draft died on every tab switch and a
    /// draft-only Mode was silently discarded by the very navigation the
    /// user needs to make to restart the model. The draft now survives tab
    /// switches (`SettingsDraftStore`), but Mode stays save-on-pick on
    /// purpose: it is one discrete global, like Appearance and Language,
    /// which also commit on selection, and the card's caption promises it.
    private var schedulerPresetBinding: Binding<String> {
        Binding(
            get: {
                normalizedSchedulingPreset(draftConfig.schedulingPreset)
            },
            set: { preset in
                commitSchedulingPreset(normalizedSchedulingPreset(preset))
            }
        )
    }

    private func commitSchedulingPreset(_ preset: String) {
        // Applied to both halves of the draft store so the pick never
        // reads as an unsaved edit: it is persisted right below.
        drafts.draft.applySchedulingPreset(preset)
        drafts.lastSynced.applySchedulingPreset(preset)
        do {
            try backend.applySchedulingPresetSelection(preset)
            projection.refreshNow()
            lastSaveError = nil
        } catch {
            lastSaveError = tr("Apply failed: %@", String(describing: error))
        }
    }

    private func normalizedSchedulingPreset(_ raw: String) -> String {
        MTPLXAppConfiguration.schedulingPresetSelection(raw)
    }

    private func schedulingPresetLabel(_ raw: String) -> String {
        switch normalizedSchedulingPreset(raw) {
        case "latency":
            return tr("Fastest response")
        case "throughput":
            return tr("Handle multiple at once")
        case "agent":
            return tr("Long agent tasks")
        default:
            return tr("Auto")
        }
    }

    /// True when the running daemon launched under a different Mode than
    /// the one now saved. This is what makes "restart to apply" honest for
    /// a control that no longer goes through the draft/dirty path.
    private var schedulingRestartPending: Bool {
        guard let launched = projection.snapshot.lastLaunchScheduling else { return false }
        return launched.selectedPreset != normalizedSchedulingPreset(draftConfig.schedulingPreset)
    }

    private var defaultMaxActiveRequests: Int {
        switch normalizedSchedulingPreset(draftConfig.schedulingPreset) {
        case "latency":
            return 1
        case "throughput":
            return 8
        case "agent":
            return 4
        default:
            return launchTargetDefaultMaxActiveRequests
        }
    }

    private var defaultDecodeBatchMax: Int {
        switch normalizedSchedulingPreset(draftConfig.schedulingPreset) {
        case "latency":
            return 1
        case "throughput":
            return 8
        case "agent":
            return 4
        default:
            return launchTargetDefaultDecodeBatchMax
        }
    }

    private var defaultBatchWaitMs: Double {
        switch normalizedSchedulingPreset(draftConfig.schedulingPreset) {
        case "latency":
            return 0
        case "throughput":
            return 20
        case "agent":
            return 50
        default:
            return launchTargetDefaultBatchWaitMs
        }
    }

    private var draftLaunchTarget: LaunchTarget? {
        LaunchTarget(rawValue: draftConfig.lastLaunchTarget)
    }

    private var launchTargetDefaultMaxActiveRequests: Int {
        switch draftLaunchTarget {
        case .chat, .pi:
            return 2
        case .other:
            return 4
        case .openCode, .hermes, .claudeCode, .codex, .deepseekHarness:
            return 1
        case .openWebUI, .benchmark, nil:
            // Benchmark is single-stream like Open WebUI: one math run
            // owns the decode lane, with no agent batching.
            return 1
        }
    }

    private var launchTargetDefaultDecodeBatchMax: Int {
        switch draftLaunchTarget {
        case .chat, .pi:
            return 2
        case .other:
            return 4
        case .openCode, .hermes, .claudeCode, .codex, .deepseekHarness:
            return 1
        case .openWebUI, .benchmark, nil:
            return 1
        }
    }

    private var launchTargetDefaultBatchWaitMs: Double {
        switch draftLaunchTarget {
        case .chat, .pi, .other:
            return 50
        case .openCode, .hermes, .claudeCode, .codex, .deepseekHarness:
            return 0
        case .openWebUI, .benchmark, nil:
            return 0
        }
    }

    private func optionalIntStepper(
        value: Binding<Int?>,
        defaultValue: Int,
        range: ClosedRange<Int>
    ) -> some View {
        HStack(spacing: 8) {
            if value.wrappedValue == nil {
                Text(tr("Preset default"))
                    .font(.system(.body, design: .rounded).weight(.semibold))
                    .foregroundStyle(Brand.typeSecondary)
                Button(tr("Override")) {
                    value.wrappedValue = defaultValue
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            } else {
                Stepper(
                    value: Binding(
                        get: { value.wrappedValue ?? defaultValue },
                        set: { value.wrappedValue = $0 }
                    ),
                    in: range
                ) {
                    Text("\(value.wrappedValue ?? defaultValue)")
                        .font(.system(.body, design: .rounded).weight(.semibold))
                        .monospacedDigit()
                        .frame(width: 32, alignment: .leading)
                }
                Button {
                    value.wrappedValue = nil
                } label: {
                    Image(systemName: "arrow.uturn.backward")
                }
                .buttonStyle(.borderless)
                .help(tr("Use the preset default"))
                .accessibilityLabel(tr("Reset to preset default"))
            }
        }
    }

    private func optionalDoubleStepper(
        value: Binding<Double?>,
        defaultValue: Double,
        range: ClosedRange<Double>,
        step: Double,
        suffix: String,
        width: CGFloat
    ) -> some View {
        HStack(spacing: 8) {
            if value.wrappedValue == nil {
                Text(tr("Preset default"))
                    .font(.system(.body, design: .rounded).weight(.semibold))
                    .foregroundStyle(Brand.typeSecondary)
                Button(tr("Override")) {
                    value.wrappedValue = defaultValue
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            } else {
                Stepper(
                    value: Binding(
                        get: { value.wrappedValue ?? defaultValue },
                        set: { value.wrappedValue = $0 }
                    ),
                    in: range,
                    step: step
                ) {
                    Text("\(Int(value.wrappedValue ?? defaultValue))\(suffix)")
                        .font(.system(.body, design: .rounded).weight(.semibold))
                        .monospacedDigit()
                        .frame(width: width, alignment: .leading)
                }
                Button {
                    value.wrappedValue = nil
                } label: {
                    Image(systemName: "arrow.uturn.backward")
                }
                .buttonStyle(.borderless)
                .help(tr("Use the preset default"))
                .accessibilityLabel(tr("Reset to preset default"))
            }
        }
    }

    /// What the running engine actually planned for this Mac.
    private var memoryPlanCaption: String {
        guard let plan = projection.snapshot.memoryPlan, plan.available else {
            return tr("Start the model to see the plan the engine computes for this Mac.")
        }
        let ram = Format.bytes(plan.totalRamBytes)
        let usable = Format.bytes(plan.usableBytes)
        guard let window = plan.contextWindowResolved, window > 0 else {
            return tr("Engine plan: %@ usable of %@ memory.", usable, ram)
        }
        return tr(
            "Engine plan: %@ usable of %@ memory, context window %lld tokens.",
            usable,
            ram,
            window
        )
    }

    private var kvQuantCaption: String {
        let policy = settingsKVQuantPolicy
        guard settingsKVQuantSupported(policy) else {
            return policy.disabledReason ?? tr("KV quantization is not supported for this model.")
        }
        switch kvQuantSelectionBinding(policy).wrappedValue {
        case "q8":
            return tr("8-bit KV cache. Saves memory.")
        case "q4":
            return tr("4-bit KV cache. Experimental.")
        default:
            return tr("Off keeps the model's own KV width, the fastest path.")
        }
    }

    private func cacheSizePicker(selection: Binding<String>, values: [String]) -> some View {
        Picker(tr("Cache size"), selection: selection) {
            ForEach(values, id: \.self) { value in
                Text(Self.cacheSizeDisplayLabel(value)).tag(value)
            }
        }
        .pickerStyle(.menu)
        .labelsHidden()
        .frame(maxWidth: 140, alignment: .leading)
    }

    static func cacheSizeDisplayLabel(_ value: String) -> String {
        let trimmed = value.trimmingCharacters(in: .whitespaces)
        if trimmed.lowercased() == "auto" {
            return tr("Auto")
        }
        for (suffix, unit) in [("GB", "GB"), ("TB", "TB"), ("G", "GB"), ("T", "TB")] {
            if trimmed.uppercased().hasSuffix(suffix) {
                let number = trimmed.dropLast(suffix.count)
                    .trimmingCharacters(in: .whitespaces)
                return "\(number) \(unit)"
            }
        }
        return trimmed
    }

    private var ssdPolicyCaption: String {
        let target = draftLaunchTarget?.title ?? tr("this target")
        let targetDefault = MTPLXCommandBuilder.defaultSSDSessionCache(for: draftLaunchTarget) == "off"
            ? tr("Off")
            : tr("Read + write")
        return tr("The default is %@ for %@.", targetDefault, target)
    }

    private var daemonRunning: Bool {
        projection.snapshot.daemonRunning
    }

    private var effectiveSSDSessionCache: String {
        let normalized = draftConfig.ssdSessionCache.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch normalized {
        case "off", "on", "write-only":
            return normalized
        default:
            return MTPLXCommandBuilder.defaultSSDSessionCache(for: draftLaunchTarget)
        }
    }

    /// Bridge the stored string list to a multi-line text field.
    ///
    /// Splitting on newlines and commas means a pasted `a, b` works as well as
    /// one-per-line, and blank lines are dropped rather than becoming empty
    /// model references.
    private func modelListBinding(
        _ keyPath: WritableKeyPath<MTPLXAppConfiguration, [String]>
    ) -> Binding<String> {
        Binding(
            get: { draftConfig[keyPath: keyPath].joined(separator: "\n") },
            set: { newValue in
                draftConfig[keyPath: keyPath] = newValue
                    .split(whereSeparator: { $0 == "\n" || $0 == "," })
                    .map { $0.trimmingCharacters(in: .whitespaces) }
                    .filter { !$0.isEmpty }
            }
        )
    }

    private func modelDirectoryRow<Trailing: View>(
        title: String,
        path: String,
        @ViewBuilder trailing: () -> Trailing
    ) -> some View {
        let url = ModelLibrary.canonicalURL(for: path)
        let available = ModelLibrary.isAvailable(url)
        return HStack(alignment: .center, spacing: 10) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 5) {
                    Text(title).font(.callout.weight(.medium))
                    Label(
                        available ? tr("Available") : tr("Unavailable"),
                        systemImage: available ? "checkmark.circle.fill" : "externaldrive.badge.questionmark"
                    )
                    .font(.caption)
                    .foregroundStyle(available ? Brand.success : Brand.warning)
                }
                Text(url.path)
                    .font(.system(.caption, design: .monospaced))
                    .foregroundStyle(Brand.typeSecondary)
                    .textSelection(.enabled)
            }
            Spacer(minLength: 8)
            trailing()
        }
    }

    private func choosePrimaryModelDirectory() {
        #if canImport(AppKit)
        let panel = modelDirectoryPanel(allowsMultipleSelection: false)
        let current = draftConfig.modelLibrary.primaryDirectory
        if ModelLibrary.isAvailable(current) {
            panel.directoryURL = current
        }
        if panel.runModal() == .OK, let url = panel.url {
            draftConfig.setPrimaryModelDirectory(url.path, preservePrevious: true)
        }
        #endif
    }

    private func addModelDirectories() {
        #if canImport(AppKit)
        let panel = modelDirectoryPanel(allowsMultipleSelection: true)
        if panel.runModal() == .OK {
            draftConfig.addModelDirectories(panel.urls.map(\.path))
        }
        #endif
    }

    #if canImport(AppKit)
    private func modelDirectoryPanel(allowsMultipleSelection: Bool) -> NSOpenPanel {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = allowsMultipleSelection
        panel.canCreateDirectories = true
        panel.prompt = allowsMultipleSelection ? tr("Add") : tr("Use")
        panel.message = allowsMultipleSelection
            ? tr("Choose one or more model folders to search.")
            : tr("Choose the folder for downloads and Forge output.")
        return panel
    }
    #endif

    private func moveAdditionalModelDirectory(from index: Int, by offset: Int) {
        let destination = index + offset
        guard draftConfig.additionalModelDirectories.indices.contains(index),
              draftConfig.additionalModelDirectories.indices.contains(destination)
        else { return }
        draftConfig.additionalModelDirectories.swapAt(index, destination)
    }

    private var settingsFilePathHint: String {
        backend.settingsURL.path
    }

    private var restartStatusText: String? {
        switch projection.snapshot.daemonRestartStatus {
        case .idle:
            guard draftConfig.automaticDaemonRestart else { return nil }
            switch projection.snapshot.daemonRestartEligibility {
            case .adoptedPriorSession:
                return tr("This server started before restart protection was on. Restart it to turn protection on.")
            case .currentSessionUnprotected:
                return tr("This server started before restart protection was on. Restart it to turn protection on.")
            case .noDaemon, .currentSessionProtected:
                return nil
            }
        case .scheduled(let attempt, let delay):
            return tr("Restart %lld scheduled in %.1fs.", attempt, delay)
        case .restarting(let attempt):
            return tr("Restarting MTPLX (attempt %lld).", attempt)
        case .runningAfterRestart(let attempt):
            return tr("Recovered automatically on restart %lld.", attempt)
        case .exhausted(let attempts, _):
            return tr("Automatic recovery stopped after %lld attempts.", attempts)
        }
    }

    private func chooseHermesWorkspace() {
        #if canImport(AppKit)
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = false
        panel.prompt = tr("Use")
        panel.message = tr("Choose the project folder Hermes should use for terminal and file tools.")
        let current = MTPLXAppConfiguration.normalizedHermesWorkspacePath(
            draftConfig.hermesWorkspacePath
        )
        if FileManager.default.fileExists(atPath: current) {
            panel.directoryURL = URL(fileURLWithPath: current, isDirectory: true)
        }
        if panel.runModal() == .OK, let url = panel.url {
            draftConfig.hermesWorkspacePath = url.path
        }
        #endif
    }

    private func saveAndMaybeRestart(restart: Bool) {
        isApplying = true
        lastSaveError = nil
        let persisted = backend.configuration
        var config = normalizedDraftConfigurationForSave(against: persisted)
        if config.model != persisted.model {
            ModelPickerOverlay.normalizeModelScopedDefaults(&config, previousModel: persisted.model)
        }
        // The draft store outlives this view, so a save that finishes
        // after the user has moved to another tab still lands.
        let drafts = self.drafts
        let projection = self.projection
        Task {
            do {
                try await backend.applyConfiguration(config, restartIfRunning: restart)
                projection.refreshNow()
                drafts.reset(to: backend.configuration)
            } catch {
                drafts.lastSaveError = tr("Apply failed: %@", String(describing: error))
            }
            drafts.isApplying = false
        }
    }

    private var settingsDirty: Bool {
        normalizedDraftConfigurationForSave(against: persistedConfiguration)
            != normalizedConfigurationForSave(persistedConfiguration)
    }

    /// True when the pending Settings edits touch any daemon-facing field.
    /// Editing only client-side preferences like `chatSystemPrompt` saves live
    /// without restarting the running model server.
    private var pendingEditsRequireDaemonRestart: Bool {
        var draftDaemonFields = normalizedDraftConfigurationForSave(against: persistedConfiguration)
        var savedDaemonFields = normalizedConfigurationForSave(persistedConfiguration)
        draftDaemonFields.chatSystemPrompt = ""
        savedDaemonFields.chatSystemPrompt = ""
        return draftDaemonFields != savedDaemonFields
    }

    private var settingsModelFamily: String {
        if draftConfig.model == persistedConfiguration.model {
            return projection.snapshot.configuredModelFamily
        }
        return MTPLXModelOption.modelFamily(for: draftConfig.model)
    }

    private var settingsModelHasLocalDrafter: Bool {
        if draftConfig.model == persistedConfiguration.model {
            return projection.snapshot.configuredModelHasLocalDrafter
        }
        return MTPLXComputeMode.hasLocalBlockDrafter(atModelPath: draftConfig.model)
    }

    private var settingsModelHasOptionalDrafter: Bool {
        guard draftConfig.model == persistedConfiguration.model else { return false }
        return projection.snapshot.configuredModelCheck?.offersOptionalDrafter == true
    }

    private var settingsModelSupportsSMode: Bool {
        MTPLXComputeMode.isSModeSupported(
            forFamily: settingsModelFamily,
            hasLocalDrafter: settingsModelHasLocalDrafter,
            hasOptionalDrafter: settingsModelHasOptionalDrafter
        )
    }

    private var settingsModelSupportsBlockDrafter: Bool {
        MTPLXComputeMode.isBlockDrafterSupported(
            forFamily: settingsModelFamily,
            hasLocalDrafter: settingsModelHasLocalDrafter,
            hasOptionalDrafter: settingsModelHasOptionalDrafter
        )
    }

    private var settingsInklingNeedsDrafterDownload: Bool {
        guard settingsModelFamily == "inkling2", !settingsModelHasLocalDrafter else { return false }
        guard draftConfig.model == persistedConfiguration.model,
              let state = projection.snapshot.fasterDrafter
        else { return false }
        return state != .installed
    }

    private var compatibleSettings: MutableSettings? {
        guard let settings = projection.snapshot.settings else { return nil }
        let settingsFamily = settings.modelControls?.modelFamily ?? settings.modelFamily
        guard let settingsFamily else {
            return MTPLXModelOption.supportsTune(family: settingsModelFamily) ? settings : nil
        }
        return settingsFamily == settingsModelFamily ? settings : nil
    }

    private var compatibleStartupControls: ModelControls? {
        guard let controls = projection.snapshot.startupModelControls else { return nil }
        if let modelRef = controls.modelRef {
            return MTPLXModelOption.modelsMatch(modelRef, draftConfig.model)
                ? controls
                : nil
        }
        return controls.modelFamily == settingsModelFamily ? controls : nil
    }

    private var settingsModelControls: ModelControls? {
        compatibleSettings?.modelControls ?? compatibleStartupControls
    }

    private var settingsKVQuantPolicy: KVQuantPolicy {
        settingsModelControls?.kvQuant
            ?? compatibleSettings?.kvQuantPolicy
            ?? fallbackKVQuantPolicy(for: settingsModelFamily)
    }

    private func fallbackKVQuantPolicy(for family: String) -> KVQuantPolicy {
        switch family {
        case "qwen3_5", "qwen3_6", "qwen3_8":
            return KVQuantPolicy(
                supported: true,
                modes: ["off", "q8", "q4"],
                restartRequired: true,
                proofLevel: "qwen_only"
            )
        case "gemma4":
            return KVQuantPolicy(
                supported: false,
                modes: ["off"],
                restartRequired: true,
                proofLevel: "not_supported",
                disabledReason: tr("KV quantization is not supported for Gemma.")
            )
        case "step":
            return KVQuantPolicy(
                supported: false,
                modes: ["off"],
                restartRequired: true,
                proofLevel: "not_supported",
                disabledReason: tr("KV quantization is not supported for Step.")
            )
        case "qwen4_exp":
            // Mirrors QWEN4_EXP_KV_QUANT_POLICY in backends/descriptors.py:
            // the paged KV-quant lane never converts this family's QSA
            // caches, and the hybrid design keeps KV small by construction.
            return KVQuantPolicy(
                supported: false,
                modes: ["off"],
                restartRequired: true,
                proofLevel: "not_supported",
                disabledReason: tr("Not available on Flash-Next.")
            )
        default:
            return KVQuantPolicy(
                supported: false,
                modes: ["off"],
                restartRequired: true,
                proofLevel: "not_supported",
                disabledReason: tr("KV quantization is not supported for this model.")
            )
        }
    }

    private func settingsKVQuantSupported(_ policy: KVQuantPolicy) -> Bool {
        policy.supported && policy.modes.contains { $0 != "off" }
    }

    private func settingsKVQuantModes(_ policy: KVQuantPolicy) -> [String] {
        let normalized = policy.modes
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
            .filter { !$0.isEmpty }
        let modes = normalized.isEmpty ? ["off"] : normalized
        return modes.contains("off") ? modes : ["off"] + modes
    }

    private func kvQuantSelectionBinding(_ policy: KVQuantPolicy) -> Binding<String> {
        let modes = settingsKVQuantModes(policy)
        let supported = settingsKVQuantSupported(policy)
        return Binding(
            get: {
                let value = draftConfig.pagedKVQuantization
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                    .lowercased()
                return supported && modes.contains(value) ? value : "off"
            },
            set: { value in
                let normalized = value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                draftConfig.pagedKVQuantization = supported && modes.contains(normalized)
                    ? normalized
                    : "off"
            }
        )
    }

    private static func kvQuantDisplayLabel(_ mode: String) -> String {
        mode == "off" ? tr("Off") : mode
    }

    private var settingsModelMaxContext: Int {
        // The selected checkpoint's declared window when it can be read,
        // the family table otherwise: same resolution the launch path uses.
        MTPLXModelOption.maxContextWindow(for: draftConfig.model, family: settingsModelFamily)
    }

    private var compatibleDraftContextWindow: Int? {
        guard let value = draftConfig.contextWindow, value > 0 else { return nil }
        if let family = draftConfig.contextWindowModelFamily {
            return MTPLXModelOption.settingsFamiliesCompatible(
                stored: family,
                current: settingsModelFamily
            ) ? value : nil
        }
        return MTPLXModelOption.supportsTune(family: settingsModelFamily) ? value : nil
    }

    private var contextWindowBinding: Binding<Int?> {
        Binding(
            get: { compatibleDraftContextWindow },
            set: { value in
                guard let raw = value, raw > 0 else {
                    draftConfig.contextWindow = nil
                    draftConfig.contextWindowModelFamily = nil
                    return
                }
                draftConfig.contextWindow = Self.clampContextWindow(
                    raw,
                    maximum: settingsModelMaxContext
                )
                draftConfig.contextWindowModelFamily = settingsModelFamily
            }
        )
    }

    private func normalizedDraftConfigurationForSave(
        against persisted: MTPLXAppConfiguration
    ) -> MTPLXAppConfiguration {
        normalizedConfigurationForSave(drafts.mergedForSave(against: persisted))
    }

    private func normalizedConfigurationForSave(_ source: MTPLXAppConfiguration) -> MTPLXAppConfiguration {
        var config = source
        config.webDashboardPort = MTPLXAppConfiguration.normalizedWebDashboardPort(config.webDashboardPort)
        // The panel and the engine must not share a port. If the user points
        // the engine at the panel's port, move the panel aside.
        if config.keepWebDashboardRunning && config.webDashboardPort == config.port {
            config.webDashboardPort = config.port < 65_535 ? config.port + 1 : config.port - 1
        }
        let normalizedFanMode = MTPLXFanMode.normalized(config.fanMode)
        config.fanMode = normalizedFanMode.rawValue
        config.pinFansAtMaxOnStart = normalizedFanMode == .max
        let family = source.model == persistedConfiguration.model
            ? projection.snapshot.configuredModelFamily
            : MTPLXModelOption.modelFamily(for: source.model)
        if let value = compatibleContextWindow(in: source, family: family) {
            config.contextWindow = Self.clampContextWindow(
                value,
                maximum: MTPLXModelOption.maxContextWindow(for: source.model, family: family)
            )
            config.contextWindowModelFamily = family
        } else if config.contextWindow != nil {
            config.contextWindow = nil
            config.contextWindowModelFamily = nil
        }
        let kvPolicy = source.model == draftConfig.model
            ? settingsKVQuantPolicy
            : fallbackKVQuantPolicy(for: family)
        let kvModes = settingsKVQuantModes(kvPolicy)
        let kvValue = config.pagedKVQuantization
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if !settingsKVQuantSupported(kvPolicy) || !kvModes.contains(kvValue) {
            config.pagedKVQuantization = "off"
        } else {
            config.pagedKVQuantization = kvValue
        }
        config.chatSystemPrompt = config.chatSystemPrompt
            .trimmingCharacters(in: .whitespacesAndNewlines)
        config.normalizeModelDirectories()
        return config
    }

    private func compatibleContextWindow(in config: MTPLXAppConfiguration, family: String) -> Int? {
        guard let value = config.contextWindow, value > 0 else { return nil }
        if let storedFamily = config.contextWindowModelFamily {
            return MTPLXModelOption.settingsFamiliesCompatible(
                stored: storedFamily,
                current: family
            ) ? value : nil
        }
        return MTPLXModelOption.supportsTune(family: family) ? value : nil
    }

    private static func clampContextWindow(_ value: Int, maximum: Int) -> Int {
        let snapped = Int((Double(value) / 1024.0).rounded()) * 1024
        return max(4_096, min(maximum, snapped))
    }

    private static func formatTokens(_ value: Int) -> String {
        if value >= 1_000_000 {
            return tr("%.1fM", Double(value) / 1_000_000.0)
        }
        if value >= 1_000 {
            return "\(value / 1_000)K"
        }
        return "\(value)"
    }

    // Fan mode: single authoritative immediate-apply control (stopped or live).

    private var activeFanMode: MTPLXFanMode {
        optimisticFanMode ?? projection.snapshot.cooling.tier
    }

    private func commitFanMode(_ mode: MTPLXFanMode) {
        guard !fanModePending else { return }
        optimisticFanMode = mode
        fanModePending = true
        let drafts = self.drafts
        let projection = self.projection
        Task { @MainActor in
            do {
                try await CoolingTierCommit.apply(mode, backend: backend, drafts: drafts)
                // Max saved but not held is said under the control, with its button.
                drafts.lastSaveError = nil
            } catch {
                drafts.lastSaveError = tr("Apply failed: %@", String(describing: error))
            }
            projection.refreshNow()
            optimisticFanMode = nil
            fanModePending = false
        }
    }
}

// MARK: - Isolated live-telemetry rows for Settings
//
// Each row subscribes to a tiny Equatable slice of `MTPLXBackendStore` so
// 500ms SSE snapshots and 2s thermal polls only update that one info row
// when its displayed values actually change, never the whole Settings page.

private struct SettingsRAMCacheSummary: Equatable {
    let totalNbytes: Int?
    let entries: Int
    let maxBytes: Int?

    @MainActor
    init?(backend: MTPLXBackendStore) {
        guard let bank = backend.snapshot?.sessionBank else { return nil }
        totalNbytes = bank.totalNbytes
        entries = bank.entries ?? bank.prefixes?.count ?? 0
        maxBytes = bank.maxBytes
    }
}

@MainActor
private final class SettingsRAMCacheProjection: ObservableObject {
    @Published private(set) var summary: SettingsRAMCacheSummary?

    private weak var backend: MTPLXBackendStore?
    private var cancellable: AnyCancellable?
    private var refreshPending = false

    init(backend: MTPLXBackendStore) {
        self.backend = backend
        summary = SettingsRAMCacheSummary(backend: backend)
        cancellable = backend.objectWillChange.sink { [weak self] _ in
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
            let next = SettingsRAMCacheSummary(backend: backend)
            if next != summary {
                summary = next
            }
        }
    }
}

private struct SettingsRAMCacheUsageRow: View {
    @StateObject private var projection: SettingsRAMCacheProjection

    @MainActor
    init(backend: MTPLXBackendStore) {
        _projection = StateObject(
            wrappedValue: SettingsRAMCacheProjection(backend: backend)
        )
    }

    var body: some View {
        if let summary = projection.summary {
            SettingsInfoRow(item: .ramPolicy) {
                HStack(spacing: 12) {
                    Image(systemName: "memorychip")
                        .foregroundStyle(Brand.typeSecondary)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(tr("Current RAM cache"))
                            .font(.caption2)
                            .foregroundStyle(Brand.typeTertiary)
                        HStack(spacing: 6) {
                            Text(Format.bytes(summary.totalNbytes))
                                .font(.system(.callout, design: .rounded).weight(.semibold))
                                .monospacedDigit()
                                .foregroundStyle(Brand.typeBody)
                            Text(summary.entries == 1 ? tr("· 1 entry") : tr("· %lld entries", summary.entries))
                                .font(.caption)
                                .foregroundStyle(Brand.typeSecondary)
                            if let maxBytes = summary.maxBytes {
                                Text(tr("· cap %@", Format.bytes(maxBytes)))
                                    .font(.caption)
                                    .foregroundStyle(Brand.typeSecondary)
                            }
                        }
                    }
                    Spacer()
                }
                .padding(.top, 6)
            }
        }
    }
}

@MainActor
private final class SettingsSSDCacheProjection: ObservableObject {
    @Published private(set) var coldTier: SessionBankColdTier?

    private weak var backend: MTPLXBackendStore?
    private var cancellable: AnyCancellable?
    private var refreshPending = false

    init(backend: MTPLXBackendStore) {
        self.backend = backend
        coldTier = backend.snapshot?.sessionBank.coldTier
        cancellable = backend.objectWillChange.sink { [weak self] _ in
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
            let next = backend.snapshot?.sessionBank.coldTier
            if next != coldTier {
                coldTier = next
            }
        }
    }
}

private struct SettingsSSDCacheUsageRow: View {
    @StateObject private var projection: SettingsSSDCacheProjection

    @MainActor
    init(backend: MTPLXBackendStore) {
        _projection = StateObject(
            wrappedValue: SettingsSSDCacheProjection(backend: backend)
        )
    }

    var body: some View {
        if let cold = projection.coldTier {
            SettingsInfoRow(item: .ssdPolicy) {
                let livePhysicalBytes = cold.livePhysicalBytes ?? cold.physicalBytes ?? cold.bytes ?? 0
                let diskBytes = cold.managedDiskBytes ?? cold.managedFileBytes ?? livePhysicalBytes
                let untrackedBytes = cold.untrackedFileBytes ?? cold.untrackedDiskBytes ?? 0
                let logicalBytes = cold.logicalBytes
                let maxBytes = cold.maxBytes
                let scanPending = cold.diskUsageScanPending == true
                HStack(spacing: 12) {
                    Image(systemName: "internaldrive")
                        .foregroundStyle(Brand.typeSecondary)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(tr("Current usage"))
                            .font(.caption2)
                            .foregroundStyle(Brand.typeTertiary)
                        FlowLayout(spacing: 6) {
                            Text(tr("disk %@", Format.bytes(diskBytes)))
                                .font(.system(.callout, design: .rounded).weight(.semibold))
                                .monospacedDigit()
                                .foregroundStyle(Brand.typeBody)
                            if let maxBytes {
                                Text(tr("/ cap %@", Format.bytes(maxBytes)))
                                    .font(.caption)
                                    .monospacedDigit()
                                    .foregroundStyle(Brand.typeSecondary)
                            }
                            if livePhysicalBytes != diskBytes {
                                Text(tr("· live %@", Format.bytes(livePhysicalBytes)))
                                    .font(.caption)
                                    .monospacedDigit()
                                    .foregroundStyle(Brand.typeSecondary)
                            }
                            if untrackedBytes > 0 {
                                Text(tr("· untracked %@", Format.bytes(untrackedBytes)))
                                    .font(.caption)
                                    .monospacedDigit()
                                    .foregroundStyle(Brand.warning)
                            }
                            if scanPending {
                                Text(tr("\u{00B7} scanning"))
                                    .font(.caption)
                                    .foregroundStyle(Brand.typeSecondary)
                            }
                            if let logicalBytes, logicalBytes != livePhysicalBytes {
                                Text(tr("· logical %@", Format.bytes(logicalBytes)))
                                    .font(.caption)
                                    .monospacedDigit()
                                    .foregroundStyle(Brand.typeSecondary)
                            }
                            if let entries = cold.entries {
                                Text(entries == 1 ? tr("· 1 entry") : tr("· %lld entries", entries))
                                    .font(.caption)
                                    .foregroundStyle(Brand.typeSecondary)
                            }
                            if let ratio = cold.dedupeRatio, ratio > 0 {
                                Text(tr("· %lld%% deduped", Int((ratio * 100).rounded())))
                                    .font(.caption)
                                    .foregroundStyle(Brand.typeSecondary)
                            }
                        }
                    }
                    Spacer()
                    if cold.restorable == true {
                        PillBadge(
                            text: tr("restorable"),
                            systemImage: "checkmark.seal",
                            tint: Brand.success
                        )
                    }
                }
                .padding(.top, 6)
            }
        }
    }
}

@MainActor
private final class SettingsFanStatusProjection: ObservableObject {
    @Published private(set) var fanRampVerified: Bool?

    private weak var backend: MTPLXBackendStore?
    private var cancellable: AnyCancellable?
    private var refreshPending = false

    init(backend: MTPLXBackendStore) {
        self.backend = backend
        fanRampVerified = Self.evaluate(backend.thermal)
        cancellable = backend.objectWillChange.sink { [weak self] _ in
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
            let next = Self.evaluate(backend.thermal)
            if next != fanRampVerified {
                fanRampVerified = next
            }
        }
    }

    private static func evaluate(_ thermal: ThermalSnapshot?) -> Bool? {
        guard let thermal, thermal.ok, let max = thermal.maxRpm else { return nil }
        let fanRpms = thermal.fans.compactMap(\.actualRpm)
        guard !fanRpms.isEmpty else { return nil }
        return fanRpms.allSatisfy { Double($0) >= Double(max) * 0.9 }
    }
}

private struct SettingsCoolingFanStatusRow: View {
    let thermalPollingEnabled: Bool
    @StateObject private var projection: SettingsFanStatusProjection

    @MainActor
    init(backend: MTPLXBackendStore, thermalPollingEnabled: Bool) {
        self.thermalPollingEnabled = thermalPollingEnabled
        _projection = StateObject(
            wrappedValue: SettingsFanStatusProjection(backend: backend)
        )
    }

    var body: some View {
        if let verified = projection.fanRampVerified {
            SettingsInfoRow(item: .fanMode) {
                PillBadge(
                    text: verified ? tr("fan ramp verified") : tr("fan ramp pending"),
                    systemImage: verified ? "checkmark.seal.fill" : "clock",
                    tint: verified ? Brand.success : Brand.warning,
                    emphasized: !verified
                )
            }
        } else if !thermalPollingEnabled {
            SettingsInfoRow(item: .thermalPolling) {
                Text(tr("Turn on Thermal Polling above to confirm fan state."))
            }
        }
    }
}

private struct SettingsHermesGroup: View {
    let backend: MTPLXBackendStore
    @Binding var hermesWorkspacePath: String
    let onChooseWorkspace: () -> Void
    @EnvironmentObject private var hermes: HermesAgentStore

    var body: some View {
        SettingsGroup(group: .agents) {
            SettingsRow(item: .agentWorkspace, layout: .stacked) {
                HStack(spacing: 8) {
                    TextField(
                        MTPLXAppConfiguration.defaultHermesWorkspacePath(),
                        text: $hermesWorkspacePath
                    )
                    .textFieldStyle(.roundedBorder)
                    .font(.system(.callout, design: .monospaced))

                    Button {
                        onChooseWorkspace()
                    } label: {
                        Image(systemName: "folder")
                            .font(.system(size: 12, weight: .semibold))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .help(tr("Choose agent workspace"))
                    .accessibilityLabel(tr("Choose agent workspace"))
                }
            }
            hermesRows
        }
        // Hermes is checked when its status is on screen, not on every
        // visit to Settings: the check runs the Hermes command line.
        .task {
            await hermes.prepare(configuration: backend.configuration)
        }
    }

    @ViewBuilder
    private var hermesRows: some View {
        SettingsRow(item: .hermes) {
            HStack(spacing: 8) {
                // The first check shows its spinner in the status line
                // below; this one covers a refresh of a loaded status.
                if case .checkingInstall = hermes.connectionState,
                   hermes.installStatus != nil {
                    ProgressView()
                        .controlSize(.small)
                }
                Button {
                    Task { await hermes.prepare(configuration: backend.configuration) }
                } label: {
                    Label(tr("Refresh"), systemImage: "arrow.clockwise")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }
        }
        SettingsInfoRow(item: .hermes) {
            if let status = hermes.installStatus {
                Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 14, verticalSpacing: 6) {
                    hermesStatusLine(tr("Tools"), status.enabledToolsets.joined(separator: ", "))
                    if let version = status.versionSummary {
                        hermesStatusLine(tr("Version"), version)
                    }
                    if let update = status.updateSummary {
                        hermesStatusLine(tr("Update"), update, color: Brand.warning)
                    }
                    if let updateCommand = status.updateCommand, status.updateSummary != nil {
                        hermesStatusLine(tr("Command"), updateCommand)
                    }
                    if let gateway = status.gatewaySummary {
                        hermesStatusLine(tr("Gateway"), gateway, color: hermesGatewayColor(for: status.gatewayHealth))
                    }
                    if status.gatewayNeedsRepair {
                        GridRow {
                            Text(tr("Repair"))
                                .foregroundStyle(Brand.typeTertiary)
                            Button {
                                Task { await hermes.repairGateway() }
                            } label: {
                                Label(
                                    hermes.gatewayRepairInFlight ? tr("Repairing") : tr("Repair Gateway"),
                                    systemImage: "arrow.triangle.2.circlepath"
                                )
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .disabled(hermes.gatewayRepairInFlight)
                        }
                    }
                    if let repairMessage = hermes.gatewayRepairMessage {
                        hermesStatusLine(tr("Repair result"), repairMessage)
                    }
                    ForEach(status.integrationSummaries.prefix(3), id: \.self) { item in
                        hermesStatusLine(tr("Messaging"), item)
                    }
                    ForEach(status.warnings.prefix(2), id: \.self) { warning in
                        hermesStatusLine(tr("Warning"), warning, color: Brand.warning)
                    }
                    hermesStatusLine(tr("Capability"), status.capabilitySummary)
                }
            } else {
                HStack(spacing: 8) {
                    ProgressView()
                        .controlSize(.small)
                    Text(tr("Checking Hermes"))
                }
            }
        }
    }

    private func hermesStatusLine(
        _ label: String,
        _ value: String,
        color: Color = Brand.typeSecondary
    ) -> some View {
        GridRow {
            Text(label)
                .foregroundStyle(Brand.typeTertiary)
            Text(value)
                .font(.system(.callout, design: .rounded))
                .foregroundStyle(color)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func hermesGatewayColor(for health: HermesInstallStatus.GatewayHealth?) -> Color {
        switch health {
        case .healthy:
            return Brand.success
        case .warning, .unavailable:
            return Brand.warning
        case nil:
            return Brand.typeSecondary
        }
    }
}
